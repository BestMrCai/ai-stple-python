"""发际线高度与发量：从已有锚点与像素推导，不引入新模型。

两个指标都遵循同一原则：**取不到就不输出**，
宁可让下游降级，也不给出编造出来的数值。
"""
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
from PIL import Image


# ---------------------------------------------------------------- 发际线高度

# 上庭比例（发际线到眉间 / 脸长）分档。
# 数值越大说明额头越高、发际线越靠上。
HEIGHT_LOW = 30.0    # < 30% 视为偏低
HEIGHT_HIGH = 36.0   # >= 36% 视为偏高

HEIGHT_LABEL_LOW = "偏低"
HEIGHT_LABEL_MID = "适中"
HEIGHT_LABEL_HIGH = "偏高"


def hairline_height_level(upper_third: Optional[float]) -> Optional[str]:
    """把上庭比例翻译成发际线高度档位。

    发际线高压根不该推荐露额款，发际线低则相反，
    这个档位是推荐里比"形态"更有信息量的信号。
    """
    if upper_third is None:
        return None
    try:
        value = float(upper_third)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(value):
        return None

    if value < HEIGHT_LOW:
        return HEIGHT_LABEL_LOW
    if value >= HEIGHT_HIGH:
        return HEIGHT_LABEL_HIGH
    return HEIGHT_LABEL_MID


# ---------------------------------------------------------------- 发量

# 发顶高度（发际线往上、连续头发区域的长度 / 脸长）下限。
# 低于这个值说明没扫到头发（刘海贴额、帽子、逆光），直接判为不可用。
DENSITY_MIN_HEIGHT = 0.10

# 分档阈值，由高度与纹理两项加权得出，取值 0~1。
# 单张正面照能看到的发顶有限，发量只能做保守估计：
# 中间档故意放宽，只有明显偏低或明显充盈才落到两端。
DENSITY_LOW = 0.30
DENSITY_HIGH = 0.78

DENSITY_LABEL_SPARSE = "稀疏"
DENSITY_LABEL_MID = "适中"
DENSITY_LABEL_DENSE = "浓密"


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def estimate_density(
    img: Image.Image,
    hairline_y: float,
    brow_y: float,
    chin_y: float,
    center_x: float,
) -> Dict[str, object]:
    """估计发量档位。

    只做三档，够驱动推荐与合成参数即可，不追求精确数值。

    判据：
      1. 发顶高度：从发际线往上，头发连续覆盖的长度 / 脸长；
      2. 纹理密度：该区域 Sobel 梯度均值，稀疏头发纹理更弱。

    返回 {"label": ..., "conf": ..., "value": ...} 或 {"label": None}。
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    h, w = arr.shape[:2]
    lum = _luma(arr)

    span = abs(chin_y - brow_y) * h
    if span < 1e-6:
        return {"label": None, "conf": 0.0, "note": "脸部尺度异常"}

    y_hair = int(hairline_y * h)
    y_brow = int(brow_y * h)
    if y_hair <= 0 or y_hair >= h:
        return {"label": None, "conf": 0.0, "note": "发际线位置无效"}

    # 额头参考亮度：发际线下方一小段，必定是额头皮肤
    band = max(int(w * 0.06), 3)
    cx = int(center_x * w)
    ry0 = min(y_hair + int(span * 0.02), h - 1)
    ry1 = min(y_hair + int(span * 0.08), h - 1)
    rx0, rx1 = max(cx - band, 0), min(cx + band, w)
    patch = lum[ry0:max(ry1, ry0 + 1), rx0:max(rx1, rx0 + 1)]
    if patch.size == 0:
        return {"label": None, "conf": 0.0, "note": "额头取样失败"}
    skin_luma = float(np.median(patch))
    if skin_luma < 20:
        return {"label": None, "conf": 0.0, "note": "整体过暗"}

    # 往上逐行判断是否仍是头发：明显暗于额头皮肤、且不是皮肤色
    # 发际线是估算值，可能落在头发内侧几行：先容忍一小段
    # “不够黑”的过渡带，再开始连续计数，否则会把正常头发判成“未见头发”。
    rows = []
    y = y_hair - 1
    stop = max(int(y_hair - span * 0.9), 0)
    gap = 0
    max_gap = max(int(span * 0.06), 2)
    while y > stop:
        strip = lum[y, rx0:max(rx1, rx0 + 1)]
        if strip.size == 0:
            break
        is_hair = float(np.median(strip)) < skin_luma * 0.95
        if is_hair:
            rows.append(y)
            gap = 0
            y -= 1
            continue
        # 开始计数后遇到亮行就停；还没计数时允许跳过少量过渡行
        if not rows and gap < max_gap:
            gap += 1
            y -= 1
            continue
        break

    if not rows:
        return {"label": None, "conf": 0.0, "note": "发际线以上未见头发"}

    hair_h = (float(rows[0]) - float(rows[-1]) + 1.0) / span
    if hair_h < DENSITY_MIN_HEIGHT:
        return {
            "label": None,
            "conf": 0.0,
            "note": "发顶覆盖不足，可能戴帽或刘海贴额",
        }

    # 纹理密度：在该区域算 Sobel 梯度均值，归一化到 0~1
    y0, y1 = int(rows[-1]), int(rows[0]) + 1
    region = lum[y0:y1, rx0:max(rx1, rx0 + 1)]
    texture = 0.0
    if region.size > 0:
        gx = np.abs(region[:, 2:] - region[:, :-2]) if region.shape[1] > 2 else np.zeros((1, 1))
        texture = float(gx.mean()) / 255.0 if gx.size else 0.0

    # 高度项：0.10 脸长对应 0，0.40 脸长对应 1
    height_score = float(np.clip((hair_h - DENSITY_MIN_HEIGHT) / 0.30, 0.0, 1.0))
    # 纹理项：经验上 0.02~0.14 梯度覆盖稀疏到浓密
    texture_score = float(np.clip((texture - 0.008) / 0.045, 0.0, 1.0))

    value = 0.7 * height_score + 0.3 * texture_score

    if value < DENSITY_LOW:
        label = DENSITY_LABEL_SPARSE
    elif value >= DENSITY_HIGH:
        label = DENSITY_LABEL_DENSE
    else:
        label = DENSITY_LABEL_MID

    # 置信度：发顶高度越充足越可信，纹理极低时（纯色背景误判）降权
    conf = 0.72 if hair_h >= 0.18 else 0.5
    if texture < 0.01:
        conf = min(conf, 0.4)

    return {
        "label": label,
        "conf": round(conf, 2),
        "value": round(value, 3),
        "height_ratio": round(hair_h, 3),
        "texture": round(texture, 4),
        "note": "基于发顶连续覆盖与纹理密度估算",
    }
