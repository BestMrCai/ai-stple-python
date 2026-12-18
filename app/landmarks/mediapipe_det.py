"""MediaPipe FaceMesh 实现（真实关键点）。

安装：requirements-full.txt（mediapipe==0.10.20）
运行：APP_MODE=full

注意事项（都在代码里显式处理，不假装精确）：
  * FaceMesh 只有面部 468 点，**没有发际线点**。这里先尝试按像素亮度
    沿面部中轴向上找"皮肤->头发"的边界；找不到再退回额顶点外推，
    并在 meta["approx"] 里登记，下游指标会自动降置信度。
  * 同样没有颧骨点、下颌角点。颧宽用左右脸缘(234/454)近似。
  * 没有头发区域点，发色采样点由额顶点沿中轴向上偏移推算。
  * 单张照片无时序信息，抖动无法平滑，只能靠阈值表达不确定性。
"""
from __future__ import annotations

import threading

import numpy as np
from PIL import Image

from .base import FacePoints

# MediaPipe FaceMesh 468 点索引 → 语义锚点
IDX = {
    "forehead_top": 10,
    "hairline": 10,          # 粗定位：额顶点，下面的 _find_hairline 会再修正
    # 额部两侧：MediaPipe 拓扑里位于额面上缘的一对对称点。
    # 不要用 103/332（靠近眉间，会算窄约 12 个百分点），
    # 也不要用 127/356（偏颞部，实测会超过颧宽）。
    "forehead_left": 21,
    "forehead_right": 251,
    "head_left": 234,
    "head_right": 454,
    "cheek_left": 234,       # 近似：脸缘最外点，非颧骨
    "cheek_right": 454,
    "face_axis": 168,
    # 眉间（glabella）：鼻根 168 在双眼连线上，用它会把中庭算小、上庭算大。
    # 9 号点落在两眉之间、眉弓水平，才是三庭用的眉间线。
    "brow_center": 9,
    "brow_left": 105,
    "brow_right": 334,
    "brow_l_inner": 107,
    "brow_r_inner": 336,
    "brow_l_peak": 105,
    "brow_r_peak": 334,
    "brow_l_tail": 70,
    "brow_r_tail": 300,
    "eye_l_inner": 133,
    "eye_l_outer": 33,
    "eye_l_top": 159,
    "eye_l_bottom": 145,
    "eye_r_inner": 362,
    "eye_r_outer": 263,
    "eye_r_top": 386,
    "eye_r_bottom": 374,
    "nose_root": 168,
    "nose_tip": 1,
    "nose_bottom": 2,
    "nose_left": 129,
    "nose_right": 358,
    "mouth_left": 61,
    "mouth_right": 291,
    "lip_top": 0,
    "lip_bottom": 17,
    "lip_center": 13,
    "jaw_left": 172,
    "jaw_right": 397,
    "chin_left": 176,
    "chin_right": 400,
    "chin_bottom": 152,
    "skin_forehead": 151,
    "skin_cheek_left": 116,
    "skin_cheek_right": 345,
}

# 这些锚点是用近似方式推出来的，下游据此降置信度
APPROX = ("hairline", "hair_sample", "cheek_left", "cheek_right")

# FaceMesh 的 10 号点落在额面最上缘，仍低于真实发际线。
# 像素法找不到边界时（额头被刘海完全遮住、光照过曝等），
# 退回"额顶点→下巴"距离的该比例向上外推。
# 这是人体测量学的经验假设，不是检测结果，因此 hairline 始终登记为近似。
HAIRLINE_LIFT = 0.115

# 像素法：在额顶到眉间的中轴上找"皮肤→头发"的亮度骤降。
# 真人照片实测该边界约在 skin_L - 18，且需连续数行都比皮肤暗。
HAIR_DROP = 18.0
HAIR_STREAK = 3

# 合理性边界：发际线不可能离额顶点太远，也不可能越过眉间。
# 像素法被刘海/逆光/背景骗到时会跑飞，这里用解剖区间把它夹住，
# 超界就判定为"没找到"，退回经验外推。
HAIRLINE_MIN_LIFT = 0.02   # 至少比额顶点高一点
HAIRLINE_MAX_LIFT = 0.45   # 上限：眉间以上的额部不会超过脸长的 45%


def _find_hairline(gray: np.ndarray, top, brow, half_face_w: float):
    """沿 额顶点→眉间 的中轴向上找发际线。

    返回 (y_px, found)。gray 为 HxW 的 float32 亮度，top/brow 是像素坐标。
    判断依据：额头皮肤亮度稳定，越过发际线后进入头发会明显变暗。
    只用于给出 hairline 的更好估计；仍然登记为近似锚点。
    """
    h, w = gray.shape[:2]
    tx, ty = top
    bx, by = brow
    if by - ty < h * 0.02:
        return None, False

    # 取脸部宽度的 10% 作为横向取样带宽，抑制发丝高光与噪点
    band = max(int(round(half_face_w * 0.10)), 3)
    dxdy = (bx - tx) / max(by - ty, 1e-6)

    def row(y):
        x = tx + (y - ty) * dxdy
        x0, x1 = int(x) - band // 2, int(x) + band // 2 + 1
        x0, x1 = max(x0, 0), min(x1, w)
        yy = int(y)
        if x1 <= x0 or yy < 0 or yy >= h:
            return None
        return float(np.median(gray[yy, x0:x1]))

    # 用额顶下方一段作为"皮肤亮度"基准
    samples = [row(y) for y in np.linspace(ty + 2, by, 12)]
    samples = [s for s in samples if s is not None]
    if len(samples) < 4:
        return None, False
    skin = float(np.median(samples))

    # 向上扫描，找第一处"连续多行明显变暗"
    forehead = by - ty
    limit = int(max(ty - forehead * 1.2, 0))
    y = int(ty)
    while y > limit:
        v = row(y)
        if v is not None and v < skin - HAIR_DROP:
            if all((row(y - k) is not None and row(y - k) < skin - HAIR_DROP * 0.6)
                   for k in range(1, HAIR_STREAK + 1)):
                return y, True
        y -= 1
    return None, False

# ---------------------------------------------------------------- 发际线检测
# FaceMesh 没有发际线点。这里用"额头皮肤连通块的上边缘"逐列扫描：
# 额头皮肤与头发在亮度/色度上都不同，肤色掩码的上边界即发际线。
# 与纯亮度法相比，肤色法能区分"深色头发"和"阴影"，也能给出左右形态。
SKIN_COLUMNS = 21          # 扫描列数（覆盖脸宽 22%~78%）
SKIN_MIN_COVERAGE = 0.55   # 有效列占比下限，低于此值视为不可靠
SKIN_MAX_MAD = 0.055       # 列间高度中位绝对偏差的上限（以脸长为单位）
HAIRLINE_AGREE = 0.06      # 肤色法与亮度法的一致性容差（以脸长为单位）
MIN_FOREHEAD = 0.02        # 发际线至少高出眉间这一段，避免把眉毛当边界

# 形态判据：以脸长为单位，比较左右两侧与中轴的高度差。
# 中间偏低 = 中间发际线下探（美人尖）；中间偏高 = 两侧略后移。
HAIRLINE_CURVE_FLAT = 0.012
HAIRLINE_STRAIGHT_MAD = 0.012


# 头发与皮肤在暗部的色度几乎重合（深棕头发同样满足 Cb/Cr 区间），
# 只靠色度会把发丝认成皮肤。这里再加一道"亮度不低于额头参考"的约束：
# 阈值取额头中位亮度的该比例，肤色本身偏深的人也不会被自己筛掉。
SKIN_BRIGHT_RATIO = 0.62


def _luma(arr: np.ndarray) -> np.ndarray:
    return 0.299 * arr[:, :, 0] + 0.587 * arr[:, :, 1] + 0.114 * arr[:, :, 2]


def _skin_mask(img: Image.Image, ref_y: float | None = None) -> np.ndarray:
    """YCbCr + RGB + 相对亮度三条件肤色掩码。

    单用 Cb/Cr 会把米色背景、暖光墙面和深棕头发算成皮肤，
    因此补充"红通道明显高于绿蓝"，并用额头亮度做自适应下限。
    """
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
    cb = 128.0 - 0.168736 * r - 0.331264 * g + 0.5 * b
    cr = 128.0 + 0.5 * r - 0.418688 * g - 0.081312 * b
    mask = (
        (r > 70) & (g > 40) & (b > 20)
        & (r >= g) & (r >= b)
        & (np.abs(r - g) > 10)
        & (cb > 77) & (cb < 132)
        & (cr > 133) & (cr < 180)
    )
    if ref_y is not None and ref_y > 1.0:
        mask &= _luma(arr) >= ref_y * SKIN_BRIGHT_RATIO
    return mask


def _scan_hairline_skin(img, cheek_left, cheek_right, brow, top, chin):
    """按列扫描额头皮肤的上边缘，返回发际线位置与形态。

    返回 None 表示采不到足够多的有效列（侧脸、刘海遮挡、逆光等）。
    有效列的定义：眉间高度处必须是皮肤，且向上能连续走到一段皮肤边界，
    这样"点落在额头上"的误检会被直接淘汰。
    """
    h, w = img.size[1], img.size[0]

    x0 = int(min(cheek_left[0], cheek_right[0]) * w)
    x1 = int(max(cheek_left[0], cheek_right[0]) * w)
    face_w = max(x1 - x0, 1)
    span = max(abs(chin[1] - top[1]) * h, 1e-6)
    y_brow = int(min(max(brow[1] * h, 0), h - 1))

    # 额头参考亮度：眉间上方一小块，必定是额头皮肤
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    cx = (x0 + x1) // 2
    ry0 = max(int(y_brow - span * 0.16), 0)
    ry1 = max(int(y_brow - span * 0.06), ry0 + 1)
    rx0 = max(cx - int(face_w * 0.10), 0)
    rx1 = min(cx + int(face_w * 0.10), w)
    patch = _luma(arr[ry0:ry1, rx0:rx1])
    ref_y = float(np.median(patch)) if patch.size else 0.0

    mask = _skin_mask(img, ref_y if ref_y > 1.0 else None)

    xs = np.linspace(x0 + face_w * 0.22, x1 - face_w * 0.22, SKIN_COLUMNS)
    xs = [int(x) for x in xs if 1 <= int(x) < w]

    cols = []
    for x in xs:
        y = y_brow
        if not mask[y, x]:
            continue
        while y > 0 and mask[y - 1, x]:
            y -= 1
        # 太贴近眉间说明这一列没扫到额头（眉毛/刘海），不计入
        if y_brow - y < span * MIN_FOREHEAD:
            continue
        cols.append((x, y))

    coverage = len(cols) / float(max(len(xs), 1))
    if coverage < SKIN_MIN_COVERAGE or len(cols) < 6:
        return None

    ys = np.array([y for _, y in cols], dtype=np.float32)
    med = float(np.median(ys))
    mad = float(np.median(np.abs(ys - med)))

    # 离群列（碎发、发丝高光）不参与形态计算，但保留在 coverage 里
    keep = np.abs(ys - med) <= max(mad * 3.0, span * 0.04)
    if keep.sum() < 6:
        return None
    kept_y = ys[keep]
    n = len(kept_y)
    mid = float(kept_y[max(0, n // 2 - 2): n // 2 + 3].mean())
    edge = float(np.r_[kept_y[:2], kept_y[-2:]].mean())
    curve = (edge - mid) / span

    reliable = (mad <= SKIN_MAX_MAD * span) and (coverage >= SKIN_MIN_COVERAGE)

    return {
        "y": med / h,
        "curve": curve,
        "mad": mad / h,
        "coverage": coverage,
        "reliable": reliable,
    }


def _hairline_shape(curve: float, mad: float) -> str:
    """把左右与中轴的高度差翻译成形态描述。

    curve > 0：中轴比两侧高，即发际线向上拱起（圆弧形）。
    curve < 0：中轴比两侧低，即中间向下探（美人尖）。
    """
    if curve > HAIRLINE_CURVE_FLAT:
        return "圆弧上拱"
    if curve < -HAIRLINE_CURVE_FLAT:
        return "中间下探"
    return "平直" if mad < HAIRLINE_STRAIGHT_MAD else "自然圆弧"


class Detector:
    name = "mediapipe"

    def __init__(self):
        import mediapipe as mp

        self._mp = mp
        self._lock = threading.Lock()
        self._fm = mp.solutions.face_mesh.FaceMesh(
            static_image_mode=True,
            max_num_faces=1,
            refine_landmarks=False,
            min_detection_confidence=0.35,
        )

    # FaceMesh 实例内部有状态，FastAPI 的线程池会并发调用，必须串行化
    def detect(self, image, size):
        w, h = size
        rgb = np.ascontiguousarray(np.asarray(image.convert("RGB"), dtype=np.uint8))

        with self._lock:
            res = self._fm.process(rgb)

        if not res.multi_face_landmarks:
            raise RuntimeError("未检测到人脸（请使用正脸、无遮挡、清晰的照片）")

        lm = res.multi_face_landmarks[0].landmark
        pts = {k: (float(lm[i].x), float(lm[i].y)) for k, i in IDX.items()}

        top = pts["forehead_top"]
        chin = pts["chin_bottom"]
        span = abs(chin[1] - top[1]) or 0.25

        # 发际线：肤色连通域扫描为主，亮度骤降为中轴交叉校验。
        # 两者一致才采信；不一致或超解剖区间时退回经验外推。
        gray = np.asarray(image.convert("L"), dtype=np.float32)
        half_face_w = abs(pts["cheek_right"][0] - pts["cheek_left"][0]) * w
        y_hair, found = _find_hairline(
            gray,
            (top[0] * w, top[1] * h),
            (pts["brow_center"][0] * w, pts["brow_center"][1] * h),
            half_face_w,
        )
        # 解剖区间夹取：像素法可能被刘海、逆光或背景骗到，超界即视为无效。
        if found and y_hair is not None:
            lift = (top[1] * h - y_hair) / max(span * h, 1e-6)
            if not (HAIRLINE_MIN_LIFT <= lift <= HAIRLINE_MAX_LIFT):
                found, y_hair = False, None

        skin_scan = _scan_hairline_skin(
            image,
            pts["cheek_left"],
            pts["cheek_right"],
            pts["brow_center"],
            top,
            chin,
        )

        hairline_source = "extrapolated"
        hairline_shape = None
        if skin_scan is not None and skin_scan["reliable"]:
            y_skin = skin_scan["y"] * h
            lift = (top[1] * h - y_skin) / max(span * h, 1e-6)
            if not (HAIRLINE_MIN_LIFT <= lift <= HAIRLINE_MAX_LIFT):
                skin_scan = None
            elif found and y_hair is not None and abs(y_skin - y_hair) > HAIRLINE_AGREE * span * h:
                # 两条判据差距过大：放弃肤色扫描结果，后续优先采用有效的亮度检测结果。
                skin_scan = None

        if skin_scan is not None and skin_scan["reliable"]:
            pts["hairline"] = (top[0], float(skin_scan["y"]))
            hairline_source = "skin"
            hairline_shape = _hairline_shape(skin_scan["curve"], skin_scan["mad"])
        elif found and y_hair is not None:
            pts["hairline"] = (top[0], float(y_hair / h))
            hairline_source = "pixel"
        else:
            # 不推的话脸长会少约 10%，脸长宽比被系统性压低，脸型会偏向"短宽"。
            pts["hairline"] = (top[0], max(top[1] - span * HAIRLINE_LIFT, 0.0))

        # 发色采样点：再往上一段，确保落进头发而不是额头
        hair_hint = min(pts["hairline"][1], top[1])
        pts["hair_sample"] = (
            min(max(top[0], 0.0), 1.0),
            min(max(hair_hint - span * 0.045, 0.0), 1.0),
        )

        return FacePoints(
            pts=pts,
            source=self.name,
            size=size,
            meta={
                "confidence": 0.90,
                "note": "MediaPipe FaceMesh 468 点",
                # 发际线一旦由肤色扫描实测得出，就不再算近似锚点，
                # 依赖它的上庭比例与脸长宽比可信度会相应回升。
                "approx": [a for a in APPROX
                           if not (a == "hairline" and hairline_source == "skin")],
                "hairline_lift": HAIRLINE_LIFT,
                "hairline_source": hairline_source,
                "hairline_shape": hairline_shape,
                "hairline_curve": round(skin_scan["curve"], 4) if skin_scan else None,
                "hairline_confidence": (
                    0.9 if hairline_source == "skin"
                    else 0.55 if hairline_source == "pixel"
                    else 0.25
                ),
            },
        )

    def close(self):
        try:
            self._fm.close()
        except Exception:
            pass