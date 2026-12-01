"""照片可用性评估：清晰度、亮度、人脸占比、姿态。

这一层决定"能不能出报告"，是所有置信度的上游。
"""
from __future__ import annotations

import numpy as np
from PIL import Image

from .landmarks.base import FacePoints


def _laplacian_var(gray: np.ndarray) -> float:
    """4 邻域拉普拉斯响应的方差，作为清晰度代理指标。"""
    h, w = gray.shape
    if h < 3 or w < 3:
        return 0.0
    c = gray[1:-1, 1:-1]
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * c
    )
    return float(lap.var())


def bbox_of(fp: FacePoints):
    xs = [p[0] for p in fp.pts.values()]
    ys = [p[1] for p in fp.pts.values()]
    return min(xs), min(ys), max(xs), max(ys)


def assess(img: Image.Image, fp: FacePoints, roll_deg: float, yaw: float) -> dict:
    w, h = img.size
    gray = np.asarray(img.convert("L"), dtype=np.float64)

    sharp_raw = _laplacian_var(gray)
    # 归一化到长边 1000px 基准，减少分辨率对指标的影响
    scale = (max(w, h) / 1000.0) ** 2
    sharp = sharp_raw / max(scale, 1e-6)
    sharp_score = int(max(0, min(100, round(sharp / 8.0))))

    bright = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 128.0)

    # 锚点已归一化到 0~1，(x1-x0)*(y1-y0) 即人脸框占画面面积比
    x0, y0, x1, y1 = bbox_of(fp)
    face_ratio = float(max(0.0, x1 - x0) * max(0.0, y1 - y0))

    issues = []
    if sharp_score < 55:
        issues.append("清晰度可以再提升")
    if not (0.30 <= bright <= 0.80):
        issues.append("光线可以更均匀")
    if face_ratio < 0.10:
        issues.append("人像可以再靠近一些")
    if abs(roll_deg) > 8:
        issues.append("头部略有倾斜")
    if abs(yaw) > 0.08:
        issues.append("面部略有侧转")

    usable = len(issues) == 0

    return {
        "usable": usable,
        "needs_retake": not usable,
        "sharpness": sharp_score,
        "sharpness_raw": round(sharp_raw, 2),
        "brightness": round(bright, 3),
        "contrast": round(contrast, 3),
        "face_ratio": round(face_ratio, 4),
        "roll": round(roll_deg, 2),
        "yaw": round(yaw, 4),
        "pose_ok": abs(roll_deg) <= 8 and abs(yaw) <= 0.08,
        "issues": issues,
        "summary": "可用" if usable else "建议补拍一张",
    }


# ---------------------------------------------------------------- 遮挡检测
# MediaPipe 只要检出"像脸"的区域，就会按标准人脸布局补出眼睛、眉毛，
# 并不判断该处是否真被遮挡。贴纸、口罩、手挡脸都会因此产出看似正常的
# 五官数据。这里按区域看"像素是否像皮肤"来识别遮挡，而不是依赖模型。

SKIN_MAX_CHROMA = 45        # LAB 色度上限：再高更像印刷色/彩妆/图案
SKIN_DARK_LUMA = 70         # 暗于该值主要出现在眉毛、睫毛、头发、阴影

# 阈值来自实测：正常正脸 0.85~0.99，明显侧脸约 0.72~0.74，
# 贴纸/口罩遮挡 0.23~0.26。取 0.55 既避开侧脸，也远离遮挡区间。
OCCLUDE_SKIN_MIN_EYE = 0.55     # 眼周皮肤占比下限
OCCLUDE_SKIN_MIN_BROW = 0.55    # 眉区皮肤占比下限
OCCLUDE_SKIN_MIN_FOREHEAD = 0.50


def _lab_chroma(rgb: np.ndarray) -> np.ndarray:
    c = rgb.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = (c @ m.T) / np.array([0.95047, 1.0, 1.08883])
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d ** 2) + 4 / 29)
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.hypot(a, b)


def _skin_like_ratio(patch: np.ndarray) -> float:
    """一块区域里"像皮肤"的像素占比。

    皮肤判据刻意宽松（红通道不低、不过饱和、不太暗），目的是把
    "贴纸/口罩/图案"排除掉，而不是精确分割肤色。
    """
    if patch.size == 0:
        return 0.0
    f = patch.astype(np.float32)
    r, g, b = f[:, :, 0], f[:, :, 1], f[:, :, 2]
    luma = 0.299 * r + 0.587 * g + 0.114 * b
    chroma = _lab_chroma(f)
    skin = (
        (r > 70) & (r >= g) & (g >= b - 12)
        & (chroma < SKIN_MAX_CHROMA)
        & (luma > SKIN_DARK_LUMA)
    )
    return float(skin.mean())


def _region(img, fp: FacePoints, keys, pad_ratio: float) -> np.ndarray:
    """按若干锚点的包围盒取一块区域（按脸宽留边）。"""
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    xs = [fp.x(k) * w for k in keys if fp.has(k)]
    ys = [fp.y(k) * h for k in keys if fp.has(k)]
    if not xs or not ys:
        return arr[0:0, 0:0]
    face_w = max((fp.x("cheek_right") - fp.x("cheek_left")) * w, 1.0)
    pad = int(face_w * pad_ratio)
    x0 = max(int(min(xs)) - pad, 0)
    x1 = min(int(max(xs)) + pad, w)
    y0 = max(int(min(ys)) - pad, 0)
    y1 = min(int(max(ys)) + pad, h)
    if x1 <= x0 or y1 <= y0:
        return arr[0:0, 0:0]
    return arr[y0:y1, x0:x1]


def detect_occlusion(img: Image.Image, fp: FacePoints) -> dict:
    """检查眼周、眉区、额头是否被大面积遮挡。

    返回各区域皮肤占比与是否遮挡。判定只用于"降级提示"，
    不删除数据——避免在化妆、强光等场景下误杀正常照片。
    """
    eyes = _skin_like_ratio(_region(
        img, fp, ["eye_l_inner", "eye_l_outer", "eye_r_inner", "eye_r_outer"], 0.06))
    brows = _skin_like_ratio(_region(
        img, fp, ["brow_l_inner", "brow_l_tail", "brow_r_inner", "brow_r_tail"], 0.05))
    forehead = _skin_like_ratio(_region(
        img, fp, ["forehead_left", "forehead_right", "brow_center"], 0.05))

    occluded = []
    if eyes < OCCLUDE_SKIN_MIN_EYE:
        occluded.append("眼部区域被遮挡")
    if brows < OCCLUDE_SKIN_MIN_BROW:
        occluded.append("眉部区域被遮挡")
    if forehead < OCCLUDE_SKIN_MIN_FOREHEAD:
        occluded.append("额头区域被遮挡")

    return {
        "eyes_skin_ratio": round(eyes, 3),
        "brows_skin_ratio": round(brows, 3),
        "forehead_skin_ratio": round(forehead, 3),
        "eye_area_occluded": eyes < OCCLUDE_SKIN_MIN_EYE,
        "brow_area_occluded": brows < OCCLUDE_SKIN_MIN_BROW,
        "forehead_occluded": forehead < OCCLUDE_SKIN_MIN_FOREHEAD,
        "occluded_regions": occluded,
        "occluded": bool(occluded),
    }


def quality_factor(quality: dict) -> float:
    """把质量折成 0~1 系数，用于压低下游置信度。"""
    f = 1.0
    s = quality.get("sharpness", 100)
    if s < 55:
        f *= 0.55
    elif s < 70:
        f *= 0.80
    if not (0.30 <= quality.get("brightness", 0.5) <= 0.80):
        f *= 0.75
    if quality.get("face_ratio", 1.0) < 0.10:
        f *= 0.60
    if abs(quality.get("roll", 0)) > 8:
        f *= 0.70
    if abs(quality.get("yaw", 0)) > 0.08:
        f *= 0.75
    return max(0.15, min(1.0, f))
