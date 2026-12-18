
"""照片可用性评估：清晰度、亮度、人脸占比、姿态。

质量分为硬性问题与软性问题：
- 硬性问题：严重遮挡，阻止后续设计。
- 软性问题：清晰度、亮度、人脸占比、姿态不理想，
  只降低下游置信度，不单独阻止设计。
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
        gray[:-2, 1:-1] + gray[2:, 1:-1]
        + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * c
    )
    return float(lap.var())


def bbox_of(fp: FacePoints):
    xs = [p[0] for p in fp.pts.values()]
    ys = [p[1] for p in fp.pts.values()]
    return min(xs), min(ys), max(xs), max(ys)

def _face_sharpness_gray(
    gray: np.ndarray,
    fp: FacePoints,
) -> tuple[float, int, int]:
    """截取人脸区域，返回清晰度原始值和 ROI 宽高。"""
    required = (
        "cheek_left",
        "cheek_right",
        "brow_center",
        "chin_bottom",
    )

    if not all(fp.has(k) for k in required):
        return _laplacian_var(gray), gray.shape[1], gray.shape[0]

    h, w = gray.shape

    face_left = fp.x("cheek_left") * w
    face_right = fp.x("cheek_right") * w
    brow_y = fp.y("brow_center") * h
    chin_y = fp.y("chin_bottom") * h

    face_width = face_right - face_left
    face_height = chin_y - brow_y

    if face_width <= 0 or face_height <= 0:
        return _laplacian_var(gray), w, h

    x_pad = face_width * 0.08
    y_top_pad = face_height * 0.12
    y_bottom_pad = face_height * 0.05

    x0 = max(0, int(face_left - x_pad))
    x1 = min(w, int(face_right + x_pad))
    y0 = max(0, int(brow_y - y_top_pad))
    y1 = min(h, int(chin_y + y_bottom_pad))

    face_gray = gray[y0:y1, x0:x1]

    roi_h, roi_w = face_gray.shape

    if roi_h < 3 or roi_w < 3:
        return _laplacian_var(gray), w, h

    return _laplacian_var(face_gray), roi_w, roi_h

def assess(img: Image.Image, fp: FacePoints, roll_deg: float, yaw: float) -> dict:
    w, h = img.size
    gray = np.asarray(img.convert("L"), dtype=np.float64)

    # 保留整张照片的清晰度指标
    sharp_full_raw = _laplacian_var(gray)

    # 获取人脸区域清晰度、ROI 宽度和高度
    sharp_raw, roi_w, roi_h = _face_sharpness_gray(gray, fp)

    # 暂时保留原有评分方式，不调整阈值
    scale = (max(w, h) / 1000.0) ** 2
    sharp = sharp_raw / max(scale, 1e-6)
    sharp_score = int(max(0, min(100, round(sharp / 8.0))))

    # 按人脸 ROI 尺寸归一化，仅用于观察和比较
    roi_scale = (max(roi_w, roi_h) / 1000.0) ** 2
    face_sharpness_normalized = sharp_raw / max(roi_scale, 1e-6)

    bright = float(gray.mean() / 255.0)
    contrast = float(gray.std() / 128.0)

    x0, y0, x1, y1 = bbox_of(fp)
    face_ratio = float(max(0.0, x1 - x0) * max(0.0, y1 - y0))

    # 软性问题：提示并降低置信度，不单独阻断设计。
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

    return {
        # assess 阶段不做硬性拦截，遮挡检测结果由 analyze 汇总。
        "usable": True,
        "needs_retake": False,
        "sharpness": sharp_score,
        "sharpness_raw": round(sharp_raw, 2),
        "sharpness_full_raw": round(sharp_full_raw, 2),
        "face_roi_width": roi_w,
        "face_roi_height": roi_h,
        "face_sharpness_normalized": round(face_sharpness_normalized, 2),
        "brightness": round(bright, 3),
        "contrast": round(contrast, 3),
        "face_ratio": round(face_ratio, 4),
        "roll": round(roll_deg, 2),
        "yaw": round(yaw, 4),
        "pose_ok": abs(roll_deg) <= 8 and abs(yaw) <= 0.08,
        "issues": issues,
        "summary": "可用" if not issues else "照片可以使用，部分质量指标有提升空间",
    }


# ---------------------------------------------------------------- 遮挡检测

SKIN_MAX_CHROMA = 45
SKIN_DARK_LUMA = 70

OCCLUDE_SKIN_MIN_EYE = 0.55
OCCLUDE_SKIN_MIN_BROW = 0.55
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
    """估算区域内类似皮肤的像素占比。"""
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
    """按关键点包围盒提取区域。"""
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
    """检查眼周、眉区、额头是否存在明显遮挡。"""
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
    """把软性质量问题折成 0~1 系数，用于压低下游置信度。"""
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
