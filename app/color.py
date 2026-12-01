"""颜色采样：白平衡 → 区域取样 → LAB 统计 → 冷暖/明度/饱和度分档。"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw

from .landmarks.base import FacePoints


# ---------------------------------------------------------------- 白平衡


def gray_world(img: Image.Image) -> Tuple[Image.Image, Tuple[float, float, float]]:
    """灰世界白平衡。返回校正图与增益，便于在报告中披露。"""
    arr = np.asarray(img.convert("RGB"), dtype=np.float32)
    means = arr.reshape(-1, 3).mean(axis=0)
    target = means.mean()
    gains = tuple(float(target / max(m, 1e-6)) for m in means)
    out = np.clip(arr * np.array(gains, dtype=np.float32), 0, 255).astype(np.uint8)
    return Image.fromarray(out, "RGB"), gains


# ---------------------------------------------------------------- 区域


def _ellipse_mask(shape, center, radii) -> np.ndarray:
    h, w = shape[:2]
    yy, xx = np.ogrid[:h, :w]
    cx, cy = center
    rx, ry = radii
    return ((xx - cx) / max(rx, 1e-6)) ** 2 + ((yy - cy) / max(ry, 1e-6)) ** 2 <= 1.0


def _avoid_mask(shape, fp: FacePoints, keys: List[str], grow: float) -> np.ndarray:
    """在眼睛/嘴唇等区域挖洞，避免把五官颜色算进肤色。"""
    h, w = shape[:2]
    m = np.zeros((h, w), dtype=bool)
    for k in keys:
        if not fp.has(k):
            continue
        x, y = fp.pixel(k)
        r = max(int(0.018 * w * grow), 3)
        m |= _ellipse_mask(shape, (x, y), (r, r)).astype(bool)
    return m


@dataclass
class Sample:
    name: str
    hex: str
    rgb: Tuple[int, int, int]
    lab: Tuple[float, float, float]
    pixels: int


def _to_lab(rgb_arr: np.ndarray) -> np.ndarray:
    """sRGB(0~255) → CIE LAB（D65），用纯 numpy 实现，避免额外依赖。"""
    c = rgb_arr.astype(np.float64) / 255.0
    c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m = np.array([
        [0.4124564, 0.3575761, 0.1804375],
        [0.2126729, 0.7151522, 0.0721750],
        [0.0193339, 0.1191920, 0.9503041],
    ])
    xyz = c @ m.T
    white = np.array([0.95047, 1.00000, 1.08883])
    xyz = xyz / white
    d = 6 / 29
    f = np.where(xyz > d ** 3, np.cbrt(xyz), xyz / (3 * d ** 2) + 4 / 29)
    L = 116 * f[..., 1] - 16
    a = 500 * (f[..., 0] - f[..., 1])
    b = 200 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def _median_hex(rgb_arr: np.ndarray) -> Tuple[str, Tuple[int, int, int]]:
    med = np.median(rgb_arr, axis=0).round().astype(int)
    r, g, b = (int(v) for v in med)
    return "#{:02X}{:02X}{:02X}".format(r, g, b), (r, g, b)


def sample_region(img: Image.Image, fp: FacePoints, name: str,
                  anchor: str, radius_ratio: float = 0.06,
                  avoid: List[str] | None = None) -> Sample | None:
    if not fp.has(anchor):
        return None
    arr = np.asarray(img.convert("RGB"))
    h, w = arr.shape[:2]
    cx, cy = fp.pixel(anchor)
    rr = max(int(radius_ratio * min(w, h)), 4)
    mask = _ellipse_mask(arr.shape, (cx, cy), (rr, rr * 0.8))
    if avoid:
        mask &= ~_avoid_mask(arr.shape, fp, avoid, grow=1.0)
    px = arr[mask]
    if px.shape[0] < 20:
        return None
    lab = _to_lab(px.reshape(-1, 3)).reshape(-1, 3)
    # 去掉高光与阴影：L 取 25%~75% 分位
    lo, hi = np.percentile(lab[:, 0], [25, 75])
    keep = (lab[:, 0] >= lo) & (lab[:, 0] <= hi)
    if keep.sum() < 10:
        keep = np.ones(lab.shape[0], dtype=bool)
    px_k = px[keep]
    hexv, rgb = _median_hex(px_k)
    L, a, b = np.median(lab[keep], axis=0)
    return Sample(name=name, hex=hexv, rgb=rgb, lab=(float(L), float(a), float(b)),
                  pixels=int(keep.sum()))


def analyze_color(img: Image.Image, fp: FacePoints) -> Dict:
    """肤色 + 发色采样与分档。"""
    avoid = ["eye_l_inner", "eye_l_outer", "eye_r_inner", "eye_r_outer",
             "lip_center", "brow_left", "brow_right"]
    # 采样点必须落在可见皮肤上；退化为面部轮廓点时半径要收小，
    # 否则椭圆一半会盖到背景，median 直接取到环境色。
    skin_regions = [
        ("额部取色区", "skin_forehead", 0.032),
        ("左侧面颊取色区", "skin_cheek_left", 0.032),
        ("右侧面颊取色区", "skin_cheek_right", 0.032),
    ]
    samples: List[Sample] = []
    rejected: List[str] = []
    for label, anchor, r in skin_regions:
        s = sample_region(img, fp, label, anchor, r, avoid)
        if not s:
            continue
        # 取样点可能落在贴纸、口罩、刘海或背景上。肤色在 LAB 里有明确区间：
        # 色度太低是灰/白（背景、金属），b* 过负是蓝绿（贴纸、衣物）。
        # chroma 下限 6 用来排除灰墙、白墙、金属背景：这类区域几乎无色度，
        # 混进中位数会把肤色拉成灰绿。真实肤色（含很白的冷调肤色）都高于 6。
        chroma = math.hypot(s.lab[1], s.lab[2])
        if chroma < 6 or chroma > 48 or s.lab[2] < -14 or s.lab[2] > 42 or s.lab[0] < 20:
            rejected.append(s.name)
            continue
        samples.append(s)

    # 发色采样点必须在发际线之上；用 head_left 会落到耳侧背景
    hair_anchor = "hair_sample" if fp.has("hair_sample") else "forehead_top"
    hair = sample_region(img, fp, "头发取色区", hair_anchor, 0.030)
    # 头发区域若通过了"皮肤判据"，说明取到的其实是额头或浅色背景。
    if hair is not None and _looks_like_skin(hair):
        hair = None

    if not samples:
        return {"available": False, "reason": "取色区域被遮挡，未能取到肤色"}

    labs = np.array([s.lab for s in samples], dtype=np.float64)
    L, a, b = np.median(labs, axis=0)
    # 代表色取有效样本的 RGB 中位数，不能直接拿第一个样本：
    # 额部取样点最容易被刘海/贴纸盖住。
    med_hex, med_rgb = _median_hex(
        np.array([s.rgb for s in samples], dtype=np.float64))
    chroma = math.hypot(a, b)

    # 冷暖：b* 主导，辅以 a*
    if b >= 14:
        tone = "偏暖"
    elif b <= 4:
        tone = "偏冷"
    else:
        tone = "接近中性"

    if L >= 68:
        light = "明亮"
    elif L >= 50:
        light = "自然"
    else:
        light = "深调"

    if chroma >= 24:
        sat = "鲜明"
    elif chroma >= 14:
        sat = "自然"
    else:
        sat = "柔和"

    # 对比度：皮肤 L 与眉眼区域 L 的差
    brow = sample_region(img, fp, "眉部取色区", "brow_left", 0.02)
    lip = sample_region(img, fp, "唇部取色区", "lip_center", 0.02)
    feats = [s.lab[0] for s in (brow, lip, hair) if s]
    contrast_l = float(abs(L - np.mean(feats))) if feats else 0.0
    if contrast_l >= 32:
        contrast = "鲜明"
    elif contrast_l >= 18:
        contrast = "适中"
    else:
        contrast = "柔和"

    def band_b(c: str, cuts: Tuple[int, int, int], labels: Tuple[str, str, str]) -> str:
        if c < cuts[0]:
            return labels[0]
        if c < cuts[1]:
            return labels[1]
        return labels[2]

    return {
        "available": True,
        "samples": [
            {"name": s.name, "hex": s.hex, "rgb": s.rgb, "lab": [round(v, 2) for v in s.lab]}
            for s in samples
        ],
        "hair": ({"hex": hair.hex, "rgb": hair.rgb, "lab": [round(v, 2) for v in hair.lab]}
                 if hair else None),
        "skin": {"hex": med_hex, "rgb": med_rgb, "L": round(L, 2), "a": round(a, 2),
                 "b": round(b, 2), "chroma": round(chroma, 2)},
        "samples_rejected": rejected,
        "tone": tone, "lightness": light, "saturation": sat, "contrast": contrast,
        "contrast_l": round(contrast_l, 2),
        "hair_tone": band_b(b, (6, 16), ("偏冷", "中性", "偏暖")) if hair else "暂未获取",
    }


# 头发/背景判据：这两个条件同时成立就更像皮肤或浅色织物，而不是头发。
def _looks_like_skin(sample: Sample) -> bool:
    """判断一个取样块是否其实取到了皮肤或浅色背景。

    深色头发色度低但亮度也低；浅色织物亮度高但几乎无色度。
    这里用"亮度接近肤色 + 色度落在肤色区间"排除后两者。
    """
    L, a, b = sample.lab
    chroma = math.hypot(a, b)
    return L > 55 and 8 <= chroma <= 40 and -8 <= b <= 32


def palette(tone: str, contrast: str) -> Dict[str, List[str]]:
    """按冷暖与对比度给出配色建议（示意色名，不含色值）。"""
    if tone == "偏暖":
        good = ["暖米色", "陶土色", "橄榄绿", "焦糖棕", "砖红色", "暖灰褐"]
        bad = ["荧光粉", "冷紫色", "亮白色", "冰蓝色"]
    elif tone == "偏冷":
        good = ["雾霾蓝", "灰玫红", "冷灰褐", "藏青", "莓果色", "银灰"]
        bad = ["荧光橙", "暖姜黄", "土黄色", "荧光绿"]
    else:
        good = ["燕麦色", "雾灰", "鼠尾草绿", "灰蓝", "豆沙色", "驼色"]
        bad = ["荧光色", "纯黑配亮白", "高饱和正红", "亮紫色"]
    if contrast == "高对比":
        good = good[:4] + good[4:]
    return {"good": good, "avoid": bad}
