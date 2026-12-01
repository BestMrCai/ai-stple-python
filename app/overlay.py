"""在原图上绘制锚点与测量线。

只绘制"有检测支持"的连线，避免出现看起来精确、实则推测的标注。
"""
from __future__ import annotations

from typing import List, Tuple

from PIL import Image, ImageDraw

from .landmarks.base import FacePoints

ACCENT = (232, 118, 74)
MUTED = (120, 132, 145)

# 连线白名单：两端都有可靠锚点才画
SEGMENTS: List[Tuple[str, str]] = [
    ("brow_left", "brow_right"),
    ("eye_l_inner", "eye_l_outer"),
    ("eye_r_inner", "eye_r_outer"),
    ("nose_left", "nose_right"),
    ("mouth_left", "mouth_right"),
    ("jaw_left", "jaw_right"),
    ("chin_left", "chin_right"),
    ("cheek_left", "cheek_right"),
]

VERTICALS = [("hairline", "brow_center"), ("brow_center", "nose_bottom"), ("nose_bottom", "chin_bottom")]


def draw(img: Image.Image, fp: FacePoints, max_side: int = 900) -> Image.Image:
    base = img.convert("RGB").copy()
    w, h = base.size
    if max(w, h) > max_side:
        r = max_side / max(w, h)
        base = base.resize((max(1, int(w * r)), max(1, int(h * r))), Image.LANCZOS)
    # 重新映射归一化坐标到缩放后尺寸
    scaled = FacePoints(pts=fp.pts, source=fp.source, size=base.size, meta=fp.meta)

    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    def px(key):
        return scaled.pixel(key)

    for a, b in SEGMENTS:
        if fp.has(a) and fp.has(b):
            d.line([px(a), px(b)], fill=ACCENT + (200,), width=2)

    for a, b in VERTICALS:
        if fp.has(a) and fp.has(b):
            pa, pb = px(a), px(b)
            x = (pa[0] + pb[0]) // 2
            d.line([(x, pa[1]), (x, pb[1])], fill=(255, 255, 255, 140), width=1)

    # 锚点
    for key in fp.pts:
        if key in ("face_axis",):
            continue
        x, y = px(key)
        d.ellipse([x - 2, y - 2, x + 2, y + 2], fill=ACCENT + (220,))

    out = Image.alpha_composite(base.convert("RGBA"), overlay).convert("RGB")
    return out


def draw_chip(img: Image.Image, text: str, pos: Tuple[int, int] = (14, 14)) -> Image.Image:
    """给标注图加一行说明，避免被误当作检测结果展示。"""
    base = img.convert("RGB").copy()
    d = ImageDraw.Draw(base)
    d.rectangle([pos[0] - 6, pos[1] - 4, pos[0] + 8 * len(text) + 10, pos[1] + 18], fill=(0, 0, 0))
    d.text((pos[0], pos[1] + 2), text, fill=(240, 240, 240))
    return base
