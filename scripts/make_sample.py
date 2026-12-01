"""生成与 mock 检测器几何一致的演示图。

mock 假设脸长占画面 62%、长宽比 1.216、垂直居中；这里按同一套
常量画一张"合成人脸"，用于演示与端到端验证。

用法：python -m scripts.make_sample out.jpg
"""
from __future__ import annotations

import sys

from PIL import Image, ImageDraw

from app.landmarks import mock


def draw_face(size=(900, 1200)) -> Image.Image:
    w, h = size
    img = Image.new("RGB", size, (247, 245, 241))
    d = ImageDraw.Draw(img)

    face_len = mock.FACE_LEN_RATIO * h
    face_w = face_len / mock.FACE_WH
    cx = w / 2
    top = h * (0.5 - mock.FACE_LEN_RATIO / 2)
    left = cx - face_w / 2

    def px(nx, ny):
        return (left + nx * face_w, top + ny * face_len)

    # 头发：比脸略大的一圈，覆盖发际线以上
    d.ellipse(
        [left - face_w * 0.10, top - face_len * 0.16,
         left + face_w * 1.10, top + face_len * 1.02],
        fill=(34, 28, 25),
    )
    # 脸
    d.ellipse([left, top, left + face_w, top + face_len], fill=(206, 176, 158))

    skin = (198, 166, 148)
    # 眉
    for side in (-1, 1):
        x0, y0 = px(0.5 + side * 0.135, 0.318)
        x1, y1 = px(0.5 + side * 0.300, 0.330)
        d.line([x0, y0, x1, y1], fill=(52, 42, 36), width=8)
    # 眼
    for side in (-1, 1):
        x0, y0 = px(0.5 + side * 0.430, 0.380)
        x1, y1 = px(0.5 + side * 0.135, 0.380)
        d.ellipse([min(x0, x1), y0 - face_len * 0.020,
                   max(x0, x1), y0 + face_len * 0.020], fill=(58, 48, 44))
    # 鼻
    d.polygon([px(0.5, 0.455), px(0.5 - 0.03, 0.640), px(0.5 + 0.03, 0.640)], fill=skin)
    # 唇
    x0, y0 = px(0.5 - 0.164, 0.855)
    x1, y1 = px(0.5 + 0.164, 0.855)
    d.ellipse([x0, y0 - face_len * 0.022, x1, y1 + face_len * 0.022], fill=(158, 98, 96))
    return img


def main() -> int:
    out = sys.argv[1] if len(sys.argv) > 1 else "sample.jpg"
    draw_face().save(out, quality=93)
    print("saved", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
