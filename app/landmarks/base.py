"""语义关键点容器。

几何计算只依赖语义锚点，不直接依赖某个模型的关键点索引，
这样换模型（MediaPipe / InsightFace / mock）时无需改动测量代码。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

Point = Tuple[float, float]

# 所有锚点名称，供校验与模板使用
ANCHORS = (
    "forehead_top", "hairline", "forehead_left", "forehead_right", "head_left", "head_right",
    "brow_left", "brow_right", "brow_center", "brow_l_inner", "brow_r_inner",
    "brow_l_peak", "brow_l_tail", "brow_r_peak", "brow_r_tail",
    "eye_l_outer", "eye_l_inner", "eye_l_top", "eye_l_bottom",
    "eye_r_outer", "eye_r_inner", "eye_r_top", "eye_r_bottom",
    "nose_root", "nose_tip", "nose_bottom", "nose_left", "nose_right",
    "mouth_left", "mouth_right", "lip_top", "lip_bottom", "lip_center",
    "cheek_left", "cheek_right", "face_axis",
    "skin_forehead", "skin_cheek_left", "skin_cheek_right", "hair_sample",
    "jaw_left", "jaw_right", "chin_left", "chin_right", "chin_bottom",
)


@dataclass
class FacePoints:
    """归一化坐标（0~1，左上为原点）。"""

    pts: Dict[str, Point]
    source: str = "mock"
    size: Tuple[int, int] = (0, 0)
    meta: dict = field(default_factory=dict)

    def __getitem__(self, key: str) -> Point:
        return self.pts[key]

    def x(self, key: str) -> float:
        return self.pts[key][0]

    def y(self, key: str) -> float:
        return self.pts[key][1]

    def has(self, key: str) -> bool:
        return key in self.pts

    def missing(self):
        return [k for k in ANCHORS if k not in self.pts]

    def pixel(self, key: str) -> Tuple[int, int]:
        w, h = self.size
        x, y = self.pts[key]
        return int(round(x * w)), int(round(y * h))
