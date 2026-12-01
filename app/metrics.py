"""指标注册表 + 几何测量。

设计要点：
1. 所有长度都归一化成无量纲比例，避免分辨率影响结果；
2. 每个指标是纯函数，输入 FacePoints，输出数值；
3. 分档阈值写在 SPEC 里，报告文案从 template 取，新增指标只改这里。
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from .landmarks.base import FacePoints

# ---------------------------------------------------------------- 基础几何


def _d(a: Tuple[float, float], b: Tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _mid(a, b):
    return ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)


def _angle(a, b, c) -> float:
    """b 处的夹角（度）。"""
    v1 = (a[0] - b[0], a[1] - b[1])
    v2 = (c[0] - b[0], c[1] - b[1])
    n1 = math.hypot(*v1) or 1e-9
    n2 = math.hypot(*v2) or 1e-9
    cos = max(-1.0, min(1.0, (v1[0] * v2[0] + v1[1] * v2[1]) / (n1 * n2)))
    return math.degrees(math.acos(cos))


def _tilt_deg(inner, outer) -> float:
    """内点→外点的连线相对水平线倾角（度）。

    取 dx 的绝对值，使左右两侧同向可比；图像 y 轴向下，
    故用 -dy 让"外端更高"为正（上扬）。两端近似垂直时返回 0。
    """
    dx = abs(outer[0] - inner[0])
    dy = outer[1] - inner[1]
    if dx < 1e-12:
        return 0.0
    return math.degrees(math.atan2(-dy, dx))


class Geom:
    """把锚点换算成一组稳定基准量，供各指标复用。

    归一化坐标中 x 除以宽、y 除以高，两者单位不同。这里统一乘上
    宽高比把 x 拉回与 y 相同的物理尺度，否则非正方形图片的长宽比
    会直接被放大到测量结果里。
    """

    def __init__(self, fp: FacePoints):
        self.fp = fp
        w, h = fp.size
        k = (w / h) if (w and h) else 1.0
        p = {name: (x * k, y) for name, (x, y) in fp.pts.items()}
        self.k = k

        # 旋转归一化：自拍里歪头很常见（本例 12.6°），歪头会让"纵向长度"
        # 被低估、"横向宽度"被高估。这里按双眼连线把整张脸转正，
        # 之后所有纵向/横向测量才可比。
        self.roll = self._estimate_roll(p)
        if abs(self.roll) > 0.5:
            p = self._rotate(p, -math.radians(self.roll))
        self.p = p
        # 宽度一律用两点欧氏距离，而不是 x 坐标差。歪头时左右对称点的
        # 连线是斜的，只看 x 差会把宽度系统性低估（实测 12° 倾斜约差 12%）。
        # 距离在旋转下不变，才是"横向尺寸"的正确度量。
        self.face_len = abs(p["chin_bottom"][1] - p["hairline"][1])
        self.face_w = _d(p["cheek_left"], p["cheek_right"])
        self.jaw_w = _d(p["jaw_left"], p["jaw_right"])
        self.temple_w = _d(p["head_left"], p["head_right"])
        self.brow_w = _d(p["brow_left"], p["brow_right"])
        self.forehead_w = _d(p["forehead_left"], p["forehead_right"])
        self.eye_w = (_d(p["eye_l_outer"], p["eye_l_inner"]) + _d(p["eye_r_outer"], p["eye_r_inner"])) / 2
        self.eye_h = (_d(p["eye_l_top"], p["eye_l_bottom"]) + _d(p["eye_r_top"], p["eye_r_bottom"])) / 2
        self.inter_eye = _d(p["eye_l_inner"], p["eye_r_inner"])
        self.nose_w = _d(p["nose_left"], p["nose_right"])
        self.nose_len = abs(p["nose_bottom"][1] - p["nose_root"][1])
        self.mouth_w = _d(p["mouth_left"], p["mouth_right"])
        self.lip_h = abs(p["lip_bottom"][1] - p["lip_top"][1])
        self.chin_w = _d(p["chin_left"], p["chin_right"])
        self.chin_len = abs(p["chin_bottom"][1] - p["lip_bottom"][1])
        self.p = p

    # ---- 旋转与工具 ----
    @staticmethod
    def _estimate_roll(p) -> float:
        """用两眼内→外角点连线估计头部滚转（度）。正值表示向右倾。"""
        try:
            ax = (p["eye_l_inner"][0] + p["eye_l_outer"][0]) / 2
            ay = (p["eye_l_inner"][1] + p["eye_l_outer"][1]) / 2
            bx = (p["eye_r_inner"][0] + p["eye_r_outer"][0]) / 2
            by = (p["eye_r_inner"][1] + p["eye_r_outer"][1]) / 2
        except KeyError:
            return 0.0
        if abs(bx - ax) < 1e-9:
            return 0.0
        return math.degrees(math.atan2(by - ay, bx - ax))

    def _rotate(self, p, theta: float):
        """绕面部中心旋转所有点。"""
        cx = sum(v[0] for v in p.values()) / len(p)
        cy = sum(v[1] for v in p.values()) / len(p)
        cos_t, sin_t = math.cos(theta), math.sin(theta)
        out = {}
        for name, (x, y) in p.items():
            dx, dy = x - cx, y - cy
            out[name] = (cx + dx * cos_t - dy * sin_t,
                         cy + dx * sin_t + dy * cos_t)
        return out

    # ---- 统一使用等比坐标访问，避免 x/y 单位不一致 ----
    def pt(self, key):
        return self.p[key]

    def x(self, key) -> float:
        return self.p[key][0]

    def y(self, key) -> float:
        return self.p[key][1]


# ---------------------------------------------------------------- 分档


@dataclass
class Band:
    label: str
    lt: Optional[float] = None      # 上界（不含）
    gt: Optional[float] = None      # 下界（含）

    def hit(self, v: float) -> bool:
        if self.lt is not None and not v < self.lt:
            return False
        if self.gt is not None and not v >= self.gt:
            return False
        return True


def pick_band(value: float, bands: Sequence[Band]) -> str:
    for b in bands:
        if b.hit(value):
            return b.label
    return bands[-1].label if bands else ""


@dataclass
class MetricSpec:
    id: str
    no: str
    group: str
    name: str
    kind: str                      # numeric | category | qualitative
    unit: str = ""
    fmt: str = "{:.1f}"
    formula: Callable[[Geom], float] = None
    bands: List[Band] = field(default_factory=list)
    # 定性项：由规则直接判定（无模型时的兜底），返回 (label, reason)
    rule: Optional[Callable[[Geom], Tuple[str, str]]] = None
    base_conf: float = 0.9
    needs: Tuple[str, ...] = ()
    explain: str = ""


def _pct(v):
    return v * 100


C = {}
C["face_ratio"] = MetricSpec(
    id="face_ratio", no="02", group="五官 / 脸型", name="脸长宽比",
    kind="numeric", formula=lambda g: g.face_len / max(g.face_w, 1e-9),
    fmt="{:.3f}",
    bands=[Band("紧凑", lt=1.30), Band("均衡", lt=1.50), Band("修长")],
    explain="脸长与脸宽的比值，只描述照片中的纵横关系。",
)
C["forehead_ratio"] = MetricSpec(
    id="forehead_ratio", no="03", group="五官 / 脸型", name="额头相对颧宽",
    kind="numeric", unit="%", formula=lambda g: _pct(g.forehead_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("偏纤细", lt=78), Band("接近", lt=92), Band("偏舒展")],
    explain="额部取点宽度占颧部宽度的比例。",
)
C["jaw_ratio"] = MetricSpec(
    id="jaw_ratio", no="04", group="五官 / 脸型", name="下颌相对颧宽",
    kind="numeric", unit="%", formula=lambda g: _pct(g.jaw_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("收窄", lt=82), Band("接近", lt=92), Band("饱满")],
    explain="下颌取点宽度占颧部宽度的比例，越小说明下段越收。",
)
C["symmetry"] = MetricSpec(
    id="symmetry", no="05", group="五官 / 脸型", name="面部左右对称",
    kind="numeric", unit="%", formula=lambda g: _symmetry(g), fmt="{:.1f}",
    bands=[Band("略有差异", lt=80), Band("接近均衡", lt=90), Band("均衡")],
    explain="左右对应锚点到中轴距离的接近程度，姿态与表情也会影响。",
)
C["upper_third"] = MetricSpec(
    id="upper_third", no="06", group="五官 / 三庭", name="上庭比例",
    kind="numeric", unit="%",
    formula=lambda g: _pct((g.y("brow_center") - g.y("hairline")) / max(g.face_len, 1e-9)),
    fmt="{:.0f}",
    bands=[Band("紧凑", lt=31), Band("均衡", lt=38), Band("舒展")],
    explain="发际线到眉间的纵向区段占三庭总长的比例。",
    # 发际线可能是实测、也可能只是经验外推：这里取中间值，
    # 外推时由 analysis 的近似锚点惩罚继续压低。
    base_conf=0.78,
)
C["middle_third"] = MetricSpec(
    id="middle_third", no="07", group="五官 / 三庭", name="中庭比例",
    kind="numeric", unit="%",
    formula=lambda g: _pct((g.y("nose_bottom") - g.y("brow_center")) / max(g.face_len, 1e-9)),
    fmt="{:.0f}",
    bands=[Band("紧凑", lt=31), Band("均衡", lt=38), Band("舒展")],
    explain="眉间到鼻底的纵向区段占三庭总长的比例。",
)
C["lower_third"] = MetricSpec(
    id="lower_third", no="08", group="五官 / 三庭", name="下庭比例",
    kind="numeric", unit="%",
    formula=lambda g: _pct((g.y("chin_bottom") - g.y("nose_bottom")) / max(g.face_len, 1e-9)),
    fmt="{:.0f}",
    bands=[Band("紧凑", lt=31), Band("均衡", lt=38), Band("舒展")],
    explain="鼻底到下巴底部的纵向区段占三庭总长的比例。",
)
C["eye_ratio"] = MetricSpec(
    id="eye_ratio", no="10", group="五官 / 眼睛", name="眼睛大小",
    kind="numeric", unit="%", formula=lambda g: _pct(g.eye_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("精巧", lt=16), Band("适中", lt=22), Band("醒目")],
    explain="平均单眼宽度占脸宽的比例，不涉及眼球大小。",
)
C["eye_aspect"] = MetricSpec(
    id="eye_aspect", no="11", group="五官 / 眼睛", name="眼睛长宽形态",
    kind="numeric", formula=lambda g: g.eye_h / max(g.eye_w, 1e-9), fmt="{:.3f}",
    bands=[Band("细长", lt=0.28), Band("均衡", lt=0.38), Band("圆润")],
    explain="可见眼裂高度除以宽度，越小越细长。",
)
C["eye_tilt"] = MetricSpec(
    id="eye_tilt", no="12", group="五官 / 眼睛", name="眼角走势",
    kind="numeric", unit="°",
    formula=lambda g: (_tilt_deg(g.pt("eye_l_inner"), g.pt("eye_l_outer")) + _tilt_deg(g.pt("eye_r_inner"), g.pt("eye_r_outer"))) / 2,
    fmt="{:+.1f}",
    bands=[Band("平缓", lt=-4), Band("平直", lt=4), Band("上扬")],
    explain="外眼角相对内眼角的垂直位置，用倾角描述走势。",
)
C["eye_gap"] = MetricSpec(
    id="eye_gap", no="14", group="五官 / 眼睛", name="眼间距",
    kind="numeric", formula=lambda g: g.inter_eye / max(g.eye_w, 1e-9), fmt="{:.2f}",
    bands=[Band("紧凑", lt=1.05), Band("适中", lt=1.45), Band("舒展")],
    explain="两眼内眼角距离与平均单眼宽度的比值。",
)
C["brow_gap"] = MetricSpec(
    id="brow_gap", no="16", group="五官 / 眉毛", name="眉间距",
    kind="numeric", formula=lambda g: _d(g.pt("brow_l_inner"), g.pt("brow_r_inner")) / max(g.eye_w, 1e-9),
    fmt="{:.2f}",
    bands=[Band("紧凑", lt=0.95), Band("适中", lt=1.5), Band("舒展")],
    explain="两侧内眉点距离与平均眼宽的比值。",
)
C["brow_slope"] = MetricSpec(
    id="brow_slope", no="17", group="五官 / 眉毛", name="眉毛走势",
    kind="numeric", unit="°",
    formula=lambda g: (_tilt_deg(g.pt("brow_l_inner"), g.pt("brow_l_tail")) + _tilt_deg(g.pt("brow_r_inner"), g.pt("brow_r_tail"))) / 2,
    fmt="{:+.1f}",
    bands=[Band("眉尾平缓", lt=-4), Band("自然", lt=4), Band("眉尾上扬")],
    explain="眉头到眉尾连线的倾斜方向。",
)
C["brow_curve"] = MetricSpec(
    id="brow_curve", no="18", group="五官 / 眉毛", name="眉毛弯曲度",
    kind="numeric", formula=lambda g: _brow_curve(g), fmt="{:.3f}",
    bands=[Band("平直", lt=0.10), Band("弧度适中", lt=0.18), Band("弧度清晰")],
    explain="眉峰偏离眉头眉尾连线的程度，相对眉长归一化。",
)
C["nose_width"] = MetricSpec(
    id="nose_width", no="20", group="五官 / 鼻子", name="鼻翼宽度",
    kind="numeric", unit="%", formula=lambda g: _pct(g.nose_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("纤细", lt=20), Band("适中", lt=27), Band("舒展")],
    explain="两侧鼻翼间距占脸宽的比例。",
)
C["nose_len"] = MetricSpec(
    id="nose_len", no="21", group="五官 / 鼻子", name="鼻部可见长度",
    kind="numeric", unit="%", formula=lambda g: _pct(g.nose_len / max(g.face_len, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("精巧", lt=22), Band("适中", lt=31), Band("修长")],
    explain="鼻根到鼻底的可见距离占脸长的比例。",
)
C["nose_aspect"] = MetricSpec(
    id="nose_aspect", no="22", group="五官 / 鼻子", name="鼻部宽长比",
    kind="numeric", formula=lambda g: g.nose_w / max(g.nose_len, 1e-9), fmt="{:.3f}",
    bands=[Band("修长", lt=0.60), Band("均衡", lt=0.80), Band("圆润")],
    explain="鼻翼宽除以鼻长。",
)
C["mouth_width"] = MetricSpec(
    id="mouth_width", no="24", group="五官 / 嘴唇", name="嘴部宽度",
    kind="numeric", unit="%", formula=lambda g: _pct(g.mouth_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("精巧", lt=28), Band("适中", lt=38), Band("舒展")],
    explain="左右嘴角距离占脸宽的比例。",
)
C["lip_thick"] = MetricSpec(
    id="lip_thick", no="25", group="五官 / 嘴唇", name="唇部厚度",
    kind="numeric", formula=lambda g: g.lip_h / max(g.mouth_w, 1e-9), fmt="{:.3f}",
    bands=[Band("轻盈", lt=0.26), Band("适中", lt=0.38), Band("饱满")],
    explain="上下唇总高度与嘴宽的比值。",
)
C["lip_ratio"] = MetricSpec(
    id="lip_ratio", no="26", group="五官 / 嘴唇", name="上下唇比例",
    kind="numeric",
    formula=lambda g: abs(g.y("lip_center") - g.y("lip_top")) / max(abs(g.y("lip_bottom") - g.y("lip_center")), 1e-9),
    fmt="{:.3f}",
    bands=[Band("下唇饱满", lt=0.75), Band("均衡", lt=1.15), Band("上唇饱满")],
    explain="上唇可见高度除以下唇可见高度。",
)
C["mouth_tilt"] = MetricSpec(
    id="mouth_tilt", no="27", group="五官 / 嘴唇", name="嘴角走势",
    kind="numeric",
    formula=lambda g: ((g.y("mouth_left") + g.y("mouth_right")) / 2 - g.y("lip_center")) / max(g.mouth_w, 1e-9),
    fmt="{:+.3f}",
    bands=[Band("平缓", lt=-0.01), Band("平直", lt=0.01), Band("上扬")],
    explain="嘴角与唇中心的高低差，用嘴宽归一化。",
)
C["chin_ratio"] = MetricSpec(
    id="chin_ratio", no="29", group="五官 / 下颌", name="下巴相对颧宽",
    kind="numeric", unit="%", formula=lambda g: _pct(g.chin_w / max(g.face_w, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("收窄", lt=32), Band("适中", lt=46), Band("饱满")],
    explain="下巴两侧取点宽度占颧宽的比例。",
)
C["chin_len"] = MetricSpec(
    id="chin_len", no="30", group="五官 / 下颌", name="下巴长度",
    kind="numeric", unit="%", formula=lambda g: _pct(g.chin_len / max(g.face_len, 1e-9)),
    fmt="{:.1f}",
    bands=[Band("紧凑", lt=11), Band("适中", lt=17), Band("修长")],
    explain="下唇外缘到下巴底端距离占脸长的比例。",
)
C["chin_angle"] = MetricSpec(
    id="chin_angle", no="31", group="五官 / 下颌", name="下巴尖锐度",
    kind="numeric", unit="°",
    formula=lambda g: _angle(g.pt("chin_left"), g.pt("chin_bottom"), g.pt("chin_right")),
    fmt="{:.1f}",
    bands=[Band("收尖", lt=125), Band("适中", lt=150), Band("圆润")],
    explain="下巴底点与两侧轮廓点构成的夹角，越大越圆宽。",
)
C["jaw_angle"] = MetricSpec(
    id="jaw_angle", no="32", group="五官 / 下颌", name="下颌转折",
    kind="numeric", unit="°",
    formula=lambda g: (_angle(g.pt("cheek_left"), g.pt("jaw_left"), g.pt("chin_left")) + _angle(g.pt("cheek_right"), g.pt("jaw_right"), g.pt("chin_right"))) / 2,
    fmt="{:.1f}",
    bands=[Band("轮廓清晰", lt=135), Band("适中", lt=155), Band("线条柔和")],
    explain="左右下颌转折点的平均夹角。",
)
C["head_roll"] = MetricSpec(
    id="head_roll", no="33", group="五官 / 拍摄", name="头部左右倾斜",
    kind="numeric", unit="°",
    # 取 Geom 里在旋转归一化之前算好的 roll，否则转正后这一项永远是 0
    formula=lambda g: g.roll,
    fmt="{:+.1f}",
    bands=[Band("略向左倾", lt=-8), Band("轻微左倾", lt=-2.5), Band("端正", lt=2.5),
           Band("轻微右倾", lt=8), Band("略向右倾")],
    explain="双眼中心连线相对水平线的倾角，正值表示向右倾。",
)
C["head_yaw"] = MetricSpec(
    id="head_yaw", no="34", group="五官 / 拍摄", name="头部侧转",
    kind="numeric",
    formula=lambda g: (g.x("nose_tip") - g.x("face_axis")) / max(g.face_w, 1e-9),
    fmt="{:+.3f}",
    bands=[Band("略向左转", lt=-0.06), Band("正面稳定", lt=0.06), Band("略向右转")],
    explain="鼻尖相对面部中轴的横向偏移占脸宽的比例。",
)


def _symmetry(g: Geom) -> float:
    axis = (g.x("face_axis") + g.x("nose_tip")) / 2
    pairs = [
        ("eye_l_outer", "eye_r_outer"), ("eye_l_inner", "eye_r_inner"),
        ("mouth_left", "mouth_right"), ("jaw_left", "jaw_right"),
        ("brow_l_tail", "brow_r_tail"), ("cheek_left", "cheek_right"),
        ("chin_left", "chin_right"),
    ]
    errs = []
    for a, b in pairs:
        la = axis - g.x(a)
        rb = g.x(b) - axis
        errs.append(abs(la - rb) / max(g.face_w, 1e-9))
    return max(0.0, 1 - sum(errs) / len(errs)) * 100


def _brow_curve(g: Geom) -> float:
    vals = []
    for peak, inner, tail in (
        ("brow_l_peak", "brow_l_inner", "brow_l_tail"),
        ("brow_r_peak", "brow_r_inner", "brow_r_tail"),
    ):
        a, b, c = g.pt(inner), g.pt(peak), g.pt(tail)
        base = _d(a, c) or 1e-9
        # 点到直线距离
        num = abs((c[1] - a[1]) * b[0] - (c[0] - a[0]) * b[1] + c[0] * a[1] - c[1] * a[0])
        vals.append(num / base / base)
    return sum(vals) / len(vals)


SPECS: List[MetricSpec] = [
    C["face_ratio"], C["forehead_ratio"], C["jaw_ratio"], C["symmetry"],
    C["upper_third"], C["middle_third"], C["lower_third"],
    C["eye_ratio"], C["eye_aspect"], C["eye_tilt"], C["eye_gap"],
    C["brow_gap"], C["brow_slope"], C["brow_curve"],
    C["nose_width"], C["nose_len"], C["nose_aspect"],
    C["mouth_width"], C["lip_thick"], C["lip_ratio"], C["mouth_tilt"],
    C["chin_ratio"], C["chin_len"], C["chin_angle"], C["jaw_angle"],
    C["head_roll"], C["head_yaw"],
]
