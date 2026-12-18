"""编排层：检测 → 测量 → 分档 → 置信度 → 定性结论 → 建议。

对外只暴露 analyze(img) -> dict，模板与 API 都只依赖这个结构。
"""
from __future__ import annotations

import math
from typing import Dict, List

from PIL import Image

from . import color as colormod
from . import hair_density as hairdensity
from .config import resolve_mode
from .landmarks import get_detector
from .landmarks.base import FacePoints
from .metrics import SPECS, Band, Geom, MetricSpec, pick_band
from .quality import assess, detect_occlusion, quality_factor

CONF_LABEL = ((0.78, "高"), (0.52, "中"), (0.0, "低"))


def _conf_label(v: float) -> str:
    for cut, label in CONF_LABEL:
        if v >= cut:
            return label
    return "低"


def _fmt(spec: MetricSpec, value: float) -> str:
    try:
        return spec.fmt.format(value)
    except Exception:
        return f"{value:.2f}"


# ---------------------------------------------------------------- 定性判定


# 圆脸/方脸/鹅蛋脸的判别阈值（单位：占颧宽的百分比）。
# 圆脸的关键不是"脸短"，而是下颌不收窄、下巴不收尖。
# 只凭 ratio 偏短宽就判圆脸，会把下颌收窄的鹅蛋脸误判成圆脸。
# 阈值取自 MediaPipe 实测：下颌 74~83%，下巴 28~35%，下巴夹角 147~161°。
# 关键区分不是"脸短"，而是下颌有没有收窄、下巴有没有收尖：
# 收窄（下颌 <82%、下巴 <36%）的是鹅蛋脸，不收窄才是圆脸/方脸。
HEART_DIFF = 10.0     # 额部明显宽于下颌 → 心形
HEART_CHIN = 26.0     # 且下巴很窄
STRAIGHT_JAW = 86.0   # 下颌接近颧宽
SQUARE_CHIN = 38.0    # 下巴不收尖 → 方脸
ROUND_JAW_MIN = 76.0  # 下颌未明显收窄
ROUND_CHIN = 30.0     # 下巴未明显收尖
ROUND_CHIN_ANGLE = 154.0  # 下巴夹角偏钝 → 轮廓圆润（尖下巴约 148°）


def classify_face_shape(g: Geom, vals: Dict[str, float]) -> tuple[str, str, float]:
    """用测量值做规则判定，比纯靠模型更可解释。

    判据全部相对自身分档，不写死绝对阈值：脸长宽比决定"长/短"，
    额宽与下颌宽之差决定"上宽下窄"还是相反。
    """
    ratio = vals["face_ratio"]
    fore = vals["forehead_ratio"]     # 额宽 / 颧宽
    jaw = vals["jaw_ratio"]           # 下颌宽 / 颧宽
    chin = vals["chin_ratio"]         # 下巴宽 / 颧宽
    chin_ang = vals.get("chin_angle", 150.0)  # 下巴底夹角，越大越圆钝
    diff = fore - jaw                 # >0 上宽下窄

    # 与 metrics 里 face_ratio 的分档阈值保持一致（Band lt=1.30 / lt=1.50），
    # 否则分档显示"均衡"而判定文案写"偏短宽"，用户会看到自相矛盾的两句话。
    if ratio < 1.30:
        base = "偏短宽"
    elif ratio < 1.50:
        base = "纵横接近"
    else:
        base = "偏修长"

    if base == "偏短宽":
        if diff >= HEART_DIFF and chin < HEART_CHIN:
            shape = "心形脸"
            reason = f"脸长宽比 {ratio:.2f} 纵横紧凑，额宽比下颌宽 {diff:.0f} 个百分点，下巴自然收窄"
        elif diff <= -6:
            shape = "梨形脸"
            reason = f"脸长宽比 {ratio:.2f} 纵横紧凑，下颌比额部宽 {-diff:.0f} 个百分点"
        elif jaw >= STRAIGHT_JAW and chin >= SQUARE_CHIN:
            shape = "方脸"
            reason = f"脸长宽比 {ratio:.2f} 纵横紧凑，下颌相对颧宽 {jaw:.0f}%、下巴 {chin:.0f}%，轮廓线条饱满"
        elif jaw >= ROUND_JAW_MIN and chin >= ROUND_CHIN and chin_ang >= ROUND_CHIN_ANGLE:
            shape = "圆脸"
            reason = (f"脸长宽比 {ratio:.2f} 纵横紧凑，下颌相对颧宽 {jaw:.0f}%、下巴 {chin:.0f}% 保持圆润，"
                      f"下巴夹角 {chin_ang:.0f}°，线条柔和圆润")
        else:
            shape = "鹅蛋脸"
            reason = (f"脸长宽比 {ratio:.2f} 纵横紧凑，下颌相对颧宽 {jaw:.0f}%、"
                      f"下巴 {chin:.0f}% 已收窄，下巴夹角 {chin_ang:.0f}°，"
                      f"颧部最宽、下段平顺内收，轮廓接近椭圆")
    elif base == "偏修长":
        if diff >= HEART_DIFF + 2 and chin < HEART_CHIN:
            shape = "心形脸"
            reason = f"脸长宽比 {ratio:.2f} 纵向舒展，额部宽于下颌，下巴自然收窄"
        elif jaw >= 90:
            shape = "长脸·方下颌"
            reason = f"脸长宽比 {ratio:.2f} 纵向舒展，下颌相对颧宽 {jaw:.0f}%，线条饱满"
        else:
            shape = "长脸"
            reason = f"脸长宽比 {ratio:.2f} 大于 1，纵向线条舒展"
    else:
        if diff >= HEART_DIFF + 2 and chin < HEART_CHIN:
            shape = "心形脸"
            reason = f"额宽比下颌宽 {diff:.0f} 个百分点，下巴相对颧宽 {chin:.0f}%，下段自然收窄"
        elif diff <= -10:
            shape = "梨形脸"
            reason = f"下颌比额部宽 {-diff:.0f} 个百分点，下半脸更显饱满"
        elif jaw >= STRAIGHT_JAW and chin >= SQUARE_CHIN:
            shape = "方脸"
            reason = f"下颌相对颧宽 {jaw:.0f}%、下巴 {chin:.0f}%，下段与颧部过渡饱满"
        elif jaw >= ROUND_JAW_MIN and chin >= ROUND_CHIN and chin_ang >= ROUND_CHIN_ANGLE:
            shape = "圆脸"
            reason = (f"下颌相对颧宽 {jaw:.0f}%、下巴 {chin:.0f}% 保持圆润，"
                      f"下巴夹角 {chin_ang:.0f}°，线条柔和圆润")
        else:
            shape = "鹅蛋脸"
            reason = f"脸长宽比 {ratio:.2f}，额宽比下颌宽 {diff:.0f} 个百分点，下颌与下巴已收窄，过渡平顺"

    return shape, reason, 0.70


def build_hair(img: Image.Image, fp: FacePoints, vals: Dict[str, float]) -> dict:
    """头发板块：发际线用实测值，其余项如实标注为照片中不可判断。

    发色由 color 模块单独采样，这里只负责"形态/高度/发量"这一类几何信息。
    """
    hair_meta = fp.meta or {}
    source = str(hair_meta.get("hairline_source") or "extrapolated")
    shape = hair_meta.get("hairline_shape")
    try:
        conf = float(hair_meta.get("hairline_confidence") or 0.0)
    except (TypeError, ValueError):
        conf = 0.0

    # 高度用"发际线到眉间 / 脸长"表达，避免出现负值或超过脸长的怪数
    height = None
    upper = vals.get("upper_third")
    middle = vals.get("middle_third")
    if upper is not None and middle is not None and (upper + middle) > 0:
        height = upper

    if source == "skin" and shape:
        shape_text = shape
        height_text = f"约占脸长 {height:.0f}%" if height is not None else "暂未获取"
        note = "基于额头皮肤与头发的边界实测"
    elif source == "pixel":
        shape_text = "照片中暂无法判断"
        height_text = f"约占脸长 {height:.0f}%" if height is not None else "暂未获取"
        note = "仅在面部中轴取到边界，形态信息不足"
    else:
        shape_text = "照片中暂无法判断"
        height_text = "照片中暂无法判断"
        note = "侧转、刘海遮挡或光线不足，发际线未能取到"

    # 发际线高度档位：供推荐打分直接使用。
    # 上庭比例本身是测量值，这里只做分档翻译。
    # 只有发际线真的取到时才给高度档位：
    # 外推出来的发际线不能去驱动推荐，否则等于用猜测做决策。
    measured = source in ("skin", "pixel")
    height_level = hairdensity.hairline_height_level(upper) if measured else None
    height_value = round(float(upper), 1) if (measured and upper is not None) else None

    # 发量：从像素推断，取不到就不输出档位
    density = {"label": None, "conf": 0.0, "note": ""}
    try:
        density = hairdensity.estimate_density(
            img,
            g_y(fp, "hairline"),
            g_y(fp, "brow_center"),
            g_y(fp, "chin_bottom"),
            g_x(fp, "brow_center"),
        )
    except Exception as exc:
        density = {"label": None, "conf": 0.0, "note": f"发量估算未完成：{exc}"}

    density_label = density.get("label")
    if density_label:
        density_value = f"{density_label}"
        density_note = str(density.get("note") or "")
    else:
        density_value = "照片中暂无法判断"
        density_note = str(density.get("note") or "发顶区域不足以估算")

    return {
        "hairline_source": source,
        "hairline_shape": shape_text,
        "hairline_height": height_text,
        "hairline_note": note,
        "hairline_conf": _conf_label(conf) if conf > 0 else "低",
        "hairline_height_level": height_level,
        "hairline_height_value": height_value,
        "density": density_label or "",
        "density_text": density_value,
        "density_conf": _conf_label(float(density.get("conf") or 0.0))
        if density.get("conf")
        else "低",
        "density_note": density_note,
        "available": source in ("skin", "pixel"),
    }


def g_x(fp: FacePoints, key: str) -> float:
    """取归一化 x，缺点时退回脸部中轴。"""
    try:
        return float(fp.x(key))
    except KeyError:
        return 0.5


def g_y(fp: FacePoints, key: str) -> float:
    """取归一化 y，缺点时返回 0，由上游自行降级。"""
    try:
        return float(fp.y(key))
    except KeyError:
        return 0.0


def classify_eye(g: Geom, vals: Dict[str, float]) -> tuple[str, str]:
    asp = vals["eye_aspect"]
    tilt = vals["eye_tilt"]
    if asp < 0.26:
        shape = "细长眼"
    elif asp < 0.34:
        shape = "杏眼"
    else:
        shape = "圆眼"
    if tilt >= 5:
        trend = "上扬"
    elif tilt <= -5:
        trend = "平缓"
    else:
        trend = "平直"
    return f"{shape} · 眼角{trend}", f"眼裂高宽比 {asp:.3f}，眼角倾角 {tilt:+.1f}°"


def classify_brow(g: Geom, vals: Dict[str, float]) -> tuple[str, str]:
    slope = vals["brow_slope"]
    curve = vals["brow_curve"]
    if slope <= -6 and curve < 0.10:
        name = "平缓一字眉"
    elif curve >= 0.15:
        name = "弧形眉"
    elif slope >= 6:
        name = "上扬眉"
    else:
        name = "一字眉"
    return name, f"眉尾倾角 {slope:+.1f}°，弯曲度 {curve:.3f}"


def classify_nose(g: Geom, vals: Dict[str, float]) -> tuple[str, str]:
    asp = vals["nose_aspect"]
    if asp < 0.62:
        name = "修长鼻"
    elif asp < 0.82:
        name = "直鼻"
    else:
        name = "舒展鼻"
    return name, f"鼻翼宽/鼻长 = {asp:.3f}"


def classify_lip(g: Geom, vals: Dict[str, float]) -> tuple[str, str]:
    lr = vals["lip_ratio"]
    th = vals["lip_thick"]
    if th < 0.27:
        thick = "轻盈"
    elif th < 0.39:
        thick = "适中"
    else:
        thick = "饱满"
    part = "上唇饱满" if lr > 1.15 else ("下唇饱满" if lr < 0.75 else "上下均衡")
    return f"{part} · 厚度{thick}", f"上下唇比 {lr:.3f}，厚度比 {th:.3f}"


def classify_chin(g: Geom, vals: Dict[str, float]) -> tuple[str, str]:
    ang = vals["chin_angle"]
    if ang < 125:
        name = "尖下巴"
    elif ang < 150:
        name = "适中下巴"
    else:
        name = "圆下巴"
    return name, f"下巴夹角 {ang:.1f}°"


# ---------------------------------------------------------------- 主流程


def analyze(img: Image.Image, mode: str | None = None) -> dict:
    mode = mode or resolve_mode()
    detector = get_detector(mode)
    w, h = img.size

    try:
        fp: FacePoints = detector.detect(img, (w, h))
    except Exception as exc:
        return {"ok": False, "error": f"人脸检测失败：{exc}", "detector": getattr(detector, "name", "?")}

    g = Geom(fp)

    raw: Dict[str, float] = {}
    rows: List[dict] = []
    for spec in SPECS:
        try:
            v = float(spec.formula(g))
        except Exception as exc:
            rows.append({"spec": spec, "value": None, "text": "无法计算", "label": "暂未获取",
                         "conf": 0.0, "conf_label": "低", "error": str(exc)})
            continue
        # 关键点重合会让分母为 0，产出 inf/nan。这类值不可序列化为 JSON，
        # 也不能当作有效测量，直接标记为"无法计算"。
        if not math.isfinite(v):
            rows.append({"spec": spec, "value": None, "text": "无法计算", "label": "暂未获取",
                         "conf": 0.0, "conf_label": "低", "error": "关键点退化，数值非有限"})
            continue
        raw[spec.id] = v
        label = pick_band(v, spec.bands)
        rows.append({"spec": spec, "value": v, "text": _fmt(spec, v), "label": label,
                     "conf": spec.base_conf, "conf_label": _conf_label(spec.base_conf)})

    q = assess(img, fp, raw.get("head_roll", 0.0), raw.get("head_yaw", 0.0))
    qf = quality_factor(q)

    # 遮挡检测：根据图像像素判断眼周、眉区和额头是否存在遮挡。
    occlusion = detect_occlusion(img, fp)

    # 遮挡问题单独记录，不与清晰度、光线等质量问题混淆。
    occlusion_issues = list(occlusion.get("occluded_regions") or [])
    if occlusion_issues:
        q["issues"] = list(q.get("issues") or []) + occlusion_issues

    # 只有眼部区域明显遮挡，才作为整张照片的硬性问题。
    hard_occlusion = bool(occlusion.get("eye_area_occluded"))

    if hard_occlusion:
        q["usable"] = False
        q["needs_retake"] = True
        q["summary"] = "眼部受到遮挡，建议重新拍摄"
        qf *= 0.45
    else:
        q["usable"] = True
        q["needs_retake"] = False

        if occlusion_issues:
            q["summary"] = "照片可以使用，部分区域分析可能受到遮挡影响"
        elif q.get("issues"):
            q["summary"] = (
                "照片可以使用，质量有提升空间："
                + "、".join(q["issues"])
            )
        else:
            q["summary"] = "照片质量良好，可以开始分析"

    q["hard_occlusion"] = hard_occlusion
    q["occlusion"] = occlusion

    # 近似锚点：检测器只给了代理点（如用额顶点代替发际线、脸缘代替颧骨），
    # 依赖这些点的指标必须降置信度，否则会把推测当成实测。
    approx = set((fp.meta or {}).get("approx") or [])
    approx_penalty = {"upper_third": 0.45, "face_ratio": 0.7, "forehead_ratio": 0.6,
                      "symmetry": 0.6}.get
    affects = {
        "upper_third": ("hairline",),
        "face_ratio": ("hairline",),
        "head_roll": ("hairline",),
        "forehead_ratio": ("cheek_left", "cheek_right"),
        "symmetry": ("cheek_left", "cheek_right"),
        "jaw_ratio": ("cheek_left", "cheek_right"),
        "chin_ratio": ("cheek_left", "cheek_right"),
        "eye_ratio": ("cheek_left", "cheek_right"),
        "nose_width": ("cheek_left", "cheek_right"),
        "mouth_width": ("cheek_left", "cheek_right"),
    }

    # 置信度传导：质量 + 近似锚点
    for r in rows:
        c = r["conf"] * qf
        if not q["usable"]:
            c *= 0.85
        if approx:
            hits = [a for a in affects.get(r["spec"].id, ()) if a in approx]
            if hits:
                c *= approx_penalty(r["spec"].id, 0.6)
        r["conf"] = round(c, 3)
        r["conf_label"] = _conf_label(c)

    # 定性结论
    face_shape, face_reason, face_conf = classify_face_shape(g, raw)
    eye_name, eye_reason = classify_eye(g, raw)
    brow_name, brow_reason = classify_brow(g, raw)
    nose_name, nose_reason = classify_nose(g, raw)
    lip_name, lip_reason = classify_lip(g, raw)
    chin_name, chin_reason = classify_chin(g, raw)

    # 被遮挡的区域不输出结论：模型给的坐标来自"标准布局"而非可见特征，
    # 报出来等于把推测当实测。
    def _mask(name, reason, block: bool):
        if block:
            return "照片中暂无法判断", "该区域被遮挡，照片中看不到真实特征"
        return name, reason

    eye_name, eye_reason = _mask(eye_name, eye_reason, occlusion["eye_area_occluded"])
    brow_name, brow_reason = _mask(brow_name, brow_reason, occlusion["brow_area_occluded"])
    if occlusion["forehead_occluded"]:
        face_reason = face_reason + "（额头被遮挡，纵向比例参考性下降）"

    try:
        color_data = colormod.analyze_color(img, fp)
    except Exception as exc:
        color_data = {"available": False, "reason": f"颜色采样失败：{exc}"}
    color_data.setdefault("available", False)
    if not color_data["available"]:
        color_data.setdefault("reason", "当前取色区域较少")
    pal = colormod.palette(color_data.get("tone", "接近中性"), color_data.get("contrast", "中等对比"))

    # 分组
    groups: Dict[str, List[dict]] = {}
    for r in rows:
        groups.setdefault(r["spec"].group, []).append(r)

    approx_note = None
    if approx:
        approx_descriptions = {
            "hairline": "发际线使用近似位置",
            "cheek_left": "左侧颧宽使用脸缘近似",
            "cheek_right": "右侧颧宽使用脸缘近似",
        }

        used_descriptions = [
            approx_descriptions.get(anchor, f"{anchor} 使用近似位置")
            for anchor in sorted(approx)
        ]

        approx_note = (
            "本次分析使用了近似锚点："
            + "、".join(used_descriptions)
            + "。依赖这些锚点的相关指标已下调置信度。"
        )

    notes = [
        "本报告基于单张照片的可见特征，取点、比例与分类受姿态、表情、遮挡与光线影响。",
        "分类用于形象沟通，不是医学诊断，也不代表统一审美标准。",
    ]

    if approx_note:
        notes.append(approx_note)

    if fp.source == "mock":
        notes.insert(
            0,
            "当前为离线演示模式（mock）：锚点由规则生成，数值不代表真实人脸测量。",
        )
        
    return {
        "ok": True,
        "detector": fp.source,
        "image": {"width": w, "height": h},
        "quality": q,
        "quality_factor": round(qf, 3),
        "approx_anchors": sorted(approx),
        "points": {k: [round(v[0], 5), round(v[1], 5)] for k, v in fp.pts.items()},
        "geometry": {
            "face_len": round(g.face_len, 5),
            "face_w": round(g.face_w, 5),
            "jaw_w": round(g.jaw_w, 5),
        },
        "metrics": [{k: (v if k != "spec" else {"id": v.id, "no": v.no, "name": v.name,
                                                "group": v.group, "unit": v.unit, "explain": v.explain})
                     for k, v in r.items()} for r in rows],
        "groups": {k: [{kk: (vv if kk != "spec" else {"id": vv.id, "no": vv.no, "name": vv.name,
                                                      "unit": vv.unit, "explain": vv.explain})
                        for kk, vv in r.items()} for r in rs]
                   for k, rs in groups.items()},
        "findings": {
            "face_shape": {"value": face_shape, "reason": face_reason,
                           "conf": _conf_label(face_conf * max(qf, 0.5))},
            "eye": {"value": eye_name, "reason": eye_reason,
                    "conf": _conf_label(0.0 if occlusion["eye_area_occluded"] else 0.7 * qf)},
            "brow": {"value": brow_name, "reason": brow_reason,
                     "conf": _conf_label(0.0 if occlusion["brow_area_occluded"] else 0.7 * qf)},
            "nose": {"value": nose_name, "reason": nose_reason, "conf": _conf_label(0.7 * qf)},
            "lip": {"value": lip_name, "reason": lip_reason, "conf": _conf_label(0.7 * qf)},
            "chin": {"value": chin_name, "reason": chin_reason, "conf": _conf_label(0.65 * qf)},
        },
        "hair": build_hair(img, fp, raw),
        "color": color_data,
        "palette": pal,
        "notes": notes,
    }



