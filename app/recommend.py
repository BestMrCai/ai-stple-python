"""造型推荐：规则 + 标签匹配，不依赖外部服务。

素材库放在 data/styles/*.json，方便运营直接改而不动代码。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

from .config import DATA_DIR

DEFAULT_LIBRARY: List[dict] = [
    {
        "id": "hair_korean_texture", "kind": "hair", "name": "韩系碎盖",
        "desc": "短发搭配微卷；空气刘海修饰额前轮廓；增加蓬松感突出发型特点",
        "fit_shapes": ["圆脸", "鹅蛋脸", "椭圆脸", "方脸"],
        "fit_hair": ["短发", "中长发"],
        "tags": ["蓬松", "露额", "刘海"],
    },
    {
        "id": "hair_retro_short", "kind": "hair", "name": "美式复古短发",
        "desc": "短发搭配顺直；露额造型更显利落；增加蓬松感突出发型特点",
        "fit_shapes": ["圆脸", "长脸", "椭圆脸"],
        "fit_hair": ["短发"],
        "tags": ["利落", "露额", "顺直"],
    },
    {
        "id": "hair_wave_short", "kind": "hair", "name": "微卷碎发",
        "desc": "短发搭配小卷；空气刘海修饰额前轮廓；增加蓬松感突出发型特点",
        "fit_shapes": ["鹅蛋脸", "长脸", "椭圆脸"],
        "fit_hair": ["短发", "中长发"],
        "tags": ["微卷", "刘海", "蓬松"],
    },
    {
        "id": "hair_side_part", "kind": "hair", "name": "清爽三七侧分",
        "desc": "短发搭配微卷；侧刘海修饰额前轮廓；增加蓬松感突出发型特点",
        "fit_shapes": ["圆脸", "方脸", "鹅蛋脸", "椭圆脸"],
        "fit_hair": ["短发", "中长发"],
        "tags": ["侧分", "露额", "利落"],
    },
    {
        "id": "hair_mid_wave", "kind": "hair", "name": "微卷中长发",
        "desc": "中长发搭配微卷；八字刘海修饰额前轮廓；增加蓬松感突出发型特点",
        "fit_shapes": ["长脸", "鹅蛋脸", "椭圆脸"],
        "fit_hair": ["中长发", "长发"],
        "tags": ["微卷", "中长发", "八字刘海"],
    },
    {
        "id": "makeup_glow", "kind": "makeup", "name": "户外阳光妆",
        "desc": "强调通透底妆与暖调腮红，适合日常出片",
        "fit_tone": ["偏暖", "接近中性"],
        "tags": ["暖调", "自然", "棕"],
    },
    {
        "id": "makeup_natural", "kind": "makeup", "name": "暖肤自然妆",
        "desc": "低对比眼妆配豆沙唇色，弱化轮廓边界",
        "fit_tone": ["偏暖", "接近中性"],
        "tags": ["自然", "棕", "红"],
    },
    {
        "id": "makeup_peach", "kind": "makeup", "name": "清透桃棕妆",
        "desc": "桃棕眼影配裸色唇，整体饱和度偏低",
        "fit_tone": ["偏暖", "接近中性"],
        "tags": ["自然", "棕", "低饱和"],
    },
    {
        "id": "makeup_cool", "kind": "makeup", "name": "冷调雾面妆",
        "desc": "灰粉眼影配冷调唇色，避免暖黄底色叠加",
        "fit_tone": ["偏冷"],
        "tags": ["冷调", "灰", "低饱和"],
    },
]


def load_library() -> List[dict]:
    d = Path(DATA_DIR) / "styles"
    items: List[dict] = []
    if d.is_dir():
        for f in sorted(d.glob("*.json")):
            try:
                data = json.loads(f.read_text(encoding="utf-8"))
                if isinstance(data, list):
                    items.extend(data)
            except Exception:
                continue
    return items or DEFAULT_LIBRARY


def recommend(report: dict, limit: int = 2) -> Dict[str, List[dict]]:
    if not report.get("ok"):
        return {"hair": [], "makeup": []}

    shape = report["findings"]["face_shape"]["value"]
    tone = report.get("color", {}).get("tone", "接近中性")
    contrast = report.get("color", {}).get("contrast", "中等对比")

    lib = load_library()
    hair, makeup = [], []

    for item in lib:
        score = 0.0
        reasons = []
        if item.get("fit_shapes") and shape in item["fit_shapes"]:
            score += 2.0
            reasons.append(f"与{shape}的轮廓关系较协调")
        if item.get("fit_tone") and tone in item["fit_tone"]:
            score += 1.5
            reasons.append(f"与你的色彩方向（{tone}）一致")
        if item.get("fit_contrast") and contrast in item["fit_contrast"]:
            score += 0.8
            reasons.append(f"适合{contrast}的妆容浓淡")
        if not item.get("fit_shapes") and not item.get("fit_tone"):
            score += 0.5
            reasons.append("通用造型参考")
        if score <= 0:
            continue
        entry = {
            "id": item.get("id"), "name": item.get("name"), "desc": item.get("desc", ""),
            "tags": item.get("tags", []), "score": round(score, 2),
            "reason": "；".join(reasons) or "通用造型参考",
        }
        (hair if item.get("kind") == "hair" else makeup).append(entry)

    hair.sort(key=lambda x: -x["score"])
    makeup.sort(key=lambda x: -x["score"])
    return {"hair": hair[:limit], "makeup": makeup[:limit]}
