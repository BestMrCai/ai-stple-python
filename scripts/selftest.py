"""自检：不依赖网络与真实人脸，验证测量、分档、渲染链路。

用法（容器内）：python -m scripts.selftest
"""
from __future__ import annotations

import io
import sys

from PIL import Image

from app import overlay, pdf, recommend
from app.analysis import analyze
from app.landmarks.base import ANCHORS, FacePoints


def make_image(size=(900, 900), rgb=(205, 180, 170)) -> Image.Image:
    img = Image.new("RGB", size, rgb)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=92)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def skin_under_anchors(rep: dict, img: Image.Image, anchors) -> list[str]:
    """验证采样锚点确实落在"非背景"区域。

    判据不依赖 mock 常量：比较锚点处像素与该图四个角的中位色。
    如果锚点像素与背景几乎相同，说明采样点跑到了画面外。
    """
    import numpy as np

    arr = np.asarray(img)
    h, w = arr.shape[:2]
    corners = np.array([
        arr[2:12, 2:12].reshape(-1, 3).mean(axis=0),
        arr[2:12, -12:-2].reshape(-1, 3).mean(axis=0),
        arr[-12:-2, 2:12].reshape(-1, 3).mean(axis=0),
        arr[-12:-2, -12:-2].reshape(-1, 3).mean(axis=0),
    ])
    bg = np.median(corners, axis=0)

    issues = []
    for name in anchors:
        if name not in rep["points"]:
            continue
        x, y = rep["points"][name]
        px, py = int(x * w), int(y * h)
        px = min(max(px, 0), w - 1)
        py = min(max(py, 0), h - 1)
        color = arr[py, px].astype(float)
        if abs(color - bg).max() < 6:
            issues.append(f"{name} 落在背景上 rgb={tuple(color.astype(int))}")
    return issues


def main() -> int:
    failures: list[str] = []

    # 1. 同一张图在不同画布比例下，测量结果必须一致
    references = None
    for size in [(800, 600), (600, 800), (900, 900), (1000, 700)]:
        rep = analyze(make_image(size))
        if not rep["ok"]:
            failures.append(f"{size}: 分析失败 {rep.get('error')}")
            continue

        flat = {r["spec"]["id"]: r["value"] for r in rep["metrics"] if r["value"] is not None}
        if references is None:
            references = flat
        else:
            for k, v in references.items():
                if k in flat and abs(flat[k] - v) > 0.02 * max(1.0, abs(v)):
                    failures.append(f"{size}: {k} 随画布比例漂移 {v} → {flat[k]}")

        for r in rep["metrics"]:
            if r["value"] is None and r["label"] != "暂未获取":
                failures.append(f"{size}: {r['spec']['id']} 无值却给出判定")

        third = sum(flat[k] for k in ("upper_third", "middle_third", "lower_third"))
        if abs(third - 100) > 3:
            failures.append(f"{size}: 三庭合计 {third:.1f}%")

        for key in ("findings", "color", "palette", "notes", "quality"):
            if key not in rep:
                failures.append(f"{size}: 缺少字段 {key}")

    # 2. 锚点完整性：测量依赖的每个语义点都必须存在
    rep = analyze(make_image())
    missing = [a for a in ANCHORS if a not in rep["points"]]
    if missing:
        failures.append(f"缺少锚点：{missing}")

    # 3. 采样锚点不应落在背景上
    #    用白底 + 合成人脸，背景与皮肤明显不同，才能检出"采样跑到脸外"
    from scripts.make_sample import draw_face

    face_img = draw_face(size=(900, 1200))
    rep_face = analyze(face_img)
    if not rep_face["ok"]:
        failures.append(f"合成人脸分析失败：{rep_face.get('error')}")
    else:
        failures += skin_under_anchors(
            rep_face,
            face_img,
            ["skin_forehead", "skin_cheek_left", "skin_cheek_right", "hair_sample"],
        )
        hair_hex = (rep_face["color"].get("hair") or {}).get("hex")
        if hair_hex and int(hair_hex[1:3], 16) > 120:
            failures.append(f"发色采样明显偏亮，疑似取到皮肤或背景：{hair_hex}")

    # 4. 冷暖判定必须随色相变化
    warm = analyze(make_image(rgb=(232, 186, 150)))["color"]["tone"]
    cool = analyze(make_image(rgb=(198, 178, 188)))["color"]["tone"]
    if warm == cool:
        failures.append(f"冷暖判定未随色相变化：warm={warm} cool={cool}")

    # 5. 渲染链路
    rep = analyze(make_image())
    html = pdf.render_html(rep)
    if "<html" not in html or "测量明细" not in html:
        failures.append("HTML 渲染结果异常")

    pdf_bytes = pdf.render_pdf(rep)
    if not pdf_bytes.startswith(b"%PDF"):
        failures.append("PDF 输出头不正确")
    if len(pdf_bytes) < 5000:
        failures.append(f"PDF 体积异常：{len(pdf_bytes)} 字节")

    fp = FacePoints(
        pts={k: tuple(v) for k, v in rep["points"].items()},
        source=rep["detector"],
        size=(900, 900),
    )
    marked = overlay.draw(make_image(), fp)
    if marked.size != (900, 900):
        failures.append("标注图尺寸被意外改变")

    # 6. 推荐结果必须非空且带理由
    rec = recommend.recommend(rep)
    if not rec["hair"]:
        failures.append("发型推荐为空")
    for item in rec["hair"] + rec["makeup"]:
        if not item.get("reason"):
            failures.append(f"推荐缺少理由：{item.get('name')}")

    if failures:
        print("自检失败：")
        for f in failures:
            print("  -", f)
        return 1

    print("自检通过：")
    print(f"  指标数 {len(rep['metrics'])}，分组 {len(rep['groups'])}")
    print(
        f"  脸型 {rep['findings']['face_shape']['value']}，"
        f"肤色 {rep['color']['tone']}，PDF {len(pdf_bytes)} 字节"
    )
    return 0


def check_model() -> int:
    """真实模型自检：只在 APP_MODE=full 下有意义。

    验证 MediaPipe 能加载、能出 468 点、近似锚点已登记。
    """
    import os

    from app.landmarks import get_detector
    from scripts.make_sample import draw_face

    failures = []
    try:
        det = get_detector("full")
    except Exception as exc:
        print(f"模型不可用：{type(exc).__name__}: {exc}")
        return 1

    img = draw_face(size=(900, 1200))
    try:
        fp = det.detect(img, img.size)
    except Exception as exc:
        print(f"检测失败：{type(exc).__name__}: {exc}")
        return 1

    print(f"检测器   : {fp.source}")
    print(f"锚点数   : {len(fp.pts)} / 语义点 {len(ANCHORS)}")
    print(f"近似锚点 : {fp.meta.get('approx')}")
    missing = [a for a in ANCHORS if a not in fp.pts]
    if missing:
        failures.append(f"缺少锚点：{missing}")

    rep = analyze(img, mode="full")
    if not rep["ok"]:
        failures.append(f"分析失败：{rep.get('error')}")
    else:
        if rep["detector"] != "mediapipe":
            failures.append(f"检测器来源异常：{rep['detector']}")
        if not rep.get("approx_anchors"):
            failures.append("近似锚点未登记到报告")
        if not any("MediaPipe" in n for n in rep["notes"]):
            failures.append("报告缺少模型近似说明")
        # 发际线若是实测（skin），就不再是近似锚点，上庭可信度应接近中庭；
        # 若是外推，则必须被近似惩罚压低到中庭以下。
        upper = next((r for r in rep["metrics"] if r["spec"]["id"] == "upper_third"), None)
        mid = next((r for r in rep["metrics"] if r["spec"]["id"] == "middle_third"), None)
        hairline_source = fp.meta.get("hairline_source")
        if upper and mid:
            if hairline_source == "skin":
                if upper["conf"] < mid["conf"] * 0.8:
                    failures.append(
                        f"发际线已实测但上庭可信度仍过低：upper={upper['conf']} middle={mid['conf']}"
                    )
            elif upper["conf"] >= mid["conf"]:
                failures.append(
                    f"上庭(近似发际线)未降置信度：upper={upper['conf']} middle={mid['conf']}"
                )
        # 遮挡检测必须出现在报告里，并且各区域占比是有限数值
        occ = (rep.get("quality") or {}).get("occlusion") or {}
        for key in ("eyes_skin_ratio", "brows_skin_ratio", "forehead_skin_ratio", "occluded"):
            if key not in occ:
                failures.append(f"报告缺少遮挡字段：{key}")
        if occ.get("occluded"):
            # 合成正脸图不该被判定为遮挡，否则阈值过严
            failures.append(f"合成正脸被误判为遮挡：{occ.get('occluded_regions')}")
        if not (rep.get("color") or {}).get("skin"):
            failures.append("肤色取色结果缺失")

        # 发际线板块必须出现在报告里，且形态/高度字段存在
        hair_block = rep.get("hair") or {}
        for key in ("hairline_source", "hairline_shape", "hairline_height", "hairline_conf"):
            if key not in hair_block:
                failures.append(f"报告缺少发际线字段：{key}")
        # 三庭必须自洽：分母是发际线→下巴，三段相加应当接近 100%
        d = {r["spec"]["id"]: r["value"] for r in rep["metrics"] if r["value"] is not None}
        third = sum(d.get(k, 0) for k in ("upper_third", "middle_third", "lower_third"))
        if abs(third - 100) > 3:
            failures.append(f"三庭合计异常：{third:.1f}%")

        # 眉间必须落得比鼻根高（168 是 nasion，在双眼连线上）。
        # 这条断言专门防住"把眉间取成鼻根"导致中庭偏小、上庭偏大。
        pts = fp.pts
        if pts["brow_center"][1] > pts["nose_root"][1] - 0.01:
            failures.append(
                f"眉间点过低（brow_center={pts['brow_center'][1]:.3f}, "
                f"nose_root={pts['nose_root'][1]:.3f}），疑似误用鼻根点"
            )
        if pts["brow_center"][1] > min(pts["eye_l_top"][1], pts["eye_r_top"][1]):
            failures.append("眉间点低于眼睑上缘，取点错误")

        # 发际线必须高于额顶点，且落姿在解剖区间内
        lift = (pts["forehead_top"][1] - pts["hairline"][1]) / max(
            pts["chin_bottom"][1] - pts["forehead_top"][1], 1e-9)
        if not (0.0 <= lift <= 0.50):
            failures.append(f"发际线位置异常：lift={lift:.3f}（应在 0~0.5）")
        print(
            f"发际线来源: {fp.meta.get('hairline_source')}  lift={lift:.3f}"
            f"  形态={rep.get('hair') and rep['hair'].get('hairline_shape')}"
        )

        print(f"遮挡检测 : {occ.get('occluded')} 眼={occ.get('eyes_skin_ratio')} 眉={occ.get('brows_skin_ratio')}")
        print(f"脸型     : {rep['findings']['face_shape']['value']}")
        print(f"三庭     : {d.get('upper_third', 0):.0f} / {d.get('middle_third', 0):.0f} / {d.get('lower_third', 0):.0f}")
        print(f"上庭可信 : {upper['conf'] if upper else '-'}  中庭可信: {mid['conf'] if mid else '-'}")

    if failures:
        print("模型自检失败：")
        for f in failures:
            print("  -", f)
        return 1
    print("模型自检通过")
    return 0


if __name__ == "__main__":
    if "--model" in sys.argv:
        sys.exit(check_model())
    sys.exit(main())
