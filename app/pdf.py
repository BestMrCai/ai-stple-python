"""报告渲染：HTML（Jinja2）→ PDF。

默认用 fpdf2 直出 PDF，容器里不装 Chromium，体积小、启动快。
若装了 weasyprint，则自动优先用它渲染同一份 HTML（版式更接近网页）。
"""
from __future__ import annotations

from pathlib import Path

from jinja2 import Environment, FileSystemLoader, select_autoescape

from .config import BASE_DIR

TEMPLATE_DIR = BASE_DIR / "templates"

_env = Environment(
    loader=FileSystemLoader(str(TEMPLATE_DIR)),
    autoescape=select_autoescape(["html"]),
)


def render_html(report: dict) -> str:
    tpl = _env.get_template("report.html")
    return tpl.render(r=report)


def render_pdf(report: dict) -> bytes:
    try:
        from weasyprint import HTML  # type: ignore

        html = render_html(report)
        return HTML(string=html, base_url=str(TEMPLATE_DIR)).write_pdf()
    except Exception:
        return _pdf_fallback(report)


# 常见 CJK 字体路径，按优先级尝试
FONT_CANDIDATES = [
    "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/truetype/noto/NotoSansCJK-Regular.ttc",
    "/usr/share/fonts/opentype/noto/NotoSansCJKsc-Regular.otf",
    "/usr/share/fonts/truetype/wqy/wqy-zenhei.ttc",
    "/usr/share/fonts/truetype/arphic/uming.ttc",
    "C:/Windows/Fonts/msyh.ttc",
    "C:/Windows/Fonts/simhei.ttf",
]


def _find_font() -> str | None:
    for p in FONT_CANDIDATES:
        if Path(p).exists():
            return p
    return None


def _pdf_fallback(report: dict) -> bytes:
    from fpdf import FPDF

    pdf = FPDF(format="A4", unit="mm")
    pdf.set_auto_page_break(auto=True, margin=16)
    pdf.add_page()

    font_path = _find_font()
    family = "helvetica"
    if font_path:
        try:
            # fpdf2 >= 2.8 移除了 uni 参数，这里不传以兼容新旧版本
            pdf.add_font("cjk", "", font_path)
            family = "cjk"
        except TypeError:
            try:
                pdf.add_font("cjk", "", font_path, uni=True)
                family = "cjk"
            except Exception:
                family = "helvetica"
        except Exception:
            family = "helvetica"

    def w(text: str, size: int = 10, style: str = ""):
        pdf.set_font(family, style, size)
        # fpdf2 2.8 的 multi_cell 默认 new_x=RIGHT，会让下一次 w=0 的
        # 宽度算成 0 并抛 "Not enough horizontal space"，必须显式复位。
        kwargs = dict(w=0, h=5.2, text=str(text), new_x="LMARGIN", new_y="NEXT")
        try:
            pdf.multi_cell(**kwargs)
        except Exception:
            # 无 CJK 字体时退化为 ASCII，避免整份 PDF 失败
            kwargs["text"] = str(text).encode("ascii", "replace").decode("ascii")
            pdf.multi_cell(**kwargs)

    def gap(h: float = 3):
        pdf.ln(h)

    f = report.get("findings", {})
    q = report.get("quality", {})

    w("魔镜 AI 造型 · 脸型分析报告", 18)
    gap(2)
    w(
        f"照片可用性：{q.get('summary', '-')}  清晰度 {q.get('sharpness', '-')}  "
        f"亮度 {q.get('brightness', '-')}  人脸占比 {q.get('face_ratio', '-')}",
        8,
    )
    gap(4)

    w("一、五官印象", 13)
    for key, label in (
        ("face_shape", "脸型"), ("eye", "眼睛"), ("brow", "眉毛"),
        ("nose", "鼻子"), ("lip", "嘴唇"), ("chin", "下巴"),
    ):
        item = f.get(key)
        if not item:
            continue
        w(f"{label}：{item['value']}（可信度 {item['conf']}）", 10)
        w(f"依据：{item['reason']}", 8)
    gap(3)

    w("二、皮肤与发色", 13)
    c = report.get("color", {})
    if c.get("available"):
        w(f"肤色：{c.get('tone')} / {c.get('lightness')} / {c.get('saturation')}", 9)
        w(f"面部对比度：{c.get('contrast')}   基础发色倾向：{c.get('hair_tone')}", 9)
        for s in c.get("samples", []):
            w(f"  {s['name']} {s['hex']}", 8)
    else:
        w("颜色采样不可用", 9)
    gap(3)

    w("三、测量明细", 13)
    for group, rows in report.get("groups", {}).items():
        w(group, 11)
        for r in rows:
            spec = r["spec"]
            unit = spec.get("unit") or ""
            w(
                f"  {spec['no']} {spec['name']}：{r['text']}{unit}   "
                f"判定 {r['label']}   可信度 {r['conf_label']}",
                9,
            )
        gap(1)

    pal = report.get("palette", {})
    if pal:
        w("四、配色建议", 13)
        w("建议尝试：" + "、".join(pal.get("good", [])), 9)
        w("谨慎使用：" + "、".join(pal.get("avoid", [])), 9)
        gap(3)

    w("说明", 11)
    for n in report.get("notes", []):
        w("· " + n, 8)

    return bytes(pdf.output())
