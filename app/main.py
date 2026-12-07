"""FastAPI 入口：上传 → 分析 → 预览 / PDF / JSON。"""
from __future__ import annotations

import io
import json
import re
import uuid
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from . import overlay, pdf, recommend
from .analysis import analyze
from .config import BASE_DIR, MAX_UPLOAD_MB, REPORT_DIR, UPLOAD_DIR, resolve_mode
from .landmarks import detector_status, warmup

app = FastAPI(title="知我造型", version="0.2.0")

# 统一使用中国时区
TIMEZONE = ZoneInfo("Asia/Shanghai")

# 报告 ID 格式：20261201-095429-4cf960
RID_PATTERN = re.compile(r"^\d{8}-\d{6}-[0-9a-f]{6}$")


@app.on_event("startup")
def _warmup():
    """预加载检测器。"""
    warmup(resolve_mode())


STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


def _get_daily_dirs(now: datetime | None = None):
    """
    获取当天的上传目录和报告目录。
    不存在时自动创建。
    """
    if now is None:
        now = datetime.now(TIMEZONE)

    date_folder = now.strftime("%Y%m%d")

    upload_dir = UPLOAD_DIR / date_folder
    report_dir = REPORT_DIR / date_folder

    upload_dir.mkdir(parents=True, exist_ok=True)
    report_dir.mkdir(parents=True, exist_ok=True)

    return date_folder, upload_dir, report_dir


def _get_report_path(rid: str) -> Path:
    """根据报告 ID 获取 JSON 文件路径，兼容旧版根目录报告。"""
    if not RID_PATTERN.fullmatch(rid):
        raise HTTPException(400, "无效的报告 ID")

    date_folder = rid[:8]

    # 优先读取新版日期目录
    daily_path = REPORT_DIR / date_folder / f"{rid}.json"
    if daily_path.is_file():
        return daily_path

    # 兼容旧版根目录
    legacy_path = REPORT_DIR / f"{rid}.json"
    if legacy_path.is_file():
        return legacy_path

    # 返回新版路径，供调用方判断文件不存在
    return daily_path


def _get_report_file_path(rid: str, suffix: str) -> Path:
    """根据报告 ID 获取文件路径，兼容旧版根目录文件。"""
    if not RID_PATTERN.fullmatch(rid):
        raise HTTPException(400, "无效的报告 ID")

    date_folder = rid[:8]

    # 优先读取新版日期目录
    daily_path = REPORT_DIR / date_folder / f"{rid}{suffix}"
    if daily_path.is_file():
        return daily_path

    # 兼容旧版根目录
    legacy_path = REPORT_DIR / f"{rid}{suffix}"
    if legacy_path.is_file():
        return legacy_path

    return daily_path



def _load(upload_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(upload_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(400, f"无法解析图片：{exc}")

    # 尊重 EXIF 方向
    img = ImageOps.exif_transpose(img).convert("RGB")
    return img


def _check_size(data: bytes):
    if len(data) > MAX_UPLOAD_MB * 1024 * 1024:
        raise HTTPException(413, f"图片超过 {MAX_UPLOAD_MB}MB")


def run_pipeline(upload_bytes: bytes) -> dict:
    img = _load(upload_bytes)
    mode = resolve_mode()

    try:
        report = analyze(img, mode=mode)
    except RuntimeError as exc:
        raise HTTPException(503, f"检测模型不可用：{exc}")

    if not report.get("ok"):
        raise HTTPException(422, report.get("error", "分析失败"))

    # 同一次分析固定使用同一个时间和日期目录
    now = datetime.now(TIMEZONE)
    rid = now.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    date_folder, upload_dir, report_dir = _get_daily_dirs(now)

    report["id"] = rid

    from .landmarks.base import FacePoints

    fp = FacePoints(
        pts={k: tuple(v) for k, v in report["points"].items()},
        source=report["detector"],
        size=img.size,
    )

    marked = overlay.draw(img, fp)

    # 保存原始照片和关键点叠加图
    src_path = upload_dir / f"{rid}.jpg"
    ovl_path = report_dir / f"{rid}-overlay.jpg"

    img.save(src_path, quality=88)
    marked.save(ovl_path, quality=88)

    report["recommend"] = recommend.recommend(report)

    report["files"] = {
        "source": f"/file/{rid}.jpg",
        "overlay": f"/file/{rid}-overlay.jpg",
        "pdf": f"/report/{rid}.pdf",
        "html": f"/report/{rid}.html",
        "json": f"/api/report/{rid}.json",
    }

    # 保存 JSON
    json_path = report_dir / f"{rid}.json"
    json_path.write_text(
        json.dumps(
            report,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        ),
        encoding="utf-8",
    )

    # 保存 HTML 报告，确保 /api/analyze 和 /analyze 都能使用
    html_path = report_dir / f"{rid}.html"
    html_path.write_text(
        pdf.render_html(report),
        encoding="utf-8",
    )

    return report


@app.get("/health")
def health():
    status = detector_status(resolve_mode())
    return {
        "status": "ok",
        "mode": resolve_mode(),
        "detector": status,
        "max_upload_mb": MAX_UPLOAD_MB,
    }


@app.get("/", response_class=HTMLResponse)
def index():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(
        html.replace("__MODE__", resolve_mode())
        .replace("__MAXMB__", str(MAX_UPLOAD_MB))
    )


@app.post("/api/analyze")
async def api_analyze(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"不支持的格式：{file.content_type}")

    data = await file.read()
    _check_size(data)

    report = run_pipeline(data)

    return JSONResponse(
        content=json.loads(json.dumps(report, allow_nan=False))
    )



@app.post("/analyze", response_class=HTMLResponse)
async def analyze_page(request: Request, file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"不支持的格式：{file.content_type}")

    data = await file.read()
    _check_size(data)

    report = run_pipeline(data)

    # HTML 已经由 run_pipeline 统一生成
    html_path = _get_report_file_path(report["id"], ".html")

    if not html_path.is_file():
        raise HTTPException(500, "HTML 报告生成失败")

    return HTMLResponse(html_path.read_text(encoding="utf-8"))



@app.get("/report/{rid}.html")
def report_html(rid: str):
    path = _get_report_file_path(rid, ".html")

    # 新版或旧版 HTML 文件存在时，直接读取
    if path.is_file():
        return HTMLResponse(path.read_text(encoding="utf-8"))

    # 旧版本可能只有 JSON，没有保存 HTML
    json_path = _get_report_path(rid)

    if not json_path.is_file():
        raise HTTPException(404, "报告不存在")

    report = json.loads(json_path.read_text(encoding="utf-8"))

    # 根据历史 JSON 动态生成 HTML
    html = pdf.render_html(report)

    return HTMLResponse(html)



@app.get("/report/{rid}.pdf")
def report_pdf(rid: str):
    json_path = _get_report_path(rid)

    if not json_path.exists():
        raise HTTPException(404, "报告不存在")

    report = json.loads(json_path.read_text(encoding="utf-8"))
    data = pdf.render_pdf(report)

    # PDF 报告保存到对应日期目录
    pdf_path = _get_report_file_path(rid, ".pdf")

    # 确保目标目录存在，兼容旧版历史报告
    pdf_path.parent.mkdir(parents=True, exist_ok=True)

    pdf_path.write_bytes(data)

    headers = {
        "Content-Disposition": f'inline; filename="report-{rid}.pdf"'
    }

    return Response(
        content=data,
        media_type="application/pdf",
        headers=headers,
    )


@app.get("/api/report/{rid}.json")
def report_json(rid: str):
    path = _get_report_path(rid)

    if not path.exists():
        raise HTTPException(404, "报告不存在")

    return JSONResponse(
        json.loads(path.read_text(encoding="utf-8"))
    )


@app.get("/file/{name}")
def get_file(name: str):
    """
    根据文件名中的报告 ID 定位日期目录。
    支持原始照片和 overlay 图片。
    """
    if name.endswith("-overlay.jpg"):
        rid = name[:-len("-overlay.jpg")]
        path = _get_report_file_path(rid, "-overlay.jpg")
    elif name.endswith(".jpg"):
        rid = name[:-len(".jpg")]

        if not RID_PATTERN.fullmatch(rid):
            raise HTTPException(400, "无效的文件名")

        path = UPLOAD_DIR / rid[:8] / name
    else:
        raise HTTPException(400, "不支持的文件类型")

    if path.exists() and path.is_file():
        return Response(
            content=path.read_bytes(),
            media_type="image/jpeg",
        )

    # 兼容旧版本保存在根目录的文件
    for old_dir in (UPLOAD_DIR, REPORT_DIR):
        old_path = old_dir / name
        if old_path.exists() and old_path.is_file():
            return Response(
                content=old_path.read_bytes(),
                media_type="image/jpeg",
            )

    raise HTTPException(404, "文件不存在")
