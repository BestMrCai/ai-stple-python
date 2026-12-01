"""FastAPI 入口：上传 → 分析 → 预览 / PDF / JSON。"""
from __future__ import annotations

import io
import json
import time
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from PIL import Image, ImageOps

from . import overlay, pdf, recommend
from .analysis import analyze
from .config import BASE_DIR, MAX_UPLOAD_MB, REPORT_DIR, UPLOAD_DIR, resolve_mode
from .landmarks import detector_status, warmup

app = FastAPI(title="知我造型", version="0.2.0")


@app.on_event("startup")
def _warmup():
    """预加载检测器。full 模式下模型缺失会在日志里暴露，而不是等首个请求。"""
    warmup(resolve_mode())

STATIC_DIR = BASE_DIR / "static"
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

ALLOWED = {"image/jpeg", "image/png", "image/webp", "image/bmp"}


def _load(upload_bytes: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(upload_bytes))
        img.load()
    except Exception as exc:
        raise HTTPException(400, f"无法解析图片：{exc}")
    # 尊重 EXIF 方向，否则侧拍照片的关键点全部错位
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
        # full 模式下模型不可用：明确告知，不降级成 mock 蒙混过关
        raise HTTPException(503, f"检测模型不可用：{exc}")
    if not report.get("ok"):
        raise HTTPException(422, report.get("error", "分析失败"))

    rid = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    report["id"] = rid

    from .landmarks.base import FacePoints

    fp = FacePoints(pts={k: tuple(v) for k, v in report["points"].items()},
                    source=report["detector"], size=img.size)
    marked = overlay.draw(img, fp)

    src_path = UPLOAD_DIR / f"{rid}.jpg"
    ovl_path = REPORT_DIR / f"{rid}-overlay.jpg"
    img.save(src_path, quality=88)
    marked.save(ovl_path, quality=88)

    report["recommend"] = recommend.recommend(report)
    report["files"] = {
        "source": f"/file/{src_path.name}",
        "overlay": f"/file/{ovl_path.name}",
        "pdf": f"/report/{rid}.pdf",
        "json": f"/api/report/{rid}.json",
    }
    (REPORT_DIR / f"{rid}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    return report


@app.get("/health")
def health():
    status = detector_status(resolve_mode())
    return {"status": "ok", "mode": resolve_mode(),
            "detector": status,
            "max_upload_mb": MAX_UPLOAD_MB}


@app.get("/", response_class=HTMLResponse)
def index():
    html = (STATIC_DIR / "index.html").read_text(encoding="utf-8")
    return HTMLResponse(
        html.replace("__MODE__", resolve_mode()).replace("__MAXMB__", str(MAX_UPLOAD_MB))
    )


@app.post("/api/analyze")
async def api_analyze(file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"不支持的格式：{file.content_type}")
    data = await file.read()
    _check_size(data)
    report = run_pipeline(data)
    # allow_nan=False：宁可 500 明确报错，也不要返回非法 JSON 让客户端解析失败
    return JSONResponse(content=json.loads(json.dumps(report, allow_nan=False)))


@app.post("/analyze", response_class=HTMLResponse)
async def analyze_page(request: Request, file: UploadFile = File(...)):
    if file.content_type not in ALLOWED:
        raise HTTPException(415, f"不支持的格式：{file.content_type}")
    data = await file.read()
    _check_size(data)
    report = run_pipeline(data)
    html = pdf.render_html(report)
    return HTMLResponse(html)


@app.get("/report/{rid}.pdf")
def report_pdf(rid: str):
    p = REPORT_DIR / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "报告不存在")
    report = json.loads(p.read_text(encoding="utf-8"))
    data = pdf.render_pdf(report)
    headers = {"Content-Disposition": f'inline; filename="report-{rid}.pdf"'}
    return Response(content=data, media_type="application/pdf", headers=headers)


@app.get("/api/report/{rid}.json")
def report_json(rid: str):
    p = REPORT_DIR / f"{rid}.json"
    if not p.exists():
        raise HTTPException(404, "报告不存在")
    return JSONResponse(json.loads(p.read_text(encoding="utf-8")))


@app.get("/file/{name}")
def get_file(name: str):
    for d in (UPLOAD_DIR, REPORT_DIR):
        p = d / name
        if p.exists() and p.is_file():
            return Response(content=p.read_bytes(), media_type="image/jpeg")
    raise HTTPException(404, "文件不存在")
