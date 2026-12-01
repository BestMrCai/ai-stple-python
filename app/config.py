"""运行期配置，全部来自环境变量，便于容器化。"""
from __future__ import annotations

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.environ.get("DATA_DIR", BASE_DIR.parent / "data"))
UPLOAD_DIR = DATA_DIR / "uploads"
REPORT_DIR = DATA_DIR / "reports"

APP_MODE = os.environ.get("APP_MODE", "auto").lower()   # mock | full | auto
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "12"))

for _d in (DATA_DIR, UPLOAD_DIR, REPORT_DIR):
    _d.mkdir(parents=True, exist_ok=True)


def resolve_mode() -> str:
    """返回本次实际会使用的检测模式。

    auto 的解析交给 landmarks 模块统一处理，避免两处逻辑不一致：
    这里只负责把"请求的模式"报出去，真实解析结果由 detector_status() 给。
    """
    if APP_MODE in ("mock", "full"):
        return APP_MODE
    return "auto"
