"""关键点检测：mock（无需模型）与 mediapipe（真实模型）。

模式语义：
  mock  —— 只用规则锚点，绝不加载模型
  full  —— 必须用 MediaPipe；不可用时**直接报错**，不静默降级
  auto  —— 优先 MediaPipe，装不上才退回 mock（降级原因写进 /health）

刻意不做"full 失败就悄悄换成 mock"：那会让用户以为拿到了真实测量，
实际是演示数据，比直接报错危险得多。
"""
from __future__ import annotations

import threading

from .base import FacePoints

__all__ = ["FacePoints", "get_detector", "detector_status", "warmup"]

_lock = threading.Lock()
_cache: dict = {}
_last_error: dict = {}


def _build(mode: str):
    if mode == "full":
        from .mediapipe_det import Detector
        return Detector()
    from .mock import Detector
    return Detector()


def get_detector(mode: str = "mock"):
    """返回检测器单例。

    FaceMesh 初始化要加载模型（数百毫秒、占几十 MB），每请求重建既慢
    又容易泄漏，因此按模式缓存，首次构造加锁。
    """
    mode = (mode or "mock").lower()
    if mode not in ("mock", "full", "auto"):
        raise ValueError(f"未知的检测模式：{mode}")

    if mode == "auto":
        decided = _cache.get("auto_decided")
        if decided:
            return _cache[decided]
        try:
            det = _build("full")
            with _lock:
                _cache["full"] = det
                _cache["auto_decided"] = "full"
            return det
        except Exception as exc:
            _last_error["auto"] = f"{type(exc).__name__}: {exc}"
            with _lock:
                det = _cache.get("mock") or _build("mock")
                _cache["mock"] = det
                _cache["auto_decided"] = "mock"
            return det

    if mode in _cache:
        return _cache[mode]

    with _lock:
        if mode in _cache:
            return _cache[mode]
        det = _build(mode)      # full 模式失败会向上抛，不吞异常
        _cache[mode] = det
        return det


def warmup(mode: str) -> None:
    """容器启动时预热，避免首个请求承担模型加载时间。"""
    try:
        get_detector(mode)
    except Exception as exc:
        _last_error[mode] = f"{type(exc).__name__}: {exc}"


def detector_status(mode: str) -> dict:
    """供 /health 暴露运行期状态。"""
    mode = (mode or "mock").lower()
    info = {"requested": mode}
    if mode == "auto":
        info["resolved"] = _cache.get("auto_decided", "未初始化")
        if "auto" in _last_error:
            info["fallback_reason"] = _last_error["auto"]
    else:
        info["resolved"] = mode
    if mode in _last_error:
        info["error"] = _last_error[mode]
    return info
