"""Optional CuPy backend for rotation / quantize / dequant."""
from __future__ import annotations

from typing import Any, TypeVar

import numpy as np

T = TypeVar("T")

try:
    import cupy as cp

    CUPY_AVAILABLE = True
except ImportError:
    cp = None  # type: ignore[assignment]
    CUPY_AVAILABLE = False


def cupy_enabled(use_gpu: bool) -> bool:
    return bool(use_gpu and CUPY_AVAILABLE)


def require_cupy(use_gpu: bool) -> None:
    if use_gpu and not CUPY_AVAILABLE:
        raise RuntimeError("use_gpu=True but cupy is not installed")


def to_gpu(arr: np.ndarray, use_gpu: bool) -> Any:
    require_cupy(use_gpu)
    if not use_gpu:
        return arr
    return cp.asarray(arr)


def to_cpu(arr: Any, use_gpu: bool) -> np.ndarray:
    if not use_gpu:
        return np.asarray(arr)
    if hasattr(arr, "get"):
        return np.asarray(arr.get())
    return np.asarray(arr)


def release_gpu_memory() -> None:
    """Return cached CuPy device/pinned allocations to the driver."""
    if not CUPY_AVAILABLE:
        return
    import gc

    gc.collect()
    try:
        cp.get_default_memory_pool().free_all_blocks()
    except Exception:
        pass
    try:
        cp.get_default_pinned_memory_pool().free_all_blocks()
    except Exception:
        pass


def xp_for(arr: Any):
    """Return numpy or cupy module matching *arr*."""
    if CUPY_AVAILABLE and isinstance(arr, cp.ndarray):
        return cp
    return np
