"""Cel-style post-processing helpers (still images)."""

from __future__ import annotations

import numpy as np


def flatten_cels(image: np.ndarray, levels: int = 8) -> np.ndarray:
    """Quantize RGB float image into flat cel-like levels."""
    x = np.asarray(image, dtype=np.float32)
    if levels < 2 or x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("expected HxWx3 image and levels >= 2")
    return np.round(np.clip(x, 0, 1) * (levels - 1)) / (levels - 1)


def extract_line_art(image: np.ndarray, threshold: float = 0.12) -> np.ndarray:
    """Simple gradient magnitude edge mask."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[-1] != 3:
        raise ValueError("expected HxWx3 image")
    y = x @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gx = np.zeros_like(y)
    gy = np.zeros_like(y)
    gx[:, 1:-1] = (y[:, 2:] - y[:, :-2]) * 0.5
    gy[1:-1, :] = (y[2:, :] - y[:-2, :]) * 0.5
    return np.hypot(gx, gy) >= threshold
