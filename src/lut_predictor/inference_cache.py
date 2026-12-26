"""Content-addressed cache primitives for neural LUT inference results."""
from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

import numpy as np

from .lut import LUT3D


def array_digest(array: np.ndarray) -> str:
    value = np.ascontiguousarray(np.asarray(array))
    digest = hashlib.sha256()
    digest.update(value.dtype.str.encode("ascii"))
    digest.update(json.dumps(value.shape).encode("ascii"))
    digest.update(value.tobytes(order="C"))
    return digest.hexdigest()


def inference_cache_key(
    *,
    checkpoint_sha256: str,
    architecture: str,
    architecture_version: str,
    reference_rgb: np.ndarray,
    target_rgb: np.ndarray,
    preprocessing: dict[str, Any] | None = None,
    inference_parameters: dict[str, Any] | None = None,
    lut_size: int = 17,
    domain_min: tuple[float, float, float] = (0.0, 0.0, 0.0),
    domain_max: tuple[float, float, float] = (1.0, 1.0, 1.0),
    precision: str = "float32",
    implementation_version: str = "1",
) -> str:
    """Build a deterministic key from model, input, and inference identity."""
    payload = {
        "checkpoint_sha256": checkpoint_sha256,
        "architecture": architecture,
        "architecture_version": architecture_version,
        "reference_sha256": array_digest(reference_rgb),
        "target_sha256": array_digest(target_rgb),
        "preprocessing": preprocessing or {},
        "inference_parameters": inference_parameters or {},
        "lut_size": int(lut_size),
        "domain_min": list(domain_min),
        "domain_max": list(domain_max),
        "precision": precision,
        "implementation_version": implementation_version,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


class NeuralInferenceCache:
    """Small bounded LRU for immutable LUT inference results."""

    def __init__(self, max_entries: int = 128):
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = int(max_entries)
        self._items: OrderedDict[str, LUT3D] = OrderedDict()
        self.hits = 0
        self.misses = 0

    def get_or_compute(self, key: str, compute: Callable[[], LUT3D]) -> LUT3D:
        if not isinstance(key, str) or len(key) != 64:
            raise ValueError("key must be a SHA-256 hex digest")
        cached = self._items.get(key)
        if cached is not None:
            self.hits += 1
            self._items.move_to_end(key)
            return cached
        self.misses += 1
        value = compute()
        if not isinstance(value, LUT3D):
            raise TypeError("inference cache only stores LUT3D results")
        value.table.setflags(write=False)
        self._items[key] = value
        while len(self._items) > self.max_entries:
            self._items.popitem(last=False)
        return value

    def clear(self) -> None:
        self._items.clear()

    @property
    def entries(self) -> int:
        return len(self._items)
