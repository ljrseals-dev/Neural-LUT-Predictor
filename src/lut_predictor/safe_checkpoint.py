"""NumPy-based research checkpoint helpers (no pickle, no object arrays).

Complements torch state_dict checkpoints in neural_checkpoint.py.
Use for lightweight array + metadata snapshots during research runs.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_numpy_checkpoint(
    path: str | Path,
    arrays: dict[str, np.ndarray],
    metadata: dict[str, Any] | None = None,
) -> Path:
    """Atomically write float arrays + JSON metadata via np.savez_compressed.

    Rejects object-dtype arrays to avoid pickle-backed NumPy archives.
    """
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {}
    for key, value in arrays.items():
        arr = np.asarray(value)
        if arr.dtype == object or arr.dtype.hasobject:
            raise ValueError(f"object arrays are not permitted in safe checkpoints: {key}")
        if not np.issubdtype(arr.dtype, np.number):
            raise ValueError(f"non-numeric array rejected: {key}")
        payload[key] = arr
    meta = dict(metadata or {})
    meta.setdefault(
        "note",
        "RESEARCH CHECKPOINT — not a production model.",
    )
    payload["__metadata_json__"] = np.frombuffer(
        json.dumps(meta, sort_keys=True).encode("utf-8"),
        dtype=np.uint8,
    )
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(destination)
    return destination


def load_numpy_checkpoint(path: str | Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Load a safe numpy checkpoint; rejects archives without metadata."""
    with np.load(Path(path), allow_pickle=False) as archive:
        if "__metadata_json__" not in archive.files:
            raise ValueError("checkpoint metadata missing")
        metadata = json.loads(archive["__metadata_json__"].tobytes().decode("utf-8"))
        arrays = {
            key: archive[key].copy()
            for key in archive.files
            if key != "__metadata_json__"
        }
    return arrays, metadata
