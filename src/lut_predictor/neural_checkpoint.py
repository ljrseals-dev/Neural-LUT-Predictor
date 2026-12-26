"""Atomic checkpoint save/load for neural research runs.

Security and provenance rules
-----------------------------
- Prefer state-dict only (never full pickled modules).
- Refuse to load arbitrary untrusted pickles by default.
- Record model config, dataset provenance, seed, and loss history in a
  sidecar JSON metadata file.
- No automatic downloads. No telemetry.
- Research-only: checkpoints produced here are experimental artifacts, not
  production weights.
"""

from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any

REQUIRED_META_KEYS = (
    "format_version",
    "lut_size",
    "channels",
    "seed",
    "objective",
    "note",
)


def _atomic_write_bytes(path: Path, data: bytes) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    except Exception:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_write_text(path: Path, text: str) -> None:
    _atomic_write_bytes(path, text.encode("utf-8"))


def save_checkpoint(
    path: str | Path,
    model,
    *,
    optimizer=None,
    epoch: int = 0,
    global_step: int = 0,
    metrics: dict[str, float] | None = None,
    config: dict[str, Any] | None = None,
    provenance: dict[str, Any] | None = None,
) -> Path:
    """Save model state_dict + JSON metadata atomically.

    Writes:
      <path>           — torch state dict (weights only)
      <path>.meta.json — human-readable provenance and training metadata
    """
    import torch

    path = Path(path)
    cfg = {
        "format_version": 1,
        "lut_size": int(getattr(model, "lut_size", 17)),
        "channels": None,
        "seed": None,
        "objective": "inverse_color_transform_recovery",
        "note": (
            "RESEARCH CHECKPOINT — not a production model. "
            "No claim of film-stock fidelity or superiority over any commercial system."
        ),
        "epoch": int(epoch),
        "global_step": int(global_step),
        "metrics": metrics or {},
        "config": config or {},
        "provenance": provenance or {},
    }
    if config:
        cfg["lut_size"] = int(config.get("lut_size", cfg["lut_size"]))
        cfg["channels"] = config.get("channels")
        cfg["seed"] = config.get("seed")

    # Prefer weights_only-compatible pure state dict.
    payload = {
        "model_state_dict": model.state_dict(),
        "epoch": int(epoch),
        "global_step": int(global_step),
    }
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()

    fd, tmp_name = tempfile.mkstemp(suffix=".pt")
    try:
        os.close(fd)
        torch.save(payload, tmp_name)
        data = Path(tmp_name).read_bytes()
        _atomic_write_bytes(path, data)
    finally:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass

    meta_path = Path(str(path) + ".meta.json")
    _atomic_write_text(meta_path, json.dumps(cfg, indent=2, sort_keys=True) + "\n")
    return path


def load_checkpoint(
    path: str | Path,
    model,
    *,
    optimizer=None,
    map_location: str = "cpu",
    strict: bool = True,
) -> dict[str, Any]:
    """Load a research checkpoint into an existing model.

    Only state_dict keys are applied. Full-module pickles are not supported.
    """
    import torch

    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)

    # PyTorch 2.6+ defaults weights_only=True; state_dict payloads are safe.
    try:
        payload = torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:
        # Older torch without weights_only kwarg.
        payload = torch.load(path, map_location=map_location)

    if not isinstance(payload, dict) or "model_state_dict" not in payload:
        raise ValueError(
            "checkpoint must be a dict containing 'model_state_dict'. "
            "Full pickled modules are not accepted."
        )

    model.load_state_dict(payload["model_state_dict"], strict=strict)
    if optimizer is not None and "optimizer_state_dict" in payload:
        optimizer.load_state_dict(payload["optimizer_state_dict"])

    meta_path = Path(str(path) + ".meta.json")
    meta: dict[str, Any] = {}
    if meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))

    return {
        "epoch": int(payload.get("epoch", meta.get("epoch", 0))),
        "global_step": int(payload.get("global_step", meta.get("global_step", 0))),
        "metrics": meta.get("metrics", {}),
        "config": meta.get("config", {}),
        "provenance": meta.get("provenance", {}),
        "note": meta.get("note", ""),
    }


def read_metadata(path: str | Path) -> dict[str, Any]:
    """Read the sidecar metadata JSON for a checkpoint."""
    meta_path = Path(str(path) + ".meta.json")
    if not meta_path.is_file():
        raise FileNotFoundError(meta_path)
    return json.loads(meta_path.read_text(encoding="utf-8"))
