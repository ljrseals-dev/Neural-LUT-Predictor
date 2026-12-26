"""Bridge neural LUT prediction to the classical LUT3D interface.

Neural inference remains research-only. Optional result caching is keyed by
checkpoint/model state, both input tensors, preprocessing, and inference config.
No production weights are shipped or downloaded automatically.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import numpy as np

from .inference_cache import NeuralInferenceCache, inference_cache_key
from .lut import LUT3D
from .neural import build_model
from .neural_checkpoint import load_checkpoint

ARCHITECTURE_VERSION = "dual-encoder-lut-v1"
INFERENCE_IMPLEMENTATION_VERSION = "1"


def _to_bchw_rgb(image: np.ndarray):
    """HxWx3 float RGB -> 1x3xHxW torch tensor."""
    import torch

    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 3 or not np.isfinite(x).all():
        raise ValueError("expected finite HxWx3 RGB image")
    t = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)
    return t.clamp(0, 1)


def _state_dict_digest(model) -> str:
    """Hash model state tensors without serializing a Python object."""
    digest = hashlib.sha256()
    state = model.state_dict()
    for name in sorted(state):
        tensor = state[name].detach().cpu().contiguous()
        digest.update(name.encode("utf-8"))
        digest.update(str(tensor.dtype).encode("ascii"))
        digest.update(str(tuple(tensor.shape)).encode("ascii"))
        digest.update(tensor.numpy().tobytes(order="C"))
    return digest.hexdigest()


def _checkpoint_digest(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def predict_lut_numpy(
    reference_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    model=None,
    lut_size: int = 17,
    channels: int = 16,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
    cache: NeuralInferenceCache | None = None,
    preprocessing_config: dict[str, Any] | None = None,
    inference_parameters: dict[str, Any] | None = None,
) -> LUT3D:
    """Predict a LUT3D, optionally reusing a provenance-complete cache entry.

    If neither checkpoint nor model is supplied, a randomly initialized
    research model is used. Its actual state tensor hash is still part of the
    key; the output is not a production grading model.
    """
    import torch

    supplied_model = model is not None
    ref_array = np.asarray(reference_rgb, dtype=np.float32)
    tgt_array = np.asarray(target_rgb, dtype=np.float32)
    ref = _to_bchw_rgb(ref_array).to(device)
    tgt = _to_bchw_rgb(tgt_array).to(device)

    if model is None:
        model = build_model(lut_size=lut_size, channels=channels, pretrained_backbone=False)
        if checkpoint is not None:
            load_checkpoint(checkpoint, model, map_location=device)
        model.to(device)
        model.eval()

    if ref.shape[-2:] != tgt.shape[-2:]:
        tgt = torch.nn.functional.interpolate(
            tgt, size=ref.shape[-2:], mode="bilinear", align_corners=False
        )

    checkpoint_hash = (
        _state_dict_digest(model)
        if supplied_model or checkpoint is None
        else _checkpoint_digest(checkpoint)
    )
    architecture = f"{model.__class__.__module__}.{model.__class__.__qualname__}"
    params = {
        "device": device,
        "lut_size": int(lut_size),
        "channels": int(channels),
        **(inference_parameters or {}),
    }
    key = inference_cache_key(
        checkpoint_sha256=checkpoint_hash,
        architecture=architecture,
        architecture_version=ARCHITECTURE_VERSION,
        reference_rgb=ref_array,
        target_rgb=tgt_array,
        preprocessing=preprocessing_config or {
            "input": "float32-rgb-clamp-0-1",
            "resize": "bilinear",
        },
        inference_parameters=params,
        lut_size=lut_size,
        precision="float32",
        implementation_version=INFERENCE_IMPLEMENTATION_VERSION,
    )

    def compute() -> LUT3D:
        with torch.no_grad():
            table = model(ref, tgt)  # 1,N,N,N,3
        arr = table[0].detach().cpu().numpy().astype(np.float32)
        return LUT3D(arr)

    return cache.get_or_compute(key, compute) if cache is not None else compute()


def apply_predicted_lut(image_rgb: np.ndarray, lut: LUT3D) -> np.ndarray:
    """Apply a LUT3D to an HxWx3 float RGB image via the classical path."""
    from .lut import apply_lut

    return apply_lut(image_rgb, lut)
