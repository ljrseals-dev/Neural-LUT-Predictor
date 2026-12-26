"""Bridge research neural LUT output to the classical LUT3D interface.

Research only: untrained or user-trained checkpoints. No production weights
are shipped. Output is always a classical LUT3D so the rest of the pipeline
does not change.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .lut import LUT3D
from .neural import build_model
from .neural_checkpoint import load_checkpoint


def _to_bchw_rgb(image: np.ndarray):
    """HxWx3 float [0,1] RGB -> 1x3xHxW torch tensor."""
    import torch

    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("expected HxWx3 RGB image in [0, 1]")
    t = torch.from_numpy(x.transpose(2, 0, 1).copy()).unsqueeze(0)
    return t.clamp(0, 1)


def predict_lut_numpy(
    reference_rgb: np.ndarray,
    target_rgb: np.ndarray,
    *,
    model=None,
    lut_size: int = 17,
    channels: int = 16,
    checkpoint: str | Path | None = None,
    device: str = "cpu",
) -> LUT3D:
    """Predict a classical LUT3D from a reference/target pair.

    If ``checkpoint`` is None and ``model`` is None, a randomly initialized
    research model is used (output is not meaningful for grading — scaffolding
    only). Provide a checkpoint trained via ``neural_train`` for research use.
    """
    import torch

    if model is None:
        model = build_model(lut_size=lut_size, channels=channels, pretrained_backbone=False)
        if checkpoint is not None:
            load_checkpoint(checkpoint, model, map_location=device)
        model.to(device)
        model.eval()

    ref = _to_bchw_rgb(reference_rgb).to(device)
    tgt = _to_bchw_rgb(target_rgb).to(device)
    # Match spatial size for dual-encoder (simple center crop / resize via interpolate)
    if ref.shape[-2:] != tgt.shape[-2:]:
        tgt = torch.nn.functional.interpolate(tgt, size=ref.shape[-2:], mode="bilinear", align_corners=False)

    with torch.no_grad():
        table = model(ref, tgt)  # 1,N,N,N,3
    arr = table[0].detach().cpu().numpy().astype(np.float32)
    return LUT3D(arr)


def apply_predicted_lut(
    image_rgb: np.ndarray,
    lut: LUT3D,
) -> np.ndarray:
    """Apply a LUT3D to an HxWx3 float RGB image via classical path."""
    from .lut import apply_lut

    return apply_lut(image_rgb, lut)
