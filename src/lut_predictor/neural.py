"""Independent neural LUT research model.

Research scaffolding only. No pretrained or production weights are shipped.
Architecture is independently designed and is not derived from Deep Analog or
other restricted implementations.

Public contract:
  - build_model(...) -> nn.Module that maps (reference, target) BCHW tensors
    in [0, 1] to a LUT of shape (B, N, N, N, 3) in [0, 1]
  - apply_lut_torch(image, table) is differentiable trilinear application
"""

from __future__ import annotations

LUT_SIZES = (17, 33, 65)


def build_model(
    lut_size: int = 17,
    channels: int = 32,
    pretrained_backbone: bool = False,
):
    """Build an independent dual-encoder + MLP LUT head.

    Parameters
    ----------
    lut_size:
        Output LUT resolution. Must be 17, 33, or 65.
    channels:
        Base channel count for the lightweight convolutional encoders.
    pretrained_backbone:
        Always False in the shipped research scaffold. Raising True is rejected
        so that no ImageNet (or other) pretrained weights are pulled implicitly.
    """
    try:
        import torch
        from torch import nn
    except ImportError as e:
        raise RuntimeError(
            "PyTorch is required for the neural research track. "
            "Install with: pip install 'lut-predictor[neural]'"
        ) from e

    if lut_size not in LUT_SIZES:
        raise ValueError(f"lut_size must be one of {LUT_SIZES}, got {lut_size}")
    if channels < 4:
        raise ValueError("channels must be >= 4")
    if pretrained_backbone:
        raise ValueError(
            "pretrained_backbone is disabled in this research scaffold. "
            "Train from random initialization or load an explicitly provisioned "
            "checkpoint with documented provenance. See docs/NEURAL_LUT_SCOPE.md "
            "and docs/WEIGHTS_LICENSE.md."
        )

    class Encoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, channels, kernel_size=5, stride=2, padding=2),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels, channels * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.Conv2d(channels * 2, channels * 2, kernel_size=3, stride=2, padding=1),
                nn.ReLU(inplace=True),
                nn.AdaptiveAvgPool2d(1),
                nn.Flatten(),
            )

        def forward(self, x):
            return self.net(x)

    class NeuralLutNet(nn.Module):
        """Dual-encoder LUT predictor (research architecture)."""

        def __init__(self) -> None:
            super().__init__()
            self.lut_size = lut_size
            self.reference_encoder = Encoder()
            self.target_encoder = Encoder()
            feat = channels * 2 * 2  # concat of two encoders
            self.head = nn.Sequential(
                nn.Linear(feat, channels * 4),
                nn.ReLU(inplace=True),
                nn.Linear(channels * 4, channels * 4),
                nn.ReLU(inplace=True),
                nn.Linear(channels * 4, lut_size**3 * 3),
                nn.Sigmoid(),
            )

        def forward(self, reference, target):
            if reference.shape != target.shape:
                raise ValueError("reference and target must share shape")
            if reference.ndim != 4 or reference.shape[1] != 3:
                raise ValueError("expected BCHW tensors with 3 channels")
            rf = self.reference_encoder(reference)
            tf = self.target_encoder(target)
            fused = torch.cat((rf, tf), dim=1)
            lut = self.head(fused)
            return lut.view(-1, self.lut_size, self.lut_size, self.lut_size, 3)

    return NeuralLutNet()


def apply_lut_torch(image, table):
    """Differentiable trilinear 3D LUT application.

    Parameters
    ----------
    image:
        BCHW float tensor in [0, 1] (RGB channel order).
    table:
        BN N N 3 float tensor in [0, 1] (RGB-indexed LUT).

    Returns
    -------
    BCHW tensor, same spatial size as image, values in approximately [0, 1].
    """
    import torch

    if image.ndim != 4 or image.shape[1] != 3:
        raise ValueError("expected BCHW image with 3 channels")
    if table.ndim != 5 or table.shape[-1] != 3:
        raise ValueError("expected BNNNN3 LUT table")
    if table.shape[1] != table.shape[2] or table.shape[2] != table.shape[3]:
        raise ValueError("LUT spatial axes must be cubic")

    b, _, _, _ = image.shape
    n = table.shape[1]
    # Map [0,1] RGB into continuous grid indices in [0, n-1]
    p = image.permute(0, 2, 3, 1).clamp(0, 1) * (n - 1)
    lo = p.floor().long()
    hi = (lo + 1).clamp(max=n - 1)
    d = p - lo.float()

    out = torch.zeros_like(p)
    batch = torch.arange(b, device=image.device)[:, None, None]

    for ri in (0, 1):
        for gi in (0, 1):
            for bi_ in (0, 1):
                ix = hi[..., 0] if ri else lo[..., 0]
                iy = hi[..., 1] if gi else lo[..., 1]
                iz = hi[..., 2] if bi_ else lo[..., 2]
                wr = d[..., 0] if ri else (1.0 - d[..., 0])
                wg = d[..., 1] if gi else (1.0 - d[..., 1])
                wb = d[..., 2] if bi_ else (1.0 - d[..., 2])
                weight = (wr * wg * wb)[..., None]
                out = out + table[batch, ix, iy, iz] * weight

    return out.permute(0, 3, 1, 2)


def count_parameters(model) -> int:
    """Return the number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
