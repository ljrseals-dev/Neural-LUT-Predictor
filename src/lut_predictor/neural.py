"""Optional reference-conditioned neural research model; no pretrained weights."""


def build_model(lut_size=17, channels=32):
    try:
        import torch
        from torch import nn
    except ImportError as error:
        raise RuntimeError("install lut-predictor[neural]") from error
    if lut_size not in (17, 33, 65) or channels < 4:
        raise ValueError("invalid LUT size or encoder width")

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.net = nn.Sequential(
                nn.Conv2d(3, channels, 5, stride=2, padding=2), nn.ReLU(),
                nn.Conv2d(channels, channels * 2, 3, stride=2, padding=1), nn.ReLU(),
                nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            )

        def forward(self, image):
            return self.net(image)

    class ReferenceConditionedLUT(nn.Module):
        def __init__(self):
            super().__init__()
            self.reference_encoder, self.target_encoder = Encoder(), Encoder()
            self.head = nn.Sequential(
                nn.Linear(channels * 4, channels * 4), nn.ReLU(),
                nn.Linear(channels * 4, lut_size ** 3 * 3), nn.Sigmoid(),
            )

        def forward(self, reference, target):
            if (reference.ndim != 4 or target.ndim != 4 or reference.shape[1] != 3
                    or target.shape[1] != 3 or reference.shape[0] != target.shape[0]):
                raise ValueError("reference and target must be BCHW RGB tensors with matching batches")
            features = torch.cat((self.reference_encoder(reference),
                                  self.target_encoder(target)), dim=1)
            return self.head(features).reshape(-1, lut_size, lut_size, lut_size, 3)

    return ReferenceConditionedLUT()


def apply_lut_torch(image, table):
    """Differentiable trilinear LUT application for BCHW tensors."""
    import torch
    if image.ndim != 4 or image.shape[1] != 3 or table.ndim != 5:
        raise ValueError("expected BCHW image and BNNN3 LUT")
    batch_size, size = image.shape[0], table.shape[1]
    if table.shape[0] != batch_size or table.shape[2:] != (size, size, 3) or size < 2:
        raise ValueError("LUT must have shape (B,N,N,N,3) and match image batch")
    if image.device != table.device or image.dtype != table.dtype:
        raise ValueError("image and LUT must share device and dtype")
    points = image.permute(0, 2, 3, 1).clamp(0.0, 1.0) * (size - 1)
    lower = points.floor().long()
    upper = (lower + 1).clamp(max=size - 1)
    fraction = points - lower
    output = torch.zeros_like(points)
    batches = torch.arange(batch_size, device=image.device)[:, None, None]
    for rh in (False, True):
        ri = upper[..., 0] if rh else lower[..., 0]
        rw = fraction[..., 0] if rh else 1.0 - fraction[..., 0]
        for gh in (False, True):
            gi = upper[..., 1] if gh else lower[..., 1]
            gw = fraction[..., 1] if gh else 1.0 - fraction[..., 1]
            for bh in (False, True):
                bi = upper[..., 2] if bh else lower[..., 2]
                bw = fraction[..., 2] if bh else 1.0 - fraction[..., 2]
                output += table[batches, ri, gi, bi] * (rw * gw * bw)[..., None]
    return output.permute(0, 3, 1, 2)
