"""Self-supervised synthetic dataset for neural LUT research.

Learning objective (documented and intentional)
-----------------------------------------------
Each sample starts from a synthetic RGB image (or a loaded color image).

1. Draw a random global color transform T (per-channel gain, saturation,
   contrast, optional shadow/highlight tint).
2. Apply T to the clean image to produce the *graded* image.
3. Training inputs:
     reference  = clean image   (the desired look)
     target     = graded image  (the image that must be corrected)
4. Ground-truth reconstruction target = clean image.

The network predicts a 3D LUT L such that apply(L, graded) ≈ clean.
This is an inverse-transform recovery task. It validates architecture,
gradients, and checkpointing. It does **not** learn real film-stock matching.

RGB convention: all tensors are RGB float in [0, 1], channel-first (CHW)
after the dataset returns them. No BGR is used inside the neural track.

No production weights are produced by this dataset. Synthetic training is an
architecture-validation milestone only.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np

# Optional torch import is deferred so classical installs never need it.


def _random_transform(rng: random.Random) -> dict[str, float]:
    return {
        "r_gain": rng.uniform(0.65, 1.35),
        "g_gain": rng.uniform(0.65, 1.35),
        "b_gain": rng.uniform(0.65, 1.35),
        "sat": rng.uniform(0.45, 1.55),
        "contrast": rng.uniform(0.75, 1.35),
        "shadow_shift": rng.uniform(-0.08, 0.08),
        "highlight_shift": rng.uniform(-0.06, 0.06),
    }


def apply_color_transform(image: np.ndarray, t: dict[str, float]) -> np.ndarray:
    """Apply a global color transform to an HxWx3 float RGB image in [0, 1]."""
    x = np.asarray(image, dtype=np.float32)
    if x.ndim != 3 or x.shape[2] != 3:
        raise ValueError("expected HxWx3 RGB image")
    gray = x.mean(axis=2, keepdims=True)
    y = gray + (x - gray) * t["sat"]
    y[..., 0] *= t["r_gain"]
    y[..., 1] *= t["g_gain"]
    y[..., 2] *= t["b_gain"]
    y = (y - 0.5) * t["contrast"] + 0.5
    lum = y.mean(axis=2, keepdims=True)
    y = y + (1.0 - lum) * t["shadow_shift"] + lum * t["highlight_shift"]
    return np.clip(y, 0.0, 1.0).astype(np.float32)


def make_synthetic_image(
    size: int = 64,
    seed: int | None = None,
    rng: random.Random | None = None,
) -> np.ndarray:
    """Generate a simple structured RGB image (no external assets required)."""
    if rng is None:
        rng = random.Random(seed)
    h = w = size
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yy /= max(h - 1, 1)
    xx /= max(w - 1, 1)
    r = 0.35 + 0.45 * xx + 0.15 * np.sin(6.0 * yy + rng.random() * 3)
    g = 0.30 + 0.40 * yy + 0.20 * np.cos(5.0 * xx + rng.random() * 3)
    b = 0.25 + 0.35 * (1.0 - xx) * yy + 0.15 * rng.random()
    img = np.stack([r, g, b], axis=-1).astype(np.float32)
    # Add mild spatial variation so the network cannot rely on a constant image.
    noise = np.zeros_like(img)
    for c in range(3):
        noise[..., c] = rng.uniform(-0.05, 0.05)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def load_rgb_image(path: str | Path, size: int) -> np.ndarray:
    """Load an image as RGB float [0,1], resized to size x size.

    Uses PIL if available, otherwise refuses (keeps classical path free of
    heavy image deps). Callers that need file-backed datasets must install
    Pillow separately for research runs.
    """
    try:
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            "Pillow is required to load image files for neural research datasets. "
            "Install Pillow or use SyntheticLutDataset which needs no files."
        ) from e
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(path)
    with Image.open(path) as im:
        im = im.convert("RGB").resize((size, size), Image.BILINEAR)
        arr = np.asarray(im, dtype=np.float32) / 255.0
    return arr


class SyntheticLutDataset:
    """In-memory synthetic inverse-transform dataset (no external files).

    Returns tuples of (reference, target, ground_truth) as float32 CHW tensors
    in [0, 1] when torch is available; otherwise returns numpy CHW arrays.
    """

    def __init__(
        self,
        length: int = 256,
        image_size: int = 64,
        seed: int = 0,
        as_torch: bool = True,
    ) -> None:
        if length < 1:
            raise ValueError("dataset length must be >= 1")
        if image_size < 16:
            raise ValueError("image_size must be >= 16")
        self.length = int(length)
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.as_torch = bool(as_torch)
        self._base_rng = random.Random(self.seed)

    def __len__(self) -> int:
        return self.length

    def _item_rng(self, index: int) -> random.Random:
        # Deterministic per-index RNG derived from dataset seed.
        return random.Random(self.seed * 1_000_003 + index)

    def __getitem__(self, index: int):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rng = self._item_rng(index)
        clean = make_synthetic_image(self.image_size, rng=rng)
        t = _random_transform(rng)
        graded = apply_color_transform(clean, t)
        # reference = clean (desired look), target = graded, gt = clean
        ref = clean.transpose(2, 0, 1)  # CHW
        tgt = graded.transpose(2, 0, 1)
        gt = clean.transpose(2, 0, 1)
        if self.as_torch:
            import torch

            return (
                torch.from_numpy(ref.copy()),
                torch.from_numpy(tgt.copy()),
                torch.from_numpy(gt.copy()),
            )
        return ref, tgt, gt


class ImageFolderLutDataset:
    """File-backed self-supervised dataset over a directory of color images.

    Same inverse-transform objective as SyntheticLutDataset. Empty directories
    and missing files are rejected.
    """

    IMAGE_SUFFIXES: ClassVar[frozenset[str]] = frozenset({".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"})

    def __init__(
        self,
        root: str | Path,
        image_size: int = 128,
        seed: int = 0,
        max_images: int | None = None,
        as_torch: bool = True,
    ) -> None:
        root = Path(root)
        if not root.is_dir():
            raise FileNotFoundError(f"dataset root is not a directory: {root}")
        paths = sorted(
            p
            for p in root.rglob("*")
            if p.is_file() and p.suffix.lower() in self.IMAGE_SUFFIXES
        )
        if not paths:
            raise ValueError(f"no images found under {root}")
        if max_images is not None:
            paths = paths[: int(max_images)]
        self.paths: list[Path] = paths
        self.image_size = int(image_size)
        self.seed = int(seed)
        self.as_torch = bool(as_torch)

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, index: int):
        if index < 0 or index >= len(self.paths):
            raise IndexError(index)
        rng = random.Random(self.seed * 1_000_003 + index)
        clean = load_rgb_image(self.paths[index], self.image_size)
        t = _random_transform(rng)
        graded = apply_color_transform(clean, t)
        ref = clean.transpose(2, 0, 1)
        tgt = graded.transpose(2, 0, 1)
        gt = clean.transpose(2, 0, 1)
        if self.as_torch:
            import torch

            return (
                torch.from_numpy(ref.copy()),
                torch.from_numpy(tgt.copy()),
                torch.from_numpy(gt.copy()),
            )
        return ref, tgt, gt


def train_val_split(
    dataset,
    val_ratio: float = 0.15,
    seed: int = 0,
) -> tuple[list, list]:
    """Deterministic index split. Returns (train_indices, val_indices)."""
    if not 0.0 < val_ratio < 1.0:
        raise ValueError("val_ratio must be in (0, 1)")
    n = len(dataset)
    if n < 2:
        raise ValueError("need at least 2 samples to split")
    idx = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_val = max(1, round(n * val_ratio))
    n_val = min(n_val, n - 1)
    val_idx = sorted(idx[:n_val])
    train_idx = sorted(idx[n_val:])
    return train_idx, val_idx


class Subset:
    """Minimal index subset wrapper compatible with DataLoader."""

    def __init__(self, dataset, indices: Sequence[int]) -> None:
        self.dataset = dataset
        self.indices = list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, i: int):
        return self.dataset[self.indices[i]]
