"""Self-supervised synthetic datasets for neural LUT research.

Two complementary dataset styles:

1. SyntheticLutDataset — generates synthetic RGB tiles in-memory and trains
   inverse color-transform recovery (ref=clean, target=graded, gt=clean).

2. SyntheticLUTDataset — PR-compatible API over a provided image stack; returns
   (reference=graded, target=neutral, expected_forward_lut).

Both are architecture-validation tools. Neither represents real cinematography.

RGB convention: float [0, 1]. Torch datasets return CHW tensors where noted.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from pathlib import Path
from typing import ClassVar

import numpy as np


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
    noise = np.zeros_like(img)
    for c in range(3):
        noise[..., c] = rng.uniform(-0.05, 0.05)
    return np.clip(img + noise, 0.0, 1.0).astype(np.float32)


def load_rgb_image(path: str | Path, size: int) -> np.ndarray:
    """Load an image as RGB float [0,1], resized to size x size."""
    try:
        from PIL import Image
    except ImportError as e:
        raise RuntimeError(
            "Pillow is required to load image files for neural research datasets."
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

    Returns (reference, target, ground_truth) as float32 CHW tensors in [0, 1]
    when as_torch=True.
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

    def __len__(self) -> int:
        return self.length

    def _item_rng(self, index: int) -> random.Random:
        return random.Random(self.seed * 1_000_003 + index)

    def __getitem__(self, index: int):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rng = self._item_rng(index)
        clean = make_synthetic_image(self.image_size, rng=rng)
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


class ImageFolderLutDataset:
    """File-backed self-supervised dataset over a directory of color images."""

    IMAGE_SUFFIXES: ClassVar[frozenset[str]] = frozenset(
        {".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff"}
    )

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
) -> tuple[list[int], list[int]]:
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


class SyntheticLUTDataset:
    """PR-compatible dataset over a provided image stack.

    Returns (reference=graded, target=neutral, expected_forward_lut) as numpy.
    """

    def __init__(self, images, length=256, seed=0, lut_size=17):
        self.images = np.asarray(images, dtype=np.float32)
        if (
            self.images.ndim != 4
            or self.images.shape[-1] != 3
            or self.images.shape[0] < 2
            or not np.isfinite(self.images).all()
            or self.images.min() < 0
            or self.images.max() > 1
        ):
            raise ValueError(
                "images must be finite NxHxWx3 RGB data in [0,1], N >= 2"
            )
        if length < 2 or lut_size not in (17, 33, 65):
            raise ValueError("length must be >= 2 and lut_size must be 17, 33, or 65")
        self.length = int(length)
        self.seed = int(seed)
        self.lut_size = lut_size

    def __len__(self):
        return self.length

    def source_index(self, index: int) -> int:
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rng = np.random.default_rng(self.seed + index)
        return int(rng.integers(len(self.images)))

    def __getitem__(self, index):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rng = np.random.default_rng(self.seed + index)
        src_i = int(rng.integers(len(self.images)))
        target = self.images[src_i].copy()
        scale = rng.uniform(0.75, 1.25, size=3).astype(np.float32)
        offset = rng.uniform(-0.08, 0.08, size=3).astype(np.float32)
        reference = np.clip(target * scale + offset, 0.0, 1.0)
        axis = np.linspace(0.0, 1.0, self.lut_size, dtype=np.float32)
        red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack((red, green, blue), axis=-1)
        expected = np.clip(grid * scale + offset, 0.0, 1.0)
        return reference, target, expected.astype(np.float32)


def partition_source_indices(
    n_sources: int,
    val_ratio: float = 0.15,
    test_ratio: float = 0.0,
    seed: int = 0,
) -> tuple[list[int], list[int], list[int]]:
    """Split source identities before any augmentation (no leakage).

    Returns (train_sources, val_sources, test_sources) as disjoint sorted lists.
    """
    if n_sources < 2:
        raise ValueError("need at least 2 source identities")
    if not 0.0 <= val_ratio < 1.0 or not 0.0 <= test_ratio < 1.0:
        raise ValueError("ratios must be in [0, 1)")
    if val_ratio + test_ratio >= 1.0:
        raise ValueError("val_ratio + test_ratio must be < 1")
    idx = list(range(n_sources))
    rng = random.Random(seed)
    rng.shuffle(idx)
    n_test = int(round(n_sources * test_ratio)) if test_ratio else 0
    n_val = max(1, int(round(n_sources * val_ratio))) if val_ratio else 0
    n_test = min(n_test, n_sources - 2)
    n_val = min(n_val, n_sources - n_test - 1)
    test_s = sorted(idx[:n_test])
    val_s = sorted(idx[n_test : n_test + n_val])
    train_s = sorted(idx[n_test + n_val :])
    assert set(train_s).isdisjoint(val_s) and set(train_s).isdisjoint(test_s)
    assert set(val_s).isdisjoint(test_s)
    return train_s, val_s, test_s
