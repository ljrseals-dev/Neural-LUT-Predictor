"""Deterministic synthetic reference-conditioned LUT training pairs."""
import numpy as np


class SyntheticLUTDataset:
    """Return a graded reference, its neutral target, and the known forward LUT.

    Reference and target share source content but differ by a known synthetic look.
    This controlled task tests conditioning and training plumbing only.
    """
    def __init__(self, images, length=256, seed=0, lut_size=17):
        self.images = np.asarray(images, dtype=np.float32)
        if (self.images.ndim != 4 or self.images.shape[-1] != 3
                or self.images.shape[0] < 2 or not np.isfinite(self.images).all()
                or self.images.min() < 0 or self.images.max() > 1):
            raise ValueError("images must be finite NxHxWx3 RGB data in [0,1], N >= 2")
        if length < 2 or lut_size not in (17, 33, 65):
            raise ValueError("length must be >= 2 and lut_size must be 17, 33, or 65")
        self.length, self.seed, self.lut_size = int(length), int(seed), lut_size

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if index < 0 or index >= self.length:
            raise IndexError(index)
        rng = np.random.default_rng(self.seed + index)
        target = self.images[int(rng.integers(len(self.images)))].copy()
        scale = rng.uniform(0.75, 1.25, size=3).astype(np.float32)
        offset = rng.uniform(-0.08, 0.08, size=3).astype(np.float32)
        reference = np.clip(target * scale + offset, 0.0, 1.0)
        axis = np.linspace(0.0, 1.0, self.lut_size, dtype=np.float32)
        red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
        grid = np.stack((red, green, blue), axis=-1)
        expected = np.clip(grid * scale + offset, 0.0, 1.0)
        return reference, target, expected.astype(np.float32)
