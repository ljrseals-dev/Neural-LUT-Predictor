"""Reference-image statistics and deterministic heuristic LUT construction."""
from dataclasses import dataclass
import numpy as np
from .lut import LUT3D, SIZES

@dataclass(frozen=True)
class ReferenceStats:
    mean: tuple
    shadow: tuple
    highlight: tuple
    contrast: float
    saturation: float
    sample_count: int


def analyze_reference(image):
    """Measure image distribution; this is not film-stock or camera metadata."""
    array = np.asarray(image)
    if (array.ndim != 3 or array.shape[-1] != 3 or not array.shape[0] or not array.shape[1]
            or not np.issubdtype(array.dtype, np.number) or not np.isfinite(array).all()):
        raise ValueError("expected a non-empty finite HxWx3 RGB image")
    array = array.astype(np.float32, copy=False)
    if array.min() < 0.0 or array.max() > 1.0:
        raise ValueError("RGB image values must be in [0,1]; normalize explicitly")
    pixels = array.reshape(-1, 3)
    luminance = pixels @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    shadow_mask = luminance <= np.quantile(luminance, 0.2)
    highlight_mask = luminance >= np.quantile(luminance, 0.8)
    mean = pixels.mean(axis=0)
    shadows = pixels[shadow_mask].mean(axis=0) if shadow_mask.any() else mean
    highlights = pixels[highlight_mask].mean(axis=0) if highlight_mask.any() else mean
    return ReferenceStats(
        tuple(float(x) for x in mean),
        tuple(float(x) for x in shadows),
        tuple(float(x) for x in highlights),
        float(luminance.std()),
        float((pixels.max(axis=1) - pixels.min(axis=1)).mean()),
        int(len(pixels)),
    )


def build_lut(stats, size=33, strength=1.0):
    """Build an artistic statistical approximation, not a physical film emulation."""
    if size not in SIZES or not np.isfinite(strength) or not 0.0 <= strength <= 1.0:
        raise ValueError("size must be 17, 33, or 65 and strength must be in [0,1]")
    mean, shadows, highlights = (np.asarray(value, dtype=np.float32)
                                 for value in (stats.mean, stats.shadow, stats.highlight))
    if any(value.shape != (3,) or not np.isfinite(value).all()
           for value in (mean, shadows, highlights)):
        raise ValueError("reference statistics must contain finite RGB triples")
    axis = np.linspace(0.0, 1.0, size, dtype=np.float32)
    red, green, blue = np.meshgrid(axis, axis, axis, indexing="ij")
    identity = np.stack((red, green, blue), axis=-1)
    luminance = identity @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    mapped = identity + strength * (
        (1.0 - luminance)[..., None] ** 2 * (shadows - mean) * 0.18
        + luminance[..., None] ** 2 * (highlights - mean) * 0.12
        + (mean - mean.mean()) * 0.12
    )
    return LUT3D(np.clip(mapped, 0.0, 1.0))
