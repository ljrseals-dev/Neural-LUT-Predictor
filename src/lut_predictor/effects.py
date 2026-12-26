"""Scene-adaptive and creative grading effects."""
import json
from pathlib import Path
import numpy as np


def adaptive_strength(current, reference, base=1.0, minimum=0.0, maximum=1.0):
    if not all(np.isfinite(x) for x in (base, minimum, maximum)):
        raise ValueError("strength bounds must be finite")
    if not 0 <= minimum <= maximum <= 1 or not 0 <= base <= 1:
        raise ValueError("expected 0 <= minimum <= maximum <= 1 and base in [0,1]")
    a, b = np.asarray(current, dtype=np.float32), np.asarray(reference, dtype=np.float32)
    if (a.ndim < 1 or b.ndim < 1 or a.shape[-1] != 3 or b.shape[-1] != 3
            or not a.size or not b.size or not np.isfinite(a).all() or not np.isfinite(b).all()):
        raise ValueError("expected non-empty finite RGB arrays")
    axes_a, axes_b = tuple(range(a.ndim - 1)), tuple(range(b.ndim - 1))
    distance = float(np.abs(a.mean(axis=axes_a) - b.mean(axis=axes_b)).mean())
    return float(np.clip(base * np.exp(-2.0 * distance), minimum, maximum))


def film_tone(image, contrast=1.05, saturation=1.05, shadow_lift=0.015,
              highlight_compression=0.08, grain=0.0, seed=None,
              shadow_tint=(0.0, 0.0, 0.0), highlight_tint=(0.0, 0.0, 0.0)):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != 3 or not values.size or not np.isfinite(values).all():
        raise ValueError("expected non-empty finite RGB image")
    params = (contrast, saturation, shadow_lift, highlight_compression, grain)
    if not all(np.isfinite(x) for x in params) or contrast < 0 or saturation < 0 or grain < 0:
        raise ValueError("invalid grading parameter")
    shadows, highlights = np.asarray(shadow_tint), np.asarray(highlight_tint)
    if (shadows.shape != (3,) or highlights.shape != (3,)
            or not np.isfinite(shadows).all() or not np.isfinite(highlights).all()):
        raise ValueError("tints must be finite RGB triples")
    graded = (values - 0.5) * contrast + 0.5
    luminance = graded @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    luma = np.clip(luminance, 0.0, 1.0)
    graded = luma[..., None] + (graded - luma[..., None]) * saturation
    graded += shadow_lift * (1.0 - luma)[..., None]
    graded -= highlight_compression * luma[..., None] ** 3
    graded += (1.0 - luma)[..., None] ** 2 * shadows
    graded += luma[..., None] ** 3 * highlights
    if grain:
        graded += np.random.default_rng(seed).normal(0.0, grain, graded.shape).astype(np.float32)
    return np.clip(graded, 0.0, 1.0)


def classify_aspect(width, height, tolerance=0.015):
    if width <= 0 or height <= 0 or tolerance < 0:
        raise ValueError("positive dimensions and non-negative tolerance required")
    ratio = width / height
    for expected, label in ((2.0, "2.00:1 Superscope-compatible framing (not provenance)"),
                            (1.85, "1.85:1 Flat-compatible framing"),
                            (2.39, "2.39:1 widescreen framing")):
        if abs(ratio - expected) <= tolerance:
            return label
    return f"{ratio:.3f}:1 unclassified"


def desqueeze_dimensions(width, height, squeeze):
    if min(width, height) <= 0 or not np.isfinite(squeeze) or squeeze <= 0:
        raise ValueError("positive dimensions and finite squeeze required")
    return round(width * squeeze), height


def load_preset(name, preset_dir=None):
    if not name or Path(name).name != name or name in {".", ".."}:
        raise ValueError("preset name must be a simple filename stem")
    root = Path(preset_dir) if preset_dir else Path(__file__).with_name("presets")
    path = root / (name if name.endswith(".json") else f"{name}.json")
    if path.resolve().parent != root.resolve():
        raise ValueError("preset path escapes preset directory")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("preset must be a JSON object")
    return data


def apply_preset(image, name, preset_dir=None, seed=None):
    preset = load_preset(name, preset_dir)
    allowed = {"contrast", "saturation", "shadow_lift", "highlight_compression", "grain",
               "shadow_tint", "highlight_tint"}
    parameters = {key: value for key, value in preset.items() if key in allowed}
    return film_tone(image, seed=seed, **parameters)


def flatten_cels(image, levels=8):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim < 1 or values.shape[-1] != 3 or not np.isfinite(values).all() or levels < 2:
        raise ValueError("expected finite RGB values and levels >= 2")
    return np.round(np.clip(values, 0.0, 1.0) * (levels - 1)) / (levels - 1)


def extract_line_art(image, threshold=0.12):
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 3 or values.shape[-1] != 3 or not np.isfinite(values).all():
        raise ValueError("expected finite HxWx3 RGB image")
    if not np.isfinite(threshold) or threshold < 0:
        raise ValueError("threshold must be finite and non-negative")
    luminance = values @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    gradient_y, gradient_x = np.gradient(luminance)
    return np.hypot(gradient_x, gradient_y) >= threshold
