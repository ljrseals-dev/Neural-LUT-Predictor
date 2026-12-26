"""Deterministic cel-style color flattening and line-art extraction."""
import numpy as np
from ..effects import extract_line_art, flatten_cels


def process_cel(image, levels=8, edge_threshold=0.12):
    values = np.asarray(image, dtype=np.float32)
    return {"color": flatten_cels(values, levels=levels),
            "line_art": extract_line_art(values, threshold=edge_threshold)}
