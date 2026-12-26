# lut-predictor

Reference-guided classical 3D LUT construction and cinematic grading, with a separate optional neural research track.

## Install
```bash
python -m pip install -e ".[dev]"
python -m pip install -e ".[neural]"  # optional PyTorch research
```

The classical path requires NumPy only. Pillow is used by CLI image commands. PyTorch is imported lazily and never required for classical LUT use.

## Python
```python
import numpy as np
from lut_predictor import analyze_reference, build_lut, apply_lut, LUT3D
reference = np.asarray(...)  # HxWx3 RGB float values in [0,1]
look = build_lut(analyze_reference(reference), size=33, strength=0.8)
graded = apply_lut(reference, look)
look.to_cube("look.cube")
loaded = LUT3D.from_cube("look.cube")
```

## CLI
- `lut-predictor analyze-reference reference.png`
- `lut-predictor build-lut reference.png --size 33 --output look.cube`
- `lut-predictor apply-lut input.png look.cube --output graded.png`

Presets are creative interpretations, not exact stock reproductions. The Body Snatchers profile is an original restrained mid-century science-fiction palette, not a reconstruction of the 1956 film's negative, print stock, or lab process. A 2.00:1 frame is Superscope-compatible framing only, not historical proof; aspect ratio never proves Panavision capture.

No model weights are downloaded automatically. DeOldify and RAFT are not silently installed or provisioned. The neural model is experimental and has no production weights. See docs/LIMITATIONS.md, docs/NEURAL_LUT_SCOPE.md and docs/WEIGHTS_LICENSE.md.

Run `python -m pip install -e ".[dev]"`, `ruff check .`, and `pytest -q`.
