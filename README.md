# Neural LUT Predictor

**lut-predictor** — classical 3D LUT construction plus an independent **Neural LUT Predictor** research track.

| Path | Role |
|------|------|
| Classical (NumPy) | Shipping foundation: reference stats → LUT build → `.cube` I/O → apply |
| Neural LUT Predictor | Research scaffolding: dual-encoder model, synthetic training, checkpoints |

**No production neural weights are shipped.** Training is a research milestone on synthetic inverse-transform data (or your own licensed data).

## Install

```bash
pip install -e .                 # classical only (NumPy)
pip install -e ".[dev]"          # + pytest, ruff
pip install -e ".[neural,dev]"   # + PyTorch for Neural LUT Predictor research
```

## Classical workflow

```python
from lut_predictor import analyze_reference, build_lut, apply_lut, LUT3D
import numpy as np

rgb = np.random.rand(64, 64, 3).astype(np.float32)
stats = analyze_reference(rgb)
lut = build_lut(stats, size=33)
out = apply_lut(rgb, lut)
lut.to_cube("look.cube")
```

Film presets under `presets/` are creative approximations, not exact stock emulations.
A 2.00:1 ratio is not proof of Superscope; widescreen is not proof of Panavision.

## Neural LUT Predictor (research)

```bash
# CPU smoke train on synthetic inverse-transform data
python -m lut_predictor.neural_train \
  --epochs 2 --device cpu --output-dir runs/neural_research
```

```python
# After training (or with a random init for shape checks only):
from lut_predictor.neural_inference import predict_lut_numpy, apply_predicted_lut
import numpy as np

ref = np.random.rand(64, 64, 3).astype(np.float32)
tgt = np.random.rand(64, 64, 3).astype(np.float32)
lut = predict_lut_numpy(ref, tgt, lut_size=17, channels=16)  # untrained unless checkpoint=
graded = apply_predicted_lut(tgt, lut)
```

Docs:

- `docs/NEURAL_LUT_SCOPE.md` — design boundary and status
- `docs/TRAINING.md` — research training
- `docs/WEIGHTS_LICENSE.md` — weight provenance
- `docs/LIMITATIONS.md`

## CLI

```bash
lut-predictor analyze-reference ref.png
lut-predictor build-lut ref.png --size 33 --output look.cube
lut-predictor apply-lut input.png look.cube --output graded.png
lut-predictor train --epochs 2 --device cpu
```

## Tests

```bash
pytest -q
ruff check src/lut_predictor/neural*.py tests/test_neural.py
```

Classical tests never require PyTorch. Neural tests skip when torch is absent.

## License

MIT — see `LICENSE`.
