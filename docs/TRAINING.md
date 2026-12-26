# Neural research training

## Prerequisites

```bash
pip install -e ".[neural,dev]"
```

Optional: Pillow, only if using `ImageFolderLutDataset` with real image files.

## Smoke train (CPU, synthetic data)

```bash
python -m lut_predictor.neural_train \
  --epochs 2 \
  --batch-size 4 \
  --dataset-length 64 \
  --image-size 32 \
  --channels 16 \
  --device cpu \
  --output-dir runs/neural_research
```

Expected artifacts:

- `runs/neural_research/best.pt`
- `runs/neural_research/last.pt`
- `runs/neural_research/*.meta.json`
- `runs/neural_research/summary.json` with `"production_weights": false`

## Resume evaluation only

```bash
python -m lut_predictor.neural_train \
  --resume-eval runs/neural_research/best.pt \
  --channels 16 \
  --lut-size 17 \
  --device cpu
```

## What success means

A successful smoke run means:

- dataset loads
- forward pass produces a finite LUT
- differentiable apply produces finite loss
- backward pass and optimizer step succeed
- checkpoint saves and reloads

It does **not** mean the model matches film, generalizes, or is production-ready.

## Reproducibility

`TrainConfig.seed` controls Python, NumPy, and Torch RNGs. Synthetic dataset
items are deterministic given `(seed, index)`.

## License / provenance

- No third-party model weights are downloaded by the training entrypoint.
- Checkpoints you produce are your artifacts; document their data provenance
  before any public release.
- See `docs/WEIGHTS_LICENSE.md` and `docs/NEURAL_LUT_SCOPE.md`.
