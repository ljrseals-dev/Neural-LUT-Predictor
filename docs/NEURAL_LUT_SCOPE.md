# Neural LUT Predictor — research scope

## Status

The neural subsystem is an **independent research track**. It is not a drop-in
production upgrade of the classical pipeline.

| Item | Status |
|------|--------|
| Architecture definition | Implemented (dual lightweight CNN encoders + MLP LUT head) |
| Differentiable LUT application | Implemented |
| Self-supervised synthetic dataset | Implemented (inverse color-transform recovery) |
| Training loop + atomic checkpoints | Implemented |
| CPU training smoke test | Runnable via `python -m lut_predictor.neural_train` |
| Production / pretrained weights | **None shipped** |
| Real film-scan paired training | Not started (requires licensed data + compute) |
| Claim of superiority vs. any commercial system | **Not made** |

## Design boundary

- Architecture is independently designed. It is not copied from Deep Analog,
  StyleLUTNet, FilmAnalyzerNet, or other restricted / patent-pending work.
- `pretrained_backbone=True` is rejected so ImageNet (or other) weights are
  never pulled implicitly.
- Classical NumPy path never imports PyTorch.

## Learning objective (synthetic)

1. Draw a random global color transform T.
2. `reference` = clean image, `target` = T(clean), ground truth = clean.
3. Network predicts LUT L; loss is L1(`apply(L, target)`, clean).

This validates architecture, gradients, and checkpointing. It does **not**
learn real film-stock matching.

## Interface contract

Any neural predictor must output a LUT compatible with the classical path:

- shape `(N, N, N, 3)` with `N ∈ {17, 33, 65}`
- values in `[0, 1]`
- RGB channel order

Classical code consumes that LUT via `lut_predictor.lut.apply_lut` / `LUT3D`.

## Checkpoints

Checkpoints written by `neural_train` / `neural_checkpoint`:

- store **state_dict only** (not full pickled modules)
- carry sidecar `.meta.json` with format version, config, seed, provenance
- embed an explicit note: research artifact, not production weights

Do not load arbitrary untrusted pickle files.

## What remains out of scope for this foundation

- Licensed paired film-scan datasets
- Multi-GPU / multi-day training runs
- Perceptual / adversarial losses beyond L1 scaffolding
- Shipping binary weight files in the repository