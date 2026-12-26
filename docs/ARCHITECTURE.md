# Architecture

## Classical path (always available)

```
reference image → analyze_reference → build_lut → LUT3D / .cube → apply_lut
```

Optional: `effects` (film_tone, adaptive_strength, aspect helpers), `presets/`,
`animation/cel_processor`, `cli`.

PyTorch is **not** required.

## Neural LUT Predictor (optional research)

```
reference + target tensors
        ↓
dual CNN encoders → fusion → MLP head → LUT (N³×3)
        ↓
differentiable trilinear apply → reconstruction loss
```

Modules:

| Module | Role |
|--------|------|
| `neural.py` | `build_model`, `apply_lut_torch`, `count_parameters` |
| `neural_dataset.py` | Synthetic datasets + source-disjoint partition helper |
| `neural_train.py` | Full research training loop + CLI |
| `neural_training.py` | Thin `train_synthetic` compatibility API |
| `neural_checkpoint.py` | Torch state_dict + metadata sidecar |
| `neural_inference.py` | Predict → classical `LUT3D` bridge |
| `safe_checkpoint.py` | NumPy npz checkpoints (no pickle objects) |

No production weights are shipped. Synthetic training validates plumbing only.
