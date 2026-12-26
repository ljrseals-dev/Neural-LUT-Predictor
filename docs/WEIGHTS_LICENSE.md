# Weights and third-party model license notes

## Shipped weights

This repository ships **no** neural network weight files.

## Research checkpoints you create

Checkpoints written under `runs/` (or any path you pass to `--output-dir`) are
experimental research artifacts. They are not production models. Before
distributing them, document:

- training data source and license
- random seed and config
- evaluation protocol

## Pretrained backbones

The research scaffold **rejects** `pretrained_backbone=True`. If you later
introduce an optional backbone with external weights, you must:

1. make the download opt-in and explicit
2. pin URL + hash
3. record the upstream license (e.g. BSD / Apache for torchvision ResNet)
4. never auto-download during classical installs

## Unsafe loading

Do not load arbitrary pickle checkpoints from untrusted sources. Prefer
`state_dict`-only files and `weights_only=True` where supported.
