# Neural research training

Install PyTorch explicitly with `python -m pip install -e ".[neural,dev]"`. Use `SyntheticLUTDataset` and `train_synthetic` for a small controlled smoke experiment. Training is seeded, split into train and validation subsets, and defaults to CPU.

The synthetic task uses known channel-wise affine transforms. Do not report it as film-colorization training or evidence of convergence. Real datasets require documented rights, pair integrity, and source-identity-disjoint splits. Model weights should be stored in a safe tensor format; arbitrary pickle checkpoints are not supported by this package.
