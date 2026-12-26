"""Compatibility wrapper for PR #2-style synthetic training entrypoints.

Prefer ``lut_predictor.neural_train`` for the full research training system.
This module preserves the simpler ``train_synthetic`` API expected by older tests.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def train_synthetic(
    images: np.ndarray,
    *,
    epochs: int = 1,
    batch_size: int = 2,
    seed: int = 0,
    lut_size: int = 17,
    channels: int = 8,
    lr: float = 1e-3,
) -> tuple[Any, list[dict[str, float]]]:
    """CPU research smoke train on provided RGB images in [0, 1].

    Returns (model, history). Does not produce production weights.
    """
    import torch
    from torch.utils.data import DataLoader, Dataset

    from .neural import apply_lut_torch, build_model
    from .neural_dataset import SyntheticLUTDataset

    class _Wrap(Dataset):
        def __init__(self, base):
            self.base = base

        def __len__(self):
            return len(self.base)

        def __getitem__(self, i):
            ref, tgt, _expected_lut = self.base[i]
            # Convert HWC numpy to CHW torch; expected_lut is NxNxNx3
            ref_t = torch.from_numpy(np.asarray(ref, dtype=np.float32).transpose(2, 0, 1))
            tgt_t = torch.from_numpy(np.asarray(tgt, dtype=np.float32).transpose(2, 0, 1))
            # Reconstruction target is the reference (desired look)
            gt_t = ref_t.clone()
            return ref_t, tgt_t, gt_t

    ds = SyntheticLUTDataset(images, length=max(len(images) * 2, 8), seed=seed, lut_size=lut_size)
    # Simple half split by index (source-disjoint is handled when using
    # partition_source_indices on file-backed sets; here images are shared
    # synthetic tiles provided by the caller).
    n = len(ds)
    n_val = max(1, n // 4)
    train_idx = list(range(n_val, n))
    val_idx = list(range(n_val))

    class _Sub(Dataset):
        def __init__(self, base, indices):
            self.base = base
            self.indices = indices

        def __len__(self):
            return len(self.indices)

        def __getitem__(self, i):
            return self.base[self.indices[i]]

    wrapped = _Wrap(ds)
    train_loader = DataLoader(_Sub(wrapped, train_idx), batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(_Sub(wrapped, val_idx), batch_size=batch_size)

    torch.manual_seed(seed)
    model = build_model(lut_size=lut_size, channels=channels, pretrained_backbone=False)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        model.train()
        total, count = 0.0, 0
        for ref, tgt, gt in train_loader:
            lut = model(ref, tgt)
            out = apply_lut_torch(tgt, lut)
            loss = torch.nn.functional.l1_loss(out, gt)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            total += float(loss.item()) * ref.shape[0]
            count += ref.shape[0]
        train_l1 = total / max(count, 1)

        model.eval()
        vtotal, vcount = 0.0, 0
        with torch.no_grad():
            for ref, tgt, gt in val_loader:
                lut = model(ref, tgt)
                out = apply_lut_torch(tgt, lut)
                loss = torch.nn.functional.l1_loss(out, gt)
                vtotal += float(loss.item()) * ref.shape[0]
                vcount += ref.shape[0]
        val_l1 = vtotal / max(vcount, 1)
        history.append({"epoch": epoch, "train_l1": train_l1, "validation_l1": val_l1})

    return model, history
