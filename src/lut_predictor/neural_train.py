"""Training loop for the independent neural LUT research track.

This module is research scaffolding. It:

- trains from random initialization on synthetic (or user-supplied) data
- records reproducible seeds, config, and provenance
- saves atomic checkpoints with explicit "not production" metadata
- never downloads weights or external models

A short CPU smoke run validates architecture + gradients + checkpointing.
It does **not** produce a production-quality film LUT predictor.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from .neural import apply_lut_torch, build_model, count_parameters
from .neural_checkpoint import load_checkpoint, save_checkpoint
from .neural_dataset import (
    Subset,
    SyntheticLutDataset,
    train_val_split,
)


@dataclass
class TrainConfig:
    lut_size: int = 17
    channels: int = 16
    image_size: int = 32
    dataset_length: int = 64
    batch_size: int = 4
    epochs: int = 2
    lr: float = 1e-3
    seed: int = 0
    val_ratio: float = 0.25
    device: str = "cpu"
    output_dir: str = "runs/neural_research"
    num_workers: int = 0
    log_every: int = 1
    # Loss weights
    l1_weight: float = 1.0
    # Research disclaimer embedded in every run
    note: str = (
        "RESEARCH RUN — synthetic inverse-transform recovery only. "
        "Not a production model. Not film-stock matching."
    )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def set_seed(seed: int) -> None:
    import random

    import numpy as np
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def reconstruction_loss(pred, target, l1_weight: float = 1.0):
    """L1 reconstruction loss between LUT-applied image and ground truth."""
    import torch.nn.functional as F

    return l1_weight * F.l1_loss(pred, target)


def evaluate(model, loader, device: str, l1_weight: float = 1.0) -> dict[str, float]:
    import torch

    model.eval()
    total = 0.0
    n = 0
    with torch.no_grad():
        for ref, tgt, gt in loader:
            ref = ref.to(device)
            tgt = tgt.to(device)
            gt = gt.to(device)
            lut = model(ref, tgt)
            out = apply_lut_torch(tgt, lut)
            loss = reconstruction_loss(out, gt, l1_weight=l1_weight)
            total += float(loss.item()) * ref.shape[0]
            n += ref.shape[0]
    return {"val_l1": total / max(n, 1)}


def train(config: TrainConfig | None = None) -> dict[str, Any]:
    """Run a research training loop. Returns a summary dict."""
    import torch
    from torch.utils.data import DataLoader

    cfg = config or TrainConfig()
    set_seed(cfg.seed)

    device = cfg.device
    if device.startswith("cuda") and not torch.cuda.is_available():
        device = "cpu"

    out_dir = Path(cfg.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Dataset — synthetic by default (no external assets)
    full = SyntheticLutDataset(
        length=cfg.dataset_length,
        image_size=cfg.image_size,
        seed=cfg.seed,
        as_torch=True,
    )
    train_idx, val_idx = train_val_split(full, val_ratio=cfg.val_ratio, seed=cfg.seed)
    train_ds = Subset(full, train_idx)
    val_ds = Subset(full, val_idx)

    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        drop_last=False,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
    )

    model = build_model(
        lut_size=cfg.lut_size,
        channels=cfg.channels,
        pretrained_backbone=False,
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)

    history: list[dict[str, float]] = []
    best_val = float("inf")
    best_path = out_dir / "best.pt"
    last_path = out_dir / "last.pt"
    t0 = time.time()
    global_step = 0

    provenance = {
        "dataset": "SyntheticLutDataset",
        "objective": "inverse_color_transform_recovery",
        "dataset_length": cfg.dataset_length,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "param_count": count_parameters(model),
    }

    for epoch in range(cfg.epochs):
        model.train()
        running = 0.0
        seen = 0
        for ref, tgt, gt in train_loader:
            ref = ref.to(device)
            tgt = tgt.to(device)
            gt = gt.to(device)
            lut = model(ref, tgt)
            out = apply_lut_torch(tgt, lut)
            loss = reconstruction_loss(out, gt, l1_weight=cfg.l1_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            running += float(loss.item()) * ref.shape[0]
            seen += ref.shape[0]
            global_step += 1

        train_l1 = running / max(seen, 1)
        val_metrics = evaluate(model, val_loader, device, l1_weight=cfg.l1_weight)
        row = {"epoch": epoch, "train_l1": train_l1, **val_metrics}
        history.append(row)

        if cfg.log_every and (epoch % cfg.log_every == 0):
            print(
                f"[research] epoch={epoch} train_l1={train_l1:.5f} "
                f"val_l1={val_metrics['val_l1']:.5f}"
            )

        # Always save last
        save_checkpoint(
            last_path,
            model,
            optimizer=opt,
            epoch=epoch,
            global_step=global_step,
            metrics=row,
            config=cfg.to_dict(),
            provenance=provenance,
        )
        if val_metrics["val_l1"] < best_val:
            best_val = val_metrics["val_l1"]
            save_checkpoint(
                best_path,
                model,
                optimizer=opt,
                epoch=epoch,
                global_step=global_step,
                metrics=row,
                config=cfg.to_dict(),
                provenance=provenance,
            )

    elapsed = time.time() - t0
    summary = {
        "status": "research_smoke_complete",
        "note": cfg.note,
        "epochs": cfg.epochs,
        "best_val_l1": best_val,
        "elapsed_sec": elapsed,
        "device": device,
        "param_count": count_parameters(model),
        "history": history,
        "best_checkpoint": str(best_path),
        "last_checkpoint": str(last_path),
        "production_weights": False,
    }
    (out_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n", encoding="utf-8"
    )
    return summary


def resume_and_eval(
    checkpoint_path: str | Path,
    *,
    lut_size: int = 17,
    channels: int = 16,
    device: str = "cpu",
    eval_batches: int = 4,
    seed: int = 0,
) -> dict[str, float]:
    """Load a research checkpoint and run a short evaluation on synthetic data."""
    from torch.utils.data import DataLoader

    model = build_model(lut_size=lut_size, channels=channels, pretrained_backbone=False)
    info = load_checkpoint(checkpoint_path, model, map_location=device)
    model.to(device)
    model.eval()

    ds = SyntheticLutDataset(length=max(eval_batches * 4, 8), image_size=32, seed=seed)
    loader = DataLoader(ds, batch_size=4, shuffle=False)
    metrics = evaluate(model, loader, device)
    metrics["resumed_epoch"] = float(info["epoch"])
    return metrics


def main(argv: Sequence[str] | None = None) -> int:
    import argparse

    p = argparse.ArgumentParser(
        description=(
            "Neural LUT research training (synthetic inverse-transform recovery). "
            "Produces experimental checkpoints only — not production weights."
        )
    )
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--lut-size", type=int, default=17, choices=[17, 33, 65])
    p.add_argument("--channels", type=int, default=16)
    p.add_argument("--image-size", type=int, default=32)
    p.add_argument("--dataset-length", type=int, default=64)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", default="cpu")
    p.add_argument("--output-dir", default="runs/neural_research")
    p.add_argument(
        "--resume-eval",
        default=None,
        help="If set, load this checkpoint and evaluate only (no training).",
    )
    args = p.parse_args(list(argv) if argv is not None else None)

    if args.resume_eval:
        m = resume_and_eval(
            args.resume_eval,
            lut_size=args.lut_size,
            channels=args.channels,
            device=args.device,
            seed=args.seed,
        )
        print(json.dumps(m, indent=2))
        return 0

    cfg = TrainConfig(
        lut_size=args.lut_size,
        channels=args.channels,
        image_size=args.image_size,
        dataset_length=args.dataset_length,
        batch_size=args.batch_size,
        epochs=args.epochs,
        lr=args.lr,
        seed=args.seed,
        device=args.device,
        output_dir=args.output_dir,
    )
    summary = train(cfg)
    print(json.dumps({k: v for k, v in summary.items() if k != "history"}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
