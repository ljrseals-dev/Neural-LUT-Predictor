"""Neural research track tests — architecture, gradients, dataset, checkpoint, smoke train."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from lut_predictor.neural import apply_lut_torch, build_model, count_parameters
from lut_predictor.neural_checkpoint import load_checkpoint, read_metadata, save_checkpoint
from lut_predictor.neural_dataset import (
    SyntheticLutDataset,
    apply_color_transform,
    make_synthetic_image,
    train_val_split,
)
from lut_predictor.neural_train import TrainConfig, resume_and_eval, train


def test_shape_and_gradients():
    m = build_model(17, 8)
    a = torch.rand(1, 3, 32, 32)
    table = m(a, a)
    assert table.shape == (1, 17, 17, 17, 3)
    assert table.min() >= 0 and table.max() <= 1
    x = torch.rand(1, 3, 8, 8, requires_grad=True)
    apply_lut_torch(x, table).mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all()


def test_pretrained_backbone_rejected():
    with pytest.raises(ValueError, match="pretrained_backbone"):
        build_model(17, 8, pretrained_backbone=True)


def test_invalid_lut_size():
    with pytest.raises(ValueError):
        build_model(16, 8)


def test_param_count_positive():
    m = build_model(17, 8)
    assert count_parameters(m) > 1000


def test_synthetic_dataset_shapes_and_objective():
    ds = SyntheticLutDataset(length=4, image_size=32, seed=1, as_torch=True)
    assert len(ds) == 4
    ref, tgt, gt = ds[0]
    assert ref.shape == (3, 32, 32)
    assert tgt.shape == ref.shape and gt.shape == ref.shape
    # Ground truth equals reference (inverse recovery objective)
    assert torch.allclose(ref, gt)
    # Target should differ from reference under a non-identity transform
    # (probabilistically true; seed 1 yields a non-trivial transform)
    assert not torch.allclose(ref, tgt, atol=1e-3)


def test_color_transform_changes_image():
    rng = __import__("random").Random(0)
    img = make_synthetic_image(48, rng=rng)
    t = {
        "r_gain": 1.2,
        "g_gain": 0.8,
        "b_gain": 1.1,
        "sat": 1.3,
        "contrast": 1.15,
        "shadow_shift": 0.05,
        "highlight_shift": -0.03,
    }
    out = apply_color_transform(img, t)
    assert out.shape == img.shape
    assert not np.allclose(img, out, atol=1e-4)
    assert out.min() >= 0 and out.max() <= 1


def test_train_val_split_no_leakage():
    ds = SyntheticLutDataset(length=20, image_size=16, seed=0)
    tr, va = train_val_split(ds, val_ratio=0.25, seed=0)
    assert set(tr).isdisjoint(set(va))
    assert len(tr) + len(va) == 20
    assert len(va) >= 1 and len(tr) >= 1


def test_checkpoint_roundtrip(tmp_path):
    m = build_model(17, 8)
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    path = tmp_path / "ckpt.pt"
    save_checkpoint(
        path,
        m,
        optimizer=opt,
        epoch=3,
        global_step=12,
        metrics={"val_l1": 0.1},
        config={"lut_size": 17, "channels": 8, "seed": 0},
        provenance={"dataset": "SyntheticLutDataset"},
    )
    assert path.is_file()
    meta = read_metadata(path)
    assert "RESEARCH" in meta["note"].upper() or "research" in meta["note"].lower()
    assert meta["format_version"] == 1
    assert meta["objective"] == "inverse_color_transform_recovery"

    m2 = build_model(17, 8)
    info = load_checkpoint(path, m2, map_location="cpu")
    assert info["epoch"] == 3
    # Weights match
    for a, b in zip(m.parameters(), m2.parameters()):
        assert torch.allclose(a, b)


def test_training_smoke(tmp_path):
    """CPU smoke: forward, loss, backward, checkpoint. Not a quality claim."""
    cfg = TrainConfig(
        lut_size=17,
        channels=8,
        image_size=24,
        dataset_length=16,
        batch_size=4,
        epochs=1,
        lr=1e-3,
        seed=0,
        val_ratio=0.25,
        device="cpu",
        output_dir=str(tmp_path / "run"),
    )
    summary = train(cfg)
    assert summary["production_weights"] is False
    assert summary["status"] == "research_smoke_complete"
    assert Path(summary["best_checkpoint"]).is_file()
    assert Path(summary["last_checkpoint"]).is_file()
    assert summary["best_val_l1"] >= 0
    # Resume eval path
    metrics = resume_and_eval(
        summary["best_checkpoint"],
        lut_size=17,
        channels=8,
        device="cpu",
        seed=0,
    )
    assert "val_l1" in metrics
    assert np.isfinite(metrics["val_l1"])


def test_lut_apply_identity_approx():
    """Identity LUT leaves image nearly unchanged."""
    n = 17
    r = torch.linspace(0, 1, n)
    R, G, B = torch.meshgrid(r, r, r, indexing="ij")
    table = torch.stack([R, G, B], dim=-1).unsqueeze(0)  # 1,N,N,N,3
    img = torch.rand(1, 3, 16, 16)
    out = apply_lut_torch(img, table)
    assert torch.allclose(out, img, atol=2e-2)


def test_neural_inference_bridge():
    from lut_predictor.lut import LUT3D
    from lut_predictor.neural_inference import apply_predicted_lut, predict_lut_numpy

    ref = np.random.default_rng(0).random((32, 32, 3), dtype=np.float32)
    tgt = np.random.default_rng(1).random((32, 32, 3), dtype=np.float32)
    lut = predict_lut_numpy(ref, tgt, lut_size=17, channels=8)
    assert isinstance(lut, LUT3D)
    assert lut.size == 17
    out = apply_predicted_lut(tgt, lut)
    assert out.shape == tgt.shape
    assert np.isfinite(out).all()


def test_pr_compatible_train_synthetic():
    from lut_predictor.neural_training import train_synthetic
    images = np.random.default_rng(7).random((4, 12, 12, 3), dtype=np.float32)
    __model, history = train_synthetic(images, epochs=1, batch_size=2, seed=3)
    assert history[0]["epoch"] == 1
    assert np.isfinite(history[0]["train_l1"])
    assert np.isfinite(history[0]["validation_l1"])
