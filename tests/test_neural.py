import numpy as np
import pytest

from lut_predictor.neural import apply_lut_torch, build_model
from lut_predictor.neural_dataset import SyntheticLUTDataset
from lut_predictor.neural_training import train_synthetic

torch = pytest.importorskip("torch")


def test_reference_conditioned_forward_and_gradient():
    model = build_model(17, channels=8)
    reference = torch.rand(1, 3, 24, 24)
    target = torch.rand(1, 3, 24, 24)
    table = model(reference, target)
    assert table.shape == (1, 17, 17, 17, 3)
    image = torch.rand(1, 3, 8, 8, requires_grad=True)
    apply_lut_torch(image, table).mean().backward()
    assert image.grad is not None
    assert torch.isfinite(image.grad).all()


def test_synthetic_dataset_has_distinct_conditioning():
    images = np.random.default_rng(5).random((4, 12, 12, 3), dtype=np.float32)
    reference, target, expected = SyntheticLUTDataset(images, length=4, seed=2)[0]
    assert not np.array_equal(reference, target)
    assert expected.shape == (17, 17, 17, 3)


def test_cpu_training_smoke():
    images = np.random.default_rng(7).random((4, 12, 12, 3), dtype=np.float32)
    model, history = train_synthetic(images, epochs=1, batch_size=2, seed=3)
    assert history[0]["epoch"] == 1
    assert np.isfinite(history[0]["train_l1"])
    assert np.isfinite(history[0]["validation_l1"])
    assert next(model.parameters()).device.type == "cpu"
