import numpy as np
import pytest

from lut_predictor.neural_dataset import (
    SyntheticLUTDataset,
    SyntheticLutDataset,
    partition_source_indices,
    train_val_split,
)


def test_partition_source_indices_disjoint():
    train, val, test = partition_source_indices(20, val_ratio=0.2, test_ratio=0.1, seed=0)
    assert set(train).isdisjoint(val)
    assert set(train).isdisjoint(test)
    assert set(val).isdisjoint(test)
    assert sorted(train + val + test) == list(range(20))


def test_partition_deterministic():
    a = partition_source_indices(16, val_ratio=0.25, seed=3)
    b = partition_source_indices(16, val_ratio=0.25, seed=3)
    c = partition_source_indices(16, val_ratio=0.25, seed=4)
    assert a == b
    assert a != c


def test_synthetic_lut_dataset_distinct_and_reproducible():
    images = np.random.default_rng(5).random((4, 12, 12, 3), dtype=np.float32)
    ds = SyntheticLUTDataset(images, length=4, seed=2)
    ref, tgt, expected = ds[0]
    assert not np.array_equal(ref, tgt)
    assert expected.shape == (17, 17, 17, 3)
    ref2, tgt2, exp2 = SyntheticLUTDataset(images, length=4, seed=2)[0]
    assert np.allclose(ref, ref2) and np.allclose(tgt, tgt2) and np.allclose(expected, exp2)
    ref3, _, _ = SyntheticLUTDataset(images, length=4, seed=9)[0]
    assert not np.allclose(ref, ref3)


def test_synthetic_lut_dataset_rejects_bad_input():
    with pytest.raises(ValueError):
        SyntheticLUTDataset(np.zeros((1, 4, 4, 3), dtype=np.float32), length=4)
    with pytest.raises(ValueError):
        SyntheticLUTDataset(np.ones((2, 4, 4, 3), dtype=np.float32) * 2.0, length=4)


def test_train_val_split_no_leakage():
    ds = SyntheticLutDataset(length=20, image_size=16, seed=0, as_torch=False)
    tr, va = train_val_split(ds, val_ratio=0.25, seed=0)
    assert set(tr).isdisjoint(set(va))
    assert len(tr) + len(va) == 20
