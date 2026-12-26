import numpy as np
import pytest

from lut_predictor.lut import LUT3D, apply_lut, identity_lut


@pytest.mark.parametrize("mode", ["trilinear", "tetrahedral"])
def test_identity_lut_sampling_matches_rgb(mode):
    image = np.random.default_rng(19).random((11, 13, 3), dtype=np.float32)
    result = apply_lut(image, identity_lut(17), interpolation=mode)
    assert np.allclose(result, image, atol=2e-6)


def test_tetrahedral_matches_affine_reference():
    lut = identity_lut(17)
    table = lut.table.copy()
    table[..., 0] = 0.25 + 0.5 * table[..., 0]
    table[..., 1] = 0.1 + 0.7 * table[..., 1]
    table[..., 2] = 0.9 - 0.4 * table[..., 2]
    transformed = LUT3D(table)
    image = np.random.default_rng(23).random((7, 9, 3), dtype=np.float32)
    expected = np.stack(
        [0.25 + 0.5 * image[..., 0], 0.1 + 0.7 * image[..., 1], 0.9 - 0.4 * image[..., 2]],
        axis=-1,
    )
    actual = apply_lut(image, transformed, interpolation="tetrahedral")
    assert np.allclose(actual, expected, atol=2e-6)


def test_unknown_interpolation_rejected():
    with pytest.raises(ValueError, match="interpolation"):
        apply_lut(np.zeros((1, 1, 3), dtype=np.float32), identity_lut(17), "nearest")
