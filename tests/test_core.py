import numpy as np
import pytest
from lut_predictor.effects import adaptive_strength, apply_preset, classify_aspect, film_tone
from lut_predictor.lut import LUT3D, apply_lut, identity_lut
from lut_predictor.reference import analyze_reference, build_lut


def test_identity_cube_roundtrip_and_boundaries(tmp_path):
    rng = np.random.default_rng(3)
    image = rng.random((8, 9, 3), dtype=np.float32)
    samples = np.vstack((image.reshape(-1, 3), [[0, 0, 0], [1, 1, 1], [1, 0, 0],
                                                [0, 1, 0], [0, 0, 1], [1, 0.25, 0.75]]))
    lut = identity_lut(17)
    assert np.allclose(apply_lut(samples, lut), samples, atol=1e-6)
    path = tmp_path / "identity.cube"
    lut.to_cube(path)
    assert np.allclose(LUT3D.from_cube(path).table, lut.table, atol=1e-7)


def test_reference_and_effects():
    image = np.full((8, 8, 3), 0.4, dtype=np.float32)
    stats = analyze_reference(image)
    assert stats.sample_count == 64
    assert build_lut(stats, 17).size == 17
    assert adaptive_strength(image, image) == pytest.approx(1.0)
    assert np.array_equal(film_tone(image, grain=0.01, seed=4),
                          film_tone(image, grain=0.01, seed=4))
    assert np.isfinite(apply_preset(image, "body_snatchers_1956", seed=1)).all()
    assert "not provenance" in classify_aspect(2000, 1000)


def test_invalid_inputs(tmp_path):
    with pytest.raises(ValueError):
        analyze_reference(np.empty((0, 4, 3), dtype=np.float32))
    with pytest.raises(ValueError):
        analyze_reference(np.full((2, 2, 3), np.nan, dtype=np.float32))
    path = tmp_path / "bad.cube"
    path.write_text("LUT_3D_SIZE 17\nLUT_1D_SIZE 2\n", encoding="utf-8")
    with pytest.raises(ValueError):
        LUT3D.from_cube(path)
    with pytest.raises(ValueError):
        apply_preset(np.zeros((2, 2, 3), dtype=np.float32), "../LICENSE")


def test_neural_is_lazy():
    # Importing the public classical package must not require torch.
    import lut_predictor
    assert callable(lut_predictor.build_lut)
