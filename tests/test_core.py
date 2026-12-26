import numpy as np
from lut_predictor.effects import (
    adaptive_strength,
    classify_aspect,
    desqueeze_dimensions,
    extract_line_art,
    film_tone,
    flatten_cels,
)
from lut_predictor.lut import LUT3D, apply_lut, identity_lut
from lut_predictor.reference import analyze_reference, build_lut


def test_identity_and_cube(tmp_path):
    x = np.random.default_rng(2).random((4, 5, 3), dtype=np.float32)
    lut = identity_lut(17)
    assert np.allclose(apply_lut(x, lut), x, atol=1e-6)
    p = tmp_path / "x.cube"
    lut.to_cube(p)
    assert np.allclose(LUT3D.from_cube(p).table, lut.table)


def test_cube_roundtrip_all_sizes(tmp_path):
    for size in (17, 33, 65):
        lut = identity_lut(size)
        path = tmp_path / f"id_{size}.cube"
        lut.to_cube(path)
        loaded = LUT3D.from_cube(path)
        assert loaded.size == size
        assert np.allclose(loaded.table, lut.table, atol=1e-5)


def test_reference_effects():
    x = np.full((8, 8, 3), 0.4, dtype=np.float32)
    s = analyze_reference(x)
    assert build_lut(s, 17).size == 17 and 0 <= adaptive_strength(x, x) <= 1
    assert np.isfinite(film_tone(x, grain=0.01, seed=5)).all()


def test_geometry_animation():
    assert "2.00:1" in classify_aspect(2000, 1000)
    assert desqueeze_dimensions(1000, 1000, 2) == (2000, 1000)
    x = np.zeros((8, 8, 3), dtype=np.float32)
    assert flatten_cels(x).shape == x.shape and extract_line_art(x).shape == (8, 8)


def test_invalid_lut_rejected():
    with __import__("pytest").raises(ValueError):
        LUT3D(np.zeros((16, 16, 16, 3), dtype=np.float32))
    bad = np.full((17, 17, 17, 3), np.nan, dtype=np.float32)
    with __import__("pytest").raises(ValueError):
        LUT3D(bad)
