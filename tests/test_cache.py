import numpy as np
import pytest

from lut_predictor.cache import LUTAssetCache
from lut_predictor.lut import identity_lut


def _write_cube(path, lut):
    lut.to_cube(path)
    return path


def test_same_content_different_paths_reuses_asset(tmp_path):
    lut = identity_lut(17)
    first = _write_cube(tmp_path / "first.cube", lut)
    second = _write_cube(tmp_path / "second.cube", lut)
    cache = LUTAssetCache()
    a = cache.load(first)
    b = cache.load(second)
    assert a is b
    assert cache.hits == 1 and cache.misses == 1


def test_same_size_same_mtime_content_change_misses(tmp_path):
    path = _write_cube(tmp_path / "look.cube", identity_lut(17))
    cache = LUTAssetCache()
    first = cache.load(path)
    stat = path.stat()
    changed = path.read_text().replace("1 0 0", "0 0 0", 1)
    assert len(changed.encode()) == stat.st_size
    path.write_text(changed)
    import os
    os.utime(path, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    second = cache.load(path)
    assert first is not second
    assert cache.misses == 2


def test_interpolation_modes_do_not_collide(tmp_path):
    path = _write_cube(tmp_path / "look.cube", identity_lut(17))
    cache = LUTAssetCache()
    tri = cache.load(path, interpolation="trilinear")
    tetra = cache.load(path, interpolation="tetrahedral")
    assert tri is not tetra
    assert cache.entries == 2


def test_expected_size_checked_on_hit(tmp_path):
    path = _write_cube(tmp_path / "look.cube", identity_lut(17))
    cache = LUTAssetCache()
    cache.load(path, expected_size=17)
    with pytest.raises(ValueError, match="expected LUT size"):
        cache.load(path, expected_size=33)


def test_indented_domain_header_and_deleted_source(tmp_path):
    path = _write_cube(tmp_path / "look.cube", identity_lut(17))
    content = path.read_text().replace("DOMAIN_MAX", "   DOMAIN_MAX")
    path.write_text(content)
    cache = LUTAssetCache()
    lut = cache.load(path)
    path.unlink()
    assert np.allclose(lut.table[0, 0, 0], [0, 0, 0])
    assert not lut.table.flags.writeable


def test_corrupt_lut_rejected(tmp_path):
    path = tmp_path / "bad.cube"
    path.write_text("LUT_3D_SIZE 17\n0 0 0\n")
    with pytest.raises(ValueError, match="entries"):
        LUTAssetCache().load(path)


def test_eviction_does_not_invalidate_held_lut(tmp_path):
    first = _write_cube(tmp_path / "first.cube", identity_lut(17))
    second_lut = identity_lut(17)
    second_lut.table[..., 0] = 0.5
    second = _write_cube(tmp_path / "second.cube", second_lut)
    cache = LUTAssetCache(max_bytes=17**3 * 3 * 4)
    held = cache.load(first)
    cache.load(second)
    assert cache.entries == 1
    assert np.allclose(held.table[0, 0, 0], [0, 0, 0])
