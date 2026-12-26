import numpy as np
import pytest

from lut_predictor.safe_checkpoint import load_numpy_checkpoint, save_numpy_checkpoint
from lut_predictor.video_io import inspect_video


def test_safe_checkpoint_roundtrip(tmp_path):
    path = tmp_path / "checkpoint.npz"
    save_numpy_checkpoint(path, {"weights": np.arange(4, dtype=np.float32)}, {"epoch": 3})
    arrays, metadata = load_numpy_checkpoint(path)
    assert np.array_equal(arrays["weights"], np.arange(4, dtype=np.float32))
    assert metadata == {"epoch": 3}


def test_checkpoint_rejects_object_arrays(tmp_path):
    with pytest.raises(ValueError):
        save_numpy_checkpoint(tmp_path / "bad.npz", {"unsafe": np.array([object()])}, {})


def test_video_missing_file():
    with pytest.raises(FileNotFoundError):
        inspect_video(tmp_path_missing())


def tmp_path_missing():
    return "definitely-not-a-real-media-file.mp4"
