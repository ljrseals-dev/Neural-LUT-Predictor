"""Safe NumPy checkpoint archives; pickle loading is never used."""
import json
from pathlib import Path
import numpy as np


def save_numpy_checkpoint(path, arrays, metadata):
    destination = Path(path)
    if not arrays or any(not isinstance(key, str) or not key for key in arrays):
        raise ValueError("checkpoint arrays require non-empty string names")
    payload = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if (array.dtype.hasobject or not np.issubdtype(array.dtype, np.number)
                or not np.isfinite(array).all()):
            raise ValueError(f"unsafe or non-finite checkpoint array: {key}")
        payload[key] = array
    payload["__metadata_json__"] = np.frombuffer(
        json.dumps(metadata, sort_keys=True).encode("utf-8"), dtype=np.uint8)
    temporary = destination.with_name(destination.name + ".tmp")
    with temporary.open("wb") as stream:
        np.savez_compressed(stream, **payload)
    temporary.replace(destination)


def load_numpy_checkpoint(path):
    with np.load(Path(path), allow_pickle=False) as archive:
        if "__metadata_json__" not in archive.files:
            raise ValueError("checkpoint metadata missing")
        metadata = json.loads(archive["__metadata_json__"].tobytes().decode("utf-8"))
        arrays = {key: archive[key].copy() for key in archive.files if key != "__metadata_json__"}
    return arrays, metadata
