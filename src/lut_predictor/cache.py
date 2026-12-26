"""Content-addressed immutable LUT asset cache.

The cache hashes the complete source bytes on every load. Paths and file
metadata are deliberately not part of asset identity. Interpolation is a
separate cache dimension so algorithm variants cannot collide.
"""
from __future__ import annotations

import hashlib
from collections import OrderedDict
from pathlib import Path

import numpy as np

from .lut import LUT3D, SIZES

PARSER_VERSION = "cube-v1"


def _parse_cube_header(data: bytes, expected_size: int | None) -> tuple[int, tuple, tuple]:
    try:
        lines = data.decode("utf-8").splitlines()
    except UnicodeDecodeError as exc:
        raise ValueError("LUT must be UTF-8 text") from exc
    size = None
    domain_min = (0.0, 0.0, 0.0)
    domain_max = (1.0, 1.0, 1.0)
    for raw in lines:
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("TITLE"):
            continue
        parts = line.split()
        if parts[0] == "LUT_3D_SIZE":
            if len(parts) != 2:
                raise ValueError("malformed LUT_3D_SIZE")
            try:
                size = int(parts[1])
            except ValueError as exc:
                raise ValueError("invalid LUT_3D_SIZE") from exc
        elif parts[0] in ("DOMAIN_MIN", "DOMAIN_MAX"):
            if len(parts) != 4:
                raise ValueError(f"malformed {parts[0]}")
            try:
                values = tuple(float(v) for v in parts[1:])
            except ValueError as exc:
                raise ValueError(f"invalid {parts[0]}") from exc
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite {parts[0]}")
            if parts[0] == "DOMAIN_MIN":
                domain_min = values
            else:
                domain_max = values
        elif parts[0].startswith("LUT_1D"):
            raise ValueError("1D/mixed LUT unsupported")
    if size not in SIZES:
        raise ValueError("invalid LUT size")
    if expected_size is not None and size != expected_size:
        raise ValueError(f"expected LUT size {expected_size}, found {size}")
    if np.any(np.asarray(domain_max) <= np.asarray(domain_min)):
        raise ValueError("invalid LUT domain")
    return size, domain_min, domain_max


def _parse_cube(data: bytes, expected_size: int | None) -> LUT3D:
    size, domain_min, domain_max = _parse_cube_header(data, expected_size)
    rows: list[list[float]] = []
    for raw in data.decode("utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line or line.startswith("TITLE"):
            continue
        parts = line.split()
        if parts[0] in ("LUT_3D_SIZE", "DOMAIN_MIN", "DOMAIN_MAX"):
            continue
        if parts[0].startswith("LUT_1D"):
            raise ValueError("1D/mixed LUT unsupported")
        if len(parts) != 3:
            raise ValueError("malformed .cube row")
        try:
            row = [float(v) for v in parts]
        except ValueError as exc:
            raise ValueError("invalid .cube row") from exc
        if not np.isfinite(row).all():
            raise ValueError("non-finite .cube entry")
        rows.append(row)
    if len(rows) != size**3:
        raise ValueError(f"expected {size**3} LUT entries, found {len(rows)}")
    table = np.asarray(rows, dtype=np.float32).reshape(size, size, size, 3)
    # .cube data is red-fastest; the in-memory LUT uses R,G,B axes.
    table = table.transpose(2, 1, 0, 3)
    return LUT3D(table, domain_min, domain_max)


class LUTAssetCache:
    """Bounded LRU cache of parsed .cube LUTs.

    Every load reads and hashes source bytes, so same-size/same-mtime edits
    cannot produce stale hits. A returned LUT owns its table and remains
    usable if the source file is later removed or the cache evicts it.
    """

    def __init__(self, max_bytes: int = 256 * 1024 * 1024):
        if max_bytes <= 0:
            raise ValueError("max_bytes must be positive")
        self.max_bytes = int(max_bytes)
        self._items: OrderedDict[str, LUT3D] = OrderedDict()
        self._sizes: dict[str, int] = {}
        self.bytes_used = 0
        self.hits = 0
        self.misses = 0

    @staticmethod
    def content_digest(data: bytes) -> str:
        return hashlib.sha256(data).hexdigest()

    @staticmethod
    def _key(digest: str, interpolation: str, expected_size: int | None) -> str:
        mode = interpolation.lower()
        if mode not in {"trilinear", "tetrahedral"}:
            raise ValueError("interpolation must be trilinear or tetrahedral")
        material = f"{PARSER_VERSION}:{digest}:{mode}:{expected_size!r}".encode()
        return hashlib.sha256(material).hexdigest()

    def load(
        self,
        path: str | Path,
        *,
        expected_size: int | None = None,
        interpolation: str = "trilinear",
    ) -> LUT3D:
        source = Path(path)
        data = source.read_bytes()
        digest = self.content_digest(data)
        # Validate the header and expected size on every call, including hits.
        _parse_cube_header(data, expected_size)
        key = self._key(digest, interpolation, expected_size)
        cached = self._items.get(key)
        if cached is not None:
            self.hits += 1
            self._items.move_to_end(key)
            return cached
        self.misses += 1
        lut = _parse_cube(data, expected_size)
        lut.table.setflags(write=False)
        cost = int(lut.table.nbytes)
        if cost <= self.max_bytes:
            while self._items and self.bytes_used + cost > self.max_bytes:
                old_key, _ = self._items.popitem(last=False)
                self.bytes_used -= self._sizes.pop(old_key)
            self._items[key] = lut
            self._sizes[key] = cost
            self.bytes_used += cost
        return lut

    def clear(self) -> None:
        self._items.clear()
        self._sizes.clear()
        self.bytes_used = 0

    @property
    def entries(self) -> int:
        return len(self._items)
