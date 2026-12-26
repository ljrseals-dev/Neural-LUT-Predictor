"""Honest capability boundary for optional GPU LUT acceleration."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from .lut import LUT3D


@dataclass(frozen=True)
class GPUBackendStatus:
    available: bool
    backend: str | None
    reason: str


class LUTGPUBackend(Protocol):
    """Contract for a future real GPU backend; no implementation is implied."""

    def upload_lut(self, lut: LUT3D, interpolation: str) -> object: ...
    def apply(self, image, resource: object): ...
    def release(self, resource: object) -> None: ...


def gpu_backend_status() -> GPUBackendStatus:
    """Return unavailable until a real backend is installed and verified."""
    return GPUBackendStatus(
        available=False,
        backend=None,
        reason="No verified GPU LUT backend is implemented in this package.",
    )
