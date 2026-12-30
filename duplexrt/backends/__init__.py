"""Hardware execution backends for DuplexRT."""

from __future__ import annotations

import sys
from .base import BackendDevice, CausalMetadataSlot, KVPoolBuffers, QuantizedLinearHandle


def create_backend(name: str = "auto", device_id: int = 0) -> BackendDevice:
    if name == "auto":
        if sys.platform == "darwin":
            name = "metal"
        else:
            name = "cuda"

    if name == "metal":
        from .metal_backend import MetalBackend

        return MetalBackend()
    if name == "cuda":
        from .cuda_backend import CudaBackend

        return CudaBackend(device_id=device_id)
    raise ValueError(f"Unknown backend '{name}'. Expected 'metal', 'cuda', or 'auto'.")


__all__ = [
    "BackendDevice",
    "CausalMetadataSlot",
    "KVPoolBuffers",
    "QuantizedLinearHandle",
    "create_backend",
]
