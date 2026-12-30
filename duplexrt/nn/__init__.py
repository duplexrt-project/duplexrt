"""Hardware-neutral logical layer library for DuplexRT."""

from .layers import (
    VALID_QUANT_TIERS,
    Embedding,
    GatedDeltaRecurrentBlock,
    Layer,
    Linear,
    MoE,
    RMSNorm,
    StreamingCausalConv1d,
    SwiGLUFFN,
    TemporalAttentionBlock,
    resolve_layer_precision,
)

__all__ = [
    "VALID_QUANT_TIERS",
    "Embedding",
    "GatedDeltaRecurrentBlock",
    "Layer",
    "Linear",
    "MoE",
    "RMSNorm",
    "StreamingCausalConv1d",
    "SwiGLUFFN",
    "TemporalAttentionBlock",
    "resolve_layer_precision",
]
