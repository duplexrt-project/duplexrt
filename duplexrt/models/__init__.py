"""Reference Omni Model Families built on DuplexRT's Declarative Narrow-Waist Interface."""

from .chat_session import ChatOutputPacket, ChatSession, ModelFrontendAdapter
from .dual_stage_omni import CoupledDualStageOmni, DualStageOmniConfig
from .hybrid_action_omni import StreamingActionOmniConfig, StreamingVideoActionOmni
from .ming_omni_moe import MingOmniMoeConfig, MingOmniMoeModel
from .qwen25_omni import Qwen25OmniConfig, Qwen25OmniModel
from .qwen3_5_vlm import Qwen35Config, Qwen35VLMModel
from .qwen3_omni_moe import AudioChunkPacket, Qwen3OmniMoeConfig, Qwen3OmniMoeModel
from .registry import (
    MingFrontendAdapter,
    Qwen25FrontendAdapter,
    Qwen35FrontendAdapter,
    build_registered_model,
    register_hf_architecture,
)
from .sync_duplex_omni import SyncDuplexOmniConfig, SynchronousFullDuplexOmni

__all__ = [
    "AudioChunkPacket",
    "ChatOutputPacket",
    "ChatSession",
    "CoupledDualStageOmni",
    "DualStageOmniConfig",
    "MingFrontendAdapter",
    "MingOmniMoeConfig",
    "MingOmniMoeModel",
    "ModelFrontendAdapter",
    "Qwen25FrontendAdapter",
    "Qwen25OmniConfig",
    "Qwen25OmniModel",
    "Qwen35Config",
    "Qwen35FrontendAdapter",
    "Qwen35VLMModel",
    "Qwen3OmniMoeConfig",
    "Qwen3OmniMoeModel",
    "StreamingActionOmniConfig",
    "StreamingVideoActionOmni",
    "SyncDuplexOmniConfig",
    "SynchronousFullDuplexOmni",
    "build_registered_model",
    "register_hf_architecture",
]
