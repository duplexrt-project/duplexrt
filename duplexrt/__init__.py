"""DuplexRT: Fast real-time serving engine for full-duplex omni models."""

from .api import (
    DeclaredStage,
    OmniModel,
    PagedKVHandle,
    RecurrentStateHandle,
    SessionSpec,
    StreamHandle,
)
from .backends import BackendDevice, create_backend
from .checkpoints import (
    MappedWeightArchive,
    SafetensorsArchive,
    ensure_checkpoint_ready,
    resolve_model_artifacts,
)
from .models.chat_session import ChatOutputPacket, ChatSession, ModelFrontendAdapter
from .models.registry import register_hf_architecture
from .runtime import DeliveredOutput, EmittedChunk, Engine, LLM, LiveSession, StageExecutionContext
from .sampling import GenerationOutput, SamplingParams
from .server import DuplexRTService, create_http_server

__version__ = "0.1.0"

__all__ = [
    "BackendDevice",
    "ChatOutputPacket",
    "ChatSession",
    "DeclaredStage",
    "DeliveredOutput",
    "DuplexRTService",
    "EmittedChunk",
    "Engine",
    "GenerationOutput",
    "LLM",
    "LiveSession",
    "MappedWeightArchive",
    "ModelFrontendAdapter",
    "OmniModel",
    "PagedKVHandle",
    "RecurrentStateHandle",
    "SafetensorsArchive",
    "SamplingParams",
    "SessionSpec",
    "StageExecutionContext",
    "StreamHandle",
    "create_backend",
    "create_http_server",
    "ensure_checkpoint_ready",
    "register_hf_architecture",
    "resolve_model_artifacts",
]
