"""Declarative streaming model interface for DuplexRT."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union

from .nn.layers import Layer


@dataclass(frozen=True)
class StreamHandle:
    stream_id: int
    name: str
    kind: str  # "external_input", "internal", "external_output"
    delivery_mode: str = "latest"
    output_behavior: str = "continuous"
    deadline_ms: float = 20.0


@dataclass(frozen=True)
class PagedKVHandle:
    arena_idx: int
    name: str
    num_layers: int
    num_kv_heads: int
    head_dim: int
    page_size: int
    max_pages: int
    rope_sections: Tuple[int, int, int] = (0, 0, 0)
    rope_base: float = 10000.0
    rope_half_split: bool = True
    rope_interleaved: bool | int = False


@dataclass(frozen=True)
class RecurrentStateHandle:
    arena_idx: int
    name: str
    slot_shape: Tuple[int, ...]
    max_slots: Optional[int] = None
    ring_capacity: int = 16
    reset_on_causal_reset: bool = False


_DEFAULT_STAGE_TOKEN_BUCKETS: Tuple[int, ...] = (
    1,
    16,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    1024,
    1280,
    1536,
    2048,
    3072,
    4096,
    8192,
    16384,
)


@dataclass
class DeclaredStage:
    stage_id: int
    name: str
    inputs: List[StreamHandle]
    outputs: List[StreamHandle]
    slices: List[Callable[..., Any]]
    urgent: bool = False
    preemption_slack_ms: float = 25.0
    batch_buckets: Tuple[int, ...] = (1, 2, 4, 8, 16)
    token_buckets: Tuple[int, ...] = _DEFAULT_STAGE_TOKEN_BUCKETS
    coalesced_fn: Optional[Callable[..., Any]] = None


class SessionSpec:
    """Collects stream, temporal state, and stage declarations for an OmniModel."""

    def __init__(self) -> None:
        self._next_stream_id = 0
        self.streams: List[StreamHandle] = []
        self.kv_handles: List[PagedKVHandle] = []
        self.recurrent_handles: List[RecurrentStateHandle] = []
        self.stages: List[DeclaredStage] = []

    def input_stream(
        self,
        name: str,
        mode: str = "latest",
    ) -> StreamHandle:
        if mode not in ("latest", "lossless"):
            raise ValueError(f"Input stream mode must be 'latest' or 'lossless', got '{mode}'")
        h = StreamHandle(
            stream_id=self._next_stream_id,
            name=name,
            kind="external_input",
            delivery_mode=mode,
        )
        self._next_stream_id += 1
        self.streams.append(h)
        return h

    def internal_stream(self, name: str) -> StreamHandle:
        h = StreamHandle(
            stream_id=self._next_stream_id,
            name=name,
            kind="internal",
            delivery_mode="lossless",
        )
        self._next_stream_id += 1
        self.streams.append(h)
        return h

    def output_stream(
        self,
        name: str,
        behavior: str = "continuous",
        deadline_ms: float = 20.0,
    ) -> StreamHandle:
        if behavior not in ("continuous", "discrete"):
            raise ValueError(
                f"Output stream behavior must be 'continuous' or 'discrete', got '{behavior}'"
            )
        h = StreamHandle(
            stream_id=self._next_stream_id,
            name=name,
            kind="external_output",
            output_behavior=behavior,
            deadline_ms=deadline_ms,
        )
        self._next_stream_id += 1
        self.streams.append(h)
        return h

    def paged_kv(
        self,
        name: str,
        num_layers: int,
        num_kv_heads: int,
        head_dim: int,
        page_size: int = 16,
        max_pages: int = 2048,
        rope_sections: Optional[Tuple[int, int, int]] = None,
        rope_base: float = 10000.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
    ) -> PagedKVHandle:
        if rope_sections is None:
            rope_sections = (head_dim // 2, 0, 0)
        t_p, h_p, w_p = (int(rope_sections[0]), int(rope_sections[1]), int(rope_sections[2]))
        if t_p < 0 or h_p < 0 or w_p < 0 or (t_p + h_p + w_p) > (head_dim // 2):
            raise ValueError(
                f"Invalid rope_sections={rope_sections} for head_dim={head_dim}"
            )
        h = PagedKVHandle(
            arena_idx=len(self.kv_handles),
            name=name,
            num_layers=num_layers,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            page_size=page_size,
            max_pages=max_pages,
            rope_sections=(t_p, h_p, w_p),
            rope_base=rope_base,
            rope_half_split=rope_half_split,
            rope_interleaved=rope_interleaved,
        )
        self.kv_handles.append(h)
        return h

    def recurrent_state(
        self,
        name: str,
        slot_shape: Sequence[int],
        max_slots: Optional[int] = None,
        ring_capacity: int = 16,
        *,
        reset_on_causal_reset: bool = False,
    ) -> RecurrentStateHandle:
        h = RecurrentStateHandle(
            arena_idx=len(self.recurrent_handles),
            name=name,
            slot_shape=tuple(int(s) for s in slot_shape),
            max_slots=max_slots,
            ring_capacity=ring_capacity,
            reset_on_causal_reset=bool(reset_on_causal_reset),
        )
        self.recurrent_handles.append(h)
        return h

    def add_stage(
        self,
        name: str,
        inputs: Sequence[StreamHandle],
        outputs: Sequence[StreamHandle],
        fn_or_slices: Union[Callable[..., Any], Sequence[Callable[..., Any]]],
        *,
        urgent: bool = False,
        preemption_slack_ms: float = 25.0,
        batch_buckets: Sequence[int] = (1, 2, 4, 8, 16),
        token_buckets: Sequence[int] = _DEFAULT_STAGE_TOKEN_BUCKETS,
        coalesced_fn: Optional[Callable[..., Any]] = None,
    ) -> DeclaredStage:
        slices = (
            list(fn_or_slices)
            if isinstance(fn_or_slices, (list, tuple))
            else [fn_or_slices]
        )
        st = DeclaredStage(
            stage_id=len(self.stages),
            name=name,
            inputs=list(inputs),
            outputs=list(outputs),
            slices=slices,
            urgent=urgent,
            preemption_slack_ms=preemption_slack_ms,
            batch_buckets=tuple(int(b) for b in batch_buckets),
            token_buckets=tuple(int(t) for t in token_buckets),
            coalesced_fn=coalesced_fn,
        )
        self.stages.append(st)
        return st


class OmniModel(Layer):
    """Base declarative OmniModel implemented purely with hardware-neutral layers & streams."""

    def configure(self, spec: SessionSpec) -> None:
        raise NotImplementedError("Subclasses must implement configure(spec: SessionSpec)")

    def adapt_checkpoint_weights(self, archive: Any) -> Any:
        """Optional hook mapping external checkpoint keys into this model's logical Layer tree."""
        return archive

    def wrap_session(self, session: Any) -> Any:
        """Optional hook wrapping a raw LiveSession with a model-family session adapter."""
        return session
