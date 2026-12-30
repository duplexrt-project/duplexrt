"""Native Qwen3.5 & Holo4 (Dense `qwen3_5` + Sparse MoE `qwen3_5_moe`) Adapter on DuplexRT's Narrow Waist.

Maps Qwen3.5 and Hcompany/Holo4-27B / Holo4-35B-A3B hybrid checkpoints onto DuplexRT's declarative
streams:
  - Preemptible sliced 27-layer Vision Transformer (`gelu_pytorch_tanh` blocks + `SpatialMerge` MLP)
    with frame-level hash deduplication and upstream global raster token ordering.
  - 3:1 Hybrid Causal Backbone combining `RingRecurrentArena`-backed grouped-value Gated-DeltaNet +
    streaming depthwise `conv1d` layers with `PagedKVArena`-backed partial-rotary (`0.25`) interleaved
    3D M-RoPE (`mrope_section=(11, 11, 10)`) gated full-attention layers, zero-centered `RMSNorm`,
    and either dense `SwiGLUFFN` (`Holo4-27B`) or 256-expert top-8 `MoE` + gated shared expert
    (`Holo4-35B-A3B`), with atomic microsecond `barge_in()` rollback across all arenas.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..api import OmniModel, PagedKVHandle, RecurrentStateHandle, SessionSpec, StreamHandle
from ..backends.base import BackendDevice
from ..checkpoints import MappedWeightArchive
from ..nn.layers import (
    Embedding,
    Layer,
    Linear,
    MoE,
    RMSNorm,
    StreamingCausalConv1d,
    SwiGLUFFN,
    _raw_or_f32,
)
from ..runtime import StageExecutionContext
from .ming_omni_moe import build_partial_rotary_head_perm
from .qwen3_omni_moe import Qwen3VisionLayer, Qwen3VisionPatchMerger
from .qwen_common import SEC_NS, VisionFramePacket

__all__ = ["Qwen35Config", "Qwen35VLMModel"]


def _bf16_or_num_to_f32(arr: np.ndarray) -> np.ndarray:
    if arr.dtype == np.uint16:
        return (arr.astype(np.uint32) << np.uint32(16)).view(np.float32)
    return arr.astype(np.float32)


@dataclass
class Qwen35Config:
    model_type: str = "qwen3_5"
    language_model_only: bool = False

    # Vision tower (27-layer Qwen3_5VisionModel, patch_size=16, spatial_merge_size=2)
    vision_depth: int = 27
    vision_dim: int = 1152
    vision_heads: int = 16
    vision_ffn_dim: int = 4304
    vision_out_dim: int = 5120
    vision_act: str = "gelu_pytorch_tanh"
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    window_size: int = 128
    num_position_embeddings: int = 2304
    vision_rope_theta: float = 10000.0

    # Hybrid Gated-DeltaNet + Gated Full-Attention Text Backbone
    vocab_size: int = 248320
    hidden_size: int = 5120
    num_hidden_layers: int = 64
    layer_types: Tuple[str, ...] = ()
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    attention_bias: bool = False

    # Gated-DeltaNet linear-attention parameters
    linear_conv_kernel_dim: int = 4
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128

    # Dense SwiGLU (`num_experts == 0`) or Sparse MoE (`num_experts > 0`)
    intermediate_size: int = 17408
    num_experts: int = 0
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512

    # Normalization, partial-rotary interleaved 3D M-RoPE & special tokens
    rms_norm_eps: float = 1e-6
    tie_word_embeddings: bool = False
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25
    mrope_interleaved: bool = True
    mrope_section: Tuple[int, int, int] = (11, 11, 10)
    image_token_id: int = 248056
    video_token_id: int = 248057
    vision_bos_token_id: int = 248053
    vision_eos_token_id: int = 248054
    eos_token_id: int = 248044

    # DuplexRT arena & slice parameters
    page_size: int = 16
    max_pages: int = 2048
    vision_slices: int = 16
    recurrent_ring_capacity: int = 16

    def __post_init__(self) -> None:
        if not self.layer_types:
            self.layer_types = tuple(
                "full_attention" if ((i + 1) % 4 == 0) else "linear_attention"
                for i in range(self.num_hidden_layers)
            )
        if len(self.layer_types) != self.num_hidden_layers:
            raise ValueError(
                f"layer_types length ({len(self.layer_types)}) != num_hidden_layers ({self.num_hidden_layers})"
            )
        for lt in self.layer_types:
            if lt not in ("linear_attention", "full_attention"):
                raise ValueError(f"Unsupported Qwen3.5 layer_type '{lt}'")
        if self.linear_key_head_dim != self.linear_value_head_dim:
            raise ValueError(
                f"linear_key_head_dim ({self.linear_key_head_dim}) != linear_value_head_dim ({self.linear_value_head_dim})"
            )
        if (
            self.linear_num_key_heads <= 0
            or self.linear_num_value_heads <= 0
            or (self.linear_num_value_heads % self.linear_num_key_heads) != 0
        ):
            raise ValueError(
                f"linear_num_value_heads ({self.linear_num_value_heads}) must be a positive multiple "
                f"of linear_num_key_heads ({self.linear_num_key_heads})"
            )

    @property
    def vision_head_dim(self) -> int:
        return self.vision_dim // self.vision_heads

    @property
    def patch_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def rotary_dim(self) -> int:
        return int(round(self.head_dim * self.partial_rotary_factor))

    @property
    def rotary_pairs(self) -> int:
        return self.rotary_dim // 2

    @property
    def effective_rope_base(self) -> float:
        r_dim = max(2, self.rotary_dim)
        if r_dim == self.head_dim:
            return float(self.rope_theta)
        return float(self.rope_theta) ** (float(self.head_dim) / float(r_dim))

    @property
    def rope_interleaved_mode(self) -> int:
        return 1 if self.mrope_interleaved else 0

    @property
    def num_full_attention_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "full_attention")

    @property
    def num_linear_attention_layers(self) -> int:
        return sum(1 for lt in self.layer_types if lt == "linear_attention")

    @classmethod
    def from_hf_config(
        cls,
        raw_cfg: Dict[str, Any],
        *,
        max_pages: int = 2048,
        vision_slices: int = 16,
    ) -> "Qwen35Config":
        tcfg = raw_cfg.get("text_config", raw_cfg)
        vcfg = raw_cfg.get("vision_config") or {}
        lm_only = bool(raw_cfg.get("language_model_only", not bool(vcfg)))

        hidden_sz = int(tcfg.get("hidden_size", 5120))
        q_heads = int(tcfg.get("num_attention_heads", 24))
        h_dim = int(tcfg.get("head_dim") or (hidden_sz // q_heads))
        rope_params = tcfg.get("rope_parameters") or tcfg.get("rope_scaling") or {}
        p_rot = float(rope_params.get("partial_rotary_factor", tcfg.get("partial_rotary_factor", 0.25)))
        rope_theta = float(rope_params.get("rope_theta", tcfg.get("rope_theta", 10_000_000.0)))
        mrope_inter = bool(rope_params.get("mrope_interleaved", True))
        rot_pairs = int(round(h_dim * p_rot)) // 2
        raw_mrope = rope_params.get("mrope_section")
        if isinstance(raw_mrope, (list, tuple)) and len(raw_mrope) == 3:
            mrope_sec = (int(raw_mrope[0]), int(raw_mrope[1]), int(raw_mrope[2]))
        elif rot_pairs == 32:
            mrope_sec = (11, 11, 10)
        else:
            hw_p = rot_pairs // 3
            mrope_sec = (rot_pairs - 2 * hw_p, hw_p, hw_p)

        n_layers = int(tcfg.get("num_hidden_layers", 64))
        interval = max(1, int(tcfg.get("full_attention_interval", 4)))
        raw_lt = tcfg.get("layer_types")
        if isinstance(raw_lt, (list, tuple)) and len(raw_lt) == n_layers:
            l_types = tuple(str(x) for x in raw_lt)
        else:
            l_types = tuple(
                "full_attention" if ((i + 1) % interval == 0) else "linear_attention"
                for i in range(n_layers)
            )

        p_sz = int(vcfg.get("patch_size", 16))
        m_sz = int(vcfg.get("spatial_merge_size", 2))
        v_rope = vcfg.get("rope_parameters") or {}
        raw_eos = tcfg.get("eos_token_id", raw_cfg.get("eos_token_id", 248044))
        eos_id = int(raw_eos[0]) if isinstance(raw_eos, (list, tuple)) else int(raw_eos)
        tie_emb = bool(
            tcfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
        )

        return cls(
            model_type=str(raw_cfg.get("model_type", "qwen3_5")),
            language_model_only=lm_only,
            vision_depth=int(vcfg.get("depth", 27)),
            vision_dim=int(vcfg.get("hidden_size", 1152)),
            vision_heads=int(vcfg.get("num_heads", 16)),
            vision_ffn_dim=int(vcfg.get("intermediate_size", 4304)),
            vision_out_dim=int(vcfg.get("out_hidden_size", hidden_sz)),
            vision_act=str(vcfg.get("hidden_act", "gelu_pytorch_tanh")),
            patch_size=p_sz,
            temporal_patch_size=int(vcfg.get("temporal_patch_size", 2)),
            spatial_merge_size=m_sz,
            window_size=p_sz * m_sz * 4,
            num_position_embeddings=int(vcfg.get("num_position_embeddings", 2304)),
            vision_rope_theta=float(v_rope.get("rope_theta", vcfg.get("rope_theta", 10000.0))),
            vocab_size=int(tcfg.get("vocab_size", 248320)),
            hidden_size=hidden_sz,
            num_hidden_layers=n_layers,
            layer_types=l_types,
            num_attention_heads=q_heads,
            num_key_value_heads=int(tcfg.get("num_key_value_heads", 4)),
            head_dim=h_dim,
            attention_bias=bool(tcfg.get("attention_bias", False)),
            linear_conv_kernel_dim=int(tcfg.get("linear_conv_kernel_dim", 4)),
            linear_num_key_heads=int(tcfg.get("linear_num_key_heads", 16)),
            linear_num_value_heads=int(tcfg.get("linear_num_value_heads", 48)),
            linear_key_head_dim=int(tcfg.get("linear_key_head_dim", 128)),
            linear_value_head_dim=int(tcfg.get("linear_value_head_dim", 128)),
            intermediate_size=int(tcfg.get("intermediate_size", 17408)),
            num_experts=int(tcfg.get("num_experts", 0) or 0),
            num_experts_per_tok=int(tcfg.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tcfg.get("moe_intermediate_size", 512)),
            shared_expert_intermediate_size=int(tcfg.get("shared_expert_intermediate_size", 0) or 0),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            tie_word_embeddings=tie_emb,
            rope_theta=rope_theta,
            partial_rotary_factor=p_rot,
            mrope_interleaved=mrope_inter,
            mrope_section=mrope_sec,
            image_token_id=int(raw_cfg.get("image_token_id", 248056)),
            video_token_id=int(raw_cfg.get("video_token_id", 248057)),
            vision_bos_token_id=int(raw_cfg.get("vision_start_token_id", 248053)),
            vision_eos_token_id=int(raw_cfg.get("vision_end_token_id", 248054)),
            eos_token_id=eos_id,
            max_pages=max_pages,
            vision_slices=vision_slices,
        )


def _build_qwen35_ffn(cfg: Qwen35Config) -> Layer:
    if cfg.num_experts > 0:
        return MoE(
            cfg.hidden_size,
            cfg.moe_intermediate_size,
            num_experts=cfg.num_experts,
            top_k=cfg.num_experts_per_tok,
            shared_expert_dim=cfg.shared_expert_intermediate_size,
            expert_tier="primary",
            shared_tier="dense",
        )
    return SwiGLUFFN(cfg.hidden_size, cfg.intermediate_size, quant_tier="primary")


class Qwen35FullAttentionLayer(Layer):
    """Gated full-attention decoder block (`q_proj` -> `[q, gate]`, `attn * sigmoid(gate)`) with 3D M-RoPE."""

    def __init__(self, cfg: Qwen35Config, kv_layer_idx: int) -> None:
        super().__init__()
        self.kv_layer_idx = kv_layer_idx
        self.num_q_heads = cfg.num_attention_heads
        self.num_kv_heads = cfg.num_key_value_heads
        self.head_dim = cfg.head_dim
        self.q_dim = self.num_q_heads * self.head_dim
        self.rope_sections = cfg.mrope_section
        self.rope_base = cfg.effective_rope_base
        self.rope_interleaved = cfg.rope_interleaved_mode

        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.q_proj = Linear(cfg.hidden_size, self.q_dim, bias=cfg.attention_bias, quant_tier="dense")
        self.q_gate_proj = Linear(
            cfg.hidden_size, self.q_dim, bias=cfg.attention_bias, quant_tier="dense"
        )
        self.k_proj = Linear(
            cfg.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=cfg.attention_bias,
            quant_tier="dense",
        )
        self.v_proj = Linear(
            cfg.hidden_size,
            self.num_kv_heads * self.head_dim,
            bias=cfg.attention_bias,
            quant_tier="dense",
        )
        self.q_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.k_norm = RMSNorm(self.head_dim, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.o_proj = Linear(self.q_dim, cfg.hidden_size, bias=cfg.attention_bias, quant_tier="dense")

        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.ffn: Layer = _build_qwen35_ffn(cfg)

    def forward_paged(
        self,
        x: Any,
        kv_pool: Any,
        write_slots: Any,
        token_t_obs_ns: Any,
        page_table: Any,
        seq_lens: Any,
        q_valid_lens: Any,
        t_now_ns: Any,
        *,
        k_spatial_coords: Optional[Any] = None,
        q_spatial_coords: Optional[Any] = None,
    ) -> Any:
        assert self._backend is not None
        be = self._backend
        B, L, _ = [int(s) for s in x.shape]
        h = self.attn_norm(x)
        q = self.q_norm(be.reshape(self.q_proj(h), (B, L, self.num_q_heads, self.head_dim)))
        gate = self.q_gate_proj(h)
        k = self.k_norm(be.reshape(self.k_proj(h), (B, L, self.num_kv_heads, self.head_dim)))
        v = be.reshape(self.v_proj(h), (B, L, self.num_kv_heads, self.head_dim))

        be.write_paged_kv(
            kv_pool,
            self.kv_layer_idx,
            be.reshape(k, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(v, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(write_slots, (B * L,)),
            be.reshape(token_t_obs_ns, (B * L,)),
            spatial_coords=k_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            rope_half_split=True,
            rope_interleaved=self.rope_interleaved,
        )
        attn_out = be.paged_temporal_attention(
            kv_pool,
            self.kv_layer_idx,
            q,
            page_table,
            seq_lens,
            t_now_ns,
            q_valid_lens=q_valid_lens,
            q_spatial_coords=q_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            time_scale_hz=1.0,
            rope_half_split=True,
            rope_interleaved=self.rope_interleaved,
            causal_tail=True,
            rope_temporal_all_axes=True,
        )
        gated = be.reshape(attn_out, (B, L, self.q_dim)) * be.sigmoid(gate)
        x = x + self.o_proj(gated)
        return x + self.ffn(self.ffn_norm(x))


class Qwen35GatedDeltaNetLayer(Layer):
    """Grouped-value Gated-DeltaNet + streaming depthwise `conv1d` block backed by `RingRecurrentArena`."""

    def __init__(self, cfg: Qwen35Config, rec_idx: int) -> None:
        super().__init__()
        self.rec_idx = rec_idx
        self.num_k_heads = cfg.linear_num_key_heads
        self.num_v_heads = cfg.linear_num_value_heads
        self.head_dim = cfg.linear_key_head_dim
        self.key_dim = self.num_k_heads * self.head_dim
        self.value_dim = self.num_v_heads * self.head_dim
        self.conv_dim = 2 * self.key_dim + self.value_dim
        self.rms_eps = cfg.rms_norm_eps

        self.attn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.in_proj_qkv = Linear(cfg.hidden_size, self.conv_dim, bias=False, quant_tier="dense")
        self.conv1d = StreamingCausalConv1d(
            self.conv_dim, kernel_size=cfg.linear_conv_kernel_dim, apply_silu=True
        )
        self.in_proj_z = Linear(cfg.hidden_size, self.value_dim, bias=False, quant_tier="dense")
        self.in_proj_b = Linear(cfg.hidden_size, self.num_v_heads, bias=False, quant_tier="bf16")
        self.in_proj_a = Linear(cfg.hidden_size, self.num_v_heads, bias=False, quant_tier="bf16")
        self.out_proj = Linear(self.value_dim, cfg.hidden_size, bias=False, quant_tier="dense")

        self.ffn_norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps, weight_dtype="fp32")
        self.ffn: Layer = _build_qwen35_ffn(cfg)

        self.neg_a: Any = None
        self.dt_bias: Any = None
        self.norm_weight: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = precision
        a_key = f"{prefix}.A_log"
        dt_key = f"{prefix}.dt_bias"
        nw_key = f"{prefix}.norm_weight"
        if weights is not None:
            for rk in (a_key, dt_key, nw_key):
                if rk not in weights:
                    raise KeyError(f"Missing checkpoint GatedDeltaNet key '{rk}'")
            a_log_np = _bf16_or_num_to_f32(_raw_or_f32(weights, a_key)).reshape(self.num_v_heads)
            dt_np = _bf16_or_num_to_f32(_raw_or_f32(weights, dt_key)).reshape(self.num_v_heads)
            nw_np = _bf16_or_num_to_f32(_raw_or_f32(weights, nw_key)).reshape(self.head_dim)
        else:
            a_log_np = np.log(rng.uniform(0.01, 16.0, size=(self.num_v_heads,))).astype(np.float32)
            dt_np = np.ones((self.num_v_heads,), dtype=np.float32)
            nw_np = np.ones((self.head_dim,), dtype=np.float32)

        self.neg_a = backend.to_device((-np.exp(a_log_np)).reshape(1, 1, self.num_v_heads), "fp32")
        self.dt_bias = backend.to_device(dt_np.reshape(1, 1, self.num_v_heads), "fp32")
        self.norm_weight = backend.to_device(nw_np, "fp32")

    def forward_recurrent(
        self,
        x: Any,
        conv_pool: Any,
        conv_slots: Any,
        gdn_pool: Any,
        gdn_slots: Any,
        valid_lens: Any,
    ) -> Any:
        assert self._backend is not None
        be = self._backend
        B, L, _ = [int(s) for s in x.shape]
        h = self.attn_norm(x)
        mixed_qkv = self.conv1d.forward_with_pool(
            self.in_proj_qkv(h), conv_pool, conv_slots, valid_lens
        )
        q = be.reshape(mixed_qkv[:, :, : self.key_dim], (B, L, self.num_k_heads, self.head_dim))
        k = be.reshape(
            mixed_qkv[:, :, self.key_dim : 2 * self.key_dim],
            (B, L, self.num_k_heads, self.head_dim),
        )
        v = be.reshape(mixed_qkv[:, :, 2 * self.key_dim :], (B, L, self.num_v_heads, self.head_dim))
        z = be.reshape(self.in_proj_z(h), (B, L, self.num_v_heads, self.head_dim))
        beta = be.sigmoid(self.in_proj_b(h))
        decay = be.softplus_exp_decay(self.in_proj_a(h), self.neg_a, self.dt_bias)

        core_out = be.recurrent_chunk_scan(
            gdn_pool, q, k, v, decay, beta, gdn_slots, valid_lens, l2norm_q=True
        )
        gated = be.rms_norm(core_out, self.norm_weight, self.rms_eps) * be.silu(z)
        x = x + self.out_proj(be.reshape(gated, (B, L, self.value_dim)))
        return x + self.ffn(self.ffn_norm(x))


@dataclass
class _CachedQwen35VisualFrame:
    step_id: int
    h_vis: Any  # [1, llm_grid_h * llm_grid_w, hidden_size] in global (llm_r, llm_c) raster order
    llm_grid_h: int
    llm_grid_w: int
    raster_coords: np.ndarray  # [llm_grid_h * llm_grid_w, 2] int32 (r, c)
    frame_digest: Optional[Tuple[int, ...]]


@dataclass
class _Qwen35SessionState:
    pos_cursor: int = 0
    pos_by_step: Dict[int, int] = field(default_factory=lambda: {0: 0})
    latest_vis: Optional[_CachedQwen35VisualFrame] = None
    vis_history: List[Tuple[int, _CachedQwen35VisualFrame]] = field(default_factory=list)

    def advance_pos(self, step_id: int, count: int) -> np.ndarray:
        p_vec = np.arange(self.pos_cursor, self.pos_cursor + count, dtype=np.int32)
        self.pos_cursor += int(count)
        self.pos_by_step[step_id] = self.pos_cursor
        return p_vec

    def record_vis(self, frame: _CachedQwen35VisualFrame, committed_step: int = 0) -> None:
        self.latest_vis = frame
        self.vis_history = [it for it in self.vis_history if it[0] < frame.step_id]
        self.vis_history.append((frame.step_id, frame))
        while len(self.vis_history) >= 2 and self.vis_history[1][0] <= committed_step:
            self.vis_history.pop(0)
        if len(self.vis_history) > 8:
            if self.vis_history[0][0] <= committed_step:
                self.vis_history = [self.vis_history[0], *self.vis_history[-7:]]
            else:
                self.vis_history = self.vis_history[-8:]

    def rewind(self, confirmed_step: int) -> None:
        eligible_pos = [s for s in self.pos_by_step if s <= confirmed_step]
        best_pos_step = max(eligible_pos) if eligible_pos else 0
        self.pos_cursor = self.pos_by_step.get(best_pos_step, 0)
        self.pos_by_step = {
            s: p for s, p in self.pos_by_step.items() if s <= confirmed_step
        }
        self.pos_by_step.setdefault(0, 0)

        self.vis_history = [it for it in self.vis_history if it[0] <= confirmed_step]
        self.latest_vis = self.vis_history[-1][1] if self.vis_history else None

    def reset_causal(self) -> None:
        self.pos_cursor = 0
        self.pos_by_step = {0: 0}
        if self.vis_history:
            self.vis_history = [(0, self.vis_history[-1][1])]


class Qwen35VLMModel(OmniModel):
    """Unified Qwen3.5 / Holo4-27B (`qwen3_5`) & Holo4-35B-A3B (`qwen3_5_moe`) narrow-waist model."""

    def __init__(self, cfg: Optional[Qwen35Config] = None) -> None:
        super().__init__()
        self.cfg = cfg or Qwen35Config()
        c = self.cfg

        if not c.language_model_only:
            approx_gelu = c.vision_act in ("gelu_pytorch_tanh", "gelu_fast")
            self.patch_embed: Optional[Linear] = Linear(
                c.patch_dim, c.vision_dim, bias=True, quant_tier="bf16"
            )
            self.pos_embed: Optional[Embedding] = Embedding(c.num_position_embeddings, c.vision_dim)
            self.vision_blocks: List[Qwen3VisionLayer] = [
                Qwen3VisionLayer(
                    c.vision_dim, c.vision_heads, c.vision_ffn_dim, gelu_approximate=approx_gelu
                )
                for _ in range(c.vision_depth)
            ]
            self.merger: Optional[Qwen3VisionPatchMerger] = Qwen3VisionPatchMerger(
                c.vision_dim,
                c.vision_out_dim,
                merge_size=c.spatial_merge_size,
                use_postshuffle_norm=False,
            )
        else:
            self.patch_embed = None
            self.pos_embed = None
            self.vision_blocks = []
            self.merger = None

        self.embed_tokens = Embedding(c.vocab_size, c.hidden_size, quant_tier="dense")
        self.layers: List[Layer] = []
        kv_idx = 0
        rec_idx = 0
        for lt in c.layer_types:
            if lt == "full_attention":
                self.layers.append(Qwen35FullAttentionLayer(c, kv_layer_idx=kv_idx))
                kv_idx += 1
            else:
                self.layers.append(Qwen35GatedDeltaNetLayer(c, rec_idx=rec_idx))
                rec_idx += 1

        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps, weight_dtype="fp32")
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False, quant_tier="dense")

        self._sess_state: Dict[int, _Qwen35SessionState] = {}
        self._raster_coord_cache: Dict[Tuple[int, int], np.ndarray] = {}

        self.in_video: Optional[StreamHandle] = None
        self.in_text: StreamHandle
        self.out_text: StreamHandle
        self.thinker_kv: PagedKVHandle
        self.conv_handles: List[RecurrentStateHandle] = []
        self.gdn_handles: List[RecurrentStateHandle] = []

    def get_session_state(self, session_id: int) -> _Qwen35SessionState:
        st = self._sess_state.get(session_id)
        if st is None:
            st = _Qwen35SessionState()
            self._sess_state[session_id] = st
        return st

    def on_session_closed(self, session_id: int) -> None:
        self._sess_state.pop(session_id, None)

    def on_session_barge_in(self, session_id: int, confirmed_step: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.rewind(confirmed_step)

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.reset_causal()

    def _get_raster_coords(self, llm_grid_h: int, llm_grid_w: int) -> np.ndarray:
        key = (llm_grid_h, llm_grid_w)
        cached = self._raster_coord_cache.get(key)
        if cached is not None:
            return cached
        rr, cc = np.meshgrid(
            np.arange(llm_grid_h, dtype=np.int32),
            np.arange(llm_grid_w, dtype=np.int32),
            indexing="ij",
        )
        coords = np.stack([rr.reshape(-1), cc.reshape(-1)], axis=-1)
        self._raster_coord_cache[key] = coords
        return coords

    def adapt_checkpoint_weights(
        self, archive: Mapping[str, np.ndarray]
    ) -> Mapping[str, np.ndarray]:
        cfg = self.cfg
        kmap: Dict[str, Any] = {}
        vdim = cfg.vision_dim
        vis_prefix = "model.visual" if "model.visual.patch_embed.proj.weight" in archive else "visual"
        lm_prefix = (
            "model.language_model"
            if "model.language_model.embed_tokens.weight" in archive
            else "model"
        )

        # 1. Vision tower (`model.visual.*`)
        if not cfg.language_model_only:
            kmap["patch_embed.weight"] = (
                f"{vis_prefix}.patch_embed.proj.weight",
                lambda w: np.ascontiguousarray(w.reshape(vdim, -1)),
            )
            kmap["patch_embed.bias"] = f"{vis_prefix}.patch_embed.proj.bias"
            kmap["pos_embed.weight"] = f"{vis_prefix}.pos_embed.weight"

            for i in range(cfg.vision_depth):
                dst, src = f"vision_blocks.{i}", f"{vis_prefix}.blocks.{i}"
                for nm in ("norm1", "norm2"):
                    kmap[f"{dst}.{nm}.weight"] = f"{src}.{nm}.weight"
                    kmap[f"{dst}.{nm}.bias"] = f"{src}.{nm}.bias"
                qkv_w, qkv_b = f"{src}.attn.qkv.weight", f"{src}.attn.qkv.bias"
                kmap[f"{dst}.q.weight"] = (qkv_w, lambda w, d=vdim: np.ascontiguousarray(w[0:d]))
                kmap[f"{dst}.k.weight"] = (
                    qkv_w,
                    lambda w, d=vdim: np.ascontiguousarray(w[d : 2 * d]),
                )
                kmap[f"{dst}.v.weight"] = (
                    qkv_w,
                    lambda w, d=vdim: np.ascontiguousarray(w[2 * d : 3 * d]),
                )
                kmap[f"{dst}.q.bias"] = (qkv_b, lambda b, d=vdim: np.ascontiguousarray(b[0:d]))
                kmap[f"{dst}.k.bias"] = (
                    qkv_b,
                    lambda b, d=vdim: np.ascontiguousarray(b[d : 2 * d]),
                )
                kmap[f"{dst}.v.bias"] = (
                    qkv_b,
                    lambda b, d=vdim: np.ascontiguousarray(b[2 * d : 3 * d]),
                )
                kmap[f"{dst}.proj.weight"] = f"{src}.attn.proj.weight"
                kmap[f"{dst}.proj.bias"] = f"{src}.attn.proj.bias"
                kmap[f"{dst}.fc1.weight"] = f"{src}.mlp.linear_fc1.weight"
                kmap[f"{dst}.fc1.bias"] = f"{src}.mlp.linear_fc1.bias"
                kmap[f"{dst}.fc2.weight"] = f"{src}.mlp.linear_fc2.weight"
                kmap[f"{dst}.fc2.bias"] = f"{src}.mlp.linear_fc2.bias"

            kmap["merger.ln_q.weight"] = f"{vis_prefix}.merger.norm.weight"
            kmap["merger.ln_q.bias"] = f"{vis_prefix}.merger.norm.bias"
            kmap["merger.mlp_0.weight"] = f"{vis_prefix}.merger.linear_fc1.weight"
            kmap["merger.mlp_0.bias"] = f"{vis_prefix}.merger.linear_fc1.bias"
            kmap["merger.mlp_2.weight"] = f"{vis_prefix}.merger.linear_fc2.weight"
            kmap["merger.mlp_2.bias"] = f"{vis_prefix}.merger.linear_fc2.bias"

        # 2. Hybrid Decoder Backbone (`model.language_model.*` + `lm_head.weight`)
        kmap["embed_tokens.weight"] = f"{lm_prefix}.embed_tokens.weight"
        perm = build_partial_rotary_head_perm(
            cfg.head_dim, sum(int(s) for s in cfg.mrope_section)
        )
        need_perm = not np.array_equal(perm, np.arange(cfg.head_dim, dtype=np.int32))
        hd = cfg.head_dim
        nq = cfg.num_attention_heads
        nkv = cfg.num_key_value_heads
        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        k_sz = cfg.linear_conv_kernel_dim
        moe_i = cfg.moe_intermediate_size

        def _zero_centered_norm(w: np.ndarray, do_perm: bool = False) -> np.ndarray:
            out = _bf16_or_num_to_f32(w) + np.float32(1.0)
            if do_perm:
                out = out[perm]
            return np.ascontiguousarray(out, dtype=np.float32)

        def _split_q_or_gate(
            w: np.ndarray, part: int, do_perm: bool, *, allow_scalar: bool = False
        ) -> np.ndarray:
            if allow_scalar and w.ndim <= 2 and w.size == 1:
                return np.ascontiguousarray(w)
            if (
                w.ndim not in (1, 2)
                or w.shape[0] != nq * 2 * hd
                or (w.ndim == 2 and w.shape[1] <= 0)
            ):
                raise ValueError(
                    f"Expected 1D/2D fused q_proj parameter with leading dim {nq * 2 * hd}, got {w.shape}"
                )
            trailing = w.shape[1:]
            reshaped = w.reshape(nq, 2, hd, *trailing)[:, part]
            if do_perm:
                reshaped = reshaped[:, perm]
            return np.ascontiguousarray(reshaped.reshape(nq * hd, *trailing))

        def _perm_k(w: np.ndarray, *, allow_scalar: bool = False) -> np.ndarray:
            if allow_scalar and w.ndim <= 2 and w.size == 1:
                return np.ascontiguousarray(w)
            if (
                w.ndim not in (1, 2)
                or w.shape[0] != nkv * hd
                or (w.ndim == 2 and w.shape[1] <= 0)
            ):
                raise ValueError(
                    f"Expected 1D/2D k_proj parameter with leading dim {nkv * hd}, got {w.shape}"
                )
            if not need_perm:
                return np.ascontiguousarray(w)
            trailing = w.shape[1:]
            return np.ascontiguousarray(
                w.reshape(nkv, hd, *trailing)[:, perm].reshape(nkv * hd, *trailing)
            )

        def _split_moe_gate_up_weight(w: np.ndarray, part: int) -> np.ndarray:
            if (
                w.ndim != 3
                or w.shape[0] != cfg.num_experts
                or w.shape[1] != 2 * moe_i
                or w.shape[2] <= 0
            ):
                raise ValueError(
                    f"Expected 3D MoE gate_up_proj shape ({cfg.num_experts}, {2 * moe_i}, K), got {w.shape}"
                )
            return np.ascontiguousarray(w[:, :moe_i, :] if part == 0 else w[:, moe_i:, :])

        def _split_moe_gate_up_qmeta(s: np.ndarray, part: int) -> np.ndarray:
            if s.ndim <= 3 and s.size == 1:
                return np.ascontiguousarray(s)
            # Per-expert FP8 scales: (E,), (E, 1), or (E, 1, 1)
            if (
                s.ndim in (1, 2, 3)
                and s.shape[0] == cfg.num_experts
                and s.size == cfg.num_experts
            ):
                return np.ascontiguousarray(s)
            if (
                s.ndim in (2, 3)
                and s.shape[0] == cfg.num_experts
                and s.shape[1] == 2 * moe_i
                and (s.ndim == 2 or s.shape[2] > 0)
            ):
                return np.ascontiguousarray(s[:, :moe_i] if part == 0 else s[:, moe_i:])
            raise ValueError(
                f"Expected MoE gate_up quantization metadata shape "
                f"({cfg.num_experts}, {2 * moe_i}[, G]) or per-expert ({cfg.num_experts},), got {s.shape}"
            )

        for i, lt in enumerate(cfg.layer_types):
            dst, src = f"layers.{i}", f"{lm_prefix}.layers.{i}"
            kmap[f"{dst}.attn_norm.weight"] = (
                f"{src}.input_layernorm.weight",
                lambda w: _zero_centered_norm(w, False),
            )
            kmap[f"{dst}.ffn_norm.weight"] = (
                f"{src}.post_attention_layernorm.weight",
                lambda w: _zero_centered_norm(w, False),
            )

            if lt == "full_attention":
                qp_base = f"{src}.self_attn.q_proj"
                kmap[f"{dst}.q_proj.weight"] = (
                    f"{qp_base}.weight",
                    lambda w, dp=need_perm: _split_q_or_gate(w, 0, dp),
                )
                kmap[f"{dst}.q_gate_proj.weight"] = (
                    f"{qp_base}.weight",
                    lambda w: _split_q_or_gate(w, 1, False),
                )
                if f"{qp_base}.scales" in archive:
                    for q_suf in ("scales", "biases", "zeros"):
                        if f"{qp_base}.{q_suf}" in archive:
                            kmap[f"{dst}.q_proj.{q_suf}"] = (
                                f"{qp_base}.{q_suf}",
                                lambda m, dp=need_perm: _split_q_or_gate(
                                    m, 0, dp, allow_scalar=True
                                ),
                            )
                            kmap[f"{dst}.q_gate_proj.{q_suf}"] = (
                                f"{qp_base}.{q_suf}",
                                lambda m: _split_q_or_gate(m, 1, False, allow_scalar=True),
                            )

                kp_base = f"{src}.self_attn.k_proj"
                kmap[f"{dst}.k_proj.weight"] = (f"{kp_base}.weight", _perm_k)
                if f"{kp_base}.scales" in archive:
                    for q_suf in ("scales", "biases", "zeros"):
                        if f"{kp_base}.{q_suf}" in archive:
                            kmap[f"{dst}.k_proj.{q_suf}"] = (
                                f"{kp_base}.{q_suf}",
                                lambda m: _perm_k(m, allow_scalar=True),
                            )

                kmap[f"{dst}.v_proj.weight"] = f"{src}.self_attn.v_proj.weight"
                kmap[f"{dst}.o_proj.weight"] = f"{src}.self_attn.o_proj.weight"
                if cfg.attention_bias:
                    kmap[f"{dst}.q_proj.bias"] = (
                        f"{qp_base}.bias",
                        lambda b, dp=need_perm: _split_q_or_gate(b, 0, dp),
                    )
                    kmap[f"{dst}.q_gate_proj.bias"] = (
                        f"{qp_base}.bias",
                        lambda b: _split_q_or_gate(b, 1, False),
                    )
                    kmap[f"{dst}.k_proj.bias"] = (f"{kp_base}.bias", _perm_k)
                    kmap[f"{dst}.v_proj.bias"] = f"{src}.self_attn.v_proj.bias"
                    kmap[f"{dst}.o_proj.bias"] = f"{src}.self_attn.o_proj.bias"

                kmap[f"{dst}.q_norm.weight"] = (
                    f"{src}.self_attn.q_norm.weight",
                    lambda w, dp=need_perm: _zero_centered_norm(w, dp),
                )
                kmap[f"{dst}.k_norm.weight"] = (
                    f"{src}.self_attn.k_norm.weight",
                    lambda w, dp=need_perm: _zero_centered_norm(w, dp),
                )
            else:
                la = f"{src}.linear_attn"
                kmap[f"{dst}.in_proj_qkv.weight"] = f"{la}.in_proj_qkv.weight"
                kmap[f"{dst}.conv1d.weight"] = (
                    f"{la}.conv1d.weight",
                    lambda w, cd=conv_dim, ks=k_sz: np.ascontiguousarray(w.reshape(cd, ks)),
                )
                if f"{la}.conv1d.bias" in archive:
                    kmap[f"{dst}.conv1d.bias"] = f"{la}.conv1d.bias"
                else:
                    kmap[f"{dst}.conv1d.bias"] = (
                        lambda _s, _r, cd=conv_dim: np.zeros((cd,), dtype=np.float32)
                    )
                kmap[f"{dst}.in_proj_z.weight"] = f"{la}.in_proj_z.weight"
                kmap[f"{dst}.in_proj_b.weight"] = f"{la}.in_proj_b.weight"
                kmap[f"{dst}.in_proj_a.weight"] = f"{la}.in_proj_a.weight"
                kmap[f"{dst}.A_log"] = f"{la}.A_log"
                kmap[f"{dst}.dt_bias"] = f"{la}.dt_bias"
                kmap[f"{dst}.norm_weight"] = f"{la}.norm.weight"
                kmap[f"{dst}.out_proj.weight"] = f"{la}.out_proj.weight"

            if cfg.num_experts > 0:
                kmap[f"{dst}.ffn.router.weight"] = f"{src}.mlp.gate.weight"
                if cfg.shared_expert_intermediate_size > 0:
                    kmap[f"{dst}.ffn.shared_expert.gate.weight"] = (
                        f"{src}.mlp.shared_expert.gate_proj.weight"
                    )
                    kmap[f"{dst}.ffn.shared_expert.up.weight"] = (
                        f"{src}.mlp.shared_expert.up_proj.weight"
                    )
                    kmap[f"{dst}.ffn.shared_expert.down.weight"] = (
                        f"{src}.mlp.shared_expert.down_proj.weight"
                    )
                    kmap[f"{dst}.ffn.shared_expert_gate.weight"] = (
                        f"{src}.mlp.shared_expert_gate.weight"
                    )

                gu_3d = f"{src}.mlp.experts.gate_up_proj"
                dn_3d = f"{src}.mlp.experts.down_proj"
                sw_pre = f"{src}.mlp.switch_mlp"
                if gu_3d in archive:
                    kmap[f"{dst}.ffn.gate_weight"] = (
                        gu_3d,
                        lambda w: _split_moe_gate_up_weight(w, 0),
                    )
                    kmap[f"{dst}.ffn.up_weight"] = (
                        gu_3d,
                        lambda w: _split_moe_gate_up_weight(w, 1),
                    )
                    kmap[f"{dst}.ffn.down_weight"] = dn_3d
                elif f"{gu_3d}.weight" in archive:
                    kmap[f"{dst}.ffn.gate_weight"] = (
                        f"{gu_3d}.weight",
                        lambda w: _split_moe_gate_up_weight(w, 0),
                    )
                    kmap[f"{dst}.ffn.up_weight"] = (
                        f"{gu_3d}.weight",
                        lambda w: _split_moe_gate_up_weight(w, 1),
                    )
                    kmap[f"{dst}.ffn.down_weight"] = f"{dn_3d}.weight"
                    for q_suf in ("scales", "biases", "zeros"):
                        if f"{gu_3d}.{q_suf}" in archive:
                            kmap[f"{dst}.ffn.gate_{q_suf}"] = (
                                f"{gu_3d}.{q_suf}",
                                lambda s: _split_moe_gate_up_qmeta(s, 0),
                            )
                            kmap[f"{dst}.ffn.up_{q_suf}"] = (
                                f"{gu_3d}.{q_suf}",
                                lambda s: _split_moe_gate_up_qmeta(s, 1),
                            )
                        if f"{dn_3d}.{q_suf}" in archive:
                            kmap[f"{dst}.ffn.down_{q_suf}"] = f"{dn_3d}.{q_suf}"
                elif f"{sw_pre}.gate_proj.weight" in archive:
                    for dst_p, src_p in (
                        ("gate", "gate_proj"),
                        ("up", "up_proj"),
                        ("down", "down_proj"),
                    ):
                        kmap[f"{dst}.ffn.{dst_p}_weight"] = f"{sw_pre}.{src_p}.weight"
                        for q_suf in ("scales", "biases", "zeros"):
                            if f"{sw_pre}.{src_p}.{q_suf}" in archive:
                                kmap[f"{dst}.ffn.{dst_p}_{q_suf}"] = f"{sw_pre}.{src_p}.{q_suf}"
                else:
                    exp_pre = f"{src}.mlp.experts"
                    for dst_p, src_p in (
                        ("gate", "gate_proj"),
                        ("up", "up_proj"),
                        ("down", "down_proj"),
                    ):
                        kmap[f"{dst}.ffn.{dst_p}_weight"] = [
                            f"{exp_pre}.{e}.{src_p}.weight" for e in range(cfg.num_experts)
                        ]
                        for q_suf in ("scales", "biases", "zeros"):
                            if f"{exp_pre}.0.{src_p}.{q_suf}" in archive:
                                kmap[f"{dst}.ffn.{dst_p}_{q_suf}"] = [
                                    f"{exp_pre}.{e}.{src_p}.{q_suf}"
                                    for e in range(cfg.num_experts)
                                ]
            else:
                kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate_proj.weight"
                kmap[f"{dst}.ffn.up.weight"] = f"{src}.mlp.up_proj.weight"
                kmap[f"{dst}.ffn.down.weight"] = f"{src}.mlp.down_proj.weight"

        kmap["norm.weight"] = (
            f"{lm_prefix}.norm.weight",
            lambda w: _zero_centered_norm(w, False),
        )
        if not cfg.tie_word_embeddings and "lm_head.weight" in archive:
            kmap["lm_head.weight"] = "lm_head.weight"
        elif not cfg.tie_word_embeddings and "model.lm_head.weight" in archive:
            kmap["lm_head.weight"] = "model.lm_head.weight"
        else:
            kmap["lm_head.weight"] = f"{lm_prefix}.embed_tokens.weight"

        # Forward pre-quantized `.scales` / `.biases` / `.zeros` for all 1-to-1 Linear & Embedding leaves.
        for dst_k, src_v in list(kmap.items()):
            if dst_k.endswith(".weight") and isinstance(src_v, str) and src_v.endswith(".weight"):
                dst_base, src_base = dst_k[: -len(".weight")], src_v[: -len(".weight")]
                if f"{src_base}.scales" in archive:
                    kmap[f"{dst_base}.scales"] = f"{src_base}.scales"
                    for q_suf in ("biases", "zeros"):
                        if f"{src_base}.{q_suf}" in archive:
                            kmap[f"{dst_base}.{q_suf}"] = f"{src_base}.{q_suf}"

        return MappedWeightArchive(archive, kmap)

    def configure(self, spec: SessionSpec) -> None:
        cfg = self.cfg
        if not cfg.language_model_only:
            self.in_video = spec.input_stream("video", mode="latest")
        self.in_text = spec.input_stream("text", mode="lossless")
        self.out_text = spec.output_stream("text", behavior="discrete", deadline_ms=40.0)

        self.thinker_kv = spec.paged_kv(
            "thinker_kv",
            num_layers=max(1, cfg.num_full_attention_layers),
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages,
            rope_sections=cfg.mrope_section,
            rope_base=cfg.effective_rope_base,
            rope_half_split=True,
            rope_interleaved=cfg.rope_interleaved_mode,
        )

        conv_dim = (
            2 * cfg.linear_num_key_heads * cfg.linear_key_head_dim
            + cfg.linear_num_value_heads * cfg.linear_value_head_dim
        )
        conv_state_len = cfg.linear_conv_kernel_dim - 1
        self.conv_handles = []
        self.gdn_handles = []
        for r_idx in range(cfg.num_linear_attention_layers):
            self.conv_handles.append(
                spec.recurrent_state(
                    f"conv_{r_idx}",
                    slot_shape=(conv_dim, conv_state_len),
                    ring_capacity=cfg.recurrent_ring_capacity,
                    reset_on_causal_reset=True,
                )
            )
            self.gdn_handles.append(
                spec.recurrent_state(
                    f"gdn_{r_idx}",
                    slot_shape=(
                        cfg.linear_num_value_heads,
                        cfg.linear_value_head_dim,
                        cfg.linear_key_head_dim,
                    ),
                    ring_capacity=cfg.recurrent_ring_capacity,
                    reset_on_causal_reset=True,
                )
            )

        if not cfg.language_model_only and self.in_video is not None:
            num_s = max(1, min(int(cfg.vision_slices), max(1, cfg.vision_depth)))
            slices: List[Callable[[StageExecutionContext, Any], Any]] = []
            for s in range(num_s):
                lo = (s * cfg.vision_depth) // num_s
                hi = ((s + 1) * cfg.vision_depth) // num_s
                slices.append(self._make_vision_slice(lo, hi, s == 0, s == num_s - 1))
            spec.add_stage(
                "vision_encoder",
                inputs=[self.in_video],
                outputs=[],
                fn_or_slices=slices,
                urgent=False,
                preemption_slack_ms=14.0,
                batch_buckets=[1],
                coalesced_fn=self._make_vision_slice(0, cfg.vision_depth, True, True),
            )

        spec.add_stage(
            "thinker_decode",
            inputs=[self.in_text],
            outputs=[self.out_text],
            fn_or_slices=self._run_thinker_decode,
            urgent=True,
            preemption_slack_ms=10.0,
        )

    def _compute_vision_cos_sin(self, be: BackendDevice, vit_pos_2d: np.ndarray) -> Tuple[Any, Any]:
        spatial_dim = self.cfg.vision_head_dim // 2
        half_sp = spatial_dim // 2
        inv_freq = self.cfg.vision_rope_theta ** (
            -np.arange(0, spatial_dim, 2, dtype=np.float32) / float(spatial_dim)
        )
        h_freqs = vit_pos_2d[:, 0:1].astype(np.float32) * inv_freq[None, :half_sp]
        w_freqs = vit_pos_2d[:, 1:2].astype(np.float32) * inv_freq[None, :half_sp]
        half_ang = np.concatenate([h_freqs, w_freqs], axis=-1)
        full_ang = np.concatenate([half_ang, half_ang], axis=-1)[:, None, :]
        return be.to_device(np.cos(full_ang), "fp32"), be.to_device(np.sin(full_ang), "fp32")

    def _compute_vision_pos_embed(
        self, be: BackendDevice, vit_pos_2d: np.ndarray, vit_grid_h: int, vit_grid_w: int
    ) -> Any:
        assert self.pos_embed is not None
        side = int(round(self.cfg.num_position_embeddings**0.5))
        r_f = vit_pos_2d[:, 0].astype(np.float32) * float(side - 1) / float(max(vit_grid_h - 1, 1))
        c_f = vit_pos_2d[:, 1].astype(np.float32) * float(side - 1) / float(max(vit_grid_w - 1, 1))
        r0, c0 = np.floor(r_f).astype(np.int32), np.floor(c_f).astype(np.int32)
        r1, c1 = np.minimum(r0 + 1, side - 1), np.minimum(c0 + 1, side - 1)
        wr1, wc1 = r_f - r0.astype(np.float32), c_f - c0.astype(np.float32)
        wr0, wc0 = 1.0 - wr1, 1.0 - wc1
        return (
            self.pos_embed(be.int32_tensor(r0 * side + c0))
            * be.to_device((wr0 * wc0)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r0 * side + c1))
            * be.to_device((wr0 * wc1)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r1 * side + c0))
            * be.to_device((wr1 * wc0)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r1 * side + c1))
            * be.to_device((wr1 * wc1)[:, None], "bf16")
        )

    def _make_vision_slice(
        self,
        vis_lo: int,
        vis_hi: int,
        is_first: bool,
        is_last: bool,
    ) -> Callable[[StageExecutionContext, Any], Any]:
        def _slice_fn(ctx: StageExecutionContext, carry: Any) -> Any:
            be = ctx.backend
            cfg = self.cfg
            assert self.in_video is not None and self.patch_embed is not None and self.merger is not None

            if is_first:
                entries: List[Dict[str, Any]] = []
                mer = cfg.spatial_merge_size
                mer_unit = mer * mer
                mer_per_win = cfg.window_size // (cfg.patch_size * mer)
                for b_idx, payload, pkt in ctx.stream_inputs(self.in_video):
                    assert isinstance(payload, VisionFramePacket)
                    sid = int(ctx.session_ids[b_idx])
                    step_id = int(ctx.step_ids[b_idx])
                    st = self.get_session_state(sid)
                    llm_gh = int(payload.llm_grid_h)
                    llm_gw = int(payload.llm_grid_w)
                    cstep = int(ctx.engine.scheduler.session_committed_step(sid))
                    digest: Optional[Tuple[int, ...]] = (
                        (llm_gh, llm_gw, *tuple(int(h) for h in pkt.content_hashes))
                        if pkt.content_hashes
                        else None
                    )

                    if (
                        digest is not None
                        and st.latest_vis is not None
                        and st.latest_vis.frame_digest == digest
                    ):
                        st.record_vis(
                            _CachedQwen35VisualFrame(
                                step_id=step_id,
                                h_vis=st.latest_vis.h_vis,
                                llm_grid_h=llm_gh,
                                llm_grid_w=llm_gw,
                                raster_coords=st.latest_vis.raster_coords,
                                frame_digest=digest,
                            ),
                            committed_step=cstep,
                        )
                        continue

                    tile_rows = llm_gh // mer_per_win
                    tile_cols = llm_gw // mer_per_win
                    n_patches = llm_gh * llm_gw * mer_unit
                    # Reorder window-major `[tr, tc, sr, sc, 4, D]` into upstream global raster
                    # `[llm_r, llm_c, 4, D]` so both ViT attention and merged output match Qwen3.5.
                    p_grid = be.reshape(
                        payload.patches_dev,
                        (tile_rows, tile_cols, mer_per_win, mer_per_win, mer_unit, cfg.patch_dim),
                    )
                    p_ras = be.reshape(
                        be.transpose(p_grid, (0, 2, 1, 3, 4, 5)),
                        (n_patches, cfg.patch_dim),
                    )
                    vpos_ras = (
                        payload.vit_pos_ids.reshape(
                            tile_rows, tile_cols, mer_per_win, mer_per_win, mer_unit, 2
                        )
                        .transpose(0, 2, 1, 3, 4, 5)
                        .reshape(n_patches, 2)
                    )
                    h_vis = self.patch_embed(p_ras) + self._compute_vision_pos_embed(
                        be, vpos_ras, llm_gh * mer, llm_gw * mer
                    )
                    cos_v, sin_v = self._compute_vision_cos_sin(be, vpos_ras)
                    entries.append(
                        {
                            "session_id": sid,
                            "step_id": step_id,
                            "llm_grid_h": llm_gh,
                            "llm_grid_w": llm_gw,
                            "digest": digest,
                            "h_vis": h_vis,
                            "cos_v": cos_v,
                            "sin_v": sin_v,
                        }
                    )
                carry = entries

            if not carry:
                return carry

            for item in carry:
                if vis_hi > vis_lo:

                    def _build_q35_vit():
                        def _vit_fn(h_in, cv, sv):
                            cur_v = h_in
                            for li in range(vis_lo, vis_hi):
                                cur_v = self.vision_blocks[li](cur_v, cv, sv)
                            return cur_v

                        return _vit_fn, ()

                    h_vis = ctx.run_compiled_stage(
                        f"qwen35_vit_slice_{vis_lo}_{vis_hi}",
                        _build_q35_vit,
                        item["h_vis"],
                        item["cos_v"],
                        item["sin_v"],
                    )
                    item["h_vis"] = h_vis
                else:
                    h_vis = item["h_vis"]
                if is_last:
                    merged = self.merger(h_vis)
                    llm_gh = int(item["llm_grid_h"])
                    llm_gw = int(item["llm_grid_w"])
                    sid_fin = int(item["session_id"])
                    cstep_fin = int(ctx.engine.scheduler.session_committed_step(sid_fin))
                    st = self.get_session_state(sid_fin)
                    st.record_vis(
                        _CachedQwen35VisualFrame(
                            step_id=int(item["step_id"]),
                            h_vis=be.reshape(merged, (1, llm_gh * llm_gw, cfg.hidden_size)),
                            llm_grid_h=llm_gh,
                            llm_grid_w=llm_gw,
                            raster_coords=self._get_raster_coords(llm_gh, llm_gw),
                            frame_digest=item["digest"],
                        ),
                        committed_step=cstep_fin,
                    )
            return carry

        return _slice_fn

    def _prefill_turn_1b(
        self,
        ctx: StageExecutionContext,
        b_idx: int,
        tok_dev: Any,
    ) -> Any:
        be = ctx.backend
        cfg = self.cfg
        engine = ctx.engine
        sid = int(ctx.session_ids[b_idx])
        step_id = int(ctx.step_ids[b_idx])
        st = self.get_session_state(sid)
        tok_np = be.to_numpy_i32(tok_dev).reshape(-1)
        img_mask = (tok_np == cfg.image_token_id) | (tok_np == cfg.video_token_id)
        img_idxs = np.flatnonzero(img_mask)

        if img_idxs.size == 0:
            L = int(tok_np.shape[0])
            x_emb = self.embed_tokens(be.reshape(tok_dev, (1, L)))
            t_base = st.advance_pos(step_id, L)
            spatial_np: Optional[np.ndarray] = None
        else:
            vis = st.latest_vis
            if vis is None:
                raise RuntimeError(
                    f"Session {sid} received visual placeholder token without a published video frame"
                )
            emb_parts: List[Any] = []
            t_parts: List[np.ndarray] = []
            sp_parts: List[np.ndarray] = []
            n_vis = vis.llm_grid_h * vis.llm_grid_w
            vis_span = max(vis.llm_grid_h, vis.llm_grid_w)
            cursor = 0
            for idx_i in img_idxs.tolist():
                if idx_i > cursor:
                    seg_len = idx_i - cursor
                    seg_ids = be.int32_tensor(tok_np[cursor:idx_i].reshape(1, seg_len))
                    emb_parts.append(self.embed_tokens(seg_ids))
                    t_parts.append(
                        np.arange(st.pos_cursor, st.pos_cursor + seg_len, dtype=np.int32)
                    )
                    sp_parts.append(np.zeros((seg_len, 2), dtype=np.int32))
                    st.pos_cursor += seg_len
                emb_parts.append(vis.h_vis)
                t_parts.append(np.full((n_vis,), st.pos_cursor, dtype=np.int32))
                sp_parts.append(vis.raster_coords)
                st.pos_cursor += vis_span
                cursor = idx_i + 1
            if cursor < int(tok_np.shape[0]):
                seg_len = int(tok_np.shape[0]) - cursor
                seg_ids = be.int32_tensor(tok_np[cursor:].reshape(1, seg_len))
                emb_parts.append(self.embed_tokens(seg_ids))
                t_parts.append(np.arange(st.pos_cursor, st.pos_cursor + seg_len, dtype=np.int32))
                sp_parts.append(np.zeros((seg_len, 2), dtype=np.int32))
                st.pos_cursor += seg_len

            st.pos_by_step[step_id] = st.pos_cursor
            x_emb = be.concat(emb_parts, axis=1) if len(emb_parts) > 1 else emb_parts[0]
            t_base = np.concatenate(t_parts, axis=0)
            spatial_np = np.concatenate(sp_parts, axis=0)
            L = int(t_base.shape[0])

        t_ns = t_base.astype(np.int64) * SEC_NS
        ws_1d = np.asarray(
            engine.kv_arenas[self.thinker_kv.arena_idx].allocate_causal_slots(sid, step_id, L),
            dtype=np.int32,
        )
        engine.ensure_kv_arena_capacity(self.thinker_kv.arena_idx)
        has_sp = spatial_np is not None
        eager_prefill = be.prefer_eager_paged_prefill and L > 1
        slot, seq_bkt = ctx.acquire_mixed_metadata_slot(
            self.thinker_kv,
            session_id=sid,
            step_id=step_id,
            write_slots_1d=ws_1d,
            token_t_obs_ns_1d=t_ns,
            spatial_coords_2d=spatial_np,
            dynamic_shape=eager_prefill,
        )
        meta = be.upload_causal_metadata(slot, grid_time=True, include_spatial=has_sp)
        ws_dev, t_obs_dev, pt_dev, seq_dev, qval_dev, t_now_dev = meta[:6]
        sp_args: Tuple[Any, ...] = (meta[6], meta[7]) if has_sp else ()

        kv_pool_buf = engine.kv_buffers[self.thinker_kv.arena_idx]
        rec_pools: List[Any] = []
        rec_slots_rows: List[Any] = []
        for r_idx in range(len(self.conv_handles)):
            ch = self.conv_handles[r_idx]
            gh = self.gdn_handles[r_idx]
            ctx._touched_recurrent_arenas.add(ch.arena_idx)
            ctx._touched_recurrent_arenas.add(gh.arena_idx)
            c_pool = engine.recurrent_buffers[ch.arena_idx]
            g_pool = engine.recurrent_buffers[gh.arena_idx]
            c_act = [int(s) for s in engine.recurrent_arenas[ch.arena_idx].active_slots_batch([sid])]
            g_act = [int(s) for s in engine.recurrent_arenas[gh.arena_idx].active_slots_batch([sid])]
            if hasattr(c_pool, "active_host_slots"):
                c_pool.active_host_slots = c_act
            if hasattr(g_pool, "active_host_slots"):
                g_pool.active_host_slots = g_act
            rec_pools.append(c_pool)
            rec_pools.append(g_pool)
            rec_slots_rows.append(be.int32_tensor(c_act).reshape((1, 1)))
            rec_slots_rows.append(be.int32_tensor(g_act).reshape((1, 1)))

        all_rec_slots_dev = (
            be.concat(rec_slots_rows, axis=0)
            if rec_slots_rows
            else be.zeros((1, 1), dtype="int32")
        )
        rec_vlens_dev = be.int32_tensor([L])
        x_pad = x_emb if L == seq_bkt else be.pad_axis1(x_emb, 0, seq_bkt - L)

        def _build_prefill_stage():
            def _kernel(xin, ws, tobs, pt, seql, qval, tnow, rec_slots_2d, rec_vl, *extra_sp):
                ksp, qsp = (extra_sp[0], extra_sp[1]) if has_sp else (None, None)
                cur = xin
                for blk in self.layers:
                    if isinstance(blk, Qwen35FullAttentionLayer):
                        cur = blk.forward_paged(
                            cur,
                            kv_pool_buf,
                            ws,
                            tobs,
                            pt,
                            seql,
                            qval,
                            tnow,
                            k_spatial_coords=ksp,
                            q_spatial_coords=qsp,
                        )
                    else:
                        assert isinstance(blk, Qwen35GatedDeltaNetLayer)
                        ri = blk.rec_idx
                        cur = blk.forward_recurrent(
                            cur,
                            rec_pools[2 * ri],
                            be.reshape(rec_slots_2d[2 * ri], (1,)),
                            rec_pools[2 * ri + 1],
                            be.reshape(rec_slots_2d[2 * ri + 1], (1,)),
                            rec_vl,
                        )
                return cur

            return _kernel, [kv_pool_buf, *rec_pools]

        if eager_prefill:
            eager_fn, _ = _build_prefill_stage()
            h_pad = eager_fn(
                x_pad,
                ws_dev,
                t_obs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                t_now_dev,
                all_rec_slots_dev,
                rec_vlens_dev,
                *sp_args,
            )
        else:
            h_pad = ctx.run_compiled_stage(
                f"qwen35_hybrid_prefill_b1_l{seq_bkt}_sp{int(has_sp)}",
                _build_prefill_stage,
                x_pad,
                ws_dev,
                t_obs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                t_now_dev,
                all_rec_slots_dev,
                rec_vlens_dev,
                *sp_args,
            )
        logits = be.reshape(self.lm_head(self.norm(h_pad[:, L - 1 : L, :])), (1, cfg.vocab_size))
        tok_out = ctx.engine.sample_prefill_logits(logits, sid, step_id)
        ctx.emit(self.out_text, b_idx, tok_out, num_tokens=1, duration_ms=40.0)
        return tok_out

    def _run_thinker_decode(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.in_text)
        if not inputs:
            return None

        if any(int(tok_t.shape[0]) > 1 for _, tok_t, _ in inputs):
            last_out = None
            for b_idx, tok_t, _ in inputs:
                if int(tok_t.shape[0]) <= 0:
                    continue
                last_out = self._prefill_turn_1b(ctx, b_idx, tok_t)
            return last_out

        # Fast whole-graph compiled single-token decode path across all hybrid layers (`L_bkt == 1`).
        B_bkt = ctx.batch_bucket
        valid_lens = [0] * ctx.real_batch_size
        by_b: Dict[int, Any] = {}
        for b_idx, tok_t, _ in inputs:
            L_i = int(tok_t.shape[0])
            valid_lens[b_idx] = L_i
            by_b[b_idx] = tok_t

        if B_bkt == 1 and 0 in by_b:
            tok_batch = be.reshape(by_b[0], (1, 1))
        else:
            z_row = be.zeros((1,), dtype="int32")
            rows = [by_b[b] if b in by_b else z_row for b in range(B_bkt)]
            tok_batch = be.reshape(be.concat(rows, axis=0), (B_bkt, 1))

        slot = ctx.acquire_causal_metadata_slot(self.thinker_kv, 1, valid_lens)
        t_obs_grid = slot.token_t_obs_ns_np.reshape(B_bkt, 1)
        t_now_grid = slot.t_now_grid_np
        t_obs_grid.fill(0)
        t_now_grid.fill(0)
        for b_idx in range(ctx.real_batch_size):
            if valid_lens[b_idx] <= 0:
                continue
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            st = self.get_session_state(sid)
            p_ns = st.advance_pos(step_id, 1).astype(np.int64) * SEC_NS
            t_obs_grid[b_idx, :1] = p_ns
            t_now_grid[b_idx, :1] = p_ns

        any_stoch, row_filters = ctx.engine.populate_batch_sampling(
            ctx.session_ids, ctx.step_ids, B_bkt, slot.rng_seeds_np, slot.rng_temps_np
        )

        ws_dev, t_obs_dev, pt_dev, seq_dev, qval_dev, t_now_dev, rng_seeds, rng_temps = (
            be.upload_causal_metadata(
                slot, grid_time=True, include_rng=True, include_rng_temps=True
            )
        )

        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.thinker_kv.arena_idx]
        n_rec = len(self.conv_handles)
        rec_pools: List[Any] = []
        rec_slots_rows: List[Any] = []
        rec_vlens_dev: Any = None
        for r_idx in range(n_rec):
            c_pool, c_slots, vl_dev = ctx.recurrent_slots_and_lens(
                self.conv_handles[r_idx], valid_lens
            )
            g_pool, g_slots, _ = ctx.recurrent_slots_and_lens(
                self.gdn_handles[r_idx], valid_lens
            )
            rec_pools.append(c_pool)
            rec_pools.append(g_pool)
            rec_slots_rows.append(be.reshape(c_slots, (1, B_bkt)))
            rec_slots_rows.append(be.reshape(g_slots, (1, B_bkt)))
            if rec_vlens_dev is None:
                rec_vlens_dev = vl_dev

        all_rec_slots_dev = (
            be.concat(rec_slots_rows, axis=0)
            if rec_slots_rows
            else be.zeros((1, B_bkt), dtype="int32")
        )
        if rec_vlens_dev is None:
            rec_vlens_dev = be.int32_tensor(
                list(valid_lens) + [0] * (B_bkt - len(valid_lens))
            )

        def _build_logits_stage():
            def _logits_fn(toks_in, ws, tobs, pt, seql, qval, tnow, rec_slots_2d, rec_vl):
                B_c = int(toks_in.shape[0])
                cur = self.embed_tokens(toks_in)
                for blk in self.layers:
                    if isinstance(blk, Qwen35FullAttentionLayer):
                        cur = blk.forward_paged(
                            cur, kv_pool_buf, ws, tobs, pt, seql, qval, tnow
                        )
                    else:
                        assert isinstance(blk, Qwen35GatedDeltaNetLayer)
                        ri = blk.rec_idx
                        cur = blk.forward_recurrent(
                            cur,
                            rec_pools[2 * ri],
                            be.reshape(rec_slots_2d[2 * ri], (B_c,)),
                            rec_pools[2 * ri + 1],
                            be.reshape(rec_slots_2d[2 * ri + 1], (B_c,)),
                            rec_vl,
                        )
                h_last = be.reshape(self.norm(cur), (B_c, cfg.hidden_size))
                return self.lm_head(h_last)

            return _logits_fn, [kv_pool_buf, *rec_pools]

        next_tok_ids = engine.run_compiled_decode_with_sampling(
            ctx,
            "qwen35_hybrid_decode_whole",
            any_stoch,
            row_filters,
            _build_logits_stage,
            rng_seeds,
            rng_temps,
            tok_batch,
            ws_dev,
            t_obs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            t_now_dev,
            all_rec_slots_dev,
            rec_vlens_dev,
        )
        for b_idx, _, _ in inputs:
            ctx.emit(
                self.out_text,
                b_idx,
                next_tok_ids[b_idx : b_idx + 1],
                num_tokens=1,
                duration_ms=40.0,
            )
        return next_tok_ids
