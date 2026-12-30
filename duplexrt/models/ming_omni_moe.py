"""Native Pretrained Ming-flash-omni-2.0 (BailingMM2 / BailingMoeV2) Binding on DuplexRT's Narrow Waist.

Maps inclusionAI/Ming-flash-omni-2.0 (`bailingmm_moe_v2_lite`) checkpoints onto DuplexRT's
declarative streams, sliced 27-layer Vision Transformer + L2-normalized MLP projector with
O(1) spatial-tile PagedKVArena anchoring, partial-rotary VideoRoPE (`partial_rotary_factor=0.5`,
body-diagonal centered 2D spatial coords), Layer-0 dense SwiGLU, and Layers 1..31 256-expert
MultiRouter grouped-sigmoid top-8 Sparse MoE + shared expert with microsecond barge-in rollback.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..api import OmniModel, PagedKVHandle, SessionSpec, StreamHandle
from ..backends.base import BackendDevice, MoEExpertsHandle
from ..checkpoints import MappedWeightArchive
from ..nn.layers import (
    VALID_QUANT_TIERS,
    Embedding,
    Layer,
    Linear,
    RMSNorm,
    SwiGLUFFN,
    TemporalAttentionBlock,
    _raw_or_f32,
    resolve_layer_precision,
)
from ..runtime import StageExecutionContext
from .qwen3_omni_moe import Qwen3VisionLayer, Qwen3VisionPatchMerger
from .qwen_common import (
    SEC_NS,
    MixedCanvasSegment,
    QwenCanvasSessionState,
    VisionFramePacket,
    finish_vision_slice_item,
    merge_tile_blocks,
    plan_vision_slice_canvas,
    prefill_text_turn_with_canvas,
    select_dirty_tile_blocks,
)

__all__ = ["MingOmniMoeConfig", "MingOmniMoeModel"]


@dataclass
class MingOmniMoeConfig:
    model_type: str = "bailingmm_moe_v2_lite"
    # Vision encoder (27-layer Qwen3MoeVisionTransformer, use_deepstack=False + 2-layer MLP + L2 norm)
    vision_depth: int = 27
    vision_dim: int = 1152
    vision_heads: int = 16
    vision_ffn_dim: int = 4304
    vision_out_dim: int = 4096
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    window_size: int = 128
    num_position_embeddings: int = 2304
    vision_rope_theta: float = 10000.0
    mlp_depth: int = 2

    # BailingMoeV2 LLM (32 layers: Layer 0 dense, Layers 1..31 256-expert top-8 MultiRouter MoE)
    vocab_size: int = 157184
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    first_k_dense_replace: int = 1
    intermediate_size: int = 9216
    moe_intermediate_size: int = 1024
    num_experts: int = 256
    num_experts_per_tok: int = 8
    num_shared_experts: int = 1
    router_type: str = "MultiRouter"
    n_group: int = 8
    topk_group: int = 4
    routed_scaling_factor: float = 2.5
    norm_topk_prob: bool = True
    use_expert_bias: bool = True
    use_qkv_bias: bool = False
    use_bias: bool = False
    use_qk_norm: bool = True
    tie_word_embeddings: bool = False
    rms_norm_eps: float = 1e-6
    rope_theta: float = 2400000.0
    partial_rotary_factor: float = 0.5
    rope_type: str = "video_rope"
    mrope_section: Tuple[int, int, int] = (8, 12, 12)

    # Special token IDs & turn framing metadata
    vision_bos_token_id: int = 157158
    vision_eos_token_id: int = 157159
    vision_eos_append_newline_id: Optional[int] = None
    audio_eos_token_id: int = -1
    role_end_token_id: int = 156895
    pad_token_id: int = 156892
    turn_open_prefixes: Tuple[Tuple[int, ...], ...] = ()
    turn_open_consume_newline: bool = False

    # DuplexRT PagedKVArena & slice scheduling parameters
    page_size: int = 16
    max_pages: int = 2048
    vision_slices: int = 16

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
        return 2 if self.rope_type == "video_rope" else 0

    @property
    def canvas_pos_span(self) -> Optional[int]:
        return 1 if self.rope_type == "video_rope" else None

    @classmethod
    def from_hf_config(
        cls,
        raw_cfg: Dict[str, Any],
        *,
        max_pages: int = 2048,
        vision_slices: int = 16,
    ) -> "MingOmniMoeConfig":
        vis = raw_cfg.get("vision_config", {})
        llm = raw_cfg.get("llm_config", raw_cfg)
        rope_sc = llm.get("rope_scaling") or {}
        rope_type = str(rope_sc.get("rope_type", rope_sc.get("type", "video_rope")))
        hidden_sz = int(llm.get("hidden_size", 4096))
        q_heads = int(llm.get("num_attention_heads", 32))
        h_dim = int(llm.get("head_dim") or (hidden_sz // q_heads))
        p_rot = float(llm.get("partial_rotary_factor", 0.5))
        rot_pairs = int(round(h_dim * p_rot)) // 2
        raw_mrope = rope_sc.get("mrope_section")
        if isinstance(raw_mrope, (list, tuple)) and len(raw_mrope) == 3:
            mrope_sec = (int(raw_mrope[0]), int(raw_mrope[1]), int(raw_mrope[2]))
        elif rot_pairs == 32:
            mrope_sec = (8, 12, 12)
        else:
            t_p = max(1, rot_pairs // 4)
            hw_p = (rot_pairs - t_p) // 2
            mrope_sec = (rot_pairs - 2 * hw_p, hw_p, hw_p)

        p_sz = int(vis.get("patch_size", 16))
        m_sz = int(vis.get("spatial_merge_size", 2))
        return cls(
            model_type=str(raw_cfg.get("model_type", "bailingmm_moe_v2_lite")),
            vision_depth=int(vis.get("depth", 27)),
            vision_dim=int(vis.get("hidden_size", 1152)),
            vision_heads=int(vis.get("num_heads", 16)),
            vision_ffn_dim=int(vis.get("intermediate_size", 4304)),
            vision_out_dim=int(vis.get("out_hidden_size", hidden_sz)),
            patch_size=p_sz,
            temporal_patch_size=int(vis.get("temporal_patch_size", 2)),
            spatial_merge_size=m_sz,
            window_size=p_sz * m_sz * 4,
            num_position_embeddings=int(vis.get("num_position_embeddings", 2304)),
            mlp_depth=int(raw_cfg.get("mlp_depth", 2)),
            vocab_size=int(llm.get("vocab_size", 157184)),
            hidden_size=hidden_sz,
            num_hidden_layers=int(llm.get("num_hidden_layers", 32)),
            num_attention_heads=q_heads,
            num_key_value_heads=int(llm.get("num_key_value_heads", 4)),
            head_dim=h_dim,
            first_k_dense_replace=int(llm.get("first_k_dense_replace", 1)),
            intermediate_size=int(llm.get("intermediate_size", 9216)),
            moe_intermediate_size=int(llm.get("moe_intermediate_size", 1024)),
            num_experts=int(llm.get("num_experts", 256)),
            num_experts_per_tok=int(llm.get("num_experts_per_tok", 8)),
            num_shared_experts=int(llm.get("num_shared_experts") or 0),
            router_type=str(llm.get("router_type", "MultiRouter")),
            n_group=int(llm.get("n_group", 8)),
            topk_group=int(llm.get("topk_group", 4)),
            routed_scaling_factor=float(
                llm.get("routed_scaling_factor", llm.get("moe_router_topk_scaling_factor", 2.5))
            ),
            norm_topk_prob=bool(llm.get("norm_topk_prob", True)),
            use_expert_bias=bool(llm.get("use_expert_bias", True)),
            use_qkv_bias=bool(llm.get("use_qkv_bias", False)),
            use_bias=bool(llm.get("use_bias", False)),
            use_qk_norm=bool(llm.get("use_qk_norm", True)),
            tie_word_embeddings=bool(llm.get("tie_word_embeddings", False)),
            rms_norm_eps=float(llm.get("rms_norm_eps", 1e-6)),
            rope_theta=float(llm.get("rope_theta", 2400000.0)),
            partial_rotary_factor=p_rot,
            rope_type=rope_type,
            mrope_section=mrope_sec,
            vision_bos_token_id=int(llm.get("image_start_token", 157158)),
            vision_eos_token_id=int(
                llm.get("image_end_token", int(llm.get("image_patch_token", 157157)) + 2)
            ),
            role_end_token_id=int(llm.get("eos_token_id", 156895)),
            pad_token_id=int(llm.get("pad_token_id", 156892)),
            max_pages=max_pages,
            vision_slices=vision_slices,
        )


def build_partial_rotary_head_perm(head_dim: int, rotary_pairs: int) -> np.ndarray:
    """Orthogonal per-head dim permutation aligning `rotate_half(x[:2*rotary_pairs])` with `rope_half_split`."""
    num_pairs = head_dim // 2
    if rotary_pairs <= 0 or rotary_pairs >= num_pairs:
        return np.arange(head_dim, dtype=np.int32)
    rem = num_pairs - rotary_pairs
    return np.concatenate(
        [
            np.arange(0, rotary_pairs, dtype=np.int32),
            np.arange(2 * rotary_pairs, 2 * rotary_pairs + rem, dtype=np.int32),
            np.arange(rotary_pairs, 2 * rotary_pairs, dtype=np.int32),
            np.arange(2 * rotary_pairs + rem, 2 * num_pairs, dtype=np.int32),
        ],
        axis=0,
    )


class MingVisionMLPProjector(Layer):
    """`linear_proj` (`mlp_depth` Linear-GELU stack) + L2 feature normalization (`F.normalize(dim=-1)`)."""

    def __init__(self, in_dim: int, out_dim: int, mlp_depth: int = 2) -> None:
        super().__init__()
        self.linears: List[Linear] = [Linear(in_dim, out_dim, bias=True, quant_tier="bf16")]
        for _ in range(1, max(1, mlp_depth)):
            self.linears.append(Linear(out_dim, out_dim, bias=True, quant_tier="bf16"))

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        h = self.linears[0](x)
        for lin in self.linears[1:]:
            h = lin(be.gelu(h))
        return be.l2_normalize(h, axis=-1, eps=1e-12)


class MingMultiRouterMoE(Layer):
    """BailingMoeV2 grouped-sigmoid top-K Sparse MoE with modality-specific routers and shared expert."""

    def __init__(
        self,
        dim: int,
        expert_hidden_dim: int,
        *,
        num_experts: int = 256,
        top_k: int = 8,
        n_group: int = 8,
        topk_group: int = 4,
        routed_scaling_factor: float = 2.5,
        norm_topk_prob: bool = True,
        use_expert_bias: bool = True,
        router_type: str = "MultiRouter",
        shared_expert_dim: int = 1024,
        expert_tier: str = "primary",
        shared_tier: str = "dense",
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if expert_tier not in VALID_QUANT_TIERS:
            raise ValueError(
                f"Unsupported expert_tier '{expert_tier}'; expected one of {VALID_QUANT_TIERS}"
            )
        self.dim = dim
        self.expert_hidden_dim = expert_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.n_group = n_group
        self.topk_group = topk_group
        self.routed_scaling_factor = routed_scaling_factor
        self.norm_topk_prob = norm_topk_prob
        self.use_expert_bias = use_expert_bias
        self.router_type = router_type
        self.expert_tier = expert_tier
        self.group_size = group_size

        self.gate = Linear(dim, num_experts, bias=False, quant_tier="bf16")
        self.image_gate: Optional[Linear] = (
            Linear(dim, num_experts, bias=False, quant_tier="bf16")
            if router_type == "MultiRouter"
            else None
        )
        self.shared_experts: Optional[SwiGLUFFN] = (
            SwiGLUFFN(dim, shared_expert_dim, quant_tier=shared_tier)
            if shared_expert_dim > 0
            else None
        )
        self.gate_bias: Any = None
        self.image_gate_bias: Any = None
        self.experts_handle: Optional[MoEExpertsHandle] = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        zeros_e = np.zeros((self.num_experts,), dtype=np.float32)
        if self.use_expert_bias and weights is not None:
            gb_key = f"{prefix}.gate_bias"
            if gb_key not in weights:
                raise KeyError(f"Missing checkpoint router bias key '{gb_key}'")
            gb_np = weights[gb_key].astype(np.float32).reshape(self.num_experts)
            if self.image_gate is not None:
                igb_key = f"{prefix}.image_gate_bias"
                if igb_key not in weights:
                    raise KeyError(f"Missing checkpoint image router bias key '{igb_key}'")
                igb_np = weights[igb_key].astype(np.float32).reshape(self.num_experts)
            else:
                igb_np = zeros_e
        else:
            gb_np = zeros_e
            igb_np = zeros_e
        self.gate_bias = backend.to_device(gb_np, "fp32")
        self.image_gate_bias = (
            backend.to_device(igb_np, "fp32") if self.image_gate is not None else None
        )

        g_key = f"{prefix}.gate_weight"
        u_key = f"{prefix}.up_weight"
        d_key = f"{prefix}.down_weight"
        gs_key = f"{prefix}.gate_scales"
        us_key = f"{prefix}.up_scales"
        ds_key = f"{prefix}.down_scales"
        if (
            weights is not None
            and gs_key in weights
            and us_key in weights
            and ds_key in weights
        ):
            self.experts_handle = backend.prepare_prequantized_moe_experts(
                _raw_or_f32(weights, g_key),
                _raw_or_f32(weights, gs_key),
                _raw_or_f32(weights, u_key),
                _raw_or_f32(weights, us_key),
                _raw_or_f32(weights, d_key),
                _raw_or_f32(weights, ds_key),
                num_experts=self.num_experts,
                dim=self.dim,
                expert_hidden_dim=self.expert_hidden_dim,
                gate_biases=_raw_or_f32(weights, f"{prefix}.gate_biases")
                if f"{prefix}.gate_biases" in weights
                else None,
                up_biases=_raw_or_f32(weights, f"{prefix}.up_biases")
                if f"{prefix}.up_biases" in weights
                else None,
                down_biases=_raw_or_f32(weights, f"{prefix}.down_biases")
                if f"{prefix}.down_biases" in weights
                else None,
                gate_zeros=_raw_or_f32(weights, f"{prefix}.gate_zeros")
                if f"{prefix}.gate_zeros" in weights
                else None,
                up_zeros=_raw_or_f32(weights, f"{prefix}.up_zeros")
                if f"{prefix}.up_zeros" in weights
                else None,
                down_zeros=_raw_or_f32(weights, f"{prefix}.down_zeros")
                if f"{prefix}.down_zeros" in weights
                else None,
            )
            return

        if weights is not None:
            for req_k in (g_key, u_key, d_key):
                if req_k not in weights:
                    raise KeyError(f"Missing checkpoint MoE weight key '{req_k}'")
            gate_np = _raw_or_f32(weights, g_key)
            up_np = _raw_or_f32(weights, u_key)
            down_np = _raw_or_f32(weights, d_key)
        else:
            sc_in = 1.0 / np.sqrt(float(self.dim))
            sc_hid = 1.0 / np.sqrt(float(self.expert_hidden_dim))
            gate_np = (
                rng.standard_normal((self.num_experts, self.expert_hidden_dim, self.dim)) * sc_in
            ).astype(np.float32)
            up_np = (
                rng.standard_normal((self.num_experts, self.expert_hidden_dim, self.dim)) * sc_in
            ).astype(np.float32)
            down_np = (
                rng.standard_normal((self.num_experts, self.dim, self.expert_hidden_dim)) * sc_hid
            ).astype(np.float32)

        eff_prec = resolve_layer_precision(
            backend,
            precision,
            self.expert_tier,
            in_features=self.dim,
            out_features=self.expert_hidden_dim,
        )
        self.experts_handle = backend.prepare_moe_experts(
            gate_np, up_np, down_np, precision=eff_prec, group_size=self.group_size
        )

    def _route(self, x_part: Any, router: Linear, bias_dev: Any) -> Tuple[Any, Any]:
        assert self._backend is not None
        logits = router(x_part)
        return self._backend.group_limited_sigmoid_topk(
            logits,
            bias_dev,
            n_group=self.n_group,
            topk_group=self.topk_group,
            top_k=self.top_k,
            routed_scaling_factor=self.routed_scaling_factor,
            norm_topk_prob=self.norm_topk_prob,
        )

    def __call__(self, x: Any, *, q_causal_ranks: Optional[Any] = None) -> Any:
        assert self._backend is not None and self.experts_handle is not None
        be = self._backend
        if q_causal_ranks is None or self.image_gate is None:
            top_idx, top_w = self._route(x, self.gate, self.gate_bias)
        else:
            B, L, _ = [int(s) for s in x.shape]
            idx_t, w_t = self._route(x, self.gate, self.gate_bias)
            idx_v, w_v = self._route(x, self.image_gate, self.image_gate_bias)
            rk_col = be.reshape(q_causal_ranks, (B * L, 1))
            top_idx = be.where_positive(rk_col, idx_v, idx_t)
            top_w = be.where_positive(rk_col, w_v, w_t)

        y = be.moe_dispatch_experts(x, top_idx, top_w, self.experts_handle)
        if self.shared_experts is not None:
            y = y + self.shared_experts(x)
        return y


class MingDecoderBlock(TemporalAttentionBlock):
    """BailingMoeV2 decoder layer combining partial-rotary VideoRoPE attention with dense or MultiRouter MoE."""

    def __init__(self, cfg: MingOmniMoeConfig, layer_idx: int) -> None:
        is_moe = layer_idx >= cfg.first_k_dense_replace
        super().__init__(
            dim=cfg.hidden_size,
            num_q_heads=cfg.num_attention_heads,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            ffn_hidden_dim=cfg.intermediate_size,
            layer_idx=layer_idx,
            use_moe=False,
            qkv_bias=cfg.use_qkv_bias,
            o_bias=cfg.use_bias,
            qk_norm=cfg.use_qk_norm,
            rms_eps=cfg.rms_norm_eps,
            rope_sections=cfg.mrope_section,
            rope_base=cfg.effective_rope_base,
            rope_half_split=True,
            rope_interleaved=cfg.rope_interleaved_mode,
            rope_temporal_all_axes=True,
            time_scale_hz=1.0,
            attn_tier="dense",
            ffn_tier="bf16" if is_moe else "primary",
        )
        self.is_moe = is_moe
        if is_moe:
            self.ffn = MingMultiRouterMoE(
                cfg.hidden_size,
                cfg.moe_intermediate_size,
                num_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_tok,
                n_group=cfg.n_group,
                topk_group=cfg.topk_group,
                routed_scaling_factor=cfg.routed_scaling_factor,
                norm_topk_prob=cfg.norm_topk_prob,
                use_expert_bias=cfg.use_expert_bias,
                router_type=cfg.router_type,
                shared_expert_dim=cfg.moe_intermediate_size * cfg.num_shared_experts,
                expert_tier="primary",
                shared_tier="dense",
            )

    def attend_and_ffn(
        self,
        x: Any,
        normed_h: Any,
        kv_pool: Any,
        page_table: Any,
        seq_lens: Any,
        q_valid_lens: Any,
        t_now_ns: Any,
        q_spatial_coords: Optional[Any] = None,
        causal_tail: bool = True,
        q_causal_ranks: Optional[Any] = None,
    ) -> Any:
        assert self._backend is not None
        B, L, _ = [int(s) for s in normed_h.shape]
        q = self._backend.reshape(self.q_proj(normed_h), (B, L, self.num_q_heads, self.head_dim))
        if self.q_norm is not None:
            q = self.q_norm(q)
        attn_out = self._backend.paged_temporal_attention(
            kv_pool,
            self.layer_idx,
            q,
            page_table,
            seq_lens,
            t_now_ns,
            q_valid_lens=q_valid_lens,
            q_spatial_coords=q_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            time_scale_hz=self.time_scale_hz,
            rope_half_split=self.rope_half_split,
            rope_interleaved=self.rope_interleaved,
            causal_tail=causal_tail,
            q_causal_ranks=q_causal_ranks,
            rope_temporal_all_axes=self.rope_temporal_all_axes,
        )
        attn_flat = self._backend.reshape(attn_out, (B, L, self.num_q_heads * self.head_dim))
        x = x + self.o_proj(attn_flat)
        h_ffn = self.ffn_norm(x)
        if self.is_moe and q_causal_ranks is not None:
            x = x + self.ffn(h_ffn, q_causal_ranks=q_causal_ranks)  # type: ignore[call-arg]
        else:
            x = x + self.ffn(h_ffn)
        return x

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
        k_causal_ranks: Optional[Any] = None,
        q_causal_ranks: Optional[Any] = None,
        causal_tail: bool = True,
    ) -> Any:
        assert self._backend is not None
        be = self._backend
        B, L, _ = [int(s) for s in x.shape]
        h, k, v = self.project_kv(x)
        be.write_paged_kv(
            kv_pool,
            self.layer_idx,
            be.reshape(k, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(v, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(write_slots, (B * L,)),
            be.reshape(token_t_obs_ns, (B * L,)),
            spatial_coords=k_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            rope_half_split=self.rope_half_split,
            rope_interleaved=self.rope_interleaved,
            causal_ranks=k_causal_ranks,
        )
        return self.attend_and_ffn(
            x,
            h,
            kv_pool,
            page_table,
            seq_lens,
            q_valid_lens,
            t_now_ns,
            q_spatial_coords=q_spatial_coords,
            causal_tail=causal_tail,
            q_causal_ranks=q_causal_ranks,
        )


class MingOmniMoeModel(OmniModel):
    """Ming-flash-omni-2.0 (`BailingMM2NativeForConditionalGeneration`) on DuplexRT's narrow waist."""

    def __init__(self, cfg: Optional[MingOmniMoeConfig] = None) -> None:
        super().__init__()
        self.cfg = cfg or MingOmniMoeConfig()
        c = self.cfg

        # 1. Vision Tower (27-layer Qwen3MoeVisionTransformer + merger + 2-layer linear_proj + L2 norm)
        self.patch_embed = Linear(c.patch_dim, c.vision_dim, bias=True, quant_tier="bf16")
        self.pos_embed = Embedding(c.num_position_embeddings, c.vision_dim)
        self.vision_blocks: List[Qwen3VisionLayer] = [
            Qwen3VisionLayer(c.vision_dim, c.vision_heads, c.vision_ffn_dim)
            for _ in range(c.vision_depth)
        ]
        self.merger = Qwen3VisionPatchMerger(
            c.vision_dim, c.vision_out_dim, merge_size=c.spatial_merge_size, use_postshuffle_norm=False
        )
        self.linear_proj = MingVisionMLPProjector(
            c.vision_out_dim, c.hidden_size, mlp_depth=c.mlp_depth
        )

        # 2. BailingMoeV2 Backbone (Layer 0 dense SwiGLU, Layers 1..31 256-expert top-8 MultiRouter MoE)
        self.embed_tokens = Embedding(c.vocab_size, c.hidden_size, quant_tier="dense")
        self.thinker_blocks: List[MingDecoderBlock] = [
            MingDecoderBlock(c, layer_idx=i) for i in range(c.num_hidden_layers)
        ]
        self.norm = RMSNorm(c.hidden_size, eps=c.rms_norm_eps)
        self.lm_head = Linear(c.hidden_size, c.vocab_size, bias=False, quant_tier="dense")

        self._sess_state: Dict[int, QwenCanvasSessionState] = {}

        self.in_video: StreamHandle
        self.in_text: StreamHandle
        self.out_text: StreamHandle
        self.thinker_kv: PagedKVHandle

    def get_session_state(self, session_id: int) -> QwenCanvasSessionState:
        st = self._sess_state.get(session_id)
        if st is None:
            st = QwenCanvasSessionState()
            self._sess_state[session_id] = st
        return st

    def on_session_closed(self, session_id: int) -> None:
        self._sess_state.pop(session_id, None)

    def on_session_barge_in(self, session_id: int, confirmed_step: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.rewind_canvas(confirmed_step)

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.reset_causal(self.cfg.page_size, canvas_pos_span=self.cfg.canvas_pos_span)

    def adapt_checkpoint_weights(
        self, archive: Mapping[str, np.ndarray]
    ) -> Mapping[str, np.ndarray]:
        cfg = self.cfg
        kmap: Dict[str, Any] = {}
        vdim = cfg.vision_dim

        # 1. Vision tower (`vision.*` + `linear_proj.*`)
        kmap["patch_embed.weight"] = (
            "vision.patch_embed.proj.weight",
            lambda w: np.ascontiguousarray(w.reshape(vdim, -1)),
        )
        kmap["patch_embed.bias"] = "vision.patch_embed.proj.bias"
        kmap["pos_embed.weight"] = "vision.pos_embed.weight"

        for i in range(cfg.vision_depth):
            dst, src = f"vision_blocks.{i}", f"vision.blocks.{i}"
            for nm in ("norm1", "norm2"):
                kmap[f"{dst}.{nm}.weight"] = f"{src}.{nm}.weight"
                kmap[f"{dst}.{nm}.bias"] = f"{src}.{nm}.bias"
            qkv_w, qkv_b = f"{src}.attn.qkv.weight", f"{src}.attn.qkv.bias"
            kmap[f"{dst}.q.weight"] = (qkv_w, lambda w, d=vdim: np.ascontiguousarray(w[0:d]))
            kmap[f"{dst}.k.weight"] = (qkv_w, lambda w, d=vdim: np.ascontiguousarray(w[d : 2 * d]))
            kmap[f"{dst}.v.weight"] = (
                qkv_w,
                lambda w, d=vdim: np.ascontiguousarray(w[2 * d : 3 * d]),
            )
            kmap[f"{dst}.q.bias"] = (qkv_b, lambda b, d=vdim: np.ascontiguousarray(b[0:d]))
            kmap[f"{dst}.k.bias"] = (qkv_b, lambda b, d=vdim: np.ascontiguousarray(b[d : 2 * d]))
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

        kmap["merger.ln_q.weight"] = "vision.merger.norm.weight"
        kmap["merger.ln_q.bias"] = "vision.merger.norm.bias"
        kmap["merger.mlp_0.weight"] = "vision.merger.linear_fc1.weight"
        kmap["merger.mlp_0.bias"] = "vision.merger.linear_fc1.bias"
        kmap["merger.mlp_2.weight"] = "vision.merger.linear_fc2.weight"
        kmap["merger.mlp_2.bias"] = "vision.merger.linear_fc2.bias"

        for idx in range(max(1, cfg.mlp_depth)):
            src_idx = 0 if idx == 0 else (2 * idx)
            kmap[f"linear_proj.linears.{idx}.weight"] = f"linear_proj.{src_idx}.weight"
            kmap[f"linear_proj.linears.{idx}.bias"] = f"linear_proj.{src_idx}.bias"

        # 2. BailingMoeV2 LLM (`model.model.*` + `model.lm_head.weight`)
        kmap["embed_tokens.weight"] = "model.model.word_embeddings.weight"
        q_dim = cfg.num_attention_heads * cfg.head_dim
        kv_dim = cfg.num_key_value_heads * cfg.head_dim
        perm = build_partial_rotary_head_perm(
            cfg.head_dim, sum(int(s) for s in cfg.mrope_section)
        )
        need_perm = not np.array_equal(perm, np.arange(cfg.head_dim, dtype=np.int32))

        def _slice_perm_2d(
            w: np.ndarray, lo: int, hi: int, n_heads: int, do_perm: bool
        ) -> np.ndarray:
            sub = w[lo:hi]
            if do_perm:
                sub = sub.reshape(n_heads, cfg.head_dim, -1)[:, perm, :].reshape(sub.shape)
            return np.ascontiguousarray(sub)

        def _slice_perm_qmeta(
            m: np.ndarray, lo: int, hi: int, n_heads: int, do_perm: bool
        ) -> np.ndarray:
            if m.ndim == 0 or m.size == 1 or m.shape[0] < hi:
                return np.ascontiguousarray(m)
            return _slice_perm_2d(m, lo, hi, n_heads, do_perm)

        def _slice_perm_1d(b: np.ndarray, lo: int, hi: int, n_heads: int, do_perm: bool) -> np.ndarray:
            sub = b[lo:hi]
            if do_perm:
                sub = sub.reshape(n_heads, cfg.head_dim)[:, perm].reshape(sub.shape)
            return np.ascontiguousarray(sub)

        for i in range(cfg.num_hidden_layers):
            dst, src = f"thinker_blocks.{i}", f"model.model.layers.{i}"
            kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
            qkv_k = f"{src}.attention.query_key_value.weight"
            kmap[f"{dst}.q_proj.weight"] = (
                qkv_k,
                lambda w, qd=q_dim, nh=cfg.num_attention_heads, dp=need_perm: _slice_perm_2d(
                    w, 0, qd, nh, dp
                ),
            )
            kmap[f"{dst}.k_proj.weight"] = (
                qkv_k,
                lambda w, qd=q_dim, kd=kv_dim, nh=cfg.num_key_value_heads, dp=need_perm: _slice_perm_2d(
                    w, qd, qd + kd, nh, dp
                ),
            )
            kmap[f"{dst}.v_proj.weight"] = (
                qkv_k,
                lambda w, qd=q_dim, kd=kv_dim: np.ascontiguousarray(w[qd + kd : qd + 2 * kd]),
            )
            qkv_base = f"{src}.attention.query_key_value"
            if f"{qkv_base}.scales" in archive:
                for q_suf in ("scales", "biases", "zeros"):
                    qk_meta = f"{qkv_base}.{q_suf}"
                    if qk_meta in archive:
                        kmap[f"{dst}.q_proj.{q_suf}"] = (
                            qk_meta,
                            lambda m, qd=q_dim, nh=cfg.num_attention_heads, dp=need_perm: _slice_perm_qmeta(
                                m, 0, qd, nh, dp
                            ),
                        )
                        kmap[f"{dst}.k_proj.{q_suf}"] = (
                            qk_meta,
                            lambda m, qd=q_dim, kd=kv_dim, nh=cfg.num_key_value_heads, dp=need_perm: _slice_perm_qmeta(
                                m, qd, qd + kd, nh, dp
                            ),
                        )
                        kmap[f"{dst}.v_proj.{q_suf}"] = (
                            qk_meta,
                            lambda m, qd=q_dim, kd=kv_dim: _slice_perm_qmeta(
                                m, qd + kd, qd + 2 * kd, cfg.num_key_value_heads, False
                            ),
                        )
            if cfg.use_qkv_bias:
                qkv_b = f"{src}.attention.query_key_value.bias"
                kmap[f"{dst}.q_proj.bias"] = (
                    qkv_b,
                    lambda b, qd=q_dim, nh=cfg.num_attention_heads, dp=need_perm: _slice_perm_1d(
                        b, 0, qd, nh, dp
                    ),
                )
                kmap[f"{dst}.k_proj.bias"] = (
                    qkv_b,
                    lambda b, qd=q_dim, kd=kv_dim, nh=cfg.num_key_value_heads, dp=need_perm: _slice_perm_1d(
                        b, qd, qd + kd, nh, dp
                    ),
                )
                kmap[f"{dst}.v_proj.bias"] = (
                    qkv_b,
                    lambda b, qd=q_dim, kd=kv_dim: np.ascontiguousarray(b[qd + kd : qd + 2 * kd]),
                )
            if cfg.use_qk_norm:
                qn_k = f"{src}.attention.q_norm.weight"
                kn_k = f"{src}.attention.k_norm.weight"
                if need_perm:
                    kmap[f"{dst}.q_norm.weight"] = (
                        qn_k,
                        lambda w: np.ascontiguousarray(w[perm]),
                    )
                    kmap[f"{dst}.k_norm.weight"] = (
                        kn_k,
                        lambda w: np.ascontiguousarray(w[perm]),
                    )
                else:
                    kmap[f"{dst}.q_norm.weight"] = qn_k
                    kmap[f"{dst}.k_norm.weight"] = kn_k
            kmap[f"{dst}.o_proj.weight"] = f"{src}.attention.dense.weight"
            if cfg.use_bias:
                kmap[f"{dst}.o_proj.bias"] = f"{src}.attention.dense.bias"

            kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
            if i < cfg.first_k_dense_replace:
                kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate_proj.weight"
                kmap[f"{dst}.ffn.up.weight"] = f"{src}.mlp.up_proj.weight"
                kmap[f"{dst}.ffn.down.weight"] = f"{src}.mlp.down_proj.weight"
            else:
                kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate.weight"
                if cfg.use_expert_bias:
                    kmap[f"{dst}.ffn.gate_bias"] = f"{src}.mlp.gate.expert_bias"
                if cfg.router_type == "MultiRouter":
                    kmap[f"{dst}.ffn.image_gate.weight"] = f"{src}.mlp.image_gate.weight"
                    if cfg.use_expert_bias:
                        kmap[f"{dst}.ffn.image_gate_bias"] = f"{src}.mlp.image_gate.expert_bias"
                if cfg.num_shared_experts > 0:
                    for dst_sp, src_sp in (
                        ("gate", "gate_proj"),
                        ("up", "up_proj"),
                        ("down", "down_proj"),
                    ):
                        kmap[f"{dst}.ffn.shared_experts.{dst_sp}.weight"] = (
                            f"{src}.mlp.shared_experts.{src_sp}.weight"
                        )

                exp_pre = f"{src}.mlp.experts"
                sw_pre = f"{src}.mlp.switch_mlp"
                for dst_p, src_p in (
                    ("gate", "gate_proj"),
                    ("up", "up_proj"),
                    ("down", "down_proj"),
                ):
                    if f"{sw_pre}.{src_p}.weight" in archive:
                        kmap[f"{dst}.ffn.{dst_p}_weight"] = f"{sw_pre}.{src_p}.weight"
                        for q_suf in ("scales", "biases", "zeros"):
                            if f"{sw_pre}.{src_p}.{q_suf}" in archive:
                                kmap[f"{dst}.ffn.{dst_p}_{q_suf}"] = f"{sw_pre}.{src_p}.{q_suf}"
                    else:
                        kmap[f"{dst}.ffn.{dst_p}_weight"] = [
                            f"{exp_pre}.{e}.{src_p}.weight" for e in range(cfg.num_experts)
                        ]
                        for q_suf in ("scales", "biases", "zeros"):
                            if f"{exp_pre}.0.{src_p}.{q_suf}" in archive:
                                kmap[f"{dst}.ffn.{dst_p}_{q_suf}"] = [
                                    f"{exp_pre}.{e}.{src_p}.{q_suf}"
                                    for e in range(cfg.num_experts)
                                ]

        kmap["norm.weight"] = "model.model.norm.weight"
        kmap["lm_head.weight"] = (
            "model.lm_head.weight"
            if (not cfg.tie_word_embeddings and "model.lm_head.weight" in archive)
            else "model.model.word_embeddings.weight"
        )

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
        self.in_video = spec.input_stream("video", mode="latest")
        self.in_text = spec.input_stream("text", mode="lossless")
        self.out_text = spec.output_stream("text", behavior="discrete", deadline_ms=40.0)

        self.thinker_kv = spec.paged_kv(
            "thinker_kv",
            num_layers=cfg.num_hidden_layers,
            num_kv_heads=cfg.num_key_value_heads,
            head_dim=cfg.head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages,
            rope_sections=cfg.mrope_section,
            rope_base=cfg.effective_rope_base,
            rope_half_split=True,
            rope_interleaved=cfg.rope_interleaved_mode,
        )

        num_s = max(1, int(cfg.vision_slices))
        vis_s = 1 if num_s == 1 else max(1, num_s // 2)
        thk_s = max(1, num_s - vis_s) if num_s > 1 else 1
        slices: List[Callable[[StageExecutionContext, Any], Any]] = []
        if num_s == 1:
            slices.append(
                self._make_vision_slice(
                    0, cfg.vision_depth, 0, cfg.num_hidden_layers, True, True
                )
            )
        else:
            for s in range(vis_s):
                lo = (s * cfg.vision_depth) // vis_s
                hi = ((s + 1) * cfg.vision_depth) // vis_s
                slices.append(self._make_vision_slice(lo, hi, 0, 0, s == 0, s == vis_s - 1))
            for s in range(thk_s):
                lo = (s * cfg.num_hidden_layers) // thk_s
                hi = ((s + 1) * cfg.num_hidden_layers) // thk_s
                slices.append(self._make_vision_slice(0, 0, lo, hi, False, False))

        spec.add_stage(
            "vision_encoder",
            inputs=[self.in_video],
            outputs=[],
            fn_or_slices=slices,
            urgent=False,
            preemption_slack_ms=14.0,
            batch_buckets=[1],
            coalesced_fn=self._make_vision_slice(
                0, cfg.vision_depth, 0, cfg.num_hidden_layers, True, True
            ),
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
        thk_lo: int,
        thk_hi: int,
        is_first: bool,
        run_merger: bool,
    ) -> Callable[[StageExecutionContext, Any], Any]:
        def _slice_fn(ctx: StageExecutionContext, carry: Any) -> Any:
            be = ctx.backend
            cfg = self.cfg

            if is_first:
                entries: List[Dict[str, Any]] = []
                for b_idx, payload, pkt in ctx.stream_inputs(self.in_video):
                    assert isinstance(payload, VisionFramePacket)
                    sid = int(ctx.session_ids[b_idx])
                    step_id = int(ctx.step_ids[b_idx])
                    st = self.get_session_state(sid)
                    item = plan_vision_slice_canvas(
                        ctx,
                        self.thinker_kv,
                        sid,
                        step_id,
                        st,
                        payload,
                        pkt,
                        page_size=cfg.page_size,
                        canvas_pos_span=cfg.canvas_pos_span,
                    )
                    if item is None:
                        continue
                    tot_t = int(item["total_vis_tiles"])
                    p_per_win = int(payload.patches_dev.shape[1])
                    if item["vis_dirty"]:
                        all_vpos = payload.vit_pos_ids.reshape(-1, 2)
                        h_raw = self.patch_embed(
                            be.reshape(payload.patches_dev, (tot_t * p_per_win, cfg.patch_dim))
                        )
                        v_gh = int(item["llm_grid_h"]) * cfg.spatial_merge_size
                        v_gw = int(item["llm_grid_w"]) * cfg.spatial_merge_size
                        item["h_vis"] = h_raw + self._compute_vision_pos_embed(
                            be, all_vpos, v_gh, v_gw
                        )
                        item["cos_v"], item["sin_v"] = self._compute_vision_cos_sin(be, all_vpos)
                    else:
                        item["h_vis"], item["cos_v"], item["sin_v"] = None, None, None

                    hdr_dirty: List[int] = item.get("hdr_dirty", [])
                    if hdr_dirty:
                        hdr_len = int(item["hdr_len"])
                        full_hdr = self.embed_tokens(
                            be.int32_tensor(payload.header_token_ids.reshape(1, hdr_len))
                        )
                        item["h_hdr"] = select_dirty_tile_blocks(
                            be, full_hdr, hdr_dirty, int(item["hdr_pages"]), cfg.page_size
                        )
                    else:
                        item["h_hdr"] = None
                    entries.append(item)
                carry = entries

            if not carry:
                return carry

            for item in carry:
                sid = int(item["session_id"])
                st = self.get_session_state(sid)
                h_vis = item["h_vis"]
                vis_dirty: List[int] = item["vis_dirty"]

                if vis_hi > vis_lo and h_vis is not None and vis_dirty:

                    def _build_ming_vit():
                        def _vit_fn(h_in, cv, sv):
                            cur_v = h_in
                            for li in range(vis_lo, vis_hi):
                                cur_v = self.vision_blocks[li](cur_v, cv, sv)
                            return cur_v

                        return _vit_fn, ()

                    item["h_vis"] = ctx.run_compiled_stage(
                        f"ming_vit_slice_{vis_lo}_{vis_hi}",
                        _build_ming_vit,
                        h_vis,
                        item["cos_v"],
                        item["sin_v"],
                    )
                    h_vis = item["h_vis"]

                if run_merger and h_vis is not None and vis_dirty:
                    tot_t = int(item["total_vis_tiles"])
                    proj_2d = self.linear_proj(self.merger(h_vis))
                    full_h = be.reshape(proj_2d, (1, int(proj_2d.shape[0]), cfg.hidden_size))
                    prev_vis = (
                        st.latest_vis
                        if (
                            st.latest_vis is not None
                            and (st.latest_vis.llm_grid_h, st.latest_vis.llm_grid_w)
                            == (int(item["llm_grid_h"]), int(item["llm_grid_w"]))
                        )
                        else None
                    )
                    sel_dirty = select_dirty_tile_blocks(be, full_h, vis_dirty, tot_t, cfg.page_size)
                    item["full_h_vis"] = merge_tile_blocks(
                        be,
                        prev_vis.h_vis if prev_vis is not None else None,
                        sel_dirty,
                        vis_dirty,
                        tot_t,
                        cfg.page_size,
                    )
                    item["h_vis"] = sel_dirty
                    item["deepstack"] = []
                    item["full_deepstack"] = []

                finish_vision_slice_item(
                    ctx,
                    self.thinker_kv,
                    self.thinker_blocks,
                    st,
                    item,
                    thk_lo,
                    thk_hi,
                    page_size=cfg.page_size,
                )

            return carry

        return _slice_fn

    def _run_mixed_segments_1b(
        self,
        ctx: StageExecutionContext,
        b_idx: int,
        segments: Sequence[MixedCanvasSegment],
        emit_next_token: bool = True,
    ) -> Optional[Any]:
        if not segments:
            return None
        be = ctx.backend
        cfg = self.cfg
        sid = int(ctx.session_ids[b_idx])
        step_id = int(ctx.step_ids[b_idx])

        if len(segments) == 1:
            s0 = segments[0]
            x_all = s0.x
            ws_all = s0.write_slots
            t_all = s0.t_obs_ns
            sp_all = s0.spatial_coords
            rk_all = s0.causal_ranks
        else:
            x_all = be.concat([s.x for s in segments], axis=1)
            ws_all = np.concatenate([s.write_slots for s in segments], axis=0)
            t_all = np.concatenate([s.t_obs_ns for s in segments], axis=0)
            sp_all = np.concatenate([s.spatial_coords for s in segments], axis=0)
            rk_all = np.concatenate([s.causal_ranks for s in segments], axis=0)

        L_total = int(x_all.shape[1])
        if L_total <= 0:
            return None

        h_out, _ = ctx.run_compiled_paged_pass(
            "ming_thinker_mixed",
            self.thinker_kv,
            self.thinker_blocks,
            x_all,
            session_id=sid,
            step_id=step_id,
            write_slots_1d=ws_all,
            token_t_obs_ns_1d=t_all,
            spatial_coords_2d=sp_all,
            causal_ranks_1d=rk_all,
            causal_tail=False,
        )
        if not emit_next_token:
            return None
        logits = be.reshape(
            self.lm_head(self.norm(h_out[:, L_total - 1 : L_total, :])), (1, cfg.vocab_size)
        )
        tok_dev = ctx.engine.sample_prefill_logits(logits, sid, step_id)
        ctx.emit(self.out_text, b_idx, tok_dev, num_tokens=1, duration_ms=40.0)
        return tok_dev

    def _run_thinker_decode(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.in_text)
        if not inputs:
            return None

        if any(
            int(tok_t.shape[0]) > 1
            and (
                self.get_session_state(int(ctx.session_ids[b_idx])).latest_vis is not None
                or self.get_session_state(int(ctx.session_ids[b_idx])).header_written
            )
            for b_idx, tok_t, _ in inputs
        ):
            last_out = None
            for b_idx, tok_t, _ in inputs:
                L_i = int(tok_t.shape[0])
                if L_i <= 0:
                    continue
                sid = int(ctx.session_ids[b_idx])
                step_id = int(ctx.step_ids[b_idx])
                st = self.get_session_state(sid)
                tok_np = be.to_numpy_i32(tok_t).reshape(-1)
                if L_i > 1:
                    st.snapshot_canvas(step_id)
                    st.turn_vis_anchored = False
                last_out = prefill_text_turn_with_canvas(
                    ctx,
                    self.thinker_kv,
                    self.embed_tokens,
                    b_idx,
                    tok_t,
                    tok_np,
                    st,
                    cfg,
                    run_segments_fn=lambda bi, segs, em: self._run_mixed_segments_1b(
                        ctx, bi, segs, emit_next_token=em
                    ),
                    canvas_pos_span=cfg.canvas_pos_span,
                )
            return last_out

        B_bkt = ctx.batch_bucket
        valid_lens = [0] * ctx.real_batch_size
        raw_max_l = 1
        by_b: Dict[int, Any] = {}
        for b_idx, tok_t, _ in inputs:
            L_i = int(tok_t.shape[0])
            valid_lens[b_idx] = L_i
            raw_max_l = max(raw_max_l, L_i)
            by_b[b_idx] = tok_t

        L_bkt = max(int(ctx.token_bucket), raw_max_l, 1)
        if B_bkt == 1 and 0 in by_b and valid_lens[0] == L_bkt:
            tok_batch = be.reshape(by_b[0], (1, L_bkt))
        else:
            z_row = be.zeros((L_bkt,), dtype="int32")
            rows = [be.pad_first_dim(by_b[b], L_bkt) if b in by_b else z_row for b in range(B_bkt)]
            tok_batch = be.reshape(be.concat(rows, axis=0), (B_bkt, L_bkt))

        slot = ctx.acquire_causal_metadata_slot(self.thinker_kv, L_bkt, valid_lens)
        t_obs_grid = slot.token_t_obs_ns_np.reshape(B_bkt, L_bkt)
        t_now_grid = slot.t_now_grid_np
        t_obs_grid.fill(0)
        t_now_grid.fill(0)

        for b_idx in range(ctx.real_batch_size):
            vlen = valid_lens[b_idx]
            if vlen <= 0:
                continue
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            st = self.get_session_state(sid)
            p_ns = st.advance_pos(step_id, vlen).astype(np.int64) * SEC_NS
            t_obs_grid[b_idx, :vlen] = p_ns
            t_now_grid[b_idx, :vlen] = p_ns

        for b in range(B_bkt):
            slot.last_idx_np[b] = b * L_bkt + (
                max(1, valid_lens[b]) - 1 if b < ctx.real_batch_size else 0
            )
        any_stoch, row_filters = ctx.engine.populate_batch_sampling(
            ctx.session_ids, ctx.step_ids, B_bkt, slot.rng_seeds_np, slot.rng_temps_np
        )

        (
            ws_dev,
            t_obs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            t_now_dev,
            last_flat_idx,
            rng_seeds,
            rng_temps,
        ) = be.upload_causal_metadata(
            slot,
            grid_time=True,
            include_last_idx=True,
            include_rng=True,
            include_rng_temps=True,
        )

        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.thinker_kv.arena_idx]

        def _build_logits_stage():
            def _logits_fn(toks_in, ws, tobs, pt, seql, qval, tnow, last_idx):
                B_c, L_c = [int(s) for s in toks_in.shape]
                x_emb = self.embed_tokens(toks_in)
                h_out = engine.run_causal_blocks_inline(
                    self.thinker_kv, self.thinker_blocks, x_emb, ws, tobs, pt, seql, qval, tnow
                )
                h_n = self.norm(h_out)
                if B_c == 1 and L_c == 1:
                    h_last = be.reshape(h_n, (1, cfg.hidden_size))
                else:
                    h_last = be.embedding(
                        be.reshape(h_n, (B_c * L_c, cfg.hidden_size)), last_idx
                    )
                return self.lm_head(h_last)

            return _logits_fn, [kv_pool_buf]

        next_tok_ids = engine.run_compiled_decode_with_sampling(
            ctx,
            "ming_thinker_decode_whole",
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
            last_flat_idx,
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
