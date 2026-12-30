"""Native Pretrained Qwen2.5-Omni & Qwen2.5-VL Binding on DuplexRT's Narrow Waist.

Maps HuggingFace Qwen2.5-Omni / Qwen2.5-VL .safetensors checkpoints directly onto
DuplexRT's declarative streams, <= 2 ms sliced Vision Transformer with dirty-window
updates, O(1) spatial-tile PagedKVArena anchoring, and 3-axis online M-RoPE Thinker blocks.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from ..api import OmniModel, PagedKVHandle, SessionSpec, StreamHandle
from ..backends.base import BackendDevice
from ..checkpoints import MappedWeightArchive
from ..nn.layers import (
    Conv1d,
    Embedding,
    Layer,
    LayerNorm,
    Linear,
    RMSNorm,
    SwiGLUFFN,
    TemporalAttentionBlock,
)
from ..runtime import StageExecutionContext, select_token_bucket
from .qwen_common import (
    SEC_NS,
    MixedCanvasSegment,
    QwenCanvasSessionState,
    VisionFramePacket,
    finish_vision_slice_item,
    merge_tile_blocks,
    plan_vision_slice_canvas,
    prefill_audio_turn_with_canvas,
    prefill_text_turn_with_canvas,
    select_dirty_tile_blocks,
)

__all__ = ["Qwen25OmniConfig", "Qwen25OmniModel", "VisionFramePacket"]


_VIT_WIN_BUCKETS: Tuple[int, ...] = (1, 2, 4, 8, 16, 24, 32, 48, 64)


@dataclass
class Qwen25OmniConfig:
    model_type: str = "qwen2_5_omni"
    # Vision encoder parameters
    vision_depth: int = 32
    vision_dim: int = 1280
    vision_heads: int = 16
    vision_ffn_dim: int = 3420
    vision_out_dim: int = 2048
    vision_mlp_bias: bool = True
    patch_size: int = 14
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    window_size: int = 112
    fullatt_block_indexes: Tuple[int, ...] = (7, 15, 23, 31)
    vision_rope_theta: float = 10000.0
    # Thinker LLM parameters
    vocab_size: int = 151936
    hidden_size: int = 2048
    intermediate_size: int = 11008
    num_hidden_layers: int = 36
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    mrope_section: Tuple[int, int, int] = (16, 24, 24)
    tie_word_embeddings: bool = False
    # Audio encoder parameters (present on Qwen2.5-Omni; absent on Qwen2.5-VL)
    has_audio_tower: bool = False
    audio_layers: int = 32
    audio_dim: int = 1280
    audio_heads: int = 20
    audio_ffn_dim: int = 5120
    audio_num_mel_bins: int = 128
    audio_max_source_positions: int = 1500
    audio_n_window: int = 100
    audio_out_dim: int = 2048
    # Special tokens & runtime slicing
    im_start_token_id: int = 151644
    user_token_id: int = 872
    vision_bos_token_id: int = 151652
    vision_eos_token_id: int = 151653
    audio_eos_token_id: int = 151648
    page_size: int = 16
    max_pages: int = 1024
    vision_slices: int = 16

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    @property
    def vision_head_dim(self) -> int:
        return self.vision_dim // self.vision_heads

    @property
    def patch_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size

    @classmethod
    def from_hf_config(
        cls,
        raw_cfg: Dict[str, Any],
        *,
        max_pages: int = 1024,
        vision_slices: int = 16,
    ) -> "Qwen25OmniConfig":
        mtype = str(raw_cfg.get("model_type", "qwen2_5_omni"))
        acfg = None
        if "thinker_config" in raw_cfg:
            thk = raw_cfg["thinker_config"]
            vcfg = thk["vision_config"]
            tcfg = thk["text_config"]
            acfg = thk.get("audio_config")
        elif "vision_config" in raw_cfg:
            vcfg = raw_cfg["vision_config"]
            tcfg = raw_cfg.get("text_config", raw_cfg)
        else:
            raise ValueError(f"Unrecognized Qwen2.5 multimodal config structure (model_type={mtype})")

        rope_sec = (
            tcfg.get("rope_scaling", {}).get("mrope_section")
            or tcfg.get("rope_parameters", {}).get("mrope_section")
            or [16, 24, 24]
        )
        v_rope_theta = float(vcfg.get("rope_parameters", {}).get("rope_theta", 10000.0))
        return cls(
            model_type=mtype,
            vision_depth=int(vcfg.get("depth", 32)),
            vision_dim=int(vcfg.get("hidden_size", vcfg.get("embed_dim", 1280))),
            vision_heads=int(vcfg.get("num_heads", 16)),
            vision_ffn_dim=int(vcfg.get("intermediate_size", 3420)),
            vision_out_dim=int(vcfg.get("out_hidden_size", tcfg["hidden_size"])),
            vision_mlp_bias=bool(vcfg.get("mlp_bias", True)),
            patch_size=int(vcfg.get("patch_size", 14)),
            temporal_patch_size=int(vcfg.get("temporal_patch_size", 2)),
            spatial_merge_size=int(vcfg.get("spatial_merge_size", 2)),
            window_size=int(vcfg.get("window_size", 112)),
            fullatt_block_indexes=tuple(
                int(i) for i in vcfg.get("fullatt_block_indexes", [7, 15, 23, 31])
            ),
            vision_rope_theta=v_rope_theta,
            vocab_size=int(tcfg["vocab_size"]),
            hidden_size=int(tcfg["hidden_size"]),
            intermediate_size=int(tcfg["intermediate_size"]),
            num_hidden_layers=int(tcfg["num_hidden_layers"]),
            num_attention_heads=int(tcfg["num_attention_heads"]),
            num_key_value_heads=int(tcfg["num_key_value_heads"]),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tcfg.get("rope_theta", 1000000.0)),
            mrope_section=(int(rope_sec[0]), int(rope_sec[1]), int(rope_sec[2])),
            tie_word_embeddings=bool(
                tcfg.get("tie_word_embeddings", raw_cfg.get("tie_word_embeddings", False))
            ),
            has_audio_tower=bool(acfg is not None),
            audio_layers=int(acfg.get("encoder_layers", 32)) if acfg else 32,
            audio_dim=int(acfg.get("d_model", 1280)) if acfg else 1280,
            audio_heads=int(acfg.get("encoder_attention_heads", 20)) if acfg else 20,
            audio_ffn_dim=int(acfg.get("encoder_ffn_dim", 5120)) if acfg else 5120,
            audio_num_mel_bins=int(acfg.get("num_mel_bins", 128)) if acfg else 128,
            audio_max_source_positions=int(acfg.get("max_source_positions", 1500)) if acfg else 1500,
            audio_n_window=int(acfg.get("n_window", 100)) if acfg else 100,
            audio_out_dim=int(acfg.get("output_dim", tcfg["hidden_size"]))
            if acfg
            else int(tcfg["hidden_size"]),
            max_pages=max_pages,
            vision_slices=vision_slices,
        )


class Qwen25VisionLayer(Layer):
    """Qwen2.5-Omni / Qwen2.5-VL Vision Block supporting windowed & global tile-cached attention."""

    def __init__(self, dim: int, num_heads: int, ffn_dim: int, mlp_bias: bool) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.norm1 = RMSNorm(dim, eps=1e-6)
        self.q = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.k = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.v = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.norm2 = RMSNorm(dim, eps=1e-6)
        self.mlp = SwiGLUFFN(dim, ffn_dim, bias=mlp_bias, quant_tier="bf16")

    def forward_windowed(self, h: Any, cos_win: Any, sin_win: Any, n_win: int, p_per_win: int) -> Any:
        assert self._backend is not None
        be = self._backend
        n_tok = n_win * p_per_win
        nh = self.norm1(h)
        q = be.apply_rotary_half_split(
            be.reshape(self.q(nh), (n_tok, self.num_heads, self.head_dim)), cos_win, sin_win
        )
        k = be.apply_rotary_half_split(
            be.reshape(self.k(nh), (n_tok, self.num_heads, self.head_dim)), cos_win, sin_win
        )
        v = be.reshape(self.v(nh), (n_tok, self.num_heads, self.head_dim))

        qw = be.transpose(be.reshape(q, (n_win, p_per_win, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        kw = be.transpose(be.reshape(k, (n_win, p_per_win, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        vw = be.transpose(be.reshape(v, (n_win, p_per_win, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(qw, kw, vw, scale=self.scale)
        h = h + self.proj(be.reshape(be.transpose(attn, (0, 2, 1, 3)), (n_tok, self.dim)))
        return h + self.mlp(self.norm2(h))

    def forward_global_with_tile_cache(
        self,
        h: Any,
        cos_dirty: Any,
        sin_dirty: Any,
        dirty_indices: List[int],
        tile_kv_cache: Optional[Tuple[List[Any], List[Any]]],
        total_tiles: int,
        p_per_win: int,
    ) -> Tuple[Any, Tuple[List[Any], List[Any]]]:
        assert self._backend is not None
        be = self._backend
        n_dirty = len(dirty_indices)
        n_tok = n_dirty * p_per_win
        nh = self.norm1(h)
        q = be.apply_rotary_half_split(
            be.reshape(self.q(nh), (n_tok, self.num_heads, self.head_dim)), cos_dirty, sin_dirty
        )
        k = be.apply_rotary_half_split(
            be.reshape(self.k(nh), (n_tok, self.num_heads, self.head_dim)), cos_dirty, sin_dirty
        )
        v = be.reshape(self.v(nh), (n_tok, self.num_heads, self.head_dim))

        if n_dirty == total_tiles:
            k_tiles = [k[i * p_per_win : (i + 1) * p_per_win] for i in range(total_tiles)]
            v_tiles = [v[i * p_per_win : (i + 1) * p_per_win] for i in range(total_tiles)]
            k_all, v_all = k, v
        else:
            assert tile_kv_cache is not None and len(tile_kv_cache[0]) == total_tiles
            k_tiles = list(tile_kv_cache[0])
            v_tiles = list(tile_kv_cache[1])
            for local_i, tile_idx in enumerate(dirty_indices):
                k_tiles[tile_idx] = k[local_i * p_per_win : (local_i + 1) * p_per_win]
                v_tiles[tile_idx] = v[local_i * p_per_win : (local_i + 1) * p_per_win]
            k_all = be.concat(k_tiles, axis=0)
            v_all = be.concat(v_tiles, axis=0)

        tot_tok = total_tiles * p_per_win
        qg = be.transpose(be.reshape(q, (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        kg = be.transpose(be.reshape(k_all, (1, tot_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        vg = be.transpose(be.reshape(v_all, (1, tot_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(qg, kg, vg, scale=self.scale)
        h = h + self.proj(be.reshape(be.transpose(attn, (0, 2, 1, 3)), (n_tok, self.dim)))
        return h + self.mlp(self.norm2(h)), (k_tiles, v_tiles)


class Qwen25PatchMerger(Layer):
    def __init__(self, context_dim: int, out_dim: int, merge_size: int = 2) -> None:
        super().__init__()
        self.merged_dim = context_dim * (merge_size * merge_size)
        self.ln_q = RMSNorm(context_dim, eps=1e-6)
        self.mlp_0 = Linear(self.merged_dim, self.merged_dim, bias=True, quant_tier="bf16")
        self.mlp_2 = Linear(self.merged_dim, out_dim, bias=True, quant_tier="bf16")

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        merged = be.reshape(self.ln_q(x), (int(x.shape[0]) // 4, self.merged_dim))
        return self.mlp_2(be.gelu(self.mlp_0(merged)))


class Qwen25AudioEncoderLayer(Layer):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.attn_norm = LayerNorm(dim, eps=1e-5, bias=True)
        self.q_proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.k_proj = Linear(dim, dim, bias=False, quant_tier="bf16")
        self.v_proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.out_proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.ffn_norm = LayerNorm(dim, eps=1e-5, bias=True)
        self.fc1 = Linear(dim, ffn_dim, bias=True, quant_tier="bf16")
        self.fc2 = Linear(ffn_dim, dim, bias=True, quant_tier="bf16")

    def forward_masked(self, h: Any, attn_mask: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        nh = self.attn_norm(h)
        n_tok = int(nh.shape[0])
        qs = be.transpose(
            be.reshape(self.q_proj(nh), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3)
        )
        ks = be.transpose(
            be.reshape(self.k_proj(nh), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3)
        )
        vs = be.transpose(
            be.reshape(self.v_proj(nh), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3)
        )
        at = be.sdpa(qs, ks, vs, scale=self.scale, mask=attn_mask)
        attn_flat = be.reshape(be.transpose(at, (0, 2, 1, 3)), (n_tok, self.dim))
        h = h + self.out_proj(attn_flat)
        return h + self.fc2(be.gelu(self.fc1(self.ffn_norm(h))))


class Qwen25AudioEncoder(Layer):
    def __init__(self, cfg: Qwen25OmniConfig) -> None:
        super().__init__()
        self.cfg = cfg
        self.conv1 = Conv1d(cfg.audio_num_mel_bins, cfg.audio_dim, kernel_size=3, stride=1, padding=1, bias=True)
        self.conv2 = Conv1d(cfg.audio_dim, cfg.audio_dim, kernel_size=3, stride=2, padding=1, bias=True)
        self.layers = [
            Qwen25AudioEncoderLayer(cfg.audio_dim, cfg.audio_heads, cfg.audio_ffn_dim)
            for _ in range(cfg.audio_layers)
        ]
        self.ln_post = LayerNorm(cfg.audio_dim, eps=1e-5, bias=True)
        self.proj = Linear(cfg.audio_dim, cfg.audio_out_dim, bias=True, quant_tier="bf16")
        self._pos_embed_dev: Any = None
        self._compiled_layers: Optional[Callable[..., Any]] = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, weights, prefix, rng)
        half = self.cfg.audio_dim // 2
        log_inc = np.log(10000.0) / float(half - 1)
        inv_ts = np.exp(-log_inc * np.arange(half, dtype=np.float32))
        scaled = np.arange(self.cfg.audio_max_source_positions, dtype=np.float32)[:, None] * inv_ts[None, :]
        pos_np = np.concatenate([np.sin(scaled), np.cos(scaled)], axis=1).astype(np.float32)
        self._pos_embed_dev = backend.to_device(pos_np, "bf16")

        def _layers_fn(h_pad: Any, attn_mask: Any) -> Any:
            cur = h_pad
            for layer in self.layers:
                cur = layer.forward_masked(cur, attn_mask)
            return cur

        self._compiled_layers = backend.compile_slice(_layers_fn)

    def encode_mel(self, mel_frames: np.ndarray) -> Any:
        assert self._backend is not None and self._compiled_layers is not None
        be = self._backend
        cfg = self.cfg
        T_mel = int(mel_frames.shape[1])
        chunk_w = cfg.audio_n_window * 2
        n_chunks = (T_mel + chunk_w - 1) // chunk_w
        padded = np.zeros((n_chunks, chunk_w, cfg.audio_num_mel_bins), dtype=np.float32)
        mask_np = np.zeros((n_chunks, chunk_w, 1), dtype=np.float32)
        chunk_lens: List[int] = []
        for ci in range(n_chunks):
            lo = ci * chunk_w
            hi = min(T_mel, lo + chunk_w)
            clen = max(2, hi - lo)
            chunk_lens.append(clen)
            padded[ci, : hi - lo, :] = mel_frames[:, lo:hi].T
            mask_np[ci, :clen, 0] = 1.0

        x = be.gelu(self.conv1(be.to_device(padded, "bf16"))) * be.to_device(mask_np, "bf16")
        x = be.gelu(self.conv2(x))
        t_sz = int(x.shape[1])
        x = x + be.reshape(self._pos_embed_dev[:t_sz], (1, t_sz, cfg.audio_dim))

        valid_idx: List[int] = []
        cnn_lens: List[int] = []
        for ci, clen in enumerate(chunk_lens):
            olen = (clen - 1) // 2 + 1
            cnn_lens.append(olen)
            valid_idx.extend(range(ci * t_sz, ci * t_sz + olen))

        tot_cnn = sum(cnn_lens)
        n_bkt = select_token_bucket(tot_cnn)
        h = be.embedding(be.reshape(x, (n_chunks * t_sz, cfg.audio_dim)), be.int32_tensor(valid_idx))
        h_pad = h if tot_cnn == n_bkt else be.pad_first_dim(h, n_bkt)

        attn_mask_np = np.full((1, 1, n_bkt, n_bkt), -1e9, dtype=np.float32)
        cur = 0
        for cl in cnn_lens:
            attn_mask_np[0, 0, cur : cur + cl, cur : cur + cl] = 0.0
            cur += cl
        if tot_cnn < n_bkt:
            pad_diag = np.arange(tot_cnn, n_bkt)
            attn_mask_np[0, 0, pad_diag, pad_diag] = 0.0

        h_out = self._compiled_layers(h_pad, be.to_device(attn_mask_np, "bf16"))
        h = h_out if tot_cnn == n_bkt else be.slice_first_dim(h_out, tot_cnn)

        pool_len = max(1, (tot_cnn - 2) // 2 + 1)
        idx0 = be.int32_tensor(np.arange(0, pool_len * 2, 2, dtype=np.int32))
        idx1 = be.int32_tensor(np.minimum(np.arange(1, pool_len * 2 + 1, 2, dtype=np.int32), tot_cnn - 1))
        pooled = (be.embedding(h, idx0) + be.embedding(h, idx1)) * 0.5
        return be.reshape(self.proj(self.ln_post(pooled)), (1, pool_len, cfg.audio_out_dim))


@dataclass
class _Qwen25SessionState(QwenCanvasSessionState):
    vit_global_kv: Dict[int, Tuple[List[Any], List[Any]]] = field(default_factory=dict)
    vit_global_backup: Dict[int, Dict[int, Tuple[List[Any], List[Any]]]] = field(default_factory=dict)


class Qwen25OmniModel(OmniModel):
    """Pretrained Qwen2.5-Omni / Qwen2.5-VL model running on DuplexRT's narrow waist."""

    def __init__(self, cfg: Qwen25OmniConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.patch_embed = Linear(cfg.patch_dim, cfg.vision_dim, bias=False, quant_tier="bf16")
        self.vision_blocks = [
            Qwen25VisionLayer(cfg.vision_dim, cfg.vision_heads, cfg.vision_ffn_dim, cfg.vision_mlp_bias)
            for _ in range(cfg.vision_depth)
        ]
        self.merger = Qwen25PatchMerger(cfg.vision_dim, cfg.vision_out_dim, cfg.spatial_merge_size)
        self.audio_tower: Optional[Qwen25AudioEncoder] = (
            Qwen25AudioEncoder(cfg) if cfg.has_audio_tower else None
        )

        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, quant_tier="dense")
        self.thinker_blocks = [
            TemporalAttentionBlock(
                dim=cfg.hidden_size,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=cfg.intermediate_size,
                layer_idx=i,
                use_moe=False,
                qkv_bias=True,
                o_bias=False,
                rms_eps=cfg.rms_norm_eps,
                rope_sections=cfg.mrope_section,
                rope_base=cfg.rope_theta,
                rope_half_split=True,
                rope_temporal_all_axes=True,
                time_scale_hz=1.0,
                attn_tier="dense",
                ffn_tier="primary",
            )
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, bias=False, quant_tier="dense")

        self._fullatt_set = set(cfg.fullatt_block_indexes)
        self._sess_state: Dict[int, _Qwen25SessionState] = {}

        self.in_video: StreamHandle
        self.in_audio: Optional[StreamHandle] = None
        self.in_text: StreamHandle
        self.out_text: StreamHandle
        self.thinker_kv: PagedKVHandle

    def adapt_checkpoint_weights(
        self, archive: Mapping[str, np.ndarray]
    ) -> Mapping[str, np.ndarray]:
        cfg = self.cfg
        has_thinker_prefix = "thinker.model.embed_tokens.weight" in archive
        v_pre = "thinker.visual" if has_thinker_prefix else "visual"
        m_pre = "thinker.model" if has_thinker_prefix else "model"
        head_key = "thinker.lm_head.weight" if has_thinker_prefix else "lm_head.weight"

        kmap: Dict[str, Union[str, Tuple[str, Callable[[np.ndarray], np.ndarray]]]] = {}
        kmap["patch_embed.weight"] = (
            f"{v_pre}.patch_embed.proj.weight",
            lambda w: np.ascontiguousarray(w.reshape(cfg.vision_dim, -1)),
        )

        vdim = cfg.vision_dim
        for i in range(cfg.vision_depth):
            dst, src = f"vision_blocks.{i}", f"{v_pre}.blocks.{i}"
            kmap[f"{dst}.norm1.weight"] = f"{src}.norm1.weight"
            kmap[f"{dst}.norm2.weight"] = f"{src}.norm2.weight"
            if f"{src}.attn.q.weight" in archive:
                for p in ("q", "k", "v", "proj"):
                    kmap[f"{dst}.{p}.weight"] = f"{src}.attn.{p}.weight"
                    kmap[f"{dst}.{p}.bias"] = f"{src}.attn.{p}.bias"
            else:
                qkv_w, qkv_b = f"{src}.attn.qkv.weight", f"{src}.attn.qkv.bias"
                kmap[f"{dst}.q.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[0:vdim]))
                kmap[f"{dst}.k.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[vdim : 2 * vdim]))
                kmap[f"{dst}.v.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[2 * vdim : 3 * vdim]))
                kmap[f"{dst}.q.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[0:vdim]))
                kmap[f"{dst}.k.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[vdim : 2 * vdim]))
                kmap[f"{dst}.v.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[2 * vdim : 3 * vdim]))
                kmap[f"{dst}.proj.weight"] = f"{src}.attn.proj.weight"
                kmap[f"{dst}.proj.bias"] = f"{src}.attn.proj.bias"

            kmap[f"{dst}.mlp.gate.weight"] = f"{src}.mlp.gate_proj.weight"
            kmap[f"{dst}.mlp.up.weight"] = f"{src}.mlp.up_proj.weight"
            kmap[f"{dst}.mlp.down.weight"] = f"{src}.mlp.down_proj.weight"
            if cfg.vision_mlp_bias:
                kmap[f"{dst}.mlp.gate.bias"] = f"{src}.mlp.gate_proj.bias"
                kmap[f"{dst}.mlp.up.bias"] = f"{src}.mlp.up_proj.bias"
                kmap[f"{dst}.mlp.down.bias"] = f"{src}.mlp.down_proj.bias"

        kmap["merger.ln_q.weight"] = f"{v_pre}.merger.ln_q.weight"
        kmap["merger.mlp_0.weight"] = f"{v_pre}.merger.mlp.0.weight"
        kmap["merger.mlp_0.bias"] = f"{v_pre}.merger.mlp.0.bias"
        kmap["merger.mlp_2.weight"] = f"{v_pre}.merger.mlp.2.weight"
        kmap["merger.mlp_2.bias"] = f"{v_pre}.merger.mlp.2.bias"

        kmap["embed_tokens.weight"] = f"{m_pre}.embed_tokens.weight"
        for i in range(cfg.num_hidden_layers):
            dst, src = f"thinker_blocks.{i}", f"{m_pre}.layers.{i}"
            kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
            for p in ("q_proj", "k_proj", "v_proj"):
                kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
                kmap[f"{dst}.{p}.bias"] = f"{src}.self_attn.{p}.bias"
            kmap[f"{dst}.o_proj.weight"] = f"{src}.self_attn.o_proj.weight"
            kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
            kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate_proj.weight"
            kmap[f"{dst}.ffn.up.weight"] = f"{src}.mlp.up_proj.weight"
            kmap[f"{dst}.ffn.down.weight"] = f"{src}.mlp.down_proj.weight"

        kmap["norm.weight"] = f"{m_pre}.norm.weight"
        kmap["lm_head.weight"] = head_key if head_key in archive else f"{m_pre}.embed_tokens.weight"

        if cfg.has_audio_tower and "thinker.audio_tower.conv1.weight" in archive:
            a_pre = "thinker.audio_tower"
            for c_n in ("conv1", "conv2", "ln_post", "proj"):
                kmap[f"audio_tower.{c_n}.weight"] = f"{a_pre}.{c_n}.weight"
                kmap[f"audio_tower.{c_n}.bias"] = f"{a_pre}.{c_n}.bias"
            for i in range(cfg.audio_layers):
                dst, src = f"audio_tower.layers.{i}", f"{a_pre}.layers.{i}"
                kmap[f"{dst}.attn_norm.weight"] = f"{src}.self_attn_layer_norm.weight"
                kmap[f"{dst}.attn_norm.bias"] = f"{src}.self_attn_layer_norm.bias"
                kmap[f"{dst}.q_proj.weight"] = f"{src}.self_attn.q_proj.weight"
                kmap[f"{dst}.q_proj.bias"] = f"{src}.self_attn.q_proj.bias"
                kmap[f"{dst}.k_proj.weight"] = f"{src}.self_attn.k_proj.weight"
                kmap[f"{dst}.v_proj.weight"] = f"{src}.self_attn.v_proj.weight"
                kmap[f"{dst}.v_proj.bias"] = f"{src}.self_attn.v_proj.bias"
                kmap[f"{dst}.out_proj.weight"] = f"{src}.self_attn.out_proj.weight"
                kmap[f"{dst}.out_proj.bias"] = f"{src}.self_attn.out_proj.bias"
                kmap[f"{dst}.ffn_norm.weight"] = f"{src}.final_layer_norm.weight"
                kmap[f"{dst}.ffn_norm.bias"] = f"{src}.final_layer_norm.bias"
                for fc in ("fc1", "fc2"):
                    kmap[f"{dst}.{fc}.weight"] = f"{src}.{fc}.weight"
                    kmap[f"{dst}.{fc}.bias"] = f"{src}.{fc}.bias"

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
        if cfg.has_audio_tower:
            self.in_audio = spec.input_stream("audio", mode="lossless")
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
            rope_base=cfg.rope_theta,
            rope_half_split=True,
        )

        n_vis_s = max(1, min(cfg.vision_slices // 2, cfg.vision_depth))
        n_thk_s = max(1, min(cfg.vision_slices - n_vis_s, cfg.num_hidden_layers))
        slices: List[Callable[..., Any]] = []
        for s in range(n_vis_s):
            v_lo = (s * cfg.vision_depth) // n_vis_s
            v_hi = ((s + 1) * cfg.vision_depth) // n_vis_s
            slices.append(self._make_vision_slice(v_lo, v_hi, 0, 0, s == 0, s == n_vis_s - 1))
        for s in range(n_thk_s):
            t_lo = (s * cfg.num_hidden_layers) // n_thk_s
            t_hi = ((s + 1) * cfg.num_hidden_layers) // n_thk_s
            slices.append(self._make_vision_slice(0, 0, t_lo, t_hi, False, False))

        spec.add_stage(
            "vision_encoder",
            inputs=[self.in_video],
            outputs=[],
            fn_or_slices=slices,
            urgent=False,
            coalesced_fn=self._make_vision_slice(
                0, cfg.vision_depth, 0, cfg.num_hidden_layers, True, True
            ),
        )
        if cfg.has_audio_tower and self.in_audio is not None:
            spec.add_stage(
                "audio_encoder",
                inputs=[self.in_audio],
                outputs=[self.out_text],
                fn_or_slices=self._run_audio_stage,
                urgent=True,
                preemption_slack_ms=10.0,
                batch_buckets=[1],
            )
        spec.add_stage(
            "thinker_decode",
            inputs=[self.in_text],
            outputs=[self.out_text],
            fn_or_slices=self._run_thinker_decode,
            urgent=True,
            preemption_slack_ms=45.0,
        )

    def get_session_state(self, session_id: int) -> _Qwen25SessionState:
        st = self._sess_state.get(session_id)
        if st is None:
            st = _Qwen25SessionState()
            self._sess_state[session_id] = st
        return st

    def on_session_closed(self, session_id: int) -> None:
        self._sess_state.pop(session_id, None)

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.vit_global_backup.clear()
            st.reset_causal(self.cfg.page_size)

    def on_session_barge_in(self, session_id: int, confirmed_step: int) -> None:
        st = self._sess_state.get(session_id)
        if st is None:
            return
        st.rewind_canvas(confirmed_step)
        for step_b in sorted(list(st.vit_global_backup.keys()), reverse=True):
            if step_b > confirmed_step:
                st.vit_global_kv = st.vit_global_backup.pop(step_b)

    def _compute_vision_cos_sin(self, be: BackendDevice, pos_ids_2d: np.ndarray) -> Tuple[Any, Any]:
        spatial_dim = self.cfg.vision_head_dim // 2
        inv_freq = 1.0 / (
            self.cfg.vision_rope_theta
            ** (np.arange(0, spatial_dim, 2, dtype=np.float32) / float(spatial_dim))
        )
        freqs_h = pos_ids_2d[:, 0:1].astype(np.float32) * inv_freq[None, :]
        freqs_w = pos_ids_2d[:, 1:2].astype(np.float32) * inv_freq[None, :]
        freq_40 = np.concatenate([freqs_h, freqs_w], axis=-1)
        freq_80 = np.concatenate([freq_40, freq_40], axis=-1)[:, None, :]
        return be.to_device(np.cos(freq_80), "fp32"), be.to_device(np.sin(freq_80), "fp32")

    def _make_vision_slice(
        self,
        vis_lo: int,
        vis_hi: int,
        thk_lo: int,
        thk_hi: int,
        is_first: bool,
        run_merger: bool,
    ) -> Callable[..., Any]:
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
                        ctx, self.thinker_kv, sid, step_id, st, payload, pkt, page_size=cfg.page_size
                    )
                    if item is None:
                        continue
                    p_per_win = int(payload.patches_dev.shape[1])
                    tot_t = int(item["total_vis_tiles"])
                    vis_dirty: List[int] = item["vis_dirty"]
                    grid_changed = bool(item["grid_changed"])
                    if vis_dirty:
                        if step_id not in st.vit_global_backup:
                            st.vit_global_backup[step_id] = {
                                l_i: (list(kv_p[0]), list(kv_p[1]))
                                for l_i, kv_p in st.vit_global_kv.items()
                            }
                        if grid_changed or len(st.vit_global_kv) < len(self._fullatt_set):
                            st.vit_global_kv = {}
                            vit_run_dirty = list(range(tot_t))
                        else:
                            vit_run_dirty = vis_dirty
                        dirty_p = (
                            payload.patches_dev
                            if len(vit_run_dirty) == tot_t
                            else be.embedding(payload.patches_dev, be.int32_tensor(vit_run_dirty))
                        )
                        item["h_vis"] = self.patch_embed(
                            be.reshape(dirty_p, (len(vit_run_dirty) * p_per_win, cfg.patch_dim))
                        )
                        item["cos_v"], item["sin_v"] = self._compute_vision_cos_sin(
                            be, payload.vit_pos_ids[vit_run_dirty].reshape(-1, 2)
                        )
                        item["vit_run_dirty"] = vit_run_dirty
                    else:
                        item["h_vis"], item["cos_v"], item["sin_v"] = None, None, None
                        item["vit_run_dirty"] = []
                    item["p_per_win"] = p_per_win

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
                vit_dirty = item.get("vit_run_dirty", item["vis_dirty"])

                if vis_hi > vis_lo and h_vis is not None and vit_dirty:
                    p_per_win = int(item["p_per_win"])
                    n_win = len(vit_dirty)
                    l_cur = vis_lo
                    while l_cur < vis_hi:
                        if l_cur in self._fullatt_set:
                            h_vis, updated_cache = self.vision_blocks[
                                l_cur
                            ].forward_global_with_tile_cache(
                                h_vis,
                                item["cos_v"],
                                item["sin_v"],
                                vit_dirty,
                                st.vit_global_kv.get(l_cur),
                                int(item["total_vis_tiles"]),
                                p_per_win,
                            )
                            st.vit_global_kv[l_cur] = updated_cache
                            l_cur += 1
                        else:
                            w_lo = l_cur
                            while l_cur < vis_hi and l_cur not in self._fullatt_set:
                                l_cur += 1
                            w_hi = l_cur
                            nw_bkt = next((b for b in _VIT_WIN_BUCKETS if b >= n_win), n_win)
                            valid_rows = n_win * p_per_win
                            bkt_rows = nw_bkt * p_per_win

                            def _build_win_run(_lo=w_lo, _hi=w_hi, _nw=nw_bkt, _pw=p_per_win):
                                def _win_fn(h_in, cv, sv):
                                    cur_w = h_in
                                    for li in range(_lo, _hi):
                                        cur_w = self.vision_blocks[li].forward_windowed(
                                            cur_w, cv, sv, _nw, _pw
                                        )
                                    return cur_w

                                return _win_fn, ()

                            h_in_w = (
                                h_vis
                                if valid_rows == bkt_rows
                                else be.pad_first_dim(h_vis, bkt_rows)
                            )
                            cv_w = (
                                item["cos_v"]
                                if valid_rows == bkt_rows
                                else be.pad_first_dim(item["cos_v"], bkt_rows)
                            )
                            sv_w = (
                                item["sin_v"]
                                if valid_rows == bkt_rows
                                else be.pad_first_dim(item["sin_v"], bkt_rows)
                            )
                            h_out_w = ctx.run_compiled_stage(
                                f"qwen25_vit_win_{w_lo}_{w_hi}_nw{nw_bkt}_pw{p_per_win}",
                                _build_win_run,
                                h_in_w,
                                cv_w,
                                sv_w,
                            )
                            h_vis = (
                                h_out_w
                                if valid_rows == bkt_rows
                                else be.slice_first_dim(h_out_w, valid_rows)
                            )
                    item["h_vis"] = h_vis

                if run_merger and h_vis is not None and vit_dirty:
                    merged_2d = self.merger(h_vis)
                    merged_3d = be.reshape(merged_2d, (1, int(merged_2d.shape[0]), cfg.hidden_size))
                    tot_t = int(item["total_vis_tiles"])
                    prev_vis = (
                        st.latest_vis
                        if (
                            st.latest_vis is not None
                            and (st.latest_vis.llm_grid_h, st.latest_vis.llm_grid_w)
                            == (int(item["llm_grid_h"]), int(item["llm_grid_w"]))
                        )
                        else None
                    )
                    full_h = merge_tile_blocks(
                        be,
                        prev_vis.h_vis if prev_vis is not None else None,
                        merged_3d,
                        vit_dirty,
                        tot_t,
                        cfg.page_size,
                    )
                    item["full_h_vis"] = full_h
                    vis_dirty = item["vis_dirty"]
                    item["h_vis"] = (
                        merged_3d
                        if vit_dirty == vis_dirty
                        else select_dirty_tile_blocks(be, full_h, vis_dirty, tot_t, cfg.page_size)
                    )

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
            "qwen25_thinker_mixed",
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

    def _run_audio_stage(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        if self.audio_tower is None or self.in_audio is None:
            return None
        for b_idx, payload, _ in ctx.stream_inputs(self.in_audio):
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            st = self.get_session_state(sid)
            if payload.prefix_token_ids.size > 0:
                st.snapshot_canvas(step_id)
                st.turn_vis_anchored = False
            prefill_audio_turn_with_canvas(
                ctx,
                self.thinker_kv,
                self.embed_tokens,
                self.audio_tower,
                b_idx,
                payload,
                st,
                self.cfg,
                run_segments_fn=lambda bi, segs, em: self._run_mixed_segments_1b(
                    ctx, bi, segs, emit_next_token=em
                ),
            )
        return None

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
                if L_i > 1 and int(tok_np[0]) != cfg.audio_eos_token_id:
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
                    h_last = be.embedding(be.reshape(h_n, (B_c * L_c, cfg.hidden_size)), last_idx)
                return self.lm_head(h_last)

            return _logits_fn, [kv_pool_buf]

        next_tok_ids = engine.run_compiled_decode_with_sampling(
            ctx,
            "qwen25_thinker_decode_whole",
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
            ctx.emit(self.out_text, b_idx, next_tok_ids[b_idx : b_idx + 1], num_tokens=1, duration_ms=40.0)
        return next_tok_ids
