"""Native Pretrained Qwen3-Omni-30B-A3B-Instruct Binding on DuplexRT's Narrow Waist.

Maps HuggingFace Qwen3-Omni Sparse MoE .safetensors checkpoints onto DuplexRT's
declarative streams, sliced 27-layer DeepStack Vision Transformer with O(1) spatial-tile
PagedKVArena anchoring, incremental 32-layer Streaming Audio Encoder, 48-layer 128-expert
Sparse MoE Thinker, and concurrent 20-layer MoE Talker + 16-group CodePredictor + causal
Code2Wav 24 kHz streaming speech synthesizer with microsecond barge-in rollback.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from ..api import OmniModel, PagedKVHandle, SessionSpec, StreamHandle
from ..backends.base import BackendDevice
from ..checkpoints import MappedWeightArchive
from ..nn.layers import (
    Conv2d,
    Embedding,
    Layer,
    LayerNorm,
    Linear,
    RMSNorm,
    TemporalAttentionBlock,
)
from ..runtime import StageExecutionContext, select_token_bucket
from .qwen3_talker import (
    Qwen3Code2Wav,
    Qwen3CodePredictor,
    Qwen3ResizeMLP,
    map_qwen3_talker_weights,
)
from .qwen_common import (
    SEC_NS,
    AudioChunkPacket,
    MixedCanvasSegment,
    QwenCanvasSessionState,
    VisionFramePacket,
    find_user_role_offset,
    finish_vision_slice_item,
    merge_tile_blocks,
    plan_vision_slice_canvas,
    prefill_audio_turn_with_canvas,
    prefill_text_turn_with_canvas,
    select_dirty_tile_blocks,
)

__all__ = ["AudioChunkPacket", "Qwen3OmniMoeConfig", "Qwen3OmniMoeModel", "VisionFramePacket"]


@dataclass
class Qwen3OmniMoeConfig:
    model_type: str = "qwen3_omni_moe"
    # Vision encoder (27-layer DeepStack ViT)
    vision_depth: int = 27
    vision_dim: int = 1152
    vision_heads: int = 16
    vision_ffn_dim: int = 4304
    vision_out_dim: int = 2048
    patch_size: int = 16
    temporal_patch_size: int = 2
    spatial_merge_size: int = 2
    window_size: int = 128
    num_position_embeddings: int = 2304
    deepstack_visual_indexes: Tuple[int, ...] = (8, 16, 24)
    vision_rope_theta: float = 10000.0

    # Audio encoder (32-layer Whisper-mel + 3x Conv2d downsampler)
    audio_layers: int = 32
    audio_dim: int = 1280
    audio_heads: int = 20
    audio_ffn_dim: int = 5120
    audio_downsample_dim: int = 480
    audio_num_mel_bins: int = 128
    audio_max_source_positions: int = 1500
    audio_n_window: int = 50
    audio_n_window_infer: int = 800
    audio_out_dim: int = 2048

    # Thinker Sparse MoE LLM (48 layers, 128 experts top-8)
    vocab_size: int = 152064
    hidden_size: int = 2048
    num_hidden_layers: int = 48
    num_attention_heads: int = 32
    num_key_value_heads: int = 4
    head_dim: int = 128
    num_experts: int = 128
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 768
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1000000.0
    mrope_section: Tuple[int, int, int] = (24, 20, 20)

    # Special token IDs
    im_start_token_id: int = 151644
    im_end_token_id: int = 151645
    system_token_id: int = 8948
    user_token_id: int = 872
    assistant_token_id: int = 77091
    vision_bos_token_id: int = 151652
    vision_eos_token_id: int = 151653
    audio_eos_token_id: int = 151648
    tool_call_bos_id: int = 151657
    tool_call_eos_id: int = 151658
    think_bos_id: int = 151667
    think_eos_id: int = 151668
    tts_pad_token_id: int = 151671
    tts_bos_token_id: int = 151672
    tts_eos_token_id: int = 151673

    # Talker MoE + CodePredictor + Code2Wav
    enable_talker: bool = True
    talker_accept_layer: int = 24
    talker_vocab_size: int = 3072
    talker_hidden_size: int = 1024
    talker_layers: int = 20
    talker_q_heads: int = 16
    talker_kv_heads: int = 2
    talker_head_dim: int = 128
    talker_num_experts: int = 128
    talker_top_k: int = 6
    talker_moe_intermediate: int = 384
    talker_shared_expert_dim: int = 768
    talker_rope_theta: float = 1000000.0
    talker_num_code_groups: int = 16
    codec_pad_id: int = 2148
    codec_bos_id: int = 2149
    codec_eos_token_id: int = 2150
    codec_nothink_id: int = 2155
    codec_think_bos_id: int = 2156
    codec_think_eos_id: int = 2157
    default_speaker_id: int = 2302

    cp_vocab_size: int = 2048
    cp_hidden_size: int = 1024
    cp_layers: int = 5
    cp_q_heads: int = 16
    cp_kv_heads: int = 8
    cp_head_dim: int = 128
    cp_intermediate_size: int = 3072
    cp_rope_theta: float = 1000000.0

    c2w_codebook_size: int = 2048
    c2w_num_quantizers: int = 16
    c2w_hidden_size: int = 1024
    c2w_layers: int = 8
    c2w_heads: int = 16
    c2w_intermediate_size: int = 3072
    c2w_rms_eps: float = 1e-5
    c2w_rope_theta: float = 10000.0
    c2w_sliding_window: int = 72
    c2w_decoder_dim: int = 1536
    c2w_upsampling_ratios: Tuple[int, ...] = (2, 2)
    c2w_upsample_rates: Tuple[int, ...] = (8, 5, 4, 3)

    page_size: int = 16
    max_pages: int = 1024
    vision_slices: int = 16

    @property
    def vision_head_dim(self) -> int:
        return self.vision_dim // self.vision_heads

    @property
    def patch_dim(self) -> int:
        return 3 * self.temporal_patch_size * self.patch_size * self.patch_size

    @property
    def total_audio_upsample(self) -> int:
        p = 1
        for r in self.c2w_upsampling_ratios:
            p *= r
        for r in self.c2w_upsample_rates:
            p *= r
        return p

    @classmethod
    def from_hf_config(
        cls,
        raw_cfg: Dict[str, Any],
        *,
        max_pages: int = 1024,
        vision_slices: int = 16,
        enable_talker: bool = True,
    ) -> "Qwen3OmniMoeConfig":
        thk = raw_cfg["thinker_config"]
        vcfg, acfg, tcfg = thk["vision_config"], thk["audio_config"], thk["text_config"]
        tk = raw_cfg.get("talker_config", {})
        tk_txt = tk.get("text_config", {})
        cp = tk.get("code_predictor_config", {})
        c2w = raw_cfg.get("code2wav_config", {})

        rope_sec = (
            tcfg.get("rope_scaling", {}).get("mrope_section")
            or tcfg.get("rope_parameters", {}).get("mrope_section")
            or [24, 20, 20]
        )
        spk_map = tk.get("speaker_id", {})
        spk_id = int(spk_map.get("ethan", next(iter(spk_map.values()), 2302)))
        has_tk = bool(raw_cfg.get("enable_audio_output", True)) and bool(tk) and enable_talker

        return cls(
            model_type=str(raw_cfg.get("model_type", "qwen3_omni_moe")),
            vision_depth=int(vcfg.get("depth", 27)),
            vision_dim=int(vcfg.get("hidden_size", 1152)),
            vision_heads=int(vcfg.get("num_heads", 16)),
            vision_ffn_dim=int(vcfg.get("intermediate_size", 4304)),
            vision_out_dim=int(vcfg.get("out_hidden_size", tcfg["hidden_size"])),
            patch_size=int(vcfg.get("patch_size", 16)),
            temporal_patch_size=int(vcfg.get("temporal_patch_size", 2)),
            spatial_merge_size=int(vcfg.get("spatial_merge_size", 2)),
            num_position_embeddings=int(vcfg.get("num_position_embeddings", 2304)),
            deepstack_visual_indexes=tuple(
                int(x) for x in vcfg.get("deepstack_visual_indexes", [8, 16, 24])
            ),
            audio_layers=int(acfg.get("encoder_layers", 32)),
            audio_dim=int(acfg.get("d_model", 1280)),
            audio_heads=int(acfg.get("encoder_attention_heads", 20)),
            audio_ffn_dim=int(acfg.get("encoder_ffn_dim", 5120)),
            audio_downsample_dim=int(acfg.get("downsample_hidden_size", 480)),
            audio_num_mel_bins=int(acfg.get("num_mel_bins", 128)),
            audio_max_source_positions=int(acfg.get("max_source_positions", 1500)),
            audio_n_window=int(acfg.get("n_window", 50)),
            audio_n_window_infer=int(acfg.get("n_window_infer", 800)),
            audio_out_dim=int(acfg.get("output_dim", tcfg["hidden_size"])),
            vocab_size=int(tcfg["vocab_size"]),
            hidden_size=int(tcfg["hidden_size"]),
            num_hidden_layers=int(tcfg["num_hidden_layers"]),
            num_attention_heads=int(tcfg["num_attention_heads"]),
            num_key_value_heads=int(tcfg["num_key_value_heads"]),
            head_dim=int(tcfg.get("head_dim", 128)),
            num_experts=int(tcfg.get("num_experts", 128)),
            num_experts_per_tok=int(tcfg.get("num_experts_per_tok", 8)),
            moe_intermediate_size=int(tcfg.get("moe_intermediate_size", 768)),
            rms_norm_eps=float(tcfg.get("rms_norm_eps", 1e-6)),
            rope_theta=float(tcfg.get("rope_theta", 1000000.0)),
            mrope_section=(int(rope_sec[0]), int(rope_sec[1]), int(rope_sec[2])),
            im_start_token_id=int(raw_cfg.get("im_start_token_id", 151644)),
            im_end_token_id=int(raw_cfg.get("im_end_token_id", 151645)),
            system_token_id=int(raw_cfg.get("system_token_id", 8948)),
            user_token_id=int(raw_cfg.get("user_token_id", 872)),
            assistant_token_id=int(raw_cfg.get("assistant_token_id", 77091)),
            vision_bos_token_id=int(
                thk.get("vision_start_token_id", raw_cfg.get("vision_start_token_id", 151652))
            ),
            vision_eos_token_id=int(
                thk.get("vision_end_token_id", raw_cfg.get("vision_end_token_id", 151653))
            ),
            audio_eos_token_id=int(
                thk.get("audio_end_token_id", raw_cfg.get("audio_end_token_id", 151648))
            ),
            tts_pad_token_id=int(raw_cfg.get("tts_pad_token_id", 151671)),
            tts_bos_token_id=int(raw_cfg.get("tts_bos_token_id", 151672)),
            tts_eos_token_id=int(raw_cfg.get("tts_eos_token_id", 151673)),
            enable_talker=has_tk,
            talker_accept_layer=int(tk.get("accept_hidden_layer", 24)),
            talker_vocab_size=int(tk_txt.get("vocab_size", 3072)),
            talker_hidden_size=int(tk_txt.get("hidden_size", 1024)),
            talker_layers=int(tk_txt.get("num_hidden_layers", 20)),
            talker_q_heads=int(tk_txt.get("num_attention_heads", 16)),
            talker_kv_heads=int(tk_txt.get("num_key_value_heads", 2)),
            talker_head_dim=int(tk_txt.get("head_dim", 128)),
            talker_num_experts=int(tk_txt.get("num_experts", 128)),
            talker_top_k=int(tk_txt.get("num_experts_per_tok", 6)),
            talker_moe_intermediate=int(tk_txt.get("moe_intermediate_size", 384)),
            talker_shared_expert_dim=int(tk_txt.get("shared_expert_intermediate_size", 768)),
            talker_rope_theta=float(tk_txt.get("rope_theta", 1000000.0)),
            talker_num_code_groups=int(tk.get("num_code_groups", 16)),
            codec_pad_id=int(tk.get("codec_pad_id", 2148)),
            codec_bos_id=int(tk.get("codec_bos_id", 2149)),
            codec_eos_token_id=int(tk.get("codec_eos_token_id", 2150)),
            codec_nothink_id=int(tk.get("codec_nothink_id", 2155)),
            codec_think_bos_id=int(tk.get("codec_think_bos_id", 2156)),
            codec_think_eos_id=int(tk.get("codec_think_eos_id", 2157)),
            default_speaker_id=spk_id,
            cp_vocab_size=int(cp.get("vocab_size", 2048)),
            cp_hidden_size=int(cp.get("hidden_size", 1024)),
            cp_layers=int(cp.get("num_hidden_layers", 5)),
            cp_q_heads=int(cp.get("num_attention_heads", 16)),
            cp_kv_heads=int(cp.get("num_key_value_heads", 8)),
            cp_head_dim=int(cp.get("head_dim", 128)),
            cp_intermediate_size=int(cp.get("intermediate_size", 3072)),
            cp_rope_theta=float(cp.get("rope_theta", 1000000.0)),
            c2w_codebook_size=int(c2w.get("codebook_size", 2048)),
            c2w_num_quantizers=int(c2w.get("num_quantizers", 16)),
            c2w_hidden_size=int(c2w.get("hidden_size", 1024)),
            c2w_layers=int(c2w.get("num_hidden_layers", 8)),
            c2w_heads=int(c2w.get("num_attention_heads", 16)),
            c2w_intermediate_size=int(c2w.get("intermediate_size", 3072)),
            c2w_rms_eps=float(c2w.get("rms_norm_eps", 1e-5)),
            c2w_rope_theta=float(c2w.get("rope_theta", 10000.0)),
            c2w_sliding_window=int(c2w.get("sliding_window", 72)),
            c2w_decoder_dim=int(c2w.get("decoder_dim", 1536)),
            c2w_upsampling_ratios=tuple(int(x) for x in c2w.get("upsampling_ratios", [2, 2])),
            c2w_upsample_rates=tuple(int(x) for x in c2w.get("upsample_rates", [8, 5, 4, 3])),
            max_pages=max_pages,
            vision_slices=vision_slices,
        )


# ---------------------------------------------------------------------------
# Sub-network 1: 27-layer DeepStack Vision Encoder
# ---------------------------------------------------------------------------


class Qwen3VisionLayer(Layer):
    def __init__(
        self, dim: int, num_heads: int, ffn_dim: int, *, gelu_approximate: bool = False
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5
        self.gelu_approximate = bool(gelu_approximate)

        self.norm1 = LayerNorm(dim, eps=1e-6, bias=True)
        self.q = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.k = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.v = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.norm2 = LayerNorm(dim, eps=1e-6, bias=True)
        self.fc1 = Linear(dim, ffn_dim, bias=True, quant_tier="bf16")
        self.fc2 = Linear(ffn_dim, dim, bias=True, quant_tier="bf16")

    def __call__(self, h: Any, cos_all: Any, sin_all: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        n_tok = int(h.shape[0])
        nh = self.norm1(h)
        q = be.apply_rotary_half_split(
            be.reshape(self.q(nh), (n_tok, self.num_heads, self.head_dim)), cos_all, sin_all
        )
        k = be.apply_rotary_half_split(
            be.reshape(self.k(nh), (n_tok, self.num_heads, self.head_dim)), cos_all, sin_all
        )
        v = be.reshape(self.v(nh), (n_tok, self.num_heads, self.head_dim))

        qg = be.transpose(be.reshape(q, (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        kg = be.transpose(be.reshape(k, (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        vg = be.transpose(be.reshape(v, (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(qg, kg, vg, scale=self.scale)
        h = h + self.proj(be.reshape(be.transpose(attn, (0, 2, 1, 3)), (n_tok, self.dim)))
        return h + self.fc2(be.gelu(self.fc1(self.norm2(h)), approximate=self.gelu_approximate))


class Qwen3VisionPatchMerger(Layer):
    def __init__(
        self,
        context_dim: int,
        out_dim: int,
        merge_size: int = 2,
        use_postshuffle_norm: bool = False,
    ) -> None:
        super().__init__()
        self.merged_dim = context_dim * (merge_size * merge_size)
        self.use_postshuffle_norm = use_postshuffle_norm
        norm_dim = self.merged_dim if use_postshuffle_norm else context_dim
        self.ln_q = LayerNorm(norm_dim, eps=1e-6, bias=True)
        self.mlp_0 = Linear(self.merged_dim, self.merged_dim, bias=True, quant_tier="bf16")
        self.mlp_2 = Linear(self.merged_dim, out_dim, bias=True, quant_tier="bf16")

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        n_out = int(x.shape[0]) // 4
        merged = (
            self.ln_q(be.reshape(x, (n_out, self.merged_dim)))
            if self.use_postshuffle_norm
            else be.reshape(self.ln_q(x), (n_out, self.merged_dim))
        )
        return self.mlp_2(be.gelu(self.mlp_0(merged)))


# ---------------------------------------------------------------------------
# Sub-network 2: 32-layer Streaming Audio Encoder
# ---------------------------------------------------------------------------


class Qwen3AudioEncoderLayer(Layer):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.attn_norm = LayerNorm(dim, eps=1e-5, bias=True)
        self.q_proj = Linear(dim, dim, bias=True, quant_tier="bf16")
        self.k_proj = Linear(dim, dim, bias=True, quant_tier="bf16")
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


class Qwen3AudioEncoder(Layer):
    def __init__(self, cfg: Qwen3OmniMoeConfig) -> None:
        super().__init__()
        self.cfg = cfg
        ds = cfg.audio_downsample_dim
        freq_out = (((cfg.audio_num_mel_bins + 1) // 2 + 1) // 2 + 1) // 2
        self.conv2d1 = Conv2d(1, ds, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2d2 = Conv2d(ds, ds, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv2d3 = Conv2d(ds, ds, kernel_size=3, stride=2, padding=1, bias=True)
        self.conv_out = Linear(ds * freq_out, cfg.audio_dim, bias=False, quant_tier="bf16")
        self.layers = [
            Qwen3AudioEncoderLayer(cfg.audio_dim, cfg.audio_heads, cfg.audio_ffn_dim)
            for _ in range(cfg.audio_layers)
        ]
        self.ln_post = LayerNorm(cfg.audio_dim, eps=1e-5, bias=True)
        self.proj1 = Linear(cfg.audio_dim, cfg.audio_dim, bias=True, quant_tier="bf16")
        self.proj2 = Linear(cfg.audio_dim, cfg.audio_out_dim, bias=True, quant_tier="bf16")
        self._pos_embed_dev: Any = None
        self._compiled_stack: Optional[Callable[..., Any]] = None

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

        def _stack_fn(h_pad: Any, attn_mask: Any) -> Any:
            cur = h_pad
            for layer in self.layers:
                cur = layer.forward_masked(cur, attn_mask)
            return self.proj2(backend.gelu(self.proj1(self.ln_post(cur))))

        self._compiled_stack = backend.compile_slice(_stack_fn)

    @staticmethod
    def _conv_out_len(L: int) -> int:
        if L <= 0:
            return 0
        f = (L - 1) // 2 + 1
        return ((f - 1) // 2 + 1 - 1) // 2 + 1

    def encode_mel(self, mel_frames: np.ndarray) -> Any:
        assert self._backend is not None and self._compiled_stack is not None
        be = self._backend
        cfg = self.cfg
        T_mel = int(mel_frames.shape[1])
        chunk_w = cfg.audio_n_window * 2
        n_chunks = (T_mel + chunk_w - 1) // chunk_w
        padded = np.zeros((n_chunks, cfg.audio_num_mel_bins, chunk_w, 1), dtype=np.float32)
        chunk_lens: List[int] = []
        for ci in range(n_chunks):
            lo, hi = ci * chunk_w, min(T_mel, (ci + 1) * chunk_w)
            chunk_lens.append(hi - lo)
            padded[ci, :, : hi - lo, 0] = mel_frames[:, lo:hi]

        x = be.gelu(self.conv2d1(be.to_device(padded, "bf16")))
        x = be.gelu(self.conv2d2(x))
        x = be.gelu(self.conv2d3(x))
        b_sz, f_sz, t_sz, c_sz = [int(s) for s in x.shape]
        x_tcf = be.reshape(be.transpose(x, (0, 2, 3, 1)), (b_sz, t_sz, c_sz * f_sz))
        h_chunks = self.conv_out(x_tcf) + be.reshape(
            self._pos_embed_dev[:t_sz], (1, t_sz, cfg.audio_dim)
        )

        valid_idx: List[int] = []
        out_lens: List[int] = []
        for ci, clen in enumerate(chunk_lens):
            olen = self._conv_out_len(clen)
            out_lens.append(olen)
            valid_idx.extend(range(ci * t_sz, ci * t_sz + olen))

        n_valid = len(valid_idx)
        n_bkt = select_token_bucket(n_valid)
        h = be.embedding(be.reshape(h_chunks, (b_sz * t_sz, cfg.audio_dim)), be.int32_tensor(valid_idx))
        h_pad = h if n_valid == n_bkt else be.pad_first_dim(h, n_bkt)

        chunks_per_win = max(1, cfg.audio_n_window_infer // chunk_w)
        mask_np = np.full((1, 1, n_bkt, n_bkt), -1e9, dtype=np.float32)
        cursor = 0
        for g0 in range(0, n_chunks, chunks_per_win):
            seg_len = sum(out_lens[g0 : min(n_chunks, g0 + chunks_per_win)])
            if seg_len > 0:
                mask_np[0, 0, cursor : cursor + seg_len, cursor : cursor + seg_len] = 0.0
                cursor += seg_len
        if n_valid < n_bkt:
            pad_diag = np.arange(n_valid, n_bkt)
            mask_np[0, 0, pad_diag, pad_diag] = 0.0

        h_out = self._compiled_stack(h_pad, be.to_device(mask_np, "bf16"))
        h_valid = h_out if n_valid == n_bkt else be.slice_first_dim(h_out, n_valid)
        return be.reshape(h_valid, (1, n_valid, cfg.audio_out_dim))


@dataclass
class _Qwen3SessionState(QwenCanvasSessionState):
    talker_user_hdr_embeds: Optional[Any] = None
    talker_turn_pre_vis_embed: Optional[Any] = None
    talker_vis_insert_idx: Optional[int] = None
    talker_vis_tile_embeds: List[Any] = field(default_factory=list)
    talker_turn_user_chunks: List[Tuple[int, Any]] = field(default_factory=list)
    talker_spec_backup: Dict[int, Tuple[bool, bool, bool]] = field(default_factory=dict)
    in_think_tag: bool = False
    in_tool_call_tag: bool = False
    talker_prefilled: bool = False
    talker_init_step: int = 0
    talker_init_hidden: Optional[Any] = None
    talker_init_c0: Optional[int] = None
    talker_pos_cursor: int = 0
    talker_pos_by_step: Dict[int, int] = field(default_factory=lambda: {0: 0})
    talker_past_hidden: Optional[Any] = None
    talker_last_c0: Optional[int] = None
    talker_spoken_embeds: List[Tuple[int, Any]] = field(default_factory=list)
    talker_gen_step: int = 0
    talker_turn_step: int = 0
    pending_talker_turn_reset: bool = False
    talker_text_finished: bool = False
    talker_eos_reached: bool = False
    rvq_codes_history: List[Tuple[int, np.ndarray, int, Any, Optional[int]]] = field(
        default_factory=list
    )
    decoded_code_cursor: int = 0


class Qwen3OmniMoeModel(OmniModel):
    """Pretrained Qwen3-Omni-30B-A3B-Instruct running natively on DuplexRT's narrow waist."""

    def __init__(self, cfg: Qwen3OmniMoeConfig) -> None:
        super().__init__()
        self.cfg = cfg

        self.patch_embed = Linear(cfg.patch_dim, cfg.vision_dim, bias=True, quant_tier="bf16")
        self.pos_embed = Embedding(cfg.num_position_embeddings, cfg.vision_dim)
        self.vision_blocks = [
            Qwen3VisionLayer(cfg.vision_dim, cfg.vision_heads, cfg.vision_ffn_dim)
            for _ in range(cfg.vision_depth)
        ]
        self.merger = Qwen3VisionPatchMerger(
            cfg.vision_dim, cfg.vision_out_dim, cfg.spatial_merge_size, use_postshuffle_norm=False
        )
        self.deepstack_mergers = [
            Qwen3VisionPatchMerger(
                cfg.vision_dim, cfg.vision_out_dim, cfg.spatial_merge_size, use_postshuffle_norm=True
            )
            for _ in cfg.deepstack_visual_indexes
        ]

        self.audio_tower = Qwen3AudioEncoder(cfg)

        self.embed_tokens = Embedding(cfg.vocab_size, cfg.hidden_size, quant_tier="dense")
        self.thinker_blocks = [
            TemporalAttentionBlock(
                dim=cfg.hidden_size,
                num_q_heads=cfg.num_attention_heads,
                num_kv_heads=cfg.num_key_value_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=cfg.moe_intermediate_size,
                layer_idx=i,
                use_moe=True,
                num_experts=cfg.num_experts,
                top_k=cfg.num_experts_per_tok,
                qkv_bias=False,
                o_bias=False,
                qk_norm=True,
                rms_eps=cfg.rms_norm_eps,
                rope_sections=cfg.mrope_section,
                rope_base=cfg.rope_theta,
                rope_half_split=True,
                rope_interleaved=True,
                rope_temporal_all_axes=True,
                time_scale_hz=1.0,
                attn_tier="dense",
                ffn_tier="primary",
            )
            for i in range(cfg.num_hidden_layers)
        ]
        self.norm = RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
        self.lm_head = Linear(cfg.hidden_size, cfg.vocab_size, bias=False, quant_tier="dense")

        if cfg.enable_talker:
            self.talker_text_proj: Optional[Qwen3ResizeMLP] = Qwen3ResizeMLP(
                cfg.hidden_size, cfg.hidden_size, cfg.talker_hidden_size
            )
            self.talker_hidden_proj: Optional[Qwen3ResizeMLP] = Qwen3ResizeMLP(
                cfg.hidden_size, cfg.hidden_size, cfg.talker_hidden_size
            )
            self.talker_codec_embed: Optional[Embedding] = Embedding(
                cfg.talker_vocab_size, cfg.talker_hidden_size
            )
            self.talker_blocks: List[TemporalAttentionBlock] = [
                TemporalAttentionBlock(
                    dim=cfg.talker_hidden_size,
                    num_q_heads=cfg.talker_q_heads,
                    num_kv_heads=cfg.talker_kv_heads,
                    head_dim=cfg.talker_head_dim,
                    ffn_hidden_dim=cfg.talker_moe_intermediate,
                    layer_idx=i,
                    use_moe=True,
                    num_experts=cfg.talker_num_experts,
                    top_k=cfg.talker_top_k,
                    moe_shared_expert_dim=cfg.talker_shared_expert_dim,
                    qkv_bias=False,
                    o_bias=False,
                    qk_norm=True,
                    rms_eps=cfg.rms_norm_eps,
                    rope_sections=cfg.mrope_section,
                    rope_base=cfg.talker_rope_theta,
                    rope_half_split=True,
                    rope_interleaved=True,
                    rope_temporal_all_axes=True,
                    time_scale_hz=1.0,
                    attn_tier="dense",
                    ffn_tier="primary",
                    moe_shared_tier="dense",
                )
                for i in range(cfg.talker_layers)
            ]
            self.talker_norm: Optional[RMSNorm] = RMSNorm(cfg.talker_hidden_size, eps=cfg.rms_norm_eps)
            self.talker_codec_head: Optional[Linear] = Linear(
                cfg.talker_hidden_size, cfg.talker_vocab_size, bias=False, quant_tier="dense"
            )
            self.code_predictor: Optional[Qwen3CodePredictor] = Qwen3CodePredictor(cfg)
            self.code2wav: Optional[Qwen3Code2Wav] = Qwen3Code2Wav(cfg)
        else:
            self.talker_text_proj = None
            self.talker_hidden_proj = None
            self.talker_codec_embed = None
            self.talker_blocks = []
            self.talker_norm = None
            self.talker_codec_head = None
            self.code_predictor = None
            self.code2wav = None

        self._deepstack_index_to_slot = {
            l_idx: slot for slot, l_idx in enumerate(cfg.deepstack_visual_indexes)
        }
        self._sess_state: Dict[int, _Qwen3SessionState] = {}
        self._talker_suppress_bias_dev: Any = None

        self.in_video: StreamHandle
        self.in_audio: StreamHandle
        self.in_text: StreamHandle
        self.talker_trigger: Optional[StreamHandle] = None
        self.out_text: StreamHandle
        self.out_speech: Optional[StreamHandle] = None
        self.thinker_kv: PagedKVHandle
        self.talker_kv: Optional[PagedKVHandle] = None

    def get_session_state(self, session_id: int) -> _Qwen3SessionState:
        st = self._sess_state.get(session_id)
        if st is None:
            st = _Qwen3SessionState()
            self._sess_state[session_id] = st
        return st

    def _talker_extra_undo(self, st: _Qwen3SessionState) -> Any:
        return (
            st.talker_user_hdr_embeds,
            st.talker_turn_pre_vis_embed,
            st.talker_vis_insert_idx,
            list(st.talker_vis_tile_embeds),
        )

    def on_session_closed(self, session_id: int) -> None:
        self._sess_state.pop(session_id, None)

    def on_prompt_turn_starting(self, session_id: int) -> None:
        st = self._sess_state.get(session_id)
        if st is not None:
            st.talker_eos_reached = True
            st.pending_talker_turn_reset = True

    def on_session_barge_in(self, session_id: int, confirmed_step: int) -> None:
        st = self._sess_state.get(session_id)
        if st is None:
            return

        def _restore_tk_extra(extra: Any) -> None:
            hdr_e, pre_e, vis_ins, tile_es = extra
            st.talker_user_hdr_embeds = hdr_e
            st.talker_turn_pre_vis_embed = pre_e
            st.talker_vis_insert_idx = vis_ins
            st.talker_vis_tile_embeds = list(tile_es)

        st.rewind_canvas(confirmed_step, restore_extra=_restore_tk_extra)
        rolled_spec = sorted(s for s in st.talker_spec_backup if s > confirmed_step)
        if rolled_spec:
            in_thk, in_tc, txt_fin = st.talker_spec_backup[rolled_spec[0]]
            st.in_think_tag = in_thk
            st.in_tool_call_tag = in_tc
            st.talker_text_finished = txt_fin
        st.talker_spec_backup = {
            s: v for s, v in st.talker_spec_backup.items() if s <= confirmed_step
        }

        tk_elig = [s for s in st.talker_pos_by_step if s <= confirmed_step]
        tk_best = max(tk_elig) if tk_elig else 0
        st.talker_pos_cursor = st.talker_pos_by_step.get(tk_best, 0)
        st.talker_pos_by_step = {
            s: p for s, p in st.talker_pos_by_step.items() if s <= confirmed_step
        }
        st.talker_turn_user_chunks = [
            (s, c) for s, c in st.talker_turn_user_chunks if s <= confirmed_step
        ]
        st.talker_spoken_embeds = [
            (s, e) for s, e in st.talker_spoken_embeds if s <= confirmed_step
        ]
        if st.talker_turn_step > confirmed_step:
            st.talker_turn_step = 0
            st.in_think_tag = False
            st.in_tool_call_tag = False
            st.talker_text_finished = False
        elif not rolled_spec and not st.talker_spec_backup:
            st.in_think_tag = False
            st.in_tool_call_tag = False
            st.talker_text_finished = False
        st.pending_talker_turn_reset = False
        if not st.talker_prefilled or st.talker_init_step > confirmed_step or not st.talker_spoken_embeds:
            st.talker_prefilled = False
            st.talker_init_step = 0
            st.talker_init_hidden = None
            st.talker_init_c0 = None
            st.talker_gen_step = 0
            st.talker_past_hidden = None
            st.talker_last_c0 = None
            st.rvq_codes_history.clear()
            st.decoded_code_cursor = 0
            st.talker_eos_reached = not (
                len(st.talker_turn_user_chunks) > 0
                or st.turn_vis_anchored
                or (0 < st.talker_turn_step <= confirmed_step)
                or bool(st.talker_spoken_embeds)
            )
        else:
            kept = [
                entry
                for entry in st.rvq_codes_history
                if entry[0] <= confirmed_step and entry[2] <= confirmed_step
            ]
            st.rvq_codes_history = kept
            st.decoded_code_cursor = min(st.decoded_code_cursor, len(kept))
            st.talker_gen_step = len(kept)
            if kept:
                st.talker_past_hidden = kept[-1][3]
                st.talker_last_c0 = kept[-1][4]
            else:
                st.talker_past_hidden = st.talker_init_hidden
                st.talker_last_c0 = st.talker_init_c0
            st.talker_eos_reached = st.talker_last_c0 == self.cfg.codec_eos_token_id

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess_state.get(session_id)
        if st is None:
            return
        st.reset_causal(self.cfg.page_size)
        self._reset_talker_turn_for_new_prompt(st)

    def adapt_checkpoint_weights(
        self, archive: Mapping[str, np.ndarray]
    ) -> Mapping[str, np.ndarray]:
        cfg = self.cfg
        kmap: Dict[str, Any] = {}

        def _stack_experts(
            src_exp_prefix: str, proj: str, num_e: int, suffix: str = "weight"
        ) -> List[str]:
            return [f"{src_exp_prefix}.{e}.{proj}.{suffix}" for e in range(num_e)]

        def _map_moe_experts(dst_ffn: str, src_mlp: str, num_e: int) -> None:
            sw_pre, exp_pre = f"{src_mlp}.switch_mlp", f"{src_mlp}.experts"
            for dst_p, src_p in (("gate", "gate_proj"), ("up", "up_proj"), ("down", "down_proj")):
                if f"{sw_pre}.{src_p}.weight" in archive:
                    kmap[f"{dst_ffn}.{dst_p}_weight"] = f"{sw_pre}.{src_p}.weight"
                    for q_suf in ("scales", "biases", "zeros"):
                        if f"{sw_pre}.{src_p}.{q_suf}" in archive:
                            kmap[f"{dst_ffn}.{dst_p}_{q_suf}"] = f"{sw_pre}.{src_p}.{q_suf}"
                else:
                    kmap[f"{dst_ffn}.{dst_p}_weight"] = _stack_experts(exp_pre, src_p, num_e, "weight")
                    for q_suf in ("scales", "biases", "zeros"):
                        if f"{exp_pre}.0.{src_p}.{q_suf}" in archive:
                            kmap[f"{dst_ffn}.{dst_p}_{q_suf}"] = _stack_experts(
                                exp_pre, src_p, num_e, q_suf
                            )

        vdim = cfg.vision_dim
        kmap["patch_embed.weight"] = (
            "thinker.visual.patch_embed.proj.weight",
            lambda w: np.ascontiguousarray(w.reshape(vdim, -1)),
        )
        kmap["patch_embed.bias"] = "thinker.visual.patch_embed.proj.bias"
        kmap["pos_embed.weight"] = "thinker.visual.pos_embed.weight"

        for i in range(cfg.vision_depth):
            dst, src = f"vision_blocks.{i}", f"thinker.visual.blocks.{i}"
            for nm in ("norm1", "norm2"):
                kmap[f"{dst}.{nm}.weight"] = f"{src}.{nm}.weight"
                kmap[f"{dst}.{nm}.bias"] = f"{src}.{nm}.bias"
            qkv_w, qkv_b = f"{src}.attn.qkv.weight", f"{src}.attn.qkv.bias"
            kmap[f"{dst}.q.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[0:vdim]))
            kmap[f"{dst}.k.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[vdim : 2 * vdim]))
            kmap[f"{dst}.v.weight"] = (qkv_w, lambda w: np.ascontiguousarray(w[2 * vdim : 3 * vdim]))
            kmap[f"{dst}.q.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[0:vdim]))
            kmap[f"{dst}.k.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[vdim : 2 * vdim]))
            kmap[f"{dst}.v.bias"] = (qkv_b, lambda b: np.ascontiguousarray(b[2 * vdim : 3 * vdim]))
            kmap[f"{dst}.proj.weight"] = f"{src}.attn.proj.weight"
            kmap[f"{dst}.proj.bias"] = f"{src}.attn.proj.bias"
            kmap[f"{dst}.fc1.weight"] = f"{src}.mlp.linear_fc1.weight"
            kmap[f"{dst}.fc1.bias"] = f"{src}.mlp.linear_fc1.bias"
            kmap[f"{dst}.fc2.weight"] = f"{src}.mlp.linear_fc2.weight"
            kmap[f"{dst}.fc2.bias"] = f"{src}.mlp.linear_fc2.bias"

        for m_dst, m_src in [("merger", "thinker.visual.merger")] + [
            (f"deepstack_mergers.{s}", f"thinker.visual.merger_list.{s}")
            for s in range(len(cfg.deepstack_visual_indexes))
        ]:
            kmap[f"{m_dst}.ln_q.weight"] = f"{m_src}.ln_q.weight"
            kmap[f"{m_dst}.ln_q.bias"] = f"{m_src}.ln_q.bias"
            kmap[f"{m_dst}.mlp_0.weight"] = f"{m_src}.mlp.0.weight"
            kmap[f"{m_dst}.mlp_0.bias"] = f"{m_src}.mlp.0.bias"
            kmap[f"{m_dst}.mlp_2.weight"] = f"{m_src}.mlp.2.weight"
            kmap[f"{m_dst}.mlp_2.bias"] = f"{m_src}.mlp.2.bias"

        for c_name in ("conv2d1", "conv2d2", "conv2d3", "ln_post", "proj1", "proj2"):
            kmap[f"audio_tower.{c_name}.weight"] = f"thinker.audio_tower.{c_name}.weight"
            kmap[f"audio_tower.{c_name}.bias"] = f"thinker.audio_tower.{c_name}.bias"
        kmap["audio_tower.conv_out.weight"] = "thinker.audio_tower.conv_out.weight"
        for i in range(cfg.audio_layers):
            dst, src = f"audio_tower.layers.{i}", f"thinker.audio_tower.layers.{i}"
            kmap[f"{dst}.attn_norm.weight"] = f"{src}.self_attn_layer_norm.weight"
            kmap[f"{dst}.attn_norm.bias"] = f"{src}.self_attn_layer_norm.bias"
            for p in ("q_proj", "k_proj", "v_proj", "out_proj"):
                kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
                kmap[f"{dst}.{p}.bias"] = f"{src}.self_attn.{p}.bias"
            kmap[f"{dst}.ffn_norm.weight"] = f"{src}.final_layer_norm.weight"
            kmap[f"{dst}.ffn_norm.bias"] = f"{src}.final_layer_norm.bias"
            for fc in ("fc1", "fc2"):
                kmap[f"{dst}.{fc}.weight"] = f"{src}.{fc}.weight"
                kmap[f"{dst}.{fc}.bias"] = f"{src}.{fc}.bias"

        kmap["embed_tokens.weight"] = "thinker.model.embed_tokens.weight"
        for i in range(cfg.num_hidden_layers):
            dst, src = f"thinker_blocks.{i}", f"thinker.model.layers.{i}"
            kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
            for p in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
                kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
            kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
            kmap[f"{dst}.ffn.router.weight"] = f"{src}.mlp.gate.weight"
            _map_moe_experts(f"{dst}.ffn", f"{src}.mlp", cfg.num_experts)
        kmap["norm.weight"] = "thinker.model.norm.weight"
        kmap["lm_head.weight"] = (
            "thinker.lm_head.weight"
            if "thinker.lm_head.weight" in archive
            else "thinker.model.embed_tokens.weight"
        )

        if cfg.enable_talker:
            map_qwen3_talker_weights(cfg, archive, kmap, _map_moe_experts)

        for dst_k, src_v in list(kmap.items()):
            if dst_k.endswith(".weight") and isinstance(src_v, str) and src_v.endswith(".weight"):
                dst_base, src_base = dst_k[: -len(".weight")], src_v[: -len(".weight")]
                if f"{src_base}.scales" in archive:
                    kmap[f"{dst_base}.scales"] = f"{src_base}.scales"
                    for q_suf in ("biases", "zeros"):
                        if f"{src_base}.{q_suf}" in archive:
                            kmap[f"{dst_base}.{q_suf}"] = f"{src_base}.{q_suf}"

        return MappedWeightArchive(archive, kmap)

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, weights, prefix, rng)
        if self.cfg.enable_talker:
            sup = np.zeros((1, self.cfg.talker_vocab_size), dtype=np.float32)
            for idx in range(self.cfg.talker_vocab_size - 1024, self.cfg.talker_vocab_size):
                if idx != self.cfg.codec_eos_token_id:
                    sup[0, idx] = -1e9
            self._talker_suppress_bias_dev = backend.to_device(sup, "bf16")

    def configure(self, spec: SessionSpec) -> None:
        cfg = self.cfg
        self.in_video = spec.input_stream("video", mode="latest")
        self.in_audio = spec.input_stream("audio", mode="lossless")
        self.in_text = spec.input_stream("text", mode="lossless")
        self.out_text = spec.output_stream("text", behavior="discrete", deadline_ms=40.0)
        if cfg.enable_talker:
            self.talker_trigger = spec.internal_stream("talker_trigger")
            self.out_speech = spec.output_stream("speech", behavior="continuous", deadline_ms=20.0)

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
            rope_interleaved=True,
        )
        if cfg.enable_talker:
            self.talker_kv = spec.paged_kv(
                "talker_kv",
                num_layers=cfg.talker_layers,
                num_kv_heads=cfg.talker_kv_heads,
                head_dim=cfg.talker_head_dim,
                page_size=cfg.page_size,
                max_pages=cfg.max_pages,
                rope_sections=cfg.mrope_section,
                rope_base=cfg.talker_rope_theta,
                rope_half_split=True,
                rope_interleaved=True,
            )

        n_vis_s = max(1, min(cfg.vision_slices // 2, cfg.vision_depth))
        n_thk_s = max(1, min(cfg.vision_slices - n_vis_s, cfg.num_hidden_layers))
        vis_slices: List[Callable[..., Any]] = []
        for s in range(n_vis_s):
            v_lo = (s * cfg.vision_depth) // n_vis_s
            v_hi = ((s + 1) * cfg.vision_depth) // n_vis_s
            vis_slices.append(self._make_vision_slice(v_lo, v_hi, 0, 0, s == 0, s == n_vis_s - 1))
        for s in range(n_thk_s):
            t_lo = (s * cfg.num_hidden_layers) // n_thk_s
            t_hi = ((s + 1) * cfg.num_hidden_layers) // n_thk_s
            vis_slices.append(self._make_vision_slice(0, 0, t_lo, t_hi, False, False))

        spec.add_stage(
            "vision_encoder",
            inputs=[self.in_video],
            outputs=[],
            fn_or_slices=vis_slices,
            urgent=False,
            coalesced_fn=self._make_vision_slice(
                0, cfg.vision_depth, 0, cfg.num_hidden_layers, True, True
            ),
        )
        thk_outs = [self.out_text] + ([self.talker_trigger] if self.talker_trigger is not None else [])
        spec.add_stage(
            "audio_encoder",
            inputs=[self.in_audio],
            outputs=thk_outs,
            fn_or_slices=self._run_audio_stage,
            urgent=True,
            preemption_slack_ms=10.0,
            batch_buckets=[1],
        )
        spec.add_stage(
            "thinker_decode",
            inputs=[self.in_text],
            outputs=thk_outs,
            fn_or_slices=self._run_thinker_decode,
            urgent=True,
            preemption_slack_ms=10.0,
        )
        if cfg.enable_talker and self.talker_trigger is not None and self.out_speech is not None:
            spec.add_stage(
                "talker_code2wav",
                inputs=[self.talker_trigger],
                outputs=[self.out_speech, self.talker_trigger],
                fn_or_slices=self._run_talker_stage,
                urgent=True,
                preemption_slack_ms=8.0,
                batch_buckets=[1],
                token_buckets=[1],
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
        side = int(round(self.cfg.num_position_embeddings ** 0.5))
        r_f = vit_pos_2d[:, 0].astype(np.float32) * float(side - 1) / float(max(vit_grid_h - 1, 1))
        c_f = vit_pos_2d[:, 1].astype(np.float32) * float(side - 1) / float(max(vit_grid_w - 1, 1))
        r0, c0 = np.floor(r_f).astype(np.int32), np.floor(c_f).astype(np.int32)
        r1, c1 = np.minimum(r0 + 1, side - 1), np.minimum(c0 + 1, side - 1)
        wr1, wc1 = r_f - r0.astype(np.float32), c_f - c0.astype(np.float32)
        wr0, wc0 = 1.0 - wr1, 1.0 - wc1
        return (
            self.pos_embed(be.int32_tensor(r0 * side + c0)) * be.to_device((wr0 * wc0)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r0 * side + c1)) * be.to_device((wr0 * wc1)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r1 * side + c0)) * be.to_device((wr1 * wc0)[:, None], "bf16")
            + self.pos_embed(be.int32_tensor(r1 * side + c1)) * be.to_device((wr1 * wc1)[:, None], "bf16")
        )

    def _make_talker_vis_tap(
        self, st: _Qwen3SessionState
    ) -> Optional[Callable[[int, Any, List[int], int], None]]:
        if self.talker_hidden_proj is None:
            return None
        accept_l = self.cfg.talker_accept_layer - 1
        ps = self.cfg.page_size
        proj_fn = self.talker_hidden_proj

        def _tap(l_idx: int, vis_h: Any, vis_dirty: List[int], tot_tiles: int) -> None:
            if l_idx != accept_l:
                return
            proj_vis = proj_fn(vis_h)
            if len(vis_dirty) == tot_tiles or len(st.talker_vis_tile_embeds) != tot_tiles:
                st.talker_vis_tile_embeds = [
                    proj_vis[i * ps : (i + 1) * ps] for i in range(len(vis_dirty))
                ]
            else:
                for local_i, t_idx in enumerate(vis_dirty):
                    st.talker_vis_tile_embeds[t_idx] = proj_vis[local_i * ps : (local_i + 1) * ps]

        return _tap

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
                        extra_undo=self._talker_extra_undo(st),
                    )
                    if item is None:
                        continue
                    p_per_win = int(payload.patches_dev.shape[1])
                    tot_t = int(item["total_vis_tiles"])
                    vis_dirty: List[int] = item["vis_dirty"]
                    if vis_dirty:
                        if item["grid_changed"] and not item["defer_reanchor"]:
                            st.talker_vis_tile_embeds = []
                        flat_all = be.reshape(payload.patches_dev, (tot_t * p_per_win, cfg.patch_dim))
                        vit_pos_all = payload.vit_pos_ids.reshape(-1, 2)
                        item["h_vis_all"] = self.patch_embed(flat_all) + self._compute_vision_pos_embed(
                            be,
                            vit_pos_all,
                            int(item["llm_grid_h"]) * cfg.spatial_merge_size,
                            int(item["llm_grid_w"]) * cfg.spatial_merge_size,
                        )
                        item["cos_v"], item["sin_v"] = self._compute_vision_cos_sin(be, vit_pos_all)
                        if len(vis_dirty) == tot_t:
                            item["dirty_patch_rows_dev"] = None
                        else:
                            offs = np.arange(p_per_win, dtype=np.int32)[None, :]
                            d_np = (
                                np.asarray(vis_dirty, dtype=np.int32)[:, None] * p_per_win + offs
                            ).reshape(-1)
                            item["dirty_patch_rows_dev"] = be.int32_tensor(d_np)
                    else:
                        item["h_vis_all"], item["dirty_patch_rows_dev"] = None, None
                        item["cos_v"], item["sin_v"] = None, None
                    item["h_vis"] = None
                    item["deepstack"] = [None] * len(cfg.deepstack_visual_indexes)

                    hdr_dirty: List[int] = item.get("hdr_dirty", [])
                    if hdr_dirty:
                        hdr_len = int(item["hdr_len"])
                        full_hdr = self.embed_tokens(
                            be.int32_tensor(payload.header_token_ids.reshape(1, hdr_len))
                        )
                        if self.talker_text_proj is not None:
                            u_off = find_user_role_offset(
                                payload.header_token_ids,
                                cfg.im_start_token_id,
                                cfg.user_token_id,
                                turn_open_prefixes=getattr(cfg, "turn_open_prefixes", None),
                            )
                            st.header_user_offset = u_off
                            st.talker_user_hdr_embeds = self.talker_text_proj(full_hdr[0, u_off:, :])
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
                h_vis_all = item["h_vis_all"]
                vis_dirty = item["vis_dirty"]
                dirty_rows_dev = item["dirty_patch_rows_dev"]

                if vis_hi > vis_lo and h_vis_all is not None and vis_dirty:
                    slice_ds_slots = [
                        (l_idx, self._deepstack_index_to_slot[l_idx])
                        for l_idx in range(vis_lo, vis_hi)
                        if l_idx in self._deepstack_index_to_slot
                    ]

                    def _build_vit_slice():
                        def _vit_fn(h_in, cv, sv):
                            cur_v = h_in
                            taps: List[Any] = []
                            for l_i in range(vis_lo, vis_hi):
                                cur_v = self.vision_blocks[l_i](cur_v, cv, sv)
                                if l_i in self._deepstack_index_to_slot:
                                    taps.append(cur_v)
                            return (cur_v, *taps) if taps else cur_v

                        return _vit_fn, ()

                    vit_out = ctx.run_compiled_stage(
                        f"qwen3_vit_slice_{vis_lo}_{vis_hi}",
                        _build_vit_slice,
                        h_vis_all,
                        item["cos_v"],
                        item["sin_v"],
                    )
                    if slice_ds_slots:
                        h_vis_all = vit_out[0]
                        for tap_i, (_, ds_slot) in enumerate(slice_ds_slots):
                            raw_tap = vit_out[1 + tap_i]
                            tap_h = (
                                raw_tap
                                if dirty_rows_dev is None
                                else be.embedding(raw_tap, dirty_rows_dev)
                            )
                            ds_2d = self.deepstack_mergers[ds_slot](tap_h)
                            item["deepstack"][ds_slot] = be.reshape(
                                ds_2d, (1, int(ds_2d.shape[0]), cfg.hidden_size)
                            )
                    else:
                        h_vis_all = vit_out
                    item["h_vis_all"] = h_vis_all

                if run_merger and h_vis_all is not None and vis_dirty:
                    dirty_h = (
                        h_vis_all
                        if dirty_rows_dev is None
                        else be.embedding(h_vis_all, dirty_rows_dev)
                    )
                    merged_2d = self.merger(dirty_h)
                    item["h_vis"] = be.reshape(
                        merged_2d, (1, int(merged_2d.shape[0]), cfg.hidden_size)
                    )
                    item["h_vis_all"] = None

                    prev_vis = (
                        st.latest_vis
                        if (
                            st.latest_vis is not None
                            and (st.latest_vis.llm_grid_h, st.latest_vis.llm_grid_w)
                            == (int(item["llm_grid_h"]), int(item["llm_grid_w"]))
                        )
                        else None
                    )
                    tot_t = int(item["total_vis_tiles"])
                    item["full_h_vis"] = merge_tile_blocks(
                        be,
                        prev_vis.h_vis if prev_vis is not None else None,
                        item["h_vis"],
                        vis_dirty,
                        tot_t,
                        cfg.page_size,
                    )
                    item["full_deepstack"] = [
                        merge_tile_blocks(
                            be,
                            prev_vis.deepstack[si] if prev_vis is not None else None,
                            item["deepstack"][si],
                            vis_dirty,
                            tot_t,
                            cfg.page_size,
                        )
                        for si in range(len(cfg.deepstack_visual_indexes))
                    ]

                finish_vision_slice_item(
                    ctx,
                    self.thinker_kv,
                    self.thinker_blocks,
                    st,
                    item,
                    thk_lo,
                    thk_hi,
                    page_size=cfg.page_size,
                    on_layer_vis_tap=self._make_talker_vis_tap(st),
                    vis_tap_layer_idx=(cfg.talker_accept_layer - 1) if cfg.enable_talker else None,
                )

            return carry

        return _slice_fn

    def _on_turn0_header_embedded(
        self, st: _Qwen3SessionState, hdr_ids: np.ndarray, full_hdr_emb: Any
    ) -> None:
        if self.talker_text_proj is not None:
            u_off = find_user_role_offset(
                hdr_ids,
                self.cfg.im_start_token_id,
                self.cfg.user_token_id,
                turn_open_prefixes=getattr(self.cfg, "turn_open_prefixes", None),
            )
            st.header_user_offset = u_off
            st.talker_user_hdr_embeds = self.talker_text_proj(full_hdr_emb[0, u_off:, :])

    def _run_mixed_segments(
        self,
        ctx: StageExecutionContext,
        b_idx: int,
        segments: Sequence[MixedCanvasSegment],
        emit_next_token: bool,
    ) -> Optional[Any]:
        if not segments:
            return None
        be = ctx.backend
        cfg = self.cfg
        sid = int(ctx.session_ids[b_idx])
        step_id = int(ctx.step_ids[b_idx])
        st = self.get_session_state(sid)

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

        num_ds = len(cfg.deepstack_visual_indexes)
        layer_res: List[Optional[Any]] = [None] * num_ds
        off = 0
        for s in segments:
            seg_len = int(s.x.shape[1])
            if s.deepstack and seg_len > 0:
                r_pad = L_total - (off + seg_len)
                for di in range(min(num_ds, len(s.deepstack))):
                    ds_f = s.deepstack[di]
                    if ds_f is not None:
                        layer_res[di] = (
                            ds_f if (off == 0 and r_pad == 0) else be.pad_axis1(ds_f, off, r_pad)
                        )
            off += seg_len

        accept_idx = cfg.talker_accept_layer - 1
        h_out, h_tap = ctx.run_compiled_paged_pass(
            "qwen3_thinker_mixed",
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
            layer_residuals=layer_res,
            tap_layer_idx=accept_idx if cfg.enable_talker else None,
        )

        if cfg.enable_talker and h_tap is not None:
            vis_tap = self._make_talker_vis_tap(st)
            off = 0
            for s in segments:
                seg_len = int(s.x.shape[1])
                if s.vis_dirty and vis_tap is not None and seg_len > 0:
                    vis_tap(
                        accept_idx,
                        h_tap[0, off : off + seg_len, :],
                        list(s.vis_dirty),
                        s.total_vis_tiles,
                    )
                if (
                    s.tok_ids is not None
                    and self.talker_text_proj is not None
                    and self.talker_hidden_proj is not None
                    and seg_len > 0
                ):
                    u_flags = self._classify_user_tokens(
                        s.tok_ids, default_in_user=s.default_in_user
                    )
                    mm_arr = (
                        s.mm_mask_np
                        if s.mm_mask_np is not None
                        else np.zeros((seg_len,), dtype=bool)
                    )
                    u_mask = np.asarray(u_flags, dtype=bool) | mm_arr
                    u_idx = np.flatnonzero(u_mask).astype(np.int32)
                    if u_idx.size > 0:
                        u_dev = be.int32_tensor(u_idx)
                        txt_p = self.talker_text_proj(be.embedding(s.x[0], u_dev))
                        if bool(np.any(mm_arr[u_idx])):
                            mm_p = self.talker_hidden_proj(
                                be.embedding(h_tap[0, off : off + seg_len, :], u_dev)
                            )
                            m_col = be.to_device(mm_arr[u_idx].astype(np.float32)[:, None], "bf16")
                            chunk_tk = mm_p * m_col + txt_p * (1.0 - m_col)
                        else:
                            chunk_tk = txt_p
                        st.talker_turn_user_chunks.append((step_id, chunk_tk))
                if s.marks_vis_anchor:
                    if st.talker_turn_pre_vis_embed is None and st.talker_turn_user_chunks:
                        st.talker_vis_insert_idx = len(st.talker_turn_user_chunks)
                off += seg_len

        if not emit_next_token:
            return None

        logits = be.reshape(
            self.lm_head(self.norm(h_out[:, L_total - 1 : L_total, :])), (1, cfg.vocab_size)
        )
        next_tok_dev = ctx.engine.sample_prefill_logits(logits, sid, step_id)
        ctx.emit(self.out_text, b_idx, next_tok_dev, num_tokens=1, duration_ms=40.0)
        if (
            cfg.enable_talker
            and self.talker_trigger is not None
            and self.out_speech is not None
            and ctx.is_output_enabled(self.out_speech, b_idx)
        ):
            self._route_token_to_talker(ctx, b_idx, st, step_id, be.scalar_i32(next_tok_dev))
        return next_tok_dev

    def _reset_talker_turn_for_new_prompt(
        self,
        st: _Qwen3SessionState,
        ctx: Optional[StageExecutionContext] = None,
        sid: Optional[int] = None,
        turn_step: int = 0,
    ) -> None:
        if ctx is not None and sid is not None and self.talker_kv is not None:
            ctx.engine.kv_arenas[self.talker_kv.arena_idx].reset_causal_tail(int(sid))
        st.talker_pos_cursor = 0
        st.talker_pos_by_step.clear()
        st.turn_vis_anchored = False
        st.talker_turn_pre_vis_embed = None
        st.talker_vis_insert_idx = None
        st.talker_turn_user_chunks.clear()
        st.talker_spec_backup.clear()
        st.in_think_tag = False
        st.in_tool_call_tag = False
        st.talker_prefilled = False
        st.talker_init_step = 0
        st.talker_init_hidden = None
        st.talker_init_c0 = None
        st.talker_past_hidden = None
        st.talker_last_c0 = None
        st.talker_spoken_embeds.clear()
        st.talker_gen_step = 0
        st.talker_turn_step = int(turn_step)
        st.pending_talker_turn_reset = False
        st.talker_text_finished = False
        st.talker_eos_reached = False
        st.rvq_codes_history.clear()
        st.decoded_code_cursor = 0

    def on_generation_limit_reached(self, session_id: int, engine: Any) -> None:
        st = self._sess_state.get(session_id)
        if (
            st is not None
            and self.cfg.enable_talker
            and self.talker_trigger is not None
            and self.out_speech is not None
            and engine.is_output_enabled(session_id, self.out_speech)
            and st.talker_spoken_embeds
            and not st.talker_text_finished
        ):
            st.talker_text_finished = True
            if not st.talker_eos_reached:
                engine.push_internal(
                    session_id,
                    self.talker_trigger,
                    engine.backend.int32_tensor([1]),
                    causal_step=int(st.talker_spoken_embeds[-1][0]),
                )

    def _route_token_to_talker(
        self,
        ctx: StageExecutionContext,
        b_idx: int,
        st: _Qwen3SessionState,
        step_id: int,
        tok_id: int,
    ) -> None:
        cfg = self.cfg
        if (
            self.talker_text_proj is None
            or self.talker_trigger is None
            or self.out_speech is None
            or not ctx.is_output_enabled(self.out_speech, b_idx)
        ):
            return
        if step_id not in st.talker_spec_backup:
            st.talker_spec_backup[step_id] = (
                st.in_think_tag,
                st.in_tool_call_tag,
                st.talker_text_finished,
            )

        if tok_id == cfg.im_end_token_id:
            st.talker_text_finished = True
            if st.talker_spoken_embeds and not st.talker_eos_reached:
                ctx.emit(self.talker_trigger, b_idx, ctx.backend.int32_tensor([1]), num_tokens=1, duration_ms=20.0)
            return
        if tok_id == cfg.think_bos_id:
            st.in_think_tag = True
            return
        if tok_id == cfg.think_eos_id:
            st.in_think_tag = False
            return
        if tok_id == cfg.tool_call_bos_id:
            st.in_tool_call_tag = True
            if st.talker_spoken_embeds and not st.talker_text_finished:
                st.talker_text_finished = True
                ctx.emit(self.talker_trigger, b_idx, ctx.backend.int32_tensor([1]), num_tokens=1, duration_ms=20.0)
            return
        if tok_id == cfg.tool_call_eos_id:
            st.in_tool_call_tag = False
            return
        if st.in_think_tag or st.in_tool_call_tag or st.talker_text_finished:
            return

        sp_emb = self.talker_text_proj(self.embed_tokens(ctx.backend.int32_tensor([[tok_id]])))
        st.talker_spoken_embeds.append((step_id, sp_emb))
        ctx.emit(self.talker_trigger, b_idx, ctx.backend.int32_tensor([1]), num_tokens=1, duration_ms=20.0)

    def _classify_user_tokens(
        self, tok_ids: np.ndarray, *, default_in_user: bool = False
    ) -> List[bool]:
        cfg = self.cfg
        prefixes = getattr(cfg, "turn_open_prefixes", None)
        in_user = default_in_user
        flags: List[bool] = []
        n = int(tok_ids.size)
        for i in range(n):
            if int(tok_ids[i]) == cfg.im_start_token_id and i + 1 < n:
                if prefixes:
                    in_user = any(
                        i + len(p) <= n and all(int(tok_ids[i + k]) == p[k] for k in range(len(p)))
                        for p in prefixes
                    )
                else:
                    in_user = int(tok_ids[i + 1]) == cfg.user_token_id
            flags.append(in_user)
        return flags

    def _run_audio_stage(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        for b_idx, payload, _ in ctx.stream_inputs(self.in_audio):
            assert isinstance(payload, AudioChunkPacket)
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            st = self.get_session_state(sid)

            if payload.prefix_token_ids.size > 0 or st.pending_talker_turn_reset:
                st.snapshot_canvas(step_id, extra=self._talker_extra_undo(st))
                self._reset_talker_turn_for_new_prompt(st, ctx=ctx, sid=sid, turn_step=step_id)
            elif payload.trigger_decode and not st.talker_prefilled:
                st.talker_eos_reached = False

            def _on_pre(x_pre: Any, _st: _Qwen3SessionState = st) -> None:
                if self.talker_text_proj is not None:
                    _st.talker_turn_pre_vis_embed = self.talker_text_proj(x_pre[0])

            def _clear_tk(_st: _Qwen3SessionState = st) -> None:
                _st.talker_vis_tile_embeds = []

            prefill_audio_turn_with_canvas(
                ctx,
                self.thinker_kv,
                self.embed_tokens,
                self.audio_tower,
                b_idx,
                payload,
                st,
                self.cfg,
                run_segments_fn=lambda bi, segs, em: self._run_mixed_segments(ctx, bi, segs, em),
                extra_undo_fn=lambda _st=st: self._talker_extra_undo(_st),
                on_header_embedded=lambda h_ids, h_emb, _st=st: self._on_turn0_header_embedded(
                    _st, h_ids, h_emb
                ),
                on_pre_vis_embed=_on_pre,
                on_grid_changed=_clear_tk,
            )
        return None

    def _run_thinker_decode(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.in_text)
        if not inputs:
            return None

        # Universal compiled single-token decode path (works across multi-session, active speech, and live video)
        if all(
            int(tok_t.shape[0]) == 1
            and not self.get_session_state(int(ctx.session_ids[b_idx])).pending_talker_turn_reset
            for b_idx, tok_t, _ in inputs
        ):
            B_bkt = ctx.batch_bucket
            valid_lens = [0] * ctx.real_batch_size
            by_b: Dict[int, Any] = {}
            for b_idx, tok_t, _ in inputs:
                valid_lens[b_idx] = 1
                by_b[b_idx] = tok_t

            if B_bkt == 1 and 0 in by_b:
                tok_batch = be.reshape(by_b[0], (1, 1))
            else:
                z_tok = be.zeros((1,), dtype="int32")
                rows = [be.reshape(by_b[b], (1,)) if b in by_b else z_tok for b in range(B_bkt)]
                tok_batch = be.reshape(be.concat(rows, axis=0), (B_bkt, 1))

            slot = ctx.acquire_causal_metadata_slot(self.thinker_kv, 1, valid_lens)
            slot.token_t_obs_ns_np.fill(0)
            slot.t_now_grid_np.fill(0)
            for b_idx in range(ctx.real_batch_size):
                if valid_lens[b_idx] <= 0:
                    continue
                sid = int(ctx.session_ids[b_idx])
                step_id = int(ctx.step_ids[b_idx])
                st = self.get_session_state(sid)
                t_ns = int(st.advance_pos(step_id, 1)[0]) * SEC_NS
                slot.token_t_obs_ns_np[b_idx] = t_ns
                slot.t_now_grid_np[b_idx, 0] = t_ns
            any_stoch, row_filters = ctx.engine.populate_batch_sampling(
                ctx.session_ids, ctx.step_ids, B_bkt, slot.rng_seeds_np, slot.rng_temps_np
            )

            ws_dev, t_obs_dev, pt_dev, seq_dev, qval_dev, t_now_dev, seeds, temps = (
                be.upload_causal_metadata(
                    slot, grid_time=True, include_rng=True, include_rng_temps=True
                )
            )
            engine = ctx.engine
            kv_pool_buf = engine.kv_buffers[self.thinker_kv.arena_idx]

            def _build_single_logits():
                def _logits_fn(toks_in, ws, tobs, pt, seql, qval, tnow):
                    B_c = int(toks_in.shape[0])
                    x_emb = self.embed_tokens(toks_in)
                    h_out = engine.run_causal_blocks_inline(
                        self.thinker_kv, self.thinker_blocks, x_emb, ws, tobs, pt, seql, qval, tnow
                    )
                    h_last = be.reshape(self.norm(h_out), (B_c, cfg.hidden_size))
                    return self.lm_head(h_last)

                return _logits_fn, [kv_pool_buf]

            next_tok_ids = engine.run_compiled_decode_with_sampling(
                ctx,
                f"qwen3_thinker_decode_b{B_bkt}_l1",
                any_stoch,
                row_filters,
                _build_single_logits,
                seeds,
                temps,
                tok_batch,
                ws_dev,
                t_obs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                t_now_dev,
            )
            any_speech = (
                cfg.enable_talker
                and self.talker_trigger is not None
                and self.out_speech is not None
                and any(ctx.is_output_enabled(self.out_speech, b_idx) for b_idx, _, _ in inputs)
            )
            tok_ids_np = [be.scalar_i32(next_tok_ids)] if (any_speech and B_bkt == 1) else (
                be.to_numpy_i32(next_tok_ids).reshape(-1) if any_speech else None
            )
            for b_idx, _, _ in inputs:
                tok_slice = next_tok_ids if B_bkt == 1 else next_tok_ids[b_idx : b_idx + 1]
                ctx.emit(self.out_text, b_idx, tok_slice, num_tokens=1, duration_ms=40.0)
                if (
                    tok_ids_np is not None
                    and self.out_speech is not None
                    and ctx.is_output_enabled(self.out_speech, b_idx)
                ):
                    sid = int(ctx.session_ids[b_idx])
                    step_id = int(ctx.step_ids[b_idx])
                    self._route_token_to_talker(
                        ctx, b_idx, self.get_session_state(sid), step_id, int(tok_ids_np[b_idx])
                    )
            return next_tok_ids

        last_out = None
        for b_idx, tok_t, _ in inputs:
            L_i = int(tok_t.shape[0])
            if L_i <= 0:
                continue
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            st = self.get_session_state(sid)
            tok_np = be.to_numpy_i32(tok_t).reshape(-1)
            is_audio_close = L_i > 1 and int(tok_np[0]) == cfg.audio_eos_token_id
            if (L_i > 1 and not is_audio_close) or st.pending_talker_turn_reset:
                st.snapshot_canvas(step_id, extra=self._talker_extra_undo(st))
                self._reset_talker_turn_for_new_prompt(st, ctx=ctx, sid=sid, turn_step=step_id)
            elif is_audio_close and not st.talker_prefilled:
                st.talker_eos_reached = False

            def _on_pre(x_pre: Any, _st: _Qwen3SessionState = st) -> None:
                if self.talker_text_proj is not None:
                    _st.talker_turn_pre_vis_embed = self.talker_text_proj(x_pre[0])

            def _clear_tk(_st: _Qwen3SessionState = st) -> None:
                _st.talker_vis_tile_embeds = []

            last_out = prefill_text_turn_with_canvas(
                ctx,
                self.thinker_kv,
                self.embed_tokens,
                b_idx,
                tok_t,
                tok_np,
                st,
                cfg,
                run_segments_fn=lambda bi, segs, em: self._run_mixed_segments(ctx, bi, segs, em),
                extra_undo_fn=lambda _st=st: self._talker_extra_undo(_st),
                on_header_embedded=lambda h_ids, h_emb, _st=st: self._on_turn0_header_embedded(
                    _st, h_ids, h_emb
                ),
                on_pre_vis_embed=_on_pre,
                on_grid_changed=_clear_tk,
            )
        return last_out

    def _run_talker_forward(
        self, ctx: StageExecutionContext, sid: int, step_id: int, x_in: Any
    ) -> Any:
        assert self.talker_kv is not None and self.talker_norm is not None
        be = ctx.backend
        st = self.get_session_state(sid)
        L = int(x_in.shape[1])

        p_vec = np.arange(st.talker_pos_cursor, st.talker_pos_cursor + L, dtype=np.int32)
        st.talker_pos_cursor += L
        st.talker_pos_by_step[step_id] = st.talker_pos_cursor

        if L == 1:
            t_ns_scalar = int(p_vec[0]) * SEC_NS
            slot = ctx.acquire_causal_metadata_slot(
                self.talker_kv,
                1,
                [1],
                session_ids=[sid],
                step_ids=[step_id],
                obs_timestamps=[t_ns_scalar],
                now_ns=t_ns_scalar,
                batch_bucket=1,
            )
            slot.t_now_grid_np[0, 0] = t_ns_scalar
            ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = be.upload_causal_metadata(
                slot, grid_time=True
            )
            engine = ctx.engine
            tk_pool = engine.kv_buffers[self.talker_kv.arena_idx]
            tk_kv, tk_norm = self.talker_kv, self.talker_norm

            def _build_tk_step():
                def _k(xin, ws, tobs, pt, seql, qval, tnow):
                    return tk_norm(
                        engine.run_causal_blocks_inline(
                            tk_kv, self.talker_blocks, xin, ws, tobs, pt, seql, qval, tnow
                        )
                    )

                return _k, [tk_pool]

            return ctx.run_compiled_stage(
                "qwen3_talker_decode_b1_l1",
                _build_tk_step,
                x_in,
                ws_dev,
                tobs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                tnow_dev,
            )

        t_ns = p_vec.astype(np.int64) * SEC_NS
        ws_tk = np.asarray(
            ctx.engine.kv_arenas[self.talker_kv.arena_idx].allocate_causal_slots(sid, step_id, L),
            dtype=np.int32,
        )
        ctx.engine.ensure_kv_arena_capacity(self.talker_kv.arena_idx)
        h_out, _ = ctx.run_compiled_paged_pass(
            "qwen3_talker_prefill",
            self.talker_kv,
            self.talker_blocks,
            x_in,
            session_id=sid,
            step_id=step_id,
            write_slots_1d=ws_tk,
            token_t_obs_ns_1d=t_ns,
            causal_tail=True,
        )
        return self.talker_norm(h_out[:, L - 1 : L, :])

    def _sample_talker_c0(self, be: BackendDevice, h_last: Any, step_id: int) -> int:
        assert self.talker_codec_head is not None
        logits = (
            be.reshape(self.talker_codec_head(h_last), (1, self.cfg.talker_vocab_size))
            + self._talker_suppress_bias_dev
        )
        c0_dev = be.device_gumbel_sample(
            logits, be.int64_tensor([7777 + step_id]), temperature=0.7, step_salt=step_id
        )
        return be.scalar_i32(c0_dev)

    def _run_talker_stage(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        if (
            not self.cfg.enable_talker
            or self.talker_text_proj is None
            or self.talker_codec_embed is None
            or self.code_predictor is None
            or self.code2wav is None
            or self.out_speech is None
            or self.talker_trigger is None
        ):
            return None

        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.talker_trigger)
        if not inputs:
            return None

        b_idx = inputs[0][0]
        sid = int(ctx.session_ids[b_idx])
        step_id = int(ctx.step_ids[b_idx])
        st = self.get_session_state(sid)

        if (
            not ctx.is_output_enabled(self.out_speech, b_idx)
            or st.talker_eos_reached
            or (0 < step_id < st.talker_turn_step)
            or not st.talker_spoken_embeds
        ):
            return None

        tts_special = self.talker_text_proj(
            self.embed_tokens(
                be.int32_tensor([[cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id]])
            )
        )
        tts_bos_emb, tts_eos_emb, tts_pad_emb = (
            tts_special[:, 0:1, :],
            tts_special[:, 1:2, :],
            tts_special[:, 2:3, :],
        )

        if not st.talker_prefilled:
            prefill_parts: List[Any] = []
            vis_part: Optional[Any] = None
            if st.talker_pos_cursor == 0 and st.turn_vis_anchored and st.talker_vis_tile_embeds:
                vis_cat = be.concat(st.talker_vis_tile_embeds, axis=0)
                vis_part = be.reshape(vis_cat, (1, int(vis_cat.shape[0]), cfg.talker_hidden_size))
            if st.talker_pos_cursor == 0 and st.turn_vis_anchored and st.talker_vis_insert_idx is None:
                pre_v_emb = (
                    st.talker_turn_pre_vis_embed
                    if st.talker_turn_pre_vis_embed is not None
                    else st.talker_user_hdr_embeds
                )
                if pre_v_emb is not None:
                    prefill_parts.append(
                        be.reshape(pre_v_emb, (1, int(pre_v_emb.shape[0]), cfg.talker_hidden_size))
                    )
                if vis_part is not None:
                    prefill_parts.append(vis_part)
            ins_idx = (
                min(st.talker_vis_insert_idx, len(st.talker_turn_user_chunks))
                if (st.talker_pos_cursor == 0 and st.turn_vis_anchored and st.talker_vis_insert_idx is not None)
                else -1
            )
            for c_i, (_s, u_chunk) in enumerate(st.talker_turn_user_chunks):
                if c_i == ins_idx and vis_part is not None:
                    prefill_parts.append(vis_part)
                prefill_parts.append(
                    be.reshape(u_chunk, (1, int(u_chunk.shape[0]), cfg.talker_hidden_size))
                )
            if ins_idx == len(st.talker_turn_user_chunks) and vis_part is not None:
                prefill_parts.append(vis_part)

            asst_hdr_ids = list(
                getattr(
                    cfg,
                    "assistant_header_token_ids",
                    (
                        cfg.im_start_token_id,
                        cfg.assistant_token_id,
                        int(getattr(cfg, "newline_token_id", 198)),
                    ),
                )
            )
            asst_hdr = self.talker_text_proj(
                self.embed_tokens(be.int32_tensor([asst_hdr_ids]))
            )
            first_spoken_step = int(st.talker_spoken_embeds[0][0])
            first_spoken = st.talker_spoken_embeds[0][1]
            asst_text = be.concat(
                [asst_hdr, tts_pad_emb, tts_pad_emb, tts_pad_emb, tts_pad_emb, tts_bos_emb, first_spoken],
                axis=1,
            )
            codec_sp = self.talker_codec_embed(
                be.int32_tensor(
                    [
                        [
                            cfg.codec_nothink_id,
                            cfg.codec_think_bos_id,
                            cfg.codec_think_eos_id,
                            cfg.default_speaker_id,
                            cfg.codec_pad_id,
                            cfg.codec_bos_id,
                        ]
                    ]
                )
            )
            asst_codec = be.concat(
                [
                    be.zeros((1, len(asst_hdr_ids), cfg.talker_hidden_size), dtype="bf16"),
                    codec_sp,
                ],
                axis=1,
            )
            prefill_parts.append(asst_text + asst_codec)
            x_prefill = (
                be.concat(prefill_parts, axis=1) if len(prefill_parts) > 1 else prefill_parts[0]
            )
            h_last = self._run_talker_forward(ctx, sid, first_spoken_step, x_prefill)
            c0 = self._sample_talker_c0(be, h_last, st.talker_pos_cursor)
            st.talker_prefilled = True
            st.talker_init_step = first_spoken_step
            st.talker_init_hidden = h_last
            st.talker_init_c0 = c0
            st.talker_past_hidden = h_last
            st.talker_last_c0 = c0
            st.talker_gen_step = 0
            if c0 == cfg.codec_eos_token_id:
                st.talker_eos_reached = True

        max_steps_this_slice = 4
        steps_ran = 0
        max_total_codes = 512

        while steps_ran < max_steps_this_slice and not st.talker_eos_reached:
            num_trailing_ready = len(st.talker_spoken_embeds) - 1
            if not st.talker_text_finished and st.talker_gen_step >= num_trailing_ready:
                break

            assert st.talker_past_hidden is not None and st.talker_last_c0 is not None
            g_cur = st.talker_gen_step
            code_step = int(st.talker_spoken_embeds[min(g_cur, num_trailing_ready)][0])
            fwd_step = int(st.talker_spoken_embeds[min(1 + g_cur, num_trailing_ready)][0])
            c0 = int(st.talker_last_c0)
            c0_emb = self.talker_codec_embed(be.int32_tensor([[c0]]))
            cp_mod = self.code_predictor

            def _build_cp():
                def _cp_k(past_h, c0_e):
                    return cp_mod.predict_residual_codes(past_h, c0_e)

                return _cp_k, []

            res_vec_dev, summed_codec = ctx.run_compiled_stage(
                "qwen3_code_predictor_15", _build_cp, st.talker_past_hidden, c0_emb
            )
            res_np = np.empty((cfg.talker_num_code_groups,), dtype=np.int32)
            res_np[0] = c0
            res_np[1:] = be.to_numpy_i32(res_vec_dev).reshape(-1)

            if g_cur < num_trailing_ready:
                trail_emb = st.talker_spoken_embeds[1 + g_cur][1]
            elif g_cur == num_trailing_ready:
                trail_emb = tts_eos_emb
            else:
                trail_emb = tts_pad_emb

            next_in = summed_codec + trail_emb
            st.talker_gen_step += 1
            steps_ran += 1

            if len(st.rvq_codes_history) + 1 >= max_total_codes:
                st.rvq_codes_history.append((code_step, res_np, code_step, None, cfg.codec_eos_token_id))
                st.talker_eos_reached = True
                break

            h_last = self._run_talker_forward(ctx, sid, fwd_step, next_in)
            next_c0 = self._sample_talker_c0(be, h_last, st.talker_pos_cursor)
            st.rvq_codes_history.append((code_step, res_np, fwd_step, h_last, next_c0))
            st.talker_past_hidden = h_last
            st.talker_last_c0 = next_c0
            if next_c0 == cfg.codec_eos_token_id:
                st.talker_eos_reached = True
                break

        total_codes = len(st.rvq_codes_history)
        avail = total_codes - st.decoded_code_cursor
        chunk_codes, left_ctx = 4, 25

        if (not st.talker_eos_reached and avail >= chunk_codes + 1) or (
            st.talker_eos_reached and avail > 0
        ):
            start_cur = st.decoded_code_cursor
            emit_n = avail if st.talker_eos_reached else (avail - 1)
            ctx_start = max(0, start_cur - left_ctx)
            ctx_len = start_cur - ctx_start
            decode_end = total_codes if st.talker_eos_reached else (start_cur + emit_n + 1)
            win_codes = np.stack(
                [st.rvq_codes_history[i][1] for i in range(ctx_start, decode_end)], axis=0
            )
            wav_full = self.code2wav.decode_window(win_codes)
            up = cfg.total_audio_upsample
            s_lo = ctx_len * up
            pcm_chunk = wav_full[s_lo:] if st.talker_eos_reached else wav_full[s_lo : (ctx_len + emit_n) * up]
            st.decoded_code_cursor += emit_n
            n_samp = int(pcm_chunk.shape[0])
            if n_samp > 0:
                ctx.emit(
                    self.out_speech,
                    b_idx,
                    pcm_chunk,
                    num_tokens=emit_n,
                    duration_ms=float(n_samp) / 24.0,
                    min_causal_step=int(st.rvq_codes_history[start_cur][0]),
                    max_causal_step=int(st.rvq_codes_history[start_cur + emit_n - 1][0]),
                )

        if st.talker_text_finished and not st.talker_eos_reached:
            last_sp_step = int(st.talker_spoken_embeds[-1][0])
            ctx.emit(
                self.talker_trigger,
                b_idx,
                be.int32_tensor([1]),
                num_tokens=1,
                duration_ms=20.0,
                min_causal_step=last_sp_step,
                max_causal_step=last_sp_step,
            )
        return None
