"""Qwen3-Omni Talker, 15-Group CodePredictor & Causal Code2Wav Speech Synthesis Layers."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable, Dict, List, Optional, Tuple
import numpy as np

from ..backends.base import BackendDevice
from ..nn.layers import (
    Conv1d,
    ConvTranspose1d,
    Embedding,
    Layer,
    LayerNorm,
    Linear,
    RMSNorm,
    SwiGLUFFN,
    _raw_or_f32,
)


class Qwen3ResizeMLP(Layer):
    def __init__(self, in_dim: int, mid_dim: int, out_dim: int) -> None:
        super().__init__()
        self.fc1 = Linear(in_dim, mid_dim, bias=True, quant_tier="bf16")
        self.fc2 = Linear(mid_dim, out_dim, bias=True, quant_tier="bf16")

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self.fc2(self._backend.silu(self.fc1(x)))


class Qwen3CodePredictorLayer(Layer):
    def __init__(
        self,
        dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_dim: int,
        rms_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.scale = float(head_dim) ** -0.5

        self.attn_norm = RMSNorm(dim, eps=rms_eps)
        self.q_proj = Linear(dim, num_q_heads * head_dim, bias=False, quant_tier="bf16")
        self.k_proj = Linear(dim, num_kv_heads * head_dim, bias=False, quant_tier="bf16")
        self.v_proj = Linear(dim, num_kv_heads * head_dim, bias=False, quant_tier="bf16")
        self.q_norm = RMSNorm(head_dim, eps=rms_eps)
        self.k_norm = RMSNorm(head_dim, eps=rms_eps)
        self.o_proj = Linear(num_q_heads * head_dim, dim, bias=False, quant_tier="bf16")
        self.ffn_norm = RMSNorm(dim, eps=rms_eps)
        self.ffn = SwiGLUFFN(dim, ffn_dim, bias=False, quant_tier="bf16")

    def step(
        self,
        x: Any,
        cos_cur: Any,
        sin_cur: Any,
        kv_cache: Optional[Tuple[Any, Any]],
        causal_mask: Optional[Any],
    ) -> Tuple[Any, Tuple[Any, Any]]:
        assert self._backend is not None
        be = self._backend
        L = int(x.shape[1])
        h = self.attn_norm(x)
        q = be.apply_rotary_half_split(
            self.q_norm(be.reshape(self.q_proj(h), (L, self.num_q_heads, self.head_dim))),
            cos_cur,
            sin_cur,
        )
        k = be.apply_rotary_half_split(
            self.k_norm(be.reshape(self.k_proj(h), (L, self.num_kv_heads, self.head_dim))),
            cos_cur,
            sin_cur,
        )
        v = be.reshape(self.v_proj(h), (L, self.num_kv_heads, self.head_dim))

        k_all = k if kv_cache is None else be.concat([kv_cache[0], k], axis=0)
        v_all = v if kv_cache is None else be.concat([kv_cache[1], v], axis=0)
        tot_k = int(k_all.shape[0])
        qt = be.transpose(be.reshape(q, (1, L, self.num_q_heads, self.head_dim)), (0, 2, 1, 3))
        kt = be.transpose(be.reshape(k_all, (1, tot_k, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        vt = be.transpose(be.reshape(v_all, (1, tot_k, self.num_kv_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(qt, kt, vt, scale=self.scale, mask=causal_mask)
        x = x + self.o_proj(
            be.reshape(be.transpose(attn, (0, 2, 1, 3)), (1, L, self.num_q_heads * self.head_dim))
        )
        return x + self.ffn(self.ffn_norm(x)), (k_all, v_all)


class Qwen3CodePredictor(Layer):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        n_res = cfg.talker_num_code_groups - 1
        self.codec_embeddings = [
            Embedding(cfg.cp_vocab_size, cfg.cp_hidden_size) for _ in range(n_res)
        ]
        self.layers = [
            Qwen3CodePredictorLayer(
                cfg.cp_hidden_size,
                cfg.cp_q_heads,
                cfg.cp_kv_heads,
                cfg.cp_head_dim,
                cfg.cp_intermediate_size,
                rms_eps=cfg.rms_norm_eps,
            )
            for _ in range(cfg.cp_layers)
        ]
        self.norm = RMSNorm(cfg.cp_hidden_size, eps=cfg.rms_norm_eps)
        self.lm_heads = [
            Linear(cfg.cp_hidden_size, cfg.cp_vocab_size, bias=False, quant_tier="bf16")
            for _ in range(n_res)
        ]
        self._cos_16: Any = None
        self._sin_16: Any = None
        self._mask_2: Any = None
        self._zero_seed: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, weights, prefix, rng)
        half = self.cfg.cp_head_dim // 2
        inv = self.cfg.cp_rope_theta ** (-np.arange(0, half, dtype=np.float32) / float(half))
        pos = np.arange(self.cfg.talker_num_code_groups + 2, dtype=np.float32)[:, None] * inv[None, :]
        ang = np.concatenate([pos, pos], axis=-1)[:, None, :]
        self._cos_16 = backend.to_device(np.cos(ang), "fp32")
        self._sin_16 = backend.to_device(np.sin(ang), "fp32")
        self._mask_2 = backend.to_device(
            np.array([[[[0.0, -1e9], [0.0, 0.0]]]], dtype=np.float32), "bf16"
        )
        self._zero_seed = backend.zeros((1,), dtype="int64")

    def predict_residual_codes(self, past_talker_hidden: Any, c0_embed: Any) -> Tuple[Any, Any]:
        assert self._backend is not None
        be = self._backend
        n_res = self.cfg.talker_num_code_groups - 1
        x = be.concat([past_talker_hidden, c0_embed], axis=1)
        kv_caches: List[Optional[Tuple[Any, Any]]] = [None] * len(self.layers)
        for i, layer in enumerate(self.layers):
            x, kv_caches[i] = layer.step(x, self._cos_16[0:2], self._sin_16[0:2], None, self._mask_2)

        h_last = self.norm(x[:, 1:2, :])
        res_ids: List[Any] = []
        summed = c0_embed
        for step_idx in range(n_res):
            logits = be.reshape(self.lm_heads[step_idx](h_last), (1, self.cfg.cp_vocab_size))
            cid = be.device_gumbel_sample(logits, self._zero_seed, temperature=0.0)
            res_ids.append(cid)
            emb = be.reshape(self.codec_embeddings[step_idx](cid), (1, 1, self.cfg.cp_hidden_size))
            summed = summed + emb
            if step_idx + 1 < n_res:
                pos_i = 2 + step_idx
                cur = emb
                for i, layer in enumerate(self.layers):
                    cur, kv_caches[i] = layer.step(
                        cur,
                        self._cos_16[pos_i : pos_i + 1],
                        self._sin_16[pos_i : pos_i + 1],
                        kv_caches[i],
                        None,
                    )
                h_last = self.norm(cur)
        return be.concat(res_ids, axis=0), summed


class Qwen3SnakeBeta(Layer):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.channels = channels
        self.alpha_exp: Any = None
        self.inv_beta: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, rng)
        if weights is not None:
            a_np = weights[f"{prefix}.alpha"].astype(np.float32)
            b_np = weights[f"{prefix}.beta"].astype(np.float32)
        else:
            a_np = np.zeros((self.channels,), dtype=np.float32)
            b_np = np.zeros((self.channels,), dtype=np.float32)
        self.alpha_exp = backend.to_device(np.exp(a_np).reshape(1, 1, self.channels), "bf16")
        self.inv_beta = backend.to_device(
            (1.0 / (np.exp(b_np) + 1e-9)).reshape(1, 1, self.channels), "bf16"
        )

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        s = self._backend.sin(x * self.alpha_exp)
        return x + self.inv_beta * (s * s)


class Qwen3CausalConvNet(Layer):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        dilation: int = 1,
        stride: int = 1,
        groups: int = 1,
    ) -> None:
        super().__init__()
        self.stride = stride
        self.eff_kernel = (kernel_size - 1) * dilation + 1
        self.left_pad = self.eff_kernel - stride
        self.conv = Conv1d(
            in_channels,
            out_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=0,
            dilation=dilation,
            groups=groups,
            bias=True,
        )

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        L = int(x.shape[1])
        rem = (L - self.eff_kernel + self.left_pad) % self.stride
        extra = (self.stride - rem) % self.stride
        return self.conv(self._backend.pad_axis1(x, self.left_pad, extra))


class Qwen3CausalTransConvNet(Layer):
    def __init__(self, in_channels: int, out_channels: int, kernel_size: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = ConvTranspose1d(
            in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=0, bias=True
        )
        self.crop = kernel_size - stride

    def __call__(self, x: Any) -> Any:
        y = self.conv(x)
        return y if self.crop == 0 else y[:, self.crop : int(y.shape[1]) - self.crop, :]


class Qwen3ConvNeXtBlock(Layer):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = dim
        self.dwconv = Qwen3CausalConvNet(dim, dim, kernel_size=7, groups=dim)
        self.norm = LayerNorm(dim, eps=1e-6, bias=True)
        self.pwconv1 = Linear(dim, 4 * dim, bias=True, quant_tier="bf16")
        self.pwconv2 = Linear(4 * dim, dim, bias=True, quant_tier="bf16")
        self.gamma: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, rng)
        g_np = (
            _raw_or_f32(weights, f"{prefix}.gamma")
            if weights is not None
            else np.full((self.dim,), 1e-6, dtype=np.float32)
        )
        self.gamma = backend.reshape(backend.to_device(g_np, "bf16"), (1, 1, self.dim))

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        h = self.pwconv2(self._backend.gelu(self.pwconv1(self.norm(self.dwconv(x)))))
        return x + self.gamma * h


class Qwen3Code2WavPreLayer(Layer):
    def __init__(self, dim: int, num_heads: int, ffn_dim: int, rms_eps: float = 1e-5) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.attn_norm = RMSNorm(dim, eps=rms_eps)
        self.q_proj = Linear(dim, dim, bias=False, quant_tier="bf16")
        self.k_proj = Linear(dim, dim, bias=False, quant_tier="bf16")
        self.v_proj = Linear(dim, dim, bias=False, quant_tier="bf16")
        self.o_proj = Linear(dim, dim, bias=False, quant_tier="bf16")
        self.ffn_norm = RMSNorm(dim, eps=rms_eps)
        self.ffn = SwiGLUFFN(dim, ffn_dim, bias=False, quant_tier="bf16")
        self.attn_scale: Any = None
        self.mlp_scale: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, rng)
        as_np = (
            _raw_or_f32(weights, f"{prefix}.attn_scale")
            if weights is not None
            else np.full((self.dim,), 0.01, dtype=np.float32)
        )
        ms_np = (
            _raw_or_f32(weights, f"{prefix}.mlp_scale")
            if weights is not None
            else np.full((self.dim,), 0.01, dtype=np.float32)
        )
        self.attn_scale = backend.reshape(backend.to_device(as_np, "bf16"), (1, 1, self.dim))
        self.mlp_scale = backend.reshape(backend.to_device(ms_np, "bf16"), (1, 1, self.dim))

    def __call__(self, x: Any, cos_t: Any, sin_t: Any, mask: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        L = int(x.shape[1])
        h = self.attn_norm(x)
        q = be.apply_rotary_half_split(
            be.reshape(self.q_proj(h), (L, self.num_heads, self.head_dim)), cos_t, sin_t
        )
        k = be.apply_rotary_half_split(
            be.reshape(self.k_proj(h), (L, self.num_heads, self.head_dim)), cos_t, sin_t
        )
        v = be.reshape(self.v_proj(h), (L, self.num_heads, self.head_dim))

        qt = be.transpose(be.reshape(q, (1, L, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        kt = be.transpose(be.reshape(k, (1, L, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        vt = be.transpose(be.reshape(v, (1, L, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(qt, kt, vt, scale=self.scale, mask=mask)
        x = x + self.attn_scale * self.o_proj(
            be.reshape(be.transpose(attn, (0, 2, 1, 3)), (1, L, self.dim))
        )
        return x + self.mlp_scale * self.ffn(self.ffn_norm(x))


class Qwen3Code2WavResidualUnit(Layer):
    def __init__(self, dim: int, dilation: int) -> None:
        super().__init__()
        self.act1 = Qwen3SnakeBeta(dim)
        self.conv1 = Qwen3CausalConvNet(dim, dim, kernel_size=7, dilation=dilation)
        self.act2 = Qwen3SnakeBeta(dim)
        self.conv2 = Qwen3CausalConvNet(dim, dim, kernel_size=1)

    def __call__(self, x: Any) -> Any:
        return x + self.conv2(self.act2(self.conv1(self.act1(x))))


class Qwen3Code2WavDecoderBlock(Layer):
    def __init__(self, in_dim: int, out_dim: int, upsample_rate: int) -> None:
        super().__init__()
        self.act = Qwen3SnakeBeta(in_dim)
        self.trans = Qwen3CausalTransConvNet(in_dim, out_dim, 2 * upsample_rate, upsample_rate)
        self.res_units = [Qwen3Code2WavResidualUnit(out_dim, d) for d in (1, 3, 9)]

    def __call__(self, x: Any) -> Any:
        h = self.trans(self.act(x))
        for u in self.res_units:
            h = u(h)
        return h


class Qwen3Code2Wav(Layer):
    def __init__(self, cfg: Any) -> None:
        super().__init__()
        self.cfg = cfg
        self.code_embedding = Embedding(
            cfg.c2w_codebook_size * cfg.c2w_num_quantizers, cfg.c2w_hidden_size
        )
        self.pre_layers = [
            Qwen3Code2WavPreLayer(
                cfg.c2w_hidden_size, cfg.c2w_heads, cfg.c2w_intermediate_size, cfg.c2w_rms_eps
            )
            for _ in range(cfg.c2w_layers)
        ]
        self.pre_norm = RMSNorm(cfg.c2w_hidden_size, eps=cfg.c2w_rms_eps)
        self.up_trans = [
            Qwen3CausalTransConvNet(cfg.c2w_hidden_size, cfg.c2w_hidden_size, r, r)
            for r in cfg.c2w_upsampling_ratios
        ]
        self.up_convnext = [
            Qwen3ConvNeXtBlock(cfg.c2w_hidden_size) for _ in cfg.c2w_upsampling_ratios
        ]
        self.dec_in = Qwen3CausalConvNet(cfg.c2w_hidden_size, cfg.c2w_decoder_dim, kernel_size=7)
        self.dec_blocks = [
            Qwen3Code2WavDecoderBlock(
                cfg.c2w_decoder_dim // (2 ** i),
                cfg.c2w_decoder_dim // (2 ** (i + 1)),
                rate,
            )
            for i, rate in enumerate(cfg.c2w_upsample_rates)
        ]
        out_dim = cfg.c2w_decoder_dim // (2 ** len(cfg.c2w_upsample_rates))
        self.dec_act = Qwen3SnakeBeta(out_dim)
        self.dec_out = Qwen3CausalConvNet(out_dim, 1, kernel_size=7)

    def decode_window(self, codes_np: np.ndarray) -> Any:
        assert self._backend is not None
        be = self._backend
        cfg = self.cfg
        T = int(codes_np.shape[0])
        offsets = (np.arange(cfg.c2w_num_quantizers, dtype=np.int32) * cfg.c2w_codebook_size)[None, :]
        emb = self.code_embedding(be.int32_tensor(codes_np + offsets))
        h = be.reshape(be.mean(emb, axis=1), (1, T, cfg.c2w_hidden_size))

        half = (cfg.c2w_hidden_size // cfg.c2w_heads) // 2
        inv = cfg.c2w_rope_theta ** (-np.arange(0, half, dtype=np.float32) / float(half))
        pos = np.arange(T, dtype=np.float32)[:, None] * inv[None, :]
        ang = np.concatenate([pos, pos], axis=-1)[:, None, :]
        cos_t, sin_t = be.to_device(np.cos(ang), "fp32"), be.to_device(np.sin(ang), "fp32")

        qi, ki = np.arange(T, dtype=np.int32)[:, None], np.arange(T, dtype=np.int32)[None, :]
        valid = (ki <= qi) & ((qi - ki) < cfg.c2w_sliding_window)
        mask = be.to_device(np.where(valid, 0.0, -1e9).astype(np.float32)[None, None, :, :], "bf16")

        for layer in self.pre_layers:
            h = layer(h, cos_t, sin_t, mask)
        h = self.pre_norm(h)
        for tr, cnx in zip(self.up_trans, self.up_convnext):
            h = cnx(tr(h))
        wav = self.dec_in(h)
        for blk in self.dec_blocks:
            wav = blk(wav)
        return be.clamp(be.reshape(self.dec_out(self.dec_act(wav)), (-1,)), -1.0, 1.0)


def map_qwen3_talker_weights(
    cfg: Any,
    archive: Mapping[str, np.ndarray],
    kmap: Dict[str, Any],
    map_moe_experts: Callable[[str, str, int], None],
) -> None:
    for proj_dst, proj_src in (
        ("talker_text_proj", "talker.text_projection"),
        ("talker_hidden_proj", "talker.hidden_projection"),
    ):
        kmap[f"{proj_dst}.fc1.weight"] = f"{proj_src}.linear_fc1.weight"
        kmap[f"{proj_dst}.fc1.bias"] = f"{proj_src}.linear_fc1.bias"
        kmap[f"{proj_dst}.fc2.weight"] = f"{proj_src}.linear_fc2.weight"
        kmap[f"{proj_dst}.fc2.bias"] = f"{proj_src}.linear_fc2.bias"

    kmap["talker_codec_embed.weight"] = "talker.model.codec_embedding.weight"
    for i in range(cfg.talker_layers):
        dst, src = f"talker_blocks.{i}", f"talker.model.layers.{i}"
        kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
        for p in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
            kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
        kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
        kmap[f"{dst}.ffn.router.weight"] = f"{src}.mlp.gate.weight"
        map_moe_experts(f"{dst}.ffn", f"{src}.mlp", cfg.talker_num_experts)
        kmap[f"{dst}.ffn.shared_expert.gate.weight"] = f"{src}.mlp.shared_expert.gate_proj.weight"
        kmap[f"{dst}.ffn.shared_expert.up.weight"] = f"{src}.mlp.shared_expert.up_proj.weight"
        kmap[f"{dst}.ffn.shared_expert.down.weight"] = f"{src}.mlp.shared_expert.down_proj.weight"
        kmap[f"{dst}.ffn.shared_expert_gate.weight"] = f"{src}.mlp.shared_expert_gate.weight"
    kmap["talker_norm.weight"] = "talker.model.norm.weight"
    kmap["talker_codec_head.weight"] = "talker.codec_head.weight"

    for g in range(cfg.talker_num_code_groups - 1):
        kmap[f"code_predictor.codec_embeddings.{g}.weight"] = (
            f"talker.code_predictor.model.codec_embedding.{g}.weight"
        )
        kmap[f"code_predictor.lm_heads.{g}.weight"] = f"talker.code_predictor.lm_head.{g}.weight"
    for i in range(cfg.cp_layers):
        dst, src = f"code_predictor.layers.{i}", f"talker.code_predictor.model.layers.{i}"
        kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
        for p in ("q_proj", "k_proj", "v_proj", "q_norm", "k_norm", "o_proj"):
            kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
        kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
        kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate_proj.weight"
        kmap[f"{dst}.ffn.up.weight"] = f"{src}.mlp.up_proj.weight"
        kmap[f"{dst}.ffn.down.weight"] = f"{src}.mlp.down_proj.weight"
    kmap["code_predictor.norm.weight"] = "talker.code_predictor.model.norm.weight"

    kmap["code2wav.code_embedding.weight"] = "code2wav.code_embedding.weight"
    for i in range(cfg.c2w_layers):
        dst, src = f"code2wav.pre_layers.{i}", f"code2wav.pre_transformer.layers.{i}"
        kmap[f"{dst}.attn_norm.weight"] = f"{src}.input_layernorm.weight"
        for p in ("q_proj", "k_proj", "v_proj", "o_proj"):
            kmap[f"{dst}.{p}.weight"] = f"{src}.self_attn.{p}.weight"
        kmap[f"{dst}.attn_scale"] = f"{src}.self_attn_layer_scale.scale"
        kmap[f"{dst}.ffn_norm.weight"] = f"{src}.post_attention_layernorm.weight"
        kmap[f"{dst}.ffn.gate.weight"] = f"{src}.mlp.gate_proj.weight"
        kmap[f"{dst}.ffn.up.weight"] = f"{src}.mlp.up_proj.weight"
        kmap[f"{dst}.ffn.down.weight"] = f"{src}.mlp.down_proj.weight"
        kmap[f"{dst}.mlp_scale"] = f"{src}.mlp_layer_scale.scale"
    kmap["code2wav.pre_norm.weight"] = "code2wav.pre_transformer.norm.weight"

    for ui in range(len(cfg.c2w_upsampling_ratios)):
        kmap[f"code2wav.up_trans.{ui}.conv.weight"] = f"code2wav.upsample.{ui}.0.conv.weight"
        kmap[f"code2wav.up_trans.{ui}.conv.bias"] = f"code2wav.upsample.{ui}.0.conv.bias"
        cnx_d, cnx_s = f"code2wav.up_convnext.{ui}", f"code2wav.upsample.{ui}.1"
        kmap[f"{cnx_d}.dwconv.conv.weight"] = f"{cnx_s}.dwconv.conv.weight"
        kmap[f"{cnx_d}.dwconv.conv.bias"] = f"{cnx_s}.dwconv.conv.bias"
        for p in ("norm", "pwconv1", "pwconv2"):
            kmap[f"{cnx_d}.{p}.weight"] = f"{cnx_s}.{p}.weight"
            kmap[f"{cnx_d}.{p}.bias"] = f"{cnx_s}.{p}.bias"
        kmap[f"{cnx_d}.gamma"] = f"{cnx_s}.gamma"

    kmap["code2wav.dec_in.conv.weight"] = "code2wav.decoder.0.conv.weight"
    kmap["code2wav.dec_in.conv.bias"] = "code2wav.decoder.0.conv.bias"
    for bi in range(len(cfg.c2w_upsample_rates)):
        bd, bs = f"code2wav.dec_blocks.{bi}", f"code2wav.decoder.{bi + 1}.block"
        kmap[f"{bd}.act.alpha"] = f"{bs}.0.alpha"
        kmap[f"{bd}.act.beta"] = f"{bs}.0.beta"
        kmap[f"{bd}.trans.conv.weight"] = f"{bs}.1.conv.weight"
        kmap[f"{bd}.trans.conv.bias"] = f"{bs}.1.conv.bias"
        for ri in range(3):
            rd, rs = f"{bd}.res_units.{ri}", f"{bs}.{ri + 2}"
            for a in ("act1", "act2"):
                kmap[f"{rd}.{a}.alpha"] = f"{rs}.{a}.alpha"
                kmap[f"{rd}.{a}.beta"] = f"{rs}.{a}.beta"
            for c in ("conv1", "conv2"):
                kmap[f"{rd}.{c}.conv.weight"] = f"{rs}.{c}.conv.weight"
                kmap[f"{rd}.{c}.conv.bias"] = f"{rs}.{c}.conv.bias"

    end_idx = len(cfg.c2w_upsample_rates) + 1
    kmap["code2wav.dec_act.alpha"] = f"code2wav.decoder.{end_idx}.alpha"
    kmap["code2wav.dec_act.beta"] = f"code2wav.decoder.{end_idx}.beta"
    kmap["code2wav.dec_out.conv.weight"] = f"code2wav.decoder.{end_idx + 1}.conv.weight"
    kmap["code2wav.dec_out.conv.bias"] = f"code2wav.decoder.{end_idx + 1}.conv.bias"
