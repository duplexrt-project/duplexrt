"""Coupled Dual-Stage Omni Model (Qwen3-Omni / MiniCPM-o Thinker-Talker-Code2Wav topology)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List, Optional
import numpy as np

from ..api import OmniModel, SessionSpec
from ..nn import Layer, Linear, RMSNorm, StreamingCausalConv1d, SwiGLUFFN, TemporalAttentionBlock
from ..runtime import StageExecutionContext


class VisionSelfAttentionBlock(Layer):
    """Full ViT Self-Attention + SwiGLU block backed by native SDPA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        ffn_hidden_dim: int,
        quant_tier: str = "bf16",
    ) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"vision_dim ({dim}) must be divisible by vision_heads ({num_heads})")
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = float(self.head_dim) ** -0.5

        self.attn_norm = RMSNorm(dim)
        self.q_proj = Linear(dim, dim, quant_tier=quant_tier)
        self.k_proj = Linear(dim, dim, quant_tier=quant_tier)
        self.v_proj = Linear(dim, dim, quant_tier=quant_tier)
        self.o_proj = Linear(dim, dim, quant_tier=quant_tier)

        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_hidden_dim, quant_tier=quant_tier)

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        be = self._backend
        n_tok = int(x.shape[0])
        h = self.attn_norm(x)
        q = be.transpose(be.reshape(self.q_proj(h), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        k = be.transpose(be.reshape(self.k_proj(h), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        v = be.transpose(be.reshape(self.v_proj(h), (1, n_tok, self.num_heads, self.head_dim)), (0, 2, 1, 3))
        attn = be.sdpa(q, k, v, scale=self.scale)
        attn_2d = be.reshape(be.transpose(attn, (0, 2, 1, 3)), (n_tok, self.dim))
        x = x + self.o_proj(attn_2d)
        return x + self.ffn(self.ffn_norm(x))


@dataclass
class DualStageOmniConfig:
    patch_dim: int = 128
    audio_in_dim: int = 64
    vision_dim: int = 256
    vision_heads: int = 4
    vision_ffn_dim: Optional[int] = None
    vision_layers: int = 4
    vision_slices: int = 4
    vision_tier: str = "primary"
    thinker_dim: int = 256
    thinker_ffn_dim: Optional[int] = None
    thinker_layers: int = 4
    thinker_q_heads: int = 4
    thinker_kv_heads: int = 2
    head_dim: int = 64
    use_moe: bool = True
    num_experts: int = 4
    top_k: int = 2
    talker_dim: int = 128
    talker_ffn_dim: Optional[int] = None
    talker_layers: int = 2
    talker_q_heads: int = 2
    talker_kv_heads: int = 2
    talker_head_dim: Optional[int] = None
    vocoder_channels: int = 64
    vocoder_kernel: int = 4
    vocab_size: int = 256
    chunk_duration_ms: float = 40.0
    page_size: int = 16
    max_pages: int = 1024

    @classmethod
    def qwen25_omni_3b(cls, vision_slices: int = 16, max_pages: int = 1024) -> "DualStageOmniConfig":
        """Exact architectural dimensions of Qwen/Qwen2.5-Omni-3B (32L ViT + 36L Thinker + 24L Talker + Vocoder)."""
        return cls(
            patch_dim=1176,
            audio_in_dim=128,
            vision_dim=1280,
            vision_heads=16,
            vision_ffn_dim=3420,
            vision_layers=32,
            vision_slices=vision_slices,
            vision_tier="bf16",
            thinker_dim=2048,
            thinker_ffn_dim=11008,
            thinker_layers=36,
            thinker_q_heads=16,
            thinker_kv_heads=2,
            head_dim=128,
            use_moe=False,
            talker_dim=896,
            talker_ffn_dim=4864,
            talker_layers=24,
            talker_q_heads=14,
            talker_kv_heads=2,
            talker_head_dim=64,
            vocoder_channels=512,
            vocoder_kernel=4,
            vocab_size=151936,
            chunk_duration_ms=40.0,
            page_size=16,
            max_pages=max_pages,
        )


class CoupledDualStageOmni(OmniModel):
    """
    Declarative Thinker-Talker-Vocoder Omni architecture:
    - Stage 1 (Sliced Vision Tile Encoder): skips unchanged spatial tiles, runs <= 2 ms slices.
    - Stage 2 (Thinker Backbone): MoE/GQA causal reasoning over spatial tiles + audio stream.
    - Stage 3 (Urgent Talker + Streaming CausalConv Vocoder): low-jitter speech stream output.
    """

    def __init__(self, cfg: DualStageOmniConfig = DualStageOmniConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        vis_ffn = cfg.vision_ffn_dim or (cfg.vision_dim * 2)
        thk_ffn = cfg.thinker_ffn_dim or (cfg.thinker_dim * 2)
        tlk_ffn = cfg.talker_ffn_dim or (cfg.talker_dim * 2)
        tlk_hdim = cfg.talker_head_dim or cfg.head_dim
        self._talker_head_dim = tlk_hdim

        self.patch_in = Linear(cfg.patch_dim, cfg.vision_dim, quant_tier="bf16")
        self.vision_blocks = [
            VisionSelfAttentionBlock(
                cfg.vision_dim, cfg.vision_heads, vis_ffn, quant_tier=cfg.vision_tier
            )
            for _ in range(cfg.vision_layers)
        ]
        self.vision_to_thinker = Linear(cfg.vision_dim, cfg.thinker_dim, quant_tier="bf16")

        self.audio_in = Linear(cfg.audio_in_dim, cfg.thinker_dim, quant_tier="bf16")
        rope_3d = (cfg.head_dim // 4, cfg.head_dim // 8, cfg.head_dim // 8)
        self._thinker_rope_sections = rope_3d
        self.thinker_blocks = [
            TemporalAttentionBlock(
                dim=cfg.thinker_dim,
                num_q_heads=cfg.thinker_q_heads,
                num_kv_heads=cfg.thinker_kv_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=thk_ffn,
                layer_idx=i,
                use_moe=cfg.use_moe,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                rope_sections=rope_3d,
            )
            for i in range(cfg.thinker_layers)
        ]
        self.thinker_norm = RMSNorm(cfg.thinker_dim)
        self.text_head = Linear(cfg.thinker_dim, cfg.vocab_size, quant_tier="dense")
        self.thinker_to_talker_proj = Linear(cfg.thinker_dim, cfg.talker_dim)

        self.talker_blocks = [
            TemporalAttentionBlock(
                dim=cfg.talker_dim,
                num_q_heads=cfg.talker_q_heads,
                num_kv_heads=cfg.talker_kv_heads,
                head_dim=tlk_hdim,
                ffn_hidden_dim=tlk_ffn,
                layer_idx=i,
                use_moe=False,
            )
            for i in range(cfg.talker_layers)
        ]
        self.talker_to_voc = Linear(cfg.talker_dim, cfg.vocoder_channels)
        self.voc_conv1 = StreamingCausalConv1d(cfg.vocoder_channels, cfg.vocoder_kernel)
        self.voc_conv2 = StreamingCausalConv1d(cfg.vocoder_channels, cfg.vocoder_kernel)

    def configure(self, spec: SessionSpec) -> None:
        cfg = self.cfg
        self.in_video = spec.input_stream("video", mode="latest")
        self.in_audio = spec.input_stream("audio", mode="lossless")
        self.mid_hidden = spec.internal_stream("thinker_to_talker")
        self.out_text = spec.output_stream("text", behavior="discrete", deadline_ms=40.0)
        self.out_speech = spec.output_stream("speech", behavior="continuous", deadline_ms=20.0)

        self.thinker_kv = spec.paged_kv(
            "thinker_kv",
            num_layers=cfg.thinker_layers,
            num_kv_heads=cfg.thinker_kv_heads,
            head_dim=cfg.head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages,
            rope_sections=self._thinker_rope_sections,
        )
        self.talker_kv = spec.paged_kv(
            "talker_kv",
            num_layers=cfg.talker_layers,
            num_kv_heads=cfg.talker_kv_heads,
            head_dim=self._talker_head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages // 2,
        )
        self.voc_state1 = spec.recurrent_state(
            "voc_conv1", slot_shape=(cfg.vocoder_channels, cfg.vocoder_kernel - 1)
        )
        self.voc_state2 = spec.recurrent_state(
            "voc_conv2", slot_shape=(cfg.vocoder_channels, cfg.vocoder_kernel - 1)
        )

        # Build <= 2 ms slice callables for the heavy Vision Tile Encoder stage
        # (covering full ViT Self-Attention+FFN layers AND full layer-by-layer Thinker prefill).
        layers_per_slice = max(1, cfg.vision_layers // max(1, cfg.vision_slices))
        vision_slices = []
        num_vis_s = (cfg.vision_layers + layers_per_slice - 1) // layers_per_slice
        if cfg.vision_slices <= 1:
            vision_slices.append(
                self._make_vision_slice(0, cfg.vision_layers, 0, cfg.thinker_layers, True, True)
            )
        else:
            for s_idx in range(num_vis_s):
                lo = s_idx * layers_per_slice
                hi = min(cfg.vision_layers, lo + layers_per_slice)
                vision_slices.append(
                    self._make_vision_slice(lo, hi, 0, 0, s_idx == 0, s_idx == num_vis_s - 1)
                )
            thk_per_slice = 2
            num_thk_s = (cfg.thinker_layers + thk_per_slice - 1) // thk_per_slice
            for k_idx in range(num_thk_s):
                k_lo = k_idx * thk_per_slice
                k_hi = min(cfg.thinker_layers, k_lo + thk_per_slice)
                vision_slices.append(self._make_vision_slice(0, 0, k_lo, k_hi, False, False))

        spec.add_stage(
            "vision_tile_encoder",
            inputs=[self.in_video],
            outputs=[],
            fn_or_slices=vision_slices,
            urgent=False,
        )
        spec.add_stage(
            "thinker",
            inputs=[self.in_audio],
            outputs=[self.out_text, self.mid_hidden],
            fn_or_slices=self._run_thinker,
            urgent=True,
            preemption_slack_ms=45.0,
        )
        spec.add_stage(
            "talker_vocoder",
            inputs=[self.mid_hidden],
            outputs=[self.out_speech],
            fn_or_slices=self._run_talker_vocoder,
            urgent=True,
            preemption_slack_ms=45.0,
        )

    def _make_vision_slice(
        self,
        vis_lo: int,
        vis_hi: int,
        kv_lo: int,
        kv_hi: int,
        is_first: bool,
        project_to_thinker: bool,
    ):
        def _slice_fn(ctx: StageExecutionContext, carry: Any) -> Any:
            be = ctx.backend
            cfg = self.cfg
            if is_first:
                entries = []
                for b_idx, tiles_tensor, pkt in ctx.stream_inputs(self.in_video):
                    # tiles_tensor shape: [num_tiles, tokens_per_tile, patch_dim]
                    tok_per_tile = int(tiles_tensor.shape[1])
                    plan = ctx.plan_spatial_tiles(self.thinker_kv, b_idx, pkt, tok_per_tile)
                    if not plan.dirty_tile_indices:
                        continue
                    idx_dev = be.int32_tensor(plan.dirty_tile_indices)
                    dirty_patches = be.embedding(tiles_tensor, idx_dev)
                    n_dirty = len(plan.dirty_tile_indices)
                    flat_x = be.reshape(
                        dirty_patches, (n_dirty * tok_per_tile, cfg.patch_dim)
                    )
                    h = self.patch_in(flat_x)
                    coords = np.zeros((n_dirty * tok_per_tile, 2), dtype=np.int32)
                    keys = list(pkt.tile_keys)
                    for i_d, t_i in enumerate(plan.dirty_tile_indices):
                        key_val = int(keys[int(t_i)])
                        r_c = (key_val >> 16) & 0xFFFF
                        c_c = key_val & 0xFFFF
                        coords[i_d * tok_per_tile : (i_d + 1) * tok_per_tile, 0] = r_c
                        coords[i_d * tok_per_tile : (i_d + 1) * tok_per_tile, 1] = c_c
                    entries.append(
                        (
                            ctx.session_ids[b_idx],
                            ctx.step_ids[b_idx],
                            h,
                            plan.write_phys_slots,
                            int(pkt.lineage.t_obs_ns),
                            coords,
                        )
                    )
                carry = entries

            if not carry:
                return carry

            kv_arena = ctx.engine.kv_arenas[self.thinker_kv.arena_idx]
            kv_buf = ctx.engine.kv_buffers[self.thinker_kv.arena_idx]
            updated = []
            for sess_id, step_id, h, write_slots, t_obs_ns, coords in carry:
                for l_idx in range(vis_lo, vis_hi):
                    h = self.vision_blocks[l_idx](h)
                if project_to_thinker:
                    h = self.vision_to_thinker(h)
                if kv_hi > kv_lo:
                    ctx.touch_kv(self.thinker_kv)
                    n_tok = int(h.shape[0])
                    p_3d = be.reshape(h, (1, n_tok, cfg.thinker_dim))
                    cplan = kv_arena.prepare_causal_batch(
                        [int(sess_id)], [int(step_id)], [t_obs_ns], [0], ctx.now_ns, 1, 1
                    )
                    pt_dev = be.int32_tensor(cplan.page_table)
                    seq_dev = be.int32_tensor(cplan.seq_lens)
                    qval_dev = be.int32_tensor([n_tok])
                    tnow_dev = be.int64_tensor([int(t_obs_ns)])
                    q_sp_dev = be.int32_tensor(coords.reshape(1, n_tok, 2))
                    for l_kv in range(kv_lo, kv_hi):
                        blk = self.thinker_blocks[l_kv]
                        normed_h, k_3d, v_3d = blk.project_kv(p_3d)
                        k_2d = be.reshape(k_3d, (n_tok, cfg.thinker_kv_heads, cfg.head_dim))
                        v_2d = be.reshape(v_3d, (n_tok, cfg.thinker_kv_heads, cfg.head_dim))
                        ctx.write_spatial_tile_kv(
                            self.thinker_kv,
                            blk.layer_idx,
                            k_2d,
                            v_2d,
                            write_slots,
                            t_obs_ns,
                            spatial_coords=coords,
                        )
                        p_3d = blk.attend_and_ffn(
                            p_3d,
                            normed_h,
                            kv_buf,
                            pt_dev,
                            seq_dev,
                            qval_dev,
                            tnow_dev,
                            q_spatial_coords=q_sp_dev,
                            causal_tail=False,
                        )
                    h = be.reshape(p_3d, (n_tok, cfg.thinker_dim))
                updated.append((sess_id, step_id, h, write_slots, t_obs_ns, coords))
            return updated

        return _slice_fn

    def _run_thinker(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.in_audio)
        if not inputs:
            return None

        B_bkt = ctx.batch_bucket
        x_in, valid_lens, L_bkt = ctx.pack_batch_tensors(
            {b_idx: audio_t for b_idx, audio_t, _ in inputs}, cfg.audio_in_dim
        )
        ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = ctx.prepare_causal_kv_metadata(
            self.thinker_kv, L_bkt, valid_lens
        )
        last_flat_idx = be.int32_tensor(
            [
                b * L_bkt + max(0, (valid_lens[b] - 1) if b < ctx.real_batch_size else 0)
                for b in range(B_bkt)
            ]
        )
        rng_seeds = be.int64_tensor(
            [1000 + s for s in ctx.step_ids] + [0] * (B_bkt - ctx.real_batch_size)
        )
        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.thinker_kv.arena_idx]

        def _build_thinker_stage():
            stateful = [kv_pool_buf]

            def _kernel(x_raw, ws, tobs, pt, seql, qval, tnow, last_idx, seeds):
                B_cur, L_cur, _ = [int(s) for s in x_raw.shape]
                x_emb = self.audio_in(x_raw)
                h_mid = engine.run_causal_blocks_inline(
                    self.thinker_kv, self.thinker_blocks, x_emb, ws, tobs, pt, seql, qval, tnow
                )
                h_n = self.thinker_norm(h_mid)
                if B_cur == 1 and L_cur == 1:
                    h_last = be.reshape(h_n, (1, cfg.thinker_dim))
                else:
                    h_last = be.embedding(
                        be.reshape(h_n, (B_cur * L_cur, cfg.thinker_dim)), last_idx
                    )
                last_logits = self.text_head(h_last)
                tok_ids = be.device_gumbel_sample(last_logits, seeds, temperature=0.0)
                t_cond = self.thinker_to_talker_proj(h_n)
                return tok_ids, t_cond

            return _kernel, stateful

        tok_ids, talker_cond = ctx.run_compiled_stage(
            "dual_stage_thinker_whole",
            _build_thinker_stage,
            x_in,
            ws_dev,
            tobs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            tnow_dev,
            last_flat_idx,
            rng_seeds,
        )

        for b_idx, _, _ in inputs:
            vlen = valid_lens[b_idx]
            cond_slice = talker_cond[b_idx, :vlen]
            ctx.emit(self.out_text, b_idx, tok_ids[b_idx], num_tokens=1, duration_ms=0.0)
            if ctx.is_output_enabled(self.out_speech, b_idx):
                ctx.emit(self.mid_hidden, b_idx, cond_slice, num_tokens=vlen, duration_ms=0.0)
        return talker_cond

    def _run_talker_vocoder(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.mid_hidden)
        if not inputs:
            return None

        x, valid_lens, L_bkt = ctx.pack_batch_tensors(
            {b_idx: cond_t for b_idx, cond_t, _ in inputs}, cfg.talker_dim
        )
        ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = ctx.prepare_causal_kv_metadata(
            self.talker_kv, L_bkt, valid_lens
        )
        pool1, slots1, lens1 = ctx.recurrent_slots_and_lens(self.voc_state1, valid_lens)
        pool2, slots2, lens2 = ctx.recurrent_slots_and_lens(self.voc_state2, valid_lens)

        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.talker_kv.arena_idx]

        def _build_talker_stage():
            stateful = [kv_pool_buf, pool1, pool2]

            def _kernel(x_cond, ws, tobs, pt, seql, qval, tnow, s1, l1, s2, l2):
                t_out = engine.run_causal_blocks_inline(
                    self.talker_kv, self.talker_blocks, x_cond, ws, tobs, pt, seql, qval, tnow
                )
                voc_x = self.talker_to_voc(t_out)
                voc_x = self.voc_conv1.forward_with_pool(voc_x, pool1, s1, l1)
                return self.voc_conv2.forward_with_pool(voc_x, pool2, s2, l2)

            return _kernel, stateful

        wav = ctx.run_compiled_stage(
            "dual_stage_talker_vocoder_whole",
            _build_talker_stage,
            x,
            ws_dev,
            tobs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            tnow_dev,
            slots1,
            lens1,
            slots2,
            lens2,
        )

        for b_idx, _, _ in inputs:
            vlen = valid_lens[b_idx]
            ctx.emit(
                self.out_speech,
                b_idx,
                wav[b_idx, :vlen],
                num_tokens=vlen,
                duration_ms=cfg.chunk_duration_ms,
            )
        return wav
