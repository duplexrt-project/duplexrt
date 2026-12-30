"""Synchronous Multi-Codebook Full-Duplex Omni (Moshi / PersonaPlex RQ-Transformer topology)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, List

from ..api import OmniModel, SessionSpec
from ..nn import Embedding, Linear, RMSNorm, StreamingCausalConv1d, TemporalAttentionBlock
from ..runtime import StageExecutionContext


@dataclass
class SyncDuplexOmniConfig:
    audio_channels: int = 64
    conv_kernel: int = 4
    dim: int = 256
    num_layers: int = 4
    num_q_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 64
    num_codebooks: int = 8
    codebook_vocab: int = 128
    depth_dim: int = 128
    frame_duration_ms: float = 80.0
    page_size: int = 16
    max_pages: int = 512


class SynchronousFullDuplexOmni(OmniModel):
    """
    Fixed-rate synchronous full-duplex Omni architecture:
    - Stateful causal convolution audio encoder (RecurrentStateSnapshots)
    - Causal Temporal Backbone (Paged KV Cache)
    - In-graph FixedLoop multi-codebook depth decoder with zero-sync device sampling
    - Stateful causal convolution audio decoder (RecurrentStateSnapshots)
    """

    def __init__(self, cfg: SyncDuplexOmniConfig = SyncDuplexOmniConfig()) -> None:
        super().__init__()
        self.cfg = cfg
        self.enc_conv = StreamingCausalConv1d(cfg.audio_channels, cfg.conv_kernel)
        self.enc_proj = Linear(cfg.audio_channels, cfg.dim)

        self.blocks = [
            TemporalAttentionBlock(
                dim=cfg.dim,
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=cfg.dim * 2,
                layer_idx=i,
            )
            for i in range(cfg.num_layers)
        ]
        self.norm = RMSNorm(cfg.dim)

        # Multi-codebook depth head unrolled via in-graph FixedLoop + device_gumbel_sample
        self.to_depth = Linear(cfg.dim, cfg.depth_dim)
        self.codebook_embed = Embedding(cfg.codebook_vocab, cfg.depth_dim)
        self.depth_step_linear = Linear(cfg.depth_dim, cfg.depth_dim)
        self.depth_logits = Linear(cfg.depth_dim, cfg.codebook_vocab, quant_tier="bf16")

        self.dec_proj = Linear(cfg.depth_dim, cfg.audio_channels)
        self.dec_conv = StreamingCausalConv1d(cfg.audio_channels, cfg.conv_kernel)

    def configure(self, spec: SessionSpec) -> None:
        cfg = self.cfg
        self.in_audio = spec.input_stream("audio_in", mode="lossless")
        self.out_codes = spec.output_stream("codec_tokens", behavior="discrete", deadline_ms=25.0)
        self.out_audio = spec.output_stream("audio_out", behavior="continuous", deadline_ms=20.0)

        self.kv = spec.paged_kv(
            "temporal_kv",
            num_layers=cfg.num_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages,
        )
        self.enc_state = spec.recurrent_state(
            "mimi_enc_conv", slot_shape=(cfg.audio_channels, cfg.conv_kernel - 1)
        )
        self.dec_state = spec.recurrent_state(
            "mimi_dec_conv", slot_shape=(cfg.audio_channels, cfg.conv_kernel - 1)
        )

        spec.add_stage(
            "duplex_frame_step",
            inputs=[self.in_audio],
            outputs=[self.out_codes, self.out_audio],
            fn_or_slices=self._step_frame,
            urgent=True,
            preemption_slack_ms=25.0,
        )

    def _step_frame(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        inputs = ctx.stream_inputs(self.in_audio)
        if not inputs:
            return None

        B_bkt = ctx.batch_bucket
        batch_map = {b_idx: pcm_t for b_idx, pcm_t, _ in inputs}
        x_pcm, valid_lens, L_bkt = ctx.pack_batch_tensors(batch_map, cfg.audio_channels)

        enc_pool, enc_slots, enc_lens = ctx.recurrent_slots_and_lens(self.enc_state, valid_lens)
        ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = ctx.prepare_causal_kv_metadata(
            self.kv, L_bkt, valid_lens
        )
        dec_valid = [
            1 if (b < ctx.real_batch_size and valid_lens[b] > 0) else 0
            for b in range(ctx.real_batch_size)
        ]
        dec_pool, dec_slots, dec_lens = ctx.recurrent_slots_and_lens(self.dec_state, dec_valid)
        last_flat_idx = be.int32_tensor(
            [
                b * L_bkt + max(0, (valid_lens[b] - 1) if b < ctx.real_batch_size else 0)
                for b in range(B_bkt)
            ]
        )
        rng_seeds = be.int64_tensor(
            [4096 + s for s in ctx.step_ids] + [0] * (B_bkt - ctx.real_batch_size)
        )
        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.kv.arena_idx]

        def _build_duplex_stage():
            stateful = [kv_pool_buf, enc_pool, dec_pool]

            def _kernel(
                pcm_in,
                e_slots,
                e_lens,
                ws,
                tobs,
                pt,
                seql,
                qval,
                tnow,
                last_idx,
                seeds,
                d_slots,
                d_lens,
            ):
                B_cur, L_cur, _ = [int(s) for s in pcm_in.shape]
                feat = self.enc_conv.forward_with_pool(pcm_in, enc_pool, e_slots, e_lens)
                h = self.enc_proj(feat)
                h = engine.run_causal_blocks_inline(
                    self.kv, self.blocks, h, ws, tobs, pt, seql, qval, tnow
                )
                h = self.norm(h)
                if B_cur == 1 and L_cur == 1:
                    h_last = be.reshape(h, (1, cfg.dim))
                else:
                    h_last = be.embedding(be.reshape(h, (B_cur * L_cur, cfg.dim)), last_idx)
                depth_h = self.to_depth(h_last)

                sampled_books: List[Any] = []
                acoustic_acc = be.zeros((B_cur, cfg.depth_dim), "bf16")

                def _depth_step(cb_idx: int, state_tuple):
                    cur_d, acc_d = state_tuple
                    cur_d = cur_d + be.silu(self.depth_step_linear(cur_d))
                    logits = self.depth_logits(cur_d)
                    code_id = be.device_gumbel_sample(
                        logits, seeds, temperature=0.7, step_salt=cb_idx + 1
                    )
                    sampled_books.append(be.reshape(code_id, (B_cur, 1)))
                    emb = self.codebook_embed(code_id)
                    return (cur_d + emb, acc_d + emb)

                _, acoustic_sum = be.fixed_loop(
                    cfg.num_codebooks, (depth_h, acoustic_acc), _depth_step
                )
                codes_out = be.concat(sampled_books, axis=1)
                dec_in = be.reshape(self.dec_proj(acoustic_sum), (B_cur, 1, cfg.audio_channels))
                wav_out = self.dec_conv.forward_with_pool(dec_in, dec_pool, d_slots, d_lens)
                return codes_out, wav_out

            return _kernel, stateful

        codes_mat, wav_frame = ctx.run_compiled_stage(
            "sync_duplex_whole_stage",
            _build_duplex_stage,
            x_pcm,
            enc_slots,
            enc_lens,
            ws_dev,
            tobs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            tnow_dev,
            last_flat_idx,
            rng_seeds,
            dec_slots,
            dec_lens,
        )

        for b_idx, _, _ in inputs:
            ctx.emit(self.out_codes, b_idx, codes_mat[b_idx], num_tokens=cfg.num_codebooks, duration_ms=0.0)
            ctx.emit(
                self.out_audio,
                b_idx,
                wav_frame[b_idx],
                num_tokens=1,
                duration_ms=cfg.frame_duration_ms,
            )
        return (codes_mat, wav_frame)
