"""Streaming Video & Action Hybrid Omni (Desktop & Embodied Hybrid Gated-DeltaNet + Flow Head)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List
import numpy as np

from ..api import OmniModel, SessionSpec
from ..nn import (
    Embedding,
    GatedDeltaRecurrentBlock,
    Linear,
    RMSNorm,
    StreamingCausalConv1d,
    SwiGLUFFN,
    TemporalAttentionBlock,
)
from ..runtime import StageExecutionContext


@dataclass
class StreamingActionOmniConfig:
    tile_patch_dim: int = 128
    voice_dim: int = 64
    dim: int = 256
    encoder_layers: int = 4
    encoder_slices: int = 4
    num_recurrent_layers: int = 2
    num_attn_layers: int = 2
    num_q_heads: int = 4
    num_kv_heads: int = 2
    head_dim: int = 64
    use_moe: bool = False
    num_experts: int = 8
    top_k: int = 2
    discrete_action_vocab: int = 128
    continuous_action_dim: int = 16
    horizon_steps: int = 8
    flow_steps: int = 4
    speech_channels: int = 64
    speech_conv_kernel: int = 4
    num_speech_codebooks: int = 4
    speech_vocab: int = 128
    chunk_duration_ms: float = 40.0
    page_size: int = 16
    max_pages: int = 1024


class StreamingVideoActionOmni(OmniModel):
    """
    Next-Gen Hybrid Full-Duplex Vision-Voice-Action Omni architecture:
    - Stage 1 (<= 2 ms Sliced Screen/Camera Spatial-Tile Encoder): O(1) memory via tile overwrite,
      forwarding a compact frame summary cue whenever visual deltas arrive.
    - Stage 2 (Urgent Hybrid Backbone + Flow Trajectory + Multi-Codebook Speech Heads):
      Interleaves GatedDeltaNet recurrent layers (RecurrentStateSnapshots) with Paged Temporal
      Attention / Sparse MoE (PagedKVArena), simultaneously emitting discrete UI/command tokens,
      continuous control trajectories (FixedLoop Flow-Matching ODE), and real-time streaming
      speech audio (FixedLoop RVQ + StreamingCausalConv1d vocoder).
    """

    def __init__(
        self, cfg: StreamingActionOmniConfig = StreamingActionOmniConfig()
    ) -> None:
        super().__init__()
        self.cfg = cfg
        self.tile_in = Linear(cfg.tile_patch_dim, cfg.dim)
        self.enc_norms = [RMSNorm(cfg.dim) for _ in range(cfg.encoder_layers)]
        self.enc_ffns = [SwiGLUFFN(cfg.dim, cfg.dim * 2) for _ in range(cfg.encoder_layers)]

        self.voice_in = Linear(cfg.voice_dim, cfg.dim)
        self.rec_blocks = [
            GatedDeltaRecurrentBlock(
                dim=cfg.dim,
                num_heads=cfg.num_q_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=cfg.dim * 2,
            )
            for _ in range(cfg.num_recurrent_layers)
        ]
        rope_3d = (cfg.head_dim // 4, cfg.head_dim // 8, cfg.head_dim // 8)
        self._rope_sections = rope_3d
        self.attn_blocks = [
            TemporalAttentionBlock(
                dim=cfg.dim,
                num_q_heads=cfg.num_q_heads,
                num_kv_heads=cfg.num_kv_heads,
                head_dim=cfg.head_dim,
                ffn_hidden_dim=cfg.dim * 2,
                layer_idx=i,
                use_moe=cfg.use_moe,
                num_experts=cfg.num_experts,
                top_k=cfg.top_k,
                rope_sections=rope_3d,
            )
            for i in range(cfg.num_attn_layers)
        ]
        self.final_norm = RMSNorm(cfg.dim)

        # 1. Discrete action / UI command head
        self.discrete_head = Linear(cfg.dim, cfg.discrete_action_vocab, quant_tier="bf16")

        # 2. Local in-graph Flow-Matching continuous trajectory head
        traj_flat = cfg.horizon_steps * cfg.continuous_action_dim
        self.flow_cond = Linear(cfg.dim, cfg.dim, quant_tier="dense")
        self.flow_x_proj = Linear(traj_flat, cfg.dim, quant_tier="bf16")
        self.flow_vel_out = Linear(cfg.dim, traj_flat, quant_tier="bf16")

        # 3. Concurrent full-duplex Speech RVQ + Streaming CausalConv Vocoder head
        self.speech_depth_in = Linear(cfg.dim, cfg.speech_channels, quant_tier="dense")
        self.speech_cb_embed = Embedding(cfg.speech_vocab, cfg.speech_channels)
        self.speech_depth_logits = Linear(cfg.speech_channels, cfg.speech_vocab, quant_tier="bf16")
        self.speech_vocoder = StreamingCausalConv1d(cfg.speech_channels, cfg.speech_conv_kernel)

    def configure(self, spec: SessionSpec) -> None:
        cfg = self.cfg
        self.in_screen = spec.input_stream("screen", mode="latest")
        self.in_voice = spec.input_stream("voice", mode="lossless")

        self.out_discrete = spec.output_stream(
            "ui_actions", behavior="discrete", deadline_ms=25.0
        )
        self.out_continuous = spec.output_stream(
            "trajectories", behavior="continuous", deadline_ms=20.0
        )
        self.out_speech = spec.output_stream(
            "speech", behavior="continuous", deadline_ms=20.0
        )

        self.kv = spec.paged_kv(
            "hybrid_kv",
            num_layers=cfg.num_attn_layers,
            num_kv_heads=cfg.num_kv_heads,
            head_dim=cfg.head_dim,
            page_size=cfg.page_size,
            max_pages=cfg.max_pages,
            rope_sections=self._rope_sections,
        )
        self.rec_states = [
            spec.recurrent_state(
                f"gdn_layer_{i}",
                slot_shape=(cfg.num_q_heads, cfg.head_dim, cfg.head_dim),
            )
            for i in range(cfg.num_recurrent_layers)
        ]
        self.speech_voc_state = spec.recurrent_state(
            "speech_voc_conv",
            slot_shape=(cfg.speech_channels, cfg.speech_conv_kernel - 1),
        )

        layers_per_slice = max(1, cfg.encoder_layers // cfg.encoder_slices)
        num_s = (cfg.encoder_layers + layers_per_slice - 1) // layers_per_slice
        enc_slices = [
            self._make_screen_slice(
                s * layers_per_slice,
                min(cfg.encoder_layers, (s + 1) * layers_per_slice),
                s == 0,
                s == num_s - 1,
            )
            for s in range(num_s)
        ]

        spec.add_stage(
            "screen_tile_encoder",
            inputs=[self.in_screen],
            outputs=[],
            fn_or_slices=enc_slices,
            urgent=False,
            coalesced_fn=self._make_screen_slice(0, cfg.encoder_layers, True, True),
        )
        spec.add_stage(
            "hybrid_action_step",
            inputs=[self.in_voice],
            outputs=[self.out_discrete, self.out_continuous, self.out_speech],
            fn_or_slices=self._run_hybrid_action,
            urgent=True,
            preemption_slack_ms=25.0,
        )

    def _make_screen_slice(self, lo: int, hi: int, is_first: bool, is_last: bool):
        def _slice(ctx: StageExecutionContext, carry: Any) -> Any:
            be = ctx.backend
            cfg = self.cfg
            if is_first:
                entries = []
                for b_idx, tiles_t, pkt in ctx.stream_inputs(self.in_screen):
                    tok_per_tile = int(tiles_t.shape[1])
                    plan = ctx.plan_spatial_tiles(self.kv, b_idx, pkt, tok_per_tile)
                    if not plan.dirty_tile_indices:
                        continue
                    dirty = be.embedding(tiles_t, be.int32_tensor(plan.dirty_tile_indices))
                    n_dirty = len(plan.dirty_tile_indices)
                    h = self.tile_in(
                        be.reshape(dirty, (n_dirty * tok_per_tile, cfg.tile_patch_dim))
                    )
                    coords = np.zeros((n_dirty * tok_per_tile, 2), dtype=np.int32)
                    keys = list(pkt.tile_keys)
                    for i_d, t_i in enumerate(plan.dirty_tile_indices):
                        kv = int(keys[int(t_i)])
                        coords[i_d * tok_per_tile : (i_d + 1) * tok_per_tile, 0] = (kv >> 16) & 0xFFFF
                        coords[i_d * tok_per_tile : (i_d + 1) * tok_per_tile, 1] = kv & 0xFFFF
                    entries.append(
                        (
                            ctx.session_ids[b_idx],
                            h,
                            plan.write_phys_slots,
                            int(pkt.lineage.t_obs_ns),
                            coords,
                        )
                    )
                carry = entries

            if not carry:
                return carry

            out_entries = []
            for sess_id, h, write_slots, t_obs_ns, coords in carry:
                for l_idx in range(lo, hi):
                    h = h + self.enc_ffns[l_idx](self.enc_norms[l_idx](h))
                if is_last:
                    n_tok = int(h.shape[0])
                    h_3d = be.reshape(h, (1, n_tok, cfg.dim))
                    for blk in self.attn_blocks:
                        _, k_3d, v_3d = blk.project_kv(h_3d)
                        ctx.write_spatial_tile_kv(
                            self.kv,
                            blk.layer_idx,
                            be.reshape(k_3d, (n_tok, cfg.num_kv_heads, cfg.head_dim)),
                            be.reshape(v_3d, (n_tok, cfg.num_kv_heads, cfg.head_dim)),
                            write_slots,
                            t_obs_ns,
                            spatial_coords=coords,
                        )
                out_entries.append((sess_id, h, write_slots, t_obs_ns, coords))
            return out_entries

        return _slice

    def _run_hybrid_action(self, ctx: StageExecutionContext, _carry: Any) -> Any:
        be = ctx.backend
        cfg = self.cfg
        voice_inputs = {b_idx: t for b_idx, t, _ in ctx.stream_inputs(self.in_voice)}
        if not voice_inputs:
            return None

        B_bkt = ctx.batch_bucket
        per_batch_embeds: Dict[int, Any] = {
            b_idx: self.voice_in(v_t) for b_idx, v_t in voice_inputs.items()
        }
        active_batches = sorted(per_batch_embeds.keys())

        x, valid_lens, L_bkt = ctx.pack_batch_tensors(per_batch_embeds, cfg.dim)

        rec_pools: List[Any] = []
        rec_slots_list: List[Any] = []
        rec_lens_dev: Any = None
        for r_idx in range(len(self.rec_blocks)):
            r_pool, r_slots, r_lens = ctx.recurrent_slots_and_lens(
                self.rec_states[r_idx], valid_lens
            )
            rec_pools.append(r_pool)
            rec_slots_list.append(r_slots)
            if rec_lens_dev is None:
                rec_lens_dev = r_lens

        ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = ctx.prepare_causal_kv_metadata(
            self.kv, L_bkt, valid_lens
        )
        voc_valid = [1 if b in per_batch_embeds else 0 for b in range(ctx.real_batch_size)]
        v_pool, v_slots_dev, v_lens_dev = ctx.recurrent_slots_and_lens(
            self.speech_voc_state, voc_valid
        )
        last_flat_idx = be.int32_tensor(
            [
                b * L_bkt + max(0, (valid_lens[b] - 1) if b < ctx.real_batch_size else 0)
                for b in range(B_bkt)
            ]
        )
        rng_seeds = be.int64_tensor(
            [8192 + s for s in ctx.step_ids] + [0] * (B_bkt - ctx.real_batch_size)
        )

        engine = ctx.engine
        kv_pool_buf = engine.kv_buffers[self.kv.arena_idx]

        def _build_whole_action_stage():
            stateful = [kv_pool_buf, *rec_pools, v_pool]

            def _kernel(
                x_in,
                ws,
                tobs,
                pt,
                seql,
                qval,
                tnow,
                r_lens,
                last_idx,
                seeds,
                v_slots,
                v_lens,
                *r_slots_tuple,
            ):
                B_cur, L_cur, _ = [int(s) for s in x_in.shape]
                cur = x_in
                for r_i, r_blk in enumerate(self.rec_blocks):
                    cur = r_blk.forward_with_pool(cur, rec_pools[r_i], r_slots_tuple[r_i], r_lens)

                cur = engine.run_causal_blocks_inline(
                    self.kv, self.attn_blocks, cur, ws, tobs, pt, seql, qval, tnow
                )
                h = self.final_norm(cur)
                if B_cur == 1 and L_cur == 1:
                    h_last = be.reshape(h, (1, cfg.dim))
                else:
                    h_last = be.embedding(be.reshape(h, (B_cur * L_cur, cfg.dim)), last_idx)

                disc_logits = self.discrete_head(h_last)
                act_toks = be.device_gumbel_sample(disc_logits, seeds, temperature=0.0)

                cond = self.flow_cond(h_last)
                traj_flat = cfg.horizon_steps * cfg.continuous_action_dim
                dt = 1.0 / float(cfg.flow_steps)
                x_flow = be.zeros((B_cur, traj_flat), "bf16")

                def _euler_step(_step_idx: int, cur_traj):
                    vel = self.flow_vel_out(be.silu(cond + self.flow_x_proj(cur_traj)))
                    return cur_traj + vel * dt

                x_flow = be.fixed_loop(cfg.flow_steps, x_flow, _euler_step)
                traj_out = be.reshape(
                    x_flow, (B_cur, cfg.horizon_steps, cfg.continuous_action_dim)
                )

                sp_h = self.speech_depth_in(h_last)
                sp_acc = be.zeros((B_cur, cfg.speech_channels), "bf16")

                def _speech_rvq_step(cb_idx: int, state_pair):
                    cur_s, acc_s = state_pair
                    logits_s = self.speech_depth_logits(cur_s)
                    cid = be.device_gumbel_sample(
                        logits_s, seeds, temperature=0.0, step_salt=100 + cb_idx
                    )
                    emb_s = self.speech_cb_embed(cid)
                    return (cur_s + emb_s, acc_s + emb_s)

                _, sp_acoustic = be.fixed_loop(
                    cfg.num_speech_codebooks, (sp_h, sp_acc), _speech_rvq_step
                )
                voc_in = be.reshape(sp_acoustic, (B_cur, 1, cfg.speech_channels))
                speech_out = self.speech_vocoder.forward_with_pool(
                    voc_in, v_pool, v_slots, v_lens
                )
                return act_toks, traj_out, speech_out

            return _kernel, stateful

        act_tokens, traj, speech_wav = ctx.run_compiled_stage(
            "hybrid_action_whole_stage",
            _build_whole_action_stage,
            x,
            ws_dev,
            tobs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            tnow_dev,
            rec_lens_dev,
            last_flat_idx,
            rng_seeds,
            v_slots_dev,
            v_lens_dev,
            *rec_slots_list,
        )

        for b_idx in active_batches:
            ctx.emit(self.out_discrete, b_idx, act_tokens[b_idx], num_tokens=1, duration_ms=0.0)
            ctx.emit(
                self.out_continuous,
                b_idx,
                traj[b_idx],
                num_tokens=cfg.horizon_steps,
                duration_ms=cfg.chunk_duration_ms,
            )
            ctx.emit(
                self.out_speech,
                b_idx,
                speech_wav[b_idx],
                num_tokens=1,
                duration_ms=cfg.chunk_duration_ms,
            )
        return (act_tokens, traj, speech_wav)
