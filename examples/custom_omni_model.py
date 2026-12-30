"""Defining a custom multi-stage streaming OmniModel in DuplexRT.

Configures via `OmniModel.configure(spec: SessionSpec)`:
  1. A `latest`-mode camera input stream processed by a 2-slice preemptible spatial-tile encoder
     writing changed tiles in place into `spec.paged_kv(...)`.
  2. A `lossless` command input stream driving an urgent hybrid decoder (`GatedDeltaRecurrentBlock`
     using `spec.recurrent_state(...)` + `TemporalAttentionBlock` using `spec.paged_kv(...)`) that
     preempts in-flight camera slices at `<= 2 ms` boundaries and rewinds cleanly on `barge_in()`.
"""

from __future__ import annotations

from typing import Any, List
import numpy as np

import duplexrt as drt
from duplexrt.nn import GatedDeltaRecurrentBlock, Linear, RMSNorm, TemporalAttentionBlock


class CompactHybridSensorActionModel(drt.OmniModel):
    def __init__(self, dim: int = 128, page_size: int = 16) -> None:
        super().__init__()
        self.dim = dim
        self.page_size = page_size
        self.patch_proj = Linear(dim, dim, quant_tier="bf16")
        self.recurrent_block = GatedDeltaRecurrentBlock(
            dim=dim, num_heads=4, head_dim=32, ffn_hidden_dim=256
        )
        self.attn_block = TemporalAttentionBlock(
            dim=dim,
            num_q_heads=4,
            num_kv_heads=2,
            head_dim=32,
            ffn_hidden_dim=256,
            layer_idx=0,
        )
        self.norm = RMSNorm(dim)
        self.action_head = Linear(dim, 8, quant_tier="bf16")
        self.trace: List[str] = []

    def configure(self, spec: drt.SessionSpec) -> None:
        self.in_camera = spec.input_stream("camera", mode="latest")
        self.in_cmd = spec.input_stream("command", mode="lossless")
        self.out_action = spec.output_stream("action", behavior="continuous", deadline_ms=20.0)

        self.kv = spec.paged_kv(
            "sensor_kv", num_layers=1, num_kv_heads=2, head_dim=32, page_size=self.page_size, max_pages=256
        )
        self.ssm = spec.recurrent_state("cmd_ssm", slot_shape=(4, 32, 32), ring_capacity=16)

        spec.add_stage(
            "camera_tile_encoder",
            inputs=[self.in_camera],
            outputs=[],
            fn_or_slices=[self._cam_slice_0, self._cam_slice_1],
            urgent=False,
            batch_buckets=[1],
        )
        spec.add_stage(
            "urgent_action_decoder",
            inputs=[self.in_cmd],
            outputs=[self.out_action],
            fn_or_slices=self._decode_action,
            urgent=True,
            preemption_slack_ms=25.0,
            batch_buckets=[1],
        )

    def _cam_slice_0(self, ctx: drt.StageExecutionContext, _carry: Any) -> Any:
        self.trace.append("cam_slice_0")
        items = []
        for b_idx, tiles_dev, pkt in ctx.stream_inputs(self.in_camera):
            plan = ctx.plan_spatial_tiles(self.kv, b_idx, pkt, tokens_per_tile=self.page_size)
            dirty = list(plan.dirty_tile_indices)
            if dirty:
                sel = ctx.backend.embedding(tiles_dev, ctx.backend.int32_tensor(dirty))
                items.append((self.patch_proj(sel), list(plan.write_phys_slots), int(pkt.lineage.t_obs_ns)))
        return items

    def _cam_slice_1(self, ctx: drt.StageExecutionContext, carry: Any) -> Any:
        self.trace.append("cam_slice_1")
        for h_dirty, phys_slots, t_obs_ns in carry or ():
            _, k_d, v_d = self.attn_block.project_kv(h_dirty)
            n_tok = len(phys_slots)
            ctx.write_spatial_tile_kv(
                self.kv,
                0,
                ctx.backend.reshape(k_d, (n_tok, 2, 32)),
                ctx.backend.reshape(v_d, (n_tok, 2, 32)),
                phys_slots,
                t_obs_ns,
            )
        return None

    def _decode_action(self, ctx: drt.StageExecutionContext, _carry: Any) -> Any:
        self.trace.append("urgent_action")
        be = ctx.backend
        _, cmd_dev, _ = ctx.stream_inputs(self.in_cmd)[0]
        x = be.reshape(cmd_dev, (1, 1, self.dim))
        ssm_pool, ssm_slots, ssm_lens = ctx.recurrent_slots_and_lens(self.ssm, [1])
        x = self.recurrent_block.forward_with_pool(x, ssm_pool, ssm_slots, ssm_lens)
        ws, tobs, pt, seql, qval, tnow = ctx.prepare_causal_kv_metadata(self.kv, 1, [1])
        x = self.attn_block.forward_paged(x, ctx.engine.kv_buffers[self.kv.arena_idx], ws, tobs, pt, seql, qval, tnow)
        act = self.action_head(self.norm(be.reshape(x, (1, self.dim))))
        ctx.emit(self.out_action, 0, act, num_tokens=1, duration_ms=20.0)
        return act


def main() -> None:
    rng = np.random.default_rng(42)
    model = CompactHybridSensorActionModel()
    engine = drt.Engine(model, backend="auto", precision="auto")

    with engine.live_session() as sess:
        tiles = rng.standard_normal((4, 16, 128)).astype(np.float32)
        cmd_a = rng.standard_normal((1, 128)).astype(np.float32)
        cmd_b = rng.standard_normal((1, 128)).astype(np.float32)

        # Push 4 spatial tiles; execute slice 0, then inject an urgent command to trigger slice preemption
        sess.push("camera", tiles, num_tokens=64, tile_keys=[1, 2, 3, 4], content_hashes=[11, 22, 33, 44])
        engine.step_once()
        sess.push("command", cmd_a, num_tokens=1)
        engine.drain()
        pkt1 = sess.pop("action")
        assert pkt1 is not None
        sess.ack("action", played_until_ns=pkt1.playout_end_ns)
        print(f"[Preemption Trace] {model.trace} (urgent_action preempted between cam_slice_0 and cam_slice_1)")

        # Speculative unacknowledged command followed by atomic barge-in rollback
        sess.push("command", cmd_a, num_tokens=1)
        engine.drain()
        plan = sess.barge_in()
        sess.push("command", cmd_b, num_tokens=1)
        engine.drain()
        pkt2 = sess.pop("action")
        assert pkt2 is not None
        print(
            f"[Hybrid Rollback] Rewound KV + SSM in {plan.rollback_duration_ns / 1e3:.2f} us -> "
            f"action vector norm={float(np.linalg.norm(engine.backend.to_numpy_f32(pkt2.tensor))):.4f}"
        )


if __name__ == "__main__":
    main()
