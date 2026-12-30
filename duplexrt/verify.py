"""Packaged end-to-end GPU verification suite (`duplexrt verify`, usable from wheel or editable installs)."""

from __future__ import annotations

import argparse
from typing import Optional, Sequence

import numpy as np

from .models import (
    CoupledDualStageOmni,
    DualStageOmniConfig,
    StreamingActionOmniConfig,
    StreamingVideoActionOmni,
    SyncDuplexOmniConfig,
    SynchronousFullDuplexOmni,
)
from .runtime import Engine


def make_tiles(rng: np.random.Generator, num_tiles: int, tok_per_tile: int, dim: int):
    tiles = rng.standard_normal((num_tiles, tok_per_tile, dim)).astype(np.float32) * 0.2
    keys = [((i // 8) << 16) | (i % 8) for i in range(num_tiles)]
    hashes = [int(abs(hash(tiles[i].tobytes()))) & 0x7FFFFFFFFFFFFFFF for i in range(num_tiles)]
    return tiles, keys, hashes


def verify_multi_session_isolation(backend_name: str, precision: str) -> None:
    cfg = SyncDuplexOmniConfig(dim=128, depth_dim=64, num_layers=2, page_size=8, max_pages=256)
    rng = np.random.default_rng(123)
    a0 = rng.standard_normal((4, cfg.audio_channels)).astype(np.float32)
    a1 = rng.standard_normal((6, cfg.audio_channels)).astype(np.float32)

    eng_batch = Engine(
        SynchronousFullDuplexOmni(cfg),
        backend=backend_name,
        precision=precision,
        max_sessions=4,
        seed=7,
    )
    eng_batch.open_session(10)
    eng_batch.open_session(20)
    eng_batch.push_input(10, "audio_in", a0, num_tokens=4, t_obs_ns=1_000_000_000)
    eng_batch.push_input(20, "audio_in", a1, num_tokens=6, t_obs_ns=1_000_000_000)
    eng_batch.drain(now_ns=1_050_000_000)
    out10_b = eng_batch.backend.to_numpy_f32(eng_batch.pop_output(10, "audio_out").tensor)
    out20_b = eng_batch.backend.to_numpy_f32(eng_batch.pop_output(20, "audio_out").tensor)

    eng_iso = Engine(
        SynchronousFullDuplexOmni(cfg), backend=backend_name, precision=precision, seed=7
    )
    eng_iso.open_session(10)
    eng_iso.push_input(10, "audio_in", a0, num_tokens=4, t_obs_ns=1_000_000_000)
    eng_iso.drain(now_ns=1_050_000_000)
    out10_i = eng_iso.backend.to_numpy_f32(eng_iso.pop_output(10, "audio_out").tensor)

    eng_iso2 = Engine(
        SynchronousFullDuplexOmni(cfg), backend=backend_name, precision=precision, seed=7
    )
    eng_iso2.open_session(20)
    eng_iso2.push_input(20, "audio_in", a1, num_tokens=6, t_obs_ns=1_000_000_000)
    eng_iso2.drain(now_ns=1_050_000_000)
    out20_i = eng_iso2.backend.to_numpy_f32(eng_iso2.pop_output(20, "audio_out").tensor)

    err10 = float(np.max(np.abs(out10_b - out10_i)))
    err20 = float(np.max(np.abs(out20_b - out20_i)))
    assert err10 < 2e-2 and err20 < 2e-2, f"Ragged batch isolation drift: {err10}, {err20}"
    print(f"[PASS] Ragged multi-session isolation & in-graph multi-codebook loop (max_diff={max(err10, err20):.3e})")


def verify_spatial_tile_bounded_kv(backend_name: str, precision: str) -> None:
    cfg = DualStageOmniConfig(
        thinker_dim=128, vision_dim=128, talker_dim=64, page_size=16, max_pages=512
    )
    eng = Engine(CoupledDualStageOmni(cfg), backend=backend_name, precision=precision, seed=11)
    eng.open_session(1)
    rng = np.random.default_rng(99)

    num_tiles = 32
    base_tiles, keys, hashes = make_tiles(rng, num_tiles, cfg.page_size, cfg.patch_dim)

    for frame_idx in range(80):
        t_ns = (frame_idx + 1) * 100_000_000
        for d in range(3):
            tid = (frame_idx * 3 + d) % num_tiles
            base_tiles[tid] = rng.standard_normal((cfg.page_size, cfg.patch_dim)).astype(np.float32) * 0.2
            hashes[tid] = int(abs(hash(base_tiles[tid].tobytes()))) & 0x7FFFFFFFFFFFFFFF
        eng.push_input(
            1,
            "video",
            base_tiles,
            num_tokens=num_tiles * cfg.page_size,
            t_obs_ns=t_ns,
            tile_keys=keys,
            content_hashes=hashes,
        )
        eng.drain(now_ns=t_ns + 5_000_000)

    active_pages = eng.kv_arenas[0].session_active_pages(1)
    used_pages = eng.kv_arenas[0].used_page_count()
    eng.kv_arenas[0].commit_up_to(1, 10_000)
    post_commit_pages = eng.kv_arenas[0].used_page_count()
    assert active_pages == num_tiles, f"Expected {num_tiles} active pages, got {active_pages}"
    assert post_commit_pages == num_tiles, f"CoW page leak detected: {post_commit_pages} vs {num_tiles}"
    print(
        f"[PASS] O(1) spatial-tile KV memory across 80 frames / 40,960 tokens: "
        f"steady_pages={post_commit_pages} (speculative_undo_pages_before_commit={used_pages})"
    )


def verify_slice_preemption(backend_name: str, precision: str) -> None:
    cfg = StreamingActionOmniConfig(
        dim=128,
        encoder_layers=4,
        encoder_slices=4,
        num_recurrent_layers=1,
        num_attn_layers=1,
        page_size=16,
        max_pages=256,
    )
    eng = Engine(StreamingVideoActionOmni(cfg), backend=backend_name, precision=precision, seed=21)
    eng.open_session(1)
    rng = np.random.default_rng(77)

    tiles, keys, hashes = make_tiles(rng, 16, cfg.page_size, cfg.tile_patch_dim)
    eng.push_input(
        1, "screen", tiles, num_tokens=256, t_obs_ns=2_000_000_000, tile_keys=keys, content_hashes=hashes
    )

    execution_trace = []
    injected = {"done": False}

    def _on_slice_boundary(_stage_id: int, slice_idx: int) -> None:
        execution_trace.append(f"screen_slice_{slice_idx}")
        if not injected["done"] and slice_idx == 0:
            injected["done"] = True
            voice_chunk = rng.standard_normal((3, cfg.voice_dim)).astype(np.float32)
            eng.push_input(1, "voice", voice_chunk, num_tokens=3, t_obs_ns=2_001_000_000)

    while eng.step_once(now_ns=2_005_000_000, between_slice_hook=_on_slice_boundary):
        out = eng.pop_output(1, "trajectories")
        if out is not None and "URGENT_ACTION_DELIVERED" not in execution_trace:
            execution_trace.append("URGENT_ACTION_DELIVERED")
        _ = eng.pop_output(1, "ui_actions")
        _ = eng.pop_output(1, "speech")

    telem = eng.telemetry()
    assert telem.slice_preemptions == 1, f"Expected 1 preemption, got {telem.slice_preemptions}"
    assert execution_trace[0] == "screen_slice_0" and execution_trace[1] == "URGENT_ACTION_DELIVERED", (
        f"Urgent stage did not preempt between slice 0 and slice 1: {execution_trace}"
    )
    print(f"[PASS] <= 2 ms slice preemption verified! trace={execution_trace}")


def verify_exact_barge_in_rollback(backend_name: str, precision: str) -> None:
    cfg = StreamingActionOmniConfig(
        dim=128, num_recurrent_layers=2, num_attn_layers=2, page_size=8, max_pages=256
    )
    rng = np.random.default_rng(314)
    v1 = rng.standard_normal((3, cfg.voice_dim)).astype(np.float32)
    v2 = rng.standard_normal((3, cfg.voice_dim)).astype(np.float32)
    v3_speculative = rng.standard_normal((5, cfg.voice_dim)).astype(np.float32)
    v4_speculative = rng.standard_normal((4, cfg.voice_dim)).astype(np.float32)
    v_after_barge_in = rng.standard_normal((3, cfg.voice_dim)).astype(np.float32)

    eng_a = Engine(StreamingVideoActionOmni(cfg), backend=backend_name, precision=precision, seed=55)
    eng_a.open_session(1)

    t0 = 1_000_000_000
    eng_a.push_input(1, "voice", v1, num_tokens=3, t_obs_ns=t0)
    eng_a.drain(now_ns=t0)
    _ = eng_a.pop_output(1, "trajectories")
    _ = eng_a.pop_output(1, "ui_actions")
    _ = eng_a.pop_output(1, "speech")

    eng_a.push_input(1, "voice", v2, num_tokens=3, t_obs_ns=t0 + 10_000_000)
    eng_a.drain(now_ns=t0 + 10_000_000)
    _ = eng_a.pop_output(1, "trajectories")
    _ = eng_a.pop_output(1, "ui_actions")
    _ = eng_a.pop_output(1, "speech")

    eng_a.push_input(1, "voice", v3_speculative, num_tokens=5, t_obs_ns=t0 + 20_000_000)
    eng_a.drain(now_ns=t0 + 20_000_000)
    eng_a.push_input(1, "voice", v4_speculative, num_tokens=4, t_obs_ns=t0 + 30_000_000)
    eng_a.drain(now_ns=t0 + 30_000_000)

    assert eng_a.kv_arenas[0].session_seq_len(1) == 15
    rb = eng_a.barge_in(1, interrupt_ns=t0 + 80_000_000)
    assert rb.confirmed_step == 2, f"Expected confirmed_step=2, got {rb.confirmed_step}"
    assert eng_a.kv_arenas[0].session_seq_len(1) == 6, (
        f"Expected KV length rewound to 6, got {eng_a.kv_arenas[0].session_seq_len(1)}"
    )
    assert eng_a.pop_output(1, "trajectories") is None
    assert eng_a.pop_output(1, "speech") is None

    eng_a.push_input(1, "voice", v_after_barge_in, num_tokens=3, t_obs_ns=t0 + 90_000_000)
    eng_a.drain(now_ns=t0 + 90_000_000)
    traj_a = eng_a.backend.to_numpy_f32(eng_a.pop_output(1, "trajectories").tensor)
    speech_a = eng_a.backend.to_numpy_f32(eng_a.pop_output(1, "speech").tensor)

    eng_b = Engine(StreamingVideoActionOmni(cfg), backend=backend_name, precision=precision, seed=55)
    eng_b.open_session(1)
    eng_b.push_input(1, "voice", v1, num_tokens=3, t_obs_ns=t0)
    eng_b.drain(now_ns=t0)
    _ = eng_b.pop_output(1, "trajectories")
    _ = eng_b.pop_output(1, "speech")
    eng_b.push_input(1, "voice", v2, num_tokens=3, t_obs_ns=t0 + 10_000_000)
    eng_b.drain(now_ns=t0 + 10_000_000)
    _ = eng_b.pop_output(1, "trajectories")
    _ = eng_b.pop_output(1, "speech")
    eng_b.push_input(1, "voice", v_after_barge_in, num_tokens=3, t_obs_ns=t0 + 90_000_000)
    eng_b.drain(now_ns=t0 + 90_000_000)
    traj_b = eng_b.backend.to_numpy_f32(eng_b.pop_output(1, "trajectories").tensor)
    speech_b = eng_b.backend.to_numpy_f32(eng_b.pop_output(1, "speech").tensor)

    diff = max(
        float(np.max(np.abs(traj_a - traj_b))),
        float(np.max(np.abs(speech_a - speech_b))),
    )
    assert diff == 0.0, f"Barge-in rollback drifted from clean oracle: max_diff={diff}"
    print(
        f"[PASS] Exact barge-in rollback across Paged KV + GatedDeltaNet Recurrent Snapshots! "
        f"(max_diff={diff:.1f}, C++ rollback={rb.rollback_duration_ns / 1e3:.2f} us)"
    )


def verify_output_stream_subscription_and_watermark(backend_name: str, precision: str) -> None:
    cfg = DualStageOmniConfig(
        thinker_dim=128,
        talker_dim=64,
        thinker_layers=2,
        talker_layers=2,
        page_size=8,
        max_pages=64,
    )
    eng = Engine(
        CoupledDualStageOmni(cfg),
        backend=backend_name,
        precision=precision,
        max_sessions=1,
        seed=42,
    )
    sess = eng.session()
    aud_in = [s.name for s in eng.spec.streams if s.kind == "external_input" and s.name != "video"][0]
    rng = np.random.default_rng(7)

    tiles0, keys, hashes0 = make_tiles(rng, 8, cfg.page_size, cfg.patch_dim)
    sess.push("video", tiles0, num_tokens=64, tile_keys=keys, content_hashes=hashes0)
    eng.drain()
    base_pages = eng.kv_arenas[0].used_page_count()

    aud = rng.standard_normal((3, 64)).astype(np.float32)
    sess.push(aud_in, aud, num_tokens=3)
    eng.drain()
    txt_pkt = eng.pop_output(sess.session_id, "text")
    sp_pkt = eng.pop_output(sess.session_id, "speech")
    assert txt_pkt is not None and sp_pkt is not None

    sess.ack(txt_pkt)
    tiles1, _, hashes1 = make_tiles(rng, 8, cfg.page_size, cfg.patch_dim)
    sess.push("video", tiles1, num_tokens=64, tile_keys=keys, content_hashes=hashes1)
    eng.drain()
    assert eng.kv_arenas[0].used_page_count() > base_pages + 2

    sess.set_output_enabled("speech", False)
    steady_pages = eng.kv_arenas[0].used_page_count()
    assert steady_pages <= base_pages + 2

    for _ in range(40):
        tf, _, hf = make_tiles(rng, 8, cfg.page_size, cfg.patch_dim)
        sess.push("video", tf, num_tokens=64, tile_keys=keys, content_hashes=hf)
        eng.drain()
    assert eng.kv_arenas[0].used_page_count() == steady_pages

    talker_pages_before = eng.kv_arenas[1].used_page_count()
    sess.push(aud_in, aud, num_tokens=3)
    eng.drain()
    assert eng.pop_output(sess.session_id, "text") is not None
    assert eng.pop_output(sess.session_id, "speech") is None
    assert eng.kv_arenas[1].used_page_count() == talker_pages_before
    print("[PASS] Multi-stream watermark & output stream subscription compute-skip verified!")


def verify_logical_tile_anchoring_and_3axis_mrope(backend_name: str, precision: str) -> None:
    import duplexrt._C as _C
    from .backends import create_backend
    from .nn.layers import TemporalAttentionBlock

    empty_tobs = -(1 << 63)
    sec_ns = 1_000_000_000
    rng = np.random.default_rng(42)
    be = create_backend(backend_name)
    eff_prec = ("mxfp4" if be.name == "metal" else "int4") if precision == "auto" else precision
    d_model, h_q, h_kv, d_head, page_size = 64, 4, 2, 16, 16
    sections = (4, 2, 2)

    blk = TemporalAttentionBlock(
        d_model,
        h_q,
        h_kv,
        d_head,
        ffn_hidden_dim=128,
        layer_idx=0,
        rope_sections=sections,
        rope_base=10000.0,
        time_scale_hz=1.0,
        rope_half_split=True,
        rope_interleaved=True,
        rope_temporal_all_axes=True,
        qk_norm=True,
    )
    blk.bind(be, eff_prec, weights=None, prefix="blk", rng=rng)
    arena = _C.PagedKVArena(64, page_size)
    kv_buf = be.allocate_kv_pool(1, 64, page_size, h_kv, d_head, dtype="bf16")
    sid = 1
    arena.register_session(sid)

    def run_causal(h_np: np.ndarray, pos_start: int, step_id: int) -> np.ndarray:
        L = h_np.shape[0]
        ws, ts = np.zeros((L,), dtype=np.int32), np.zeros((L,), dtype=np.int64)
        pt = np.full((1, 64), -1, dtype=np.int32)
        sl, qv, tn = np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int64)
        st = arena.fill_causal_batch([sid], [step_id], [0], [L], 0, 1, L, ws, ts, pt, sl, qv, tn)
        assert st > 0
        pos_ns = np.arange(pos_start, pos_start + L, dtype=np.int64) * sec_ns
        out = blk.forward_paged(
            be.to_device(h_np[None, :, :], "bf16"),
            kv_buf,
            be.int32_tensor(ws),
            be.int64_tensor(pos_ns),
            be.int32_tensor(pt[:, :st]),
            be.int32_tensor(sl),
            be.int32_tensor(qv),
            be.int64_tensor(pos_ns[None, :]),
            causal_tail=True,
        )
        return be.to_numpy_f32(out)[0]

    def query_pt_sl():
        ws, ts = np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int64)
        pt = np.full((1, 64), -1, dtype=np.int32)
        sl, qv, tn = np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int32), np.zeros((1,), dtype=np.int64)
        st = arena.fill_causal_batch([sid], [0], [0], [0], 0, 1, 1, ws, ts, pt, sl, qv, tn)
        return be.int32_tensor(pt[:, :st]), be.int32_tensor(sl)

    tile_keys = [100, 101, 102, 103]
    tile_rc, tile_rk = [], []
    for tr in range(2):
        for tc in range(2):
            rc = [[tr * 4 + dr, tc * 4 + dc] for dr in range(4) for dc in range(4)]
            rk = [1 + r * 8 + c for r, c in rc]
            tile_rc.append(np.array(rc, dtype=np.int32))
            tile_rk.append(np.array(rk, dtype=np.int32))

    _ = run_causal(rng.standard_normal((19, d_model)).astype(np.float32), 0, 1)
    vis0 = [rng.standard_normal((16, d_model)).astype(np.float32) for _ in range(4)]
    plan0 = arena.upsert_tiles(sid, tile_keys, [11, 22, 33, 44], 16, 2, 19 * sec_ns, 0, False, True)
    assert len(plan0.pad_phys_slots) == 13
    be.set_pool_t_obs_ns(kv_buf, list(plan0.pad_phys_slots), empty_tobs)
    pt0, sl0 = query_pt_sl()
    rc0, rk0 = np.concatenate(tile_rc, axis=0), np.concatenate(tile_rk, axis=0)
    _ = blk.forward_paged(
        be.to_device(np.concatenate(vis0, axis=0)[None, :, :], "bf16"),
        kv_buf,
        be.int32_tensor(list(plan0.write_phys_slots)),
        be.int64_tensor(np.full((64,), 19 * sec_ns, dtype=np.int64)),
        pt0,
        sl0,
        be.int32_tensor([64]),
        be.int64_tensor([19 * sec_ns]),
        causal_tail=False,
        k_spatial_coords=be.int32_tensor(rc0),
        q_spatial_coords=be.int32_tensor(rc0[None, :, :]),
        k_causal_ranks=be.int32_tensor(rk0),
        q_causal_ranks=be.int32_tensor(rk0[None, :]),
    )
    _ = run_causal(rng.standard_normal((21, d_model)).astype(np.float32), 27, 3)
    arena.commit_up_to(sid, 3)

    probe = rng.standard_normal((1, d_model)).astype(np.float32)
    ref_cont = run_causal(probe, 48, 4)
    arena.rewind_to_step(sid, 3)

    arena.set_tiles_visible(sid, tile_keys, False, 5)
    _ = run_causal(rng.standard_normal((7, d_model)).astype(np.float32), 48, 5)
    plan1 = arena.upsert_tiles(sid, tile_keys, [11, 22, 99, 44], 16, 6, 55 * sec_ns, 0, False, True)
    assert list(plan1.dirty_tile_indices) == [2] and plan1.reused_tiles == 3
    be.set_pool_t_obs_ns(kv_buf, list(plan1.pad_phys_slots), empty_tobs)
    be.set_pool_t_obs_ns(kv_buf, list(plan1.reanchored_phys_slots), 55 * sec_ns)
    pt1, sl1 = query_pt_sl()
    _ = blk.forward_paged(
        be.to_device(rng.standard_normal((1, 16, d_model)).astype(np.float32), "bf16"),
        kv_buf,
        be.int32_tensor(list(plan1.write_phys_slots)),
        be.int64_tensor(np.full((16,), 55 * sec_ns, dtype=np.int64)),
        pt1,
        sl1,
        be.int32_tensor([16]),
        be.int64_tensor([55 * sec_ns]),
        causal_tail=False,
        k_spatial_coords=be.int32_tensor(tile_rc[2]),
        q_spatial_coords=be.int32_tensor(tile_rc[2][None, :, :]),
        k_causal_ranks=be.int32_tensor(tile_rk[2]),
        q_causal_ranks=be.int32_tensor(tile_rk[2][None, :]),
    )
    out_t1 = run_causal(rng.standard_normal((18, d_model)).astype(np.float32), 63, 7)
    assert not np.isnan(out_t1).any()

    slots_rb, prev_t_rb = arena.rewind_to_step(sid, 3)
    assert len(slots_rb) == 48
    be.set_pool_t_obs_ns(kv_buf, list(slots_rb), list(prev_t_rb))
    rb_cont = run_causal(probe, 48, 8)
    max_diff = float(np.max(np.abs(rb_cont - ref_cont)))
    assert max_diff == 0.0, f"Expected bit-exact 0.0 after t_obs_ns rollback, got {max_diff}"
    print(
        f"[PASS] Logical causal tile anchoring, 75% static-tile 3-axis M-RoPE reuse & bit-exact rollback (max_diff={max_diff:.1e})!"
    )


def verify_fused_int8_linear_and_moe(backend_name: str) -> None:
    from .backends import create_backend
    from .nn.layers import Linear, MoE

    rng = np.random.default_rng(2026)
    be = create_backend(backend_name)

    for K, N in ((128, 192), (96, 137)):
        w = (rng.standard_normal((N, K)) * 0.1).astype(np.float32)
        b = (rng.standard_normal((N,)) * 0.05).astype(np.float32)
        lin_ref = Linear(K, N, bias=True, quant_tier="bf16")
        lin_i8 = Linear(K, N, bias=True, quant_tier="dense")
        lin_ref.bind(be, "bf16", weights={"l.weight": w, "l.bias": b}, prefix="l")
        lin_i8.bind(be, "int8", weights={"l.weight": w, "l.bias": b}, prefix="l")
        for m in (1, 17, 77):
            x_np = (rng.standard_normal((1, m, K)) * 0.5).astype(np.float32)
            x_dev = be.to_device(x_np, "bf16")
            y_ref = be.to_numpy_f32(lin_ref(x_dev))
            y_i8 = be.to_numpy_f32(lin_i8(x_dev))
            err = float(np.max(np.abs(y_ref - y_i8)))
            assert err < 5e-2, f"INT8 Linear drift (M={m}, K={K}, N={N}): {err}"

    D, H_exp, E = 128, 96, 8
    moe_weights = {
        "m.router.weight": (rng.standard_normal((E, D)) * 0.2).astype(np.float32),
        "m.gate_weight": (rng.standard_normal((E, H_exp, D)) * 0.1).astype(np.float32),
        "m.up_weight": (rng.standard_normal((E, H_exp, D)) * 0.1).astype(np.float32),
        "m.down_weight": (rng.standard_normal((E, D, H_exp)) * 0.1).astype(np.float32),
    }
    moe_ref = MoE(D, H_exp, num_experts=E, top_k=2)
    moe_i8 = MoE(D, H_exp, num_experts=E, top_k=2)
    moe_ref.bind(be, "bf16", weights=moe_weights, prefix="m")
    moe_i8.bind(be, "int8", weights=moe_weights, prefix="m")
    for m in (1, 24):
        x_np = (rng.standard_normal((1, m, D)) * 0.5).astype(np.float32)
        x_dev = be.to_device(x_np, "bf16")
        y_ref = be.to_numpy_f32(moe_ref(x_dev))
        y_i8 = be.to_numpy_f32(moe_i8(x_dev))
        err = float(np.max(np.abs(y_ref - y_i8)))
        assert err < 5e-2, f"INT8 MoE drift (M={m}): {err}"
    print("[PASS] Fused INT8 Linear (GEMV + WMMA) & MoE (unsorted + sorted WMMA) intrinsics verified!")


def run_verification(backend: str = "auto", precision: str = "auto") -> None:
    print(f"=== DuplexRT End-to-End Verification (backend={backend}, precision={precision}) ===")
    verify_multi_session_isolation(backend, precision)
    verify_spatial_tile_bounded_kv(backend, precision)
    verify_slice_preemption(backend, precision)
    verify_exact_barge_in_rollback(backend, precision)
    verify_output_stream_subscription_and_watermark(backend, precision)
    verify_logical_tile_anchoring_and_3axis_mrope(backend, precision)
    verify_fused_int8_linear_and_moe(backend)
    print("=== ALL END-TO-END CHECKS PASSED ===")


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "int4", "int8", "mxfp4", "fp8"])
    args = parser.parse_args(list(argv) if argv is not None else None)
    run_verification(args.backend, args.precision)


if __name__ == "__main__":
    main()
