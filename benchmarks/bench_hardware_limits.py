"""End-to-End Pretrained Checkpoint Benchmark for Multimodal Prefill, Incremental Video Updates,
Single-Token Decode, Visual KV Stability, Barge-In State Rollback, and Spatial Grounding.

Evaluates pretrained Omni checkpoints (`Qwen/Qwen3-Omni-30B-A3B-Instruct`,
`Qwen/Qwen2.5-Omni-3B`, etc.) across Apple Silicon Metal and NVIDIA CUDA:
  1. Multimodal Full-Frame Prefill TTFT (`cold_ttft_ms` and `warm_ttft_ms` to first token).
  2. Incremental Visual Delta (`~8%` dirty tiles) + `<tool_response>` Turn TTFT & Turn Latency.
  3. Single-Token (`L = 1`) Autoregressive Decode Speed (`ms/tok` and `tok/s`), both text-only
     and with concurrent streaming 24 kHz speech synthesis enabled.
  4. `0.00 MB/min` Visual KV Stability across continuous multi-frame updates.
  5. Microsecond `barge_in` Rollback Latency & Bit-Exact Post-Rollback Token Consistency.
  6. 2D Spatial Coordinate Grounding Accuracy & Precision Agreement (`bf16` vs `mxfp4`/`fp8`/`int4`).
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import duplexrt as drt
from benchmarks.bench_multiframe_causal_and_decode import (
    assert_gpu_idle_from_peers,
    make_synthetic_grid_sequence,
    parse_click_xy,
)


def measure_prefill_and_delta_ttft(
    engine: drt.Engine,
    frames: Sequence[Dict[str, Any]],
    *,
    instruction: str,
) -> Dict[str, Any]:
    """Measures cold/warm full-frame prefill TTFT and incremental delta-tile + tool-response TTFT."""
    tool_eos_id = getattr(engine.model.cfg, "tool_call_eos_id", 151658)

    # 1. Cold full-frame prefill TTFT (includes first-run kernel/graph compilation)
    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)
        t0 = time.perf_counter()
        sess.push("video", frames[0]["rgb"])
        sess.push("text", instruction)
        cold_ttft_ms = 0.0
        last_pkt = None
        for pkt in sess.stream(max_new_tokens=20):
            if pkt.stream_name != "text":
                continue
            if cold_ttft_ms == 0.0:
                cold_ttft_ms = (time.perf_counter() - t0) * 1000.0
            last_pkt = pkt
            if pkt.token_id == tool_eos_id:
                break
        if last_pkt is not None:
            sess.ack(last_pkt)

    # 2. Warm full-frame prefill TTFT + 5 incremental delta-tile (<10% dirty tiles) tool-response turns
    warm_ttfts: List[float] = []
    for trial in range(2):
        with engine.session() as sess:
            if "speech" in sess.live_session.output_streams:
                sess.set_output_enabled("speech", False)
            t0 = time.perf_counter()
            sess.push("video", frames[trial % 2]["rgb"])
            sess.push("text", instruction)
            last_pkt = None
            got_first = False
            for pkt in sess.stream(max_new_tokens=20):
                if pkt.stream_name != "text":
                    continue
                if not got_first:
                    warm_ttfts.append((time.perf_counter() - t0) * 1000.0)
                    got_first = True
                last_pkt = pkt
                if pkt.token_id == tool_eos_id:
                    break
            if last_pkt is not None:
                sess.ack(last_pkt)

    # 3. Continuous 6-step trajectory measuring both TTFT and full turn time + spatial grounding accuracy
    delta_ttfts: List[float] = []
    delta_turn_ms: List[float] = []
    steps_out: List[Dict[str, Any]] = []
    hits = 0

    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)

        for idx, item in enumerate(frames):
            t0 = time.perf_counter()
            sess.push("video", item["rgb"])
            if idx == 0:
                sess.push("text", instruction)
            else:
                sess.push_tool_response("Executed.")

            chunks: List[str] = []
            last_pkt = None
            tok_count = 0
            ttft_ms = 0.0
            for pkt in sess.stream(max_new_tokens=32):
                if pkt.stream_name != "text":
                    continue
                if tok_count == 0:
                    ttft_ms = (time.perf_counter() - t0) * 1000.0
                tok_count += 1
                last_pkt = pkt
                if pkt.text:
                    chunks.append(pkt.text)
                if pkt.token_id == tool_eos_id or "".join(chunks).endswith("</tool_call>"):
                    break
            if last_pkt is not None:
                sess.ack(last_pkt)
            turn_ms = (time.perf_counter() - t0) * 1000.0
            if idx >= 1:
                delta_ttfts.append(ttft_ms)
                delta_turn_ms.append(turn_ms)

            raw = "".join(chunks).strip()
            pred = parse_click_xy(raw)
            bx0, by0, bx1, by1 = item["norm_box"]
            cx, cy = item["norm_center"]
            hit = (
                pred is not None
                and bx0 <= pred[0] < bx1
                and by0 <= pred[1] < by1
            )
            if hit:
                hits += 1
            err_l2 = (
                float(np.hypot(pred[0] - cx, pred[1] - cy)) if pred is not None else float("nan")
            )
            steps_out.append(
                {
                    "turn": idx + 1,
                    "target_center": [round(cx, 1), round(cy, 1)],
                    "pred_xy": [round(pred[0], 1), round(pred[1], 1)] if pred is not None else None,
                    "hit": bool(hit),
                    "l2_err_norm1000": round(err_l2, 2) if pred is not None else None,
                    "raw_output": raw,
                    "tokens": tok_count,
                    "ttft_ms": round(ttft_ms, 2),
                    "turn_ms": round(turn_ms, 2),
                    "active_kv_pages": int(engine.kv_arenas[0].session_active_pages(sess.session_id)),
                }
            )

    return {
        "cold_full_prefill_ttft_ms": round(cold_ttft_ms, 2),
        "warm_full_prefill_ttft_p50_ms": round(float(np.median(warm_ttfts)), 2),
        "delta_visual_tool_ttft_p50_ms": round(float(np.median(delta_ttfts)), 2),
        "delta_visual_tool_turn_p50_ms": round(float(np.median(delta_turn_ms)), 2),
        "spatial_grounding": {
            "hits": hits,
            "total": len(frames),
            "hit_rate": round(hits / max(1, len(frames)), 4),
            "steps": steps_out,
        },
    }


def measure_decode_speeds(
    engine: drt.Engine,
    frame_rgb: np.ndarray,
    *,
    gen_tokens: int = 48,
) -> Dict[str, Any]:
    """Measures single-token (`L = 1`) decode speed both text-only and with concurrent speech."""
    prompt = (
        "Explain the grid geometry, visual layout, contrast, and coordinates of every quadrant "
        "in detail using complete sentences."
    )
    out: Dict[str, Any] = {}

    # 1. Text-only L=1 decode
    with engine.session() as sess:
        has_speech = "speech" in sess.live_session.output_streams
        if has_speech:
            sess.set_output_enabled("speech", False)
        sess.push("video", frame_rgb)
        sess.push("text", prompt)
        inter_ms: List[float] = []
        t_prev: Optional[float] = None
        tok_seen = 0
        for pkt in sess.stream(max_new_tokens=gen_tokens):
            if pkt.stream_name != "text":
                continue
            now = time.perf_counter()
            if tok_seen >= 2 and t_prev is not None:
                inter_ms.append((now - t_prev) * 1000.0)
            t_prev = now
            tok_seen += 1
            sess.ack(pkt)

    arr = np.asarray(inter_ms, dtype=np.float64)
    p50 = float(np.median(arr)) if arr.size > 0 else 0.0
    mean = float(np.mean(arr)) if arr.size > 0 else 0.0
    out["text_only"] = {
        "sampled_steps": int(arr.size),
        "p50_ms_per_tok": round(p50, 2),
        "mean_ms_per_tok": round(mean, 2),
        "tok_per_s": round(1000.0 / p50, 2) if p50 > 0 else 0.0,
        "active_mem_gb": round(engine.backend.allocated_bytes() / (1024.0**3), 2),
    }

    # 2. Concurrent speech enabled (if model registers a speech output stream)
    with engine.session() as sess:
        has_speech = "speech" in sess.live_session.output_streams
    if has_speech:
        with engine.session() as sess:
            sess.set_output_enabled("speech", True)
            sess.push("video", frame_rgb)
            sess.push("text", "Say hello and confirm the square location briefly.")
            inter_speech_ms: List[float] = []
            t_prev_s: Optional[float] = None
            text_seen = 0
            speech_samples = 0
            for pkt in sess.stream(max_new_tokens=24):
                if pkt.stream_name == "speech":
                    pcm = pkt.audio
                    if pcm is not None:
                        speech_samples += int(pcm.size)
                    sess.ack(pkt)
                    continue
                if pkt.stream_name != "text":
                    continue
                now = time.perf_counter()
                if text_seen >= 2 and t_prev_s is not None:
                    inter_speech_ms.append((now - t_prev_s) * 1000.0)
                t_prev_s = now
                text_seen += 1
                sess.ack(pkt)
        s_arr = np.asarray(inter_speech_ms, dtype=np.float64)
        sp50 = float(np.median(s_arr)) if s_arr.size > 0 else 0.0
        smean = float(np.mean(s_arr)) if s_arr.size > 0 else 0.0
        out["concurrent_speech"] = {
            "sampled_steps": int(s_arr.size),
            "p50_ms_per_tok": round(sp50, 2),
            "mean_ms_per_tok": round(smean, 2),
            "tok_per_s": round(1000.0 / sp50, 2) if sp50 > 0 else 0.0,
            "speech_pcm_samples": speech_samples,
        }

    return out


def measure_visual_kv_stability(
    engine: drt.Engine,
    frames: Sequence[Dict[str, Any]],
    *,
    num_updates: int = 16,
) -> Dict[str, Any]:
    """Verifies O(1) visual KV page count (`0.00 MB/min` visual KV growth) across continuous frames."""
    page_counts: List[int] = []
    kv_bytes_trace: List[int] = []
    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)
        for i in range(num_updates):
            sess.push("video", frames[i % len(frames)]["rgb"])
            sess.step_background(max_slices=32)
            pages = 0
            total_bytes = 0
            for arena, kvh in zip(engine.kv_arenas, engine.spec.kv_handles):
                ap = int(arena.session_active_pages(sess.session_id))
                pages += ap
                total_bytes += (
                    ap * kvh.num_layers * kvh.page_size * kvh.num_kv_heads * kvh.head_dim * 4
                )
            page_counts.append(pages)
            kv_bytes_trace.append(total_bytes)

    # Fit slope across steady-state frames [1..num_updates-1] assuming 10 FPS continuous video
    xs_min = np.arange(1, len(kv_bytes_trace), dtype=np.float64) / (10.0 * 60.0)
    ys_mb = np.asarray(kv_bytes_trace[1:], dtype=np.float64) / (1024.0**2)
    slope_mb_per_min = float(np.polyfit(xs_min, ys_mb, 1)[0]) if len(xs_min) >= 2 else 0.0
    if abs(slope_mb_per_min) < 1e-9:
        slope_mb_per_min = 0.0

    return {
        "frames_pushed": num_updates,
        "visual_kv_pages_trace": page_counts,
        "visual_kv_slope_mb_per_min": round(slope_mb_per_min, 4),
    }


def verify_barge_in_oracle_parity(
    engine: drt.Engine,
    frames: Sequence[Dict[str, Any]],
    *,
    instruction: str,
) -> Dict[str, Any]:
    """Verifies microsecond `barge_in` rollback and exact token-ID parity against a clean oracle."""
    tool_eos_id = getattr(engine.model.cfg, "tool_call_eos_id", 151658)
    follow_up = "Ignore the previous step and click the bright blue square in this updated view."

    # 1. Clean oracle session: Turn 1 (frame 0) -> ack -> Turn 2 (frame 2 + follow_up)
    oracle_tokens: List[int] = []
    oracle_chunks: List[str] = []
    with engine.session() as oracle_sess:
        if "speech" in oracle_sess.live_session.output_streams:
            oracle_sess.set_output_enabled("speech", False)
        oracle_sess.push("video", frames[0]["rgb"])
        oracle_sess.push("text", instruction)
        last1 = None
        for pkt in oracle_sess.stream(max_new_tokens=24):
            if pkt.stream_name == "text":
                last1 = pkt
                if pkt.token_id == tool_eos_id:
                    break
        assert last1 is not None
        oracle_sess.ack(last1)

        oracle_sess.push("video", frames[2]["rgb"])
        oracle_sess.push("text", follow_up)
        last2 = None
        for pkt in oracle_sess.stream(max_new_tokens=24):
            if pkt.stream_name == "text":
                oracle_tokens.append(int(pkt.token_id))
                if pkt.text:
                    oracle_chunks.append(pkt.text)
                last2 = pkt
                if pkt.token_id == tool_eos_id:
                    break
        if last2 is not None:
            oracle_sess.ack(last2)

    # 2. Interrupted session: Turn 1 (frame 0) -> ack -> speculative Turn 2 (frame 1 + tool_response,
    #    4 unacked tokens) -> barge_in() -> Turn 2 replacement (frame 2 + follow_up)
    rewound_tokens: List[int] = []
    rewound_chunks: List[str] = []
    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)
        sess.push("video", frames[0]["rgb"])
        sess.push("text", instruction)
        last1 = None
        for pkt in sess.stream(max_new_tokens=24):
            if pkt.stream_name == "text":
                last1 = pkt
                if pkt.token_id == tool_eos_id:
                    break
        assert last1 is not None
        sess.ack(last1)
        pages_after_ack = int(engine.kv_arenas[0].session_active_pages(sess.session_id))

        # Speculative turn that gets interrupted mid-flight without ack
        sess.push("video", frames[1]["rgb"])
        sess.push_tool_response("Executed.")
        seen = 0
        for pkt in sess.stream(max_new_tokens=24):
            if pkt.stream_name == "text":
                seen += 1
                if seen == 4:
                    break
        pages_before_barge = int(engine.kv_arenas[0].session_active_pages(sess.session_id))
        rb = sess.barge_in()
        pages_after_barge = int(engine.kv_arenas[0].session_active_pages(sess.session_id))

        sess.push("video", frames[2]["rgb"])
        sess.push("text", follow_up)
        last2 = None
        for pkt in sess.stream(max_new_tokens=24):
            if pkt.stream_name == "text":
                rewound_tokens.append(int(pkt.token_id))
                if pkt.text:
                    rewound_chunks.append(pkt.text)
                last2 = pkt
                if pkt.token_id == tool_eos_id:
                    break
        if last2 is not None:
            sess.ack(last2)

    exact_match = rewound_tokens == oracle_tokens
    return {
        "rollback_us": round(rb.rollback_duration_ns / 1e3, 2),
        "pages_after_t1_ack": pages_after_ack,
        "pages_before_barge": pages_before_barge,
        "pages_after_barge": pages_after_barge,
        "exact_oracle_token_match": bool(exact_match),
        "rewound_tokens": rewound_tokens,
        "oracle_tokens": oracle_tokens,
        "rewound_text": "".join(rewound_chunks).strip(),
        "oracle_text": "".join(oracle_chunks).strip(),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--precisions", nargs="+", default=["auto"])
    parser.add_argument("--max-pixels", type=int, default=768 * 896)
    parser.add_argument("--enable-talker", action="store_true", default=False)
    parser.add_argument("--backend", default="auto")
    parser.add_argument("--include-jitter", action="store_true", default=False)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    assert_gpu_idle_from_peers()

    system_prompt = (
        "You control a screen using 0..1000 normalized coordinates (0 0 is top-left, 1000 1000 is bottom-right). "
        "Respond with exactly one action block in the form:\n<tool_call>\nclick X Y\n</tool_call>"
    )
    instruction = (
        "Keep clicking the bright blue square in the 16x16 grid until the timer runs out. "
        "Each time the square moves, click it again at its new location."
    )
    synth_cells = [(0, 12), (10, 5), (3, 2), (13, 14), (7, 8), (1, 15)]
    frames = make_synthetic_grid_sequence(synth_cells)

    report: Dict[str, Any] = {
        "model": args.model,
        "max_pixels": int(args.max_pixels),
        "enable_talker": bool(args.enable_talker),
        "results_by_precision": {},
    }

    for prec in args.precisions:
        print(
            f"\n=== Benchmarking {args.model} | precision={prec} | enable_talker={args.enable_talker} ===",
            flush=True,
        )
        t_load0 = time.perf_counter()
        opts: Dict[str, Any] = {
            "max_pixels": int(args.max_pixels),
            "system_prompt": system_prompt,
        }
        if "qwen3-omni" in args.model.lower() or "qwen3_omni" in args.model.lower():
            opts["enable_talker"] = bool(args.enable_talker)
        engine = drt.Engine(args.model, backend=args.backend, precision=prec, **opts)
        load_s = time.perf_counter() - t_load0
        backend_name = engine.backend.name
        report["backend"] = backend_name
        print(
            f"  Loaded on {backend_name} in {load_s:.2f}s | "
            f"weights_mem={engine.backend.allocated_bytes() / (1024**3):.2f} GB",
            flush=True,
        )

        ttft_and_ground = measure_prefill_and_delta_ttft(engine, frames, instruction=instruction)
        print(
            f"  [{prec}] Prefill TTFT: cold={ttft_and_ground['cold_full_prefill_ttft_ms']} ms, "
            f"warm={ttft_and_ground['warm_full_prefill_ttft_p50_ms']} ms | "
            f"Delta+Tool TTFT={ttft_and_ground['delta_visual_tool_ttft_p50_ms']} ms "
            f"(turn={ttft_and_ground['delta_visual_tool_turn_p50_ms']} ms) | "
            f"Grounding={ttft_and_ground['spatial_grounding']['hits']}/{ttft_and_ground['spatial_grounding']['total']}",
            flush=True,
        )

        kv_stab = measure_visual_kv_stability(engine, frames, num_updates=16)
        print(
            f"  [{prec}] Visual KV slope={kv_stab['visual_kv_slope_mb_per_min']} MB/min "
            f"(pages={kv_stab['visual_kv_pages_trace'][:4]}..{kv_stab['visual_kv_pages_trace'][-2:]})",
            flush=True,
        )

        barge = verify_barge_in_oracle_parity(engine, frames, instruction=instruction)
        print(
            f"  [{prec}] Barge-in rollback={barge['rollback_us']} us | "
            f"exact_rollback_match={barge['exact_oracle_token_match']} "
            f"({barge['rewound_text']} vs {barge['oracle_text']})",
            flush=True,
        )

        dec = measure_decode_speeds(engine, frames[0]["rgb"], gen_tokens=48)
        print(
            f"  [{prec}] Decode (text-only): P50={dec['text_only']['p50_ms_per_tok']} ms/tok "
            f"({dec['text_only']['tok_per_s']} tok/s) | mem={dec['text_only']['active_mem_gb']} GB",
            flush=True,
        )
        if "concurrent_speech" in dec:
            cs = dec["concurrent_speech"]
            print(
                f"  [{prec}] Decode (concurrent 24kHz speech): P50={cs['p50_ms_per_tok']} ms/tok "
                f"({cs['tok_per_s']} tok/s) | pcm_samples={cs['speech_pcm_samples']}",
                flush=True,
            )

        report["results_by_precision"][prec] = {
            "load_s": round(load_s, 2),
            "prefill_and_delta": ttft_and_ground,
            "visual_kv_stability": kv_stab,
            "barge_in_oracle": barge,
            "decode_speed": dec,
        }
        engine.close()
        del engine

    if "bf16" in report["results_by_precision"] and len(args.precisions) > 1:
        bf_steps = report["results_by_precision"]["bf16"]["prefill_and_delta"]["spatial_grounding"]["steps"]
        parity: Dict[str, Any] = {}
        for other_p in args.precisions:
            if other_p == "bf16":
                continue
            ot_steps = report["results_by_precision"][other_p]["prefill_and_delta"]["spatial_grounding"]["steps"]
            diffs: List[float] = []
            for bs, os_ in zip(bf_steps, ot_steps):
                if bs["pred_xy"] is not None and os_["pred_xy"] is not None:
                    diffs.append(
                        float(
                            np.hypot(
                                bs["pred_xy"][0] - os_["pred_xy"][0],
                                bs["pred_xy"][1] - os_["pred_xy"][1],
                            )
                        )
                    )
            parity[f"bf16_vs_{other_p}"] = {
                "paired_steps": len(diffs),
                "mean_l2_diff_norm1000": round(float(np.mean(diffs)), 2) if diffs else None,
                "max_l2_diff_norm1000": round(float(np.max(diffs)), 2) if diffs else None,
            }
            print(f"\n=== Spatial Coordinate Parity (bf16 vs {other_p}): {parity[f'bf16_vs_{other_p}']} ===", flush=True)
        report["coordinate_parity"] = parity

    if args.include_jitter:
        p2_tmp = Path("/tmp/drt_jitter.json")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "benchmarks.bench_duplexrt",
                "--backend",
                args.backend,
                "--suite",
                "jitter",
                "--out",
                str(p2_tmp),
            ],
            check=True,
        )
        p2_data = json.loads(p2_tmp.read_text(encoding="utf-8"))
        report["preemption_jitter"] = p2_data.get("metric2_concurrent_vision_jitter_and_underrun")

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved hardware-limits report to {out_p}", flush=True)


if __name__ == "__main__":
    main()
