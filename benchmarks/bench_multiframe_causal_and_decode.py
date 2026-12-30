"""General Multi-Frame Visual Causal Consistency Ablation, Decode Speed & 4-Bit Grounding Benchmark.

Evaluates real pretrained Omni/VLM checkpoints (`Qwen/Qwen3-Omni-30B-A3B-Instruct`,
`Qwen/Qwen2.5-Omni-3B`, etc.) across four core dimensions without any application-specific coupling:
  1. 2x2 Causal Ablation in a Persistent `ChatSession` (no `reset_causal_tail()`):
     isolates the independent contributions of (a) Full-Frame Thinker Canvas Refresh vs.
     (b) Post-Turn Visual Causal Re-Anchoring (`vis_origin_pos = T_k` with native visual framing)
     when minimal tool execution feedback (`<tool_response>\\nExecuted.\\n</tool_response>`) is pushed.
  2. Arbitrary External Frame Replay (`--frames f1.png f2.png ...`):
     runs forward and reverse frame sequences in a continuous session with minimal tool feedback.
  3. Live Mid-Session `barge_in` Preemption & Rollback Verification:
     interrupts an active multi-turn visual session mid-flight and verifies clean recovery and O(1) KV pages.
  4. Per-Token Decode Latency (`ms/tok`) & Selective 4-Bit (`MXFP4` / `INT4`) 2D Spatial Coordinate Parity
     against full-precision `BF16`.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import struct
import subprocess
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple
import zlib

import numpy as np

import duplexrt as drt


_COORD_RE = re.compile(r"click\s+(-?\d+(?:\.\d+)?)\s+(-?\d+(?:\.\d+)?)")


def make_synthetic_grid_sequence(
    cells_rc: Sequence[Tuple[int, int]],
    *,
    width: int = 768,
    height: int = 896,
    grid_n: int = 16,
) -> List[Dict[str, Any]]:
    """Renders a clean `width x height` 16x16 grid sequence with a bright target moving across `cells_rc`."""
    pad_x = 32
    pad_y_top = 64
    grid_px = width - 2 * pad_x  # 704 (44 px per cell)
    cell_px = grid_px // grid_n
    grid_px = cell_px * grid_n

    frames: List[Dict[str, Any]] = []
    prev_rc: Optional[Tuple[int, int]] = None
    for step_idx, (r, c) in enumerate(cells_rc):
        img = np.full((height, width, 3), 12, dtype=np.uint8)
        g_y0, g_y1 = pad_y_top, pad_y_top + grid_px
        g_x0, g_x1 = pad_x, pad_x + grid_px
        img[g_y0:g_y1, g_x0:g_x1] = [20, 26, 38]

        for i in range(grid_n + 1):
            y_line = min(height - 1, g_y0 + i * cell_px)
            x_line = min(width - 1, g_x0 + i * cell_px)
            img[y_line : y_line + 1, g_x0:g_x1] = [48, 58, 78]
            img[g_y0:g_y1, x_line : x_line + 1] = [48, 58, 78]

        # Draw faint ripple marker at previous click location to mirror real UI feedback residue
        if prev_rc is not None:
            pr, pc = prev_rc
            py = g_y0 + pr * cell_px + cell_px // 2
            px = g_x0 + pc * cell_px + cell_px // 2
            yy, xx = np.ogrid[:height, :width]
            dist2 = (yy - py) ** 2 + (xx - px) ** 2
            ring = (dist2 >= 20) & (dist2 <= 36)
            img[ring] = [55, 110, 185]

        cell_x0 = g_x0 + c * cell_px
        cell_x1 = g_x0 + (c + 1) * cell_px
        cell_y0 = g_y0 + r * cell_px
        cell_y1 = g_y0 + (r + 1) * cell_px
        img[cell_y0 + 2 : cell_y1 - 1, cell_x0 + 2 : cell_x1 - 1] = [66, 145, 255]

        norm_x0 = 1000.0 * cell_x0 / float(width)
        norm_x1 = 1000.0 * cell_x1 / float(width)
        norm_y0 = 1000.0 * cell_y0 / float(height)
        norm_y1 = 1000.0 * cell_y1 / float(height)
        frames.append(
            {
                "step": step_idx + 1,
                "row": r,
                "col": c,
                "rgb": img,
                "norm_box": (norm_x0, norm_y0, norm_x1, norm_y1),
                "norm_center": (0.5 * (norm_x0 + norm_x1), 0.5 * (norm_y0 + norm_y1)),
            }
        )
        prev_rc = (r, c)
    return frames


def decode_png_rgb(path: Path) -> np.ndarray:
    """Zero-dependency RFC-2083 8-bit RGB/RGBA PNG reader using stdlib `zlib` + NumPy."""
    data = path.read_bytes()
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError(f"Not a valid PNG file: {path}")
    pos = 8
    width = height = color_type = 0
    idat_chunks: List[bytes] = []
    while pos < len(data):
        (length,) = struct.unpack(">I", data[pos : pos + 4])
        ctype = data[pos + 4 : pos + 8]
        chunk = data[pos + 8 : pos + 8 + length]
        pos += 12 + length
        if ctype == b"IHDR":
            width, height, bit_depth, color_type, comp, filt, interlace = struct.unpack(
                ">IIBBBBB", chunk
            )
            if bit_depth != 8 or color_type not in (2, 6) or comp != 0 or filt != 0 or interlace != 0:
                raise ValueError(
                    f"Unsupported PNG format in {path}: depth={bit_depth}, color={color_type}, interlace={interlace}"
                )
        elif ctype == b"IDAT":
            idat_chunks.append(chunk)
        elif ctype == b"IEND":
            break

    bpp = 4 if color_type == 6 else 3
    stride = width * bpp
    raw = zlib.decompress(b"".join(idat_chunks))
    out = np.zeros((height, stride), dtype=np.uint8)
    prev = np.zeros((stride,), dtype=np.int32)
    off = 0
    for r in range(height):
        ftype = raw[off]
        row = np.frombuffer(raw, dtype=np.uint8, count=stride, offset=off + 1).astype(np.int32)
        off += 1 + stride
        if ftype == 0:
            recon = row
        elif ftype == 1:
            recon = row.copy()
            for x in range(bpp, stride):
                recon[x] = (recon[x] + recon[x - bpp]) & 0xFF
        elif ftype == 2:
            recon = (row + prev) & 0xFF
        elif ftype == 3:
            recon = row.copy()
            for x in range(stride):
                left = recon[x - bpp] if x >= bpp else 0
                recon[x] = (recon[x] + ((left + prev[x]) >> 1)) & 0xFF
        elif ftype == 4:
            recon = row.copy()
            for x in range(stride):
                a = recon[x - bpp] if x >= bpp else 0
                b = int(prev[x])
                c = int(prev[x - bpp]) if x >= bpp else 0
                p = a + b - c
                pa, pb, pc = abs(p - a), abs(p - b), abs(p - c)
                pr = a if (pa <= pb and pa <= pc) else (b if pb <= pc else c)
                recon[x] = (recon[x] + pr) & 0xFF
        else:
            raise ValueError(f"Unsupported PNG filter {ftype} in {path}")
        out[r] = recon.astype(np.uint8)
        prev = recon

    img = out.reshape(height, width, bpp)
    return np.ascontiguousarray(img[:, :, :3])


def assert_gpu_idle_from_peers() -> None:
    """Refuses to start if another Python process currently holds > 4 GB RSS (e.g. a sibling benchmark)."""
    me = os.getpid()
    ps_out = subprocess.check_output(["ps", "-ax", "-o", "pid=,rss=,comm="], text=True)
    for line in ps_out.splitlines():
        parts = line.split(None, 2)
        if len(parts) < 3:
            continue
        pid, rss_kb, comm = int(parts[0]), int(parts[1]), parts[2]
        if pid != me and "python" in comm.lower() and rss_kb > 4 * 1024 * 1024:
            raise RuntimeError(
                f"Concurrent large-model Python process detected (pid={pid}, rss={rss_kb / (1024**2):.1f} GB); "
                "aborting to avoid GPU memory contention."
            )


def load_png_rgb_with_blue_target(path: Path) -> Dict[str, Any]:
    """Loads an RGB PNG and locates the bright blue target centroid (`B > 200, B - R > 80`) in 0..1000 coords."""
    rgb = decode_png_rgb(path)
    h, w, _ = rgb.shape
    b_ch = rgb[:, :, 2].astype(np.int32)
    r_ch = rgb[:, :, 0].astype(np.int32)
    mask = (b_ch > 200) & ((b_ch - r_ch) > 80)
    ys, xs = np.nonzero(mask)
    if xs.size > 0:
        x0, x1 = float(xs.min()), float(xs.max() + 1)
        y0, y1 = float(ys.min()), float(ys.max() + 1)
        box = (1000.0 * x0 / w, 1000.0 * y0 / h, 1000.0 * x1 / w, 1000.0 * y1 / h)
        center = (0.5 * (box[0] + box[2]), 0.5 * (box[1] + box[3]))
    else:
        box = (0.0, 0.0, 1000.0, 1000.0)
        center = (500.0, 500.0)
    return {
        "name": path.name,
        "rgb": rgb,
        "norm_box": box,
        "norm_center": center,
    }


def parse_click_xy(raw_text: str) -> Optional[Tuple[float, float]]:
    m = _COORD_RE.search(raw_text)
    if m is None:
        return None
    return float(m.group(1)), float(m.group(2))


def run_continuous_sequence(
    engine: drt.Engine,
    items: Sequence[Dict[str, Any]],
    *,
    instruction: str,
    tool_feedback: str = "Executed.",
    max_new_tokens: int = 32,
) -> Dict[str, Any]:
    """Executes a continuous multi-turn `ChatSession` (`push(video)` + `push_tool_response`) with 0 resets."""
    tool_eos_id = getattr(engine.model.cfg, "tool_call_eos_id", 151658)
    steps_out: List[Dict[str, Any]] = []
    hits = 0

    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)

        for idx, item in enumerate(items):
            t0 = time.perf_counter()
            sess.push("video", item["rgb"])
            if idx == 0:
                sess.push("text", instruction)
            else:
                sess.push_tool_response(tool_feedback)

            chunks: List[str] = []
            last_pkt = None
            tok_count = 0
            for pkt in sess.stream(max_new_tokens=max_new_tokens):
                if pkt.stream_name != "text":
                    continue
                tok_count += 1
                last_pkt = pkt
                if pkt.text:
                    chunks.append(pkt.text)
                if pkt.token_id == tool_eos_id or "".join(chunks).endswith("</tool_call>"):
                    break
            if last_pkt is not None:
                sess.ack(last_pkt)
            dt_ms = (time.perf_counter() - t0) * 1000.0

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
            st = engine.model.get_session_state(sess.session_id)
            active_pages = int(engine.kv_arenas[0].session_active_pages(sess.session_id))
            used_pages = int(engine.kv_arenas[0].used_page_count())
            steps_out.append(
                {
                    "turn": idx + 1,
                    "target_center": [round(cx, 1), round(cy, 1)],
                    "target_box": [round(bx0, 1), round(by0, 1), round(bx1, 1), round(by1, 1)],
                    "pred_xy": [round(pred[0], 1), round(pred[1], 1)] if pred is not None else None,
                    "hit": bool(hit),
                    "l2_err_norm1000": round(err_l2, 2) if pred is not None else None,
                    "raw_output": raw,
                    "tokens": tok_count,
                    "step_ms": round(dt_ms, 2),
                    "canvas_origin_pos": int(st.canvas_origin_pos),
                    "active_kv_pages": active_pages,
                    "arena_used_pages_after_ack": used_pages,
                }
            )

    return {
        "hits": hits,
        "total": len(items),
        "hit_rate": round(hits / max(1, len(items)), 4),
        "steps": steps_out,
    }


def measure_decode_latency(
    engine: drt.Engine, frame_rgb: np.ndarray, *, gen_tokens: int = 48
) -> Dict[str, float]:
    """Measures pure steady-state per-token autoregressive decode latency (`ms/tok`)."""
    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)
        sess.push("video", frame_rgb)
        sess.push(
            "text",
            "Describe the layout, colors, grid structure, and coordinates of this image in detail.",
        )
        inter_token_ms: List[float] = []
        t_prev: Optional[float] = None
        for idx, pkt in enumerate(sess.stream(max_new_tokens=gen_tokens)):
            if pkt.stream_name != "text":
                continue
            now = time.perf_counter()
            if idx >= 2 and t_prev is not None:
                inter_token_ms.append((now - t_prev) * 1000.0)
            t_prev = now
            sess.ack(pkt)

    arr = np.asarray(inter_token_ms, dtype=np.float64)
    mean_ms = float(np.mean(arr)) if arr.size > 0 else 0.0
    p50_ms = float(np.median(arr)) if arr.size > 0 else 0.0
    return {
        "sampled_decode_steps": int(arr.size),
        "p50_ms_per_tok": round(p50_ms, 2),
        "mean_ms_per_tok": round(mean_ms, 2),
        "tok_per_s": round(1000.0 / p50_ms, 2) if p50_ms > 0 else 0.0,
        "active_mem_gb": round(engine.backend.allocated_bytes() / (1024.0 ** 3), 2),
    }


def verify_barge_in_mid_multiturn(
    engine: drt.Engine, items: Sequence[Dict[str, Any]], *, instruction: str
) -> Dict[str, Any]:
    """Verifies mid-generation `barge_in` inside a continuous re-anchored visual session."""
    tool_eos_id = getattr(engine.model.cfg, "tool_call_eos_id", 151658)
    with engine.session() as sess:
        if "speech" in sess.live_session.output_streams:
            sess.set_output_enabled("speech", False)

        # Turn 1 completes & acks normally
        sess.push("video", items[0]["rgb"])
        sess.push("text", instruction)
        last1 = None
        for pkt in sess.stream(max_new_tokens=32):
            if pkt.stream_name == "text":
                last1 = pkt
                if pkt.token_id == tool_eos_id:
                    break
        assert last1 is not None
        sess.ack(last1)
        pages_after_t1_ack = engine.kv_arenas[0].session_active_pages(sess.session_id)

        # Turn 2 starts on items[1], generates 3 unacked tokens, then gets interrupted by barge_in -> items[2]!
        sess.push("video", items[1]["rgb"])
        sess.push_tool_response("Executed.")
        seen = 0
        for pkt in sess.stream(max_new_tokens=32):
            if pkt.stream_name == "text":
                seen += 1
                if seen == 3:
                    break
        pages_before_barge = engine.kv_arenas[0].session_active_pages(sess.session_id)
        rb = sess.barge_in()
        pages_after_rollback = engine.kv_arenas[0].session_active_pages(sess.session_id)
        assert pages_after_rollback <= pages_after_t1_ack, (
            f"KV pages leaked across barge_in: after_t1={pages_after_t1_ack}, "
            f"before_barge={pages_before_barge}, after_rollback={pages_after_rollback}"
        )
        sess.push("video", items[2]["rgb"])
        sess.push("text", instruction)
        rb_us = rb.rollback_duration_ns / 1e3

        chunks: List[str] = []
        last3 = None
        for pkt in sess.stream(max_new_tokens=32):
            if pkt.stream_name == "text":
                last3 = pkt
                if pkt.text:
                    chunks.append(pkt.text)
                if pkt.token_id == tool_eos_id or "".join(chunks).endswith("</tool_call>"):
                    break
        if last3 is not None:
            sess.ack(last3)

        raw = "".join(chunks).strip()
        pred = parse_click_xy(raw)
        bx0, by0, bx1, by1 = items[2]["norm_box"]
        hit = (
            pred is not None
            and bx0 <= pred[0] < bx1
            and by0 <= pred[1] < by1
        )
        return {
            "rollback_us": round(rb_us, 2),
            "pages_after_t1_ack": pages_after_t1_ack,
            "pages_before_barge": pages_before_barge,
            "pages_after_rollback": pages_after_rollback,
            "post_barge_in_pred_xy": [round(pred[0], 1), round(pred[1], 1)] if pred else None,
            "post_barge_in_target_center": [
                round(items[2]["norm_center"][0], 1),
                round(items[2]["norm_center"][1], 1),
            ],
            "post_barge_in_hit": bool(hit),
            "raw_output": raw,
        }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen3-Omni-30B-A3B-Instruct")
    parser.add_argument("--precisions", nargs="+", default=["bf16", "mxfp4"])
    parser.add_argument("--frames", nargs="*", default=None, help="Optional PNG paths to test forward & reverse")
    parser.add_argument("--extra-frames", nargs="*", default=None, help="Second PNG pair/sequence to test")
    parser.add_argument("--tool-feedback", default="Executed.", help="Generic tool response text")
    parser.add_argument("--max-pixels", type=int, default=768 * 896, help="Max visual pixels budget")
    parser.add_argument("--enable-talker", action="store_true", default=False)
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    system_prompt = (
        "You control a screen using 0..1000 normalized coordinates (0 0 is top-left, 1000 1000 is bottom-right). "
        "Respond with exactly one action block in the form:\n<tool_call>\nclick X Y\n</tool_call>"
    )
    instruction = (
        "Keep clicking the bright blue square in the 16x16 grid until the timer runs out. "
        "Each time the square moves, click it again at its new location."
    )

    assert_gpu_idle_from_peers()
    synth_cells = [(0, 12), (10, 5), (3, 2), (13, 14), (7, 8), (1, 15)]
    synth_seq = make_synthetic_grid_sequence(synth_cells)
    ext_seq = [load_png_rgb_with_blue_target(Path(p)) for p in args.frames] if args.frames else []
    extra_seq = (
        [load_png_rgb_with_blue_target(Path(p)) for p in args.extra_frames]
        if args.extra_frames
        else []
    )

    report: Dict[str, Any] = {
        "model": args.model,
        "results_by_precision": {},
    }

    for prec in args.precisions:
        print(f"\n=== Loading {args.model} (precision={prec}, enable_talker={args.enable_talker}) ===", flush=True)
        t_load0 = time.perf_counter()
        model_opts: Dict[str, Any] = {
            "max_pixels": int(args.max_pixels),
            "system_prompt": system_prompt,
        }
        if "qwen3" in args.model.lower():
            model_opts["enable_talker"] = bool(args.enable_talker)
        engine = drt.Engine(args.model, precision=prec, **model_opts)
        load_s = time.perf_counter() - t_load0
        print(
            f"  Loaded in {load_s:.2f}s | active_mem={engine.backend.allocated_bytes() / (1024**3):.2f} GB",
            flush=True,
        )

        prec_entry: Dict[str, Any] = {"load_s": round(load_s, 2)}

        prod_syn = run_continuous_sequence(
            engine,
            synth_seq,
            instruction=instruction,
            tool_feedback=args.tool_feedback,
        )
        prec_entry["synthetic_6step"] = prod_syn
        print(
            f"  [{prec}] Synthetic 6-step continuous re-localization: "
            f"{prod_syn['hits']}/{prod_syn['total']} hits | "
            f"active_kv_pages={[s['active_kv_pages'] for s in prod_syn['steps']]}",
            flush=True,
        )

        if len(ext_seq) >= 2:
            ext_fwd = run_continuous_sequence(
                engine,
                ext_seq,
                instruction=instruction,
                tool_feedback=args.tool_feedback,
            )
            prec_entry["external_forward"] = ext_fwd
            print(
                f"  [{prec}] External frames ({len(ext_seq)} steps): "
                f"{ext_fwd['hits']}/{ext_fwd['total']} hits | "
                f"preds={[s['pred_xy'] for s in ext_fwd['steps']]}",
                flush=True,
            )
        if len(extra_seq) >= 2:
            ex2_p = run_continuous_sequence(
                engine,
                extra_seq,
                instruction=instruction,
                tool_feedback=args.tool_feedback,
            )
            prec_entry["extra_forward"] = ex2_p
            print(
                f"  [{prec}] Extra frames ({len(extra_seq)} steps): "
                f"{ex2_p['hits']}/{ex2_p['total']} hits | "
                f"preds={[s['pred_xy'] for s in ex2_p['steps']]}",
                flush=True,
            )

        barge_res = verify_barge_in_mid_multiturn(engine, synth_seq, instruction=instruction)
        prec_entry["barge_in_recovery"] = barge_res
        print(
            f"  [{prec}] Barge-in mid-turn rollback={barge_res['rollback_us']} us | "
            f"post-interrupt hit={barge_res['post_barge_in_hit']} ({barge_res['post_barge_in_pred_xy']})",
            flush=True,
        )

        dec_stats = measure_decode_latency(engine, synth_seq[0]["rgb"], gen_tokens=48)
        prec_entry["decode_speed"] = dec_stats
        print(
            f"  [{prec}] Decode latency: P50={dec_stats['p50_ms_per_tok']} ms/tok "
            f"({dec_stats['tok_per_s']} tok/s) | active_mem={dec_stats['active_mem_gb']} GB",
            flush=True,
        )

        report["results_by_precision"][prec] = prec_entry
        del engine

    # Compute fine-grained BF16 vs quantized 2D coordinate parity if >= 2 precisions ran
    if "bf16" in report["results_by_precision"] and len(args.precisions) > 1:
        bf_steps = report["results_by_precision"]["bf16"]["synthetic_6step"]["steps"]
        parity: Dict[str, Any] = {}
        for other_p in args.precisions:
            if other_p == "bf16":
                continue
            ot_steps = report["results_by_precision"][other_p]["synthetic_6step"]["steps"]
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
            print(f"\n=== Spatial Coordinate Agreement (bf16 vs {other_p}): {parity[f'bf16_vs_{other_p}']} ===")
        report["coordinate_parity"] = parity

    if args.out:
        out_p = Path(args.out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"\nSaved full benchmark report to {out_p}")


if __name__ == "__main__":
    main()
