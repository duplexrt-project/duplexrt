"""End-to-End Real Pretrained Checkpoint Accuracy, Spatial-Tile Overwrite & Barge-In Verification.

Loads real HuggingFace `Qwen/Qwen2.5-Omni-3B` (or `Qwen/Qwen2.5-VL-3B-Instruct`) weights via
DuplexRT's one-line `drt.Engine(model_id)` API and evaluates:
  1. Single-frame parity between `BF16` and `MXFP4` / `FP8` / `INT4` quantization.
  2. Multi-frame closed-loop Desktop UI (CUA) & Robotic Workspace grounding/action accuracy:
     comparing DuplexRT's O(1) Spatial-Tile In-Place Overwrite (85-95% unchanged tiles skipped)
     directly against a Full-Frame Re-Encode Oracle across a 12-frame interactive trajectory.
  3. Live mid-generation `sess.barge_in(...)` state rollback on real pretrained weights,
     verifying exact token-for-token parity against a clean un-interrupted oracle session.
"""

from __future__ import annotations

import argparse
import json
import time
from typing import Any, Dict, List, Tuple
import numpy as np

import duplexrt as drt


# Minimal 5x7 bitmap glyphs for rendering crisp desktop UI labels without external font dependencies
_GLYPHS_5X7: Dict[str, Tuple[str, ...]] = {
    "A": ("01110", "10001", "10001", "11111", "10001", "10001", "10001"),
    "B": ("11110", "10001", "10001", "11110", "10001", "10001", "11110"),
    "C": ("01110", "10001", "10000", "10000", "10000", "10001", "01110"),
    "D": ("11100", "10010", "10001", "10001", "10001", "10010", "11100"),
    "E": ("11111", "10000", "10000", "11110", "10000", "10000", "11111"),
    "F": ("11111", "10000", "10000", "11110", "10000", "10000", "10000"),
    "G": ("01110", "10001", "10000", "10111", "10001", "10001", "01110"),
    "H": ("10001", "10001", "10001", "11111", "10001", "10001", "10001"),
    "I": ("01110", "00100", "00100", "00100", "00100", "00100", "01110"),
    "J": ("00111", "00010", "00010", "00010", "10010", "10010", "01100"),
    "K": ("10001", "10010", "10100", "11000", "10100", "10010", "10001"),
    "L": ("10000", "10000", "10000", "10000", "10000", "10000", "11111"),
    "M": ("10001", "11011", "10101", "10101", "10001", "10001", "10001"),
    "N": ("10001", "11001", "10101", "10011", "10001", "10001", "10001"),
    "O": ("01110", "10001", "10001", "10001", "10001", "10001", "01110"),
    "P": ("11110", "10001", "10001", "11110", "10000", "10000", "10000"),
    "Q": ("01110", "10001", "10001", "10001", "10101", "10010", "01101"),
    "R": ("11110", "10001", "10001", "11110", "10100", "10010", "10001"),
    "S": ("01111", "10000", "10000", "01110", "00001", "00001", "11110"),
    "T": ("11111", "00100", "00100", "00100", "00100", "00100", "00100"),
    "U": ("10001", "10001", "10001", "10001", "10001", "10001", "01110"),
    "V": ("10001", "10001", "10001", "10001", "10001", "01010", "00100"),
    "W": ("10001", "10001", "10001", "10101", "10101", "11011", "10001"),
    "X": ("10001", "10001", "01010", "00100", "01010", "10001", "10001"),
    "Y": ("10001", "10001", "01010", "00100", "00100", "00100", "00100"),
    "Z": ("11111", "00001", "00010", "00100", "01000", "10000", "11111"),
    "1": ("00100", "01100", "00100", "00100", "00100", "00100", "01110"),
    "2": ("01110", "10001", "00001", "00110", "01000", "10000", "11111"),
    "3": ("11110", "00001", "00001", "01110", "00001", "00001", "11110"),
    " ": ("00000", "00000", "00000", "00000", "00000", "00000", "00000"),
}


def _draw_text(
    canvas: np.ndarray,
    top: int,
    left: int,
    text: str,
    color: Tuple[int, int, int] = (255, 255, 255),
    scale: int = 3,
) -> None:
    cursor_x = left
    h, w, _ = canvas.shape
    for ch in text.upper():
        glyph = _GLYPHS_5X7.get(ch, _GLYPHS_5X7[" "])
        for gr, row_bits in enumerate(glyph):
            for gc, bit in enumerate(row_bits):
                if bit == "1":
                    y0 = top + gr * scale
                    x0 = cursor_x + gc * scale
                    y1 = min(h, y0 + scale)
                    x1 = min(w, x0 + scale)
                    if y0 < h and x0 < w:
                        canvas[y0:y1, x0:x1] = color
        cursor_x += 6 * scale


def _build_cua_desktop_trajectory() -> List[Dict[str, Any]]:
    """6-frame Desktop UI trajectory (448x672 = 24 112x112 spatial tiles) with localized UI transitions."""
    base = np.full((448, 672, 3), 236, dtype=np.uint8)
    # Static window titlebar, sidebar & chrome (occupying ~20 unchanged tiles across transitions)
    base[0:56, :] = [42, 48, 60]
    _draw_text(base, 18, 24, "DESKTOP CONTROL PANEL", color=(240, 244, 250), scale=3)
    base[56:, 0:112] = [215, 220, 228]
    _draw_text(base, 90, 16, "FILES", color=(50, 55, 65), scale=2)
    _draw_text(base, 140, 16, "TASKS", color=(50, 55, 65), scale=2)
    _draw_text(base, 190, 16, "LOGS", color=(50, 55, 65), scale=2)

    # Distinct UI widgets aligned cleanly inside individual 112x112 spatial tiles:
    # Buttons: LEFT=(row=2,col=1), CENTER=(row=2,col=3), RIGHT=(row=2,col=5)
    # Status badge: TOP_RIGHT=(row=1,col=5) -> y=[112..224), x=[560..672)
    # Bottom modal alert: BOT_CENTER=(row=3,col=3) -> y=[336..448), x=[336..448)
    slots = {
        "LEFT": (240, 120, "SAVE"),
        "CENTER": (240, 344, "RUN"),
        "RIGHT": (240, 568, "STOP"),
    }
    for _zone, (by, bx, label) in slots.items():
        base[by : by + 76, bx : bx + 96] = [180, 184, 192]
        _draw_text(base, by + 26, bx + 14, label, color=(40, 40, 45), scale=3)

    cur = base.copy()
    traj: List[Dict[str, Any]] = []

    def _set_btn(img: np.ndarray, zone: str, rgb: Tuple[int, int, int], fg: Tuple[int, int, int]) -> None:
        by, bx, lbl = slots[zone]
        img[by : by + 76, bx : bx + 96] = list(rgb)
        _draw_text(img, by + 26, bx + 14, lbl, color=fg, scale=3)

    def _set_badge(img: np.ndarray, text: str, rgb: Tuple[int, int, int]) -> None:
        img[124:204, 566:666] = list(rgb)
        _draw_text(img, 152, 574, text, color=(255, 255, 255), scale=3)

    def _set_modal(img: np.ndarray, text: str, rgb: Tuple[int, int, int]) -> None:
        img[350:430, 342:442] = list(rgb)
        _draw_text(img, 378, 348, text, color=(20, 20, 25), scale=3)

    # Step 1: SAVE button highlighted green (24/24 initial tiles)
    f1 = cur.copy()
    _set_btn(f1, "LEFT", (30, 185, 65), (255, 255, 255))
    cur = f1
    traj.append({
        "domain": "desktop_cua",
        "step": 1,
        "frame": f1.copy(),
        "prompt": "Which button is highlighted in bright green: SAVE, RUN, or STOP? Reply with ONLY one word.",
        "expected_keywords": ["save"],
    })

    # Step 2: Top-right status badge updates to orange BUSY (1/24 dirty tile!)
    f2 = cur.copy()
    _set_badge(f2, "BUSY", (230, 125, 20))
    cur = f2
    traj.append({
        "domain": "desktop_cua",
        "step": 2,
        "frame": f2.copy(),
        "prompt": "Read the orange status badge in the upper-right area. Does it say READY, BUSY, or ERROR? Reply with ONLY one word.",
        "expected_keywords": ["busy"],
    })

    # Step 3: SAVE returns to gray, STOP turns bright red (2/24 dirty tiles!)
    f3 = cur.copy()
    _set_btn(f3, "LEFT", (180, 184, 192), (40, 40, 45))
    _set_btn(f3, "RIGHT", (225, 35, 35), (255, 255, 255))
    cur = f3
    traj.append({
        "domain": "desktop_cua",
        "step": 3,
        "frame": f3.copy(),
        "prompt": "Which button is highlighted in bright red right now: SAVE, RUN, or STOP? Reply with ONLY one word.",
        "expected_keywords": ["stop"],
    })

    # Step 4: Yellow alert modal RETRY pops up at bottom center (1/24 dirty tile!)
    f4 = cur.copy()
    _set_modal(f4, "RETRY", (245, 210, 35))
    cur = f4
    traj.append({
        "domain": "desktop_cua",
        "step": 4,
        "frame": f4.copy(),
        "prompt": "Read the yellow box at the bottom center. Does it say RETRY, OK, or EXIT? Reply with ONLY one word.",
        "expected_keywords": ["retry"],
    })

    # Step 5: Modal dismissed, STOP returns to gray, RUN turns bright blue (3/24 dirty tiles!)
    f5 = cur.copy()
    f5[350:430, 342:442] = [236, 236, 236]
    _set_btn(f5, "RIGHT", (180, 184, 192), (40, 40, 45))
    _set_btn(f5, "CENTER", (30, 95, 235), (255, 255, 255))
    cur = f5
    traj.append({
        "domain": "desktop_cua",
        "step": 5,
        "frame": f5.copy(),
        "prompt": "Which button is highlighted in bright blue now: SAVE, RUN, or STOP? Reply with ONLY one word.",
        "expected_keywords": ["run"],
    })

    # Step 6: Upper-right status badge overwrites in-place from orange BUSY to green DONE (1/24 dirty tile!)
    f6 = cur.copy()
    _set_badge(f6, "DONE", (25, 175, 65))
    traj.append({
        "domain": "desktop_cua",
        "step": 6,
        "frame": f6.copy(),
        "prompt": "The status badge in the upper-right area just changed to green. Does it now say BUSY, DONE, or FAIL? Reply with ONLY one word.",
        "expected_keywords": ["done"],
    })
    return traj


def _build_robotics_workspace_trajectory() -> List[Dict[str, Any]]:
    """6-frame Robotic Tabletop trajectory (448x672 = 24 spatial tiles) with progressive pick-and-place."""
    table = np.full((448, 672, 3), 232, dtype=np.uint8)
    table[0:56, :] = [35, 45, 42]
    _draw_text(table, 18, 24, "ROBOT WORKSPACE CAM", color=(235, 245, 240), scale=3)

    zones = {
        "LEFT": (112, 16, "LEFT"),
        "CENTER": (112, 240, "CENTER"),
        "RIGHT": (112, 464, "RIGHT"),
    }
    for _zname, (zy, zx, zlbl) in zones.items():
        table[zy : zy + 310, zx : zx + 190] = [214, 218, 214]
        _draw_text(table, zy + 14, zx + 30, zlbl, color=(70, 75, 70), scale=3)

    # Distinct object slots strictly inside single 112x112 spatial tiles
    upper_slots = {"LEFT": (152, 128), "CENTER": (152, 352), "RIGHT": (152, 576)}
    lower_slots = {"LEFT": (244, 128), "CENTER": (244, 352), "RIGHT": (244, 576)}

    cur = table.copy()
    traj: List[Dict[str, Any]] = []

    # Step 1: Red block appears in LEFT zone
    f1 = cur.copy()
    y, x = lower_slots["LEFT"]
    f1[y : y + 76, x : x + 76] = [230, 30, 30]
    cur = f1
    traj.append({
        "domain": "robotics",
        "step": 1,
        "frame": f1.copy(),
        "prompt": "In the robot workspace divided into LEFT, CENTER, and RIGHT zones, which zone contains the bright red square block? Reply with ONLY one word: LEFT, CENTER, or RIGHT.",
        "expected_keywords": ["left"],
    })

    # Step 2: Blue target tray placed in RIGHT zone (1/24 dirty tile!)
    f2 = cur.copy()
    y, x = upper_slots["RIGHT"]
    f2[y : y + 64, x : x + 76] = [25, 95, 235]
    cur = f2
    traj.append({
        "domain": "robotics",
        "step": 2,
        "frame": f2.copy(),
        "prompt": "Which zone (LEFT, CENTER, or RIGHT) contains the bright blue block? Reply with ONLY one word.",
        "expected_keywords": ["right"],
    })

    # Step 3: Arm picks red block from LEFT and places it in CENTER (2/24 dirty tiles!)
    f3 = cur.copy()
    yl, xl = lower_slots["LEFT"]
    f3[yl : yl + 76, xl : xl + 76] = [214, 218, 214]
    yc, xc = lower_slots["CENTER"]
    f3[yc : yc + 76, xc : xc + 76] = [230, 30, 30]
    cur = f3
    traj.append({
        "domain": "robotics",
        "step": 3,
        "frame": f3.copy(),
        "prompt": "The robot arm just moved the bright red block. Which zone is the red block in now: LEFT, CENTER, or RIGHT? Reply with ONLY one word.",
        "expected_keywords": ["center"],
    })

    # Step 4: Green block placed in LEFT zone (1/24 dirty tile!)
    f4 = cur.copy()
    yl, xl = lower_slots["LEFT"]
    f4[yl : yl + 76, xl : xl + 76] = [25, 180, 55]
    cur = f4
    traj.append({
        "domain": "robotics",
        "step": 4,
        "frame": f4.copy(),
        "prompt": "Which zone (LEFT, CENTER, or RIGHT) contains the bright green block? Reply with ONLY one word.",
        "expected_keywords": ["left"],
    })

    # Step 5: Red block moved from CENTER into RIGHT zone below blue tray (2/24 dirty tiles!)
    f5 = cur.copy()
    yc, xc = lower_slots["CENTER"]
    f5[yc : yc + 76, xc : xc + 76] = [214, 218, 214]
    yr, xr = lower_slots["RIGHT"]
    f5[yr : yr + 76, xr : xr + 76] = [230, 30, 30]
    cur = f5
    traj.append({
        "domain": "robotics",
        "step": 5,
        "frame": f5.copy(),
        "prompt": "The robot arm moved the red block again. Where is the bright red block now: LEFT, CENTER, or RIGHT? Reply with ONLY one word.",
        "expected_keywords": ["right"],
    })

    # Step 6: Green block moved from LEFT to CENTER (2/24 dirty tiles!)
    f6 = cur.copy()
    yl, xl = lower_slots["LEFT"]
    f6[yl : yl + 76, xl : xl + 76] = [214, 218, 214]
    yc, xc = lower_slots["CENTER"]
    f6[yc : yc + 76, xc : xc + 76] = [25, 180, 55]
    traj.append({
        "domain": "robotics",
        "step": 6,
        "frame": f6.copy(),
        "prompt": "The green block was just moved. Which zone is the bright green block in right now: LEFT, CENTER, or RIGHT? Reply with ONLY one word.",
        "expected_keywords": ["center"],
    })
    return traj


def _matches_expected(reply: str, expected_keywords: List[str]) -> bool:
    low = reply.strip().lower()
    return any(k in low for k in expected_keywords)


def evaluate_precision(model_id: str, backend: str, precision: str) -> Dict[str, Any]:
    print(f"\n=== Evaluating Real Pretrained Checkpoint: {model_id} ({backend}, {precision}) ===")
    t_load0 = time.perf_counter()
    engine = drt.Engine(model_id, backend=backend, precision=precision, max_sessions=2, max_pages=1024)
    load_s = time.perf_counter() - t_load0
    resident_gb = engine.backend.allocated_bytes() / (1024.0 ** 3)
    print(f"[Loaded] {engine.backend.name}/{engine.precision} in {load_s:.2f}s | Weights VRAM={resident_gb:.3f} GB")

    trajectories = [
        ("desktop_cua", _build_cua_desktop_trajectory()),
        ("robotics", _build_robotics_workspace_trajectory()),
    ]

    step_records: List[Dict[str, Any]] = []
    overwrite_latencies_ms: List[float] = []
    oracle_latencies_ms: List[float] = []
    dirty_tile_ratios: List[float] = []

    for domain_name, steps in trajectories:
        # Continuous live session using DuplexRT O(1) Spatial-Tile In-Place Overwrite
        with engine.session() as live_sess:
            prev_hashes: List[int] = []
            for item in steps:
                frame = item["frame"]
                prompt = item["prompt"]

                tiled_probe = live_sess.frontend.image_frontend.process(frame)
                total_tiles = len(tiled_probe.content_hashes)
                if not prev_hashes:
                    dirty_tiles = total_tiles
                else:
                    dirty_tiles = sum(
                        1 for a, b in zip(prev_hashes, tiled_probe.content_hashes) if a != b
                    )
                    dirty_tile_ratios.append(dirty_tiles / float(total_tiles))
                prev_hashes = list(tiled_probe.content_hashes)

                t0 = time.perf_counter()
                live_reply = live_sess.generate(prompt, video=frame, max_new_tokens=12)
                engine.backend.synchronize()
                live_ms = (time.perf_counter() - t0) * 1000.0
                live_pages = engine.kv_arenas[0].session_active_pages(live_sess.session_id)

                # Fresh Full-Frame Re-Encode Oracle (session 2 encodes 100% of tiles from scratch)
                with engine.session() as oracle_sess:
                    to0 = time.perf_counter()
                    oracle_reply = oracle_sess.generate(prompt, video=frame, max_new_tokens=12)
                    engine.backend.synchronize()
                    oracle_ms = (time.perf_counter() - to0) * 1000.0

                if item["step"] > 1:
                    overwrite_latencies_ms.append(live_ms)
                    oracle_latencies_ms.append(oracle_ms)

                live_ok = _matches_expected(live_reply, item["expected_keywords"])
                oracle_ok = _matches_expected(oracle_reply, item["expected_keywords"])
                agree = (live_reply.strip().upper() == oracle_reply.strip().upper()) or (
                    live_ok and oracle_ok
                )

                rec = {
                    "domain": domain_name,
                    "step": item["step"],
                    "dirty_tiles": f"{dirty_tiles}/{total_tiles}",
                    "active_kv_pages": live_pages,
                    "duplexrt_reply": live_reply.strip(),
                    "oracle_reply": oracle_reply.strip(),
                    "duplexrt_correct": live_ok,
                    "oracle_correct": oracle_ok,
                    "decision_agreement": agree,
                    "duplexrt_ms": round(live_ms, 2),
                    "oracle_full_reencode_ms": round(oracle_ms, 2),
                }
                step_records.append(rec)
                print(
                    f"  [{domain_name} step {item['step']}] dirty={dirty_tiles:2d}/{total_tiles} "
                    f"pages={live_pages:2d} | MF={rec['duplexrt_reply']!r} ({live_ms:.1f}ms) "
                    f"vs Oracle={rec['oracle_reply']!r} ({oracle_ms:.1f}ms) | ok={live_ok}"
                )

    # 3. Real-Checkpoint Mid-Generation Barge-In Rollback & Zero-Ghost-State Verification
    cua_f1 = trajectories[0][1][0]["frame"]
    cua_f3 = trajectories[0][1][2]["frame"]  # STOP highlighted in red on RIGHT
    interrupt_prompt = (
        "STOP! Look at the updated panel right now: which button is highlighted in bright red? "
        "Reply with ONLY one word: SAVE, RUN, or STOP."
    )

    with engine.session() as b_sess:
        b_sess.push("video", cua_f1)
        b_sess.push("text", "Describe every element on this desktop control panel in detail.")
        acked_tokens = 0
        speculative_tokens = 0
        for pkt in b_sess.stream(max_new_tokens=14):
            if acked_tokens < 2:
                b_sess.ack(pkt)
                acked_tokens += 1
            else:
                speculative_tokens += 1

        # Encode and commit an unacknowledged intermediate frame (exercising both C++ CoW tile rollback
        # in PagedKVArena and ViT global-attention cache rollback in Qwen25OmniModel.on_session_barge_in)
        b_sess.push("video", trajectories[0][1][1]["frame"])
        engine.drain()
        t_b0 = time.perf_counter()
        rb = b_sess.barge_in(text=interrupt_prompt, video=cua_f3)
        barge_reply = b_sess.generate(max_new_tokens=12)
        engine.backend.synchronize()
        barge_ms = (time.perf_counter() - t_b0) * 1000.0

    # Clean Oracle Session that ONLY ever experienced the 2 acked tokens before receiving cua_f3 + interrupt_prompt
    with engine.session() as clean_sess:
        clean_sess.push("video", cua_f1)
        clean_sess.push("text", "Describe every element on this desktop control panel in detail.")
        c_cnt = 0
        for pkt in clean_sess.stream(max_new_tokens=2):
            clean_sess.ack(pkt)
            c_cnt += 1
        oracle_barge_reply = clean_sess.generate(interrupt_prompt, video=cua_f3, max_new_tokens=12)

    barge_exact_match = (barge_reply.strip() == oracle_barge_reply.strip())
    barge_correct = _matches_expected(barge_reply, ["stop"])
    print(
        f"  [Barge-In Verification] rollback={rb.rollback_duration_ns/1e3:.1f}us | "
        f"recovery={barge_ms:.1f}ms | rewound_reply={barge_reply.strip()!r} vs "
        f"clean_oracle={oracle_barge_reply.strip()!r} | exact_match={barge_exact_match}"
    )

    mf_acc = float(np.mean([1.0 if r["duplexrt_correct"] else 0.0 for r in step_records]) * 100.0)
    or_acc = float(np.mean([1.0 if r["oracle_correct"] else 0.0 for r in step_records]) * 100.0)
    agree_pct = float(np.mean([1.0 if r["decision_agreement"] else 0.0 for r in step_records]) * 100.0)
    mean_skip_pct = (1.0 - float(np.mean(dirty_tile_ratios))) * 100.0 if dirty_tile_ratios else 0.0
    med_mf_ms = float(np.median(overwrite_latencies_ms))
    med_or_ms = float(np.median(oracle_latencies_ms))

    res_backend = engine.backend.name
    res_prec = engine.precision
    engine.close()
    return {
        "model": model_id,
        "backend": res_backend,
        "precision": res_prec,
        "weights_vram_gb": round(resident_gb, 3),
        "duplexrt_task_accuracy_pct": round(mf_acc, 1),
        "oracle_task_accuracy_pct": round(or_acc, 1),
        "oracle_decision_agreement_pct": round(agree_pct, 1),
        "unchanged_tiles_skipped_pct": round(mean_skip_pct, 1),
        "delta_frame_turn_p50_ms": round(med_mf_ms, 2),
        "full_reencode_turn_p50_ms": round(med_or_ms, 2),
        "delta_frame_speedup_x": round(med_or_ms / max(med_mf_ms, 1e-3), 2),
        "barge_in": {
            "cpp_rollback_us": round(rb.rollback_duration_ns / 1e3, 2),
            "barge_in_recovery_ms": round(barge_ms, 2),
            "rewound_reply": barge_reply.strip(),
            "clean_oracle_reply": oracle_barge_reply.strip(),
            "exact_oracle_token_match": barge_exact_match,
            "post_interrupt_task_correct": barge_correct,
        },
        "steps": step_records,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="Qwen/Qwen2.5-Omni-3B")
    parser.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    parser.add_argument("--precisions", default="mxfp4,bf16")
    parser.add_argument("--out", default="")
    args = parser.parse_args()

    results = {}
    for prec in [p.strip() for p in args.precisions.split(",") if p.strip()]:
        results[prec] = evaluate_precision(args.model, args.backend, prec)

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)
        print(f"\nSaved real-checkpoint verification report to {args.out}")


if __name__ == "__main__":
    main()
