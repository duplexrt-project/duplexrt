"""CLI entrypoint for DuplexRT (`duplexrt serve | run | verify | bench`)."""

from __future__ import annotations

import argparse
from pathlib import Path
import subprocess
import sys
import time
from typing import List, Optional

import numpy as np

from .runtime import Engine
from .sampling import encode_wav_pcm16_bytes
from .server import add_common_engine_arguments, add_serve_arguments, run_serve_from_args
from .verify import run_verification


def _make_demo_rgb_frame(width: int = 640, height: int = 360) -> np.ndarray:
    """Builds a crisp synthetic RGB frame (red square on left, blue circle on right)."""
    frame = np.full((height, width, 3), 245, dtype=np.uint8)
    frame[100:260, 110:270] = (220, 48, 48)
    yy, xx = np.ogrid[:height, :width]
    mask = (xx - 450) ** 2 + (yy - 180) ** 2 <= 80 ** 2
    frame[mask] = (37, 99, 235)
    return frame


def _write_wav_pcm16(path: Path, pcm_f32: np.ndarray, sample_rate: int = 24000) -> float:
    wav_bytes = encode_wav_pcm16_bytes(pcm_f32, sample_rate=sample_rate)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(wav_bytes)
    return float(pcm_f32.reshape(-1).shape[0]) / float(sample_rate)


def _stream_and_report(
    engine: Engine,
    sess: object,
    *,
    max_new_tokens: int,
    speech_out: str,
    show_stats: bool,
    turn_start_t: Optional[float] = None,
    load_sec: Optional[float] = None,
) -> None:
    has_speech = "speech" in getattr(sess, "live_session", sess).output_streams
    if speech_out and not has_speech:
        print(
            "[DuplexRT] Note: --speech-out ignored because this model checkpoint outputs 'text' only "
            "(use Qwen/Qwen3-Omni-30B-A3B-Instruct for native 24 kHz speech synthesis).",
            file=sys.stderr,
        )
    if has_speech and not speech_out:
        sess.set_output_enabled("speech", False)  # type: ignore[attr-defined]
    elif has_speech and speech_out:
        sess.set_output_enabled("speech", True)  # type: ignore[attr-defined]

    t0 = turn_start_t if turn_start_t is not None else time.perf_counter()
    ttft_ms: Optional[float] = None
    ttfa_ms: Optional[float] = None
    text_tokens = 0
    speech_chunks: List[np.ndarray] = []

    for pkt in sess.stream(max_new_tokens=max_new_tokens):  # type: ignore[attr-defined]
        now_ms = (time.perf_counter() - t0) * 1000.0
        if pkt.stream_name == "speech":
            if ttfa_ms is None:
                ttfa_ms = now_ms
            if speech_out and pkt.audio is not None:
                speech_chunks.append(pkt.audio)
        else:
            if pkt.token_id is not None:
                text_tokens += 1
                if ttft_ms is None:
                    ttft_ms = now_ms
            if pkt.text:
                sys.stdout.write(pkt.text)
                sys.stdout.flush()
        sess.ack(pkt)  # type: ignore[attr-defined]

    total_s = time.perf_counter() - t0
    sys.stdout.write("\n")
    sys.stdout.flush()

    if speech_out and speech_chunks:
        full_pcm = np.concatenate(speech_chunks)
        dur_s = _write_wav_pcm16(Path(speech_out), full_pcm, sample_rate=24000)
        fa = f" | first audio {ttfa_ms:.1f} ms" if ttfa_ms is not None else ""
        print(
            f"[DuplexRT] Saved {dur_s:.2f}s of 24 kHz speech to {speech_out}{fa}",
            file=sys.stderr,
        )

    if show_stats:
        sid = getattr(sess, "session_id")
        active_pages = sum(a.session_active_pages(sid) for a in engine.kv_arenas)
        decode_s = max(1e-6, total_s - ((ttft_ms or 0.0) / 1000.0))
        tok_s = max(0, text_tokens - 1) / decode_s if text_tokens > 1 else (text_tokens / max(1e-6, total_s))
        parts = [f"{engine.backend.name} ({engine.precision})"]
        if load_sec is not None:
            parts.append(f"load {load_sec:.2f}s")
        if ttft_ms is not None:
            parts.append(f"TTFT {ttft_ms:.1f} ms")
        parts.append(f"{tok_s:.1f} tok/s ({text_tokens} tok)")
        parts.append(f"active KV: {active_pages} pages")
        print(f"[DuplexRT] {' | '.join(parts)}", file=sys.stderr)


def _run_bench_script(rel_script: str, extra_args: List[str]) -> int:
    repo_root = Path(__file__).resolve().parent.parent
    script_path = repo_root / "benchmarks" / rel_script
    if not script_path.exists():
        raise FileNotFoundError(
            f"Benchmark script '{script_path}' not found (run from a DuplexRT source checkout)."
        )
    return subprocess.call([sys.executable, str(script_path), *extra_args])


def main() -> None:
    try:
        _main_inner()
    except KeyboardInterrupt:
        print("\n[DuplexRT] Interrupted.", file=sys.stderr)
        sys.exit(130)


def _main_inner() -> None:
    parser = argparse.ArgumentParser(
        prog="duplexrt",
        description="DuplexRT: Fast real-time serving engine for full-duplex omni models",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    srv_p = sub.add_parser(
        "serve",
        help="Launch an OpenAI-compatible HTTP/SSE server with stateful streaming sessions and barge-in",
    )
    add_serve_arguments(srv_p)

    run_p = sub.add_parser("run", help="Run a pretrained Omni/VL model interactively or on media inputs")
    run_p.add_argument("model", nargs="?", default=None, help="HuggingFace repo ID (e.g. Qwen/Qwen2.5-Omni-3B) or local path")
    run_p.add_argument("--model-path", "--model", dest="model_flag", default=None, help="HuggingFace repo ID or local checkpoint directory")
    add_common_engine_arguments(run_p)
    run_p.add_argument("--image", default="", help="Optional path to an input image/frame")
    run_p.add_argument(
        "--demo-image",
        action="store_true",
        help="Push a built-in 640x360 synthetic geometric RGB test frame (zero external files needed)",
    )
    run_p.add_argument("--audio", default="", help="Optional path to an input 16 kHz/arbitrary-rate WAV file")
    run_p.add_argument(
        "--speech-out",
        default="",
        help="Optional output WAV path for native 24 kHz streaming speech (e.g. Qwen3-Omni Talker)",
    )
    run_p.add_argument("--prompt", default="", help="Prompt text (if omitted with no --audio, enters REPL)")
    run_p.add_argument("--max-tokens", "--max-new-tokens", dest="max_new_tokens", type=int, default=128)
    run_p.add_argument("--stats", action="store_true", help="Print latency, throughput, and KV page telemetry")

    ver_p = sub.add_parser(
        "verify",
        help="Run ~1s GPU kernel and state-rollback verification (zero model download)",
    )
    ver_p.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    ver_p.add_argument("--precision", default="auto", choices=["auto", "bf16", "int4", "int8", "mxfp4", "fp8"])

    ben_p = sub.add_parser("bench", help="Run real-time streaming memory, jitter, latency, and rollback benchmarks")
    ben_p.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    ben_p.add_argument("--quant", default="auto", choices=["auto", "mxfp4", "int4", "int8", "fp8"])
    ben_p.add_argument(
        "--suite",
        default="all",
        choices=["all", "memory", "jitter", "latency", "rollback"],
        help="Benchmark suite to run (default: all)",
    )
    ben_p.add_argument("--out", default="", help="Optional path to save full JSON results")

    args = parser.parse_args()

    if args.cmd == "serve":
        run_serve_from_args(args)
        return

    if args.cmd == "verify":
        run_verification(backend=args.backend, precision=args.precision)
        return

    if args.cmd == "bench":
        extra = ["--backend", args.backend, "--quant", args.quant, "--suite", args.suite]
        if args.out:
            extra.extend(["--out", args.out])
        sys.exit(_run_bench_script("bench_duplexrt.py", extra))

    if args.cmd == "run":
        if args.model and args.model_flag and args.model != args.model_flag:
            raise SystemExit(
                f"Error: conflicting positional model '{args.model}' and --model-path '{args.model_flag}'."
            )
        model_id = args.model or args.model_flag
        if not model_id:
            raise SystemExit("Error: specify a model ID or path (e.g. `duplexrt run Qwen/Qwen2.5-Omni-3B ...` or `--model-path ...`).")
        t_load0 = time.perf_counter()
        engine = Engine(
            model_id,
            backend=args.backend,
            precision=args.precision,
            quantization=args.quantization,
            dtype=args.dtype,
            trust_remote_code=bool(args.trust_remote_code),
            tensor_parallel_size=int(args.tensor_parallel_size),
            gpu_memory_utilization=args.gpu_memory_utilization,
            max_model_len=args.max_model_len,
        )
        load_sec = time.perf_counter() - t_load0

        with engine.session() as sess:
            turn_t0 = time.perf_counter()
            if args.demo_image:
                sess.push("video", _make_demo_rgb_frame())
            if args.image:
                sess.push("video", args.image)
            if args.audio or args.prompt:
                if args.audio:
                    sess.push("audio", args.audio)
                if args.prompt:
                    sess.push("text", args.prompt)
                _stream_and_report(
                    engine,
                    sess,
                    max_new_tokens=args.max_new_tokens,
                    speech_out=args.speech_out,
                    show_stats=args.stats,
                    turn_start_t=turn_t0,
                    load_sec=load_sec,
                )
                return

            print(
                f"[DuplexRT] Loaded {model_id} on {engine.backend.name} ({engine.precision}) in {load_sec:.2f}s.\n"
                "Commands: '/image <path>', '/demo-image', '/audio <wav>', '/speech <out.wav>', '/quit'"
            )
            speech_target = args.speech_out
            while True:
                try:
                    line = input("> ").strip()
                except EOFError:
                    break
                if not line:
                    continue
                if line in ("/quit", "/exit"):
                    break
                if line == "/demo-image":
                    sess.push("video", _make_demo_rgb_frame())
                    print("[Updated video frame with built-in 640x360 demo image]")
                    continue
                if line.startswith("/image "):
                    img_path = line[len("/image ") :].strip()
                    sess.push("video", img_path)
                    print(f"[Updated video frame from {img_path}]")
                    continue
                if line.startswith("/speech "):
                    speech_target = line[len("/speech ") :].strip()
                    print(f"[Saving 24 kHz speech output to {speech_target}]")
                    continue
                if line.startswith("/audio "):
                    turn_t0 = time.perf_counter()
                    rest = line[len("/audio ") :].strip()
                    parts = rest.split(" ", 1)
                    sess.push("audio", parts[0])
                    if len(parts) > 1 and parts[1].strip():
                        sess.push("text", parts[1].strip())
                    _stream_and_report(
                        engine,
                        sess,
                        max_new_tokens=args.max_new_tokens,
                        speech_out=speech_target,
                        show_stats=args.stats,
                        turn_start_t=turn_t0,
                    )
                    continue
                turn_t0 = time.perf_counter()
                sess.push("text", line)
                _stream_and_report(
                    engine,
                    sess,
                    max_new_tokens=args.max_new_tokens,
                    speech_out=speech_target,
                    show_stats=args.stats,
                    turn_start_t=turn_t0,
                )


if __name__ == "__main__":
    main()
