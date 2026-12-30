"""End-to-end multimodal streaming, tool feedback, and mid-turn barge-in rollback example.

Run on any supported pretrained checkpoint:
    python examples/streaming_barge_in.py --model Qwen/Qwen2.5-Omni-3B --precision auto

Or run immediately with a tiny self-contained synthetic checkpoint (zero download):
    python examples/streaming_barge_in.py --demo
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np

import duplexrt as drt
from duplexrt.models.qwen_frontend import _bytes_to_unicode


def _create_tiny_demo_checkpoint(root: Path) -> Path:
    """Writes a tiny 2-layer hybrid `qwen3_5_moe` config & tokenizer for instant offline demo."""
    b2u = _bytes_to_unicode()
    vocab = {b2u[b]: b for b in range(256)}
    specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
    ]
    added_decoder = {}
    for idx, tok in enumerate(specials, start=256):
        vocab[tok] = idx
        added_decoder[str(idx)] = {"content": tok, "special": True}
    vocab_size = 320
    for idx in range(len(vocab), vocab_size):
        vocab[f"tok_{idx}"] = idx

    (root / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (root / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "added_tokens_decoder": added_decoder}),
        encoding="utf-8",
    )
    (root / "preprocessor_config.json").write_text(
        json.dumps(
            {
                "patch_size": 16,
                "temporal_patch_size": 2,
                "merge_size": 2,
                "image_mean": [0.5, 0.5, 0.5],
                "image_std": [0.5, 0.5, 0.5],
            }
        ),
        encoding="utf-8",
    )
    cfg = {
        "model_type": "qwen3_5_moe",
        "image_token_id": vocab["<|image_pad|>"],
        "video_token_id": vocab["<|video_pad|>"],
        "vision_start_token_id": vocab["<|vision_start|>"],
        "vision_end_token_id": vocab["<|vision_end|>"],
        "vision_config": {
            "depth": 2,
            "hidden_size": 64,
            "num_heads": 4,
            "intermediate_size": 128,
            "out_hidden_size": 128,
            "hidden_act": "gelu_pytorch_tanh",
            "patch_size": 16,
            "temporal_patch_size": 2,
            "spatial_merge_size": 2,
            "num_position_embeddings": 64,
        },
        "text_config": {
            "vocab_size": vocab_size,
            "hidden_size": 128,
            "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 256,
            "linear_conv_kernel_dim": 4,
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 4,
            "linear_key_head_dim": 64,
            "linear_value_head_dim": 64,
            "num_experts": 4,
            "num_experts_per_tok": 2,
            "moe_intermediate_size": 64,
            "shared_expert_intermediate_size": 64,
            "eos_token_id": vocab["<|endoftext|>"],
            "rope_parameters": {
                "rope_type": "default",
                "rope_theta": 10_000_000.0,
                "partial_rotary_factor": 0.25,
                "mrope_interleaved": True,
                "mrope_section": [11, 11, 10],
            },
        },
    }
    (root / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return root


def _run_session_flow(engine: drt.Engine, max_tokens: int, *, check_oracle: bool = False) -> None:
    rng = np.random.default_rng(0)
    frame_0 = np.full((256, 256, 3), 240, dtype=np.uint8)
    frame_0[48:176, 48:176] = (220, 48, 48)
    frame_1 = frame_0.copy()
    frame_1[64:192, 128:224] = (37, 99, 235)  # Localized region update (reuses unchanged spatial tiles)
    frame_2 = np.full((256, 256, 3), 240, dtype=np.uint8)
    frame_2[80:200, 80:200] = (22, 163, 74)

    with engine.session() as session:
        # 1. Push initial screen frame and progress background encoder slices before prompting
        session.push("video", frame_0)
        for pkt in session.step_background(max_slices=2):
            session.ack(pkt)
        session.push("text", "Describe the shape and color on screen.")

        turn1_tokens, turn1_text = [], []
        for pkt in session.stream(max_new_tokens=max_tokens):
            if pkt.token_id is not None:
                turn1_tokens.append(pkt.token_id)
            if pkt.text:
                turn1_text.append(pkt.text)
            session.ack(pkt)
        kv_p1 = engine.kv_arenas[0].session_active_pages(session.session_id)
        preview1 = f" -> {''.join(turn1_text).strip()!r}" if not check_oracle and turn1_text else ""
        print(
            f"[Turn 1] Confirmed {len(turn1_tokens)} tokens "
            f"(committed video_gen={session.committed_generation('video')}, active_kv_pages={kv_p1}){preview1}"
        )

        # 2. Submit updated screen + native tool execution result; leave outputs unacknowledged
        session.push("video", frame_1)
        session.push_tool_response("Clicked Confirm; blue panel opened.")
        speculative_tokens = 0
        for _pkt in session.stream(max_new_tokens=max_tokens):
            if _pkt.token_id is not None:
                speculative_tokens += 1
                if speculative_tokens >= max(4, max_tokens // 2):
                    break

        # 3. User interrupts mid-turn: rewind unacknowledged Paged KV & recurrent states atomically
        plan = session.barge_in("Stop—what color is the square on screen now?", video=frame_2)
        print(
            f"[Barge-In] Discarded {speculative_tokens} unacknowledged tokens -> "
            f"rewound KV + recurrent state to confirmed_step={plan.confirmed_step} "
            f"in {plan.rollback_duration_ns / 1e3:.2f} us"
        )

        redirected_tokens, redirected_text = [], []
        for pkt in session.stream(max_new_tokens=max_tokens):
            if pkt.token_id is not None:
                redirected_tokens.append(pkt.token_id)
            if pkt.text:
                redirected_text.append(pkt.text)
            session.ack(pkt)
        kv_p2 = engine.kv_arenas[0].session_active_pages(session.session_id)
        preview2 = f" -> {''.join(redirected_text).strip()!r}" if not check_oracle and redirected_text else ""
        print(
            f"[Turn 2 Redirected] Confirmed {len(redirected_tokens)} tokens "
            f"(committed video_gen={session.committed_generation('video')}, active_kv_pages={kv_p2}){preview2}"
        )

    if check_oracle:
        with engine.session() as oracle:
            oracle.push("video", frame_0)
            oracle.push("text", "Describe the shape and color on screen.")
            for pkt in oracle.stream(max_new_tokens=max_tokens):
                oracle.ack(pkt)
            oracle.push("video", frame_2)
            oracle.push("text", "Stop—what color is the square on screen now?")
            oracle_tokens = [
                pkt.token_id
                for pkt in oracle.stream(max_new_tokens=max_tokens)
                if (oracle.ack(pkt) or True) and pkt.token_id is not None
            ]
        assert redirected_tokens == oracle_tokens
        print(
            f"[Rollback Verified] {len(redirected_tokens)}/{len(oracle_tokens)} tokens bit-identical to "
            "an uninterrupted session"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="DuplexRT streaming & barge-in example")
    parser.add_argument("--model", default="", help="HuggingFace repo ID or local checkpoint directory")
    parser.add_argument("--demo", action="store_true", help="Run with a tiny synthetic checkpoint (no download)")
    parser.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "mxfp4", "fp8", "int4"])
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    if args.demo or not args.model:
        with tempfile.TemporaryDirectory() as td:
            demo_dir = _create_tiny_demo_checkpoint(Path(td))
            from duplexrt.models.registry import build_registered_model

            hf_cfg = json.loads((demo_dir / "config.json").read_text(encoding="utf-8"))
            demo_model = build_registered_model(hf_cfg, demo_dir, vision_slices=4)
            engine = drt.Engine(
                demo_model, backend=args.backend, precision=args.precision, max_sessions=2, weights=None
            )
            print(f"[DuplexRT Demo] Initialized {hf_cfg['model_type']} on {engine.backend.name} ({engine.precision})")
            _run_session_flow(engine, args.max_new_tokens, check_oracle=True)
        return

    engine = drt.Engine(args.model, backend=args.backend, precision=args.precision)
    print(f"[DuplexRT] Loaded {args.model} on {engine.backend.name} ({engine.precision})")
    _run_session_flow(engine, args.max_new_tokens)


if __name__ == "__main__":
    main()
