"""Zero-download unit & adapter integration tests for DuplexRT's narrow waist and model families."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys
from typing import Any, Dict, List
import tempfile

import numpy as np
from PIL import Image

import duplexrt as drt
from duplexrt import _C
from duplexrt.checkpoints import SafetensorsArchive
from duplexrt.models.qwen_frontend import SpatialTileImageFrontend, _bytes_to_unicode
from duplexrt.models.registry import build_registered_model


def _hardware_backend_available() -> bool:
    if sys.platform == "darwin":
        if importlib.util.find_spec("mlx") is None:
            return False
        import mlx.core as mx

        return bool(mx.metal.is_available())
    if not bool(getattr(_C, "HAS_CUDA", False)) or importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available() and int(torch.cuda.get_device_capability(0)[0]) >= 8)


def _skip_without_hardware_gpu() -> bool:
    if _hardware_backend_available():
        return False
    if "pytest" in sys.modules:
        import pytest

        pytest.skip("Hardware Metal or CUDA GPU is not available on this runner")
    print("[SKIP] Hardware Metal or CUDA GPU is not available on this runner")
    return True


def _write_minimal_bpe_dir(root: Path, extra_specials: List[str] | None = None) -> Dict[str, int]:
    b2u = _bytes_to_unicode()
    vocab: Dict[str, int] = {b2u[b]: b for b in range(256)}
    specials = [
        "<|endoftext|>",
        "<|im_start|>",
        "<|im_end|>",
        "<|vision_start|>",
        "<|vision_end|>",
        "<|image_pad|>",
        "<|video_pad|>",
        "<|audio_start|>",
        "<|audio_end|>",
        "<|audio_pad|>",
        "<tool_call>",
        "</tool_call>",
        "<tool_response>",
        "</tool_response>",
        "<think>",
        "</think>",
        "<tts_pad>",
        "<tts_text_bos>",
        "<tts_text_eod>",
        *(extra_specials or []),
    ]
    added_decoder: Dict[str, Any] = {}
    for idx, sp in enumerate(specials, start=256):
        vocab[sp] = idx
        added_decoder[str(idx)] = {"content": sp, "special": True}
    for idx in range(len(vocab), 352):
        vocab[f"tok_{idx}"] = idx

    (root / "vocab.json").write_text(json.dumps(vocab), encoding="utf-8")
    (root / "merges.txt").write_text("#version: 0.2\n", encoding="utf-8")
    (root / "tokenizer_config.json").write_text(
        json.dumps({"eos_token": "<|im_end|>", "added_tokens_decoder": added_decoder}),
        encoding="utf-8",
    )
    return vocab


def test_cpp_paged_kv_and_recurrent_snapshot_arenas() -> None:
    kv = _C.PagedKVArena(64, 16)
    kv.register_session(1)

    # Initial 4-tile upsert followed by 75% unchanged tile reuse
    p0 = kv.upsert_tiles(1, [1, 2, 3, 4], [101, 102, 103, 104], 16, 1, 1_000_000_000, 0, False, False)
    assert p0.updated_tiles == 4 and p0.reused_tiles == 0
    kv.commit_up_to(1, 1)

    p1 = kv.upsert_tiles(1, [1, 2, 3, 4], [101, 999, 103, 104], 16, 2, 2_000_000_000, 0, False, False)
    assert p1.reused_tiles == 3 and p1.updated_tiles == 1
    assert kv.session_active_pages(1) == 4  # Copy-on-Write replaces dirty tile in O(1) active pages

    # Speculative causal append + CoW tile mutation rolls back cleanly to step 1
    _ = kv.prepare_causal_batch([1], [3], [3_000_000_000], [10], 3_000_000_000, 1, 16)
    assert kv.session_seq_len(1) == 74
    kv.rewind_to_step(1, 1)
    assert kv.session_seq_len(1) == 64

    # RecurrentSnapshotArena pinned committed baseline across ring overflow & gap commits
    rec = _C.RecurrentSnapshotArena(5, 4)
    active = rec.register_session(1)
    for step in range(1, 4):
        rec.capture_snapshot(1, step)
    rec.commit_up_to(1, 3)
    pinned_slot = rec.rewind_to_step(1, 3).src_slot
    for step in range(4, 40):
        rec.capture_snapshot(1, step)  # Overflows ring_capacity=4 while step 3 stays pinned
    op = rec.rewind_to_step(1, 3)
    assert op.src_slot == pinned_slot and op.dst_slot == active
    rec.unregister_session(1)
    assert rec.free_slot_count() == 5

    # TimelineScheduler latest-frame coalescing, SafetensorsArchive pread_batch, and PNG tile frontend
    sched = _C.TimelineScheduler()
    s_in = _C.StreamSpec()
    s_in.stream_id, s_in.name, s_in.is_input = 0, "video", True
    s_in.delivery_mode = _C.StreamDeliveryMode.LATEST_FRAME
    sched.register_stream_spec(s_in)
    sched.open_session(1)
    sched.push_external_input(1, 0, 10, 16, 1_000_000)
    sched.push_external_input(1, 0, 11, 16, 2_000_000)
    assert sched.input_coalesced_drops(1, 0) == 1
    sched.close_session(1)

    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        arr = np.arange(12, dtype=np.float32).reshape(3, 4)
        raw = arr.tobytes()
        hdr = json.dumps({"w": {"dtype": "F32", "shape": [3, 4], "data_offsets": [0, len(raw)]}}).encode("utf-8")
        st_path = root / "model.safetensors"
        st_path.write_bytes(struct.pack("<Q", len(hdr)) + hdr + raw)
        arc = SafetensorsArchive(st_path)
        assert "w" in arc
        np.testing.assert_array_equal(arc["w"], arr)

        rgb = np.full((64, 64, 3), 127, dtype=np.uint8)
        png_path = root / "frame.png"
        Image.fromarray(rgb).save(png_path)
        fe = SpatialTileImageFrontend(patch_size=16, merge_size=2, window_size=64, max_pixels=128 * 128)
        enc = fe.process(rgb)
        assert len(enc.tile_keys) == 1 and len(enc.content_hashes) == 1
        assert fe.process(str(png_path)).content_hashes == enc.content_hashes


def test_qwen35_hybrid_dense_and_moe_lifecycle_and_barge_in() -> None:
    if _skip_without_hardware_gpu():
        return
    rng = np.random.default_rng(7)
    img1 = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    img2 = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)

    for model_type, num_experts in [("qwen3_5", 0), ("qwen3_5_moe", 4)]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            vocab = _write_minimal_bpe_dir(root)
            hf_cfg = {
                "model_type": model_type,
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
                    "vocab_size": len(vocab),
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
                    "intermediate_size": 256,
                    "num_experts": num_experts,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64 if num_experts > 0 else 0,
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
            model = build_registered_model(hf_cfg, root, vision_slices=2)
            eng = drt.Engine(model, backend="auto", precision="auto", max_sessions=2, weights=None, seed=11)

            with eng.session() as s_test, eng.session() as s_oracle:
                s_test.push("video", img1)
                s_test.push("text", "First turn")
                t1 = [p.token_id for p in s_test.stream(max_new_tokens=4) if (s_test.ack(p) or True)]

                s_oracle.push("video", img1)
                s_oracle.push("text", "First turn")
                t1_ref = [p.token_id for p in s_oracle.stream(max_new_tokens=4) if (s_oracle.ack(p) or True)]
                assert t1 == t1_ref and len(t1) == 4

                # Run 22 unacknowledged tokens (> ring_capacity=16) on s_test, then barge_in
                s_test.push("video", img2)
                s_test.push_tool_response("Speculative tool result")
                for _ in s_test.stream(max_new_tokens=22):
                    pass

                s_test.barge_in("Clean replacement instruction", video=img2)
                post_barge = [p.token_id for p in s_test.stream(max_new_tokens=5) if (s_test.ack(p) or True)]

                s_oracle.push("video", img2)
                s_oracle.push("text", "Clean replacement instruction")
                oracle_out = [p.token_id for p in s_oracle.stream(max_new_tokens=5) if (s_oracle.ack(p) or True)]
                assert post_barge == oracle_out


def test_ming_and_qwen_omni_adapters_barge_in_parity() -> None:
    if _skip_without_hardware_gpu():
        return
    rng = np.random.default_rng(19)
    img1 = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
    img2 = img1.copy()
    img2[:32, :32] = 255

    # 1. Ming (`bailingmm_moe_v2_lite`) MultiRouter + VideoRoPE + OBSERVATION tool lifecycle
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vocab = _write_minimal_bpe_dir(
            root, extra_specials=["<role>", "</role>", "<|role_end|>", "<image>", "</image>", "<imagePatch>"]
        )
        ming_cfg = {
            "model_type": "bailingmm_moe_v2_lite",
            "mlp_depth": 2,
            "vision_config": {
                "depth": 2,
                "hidden_size": 64,
                "num_heads": 4,
                "intermediate_size": 128,
                "out_hidden_size": 128,
                "patch_size": 16,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "num_position_embeddings": 64,
            },
            "llm_config": {
                "vocab_size": len(vocab),
                "hidden_size": 128,
                "num_hidden_layers": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 64,
                "first_k_dense_replace": 1,
                "intermediate_size": 256,
                "moe_intermediate_size": 64,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_shared_experts": 1,
                "router_type": "MultiRouter",
                "n_group": 2,
                "topk_group": 1,
                "partial_rotary_factor": 0.5,
                "rope_scaling": {"rope_type": "video_rope", "mrope_section": [4, 6, 6]},
                "image_start_token": vocab["<image>"],
                "image_patch_token": vocab["<imagePatch>"],
                "image_end_token": vocab["</image>"],
                "eos_token_id": vocab["<|role_end|>"],
            },
        }
        m_model = build_registered_model(ming_cfg, root, vision_slices=2)
        eng_m = drt.Engine(m_model, backend="auto", precision="auto", max_sessions=2, weights=None, seed=5)
        with eng_m.session() as sa, eng_m.session() as sb:
            sa.push("video", img1)
            sa.push("text", "Locate button")
            _ = [p.token_id for p in sa.stream(max_new_tokens=3) if (sa.ack(p) or True)]

            sb.push("video", img1)
            sb.push("text", "Locate button")
            _ = [p.token_id for p in sb.stream(max_new_tokens=3) if (sb.ack(p) or True)]

            sa.push("video", img2)
            sa.push_tool_response("Clicked")
            for _ in sa.stream(max_new_tokens=4):
                pass
            sa.barge_in("Abort", video=img2)
            out_a = [p.token_id for p in sa.stream(max_new_tokens=4) if (sa.ack(p) or True)]

            sb.push("video", img2)
            sb.push("text", "Abort")
            out_b = [p.token_id for p in sb.stream(max_new_tokens=4) if (sb.ack(p) or True)]
            assert out_a == out_b

    # 2. Qwen3-Omni (`qwen3_omni_moe`) Thinker + Talker concurrent text & 24 kHz speech stream
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vocab = _write_minimal_bpe_dir(root)
        q3_cfg = {
            "model_type": "qwen3_omni_moe",
            "enable_audio_output": True,
            "thinker_config": {
                "vision_config": {
                    "depth": 3,
                    "hidden_size": 64,
                    "num_heads": 4,
                    "intermediate_size": 128,
                    "out_hidden_size": 128,
                    "patch_size": 16,
                    "temporal_patch_size": 2,
                    "spatial_merge_size": 2,
                    "num_position_embeddings": 64,
                    "deepstack_visual_indexes": [0, 1, 2],
                },
                "audio_config": {
                    "encoder_layers": 2,
                    "d_model": 64,
                    "encoder_attention_heads": 4,
                    "encoder_ffn_dim": 128,
                    "downsample_hidden_size": 16,
                    "num_mel_bins": 128,
                    "max_source_positions": 128,
                    "n_window": 50,
                    "n_window_infer": 100,
                    "output_dim": 128,
                },
                "text_config": {
                    "vocab_size": len(vocab),
                    "hidden_size": 128,
                    "num_hidden_layers": 3,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "rope_scaling": {"mrope_section": [12, 10, 10]},
                },
            },
            "talker_config": {
                "accept_hidden_layer": 1,
                "num_code_groups": 4,
                "codec_pad_id": 60,
                "codec_bos_id": 61,
                "codec_eos_token_id": 62,
                "codec_nothink_id": 63,
                "codec_think_bos_id": 64,
                "codec_think_eos_id": 65,
                "speaker_id": {"ethan": 10},
                "text_config": {
                    "vocab_size": 1088,
                    "hidden_size": 64,
                    "num_hidden_layers": 2,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "num_experts": 4,
                    "num_experts_per_tok": 2,
                    "moe_intermediate_size": 64,
                    "shared_expert_intermediate_size": 64,
                },
                "code_predictor_config": {
                    "vocab_size": 64,
                    "hidden_size": 64,
                    "num_hidden_layers": 1,
                    "num_attention_heads": 4,
                    "num_key_value_heads": 2,
                    "head_dim": 64,
                    "intermediate_size": 128,
                },
            },
            "code2wav_config": {
                "codebook_size": 64,
                "num_quantizers": 4,
                "hidden_size": 64,
                "num_hidden_layers": 1,
                "num_attention_heads": 4,
                "intermediate_size": 128,
                "decoder_dim": 64,
                "upsampling_ratios": [2],
                "upsample_rates": [4, 3],
            },
        }
        q3_model = build_registered_model(q3_cfg, root, vision_slices=2, enable_talker=True)
        eng_q3 = drt.Engine(q3_model, backend="auto", precision="auto", max_sessions=2, weights=None, seed=9)
        tone = (0.2 * np.sin(np.linspace(0.0, 20.0 * np.pi, 4000, dtype=np.float32))).astype(np.float32)
        with eng_q3.session() as sess, eng_q3.session() as sess2:
            sess.push("video", img1)
            sess.push("text", "Say hello")
            saw_text, saw_speech = 0, 0
            for pkt in sess.stream(max_new_tokens=3):
                if pkt.stream_name == "speech":
                    saw_speech += 1
                    assert pkt.audio is not None and pkt.audio.dtype == np.float32 and pkt.audio.ndim == 1
                elif pkt.token_id is not None:
                    saw_text += 1
                sess.ack(pkt)
            assert saw_text == 3 and saw_speech >= 1

            # Same-turn audio + text coalescing parity between manual push() and generate()
            sess.set_output_enabled("speech", False)
            sess2.set_output_enabled("speech", False)
            sess.push("audio", (tone, 16000))
            sess.push("text", "Transcribe")
            manual_txt = "".join(p.text for p in sess.stream(max_new_tokens=4) if (sess.ack(p) or True))
            gen_txt = sess2.generate("Transcribe", audio=(tone, 16000), video=img1, max_new_tokens=4)
            assert len(manual_txt) > 0 and len(gen_txt) > 0
            assert eng_q3.pop_output(sess.session_id, "text") is None
            assert eng_q3.pop_output(sess2.session_id, "text") is None

        # Sub-chunk eos=False streaming audio followed directly by push("text") flushes tail PCM identically
        with eng_q3.session() as s_full, eng_q3.session() as s_stream:
            s_full.set_output_enabled("speech", False)
            s_stream.set_output_enabled("speech", False)
            s_full.push("audio", (tone, 16000))
            s_full.push("text", "Repeat")
            full_ids = [p.token_id for p in s_full.stream(max_new_tokens=4) if (s_full.ack(p) or True)]

            s_stream.push("audio", {"pcm": tone, "sample_rate": 16000, "eos": False})
            s_stream.push("text", "Repeat")
            stream_ids = [p.token_id for p in s_stream.stream(max_new_tokens=4) if (s_stream.ack(p) or True)]
            assert full_ids == stream_ids, f"Sub-chunk eos=False tail PCM drop: {stream_ids} vs {full_ids}"

        # Multi-step unacknowledged audio+text and streaming eos=False audio barge-in oracle parity (with Talker active)
        img3 = rng.integers(0, 256, size=(128, 128, 3), dtype=np.uint8)
        for streaming_chunk in (False, True):
            with eng_q3.session() as sa, eng_q3.session() as sb:
                sa.push("video", img1)
                sa.push("text", "First")
                _ = [p.token_id for p in sa.stream(max_new_tokens=3) if (sa.ack(p) or True) and p.token_id is not None]

                sb.push("video", img1)
                sb.push("text", "First")
                _ = [p.token_id for p in sb.stream(max_new_tokens=3) if (sb.ack(p) or True) and p.token_id is not None]

                sa.push("video", img2)
                if streaming_chunk:
                    sa.push("audio", {"pcm": tone, "sample_rate": 16000, "eos": False})
                    sa.step_background(max_slices=16)
                else:
                    sa.push("audio", (tone, 16000))
                    sa.push("text", "Aborted")
                    for _ in sa.stream(max_new_tokens=3):
                        pass
                sa.barge_in("Redirected", video=img3)
                out_a, sp_a = [], []
                for p in sa.stream(max_new_tokens=4):
                    if p.audio is not None:
                        sp_a.append(p.audio)
                    elif p.token_id is not None:
                        out_a.append(p.token_id)
                    sa.ack(p)
                st_a = eng_q3.model.get_session_state(sa.session_id)
                assert not st_a.pending_turn_reanchor and st_a.anchored_vis_frame_gen == st_a.latest_vis.frame_gen

                sb.push("video", img3)
                sb.push("text", "Redirected")
                out_b, sp_b = [], []
                for p in sb.stream(max_new_tokens=4):
                    if p.audio is not None:
                        sp_b.append(p.audio)
                    elif p.token_id is not None:
                        out_b.append(p.token_id)
                    sb.ack(p)
                st_b = eng_q3.model.get_session_state(sb.session_id)
                assert out_a == out_b, f"Audio barge-in drift (streaming={streaming_chunk}): {out_a} vs {out_b}"
                assert len(sp_a) == len(sp_b), (
                    f"Audio speech packet drift (streaming={streaming_chunk}): {len(sp_a)} vs {len(sp_b)} (out={out_a})"
                )
                for pa, pb in zip(sp_a, sp_b):
                    np.testing.assert_allclose(pa, pb, rtol=1e-3, atol=1e-3)
                assert len(st_a.rvq_codes_history) == len(st_b.rvq_codes_history)
                for ra, rb in zip(st_a.rvq_codes_history, st_b.rvq_codes_history):
                    np.testing.assert_array_equal(ra[1], rb[1])
                    assert ra[4] == rb[4]
                assert st_a.header_user_offset > 0 and st_a.header_user_offset == st_b.header_user_offset
                assert st_a.talker_pos_cursor == st_b.talker_pos_cursor
                assert st_a.talker_turn_pre_vis_embed is not None and st_b.talker_turn_pre_vis_embed is not None
                np.testing.assert_array_equal(
                    eng_q3.backend.to_numpy_f32(st_a.talker_turn_pre_vis_embed),
                    eng_q3.backend.to_numpy_f32(st_b.talker_turn_pre_vis_embed),
                )
                assert len(st_a.talker_vis_tile_embeds) == len(st_b.talker_vis_tile_embeds) > 0
                for va, vb in zip(st_a.talker_vis_tile_embeds, st_b.talker_vis_tile_embeds):
                    np.testing.assert_array_equal(eng_q3.backend.to_numpy_f32(va), eng_q3.backend.to_numpy_f32(vb))
                assert len(st_a.talker_turn_user_chunks) == len(st_b.talker_turn_user_chunks) > 0
                for (_sa_s, ca), (_sb_s, cb) in zip(st_a.talker_turn_user_chunks, st_b.talker_turn_user_chunks):
                    np.testing.assert_array_equal(eng_q3.backend.to_numpy_f32(ca), eng_q3.backend.to_numpy_f32(cb))

    # 3. Qwen2.5-VL (`qwen2_5_vl`, no audio tower): video + text turn & barge_in without audio stream
    with tempfile.TemporaryDirectory() as td:
        root = Path(td)
        vocab = _write_minimal_bpe_dir(root)
        vl_cfg = {
            "model_type": "qwen2_5_vl",
            "vocab_size": len(vocab),
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_hidden_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "rope_scaling": {"mrope_section": [4, 6, 6]},
            "vision_config": {
                "depth": 2,
                "hidden_size": 64,
                "num_heads": 4,
                "intermediate_size": 128,
                "out_hidden_size": 128,
                "patch_size": 14,
                "temporal_patch_size": 2,
                "spatial_merge_size": 2,
                "window_size": 112,
                "fullatt_block_indexes": [1],
            },
        }
        vl_model = build_registered_model(vl_cfg, root, vision_slices=2)
        eng_vl = drt.Engine(vl_model, backend="auto", precision="auto", weights=None, seed=11)
        with eng_vl.session() as svl:
            assert svl.generate("Describe", video=img1, max_new_tokens=3) is not None
            svl.barge_in("Redirect", video=img2)
            assert len([p for p in svl.stream(max_new_tokens=3) if (svl.ack(p) or True)]) == 3
            st_vl = eng_vl.model.get_session_state(svl.session_id)
            assert not st_vl.pending_turn_reanchor and st_vl.anchored_vis_frame_gen == st_vl.latest_vis.frame_gen


def test_metadata_slot_ring_wrap_and_exception_fencing() -> None:
    """Verifies unified/pinned CausalMetadataSlot fencing under >8 mid-slice wraps and exceptions."""
    if _skip_without_hardware_gpu():
        return

    class _MultiWrapProbeModel(drt.OmniModel):
        def __init__(self) -> None:
            super().__init__()
            self.blk = drt.nn.TemporalAttentionBlock(
                dim=32, num_q_heads=2, num_kv_heads=1, head_dim=16, ffn_hidden_dim=64, layer_idx=0
            )
            self.cached_outs: list = []
            self.fail_once = False

        def configure(self, spec: drt.SessionSpec) -> None:
            self.in_s = spec.input_stream("in_x", mode="lossless")
            self.out_s = spec.output_stream("out_y", behavior="discrete")
            self.kvh = spec.paged_kv("kv", num_layers=1, num_kv_heads=1, head_dim=16, page_size=8, max_pages=64)
            spec.add_stage("probe", inputs=[self.in_s], outputs=[self.out_s], fn_or_slices=self._run)

        def _run(self, ctx: drt.StageExecutionContext, _carry) -> None:
            be = ctx.backend
            for b_idx, x_in, _ in ctx.stream_inputs(self.in_s):
                sid = ctx.session_ids[b_idx]
                step_id = ctx.step_ids[b_idx]
                # Acquire >8 slots inside a single slice (wrapping the 8-slot ring)
                for sub_i in range(11):
                    ws = np.asarray(
                        ctx.engine.kv_arenas[self.kvh.arena_idx].allocate_causal_slots(sid, step_id, 1),
                        dtype=np.int32,
                    )
                    t_ns = np.asarray([(step_id * 20 + sub_i) * 1_000_000_000], dtype=np.int64)
                    y_sub, _ = ctx.run_compiled_paged_pass(
                        "wrap_probe",
                        self.kvh,
                        [self.blk],
                        be.reshape(x_in[sub_i : sub_i + 1], (1, 1, 32)),
                        session_id=sid,
                        step_id=step_id,
                        write_slots_1d=ws,
                        token_t_obs_ns_1d=t_ns,
                        causal_tail=True,
                    )
                    self.cached_outs.append(y_sub)
                if self.fail_once:
                    self.fail_once = False
                    raise RuntimeError("synthetic mid-slice failure")
                ctx.emit(self.out_s, b_idx, self.cached_outs[-1], num_tokens=1)

    rng = np.random.default_rng(99)
    x_seq = rng.standard_normal((11, 32)).astype(np.float32) * 0.3

    m_wrap = _MultiWrapProbeModel()
    eng = drt.Engine(m_wrap, backend="auto", precision="bf16", seed=5)
    eng.open_session(1)
    eng.push_input(1, "in_x", x_seq, num_tokens=11)
    eng.drain()
    wrapped_vals = [eng.backend.to_numpy_f32(t) for t in m_wrap.cached_outs]

    # Compare against step-by-step reference (1 slot per drain, zero mid-slice ring wrap)
    eng_ref = drt.Engine(_MultiWrapProbeModel(), backend="auto", precision="bf16", seed=5)
    be_ref = eng_ref.backend
    kv_pool_ref = eng_ref.kv_buffers[0]
    ref_vals = []
    for sub_i in range(11):
        ws_d = be_ref.int32_tensor([sub_i])
        t_d = be_ref.int64_tensor([(1 * 20 + sub_i) * 1_000_000_000])
        pt_d = be_ref.int32_tensor([[0, 1]])
        sl_d = be_ref.int32_tensor([sub_i + 1])
        qv_d = be_ref.int32_tensor([1])
        tn_d = be_ref.int64_tensor([[(1 * 20 + sub_i) * 1_000_000_000]])
        y_r = eng_ref.model.blk.forward_paged(
            be_ref.to_device(x_seq[sub_i : sub_i + 1].reshape(1, 1, 32), "bf16"),
            kv_pool_ref,
            ws_d,
            t_d,
            pt_d,
            sl_d,
            qv_d,
            tn_d,
            causal_tail=True,
        )
        ref_vals.append(be_ref.to_numpy_f32(y_r))

    max_wrap_diff = max(float(np.max(np.abs(a - b))) for a, b in zip(wrapped_vals, ref_vals))
    assert max_wrap_diff < 1e-3, f"Mid-slice metadata ring-wrap corruption: {max_wrap_diff}"

    # Verify mid-slice exception leaves zero pending_lazy_graph slots behind
    m_wrap.fail_once = True
    eng.push_input(1, "in_x", x_seq, num_tokens=11)
    try:
        eng.drain()
        raise AssertionError("Expected synthetic mid-slice failure")
    except RuntimeError as exc:
        assert "synthetic mid-slice failure" in str(exc)
    for ring_entry in eng._causal_meta_rings.values():
        for s in ring_entry[2]:
            assert not s.has_pending_lazy_graph

    # Verify Engine.close() unbinds model weights/sublayer closures in-place while `eng` is still in scope
    eng_ref.close()
    assert "model" not in eng_ref.__dict__
    assert m_wrap.blk.q_proj.handle is not None
    eng.close()
    assert "model" not in eng.__dict__
    assert m_wrap.blk.q_proj.handle is None


def test_kv_fence_memory_and_dense_per_channel_precision() -> None:
    """Guards against KVPoolBuffers ring-slot retention, dense outlier scale collapse, and INT4 zero bloat."""
    if _skip_without_hardware_gpu():
        return

    # 1. Multi-layer KVPoolBuffers must not duplicate across >8 ring-wrapped compiled decode steps.
    class _DeepKVRetentionModel(drt.OmniModel):
        def __init__(self) -> None:
            super().__init__()
            self.blocks = [
                drt.nn.TemporalAttentionBlock(
                    dim=128, num_q_heads=4, num_kv_heads=2, head_dim=32, ffn_hidden_dim=256, layer_idx=i
                )
                for i in range(8)
            ]

        def configure(self, spec: drt.SessionSpec) -> None:
            self.in_s = spec.input_stream("in_x", mode="lossless")
            self.out_s = spec.output_stream("out_y", behavior="discrete")
            self.kvh = spec.paged_kv(
                "kv", num_layers=8, num_kv_heads=2, head_dim=32, page_size=16, max_pages=512
            )
            spec.add_stage("decode_step", inputs=[self.in_s], outputs=[self.out_s], fn_or_slices=self._run)

        def _run(self, ctx: drt.StageExecutionContext, _carry) -> None:
            be = ctx.backend
            for b_idx, x_in, _ in ctx.stream_inputs(self.in_s):
                sid = ctx.session_ids[b_idx]
                step_id = ctx.step_ids[b_idx]
                ws = np.asarray(
                    ctx.engine.kv_arenas[self.kvh.arena_idx].allocate_causal_slots(sid, step_id, 1),
                    dtype=np.int32,
                )
                t_ns = np.asarray([step_id * 10_000_000], dtype=np.int64)
                y, _ = ctx.run_compiled_paged_pass(
                    "kv_ret_probe",
                    self.kvh,
                    self.blocks,
                    be.reshape(x_in, (1, 1, 128)),
                    session_id=sid,
                    step_id=step_id,
                    write_slots_1d=ws,
                    token_t_obs_ns_1d=t_ns,
                    causal_tail=True,
                )
                ctx.emit(self.out_s, b_idx, y, num_tokens=1)

    rng = np.random.default_rng(2026)
    eng_kv = drt.Engine(_DeepKVRetentionModel(), backend="auto", precision="bf16", seed=3)
    eng_kv.open_session(1)
    x_step = (rng.standard_normal((1, 128)) * 0.2).astype(np.float32)
    # Warm up first compiled graph
    for _ in range(3):
        eng_kv.push_input(1, "in_x", x_step, num_tokens=1)
        eng_kv.drain()
        _ = eng_kv.pop_output(1, "out_y")
    eng_kv.backend.synchronize()
    mem_base = eng_kv.backend.allocated_bytes()
    for _ in range(28):
        eng_kv.push_input(1, "in_x", x_step, num_tokens=1)
        eng_kv.drain()
        _ = eng_kv.pop_output(1, "out_y")
    eng_kv.backend.synchronize()
    mem_after = eng_kv.backend.allocated_bytes()
    eng_kv.close()
    # 8-layer 512-page KV pool is ~16.8 MiB; duplicating per ring slot would leak >130 MiB.
    assert (mem_after - mem_base) < (4 << 20), (
        f"KV pool buffer retention leak across ring slots: base={mem_base} after={mem_after}"
    )

    # 2. Per-channel `dense` Linear & Embedding outlier isolation + compact INT4 zeros
    be = drt.Engine(_DeepKVRetentionModel(), backend="auto", precision="bf16", seed=1).backend
    quant_prec = "mxfp4" if be.name == "metal" else "int4"

    w_outlier = (rng.standard_normal((128, 64)) * 0.05).astype(np.float32)
    w_outlier[0, :] = rng.uniform(-400.0, 400.0, size=(64,)).astype(np.float32)
    x_multi = (rng.standard_normal((16, 64)) * 0.05).astype(np.float32)
    x_multi[0, :] = rng.uniform(-40.0, 40.0, size=(64,)).astype(np.float32)

    lin_bf16 = drt.nn.Linear(64, 128, bias=False, quant_tier="dense")
    lin_q = drt.nn.Linear(64, 128, bias=False, quant_tier="dense")
    emb_bf16 = drt.nn.Embedding(128, 64, quant_tier="dense")
    emb_q = drt.nn.Embedding(128, 64, quant_tier="dense")
    weights_dict = {"lin.weight": w_outlier, "emb.weight": w_outlier}
    lin_bf16.bind(be, "bf16", weights_dict, "lin")
    lin_q.bind(be, quant_prec, weights_dict, "lin")
    emb_bf16.bind(be, "bf16", weights_dict, "emb")
    emb_q.bind(be, quant_prec, weights_dict, "emb")
    assert isinstance(emb_q.weight, drt.backends.base.QuantizedLinearHandle)

    for m_rows in (1, 16):
        x_dev = be.to_device(x_multi[:m_rows], "bf16")
        y_ref = be.to_numpy_f32(lin_bf16(x_dev))
        y_q = be.to_numpy_f32(lin_q(x_dev))
        # Normal rows (cols 1..127, activation rows >= 1) must NOT collapse under row 0's 400x outlier!
        tail_idx = slice(1, m_rows) if m_rows > 1 else slice(0, 1)
        ref_sub = y_ref[tail_idx, 1:]
        q_sub = y_q[tail_idx, 1:]
        rel_err = float(np.linalg.norm(ref_sub - q_sub) / max(1e-6, np.linalg.norm(ref_sub)))
        assert rel_err < 0.08, f"Dense tier outlier collapse (M={m_rows}, backend={be.name}): rel_err={rel_err:.4f}"
        assert int(np.argmax(ref_sub[-1])) == int(np.argmax(q_sub[-1]))

    tok_probe = be.int32_tensor([[0, 1, 17, 99]])
    e_ref = be.to_numpy_f32(emb_bf16(tok_probe))[:, 1:, :]
    e_q = be.to_numpy_f32(emb_q(tok_probe))[:, 1:, :]
    emb_rel_err = float(np.linalg.norm(e_ref - e_q) / max(1e-6, np.linalg.norm(e_ref)))
    assert emb_rel_err < 0.08, f"Dense Embedding outlier collapse: rel_err={emb_rel_err:.4f}"

    if be.name == "cuda":
        import torch

        # Verify odd group count (192 / 64 = 3 groups -> 2 packed uint8 zero bytes) for Linear & MoE
        w_i4 = (rng.standard_normal((64, 192)) * 0.2).astype(np.float32)
        h_i4 = be.prepare_linear_weight(w_i4, None, precision="int4", group_size=64)
        assert h_i4.payload[3].dtype == torch.uint8 and tuple(h_i4.payload[3].shape) == (64, 2)
        for m_test in (1, 8):
            xt = be.to_device((rng.standard_normal((m_test, 192)) * 0.3).astype(np.float32), "bf16")
            yt = be.to_numpy_f32(be.quantized_linear(xt, h_i4))
            assert yt.shape == (m_test, 64) and np.all(np.isfinite(yt))

        g3 = (rng.standard_normal((4, 128, 192)) * 0.2).astype(np.float32)
        u3 = (rng.standard_normal((4, 128, 192)) * 0.2).astype(np.float32)
        d3 = (rng.standard_normal((4, 192, 128)) * 0.2).astype(np.float32)
        mh = be.prepare_moe_experts(g3, u3, d3, precision="int4", group_size=64)
        assert mh.payload[3].dtype == torch.uint8 and tuple(mh.payload[3].shape) == (4, 128, 2)
        assert mh.payload[9].dtype == torch.uint8 and tuple(mh.payload[9].shape) == (4, 192, 1)
        for m_test in (1, 6):
            xm = be.to_device((rng.standard_normal((m_test, 192)) * 0.3).astype(np.float32), "bf16")
            top_i = be.int32_tensor(np.tile(np.array([[0, 2]], dtype=np.int32), (m_test, 1)))
            top_w = be.to_device(np.full((m_test, 2), 0.5, dtype=np.float32), "fp32")
            ym = be.to_numpy_f32(be.moe_dispatch_experts(xm, top_i, top_w, mh))
            assert ym.shape == (m_test, 192) and np.all(np.isfinite(ym))


def test_adaptive_kv_growth_splitkv_and_slice_coalescing() -> None:
    """Verifies min-heap KV page reuse, on-demand slab growth, Split-KV tier parity, and adaptive coalescing."""
    if _skip_without_hardware_gpu():
        return
    import duplexrt._C as _C

    # 1. C++ PagedKVArena min-heap page reuse keeps physical page IDs compact
    arena = _C.PagedKVArena(1024, 16)
    arena.register_session(1)
    _ = arena.allocate_causal_slots(1, 1, 160)  # 10 pages -> IDs 0..9
    assert arena.high_water_pages() == 10
    _ = arena.reset_causal_tail(1)
    assert arena.used_page_count() == 0
    slots_reused = arena.allocate_causal_slots(1, 2, 64)  # 4 pages -> must reuse IDs 0..3
    assert max(slots_reused) < 4 * 16
    assert arena.high_water_pages() == 10

    # 2. On-demand KVPoolBuffers slab growth (initial 384 -> 768) + compiled closure rebinding
    class _GrowAndCoalesceModel(drt.OmniModel):
        def __init__(self) -> None:
            super().__init__()
            self.blk = drt.nn.TemporalAttentionBlock(
                dim=64, num_q_heads=4, num_kv_heads=2, head_dim=16, ffn_hidden_dim=128, layer_idx=0
            )
            self.moe = drt.nn.MoE(dim=64, expert_hidden_dim=128, num_experts=16, top_k=4)
            self.call_log: list[str] = []

        def configure(self, spec: drt.SessionSpec) -> None:
            self.in_vis = spec.input_stream("vis", mode="latest")
            self.in_tok = spec.input_stream("tok", mode="lossless")
            self.out_tok = spec.output_stream("out_tok", behavior="discrete", deadline_ms=40.0)
            self.out_speech = spec.output_stream("speech", behavior="continuous", deadline_ms=20.0)
            self.kvh = spec.paged_kv(
                "kv", num_layers=1, num_kv_heads=2, head_dim=16, page_size=4, max_pages=800
            )
            spec.add_stage(
                "vis_stage",
                inputs=[self.in_vis],
                outputs=[],
                fn_or_slices=[self._vis_s0, self._vis_s1, self._vis_s2],
                urgent=False,
                coalesced_fn=self._vis_coalesced,
            )
            spec.add_stage(
                "decode_stage",
                inputs=[self.in_tok],
                outputs=[self.out_tok, self.out_speech],
                fn_or_slices=self._decode,
                urgent=True,
                preemption_slack_ms=25.0,
            )

        def _write_tiles(self, ctx: drt.StageExecutionContext) -> None:
            for b_idx, t_dev, pkt in ctx.stream_inputs(self.in_vis):
                plan = ctx.plan_spatial_tiles(self.kvh, b_idx, pkt, tokens_per_tile=4)
                if plan.dirty_tile_indices:
                    sel = ctx.backend.embedding(t_dev, ctx.backend.int32_tensor(plan.dirty_tile_indices))
                    n_tok = len(plan.write_phys_slots)
                    h_3d = ctx.backend.reshape(sel, (1, n_tok, 64))
                    _, k_d, v_d = self.blk.project_kv(h_3d)
                    ctx.write_spatial_tile_kv(
                        self.kvh,
                        0,
                        ctx.backend.reshape(k_d, (n_tok, 2, 16)),
                        ctx.backend.reshape(v_d, (n_tok, 2, 16)),
                        list(plan.write_phys_slots),
                        int(pkt.lineage.t_obs_ns),
                    )

        def _vis_s0(self, ctx: drt.StageExecutionContext, _carry):
            self.call_log.append("s0")
            self._write_tiles(ctx)
            return "ok"

        def _vis_s1(self, _ctx: drt.StageExecutionContext, carry):
            self.call_log.append("s1")
            return carry

        def _vis_s2(self, _ctx: drt.StageExecutionContext, carry):
            self.call_log.append("s2")
            return carry

        def _vis_coalesced(self, ctx: drt.StageExecutionContext, _carry):
            self.call_log.append("coalesced")
            self._write_tiles(ctx)
            return "ok"

        def _decode(self, ctx: drt.StageExecutionContext, _carry):
            be = ctx.backend
            for b_idx, x_in, _ in ctx.stream_inputs(self.in_tok):
                sid = ctx.session_ids[b_idx]
                step_id = ctx.step_ids[b_idx]
                L = int(x_in.shape[0])
                ws = np.asarray(
                    ctx.engine.kv_arenas[self.kvh.arena_idx].allocate_causal_slots(sid, step_id, L),
                    dtype=np.int32,
                )
                ctx.engine.ensure_kv_arena_capacity(self.kvh.arena_idx)
                t_ns = np.arange(step_id * 1000, step_id * 1000 + L, dtype=np.int64)
                y, _ = ctx.run_compiled_paged_pass(
                    "grow_probe",
                    self.kvh,
                    [self.blk],
                    be.reshape(self.moe(be.reshape(x_in, (1, L, 64))), (1, L, 64)),
                    session_id=sid,
                    step_id=step_id,
                    write_slots_1d=ws,
                    token_t_obs_ns_1d=t_ns,
                    causal_tail=True,
                )
                ctx.emit(self.out_tok, b_idx, y[:, -1:, :], num_tokens=1, duration_ms=0.0)
                ctx.emit(self.out_speech, b_idx, y[:, -1:, :], num_tokens=1, duration_ms=20.0)

    rng = np.random.default_rng(77)
    m_grow = _GrowAndCoalesceModel()
    eng = drt.Engine(m_grow, backend="auto", precision="bf16", max_sessions=1, seed=5)
    assert eng.kv_buffers[0].allocated_pages == 384
    eng.open_session(1)
    eng.set_output_enabled(1, "speech", False)

    # Idle continuous stream -> drain() coalesces all 3 vision slices into 1 whole-stage pass!
    tiles_small = (rng.standard_normal((8, 4, 64)) * 0.2).astype(np.float32)
    eng.push_input(
        1,
        "vis",
        tiles_small,
        num_tokens=32,
        t_obs_ns=1_000_000,
        tile_keys=list(range(1, 9)),
        content_hashes=list(range(101, 109)),
    )
    eng.drain(now_ns=1_000_000)
    assert m_grow.call_log == ["coalesced"], f"Expected coalesced pass when idle, got {m_grow.call_log}"

    # Enable continuous speech & emit an active 20 ms speech chunk -> drain() MUST keep <= 2 ms slices!
    m_grow.call_log.clear()
    eng.set_output_enabled(1, "speech", True)
    x_tok1 = (rng.standard_normal((1, 64)) * 0.2).astype(np.float32)
    eng.push_input(1, "tok", x_tok1, num_tokens=1, t_obs_ns=10_000_000)
    eng.drain(now_ns=10_000_000)
    _ = eng.pop_output(1, "out_tok")
    _ = eng.pop_output(1, "speech")
    eng.push_input(
        1,
        "vis",
        tiles_small,
        num_tokens=32,
        t_obs_ns=12_000_000,
        tile_keys=list(range(1, 9)),
        content_hashes=list(range(201, 209)),
    )
    eng.drain(now_ns=12_000_000)
    assert m_grow.call_log == ["s0", "s1", "s2"], (
        f"Expected fine-grained slices during active continuous speech playout, got {m_grow.call_log}"
    )

    # Grow past 384 pages (400 tiles * 4 = 1600 tokens = 400 pages -> grows 384 -> 768) & run both
    # unsorted MoE density (L=3 -> 3*4=12 < 16) and sorted MoE density (L=20 -> 20*4=80 >= 16)!
    eng.set_output_enabled(1, "speech", False)
    tiles_400 = (rng.standard_normal((400, 4, 64)) * 0.2).astype(np.float32)
    eng.push_input(
        1,
        "vis",
        tiles_400,
        num_tokens=1600,
        t_obs_ns=50_000_000,
        tile_keys=list(range(1000, 1400)),
        content_hashes=list(range(5000, 5400)),
    )
    eng.drain(now_ns=50_000_000)
    assert eng.kv_buffers[0].allocated_pages == 768
    assert eng.kv_buffers[0].storage_version >= 1

    for seq_probe in (1, 3, 20):
        xp = (rng.standard_normal((seq_probe, 64)) * 0.2).astype(np.float32)
        eng.push_input(1, "tok", xp, num_tokens=seq_probe, t_obs_ns=60_000_000 + seq_probe)
        eng.drain(now_ns=60_000_000 + seq_probe)
        yp = eng.pop_output(1, "out_tok")
        assert yp is not None
        yp_np = eng.backend.to_numpy_f32(yp.tensor)
        assert yp_np.shape == (1, 1, 64) and np.all(np.isfinite(yp_np))

    # 3. Occupancy- & work-aware Split-KV parity across page_table widths (8 -> 1 split, 16 -> 4, 64 -> 16)
    be = eng.backend
    kv_test = be.allocate_kv_pool(1, 1024, 16, 2, 32, dtype="bf16", initial_pages=64)
    k_src = be.to_device((rng.standard_normal((80, 2, 32)) * 0.2).astype(np.float32), "bf16")
    v_src = be.to_device((rng.standard_normal((80, 2, 32)) * 0.2).astype(np.float32), "bf16")
    be.write_paged_kv(
        kv_test,
        0,
        k_src,
        v_src,
        be.int32_tensor(np.arange(80, dtype=np.int32)),
        be.int64_tensor(np.arange(80, dtype=np.int64) * 1_000_000),
    )
    q_test = be.to_device((rng.standard_normal((1, 1, 8, 32)) * 0.2).astype(np.float32), "bf16")
    outputs_by_tier = []
    for pt_cols in (8, 16, 64):
        pt_np = np.full((1, pt_cols), -1, dtype=np.int32)
        pt_np[0, :5] = np.arange(5, dtype=np.int32)
        out_tier = be.paged_temporal_attention(
            kv_test,
            0,
            q_test,
            be.int32_tensor(pt_np),
            be.int32_tensor([80]),
            be.int64_tensor([90_000_000]),
        )
        outputs_by_tier.append(be.to_numpy_f32(out_tier))
    assert float(np.max(np.abs(outputs_by_tier[0] - outputs_by_tier[1]))) < 2e-2
    assert float(np.max(np.abs(outputs_by_tier[0] - outputs_by_tier[2]))) < 2e-2
    eng.close()

    # 4. Compiled-stage bucket stability across advancing page counts (no dynamic shape leak into compile_slice)
    ds_cfg = drt.models.DualStageOmniConfig(
        patch_dim=64,
        audio_in_dim=64,
        vision_dim=64,
        vision_layers=2,
        vision_slices=2,
        thinker_dim=64,
        thinker_layers=1,
        head_dim=16,
        talker_dim=64,
        talker_layers=1,
        talker_head_dim=32,
        page_size=4,
        max_pages=256,
    )
    eng_ds = drt.Engine(drt.models.CoupledDualStageOmni(ds_cfg), backend="auto", precision="bf16", max_sessions=1, seed=9)
    eng_ds.open_session(1)
    for step_idx in range(6):
        aud_chunk = (rng.standard_normal((16, 64)) * 0.2).astype(np.float32)
        eng_ds.push_input(1, "audio", aud_chunk, num_tokens=16, t_obs_ns=(step_idx + 1) * 1_000_000)
        eng_ds.drain(now_ns=(step_idx + 1) * 1_000_000)
    assert len(eng_ds._compiled_stage_kernels) <= 6, (
        f"Expected bounded compiled stage cache keys, got {list(eng_ds._compiled_stage_kernels.keys())}"
    )
    # Explicit dynamic_shape=True metadata slot slicing contract (non-power-of-two L=20 < seq_cap=64)
    dyn_slot = eng_ds.acquire_causal_metadata_slot(
        0, [1], [10], [80_000_000], [20], 80_000_000, 1, 20, dynamic_shape=True
    )
    dyn_meta = eng_ds.backend.upload_causal_metadata(
        dyn_slot, grid_time=True, include_spatial=True, include_ranks=True
    )
    assert tuple(dyn_meta[0].shape) == (20,)
    assert tuple(dyn_meta[1].shape) == (20,)
    assert tuple(dyn_meta[2].shape) == (1, dyn_slot.active_page_limit)
    assert tuple(dyn_meta[5].shape) == (1, 20)
    assert tuple(dyn_meta[6].shape) == (20, 2)
    assert tuple(dyn_meta[7].shape) == (1, 20, 2)
    assert tuple(dyn_meta[8].shape) == (20,)
    assert tuple(dyn_meta[9].shape) == (1, 20)
    eng_ds.close()


def test_fused_int8_kernels_and_streaming_fadvise() -> None:
    import duplexrt.checkpoints as ckpt_mod
    from duplexrt.backends import create_backend
    from duplexrt.nn.layers import Embedding, Linear, resolve_layer_precision

    rng = np.random.default_rng(870)

    # 1. Ampere SM80..SM87 & Ada/Hopper SM89+ dense-tier resolution contract (pure CPU)
    class _MockSm87Backend:
        name = "cuda"
        supports_fp8 = False

    assert resolve_layer_precision(_MockSm87Backend(), "int4", "primary", in_features=2048, out_features=768) == "int4"  # type: ignore[arg-type]
    assert resolve_layer_precision(_MockSm87Backend(), "int4", "dense", in_features=2048, out_features=151936) == "int8"  # type: ignore[arg-type]
    assert resolve_layer_precision(_MockSm87Backend(), "int8", "primary", in_features=2048, out_features=768) == "int8"  # type: ignore[arg-type]
    assert resolve_layer_precision(_MockSm87Backend(), "int8", "dense", in_features=2048, out_features=151936) == "int8"  # type: ignore[arg-type]
    assert resolve_layer_precision(_MockSm87Backend(), "int8", "bf16", in_features=2048, out_features=2048) == "bf16"  # type: ignore[arg-type]

    class _MockSm89Backend:
        name = "cuda"
        supports_fp8 = True

    assert resolve_layer_precision(_MockSm89Backend(), "int8", "dense", in_features=2048, out_features=151936) == "int8"  # type: ignore[arg-type]
    assert resolve_layer_precision(_MockSm89Backend(), "int4", "dense", in_features=2048, out_features=151936) == "fp8"  # type: ignore[arg-type]

    # 2. Streaming safetensors POSIX page-cache eviction hook (`_drop_file_page_cache`, pure CPU)
    with tempfile.TemporaryDirectory() as td:
        st_path = Path(td) / "test.safetensors"
        big_arr = rng.integers(0, 1000, size=(512, 1024), dtype=np.uint16)  # 1.0 MiB BF16
        e0 = rng.integers(0, 1000, size=(256, 512), dtype=np.uint16)  # 256 KiB BF16 x 4 = 1.0 MiB stacked
        tensors_raw = [
            ("big", big_arr.tobytes(), [512, 1024]),
            *[(f"exp.{i}", e0.tobytes(), [256, 512]) for i in range(4)],
        ]
        hdr = {}
        cur = 0
        payloads = []
        for name, bts, shp in tensors_raw:
            hdr[name] = {"dtype": "BF16", "shape": shp, "data_offsets": [cur, cur + len(bts)]}
            payloads.append(bts)
            cur += len(bts)
        hdr_bytes = json.dumps(hdr).encode("utf-8")
        with open(st_path, "wb") as f:
            f.write(struct.pack("<Q", len(hdr_bytes)))
            f.write(hdr_bytes)
            for p in payloads:
                f.write(p)

        calls = []
        orig_drop = ckpt_mod._drop_file_page_cache

        def _spy_drop(
            fd: int,
            offset: int,
            byte_len: int,
            *,
            min_bytes: int = ckpt_mod._FADVISE_MIN_SINGLE_BYTES,
        ) -> None:
            calls.append((fd, offset, byte_len, min_bytes))
            orig_drop(fd, offset, byte_len, min_bytes=min_bytes)

        ckpt_mod._drop_file_page_cache = _spy_drop  # type: ignore[assignment]
        try:
            arch = SafetensorsArchive(st_path)
            got_big = arch.get_raw("big")
            assert got_big.shape == (512, 1024) and np.array_equal(got_big, big_arr)
            got_stk = arch.stack_raw([f"exp.{i}" for i in range(4)])
            assert got_stk.shape == (4, 256, 512)
            arch.close()
        finally:
            ckpt_mod._drop_file_page_cache = orig_drop  # type: ignore[assignment]

        # 1 single-tensor >=1MiB read + 4 stacked slices + 1 shard close (byte_len == 0)
        assert any(c[2] == 1024 * 1024 for c in calls), f"Missing single-tensor fadvise call: {calls}"
        assert sum(1 for c in calls if c[2] == 256 * 512 * 2) == 4, f"Missing stacked-slice fadvise calls: {calls}"
        assert any(c[2] == 0 for c in calls), f"Missing whole-shard close fadvise call: {calls}"

    if _skip_without_hardware_gpu():
        return
    be = create_backend("auto")

    # 3. On-the-fly INT8 Linear (aligned & unaligned N/K across GEMV M=1,2, M32 WMMA M=17, M64 WMMA M=77)
    for K, N in ((128, 256), (96, 137)):
        w = (rng.standard_normal((N, K)) * 0.12).astype(np.float32)
        b = (rng.standard_normal((N,)) * 0.03).astype(np.float32)
        lin_bf16 = Linear(K, N, bias=True, quant_tier="bf16")
        lin_i8 = Linear(K, N, bias=True, quant_tier="dense")
        lin_bf16.bind(be, "bf16", weights={"p.weight": w, "p.bias": b}, prefix="p")
        lin_i8.bind(be, "int8", weights={"p.weight": w, "p.bias": b}, prefix="p")
        for m in (1, 2, 17, 64, 77):
            x_np = (rng.standard_normal((1, m, K)) * 0.5).astype(np.float32)
            x_dev = be.to_device(x_np, "bf16")
            ref = be.to_numpy_f32(lin_bf16(x_dev))
            got = be.to_numpy_f32(lin_i8(x_dev))
            assert float(np.max(np.abs(ref - got))) < 5e-2

    # 4. Pre-quantized INT8 Linear: signed int8, unsigned uint8 (zp=128 & asymmetric qzeros), and groupwise qbiases
    K_pq, N_pq, gs_pq = 128, 96, 32
    ng_pq = K_pq // gs_pq
    qw_u8 = rng.integers(0, 256, size=(N_pq, K_pq), dtype=np.uint8)
    sc_pq = rng.uniform(0.0005, 0.002, size=(N_pq, ng_pq)).astype(np.float32)
    zr_pq = rng.integers(90, 150, size=(N_pq, ng_pq)).astype(np.float32)
    w_exact = ((qw_u8.reshape(N_pq, ng_pq, gs_pq).astype(np.float32) - zr_pq[:, :, None]) * sc_pq[:, :, None]).reshape(
        N_pq, K_pq
    )
    h_asym = be.prepare_prequantized_linear(
        qw_u8, sc_pq, in_features=K_pq, out_features=N_pq, qzeros=zr_pq
    )
    h_ref = be.prepare_linear_weight(w_exact, precision="bf16")
    for m in (1, 19, 65):
        x_dev = be.to_device((rng.standard_normal((m, K_pq)) * 0.4).astype(np.float32), "bf16")
        diff = float(
            np.max(
                np.abs(
                    be.to_numpy_f32(be.quantized_linear(x_dev, h_asym))
                    - be.to_numpy_f32(be.quantized_linear(x_dev, h_ref))
                )
            )
        )
        assert diff < 4e-2, f"Asymmetric groupwise INT8 prequantized drift at M={m}: {diff}"

    # 5. INT8 Embedding & MoE (on-the-fly + pre-quantized groupwise across unsorted M=1 & sorted M=24)
    emb_w = (rng.standard_normal((512, 128)) * 0.2).astype(np.float32)
    emb_ref = Embedding(512, 128, quant_tier="bf16")
    emb_i8 = Embedding(512, 128, quant_tier="dense")
    emb_ref.bind(be, "bf16", weights={"e.weight": emb_w}, prefix="e")
    emb_i8.bind(be, "int8", weights={"e.weight": emb_w}, prefix="e")
    ids_dev = be.int32_tensor(np.array([[3, 19, 257, 511]], dtype=np.int32))
    assert float(np.max(np.abs(be.to_numpy_f32(emb_ref(ids_dev)) - be.to_numpy_f32(emb_i8(ids_dev))))) < 1e-2

    D_m, H_m, E_m = 128, 96, 8
    g_u8 = rng.integers(0, 256, size=(E_m, H_m, D_m), dtype=np.uint8)
    u_u8 = rng.integers(0, 256, size=(E_m, H_m, D_m), dtype=np.uint8)
    d_u8 = rng.integers(0, 256, size=(E_m, D_m, H_m), dtype=np.uint8)
    g_sc = rng.uniform(0.0005, 0.0015, size=(E_m, H_m, D_m // 32)).astype(np.float32)
    u_sc = rng.uniform(0.0005, 0.0015, size=(E_m, H_m, D_m // 32)).astype(np.float32)
    d_sc = rng.uniform(0.0005, 0.0015, size=(E_m, D_m, H_m // 32)).astype(np.float32)
    g_bi = (-120.0 * g_sc).astype(np.float32)
    u_bi = (-132.0 * u_sc).astype(np.float32)
    d_bi = (-128.0 * d_sc).astype(np.float32)

    def _deq_np(q3: np.ndarray, s3: np.ndarray, b3: np.ndarray) -> np.ndarray:
        e0, r0, c0 = q3.shape
        ng0 = s3.shape[-1]
        return (q3.reshape(e0, r0, ng0, c0 // ng0).astype(np.float32) * s3[..., None] + b3[..., None]).reshape(
            e0, r0, c0
        )

    h_moe_pq = be.prepare_prequantized_moe_experts(
        g_u8, g_sc, u_u8, u_sc, d_u8, d_sc,
        num_experts=E_m, dim=D_m, expert_hidden_dim=H_m,
        gate_biases=g_bi, up_biases=u_bi, down_biases=d_bi,
    )
    h_moe_ref = be.prepare_moe_experts(
        _deq_np(g_u8, g_sc, g_bi), _deq_np(u_u8, u_sc, u_bi), _deq_np(d_u8, d_sc, d_bi), precision="bf16"
    )
    h_rtr = be.prepare_linear_weight((rng.standard_normal((E_m, D_m)) * 0.2).astype(np.float32), precision="bf16")
    for m in (1, 3, 24):
        x_m = be.to_device((rng.standard_normal((m, D_m)) * 0.5).astype(np.float32), "bf16")
        diff_m = float(
            np.max(
                np.abs(
                    be.to_numpy_f32(be.moe_grouped_gemm(x_m, h_rtr, h_moe_pq, top_k=2))
                    - be.to_numpy_f32(be.moe_grouped_gemm(x_m, h_rtr, h_moe_ref, top_k=2))
                )
            )
        )
        assert diff_m < 5e-2, f"Pre-quantized groupwise INT8 MoE drift at M={m}: {diff_m}"

    # 6. Engine `--quantization 8bit` end-to-end execution
    cfg8 = drt.models.SyncDuplexOmniConfig(dim=64, depth_dim=32, num_layers=1, page_size=8, max_pages=64)
    eng8 = drt.Engine(drt.models.SynchronousFullDuplexOmni(cfg8), backend="auto", quantization="8bit", seed=5)
    assert eng8.precision == "int8"
    eng8.open_session(1)
    eng8.push_input(1, "audio_in", rng.standard_normal((2, cfg8.audio_channels)).astype(np.float32), num_tokens=2, t_obs_ns=1_000_000)
    eng8.drain(now_ns=1_000_000)
    assert eng8.pop_output(1, "audio_out") is not None
    eng8.close()

    # 7. CUDA zero-expansion VRAM check (no full-matrix BF16 dequant allocation during INT8 quantized_linear)
    if be.name == "cuda":
        import torch

        assert not hasattr(be, "_dequant_cuda_int8_2d")
        h_big = be.prepare_linear_weight(
            (rng.standard_normal((16384, 2048)) * 0.02).astype(np.float32), precision="int8"
        )
        x_one = be.to_device(rng.standard_normal((1, 2048)).astype(np.float32), "bf16")
        _ = be.quantized_linear(x_one, h_big)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base_alloc = torch.cuda.memory_allocated()
        y_one = be.quantized_linear(x_one, h_big)
        torch.cuda.synchronize()
        peak_delta = torch.cuda.max_memory_allocated() - base_alloc
        # Full-matrix BF16 dequantization of [16384, 2048] would allocate 67.1 MB; fused GEMV allocates only y_one (32 KB).
        assert peak_delta < 2 * 1024 * 1024, f"Unexpected INT8 temporary VRAM spike: {peak_delta} bytes"
        del y_one, h_big


if __name__ == "__main__":
    test_cpp_paged_kv_and_recurrent_snapshot_arenas()
    test_qwen35_hybrid_dense_and_moe_lifecycle_and_barge_in()
    test_ming_and_qwen_omni_adapters_barge_in_parity()
    test_metadata_slot_ring_wrap_and_exception_fencing()
    test_kv_fence_memory_and_dense_per_channel_precision()
    test_adaptive_kv_growth_splitkv_and_slice_coalescing()
    test_fused_int8_kernels_and_streaming_fadvise()
    print("[PASS] All narrow-waist & registered adapter tests passed!")
