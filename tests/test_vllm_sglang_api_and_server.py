"""Tests for DuplexRT's vLLM/SGLang-aligned Python API (LLM, SamplingParams) and OpenAI HTTP/SSE server."""

from __future__ import annotations

import base64
import importlib.util
import io
import json
from pathlib import Path
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from typing import Any, List, Sequence, Tuple

import numpy as np
from PIL import Image
import pytest

import duplexrt as drt
from duplexrt import (
    BackendDevice,
    ChatSession,
    Engine,
    GenerationOutput,
    LLM,
    ModelFrontendAdapter,
    OmniModel,
    SamplingParams,
    SessionSpec,
    StageExecutionContext,
    create_http_server,
)
from duplexrt.nn.layers import Embedding, Linear, RMSNorm, TemporalAttentionBlock
from duplexrt.sampling import encode_wav_pcm16_bytes, parse_openai_messages, resolve_stateful_message_slice


def _hardware_backend_available() -> bool:
    if sys.platform == "darwin":
        if importlib.util.find_spec("mlx") is None:
            return False
        import mlx.core as mx

        return bool(mx.metal.is_available())
    if not bool(getattr(drt._C, "HAS_CUDA", False)) or importlib.util.find_spec("torch") is None:
        return False
    import torch

    return bool(torch.cuda.is_available() and int(torch.cuda.get_device_capability(0)[0]) >= 8)


def _skip_without_hardware_gpu() -> bool:
    if _hardware_backend_available():
        return False
    pytest.skip("Hardware Metal or CUDA GPU is not available on this runner")
    return True


class _ToyChatFrontend(ModelFrontendAdapter):
    """Deterministic UTF-8 byte-token frontend exercising ChatSession, LLM.generate/chat, and HTTP/SSE serving."""

    eos_token_ids = {0}
    prompt_stream = "text"
    audio_stream = "audio"
    observation_stream = "video"
    continuation_stream = "cont"
    decoded_output_stream = "text"

    def __init__(self, reply: str = "Hello world! </end>") -> None:
        self.reply_bytes = [int(b) for b in reply.encode("utf-8")]
        self.pushed_texts: List[str] = []

    def prepare_input(
        self,
        session_id: int,
        stream_name: str,
        data: Any,
        backend: BackendDevice,
    ) -> Tuple[Any, int, List[int], List[int]]:
        _ = session_id
        if stream_name == "video":
            if isinstance(data, (str, Path)):
                arr = np.asarray(Image.open(data).convert("RGB"), dtype=np.uint8)
            elif isinstance(data, Image.Image):
                arr = np.asarray(data.convert("RGB"), dtype=np.uint8)
            else:
                arr = np.asarray(data, dtype=np.uint8)
            h_hash = int(arr.sum()) & 0x7FFFFFFF
            return backend.int32_tensor([1]), 1, [0], [h_hash]
        if stream_name == "audio":
            return backend.int32_tensor([2]), 1, [], []
        if isinstance(data, str):
            self.pushed_texts.append(data)
            enc = [max(1, int(b)) for b in data.encode("utf-8")] or [32]
            return backend.int32_tensor(enc), len(enc), [], []
        return data, 1, [], []

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return bytes(int(t) & 0xFF for t in token_ids).decode("utf-8", errors="replace")

    def format_tool_response(self, content: str) -> str:
        return f"[TOOL:{content}]"


class _ToyChatOmniModel(OmniModel):
    def __init__(
        self,
        reply: str = "Hello world! </end>",
        *,
        include_speech: bool = True,
        decode_delay_s: float = 0.0,
    ) -> None:
        super().__init__()
        self.frontend = _ToyChatFrontend(reply=reply)
        self.include_speech = include_speech
        self.decode_delay_s = decode_delay_s
        self.processed_video_frames = 0
        self._cursors: dict[int, int] = {}

    def configure(self, spec: SessionSpec) -> None:
        self.s_vid = spec.input_stream("video", mode="latest")
        self.s_aud = spec.input_stream("audio", mode="lossless")
        self.s_txt = spec.input_stream("text", mode="lossless")
        self.s_cont = spec.input_stream("cont", mode="lossless")
        self.o_txt = spec.output_stream("text", behavior="discrete")
        out_streams = [self.o_txt]
        if self.include_speech:
            self.o_spk = spec.output_stream("speech", behavior="continuous", deadline_ms=20.0)
            out_streams.append(self.o_spk)
        else:
            self.o_spk = None
        self.kv = spec.paged_kv("kv", num_layers=1, num_kv_heads=1, head_dim=8, page_size=4, max_pages=64)

        spec.add_stage("obs", [self.s_vid, self.s_aud], [], self._run_obs)
        spec.add_stage("prefill", [self.s_txt], out_streams, self._run_prefill)
        spec.add_stage(
            "decode",
            [self.s_cont],
            out_streams,
            [self._run_decode_slice_0, self._run_decode_slice_1],
        )

    def _run_obs(self, ctx: StageExecutionContext, _carry: Any = None) -> None:
        for b_idx, _t, pkt in ctx.stream_inputs(self.s_vid):
            self.processed_video_frames += 1
            ctx.plan_spatial_tiles(self.kv, b_idx, pkt, tokens_per_tile=4)
        for b_idx, _t, _pkt in ctx.stream_inputs(self.s_aud):
            ctx.acquire_causal_metadata_slot(self.kv, 1, [1], session_ids=[ctx.session_ids[b_idx]])

    def _emit_step(self, ctx: StageExecutionContext, b_idx: int) -> None:
        sid = ctx.session_ids[b_idx]
        idx = self._cursors.get(sid, 0)
        seq = self.frontend.reply_bytes
        tok = seq[idx] if idx < len(seq) else 0
        self._cursors[sid] = idx + 1
        ctx.acquire_causal_metadata_slot(self.kv, 1, [1], session_ids=[sid])
        ctx.emit(self.o_txt, b_idx, ctx.backend.int32_tensor([tok]), num_tokens=1)
        if self.o_spk is not None and ctx.engine.is_output_enabled(sid, "speech") and tok != 0:
            wav = np.full((240,), 0.1, dtype=np.float32)
            ctx.emit(self.o_spk, b_idx, ctx.backend.to_device(wav, "fp32"), num_tokens=1, duration_ms=10.0)

    def _run_prefill(self, ctx: StageExecutionContext, _carry: Any = None) -> None:
        for b_idx, _t, _pkt in ctx.stream_inputs(self.s_txt):
            sid = ctx.session_ids[b_idx]
            self._cursors[sid] = 0
            self._emit_step(ctx, b_idx)

    def _run_decode_slice_0(self, ctx: StageExecutionContext, _carry: Any = None) -> int:
        _ = ctx
        if self.decode_delay_s > 0.0:
            time.sleep(self.decode_delay_s)
        return 1

    def _run_decode_slice_1(self, ctx: StageExecutionContext, _carry: Any = None) -> None:
        if self.decode_delay_s > 0.0:
            time.sleep(self.decode_delay_s)
        for b_idx, _t, _pkt in ctx.stream_inputs(self.s_cont):
            self._emit_step(ctx, b_idx)

    def wrap_session(self, session: Any) -> ChatSession:
        return ChatSession(session, self.frontend)


class _CompiledKVChatModel(OmniModel):
    """Real compiled `TemporalAttentionBlock` + `KVPoolBuffers` + `device_gumbel_sample` model testing cross-thread Metal/CUDA stream safety and stochastic temperature sampling."""

    def __init__(self) -> None:
        super().__init__()
        self.frontend = _ToyChatFrontend()
        self.frontend.audio_stream = None
        self.frontend.observation_stream = None
        self.vocab_size = 96
        self.dim = 64
        self.embed = Embedding(self.vocab_size, self.dim)
        self.blk = TemporalAttentionBlock(self.dim, 4, 2, 16, ffn_hidden_dim=128, layer_idx=0)
        self.norm = RMSNorm(self.dim)
        self.lm_head = Linear(self.dim, self.vocab_size, bias=False, quant_tier="dense")

    def configure(self, spec: SessionSpec) -> None:
        self.s_txt = spec.input_stream("text", mode="lossless")
        self.s_cont = spec.input_stream("cont", mode="lossless")
        self.o_txt = spec.output_stream("text", behavior="discrete")
        self.kv = spec.paged_kv("kv", num_layers=1, num_kv_heads=2, head_dim=16, page_size=8, max_pages=64)
        spec.add_stage("prefill", [self.s_txt], [self.o_txt], self._run_prefill)
        spec.add_stage("decode", [self.s_cont], [self.o_txt], self._run_decode)

    def decode_tokens_printable(self, token_ids: Sequence[int]) -> str:
        return "".join(chr(65 + (int(t) % 26)) for t in token_ids)

    def wrap_session(self, session: Any) -> ChatSession:
        self.frontend.decode_tokens = self.decode_tokens_printable  # type: ignore[method-assign]
        self.frontend.eos_token_ids = set()
        return ChatSession(session, self.frontend)

    def _run_prefill(self, ctx: StageExecutionContext, _carry: Any = None) -> None:
        be = ctx.backend
        for b_idx, tok_t, _pkt in ctx.stream_inputs(self.s_txt):
            sid = int(ctx.session_ids[b_idx])
            step_id = int(ctx.step_ids[b_idx])
            tok_np = np.clip(be.to_numpy_i32(tok_t).reshape(-1), 0, self.vocab_size - 1)
            L = int(tok_np.size)
            ws = np.asarray(
                ctx.engine.kv_arenas[self.kv.arena_idx].allocate_causal_slots(sid, step_id, L),
                dtype=np.int32,
            )
            ctx.engine.ensure_kv_arena_capacity(self.kv.arena_idx)
            t_ns = np.arange(step_id * 1000, step_id * 1000 + L, dtype=np.int64)
            x_emb = self.embed(be.int32_tensor(tok_np.reshape(1, L)))
            h_out, _ = ctx.run_compiled_paged_pass(
                "compiled_kv_prefill",
                self.kv,
                [self.blk],
                x_emb,
                session_id=sid,
                step_id=step_id,
                write_slots_1d=ws,
                token_t_obs_ns_1d=t_ns,
                causal_tail=True,
            )
            logits = be.reshape(self.lm_head(self.norm(h_out[:, L - 1 : L, :])), (1, self.vocab_size))
            tok_dev = ctx.engine.sample_prefill_logits(logits, sid, step_id)
            ctx.emit(self.o_txt, b_idx, tok_dev, num_tokens=1)

    def _run_decode(self, ctx: StageExecutionContext, _carry: Any = None) -> None:
        be = ctx.backend
        inputs = ctx.stream_inputs(self.s_cont)
        if not inputs:
            return
        B_bkt = ctx.batch_bucket
        valid_lens = [1] * ctx.real_batch_size
        tok_0 = be.int32_tensor([int(be.scalar_i32(inputs[0][1])) % self.vocab_size])
        tok_batch = be.reshape(tok_0, (1, 1)) if B_bkt == 1 else be.zeros((B_bkt, 1), dtype="int32")
        slot = ctx.acquire_causal_metadata_slot(self.kv, 1, valid_lens)
        t_obs_grid = slot.token_t_obs_ns_np.reshape(B_bkt, 1)
        t_now_grid = slot.t_now_grid_np
        t_obs_grid.fill(0)
        t_now_grid.fill(0)
        for b_idx in range(ctx.real_batch_size):
            t_step = int(ctx.step_ids[b_idx]) * 1000
            t_obs_grid[b_idx, 0] = t_step
            t_now_grid[b_idx, 0] = t_step
        any_stoch, row_filters = ctx.engine.populate_batch_sampling(
            ctx.session_ids, ctx.step_ids, B_bkt, slot.rng_seeds_np, slot.rng_temps_np
        )
        ws_dev, t_obs_dev, pt_dev, seq_dev, qval_dev, t_now_dev, rng_seeds, rng_temps = (
            be.upload_causal_metadata(
                slot, grid_time=True, include_rng=True, include_rng_temps=True
            )
        )
        kv_pool = ctx.engine.kv_buffers[self.kv.arena_idx]

        def _build_logits():
            def _fn(toks_in, ws, tobs, pt, seql, qval, tnow):
                cur = self.embed(toks_in)
                cur = self.blk.forward_paged(cur, kv_pool, ws, tobs, pt, seql, qval, tnow)
                h_last = be.reshape(self.norm(cur), (int(toks_in.shape[0]), self.dim))
                return self.lm_head(h_last)

            return _fn, [kv_pool]

        next_toks = ctx.engine.run_compiled_decode_with_sampling(
            ctx,
            "compiled_kv_decode",
            any_stoch,
            row_filters,
            _build_logits,
            rng_seeds,
            rng_temps,
            tok_batch,
            ws_dev,
            t_obs_dev,
            pt_dev,
            seq_dev,
            qval_dev,
            t_now_dev,
        )
        for b_idx, _, _ in inputs:
            tok_slice = next_toks if B_bkt == 1 else next_toks[b_idx : b_idx + 1]
            ctx.emit(self.o_txt, b_idx, tok_slice, num_tokens=1)


def test_cpu_sampling_params_and_message_slice_contracts() -> None:
    """Runs unconditionally on CPU-only CI runners without requiring Metal or CUDA."""
    assert LLM is Engine
    sp_pos = SamplingParams(64, temperature=0.7, top_p=0.9, top_k=50, seed=42, stop="</end>")
    assert sp_pos.max_tokens == 64 and sp_pos.max_new_tokens == 64
    assert sp_pos.temperature == 0.7 and sp_pos.top_p == 0.9 and sp_pos.top_k == 50 and sp_pos.seed == 42
    assert sp_pos.stop == ("</end>",)

    sp2 = SamplingParams.coerce({"max_new_tokens": 16, "temperature": 0.5, "top_p": 0.95, "stop": ["A", "B"]})
    assert sp2.max_tokens == 16 and sp2.temperature == 0.5 and sp2.stop == ("A", "B")

    out_view = GenerationOutput(text="ok", token_ids=(1, 2), prompt_tokens=5, completion_tokens=2)
    assert out_view.outputs[0].text == "ok"
    assert out_view["text"] == "ok" and out_view["meta_info"]["prompt_tokens"] == 5

    with pytest.raises(ValueError, match="Conflicting"):
        SamplingParams(max_tokens=10, max_new_tokens=20)
    with pytest.raises(ValueError, match="Conflicting"):
        SamplingParams.coerce(SamplingParams(max_tokens=10), max_new_tokens=20)
    with pytest.raises(ValueError, match="temperature must be >= 0.0"):
        SamplingParams(temperature=-0.1)
    with pytest.raises(ValueError, match="n=1"):
        SamplingParams(n=2)
    with pytest.raises(ValueError, match="presence_penalty"):
        SamplingParams(presence_penalty=0.5)
    with pytest.raises(TypeError, match="Unsupported SamplingParams"):
        SamplingParams.coerce({"unknown_field": 1})
    with pytest.raises(TypeError, match="stop sequence entry"):
        SamplingParams(stop=[None])  # type: ignore[list-item]
    with pytest.raises(TypeError, match="stop_token_ids"):
        SamplingParams(stop_token_ids="123")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="audio must be a bool"):
        SamplingParams(audio="false")  # type: ignore[arg-type]

    m1 = [{"role": "system", "content": "S"}, {"role": "user", "content": "U1"}]
    s0, c0, sigs1 = resolve_stateful_message_slice([], m1)
    assert (s0, c0) == (0, False)
    imgs, auds, txt, is_tool = parse_openai_messages(m1, start_index=s0, is_continuation=c0)
    assert imgs == [] and auds == [] and txt == "S\n\nU1" and not is_tool

    m2 = [*m1, {"role": "assistant", "content": "A1"}, {"role": "user", "content": "U2"}]
    s1, c1, _ = resolve_stateful_message_slice(sigs1, m2)
    assert (s1, c1) == (3, True)
    _, _, txt2, _ = parse_openai_messages(m2, start_index=s1, is_continuation=c1)
    assert txt2 == "U2"


def test_sampling_params_and_llm_aliases() -> None:
    if _skip_without_hardware_gpu():
        return
    with pytest.raises(ValueError, match="must not be empty"):
        LLM("")
    with pytest.raises(TypeError, match="OmniModel"):
        LLM(object())  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tensor_parallel_size=1"):
        LLM(_ToyChatOmniModel("Hi"), tensor_parallel_size=2)

    llm = LLM(
        model_path=_ToyChatOmniModel("Alpha Beta </stop> Tail"),
        dtype="bfloat16",
        quantization="auto",
        trust_remote_code=True,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.9,
        max_model_len=8192,
        max_sessions=2,
    )
    assert llm.precision == "bf16"

    out = llm.generate("Say hi", SamplingParams(64, stop=" </stop>"))
    assert isinstance(out, GenerationOutput)
    assert out.text == "Alpha Beta"
    assert out.outputs[0].text == "Alpha Beta"
    assert out["text"] == "Alpha Beta"
    assert out.prompt_tokens == 6
    assert out.finish_reason == "stop"

    out_len = llm.generate("Say hi", {"max_new_tokens": 5})
    assert out_len.text == "Alpha"
    assert out_len.finish_reason == "length"

    batch = llm.generate(["P1", "P2"], SamplingParams(max_tokens=5))
    assert isinstance(batch, list) and len(batch) == 2
    assert [b.text for b in batch] == ["Alpha", "Alpha"]

    rgb = np.zeros((16, 16, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="Batch image sequence length"):
        llm.generate(["P1", "P2"], image=[rgb, rgb, rgb])

    txt_only_llm = LLM(_ToyChatOmniModel("Text only", include_speech=False), precision="bf16")
    with pytest.raises(ValueError, match="no 'speech' output stream"):
        txt_only_llm.generate("Hi", SamplingParams(max_tokens=8, audio=True))


def test_multibyte_utf8_stop_and_stateful_chat_sessions() -> None:
    if _skip_without_hardware_gpu():
        return
    model = _ToyChatOmniModel("你好世界</end>尾巴", include_speech=False)
    llm = LLM(model, precision="bf16", max_sessions=2)

    with llm.session() as sess:
        pieces = [pkt.text for pkt in sess.stream(sampling_params=SamplingParams(max_tokens=32, stop="</end>")) if pkt.text]
        assert pieces == []
        sess.push("text", "Start")
        pieces = [pkt.text for pkt in sess.stream(sampling_params=SamplingParams(max_tokens=32, stop="</end>")) if pkt.text]
        assert "\ufffd" not in "".join(pieces)
        assert "".join(pieces) == "你好世界"

    model.frontend.pushed_texts.clear()
    with llm.session() as sess:
        r1 = llm.chat(
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Turn1"},
            ],
            SamplingParams(max_tokens=32, stop="</end>"),
            session=sess,
        )
        assert r1.text == "你好世界"
        assert model.frontend.pushed_texts[-1] == "Sys\n\nTurn1"

        r2 = llm.chat(
            [
                {"role": "system", "content": "Sys"},
                {"role": "user", "content": "Turn1"},
                {"role": "assistant", "content": "你好世界"},
                {"role": "user", "content": "Turn2"},
            ],
            SamplingParams(max_tokens=32, stop="</end>"),
            session=sess,
        )
        assert r2.text == "你好世界"
        assert model.frontend.pushed_texts[-1] == "Turn2"

        r3 = llm.chat(
            [{"role": "tool", "content": "ok=1"}],
            SamplingParams(max_tokens=32, stop="</end>"),
            session=sess,
        )
        assert r3.text == "你好世界"
        assert model.frontend.pushed_texts[-1] == "[TOOL:ok=1]"

        with pytest.raises(ValueError, match="Stateful session messages"):
            llm.chat(
                [
                    {"role": "system", "content": "DifferentSys"},
                    {"role": "user", "content": "TurnX"},
                ],
                session=sess,
            )

        sess.reset_causal_tail()
        r_reset = llm.chat(
            [
                {"role": "system", "content": "FreshSys"},
                {"role": "user", "content": "FreshTurn"},
            ],
            SamplingParams(max_tokens=32, stop="</end>"),
            session=sess,
        )
        assert r_reset.text == "你好世界"
        assert model.frontend.pushed_texts[-1] == "FreshSys\n\nFreshTurn"

    f0 = np.full((16, 16, 3), 10, dtype=np.uint8)
    f1 = np.full((16, 16, 3), 40, dtype=np.uint8)
    f2 = np.full((16, 16, 3), 90, dtype=np.uint8)
    model.processed_video_frames = 0
    llm.generate({"prompt": "3 frames", "multi_modal_data": {"video": [f0, f1, f2]}}, max_new_tokens=4)
    assert model.processed_video_frames == 3

    with pytest.raises(TypeError, match="messages must be a list"):
        llm.chat("not a message list")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="prompts must be"):
        llm.generate(b"bytes-not-prompts")  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="multi_modal_data"):
        llm.generate({"prompt": "hi", "multi_modal_data": []})

    other_llm = LLM(_ToyChatOmniModel("Other", include_speech=False), precision="bf16")
    with other_llm.session() as foreign_sess:
        with pytest.raises(ValueError, match="different Engine"):
            llm.generate("hi", session=foreign_sess)
    with pytest.raises(RuntimeError, match="closed"):
        other_llm.generate("hi", session=foreign_sess)

    dangling_sess = other_llm.session()
    assert not dangling_sess.closed
    other_llm.close()
    assert dangling_sess.closed


def test_multimodal_chat_and_openai_http_sse_server() -> None:
    if _skip_without_hardware_gpu():
        return
    llm = drt.LLM(_ToyChatOmniModel("Frame OK!"), max_sessions=4, quantization="none")
    assert llm.precision == "bf16"

    rgb = np.full((32, 32, 3), 120, dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(rgb).save(buf, format="PNG")
    data_uri = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")

    wav_bytes = encode_wav_pcm16_bytes(np.zeros((1600,), dtype=np.float32), sample_rate=16000)
    wav_b64 = base64.b64encode(wav_bytes).decode("ascii")

    chat_res = llm.chat(
        [
            {"role": "system", "content": "Be concise."},
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_uri}},
                    {"type": "input_audio", "input_audio": {"data": wav_b64, "format": "wav"}},
                    {"type": "text", "text": "Check media."},
                ],
            },
        ],
        SamplingParams(max_tokens=32, audio=True),
    )
    assert isinstance(chat_res, GenerationOutput)
    assert chat_res.text == "Frame OK!"
    assert chat_res.audio is not None and chat_res.audio.shape[0] > 0

    httpd, service = create_http_server(
        llm, host="127.0.0.1", port=0, served_model_name="toy-omni", api_key="secret-123"
    )
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    auth_headers = {"Content-Type": "application/json", "Authorization": "Bearer secret-123"}
    try:
        # CORS OPTIONS preflight succeeds without Authorization
        opt_req = urllib.request.Request(f"{base}/v1/chat/completions", method="OPTIONS")
        with urllib.request.urlopen(opt_req, timeout=5) as r:
            assert r.status == 204
            assert r.headers.get("Access-Control-Allow-Origin") == "*"

        # Missing Bearer key returns HTTP 401
        unauth_req = urllib.request.Request(f"{base}/v1/models", method="GET")
        with pytest.raises(urllib.error.HTTPError) as auth_exc:
            urllib.request.urlopen(unauth_req, timeout=5)
        assert auth_exc.value.code == 401

        with urllib.request.urlopen(f"{base}/health", timeout=5) as r:
            health = json.loads(r.read().decode())
            assert health["status"] == "ok" and health["model"] == "toy-omni"

        models_req = urllib.request.Request(f"{base}/v1/models", headers=auth_headers, method="GET")
        with urllib.request.urlopen(models_req, timeout=5) as r:
            models = json.loads(r.read().decode())
            assert models["data"][0]["id"] == "toy-omni"

        # Invalid modalities & corrupt base64 image rejected with HTTP 400 (not 500)
        bad_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps({"messages": [{"role": "user", "content": "Hi"}], "modalities": "audio"}).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc_info:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc_info.value.code == 400

        corrupt_img_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "messages": [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": "data:image/png;base64,bm90LWFuLWltYWdl"}},
                                {"type": "text", "text": "Hi"},
                            ],
                        }
                    ]
                }
            ).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as img_exc:
            urllib.request.urlopen(corrupt_img_req, timeout=5)
        assert img_exc.value.code == 400

        # 1. Non-streaming stateful OpenAI /v1/chat/completions with temperature=0.7, top_p=0.9, image_url & audio
        req_body = {
            "model": "toy-omni",
            "session_id": "cam-session-1",
            "modalities": ["text", "audio"],
            "temperature": 0.7,
            "top_p": 0.9,
            "max_completion_tokens": None,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": data_uri}},
                        {"type": "text", "text": "Turn 1"},
                    ],
                }
            ],
            "max_tokens": 32,
        }
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(req_body).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            cmpl = json.loads(r.read().decode())
            assert r.headers.get("Access-Control-Allow-Origin") == "*"
        assert cmpl["choices"][0]["message"]["content"] == "Frame OK!"
        assert cmpl["usage"]["prompt_tokens"] == 7
        assert cmpl["usage"]["completion_tokens"] == 9
        assert cmpl["usage"]["total_tokens"] == 16
        assert len(base64.b64decode(cmpl["choices"][0]["message"]["audio"]["data"])) > 44

        # 2. Streaming SSE turn with stream_options.include_usage=True
        sse_body = {
            "model": "toy-omni",
            "session_id": "cam-session-1",
            "stream": True,
            "stream_options": {"include_usage": True},
            "messages": [
                *req_body["messages"],
                {"role": "assistant", "content": "Frame OK!"},
                {"role": "user", "content": "Turn 2"},
            ],
            "max_tokens": 5,
        }
        req_sse = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(sse_body).encode("utf-8"),
            headers=auth_headers,
            method="POST",
        )
        sse_pieces: List[str] = []
        saw_done = False
        last_finish = None
        sse_usage = None
        with urllib.request.urlopen(req_sse, timeout=5) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    saw_done = True
                    break
                chunk = json.loads(payload)
                if "usage" in chunk:
                    sse_usage = chunk["usage"]
                if chunk["choices"]:
                    choice = chunk["choices"][0]
                    if choice.get("finish_reason"):
                        last_finish = choice["finish_reason"]
                    delta = choice.get("delta", {})
                    if "content" in delta:
                        sse_pieces.append(delta["content"])
        assert saw_done
        assert "".join(sse_pieces) == "Frame"
        assert last_finish == "length"
        assert sse_usage == {"prompt_tokens": 6, "completion_tokens": 5, "total_tokens": 11}

        # 3. POST /v1/completions + Transfer-Encoding: chunked request body
        cmpl_json = json.dumps({"model": "toy-omni", "prompt": "Legacy prompt", "max_tokens": 5}).encode("utf-8")
        chunked_wire = (
            f"POST /v1/completions HTTP/1.1\r\n"
            f"Host: 127.0.0.1\r\n"
            f"Authorization: Bearer secret-123\r\n"
            f"Content-Type: application/json\r\n"
            f"Transfer-Encoding: chunked\r\n"
            f"Connection: close\r\n\r\n"
            f"{len(cmpl_json):x}\r\n".encode("ascii")
            + cmpl_json
            + b"\r\n0\r\n\r\n"
        )
        with socket.create_connection(("127.0.0.1", port), timeout=5.0) as csock:
            csock.sendall(chunked_wire)
            raw_resp = b""
            while True:
                part = csock.recv(4096)
                if not part:
                    break
                raw_resp += part
        _, _, resp_body = raw_resp.partition(b"\r\n\r\n")
        legacy_obj = json.loads(resp_body.decode("utf-8"))
        assert legacy_obj["object"] == "text_completion"
        assert legacy_obj["choices"][0]["text"] == "Frame"
        assert legacy_obj["usage"]["prompt_tokens"] == len("Legacy prompt")

        # 3b. X-Session-Id request header routes onto the stateful session cleanly
        hdr_turn_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "toy-omni",
                    "messages": [{"role": "user", "content": "Header delta turn"}],
                    "max_tokens": 5,
                }
            ).encode("utf-8"),
            headers={**auth_headers, "X-Session-Id": "cam-session-1"},
            method="POST",
        )
        with urllib.request.urlopen(hdr_turn_req, timeout=5) as r:
            hdr_cmpl = json.loads(r.read().decode())
        assert hdr_cmpl["duplexrt"]["session_id"] == "cam-session-1"
        assert hdr_cmpl["choices"][0]["message"]["content"] == "Frame"

        # 4. Session deletion
        req_del = urllib.request.Request(
            f"{base}/v1/sessions/cam-session-1", headers=auth_headers, method="DELETE"
        )
        with urllib.request.urlopen(req_del, timeout=5) as r:
            del_res = json.loads(r.read().decode())
        assert del_res["deleted"] is True
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()


def test_compiled_kv_multithread_http_and_gumbel_temperature_sampling() -> None:
    """Constructs a real compiled `TemporalAttentionBlock` + `KVPoolBuffers` Engine on the main thread and hits it concurrently from multiple HTTP worker threads with greedy and stochastic temperatures."""
    if _skip_without_hardware_gpu():
        return
    llm = LLM(_CompiledKVChatModel(), precision="bf16", max_sessions=4, seed=7)
    httpd, service = create_http_server(llm, host="127.0.0.1", port=0, served_model_name="compiled-kv")
    port = httpd.server_address[1]
    srv_thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    srv_thread.start()
    base = f"http://127.0.0.1:{port}"

    results: List[str] = []
    errors: List[BaseException] = []
    lock = threading.Lock()

    def _client_worker(worker_idx: int) -> None:
        try:
            temp = 0.0 if (worker_idx % 2 == 0) else 0.85
            req = urllib.request.Request(
                f"{base}/v1/chat/completions",
                data=json.dumps(
                    {
                        "model": "compiled-kv",
                        "session_id": f"kv-sess-{worker_idx}",
                        "temperature": temp,
                        "seed": 100 + worker_idx,
                        "messages": [{"role": "user", "content": f"Hello {worker_idx}"}],
                        "max_tokens": 6,
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=10) as r:
                obj = json.loads(r.read().decode())
            txt = obj["choices"][0]["message"]["content"]
            assert len(txt) == 6
            with lock:
                results.append(txt)
        except BaseException as exc:
            with lock:
                errors.append(exc)

    try:
        workers = [threading.Thread(target=_client_worker, args=(i,)) for i in range(4)]
        for w in workers:
            w.start()
        for w in workers:
            w.join(timeout=15)
        assert not errors, f"Cross-thread compiled KV HTTP requests failed: {errors}"
        assert len(results) == 4
    finally:
        httpd.shutdown()
        httpd.server_close()
        service.close()

    try:
        # Deterministic seed reproducibility for temperature > 0 + top_k/top_p filtering + top_k=1 greedy equivalence
        s1 = llm.generate("Seed test", SamplingParams(8, temperature=0.8, top_k=16, top_p=0.85, seed=999)).text
        s2 = llm.generate("Seed test", SamplingParams(8, temperature=0.8, top_k=16, top_p=0.85, seed=999)).text
        assert len(s1) == 8 and s1 == s2

        g0 = llm.generate("Greedy test", SamplingParams(8, temperature=0.0)).text
        g_tk1 = llm.generate("Greedy test", SamplingParams(8, temperature=0.9, top_k=1, seed=123)).text
        assert g0 == g_tk1
    finally:
        llm.close()


def test_live_mid_sse_barge_in_and_capacity_guards() -> None:
    if _skip_without_hardware_gpu():
        return
    slow_reply = "A" * 60
    llm = LLM(
        _ToyChatOmniModel(slow_reply, include_speech=False, decode_delay_s=0.01),
        precision="bf16",
        max_sessions=1,
    )
    httpd, service = create_http_server(llm, host="127.0.0.1", port=0, served_model_name="slow-omni")
    port = httpd.server_address[1]
    thread = threading.Thread(target=httpd.serve_forever, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"

    first_chunk_evt = threading.Event()
    sse_result: dict[str, Any] = {}

    def _run_sse_client() -> None:
        req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "model": "slow-omni",
                    "session_id": "live-duplex",
                    "stream": True,
                    "messages": [{"role": "user", "content": "Long stream"}],
                    "max_tokens": 60,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        pieces: List[str] = []
        interrupted_flag = False
        with urllib.request.urlopen(req, timeout=5) as r:
            for raw_line in r:
                line = raw_line.decode("utf-8").strip()
                if not line.startswith("data: "):
                    continue
                payload = line[len("data: ") :]
                if payload == "[DONE]":
                    break
                chunk = json.loads(payload)
                delta = chunk["choices"][0].get("delta", {})
                if delta.get("content"):
                    pieces.append(delta["content"])
                    if len(pieces) >= 3:
                        first_chunk_evt.set()
                if chunk.get("duplexrt", {}).get("interrupted"):
                    interrupted_flag = True
        sse_result["text"] = "".join(pieces)
        sse_result["interrupted"] = interrupted_flag

    t_sse = threading.Thread(target=_run_sse_client)
    t_sse.start()
    try:
        assert first_chunk_evt.wait(timeout=3.0), "SSE stream did not emit initial tokens"

        conflict_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {"session_id": "live-duplex", "messages": [{"role": "user", "content": "Overlap"}]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as conflict_exc:
            urllib.request.urlopen(conflict_req, timeout=2)
        assert conflict_exc.value.code == 409

        cap_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {"session_id": "other-sess", "messages": [{"role": "user", "content": "Other"}]}
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as cap_exc:
            urllib.request.urlopen(cap_req, timeout=2)
        assert cap_exc.value.code == 429

        t0 = time.perf_counter()
        barge_req = urllib.request.Request(
            f"{base}/v1/sessions/live-duplex/barge_in",
            data=b"{}",
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(barge_req, timeout=2) as r:
            barge_res = json.loads(r.read().decode())
        barge_elapsed_ms = (time.perf_counter() - t0) * 1000.0
        assert barge_res["session_id"] == "live-duplex"
        assert barge_elapsed_ms < 150.0

        t_sse.join(timeout=2.0)
        assert not t_sse.is_alive()
        assert 3 <= len(sse_result["text"]) < 30
        assert sse_result["interrupted"] is True

        followup_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "session_id": "live-duplex",
                    "messages": [
                        {"role": "user", "content": "Long stream"},
                        {"role": "user", "content": "Short follow-up"},
                    ],
                    "max_tokens": 4,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(followup_req, timeout=5) as r:
            followup_cmpl = json.loads(r.read().decode())
        assert followup_cmpl["choices"][0]["message"]["content"] == "AAAA"

        bad_barge = urllib.request.Request(
            f"{base}/v1/sessions/live-duplex/barge_in",
            data=json.dumps({"prompt": "bad"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as bad_barge_exc:
            urllib.request.urlopen(bad_barge, timeout=2)
        assert bad_barge_exc.value.code == 400

        del_req = urllib.request.Request(f"{base}/v1/sessions/live-duplex", method="DELETE")
        with urllib.request.urlopen(del_req, timeout=2) as r:
            assert json.loads(r.read().decode())["deleted"] is True

        recreated_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "session_id": "live-duplex",
                    "messages": [{"role": "user", "content": "Recreated"}],
                    "max_tokens": 3,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(recreated_req, timeout=5) as r:
            rec_cmpl = json.loads(r.read().decode())
        assert rec_cmpl["choices"][0]["message"]["content"] == "AAA"

        turn2_payload = json.dumps(
            {
                "session_id": "live-duplex",
                "stream": True,
                "messages": [
                    {"role": "user", "content": "Recreated"},
                    {"role": "assistant", "content": "AAA"},
                    {"role": "user", "content": "Turn2 retryable"},
                ],
                "max_tokens": 20,
            }
        ).encode("utf-8")
        sock = socket.create_connection(("127.0.0.1", port), timeout=2.0)
        sock.sendall(
            f"POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: application/json\r\nContent-Length: {len(turn2_payload)}\r\n\r\n".encode("ascii")
            + turn2_payload
        )
        hdr = sock.recv(64)
        assert b"200" in hdr
        sock.close()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            with service._meta_lock:
                entry_chk = service._sessions.get("live-duplex")
                if entry_chk is not None and entry_chk.in_flight == 0:
                    break
            time.sleep(0.01)

        retry_req = urllib.request.Request(
            f"{base}/v1/chat/completions",
            data=json.dumps(
                {
                    "session_id": "live-duplex",
                    "stream": False,
                    "messages": [
                        {"role": "user", "content": "Recreated"},
                        {"role": "assistant", "content": "AAA"},
                        {"role": "user", "content": "Turn2 retryable"},
                    ],
                    "max_tokens": 4,
                }
            ).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(retry_req, timeout=5) as r:
            retry_cmpl = json.loads(r.read().decode())
        assert retry_cmpl["choices"][0]["message"]["content"] == "AAAA"
    finally:
        if t_sse.is_alive():
            t_sse.join(timeout=2.0)
        httpd.shutdown()
        httpd.server_close()
        service.close()
