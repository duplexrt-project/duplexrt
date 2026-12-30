"""Autoregressive Multimodal Chat & Tool Session sitting strictly above pure LiveSession."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
import time
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

import numpy as np

from ..backends.base import BackendDevice
from ..runtime import DeliveredOutput, Engine, LiveSession
from ..sampling import GenerationOutput, SamplingParams


@dataclass
class ChatOutputPacket(DeliveredOutput):
    """Autoregressive chat/stream packet carrying decoded text and float32 NumPy waveform access."""

    token_id: Optional[int] = None
    text: str = ""
    _backend: Optional[BackendDevice] = field(default=None, repr=False, compare=False)
    _audio_cache: Optional[np.ndarray] = field(default=None, repr=False, compare=False)

    def to_numpy(self) -> np.ndarray:
        """Converts `self.tensor` (including device BF16/GPU tensors) to a host float32 NumPy array."""
        if self._backend is not None:
            return self._backend.to_numpy_f32(self.tensor)
        return np.asarray(self.tensor, dtype=np.float32)

    @property
    def audio(self) -> Optional[np.ndarray]:
        """Returns a 1D float32 mono PCM waveform array for `'speech'` packets (or `None` otherwise)."""
        if self.stream_name != "speech":
            return None
        if self._audio_cache is None:
            self._audio_cache = np.ascontiguousarray(self.to_numpy().reshape(-1), dtype=np.float32)
        return self._audio_cache

    @classmethod
    def from_delivered(
        cls,
        pkt: DeliveredOutput,
        *,
        token_id: Optional[int] = None,
        text: str = "",
        backend: Optional[BackendDevice] = None,
    ) -> "ChatOutputPacket":
        return cls(
            session_id=pkt.session_id,
            stream_name=pkt.stream_name,
            tensor=pkt.tensor,
            num_tokens=pkt.num_tokens,
            target_playout_ns=pkt.target_playout_ns,
            duration_ns=pkt.duration_ns,
            min_causal_step=pkt.min_causal_step,
            max_causal_step=pkt.max_causal_step,
            token_id=token_id,
            text=text,
            _backend=backend,
        )


class ModelFrontendAdapter:
    """Model-family frontend adapter translating multimodal inputs and chat turns into session streams."""

    eos_token_ids: Set[int] = set()
    prompt_stream: Optional[str] = None
    audio_stream: Optional[str] = None
    observation_stream: Optional[str] = None
    continuation_stream: Optional[str] = None
    decoded_output_stream: Optional[str] = None

    def is_prompt_stream(self, stream_name: str) -> bool:
        return (self.prompt_stream is not None and stream_name == self.prompt_stream) or (
            self.audio_stream is not None and stream_name == self.audio_stream
        )

    def is_opening_prompt_turn(
        self, session_id: int, stream_name: str, data: Any
    ) -> bool:
        _ = (session_id, data)
        return self.prompt_stream is not None and stream_name == self.prompt_stream

    def coalesce_pending_audio_into_prompt_turn(self, session_id: int) -> bool:
        _ = session_id
        return False

    def flush_pending_audio_tail(self, session_id: int) -> Optional[Tuple[Any, int]]:
        _ = session_id
        return None

    def prepare_input(
        self,
        session_id: int,
        stream_name: str,
        data: Any,
        backend: BackendDevice,
    ) -> Tuple[Any, int, List[int], List[int]]:
        """Returns (device_payload, num_tokens, tile_keys, content_hashes)."""
        raise NotImplementedError

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return ""

    def format_continuation_token(self, token_id: int, backend: BackendDevice) -> Any:
        return backend.int32_tensor([int(token_id)])

    def format_tool_response(self, content: str) -> Any:
        raise NotImplementedError(
            f"{type(self).__name__} does not define a native tool response format"
        )

    def on_input_pushed(self, session_id: int, stream_name: str, step_id: int) -> None:
        _ = (session_id, stream_name, step_id)

    def on_output_token(
        self, session_id: int, step_id: int, token_id: int, is_eos: bool
    ) -> None:
        _ = (session_id, step_id, token_id, is_eos)

    def on_continuation_pushed(self, session_id: int) -> None:
        _ = session_id

    def on_session_closed(self, session_id: int) -> None:
        _ = session_id

    def on_session_barge_in(
        self,
        session_id: int,
        confirmed_step: int,
        *,
        has_active_canvas: Optional[bool] = None,
    ) -> None:
        _ = (session_id, confirmed_step, has_active_canvas)

    def on_session_causal_reset(self, session_id: int) -> None:
        _ = session_id


class ChatSession:
    """Autoregressive multimodal & tool-feedback session layered cleanly over a pure LiveSession."""

    def __init__(self, live_session: LiveSession, frontend: ModelFrontendAdapter) -> None:
        self.live_session = live_session
        self.frontend = frontend
        self._last_acked_by_stream: Dict[str, int] = {}
        self._last_yielded_by_stream: Dict[str, int] = {}
        self._swallowed_terminal_by_stream: Dict[str, Tuple[Optional[int], int]] = {}
        self._pending_obs_drain = False
        self.last_finish_reason: str = "stop"
        self.last_interrupted: bool = False
        self._turn_prompt_tokens: int = 0
        self.last_prompt_tokens: int = 0
        self._deferred_ack_packets: List[ChatOutputPacket] = []
        self._defer_swallowed_ack: bool = False
        self._last_pushed_step: int = 0
        self._chat_message_sigs: List[Tuple[str, str]] = []
        self._chat_sig_snapshots: List[Tuple[int, List[Tuple[str, str]]]] = []
        self.live_session.add_lifecycle_listener(self)

    @property
    def engine(self) -> Engine:
        return self.live_session.engine

    @property
    def session_id(self) -> int:
        return self.live_session.session_id

    @property
    def closed(self) -> bool:
        return bool(self.live_session.closed)

    def _ensure_open(self) -> None:
        if self.live_session.closed:
            raise RuntimeError(f"ChatSession(session_id={self.session_id}) is already closed.")

    def __enter__(self) -> "ChatSession":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        self.live_session.close()

    # --- Lifecycle hooks invoked by Engine via LiveSession listener ---

    def on_engine_barge_in(self, confirmed_step: int) -> None:
        self._pending_obs_drain = self.engine.has_pending_slices(self.session_id)
        self._turn_prompt_tokens = 0
        self._deferred_ack_packets.clear()
        self._last_acked_by_stream.clear()
        self._last_yielded_by_stream.clear()
        self._swallowed_terminal_by_stream.clear()
        self._chat_sig_snapshots = [
            (step_id, sigs)
            for step_id, sigs in self._chat_sig_snapshots
            if step_id <= confirmed_step
        ]
        self._chat_message_sigs = (
            list(self._chat_sig_snapshots[-1][1]) if self._chat_sig_snapshots else []
        )
        obs_s = self.frontend.observation_stream
        has_active_canvas = (
            (
                self.live_session.published_generation(obs_s) > 0
                or self.live_session.has_pending_input(obs_s)
            )
            if obs_s is not None
            else False
        )
        self.frontend.on_session_barge_in(
            self.session_id, confirmed_step, has_active_canvas=has_active_canvas
        )

    def on_engine_causal_reset(self) -> None:
        self._pending_obs_drain = False
        self._turn_prompt_tokens = 0
        self.last_prompt_tokens = 0
        self._deferred_ack_packets.clear()
        self._last_pushed_step = 0
        self._last_acked_by_stream.clear()
        self._last_yielded_by_stream.clear()
        self._swallowed_terminal_by_stream.clear()
        self._chat_sig_snapshots.clear()
        self._chat_message_sigs.clear()
        self.frontend.on_session_causal_reset(self.session_id)

    def record_stateful_chat_sigs(self, sigs: Sequence[Tuple[str, str]]) -> None:
        """Associates `sigs` with the causal `step_id` of the most recently staged turn input."""
        copied = list(sigs)
        self._chat_message_sigs = copied
        self._chat_sig_snapshots.append((self._last_pushed_step, copied))

    def on_engine_session_closed(self) -> None:
        self.frontend.on_session_closed(self.session_id)

    # --- Multimodal input & native tool feedback ---

    def push(
        self,
        stream: str,
        data: Any,
        *,
        num_tokens: int = 1,
        t_obs_ns: Optional[int] = None,
        tile_keys: Sequence[int] = (),
        content_hashes: Sequence[int] = (),
        tile_ttl_ms: float = 0.0,
        dtype: str = "bf16",
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> bool:
        self._ensure_open()
        fe = self.frontend
        if (
            fe.prompt_stream is not None
            and stream == fe.prompt_stream
            and fe.audio_stream is not None
        ):
            if self.live_session.has_pending_input(fe.audio_stream):
                fe.coalesce_pending_audio_into_prompt_turn(self.session_id)
                self._pending_obs_drain = True
            tail_flush = fe.flush_pending_audio_tail(self.session_id)
            if tail_flush is not None:
                tail_pkt, tail_ntok = tail_flush
                tail_step = self.live_session.push(
                    fe.audio_stream,
                    tail_pkt,
                    num_tokens=tail_ntok,
                    t_obs_ns=t_obs_ns,
                    dtype=dtype,
                )
                fe.on_input_pushed(self.session_id, fe.audio_stream, tail_step)
                self._pending_obs_drain = True

        is_prompt = fe.is_prompt_stream(stream)
        opening_turn = fe.is_opening_prompt_turn(self.session_id, stream, data)
        if opening_turn:
            turn_hook = getattr(self.engine.model, "on_prompt_turn_starting", None)
            if callable(turn_hook):
                turn_hook(self.session_id)

        if opening_turn or (is_prompt and self._pending_obs_drain):
            epoch0 = self.engine.barge_in_epoch(self.session_id)
            self.engine.drain(
                between_slice_hook=between_slice_hook, session_id=self.session_id
            )
            if self.engine.barge_in_epoch(self.session_id) != epoch0:
                return False
            self._pending_obs_drain = False

        payload, n_tok, f_keys, f_hashes = fe.prepare_input(
            self.session_id, stream, data, self.engine.backend
        )
        eff_ntok = n_tok if n_tok > 0 else num_tokens
        assigned_step = self.live_session.push(
            stream,
            payload,
            num_tokens=eff_ntok,
            t_obs_ns=t_obs_ns,
            tile_keys=f_keys if f_keys else tile_keys,
            content_hashes=f_hashes if f_hashes else content_hashes,
            tile_ttl_ms=tile_ttl_ms,
            dtype=dtype,
        )
        fe.on_input_pushed(self.session_id, stream, assigned_step)
        self._last_pushed_step = int(assigned_step)
        self._turn_prompt_tokens += int(eff_ntok)
        if not is_prompt:
            self._pending_obs_drain = True
        return True

    def push_visual_frames(
        self,
        frames: Sequence[Any],
        *,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> bool:
        """Pushes one or more visual frames sequentially, draining intermediate frames so `LATEST_FRAME` buffers do not drop earlier frames."""
        self._ensure_open()
        if isinstance(frames, (str, bytes, bytearray)) or not isinstance(frames, Sequence):
            raise TypeError(f"frames must be a sequence of visual frames, got {type(frames).__name__}")
        if len(frames) == 0:
            return True
        obs_s = self.frontend.observation_stream
        if obs_s is None:
            raise ValueError("Visual input was supplied, but this model declares no visual observation stream.")
        epoch0 = self.engine.barge_in_epoch(self.session_id)
        last_idx = len(frames) - 1
        for idx, frame in enumerate(frames):
            if not self.push(obs_s, frame, between_slice_hook=between_slice_hook):
                return False
            if idx < last_idx:
                self.engine.drain(between_slice_hook=between_slice_hook, session_id=self.session_id)
                if self.engine.barge_in_epoch(self.session_id) != epoch0:
                    return False
                self._pending_obs_drain = False
        return True

    def push_tool_response(
        self,
        content: str,
        *,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> bool:
        """Submits real tool/action execution feedback using the model's native template."""
        prm_s = self.frontend.prompt_stream
        if prm_s is None:
            raise RuntimeError(f"{type(self.frontend).__name__} does not declare a prompt_stream")
        return self.push(
            prm_s,
            self.frontend.format_tool_response(content),
            between_slice_hook=between_slice_hook,
        )

    def step_background(
        self,
        max_slices: int = 1,
        *,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> List[DeliveredOutput]:
        """Advances up to `max_slices` background/speech slices without consuming decoded text tokens."""
        self._ensure_open()
        dec_stream = self.frontend.decoded_output_stream
        bg_streams = [s for s in self.live_session.output_streams if s != dec_stream]
        epoch0 = self.engine.barge_in_epoch(self.session_id)
        delivered: List[DeliveredOutput] = []

        def _collect() -> None:
            for sname in bg_streams:
                while True:
                    raw_pkt = self.engine.pop_output(self.session_id, sname)
                    if raw_pkt is None:
                        break
                    pkt = ChatOutputPacket.from_delivered(raw_pkt, backend=self.engine.backend)
                    self._last_yielded_by_stream[sname] = pkt.playout_end_ns
                    delivered.append(pkt)

        _collect()
        n_steps = max(0, int(max_slices))
        for idx in range(n_steps):
            hook_fired = False

            def _wrapped_hook(st_id: int, sl_idx: int) -> None:
                nonlocal hook_fired
                hook_fired = True
                assert between_slice_hook is not None
                between_slice_hook(st_id, sl_idx)

            eff_hook = _wrapped_hook if between_slice_hook is not None else None
            ran = self.engine.step_once(between_slice_hook=eff_hook)
            if self.engine.barge_in_epoch(self.session_id) != epoch0:
                return []
            _collect()
            if not ran:
                self._pending_obs_drain = False
                break
            if between_slice_hook is not None and not hook_fired and (idx + 1) < n_steps:
                between_slice_hook(-1, idx)
                if self.engine.barge_in_epoch(self.session_id) != epoch0:
                    return []
        return delivered

    def stream(
        self,
        *,
        max_new_tokens: Optional[int] = None,
        sampling_params: Optional[Union[SamplingParams, Mapping[str, Any]]] = None,
        stop: Union[str, Sequence[str], None] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        expected_epoch: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> Iterator[ChatOutputPacket]:
        self._ensure_open()
        sp = SamplingParams.coerce(
            sampling_params,
            max_new_tokens=max_new_tokens,
            stop=stop,
            stop_token_ids=stop_token_ids,
            default_max_tokens=128,
        )
        limit = sp.max_tokens
        stop_id_set = set(sp.stop_token_ids)
        stop_strs = sp.stop
        ignore_eos = sp.ignore_eos
        cur_epoch = self.engine.barge_in_epoch(self.session_id)
        epoch0 = expected_epoch if expected_epoch is not None else cur_epoch
        self.last_finish_reason = "stop"
        self.last_interrupted = cur_epoch != epoch0
        self.last_prompt_tokens = self._turn_prompt_tokens
        self._turn_prompt_tokens = 0
        if sp.audio is not None:
            has_speech = "speech" in self.live_session.output_streams
            if sp.audio and not has_speech:
                raise ValueError(
                    "Audio output was requested (SamplingParams(audio=True)), but this model checkpoint has no 'speech' output stream."
                )
            if has_speech and not self.last_interrupted:
                self.set_output_enabled("speech", sp.audio)
        if not self.last_interrupted:
            self.engine.set_session_sampling(
                self.session_id,
                temperature=sp.temperature,
                top_k=sp.top_k,
                top_p=sp.top_p,
                seed=sp.seed,
            )

        def _iter_packets() -> Iterator[ChatOutputPacket]:
            def _aborted() -> bool:
                if self.engine.barge_in_epoch(self.session_id) != epoch0:
                    self.last_interrupted = True
                    return True
                return False

            if _aborted():
                return

            fe = self.frontend
            dec_stream = fe.decoded_output_stream
            cont_stream = fe.continuation_stream
            out_streams = self.live_session.output_streams
            generated_ids: List[int] = []
            decoded_so_far = ""
            emitted_len = 0
            steps = 0
            text_done = False

            def _holdback_len(txt: str) -> int:
                if not stop_strs:
                    return 0
                best = 0
                avail = len(txt) - emitted_len
                for s in stop_strs:
                    max_k = min(len(s) - 1, avail)
                    for k in range(max_k, best, -1):
                        if txt.endswith(s[:k]):
                            best = k
                            break
                return best

            def _drain_ready_outputs() -> Iterator[Tuple[bool, Optional[ChatOutputPacket]]]:
                nonlocal decoded_so_far, emitted_len, steps, text_done
                for sname in out_streams:
                    while True:
                        raw_pkt = self.engine.pop_output(self.session_id, sname)
                        if raw_pkt is None:
                            break
                        if dec_stream is not None and sname == dec_stream:
                            if text_done:
                                self._record_swallowed_terminal(sname, raw_pkt.playout_end_ns)
                                yield True, None
                                continue
                            tok_id = self.engine.backend.scalar_i32(raw_pkt.tensor)
                            is_eos = (not ignore_eos and tok_id in fe.eos_token_ids) or (tok_id in stop_id_set)
                            fe.on_output_token(
                                self.session_id, raw_pkt.max_causal_step, tok_id, is_eos
                            )
                            if is_eos:
                                self.last_finish_reason = "stop"
                                text_done = True
                                if tok_id not in fe.eos_token_ids:
                                    self.engine.notify_generation_limit(self.session_id)
                                if emitted_len < len(decoded_so_far):
                                    tail = decoded_so_far[emitted_len:]
                                    emitted_len = len(decoded_so_far)
                                    pkt = ChatOutputPacket.from_delivered(
                                        raw_pkt, token_id=None, text=tail, backend=self.engine.backend
                                    )
                                    self._last_yielded_by_stream[sname] = pkt.playout_end_ns
                                    yield True, pkt
                                    if _aborted():
                                        return
                                else:
                                    self._record_swallowed_terminal(sname, raw_pkt.playout_end_ns)
                                    yield True, None
                                continue
                            generated_ids.append(tok_id)
                            full_txt = fe.decode_tokens(generated_ids)
                            valid_txt = full_txt.rstrip("\ufffd")
                            decoded_so_far = valid_txt
                            steps += 1
                            hit_limit = steps >= limit
                            stop_cut: Optional[int] = None
                            if stop_strs and valid_txt:
                                hits = [idx for s in stop_strs if (idx := valid_txt.find(s)) != -1]
                                if hits:
                                    stop_cut = min(hits)

                            if stop_cut is not None:
                                piece = valid_txt[emitted_len:stop_cut] if stop_cut > emitted_len else ""
                                emitted_len = max(emitted_len, stop_cut)
                                self.last_finish_reason = "stop"
                                text_done = True
                                self.engine.notify_generation_limit(self.session_id)
                                if not piece:
                                    self._record_swallowed_terminal(sname, raw_pkt.playout_end_ns)
                                    yield True, None
                                    continue
                                pkt = ChatOutputPacket.from_delivered(
                                    raw_pkt, token_id=tok_id, text=piece, backend=self.engine.backend
                                )
                                self._last_yielded_by_stream[sname] = pkt.playout_end_ns
                                yield True, pkt
                                if _aborted():
                                    return
                                continue

                            if hit_limit:
                                piece = valid_txt[emitted_len:]
                                emitted_len = len(valid_txt)
                            elif full_txt.endswith("\ufffd"):
                                piece = ""
                            else:
                                safe_end = len(valid_txt) - _holdback_len(valid_txt)
                                piece = valid_txt[emitted_len:safe_end]
                                emitted_len = safe_end

                            pkt = ChatOutputPacket.from_delivered(
                                raw_pkt, token_id=tok_id, text=piece, backend=self.engine.backend
                            )
                            self._last_yielded_by_stream[sname] = pkt.playout_end_ns
                            yield True, pkt
                            if _aborted():
                                return
                            if hit_limit:
                                self.last_finish_reason = "length"
                                text_done = True
                                self.engine.notify_generation_limit(self.session_id)
                                continue
                            if cont_stream is not None:
                                cont = fe.format_continuation_token(tok_id, self.engine.backend)
                                self.engine.push_input(
                                    self.session_id, cont_stream, cont, num_tokens=1
                                )
                                fe.on_continuation_pushed(self.session_id)
                        else:
                            if dec_stream is None:
                                steps += 1
                            pkt = ChatOutputPacket.from_delivered(raw_pkt, backend=self.engine.backend)
                            self._last_yielded_by_stream[sname] = pkt.playout_end_ns
                            yield True, pkt
                            if _aborted():
                                return
                            if dec_stream is None and steps >= limit:
                                self.last_finish_reason = "length"
                                return

            while True:
                if dec_stream is None and steps >= limit:
                    self.last_finish_reason = "length"
                    break
                emitted_any = False

                for _saw, out_pkt in _drain_ready_outputs():
                    emitted_any = True
                    if out_pkt is not None:
                        yield out_pkt
                        if _aborted():
                            return
                        if dec_stream is None and steps >= limit:
                            self.last_finish_reason = "length"
                            return
                if _aborted():
                    return

                while self.engine._step_once_with_hook(
                    between_slice_hook=between_slice_hook,
                    allow_coalesce=(between_slice_hook is None),
                ):
                    if _aborted():
                        return
                    for _saw, out_pkt in _drain_ready_outputs():
                        emitted_any = True
                        if out_pkt is not None:
                            yield out_pkt
                            if _aborted():
                                return
                            if dec_stream is None and steps >= limit:
                                self.last_finish_reason = "length"
                                return
                    if _aborted():
                        return
                if not emitted_any or (dec_stream is not None and text_done):
                    break

        return _iter_packets()

    def _push_multimodal_turn_inputs(
        self,
        prompt: Optional[Any],
        stream_inputs: Dict[str, Any],
        *,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> None:
        fe = self.frontend
        prm_s = fe.prompt_stream
        obs_s = fe.observation_stream
        for s_name, s_val in stream_inputs.items():
            if s_val is not None and not fe.is_prompt_stream(s_name):
                if obs_s is not None and s_name == obs_s and isinstance(s_val, (list, tuple)):
                    self.push_visual_frames(s_val, between_slice_hook=between_slice_hook)
                else:
                    self.push(s_name, s_val, between_slice_hook=between_slice_hook)
        for s_name, s_val in stream_inputs.items():
            if s_val is not None and fe.is_prompt_stream(s_name) and s_name != prm_s:
                self.push(s_name, s_val, between_slice_hook=between_slice_hook)
        if prompt is not None:
            if prm_s is None:
                raise RuntimeError(f"{type(fe).__name__} does not declare a prompt_stream")
            self.push(prm_s, prompt, between_slice_hook=between_slice_hook)
        elif prm_s is not None and prm_s in stream_inputs and stream_inputs[prm_s] is not None:
            self.push(prm_s, stream_inputs[prm_s], between_slice_hook=between_slice_hook)

    def run_turn(
        self,
        prompt: Optional[Any] = None,
        *,
        sampling_params: Optional[Union[SamplingParams, Mapping[str, Any]]] = None,
        max_new_tokens: Optional[int] = None,
        ack: bool = True,
        turn_start_t: Optional[float] = None,
        expected_epoch: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
        **stream_inputs: Any,
    ) -> GenerationOutput:
        """Executes a single turn and returns structured text, optional 24 kHz audio, and latency metrics."""
        self._ensure_open()
        sp = SamplingParams.coerce(
            sampling_params,
            max_new_tokens=max_new_tokens,
            default_max_tokens=128,
        )
        t0 = turn_start_t if turn_start_t is not None else time.perf_counter()
        if prompt is not None or stream_inputs:
            self.engine.set_session_sampling(
                self.session_id,
                temperature=sp.temperature,
                top_k=sp.top_k,
                top_p=sp.top_p,
                seed=sp.seed,
            )
            self._push_multimodal_turn_inputs(
                prompt, stream_inputs, between_slice_hook=between_slice_hook
            )

        text_chunks: List[str] = []
        tok_ids: List[int] = []
        audio_chunks: List[np.ndarray] = []
        deferred: List[ChatOutputPacket] = []
        self._deferred_ack_packets.clear()
        ttft_ms: Optional[float] = None
        ttfa_ms: Optional[float] = None

        prev_defer = self._defer_swallowed_ack
        self._defer_swallowed_ack = not ack
        try:
            for pkt in self.stream(
                sampling_params=sp,
                expected_epoch=expected_epoch,
                between_slice_hook=between_slice_hook,
            ):
                now_ms = (time.perf_counter() - t0) * 1000.0
                if ack:
                    self.ack(pkt)
                else:
                    deferred.append(pkt)
                if pkt.stream_name == "speech":
                    if ttfa_ms is None:
                        ttfa_ms = now_ms
                    if pkt.audio is not None and pkt.audio.size > 0:
                        audio_chunks.append(pkt.audio)
                else:
                    if pkt.token_id is not None:
                        tok_ids.append(int(pkt.token_id))
                        if ttft_ms is None:
                            ttft_ms = now_ms
                    if pkt.text:
                        text_chunks.append(pkt.text)
        finally:
            self._defer_swallowed_ack = prev_defer

        if not ack and not self.last_interrupted:
            self._deferred_ack_packets = deferred
        elif self.last_interrupted:
            self._deferred_ack_packets.clear()
            self._swallowed_terminal_by_stream.clear()

        total_s = max(1e-6, time.perf_counter() - t0)
        eff_ttft = ttft_ms if ttft_ms is not None else (total_s * 1000.0)
        decode_s = max(1e-6, total_s - (eff_ttft / 1000.0))
        n_tok = len(tok_ids)
        tok_s = (max(0, n_tok - 1) / decode_s) if n_tok > 1 else (n_tok / total_s)
        active_pages = sum(a.session_active_pages(self.session_id) for a in self.engine.kv_arenas)
        full_audio = np.concatenate(audio_chunks) if audio_chunks else None
        return GenerationOutput(
            text="".join(text_chunks),
            token_ids=tuple(tok_ids),
            finish_reason=self.last_finish_reason,
            audio=full_audio,
            sample_rate=24000,
            ttft_ms=eff_ttft,
            ttfa_ms=ttfa_ms,
            tokens_per_sec=tok_s,
            prompt_tokens=self.last_prompt_tokens,
            completion_tokens=n_tok,
            active_kv_pages=active_pages,
        )

    def ack_deferred_turn(self) -> None:
        """Acknowledges packets and deferred terminal watermarks collected during `run_turn(..., ack=False)`."""
        pending = list(self._deferred_ack_packets)
        self._deferred_ack_packets.clear()
        for pkt in pending:
            self.ack(pkt)
        for sname, (req_prior, term_end_ns) in list(self._swallowed_terminal_by_stream.items()):
            prev_acked = self._last_acked_by_stream.get(sname)
            if req_prior is None or (prev_acked is not None and prev_acked >= req_prior):
                self._swallowed_terminal_by_stream.pop(sname, None)
                self._last_acked_by_stream[sname] = term_end_ns
                self.live_session.ack(sname, played_until_ns=term_end_ns)

    def generate(
        self,
        prompt: Optional[Any] = None,
        *,
        max_new_tokens: Optional[int] = None,
        sampling_params: Optional[Union[SamplingParams, Mapping[str, Any]]] = None,
        ack: bool = True,
        **stream_inputs: Any,
    ) -> str:
        return self.run_turn(
            prompt,
            sampling_params=sampling_params,
            max_new_tokens=max_new_tokens,
            ack=ack,
            **stream_inputs,
        ).text

    def _record_swallowed_terminal(self, stream_name: str, terminal_end_ns: int) -> None:
        prior_yielded = self._last_yielded_by_stream.get(stream_name)
        prev_acked = self._last_acked_by_stream.get(stream_name)
        if not self._defer_swallowed_ack and (
            prior_yielded is None or (prev_acked is not None and prev_acked >= prior_yielded)
        ):
            self._swallowed_terminal_by_stream.pop(stream_name, None)
            self._last_acked_by_stream[stream_name] = terminal_end_ns
            self.live_session.ack(stream_name, played_until_ns=terminal_end_ns)
            return
        existing = self._swallowed_terminal_by_stream.get(stream_name)
        hi_end = max(terminal_end_ns, existing[1]) if existing is not None else terminal_end_ns
        if self._defer_swallowed_ack and (
            prior_yielded is None or (prev_acked is not None and prev_acked >= prior_yielded)
        ):
            req_prior = None
        else:
            req_prior = (
                existing[0]
                if (existing is not None and existing[0] is not None)
                else prior_yielded
            )
        self._swallowed_terminal_by_stream[stream_name] = (req_prior, hi_end)

    def set_output_enabled(self, stream: str, enabled: bool) -> None:
        if not enabled:
            self._last_acked_by_stream.pop(stream, None)
            self._last_yielded_by_stream.pop(stream, None)
            self._swallowed_terminal_by_stream.pop(stream, None)
        self.live_session.set_output_enabled(stream, enabled)

    def is_output_enabled(self, stream: str) -> bool:
        return self.live_session.is_output_enabled(stream)

    def has_pending_input(self, stream: Optional[str] = None) -> bool:
        return self.live_session.has_pending_input(stream)

    def is_stream_committed(self, stream: str) -> bool:
        return self.live_session.is_stream_committed(stream)

    def pushed_generation(self, stream: str) -> int:
        return self.live_session.pushed_generation(stream)

    def published_generation(self, stream: str) -> int:
        return self.live_session.published_generation(stream)

    def committed_generation(self, stream: str) -> int:
        return self.live_session.committed_generation(stream)

    def ack(
        self,
        packet_or_stream: Union[DeliveredOutput, str],
        played_until_ns: Optional[int] = None,
    ) -> int:
        if isinstance(packet_or_stream, DeliveredOutput):
            sname = packet_or_stream.stream_name
            val_ns = int(packet_or_stream.playout_end_ns)
        else:
            if played_until_ns is None:
                raise ValueError("played_until_ns is required when acknowledging by stream name")
            sname = packet_or_stream
            val_ns = int(played_until_ns)

        swallowed = self._swallowed_terminal_by_stream.get(sname)
        if swallowed is not None:
            req_prior, term_end_ns = swallowed
            if req_prior is None or val_ns >= req_prior:
                val_ns = max(val_ns, term_end_ns)
                self._swallowed_terminal_by_stream.pop(sname, None)

        self._last_acked_by_stream[sname] = val_ns
        return self.live_session.ack(sname, played_until_ns=val_ns)

    def reset_causal_tail(self) -> int:
        self._ensure_open()
        return self.live_session.reset_causal_tail()

    def barge_in(
        self,
        prompt: Optional[Any] = None,
        *,
        interrupt_ns: Optional[int] = None,
        **stream_inputs: Any,
    ) -> Any:
        self._ensure_open()
        plan = self.live_session.barge_in(interrupt_ns=interrupt_ns)
        self._push_multimodal_turn_inputs(prompt, stream_inputs)
        return plan
