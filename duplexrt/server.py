"""OpenAI-compatible HTTP/SSE server with stateful streaming sessions and mid-turn barge-in."""

from __future__ import annotations

import argparse
import base64
from collections import OrderedDict, deque
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import sys
import threading
import time
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple
from urllib.parse import unquote, urlparse

import numpy as np

from .models.chat_session import ChatSession
from .runtime import Engine
from .sampling import (
    SamplingParams,
    coalesce_audio_inputs,
    decode_image_input,
    encode_wav_pcm16_bytes,
    parse_openai_messages,
    resolve_stateful_message_slice,
)

_MAX_HTTP_BODY_BYTES = 64 * 1024 * 1024


class SessionConflictError(RuntimeError):
    """Raised when a stateful session already has an in-flight turn or was concurrently preempted."""


class SessionCapacityError(RuntimeError):
    """Raised when all `max_sessions` engine slots are actively executing in flight."""


class _GPUWorkItem:
    __slots__ = ("fn", "done", "result", "error")

    def __init__(self, fn: Callable[[], Any]) -> None:
        self.fn = fn
        self.done = threading.Event()
        self.result: Any = None
        self.error: Optional[BaseException] = None

    def run(self) -> None:
        try:
            self.result = self.fn()
        except BaseException as exc:
            self.error = exc
        finally:
            self.done.set()


class _SingleThreadGPUExecutor:
    """Executes all Engine/ChatSession GPU work on one persistent OS thread (preserving thread-local Metal/CUDA streams) while draining urgent barge-in tasks at <= 2 ms slice boundaries."""

    def __init__(self, on_thread_start: Optional[Callable[[], None]] = None) -> None:
        self._on_thread_start = on_thread_start
        self._cond = threading.Condition(threading.Lock())
        self._slice_urgent: Deque[_GPUWorkItem] = deque()
        self._priority: Deque[_GPUWorkItem] = deque()
        self._normal: Deque[_GPUWorkItem] = deque()
        self._stopped = False
        self._thread = threading.Thread(
            target=self._loop, name="duplexrt-gpu-worker", daemon=True
        )
        self._thread.start()

    def _loop(self) -> None:
        if self._on_thread_start is not None:
            self._on_thread_start()
        while True:
            with self._cond:
                while not (
                    self._slice_urgent or self._priority or self._normal or self._stopped
                ):
                    self._cond.wait()
                if self._slice_urgent:
                    item = self._slice_urgent.popleft()
                elif self._priority:
                    item = self._priority.popleft()
                elif self._normal:
                    item = self._normal.popleft()
                else:
                    return
            item.run()

    def _submit(self, queue: Deque[_GPUWorkItem], fn: Callable[[], Any]) -> Any:
        if threading.current_thread() is self._thread:
            return fn()
        item = _GPUWorkItem(fn)
        with self._cond:
            if self._stopped:
                raise RuntimeError("DuplexRT GPU worker has been shut down.")
            queue.append(item)
            self._cond.notify()
        item.done.wait()
        if item.error is not None:
            raise item.error
        return item.result

    def submit_normal(self, fn: Callable[[], Any]) -> Any:
        return self._submit(self._normal, fn)

    def submit_priority(self, fn: Callable[[], Any]) -> Any:
        return self._submit(self._priority, fn)

    def submit_slice_urgent(self, fn: Callable[[], Any]) -> Any:
        return self._submit(self._slice_urgent, fn)

    def slice_preempt_hook(self, _stage_id: int, _slice_idx: int) -> None:
        """Invoked on `_thread` between 2 ms slices to service pending `/barge_in` requests immediately."""
        if not self._slice_urgent:
            return
        while True:
            with self._cond:
                if not self._slice_urgent:
                    return
                item = self._slice_urgent.popleft()
            item.run()

    def shutdown(self) -> None:
        with self._cond:
            self._stopped = True
            self._cond.notify_all()
        if threading.current_thread() is not self._thread:
            self._thread.join(timeout=2.0)


@dataclass
class _ManagedSession:
    session: Optional[ChatSession] = None
    in_flight: int = 0
    pending_delete: bool = False
    slot_released: bool = False
    last_used_t: float = 0.0


class DuplexRTService:
    """Thread-safe serving coordinator wrapping a DuplexRT Engine with <= 2 ms slice preemption."""

    def __init__(
        self,
        engine: Engine,
        *,
        served_model_name: Optional[str] = None,
        api_key: Optional[str] = None,
    ) -> None:
        self.engine = engine
        self.served_model_name = served_model_name or engine.model_id
        self.api_key: Optional[str] = (api_key.strip() or None) if isinstance(api_key, str) else None
        self.created_ts = int(time.time())
        self._meta_lock = threading.Condition(threading.Lock())
        self._gpu = _SingleThreadGPUExecutor(
            on_thread_start=self.engine.backend.bind_current_thread
        )
        self._reserved_slots = 0
        self._sessions: "OrderedDict[str, _ManagedSession]" = OrderedDict()

    def close(self) -> None:
        with self._meta_lock:
            idle_entries: List[Tuple[_ManagedSession, Optional[ChatSession]]] = []
            busy_entries: List[Tuple[_ManagedSession, Optional[ChatSession]]] = []
            for entry in self._sessions.values():
                if entry.in_flight > 0:
                    entry.pending_delete = True
                    busy_entries.append((entry, entry.session))
                else:
                    idle_entries.append((entry, entry.session))
                    entry.session = None
            self._sessions.clear()

        def _abort_busy() -> None:
            for _entry, busy_sess in busy_entries:
                if busy_sess is not None and not busy_sess.closed:
                    busy_sess.barge_in()

        def _close_idle() -> int:
            count = 0
            for entry, idle_sess in idle_entries:
                if idle_sess is not None and not idle_sess.closed:
                    idle_sess.close()
                entry.slot_released = True
                count += 1
            return count

        try:
            if busy_entries:
                self._gpu.submit_slice_urgent(_abort_busy)
            if idle_entries:
                closed_count = int(self._gpu.submit_priority(_close_idle))
                if closed_count > 0:
                    with self._meta_lock:
                        self._reserved_slots = max(0, self._reserved_slots - closed_count)
                        self._meta_lock.notify_all()
            if busy_entries:
                deadline = time.monotonic() + 2.0
                with self._meta_lock:
                    while any(not e.slot_released for e, _ in busy_entries):
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._meta_lock.wait(timeout=rem)
            self._gpu.submit_priority(
                lambda: self.engine.backend.materialize_state_tree(self.engine)
            )
        finally:
            self._gpu.shutdown()

    def health_payload(self) -> Dict[str, Any]:
        with self._meta_lock:
            reserved = self._reserved_slots
        return {
            "status": "ok",
            "model": self.served_model_name,
            "backend": self.engine.backend.name,
            "precision": self.engine.precision,
            "active_sessions": reserved,
            "max_sessions": self.engine.max_sessions,
        }

    def models_payload(self) -> Dict[str, Any]:
        return {
            "object": "list",
            "data": [
                {
                    "id": self.served_model_name,
                    "object": "model",
                    "created": self.created_ts,
                    "owned_by": "duplexrt",
                }
            ],
        }

    def _evict_one_idle_locked(self) -> Optional[ChatSession]:
        """Pops the oldest idle (`in_flight == 0`) session under `_meta_lock`, transferring its reserved slot."""
        for sid, candidate in list(self._sessions.items()):
            if candidate.in_flight == 0:
                self._sessions.pop(sid)
                return candidate.session
        raise SessionCapacityError(
            f"All {self.engine.max_sessions} engine session slot(s) are currently busy in flight; "
            "increase --max-sessions or delete/interrupt an active session."
        )

    def delete_session(self, ext_id: str) -> bool:
        sess_to_close: Optional[ChatSession] = None
        sess_to_abort: Optional[ChatSession] = None
        release_idle_slot = False
        wait_for_entry: Optional[_ManagedSession] = None
        with self._meta_lock:
            entry = self._sessions.pop(ext_id, None)
            if entry is None:
                return False
            if entry.in_flight > 0:
                entry.pending_delete = True
                sess_to_abort = entry.session
                wait_for_entry = entry
            else:
                entry.slot_released = True
                sess_to_close = entry.session
                release_idle_slot = True

        if release_idle_slot:
            try:
                if sess_to_close is not None:
                    self._gpu.submit_priority(
                        lambda: sess_to_close.close() if not sess_to_close.closed else None
                    )
            finally:
                with self._meta_lock:
                    self._reserved_slots = max(0, self._reserved_slots - 1)
                    self._meta_lock.notify_all()
        else:
            if sess_to_abort is not None:
                self._gpu.submit_slice_urgent(
                    lambda: sess_to_abort.barge_in() if not sess_to_abort.closed else None
                )
            if wait_for_entry is not None:
                deadline = time.monotonic() + 2.0
                with self._meta_lock:
                    while not wait_for_entry.slot_released:
                        rem = deadline - time.monotonic()
                        if rem <= 0.0:
                            break
                        self._meta_lock.wait(timeout=rem)
        return True

    def barge_in_session(self, ext_id: str, body: Dict[str, Any]) -> Dict[str, Any]:
        if "prompt" in body and body["prompt"] is not None:
            raise ValueError(
                "POST /v1/sessions/<id>/barge_in only rewinds causal state (and optional 'image_url' canvas); "
                "send the next user prompt or audio turn to POST /v1/chat/completions."
            )
        if "input_audio" in body and body["input_audio"] is not None:
            raise ValueError(
                "POST /v1/sessions/<id>/barge_in does not queue 'input_audio'; "
                "send follow-up audio turns to POST /v1/chat/completions."
            )
        interrupt_ns = body.get("interrupt_ns")
        if interrupt_ns is not None:
            if isinstance(interrupt_ns, bool) or not isinstance(interrupt_ns, (int, np.integer)):
                raise TypeError("interrupt_ns must be an integer nanosecond timestamp")
            interrupt_ns = int(interrupt_ns)

        decoded_image = (
            decode_image_input(body["image_url"])
            if ("image_url" in body and body["image_url"] is not None)
            else None
        )

        with self._meta_lock:
            entry = self._sessions.get(ext_id)
            if entry is None or entry.pending_delete or entry.session is None:
                raise KeyError(f"Unknown session_id '{ext_id}'")
            entry.last_used_t = time.monotonic()
            sess = entry.session

        def _do_barge_in() -> Dict[str, Any]:
            with self._meta_lock:
                still_alive = (
                    self._sessions.get(ext_id) is entry
                    and not entry.pending_delete
                    and entry.session is sess
                    and not sess.closed
                )
            if not still_alive:
                raise KeyError(f"Unknown session_id '{ext_id}'")
            kwargs: Dict[str, Any] = {}
            if decoded_image is not None:
                obs_s = sess.frontend.observation_stream
                if obs_s is None:
                    raise ValueError("image_url supplied, but this model declares no visual observation stream")
                kwargs[obs_s] = decoded_image
            plan = sess.barge_in(None, interrupt_ns=interrupt_ns, **kwargs)
            return {
                "session_id": ext_id,
                "confirmed_step": int(plan.confirmed_step),
                "dropped_payloads": len(plan.dropped_payloads),
                "rollback_us": round(float(plan.rollback_duration_ns) / 1e3, 2),
            }

        return self._gpu.submit_slice_urgent(_do_barge_in)

    @staticmethod
    def _parse_sampling_and_modalities(body: Dict[str, Any]) -> Tuple[SamplingParams, bool, str, bool]:
        max_tok = body.get("max_completion_tokens")
        if max_tok is None:
            max_tok = body.get("max_tokens")
        if max_tok is None:
            max_tok = 128
        if isinstance(max_tok, bool) or not isinstance(max_tok, (int, np.integer)):
            raise TypeError("max_tokens / max_completion_tokens must be an integer")

        temp = body.get("temperature")
        if temp is None:
            temp = 0.0
        top_p = body.get("top_p")
        if top_p is None:
            top_p = 1.0
        top_k = body.get("top_k")
        if top_k is None:
            top_k = -1
        seed = body.get("seed")
        n_val = body.get("n")
        if n_val is None:
            n_val = 1
        pres_pen = body.get("presence_penalty")
        if pres_pen is None:
            pres_pen = 0.0
        freq_pen = body.get("frequency_penalty")
        if freq_pen is None:
            freq_pen = 0.0
        rep_pen = body.get("repetition_penalty")
        if rep_pen is None:
            rep_pen = 1.0
        ignore_eos = body.get("ignore_eos")
        if ignore_eos is None:
            ignore_eos = False

        stop = body.get("stop")
        stop_ids = body.get("stop_token_ids")

        raw_stream_opts = body.get("stream_options")
        include_usage = False
        if raw_stream_opts is not None:
            if not isinstance(raw_stream_opts, Mapping):
                raise TypeError("'stream_options' must be an object")
            inc_val = raw_stream_opts.get("include_usage", False)
            if not isinstance(inc_val, bool):
                raise TypeError("'stream_options.include_usage' must be a boolean")
            include_usage = inc_val

        raw_modalities = body.get("modalities")
        if raw_modalities is None:
            modalities = ["text"]
        else:
            if isinstance(raw_modalities, (str, bytes)) or not isinstance(raw_modalities, Sequence) or not raw_modalities:
                raise ValueError("'modalities' must be a non-empty list containing 'text' and/or 'audio'")
            modalities = []
            for m in raw_modalities:
                if not isinstance(m, str):
                    raise TypeError("Each entry in 'modalities' must be a string")
                modalities.append(m.strip().lower())
            invalid = set(modalities) - {"text", "audio"}
            if invalid:
                raise ValueError(f"Unsupported modalities {sorted(invalid)}; expected subset of ['text', 'audio']")

        want_audio = "audio" in modalities
        audio_cfg = body.get("audio")
        if audio_cfg is None:
            audio_cfg = {}
        elif not isinstance(audio_cfg, Mapping):
            raise ValueError("'audio' configuration must be an object")
        audio_fmt = str(audio_cfg.get("format", "wav")).strip().lower()
        if audio_fmt not in ("wav", "pcm16"):
            raise ValueError(f"Unsupported audio.format '{audio_fmt}'; expected 'wav' or 'pcm16'")

        sp = SamplingParams(
            max_tokens=int(max_tok),
            temperature=temp,
            top_p=top_p,
            top_k=top_k,
            seed=seed,
            n=n_val,
            presence_penalty=pres_pen,
            frequency_penalty=freq_pen,
            repetition_penalty=rep_pen,
            ignore_eos=ignore_eos,
            stop=stop,
            stop_token_ids=stop_ids,
            audio=want_audio,
        )
        return sp, want_audio, audio_fmt, include_usage

    def begin_chat_turn(
        self, body: Dict[str, Any], *, header_session_id: Optional[str] = None
    ) -> Tuple[ChatSession, Optional[_ManagedSession], Optional[str], SamplingParams, bool, str, bool, float, int]:
        """Reserves a physical slot quota, decodes media outside GPU thread, and stages inputs on `_gpu`."""
        messages = body.get("messages")
        if not isinstance(messages, Sequence) or isinstance(messages, (str, bytes)) or not messages:
            raise ValueError("'messages' must be a non-empty list of chat message objects")

        sp, want_audio, audio_fmt, include_usage = self._parse_sampling_and_modalities(body)

        raw_sid = body.get("session_id")
        if raw_sid is not None and not isinstance(raw_sid, str):
            raise TypeError("'session_id' must be a string or null")
        body_sid = raw_sid.strip() if isinstance(raw_sid, str) and raw_sid.strip() else None
        hdr_sid = header_session_id.strip() if isinstance(header_session_id, str) and header_session_id.strip() else None
        if body_sid is not None and hdr_sid is not None and body_sid != hdr_sid:
            raise ValueError(
                f"Conflicting X-Session-Id header ('{hdr_sid}') and body session_id ('{body_sid}')."
            )
        ext_sid = body_sid if body_sid is not None else hdr_sid

        evicted_sess: Optional[ChatSession] = None
        entry: Optional[_ManagedSession] = None
        created_placeholder = False

        with self._meta_lock:
            if ext_sid is not None:
                entry = self._sessions.get(ext_sid)
                if entry is not None:
                    if entry.in_flight > 0:
                        raise SessionConflictError(
                            f"Session '{ext_sid}' already has a generation in flight; "
                            f"interrupt it via POST /v1/sessions/{ext_sid}/barge_in first."
                        )
                    entry.in_flight = 1
                    entry.last_used_t = time.monotonic()
                    self._sessions.move_to_end(ext_sid)
                    prior_sigs = list(entry.session._chat_message_sigs) if entry.session is not None else []
                else:
                    if self._reserved_slots >= self.engine.max_sessions:
                        evicted_sess = self._evict_one_idle_locked()
                    else:
                        self._reserved_slots += 1
                    entry = _ManagedSession(session=None, in_flight=1, last_used_t=time.monotonic())
                    self._sessions[ext_sid] = entry
                    created_placeholder = True
                    prior_sigs = []
            else:
                if self._reserved_slots >= self.engine.max_sessions:
                    evicted_sess = self._evict_one_idle_locked()
                else:
                    self._reserved_slots += 1
                prior_sigs = []

        state: Dict[str, Any] = {
            "sess": None,
            "evicted": evicted_sess,
            "preempted": False,
            "staged": False,
            "epoch": None,
        }
        try:
            if ext_sid is not None:
                start_idx, is_cont, new_sigs = resolve_stateful_message_slice(prior_sigs, messages)
            else:
                start_idx, is_cont, new_sigs = 0, False, []

            # Media download / base64 PNG & WAV decoding runs in parallel outside the GPU thread!
            images, audios, prompt_txt, is_tool = parse_openai_messages(
                messages, start_index=start_idx, is_continuation=is_cont
            )
            if not prompt_txt and not audios and not is_tool:
                raise ValueError("Chat turn requires non-empty text or audio input.")
            coalesced_audio = coalesce_audio_inputs(audios) if audios else None

            def _stage_on_gpu() -> Tuple[ChatSession, float, int]:
                ev = state["evicted"]
                if ev is not None:
                    if not ev.closed:
                        ev.close()
                    state["evicted"] = None

                if entry is not None:
                    with self._meta_lock:
                        aborted_before_open = entry.pending_delete
                    if aborted_before_open:
                        state["preempted"] = True
                        raise SessionConflictError(f"Session '{ext_sid}' was deleted while preparing turn.")
                    if entry.session is None:
                        raw_sess = self.engine.session()
                        if not isinstance(raw_sess, ChatSession):
                            raw_sess.close()
                            raise TypeError(
                                "DuplexRT HTTP server requires an OmniModel wrapped with ChatSession."
                            )
                        state["sess"] = raw_sess
                        with self._meta_lock:
                            entry.session = raw_sess
                            deleted_during_open = entry.pending_delete
                        if deleted_during_open:
                            state["preempted"] = True
                            raise SessionConflictError(f"Session '{ext_sid}' was deleted while opening session.")
                        cur_sess = raw_sess
                    else:
                        cur_sess = entry.session
                        state["sess"] = cur_sess
                else:
                    raw_sess = self.engine.session()
                    if not isinstance(raw_sess, ChatSession):
                        raw_sess.close()
                        raise TypeError(
                            "DuplexRT HTTP server requires an OmniModel wrapped with ChatSession."
                        )
                    cur_sess = raw_sess
                    state["sess"] = cur_sess

                has_speech = "speech" in cur_sess.live_session.output_streams
                if want_audio and not has_speech:
                    raise ValueError(
                        "Modalities included 'audio', but this model checkpoint has no 'speech' output stream."
                    )

                fe = cur_sess.frontend
                obs_s = fe.observation_stream
                aud_s = fe.audio_stream
                prm_s = fe.prompt_stream
                if is_tool:
                    if prm_s is None:
                        raise ValueError("Tool response was supplied, but this model declares no prompt stream.")
                else:
                    if images and obs_s is None:
                        raise ValueError("Image input was supplied, but this model declares no visual observation stream.")
                    if coalesced_audio is not None and aud_s is None:
                        raise ValueError("Audio input was supplied, but this model declares no audio input stream.")
                    if (prompt_txt or coalesced_audio is None) and prm_s is None:
                        raise ValueError("Text prompt was supplied, but this model declares no text prompt stream.")

                if has_speech:
                    cur_sess.set_output_enabled("speech", want_audio)
                self.engine.set_session_sampling(
                    cur_sess.session_id,
                    temperature=sp.temperature,
                    top_k=sp.top_k,
                    top_p=sp.top_p,
                    seed=sp.seed,
                )

                hook = self._gpu.slice_preempt_hook
                stage_t0 = time.perf_counter()
                stage_ep = cur_sess.engine.barge_in_epoch(cur_sess.session_id)
                state["epoch"] = stage_ep
                state["staged"] = True
                if is_tool:
                    if not cur_sess.push_tool_response(prompt_txt, between_slice_hook=hook):
                        state["preempted"] = True
                        raise SessionConflictError("Turn preempted by concurrent barge_in during tool prefill.")
                else:
                    if images:
                        if not cur_sess.push_visual_frames(images, between_slice_hook=hook):
                            state["preempted"] = True
                            raise SessionConflictError("Turn preempted by concurrent barge_in during visual prefill.")
                    if coalesced_audio is not None and aud_s is not None:
                        if not cur_sess.push(aud_s, coalesced_audio, between_slice_hook=hook):
                            state["preempted"] = True
                            raise SessionConflictError("Turn preempted by concurrent barge_in during audio prefill.")
                    if (prompt_txt or coalesced_audio is None) and prm_s is not None:
                        if not cur_sess.push(prm_s, prompt_txt, between_slice_hook=hook):
                            state["preempted"] = True
                            raise SessionConflictError("Turn preempted by concurrent barge_in during text prefill.")

                if entry is not None:
                    cur_sess.record_stateful_chat_sigs(new_sigs)
                return cur_sess, stage_t0, stage_ep

            sess, turn_t0, turn_epoch = self._gpu.submit_normal(_stage_on_gpu)
            return sess, entry, ext_sid, sp, want_audio, audio_fmt, include_usage, turn_t0, turn_epoch
        except Exception:
            rem_ev = state["evicted"]
            if rem_ev is not None:
                self._gpu.submit_priority(lambda: rem_ev.close() if not rem_ev.closed else None)
            destroy_new = created_placeholder and not state["preempted"]
            self.finish_chat_turn(
                state["sess"],
                entry,
                ext_sid,
                destroy_failed_new=destroy_new,
                incomplete_turn=(bool(state["staged"]) and not bool(state["preempted"])),
                turn_epoch=state["epoch"],
            )
            raise

    def begin_completion_turn(
        self, body: Dict[str, Any]
    ) -> Tuple[ChatSession, Optional[_ManagedSession], Optional[str], SamplingParams, bool, float, int]:
        """Adapts OpenAI `/v1/completions` prompt payloads onto the stateless turn pipeline."""
        raw_prompt = body.get("prompt")
        if isinstance(raw_prompt, str):
            prompt_txt = raw_prompt
        elif (
            isinstance(raw_prompt, Sequence)
            and not isinstance(raw_prompt, (bytes, bytearray))
            and len(raw_prompt) == 1
            and isinstance(raw_prompt[0], str)
        ):
            prompt_txt = raw_prompt[0]
        else:
            raise ValueError("'prompt' must be a string (or single-element list of strings)")
        if not prompt_txt:
            raise ValueError("'prompt' must not be empty")

        chat_equiv = dict(body)
        chat_equiv.pop("prompt", None)
        chat_equiv.pop("session_id", None)
        chat_equiv["modalities"] = ["text"]
        chat_equiv["messages"] = [{"role": "user", "content": prompt_txt}]
        sess, entry, ext_sid, sp, _want_aud, _aud_fmt, include_usage, turn_t0, turn_epoch = (
            self.begin_chat_turn(chat_equiv)
        )
        return sess, entry, ext_sid, sp, include_usage, turn_t0, turn_epoch

    def run_turn_on_gpu(
        self,
        sess: ChatSession,
        sp: SamplingParams,
        turn_epoch: int,
        *,
        turn_start_t: Optional[float] = None,
    ) -> Any:
        return self._gpu.submit_normal(
            lambda: sess.run_turn(
                sampling_params=sp,
                ack=False,
                turn_start_t=turn_start_t,
                expected_epoch=turn_epoch,
                between_slice_hook=self._gpu.slice_preempt_hook,
            )
        )

    def ack_turn_on_gpu(self, sess: ChatSession, turn_epoch: int) -> bool:
        def _ack_all() -> bool:
            if sess.closed or sess.engine.barge_in_epoch(sess.session_id) != turn_epoch:
                return False
            sess.ack_deferred_turn()
            return True

        return bool(self._gpu.submit_normal(_ack_all))

    def open_stream_on_gpu(self, sess: ChatSession, sp: SamplingParams, turn_epoch: int) -> Any:
        return self._gpu.submit_normal(
            lambda: sess.stream(
                sampling_params=sp,
                expected_epoch=turn_epoch,
                between_slice_hook=self._gpu.slice_preempt_hook,
            )
        )

    def next_packet_on_gpu(self, gen: Any) -> Any:
        return self._gpu.submit_normal(lambda: next(gen, None))

    def ack_packet_on_gpu(self, sess: ChatSession, pkt: Any, epoch0: int) -> None:
        def _ack_one() -> None:
            if not sess.closed and sess.engine.barge_in_epoch(sess.session_id) == epoch0:
                sess.ack(pkt)

        self._gpu.submit_normal(_ack_one)

    def close_generator_on_gpu(self, gen: Any) -> None:
        self._gpu.submit_priority(gen.close)

    def finish_chat_turn(
        self,
        sess: Optional[ChatSession],
        entry: Optional[_ManagedSession],
        ext_sid: Optional[str],
        *,
        destroy_failed_new: bool = False,
        incomplete_turn: bool = False,
        turn_epoch: Optional[int] = None,
    ) -> None:
        if entry is not None and incomplete_turn and not destroy_failed_new:
            with self._meta_lock:
                sess_to_rewind = entry.session if not entry.pending_delete else None
            if sess_to_rewind is not None:
                def _rewind_if_unpreempted() -> None:
                    if sess_to_rewind.closed:
                        return
                    if turn_epoch is not None and sess_to_rewind.engine.barge_in_epoch(sess_to_rewind.session_id) != turn_epoch:
                        return
                    sess_to_rewind.barge_in()

                self._gpu.submit_priority(_rewind_if_unpreempted)

        close_sess: Optional[ChatSession] = None
        release_slot = False

        with self._meta_lock:
            if entry is not None:
                entry.in_flight = max(0, entry.in_flight - 1)
                entry.last_used_t = time.monotonic()
                if entry.pending_delete or destroy_failed_new:
                    if ext_sid is not None and self._sessions.get(ext_sid) is entry:
                        self._sessions.pop(ext_sid, None)
                    close_sess = entry.session
                    entry.session = None
                    release_slot = True
                self._meta_lock.notify_all()
            else:
                close_sess = sess
                release_slot = True

        if release_slot:
            try:
                if close_sess is not None:
                    self._gpu.submit_priority(
                        lambda: close_sess.close() if not close_sess.closed else None
                    )
            finally:
                with self._meta_lock:
                    self._reserved_slots = max(0, self._reserved_slots - 1)
                    if entry is not None:
                        entry.slot_released = True
                    self._meta_lock.notify_all()


class _DuplexRTHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    service: DuplexRTService

    def log_message(self, fmt: str, *args: Any) -> None:
        sys.stderr.write(f"[DuplexRT HTTP] {self.address_string()} - {fmt % args}\n")

    def _write_cors_headers(self) -> None:
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Session-Id")

    def _send_json(self, status: int, payload: Dict[str, Any]) -> None:
        raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self._write_cors_headers()
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(raw)

    def _check_auth(self) -> bool:
        expected = self.service.api_key
        if not expected:
            return True
        auth = self.headers.get("Authorization", "").strip()
        if auth == f"Bearer {expected}":
            return True
        self.close_connection = True
        self._send_json(
            401,
            {"error": {"message": "Invalid or missing Bearer API key", "type": "authentication_error"}},
        )
        return False

    def _read_chunked_body(self) -> bytes:
        chunks: List[bytes] = []
        total = 0
        while True:
            size_line = self.rfile.readline(65536)
            if not size_line:
                raise ValueError("Unexpected EOF in chunked request body")
            size_token = size_line.split(b";", 1)[0].strip()
            try:
                chunk_len = int(size_token, 16)
            except ValueError as exc:
                raise ValueError("Malformed chunk size in Transfer-Encoding: chunked body") from exc
            if chunk_len < 0:
                raise ValueError("Negative chunk size in chunked request body")
            if chunk_len == 0:
                # Drain trailing headers through the terminating CRLF line
                while True:
                    trailer = self.rfile.readline(65536)
                    if not trailer or trailer in (b"\r\n", b"\n"):
                        break
                break
            total += chunk_len
            if total > _MAX_HTTP_BODY_BYTES:
                raise ValueError(f"HTTP request body exceeds {_MAX_HTTP_BODY_BYTES} bytes")
            data = self.rfile.read(chunk_len)
            if len(data) != chunk_len:
                raise ValueError("Truncated chunk payload in chunked request body")
            chunks.append(data)
            crlf = self.rfile.readline(16)
            if crlf not in (b"\r\n", b"\n"):
                raise ValueError("Missing CRLF terminator after chunk payload")
        return b"".join(chunks)

    def _read_json_body(self) -> Dict[str, Any]:
        te = (self.headers.get("Transfer-Encoding") or "").strip().lower()
        if te:
            if te != "chunked":
                raise ValueError(f"Unsupported Transfer-Encoding '{te}'; only 'chunked' is supported.")
            raw = self._read_chunked_body() or b"{}"
        else:
            raw_len = self.headers.get("Content-Length")
            if raw_len is None:
                return {}
            length = int(raw_len)
            if length < 0:
                raise ValueError("Invalid negative Content-Length")
            if length > _MAX_HTTP_BODY_BYTES:
                raise ValueError(f"HTTP request body exceeds {_MAX_HTTP_BODY_BYTES} bytes")
            raw = self.rfile.read(length) if length > 0 else b"{}"
            if length > 0 and len(raw) != length:
                raise ValueError("Truncated HTTP request body")
        obj = json.loads(raw.decode("utf-8"))
        if not isinstance(obj, dict):
            raise ValueError("JSON request body must be an object")
        return obj

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self._write_cors_headers()
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        path = urlparse(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, self.service.health_payload())
            return
        if not self._check_auth():
            return
        if path == "/v1/models":
            self._send_json(200, self.service.models_payload())
            return
        self._send_json(404, {"error": {"message": f"Unknown endpoint '{path}'", "type": "not_found"}})

    def do_DELETE(self) -> None:
        if not self._check_auth():
            return
        path = urlparse(self.path).path.rstrip("/")
        prefix = "/v1/sessions/"
        if path.startswith(prefix):
            sid = unquote(path[len(prefix) :]).strip()
            if sid and self.service.delete_session(sid):
                self._send_json(200, {"deleted": True, "session_id": sid})
                return
            self._send_json(404, {"error": {"message": f"Unknown session_id '{sid}'", "type": "not_found"}})
            return
        self._send_json(404, {"error": {"message": f"Unknown endpoint '{path}'", "type": "not_found"}})

    def do_POST(self) -> None:
        if not self._check_auth():
            return
        path = urlparse(self.path).path.rstrip("/")
        try:
            body = self._read_json_body()
        except (ValueError, TypeError, UnicodeDecodeError) as exc:
            self.close_connection = True
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return

        if path.startswith("/v1/sessions/") and path.endswith("/barge_in"):
            sid = unquote(path[len("/v1/sessions/") : -len("/barge_in")]).strip("/")
            try:
                res = self.service.barge_in_session(sid, body)
                self._send_json(200, res)
            except KeyError as exc:
                self._send_json(404, {"error": {"message": str(exc), "type": "not_found"}})
            except (ValueError, TypeError) as exc:
                self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            except Exception as exc:
                self._send_json(500, {"error": {"message": str(exc), "type": "internal_server_error"}})
            return

        if path not in ("/v1/chat/completions", "/v1/completions"):
            self._send_json(404, {"error": {"message": f"Unknown endpoint '{path}'", "type": "not_found"}})
            return

        is_legacy_completion = path == "/v1/completions"
        raw_stream = body.get("stream", False)
        if raw_stream is not None and not isinstance(raw_stream, bool):
            self._send_json(400, {"error": {"message": "'stream' must be a boolean", "type": "invalid_request_error"}})
            return
        stream = bool(raw_stream)
        cmpl_id = f"{'cmpl' if is_legacy_completion else 'chatcmpl'}-{uuid.uuid4().hex[:24]}"
        created = int(time.time())

        try:
            if is_legacy_completion:
                sess, entry, ext_sid, sp, include_usage, turn_t0, turn_epoch = (
                    self.service.begin_completion_turn(body)
                )
                want_audio, audio_fmt = False, "wav"
            else:
                sess, entry, ext_sid, sp, want_audio, audio_fmt, include_usage, turn_t0, turn_epoch = (
                    self.service.begin_chat_turn(body, header_session_id=self.headers.get("X-Session-Id"))
                )
        except SessionConflictError as exc:
            self._send_json(409, {"error": {"message": str(exc), "type": "conflict_error"}})
            return
        except SessionCapacityError as exc:
            self._send_json(429, {"error": {"message": str(exc), "type": "rate_limit_exceeded"}})
            return
        except (ValueError, TypeError) as exc:
            self._send_json(400, {"error": {"message": str(exc), "type": "invalid_request_error"}})
            return
        except Exception as exc:
            self._send_json(500, {"error": {"message": str(exc), "type": "internal_server_error"}})
            return

        turn_completed = False
        gen = None
        try:
            if not stream:
                out = self.service.run_turn_on_gpu(sess, sp, turn_epoch, turn_start_t=turn_t0)
                usage_obj = {
                    "prompt_tokens": out.prompt_tokens,
                    "completion_tokens": out.completion_tokens,
                    "total_tokens": out.prompt_tokens + out.completion_tokens,
                }
                if is_legacy_completion:
                    resp = {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": self.service.served_model_name,
                        "choices": [
                            {
                                "index": 0,
                                "text": out.text,
                                "logprobs": None,
                                "finish_reason": out.finish_reason,
                            }
                        ],
                        "usage": usage_obj,
                    }
                    self._send_json(200, resp)
                    self.wfile.flush()
                    turn_completed = self.service.ack_turn_on_gpu(sess, turn_epoch)
                    return

                msg: Dict[str, Any] = {"role": "assistant", "content": out.text}
                if want_audio and out.audio is not None and out.audio.size > 0:
                    if audio_fmt == "wav":
                        aud_bytes = encode_wav_pcm16_bytes(out.audio, sample_rate=out.sample_rate)
                    else:
                        samples = np.clip(out.audio.reshape(-1), -1.0, 1.0)
                        aud_bytes = (samples * 32767.0).astype("<i2").tobytes()
                    msg["audio"] = {
                        "id": f"audio-{uuid.uuid4().hex[:16]}",
                        "data": base64.b64encode(aud_bytes).decode("ascii"),
                        "transcript": out.text,
                        "sample_rate": out.sample_rate,
                        "format": audio_fmt,
                    }
                resp = {
                    "id": cmpl_id,
                    "object": "chat.completion",
                    "created": created,
                    "model": self.service.served_model_name,
                    "choices": [
                        {
                            "index": 0,
                            "message": msg,
                            "finish_reason": out.finish_reason,
                        }
                    ],
                    "usage": usage_obj,
                    "duplexrt": {
                        "session_id": ext_sid,
                        "interrupted": bool(sess.last_interrupted),
                        "ttft_ms": round(out.ttft_ms, 2),
                        "ttfa_ms": round(out.ttfa_ms, 2) if out.ttfa_ms is not None else None,
                        "tokens_per_sec": round(out.tokens_per_sec, 2),
                        "active_kv_pages": out.active_kv_pages,
                    },
                }
                self._send_json(200, resp)
                self.wfile.flush()
                turn_completed = self.service.ack_turn_on_gpu(sess, turn_epoch)
                return

            gen = self.service.open_stream_on_gpu(sess, sp, turn_epoch)
            prompt_toks = int(sess.last_prompt_tokens)
            comp_toks = 0

            self.send_response(200)
            self._write_cors_headers()
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            self.close_connection = True

            def _write_sse(chunk_obj: Dict[str, Any]) -> None:
                line = f"data: {json.dumps(chunk_obj, ensure_ascii=False)}\n\n".encode("utf-8")
                self.wfile.write(line)
                self.wfile.flush()

            if not is_legacy_completion:
                _write_sse(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.service.served_model_name,
                        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": None}],
                    }
                )

            while True:
                pkt = self.service.next_packet_on_gpu(gen)
                if pkt is None:
                    break
                if pkt.token_id is not None:
                    comp_toks += 1
                if pkt.stream_name == "speech":
                    if want_audio and pkt.audio is not None and pkt.audio.size > 0:
                        pcm16 = (np.clip(pkt.audio.reshape(-1), -1.0, 1.0) * 32767.0).astype("<i2")
                        _write_sse(
                            {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": self.service.served_model_name,
                                "choices": [
                                    {
                                        "index": 0,
                                        "delta": {
                                            "audio": {
                                                "data": base64.b64encode(pcm16.tobytes()).decode("ascii"),
                                                "format": "pcm16",
                                                "sample_rate": 24000,
                                            }
                                        },
                                        "finish_reason": None,
                                    }
                                ],
                            }
                        )
                elif pkt.text:
                    if is_legacy_completion:
                        _write_sse(
                            {
                                "id": cmpl_id,
                                "object": "text_completion",
                                "created": created,
                                "model": self.service.served_model_name,
                                "choices": [
                                    {"index": 0, "text": pkt.text, "logprobs": None, "finish_reason": None}
                                ],
                            }
                        )
                    else:
                        _write_sse(
                            {
                                "id": cmpl_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": self.service.served_model_name,
                                "choices": [
                                    {"index": 0, "delta": {"content": pkt.text}, "finish_reason": None}
                                ],
                            }
                        )
                # Advance playout watermark only after socket write/flush succeeds and epoch has not rewound.
                self.service.ack_packet_on_gpu(sess, pkt, turn_epoch)

            finish = sess.last_finish_reason
            interrupted = bool(sess.last_interrupted)
            if is_legacy_completion:
                _write_sse(
                    {
                        "id": cmpl_id,
                        "object": "text_completion",
                        "created": created,
                        "model": self.service.served_model_name,
                        "choices": [{"index": 0, "text": "", "logprobs": None, "finish_reason": finish}],
                    }
                )
            else:
                _write_sse(
                    {
                        "id": cmpl_id,
                        "object": "chat.completion.chunk",
                        "created": created,
                        "model": self.service.served_model_name,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": finish}],
                        "duplexrt": {"session_id": ext_sid, "interrupted": interrupted},
                    }
                )
            if include_usage:
                _write_sse(
                    {
                        "id": cmpl_id,
                        "object": "text_completion" if is_legacy_completion else "chat.completion.chunk",
                        "created": created,
                        "model": self.service.served_model_name,
                        "choices": [],
                        "usage": {
                            "prompt_tokens": prompt_toks,
                            "completion_tokens": comp_toks,
                            "total_tokens": prompt_toks + comp_toks,
                        },
                    }
                )
            self.wfile.write(b"data: [DONE]\n\n")
            self.wfile.flush()
            turn_completed = True
        except OSError:
            pass
        finally:
            if gen is not None:
                self.service.close_generator_on_gpu(gen)
            self.service.finish_chat_turn(
                sess, entry, ext_sid, incomplete_turn=(not turn_completed), turn_epoch=turn_epoch
            )


def create_http_server(
    engine: Engine,
    *,
    host: str = "127.0.0.1",
    port: int = 8000,
    served_model_name: Optional[str] = None,
    api_key: Optional[str] = None,
) -> Tuple[ThreadingHTTPServer, DuplexRTService]:
    """Creates a bind-ready `(ThreadingHTTPServer, DuplexRTService)` pair (pass `port=0` for ephemeral test ports)."""
    service = DuplexRTService(engine, served_model_name=served_model_name, api_key=api_key)

    class _BoundHandler(_DuplexRTHandler):
        pass

    _BoundHandler.service = service
    httpd = ThreadingHTTPServer((host, int(port)), _BoundHandler)
    return httpd, service


def add_common_engine_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--backend", default="auto", choices=["auto", "metal", "cuda"])
    parser.add_argument("--precision", default="auto", choices=["auto", "bf16", "mxfp4", "fp8", "int8", "int4"])
    parser.add_argument("--quantization", default=None, help="Quantization mode (auto, 4bit, 8bit, mxfp4, int4, int8, fp8, none)")
    parser.add_argument("--dtype", default=None, help="Activation/weight dtype when unquantized (auto, bfloat16, bf16)")
    parser.add_argument("--trust-remote-code", action="store_true", help="Accepted for CLI flag compatibility (models execute native C++/Metal/CUDA graphs)")
    parser.add_argument("--tensor-parallel-size", "--tp", "--tp-size", dest="tensor_parallel_size", type=int, default=1, help="Tensor parallel degree (single-device: 1)")
    parser.add_argument("--gpu-memory-utilization", "--mem-fraction-static", dest="gpu_memory_utilization", type=float, default=None, help="Target fraction of device memory to allocate in (0.0, 1.0]")
    parser.add_argument("--max-model-len", "--context-length", dest="max_model_len", type=int, default=None, help="Maximum KV sequence capacity in tokens")


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        nargs="?",
        default=None,
        help="HuggingFace repo ID (e.g. Qwen/Qwen2.5-Omni-3B) or local checkpoint directory",
    )
    parser.add_argument("--model-path", "--model", dest="model_flag", default=None, help="HuggingFace repo ID or local checkpoint directory")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Bind port (default: 8000)")
    add_common_engine_arguments(parser)
    parser.add_argument("--max-sessions", type=int, default=4, help="Maximum concurrent stateful sessions (default: 4)")
    parser.add_argument("--served-model-name", default=None, help="Model ID reported on /v1/models")
    parser.add_argument("--api-key", default=None, help="Optional Bearer API key (or set DUPLEXRT_API_KEY)")
    parser.add_argument("--disable-talker", action="store_true", help="Disable speech Talker tower on Omni speech models")


def run_serve_from_args(args: argparse.Namespace) -> None:
    if args.model and args.model_flag and args.model != args.model_flag:
        raise SystemExit(
            f"Error: conflicting positional model '{args.model}' and --model-path '{args.model_flag}'."
        )
    model_id = args.model or args.model_flag
    if not model_id:
        raise SystemExit("Error: specify a model ID or path (e.g. `duplexrt serve Qwen/Qwen2.5-Omni-3B` or `--model-path ...`).")

    model_opts: Dict[str, Any] = {}
    if getattr(args, "disable_talker", False):
        model_opts["enable_talker"] = False

    eff_api_key = args.api_key if args.api_key is not None else os.environ.get("DUPLEXRT_API_KEY")

    t0 = time.perf_counter()
    engine = Engine(
        model_id,
        backend=args.backend,
        precision=args.precision,
        quantization=args.quantization,
        dtype=args.dtype,
        max_sessions=args.max_sessions,
        trust_remote_code=bool(getattr(args, "trust_remote_code", False)),
        tensor_parallel_size=int(getattr(args, "tensor_parallel_size", 1)),
        gpu_memory_utilization=getattr(args, "gpu_memory_utilization", None),
        max_model_len=getattr(args, "max_model_len", None),
        **model_opts,
    )
    load_s = time.perf_counter() - t0
    httpd, service = create_http_server(
        engine,
        host=args.host,
        port=args.port,
        served_model_name=args.served_model_name,
        api_key=eff_api_key,
    )
    actual_host, actual_port = httpd.server_address[:2]
    print(
        f"[DuplexRT] Serving '{service.served_model_name}' on http://{actual_host}:{actual_port}/v1 "
        f"({engine.backend.name}, {engine.precision}, loaded in {load_s:.2f}s)",
        file=sys.stderr,
        flush=True,
    )
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\n[DuplexRT] Shutting down server.", file=sys.stderr)
    finally:
        httpd.server_close()
        service.close()
        engine.close()
