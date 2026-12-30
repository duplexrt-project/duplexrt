"""Sampling parameters, structured generation outputs, and multimodal media codecs for DuplexRT."""

from __future__ import annotations

import base64
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import io
from pathlib import Path
import struct
from typing import Any, List, Optional, Tuple, Union
import urllib.request
import wave

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class SamplingParams:
    """Sampling and stopping configuration for text and speech generation."""

    max_tokens: int = 128
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = -1
    seed: Optional[int] = None
    n: int = 1
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0
    repetition_penalty: float = 1.0
    ignore_eos: bool = False
    stop: Tuple[str, ...] = ()
    stop_token_ids: Tuple[int, ...] = ()
    audio: Optional[bool] = None

    def __init__(
        self,
        max_tokens: Optional[int] = None,
        *,
        max_new_tokens: Optional[int] = None,
        temperature: float = 0.0,
        top_p: float = 1.0,
        top_k: int = -1,
        seed: Optional[int] = None,
        n: int = 1,
        presence_penalty: float = 0.0,
        frequency_penalty: float = 0.0,
        repetition_penalty: float = 1.0,
        ignore_eos: bool = False,
        stop: Union[str, Sequence[str], None] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        audio: Optional[bool] = None,
    ) -> None:
        if max_tokens is not None and (isinstance(max_tokens, bool) or not isinstance(max_tokens, (int, np.integer))):
            raise TypeError(f"max_tokens must be an integer, got {type(max_tokens).__name__}")
        if max_new_tokens is not None and (
            isinstance(max_new_tokens, bool) or not isinstance(max_new_tokens, (int, np.integer))
        ):
            raise TypeError(f"max_new_tokens must be an integer, got {type(max_new_tokens).__name__}")
        if max_tokens is not None and max_new_tokens is not None and int(max_tokens) != int(max_new_tokens):
            raise ValueError(
                f"Conflicting max_tokens={max_tokens} and max_new_tokens={max_new_tokens}; pass only one."
            )
        eff_max = int(
            max_new_tokens
            if max_new_tokens is not None
            else (max_tokens if max_tokens is not None else 128)
        )
        if eff_max < 1:
            raise ValueError(f"max_tokens must be >= 1, got {eff_max}")
        if isinstance(temperature, bool) or not isinstance(temperature, (int, float, np.floating, np.integer)):
            raise TypeError(f"temperature must be a number, got {type(temperature).__name__}")
        temp = float(temperature)
        if temp < 0.0:
            raise ValueError(f"temperature must be >= 0.0, got {temp}")

        if isinstance(top_p, bool) or not isinstance(top_p, (int, float, np.floating, np.integer)):
            raise TypeError(f"top_p must be a number, got {type(top_p).__name__}")
        tp = float(top_p)
        if tp <= 0.0 or tp > 1.0:
            raise ValueError(f"top_p must be in (0.0, 1.0], got {tp}")

        if isinstance(top_k, bool) or not isinstance(top_k, (int, np.integer)):
            raise TypeError(f"top_k must be an integer, got {type(top_k).__name__}")
        tk = int(top_k)
        if tk < -1 or tk == 0:
            raise ValueError(f"top_k must be -1 (disabled) or >= 1, got {tk}")

        if seed is not None:
            if isinstance(seed, bool) or not isinstance(seed, (int, np.integer)):
                raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}")
            eff_seed: Optional[int] = int(seed)
        else:
            eff_seed = None

        if isinstance(n, bool) or not isinstance(n, (int, np.integer)):
            raise TypeError(f"n must be an integer, got {type(n).__name__}")
        eff_n = int(n)
        if eff_n != 1:
            raise ValueError(f"DuplexRT real-time sessions support n=1 completion per turn, got n={eff_n}")

        for pname, pval, expected in (
            ("presence_penalty", presence_penalty, 0.0),
            ("frequency_penalty", frequency_penalty, 0.0),
            ("repetition_penalty", repetition_penalty, 1.0),
        ):
            if isinstance(pval, bool) or not isinstance(pval, (int, float, np.floating, np.integer)):
                raise TypeError(f"{pname} must be a number, got {type(pval).__name__}")
            if float(pval) != expected:
                raise ValueError(
                    f"Non-default {pname}={pval} is not supported by DuplexRT's stateless in-graph sampler (expected {expected})."
                )
        if not isinstance(ignore_eos, bool):
            raise TypeError(f"ignore_eos must be a bool, got {type(ignore_eos).__name__}")

        if stop is None:
            stop_tup: Tuple[str, ...] = ()
        elif isinstance(stop, str):
            stop_tup = (stop,) if stop else ()
        elif isinstance(stop, Sequence) and not isinstance(stop, (bytes, bytearray)):
            items: List[str] = []
            for s in stop:
                if not isinstance(s, str):
                    raise TypeError(f"Each stop sequence entry must be a str, got {type(s).__name__}")
                if s:
                    items.append(s)
            stop_tup = tuple(items)
        else:
            raise TypeError(f"stop must be str, sequence of str, or None; got {type(stop).__name__}")

        if stop_token_ids is None:
            stop_ids_tup: Tuple[int, ...] = ()
        elif isinstance(stop_token_ids, Sequence) and not isinstance(stop_token_ids, (str, bytes, bytearray)):
            tok_items: List[int] = []
            for t in stop_token_ids:
                if isinstance(t, bool) or not isinstance(t, (int, np.integer)):
                    raise TypeError(f"Each stop_token_ids entry must be an int, got {type(t).__name__}")
                tok_items.append(int(t))
            stop_ids_tup = tuple(tok_items)
        else:
            raise TypeError(
                f"stop_token_ids must be a sequence of ints or None, got {type(stop_token_ids).__name__}"
            )
        if audio is not None and not isinstance(audio, bool):
            raise TypeError(f"audio must be a bool or None, got {type(audio).__name__}")
        object.__setattr__(self, "max_tokens", eff_max)
        object.__setattr__(self, "temperature", temp)
        object.__setattr__(self, "top_p", tp)
        object.__setattr__(self, "top_k", tk)
        object.__setattr__(self, "seed", eff_seed)
        object.__setattr__(self, "n", eff_n)
        object.__setattr__(self, "presence_penalty", float(presence_penalty))
        object.__setattr__(self, "frequency_penalty", float(frequency_penalty))
        object.__setattr__(self, "repetition_penalty", float(repetition_penalty))
        object.__setattr__(self, "ignore_eos", ignore_eos)
        object.__setattr__(self, "stop", stop_tup)
        object.__setattr__(self, "stop_token_ids", stop_ids_tup)
        object.__setattr__(self, "audio", audio)

    @property
    def max_new_tokens(self) -> int:
        return self.max_tokens

    @classmethod
    def coerce(
        cls,
        params: Optional[Union["SamplingParams", Mapping[str, Any]]] = None,
        *,
        max_new_tokens: Optional[int] = None,
        stop: Union[str, Sequence[str], None] = None,
        stop_token_ids: Optional[Sequence[int]] = None,
        default_max_tokens: int = 128,
    ) -> "SamplingParams":
        if isinstance(params, cls):
            if max_new_tokens is not None and int(max_new_tokens) != params.max_tokens:
                raise ValueError(
                    f"Conflicting sampling_params.max_tokens={params.max_tokens} and max_new_tokens={max_new_tokens}"
                )
            if stop is None and stop_token_ids is None:
                return params
            return cls(
                max_tokens=params.max_tokens,
                temperature=params.temperature,
                top_p=params.top_p,
                top_k=params.top_k,
                seed=params.seed,
                n=params.n,
                presence_penalty=params.presence_penalty,
                frequency_penalty=params.frequency_penalty,
                repetition_penalty=params.repetition_penalty,
                ignore_eos=params.ignore_eos,
                stop=stop if stop is not None else params.stop,
                stop_token_ids=stop_token_ids if stop_token_ids is not None else params.stop_token_ids,
                audio=params.audio,
            )
        if isinstance(params, Mapping):
            allowed = {
                "max_tokens",
                "max_new_tokens",
                "temperature",
                "top_p",
                "top_k",
                "seed",
                "n",
                "presence_penalty",
                "frequency_penalty",
                "repetition_penalty",
                "ignore_eos",
                "stop",
                "stop_token_ids",
                "audio",
            }
            unknown = set(params.keys()) - allowed
            if unknown:
                raise TypeError(f"Unsupported SamplingParams fields: {sorted(unknown)}")
            kw = dict(params)
            if max_new_tokens is not None:
                existing = kw.get("max_new_tokens", kw.get("max_tokens"))
                if existing is not None and int(existing) != int(max_new_tokens):
                    raise ValueError(
                        f"Conflicting sampling_params max tokens ({existing}) and max_new_tokens={max_new_tokens}"
                    )
                kw["max_new_tokens"] = max_new_tokens
            if stop is not None and "stop" not in kw:
                kw["stop"] = stop
            if stop_token_ids is not None and "stop_token_ids" not in kw:
                kw["stop_token_ids"] = stop_token_ids
            return cls(**kw)
        if params is not None:
            raise TypeError(f"sampling_params must be SamplingParams, dict, or None; got {type(params).__name__}")
        return cls(
            max_tokens=max_new_tokens if max_new_tokens is not None else default_max_tokens,
            stop=stop,
            stop_token_ids=stop_token_ids,
        )


@dataclass
class GenerationOutput:
    """Structured generation output with text, optional speech waveform, token IDs, and latency telemetry."""

    text: str
    token_ids: Tuple[int, ...]
    finish_reason: str = "stop"
    audio: Optional[np.ndarray] = None
    sample_rate: int = 24000
    ttft_ms: float = 0.0
    ttfa_ms: Optional[float] = None
    tokens_per_sec: float = 0.0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    active_kv_pages: int = 0

    @property
    def outputs(self) -> Tuple["GenerationOutput", ...]:
        """Sequence view of generated candidate outputs (`out.outputs[0]`)."""
        return (self,)

    def __getitem__(self, key: str) -> Any:
        """Dict-style access for `'text'`, `'token_ids'`, `'finish_reason'`, `'audio'`, and `'meta_info'`."""
        if key == "text":
            return self.text
        if key == "token_ids":
            return list(self.token_ids)
        if key == "finish_reason":
            return self.finish_reason
        if key == "audio":
            return self.audio
        if key == "meta_info":
            return {
                "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens,
                "finish_reason": {"type": self.finish_reason},
                "ttft_ms": self.ttft_ms,
                "ttfa_ms": self.ttfa_ms,
                "tokens_per_sec": self.tokens_per_sec,
                "active_kv_pages": self.active_kv_pages,
            }
        raise KeyError(key)


def encode_wav_pcm16_bytes(pcm_f32: np.ndarray, sample_rate: int = 24000) -> bytes:
    """Encodes a 1D float32 [-1, 1] waveform into standard RIFF WAV 16-bit PCM bytes."""
    samples = np.clip(np.asarray(pcm_f32, dtype=np.float32).reshape(-1), -1.0, 1.0)
    pcm16 = (samples * 32767.0).astype("<i2")
    raw = pcm16.tobytes()
    header = struct.pack(
        "<4sI4s4sIHHIIHH4sI",
        b"RIFF",
        36 + len(raw),
        b"WAVE",
        b"fmt ",
        16,
        1,
        1,
        int(sample_rate),
        int(sample_rate) * 2,
        2,
        16,
        b"data",
        len(raw),
    )
    return header + raw


def decode_image_input(source: Any) -> Any:
    """Normalizes OpenAI `image_url` strings (data URI, local path, HTTP URL), PIL Images, or NumPy RGB arrays."""
    if isinstance(source, (np.ndarray, Image.Image, Path)):
        return source
    if not isinstance(source, str):
        raise TypeError(f"Unsupported image input type: {type(source).__name__}")
    val = source.strip()
    if not val:
        raise ValueError("Image path or URL must not be empty")
    if val.startswith("data:"):
        _, sep, b64_part = val.partition(";base64,")
        if not sep:
            raise ValueError("Data URI image_url must be base64-encoded ('data:image/...;base64,...')")
        try:
            raw = base64.b64decode(b64_part, validate=False)
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Invalid base64 image payload: {exc}") from exc
    if val.startswith(("http://", "https://")):
        try:
            req = urllib.request.Request(val, headers={"User-Agent": "duplexrt/0.1"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw = resp.read()
            return Image.open(io.BytesIO(raw)).convert("RGB")
        except Exception as exc:
            raise ValueError(f"Failed to load image from URL '{val}': {exc}") from exc
    if val.startswith("file://"):
        val = val[len("file://") :]
        if not val:
            raise ValueError("file:// image URL must specify a non-empty path")
    return val


def decode_audio_input(source: Any) -> Any:
    """Normalizes OpenAI `input_audio` payloads (`{'data': b64, 'format': 'wav'|'pcm16'}`), paths, or `(pcm, sr)`."""
    if isinstance(source, str):
        val = source.strip()
        if not val:
            raise ValueError("Audio path must not be empty")
        return val
    if isinstance(source, (Path, np.ndarray, tuple)):
        return source
    if isinstance(source, Mapping):
        if "pcm" in source:
            return source
        b64 = source.get("data")
        if not isinstance(b64, str) or not b64.strip():
            raise ValueError("OpenAI input_audio dict must contain non-empty base64 'data'")
        fmt = str(source.get("format", "wav")).strip().lower()
        try:
            raw = base64.b64decode(b64, validate=False)
        except Exception as exc:
            raise ValueError(f"Invalid base64 input_audio payload: {exc}") from exc
        if fmt == "wav":
            try:
                with wave.open(io.BytesIO(raw), "rb") as wf:
                    sr = wf.getframerate()
                    n_ch = wf.getnchannels()
                    sw = wf.getsampwidth()
                    frames = wf.readframes(wf.getnframes())
            except Exception as exc:
                raise ValueError(f"Invalid WAV audio payload: {exc}") from exc
            if sw == 2:
                pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
            elif sw == 4:
                pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
            else:
                raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
            if n_ch > 1:
                pcm = pcm.reshape(-1, n_ch).mean(axis=1)
            return (pcm, int(sr))
        if fmt in ("pcm16", "pcm"):
            sr = int(source.get("sample_rate", 16000))
            if len(raw) % 2 != 0:
                raise ValueError("pcm16 audio byte length must be even")
            pcm = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
            return (pcm, sr)
        raise ValueError(f"Unsupported input_audio format '{fmt}'; expected 'wav' or 'pcm16'")
    raise TypeError(f"Unsupported audio input type: {type(source).__name__}")


def _audio_item_to_pcm_and_sr(item: Any) -> Tuple[np.ndarray, int]:
    norm = decode_audio_input(item)
    if isinstance(norm, tuple) and len(norm) == 2:
        pcm = np.asarray(norm[0], dtype=np.float32).reshape(-1)
        return pcm, int(norm[1])
    if isinstance(norm, np.ndarray):
        return np.asarray(norm, dtype=np.float32).reshape(-1), 16000
    if isinstance(norm, Mapping) and "pcm" in norm:
        pcm = np.asarray(norm["pcm"], dtype=np.float32).reshape(-1)
        return pcm, int(norm.get("sample_rate", 16000))
    if isinstance(norm, (str, Path)):
        try:
            with wave.open(str(norm), "rb") as wf:
                sr = wf.getframerate()
                n_ch = wf.getnchannels()
                sw = wf.getsampwidth()
                frames = wf.readframes(wf.getnframes())
        except Exception as exc:
            raise ValueError(f"Invalid WAV file '{norm}': {exc}") from exc
        if sw == 2:
            pcm = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        elif sw == 4:
            pcm = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sw} bytes")
        if n_ch > 1:
            pcm = pcm.reshape(-1, n_ch).mean(axis=1)
        return pcm, int(sr)
    raise TypeError(f"Unsupported audio input type: {type(item).__name__}")


def coalesce_audio_inputs(audios: Sequence[Any]) -> Any:
    """Coalesces one or more audio clips in a single turn into one decoded audio payload."""
    if not audios:
        return None
    if len(audios) == 1:
        return decode_audio_input(audios[0])
    first_pcm, target_sr = _audio_item_to_pcm_and_sr(audios[0])
    parts: List[np.ndarray] = [first_pcm]
    for clip in audios[1:]:
        pcm, sr = _audio_item_to_pcm_and_sr(clip)
        if sr != target_sr and pcm.size > 0:
            n_out = max(1, int(round(pcm.size * float(target_sr) / float(sr))))
            x_old = np.linspace(0.0, 1.0, num=pcm.size, endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=n_out, endpoint=False)
            pcm = np.interp(x_new, x_old, pcm).astype(np.float32)
        parts.append(pcm)
    return (np.concatenate(parts) if parts else np.zeros((0,), dtype=np.float32), target_sr)


def _validate_messages_sequence(messages: Any) -> Sequence[Mapping[str, Any]]:
    if isinstance(messages, (str, bytes, bytearray, Mapping)) or not isinstance(messages, Sequence):
        raise TypeError(f"messages must be a sequence of message dicts, got {type(messages).__name__}")
    if not messages:
        raise ValueError("messages must not be empty")
    for idx, msg in enumerate(messages):
        if not isinstance(msg, Mapping):
            raise TypeError(f"messages[{idx}] must be a dict, got {type(msg).__name__}")
    return messages


def message_signature(msg: Mapping[str, Any]) -> Tuple[str, str]:
    """Computes a deterministic `(role, sha1)` signature for stateful conversation prefix matching."""
    if not isinstance(msg, Mapping):
        raise TypeError(f"Chat message must be a dict, got {type(msg).__name__}")
    role = str(msg.get("role", "user")).strip()
    content = msg.get("content")
    h = hashlib.sha1()
    if isinstance(content, str):
        h.update(content.encode("utf-8", errors="replace"))
    elif isinstance(content, Sequence):
        for part in content:
            if isinstance(part, Mapping):
                ptype = str(part.get("type", ""))
                h.update(ptype.encode("utf-8"))
                if ptype == "text":
                    h.update(str(part.get("text", "")).encode("utf-8", errors="replace"))
                elif ptype == "image_url":
                    iu = part.get("image_url")
                    url = str(iu.get("url") if isinstance(iu, Mapping) else iu)
                    h.update(url.encode("utf-8", errors="replace"))
                elif ptype == "image":
                    img = part.get("image")
                    if isinstance(img, np.ndarray):
                        h.update(str(img.shape).encode("ascii"))
                        h.update(str(img.dtype).encode("ascii"))
                        h.update(memoryview(np.ascontiguousarray(img)))
                    elif isinstance(img, Image.Image):
                        arr = np.ascontiguousarray(np.asarray(img))
                        h.update(str(arr.shape).encode("ascii"))
                        h.update(memoryview(arr))
                    else:
                        h.update(repr(img).encode("utf-8", errors="replace"))
                elif ptype in ("input_audio", "audio"):
                    payload = part.get("input_audio") if ptype == "input_audio" else part.get("audio")
                    if isinstance(payload, Mapping) and isinstance(payload.get("data"), str):
                        h.update(str(payload.get("format", "wav")).encode("ascii", errors="replace"))
                        h.update(payload["data"].encode("ascii", errors="replace"))
                    elif isinstance(payload, np.ndarray):
                        h.update(str(payload.shape).encode("ascii"))
                        h.update(memoryview(np.ascontiguousarray(payload)))
                    elif isinstance(payload, tuple) and len(payload) == 2 and isinstance(payload[0], np.ndarray):
                        h.update(str(payload[1]).encode("ascii"))
                        h.update(memoryview(np.ascontiguousarray(payload[0])))
                    else:
                        h.update(repr(payload).encode("utf-8", errors="replace"))
    return (role, h.hexdigest())


def resolve_stateful_message_slice(
    prior_sigs: Sequence[Tuple[str, str]],
    messages: Sequence[Mapping[str, Any]],
) -> Tuple[int, bool, List[Tuple[str, str]]]:
    """Resolves `(start_index, is_continuation, updated_client_sigs)` for a stateful `ChatSession`.

    Supports:
    1. Fresh session (`prior_sigs` empty) -> `(0, False, cur_sigs)`
    2. Single-message delta turn (`len(messages) == 1` with `role in ('user', 'tool')`) -> `(0, True, [*prior_sigs, cur_sigs[0]])`
    3. Appended full history (`[*prior_messages, ...]` or `[*prior_messages, assistant_reply, ...]`) -> `(start_idx, True, cur_sigs)`
    """
    validated = _validate_messages_sequence(messages)
    cur_sigs = [message_signature(m) for m in validated]
    n_prior = len(prior_sigs)
    if n_prior == 0:
        return 0, False, cur_sigs

    if len(messages) == 1 and cur_sigs[0][0] in ("user", "tool"):
        return 0, True, [*prior_sigs, cur_sigs[0]]

    if len(cur_sigs) > n_prior and cur_sigs[:n_prior] == list(prior_sigs):
        start_idx = n_prior
        if cur_sigs[start_idx][0] == "assistant":
            start_idx += 1
        if start_idx < len(messages):
            return start_idx, True, cur_sigs

    raise ValueError(
        "Stateful session messages must either append new turns to the existing conversation history "
        "or pass a single delta 'user'/'tool' message. Open a new session (or DELETE the session_id) to reset history."
    )


def parse_openai_messages(
    messages: Sequence[Mapping[str, Any]],
    *,
    start_index: int = 0,
    is_continuation: bool = False,
) -> Tuple[List[Any], List[Any], str, bool]:
    """Extracts `(images, audios, prompt_text, is_tool_turn)` from OpenAI-format messages."""
    validated = _validate_messages_sequence(messages)
    if start_index < 0 or start_index >= len(validated):
        raise ValueError(f"Invalid message slice start_index={start_index} for {len(validated)} messages")

    system_parts: List[str] = []
    history_lines: List[str] = []
    images: List[Any] = []
    audios: List[Any] = []

    def _extract_content(content: Any) -> Tuple[str, List[Any], List[Any]]:
        if content is None:
            return "", [], []
        if isinstance(content, str):
            return content, [], []
        if not isinstance(content, Sequence):
            raise TypeError(f"Message content must be str or list of parts, got {type(content).__name__}")
        texts: List[str] = []
        imgs: List[Any] = []
        auds: List[Any] = []
        for part in content:
            if not isinstance(part, Mapping):
                raise TypeError(f"Content part must be a dict, got {type(part).__name__}")
            ptype = str(part.get("type", "")).strip()
            if ptype == "text":
                texts.append(str(part.get("text", "")))
            elif ptype == "image_url":
                iu = part.get("image_url")
                url = iu.get("url") if isinstance(iu, Mapping) else iu
                imgs.append(decode_image_input(url))
            elif ptype == "image":
                imgs.append(decode_image_input(part.get("image")))
            elif ptype in ("input_audio", "audio"):
                payload = part.get("input_audio") if ptype == "input_audio" else part.get("audio")
                auds.append(decode_audio_input(payload))
            else:
                raise ValueError(f"Unsupported message content part type '{ptype}'")
        return "\n".join(t for t in texts if t), imgs, auds

    active_slice = list(messages[start_index:])
    if not is_continuation:
        while active_slice and str(active_slice[0].get("role", "")) == "system":
            sys_msg = active_slice.pop(0)
            sys_txt, _, _ = _extract_content(sys_msg.get("content"))
            if sys_txt.strip():
                system_parts.append(sys_txt.strip())
        if not active_slice:
            raise ValueError("messages must contain at least one non-system message")

    for prior in active_slice[:-1]:
        role = str(prior.get("role", "user")).strip()
        txt, p_imgs, p_auds = _extract_content(prior.get("content"))
        images.extend(p_imgs)
        audios.extend(p_auds)
        if txt.strip():
            history_lines.append(f"{role.capitalize()}: {txt.strip()}")

    last = active_slice[-1]
    last_role = str(last.get("role", "user")).strip()
    last_txt, l_imgs, l_auds = _extract_content(last.get("content"))
    images.extend(l_imgs)
    audios.extend(l_auds)

    if last_role == "tool" and is_continuation and not history_lines and not images and not audios:
        return [], [], last_txt, True

    if history_lines:
        tail_lines = [*history_lines]
        if last_txt.strip():
            tail_lines.append(f"{last_role.capitalize()}: {last_txt.strip()}")
        combined_prompt = "\n".join(tail_lines)
    else:
        combined_prompt = last_txt

    if system_parts and not is_continuation:
        system_text = "\n\n".join(system_parts)
        combined_prompt = f"{system_text}\n\n{combined_prompt}" if combined_prompt else system_text

    return images, audios, combined_prompt, False
