"""Declarative HuggingFace Auto-Model Registry & Thin Session Frontend Adapters."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import urllib.request

import numpy as np

from ..api import OmniModel
from ..backends.base import BackendDevice
from .chat_session import ChatSession, ModelFrontendAdapter
from .ming_omni_moe import MingOmniMoeConfig, MingOmniMoeModel
from .qwen_common import AudioChunkPacket, VisionFramePacket
from .qwen25_omni import Qwen25OmniConfig, Qwen25OmniModel
from .qwen3_5_vlm import Qwen35Config, Qwen35VLMModel
from .qwen3_omni_moe import Qwen3OmniMoeConfig, Qwen3OmniMoeModel
from .qwen_frontend import ByteLevelBPETokenizer, SpatialTileImageFrontend, WhisperMelFrontend


@dataclass
class _Qwen25SessionFrontendState:
    has_video_canvas: bool = False
    vision_eos_emitted: bool = False
    turn_count: int = 0
    assistant_open: bool = False
    pending_tail_token: Optional[int] = None
    audio_turn_open: bool = False
    audio_pcm_buf: np.ndarray = field(default_factory=lambda: np.zeros((0,), dtype=np.float32))
    audio_ref_max_log10: float = 0.5
    pending_audio_pkt: Optional[AudioChunkPacket] = None
    pending_audio_step: Optional[int] = None
    # Snapshots (has_video_canvas, vision_eos_emitted, turn_count, assistant_open,
    #            pending_tail_token, audio_turn_open, audio_ref_max_log10, audio_pcm_buf)
    history: Dict[
        int,
        Tuple[bool, bool, int, bool, Optional[int], bool, float, np.ndarray],
    ] = field(default_factory=dict)


def _build_paged_header_tokens(
    tokenizer: ByteLevelBPETokenizer,
    page_size: int = 16,
    system_prompt: Optional[str] = None,
) -> np.ndarray:
    """Builds a page-aligned (`k * page_size` tokens) `<|im_start|>system...<|vision_start|>` header."""
    vbos = tokenizer.vision_start_token
    if system_prompt is None:
        candidates = [
            f"<|im_start|>system\nYou are a helpful multimodal assistant.<|im_end|>\n<|im_start|>user\n{vbos}",
            f"<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n{vbos}",
        ]
        for cand in candidates:
            ids = tokenizer.encode(cand)
            if len(ids) == page_size:
                return np.asarray(ids, dtype=np.int32)
        sys_body = "You are a helpful assistant."
    else:
        sys_body = system_prompt.strip()

    raw_text = f"<|im_start|>system\n{sys_body}<|im_end|>\n<|im_start|>user\n{vbos}"
    base_ids = tokenizer.encode(raw_text)
    rem = len(base_ids) % page_size
    if rem == 0:
        return np.asarray(base_ids, dtype=np.int32)

    pad_needed = page_size - rem
    nl_ids = tokenizer.encode("\n")
    pad_tok = nl_ids[0] if nl_ids else int(tokenizer.endoftext_id or 0)
    im_end = tokenizer.im_end_id
    idx = base_ids.index(im_end) if (im_end in base_ids) else len(base_ids)
    padded = base_ids[:idx] + ([pad_tok] * pad_needed) + base_ids[idx:]
    target_len = ((len(base_ids) + page_size - 1) // page_size) * page_size
    if len(padded) == target_len:
        return np.asarray(padded, dtype=np.int32)
    suffix = tokenizer.encode(f"<|im_end|>\n<|im_start|>user\n{vbos}")
    keep = target_len - len(suffix)
    return np.asarray(padded[:keep] + suffix, dtype=np.int32)


class Qwen25FrontendAdapter(ModelFrontendAdapter):
    """Frontend adapter converting raw RGB frames, PCM audio & text strings for Qwen Omni/VL."""

    prompt_stream = "text"
    audio_stream = "audio"
    observation_stream = "video"
    continuation_stream = "text"
    decoded_output_stream = "text"

    def __init__(
        self,
        model_dir: Path,
        cfg: Any,
        *,
        max_pixels: int = 1_003_520,
        system_prompt: Optional[str] = None,
        audio_chunk_samples: int = 16000,
    ) -> None:
        self.tokenizer = ByteLevelBPETokenizer(model_dir)
        self.cfg = cfg
        self.audio_stream = "audio" if bool(getattr(cfg, "has_audio_tower", True)) else None
        self.eos_token_ids = set(self.tokenizer.eos_token_ids)
        if self.tokenizer.im_start_id is not None:
            cfg.im_start_token_id = int(self.tokenizer.im_start_id)
        if self.tokenizer.im_end_id is not None:
            cfg.im_end_token_id = int(self.tokenizer.im_end_id)
        if self.tokenizer.vision_bos_id is not None:
            cfg.vision_bos_token_id = int(self.tokenizer.vision_bos_id)
        if self.tokenizer.vision_eos_id is not None:
            cfg.vision_eos_token_id = int(self.tokenizer.vision_eos_id)
        if self.tokenizer.audio_bos_id is not None and hasattr(cfg, "audio_bos_token_id"):
            cfg.audio_bos_token_id = int(self.tokenizer.audio_bos_id)
        if self.tokenizer.audio_eos_id is not None and hasattr(cfg, "audio_eos_token_id"):
            cfg.audio_eos_token_id = int(self.tokenizer.audio_eos_id)
        if self.tokenizer.tool_call_bos_id is not None and hasattr(cfg, "tool_call_bos_id"):
            cfg.tool_call_bos_id = int(self.tokenizer.tool_call_bos_id)
        if self.tokenizer.tool_call_eos_id is not None and hasattr(cfg, "tool_call_eos_id"):
            cfg.tool_call_eos_id = int(self.tokenizer.tool_call_eos_id)
        if self.tokenizer.think_bos_id is not None and hasattr(cfg, "think_bos_id"):
            cfg.think_bos_id = int(self.tokenizer.think_bos_id)
        if self.tokenizer.think_eos_id is not None and hasattr(cfg, "think_eos_id"):
            cfg.think_eos_id = int(self.tokenizer.think_eos_id)
        if self.tokenizer.tts_pad_id is not None and hasattr(cfg, "tts_pad_token_id"):
            cfg.tts_pad_token_id = int(self.tokenizer.tts_pad_id)
        if self.tokenizer.tts_bos_id is not None and hasattr(cfg, "tts_bos_token_id"):
            cfg.tts_bos_token_id = int(self.tokenizer.tts_bos_id)
        if self.tokenizer.tts_eod_id is not None and hasattr(cfg, "tts_eos_token_id"):
            cfg.tts_eos_token_id = int(self.tokenizer.tts_eod_id)
        nl_ids = self.tokenizer.encode("\n")
        if nl_ids:
            cfg.newline_token_id = int(nl_ids[0])
        user_open_ids = tuple(self.tokenizer.encode("<|im_start|>user"))
        if user_open_ids:
            cfg.turn_open_prefixes = (user_open_ids,)
            if len(user_open_ids) == 2 and hasattr(cfg, "user_token_id"):
                cfg.user_token_id = int(user_open_ids[1])
        asst_hdr_ids = tuple(self.tokenizer.encode("<|im_start|>assistant\n"))
        if asst_hdr_ids:
            cfg.assistant_header_token_ids = asst_hdr_ids
        self.page_size = int(cfg.page_size)
        self.audio_chunk_samples = int(audio_chunk_samples)
        self.mel_frontend = WhisperMelFrontend()
        self.system_prompt = (
            system_prompt.strip() if system_prompt is not None else "You are a helpful assistant."
        )

        prep_path = model_dir / "preprocessor_config.json"
        if getattr(cfg, "model_type", "") == "qwen3_omni_moe":
            mean = (0.5, 0.5, 0.5)
            std = (0.5, 0.5, 0.5)
        else:
            mean = (0.48145466, 0.4578275, 0.40821073)
            std = (0.26862954, 0.26130258, 0.27577711)
        if prep_path.exists():
            p_cfg = json.loads(prep_path.read_text(encoding="utf-8"))
            if "image_mean" in p_cfg and len(p_cfg["image_mean"]) == 3:
                mean = tuple(float(v) for v in p_cfg["image_mean"])  # type: ignore[assignment]
            if "image_std" in p_cfg and len(p_cfg["image_std"]) == 3:
                std = tuple(float(v) for v in p_cfg["image_std"])  # type: ignore[assignment]

        self.image_frontend = SpatialTileImageFrontend(
            patch_size=cfg.patch_size,
            temporal_patch_size=cfg.temporal_patch_size,
            merge_size=cfg.spatial_merge_size,
            window_size=cfg.window_size,
            max_pixels=max_pixels,
            image_mean=mean,
            image_std=std,
        )
        self.header_tokens = _build_paged_header_tokens(
            self.tokenizer, cfg.page_size, system_prompt=system_prompt
        )
        self._sess: Dict[int, _Qwen25SessionFrontendState] = {}

    def _state(self, session_id: int) -> _Qwen25SessionFrontendState:
        st = self._sess.get(session_id)
        if st is None:
            st = _Qwen25SessionFrontendState()
            self._sess[session_id] = st
        return st

    def prepare_input(
        self,
        session_id: int,
        stream_name: str,
        data: Any,
        backend: BackendDevice,
    ) -> Tuple[Any, int, List[int], List[int]]:
        st = self._state(session_id)

        if stream_name == "video":
            if isinstance(data, VisionFramePacket):
                if not st.has_video_canvas and (st.turn_count > 0 or st.audio_turn_open):
                    st.vision_eos_emitted = True
                st.has_video_canvas = True
                n_tok = int(data.patches_dev.shape[0]) * 16
                return data, n_tok, [], []
            tiled = self.image_frontend.process(data)
            if not st.has_video_canvas and (st.turn_count > 0 or st.audio_turn_open):
                st.vision_eos_emitted = True
            st.has_video_canvas = True
            pkt = VisionFramePacket(
                patches_dev=backend.to_device(tiled.patches, "bf16"),
                vit_pos_ids=tiled.vit_pos_ids,
                llm_rel_coords=tiled.llm_rel_coords,
                llm_grid_h=tiled.llm_grid_h,
                llm_grid_w=tiled.llm_grid_w,
                header_token_ids=self.header_tokens,
            )
            return pkt, len(tiled.tile_keys) * 16, tiled.tile_keys, tiled.content_hashes

        if stream_name == "audio":
            if self.audio_stream is None:
                raise ValueError(
                    "This checkpoint does not include an audio encoder tower (e.g. Qwen2.5-VL); "
                    "only 'video' and 'text' input streams are supported."
                )
            if isinstance(data, AudioChunkPacket):
                if data.prefix_token_ids.size > 0:
                    st.audio_turn_open = True
                    st.assistant_open = False
                if (
                    data.suffix_token_ids.size > 0
                    and int(data.suffix_token_ids[0]) == int(self.cfg.audio_eos_token_id)
                ):
                    st.audio_turn_open = False
                    st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
                    if data.trigger_decode:
                        st.turn_count += 1
                        st.assistant_open = True
                n_est = max(
                    1,
                    int(data.mel_frames.shape[1] // 8)
                    + int(data.prefix_token_ids.size)
                    + int(data.suffix_token_ids.size),
                )
                return data, n_est, [], []

            trigger_decode = True
            if isinstance(data, dict) and "trigger" in data:
                trigger_decode = bool(data["trigger"])
            pcm_16k, _is_bos, is_eos = self.mel_frontend.coerce_pcm_16k(data)
            if not is_eos:
                trigger_decode = False

            if pcm_16k.size > 0:
                st.audio_pcm_buf = (
                    np.concatenate([st.audio_pcm_buf, pcm_16k])
                    if st.audio_pcm_buf.size > 0
                    else pcm_16k
                )

            prefix_ids: List[int] = []
            if not st.audio_turn_open:
                if st.pending_tail_token is not None:
                    prefix_ids.append(int(st.pending_tail_token))
                    st.pending_tail_token = None
                pre = ""
                if st.assistant_open:
                    pre = "<|im_end|>\n"
                    st.assistant_open = False
                abos = self.tokenizer.audio_start_token
                if st.has_video_canvas and not st.vision_eos_emitted:
                    veos = self.tokenizer.vision_end_token
                    open_str = f"{pre}{veos}{abos}"
                    st.vision_eos_emitted = True
                elif st.turn_count == 0 and not st.has_video_canvas:
                    open_str = (
                        f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
                        f"<|im_start|>user\n{abos}"
                    )
                else:
                    open_str = f"{pre}<|im_start|>user\n{abos}"
                prefix_ids.extend(self.tokenizer.encode(open_str))
                st.audio_turn_open = True
                st.audio_ref_max_log10 = 0.5

            mel_frames = np.zeros((128, 0), dtype=np.float32)
            if is_eos:
                if st.audio_pcm_buf.size > 0:
                    mel_frames, st.audio_ref_max_log10 = self.mel_frontend.extract_log_mel(
                        st.audio_pcm_buf, ref_max_log10=st.audio_ref_max_log10
                    )
                    st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
            elif st.audio_pcm_buf.shape[0] >= self.audio_chunk_samples:
                n_full = (st.audio_pcm_buf.shape[0] // self.audio_chunk_samples) * self.audio_chunk_samples
                chunk_pcm = st.audio_pcm_buf[:n_full]
                st.audio_pcm_buf = st.audio_pcm_buf[n_full:]
                mel_frames, st.audio_ref_max_log10 = self.mel_frontend.extract_log_mel(
                    chunk_pcm, ref_max_log10=st.audio_ref_max_log10
                )

            suffix_ids: List[int] = []
            if is_eos and trigger_decode:
                aeos = self.tokenizer.audio_end_token
                st.audio_turn_open = False
                suffix_ids.extend(
                    self.tokenizer.encode(f"{aeos}<|im_end|>\n<|im_start|>assistant\n")
                )
                st.turn_count += 1
                st.assistant_open = True

            pkt_a = AudioChunkPacket(
                mel_frames=mel_frames,
                prefix_token_ids=np.asarray(prefix_ids, dtype=np.int32),
                suffix_token_ids=np.asarray(suffix_ids, dtype=np.int32),
                trigger_decode=trigger_decode,
            )
            st.pending_audio_pkt = pkt_a
            st.pending_audio_step = None
            n_est = max(1, (int(mel_frames.shape[1]) // 8) + len(prefix_ids) + len(suffix_ids))
            return pkt_a, n_est, [], []

        if stream_name == "text":
            if isinstance(data, str):
                lead_ids: List[int] = []
                if st.pending_tail_token is not None:
                    lead_ids.append(int(st.pending_tail_token))
                    st.pending_tail_token = None
                prefix = ""
                if st.assistant_open:
                    prefix = "<|im_end|>\n"
                    st.assistant_open = False
                if st.audio_turn_open:
                    aeos = self.tokenizer.audio_end_token
                    formatted = f"{aeos}\n{data}<|im_end|>\n<|im_start|>assistant\n"
                    st.audio_turn_open = False
                    st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
                elif st.has_video_canvas and not st.vision_eos_emitted:
                    veos = self.tokenizer.vision_end_token
                    formatted = f"{prefix}{veos}{data}<|im_end|>\n<|im_start|>assistant\n"
                    st.vision_eos_emitted = True
                elif st.turn_count == 0 and not st.has_video_canvas:
                    formatted = (
                        f"<|im_start|>system\n{self.system_prompt}<|im_end|>\n"
                        f"<|im_start|>user\n{data}<|im_end|>\n<|im_start|>assistant\n"
                    )
                else:
                    formatted = f"{prefix}<|im_start|>user\n{data}<|im_end|>\n<|im_start|>assistant\n"
                st.turn_count += 1
                st.assistant_open = True
                tok_ids = lead_ids + self.tokenizer.encode(formatted)
            elif isinstance(data, (list, tuple, np.ndarray)):
                tok_ids = [int(t) for t in data]
                if len(tok_ids) > 1 and tok_ids[0] == int(self.cfg.audio_eos_token_id):
                    st.audio_turn_open = False
                    st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
                    st.turn_count += 1
                    st.assistant_open = True
            else:
                # Already a device tensor (e.g., autoregressive continuation token)
                return data, int(data.shape[0]), [], []

            if not tok_ids:
                raise ValueError("Text input tokenized to 0 tokens")
            arr = np.asarray(tok_ids, dtype=np.int32)
            return backend.int32_tensor(arr), len(tok_ids), [], []

        raise ValueError(f"Unsupported stream '{stream_name}' for Qwen25FrontendAdapter")

    def _snapshot(self, st: _Qwen25SessionFrontendState, step_id: int) -> None:
        st.history[step_id] = (
            st.has_video_canvas,
            st.vision_eos_emitted,
            st.turn_count,
            st.assistant_open,
            st.pending_tail_token,
            st.audio_turn_open,
            st.audio_ref_max_log10,
            st.audio_pcm_buf.copy(),
        )

    def on_input_pushed(self, session_id: int, stream_name: str, step_id: int) -> None:
        st = self._state(session_id)
        if stream_name == "audio" and st.pending_audio_pkt is not None:
            st.pending_audio_step = step_id
        elif stream_name == "text":
            st.pending_audio_pkt = None
            st.pending_audio_step = None
        self._snapshot(st, step_id)

    def coalesce_pending_audio_into_prompt_turn(self, session_id: int) -> bool:
        st = self._sess.get(session_id)
        if (
            st is None
            or st.pending_audio_pkt is None
            or st.pending_audio_pkt.consumed
            or not st.pending_audio_pkt.trigger_decode
        ):
            return False
        pkt_a = st.pending_audio_pkt
        pkt_a.trigger_decode = False
        pkt_a.suffix_token_ids = np.zeros((0,), dtype=np.int32)
        st.audio_turn_open = True
        st.assistant_open = False
        st.turn_count = max(0, st.turn_count - 1)
        if st.pending_audio_step is not None:
            self._snapshot(st, st.pending_audio_step)
        st.pending_audio_pkt = None
        st.pending_audio_step = None
        return True

    def flush_pending_audio_tail(self, session_id: int) -> Optional[Tuple[Any, int]]:
        st = self._sess.get(session_id)
        if st is None or not st.audio_turn_open or st.audio_pcm_buf.size == 0:
            return None
        mel_frames, st.audio_ref_max_log10 = self.mel_frontend.extract_log_mel(
            st.audio_pcm_buf, ref_max_log10=st.audio_ref_max_log10
        )
        st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
        if (
            st.pending_audio_pkt is not None
            and not st.pending_audio_pkt.consumed
            and st.pending_audio_pkt.suffix_token_ids.size == 0
        ):
            pkt_prev = st.pending_audio_pkt
            pkt_prev.mel_frames = (
                mel_frames
                if pkt_prev.mel_frames.shape[1] == 0
                else np.ascontiguousarray(
                    np.concatenate([pkt_prev.mel_frames, mel_frames], axis=1)
                )
            )
            if st.pending_audio_step is not None:
                self._snapshot(st, st.pending_audio_step)
            st.pending_audio_pkt = None
            st.pending_audio_step = None
            return None
        empty_i32 = np.zeros((0,), dtype=np.int32)
        pkt_a = AudioChunkPacket(
            mel_frames=mel_frames,
            prefix_token_ids=empty_i32,
            suffix_token_ids=empty_i32,
            trigger_decode=False,
        )
        return pkt_a, max(1, int(mel_frames.shape[1]) // 8)

    def on_output_token(
        self, session_id: int, step_id: int, token_id: int, is_eos: bool
    ) -> None:
        st = self._state(session_id)
        # Keep assistant_open=True on EOS so the next user turn prepends `<|im_end|>\n` into KV;
        # record non-EOS token_id in pending_tail_token until pushed as continuation.
        st.pending_tail_token = None if is_eos else int(token_id)
        self._snapshot(st, step_id)

    def on_continuation_pushed(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is not None:
            st.pending_tail_token = None

    def format_tool_response(self, content: str) -> str:
        return f"<tool_response>\n{content}\n</tool_response>"

    def is_opening_prompt_turn(
        self, session_id: int, stream_name: str, data: Any
    ) -> bool:
        if stream_name == "text":
            if isinstance(data, str):
                return not self._state(session_id).audio_turn_open
            if isinstance(data, (list, tuple, np.ndarray)):
                n_d = len(data)
                first_id = int(data[0]) if n_d > 0 else -1
                return (
                    n_d > 1
                    and first_id != int(self.cfg.audio_eos_token_id)
                    and not self._state(session_id).audio_turn_open
                )
            return False
        if stream_name == "audio":
            if self.audio_stream is None:
                raise ValueError(
                    "This checkpoint does not include an audio encoder tower (e.g. Qwen2.5-VL); "
                    "only 'video' and 'text' input streams are supported."
                )
            if isinstance(data, AudioChunkPacket):
                return int(data.prefix_token_ids.size) > 0
            return not self._state(session_id).audio_turn_open
        return False

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def on_session_closed(self, session_id: int) -> None:
        self._sess.pop(session_id, None)

    def on_session_barge_in(
        self,
        session_id: int,
        confirmed_step: int,
        *,
        has_active_canvas: Optional[bool] = None,
    ) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        eligible = [s for s in st.history if s <= confirmed_step]
        if eligible:
            best = max(eligible)
            (
                hvid,
                veos,
                tcnt,
                aopen,
                ptail,
                aud_open,
                aud_ref,
                aud_buf,
            ) = st.history[best]
            if not bool(has_active_canvas) and has_active_canvas is not None:
                hvid = False
        else:
            hvid = bool(has_active_canvas) if has_active_canvas is not None else False
            veos, tcnt, aopen, ptail = False, 0, False, None
            aud_open, aud_ref = False, 0.5
            aud_buf = np.zeros((0,), dtype=np.float32)
        st.has_video_canvas = hvid
        st.vision_eos_emitted = veos
        st.turn_count = tcnt
        st.assistant_open = aopen
        st.pending_tail_token = ptail
        st.audio_turn_open = aud_open
        st.audio_ref_max_log10 = aud_ref
        st.audio_pcm_buf = aud_buf.copy()
        st.pending_audio_pkt = None
        st.pending_audio_step = None
        st.history = {s: v for s, v in st.history.items() if s <= confirmed_step}

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        st.vision_eos_emitted = False
        st.turn_count = 0
        st.assistant_open = False
        st.pending_tail_token = None
        st.audio_turn_open = False
        st.audio_pcm_buf = np.zeros((0,), dtype=np.float32)
        st.pending_audio_pkt = None
        st.pending_audio_step = None
        st.history.clear()


_MING_AUX_BASE_URL = "https://raw.githubusercontent.com/inclusionAI/Ming/main"
_MING_AUX_FILES = (
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "preprocessor_config.json",
)


@dataclass(frozen=True)
class _MingToolResponse:
    content: str


@dataclass
class _MingSessionFrontendState:
    has_video_canvas: bool = False
    vision_eos_emitted: bool = False
    turn_count: int = 0
    assistant_open: bool = False
    pending_tail_token: Optional[int] = None
    history: Dict[int, Tuple[bool, bool, int, bool, Optional[int]]] = field(default_factory=dict)


def _resolve_ming_aux_dir(model_dir: Path) -> Path:
    if (model_dir / "tokenizer.json").exists() or (
        (model_dir / "vocab.json").exists() and (model_dir / "merges.txt").exists()
    ):
        return model_dir
    cache_root = Path(
        os.environ.get("DUPLEXRT_CACHE_DIR", str(Path.home() / ".cache" / "duplexrt"))
    )
    aux_dir = cache_root / "ming_aux"
    aux_dir.mkdir(parents=True, exist_ok=True)
    for fname in _MING_AUX_FILES:
        dst = aux_dir / fname
        if dst.exists() and dst.stat().st_size > 0:
            continue
        url = f"{_MING_AUX_BASE_URL}/{fname}"
        part = dst.with_suffix(dst.suffix + ".part")
        with urllib.request.urlopen(url, timeout=60) as resp:
            part.write_bytes(resp.read())
        os.replace(part, dst)
    return aux_dir


def _build_ming_paged_header_tokens(
    tokenizer: ByteLevelBPETokenizer,
    page_size: int = 16,
    system_prompt: Optional[str] = None,
    thinking: bool = False,
) -> np.ndarray:
    """Builds a page-aligned (`k * page_size` tokens) `<role>SYSTEM</role>...<role>HUMAN</role><image>` header."""
    vbos = tokenizer.vision_start_token
    think_tag = "detailed thinking on" if thinking else "detailed thinking off"
    sys_body = system_prompt.strip() if system_prompt else ""
    prefix_str = f"<role>SYSTEM</role>{sys_body}\n\n" if sys_body else "<role>SYSTEM</role>"
    suffix_str = f"{think_tag}<|role_end|><role>HUMAN</role>{vbos}"
    prefix_ids = tokenizer.encode(prefix_str)
    suffix_ids = tokenizer.encode(suffix_str)
    total = len(prefix_ids) + len(suffix_ids)
    rem = total % page_size
    if rem == 0:
        return np.asarray(prefix_ids + suffix_ids, dtype=np.int32)
    pad_needed = page_size - rem
    nl_ids = tokenizer.encode("\n")
    pad_tok = nl_ids[0] if nl_ids else int(tokenizer.endoftext_id or 0)
    return np.asarray(prefix_ids + ([pad_tok] * pad_needed) + suffix_ids, dtype=np.int32)


class MingFrontendAdapter(ModelFrontendAdapter):
    """Frontend adapter converting raw RGB frames, text prompts, and native OBSERVATION tool results for Ming."""

    prompt_stream = "text"
    audio_stream = None
    observation_stream = "video"
    continuation_stream = "text"
    decoded_output_stream = "text"

    def __init__(
        self,
        model_dir: Path,
        cfg: MingOmniMoeConfig,
        *,
        max_pixels: int = 1_048_576,
        system_prompt: Optional[str] = None,
        thinking: bool = False,
    ) -> None:
        aux_dir = _resolve_ming_aux_dir(model_dir)
        self.tokenizer = ByteLevelBPETokenizer(aux_dir)
        self.cfg = cfg
        self.eos_token_ids = set(self.tokenizer.eos_token_ids)
        self.page_size = int(cfg.page_size)
        self.system_prompt = system_prompt.strip() if system_prompt else ""
        self.think_tag = "detailed thinking on" if thinking else "detailed thinking off"

        if self.tokenizer.vision_bos_id is not None:
            cfg.vision_bos_token_id = int(self.tokenizer.vision_bos_id)
        if self.tokenizer.vision_eos_id is not None:
            cfg.vision_eos_token_id = int(self.tokenizer.vision_eos_id)
        if self.tokenizer.role_end_id is not None:
            cfg.role_end_token_id = int(self.tokenizer.role_end_id)
            self.eos_token_ids.add(int(self.tokenizer.role_end_id))
        cfg.turn_open_prefixes = (
            tuple(self.tokenizer.encode("<role>HUMAN</role>")),
            tuple(self.tokenizer.encode("<role>OBSERVATION</role>")),
        )
        cfg.turn_open_consume_newline = False
        nl_ids = self.tokenizer.encode("\n")
        cfg.vision_eos_append_newline_id = int(nl_ids[0]) if nl_ids else None

        mean = (0.48145466, 0.4578275, 0.40821073)
        std = (0.26862954, 0.26130258, 0.27577711)
        prep_path = (
            (model_dir / "preprocessor_config.json")
            if (model_dir / "preprocessor_config.json").exists()
            else (aux_dir / "preprocessor_config.json")
        )
        if prep_path.exists():
            p_cfg = json.loads(prep_path.read_text(encoding="utf-8"))
            if "image_mean" in p_cfg and len(p_cfg["image_mean"]) == 3:
                mean = tuple(float(v) for v in p_cfg["image_mean"])  # type: ignore[assignment]
            if "image_std" in p_cfg and len(p_cfg["image_std"]) == 3:
                std = tuple(float(v) for v in p_cfg["image_std"])  # type: ignore[assignment]

        self.image_frontend = SpatialTileImageFrontend(
            patch_size=cfg.patch_size,
            temporal_patch_size=cfg.temporal_patch_size,
            merge_size=cfg.spatial_merge_size,
            window_size=cfg.window_size,
            max_pixels=max_pixels,
            image_mean=mean,
            image_std=std,
            center_llm_coords=(cfg.rope_type == "video_rope"),
        )
        self.header_tokens = _build_ming_paged_header_tokens(
            self.tokenizer,
            cfg.page_size,
            system_prompt=system_prompt,
            thinking=thinking,
        )
        self._sess: Dict[int, _MingSessionFrontendState] = {}

    def _state(self, session_id: int) -> _MingSessionFrontendState:
        st = self._sess.get(session_id)
        if st is None:
            st = _MingSessionFrontendState()
            self._sess[session_id] = st
        return st

    def prepare_input(
        self,
        session_id: int,
        stream_name: str,
        data: Any,
        backend: BackendDevice,
    ) -> Tuple[Any, int, List[int], List[int]]:
        st = self._state(session_id)

        if stream_name == "video":
            if isinstance(data, VisionFramePacket):
                if not st.has_video_canvas and st.turn_count > 0:
                    st.vision_eos_emitted = True
                st.has_video_canvas = True
                n_tok = int(data.patches_dev.shape[0]) * self.page_size
                return data, n_tok, [], []
            tiled = self.image_frontend.process(data)
            if not st.has_video_canvas and st.turn_count > 0:
                st.vision_eos_emitted = True
            st.has_video_canvas = True
            pkt = VisionFramePacket(
                patches_dev=backend.to_device(tiled.patches, "bf16"),
                vit_pos_ids=tiled.vit_pos_ids,
                llm_rel_coords=tiled.llm_rel_coords,
                llm_grid_h=tiled.llm_grid_h,
                llm_grid_w=tiled.llm_grid_w,
                header_token_ids=self.header_tokens,
            )
            return pkt, len(tiled.tile_keys) * self.page_size, tiled.tile_keys, tiled.content_hashes

        if stream_name == "text":
            if isinstance(data, (str, _MingToolResponse)):
                lead_ids: List[int] = []
                if st.pending_tail_token is not None:
                    lead_ids.append(int(st.pending_tail_token))
                    st.pending_tail_token = None
                prefix = ""
                if st.assistant_open:
                    prefix = "<|role_end|>"
                    st.assistant_open = False

                is_tool = isinstance(data, _MingToolResponse)
                body = data.content if isinstance(data, _MingToolResponse) else data
                veos = self.tokenizer.vision_end_token
                sys_hdr = (
                    f"<role>SYSTEM</role>{self.system_prompt}\n\n{self.think_tag}<|role_end|>"
                    if self.system_prompt
                    else f"<role>SYSTEM</role>{self.think_tag}<|role_end|>"
                )
                if is_tool:
                    tool_block = f"\n<tool_response>\n{body}\n</tool_response><|role_end|><role>ASSISTANT</role>"
                    if st.has_video_canvas and not st.vision_eos_emitted:
                        formatted = f"{prefix}{veos}<|role_end|><role>OBSERVATION</role>{tool_block}"
                        st.vision_eos_emitted = True
                    elif st.turn_count == 0 and not st.has_video_canvas:
                        formatted = f"{sys_hdr}<role>OBSERVATION</role>{tool_block}"
                    else:
                        formatted = f"{prefix}<role>OBSERVATION</role>{tool_block}"
                else:
                    if st.has_video_canvas and not st.vision_eos_emitted:
                        formatted = f"{prefix}{veos}\n{body}<|role_end|><role>ASSISTANT</role>"
                        st.vision_eos_emitted = True
                    elif st.turn_count == 0 and not st.has_video_canvas:
                        formatted = f"{sys_hdr}<role>HUMAN</role>{body}<|role_end|><role>ASSISTANT</role>"
                    else:
                        formatted = f"{prefix}<role>HUMAN</role>{body}<|role_end|><role>ASSISTANT</role>"

                st.turn_count += 1
                st.assistant_open = True
                tok_ids = lead_ids + self.tokenizer.encode(formatted)
            elif isinstance(data, (list, tuple, np.ndarray)):
                tok_ids = [int(t) for t in data]
            else:
                return data, int(data.shape[0]), [], []

            if not tok_ids:
                raise ValueError("Text input tokenized to 0 tokens")
            arr = np.asarray(tok_ids, dtype=np.int32)
            return backend.int32_tensor(arr), len(tok_ids), [], []

        raise ValueError(f"Unsupported stream '{stream_name}' for MingFrontendAdapter")

    def _snapshot(self, st: _MingSessionFrontendState, step_id: int) -> None:
        st.history[step_id] = (
            st.has_video_canvas,
            st.vision_eos_emitted,
            st.turn_count,
            st.assistant_open,
            st.pending_tail_token,
        )

    def on_input_pushed(self, session_id: int, stream_name: str, step_id: int) -> None:
        _ = stream_name
        self._snapshot(self._state(session_id), step_id)

    def on_output_token(
        self, session_id: int, step_id: int, token_id: int, is_eos: bool
    ) -> None:
        st = self._state(session_id)
        st.pending_tail_token = None if is_eos else int(token_id)
        self._snapshot(st, step_id)

    def on_continuation_pushed(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is not None:
            st.pending_tail_token = None

    def format_tool_response(self, content: str) -> _MingToolResponse:
        return _MingToolResponse(content=content)

    def is_opening_prompt_turn(
        self, session_id: int, stream_name: str, data: Any
    ) -> bool:
        _ = session_id
        if stream_name != "text":
            return False
        if isinstance(data, (str, _MingToolResponse)):
            return True
        if isinstance(data, (list, tuple, np.ndarray)):
            return len(data) > 1
        return False

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def on_session_closed(self, session_id: int) -> None:
        self._sess.pop(session_id, None)

    def on_session_barge_in(
        self,
        session_id: int,
        confirmed_step: int,
        *,
        has_active_canvas: Optional[bool] = None,
    ) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        eligible = [s for s in st.history if s <= confirmed_step]
        if eligible:
            best = max(eligible)
            hvid, veos, tcnt, aopen, ptail = st.history[best]
            if not bool(has_active_canvas) and has_active_canvas is not None:
                hvid = False
        else:
            hvid = bool(has_active_canvas) if has_active_canvas is not None else False
            veos, tcnt, aopen, ptail = False, 0, False, None
        st.has_video_canvas = hvid
        st.vision_eos_emitted = veos
        st.turn_count = tcnt
        st.assistant_open = aopen
        st.pending_tail_token = ptail
        st.history = {s: v for s, v in st.history.items() if s <= confirmed_step}

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        st.vision_eos_emitted = False
        st.turn_count = 0
        st.assistant_open = False
        st.pending_tail_token = None
        st.history.clear()


_QWEN35_REASONING_INSTRUCTIONS: Dict[str, str] = {
    "xhigh": (
        "Reasoning effort is set to xhigh. Please think carefully through the task, validate key "
        "assumptions, consider plausible alternatives, and prioritize correctness, consistency, "
        "and clarity in the final answer."
    ),
    "medium": "",
    "low": (
        "Reasoning effort is set to low. Keep your thinking brief and focused, moving directly "
        "to the conclusion without unnecessary elaboration."
    ),
}


@dataclass(frozen=True)
class _Qwen35ToolResponse:
    content: str


@dataclass
class _Qwen35SessionFrontendState:
    pushed_video_gen: int = 0
    consumed_video_gen: int = 0
    turn_count: int = 0
    assistant_open: bool = False
    pending_tail_token: Optional[int] = None
    history: Dict[int, Tuple[int, int, int, bool, Optional[int]]] = field(default_factory=dict)


class Qwen35FrontendAdapter(ModelFrontendAdapter):
    """Frontend adapter converting RGB frames, ChatML prompts, and `<tool_response>` turns for Qwen3.5 / Holo4."""

    prompt_stream = "text"
    audio_stream = None
    observation_stream = "video"
    continuation_stream = "text"
    decoded_output_stream = "text"

    def __init__(
        self,
        model_dir: Path,
        cfg: Qwen35Config,
        *,
        max_pixels: int = 1_048_576,
        system_prompt: Optional[str] = None,
        thinking: bool = False,
        reasoning_effort: str = "xhigh",
    ) -> None:
        if reasoning_effort not in _QWEN35_REASONING_INSTRUCTIONS:
            raise ValueError(
                f"Unsupported reasoning_effort '{reasoning_effort}'; expected one of "
                f"{sorted(_QWEN35_REASONING_INSTRUCTIONS)}"
            )
        self.tokenizer = ByteLevelBPETokenizer(model_dir)
        self.cfg = cfg
        if cfg.language_model_only:
            self.observation_stream = None
        self.page_size = int(cfg.page_size)
        self.eos_token_ids = set(self.tokenizer.eos_token_ids)
        if 0 <= int(cfg.eos_token_id) < int(cfg.vocab_size):
            self.eos_token_ids.add(int(cfg.eos_token_id))

        if "<|image_pad|>" in self.tokenizer.special_tokens:
            cfg.image_token_id = int(self.tokenizer.special_tokens["<|image_pad|>"])
        if "<|video_pad|>" in self.tokenizer.special_tokens:
            cfg.video_token_id = int(self.tokenizer.special_tokens["<|video_pad|>"])
        if self.tokenizer.vision_bos_id is not None:
            cfg.vision_bos_token_id = int(self.tokenizer.vision_bos_id)
        if self.tokenizer.vision_eos_id is not None:
            cfg.vision_eos_token_id = int(self.tokenizer.vision_eos_id)

        reasoning_instr = _QWEN35_REASONING_INSTRUCTIONS[reasoning_effort] if thinking else ""
        sys_body = (
            "You are a helpful assistant." if system_prompt is None else system_prompt.strip()
        )
        if reasoning_instr and sys_body:
            full_sys = f"{reasoning_instr}\n\n{sys_body}"
        elif reasoning_instr:
            full_sys = reasoning_instr
        else:
            full_sys = sys_body
        self.system_block = f"<|im_start|>system\n{full_sys}<|im_end|>\n" if full_sys else ""
        self.gen_prompt = (
            "<|im_start|>assistant\n<think>\n"
            if thinking
            else "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )

        mean = (0.5, 0.5, 0.5)
        std = (0.5, 0.5, 0.5)
        prep_path = model_dir / "preprocessor_config.json"
        if prep_path.exists():
            p_cfg = json.loads(prep_path.read_text(encoding="utf-8"))
            if "image_mean" in p_cfg and len(p_cfg["image_mean"]) == 3:
                mean = tuple(float(v) for v in p_cfg["image_mean"])  # type: ignore[assignment]
            if "image_std" in p_cfg and len(p_cfg["image_std"]) == 3:
                std = tuple(float(v) for v in p_cfg["image_std"])  # type: ignore[assignment]

        self.image_frontend = SpatialTileImageFrontend(
            patch_size=cfg.patch_size,
            temporal_patch_size=cfg.temporal_patch_size,
            merge_size=cfg.spatial_merge_size,
            window_size=cfg.window_size,
            max_pixels=max_pixels,
            image_mean=mean,
            image_std=std,
        )
        self._empty_header = np.zeros((0,), dtype=np.int32)
        self._sess: Dict[int, _Qwen35SessionFrontendState] = {}

    def _state(self, session_id: int) -> _Qwen35SessionFrontendState:
        st = self._sess.get(session_id)
        if st is None:
            st = _Qwen35SessionFrontendState()
            self._sess[session_id] = st
        return st

    def prepare_input(
        self,
        session_id: int,
        stream_name: str,
        data: Any,
        backend: BackendDevice,
    ) -> Tuple[Any, int, List[int], List[int]]:
        st = self._state(session_id)

        if stream_name == "video":
            if self.cfg.language_model_only:
                raise ValueError("Model configured with language_model_only=True does not accept 'video'")
            if isinstance(data, VisionFramePacket):
                st.pushed_video_gen += 1
                n_tok = int(data.patches_dev.shape[0]) * self.page_size
                return data, n_tok, [], []
            tiled = self.image_frontend.process(data)
            st.pushed_video_gen += 1
            pkt = VisionFramePacket(
                patches_dev=backend.to_device(tiled.patches, "bf16"),
                vit_pos_ids=tiled.vit_pos_ids,
                llm_rel_coords=tiled.llm_rel_coords,
                llm_grid_h=tiled.llm_grid_h,
                llm_grid_w=tiled.llm_grid_w,
                header_token_ids=self._empty_header,
            )
            return pkt, len(tiled.tile_keys) * self.page_size, tiled.tile_keys, tiled.content_hashes

        if stream_name == "text":
            if isinstance(data, (str, _Qwen35ToolResponse)):
                lead_ids: List[int] = []
                if st.pending_tail_token is not None:
                    lead_ids.append(int(st.pending_tail_token))
                    st.pending_tail_token = None
                close_prev = ""
                if st.assistant_open:
                    close_prev = "<|im_end|>\n"
                    st.assistant_open = False

                sys_hdr = self.system_block if st.turn_count == 0 else ""
                has_new_video = st.pushed_video_gen > st.consumed_video_gen
                is_tool = isinstance(data, _Qwen35ToolResponse)
                body = data.content if isinstance(data, _Qwen35ToolResponse) else data
                vbos = self.tokenizer.vision_start_token
                veos = self.tokenizer.vision_end_token

                if has_new_video:
                    pre_img = f"{close_prev}{sys_hdr}<|im_start|>user\n{vbos}"
                    if is_tool:
                        post_img = (
                            f"{veos}\n<tool_response>\n{body}\n</tool_response><|im_end|>\n"
                            f"{self.gen_prompt}"
                        )
                    else:
                        post_img = f"{veos}{body}<|im_end|>\n{self.gen_prompt}"
                    tok_ids = (
                        lead_ids
                        + self.tokenizer.encode(pre_img)
                        + [int(self.cfg.image_token_id)]
                        + self.tokenizer.encode(post_img)
                    )
                    st.consumed_video_gen = st.pushed_video_gen
                else:
                    if is_tool:
                        turn_str = (
                            f"{close_prev}{sys_hdr}<|im_start|>user\n"
                            f"<tool_response>\n{body}\n</tool_response><|im_end|>\n{self.gen_prompt}"
                        )
                    else:
                        turn_str = (
                            f"{close_prev}{sys_hdr}<|im_start|>user\n{body}<|im_end|>\n"
                            f"{self.gen_prompt}"
                        )
                    tok_ids = lead_ids + self.tokenizer.encode(turn_str)

                st.turn_count += 1
                st.assistant_open = True
            elif isinstance(data, (list, tuple, np.ndarray)):
                tok_ids = [int(t) for t in data]
            else:
                return data, int(data.shape[0]), [], []

            if not tok_ids:
                raise ValueError("Text input tokenized to 0 tokens")
            arr = np.asarray(tok_ids, dtype=np.int32)
            return backend.int32_tensor(arr), len(tok_ids), [], []

        raise ValueError(f"Unsupported stream '{stream_name}' for Qwen35FrontendAdapter")

    def _snapshot(self, st: _Qwen35SessionFrontendState, step_id: int) -> None:
        st.history[step_id] = (
            st.pushed_video_gen,
            st.consumed_video_gen,
            st.turn_count,
            st.assistant_open,
            st.pending_tail_token,
        )

    def on_input_pushed(self, session_id: int, stream_name: str, step_id: int) -> None:
        _ = stream_name
        self._snapshot(self._state(session_id), step_id)

    def on_output_token(
        self, session_id: int, step_id: int, token_id: int, is_eos: bool
    ) -> None:
        st = self._state(session_id)
        st.pending_tail_token = None if is_eos else int(token_id)
        self._snapshot(st, step_id)

    def on_continuation_pushed(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is not None:
            st.pending_tail_token = None

    def format_tool_response(self, content: str) -> _Qwen35ToolResponse:
        return _Qwen35ToolResponse(content=content)

    def is_opening_prompt_turn(
        self, session_id: int, stream_name: str, data: Any
    ) -> bool:
        _ = session_id
        if stream_name != "text":
            return False
        if isinstance(data, (str, _Qwen35ToolResponse)):
            return True
        if isinstance(data, (list, tuple, np.ndarray)):
            return len(data) > 1
        return False

    def decode_tokens(self, token_ids: Sequence[int]) -> str:
        return self.tokenizer.decode(token_ids, skip_special_tokens=True)

    def on_session_closed(self, session_id: int) -> None:
        self._sess.pop(session_id, None)

    def on_session_barge_in(
        self,
        session_id: int,
        confirmed_step: int,
        *,
        has_active_canvas: Optional[bool] = None,
    ) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        eligible = [s for s in st.history if s <= confirmed_step]
        if eligible:
            best = max(eligible)
            p_gen, c_gen, tcnt, aopen, ptail = st.history[best]
            if has_active_canvas is False:
                p_gen, c_gen = 0, 0
        else:
            p_gen = max(st.pushed_video_gen, 1) if bool(has_active_canvas) else 0
            c_gen, tcnt, aopen, ptail = 0, 0, False, None
        st.pushed_video_gen = p_gen
        st.consumed_video_gen = c_gen
        st.turn_count = tcnt
        st.assistant_open = aopen
        st.pending_tail_token = ptail
        st.history = {s: v for s, v in st.history.items() if s <= confirmed_step}

    def on_session_causal_reset(self, session_id: int) -> None:
        st = self._sess.get(session_id)
        if st is None:
            return
        st.consumed_video_gen = 0
        st.turn_count = 0
        st.assistant_open = False
        st.pending_tail_token = None
        st.history = {0: (st.pushed_video_gen, 0, 0, False, None)}


BuilderFn = Callable[[Dict[str, Any], Path, Dict[str, Any]], OmniModel]
_HF_ARCH_REGISTRY: Dict[str, BuilderFn] = {}


def _validate_model_options(arch: str, options: Dict[str, Any], allowed: Set[str]) -> None:
    unknown = sorted(k for k in options if k not in allowed)
    if unknown:
        raise TypeError(
            f"Unsupported model option(s) {unknown} for architecture '{arch}'. "
            f"Supported options: {sorted(allowed)}"
        )


def _attach_chat_frontend(model: OmniModel, frontend: ModelFrontendAdapter) -> OmniModel:
    model.frontend = frontend  # type: ignore[attr-defined]
    model.wrap_session = lambda raw: ChatSession(raw, frontend)  # type: ignore[method-assign]
    return model


def register_hf_architecture(*model_types: str) -> Callable[[BuilderFn], BuilderFn]:
    def _decorator(fn: BuilderFn) -> BuilderFn:
        for mt in model_types:
            _HF_ARCH_REGISTRY[mt.lower()] = fn
        return fn

    return _decorator


@register_hf_architecture("qwen2_5_omni", "qwen2_5_vl")
def _build_qwen25_family(
    hf_cfg: Dict[str, Any],
    model_dir: Path,
    options: Dict[str, Any],
) -> OmniModel:
    _validate_model_options(
        "qwen2_5_omni",
        options,
        {"max_pages", "vision_slices", "max_pixels", "system_prompt"},
    )
    max_pages = int(options.get("max_pages", 1024))
    vision_slices = int(options.get("vision_slices", 16))
    max_pixels = int(options.get("max_pixels", 1_003_520))
    system_prompt = options.get("system_prompt")
    cfg = Qwen25OmniConfig.from_hf_config(
        hf_cfg, max_pages=max_pages, vision_slices=vision_slices
    )
    model = Qwen25OmniModel(cfg)
    frontend = Qwen25FrontendAdapter(
        model_dir,
        cfg,
        max_pixels=max_pixels,
        system_prompt=system_prompt,
        audio_chunk_samples=32000,  # 2.0s = 200 mel frames matching Qwen2.5-Omni n_window=100
    )
    return _attach_chat_frontend(model, frontend)


@register_hf_architecture("qwen3_omni_moe")
def _build_qwen3_omni_moe(
    hf_cfg: Dict[str, Any],
    model_dir: Path,
    options: Dict[str, Any],
) -> OmniModel:
    _validate_model_options(
        "qwen3_omni_moe",
        options,
        {"max_pages", "vision_slices", "max_pixels", "system_prompt", "enable_talker"},
    )
    max_pages = int(options.get("max_pages", 1024))
    vision_slices = int(options.get("vision_slices", 16))
    max_pixels = int(options.get("max_pixels", 1_003_520))
    system_prompt = options.get("system_prompt")
    enable_talker = bool(options.get("enable_talker", True))
    cfg = Qwen3OmniMoeConfig.from_hf_config(
        hf_cfg,
        max_pages=max_pages,
        vision_slices=vision_slices,
        enable_talker=enable_talker,
    )
    model = Qwen3OmniMoeModel(cfg)
    frontend = Qwen25FrontendAdapter(
        model_dir,
        cfg,
        max_pixels=max_pixels,
        system_prompt=system_prompt,
        audio_chunk_samples=16000,  # 1.0s = 100 mel frames matching Qwen3-Omni n_window=50
    )
    return _attach_chat_frontend(model, frontend)


@register_hf_architecture("bailingmm_moe_v2_lite", "bailingmm_moe_v2")
def _build_ming_omni_moe(
    hf_cfg: Dict[str, Any],
    model_dir: Path,
    options: Dict[str, Any],
) -> OmniModel:
    _validate_model_options(
        "bailingmm_moe_v2_lite",
        options,
        {"max_pages", "vision_slices", "max_pixels", "system_prompt", "thinking"},
    )
    max_pages = int(options.get("max_pages", 2048))
    vision_slices = int(options.get("vision_slices", 16))
    max_pixels = int(options.get("max_pixels", 1_048_576))
    system_prompt = options.get("system_prompt")
    thinking = bool(options.get("thinking", False))
    cfg = MingOmniMoeConfig.from_hf_config(
        hf_cfg,
        max_pages=max_pages,
        vision_slices=vision_slices,
    )
    model = MingOmniMoeModel(cfg)
    frontend = MingFrontendAdapter(
        model_dir,
        cfg,
        max_pixels=max_pixels,
        system_prompt=system_prompt,
        thinking=thinking,
    )
    return _attach_chat_frontend(model, frontend)


@register_hf_architecture("qwen3_5", "qwen3_5_moe")
def _build_qwen35_family(
    hf_cfg: Dict[str, Any],
    model_dir: Path,
    options: Dict[str, Any],
) -> OmniModel:
    arch = str(hf_cfg.get("model_type", "qwen3_5")).lower()
    _validate_model_options(
        arch,
        options,
        {
            "max_pages",
            "vision_slices",
            "max_pixels",
            "system_prompt",
            "thinking",
            "reasoning_effort",
        },
    )
    max_pages = int(options.get("max_pages", 2048))
    vision_slices = int(options.get("vision_slices", 16))
    max_pixels = int(options.get("max_pixels", 1_048_576))
    system_prompt = options.get("system_prompt")
    thinking = bool(options.get("thinking", False))
    reasoning_effort = str(options.get("reasoning_effort", "xhigh"))
    cfg = Qwen35Config.from_hf_config(
        hf_cfg,
        max_pages=max_pages,
        vision_slices=vision_slices,
    )
    model = Qwen35VLMModel(cfg)
    frontend = Qwen35FrontendAdapter(
        model_dir,
        cfg,
        max_pixels=max_pixels,
        system_prompt=system_prompt,
        thinking=thinking,
        reasoning_effort=reasoning_effort,
    )
    return _attach_chat_frontend(model, frontend)


def build_registered_model(
    hf_cfg: Dict[str, Any],
    model_dir: Path,
    **options: Any,
) -> OmniModel:
    model_type = str(hf_cfg.get("model_type", "")).lower()
    builder = _HF_ARCH_REGISTRY.get(model_type)
    if builder is None:
        supported = ", ".join(sorted(_HF_ARCH_REGISTRY.keys()))
        raise ValueError(
            f"Unsupported HuggingFace model_type '{model_type}'. "
            f"Currently registered auto-models: [{supported}]. "
            "Custom architectures can be passed directly as an OmniModel instance to drt.Engine(model, weights=...)."
        )
    return builder(hf_cfg, model_dir, options)
