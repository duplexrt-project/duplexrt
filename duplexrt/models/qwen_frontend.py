"""Lightweight zero-PyTorch BPE tokenizer and spatial-tile visual patch frontend."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union
import unicodedata
import numpy as np


@lru_cache(maxsize=1)
def _bytes_to_unicode() -> Dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


_CONTRACTION_RE = re.compile(r"(?i:'s|'t|'re|'ve|'m|'ll|'d)")


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_number(ch: str) -> bool:
    return unicodedata.category(ch).startswith("N")


def _pretokenize_qwen2(text: str) -> List[str]:
    """Unicode-category-exact Qwen2 / GPT-4 pretokenizer (`\\p{L}`, `\\p{N}`, punctuation & whitespace)."""
    tokens: List[str] = []
    n = len(text)
    i = 0
    while i < n:
        m = _CONTRACTION_RE.match(text, i)
        if m is not None:
            tokens.append(m.group(0))
            i = m.end()
            continue

        ch = text[i]
        # [^\r\n\p{L}\p{N}]?\p{L}+
        if _is_letter(ch):
            j = i + 1
            while j < n and _is_letter(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if ch not in ("\r", "\n") and not _is_number(ch) and (i + 1 < n) and _is_letter(text[i + 1]):
            j = i + 2
            while j < n and _is_letter(text[j]):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # \p{N} (Qwen2 splits individual digits)
        if _is_number(ch):
            tokens.append(ch)
            i += 1
            continue

        #  ?[^\s\p{L}\p{N}]+[\r\n]*
        if ch == " " and (i + 1 < n) and (not text[i + 1].isspace()) and (not _is_letter(text[i + 1])) and (not _is_number(text[i + 1])):
            j = i + 2
            while j < n and (not text[j].isspace()) and (not _is_letter(text[j])) and (not _is_number(text[j])):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue
        if (not ch.isspace()) and (not _is_letter(ch)) and (not _is_number(ch)):
            j = i + 1
            while j < n and (not text[j].isspace()) and (not _is_letter(text[j])) and (not _is_number(text[j])):
                j += 1
            while j < n and text[j] in ("\r", "\n"):
                j += 1
            tokens.append(text[i:j])
            i = j
            continue

        # \s*[\r\n]+  |  \s+(?!\S)  |  \s+
        j = i
        has_nl = False
        last_nl_end = i
        while j < n and text[j].isspace():
            if text[j] in ("\r", "\n"):
                has_nl = True
                last_nl_end = j + 1
            j += 1
        if has_nl:
            tokens.append(text[i:last_nl_end])
            i = last_nl_end
        elif j < n and (j - i) > 1:
            # \s+(?!\S) leaves the final space before a non-space char for the next token's leading space
            tokens.append(text[i : j - 1])
            i = j - 1
        else:
            tokens.append(text[i:j])
            i = j
    return tokens


class ByteLevelBPETokenizer:
    """Zero-dependency Byte-Level BPE tokenizer compatible with HuggingFace vocab.json + merges.txt."""

    def __init__(self, model_dir: Union[str, Path]) -> None:
        base = Path(model_dir)
        vocab_path = base / "vocab.json"
        merges_path = base / "merges.txt"
        tok_json_path = base / "tokenizer.json"
        tok_cfg_path = base / "tokenizer_config.json"

        self.encoder: Dict[str, int] = {}
        merges_list: List[Tuple[str, str]] = []
        self.special_tokens: Dict[str, int] = {}

        if vocab_path.exists() and merges_path.exists():
            self.encoder = {
                str(k): int(v)
                for k, v in json.loads(vocab_path.read_text(encoding="utf-8")).items()
            }
            for line in merges_path.read_text(encoding="utf-8").splitlines():
                if not line or line.startswith("#"):
                    continue
                parts = line.split(" ")
                if len(parts) == 2:
                    merges_list.append((parts[0], parts[1]))
        elif tok_json_path.exists():
            tj = json.loads(tok_json_path.read_text(encoding="utf-8"))
            model_sec = tj.get("model", {})
            self.encoder = {str(k): int(v) for k, v in model_sec.get("vocab", {}).items()}
            for item in model_sec.get("merges", []):
                if isinstance(item, list) and len(item) == 2:
                    merges_list.append((str(item[0]), str(item[1])))
                elif isinstance(item, str):
                    parts = item.split(" ")
                    if len(parts) == 2:
                        merges_list.append((parts[0], parts[1]))
            for at in tj.get("added_tokens", []):
                content = str(at["content"])
                tid = int(at["id"])
                self.special_tokens[content] = tid
                self.encoder[content] = tid
        else:
            raise FileNotFoundError(
                f"Neither (vocab.json + merges.txt) nor tokenizer.json found in '{base}'"
            )

        cfg_eos_token: Optional[str] = None
        if tok_cfg_path.exists():
            tcfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            raw_eos = tcfg.get("eos_token")
            if isinstance(raw_eos, str):
                cfg_eos_token = raw_eos
            elif isinstance(raw_eos, dict) and isinstance(raw_eos.get("content"), str):
                cfg_eos_token = raw_eos["content"]
            for tid_str, meta in tcfg.get("added_tokens_decoder", {}).items():
                content = str(meta["content"])
                tid = int(tid_str)
                self.special_tokens[content] = tid
                self.encoder[content] = tid

        self.decoder: Dict[int, str] = {v: k for k, v in self.encoder.items()}
        self.bpe_ranks: Dict[Tuple[str, str], int] = {
            pair: idx for idx, pair in enumerate(merges_list)
        }
        self._byte_enc = _bytes_to_unicode()
        self._byte_dec = {v: k for k, v in self._byte_enc.items()}
        self._bpe_cache: Dict[str, Tuple[str, ...]] = {}

        if self.special_tokens:
            sorted_sp = sorted(self.special_tokens.keys(), key=len, reverse=True)
            self._special_re: Optional[re.Pattern[str]] = re.compile(
                "(" + "|".join(re.escape(s) for s in sorted_sp) + ")"
            )
        else:
            self._special_re = None

        self.im_start_id = self.special_tokens.get("<|im_start|>")
        self.im_end_id = self.special_tokens.get("<|im_end|>")
        self.endoftext_id = self.special_tokens.get("<|endoftext|>")
        self.startoftext_id = self.special_tokens.get("<|startoftext|>")
        self.role_end_id = self.special_tokens.get("<|role_end|>")
        self.role_bos_id = self.special_tokens.get("<role>")
        self.role_eos_id = self.special_tokens.get("</role>")
        if "<|vision_bos|>" in self.special_tokens:
            self.vision_start_token = "<|vision_bos|>"
            self.vision_end_token = "<|vision_eos|>"
        elif "<image>" in self.special_tokens and "</image>" in self.special_tokens:
            self.vision_start_token = "<image>"
            self.vision_end_token = "</image>"
        else:
            self.vision_start_token = "<|vision_start|>"
            self.vision_end_token = "<|vision_end|>"
        self.vision_bos_id = self.special_tokens.get(self.vision_start_token)
        self.vision_eos_id = self.special_tokens.get(self.vision_end_token)
        self.image_patch_id = self.special_tokens.get("<imagePatch>")
        if "<|audio_bos|>" in self.special_tokens:
            self.audio_start_token = "<|audio_bos|>"
            self.audio_end_token = "<|audio_eos|>"
        elif "<audio>" in self.special_tokens and "</audio>" in self.special_tokens:
            self.audio_start_token = "<audio>"
            self.audio_end_token = "</audio>"
        else:
            self.audio_start_token = "<|audio_start|>"
            self.audio_end_token = "<|audio_end|>"
        self.audio_bos_id = self.special_tokens.get(self.audio_start_token)
        self.audio_eos_id = self.special_tokens.get(self.audio_end_token)
        if "<|audio_pad|>" in self.special_tokens:
            self.audio_pad_id = self.special_tokens.get("<|audio_pad|>")
        elif "<|AUDIO|>" in self.special_tokens:
            self.audio_pad_id = self.special_tokens.get("<|AUDIO|>")
        else:
            self.audio_pad_id = self.special_tokens.get("<audioPatch>")
        self.tool_call_bos_id = self.special_tokens.get("<tool_call>")
        self.tool_call_eos_id = self.special_tokens.get("</tool_call>")
        self.tool_response_bos_id = self.special_tokens.get("<tool_response>")
        self.tool_response_eos_id = self.special_tokens.get("</tool_response>")
        self.think_bos_id = self.special_tokens.get("<think>")
        self.think_eos_id = self.special_tokens.get("</think>")
        self.tts_pad_id = self.special_tokens.get("<tts_pad>")
        self.tts_bos_id = self.special_tokens.get("<tts_text_bos>")
        self.tts_eod_id = self.special_tokens.get("<tts_text_eod>")
        cfg_eos_id = self.special_tokens.get(cfg_eos_token) if cfg_eos_token else None
        self.eos_token_ids = {
            tid
            for tid in (self.im_end_id, self.endoftext_id, self.role_end_id, cfg_eos_id)
            if tid is not None
        }

    def _bpe(self, token: str) -> Tuple[str, ...]:
        cached = self._bpe_cache.get(token)
        if cached is not None:
            return cached
        word = tuple(token)
        if len(word) <= 1:
            self._bpe_cache[token] = word
            return word

        while len(word) > 1:
            best_pair: Optional[Tuple[str, str]] = None
            best_rank = 1_000_000_000
            for i in range(len(word) - 1):
                pair = (word[i], word[i + 1])
                rank = self.bpe_ranks.get(pair)
                if rank is not None and rank < best_rank:
                    best_rank = rank
                    best_pair = pair
            if best_pair is None:
                break
            first, second = best_pair
            new_word: List[str] = []
            i = 0
            n = len(word)
            while i < n:
                if i < n - 1 and word[i] == first and word[i + 1] == second:
                    new_word.append(first + second)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)

        self._bpe_cache[token] = word
        return word

    def _encode_plain(self, text: str) -> List[int]:
        if not text:
            return []
        norm_text = unicodedata.normalize("NFC", text)
        ids: List[int] = []
        b_enc = self._byte_enc
        enc = self.encoder
        for match in _pretokenize_qwen2(norm_text):
            mapped = "".join(b_enc[b] for b in match.encode("utf-8"))
            for piece in self._bpe(mapped):
                ids.append(enc[piece])
        return ids

    def encode(self, text: str) -> List[int]:
        if not text:
            return []
        if self._special_re is None:
            return self._encode_plain(text)
        ids: List[int] = []
        for part in self._special_re.split(text):
            if not part:
                continue
            sp_id = self.special_tokens.get(part)
            if sp_id is not None:
                ids.append(sp_id)
            else:
                ids.extend(self._encode_plain(part))
        return ids

    _VISIBLE_INLINE_SPECIAL_TOKENS = frozenset(
        {"<tool_call>", "</tool_call>", "<think>", "</think>"}
    )

    def decode(self, token_ids: Sequence[int], *, skip_special_tokens: bool = True) -> str:
        special_id_set = set(self.special_tokens.values())
        visible_inline_ids = {
            self.special_tokens[t]
            for t in self._VISIBLE_INLINE_SPECIAL_TOKENS
            if t in self.special_tokens
        }
        pieces: List[str] = []
        raw_bytes = bytearray()

        def _flush_bytes() -> None:
            if raw_bytes:
                pieces.append(raw_bytes.decode("utf-8", errors="replace"))
                raw_bytes.clear()

        for tid in token_ids:
            tid_i = int(tid)
            if tid_i in special_id_set:
                _flush_bytes()
                if (not skip_special_tokens) or (tid_i in visible_inline_ids):
                    pieces.append(self.decoder.get(tid_i, ""))
                continue
            tok_str = self.decoder.get(tid_i, "")
            for ch in tok_str:
                b_val = self._byte_dec.get(ch)
                if b_val is not None:
                    raw_bytes.append(b_val)
                else:
                    _flush_bytes()
                    pieces.append(ch)
        _flush_bytes()
        return "".join(pieces)


@dataclass
class SpatialTiledFrame:
    """Window-aligned spatial tiles ready for O(1) PagedKVArena upsert & ViT slice encoding."""

    patches: np.ndarray  # [num_tiles, patches_per_tile (64), patch_dim (1176)] float32
    vit_pos_ids: np.ndarray  # [num_tiles, patches_per_tile (64), 2] int32 (vit h, vit w)
    llm_rel_coords: np.ndarray  # [num_tiles, tokens_per_tile (16), 2] int32 (rel llm h, rel llm w)
    tile_keys: List[int]  # length num_tiles (1-based keys; 0 reserved for system header page)
    content_hashes: List[int]  # length num_tiles (64-bit FNV-1a tile hashes)
    tile_rows: int
    tile_cols: int
    llm_grid_h: int
    llm_grid_w: int


def _resize_bilinear_uint8(img: np.ndarray, target_h: int, target_w: int) -> np.ndarray:
    src_h, src_w, _ = img.shape
    if src_h == target_h and src_w == target_w:
        return img
    ys = (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / float(target_h)) - 0.5
    xs = (np.arange(target_w, dtype=np.float32) + 0.5) * (src_w / float(target_w)) - 0.5
    ys = np.clip(ys, 0.0, float(src_h - 1))
    xs = np.clip(xs, 0.0, float(src_w - 1))

    y0 = np.floor(ys).astype(np.int32)
    x0 = np.floor(xs).astype(np.int32)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (ys - y0)[:, None, None]
    wx = (xs - x0)[None, :, None]

    f = img.astype(np.float32)
    top = f[y0][:, x0] * (1.0 - wx) + f[y0][:, x1] * wx
    bot = f[y1][:, x0] * (1.0 - wx) + f[y1][:, x1] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.round(out), 0.0, 255.0).astype(np.uint8)


def _hash_tiles_64bit(rgb_tiles: np.ndarray) -> List[int]:
    """Vectorized 64-bit content fingerprint per [H_win, W_win, 3] uint8 spatial tile."""
    n_tiles = int(rgb_tiles.shape[0])
    flat_u64 = rgb_tiles.reshape(n_tiles, -1).view(np.uint64)
    # Golden-ratio multiplicative rolling mix across all 64-bit words in each 112x112x3 tile
    n_words = int(flat_u64.shape[1])
    mults = (
        np.uint64(0x9E3779B97F4A7C15)
        * (np.arange(1, n_words + 1, dtype=np.uint64) ^ np.uint64(0xBF58476D1CE4E5B9))
    ) | np.uint64(1)
    mixed = flat_u64 * mults[None, :]
    h1 = np.bitwise_xor.reduce(mixed, axis=1)
    h2 = np.sum(mixed, axis=1, dtype=np.uint64)
    digest = (h1 ^ (h2 >> np.uint64(17)) ^ (h2 << np.uint64(31))) & np.uint64(0x7FFFFFFFFFFFFFFF)
    return [max(1, int(v)) for v in digest.tolist()]


class SpatialTileImageFrontend:
    """Converts raw RGB frames into 112x112 window-aligned spatial tiles matching Qwen2.5-Omni/VL."""

    def __init__(
        self,
        patch_size: int = 14,
        temporal_patch_size: int = 2,
        merge_size: int = 2,
        window_size: int = 112,
        max_pixels: int = 1_003_520,
        image_mean: Tuple[float, float, float] = (0.48145466, 0.4578275, 0.40821073),
        image_std: Tuple[float, float, float] = (0.26862954, 0.26130258, 0.27577711),
        center_llm_coords: bool = False,
    ) -> None:
        self.patch_size = patch_size
        self.temporal_patch_size = temporal_patch_size
        self.merge_size = merge_size
        self.window_size = window_size
        self.max_pixels = max_pixels
        self.center_llm_coords = bool(center_llm_coords)
        self.mean = np.asarray(image_mean, dtype=np.float32).reshape(3, 1, 1)
        self.std = np.asarray(image_std, dtype=np.float32).reshape(3, 1, 1)
        self._coord_cache: Dict[Tuple[int, int], Tuple[np.ndarray, np.ndarray, List[int]]] = {}

    @staticmethod
    def _coerce_rgb_uint8(image: Any) -> np.ndarray:
        if isinstance(image, (str, Path)):
            from PIL import Image

            with Image.open(image) as im:
                return np.asarray(im.convert("RGB"), dtype=np.uint8)
        if hasattr(image, "convert") and hasattr(image, "size"):
            return np.asarray(image.convert("RGB"), dtype=np.uint8)
        arr = np.asarray(image)
        if arr.ndim != 3:
            raise ValueError(f"Expected 3D RGB image array (H, W, 3), got shape {arr.shape}")
        if arr.shape[0] == 3 and arr.shape[-1] != 3:
            arr = np.transpose(arr, (1, 2, 0))
        if arr.shape[-1] == 4:
            arr = arr[:, :, :3]
        if arr.shape[-1] != 3:
            raise ValueError(f"Expected 3 RGB channels, got shape {arr.shape}")
        if np.issubdtype(arr.dtype, np.floating):
            scale = 255.0 if float(arr.max(initial=0.0)) <= 1.05 else 1.0
            return np.clip(np.round(arr * scale), 0.0, 255.0).astype(np.uint8)
        return np.ascontiguousarray(arr, dtype=np.uint8)

    def _target_window_grid(self, h: int, w: int) -> Tuple[int, int]:
        win = self.window_size
        if h * w > self.max_pixels:
            scale = np.sqrt(float(self.max_pixels) / float(h * w))
            h = max(win, int(h * scale))
            w = max(win, int(w * scale))
        target_h = max(win, int(round(h / float(win))) * win)
        target_w = max(win, int(round(w / float(win))) * win)
        while target_h * target_w > self.max_pixels and (target_h > win or target_w > win):
            if target_h >= target_w and target_h > win:
                target_h -= win
            elif target_w > win:
                target_w -= win
        return target_h, target_w

    def _get_cached_coords(
        self, tile_rows: int, tile_cols: int
    ) -> Tuple[np.ndarray, np.ndarray, List[int]]:
        cached = self._coord_cache.get((tile_rows, tile_cols))
        if cached is not None:
            return cached

        mer = self.merge_size
        mer_per_win = self.window_size // (self.patch_size * mer)  # 112 // 28 = 4
        n_tiles = tile_rows * tile_cols
        llm_grid_h = tile_rows * mer_per_win
        llm_grid_w = tile_cols * mer_per_win
        h_off = ((llm_grid_h - 1) // 2) if self.center_llm_coords else 0
        w_off = ((llm_grid_w - 1) // 2) if self.center_llm_coords else 0

        # 1. ViT 2D patch rotary coordinates [num_tiles, 64, 2]
        vit_pos = np.zeros((n_tiles, mer_per_win * mer_per_win * mer * mer, 2), dtype=np.int32)
        # 2. Thinker 2D M-RoPE relative spatial coordinates [num_tiles, 16, 2]
        llm_pos = np.zeros((n_tiles, mer_per_win * mer_per_win, 2), dtype=np.int32)
        keys: List[int] = []

        for tr in range(tile_rows):
            for tc in range(tile_cols):
                t_idx = tr * tile_cols + tc
                # Key 0 is reserved for the session's fixed 16-token system/vision_bos header page.
                # Pack (tile_rows, tile_cols, tr, tc) into 63-bit key so resolution changes never alias.
                grid_tag = ((tile_rows & 0x3FFF) << 48) | ((tile_cols & 0xFFFF) << 32)
                keys.append(1 + (grid_tag | ((tr & 0xFFFF) << 16) | (tc & 0xFFFF)))
                p_cursor = 0
                m_cursor = 0
                for sr in range(mer_per_win):
                    for sc in range(mer_per_win):
                        llm_r = tr * mer_per_win + sr
                        llm_c = tc * mer_per_win + sc
                        llm_pos[t_idx, m_cursor, 0] = llm_r - h_off
                        llm_pos[t_idx, m_cursor, 1] = llm_c - w_off
                        m_cursor += 1
                        for mr in range(mer):
                            for mc in range(mer):
                                vit_pos[t_idx, p_cursor, 0] = llm_r * mer + mr
                                vit_pos[t_idx, p_cursor, 1] = llm_c * mer + mc
                                p_cursor += 1

        res = (vit_pos, llm_pos, keys)
        self._coord_cache[(tile_rows, tile_cols)] = res
        return res

    def process(self, image: Any) -> SpatialTiledFrame:
        rgb = self._coerce_rgb_uint8(image)
        target_h, target_w = self._target_window_grid(int(rgb.shape[0]), int(rgb.shape[1]))
        rgb = _resize_bilinear_uint8(rgb, target_h, target_w)

        win = self.window_size
        ps = self.patch_size
        mer = self.merge_size
        tp = self.temporal_patch_size
        mer_per_win = win // (ps * mer)  # 4

        tile_rows = target_h // win
        tile_cols = target_w // win
        n_tiles = tile_rows * tile_cols

        # Hash raw uint8 112x112x3 spatial windows before float normalization for O(1) dirty detection
        rgb_tiles = (
            rgb.reshape(tile_rows, win, tile_cols, win, 3)
            .transpose(0, 2, 1, 3, 4)
            .reshape(n_tiles, win, win, 3)
        )
        hashes = _hash_tiles_64bit(rgb_tiles)

        # Normalize to float32 CHW and lay out patches in exact Qwen2.5-Omni/VL window-block order
        chw = (rgb.transpose(2, 0, 1).astype(np.float32) * (1.0 / 255.0) - self.mean) / self.std
        # Shape: [3, tile_rows, 4, 2, 14, tile_cols, 4, 2, 14]
        grouped = chw.reshape(3, tile_rows, mer_per_win, mer, ps, tile_cols, mer_per_win, mer, ps)
        # Reorder to [tile_rows, tile_cols, 4 (sr), 4 (sc), 2 (mr), 2 (mc), 3 (C), 14 (ph), 14 (pw)]
        tiled = grouped.transpose(1, 5, 2, 6, 3, 7, 0, 4, 8)
        # Expand temporal_patch_size=2 after channel axis -> [..., 3, 2, 14, 14]
        tiled_t = np.repeat(tiled[:, :, :, :, :, :, :, None, :, :], tp, axis=7)
        patches = np.ascontiguousarray(
            tiled_t.reshape(n_tiles, mer_per_win * mer_per_win * mer * mer, 3 * tp * ps * ps),
            dtype=np.float32,
        )

        vit_pos, llm_pos, keys = self._get_cached_coords(tile_rows, tile_cols)
        return SpatialTiledFrame(
            patches=patches,
            vit_pos_ids=vit_pos,
            llm_rel_coords=llm_pos,
            tile_keys=keys,
            content_hashes=hashes,
            tile_rows=tile_rows,
            tile_cols=tile_cols,
            llm_grid_h=tile_rows * mer_per_win,
            llm_grid_w=tile_cols * mer_per_win,
        )


def _slaney_hz_to_mel(freq: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = 27.0 / np.log(6.4)
    if isinstance(freq, np.ndarray):
        mels = 3.0 * freq / 200.0
        log_reg = freq >= min_log_hertz
        mels[log_reg] = min_log_mel + np.log(freq[log_reg] / min_log_hertz) * logstep
        return mels
    if freq >= min_log_hertz:
        return float(min_log_mel + np.log(freq / min_log_hertz) * logstep)
    return float(3.0 * freq / 200.0)


def _slaney_mel_to_hz(mels: np.ndarray) -> np.ndarray:
    min_log_hertz = 1000.0
    min_log_mel = 15.0
    logstep = np.log(6.4) / 27.0
    freqs = 200.0 * mels / 3.0
    log_reg = mels >= min_log_mel
    freqs[log_reg] = min_log_hertz * np.exp(logstep * (mels[log_reg] - min_log_mel))
    return freqs


@lru_cache(maxsize=4)
def _build_slaney_mel_filters(
    num_frequency_bins: int = 201,
    num_mel_filters: int = 128,
    min_frequency: float = 0.0,
    max_frequency: float = 8000.0,
    sampling_rate: int = 16000,
) -> np.ndarray:
    mel_min = _slaney_hz_to_mel(min_frequency)
    mel_max = _slaney_hz_to_mel(max_frequency)
    mel_pts = np.linspace(float(mel_min), float(mel_max), num_mel_filters + 2, dtype=np.float64)
    filter_freqs = _slaney_mel_to_hz(mel_pts)
    fft_freqs = np.linspace(0.0, float(sampling_rate // 2), num_frequency_bins, dtype=np.float64)

    f_diff = np.diff(filter_freqs)
    slopes = filter_freqs[None, :] - fft_freqs[:, None]
    down_slopes = -slopes[:, :-2] / f_diff[:-1]
    up_slopes = slopes[:, 2:] / f_diff[1:]
    fb = np.maximum(0.0, np.minimum(down_slopes, up_slopes)).astype(np.float32)
    enorm = (2.0 / (filter_freqs[2 : num_mel_filters + 2] - filter_freqs[:num_mel_filters])).astype(
        np.float32
    )
    fb *= enorm[None, :]
    return np.ascontiguousarray(fb, dtype=np.float32)  # [201, 128]


def _read_wav_mono_f32(path: Union[str, Path]) -> Tuple[np.ndarray, int]:
    """Zero-dependency RIFF WAV reader supporting PCM int16/int24/int32 and IEEE float32."""
    import struct

    raw = Path(path).read_bytes()
    if len(raw) < 44 or raw[:4] != b"RIFF" or raw[8:12] != b"WAVE":
        raise ValueError(f"Unsupported WAV header in '{path}'")
    pos = 12
    fmt_tag = 1
    channels = 1
    sample_rate = 16000
    bits_per_sample = 16
    pcm_bytes = b""
    while pos + 8 <= len(raw):
        cid = raw[pos : pos + 4]
        csz = struct.unpack_from("<I", raw, pos + 4)[0]
        body = raw[pos + 8 : pos + 8 + csz]
        if cid == b"fmt " and len(body) >= 16:
            fmt_tag, channels, sample_rate, _br, _ba, bits_per_sample = struct.unpack_from(
                "<HHIIHH", body, 0
            )
            if fmt_tag == 0xFFFE and len(body) >= 26:
                fmt_tag = struct.unpack_from("<H", body, 24)[0]
        elif cid == b"data":
            pcm_bytes = body
            break
        pos += 8 + csz + (csz & 1)

    if fmt_tag == 3 and bits_per_sample == 32:
        samples = np.frombuffer(pcm_bytes, dtype=np.float32).copy()
    elif fmt_tag == 1 and bits_per_sample == 16:
        samples = np.frombuffer(pcm_bytes, dtype=np.int16).astype(np.float32) * (1.0 / 32768.0)
    elif fmt_tag == 1 and bits_per_sample == 32:
        samples = np.frombuffer(pcm_bytes, dtype=np.int32).astype(np.float32) * (1.0 / 2147483648.0)
    elif fmt_tag == 1 and bits_per_sample == 24:
        n = len(pcm_bytes) // 3
        u8 = np.frombuffer(pcm_bytes[: n * 3], dtype=np.uint8).reshape(n, 3)
        i32 = (
            u8[:, 0].astype(np.int32)
            | (u8[:, 1].astype(np.int32) << 8)
            | (u8[:, 2].astype(np.int32) << 16)
        )
        i32 = np.where(i32 & 0x800000, i32 - 0x1000000, i32)
        samples = i32.astype(np.float32) * (1.0 / 8388608.0)
    else:
        raise ValueError(f"Unsupported WAV format tag={fmt_tag} bits={bits_per_sample}")

    if channels > 1:
        n_frames = len(samples) // channels
        samples = samples[: n_frames * channels].reshape(n_frames, channels).mean(axis=1)
    return np.ascontiguousarray(samples, dtype=np.float32), int(sample_rate)


def resample_mono_f32(pcm: np.ndarray, src_sr: int, dst_sr: int = 16000) -> np.ndarray:
    if src_sr == dst_sr or pcm.size == 0:
        return np.ascontiguousarray(pcm, dtype=np.float32)
    out_len = max(1, int(round(pcm.shape[0] * (float(dst_sr) / float(src_sr)))))
    src_x = np.linspace(0.0, float(max(0, pcm.shape[0] - 1)), out_len, dtype=np.float32)
    idx0 = np.floor(src_x).astype(np.int32)
    idx1 = np.minimum(idx0 + 1, pcm.shape[0] - 1)
    frac = src_x - idx0.astype(np.float32)
    out = pcm[idx0] * (1.0 - frac) + pcm[idx1] * frac
    return np.ascontiguousarray(out, dtype=np.float32)


class WhisperMelFrontend:
    """Zero-PyTorch 16 kHz Whisper STFT + 128-bin Slaney Log-Mel frontend (streaming & full-clip)."""

    def __init__(
        self,
        num_mel_bins: int = 128,
        sampling_rate: int = 16000,
        n_fft: int = 400,
        hop_length: int = 160,
    ) -> None:
        self.num_mel_bins = num_mel_bins
        self.sampling_rate = sampling_rate
        self.n_fft = n_fft
        self.hop_length = hop_length
        # Periodic Hann window matching torch.hann_window(n_fft, periodic=True)
        self.window = (
            0.5 * (1.0 - np.cos(2.0 * np.pi * np.arange(n_fft, dtype=np.float64) / float(n_fft)))
        ).astype(np.float32)
        self.mel_filters = _build_slaney_mel_filters(
            num_frequency_bins=n_fft // 2 + 1,
            num_mel_filters=num_mel_bins,
            min_frequency=0.0,
            max_frequency=float(sampling_rate // 2),
            sampling_rate=sampling_rate,
        )

    def coerce_pcm_16k(self, audio: Any) -> Tuple[np.ndarray, bool, bool]:
        """Normalizes raw PCM / (pcm, sr) / dict / WAV path into (mono_16k_f32, is_bos, is_eos)."""
        is_bos = True
        is_eos = True
        sr = self.sampling_rate
        if isinstance(audio, dict):
            is_bos = bool(audio.get("bos", False))
            is_eos = bool(audio.get("eof", audio.get("eos", False)))
            sr = int(audio.get("sample_rate", self.sampling_rate))
            raw = audio.get("pcm", audio.get("waveform"))
        elif isinstance(audio, tuple) and len(audio) >= 2:
            raw, sr = audio[0], int(audio[1])
            if len(audio) >= 3:
                is_eos = bool(audio[2])
        elif isinstance(audio, (str, Path)):
            raw, sr = _read_wav_mono_f32(audio)
        else:
            raw = audio

        arr = np.asarray(raw)
        if arr.ndim == 2:
            arr = arr.mean(axis=0) if arr.shape[0] <= 2 and arr.shape[1] > 2 else arr.mean(axis=1)
        if np.issubdtype(arr.dtype, np.integer):
            info = np.iinfo(arr.dtype)
            arr = arr.astype(np.float32) / float(max(abs(info.min), info.max))
        else:
            arr = arr.astype(np.float32, copy=False)
        pcm_16k = resample_mono_f32(arr.reshape(-1), sr, self.sampling_rate)
        return pcm_16k, is_bos, is_eos

    def extract_log_mel(
        self, pcm_16k: np.ndarray, *, ref_max_log10: Optional[float] = None
    ) -> Tuple[np.ndarray, float]:
        """Returns (log_mel [num_mel_bins, num_frames], observed_max_log10)."""
        if pcm_16k.shape[0] < self.hop_length:
            pcm_16k = np.pad(pcm_16k, (0, self.hop_length - pcm_16k.shape[0]))
        pad = self.n_fft // 2
        if pcm_16k.shape[0] <= pad:
            padded = np.pad(pcm_16k, (pad, pad), mode="constant")
        else:
            padded = np.pad(pcm_16k, (pad, pad), mode="reflect")
        frames = np.lib.stride_tricks.sliding_window_view(padded, self.n_fft)[:: self.hop_length]
        if frames.shape[0] > 1:
            frames = frames[:-1]
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=self.n_fft, axis=-1)
        power = (spec.real.astype(np.float32) ** 2) + (spec.imag.astype(np.float32) ** 2)
        mel = power @ self.mel_filters  # [num_frames, 128]
        log_spec = np.log10(np.maximum(mel, 1e-10))
        obs_max = float(log_spec.max()) if log_spec.size > 0 else 0.0
        eff_max = obs_max if ref_max_log10 is None else max(obs_max, float(ref_max_log10))
        log_spec = np.maximum(log_spec, eff_max - 8.0)
        log_spec = (log_spec + 4.0) * 0.25
        return np.ascontiguousarray(log_spec.T, dtype=np.float32), eff_max
