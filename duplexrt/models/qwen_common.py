"""Shared 3-Axis M-RoPE & Spatial-Tile Canvas Primitives for Qwen Multimodal Models.

All KV writes, logical causal tile anchoring, visibility toggling, partial-page sealing,
and 3D M-RoPE attention execute strictly through DuplexRT's narrow-waist PagedKVArena
and TemporalAttentionBlock primitives — zero direct KV buffer indexing.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple
import numpy as np

from ..api import PagedKVHandle
from ..backends.base import BackendDevice, EMPTY_KV_TOBS_NS
from ..nn.layers import Embedding, TemporalAttentionBlock
from ..runtime import StageExecutionContext

SEC_NS: int = 1_000_000_000


@dataclass
class VisionFramePacket:
    """Device-ready spatial tile payload paired with ViT & 2D M-RoPE relative coordinates."""

    patches_dev: Any  # [num_tiles, patches_per_tile, patch_dim] on device
    vit_pos_ids: np.ndarray  # [num_tiles, patches_per_tile, 2] int32
    llm_rel_coords: np.ndarray  # [num_tiles, page_size, 2] int32 intrinsic (r, c)
    llm_grid_h: int
    llm_grid_w: int
    header_token_ids: np.ndarray  # [N_hdr] int32 page-aligned (<|im_start|>system ... <|vision_start|>)


@dataclass
class AudioChunkPacket:
    """Device-ready incremental 16 kHz audio mel chunk paired with turn framing tokens."""

    mel_frames: np.ndarray  # [128, T_mel] float32 (T_mel == 0 for pure framing / trigger)
    prefix_token_ids: np.ndarray  # [P] int32
    suffix_token_ids: np.ndarray  # [S] int32
    trigger_decode: bool = False
    consumed: bool = False


@dataclass
class CachedVisualFrame:
    """Latest ViT-merged full-frame visual features ready for O(dirty) Thinker anchoring."""

    step_id: int
    h_vis: Any  # [1, total_tiles * page_size, hidden_size]
    deepstack: List[Any]  # empty on Qwen2.5; 3x [1, total_tiles * page_size, hidden_size] on Qwen3
    vis_keys: List[int]
    grid_hashes: List[int]
    frame_gen: int
    all_llm_rel_coords: np.ndarray  # [total_tiles, page_size, 2] int32
    llm_grid_h: int
    llm_grid_w: int
    header_token_ids: np.ndarray
    t_obs_ns: int
    tile_ttl_ns: int


@dataclass
class QwenCanvasSessionState:
    """Compact per-session M-RoPE position & visual canvas tracker (physical KV lives in C++)."""

    pos_cursor: int = 0
    pos_by_step: Dict[int, int] = field(default_factory=lambda: {0: 0})
    has_causal_tokens: bool = False
    header_written: bool = False
    header_pages: int = 0
    header_user_offset: int = 0
    canvas_grid_hw: Tuple[int, int] = (0, 0)
    canvas_origin_pos: int = 0
    active_vis_keys: List[int] = field(default_factory=list)
    vis_frame_gen: int = 0
    anchored_vis_frame_gen: int = -1
    turn_vis_anchored: bool = False
    pending_turn_reanchor: bool = False
    last_grid_hashes: List[int] = field(default_factory=list)
    history_tainted_vis_keys: Set[int] = field(default_factory=set)
    latest_vis: Optional[CachedVisualFrame] = None
    step_undo: Dict[int, Any] = field(default_factory=dict)

    def snapshot_canvas(self, step_id: int, extra: Any = None) -> None:
        if step_id not in self.step_undo:
            self.step_undo[step_id] = (
                self.has_causal_tokens,
                self.header_written,
                self.header_pages,
                self.header_user_offset,
                self.canvas_grid_hw,
                self.canvas_origin_pos,
                list(self.active_vis_keys),
                self.vis_frame_gen,
                self.anchored_vis_frame_gen,
                self.turn_vis_anchored,
                self.pending_turn_reanchor,
                list(self.last_grid_hashes),
                set(self.history_tainted_vis_keys),
                self.latest_vis,
                extra,
            )
        elif extra is not None and self.step_undo[step_id][-1] is None:
            self.step_undo[step_id] = (*self.step_undo[step_id][:-1], extra)

    def advance_pos(self, step_id: int, count: int, *, mark_causal: bool = True) -> np.ndarray:
        if mark_causal and count > 0 and not self.has_causal_tokens:
            self.snapshot_canvas(step_id)
            self.has_causal_tokens = True
        p_vec = np.arange(self.pos_cursor, self.pos_cursor + count, dtype=np.int32)
        self.pos_cursor += int(count)
        self.pos_by_step[step_id] = self.pos_cursor
        return p_vec

    def rewind_canvas(
        self,
        confirmed_step: int,
        restore_extra: Optional[Callable[[Any], None]] = None,
    ) -> None:
        for s in sorted([k for k in self.step_undo if k > confirmed_step], reverse=True):
            (
                self.has_causal_tokens,
                self.header_written,
                self.header_pages,
                self.header_user_offset,
                self.canvas_grid_hw,
                self.canvas_origin_pos,
                act_keys,
                self.vis_frame_gen,
                self.anchored_vis_frame_gen,
                self.turn_vis_anchored,
                self.pending_turn_reanchor,
                last_hashes,
                tainted,
                self.latest_vis,
                extra,
            ) = self.step_undo.pop(s)
            self.active_vis_keys = list(act_keys)
            self.last_grid_hashes = list(last_hashes)
            self.history_tainted_vis_keys = set(tainted)
            if restore_extra is not None and extra is not None:
                restore_extra(extra)

        self.pos_by_step = {s: p for s, p in self.pos_by_step.items() if s <= confirmed_step}
        best = max(self.pos_by_step) if self.pos_by_step else 0
        self.pos_cursor = self.pos_by_step.get(best, 0)

    def reset_causal(self, page_size: int, canvas_pos_span: Optional[int] = None) -> None:
        self.step_undo.clear()
        self.has_causal_tokens = False
        self.turn_vis_anchored = False
        self.pending_turn_reanchor = False
        if self.header_written:
            expected_orig = self.header_pages * page_size
            if (
                self.canvas_origin_pos != expected_orig
                or self.history_tainted_vis_keys
                or (
                    self.latest_vis is not None
                    and self.anchored_vis_frame_gen != self.latest_vis.frame_gen
                )
            ):
                self.anchored_vis_frame_gen = -1
            span = (
                max(self.canvas_grid_hw[0], self.canvas_grid_hw[1])
                if canvas_pos_span is None
                else int(canvas_pos_span)
            )
            self.pos_cursor = expected_orig + span
            self.pos_by_step = {0: self.pos_cursor}
        else:
            if self.active_vis_keys or self.latest_vis is not None:
                self.anchored_vis_frame_gen = -1
            self.pos_cursor = 0
            self.pos_by_step = {0: 0}


def header_page_keys(hdr_pages: int) -> List[int]:
    return [0] + [(1 << 62) | p for p in range(1, hdr_pages)]


def compute_header_hashes(header_token_ids: np.ndarray, page_size: int) -> List[int]:
    hdr_pages = int(header_token_ids.shape[0]) // page_size
    out: List[int] = []
    for p in range(hdr_pages):
        h = (0xCBF29CE484222325 ^ (p + 1)) & 0xFFFFFFFFFFFFFFFF
        seg = header_token_ids[p * page_size : (p + 1) * page_size]
        for tid in seg.tolist():
            h = ((h ^ (int(tid) & 0xFFFFFFFF)) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
        out.append(int((h & 0x7FFFFFFFFFFFFFFD) | 1))
    return out


def compute_grid_vis_hashes(raw_hashes: Sequence[int], grid_h: int, grid_w: int) -> List[int]:
    """Mixes intrinsic (grid_h, grid_w) into each tile content hash without turn/step salting."""
    geom = (((int(grid_h) & 0xFFFF) << 16) | (int(grid_w) & 0xFFFF)) * 0x9E3779B97F4A7C15
    geom &= 0x7FFFFFFFFFFFFFFF
    return [int((((int(h) ^ geom) & 0x7FFFFFFFFFFFFFFD) | 2)) for h in raw_hashes]


def find_user_role_offset(
    header_ids: np.ndarray,
    im_start_id: int,
    user_id: int,
    *,
    turn_open_prefixes: Optional[Sequence[Sequence[int]]] = None,
) -> int:
    n = int(header_ids.shape[0])
    if turn_open_prefixes:
        tok_list = [int(t) for t in header_ids.tolist()]
        for idx in range(n):
            for pref in turn_open_prefixes:
                plen = len(pref)
                if plen > 0 and idx + plen <= n and tok_list[idx : idx + plen] == list(pref):
                    return idx
        raise ValueError("User turn prefix not found in header_token_ids")
    for idx in range(n - 1):
        if int(header_ids[idx]) == im_start_id and int(header_ids[idx + 1]) == user_id:
            return idx
    raise ValueError("User role header [im_start_id, user_id] not found in header_token_ids")


def find_user_turn_offsets(
    tok_ids: np.ndarray,
    im_start_id: int,
    user_id: int,
    *,
    turn_open_prefixes: Optional[Sequence[Sequence[int]]] = None,
    consume_newline: bool = True,
    newline_token_id: int = 198,
) -> Optional[Tuple[int, int]]:
    n = int(tok_ids.size)
    if turn_open_prefixes:
        tok_list = [int(t) for t in tok_ids.tolist()]
        for idx in range(n):
            for pref in turn_open_prefixes:
                plen = len(pref)
                if plen > 0 and idx + plen <= n and tok_list[idx : idx + plen] == list(pref):
                    body = idx + plen
                    if consume_newline and body < n and tok_list[body] == int(newline_token_id):
                        body += 1
                    return idx, body
        return None
    for idx in range(n - 1):
        if int(tok_ids[idx]) == im_start_id and int(tok_ids[idx + 1]) == user_id:
            body = idx + 2
            if consume_newline and body < n and int(tok_ids[body]) == int(newline_token_id):
                body += 1
            return idx, body
    return None


def merge_tile_blocks(
    be: BackendDevice,
    prev_full: Optional[Any],
    dirty_blocks: Any,
    vis_dirty: Sequence[int],
    total_tiles: int,
    page_size: int,
) -> Any:
    if prev_full is None or len(vis_dirty) == total_tiles:
        return dirty_blocks
    dirty_map = {int(t_idx): local_i for local_i, t_idx in enumerate(vis_dirty)}
    segs: List[Any] = []
    for t_idx in range(total_tiles):
        local_i = dirty_map.get(t_idx)
        if local_i is not None:
            segs.append(dirty_blocks[:, local_i * page_size : (local_i + 1) * page_size, :])
        else:
            segs.append(prev_full[:, t_idx * page_size : (t_idx + 1) * page_size, :])
    return be.concat(segs, axis=1)


def select_dirty_tile_blocks(
    be: BackendDevice,
    full_blocks: Any,
    vis_dirty: Sequence[int],
    total_tiles: int,
    page_size: int,
) -> Any:
    if len(vis_dirty) == total_tiles:
        return full_blocks
    segs = [
        full_blocks[:, int(ti) * page_size : (int(ti) + 1) * page_size, :]
        for ti in vis_dirty
    ]
    return be.concat(segs, axis=1) if len(segs) > 1 else segs[0]


@dataclass
class MixedCanvasSegment:
    """Contiguous segment (header/framing, dirty spatial tiles, or causal tokens) in a fused pass."""

    x: Any  # [1, seg_len, hidden_size]
    write_slots: np.ndarray  # [seg_len] int32
    t_obs_ns: np.ndarray  # [seg_len] int64
    spatial_coords: np.ndarray  # [seg_len, 2] int32
    causal_ranks: np.ndarray  # [seg_len] int32
    deepstack: Sequence[Optional[Any]] = ()
    vis_dirty: Sequence[int] = ()
    total_vis_tiles: int = 0
    mm_mask_np: Optional[np.ndarray] = None
    tok_ids: Optional[np.ndarray] = None
    default_in_user: bool = False
    marks_vis_anchor: bool = False


def allocate_causal_segment(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    sid: int,
    step_id: int,
    st: QwenCanvasSessionState,
    x_emb: Any,
    *,
    mm_mask_np: Optional[np.ndarray] = None,
    tok_ids: Optional[np.ndarray] = None,
    default_in_user: bool = False,
    marks_vis_anchor: bool = False,
) -> MixedCanvasSegment:
    """Allocates causal KV write slots and monotonic 1D M-RoPE timestamps for a causal token chunk."""
    L = int(x_emb.shape[1])
    ctx.touch_kv(kv_handle)
    p_vec = st.advance_pos(step_id, L)
    t_ns = p_vec.astype(np.int64) * SEC_NS
    ws_list = ctx.engine.kv_arenas[kv_handle.arena_idx].allocate_causal_slots(sid, step_id, L)
    ctx.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
    return MixedCanvasSegment(
        x=x_emb,
        write_slots=np.asarray(ws_list, dtype=np.int32),
        t_obs_ns=t_ns,
        spatial_coords=np.zeros((L, 2), dtype=np.int32),
        causal_ranks=np.zeros((L,), dtype=np.int32),
        mm_mask_np=mm_mask_np,
        tok_ids=tok_ids,
        default_in_user=default_in_user,
        marks_vis_anchor=marks_vis_anchor,
    )


def run_canvas_thinker_layers(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    thinker_blocks: Sequence[TemporalAttentionBlock],
    item: Dict[str, Any],
    thk_lo: int,
    thk_hi: int,
    *,
    page_size: int,
    on_layer_vis_tap: Optional[Callable[[int, Any, List[int], int], None]] = None,
    vis_tap_layer_idx: Optional[int] = None,
) -> None:
    """Writes dirty header/visual KV and runs compiled 3-axis M-RoPE slice across thinker_blocks[thk_lo:thk_hi]."""
    be = ctx.backend
    tstate = item.get("thk_state")

    if tstate is None:
        sid = int(item["session_id"])
        step_id = int(item["step_id"])
        hdr_len = int(item.get("hdr_len", 0))
        vis_origin_pos = int(item["vis_origin_pos"])
        llm_grid_w = int(item["llm_grid_w"])
        all_rel = item["all_llm_rel_coords"]

        parts_x: List[Any] = []
        ws_parts: List[np.ndarray] = []
        t_obs_parts: List[np.ndarray] = []
        sp_parts: List[np.ndarray] = []
        rk_parts: List[np.ndarray] = []
        vis_offset = 0
        vis_len = 0

        h_hdr = item.get("h_hdr")
        hdr_dirty: List[int] = item.get("hdr_dirty", [])
        if h_hdr is not None and hdr_dirty:
            parts_x.append(h_hdr)
            vis_offset = int(h_hdr.shape[1])
            ws_parts.append(np.asarray(item["hdr_write_slots"], dtype=np.int32))
            hdr_pos = np.concatenate(
                [
                    np.arange(p_i * page_size, (p_i + 1) * page_size, dtype=np.int32)
                    for p_i in hdr_dirty
                ],
                axis=0,
            )
            t_obs_parts.append(hdr_pos.astype(np.int64) * SEC_NS)
            sp_parts.append(np.zeros((int(hdr_pos.shape[0]), 2), dtype=np.int32))
            rk_parts.append((hdr_pos - hdr_len).astype(np.int32))

        h_vis = item.get("h_vis")
        vis_dirty: List[int] = item.get("vis_dirty", [])
        if h_vis is not None and vis_dirty:
            parts_x.append(h_vis)
            vis_len = int(h_vis.shape[1])
            ws_parts.append(np.asarray(item["vis_write_slots"], dtype=np.int32))
            d_rel = all_rel[vis_dirty].reshape(-1, 2).astype(np.int32)
            n_vis = int(d_rel.shape[0])
            t_obs_parts.append(np.full((n_vis,), vis_origin_pos * SEC_NS, dtype=np.int64))
            sp_parts.append(d_rel)
            r_zero = d_rel[:, 0] - int(all_rel[..., 0].min())
            c_zero = d_rel[:, 1] - int(all_rel[..., 1].min())
            rk_parts.append((1 + r_zero * llm_grid_w + c_zero).astype(np.int32))

        if not parts_x:
            return

        x_cur = be.concat(parts_x, axis=1) if len(parts_x) > 1 else parts_x[0]
        q_len = int(x_cur.shape[1])
        tstate = {
            "sid": sid,
            "step_id": step_id,
            "x_cur": x_cur,
            "q_len": q_len,
            "vis_offset": vis_offset,
            "vis_len": vis_len,
            "ws_np": np.concatenate(ws_parts, axis=0),
            "t_obs_np": np.concatenate(t_obs_parts, axis=0),
            "sp_np": np.concatenate(sp_parts, axis=0),
            "rk_np": np.concatenate(rk_parts, axis=0),
        }
        item["thk_state"] = tstate

    q_len = int(tstate["q_len"])
    vis_offset = int(tstate["vis_offset"])
    vis_len = int(tstate["vis_len"])
    deepstack: Sequence[Optional[Any]] = item.get("deepstack") or ()
    vis_dirty_cur: List[int] = item.get("vis_dirty", [])
    tot_tiles = int(item.get("total_vis_tiles", 0))

    slice_residuals: List[Optional[Any]] = []
    if deepstack and thk_lo < len(deepstack):
        hi_ds = min(thk_hi, len(deepstack))
        for l_idx in range(thk_lo, hi_ds):
            ds_feat = deepstack[l_idx]
            if ds_feat is not None and vis_len > 0:
                right_pad = q_len - (vis_offset + vis_len)
                slice_residuals.append(
                    ds_feat
                    if (vis_offset == 0 and right_pad == 0)
                    else be.pad_axis1(ds_feat, vis_offset, right_pad)
                )
            else:
                slice_residuals.append(None)

    rel_tap = (
        (vis_tap_layer_idx - thk_lo)
        if (
            on_layer_vis_tap is not None
            and vis_tap_layer_idx is not None
            and thk_lo <= vis_tap_layer_idx < thk_hi
            and vis_len > 0
            and vis_dirty_cur
        )
        else None
    )
    model_tag = type(thinker_blocks[thk_lo]).__name__
    x_out, h_tap = ctx.run_compiled_paged_pass(
        f"canvas_thk_{model_tag}_{thk_lo}_{thk_hi}",
        kv_handle,
        thinker_blocks[thk_lo:thk_hi],
        tstate["x_cur"],
        session_id=int(tstate["sid"]),
        step_id=int(tstate["step_id"]),
        write_slots_1d=tstate["ws_np"],
        token_t_obs_ns_1d=tstate["t_obs_np"],
        spatial_coords_2d=tstate["sp_np"],
        causal_ranks_1d=tstate["rk_np"],
        causal_tail=False,
        layer_residuals=slice_residuals,
        tap_layer_idx=rel_tap,
    )
    if rel_tap is not None and h_tap is not None and on_layer_vis_tap is not None:
        assert vis_tap_layer_idx is not None
        on_layer_vis_tap(
            vis_tap_layer_idx,
            h_tap[0, vis_offset : vis_offset + vis_len, :],
            vis_dirty_cur,
            tot_tiles,
        )

    tstate["x_cur"] = x_out
    if thk_hi == len(thinker_blocks):
        item["thk_state"] = None
        item["h_hdr"] = None
        item["h_vis"] = None


def prepare_turn0_canvas_segments(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    embed_tokens: Embedding,
    sid: int,
    step_id: int,
    st: QwenCanvasSessionState,
    *,
    page_size: int,
    canvas_pos_span: Optional[int] = None,
    extra_undo: Any = None,
    on_header_embedded: Optional[Callable[[np.ndarray, Any], None]] = None,
) -> List[MixedCanvasSegment]:
    """Anchors Turn-0 header + `st.latest_vis` and returns dirty segments for single-pass fusion."""
    vis = st.latest_vis
    expected_orig = st.header_pages * page_size
    needs_restore = vis is not None and (
        not st.header_written
        or st.anchored_vis_frame_gen != vis.frame_gen
        or st.canvas_origin_pos != expected_orig
        or bool(st.history_tainted_vis_keys)
    )
    if not needs_restore or vis is None:
        st.turn_vis_anchored = st.header_written
        st.pending_turn_reanchor = False
        return []

    be = ctx.backend
    ctx.touch_kv(kv_handle)
    kv_arena = ctx.engine.kv_arenas[kv_handle.arena_idx]
    kv_buf = ctx.engine.kv_buffers[kv_handle.arena_idx]
    st.snapshot_canvas(step_id, extra=extra_undo)

    hdr_len = int(vis.header_token_ids.shape[0])
    hdr_pages = hdr_len // page_size
    hdr_keys = header_page_keys(hdr_pages)
    hdr_hashes = compute_header_hashes(vis.header_token_ids, page_size)
    total_vis_tiles = len(vis.vis_keys)

    if st.header_written and st.header_pages > hdr_pages:
        kv_arena.deactivate_tiles(
            sid, [(1 << 62) | p for p in range(hdr_pages, st.header_pages)], step_id
        )
    if st.active_vis_keys:
        new_set = set(vis.vis_keys)
        stale = [k for k in st.active_vis_keys if k not in new_set]
        if stale:
            kv_arena.deactivate_tiles(sid, stale, step_id)
    if st.history_tainted_vis_keys:
        kv_arena.deactivate_tiles(sid, sorted(st.history_tainted_vis_keys), step_id)
        st.history_tainted_vis_keys.clear()

    hdr_plan = kv_arena.upsert_tiles(
        sid, hdr_keys, hdr_hashes, page_size, step_id, 0, 0, False, False
    )
    vis_origin_pos = hdr_len
    vis_plan = kv_arena.upsert_tiles(
        sid,
        list(vis.vis_keys),
        list(vis.grid_hashes),
        page_size,
        step_id,
        vis_origin_pos * SEC_NS,
        int(vis.tile_ttl_ns),
        False,
        False,
    )
    ctx.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
    if vis_plan.reanchored_phys_slots:
        be.set_pool_t_obs_ns(kv_buf, list(vis_plan.reanchored_phys_slots), vis_origin_pos * SEC_NS)

    hdr_dirty = [int(i) for i in hdr_plan.dirty_tile_indices]
    vis_dirty = [int(i) for i in vis_plan.dirty_tile_indices]

    segments: List[MixedCanvasSegment] = []
    if hdr_dirty:
        full_hdr = embed_tokens(be.int32_tensor(vis.header_token_ids.reshape(1, hdr_len)))
        if on_header_embedded is not None:
            on_header_embedded(vis.header_token_ids, full_hdr)
        h_hdr = select_dirty_tile_blocks(be, full_hdr, hdr_dirty, hdr_pages, page_size)
        hdr_pos = np.concatenate(
            [
                np.arange(p_i * page_size, (p_i + 1) * page_size, dtype=np.int32)
                for p_i in hdr_dirty
            ],
            axis=0,
        )
        segments.append(
            MixedCanvasSegment(
                x=h_hdr,
                write_slots=np.asarray(hdr_plan.write_phys_slots, dtype=np.int32),
                t_obs_ns=hdr_pos.astype(np.int64) * SEC_NS,
                spatial_coords=np.zeros((int(hdr_pos.shape[0]), 2), dtype=np.int32),
                causal_ranks=(hdr_pos - hdr_len).astype(np.int32),
            )
        )

    st.header_written = True
    st.header_pages = hdr_pages
    st.canvas_grid_hw = (vis.llm_grid_h, vis.llm_grid_w)
    st.active_vis_keys = list(vis.vis_keys)
    st.canvas_origin_pos = vis_origin_pos
    st.anchored_vis_frame_gen = vis.frame_gen
    st.turn_vis_anchored = True
    st.pending_turn_reanchor = False
    span = max(vis.llm_grid_h, vis.llm_grid_w) if canvas_pos_span is None else int(canvas_pos_span)
    st.pos_cursor = vis_origin_pos + span
    st.pos_by_step[step_id] = st.pos_cursor

    if vis_dirty:
        h_vis_sel = select_dirty_tile_blocks(be, vis.h_vis, vis_dirty, total_vis_tiles, page_size)
        ds_sel = (
            [
                select_dirty_tile_blocks(be, d_full, vis_dirty, total_vis_tiles, page_size)
                for d_full in vis.deepstack
            ]
            if vis.deepstack
            else []
        )
        all_rel = vis.all_llm_rel_coords
        d_rel = all_rel[vis_dirty].reshape(-1, 2).astype(np.int32)
        n_vis = int(d_rel.shape[0])
        r_zero = d_rel[:, 0] - int(all_rel[..., 0].min())
        c_zero = d_rel[:, 1] - int(all_rel[..., 1].min())
        segments.append(
            MixedCanvasSegment(
                x=h_vis_sel,
                write_slots=np.asarray(vis_plan.write_phys_slots, dtype=np.int32),
                t_obs_ns=np.full((n_vis,), vis_origin_pos * SEC_NS, dtype=np.int64),
                spatial_coords=d_rel,
                causal_ranks=(1 + r_zero * vis.llm_grid_w + c_zero).astype(np.int32),
                deepstack=ds_sel,
                vis_dirty=vis_dirty,
                total_vis_tiles=total_vis_tiles,
            )
        )
    return segments


def prepare_frontier_canvas_segment(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    sid: int,
    step_id: int,
    st: QwenCanvasSessionState,
    *,
    page_size: int,
    canvas_pos_span: Optional[int] = None,
    extra_undo: Any = None,
    on_grid_changed: Optional[Callable[[], None]] = None,
) -> Optional[MixedCanvasSegment]:
    """Re-anchors `st.latest_vis` at the causal frontier in O(1) and returns any dirty tile segment."""
    vis = st.latest_vis
    if vis is None:
        return None
    be = ctx.backend
    ctx.touch_kv(kv_handle)
    kv_arena = ctx.engine.kv_arenas[kv_handle.arena_idx]
    kv_buf = ctx.engine.kv_buffers[kv_handle.arena_idx]
    st.snapshot_canvas(step_id, extra=extra_undo)

    new_grid_hw = (vis.llm_grid_h, vis.llm_grid_w)
    grid_changed = st.canvas_grid_hw != (0, 0) and st.canvas_grid_hw != new_grid_hw
    if grid_changed:
        if on_grid_changed is not None:
            on_grid_changed()
        if st.active_vis_keys:
            new_set = set(vis.vis_keys)
            stale = [k for k in st.active_vis_keys if k not in new_set]
            if stale:
                kv_arena.deactivate_tiles(sid, stale, step_id)

    vis_origin_pos = st.pos_cursor
    total_vis_tiles = len(vis.vis_keys)
    vis_plan = kv_arena.upsert_tiles(
        sid,
        list(vis.vis_keys),
        list(vis.grid_hashes),
        page_size,
        step_id,
        vis_origin_pos * SEC_NS,
        int(vis.tile_ttl_ns),
        False,
        True,
    )
    ctx.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
    if vis_plan.pad_phys_slots:
        be.set_pool_t_obs_ns(kv_buf, list(vis_plan.pad_phys_slots), EMPTY_KV_TOBS_NS)
    if vis_plan.reanchored_phys_slots:
        be.set_pool_t_obs_ns(kv_buf, list(vis_plan.reanchored_phys_slots), vis_origin_pos * SEC_NS)

    vis_dirty = [int(i) for i in vis_plan.dirty_tile_indices]
    if st.has_causal_tokens and vis_dirty:
        st.history_tainted_vis_keys.update(vis.vis_keys[i] for i in vis_dirty)

    st.canvas_grid_hw = new_grid_hw
    st.active_vis_keys = list(vis.vis_keys)
    st.canvas_origin_pos = vis_origin_pos
    st.anchored_vis_frame_gen = vis.frame_gen
    st.turn_vis_anchored = True
    st.pending_turn_reanchor = False
    span = max(vis.llm_grid_h, vis.llm_grid_w) if canvas_pos_span is None else int(canvas_pos_span)
    st.pos_cursor = vis_origin_pos + span
    st.pos_by_step[step_id] = st.pos_cursor

    if not vis_dirty:
        return None

    h_vis_sel = select_dirty_tile_blocks(be, vis.h_vis, vis_dirty, total_vis_tiles, page_size)
    ds_sel = (
        [
            select_dirty_tile_blocks(be, d_full, vis_dirty, total_vis_tiles, page_size)
            for d_full in vis.deepstack
        ]
        if vis.deepstack
        else []
    )
    all_rel = vis.all_llm_rel_coords
    d_rel = all_rel[vis_dirty].reshape(-1, 2).astype(np.int32)
    n_vis = int(d_rel.shape[0])
    r_zero = d_rel[:, 0] - int(all_rel[..., 0].min())
    c_zero = d_rel[:, 1] - int(all_rel[..., 1].min())
    return MixedCanvasSegment(
        x=h_vis_sel,
        write_slots=np.asarray(vis_plan.write_phys_slots, dtype=np.int32),
        t_obs_ns=np.full((n_vis,), vis_origin_pos * SEC_NS, dtype=np.int64),
        spatial_coords=d_rel,
        causal_ranks=(1 + r_zero * vis.llm_grid_w + c_zero).astype(np.int32),
        deepstack=ds_sel,
        vis_dirty=vis_dirty,
        total_vis_tiles=total_vis_tiles,
    )


def plan_vision_slice_canvas(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    sid: int,
    step_id: int,
    st: QwenCanvasSessionState,
    payload: VisionFramePacket,
    pkt: Any,
    *,
    page_size: int,
    canvas_pos_span: Optional[int] = None,
    extra_undo: Any = None,
) -> Optional[Dict[str, Any]]:
    """Plans Turn-0 hot canvas upsert or deferred background ViT update for one incoming video frame."""
    be = ctx.backend
    kv_arena = ctx.engine.kv_arenas[kv_handle.arena_idx]
    kv_buf = ctx.engine.kv_buffers[kv_handle.arena_idx]

    hdr_len = int(payload.header_token_ids.shape[0])
    assert hdr_len > 0 and (hdr_len % page_size) == 0
    hdr_pages = hdr_len // page_size
    new_vis_keys = [int(k) for k in pkt.tile_keys]
    total_vis_tiles = int(payload.patches_dev.shape[0])
    new_grid_hw = (int(payload.llm_grid_h), int(payload.llm_grid_w))
    grid_hashes = compute_grid_vis_hashes(pkt.content_hashes, new_grid_hw[0], new_grid_hw[1])
    prev_grid = (
        (st.latest_vis.llm_grid_h, st.latest_vis.llm_grid_w)
        if st.latest_vis is not None
        else st.canvas_grid_hw
    )
    grid_changed = prev_grid != (0, 0) and prev_grid != new_grid_hw
    if grid_changed or len(st.last_grid_hashes) != len(grid_hashes):
        pixel_dirty = list(range(total_vis_tiles))
    else:
        pixel_dirty = [
            i for i, (oh, nh) in enumerate(zip(st.last_grid_hashes, grid_hashes)) if oh != nh
        ]

    defer_reanchor = st.has_causal_tokens or (
        st.header_written and st.anchored_vis_frame_gen < 0
    )
    if defer_reanchor:
        st.snapshot_canvas(step_id, extra=extra_undo)
        st.pending_turn_reanchor = True
        if st.latest_vis is not None and not grid_changed and not pixel_dirty:
            return None
        return {
            "defer_reanchor": True,
            "session_id": sid,
            "step_id": step_id,
            "grid_changed": grid_changed,
            "pixel_dirty": pixel_dirty,
            "vis_dirty": list(range(total_vis_tiles))
            if (st.latest_vis is None or grid_changed)
            else list(pixel_dirty),
            "new_vis_keys": new_vis_keys,
            "grid_hashes": grid_hashes,
            "all_llm_rel_coords": payload.llm_rel_coords,
            "llm_grid_h": new_grid_hw[0],
            "llm_grid_w": new_grid_hw[1],
            "header_token_ids": payload.header_token_ids,
            "total_vis_tiles": total_vis_tiles,
            "t_obs_ns": int(pkt.lineage.t_obs_ns),
            "tile_ttl_ns": int(pkt.tile_ttl_ns),
        }

    ctx.touch_kv(kv_handle)
    st.snapshot_canvas(step_id, extra=extra_undo)
    st.pending_turn_reanchor = False
    if st.header_written and st.header_pages > hdr_pages:
        kv_arena.deactivate_tiles(
            sid, [(1 << 62) | p for p in range(hdr_pages, st.header_pages)], step_id
        )
    if grid_changed and st.active_vis_keys:
        new_set = set(new_vis_keys)
        stale = [k for k in st.active_vis_keys if k not in new_set]
        if stale:
            kv_arena.deactivate_tiles(sid, stale, step_id)

    defer_pub = bool(int(ctx.task.num_slices) > 1 and not ctx.coalesced)
    hdr_plan = kv_arena.upsert_tiles(
        sid,
        header_page_keys(hdr_pages),
        compute_header_hashes(payload.header_token_ids, page_size),
        page_size,
        step_id,
        0,
        0,
        defer_pub,
        False,
    )
    vis_origin_pos = hdr_len
    vis_plan = kv_arena.upsert_tiles(
        sid,
        new_vis_keys,
        grid_hashes,
        page_size,
        step_id,
        vis_origin_pos * SEC_NS,
        int(pkt.tile_ttl_ns),
        defer_pub,
        False,
    )
    ctx.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
    if vis_plan.reanchored_phys_slots:
        be.set_pool_t_obs_ns(kv_buf, list(vis_plan.reanchored_phys_slots), vis_origin_pos * SEC_NS)

    hdr_dirty = [int(i) for i in hdr_plan.dirty_tile_indices]
    vis_dirty = [int(i) for i in vis_plan.dirty_tile_indices]
    if pixel_dirty or grid_changed or st.latest_vis is None:
        st.vis_frame_gen += 1
    st.last_grid_hashes = list(grid_hashes)
    st.header_written = True
    st.header_pages = hdr_pages
    st.canvas_grid_hw = new_grid_hw
    st.active_vis_keys = list(new_vis_keys)
    st.canvas_origin_pos = vis_origin_pos
    st.anchored_vis_frame_gen = st.vis_frame_gen
    p_span = max(new_grid_hw[0], new_grid_hw[1]) if canvas_pos_span is None else int(canvas_pos_span)
    new_end = vis_origin_pos + p_span
    if st.pos_cursor < new_end:
        st.pos_cursor = new_end
    st.pos_by_step[step_id] = st.pos_cursor

    if not hdr_dirty and not vis_dirty:
        return None

    return {
        "defer_reanchor": False,
        "session_id": sid,
        "step_id": step_id,
        "grid_changed": grid_changed,
        "pixel_dirty": pixel_dirty,
        "vis_dirty": vis_dirty,
        "vis_write_slots": [int(s) for s in vis_plan.write_phys_slots],
        "hdr_dirty": hdr_dirty,
        "hdr_write_slots": [int(s) for s in hdr_plan.write_phys_slots],
        "hdr_len": hdr_len,
        "hdr_pages": hdr_pages,
        "vis_origin_pos": vis_origin_pos,
        "new_vis_keys": new_vis_keys,
        "grid_hashes": grid_hashes,
        "all_llm_rel_coords": payload.llm_rel_coords,
        "llm_grid_h": new_grid_hw[0],
        "llm_grid_w": new_grid_hw[1],
        "header_token_ids": payload.header_token_ids,
        "total_vis_tiles": total_vis_tiles,
        "t_obs_ns": int(pkt.lineage.t_obs_ns),
        "tile_ttl_ns": int(pkt.tile_ttl_ns),
    }


def finish_vision_slice_item(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    thinker_blocks: Sequence[TemporalAttentionBlock],
    st: QwenCanvasSessionState,
    item: Dict[str, Any],
    thk_lo: int,
    thk_hi: int,
    *,
    page_size: int,
    on_layer_vis_tap: Optional[Callable[[int, Any, List[int], int], None]] = None,
    vis_tap_layer_idx: Optional[int] = None,
) -> None:
    """Commits `CachedVisualFrame` on final Thinker slice and advances sliced Thinker canvas layers."""
    num_layers = len(thinker_blocks)
    if item.get("defer_reanchor", False):
        if thk_hi == num_layers and item.get("full_h_vis") is not None:
            st.vis_frame_gen += 1
            st.last_grid_hashes = list(item["grid_hashes"])
            st.latest_vis = CachedVisualFrame(
                step_id=int(item["step_id"]),
                h_vis=item["full_h_vis"],
                deepstack=list(item.get("full_deepstack") or ()),
                vis_keys=list(item["new_vis_keys"]),
                grid_hashes=list(item["grid_hashes"]),
                frame_gen=st.vis_frame_gen,
                all_llm_rel_coords=item["all_llm_rel_coords"],
                llm_grid_h=int(item["llm_grid_h"]),
                llm_grid_w=int(item["llm_grid_w"]),
                header_token_ids=item["header_token_ids"],
                t_obs_ns=int(item["t_obs_ns"]),
                tile_ttl_ns=int(item["tile_ttl_ns"]),
            )
            item["h_vis"] = None
            item["full_h_vis"] = None
    elif thk_hi > thk_lo:
        ctx.touch_kv(kv_handle)
        if thk_hi == num_layers and item.get("full_h_vis") is not None:
            st.latest_vis = CachedVisualFrame(
                step_id=int(item["step_id"]),
                h_vis=item["full_h_vis"],
                deepstack=list(item.get("full_deepstack") or ()),
                vis_keys=list(item["new_vis_keys"]),
                grid_hashes=list(item["grid_hashes"]),
                frame_gen=st.vis_frame_gen,
                all_llm_rel_coords=item["all_llm_rel_coords"],
                llm_grid_h=int(item["llm_grid_h"]),
                llm_grid_w=int(item["llm_grid_w"]),
                header_token_ids=item["header_token_ids"],
                t_obs_ns=int(item["t_obs_ns"]),
                tile_ttl_ns=int(item["tile_ttl_ns"]),
            )
            item["full_h_vis"] = None
        run_canvas_thinker_layers(
            ctx,
            kv_handle,
            thinker_blocks,
            item,
            thk_lo,
            thk_hi,
            page_size=page_size,
            on_layer_vis_tap=on_layer_vis_tap,
            vis_tap_layer_idx=vis_tap_layer_idx,
        )


def prefill_audio_turn_with_canvas(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    embed_tokens: Embedding,
    audio_tower: Any,
    b_idx: int,
    payload: AudioChunkPacket,
    st: QwenCanvasSessionState,
    cfg: Any,
    *,
    run_segments_fn: Callable[[int, Sequence[MixedCanvasSegment], bool], Optional[Any]],
    canvas_pos_span: Optional[int] = None,
    extra_undo_fn: Optional[Callable[[], Any]] = None,
    on_header_embedded: Optional[Callable[[np.ndarray, Any], None]] = None,
    on_pre_vis_embed: Optional[Callable[[Any], None]] = None,
    on_grid_changed: Optional[Callable[[], None]] = None,
) -> None:
    """Shared Qwen multimodal audio prefill + single-pass Turn-0/Turn-t canvas fusion."""
    payload.consumed = True
    be = ctx.backend
    sid = int(ctx.session_ids[b_idx])
    step_id = int(ctx.step_ids[b_idx])
    p_ids, s_ids = payload.prefix_token_ids, payload.suffix_token_ids
    leading_segs: List[MixedCanvasSegment] = []

    if p_ids.size > 0 and int(p_ids[0]) == cfg.vision_eos_token_id:
        leading_segs.extend(
            prepare_turn0_canvas_segments(
                ctx,
                kv_handle,
                embed_tokens,
                sid,
                step_id,
                st,
                page_size=cfg.page_size,
                canvas_pos_span=canvas_pos_span,
                extra_undo=extra_undo_fn() if extra_undo_fn else None,
                on_header_embedded=on_header_embedded,
            )
        )
    elif (
        st.latest_vis is not None
        and p_ids.size > 0
        and (st.pending_turn_reanchor or st.anchored_vis_frame_gen != st.latest_vis.frame_gen)
    ):
        u_offs = find_user_turn_offsets(
            p_ids,
            cfg.im_start_token_id,
            cfg.user_token_id,
            turn_open_prefixes=getattr(cfg, "turn_open_prefixes", None),
            consume_newline=bool(getattr(cfg, "turn_open_consume_newline", True)),
            newline_token_id=int(getattr(cfg, "newline_token_id", 198)),
        )
        if u_offs is not None:
            u_start, u_body = u_offs
            if u_start > 0:
                close_seg = allocate_causal_segment(
                    ctx,
                    kv_handle,
                    sid,
                    step_id,
                    st,
                    embed_tokens(be.int32_tensor(p_ids[:u_start].reshape(1, u_start))),
                )
                run_segments_fn(b_idx, [close_seg], False)
            st.snapshot_canvas(step_id, extra=extra_undo_fn() if extra_undo_fn else None)
            pre_vis_np = np.append(p_ids[u_start:u_body], np.int32(cfg.vision_bos_token_id)).astype(np.int32)
            pre_vis_emb = embed_tokens(be.int32_tensor(pre_vis_np.reshape(1, int(pre_vis_np.size))))
            if on_pre_vis_embed is not None:
                on_pre_vis_embed(pre_vis_emb)
            pre_seg = allocate_causal_segment(
                ctx, kv_handle, sid, step_id, st, pre_vis_emb, marks_vis_anchor=True
            )
            vis_seg = prepare_frontier_canvas_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                page_size=cfg.page_size,
                canvas_pos_span=canvas_pos_span,
                extra_undo=extra_undo_fn() if extra_undo_fn else None,
                on_grid_changed=on_grid_changed,
            )
            leading_segs.append(pre_seg)
            if vis_seg is not None:
                leading_segs.append(vis_seg)
            p_ids = np.insert(p_ids[u_body:], 0, cfg.vision_eos_token_id).astype(np.int32)

    parts: List[Any] = []
    mm_flags: List[bool] = []
    tok_parts_for_cls: List[np.ndarray] = []
    if p_ids.size > 0:
        parts.append(embed_tokens(be.int32_tensor(p_ids.reshape(1, int(p_ids.size)))))
        mm_flags.extend([False] * int(p_ids.size))
        tok_parts_for_cls.append(p_ids)
    if payload.mel_frames.shape[1] > 0:
        aud_emb = audio_tower.encode_mel(payload.mel_frames)
        n_aud = int(aud_emb.shape[1])
        parts.append(aud_emb)
        mm_flags.extend([True] * n_aud)
        tok_parts_for_cls.append(np.zeros((n_aud,), dtype=np.int32))

    if (
        st.latest_vis is not None
        and not st.turn_vis_anchored
        and (st.pending_turn_reanchor or st.anchored_vis_frame_gen != st.latest_vis.frame_gen)
        and payload.trigger_decode
        and s_ids.size > 0
    ):
        aeos_split = 1 if int(s_ids[0]) == cfg.audio_eos_token_id else 0
        if aeos_split > 0:
            ae_np = s_ids[:aeos_split]
            parts.append(embed_tokens(be.int32_tensor(ae_np.reshape(1, aeos_split))))
            mm_flags.extend([False] * aeos_split)
            tok_parts_for_cls.append(ae_np)
        if parts:
            x_pre_a = be.concat(parts, axis=1) if len(parts) > 1 else parts[0]
            cat_toks = np.concatenate(tok_parts_for_cls)
            pre_a_seg = allocate_causal_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                x_pre_a,
                mm_mask_np=np.asarray(mm_flags, dtype=bool),
                tok_ids=cat_toks,
                default_in_user=True,
            )
            run_segments_fn(b_idx, [*leading_segs, pre_a_seg], False)
            leading_segs = []
        st.snapshot_canvas(step_id, extra=extra_undo_fn() if extra_undo_fn else None)
        vb_np = np.asarray([cfg.vision_bos_token_id], dtype=np.int32)
        vb_seg = allocate_causal_segment(
            ctx,
            kv_handle,
            sid,
            step_id,
            st,
            embed_tokens(be.int32_tensor(vb_np.reshape(1, 1))),
            tok_ids=vb_np,
            default_in_user=True,
            marks_vis_anchor=True,
        )
        vis_seg = prepare_frontier_canvas_segment(
            ctx,
            kv_handle,
            sid,
            step_id,
            st,
            page_size=cfg.page_size,
            canvas_pos_span=canvas_pos_span,
            extra_undo=extra_undo_fn() if extra_undo_fn else None,
            on_grid_changed=on_grid_changed,
        )
        post_s = np.insert(s_ids[aeos_split:], 0, cfg.vision_eos_token_id).astype(np.int32)
        post_s_seg = allocate_causal_segment(
            ctx,
            kv_handle,
            sid,
            step_id,
            st,
            embed_tokens(be.int32_tensor(post_s.reshape(1, int(post_s.size)))),
            tok_ids=post_s,
            default_in_user=True,
        )
        tail_segs = [*leading_segs, vb_seg]
        if vis_seg is not None:
            tail_segs.append(vis_seg)
        tail_segs.append(post_s_seg)
        run_segments_fn(b_idx, tail_segs, True)
        return

    if s_ids.size > 0:
        parts.append(embed_tokens(be.int32_tensor(s_ids.reshape(1, int(s_ids.size)))))
        mm_flags.extend([False] * int(s_ids.size))
        tok_parts_for_cls.append(s_ids)
    if parts:
        x_emb = be.concat(parts, axis=1) if len(parts) > 1 else parts[0]
        cat_toks = np.concatenate(tok_parts_for_cls)
        aud_seg = allocate_causal_segment(
            ctx,
            kv_handle,
            sid,
            step_id,
            st,
            x_emb,
            mm_mask_np=np.asarray(mm_flags, dtype=bool),
            tok_ids=cat_toks,
            default_in_user=bool(p_ids.size == 0 or int(p_ids[0]) == cfg.vision_eos_token_id),
        )
        run_segments_fn(b_idx, [*leading_segs, aud_seg], bool(payload.trigger_decode))
    elif leading_segs:
        run_segments_fn(b_idx, leading_segs, bool(payload.trigger_decode))


def prefill_text_turn_with_canvas(
    ctx: StageExecutionContext,
    kv_handle: PagedKVHandle,
    embed_tokens: Embedding,
    b_idx: int,
    tok_t: Any,
    tok_np: np.ndarray,
    st: QwenCanvasSessionState,
    cfg: Any,
    *,
    run_segments_fn: Callable[[int, Sequence[MixedCanvasSegment], bool], Optional[Any]],
    canvas_pos_span: Optional[int] = None,
    extra_undo_fn: Optional[Callable[[], Any]] = None,
    on_header_embedded: Optional[Callable[[np.ndarray, Any], None]] = None,
    on_pre_vis_embed: Optional[Callable[[Any], None]] = None,
    on_grid_changed: Optional[Callable[[], None]] = None,
) -> Optional[Any]:
    """Shared Qwen multimodal text/tool-response prefill + single-pass Turn-0/Turn-t canvas fusion."""
    be = ctx.backend
    sid = int(ctx.session_ids[b_idx])
    step_id = int(ctx.step_ids[b_idx])
    L_i = int(tok_np.size)

    if L_i > 1 and int(tok_np[0]) == cfg.vision_eos_token_id:
        prefix_segs = prepare_turn0_canvas_segments(
            ctx,
            kv_handle,
            embed_tokens,
            sid,
            step_id,
            st,
            page_size=cfg.page_size,
            canvas_pos_span=canvas_pos_span,
            extra_undo=extra_undo_fn() if extra_undo_fn else None,
            on_header_embedded=on_header_embedded,
        )
        prompt_seg = allocate_causal_segment(
            ctx,
            kv_handle,
            sid,
            step_id,
            st,
            embed_tokens(be.reshape(tok_t, (1, L_i))),
            tok_ids=tok_np,
            default_in_user=bool(st.header_written),
        )
        return run_segments_fn(b_idx, [*prefix_segs, prompt_seg], True)

    if (
        st.latest_vis is not None
        and L_i > 1
        and (st.pending_turn_reanchor or st.anchored_vis_frame_gen != st.latest_vis.frame_gen)
    ):
        u_offs = find_user_turn_offsets(
            tok_np,
            getattr(cfg, "im_start_token_id", -1),
            getattr(cfg, "user_token_id", -1),
            turn_open_prefixes=getattr(cfg, "turn_open_prefixes", None),
            consume_newline=bool(getattr(cfg, "turn_open_consume_newline", True)),
            newline_token_id=int(getattr(cfg, "newline_token_id", 198)),
        )
        if u_offs is not None:
            u_start, u_body = u_offs
            if u_start > 0:
                close_seg = allocate_causal_segment(
                    ctx,
                    kv_handle,
                    sid,
                    step_id,
                    st,
                    embed_tokens(be.int32_tensor(tok_np[:u_start].reshape(1, u_start))),
                )
                run_segments_fn(b_idx, [close_seg], False)
            st.snapshot_canvas(step_id, extra=extra_undo_fn() if extra_undo_fn else None)
            body_rest = tok_np[u_body:]
            if (
                body_rest.size >= 2
                and int(body_rest[0]) == cfg.vision_bos_token_id
                and int(body_rest[1]) == cfg.vision_eos_token_id
            ):
                body_rest = body_rest[2:]
            tok_pre = np.append(tok_np[u_start:u_body], np.int32(cfg.vision_bos_token_id)).astype(np.int32)
            nl_after_veos = getattr(cfg, "vision_eos_append_newline_id", None)
            if (
                nl_after_veos is not None
                and (body_rest.size == 0 or int(body_rest[0]) != int(nl_after_veos))
            ):
                tok_post = np.concatenate(
                    [
                        np.asarray([cfg.vision_eos_token_id, int(nl_after_veos)], dtype=np.int32),
                        body_rest.astype(np.int32),
                    ]
                )
            else:
                tok_post = np.insert(body_rest, 0, cfg.vision_eos_token_id).astype(np.int32)
            x_pre = embed_tokens(be.int32_tensor(tok_pre.reshape(1, int(tok_pre.size))))
            if on_pre_vis_embed is not None:
                on_pre_vis_embed(x_pre)
            pre_seg = allocate_causal_segment(
                ctx, kv_handle, sid, step_id, st, x_pre, marks_vis_anchor=True
            )
            vis_seg = prepare_frontier_canvas_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                page_size=cfg.page_size,
                canvas_pos_span=canvas_pos_span,
                extra_undo=extra_undo_fn() if extra_undo_fn else None,
                on_grid_changed=on_grid_changed,
            )
            post_seg = allocate_causal_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                embed_tokens(be.int32_tensor(tok_post.reshape(1, int(tok_post.size)))),
                tok_ids=tok_post,
                default_in_user=True,
            )
            segs = [pre_seg, vis_seg, post_seg] if vis_seg is not None else [pre_seg, post_seg]
            return run_segments_fn(b_idx, segs, True)

        if not st.turn_vis_anchored and int(tok_np[0]) == cfg.audio_eos_token_id:
            ae_seg = allocate_causal_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                embed_tokens(be.int32_tensor(tok_np[:1].reshape(1, 1))),
                tok_ids=tok_np[:1],
                default_in_user=True,
            )
            run_segments_fn(b_idx, [ae_seg], False)
            st.snapshot_canvas(step_id, extra=extra_undo_fn() if extra_undo_fn else None)
            vb_np = np.asarray([cfg.vision_bos_token_id], dtype=np.int32)
            vb_seg = allocate_causal_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                embed_tokens(be.int32_tensor(vb_np.reshape(1, 1))),
                tok_ids=vb_np,
                default_in_user=True,
                marks_vis_anchor=True,
            )
            vis_seg = prepare_frontier_canvas_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                page_size=cfg.page_size,
                canvas_pos_span=canvas_pos_span,
                extra_undo=extra_undo_fn() if extra_undo_fn else None,
                on_grid_changed=on_grid_changed,
            )
            post_t = np.insert(tok_np[1:], 0, cfg.vision_eos_token_id).astype(np.int32)
            post_seg = allocate_causal_segment(
                ctx,
                kv_handle,
                sid,
                step_id,
                st,
                embed_tokens(be.int32_tensor(post_t.reshape(1, int(post_t.size)))),
                tok_ids=post_t,
                default_in_user=True,
            )
            segs = [vb_seg, vis_seg, post_seg] if vis_seg is not None else [vb_seg, post_seg]
            return run_segments_fn(b_idx, segs, True)

    txt_seg = allocate_causal_segment(
        ctx,
        kv_handle,
        sid,
        step_id,
        st,
        embed_tokens(be.reshape(tok_t, (1, L_i))),
        tok_ids=tok_np,
        default_in_user=bool(L_i > 1 and int(tok_np[0]) == cfg.audio_eos_token_id),
    )
    return run_segments_fn(b_idx, [txt_seg], True)


