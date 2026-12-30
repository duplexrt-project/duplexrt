"""DuplexRT runtime engine binding declarative OmniModel stages to C++20 scheduling and GPU backends."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass
import importlib.util
from pathlib import Path
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Set, Tuple, Union
import numpy as np

if sys.platform != "darwin" and importlib.util.find_spec("torch") is not None:
    import torch as _torch_preload  # Loads libc10.so / libtorch_cuda.so before _C dlopen on Linux

    del _torch_preload

import duplexrt._C as _C
from .api import (
    DeclaredStage,
    OmniModel,
    PagedKVHandle,
    RecurrentStateHandle,
    SessionSpec,
    StreamHandle,
)
from .backends import BackendDevice, CausalMetadataSlot, KVPoolBuffers, create_backend
from .backends.base import EMPTY_KV_TOBS_NS
from .checkpoints import (
    SafetensorsArchive,
    ensure_checkpoint_ready,
    open_weights_archive,
    resolve_model_artifacts,
)
from .sampling import (
    GenerationOutput,
    SamplingParams,
    coalesce_audio_inputs,
    decode_audio_input,
    decode_image_input,
    parse_openai_messages,
    resolve_stateful_message_slice,
)

_DEFAULT_TOKEN_BUCKETS: Tuple[int, ...] = (
    1,
    16,
    32,
    48,
    64,
    96,
    128,
    192,
    256,
    384,
    512,
    640,
    768,
    1024,
    1280,
    1536,
    2048,
    3072,
    4096,
)

_PAGE_TABLE_BUCKETS: Tuple[int, ...] = (
    8,
    16,
    32,
    64,
    80,
    128,
    192,
    256,
    384,
    512,
    768,
    1024,
    1536,
    2048,
    4096,
)


def select_token_bucket(seq_len: int) -> int:
    """Selects the smallest static compilation token bucket >= seq_len."""
    n = max(1, int(seq_len))
    for b in _DEFAULT_TOKEN_BUCKETS:
        if b >= n:
            return b
    b_pow = 8192
    while b_pow < n:
        b_pow <<= 1
    return b_pow


def _select_page_table_bucket(needed: int, max_pages: int) -> int:
    n = max(1, int(needed))
    for b in _PAGE_TABLE_BUCKETS:
        if b >= n:
            return min(max_pages, b)
    b_pow = 8192
    while b_pow < n and b_pow < max_pages:
        b_pow <<= 1
    return max(n, min(max_pages, b_pow))


@dataclass
class EmittedChunk:
    stream: StreamHandle
    session_id: int
    tensor: Any
    num_tokens: int = 1
    duration_ms: float = 0.0
    min_causal_step: Optional[int] = None
    max_causal_step: Optional[int] = None


@dataclass
class DeliveredOutput:
    session_id: int
    stream_name: str
    tensor: Any
    num_tokens: int
    target_playout_ns: int
    duration_ns: int
    min_causal_step: int
    max_causal_step: int

    @property
    def stream(self) -> str:
        return self.stream_name

    @property
    def playout_end_ns(self) -> int:
        return self.target_playout_ns + self.duration_ns


class StageExecutionContext:
    """Provides stateless stage slices indirect, ragged-batched access to the Temporal State Pool."""

    def __init__(
        self,
        engine: "Engine",
        task: _C.ScheduledTask,
        now_ns: int,
    ) -> None:
        self.engine = engine
        self.backend = engine.backend
        self.task = task
        self.now_ns = now_ns
        self.real_batch_size = len(task.items)
        self.batch_bucket = int(task.batch_bucket)
        self.token_bucket = int(task.token_bucket)
        self.session_ids = [int(it.session_id) for it in task.items]
        self.step_ids = [int(it.lineage.max_step) for it in task.items]
        self.obs_timestamps = [int(it.lineage.t_obs_ns) for it in task.items]
        self._emitted: List[EmittedChunk] = []
        self._touched_kv_arenas: Set[int] = set()
        self._touched_recurrent_arenas: Set[int] = set()
        self._inflight_stream_gens: List[Tuple[int, str, int, int]] = []
        self.coalesced: bool = False

    def touch_kv(self, kv_handle: PagedKVHandle) -> None:
        self._touched_kv_arenas.add(kv_handle.arena_idx)

    def stream_inputs(
        self, stream: StreamHandle
    ) -> List[Tuple[int, Any, _C.StreamPacket]]:
        """Returns [(batch_idx, device_tensor, packet), ...] for sessions with data on `stream`."""
        found: List[Tuple[int, Any, _C.StreamPacket]] = []
        for b_idx, item in enumerate(self.task.items):
            for pkt in item.packets:
                if int(pkt.stream_id) == stream.stream_id:
                    tensor = self.engine.fetch_payload(int(pkt.payload_id))
                    found.append((b_idx, tensor, pkt))
        return found

    def pack_batch_tensors(
        self, batch_map: Dict[int, Any], feat_dim: int
    ) -> Tuple[Any, List[int], int]:
        """Packs per-batch [L_i, D] tensors into [B_bkt, L_bkt, D] using the scheduled token bucket."""
        be = self.backend
        B_bkt = self.batch_bucket
        max_L = max((int(t.shape[0]) for t in batch_map.values()), default=1)
        L_bkt = max(int(self.token_bucket), max_L, 1)

        if B_bkt == 1 and 0 in batch_map:
            t0 = batch_map[0]
            cur_L = int(t0.shape[0])
            if cur_L == L_bkt:
                return be.reshape(t0, (1, L_bkt, feat_dim)), [cur_L], L_bkt

        valid_lens = [0] * self.real_batch_size
        rows: List[Any] = [be.zeros((L_bkt, feat_dim), "bf16") for _ in range(B_bkt)]
        for b_idx, t in batch_map.items():
            cur_L = int(t.shape[0])
            valid_lens[b_idx] = cur_L
            rows[b_idx] = be.pad_first_dim(t, L_bkt)
        return be.reshape(be.concat(rows, axis=0), (B_bkt, L_bkt, feat_dim)), valid_lens, L_bkt

    def acquire_causal_metadata_slot(
        self,
        kv_handle: PagedKVHandle,
        seq_len: int,
        valid_lens: Sequence[int],
        *,
        session_ids: Optional[Sequence[int]] = None,
        step_ids: Optional[Sequence[int]] = None,
        obs_timestamps: Optional[Sequence[int]] = None,
        now_ns: Optional[int] = None,
        batch_bucket: Optional[int] = None,
        dynamic_shape: bool = False,
    ) -> CausalMetadataSlot:
        self._touched_kv_arenas.add(kv_handle.arena_idx)
        sids = self.session_ids if session_ids is None else [int(s) for s in session_ids]
        stids = self.step_ids if step_ids is None else [int(s) for s in step_ids]
        tobs = (
            self.obs_timestamps
            if obs_timestamps is None
            else [int(t) for t in obs_timestamps]
        )
        b_bkt = self.batch_bucket if batch_bucket is None else int(batch_bucket)
        cur_ns = self.now_ns if now_ns is None else int(now_ns)
        return self.engine.acquire_causal_metadata_slot(
            kv_handle.arena_idx,
            sids,
            stids,
            tobs,
            [int(v) for v in valid_lens],
            cur_ns,
            b_bkt,
            int(seq_len),
            dynamic_shape=dynamic_shape,
        )

    def prepare_causal_kv_metadata(
        self, kv_handle: PagedKVHandle, seq_len: int, valid_lens: Sequence[int]
    ) -> Tuple[Any, Any, Any, Any, Any, Any]:
        """Single C++ call writing into ring-buffered static metadata slots with zero allocations."""
        slot = self.acquire_causal_metadata_slot(kv_handle, seq_len, valid_lens)
        res = self.backend.upload_causal_metadata(slot)
        return (res[0], res[1], res[2], res[3], res[4], res[5])

    def plan_spatial_tiles(
        self,
        kv_handle: PagedKVHandle,
        batch_idx: int,
        pkt: _C.StreamPacket,
        tokens_per_tile: int,
        *,
        anchor_at_causal_end: bool = False,
    ) -> _C.TileUpsertPlan:
        """Queries C++ PagedKVArena so unchanged spatial tiles reuse existing physical pages."""
        self._touched_kv_arenas.add(kv_handle.arena_idx)
        arena = self.engine.kv_arenas[kv_handle.arena_idx]
        plan = arena.upsert_tiles(
            self.session_ids[batch_idx],
            list(pkt.tile_keys),
            list(pkt.content_hashes),
            tokens_per_tile,
            self.step_ids[batch_idx],
            int(pkt.lineage.t_obs_ns),
            int(pkt.tile_ttl_ns),
            bool(int(self.task.num_slices) > 1 and not self.coalesced),
            bool(anchor_at_causal_end),
        )
        self.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
        return plan

    def write_spatial_tile_kv(
        self,
        kv_handle: PagedKVHandle,
        layer_idx: int,
        k_dirty: Any,
        v_dirty: Any,
        write_phys_slots: Sequence[int],
        t_obs_ns: int,
        spatial_coords: Optional[np.ndarray] = None,
        causal_ranks: Optional[np.ndarray] = None,
    ) -> None:
        if not write_phys_slots:
            return
        self._touched_kv_arenas.add(kv_handle.arena_idx)
        self.engine.ensure_kv_arena_capacity(kv_handle.arena_idx)
        be = self.backend
        kv_pool = self.engine.kv_buffers[kv_handle.arena_idx]
        slots_dev = be.int32_tensor(write_phys_slots)
        t_dev = be.int64_tensor([t_obs_ns] * len(write_phys_slots))
        sp_dev = be.int32_tensor(spatial_coords) if spatial_coords is not None else None
        rk_dev = be.int32_tensor(causal_ranks) if causal_ranks is not None else None
        be.write_paged_kv(
            kv_pool,
            layer_idx,
            k_dirty,
            v_dirty,
            slots_dev,
            t_dev,
            spatial_coords=sp_dev,
            causal_ranks=rk_dev,
            rope_sections=kv_handle.rope_sections,
            rope_base=kv_handle.rope_base,
            rope_half_split=kv_handle.rope_half_split,
            rope_interleaved=kv_handle.rope_interleaved,
        )

    def recurrent_slots_and_lens(
        self, rec_handle: RecurrentStateHandle, valid_lens: Sequence[int]
    ) -> Tuple[Any, Any, Any]:
        """Returns (pool_buffer, padded_slot_ids_dev, padded_valid_lens_dev) & binds active host slots."""
        be = self.backend
        self._touched_recurrent_arenas.add(rec_handle.arena_idx)
        arena = self.engine.recurrent_arenas[rec_handle.arena_idx]
        pool = self.engine.recurrent_buffers[rec_handle.arena_idx]
        scratch = self.engine.recurrent_scratch_slots[rec_handle.arena_idx]

        active = [int(s) for s in arena.active_slots_batch(self.session_ids)]
        for pad_i in range(self.batch_bucket - self.real_batch_size):
            active.append(scratch[pad_i])
        if hasattr(pool, "active_host_slots"):
            pool.active_host_slots = active
        lens = [int(v) for v in valid_lens] + [0] * (self.batch_bucket - len(valid_lens))
        return pool, be.int32_tensor(active), be.int32_tensor(lens)

    def run_compiled_stage(
        self,
        cache_key: str,
        build_fn: Callable[[], Tuple[Callable[..., Any], Sequence[Any]]],
        *tensor_args: Any,
    ) -> Any:
        """Executes an entire stage slice (including recurrent scan, KV attn, and heads) as one compiled graph."""
        runner = self.engine.get_compiled_stage_kernel(cache_key, build_fn)
        return runner(*tensor_args)

    def acquire_mixed_metadata_slot(
        self,
        kv_handle: PagedKVHandle,
        *,
        session_id: int,
        step_id: int,
        write_slots_1d: np.ndarray,
        token_t_obs_ns_1d: np.ndarray,
        spatial_coords_2d: Optional[np.ndarray] = None,
        causal_ranks_1d: Optional[np.ndarray] = None,
        seq_bucket: Optional[int] = None,
        dynamic_shape: bool = False,
    ) -> Tuple[CausalMetadataSlot, int]:
        """Populates a metadata slot combining spatial-tile and causal positions."""
        L = int(write_slots_1d.shape[0])
        if seq_bucket is not None:
            seq_bkt = int(seq_bucket)
        elif dynamic_shape and L > 1:
            seq_bkt = max(16, L)
        else:
            seq_bkt = select_token_bucket(L)
        if seq_bkt < L:
            raise ValueError(f"seq_bucket ({seq_bkt}) must be >= active length ({L})")
        slot = self.acquire_causal_metadata_slot(
            kv_handle,
            seq_bkt,
            [0],
            session_ids=[int(session_id)],
            step_ids=[int(step_id)],
            obs_timestamps=[0],
            now_ns=0,
            batch_bucket=1,
            dynamic_shape=dynamic_shape,
        )
        slot.q_valid_lens_np[0] = L
        if L > 0:
            slot.write_slots_np[:L] = write_slots_1d
            slot.token_t_obs_ns_np[:L] = token_t_obs_ns_1d
            slot.t_now_grid_np[0, :L] = token_t_obs_ns_1d
        if L < seq_bkt:
            slot.write_slots_np[L:seq_bkt] = -1
            slot.token_t_obs_ns_np[L:seq_bkt] = EMPTY_KV_TOBS_NS
            slot.t_now_grid_np[0, L:seq_bkt] = 0
        if spatial_coords_2d is not None:
            if L > 0:
                slot.k_spatial_np[:L] = spatial_coords_2d
            if L < seq_bkt:
                slot.k_spatial_np[L:seq_bkt] = 0
            slot.q_spatial_np[0, :seq_bkt] = slot.k_spatial_np[:seq_bkt]
        if causal_ranks_1d is not None:
            if L > 0:
                slot.k_ranks_np[:L] = causal_ranks_1d
            if L < seq_bkt:
                slot.k_ranks_np[L:seq_bkt] = 0
            slot.q_ranks_np[0, :seq_bkt] = slot.k_ranks_np[:seq_bkt]
        return slot, seq_bkt

    def run_compiled_paged_pass(
        self,
        cache_prefix: str,
        kv_handle: PagedKVHandle,
        blocks: Sequence[Any],
        x_1b: Any,
        *,
        session_id: int,
        step_id: int,
        write_slots_1d: np.ndarray,
        token_t_obs_ns_1d: np.ndarray,
        spatial_coords_2d: Optional[np.ndarray] = None,
        causal_ranks_1d: Optional[np.ndarray] = None,
        causal_tail: bool = False,
        layer_residuals: Sequence[Optional[Any]] = (),
        tap_layer_idx: Optional[int] = None,
    ) -> Tuple[Any, Optional[Any]]:
        """Executes a static-bucketed compiled pass across paged blocks with mixed spatial + causal tokens."""
        be = self.backend
        L = int(x_1b.shape[1])
        D = int(x_1b.shape[2])
        has_sp = spatial_coords_2d is not None
        has_rk = causal_ranks_1d is not None
        eager_prefill = be.prefer_eager_paged_prefill and L > 1
        slot, seq_bkt = self.acquire_mixed_metadata_slot(
            kv_handle,
            session_id=session_id,
            step_id=step_id,
            write_slots_1d=write_slots_1d,
            token_t_obs_ns_1d=token_t_obs_ns_1d,
            spatial_coords_2d=spatial_coords_2d,
            causal_ranks_1d=causal_ranks_1d,
            dynamic_shape=eager_prefill,
        )
        meta = be.upload_causal_metadata(
            slot,
            grid_time=True,
            include_spatial=has_sp,
            include_ranks=has_rk,
        )
        ws_dev, tobs_dev, pt_dev, seq_dev, qval_dev, tnow_dev = meta[:6]
        m_cur = 6
        if has_sp:
            k_sp_dev, q_sp_dev = meta[m_cur], meta[m_cur + 1]
            m_cur += 2
        else:
            k_sp_dev, q_sp_dev = None, None
        if has_rk:
            k_rk_dev, q_rk_dev = meta[m_cur], meta[m_cur + 1]
        else:
            k_rk_dev, q_rk_dev = None, None

        x_pad = x_1b if L == seq_bkt else be.pad_axis1(x_1b, 0, seq_bkt - L)
        n_res = len(layer_residuals)
        res_args: List[Any] = []
        if n_res > 0:
            z_res: Optional[Any] = None
            for r_t in layer_residuals:
                if r_t is None:
                    if z_res is None:
                        z_res = be.zeros((1, seq_bkt, D), dtype="bf16")
                    res_args.append(z_res)
                else:
                    r_len = int(r_t.shape[1])
                    res_args.append(
                        r_t if r_len == seq_bkt else be.pad_axis1(r_t, 0, seq_bkt - r_len)
                    )

        kv_pool = self.engine.kv_buffers[kv_handle.arena_idx]
        sp_args: Tuple[Any, ...] = (k_sp_dev, q_sp_dev) if has_sp else ()
        rk_args: Tuple[Any, ...] = (k_rk_dev, q_rk_dev) if has_rk else ()

        def _build_paged_kernel():
            def _kernel(x_in, ws, tobs, pt, seql, qval, tnow, *extra):
                idx = 0
                if has_sp:
                    ksp, qsp = extra[idx], extra[idx + 1]
                    idx += 2
                else:
                    ksp, qsp = None, None
                if has_rk:
                    krk, qrk = extra[idx], extra[idx + 1]
                    idx += 2
                else:
                    krk, qrk = None, None
                res_seq = extra[idx : idx + n_res]
                cur = x_in
                tapped: Optional[Any] = None
                for rel_i, blk in enumerate(blocks):
                    cur = blk.forward_paged(
                        cur,
                        kv_pool,
                        ws,
                        tobs,
                        pt,
                        seql,
                        qval,
                        tnow,
                        k_spatial_coords=ksp,
                        q_spatial_coords=qsp,
                        k_causal_ranks=krk,
                        q_causal_ranks=qrk,
                        causal_tail=causal_tail,
                    )
                    if rel_i < n_res:
                        cur = cur + res_seq[rel_i]
                    if tap_layer_idx is not None and rel_i == tap_layer_idx:
                        tapped = cur
                return (cur, tapped) if tap_layer_idx is not None else cur

            return _kernel, [kv_pool]

        if eager_prefill:
            eager_fn, _ = _build_paged_kernel()
            raw_out = eager_fn(
                x_pad,
                ws_dev,
                tobs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                tnow_dev,
                *sp_args,
                *rk_args,
                *res_args,
            )
        else:
            tap_tag = "none" if tap_layer_idx is None else str(int(tap_layer_idx))
            stage_tag = (
                f"{cache_prefix}_b1_l{seq_bkt}_sp{int(has_sp)}_rk{int(has_rk)}"
                f"_ct{int(causal_tail)}_nr{n_res}_tap{tap_tag}"
            )
            raw_out = self.run_compiled_stage(
                stage_tag,
                _build_paged_kernel,
                x_pad,
                ws_dev,
                tobs_dev,
                pt_dev,
                seq_dev,
                qval_dev,
                tnow_dev,
                *sp_args,
                *rk_args,
                *res_args,
            )
        if tap_layer_idx is not None:
            h_pad, tap_pad = raw_out
            h_out = h_pad if L == seq_bkt else h_pad[:, :L, :]
            tap_out = (
                None if tap_pad is None else (tap_pad if L == seq_bkt else tap_pad[:, :L, :])
            )
            return h_out, tap_out
        h_out = raw_out if L == seq_bkt else raw_out[:, :L, :]
        return h_out, None

    def is_output_enabled(self, stream: StreamHandle, batch_idx: int = 0) -> bool:
        if batch_idx >= self.real_batch_size:
            return False
        if stream.kind != "external_output":
            return True
        return self.engine.is_output_enabled(self.session_ids[batch_idx], stream)

    def emit(
        self,
        stream: StreamHandle,
        batch_idx: int,
        tensor: Any,
        num_tokens: int = 1,
        duration_ms: float = 20.0,
        *,
        min_causal_step: Optional[int] = None,
        max_causal_step: Optional[int] = None,
    ) -> None:
        if batch_idx >= self.real_batch_size:
            return
        if stream.kind == "external_output" and not self.is_output_enabled(stream, batch_idx):
            return
        self._emitted.append(
            EmittedChunk(
                stream=stream,
                session_id=self.session_ids[batch_idx],
                tensor=tensor,
                num_tokens=num_tokens,
                duration_ms=duration_ms,
                min_causal_step=min_causal_step,
                max_causal_step=max_causal_step,
            )
        )


def _resolve_engine_precision(
    backend: BackendDevice,
    *,
    precision: str = "auto",
    quantization: Optional[str] = None,
    dtype: Optional[str] = None,
) -> str:
    """Resolves effective runtime precision from `precision`, `quantization`, and `dtype` options."""
    valid_precs = {"auto", "bf16", "mxfp4", "int4", "int8", "fp8"}
    prec = str(precision).strip().lower()
    if prec == "bfloat16":
        prec = "bf16"
    if prec not in valid_precs:
        raise ValueError(f"Unsupported precision '{precision}'; expected one of {sorted(valid_precs)}")

    quant_norm: Optional[str] = None
    if quantization is not None:
        q = str(quantization).strip().lower()
        if q in ("none", "bf16", "bfloat16"):
            quant_norm = "bf16"
        elif q == "4bit":
            quant_norm = "mxfp4" if backend.name == "metal" else "int4"
        elif q == "8bit":
            quant_norm = "int8"
        elif q in valid_precs:
            quant_norm = q
        else:
            raise ValueError(
                f"Unsupported quantization '{quantization}'; expected 'auto', '4bit', '8bit', 'mxfp4', 'int4', 'int8', 'fp8', or 'none'."
            )

    dtype_norm: Optional[str] = None
    if dtype is not None:
        d = str(dtype).strip().lower()
        if d == "auto":
            dtype_norm = "auto"
        elif d in ("bf16", "bfloat16"):
            dtype_norm = "bf16"
        else:
            raise ValueError(f"Unsupported dtype '{dtype}'; expected 'auto', 'bfloat16', or 'bf16'.")

    if prec != "auto" and quant_norm not in (None, "auto", prec):
        raise ValueError(f"Conflicting precision='{precision}' and quantization='{quantization}'")

    chosen = prec
    if chosen == "auto" and quant_norm is not None and quant_norm != "auto":
        chosen = quant_norm
    if chosen == "auto" and dtype_norm == "bf16" and quant_norm in (None, "auto"):
        chosen = "bf16"

    if chosen == "auto":
        if backend.name == "metal":
            return "mxfp4"
        if getattr(backend, "supports_fp8", False):
            return "fp8"
        return "int4"
    return chosen


class Engine:
    """Real-time serving engine executing multi-stage OmniModel graphs on CUDA and Apple Silicon."""

    def __init__(
        self,
        model: Optional[Union[OmniModel, str, Path]] = None,
        *,
        model_path: Optional[Union[OmniModel, str, Path]] = None,
        backend: str | BackendDevice = "auto",
        precision: str = "auto",
        quantization: Optional[str] = None,
        dtype: Optional[str] = None,
        max_sessions: int = 1,
        weights: Optional[Union[str, Path, Mapping[str, np.ndarray]]] = None,
        progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
        device_id: int = 0,
        seed: int = 0,
        trust_remote_code: bool = False,
        tensor_parallel_size: int = 1,
        tp_size: int = 1,
        gpu_memory_utilization: Optional[float] = None,
        mem_fraction_static: Optional[float] = None,
        max_model_len: Optional[int] = None,
        context_length: Optional[int] = None,
        **model_options: Any,
    ) -> None:
        if model is not None and model_path is not None:
            raise ValueError("Specify either positional `model` or `model_path`, not both.")
        target_model = model if model is not None else model_path
        if target_model is None:
            raise ValueError("A model HuggingFace repo ID, local checkpoint path, or OmniModel instance is required.")
        model = target_model

        if not isinstance(trust_remote_code, bool):
            raise TypeError(f"trust_remote_code must be a bool, got {type(trust_remote_code).__name__}")
        for tp_name, tp_val in (("tensor_parallel_size", tensor_parallel_size), ("tp_size", tp_size)):
            if isinstance(tp_val, bool) or not isinstance(tp_val, (int, np.integer)):
                raise TypeError(f"{tp_name} must be an integer, got {type(tp_val).__name__}")
            if int(tp_val) != 1:
                raise ValueError(
                    f"DuplexRT executes single-device low-latency pipelines ({tp_name}=1); got {tp_val}."
                )
        for mem_name, mem_val in (
            ("gpu_memory_utilization", gpu_memory_utilization),
            ("mem_fraction_static", mem_fraction_static),
        ):
            if mem_val is not None:
                if isinstance(mem_val, bool) or not isinstance(mem_val, (int, float, np.floating, np.integer)):
                    raise TypeError(f"{mem_name} must be a float in (0.0, 1.0], got {type(mem_val).__name__}")
                if not (0.0 < float(mem_val) <= 1.0):
                    raise ValueError(f"{mem_name} must be in (0.0, 1.0], got {mem_val}")
        for ctx_name, ctx_val in (("max_model_len", max_model_len), ("context_length", context_length)):
            if ctx_val is not None:
                if isinstance(ctx_val, bool) or not isinstance(ctx_val, (int, np.integer)) or int(ctx_val) < 1:
                    raise ValueError(f"{ctx_name} must be a positive integer, got {ctx_val!r}")

        if max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        self.backend: BackendDevice = (
            create_backend(backend, device_id=device_id)
            if isinstance(backend, str)
            else backend
        )
        if isinstance(backend, str):
            self.backend.reclaim_memory()
        eff_precision = _resolve_engine_precision(
            self.backend,
            precision=precision,
            quantization=quantization,
            dtype=dtype,
        )

        self.precision = eff_precision
        self.max_sessions = int(max_sessions)
        self._next_auto_session_id: int = 1
        self._active_sessions: Set[int] = set()

        archive_to_close: Optional[SafetensorsArchive] = None
        if isinstance(model, (str, Path)):
            from .models.registry import build_registered_model

            raw_str = str(model).strip()
            if not raw_str:
                raise ValueError("Model HuggingFace repo ID or checkpoint path must not be empty.")
            self.model_id = raw_str
            is_local = Path(raw_str).expanduser().exists()
            if weights is None and not is_local:
                model_dir, weights_target, hf_cfg = ensure_checkpoint_ready(
                    model, progress_cb=progress_cb
                )
            else:
                model_dir, weights_target, hf_cfg = resolve_model_artifacts(model)
            self.model = build_registered_model(
                hf_cfg,
                model_dir,
                **model_options,
            )
            if weights is None:
                archive_to_close = SafetensorsArchive(
                    weights_target, repo_id=None if is_local else raw_str
                )
                raw_weights: Optional[Mapping[str, np.ndarray]] = archive_to_close
            else:
                raw_weights = open_weights_archive(weights)
                if isinstance(raw_weights, SafetensorsArchive):
                    archive_to_close = raw_weights
        elif isinstance(model, OmniModel):
            if model_options:
                raise TypeError(
                    f"Unexpected model options {sorted(model_options)} when passing an OmniModel "
                    "instance; configure model parameters on the OmniModel directly."
                )
            self.model = model
            self.model_id = type(model).__name__
            raw_weights = open_weights_archive(weights) if weights is not None else None
            if isinstance(raw_weights, SafetensorsArchive):
                archive_to_close = raw_weights
        else:
            raise TypeError(
                f"model must be a HuggingFace repo ID, local checkpoint Path, or OmniModel; got {type(model).__name__}"
            )

        try:
            adapted_weights = (
                self.model.adapt_checkpoint_weights(raw_weights)
                if raw_weights is not None
                else None
            )

            self.spec = SessionSpec()
            self.model.configure(self.spec)
            self.model.bind(
                self.backend,
                precision=self.precision,
                weights=adapted_weights,  # type: ignore[arg-type]
                rng=np.random.default_rng(seed),
                progress_cb=progress_cb,
            )
        finally:
            if archive_to_close is not None:
                archive_to_close.close()

        self.scheduler = _C.TimelineScheduler()
        self._streams_by_name: Dict[str, StreamHandle] = {}
        self._input_streams_by_name: Dict[str, StreamHandle] = {}
        self._output_streams_by_name: Dict[str, StreamHandle] = {}
        for sh in self.spec.streams:
            self._streams_by_name[sh.name] = sh
            if sh.kind == "external_input":
                self._input_streams_by_name[sh.name] = sh
            elif sh.kind == "external_output":
                self._output_streams_by_name[sh.name] = sh
            if sh.kind == "internal":
                continue
            cs = _C.StreamSpec()
            cs.stream_id = sh.stream_id
            cs.name = sh.name
            cs.is_input = sh.kind == "external_input"
            cs.delivery_mode = (
                _C.StreamDeliveryMode.LATEST_FRAME
                if sh.delivery_mode == "latest"
                else _C.StreamDeliveryMode.LOSSLESS_EVENT
            )
            cs.output_behavior = (
                _C.OutputBehavior.CONTINUOUS
                if sh.output_behavior == "continuous"
                else _C.OutputBehavior.DISCRETE
            )
            cs.deadline_ns = int(round(sh.deadline_ms * 1_000_000.0))
            self.scheduler.register_stream_spec(cs)

        eff_stage_buckets: Dict[int, List[int]] = {}
        max_b_bucket = 1
        for st in self.spec.stages:
            filtered = [int(b) for b in st.batch_buckets if int(b) <= self.max_sessions]
            if not filtered:
                filtered = [1]
            elif filtered[-1] < self.max_sessions and any(
                int(b) > self.max_sessions for b in st.batch_buckets
            ):
                nxt = next(int(b) for b in sorted(st.batch_buckets) if int(b) >= self.max_sessions)
                filtered.append(nxt)
            eff_stage_buckets[st.stage_id] = filtered
            max_b_bucket = max(max_b_bucket, max(filtered))

        # Allocate Paged KV Arenas + Compact On-Demand Device Buffers (384 pages initial at Batch=1)
        self.kv_arenas: List[_C.PagedKVArena] = []
        self.kv_buffers: List[KVPoolBuffers] = []
        for kvh in self.spec.kv_handles:
            arena = _C.PagedKVArena(kvh.max_pages, kvh.page_size)
            self.scheduler.attach_kv_arena(arena)
            self.kv_arenas.append(arena)
            init_kv_pages = (
                min(kvh.max_pages, 384) if self.max_sessions == 1 else kvh.max_pages
            )
            self.kv_buffers.append(
                self.backend.allocate_kv_pool(
                    num_layers=kvh.num_layers,
                    max_pages=kvh.max_pages,
                    page_size=kvh.page_size,
                    num_kv_heads=kvh.num_kv_heads,
                    head_dim=kvh.head_dim,
                    dtype="bf16",
                    initial_pages=init_kv_pages,
                )
            )

        # Allocate compact max_sessions-aware Recurrent Snapshot Arenas + Device Buffers.
        # When max_sessions == 1, zero padding scratch slots are needed!
        scratch_count = 0 if max_b_bucket == 1 else max_b_bucket
        self.recurrent_arenas: List[_C.RecurrentSnapshotArena] = []
        self.recurrent_buffers: List[Any] = []
        self.recurrent_scratch_slots: List[List[int]] = []
        for rech in self.spec.recurrent_handles:
            arena_slots = (
                int(rech.max_slots)
                if rech.max_slots is not None
                else self.max_sessions * (1 + int(rech.ring_capacity))
            )
            arena = _C.RecurrentSnapshotArena(arena_slots, rech.ring_capacity)
            self.scheduler.attach_recurrent_arena(arena)
            self.recurrent_arenas.append(arena)
            total_phys_slots = arena_slots + scratch_count
            self.recurrent_buffers.append(
                self.backend.allocate_recurrent_pool(total_phys_slots, rech.slot_shape)
            )
            self.recurrent_scratch_slots.append(
                [arena_slots + i for i in range(scratch_count)]
            )

        # Register Stages in C++ TimelineScheduler
        self._stages_by_id: Dict[int, DeclaredStage] = {}
        for st in self.spec.stages:
            self._stages_by_id[st.stage_id] = st
            cst = _C.StageSpec()
            cst.stage_id = st.stage_id
            cst.name = st.name
            cst.external_inputs = [s.stream_id for s in st.inputs if s.kind == "external_input"]
            cst.internal_inputs = [s.stream_id for s in st.inputs if s.kind == "internal"]
            cst.internal_outputs = [s.stream_id for s in st.outputs if s.kind == "internal"]
            cst.external_outputs = [s.stream_id for s in st.outputs if s.kind == "external_output"]
            cst.num_slices = len(st.slices)
            cst.urgent_output_stage = st.urgent
            cst.preemption_slack_ns = int(round(st.preemption_slack_ms * 1_000_000.0))
            cst.batch_buckets = eff_stage_buckets[st.stage_id]
            cst.token_buckets = list(st.token_buckets)
            self.scheduler.register_stage_spec(cst)

        self._next_payload_id: int = 1
        self._payload_store: Dict[int, Any] = {}
        self._slice_carry: Dict[int, Tuple[StageExecutionContext, Any]] = {}
        self._compiled_stage_kernels: Dict[str, Callable[..., Any]] = {}
        self._causal_meta_rings: Dict[Tuple[int, int, int], List[Any]] = {}
        self._barge_in_epochs: Dict[int, int] = {}
        self._session_listeners: Dict[int, List[Any]] = {}
        self._default_seed: int = int(seed)
        self._session_sampling: Dict[int, Tuple[float, int, float, int]] = {}

        self._ext_input_by_id: Dict[int, StreamHandle] = {
            sh.stream_id: sh for sh in self.spec.streams if sh.kind == "external_input"
        }
        self._stream_pushed_gen: Dict[Tuple[int, str], int] = {}
        self._stream_queued_gens: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
        self._stream_pub_history: Dict[Tuple[int, str], List[Tuple[int, int]]] = {}
        self.backend.materialize_state_tree(self)

    def set_session_sampling(
        self,
        session_id: int,
        *,
        temperature: float = 0.0,
        top_k: int = -1,
        top_p: float = 1.0,
        seed: Optional[int] = None,
    ) -> None:
        sid = int(session_id)
        eff_tk = int(top_k)
        eff_tp = float(top_p)
        eff_temp = 0.0 if eff_tk == 1 else max(0.0, float(temperature))
        eff_seed = int(seed) if seed is not None else (self._default_seed ^ (sid * 0x9E3779B9))
        self._session_sampling[sid] = (eff_temp, eff_tk, eff_tp, eff_seed)

    def session_sampling(self, session_id: int) -> Tuple[float, int, float, int]:
        return self._session_sampling.get(int(session_id), (0.0, -1, 1.0, self._default_seed))

    def sample_prefill_logits(self, logits: Any, session_id: int, step_id: int) -> Any:
        """Samples a single prefill output token honoring `temperature`, `top_k`, `top_p`, and `seed`."""
        be = self.backend
        s_temp, s_tk, s_tp, s_seed = self.session_sampling(session_id)
        seed_val = ((int(s_seed) & 0xFFFFFFFF) << 20) ^ (1000 + int(step_id))
        if s_temp <= 1e-5:
            return be.device_gumbel_sample(logits, be.int64_tensor([seed_val]), temperature=0.0)
        filtered = (
            be.filter_logits_top_k_top_p(logits, top_k=s_tk, top_p=s_tp, temperature=s_temp)
            if (s_tk > 1 or s_tp < 1.0)
            else logits
        )
        return be.device_gumbel_sample(filtered, be.int64_tensor([seed_val]), temperature=s_temp)

    def populate_batch_sampling(
        self,
        session_ids: Sequence[int],
        step_ids: Sequence[int],
        batch_bucket: int,
        rng_seeds_out: np.ndarray,
        rng_temps_out: np.ndarray,
    ) -> Tuple[bool, List[Tuple[float, int, float]]]:
        """Populates per-row `rng_seeds_out` & `rng_temps_out`, returning `(any_stochastic, row_filters)`."""
        real_b = len(session_ids)
        any_stochastic = False
        row_filters: List[Tuple[float, int, float]] = []
        for b in range(batch_bucket):
            if b < real_b:
                t_b, tk_b, tp_b, s_b = self.session_sampling(session_ids[b])
                eff_t = 0.0 if t_b <= 1e-5 else float(t_b)
                if eff_t > 0.0:
                    any_stochastic = True
                rng_temps_out[b] = eff_t
                rng_seeds_out[b] = ((int(s_b) & 0xFFFFFFFF) << 20) ^ (1000 + int(step_ids[b]))
                row_filters.append((eff_t, tk_b if eff_t > 0.0 else -1, tp_b if eff_t > 0.0 else 1.0))
            else:
                rng_temps_out[b] = 0.0
                rng_seeds_out[b] = 0
                row_filters.append((0.0, -1, 1.0))
        return any_stochastic, row_filters

    def run_compiled_decode_with_sampling(
        self,
        ctx: StageExecutionContext,
        base_stage_key: str,
        any_stochastic: bool,
        row_filters: Sequence[Tuple[float, int, float]],
        build_logits_and_state: Callable[[], Tuple[Callable[..., Any], Sequence[Any]]],
        rng_seeds_dev: Any,
        rng_temps_dev: Any,
        *tensor_args: Any,
    ) -> Any:
        """Runs a compiled decode stage with per-row temperatures and optional `top_k` / `top_p` logits filtering (zero backend-name branching)."""
        be = self.backend
        if not any_stochastic:
            def _build_greedy():
                logits_fn, state_bufs = build_logits_and_state()

                def _greedy_kernel(*args: Any):
                    *inner_args, seeds = args
                    return be.device_gumbel_sample(logits_fn(*inner_args), seeds, temperature=0.0)

                return _greedy_kernel, state_bufs

            return ctx.run_compiled_stage(base_stage_key, _build_greedy, *tensor_args, rng_seeds_dev)

        needs_filter = any((tk > 1 or tp < 1.0) for _t, tk, tp in row_filters)
        if not needs_filter:
            def _build_gumbel():
                logits_fn, state_bufs = build_logits_and_state()

                def _gumbel_kernel(*args: Any):
                    *inner_args, seeds, temps = args
                    return be.device_gumbel_sample(logits_fn(*inner_args), seeds, temperature=temps)

                return _gumbel_kernel, state_bufs

            return ctx.run_compiled_stage(
                f"{base_stage_key}_gumbel",
                _build_gumbel,
                *tensor_args,
                rng_seeds_dev,
                rng_temps_dev,
            )

        # Compiled logits backbone + eager per-row temperature-scaled top_k/top_p filter + device Gumbel sample
        logits = ctx.run_compiled_stage(f"{base_stage_key}_logits", build_logits_and_state, *tensor_args)
        B_c = int(logits.shape[0])
        if B_c == 1:
            t0, tk0, tp0 = row_filters[0]
            filtered = be.filter_logits_top_k_top_p(logits, top_k=tk0, top_p=tp0, temperature=t0)
        else:
            rows = []
            for r_i in range(B_c):
                t_r, tk_r, tp_r = row_filters[r_i] if r_i < len(row_filters) else (0.0, -1, 1.0)
                row_l = logits[r_i : r_i + 1]
                if tk_r > 1 or tp_r < 1.0:
                    row_l = be.filter_logits_top_k_top_p(row_l, top_k=tk_r, top_p=tp_r, temperature=t_r)
                rows.append(row_l)
            filtered = be.concat(rows, axis=0)
        return be.device_gumbel_sample(filtered, rng_seeds_dev, temperature=rng_temps_dev)

    def barge_in_epoch(self, session_id: int) -> int:
        return self._barge_in_epochs.get(int(session_id), 0)

    def has_pending_slices(self, session_id: int) -> bool:
        target_sid = int(session_id)
        return any(target_sid in ctx.session_ids for ctx, _ in self._slice_carry.values())

    def add_session_listener(self, session_id: int, listener: Any) -> None:
        self._session_listeners.setdefault(int(session_id), []).append(listener)

    def pushed_generation(self, session_id: int, stream: str) -> int:
        self.stream(stream, kind="external_input")
        return self._stream_pushed_gen.get((int(session_id), stream), 0)

    def published_generation(self, session_id: int, stream: str) -> int:
        self.stream(stream, kind="external_input")
        hist = self._stream_pub_history.get((int(session_id), stream))
        return hist[-1][1] if hist else 0

    def committed_generation(self, session_id: int, stream: str) -> int:
        self.stream(stream, kind="external_input")
        sid = int(session_id)
        cstep = int(self.scheduler.session_committed_step(sid))
        if cstep <= 0:
            return 0
        hist = self._stream_pub_history.get((sid, stream), ())
        eligible = [g for st_i, g in hist if st_i <= cstep]
        return eligible[-1] if eligible else 0

    def has_pending_input(self, session_id: int, stream: Optional[str] = None) -> bool:
        sid = int(session_id)
        if stream is not None:
            sh = self.stream(stream, kind="external_input")
            if self.scheduler.input_has_ready(sid, int(sh.stream_id)):
                return True
            return any(
                any(i_sid == sid and i_s == stream for i_sid, i_s, _g, _st in ctx._inflight_stream_gens)
                for ctx, _ in self._slice_carry.values()
            )
        for sh in self._input_streams_by_name.values():
            if self.scheduler.input_has_ready(sid, int(sh.stream_id)):
                return True
        return self.has_pending_slices(sid)

    def is_stream_committed(self, session_id: int, stream: str) -> bool:
        sid = int(session_id)
        pushed = self.pushed_generation(sid, stream)
        if pushed == 0 or self.has_pending_input(sid, stream):
            return False
        return self.committed_generation(sid, stream) == pushed

    def ensure_kv_arena_capacity(self, arena_idx: int) -> bool:
        idx = int(arena_idx)
        req_pages = int(self.kv_arenas[idx].high_water_pages())
        kv_buf = self.kv_buffers[idx]
        if req_pages > kv_buf.allocated_pages:
            return self.backend.ensure_kv_pool_capacity(kv_buf, req_pages)
        return False

    def acquire_causal_metadata_slot(
        self,
        arena_idx: int,
        session_ids: Sequence[int],
        step_ids: Sequence[int],
        obs_timestamps: Sequence[int],
        valid_lens: Sequence[int],
        now_ns: int,
        batch_bucket: int,
        seq_bucket: int,
        *,
        dynamic_shape: bool = False,
    ) -> CausalMetadataSlot:
        ring_size = 2 if self.max_sessions == 1 else min(8, 2 * self.max_sessions)
        arena = self.kv_arenas[int(arena_idx)]
        max_p = int(arena.max_pages())
        b_bkt = int(batch_bucket)
        s_bkt = int(seq_bucket)
        use_dynamic_ring = bool(dynamic_shape) and b_bkt == 1 and s_bkt >= 16

        if use_dynamic_ring:
            key = (int(arena_idx), 1, -1)
            entry = self._causal_meta_rings.get(key)
            if entry is None or int(entry[3]) < s_bkt:
                if entry is not None:
                    for old_s in entry[2]:
                        self.backend.wait_metadata_slot(old_s)
                seq_cap = max(64, 1 << (s_bkt - 1).bit_length())
                pt_cap = max(1, min(max_p, 128)) if entry is None else int(entry[1])
                slots = [
                    self.backend.allocate_metadata_slot(1, seq_cap, pt_cap)
                    for _ in range(ring_size)
                ]
                entry = [0, pt_cap, slots, seq_cap]
                self._causal_meta_rings[key] = entry
        else:
            key = (int(arena_idx), b_bkt, s_bkt)
            entry = self._causal_meta_rings.get(key)
            if entry is None:
                hw = int(arena.high_water_pages())
                base_p = 8 if s_bkt < 16 else 80
                init_cap = _select_page_table_bucket(max(base_p, hw + 4), max_p)
                slots = [
                    self.backend.allocate_metadata_slot(b_bkt, s_bkt, init_cap)
                    for _ in range(ring_size)
                ]
                entry = [0, init_cap, slots, s_bkt]
                self._causal_meta_rings[key] = entry

        while True:
            cursor = int(entry[0])
            entry[0] = (cursor + 1) % ring_size
            slot: CausalMetadataSlot = entry[2][cursor]
            self.backend.wait_metadata_slot(slot)
            status = int(
                arena.fill_causal_batch(
                    list(session_ids),
                    list(step_ids),
                    list(obs_timestamps),
                    list(valid_lens),
                    int(now_ns),
                    b_bkt,
                    s_bkt,
                    slot.write_slots_np,
                    slot.token_t_obs_ns_np,
                    slot.page_table_np,
                    slot.seq_lens_np,
                    slot.q_valid_lens_np,
                    slot.t_now_ns_np,
                )
            )
            if status > 0:
                if use_dynamic_ring:
                    slot.active_seq_len = s_bkt
                    slot.active_page_limit = status
                else:
                    slot.active_seq_len = 0
                    slot.active_page_limit = 0
                self.ensure_kv_arena_capacity(arena_idx)
                return slot
            needed = -status
            for old_s in entry[2]:
                self.backend.wait_metadata_slot(old_s)
            new_cap = _select_page_table_bucket(needed, max_p)
            alloc_seq = int(entry[3])
            entry[0] = 0
            entry[1] = new_cap
            entry[2] = [
                self.backend.allocate_metadata_slot(b_bkt, alloc_seq, new_cap)
                for _ in range(ring_size)
            ]

    def get_compiled_stage_kernel(
        self,
        cache_key: str,
        build_fn: Callable[[], Tuple[Callable[..., Any], Sequence[Any]]],
    ) -> Callable[..., Any]:
        runner = self._compiled_stage_kernels.get(cache_key)
        if runner is not None:
            return runner
        fn, stateful_pools = build_fn()
        runner = self.backend.compile_slice(fn, stateful_pools=stateful_pools)
        self._compiled_stage_kernels[cache_key] = runner
        return runner

    def run_causal_blocks_inline(
        self,
        kv_handle: PagedKVHandle,
        blocks: Sequence[Any],
        x: Any,
        write_slots_dev: Any,
        t_obs_dev: Any,
        pt_dev: Any,
        seq_dev: Any,
        q_valid_dev: Any,
        t_now_dev: Any,
        k_spatial_coords_dev: Optional[Any] = None,
        q_spatial_coords_dev: Optional[Any] = None,
    ) -> Any:
        kv_pool = self.kv_buffers[kv_handle.arena_idx]
        cur = x
        for blk in blocks:
            cur = blk.forward_paged(
                cur,
                kv_pool,
                write_slots_dev,
                t_obs_dev,
                pt_dev,
                seq_dev,
                q_valid_dev,
                t_now_dev,
                k_spatial_coords=k_spatial_coords_dev,
                q_spatial_coords=q_spatial_coords_dev,
                causal_tail=True,
            )
        return cur

    def register_payload(self, tensor: Any) -> int:
        pid = self._next_payload_id
        self._next_payload_id += 1
        self._payload_store[pid] = tensor
        return pid

    def fetch_payload(self, payload_id: int) -> Any:
        return self._payload_store[payload_id]

    def release_payloads(self, payload_ids: Sequence[int]) -> None:
        for pid in payload_ids:
            self._payload_store.pop(int(pid), None)

    def stream(self, name: str, kind: Optional[str] = None) -> StreamHandle:
        if kind == "external_input":
            table = self._input_streams_by_name
        elif kind == "external_output":
            table = self._output_streams_by_name
        else:
            table = self._streams_by_name
        if name not in table:
            raise KeyError(f"Unknown stream '{name}'" + (f" ({kind})" if kind else ""))
        return table[name]

    def open_session(self, session_id: int) -> None:
        sid = int(session_id)
        if sid not in self._active_sessions and len(self._active_sessions) >= self.max_sessions:
            raise RuntimeError(
                f"Active session count would exceed max_sessions={self.max_sessions}; "
                "pass max_sessions=N to LLM(..., max_sessions=N) (or pass session=sess to reuse your open session)."
            )
        self.scheduler.open_session(sid)
        self._active_sessions.add(sid)
        self._barge_in_epochs[sid] = 0
        # Zero-initialize active recurrent/conv slots and capture initial baseline snapshot (step 0).
        for idx, arena in enumerate(self.recurrent_arenas):
            act = arena.active_slot(sid)
            self.backend.apply_slot_copies(self.recurrent_buffers[idx], [-1], [act])
            snap_op = arena.capture_snapshot(sid, 0)
            self.backend.apply_slot_copies(
                self.recurrent_buffers[idx], [snap_op.src_slot], [snap_op.dst_slot]
            )

    def live_session(self, session_id: Optional[int] = None) -> "LiveSession":
        """Opens a raw modality-agnostic multi-stream LiveSession."""
        if session_id is None:
            while self._next_auto_session_id in self._active_sessions:
                self._next_auto_session_id += 1
            sid = self._next_auto_session_id
            self._next_auto_session_id += 1
        else:
            sid = int(session_id)
        return LiveSession(self, sid)

    def session(self, session_id: Optional[int] = None) -> Any:
        """Opens a session (wrapped by the model's optional adapter, or raw LiveSession)."""
        raw = self.live_session(session_id)
        return self.model.wrap_session(raw)

    def _prune_slice_carry(self, should_remove: Callable[[int, int], bool]) -> None:
        for tid in list(self._slice_carry.keys()):
            ctx, carry = self._slice_carry[tid]
            keep_indices = [
                i
                for i, (sid, step) in enumerate(zip(ctx.session_ids, ctx.step_ids))
                if not should_remove(sid, step)
            ]
            if len(keep_indices) == len(ctx.session_ids):
                continue
            if not keep_indices:
                self._slice_carry.pop(tid, None)
                continue
            kept_sids = {ctx.session_ids[i] for i in keep_indices}
            ctx.session_ids = [ctx.session_ids[i] for i in keep_indices]
            ctx.step_ids = [ctx.step_ids[i] for i in keep_indices]
            ctx.obs_timestamps = [ctx.obs_timestamps[i] for i in keep_indices]
            ctx.real_batch_size = len(keep_indices)
            ctx._inflight_stream_gens = [
                entry
                for entry in ctx._inflight_stream_gens
                if entry[0] in kept_sids and not should_remove(entry[0], entry[3])
            ]
            ctx._emitted = [ec for ec in ctx._emitted if ec.session_id in kept_sids]
            if isinstance(carry, list):
                carry = [
                    entry
                    for entry in carry
                    if not (
                        (isinstance(entry, tuple) and len(entry) >= 1 and entry[0] not in kept_sids)
                        or (isinstance(entry, dict) and entry.get("session_id") not in kept_sids)
                    )
                ]
            self._slice_carry[tid] = (ctx, carry)

    def close_session(self, session_id: int) -> None:
        target_sid = int(session_id)
        released = self.scheduler.close_session(target_sid)
        self.release_payloads(released)
        self._prune_slice_carry(lambda sid, _step: sid == target_sid)
        self._active_sessions.discard(target_sid)
        self._barge_in_epochs.pop(target_sid, None)
        self._session_sampling.pop(target_sid, None)
        for sname in self._input_streams_by_name:
            self._stream_pushed_gen.pop((target_sid, sname), None)
            self._stream_queued_gens.pop((target_sid, sname), None)
            self._stream_pub_history.pop((target_sid, sname), None)
        listeners = self._session_listeners.pop(target_sid, [])
        if hasattr(self.model, "on_session_closed"):
            self.model.on_session_closed(target_sid)
        for lst in listeners:
            cb = getattr(lst, "on_engine_session_closed", None)
            if callable(cb):
                cb()

    def close(self) -> None:
        """Closes all active sessions, unbinds device weights/closures, and reclaims device memory."""
        for sid in list(self._active_sessions):
            self.close_session(sid)
        self._compiled_stage_kernels.clear()
        self._stages_by_id.clear()
        self._causal_meta_rings.clear()
        self._payload_store.clear()
        self._slice_carry.clear()
        self.kv_buffers.clear()
        self.recurrent_buffers.clear()
        self.spec.stages.clear()
        if "model" in self.__dict__:
            self.model.unbind()
            self.__dict__.pop("model", None)
        self.backend.reclaim_memory()

    def __enter__(self) -> "Engine":
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self.close()

    def push_input(
        self,
        session_id: int,
        stream: str | StreamHandle,
        tensor: Any,
        *,
        num_tokens: int = 1,
        t_obs_ns: Optional[int] = None,
        tile_keys: Sequence[int] = (),
        content_hashes: Sequence[int] = (),
        tile_ttl_ms: float = 0.0,
        dtype: str = "bf16",
    ) -> int:
        sh = self.stream(stream, kind="external_input") if isinstance(stream, str) else stream
        obs_ns = int(t_obs_ns) if t_obs_ns is not None else int(_C.steady_now_ns())
        dev_tensor = (
            self.backend.to_device(tensor, dtype=dtype)
            if isinstance(tensor, np.ndarray)
            else tensor
        )
        pid = self.register_payload(dev_tensor)
        sid_i = int(session_id)
        try:
            evicted = self.scheduler.push_external_input(
                sid_i,
                int(sh.stream_id),
                int(pid),
                int(num_tokens),
                obs_ns,
                [int(k) for k in tile_keys],
                [int(h) for h in content_hashes],
                int(round(tile_ttl_ms * 1_000_000.0)),
            )
        except Exception:
            self.release_payloads([pid])
            raise
        if evicted is not None:
            self.release_payloads([int(evicted)])
        assigned_step = int(self.scheduler.session_latest_step(sid_i))
        key = (sid_i, sh.name)
        gen = self._stream_pushed_gen.get(key, 0) + 1
        self._stream_pushed_gen[key] = gen
        if sh.delivery_mode == "latest":
            self._stream_queued_gens[key] = [(assigned_step, gen)]
        else:
            self._stream_queued_gens.setdefault(key, []).append((assigned_step, gen))
        return assigned_step

    def step_once(
        self,
        now_ns: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
        *,
        allow_coalesce: bool = False,
    ) -> bool:
        """Executes one scheduled slice (`<= 2 ms`), or coalesces a non-urgent stage when idle."""
        cur_ns = int(now_ns) if now_ns is not None else int(_C.steady_now_ns())
        task = self.scheduler.schedule_next(cur_ns)
        if task is None:
            return False

        stage = self._stages_by_id[int(task.stage_id)]
        task_id = int(task.task_id)
        slice_idx = int(task.slice_idx)
        num_slices = int(task.num_slices)
        do_coalesce = (
            allow_coalesce
            and between_slice_hook is None
            and slice_idx == 0
            and num_slices > 1
            and bool(self.scheduler.can_coalesce_slices(cur_ns))
        )

        if slice_idx == 0:
            ctx = StageExecutionContext(self, task, cur_ns)
            ctx.coalesced = do_coalesce
            for item in task.items:
                sid_i = int(item.session_id)
                for pkt in item.packets:
                    psid = int(pkt.stream_id)
                    if psid in self._ext_input_by_id:
                        sname = self._ext_input_by_id[psid].name
                        q = self._stream_queued_gens.get((sid_i, sname))
                        if not q:
                            raise RuntimeError(
                                f"Input generation queue empty for session={sid_i}, stream='{sname}'"
                            )
                        _q_step, gen = q.pop(0)
                        ctx._inflight_stream_gens.append(
                            (sid_i, sname, gen, int(pkt.lineage.max_step))
                        )
            carry = None
        else:
            ctx, carry = self._slice_carry.pop(task_id)
            ctx.coalesced = False
            ctx.task = task
            ctx.now_ns = cur_ns
            ctx.real_batch_size = len(task.items)
            ctx.session_ids = [int(it.session_id) for it in task.items]
            ctx.step_ids = [int(it.lineage.max_step) for it in task.items]
            ctx.obs_timestamps = [int(it.lineage.t_obs_ns) for it in task.items]

        ctx._touched_kv_arenas.clear()
        eval_ok = False
        try:
            if do_coalesce:
                if stage.coalesced_fn is not None:
                    carry = stage.coalesced_fn(ctx, carry)
                else:
                    for s_fn in stage.slices:
                        carry = s_fn(ctx, carry)
            else:
                slice_fn = stage.slices[slice_idx]
                carry = slice_fn(ctx, carry)
            kv_eval = [self.kv_buffers[i] for i in sorted(ctx._touched_kv_arenas)]
            self.backend.eval_outputs(
                (
                    carry,
                    [ec.tensor for ec in ctx._emitted],
                    kv_eval,
                    self.recurrent_buffers,
                )
            )
            eval_ok = True
        finally:
            if not eval_ok:
                kv_err = [self.kv_buffers[i] for i in sorted(ctx._touched_kv_arenas)]
                self.backend.eval_outputs((kv_err, self.recurrent_buffers))

        emitted_c_pkts: List[_C.StreamPacket] = []
        finish_ns = int(_C.steady_now_ns()) if now_ns is None else cur_ns
        eff_slice_idx = (num_slices - 1) if do_coalesce else slice_idx
        if do_coalesce or task.is_final_slice():
            self.backend.reset_background_slice_pacing()
            # Atomically publish any deferred multi-slice Copy-on-Write spatial tile pages
            # now that every layer of the sliced encoder has finished writing K/V.
            if num_slices > 1:
                for kv_arena in self.kv_arenas:
                    for sid, step in zip(ctx.session_ids, ctx.step_ids):
                        kv_arena.publish_staged_tiles(int(sid), int(step))

            # Release consumed input payloads for this completed batch.
            consumed_ids: List[int] = []
            for item in task.items:
                for pkt in item.packets:
                    if int(pkt.payload_id) != 0:
                        consumed_ids.append(int(pkt.payload_id))

            # Snapshot ONLY recurrent state arenas touched by this completed stage.
            if ctx._touched_recurrent_arenas:
                for idx in sorted(ctx._touched_recurrent_arenas):
                    rec_arena = self.recurrent_arenas[idx]
                    ops = rec_arena.capture_snapshots_batch(ctx.session_ids, ctx.step_ids)
                    self.backend.apply_slot_copies(
                        self.recurrent_buffers[idx],
                        [op.src_slot for op in ops],
                        [op.dst_slot for op in ops],
                    )

            for ec in ctx._emitted:
                cp = _C.StreamPacket()
                cp.payload_id = self.register_payload(ec.tensor)
                cp.session_id = int(ec.session_id)
                cp.stream_id = int(ec.stream.stream_id)
                cp.num_tokens = int(ec.num_tokens)
                cp.duration_ns = int(round(ec.duration_ms * 1_000_000.0))
                if ec.max_causal_step is not None:
                    hi_s = int(ec.max_causal_step)
                    lo_s = int(ec.min_causal_step) if ec.min_causal_step is not None else hi_s
                    cp.lineage.min_step = lo_s
                    cp.lineage.max_step = hi_s
                emitted_c_pkts.append(cp)

            dropped = self.scheduler.complete_task_slice(
                task_id, eff_slice_idx, emitted_c_pkts, finish_ns
            )
            self.release_payloads(consumed_ids)
            if dropped:
                self.release_payloads(list(dropped))
            for sid_i, sname, gen, step_i in ctx._inflight_stream_gens:
                self._stream_pub_history.setdefault((sid_i, sname), []).append((step_i, gen))
        else:
            # 1-deep sliding slice pacing + deadline-aware urgent synchronization: keep at most
            # one background slice in flight on the device queue (0 when an urgent deadline is near).
            sync_ns = int(_C.steady_now_ns()) if now_ns is None else cur_ns
            urgent_now = bool(self.scheduler.requires_slice_sync(sync_ns))
            self.backend.pace_background_slice(urgent_now)
            self._slice_carry[task_id] = (ctx, carry)
            done_ns = int(_C.steady_now_ns()) if now_ns is None else cur_ns
            self.scheduler.complete_task_slice(task_id, slice_idx, [], done_ns)
            if between_slice_hook is not None:
                between_slice_hook(stage.stage_id, slice_idx)
                if not urgent_now:
                    post_ns = int(_C.steady_now_ns()) if now_ns is None else cur_ns
                    if self.scheduler.requires_slice_sync(post_ns):
                        self.backend.pace_background_slice(True)

        return True

    def _step_once_with_hook(
        self,
        *,
        now_ns: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
        allow_coalesce: bool = False,
    ) -> bool:
        if between_slice_hook is None:
            return self.step_once(
                now_ns=now_ns,
                between_slice_hook=None,
                allow_coalesce=allow_coalesce,
            )
        hook_fired = False

        def _wrapped_hook(st_id: int, sl_idx: int) -> None:
            nonlocal hook_fired
            hook_fired = True
            between_slice_hook(st_id, sl_idx)

        ran = self.step_once(now_ns=now_ns, between_slice_hook=_wrapped_hook)
        if ran and not hook_fired:
            between_slice_hook(-1, 0)
        return ran

    def drain(
        self,
        now_ns: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
        *,
        session_id: Optional[int] = None,
    ) -> int:
        """Executes scheduled slices until all currently ready inputs and internal streams settle."""
        slices = 0
        epoch0 = self.barge_in_epoch(session_id) if session_id is not None else None
        can_coal = between_slice_hook is None
        while self._step_once_with_hook(
            now_ns=now_ns,
            between_slice_hook=between_slice_hook,
            allow_coalesce=can_coal,
        ):
            slices += 1
            if session_id is not None and self.barge_in_epoch(session_id) != epoch0:
                break
        return slices

    def pop_output(
        self, session_id: int, stream: str | StreamHandle
    ) -> Optional[DeliveredOutput]:
        sh = self.stream(stream, kind="external_output") if isinstance(stream, str) else stream
        pkt = self.scheduler.pop_external_output(int(session_id), int(sh.stream_id))
        if pkt is None:
            return None
        pid = int(pkt.payload_id)
        tensor = self._payload_store.pop(pid, None)
        return DeliveredOutput(
            session_id=int(pkt.session_id),
            stream_name=sh.name,
            tensor=tensor,
            num_tokens=int(pkt.num_tokens),
            target_playout_ns=int(pkt.target_playout_ns),
            duration_ns=int(pkt.duration_ns),
            min_causal_step=int(pkt.lineage.min_step),
            max_causal_step=int(pkt.lineage.max_step),
        )

    def set_output_enabled(
        self, session_id: int, stream: str | StreamHandle, enabled: bool
    ) -> None:
        sh = self.stream(stream, kind="external_output") if isinstance(stream, str) else stream
        dropped = self.scheduler.set_output_enabled(
            int(session_id), int(sh.stream_id), bool(enabled)
        )
        if dropped:
            self.release_payloads(list(dropped))

    def is_output_enabled(self, session_id: int, stream: str | StreamHandle) -> bool:
        sh = self.stream(stream, kind="external_output") if isinstance(stream, str) else stream
        return bool(self.scheduler.is_output_enabled(int(session_id), int(sh.stream_id)))

    def acknowledge_playout(
        self, session_id: int, stream: str | StreamHandle, played_until_ns: int
    ) -> int:
        sh = self.stream(stream, kind="external_output") if isinstance(stream, str) else stream
        return int(
            self.scheduler.acknowledge_output_playout(
                int(session_id), int(sh.stream_id), int(played_until_ns)
            )
        )

    def barge_in(self, session_id: int, interrupt_ns: int) -> _C.BargeInRollbackPlan:
        """Atomically flushes unplayed outputs and rewinds all PagedKV & Recurrent states."""
        self.backend.reset_background_slice_pacing()
        target_sid = int(session_id)
        self._barge_in_epochs[target_sid] = self._barge_in_epochs.get(target_sid, 0) + 1
        plan = self.scheduler.barge_in(target_sid, int(interrupt_ns))
        for arena_idx, op in plan.recurrent_restore_ops:
            self.backend.apply_slot_copies(
                self.recurrent_buffers[int(arena_idx)],
                [int(op.src_slot)],
                [int(op.dst_slot)],
            )
        for tobs_op in plan.kv_tobs_restore_ops:
            self.backend.set_pool_t_obs_ns(
                self.kv_buffers[int(tobs_op.arena_idx)],
                list(tobs_op.phys_slots),
                list(tobs_op.t_obs_ns),
            )
        self.release_payloads(list(plan.dropped_payloads))
        confirmed = int(plan.confirmed_step)
        self._prune_slice_carry(lambda sid, step: sid == target_sid and step > confirmed)
        for sname in self._input_streams_by_name:
            self._stream_queued_gens.pop((target_sid, sname), None)
            hist = [
                (st_i, g)
                for st_i, g in self._stream_pub_history.get((target_sid, sname), ())
                if st_i <= confirmed
            ]
            self._stream_pub_history[(target_sid, sname)] = hist
            surviving_gen = hist[-1][1] if hist else 0
            for ctx, _ in self._slice_carry.values():
                for i_sid, i_s, i_g, _i_st in ctx._inflight_stream_gens:
                    if i_sid == target_sid and i_s == sname and i_g > surviving_gen:
                        surviving_gen = i_g
            self._stream_pushed_gen[(target_sid, sname)] = surviving_gen
        if hasattr(self.model, "on_session_barge_in"):
            self.model.on_session_barge_in(target_sid, confirmed)
        for lst in self._session_listeners.get(target_sid, ()):
            cb = getattr(lst, "on_engine_barge_in", None)
            if callable(cb):
                cb(confirmed)
        return plan

    def evict_expired_tiles(self, session_id: int, now_ns: Optional[int] = None) -> int:
        cur_ns = int(now_ns) if now_ns is not None else int(_C.steady_now_ns())
        return sum(kv.evict_expired_tiles(int(session_id), cur_ns) for kv in self.kv_arenas)

    def push_internal(
        self,
        session_id: int,
        stream: StreamHandle,
        tensor: Any,
        *,
        num_tokens: int = 1,
        duration_ms: float = 20.0,
        causal_step: int = 0,
    ) -> None:
        cp = _C.StreamPacket()
        cp.payload_id = self.register_payload(tensor)
        cp.session_id = int(session_id)
        cp.stream_id = int(stream.stream_id)
        cp.num_tokens = int(num_tokens)
        cp.duration_ns = int(round(duration_ms * 1_000_000.0))
        if causal_step > 0:
            cp.lineage.min_step = int(causal_step)
            cp.lineage.max_step = int(causal_step)
        self.scheduler.transport().send(int(stream.stream_id), cp)

    def notify_generation_limit(self, session_id: int) -> None:
        hook = getattr(self.model, "on_generation_limit_reached", None)
        if callable(hook):
            hook(int(session_id), self)

    def reset_session_causal_tail(self, session_id: int) -> int:
        """Reclaims transient causal tail KV pages while keeping all active spatial-tile KV pages hot."""
        target_sid = int(session_id)
        self.drain()
        plan = self.scheduler.reset_session_causal_tail(target_sid)
        for arena_idx, op in plan.recurrent_snapshot_ops:
            a_idx = int(arena_idx)
            rec_h = self.spec.recurrent_handles[a_idx]
            if rec_h.reset_on_causal_reset:
                self.backend.apply_slot_copies(
                    self.recurrent_buffers[a_idx],
                    [-1, -1],
                    [int(op.src_slot), int(op.dst_slot)],
                )
            else:
                self.backend.apply_slot_copies(
                    self.recurrent_buffers[a_idx],
                    [int(op.src_slot)],
                    [int(op.dst_slot)],
                )
        self.release_payloads(list(plan.dropped_payloads))
        self._prune_slice_carry(lambda sid, _step: sid == target_sid)
        for sname in self._input_streams_by_name:
            self._stream_queued_gens.pop((target_sid, sname), None)
            hist = self._stream_pub_history.get((target_sid, sname), ())
            self._stream_pushed_gen[(target_sid, sname)] = hist[-1][1] if hist else 0
        hook = getattr(self.model, "on_session_causal_reset", None)
        if callable(hook):
            hook(target_sid)
        for lst in self._session_listeners.get(target_sid, ()):
            cb = getattr(lst, "on_engine_causal_reset", None)
            if callable(cb):
                cb()
        return int(plan.rewound_kv_tokens)

    def telemetry(self) -> _C.SchedulerTelemetry:
        return self.scheduler.telemetry()

    def _validate_bound_chat_session(self, sess: Any, caller: str) -> Any:
        from .models.chat_session import ChatSession

        if not isinstance(sess, ChatSession):
            raise TypeError(
                f"{caller} requires a ChatSession; use engine.session() directly for low-level LiveSession pipelines."
            )
        if sess.engine is not self:
            raise ValueError(f"{caller} received a ChatSession belonging to a different Engine instance.")
        if sess.closed:
            raise RuntimeError(f"{caller} received an already-closed ChatSession.")
        return sess

    def _run_single_generate_item(
        self,
        item: Union[str, Mapping[str, Any]],
        sp: SamplingParams,
        *,
        media_image: Any = None,
        media_audio: Any = None,
        session: Optional[Any] = None,
    ) -> GenerationOutput:
        prompt_txt: Optional[str]
        img = media_image
        aud = media_audio
        if isinstance(item, str):
            prompt_txt = item
        elif isinstance(item, Mapping):
            raw_prompt = item.get("prompt")
            if raw_prompt is not None and not isinstance(raw_prompt, str):
                raise TypeError(f"'prompt' must be a str or None, got {type(raw_prompt).__name__}")
            prompt_txt = raw_prompt
            mm = item.get("multi_modal_data")
            if mm is None:
                mm = {}
            elif not isinstance(mm, Mapping):
                raise TypeError("multi_modal_data must be a mapping")
            if img is None:
                img = mm.get("image", mm.get("video"))
            if aud is None:
                aud = mm.get("audio")
        else:
            raise TypeError(f"Prompt item must be str or dict, got {type(item).__name__}")

        is_single_aud_pair = (
            isinstance(aud, tuple)
            and len(aud) == 2
            and isinstance(aud[1], (int, np.integer))
            and not isinstance(aud[1], bool)
        )
        norm_aud = (
            coalesce_audio_inputs(aud)
            if (aud is not None and isinstance(aud, (list, tuple)) and not is_single_aud_pair)
            else (decode_audio_input(aud) if aud is not None else None)
        )
        if prompt_txt is None and norm_aud is None:
            raise ValueError("Each generate() item requires a text prompt or non-empty audio input.")

        def _exec_on(sess: Any) -> GenerationOutput:
            chat_sess = self._validate_bound_chat_session(sess, "Engine.generate")
            fe = chat_sess.frontend
            obs_s = fe.observation_stream
            aud_s = fe.audio_stream
            prm_s = fe.prompt_stream
            has_speech = "speech" in chat_sess.live_session.output_streams

            if sp.audio and not has_speech:
                raise ValueError(
                    "Audio output was requested (SamplingParams(audio=True)), but this model checkpoint has no 'speech' output stream."
                )
            frames: List[Any] = []
            if img is not None:
                frames = (
                    [decode_image_input(f) for f in img]
                    if isinstance(img, (list, tuple))
                    else [decode_image_input(img)]
                )
                if frames and obs_s is None:
                    raise ValueError("Visual input was supplied, but this model declares no visual observation stream.")
            if norm_aud is not None and aud_s is None:
                raise ValueError("Audio input was supplied, but this model declares no audio input stream.")
            if prompt_txt is not None and prm_s is None:
                raise ValueError("Text prompt was supplied, but this model declares no text prompt stream.")

            if has_speech and sp.audio is None:
                chat_sess.set_output_enabled("speech", False)
            self.set_session_sampling(
                chat_sess.session_id,
                temperature=sp.temperature,
                top_k=sp.top_k,
                top_p=sp.top_p,
                seed=sp.seed,
            )

            turn_t0 = time.perf_counter()
            stream_kw: Dict[str, Any] = {}
            if frames:
                chat_sess.push_visual_frames(frames)
            if norm_aud is not None and aud_s is not None:
                stream_kw[aud_s] = norm_aud
            return chat_sess.run_turn(prompt_txt, sampling_params=sp, turn_start_t=turn_t0, **stream_kw)

        if session is not None:
            return _exec_on(session)
        with self.session() as fresh_sess:
            return _exec_on(fresh_sess)

    def generate(
        self,
        prompts: Union[str, Mapping[str, Any], Sequence[Union[str, Mapping[str, Any]]]],
        sampling_params: Optional[Union[SamplingParams, Mapping[str, Any]]] = None,
        *,
        max_new_tokens: Optional[int] = None,
        image: Any = None,
        image_data: Any = None,
        video: Any = None,
        audio: Any = None,
        audio_data: Any = None,
        session: Optional[Any] = None,
    ) -> Union[GenerationOutput, List[GenerationOutput]]:
        """Generates completions for single or batched text and multimodal inputs."""
        sp = SamplingParams.coerce(
            sampling_params,
            max_new_tokens=max_new_tokens,
            default_max_tokens=128,
        )
        if session is not None:
            self._validate_bound_chat_session(session, "Engine.generate")
        eff_img = image if image is not None else (image_data if image_data is not None else video)
        eff_aud = audio if audio is not None else audio_data

        if isinstance(prompts, (str, Mapping)):
            return self._run_single_generate_item(
                prompts, sp, media_image=eff_img, media_audio=eff_aud, session=session
            )
        if isinstance(prompts, (bytes, bytearray)) or not isinstance(prompts, Sequence):
            raise TypeError(f"prompts must be str, dict, or sequence; got {type(prompts).__name__}")
        if session is not None and len(prompts) != 1:
            raise ValueError("Passing an explicit stateful `session` to generate() requires a single prompt.")

        is_single_audio_tuple = (
            isinstance(eff_aud, tuple)
            and len(eff_aud) == 2
            and isinstance(eff_aud[1], (int, np.integer))
            and not isinstance(eff_aud[1], bool)
        )
        if isinstance(eff_img, (list, tuple)) and len(eff_img) != len(prompts):
            raise ValueError(
                f"Batch image sequence length ({len(eff_img)}) must match prompts length ({len(prompts)}); "
                "pass multi-frame video per item inside {'prompt': ..., 'multi_modal_data': {'video': [...]}}."
            )
        if isinstance(eff_aud, (list, tuple)) and not is_single_audio_tuple and len(eff_aud) != len(prompts):
            raise ValueError(
                f"Batch audio sequence length ({len(eff_aud)}) must match prompts length ({len(prompts)})."
            )

        results: List[GenerationOutput] = []
        for idx, item in enumerate(prompts):
            item_img = eff_img[idx] if isinstance(eff_img, (list, tuple)) else eff_img
            item_aud = (
                eff_aud[idx]
                if (isinstance(eff_aud, (list, tuple)) and not is_single_audio_tuple)
                else eff_aud
            )
            results.append(
                self._run_single_generate_item(
                    item, sp, media_image=item_img, media_audio=item_aud, session=session
                )
            )
        return results

    def chat(
        self,
        messages: Sequence[Any],
        sampling_params: Optional[Union[SamplingParams, Mapping[str, Any]]] = None,
        *,
        max_new_tokens: Optional[int] = None,
        session: Optional[Any] = None,
    ) -> Union[GenerationOutput, List[GenerationOutput]]:
        """Generates responses from OpenAI-format multimodal chat messages (single conversation or batch)."""
        if isinstance(messages, (str, bytes, bytearray, Mapping)) or not isinstance(messages, Sequence):
            raise TypeError(f"messages must be a list of chat message dicts, got {type(messages).__name__}")
        if not messages:
            raise ValueError("messages must not be empty")
        sp = SamplingParams.coerce(
            sampling_params,
            max_new_tokens=max_new_tokens,
            default_max_tokens=128,
        )

        # Batch of conversations: [[{role, content}, ...], [{role, content}, ...]]
        if isinstance(messages[0], Sequence) and not isinstance(messages[0], (str, bytes, bytearray, Mapping)):
            if session is not None:
                raise ValueError("Passing an explicit stateful `session` to chat() requires a single conversation.")
            return [self.chat(conv, sampling_params=sp) for conv in messages]  # type: ignore[misc]

        if session is not None:
            chat_session_checked = self._validate_bound_chat_session(session, "Engine.chat")
            start_idx, is_cont, new_sigs = resolve_stateful_message_slice(
                chat_session_checked._chat_message_sigs, messages
            )
        else:
            start_idx, is_cont, new_sigs = 0, False, []

        images, audios, prompt_txt, is_tool = parse_openai_messages(
            messages, start_index=start_idx, is_continuation=is_cont
        )
        if not prompt_txt and not audios and not is_tool:
            raise ValueError("Chat turn requires non-empty text or audio input.")

        def _exec_chat(sess: Any) -> GenerationOutput:
            chat_sess = self._validate_bound_chat_session(sess, "Engine.chat")
            fe = chat_sess.frontend
            obs_s = fe.observation_stream
            aud_s = fe.audio_stream
            prm_s = fe.prompt_stream
            has_speech = "speech" in chat_sess.live_session.output_streams

            if sp.audio and not has_speech:
                raise ValueError(
                    "Audio output was requested (SamplingParams(audio=True)), but this model checkpoint has no 'speech' output stream."
                )
            if is_tool:
                if prm_s is None:
                    raise ValueError("Tool response was supplied, but this model declares no prompt stream.")
            else:
                if images and obs_s is None:
                    raise ValueError("Visual input was supplied, but this model declares no visual observation stream.")
                if audios and aud_s is None:
                    raise ValueError("Audio input was supplied, but this model declares no audio input stream.")
                if (prompt_txt or not audios) and prm_s is None:
                    raise ValueError("Text prompt was supplied, but this model declares no text prompt stream.")

            if has_speech and sp.audio is None:
                chat_sess.set_output_enabled("speech", False)
            self.set_session_sampling(
                chat_sess.session_id,
                temperature=sp.temperature,
                top_k=sp.top_k,
                top_p=sp.top_p,
                seed=sp.seed,
            )

            turn_t0 = time.perf_counter()
            if is_tool:
                chat_sess.push_tool_response(prompt_txt)
            else:
                if images:
                    chat_sess.push_visual_frames(images)
                if audios and aud_s is not None:
                    chat_sess.push(aud_s, coalesce_audio_inputs(audios))
                if (prompt_txt or not audios) and prm_s is not None:
                    chat_sess.push(prm_s, prompt_txt)
            if session is not None:
                chat_sess.record_stateful_chat_sigs(new_sigs)
            return chat_sess.run_turn(sampling_params=sp, turn_start_t=turn_t0)

        if session is not None:
            return _exec_chat(session)
        with self.session() as fresh_sess:
            return _exec_chat(fresh_sess)


LLM = Engine


class LiveSession:
    """Stateful full-duplex streaming session handle with playout watermarks and instant barge-in."""

    def __init__(self, engine: Engine, session_id: int) -> None:
        self.engine = engine
        self.session_id = int(session_id)
        self._closed = False
        self.output_streams: List[str] = [
            sh.name for sh in engine.spec.streams if sh.kind == "external_output"
        ]
        self.engine.open_session(self.session_id)
        self.engine.add_session_listener(self.session_id, self)

    @property
    def closed(self) -> bool:
        return self._closed

    def on_engine_session_closed(self) -> None:
        self._closed = True

    def __enter__(self) -> "LiveSession":
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self.engine.close_session(self.session_id)

    def add_lifecycle_listener(self, listener: Any) -> None:
        self.engine.add_session_listener(self.session_id, listener)

    def push(
        self,
        stream: str,
        tensor: Any,
        *,
        num_tokens: int = 1,
        t_obs_ns: Optional[int] = None,
        tile_keys: Sequence[int] = (),
        content_hashes: Sequence[int] = (),
        tile_ttl_ms: float = 0.0,
        dtype: str = "bf16",
    ) -> int:
        return self.engine.push_input(
            self.session_id,
            stream,
            tensor,
            num_tokens=num_tokens,
            t_obs_ns=t_obs_ns,
            tile_keys=tile_keys,
            content_hashes=content_hashes,
            tile_ttl_ms=tile_ttl_ms,
            dtype=dtype,
        )

    def pop(self, stream: str) -> Optional[DeliveredOutput]:
        return self.engine.pop_output(self.session_id, stream)

    def step(
        self,
        max_slices: int = 1,
        *,
        now_ns: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> List[DeliveredOutput]:
        """Advances up to `max_slices` (`<= 2 ms` each) and pops ready external outputs."""
        epoch0 = self.engine.barge_in_epoch(self.session_id)
        delivered: List[DeliveredOutput] = []

        def _collect() -> None:
            for sname in self.output_streams:
                while True:
                    pkt = self.engine.pop_output(self.session_id, sname)
                    if pkt is None:
                        break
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
            ran = self.engine.step_once(now_ns=now_ns, between_slice_hook=eff_hook)
            if self.engine.barge_in_epoch(self.session_id) != epoch0:
                return []
            _collect()
            if not ran:
                break
            if between_slice_hook is not None and not hook_fired and (idx + 1) < n_steps:
                between_slice_hook(-1, idx)
                if self.engine.barge_in_epoch(self.session_id) != epoch0:
                    return []
        return delivered

    def drain(
        self,
        *,
        now_ns: Optional[int] = None,
        between_slice_hook: Optional[Callable[[int, int], None]] = None,
    ) -> List[DeliveredOutput]:
        """Executes ready slices until idle and returns all produced external outputs."""
        epoch0 = self.engine.barge_in_epoch(self.session_id)
        delivered: List[DeliveredOutput] = []
        can_coal = between_slice_hook is None
        while self.engine._step_once_with_hook(
            now_ns=now_ns,
            between_slice_hook=between_slice_hook,
            allow_coalesce=can_coal,
        ):
            if self.engine.barge_in_epoch(self.session_id) != epoch0:
                return []
            for sname in self.output_streams:
                while True:
                    pkt = self.engine.pop_output(self.session_id, sname)
                    if pkt is None:
                        break
                    delivered.append(pkt)
        for sname in self.output_streams:
            while True:
                pkt = self.engine.pop_output(self.session_id, sname)
                if pkt is None:
                    break
                delivered.append(pkt)
        return delivered

    def set_output_enabled(self, stream: str, enabled: bool) -> None:
        self.engine.set_output_enabled(self.session_id, stream, enabled)

    def is_output_enabled(self, stream: str) -> bool:
        return self.engine.is_output_enabled(self.session_id, stream)

    def has_pending_input(self, stream: Optional[str] = None) -> bool:
        return self.engine.has_pending_input(self.session_id, stream)

    def is_stream_committed(self, stream: str) -> bool:
        return self.engine.is_stream_committed(self.session_id, stream)

    def pushed_generation(self, stream: str) -> int:
        return self.engine.pushed_generation(self.session_id, stream)

    def published_generation(self, stream: str) -> int:
        return self.engine.published_generation(self.session_id, stream)

    def committed_generation(self, stream: str) -> int:
        return self.engine.committed_generation(self.session_id, stream)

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

        return self.engine.acknowledge_playout(self.session_id, sname, val_ns)

    def reset_causal_tail(self) -> int:
        """Clears transient causal tail KV pages while keeping hot O(1) spatial tiles intact."""
        return self.engine.reset_session_causal_tail(self.session_id)

    def barge_in(
        self,
        *,
        interrupt_ns: Optional[int] = None,
        **stream_inputs: Any,
    ) -> _C.BargeInRollbackPlan:
        eff_ns = int(interrupt_ns) if interrupt_ns is not None else 0
        plan = self.engine.barge_in(self.session_id, eff_ns)
        for s_name, s_val in stream_inputs.items():
            if s_val is not None:
                self.push(s_name, s_val)
        return plan
