"""NVIDIA CUDA backend with CUDA Graphs, FP8 / INT4 Tensor Core kernels, and paged Split-KV attention."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np
import torch
import torch.nn.functional as F


def _detect_sdpa_enable_gqa() -> bool:
    parts = torch.__version__.split("+", 1)[0].split(".")
    if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
        return (int(parts[0]), int(parts[1])) >= (2, 5)
    return False


_SDPA_HAS_ENABLE_GQA: bool = _detect_sdpa_enable_gqa()

import duplexrt._C as _C
from .base import (
    BackendDevice,
    CausalMetadataSlot,
    KVPoolBuffers,
    MoEExpertsHandle,
    QuantizedLinearHandle,
)


class CudaBackend(BackendDevice):
    """NVIDIA CUDA backend powered by custom CUDA intrinsics, FP8/INT4 kernels, and CUDAGraphs."""

    name = "cuda"
    is_unified_memory = False

    def __init__(self, device_id: int = 0) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA GPU is not available on this host")
        if not getattr(_C, "HAS_CUDA", False):
            raise RuntimeError("duplexrt._C was compiled without CUDA support")
        self.device = torch.device(f"cuda:{device_id}")
        torch.cuda.set_device(self.device)
        major, minor = torch.cuda.get_device_capability(self.device)
        self.sm_version = major * 10 + minor
        if self.sm_version < 80:
            raise RuntimeError(
                f"CudaBackend requires NVIDIA Ampere or newer (SM80+) for native bfloat16 execution; "
                f"detected SM{self.sm_version}"
            )
        self.supports_fp8 = self.sm_version >= 89
        self._graph_mem_pool = torch.cuda.graph_pool_handle()
        self._capture_stream: Optional[torch.cuda.Stream] = None
        self._pinned_i32_h = torch.empty((1,), dtype=torch.int32, device="cpu", pin_memory=True)
        self._pinned_i32_np = self._pinned_i32_h.numpy()
        self._empty_bf16 = torch.empty((0,), dtype=torch.bfloat16, device=self.device)
        self._empty_fp32 = torch.empty((0,), dtype=torch.float32, device=self.device)
        self._one_f32 = torch.ones((1,), dtype=torch.float32, device=self.device)
        self._bg_pace_events: List[Optional[torch.cuda.Event]] = [None, None]
        self._bg_pace_recorded: List[bool] = [False, False]
        self._bg_pace_cursor: int = 0

    @property
    def prefer_eager_paged_prefill(self) -> bool:
        return True

    def _resolve_dtype(self, dtype: str) -> torch.dtype:
        if dtype == "bf16":
            return torch.bfloat16
        if dtype == "fp32":
            return torch.float32
        if dtype == "int32":
            return torch.int32
        if dtype == "int64":
            return torch.int64
        raise ValueError(f"Unsupported dtype: {dtype}")

    def _to_bf16_torch(self, arr: Any) -> torch.Tensor:
        if isinstance(arr, torch.Tensor):
            return arr.to(device=self.device, dtype=torch.bfloat16, non_blocking=True).contiguous()
        if isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
            t = torch.as_tensor(np.ascontiguousarray(arr).view(np.int16)).view(torch.bfloat16)
            return t.to(device=self.device, non_blocking=True).contiguous()
        return torch.as_tensor(arr, dtype=torch.bfloat16, device=self.device).contiguous()

    def to_device(self, arr: Any, dtype: str = "bf16") -> torch.Tensor:
        target = self._resolve_dtype(dtype)
        if isinstance(arr, torch.Tensor):
            return arr.to(device=self.device, dtype=target, non_blocking=True).contiguous()
        if isinstance(arr, np.ndarray) and arr.dtype == np.uint16:
            bf = torch.as_tensor(np.ascontiguousarray(arr).view(np.int16)).view(torch.bfloat16)
            return bf.to(device=self.device, dtype=target, non_blocking=True).contiguous()
        t = torch.as_tensor(arr)
        return t.to(device=self.device, dtype=target, non_blocking=True).contiguous()

    def to_numpy_f32(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().to(dtype=torch.float32, device="cpu").numpy()

    def to_numpy_i32(self, tensor: torch.Tensor) -> np.ndarray:
        return tensor.detach().to(dtype=torch.int32, device="cpu").numpy()

    def scalar_i32(self, tensor: torch.Tensor) -> int:
        src = tensor.detach()
        if src.dtype != torch.int32:
            src = src.to(dtype=torch.int32)
        self._pinned_i32_h.copy_(src.reshape(-1)[:1], non_blocking=True)
        torch.cuda.current_stream(self.device).synchronize()
        return int(self._pinned_i32_np[0])

    def zeros(self, shape: Sequence[int], dtype: str = "bf16") -> torch.Tensor:
        return torch.zeros(tuple(shape), dtype=self._resolve_dtype(dtype), device=self.device)

    def int32_tensor(
        self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None
    ) -> torch.Tensor:
        t = torch.as_tensor(values, dtype=torch.int32, device=self.device).contiguous()
        if shape is not None:
            t = t.reshape(tuple(shape))
        return t

    def int64_tensor(
        self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None
    ) -> torch.Tensor:
        t = torch.as_tensor(values, dtype=torch.int64, device=self.device).contiguous()
        if shape is not None:
            t = t.reshape(tuple(shape))
        return t

    def allocate_metadata_slot(
        self, batch_bucket: int, seq_bucket: int, page_table_capacity: int
    ) -> CausalMetadataSlot:
        q_slots = batch_bucket * seq_bucket

        def _pair(shape: Sequence[int], dt: torch.dtype, fill: Optional[int] = None):
            h = torch.empty(tuple(shape), dtype=dt, device="cpu", pin_memory=True)
            if fill is None:
                h.zero_()
            else:
                h.fill_(fill)
            d = torch.empty(tuple(shape), dtype=dt, device=self.device)
            return h, d, h.numpy()

        ws_h, ws_d, ws_np = _pair((q_slots,), torch.int32, -1)
        tobs_h, tobs_d, tobs_np = _pair((q_slots,), torch.int64)
        pt_h, pt_d, pt_np = _pair((batch_bucket, page_table_capacity), torch.int32, -1)
        sl_h, sl_d, sl_np = _pair((batch_bucket,), torch.int32)
        qv_h, qv_d, qv_np = _pair((batch_bucket,), torch.int32)
        tn_h, tn_d, tn_np = _pair((batch_bucket,), torch.int64)
        tng_h, tng_d, tng_np = _pair((batch_bucket, seq_bucket), torch.int64)
        ksp_h, ksp_d, ksp_np = _pair((q_slots, 2), torch.int32)
        qsp_h, qsp_d, qsp_np = _pair((batch_bucket, seq_bucket, 2), torch.int32)
        krk_h, krk_d, krk_np = _pair((q_slots,), torch.int32)
        qrk_h, qrk_d, qrk_np = _pair((batch_bucket, seq_bucket), torch.int32)
        li_h, li_d, li_np = _pair((batch_bucket,), torch.int32)
        rs_h, rs_d, rs_np = _pair((batch_bucket,), torch.int64)
        rt_h, rt_d, rt_np = _pair((batch_bucket,), torch.float32)

        dev_bufs: Dict[str, Any] = {
            "ws": (ws_h, ws_d),
            "tobs": (tobs_h, tobs_d),
            "pt": (pt_h, pt_d),
            "sl": (sl_h, sl_d),
            "qv": (qv_h, qv_d),
            "tn": (tn_h, tn_d),
            "tng": (tng_h, tng_d),
            "ksp": (ksp_h, ksp_d),
            "qsp": (qsp_h, qsp_d),
            "krk": (krk_h, krk_d),
            "qrk": (qrk_h, qrk_d),
            "li": (li_h, li_d),
            "rs": (rs_h, rs_d),
            "rt": (rt_h, rt_d),
            "event": None,
        }
        return CausalMetadataSlot(
            batch_bucket=batch_bucket,
            seq_bucket=seq_bucket,
            page_table_capacity=page_table_capacity,
            write_slots_np=ws_np,
            token_t_obs_ns_np=tobs_np,
            page_table_np=pt_np,
            seq_lens_np=sl_np,
            q_valid_lens_np=qv_np,
            t_now_ns_np=tn_np,
            t_now_grid_np=tng_np,
            k_spatial_np=ksp_np,
            q_spatial_np=qsp_np,
            k_ranks_np=krk_np,
            q_ranks_np=qrk_np,
            last_idx_np=li_np,
            rng_seeds_np=rs_np,
            rng_temps_np=rt_np,
            device_buffers=dev_bufs,
        )

    def wait_metadata_slot(self, slot: CausalMetadataSlot) -> None:
        db = slot.device_buffers
        if db is not None and db.get("event") is not None:
            db["event"].synchronize()

    def upload_causal_metadata(
        self,
        slot: CausalMetadataSlot,
        *,
        grid_time: bool = False,
        include_spatial: bool = False,
        include_ranks: bool = False,
        include_last_idx: bool = False,
        include_rng: bool = False,
        include_rng_temps: bool = False,
    ) -> Tuple[Any, ...]:
        db = slot.device_buffers
        if db is None:
            return super().upload_causal_metadata(
                slot,
                grid_time=grid_time,
                include_spatial=include_spatial,
                include_ranks=include_ranks,
                include_last_idx=include_last_idx,
                include_rng=include_rng,
                include_rng_temps=include_rng_temps,
            )

        b_bkt = slot.batch_bucket
        eff_seq = slot.active_seq_len if slot.active_seq_len > 0 else slot.seq_bucket
        eff_pt = slot.active_page_limit if slot.active_page_limit > 0 else slot.page_table_capacity
        q_n = b_bkt * eff_seq

        def _up_full(key: str) -> torch.Tensor:
            h_t, d_t = db[key]
            d_t.copy_(h_t, non_blocking=True)
            return d_t

        def _up_q1d(key: str) -> torch.Tensor:
            h_t, d_t = db[key]
            if eff_seq < slot.seq_bucket:
                d_s = d_t[:q_n]
                d_s.copy_(h_t[:q_n], non_blocking=True)
                return d_s
            d_t.copy_(h_t, non_blocking=True)
            return d_t

        def _up_q2d(key: str) -> torch.Tensor:
            h_t, d_t = db[key]
            if eff_seq < slot.seq_bucket:
                d_s = d_t[:, :eff_seq]
                d_s.copy_(h_t[:, :eff_seq], non_blocking=True)
                return d_s
            d_t.copy_(h_t, non_blocking=True)
            return d_t

        def _up_pt() -> torch.Tensor:
            h_t, d_t = db["pt"]
            if eff_pt < slot.page_table_capacity:
                d_s = d_t[:, :eff_pt]
                d_s.copy_(h_t[:, :eff_pt], non_blocking=True)
                return d_s
            d_t.copy_(h_t, non_blocking=True)
            return d_t

        out: List[Any] = [
            _up_q1d("ws"),
            _up_q1d("tobs"),
            _up_pt(),
            _up_full("sl"),
            _up_full("qv"),
            _up_q2d("tng") if grid_time else _up_full("tn"),
        ]
        if include_spatial:
            out.append(_up_q1d("ksp"))
            out.append(_up_q2d("qsp"))
        if include_ranks:
            out.append(_up_q1d("krk"))
            out.append(_up_q2d("qrk"))
        if include_last_idx:
            out.append(_up_full("li"))
        if include_rng:
            out.append(_up_full("rs"))
        if include_rng_temps:
            out.append(_up_full("rt"))
        ev = db.get("event")
        if ev is None:
            with torch.cuda.device(self.device):
                ev = torch.cuda.Event()
            db["event"] = ev
        ev.record(torch.cuda.current_stream(self.device))
        return tuple(out)

    def bind_current_thread(self) -> None:
        torch.cuda.set_device(self.device)

    def materialize_state_tree(self, root: Any) -> None:
        _ = root
        torch.cuda.synchronize(self.device)

    def synchronize(self) -> None:
        torch.cuda.synchronize(self.device)
        self.reset_background_slice_pacing()

    def reset_background_slice_pacing(self) -> None:
        self._bg_pace_recorded[0] = False
        self._bg_pace_recorded[1] = False
        self._bg_pace_cursor = 0

    def pace_background_slice(self, urgent_sync: bool) -> None:
        if urgent_sync:
            self.synchronize()
            return
        cur = self._bg_pace_cursor
        prev = 1 - cur
        if self._bg_pace_recorded[prev]:
            ev_prev = self._bg_pace_events[prev]
            if ev_prev is not None:
                ev_prev.synchronize()
            self._bg_pace_recorded[prev] = False
        ev_cur = self._bg_pace_events[cur]
        if ev_cur is None:
            with torch.cuda.device(self.device):
                ev_cur = torch.cuda.Event()
            self._bg_pace_events[cur] = ev_cur
        ev_cur.record(torch.cuda.current_stream(self.device))
        self._bg_pace_recorded[cur] = True
        self._bg_pace_cursor = prev

    def allocated_bytes(self) -> int:
        return int(torch.cuda.memory_allocated(self.device))

    def peak_allocated_bytes(self) -> int:
        return int(torch.cuda.max_memory_allocated(self.device))

    def reset_peak_memory(self) -> None:
        torch.cuda.reset_peak_memory_stats(self.device)

    def reclaim_memory(self) -> None:
        import gc

        torch.cuda.synchronize(self.device)
        gc.collect()
        torch.cuda.empty_cache()

    def allocate_kv_pool(
        self,
        num_layers: int,
        max_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bf16",
        initial_pages: Optional[int] = None,
    ) -> KVPoolBuffers:
        alloc_pages = (
            max_pages
            if initial_pages is None
            else max(1, min(max_pages, int(initial_pages)))
        )
        total_slots = alloc_pages * page_size
        dt = self._resolve_dtype(dtype)
        k_layers = [
            torch.zeros((total_slots, num_kv_heads, head_dim), dtype=dt, device=self.device)
            for _ in range(num_layers)
        ]
        v_layers = [
            torch.zeros((total_slots, num_kv_heads, head_dim), dtype=dt, device=self.device)
            for _ in range(num_layers)
        ]
        pool_t = torch.zeros((total_slots,), dtype=torch.int64, device=self.device)
        pool_r = torch.zeros((total_slots,), dtype=torch.int32, device=self.device)
        return KVPoolBuffers(
            num_layers=num_layers,
            max_pages=max_pages,
            page_size=page_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            k_layers=k_layers,
            v_layers=v_layers,
            pool_t_obs_ns=pool_t,
            pool_causal_rank=pool_r,
            allocated_pages=alloc_pages,
        )

    def ensure_kv_pool_capacity(self, kv_pool: KVPoolBuffers, required_pages: int) -> bool:
        req = int(required_pages)
        if req <= kv_pool.allocated_pages:
            return False
        if req > kv_pool.max_pages:
            raise RuntimeError(
                f"Requested KV physical pages ({req}) exceeds arena max_pages ({kv_pool.max_pages})"
            )
        new_pages = max(1, kv_pool.allocated_pages)
        while new_pages < req and new_pages < kv_pool.max_pages:
            new_pages <<= 1
        new_pages = max(req, min(kv_pool.max_pages, new_pages))

        old_slots = kv_pool.allocated_pages * kv_pool.page_size
        new_slots = new_pages * kv_pool.page_size
        grow_slots = new_slots - old_slots
        n_h, h_d = kv_pool.num_kv_heads, kv_pool.head_dim

        for i in range(len(kv_pool.k_layers)):
            kl = kv_pool.k_layers[i]
            kv_pool.k_layers[i] = torch.cat(
                (kl, torch.zeros((grow_slots, n_h, h_d), dtype=kl.dtype, device=self.device)),
                dim=0,
            )
            del kl
            vl = kv_pool.v_layers[i]
            kv_pool.v_layers[i] = torch.cat(
                (vl, torch.zeros((grow_slots, n_h, h_d), dtype=vl.dtype, device=self.device)),
                dim=0,
            )
            del vl
        kv_pool.pool_t_obs_ns = torch.cat(
            (
                kv_pool.pool_t_obs_ns,
                torch.zeros((grow_slots,), dtype=torch.int64, device=self.device),
            ),
            dim=0,
        )
        if kv_pool.pool_causal_rank is not None:
            kv_pool.pool_causal_rank = torch.cat(
                (
                    kv_pool.pool_causal_rank,
                    torch.zeros((grow_slots,), dtype=torch.int32, device=self.device),
                ),
                dim=0,
            )
        kv_pool.allocated_pages = new_pages
        kv_pool.storage_version += 1
        return True

    def set_pool_t_obs_ns(
        self,
        kv_pool: KVPoolBuffers,
        phys_slots: Sequence[int] | np.ndarray,
        values_ns: int | Sequence[int] | np.ndarray,
    ) -> None:
        slots_arr = np.asarray(phys_slots, dtype=np.int64).reshape(-1)
        if slots_arr.size == 0:
            return
        max_slot = int(slots_arr.max())
        if max_slot >= kv_pool.allocated_pages * kv_pool.page_size:
            self.ensure_kv_pool_capacity(kv_pool, (max_slot // kv_pool.page_size) + 1)
        slots_t = torch.from_numpy(slots_arr).to(device=self.device)
        if isinstance(values_ns, (int, np.integer)):
            kv_pool.pool_t_obs_ns[slots_t] = int(values_ns)
        else:
            vals_t = torch.from_numpy(
                np.asarray(values_ns, dtype=np.int64).reshape(-1)
            ).to(device=self.device)
            kv_pool.pool_t_obs_ns[slots_t] = vals_t

    def allocate_recurrent_pool(self, max_slots: int, slot_shape: Sequence[int]) -> torch.Tensor:
        return torch.zeros((max_slots, *slot_shape), dtype=torch.float32, device=self.device)

    def apply_slot_copies(
        self, pool: torch.Tensor, src_slots: Sequence[int], dst_slots: Sequence[int]
    ) -> None:
        if not dst_slots:
            return
        src_t = torch.tensor(list(src_slots), dtype=torch.int32, device=self.device)
        dst_t = torch.tensor(list(dst_slots), dtype=torch.int32, device=self.device)
        _C.cuda.copy_or_zero_slots(pool, src_t, dst_t)

    def write_paged_kv(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        k_in: torch.Tensor,
        v_in: torch.Tensor,
        write_slots: torch.Tensor,
        token_t_obs_ns: torch.Tensor,
        spatial_coords: Optional[torch.Tensor] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        causal_ranks: Optional[torch.Tensor] = None,
    ) -> None:
        sp = (
            spatial_coords.to(device=self.device, dtype=torch.int32).contiguous()
            if spatial_coords is not None
            else torch.empty((0, 2), dtype=torch.int32, device=self.device)
        )
        rk = (
            causal_ranks.to(device=self.device, dtype=torch.int32).contiguous()
            if causal_ranks is not None
            else torch.empty((0,), dtype=torch.int32, device=self.device)
        )
        pool_rk = (
            kv_pool.pool_causal_rank
            if kv_pool.pool_causal_rank is not None
            else torch.empty((0,), dtype=torch.int32, device=self.device)
        )
        _C.cuda.write_paged_kv(
            k_in.contiguous(),
            v_in.contiguous(),
            write_slots.contiguous(),
            token_t_obs_ns.contiguous(),
            sp,
            rk,
            kv_pool.k_layers[layer_idx],
            kv_pool.v_layers[layer_idx],
            kv_pool.pool_t_obs_ns,
            pool_rk,
            int(rope_sections[0]),
            int(rope_sections[1]),
            int(rope_sections[2]),
            float(rope_base),
            bool(rope_half_split),
            int(rope_interleaved),
        )

    def paged_temporal_attention(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        q: torch.Tensor,
        page_table: torch.Tensor,
        seq_lens: torch.Tensor,
        t_now_ns: torch.Tensor,
        q_valid_lens: Optional[torch.Tensor] = None,
        q_spatial_coords: Optional[torch.Tensor] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        time_scale_hz: float = 10.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        causal_tail: bool = True,
        q_causal_ranks: Optional[torch.Tensor] = None,
        rope_temporal_all_axes: bool = False,
    ) -> torch.Tensor:
        if q_valid_lens is None:
            q_valid_lens = torch.full(
                (q.size(0),), q.size(1), dtype=torch.int32, device=self.device
            )
        t_pairs, h_pairs, w_pairs = (
            int(rope_sections[0]),
            int(rope_sections[1]),
            int(rope_sections[2]),
        )
        t_flat = t_now_ns.reshape(-1).contiguous()
        q_sp = (
            q_spatial_coords.to(device=self.device, dtype=torch.int32).contiguous()
            if q_spatial_coords is not None
            else torch.empty((0,), dtype=torch.int32, device=self.device)
        )
        q_rk = (
            q_causal_ranks.to(device=self.device, dtype=torch.int32).contiguous()
            if q_causal_ranks is not None
            else torch.empty((0,), dtype=torch.int32, device=self.device)
        )
        pool_rk = (
            kv_pool.pool_causal_rank
            if kv_pool.pool_causal_rank is not None
            else torch.empty((0,), dtype=torch.int32, device=self.device)
        )
        return _C.cuda.paged_temporal_attention(
            q.contiguous(),
            kv_pool.k_layers[layer_idx],
            kv_pool.v_layers[layer_idx],
            kv_pool.pool_t_obs_ns,
            pool_rk,
            page_table.contiguous(),
            seq_lens.contiguous(),
            q_valid_lens.contiguous(),
            t_flat,
            q_sp,
            q_rk,
            int(kv_pool.page_size),
            t_pairs,
            h_pairs,
            w_pairs,
            float(rope_base),
            float(time_scale_hz),
            bool(rope_half_split),
            bool(causal_tail),
            int(rope_interleaved),
            bool(rope_temporal_all_axes),
        )

    def recurrent_chunk_scan(
        self,
        state_pool: torch.Tensor,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        decay: torch.Tensor,
        beta: torch.Tensor,
        slot_ids: torch.Tensor,
        valid_lens: torch.Tensor,
        *,
        l2norm_q: bool = False,
    ) -> torch.Tensor:
        return _C.cuda.recurrent_chunk_scan(
            q.contiguous(),
            k.contiguous(),
            v.contiguous(),
            decay.contiguous(),
            beta.contiguous(),
            state_pool,
            slot_ids.contiguous(),
            valid_lens.contiguous(),
            bool(l2norm_q),
        )

    def streaming_causal_conv1d(
        self,
        conv_state_pool: torch.Tensor,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor,
        slot_ids: torch.Tensor,
        valid_lens: torch.Tensor,
        apply_silu: bool = True,
    ) -> torch.Tensor:
        return _C.cuda.streaming_causal_conv1d(
            x.contiguous(),
            weight.contiguous(),
            bias.contiguous(),
            conv_state_pool,
            slot_ids.contiguous(),
            valid_lens.contiguous(),
            bool(apply_silu),
        )

    def _slice_to_device_bf16(self, arr: Any, s0: int, s1: int) -> torch.Tensor:
        sub = arr[s0:s1]
        if isinstance(sub, torch.Tensor):
            return sub.to(device=self.device, dtype=torch.bfloat16, non_blocking=True)
        sub_np = np.ascontiguousarray(sub)
        if sub_np.dtype == np.uint16:
            t = torch.as_tensor(sub_np.view(np.int16)).view(torch.bfloat16)
            return t.to(device=self.device)
        return torch.as_tensor(sub_np).to(device=self.device, dtype=torch.bfloat16)

    def _slice_to_device_f32(self, arr: Any, s0: int, s1: int) -> torch.Tensor:
        sub = arr[s0:s1]
        if isinstance(sub, torch.Tensor):
            return sub.to(device=self.device, dtype=torch.float32, non_blocking=True)
        sub_np = np.ascontiguousarray(sub)
        if sub_np.dtype == np.uint16:
            t = torch.as_tensor(sub_np.view(np.int16)).view(torch.bfloat16)
            return t.to(device=self.device, dtype=torch.float32)
        return torch.as_tensor(sub_np).to(device=self.device, dtype=torch.float32)

    def prepare_linear_weight(
        self,
        weight_f32: np.ndarray,
        bias_f32: Optional[np.ndarray] = None,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> QuantizedLinearHandle:
        out_features, in_features = int(weight_f32.shape[0]), int(weight_f32.shape[1])
        b_dev = self._to_bf16_torch(bias_f32) if bias_f32 is not None else None
        row_chunk = 4096

        if precision == "int4":
            gs = group_size if (in_features % group_size == 0) else 32
            if in_features % gs != 0 or in_features % 2 != 0:
                raise ValueError(f"in_features ({in_features}) must divide group_size ({gs}) and 2")
            num_groups = in_features // gs
            z_cols = (num_groups + 1) // 2
            qw_dev = torch.empty(
                (out_features, in_features // 2), dtype=torch.uint8, device=self.device
            )
            sc_dev = torch.empty(
                (out_features, num_groups), dtype=torch.bfloat16, device=self.device
            )
            zr_dev = torch.empty((out_features, z_cols), dtype=torch.uint8, device=self.device)
            for r0 in range(0, out_features, row_chunk):
                r1 = min(out_features, r0 + row_chunk)
                rows = r1 - r0
                w_g = self._slice_to_device_f32(weight_f32, r0, r1).reshape(rows, num_groups, gs)
                w_min = w_g.amin(dim=-1)
                w_max = w_g.amax(dim=-1)
                sc_f = torch.clamp((w_max - w_min) * (1.0 / 15.0), min=1e-7)
                zr_f = torch.clamp(torch.round(-w_min / sc_f), 0.0, 15.0)
                q_u8 = (
                    torch.clamp(
                        torch.round(w_g / sc_f.unsqueeze(-1) + zr_f.unsqueeze(-1)), 0.0, 15.0
                    )
                    .to(torch.uint8)
                    .reshape(rows, in_features)
                )
                qw_dev[r0:r1].copy_(q_u8[:, 0::2] | (q_u8[:, 1::2] << 4))
                sc_dev[r0:r1].copy_(sc_f.to(torch.bfloat16))
                zr_dev[r0:r1].copy_(self._pack_u4_zeros_last_dim(zr_f.to(torch.uint8)))
            payload = ("int4", qw_dev, sc_dev, zr_dev, gs)

        elif precision == "fp8":
            if not self.supports_fp8:
                raise ValueError(
                    f"FP8 precision requires NVIDIA Ada, Hopper, or Blackwell (SM89+); "
                    f"detected SM{self.sm_version}"
                )
            if (in_features % 16 != 0) or (out_features % 16 != 0):
                raise ValueError("FP8 dimensions must be divisible by 16")
            w_fp8 = torch.empty(
                (out_features, in_features), dtype=torch.float8_e4m3fn, device=self.device
            )
            w_scale = torch.empty((out_features,), dtype=torch.float32, device=self.device)
            for r0 in range(0, out_features, row_chunk):
                r1 = min(out_features, r0 + row_chunk)
                w_c = self._slice_to_device_f32(weight_f32, r0, r1)
                sc = torch.clamp(w_c.abs().amax(dim=-1), min=1e-8) * (1.0 / 448.0)
                w_scale[r0:r1].copy_(sc)
                w_fp8[r0:r1].copy_(
                    (w_c / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                )
            w_u8 = w_fp8.view(torch.uint8)
            payload = ("fp8", w_u8, w_fp8, w_fp8.t(), w_scale)

        elif precision == "int8":
            w_i8 = torch.empty((out_features, in_features), dtype=torch.int8, device=self.device)
            w_sc = torch.empty((out_features, 1), dtype=torch.bfloat16, device=self.device)
            for r0 in range(0, out_features, row_chunk):
                r1 = min(out_features, r0 + row_chunk)
                w_c = self._slice_to_device_f32(weight_f32, r0, r1)
                sc = torch.clamp(w_c.abs().amax(dim=-1, keepdim=True), min=1e-8) * (1.0 / 127.0)
                w_i8[r0:r1].copy_(torch.clamp(torch.round(w_c / sc), -127.0, 127.0).to(torch.int8))
                w_sc[r0:r1].copy_(sc.to(torch.bfloat16))
            payload = ("int8", w_i8, w_sc, None, in_features)

        elif precision == "bf16":
            w_dev = torch.empty(
                (out_features, in_features), dtype=torch.bfloat16, device=self.device
            )
            for r0 in range(0, out_features, row_chunk * 2):
                r1 = min(out_features, r0 + row_chunk * 2)
                w_dev[r0:r1].copy_(self._slice_to_device_bf16(weight_f32, r0, r1))
            payload = ("bf16", w_dev)

        else:
            raise ValueError(
                f"Unsupported CUDA precision '{precision}'; supported: 'bf16', 'int8', 'int4', 'fp8'"
            )

        return QuantizedLinearHandle(
            in_features=in_features,
            out_features=out_features,
            precision=precision,
            payload=payload,
            bias=b_dev,
        )

    @staticmethod
    def _pack_u4_zeros_last_dim(zr_u8: torch.Tensor) -> torch.Tensor:
        ng = int(zr_u8.shape[-1])
        if (ng & 1) != 0:
            zr_u8 = F.pad(zr_u8, (0, 1), value=0)
        lo = zr_u8[..., 0::2] & 0x0F
        hi = (zr_u8[..., 1::2] & 0x0F) << 4
        return (lo | hi).contiguous()

    def _encode_int4_zeros_np(self, zr_np: np.ndarray, leading_and_groups: Tuple[int, ...]) -> torch.Tensor:
        if zr_np.dtype.kind in ("i", "u") and zr_np.dtype != np.uint16:
            if bool(np.all((zr_np >= 0) & (zr_np <= 15))):
                z_u8 = torch.as_tensor(
                    np.ascontiguousarray(zr_np.astype(np.uint8, copy=False)),
                    dtype=torch.uint8,
                    device=self.device,
                ).reshape(leading_and_groups)
                return self._pack_u4_zeros_last_dim(z_u8)
        zr_f32 = self._coerce_scale_np_f32(zr_np)
        zr_rnd = np.rint(zr_f32)
        if bool(np.all((zr_rnd >= 0.0) & (zr_rnd <= 15.0) & (np.abs(zr_f32 - zr_rnd) <= 1e-4))):
            z_u8 = torch.as_tensor(
                np.ascontiguousarray(zr_rnd.astype(np.uint8)),
                dtype=torch.uint8,
                device=self.device,
            ).reshape(leading_and_groups)
            return self._pack_u4_zeros_last_dim(z_u8)
        return self._to_bf16_torch(zr_f32).reshape(leading_and_groups).contiguous()

    def _unpack_cuda_int4(
        self,
        qweight: np.ndarray,
        scales: np.ndarray,
        qbiases: Optional[np.ndarray],
        qzeros: Optional[np.ndarray],
        in_features: int,
        expected_leading: Tuple[int, ...],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        if scales.dtype == np.uint8 and qbiases is None and qzeros is None:
            raise ValueError("MXFP4 E8M0 pre-quantized checkpoints require MetalBackend")
        if scales.dtype != np.uint16 and scales.dtype.kind != "f":
            raise ValueError(f"Expected floating-point scales for INT4, got dtype={scales.dtype}")
        qw_c = np.ascontiguousarray(qweight)
        if qw_c.dtype not in (np.uint8, np.int8, np.uint32, np.int32):
            raise ValueError(f"Unsupported CUDA INT4 weight dtype: {qw_c.dtype}")
        sc_arr = scales
        bi_arr = qbiases
        zr_arr = qzeros
        if tuple(int(s) for s in sc_arr.shape) == expected_leading:
            sc_arr = sc_arr[..., None]
            if bi_arr is not None and tuple(int(s) for s in bi_arr.shape) == expected_leading:
                bi_arr = bi_arr[..., None]
            if zr_arr is not None and tuple(int(s) for s in zr_arr.shape) == expected_leading:
                zr_arr = zr_arr[..., None]
        if tuple(int(s) for s in qw_c.shape[:-1]) != expected_leading or tuple(
            int(s) for s in sc_arr.shape[:-1]
        ) != expected_leading:
            raise ValueError(
                f"Pre-quantized leading shape mismatch: expected {expected_leading}, "
                f"got qweight={qw_c.shape}, scales={scales.shape}"
            )
        if bi_arr is not None and bi_arr.shape != sc_arr.shape:
            raise ValueError(f"Pre-quantized biases shape {qbiases.shape} != scales {scales.shape}")
        if zr_arr is not None and zr_arr.shape != sc_arr.shape:
            raise ValueError(f"Pre-quantized zeros shape {qzeros.shape} != scales {scales.shape}")
        row_bits = int(qw_c.shape[-1]) * int(qw_c.dtype.itemsize) * 8
        bits = row_bits // in_features
        num_groups = int(sc_arr.shape[-1])
        if bits != 4 or bits * in_features != row_bits or num_groups <= 0 or (in_features % num_groups) != 0:
            raise ValueError(
                f"Expected 4-bit groupwise pre-quantized tensor for in_features={in_features}, "
                f"got qweight={qweight.shape} ({qweight.dtype}), scales={scales.shape}"
            )
        gs = in_features // num_groups
        if (gs % 2) != 0:
            raise ValueError(f"CUDA INT4 group_size must be even, got {gs}")
        qw_u8 = qw_c.view(np.uint8)
        qw_dev = torch.as_tensor(qw_u8, dtype=torch.uint8, device=self.device).contiguous()
        sc_dev = self._to_bf16_torch(sc_arr).contiguous()
        full_grp_shape = (*expected_leading, num_groups)
        if zr_arr is not None:
            zr_dev = self._encode_int4_zeros_np(zr_arr, full_grp_shape)
        elif bi_arr is not None:
            sc_f32 = self._coerce_scale_np_f32(sc_arr)
            bi_f32 = self._coerce_scale_np_f32(bi_arr)
            zr_np = np.where(sc_f32 != 0.0, -bi_f32 / sc_f32, 0.0).astype(np.float32)
            zr_dev = self._encode_int4_zeros_np(zr_np, full_grp_shape)
        else:
            zr_u8 = torch.full(full_grp_shape, 8, dtype=torch.uint8, device=self.device)
            zr_dev = self._pack_u4_zeros_last_dim(zr_u8)
        return qw_dev, sc_dev, zr_dev, gs

    @staticmethod
    def _coerce_scale_np_f32(arr: np.ndarray) -> np.ndarray:
        if arr.dtype == np.uint16:
            return ((arr.astype(np.uint32) << np.uint32(16)).view(np.float32)).copy()
        return arr.astype(np.float32, copy=False)

    def _unpack_cuda_int8(
        self,
        qw_c: np.ndarray,
        scales: np.ndarray,
        qbiases: Optional[np.ndarray],
        qzeros: Optional[np.ndarray],
        in_features: int,
        expected_leading: Tuple[int, ...],
    ) -> Tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor], int]:
        if scales.dtype != np.uint16 and scales.dtype.kind != "f":
            raise ValueError(f"Expected floating-point scales for INT8, got dtype={scales.dtype}")
        if qw_c.dtype in (np.uint32, np.int32):
            qw_c = np.ascontiguousarray(qw_c).view(np.uint8)
        if qw_c.dtype not in (np.int8, np.uint8):
            raise ValueError(f"Unsupported CUDA INT8 weight dtype: {qw_c.dtype}")
        sc_np = self._coerce_scale_np_f32(scales)
        bi_np = self._coerce_scale_np_f32(qbiases) if qbiases is not None else None
        zr_np = self._coerce_scale_np_f32(qzeros) if qzeros is not None else None
        if tuple(int(s) for s in sc_np.shape) == expected_leading:
            sc_np = sc_np[..., None]
            if bi_np is not None and tuple(int(s) for s in bi_np.shape) == expected_leading:
                bi_np = bi_np[..., None]
            if zr_np is not None and tuple(int(s) for s in zr_np.shape) == expected_leading:
                zr_np = zr_np[..., None]
        if tuple(int(s) for s in qw_c.shape[:-1]) != expected_leading or tuple(
            int(s) for s in sc_np.shape[:-1]
        ) != expected_leading:
            raise ValueError(
                f"INT8 pre-quantized leading shape mismatch: expected {expected_leading}, "
                f"got qweight={qw_c.shape}, scales={scales.shape}"
            )
        if bi_np is not None and bi_np.shape != sc_np.shape:
            raise ValueError(f"INT8 biases shape {qbiases.shape} != scales {scales.shape}")
        if zr_np is not None and zr_np.shape != sc_np.shape:
            raise ValueError(f"INT8 zeros shape {qzeros.shape} != scales {scales.shape}")
        num_groups = int(sc_np.shape[-1])
        if int(qw_c.shape[-1]) != in_features or num_groups <= 0 or (in_features % num_groups) != 0:
            raise ValueError(
                f"INT8 group mismatch for in_features={in_features}: qweight={qw_c.shape}, scales={scales.shape}"
            )
        gs = in_features // num_groups
        if qw_c.dtype == np.uint8 and bi_np is None and zr_np is None:
            # Offset-binary unsigned uint8 [0, 255] with zero-point 128 -> signed int8 [-128, 127]
            qw_i8_np = (qw_c ^ np.uint8(0x80)).view(np.int8)
            qw_dev = torch.as_tensor(np.ascontiguousarray(qw_i8_np), dtype=torch.int8, device=self.device)
            bi_dev = None
        elif qw_c.dtype == np.int8 and bi_np is None and zr_np is None:
            qw_dev = torch.as_tensor(qw_c, dtype=torch.int8, device=self.device).contiguous()
            bi_dev = None
        else:
            dt_t = torch.uint8 if qw_c.dtype == np.uint8 else torch.int8
            qw_dev = torch.as_tensor(qw_c, dtype=dt_t, device=self.device).contiguous()
            eff_bi = bi_np if bi_np is not None else (
                -zr_np * sc_np if zr_np is not None else (-128.0 * sc_np if qw_c.dtype == np.uint8 else np.zeros_like(sc_np))
            )
            bi_dev = torch.as_tensor(np.ascontiguousarray(eff_bi), dtype=torch.bfloat16, device=self.device)
        sc_dev = torch.as_tensor(np.ascontiguousarray(sc_np), dtype=torch.bfloat16, device=self.device)
        return qw_dev, sc_dev, bi_dev, gs

    def prepare_prequantized_linear(
        self,
        qweight: np.ndarray,
        scales: np.ndarray,
        *,
        in_features: int,
        out_features: int,
        qbiases: Optional[np.ndarray] = None,
        qzeros: Optional[np.ndarray] = None,
        bias_f32: Optional[np.ndarray] = None,
    ) -> QuantizedLinearHandle:
        b_dev = self._to_bf16_torch(bias_f32) if bias_f32 is not None else None
        qw_c = np.ascontiguousarray(qweight)
        if qw_c.ndim != 2 or int(qw_c.shape[0]) != out_features:
            raise ValueError(
                f"Pre-quantized linear out_features mismatch: expected 2D ({out_features}, ...), got {qw_c.shape}"
            )

        if qw_c.dtype.names == ("fp8_e4m3",):
            if scales.dtype != np.uint16 and scales.dtype.kind != "f":
                raise ValueError(f"Expected floating-point FP8 scales, got dtype={scales.dtype}")
            if int(qw_c.shape[-1]) != in_features:
                raise ValueError(
                    f"FP8 linear in_features mismatch: expected {in_features}, got {qw_c.shape}"
                )
            sc_f32 = self._coerce_scale_np_f32(scales)
            raw_u8 = np.ascontiguousarray(qw_c.view(np.uint8))
            if (
                self.supports_fp8
                and (sc_f32.size == 1 or sc_f32.shape in ((out_features,), (out_features, 1)))
                and (in_features % 16 == 0)
                and (out_features % 16 == 0)
            ):
                w_u8 = torch.as_tensor(raw_u8, dtype=torch.uint8, device=self.device).contiguous()
                w_fp8 = w_u8.view(torch.float8_e4m3fn)
                sc_row = np.broadcast_to(sc_f32.reshape(-1), (out_features,)).copy()
                w_sc = torch.as_tensor(sc_row, dtype=torch.float32, device=self.device).contiguous()
                return QuantizedLinearHandle(
                    in_features=in_features,
                    out_features=out_features,
                    precision="fp8",
                    payload=("fp8", w_u8, w_fp8, w_fp8.t(), w_sc),
                    bias=b_dev,
                )
            from ..checkpoints import decode_fp8_e4m3_to_f32

            w_f32 = decode_fp8_e4m3_to_f32(raw_u8)
            if sc_f32.size == 1:
                w_f32 = w_f32 * float(sc_f32.reshape(-1)[0])
            elif sc_f32.shape == (out_features,):
                w_f32 = w_f32 * sc_f32[:, None]
            elif (
                sc_f32.ndim == 2
                and sc_f32.shape[0] == out_features
                and sc_f32.shape[1] > 0
                and (in_features % sc_f32.shape[1] == 0)
            ):
                ng = int(sc_f32.shape[1])
                w_f32 = (w_f32.reshape(out_features, ng, in_features // ng) * sc_f32[:, :, None]).reshape(
                    out_features, in_features
                )
            else:
                raise ValueError(f"Unsupported FP8 linear scale shape {scales.shape} for {qw_c.shape}")
            return QuantizedLinearHandle(
                in_features=in_features,
                out_features=out_features,
                precision="bf16",
                payload=("bf16", self._to_bf16_torch(w_f32)),
                bias=b_dev,
            )

        row_bits = int(qw_c.shape[-1]) * int(qw_c.dtype.itemsize) * 8
        bits = row_bits // in_features
        if bits == 4:
            qw_dev, sc_dev, zr_dev, gs = self._unpack_cuda_int4(
                qw_c, scales, qbiases, qzeros, in_features, (out_features,)
            )
            return QuantizedLinearHandle(
                in_features=in_features,
                out_features=out_features,
                precision="int4",
                payload=("int4", qw_dev, sc_dev, zr_dev, gs),
                bias=b_dev,
            )
        if bits == 8 and bits * in_features == row_bits and qw_c.dtype in (np.int8, np.uint8, np.uint32, np.int32):
            qw_i8, sc_dev, bi_dev, gs = self._unpack_cuda_int8(
                qw_c, scales, qbiases, qzeros, in_features, (out_features,)
            )
            return QuantizedLinearHandle(
                in_features=in_features,
                out_features=out_features,
                precision="int8",
                payload=("int8", qw_i8, sc_dev, bi_dev, gs),
                bias=b_dev,
            )
        raise ValueError(
            f"Unsupported CUDA pre-quantized linear format: bits={bits}, dtype={qw_c.dtype}"
        )

    @staticmethod
    def _dequant_cuda_int8_2d(
        w_q: torch.Tensor,
        w_sc: torch.Tensor,
        w_bi: Optional[torch.Tensor],
        gs: int,
        out_dtype: torch.dtype,
    ) -> torch.Tensor:
        rows, cols = int(w_q.shape[0]), int(w_q.shape[1])
        ng = int(w_sc.shape[-1])
        if ng == 1:
            out = w_q.to(out_dtype) * w_sc.to(out_dtype)
            if w_bi is not None:
                out = out + w_bi.to(out_dtype)
            return out
        qg = w_q.reshape(rows, ng, gs).to(out_dtype) * w_sc.to(out_dtype).unsqueeze(-1)
        if w_bi is not None:
            qg = qg + w_bi.to(out_dtype).unsqueeze(-1)
        return qg.reshape(rows, cols)

    def quantized_linear(self, x: torch.Tensor, handle: QuantizedLinearHandle) -> torch.Tensor:
        tag = handle.payload[0]
        orig_shape = x.shape
        K = orig_shape[-1]
        M = x.numel() // K
        if tag == "bf16":
            return F.linear(x, handle.payload[1], handle.bias)
        if tag == "int8":
            _, w_i8, w_sc, w_bi, gs = handle.payload
            w_deq = self._dequant_cuda_int8_2d(w_i8, w_sc, w_bi, gs, x.dtype)
            return F.linear(x, w_deq, handle.bias)

        empty_b = self._empty_bf16 if x.dtype == torch.bfloat16 else (
            self._empty_fp32 if x.dtype == torch.float32 else torch.empty((0,), dtype=x.dtype, device=self.device)
        )
        b_arg = handle.bias if handle.bias is not None else empty_b

        if tag == "int4":
            _, qw, sc, zr, gs = handle.payload
            return _C.cuda.int4_groupwise_gemm(x, qw, sc, zr, b_arg, gs)

        if tag == "fp8":
            _, w_u8, _w_fp8, w_fp8_t, w_scale = handle.payload
            if M == 0:
                return torch.empty(
                    (*orig_shape[:-1], handle.out_features), dtype=x.dtype, device=self.device
                )
            if M <= 64 or x.dtype != torch.bfloat16:
                return _C.cuda.fp8_gemv(x, w_u8, w_scale, b_arg)
            x_2d = x.reshape(M, K).contiguous()
            m_pad = ((M + 15) // 16) * 16
            x_u8, x_scale = _C.cuda.quantize_fp8_rowwise(x_2d, m_pad)
            raw_mm = torch._scaled_mm(
                x_u8.view(torch.float8_e4m3fn),
                w_fp8_t,
                scale_a=self._one_f32,
                scale_b=self._one_f32,
                out_dtype=torch.float32,
            )
            if isinstance(raw_mm, tuple):
                raw_mm = raw_mm[0]
            out_2d = _C.cuda.fp8_rowwise_epilogue(raw_mm, x_scale, w_scale, b_arg, M)
            return out_2d.reshape(*orig_shape[:-1], handle.out_features)
        raise ValueError(f"Unknown quantized linear tag: {tag}")

    def _pack_3d_int4(
        self, w_f32: np.ndarray, group_size: int
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        num_e, out_f, in_f = int(w_f32.shape[0]), int(w_f32.shape[1]), int(w_f32.shape[2])
        gs = group_size if (in_f % group_size == 0) else 32
        if in_f % gs != 0 or in_f % 2 != 0:
            raise ValueError(f"in_features ({in_f}) must divide group_size ({gs}) and 2")
        num_groups = in_f // gs
        z_cols = (num_groups + 1) // 2
        qw_dev = torch.empty((num_e, out_f, in_f // 2), dtype=torch.uint8, device=self.device)
        sc_dev = torch.empty((num_e, out_f, num_groups), dtype=torch.bfloat16, device=self.device)
        zr_dev = torch.empty((num_e, out_f, z_cols), dtype=torch.uint8, device=self.device)
        exp_chunk = 4
        for e0 in range(0, num_e, exp_chunk):
            e1 = min(num_e, e0 + exp_chunk)
            ec = e1 - e0
            w_g = self._slice_to_device_f32(w_f32, e0, e1).reshape(ec, out_f, num_groups, gs)
            w_min = w_g.amin(dim=-1)
            w_max = w_g.amax(dim=-1)
            sc_f = torch.clamp((w_max - w_min) * (1.0 / 15.0), min=1e-7)
            zr_f = torch.clamp(torch.round(-w_min / sc_f), 0.0, 15.0)
            q_u8 = (
                torch.clamp(
                    torch.round(w_g / sc_f.unsqueeze(-1) + zr_f.unsqueeze(-1)), 0.0, 15.0
                )
                .to(torch.uint8)
                .reshape(ec, out_f, in_f)
            )
            qw_dev[e0:e1].copy_(q_u8[:, :, 0::2] | (q_u8[:, :, 1::2] << 4))
            sc_dev[e0:e1].copy_(sc_f.to(torch.bfloat16))
            zr_dev[e0:e1].copy_(self._pack_u4_zeros_last_dim(zr_f.to(torch.uint8)))
        return qw_dev, sc_dev, zr_dev, gs

    def prepare_moe_experts(
        self,
        gate_f32: np.ndarray,
        up_f32: np.ndarray,
        down_f32: np.ndarray,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> MoEExpertsHandle:
        num_experts, expert_hidden_dim, dim = (
            int(gate_f32.shape[0]),
            int(gate_f32.shape[1]),
            int(gate_f32.shape[2]),
        )
        exp_chunk = 4
        if precision == "int4":
            g_qw, g_sc, g_zr, gs_in = self._pack_3d_int4(gate_f32, group_size)
            u_qw, u_sc, u_zr, _ = self._pack_3d_int4(up_f32, group_size)
            d_qw, d_sc, d_zr, gs_hid = self._pack_3d_int4(down_f32, group_size)
            payload = (
                "int4",
                g_qw,
                g_sc,
                g_zr,
                u_qw,
                u_sc,
                u_zr,
                d_qw,
                d_sc,
                d_zr,
                gs_in,
                gs_hid,
            )
        elif precision == "fp8":
            if not self.supports_fp8:
                raise ValueError(
                    f"FP8 MoE precision requires NVIDIA Ada, Hopper, or Blackwell (SM89+); "
                    f"detected SM{self.sm_version}"
                )

            def _to_fp8_3d(arr: np.ndarray):
                e_n, r_n, c_n = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
                q_fp8 = torch.empty((e_n, r_n, c_n), dtype=torch.float8_e4m3fn, device=self.device)
                sc_out = torch.empty((e_n, r_n), dtype=torch.float32, device=self.device)
                for e0 in range(0, e_n, exp_chunk):
                    e1 = min(e_n, e0 + exp_chunk)
                    t = self._slice_to_device_f32(arr, e0, e1)
                    sc = torch.clamp(t.abs().amax(dim=-1), min=1e-8) * (1.0 / 448.0)
                    sc_out[e0:e1].copy_(sc)
                    q_fp8[e0:e1].copy_(
                        (t / sc.unsqueeze(-1)).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
                    )
                return q_fp8.view(torch.uint8), sc_out

            gq, gsc = _to_fp8_3d(gate_f32)
            uq, usc = _to_fp8_3d(up_f32)
            dq, dsc = _to_fp8_3d(down_f32)
            payload = ("fp8", gq, gsc, uq, usc, dq, dsc)
        elif precision == "int8":
            def _to_i8_3d(arr: np.ndarray):
                e_n, r_n, c_n = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
                q_out = torch.empty((e_n, r_n, c_n), dtype=torch.int8, device=self.device)
                sc_out = torch.empty((e_n, r_n, 1), dtype=torch.bfloat16, device=self.device)
                for e0 in range(0, e_n, exp_chunk):
                    e1 = min(e_n, e0 + exp_chunk)
                    t = self._slice_to_device_f32(arr, e0, e1)
                    sc = torch.clamp(t.abs().amax(dim=-1, keepdim=True), min=1e-8) * (1.0 / 127.0)
                    q_out[e0:e1].copy_(torch.clamp(torch.round(t / sc), -127.0, 127.0).to(torch.int8))
                    sc_out[e0:e1].copy_(sc.to(torch.bfloat16))
                return q_out, sc_out

            gq, gsc = _to_i8_3d(gate_f32)
            uq, usc = _to_i8_3d(up_f32)
            dq, dsc = _to_i8_3d(down_f32)
            payload = ("int8", gq, gsc, uq, usc, dq, dsc)
        elif precision == "bf16":
            def _to_bf16_3d(arr: np.ndarray):
                e_n, r_n, c_n = int(arr.shape[0]), int(arr.shape[1]), int(arr.shape[2])
                out = torch.empty((e_n, r_n, c_n), dtype=torch.bfloat16, device=self.device)
                for e0 in range(0, e_n, exp_chunk * 2):
                    e1 = min(e_n, e0 + exp_chunk * 2)
                    out[e0:e1].copy_(self._slice_to_device_bf16(arr, e0, e1))
                return out

            gw = _to_bf16_3d(gate_f32)
            uw = _to_bf16_3d(up_f32)
            dw = _to_bf16_3d(down_f32)
            payload = ("bf16", gw, uw, dw)
        else:
            raise ValueError(
                f"Unsupported CUDA MoE precision '{precision}'; supported: 'bf16', 'int8', 'int4', 'fp8'"
            )

        return MoEExpertsHandle(
            num_experts=num_experts,
            dim=dim,
            expert_hidden_dim=expert_hidden_dim,
            precision=precision,
            payload=payload,
        )

    def prepare_prequantized_moe_experts(
        self,
        gate_qw: np.ndarray,
        gate_scales: np.ndarray,
        up_qw: np.ndarray,
        up_scales: np.ndarray,
        down_qw: np.ndarray,
        down_scales: np.ndarray,
        *,
        num_experts: int,
        dim: int,
        expert_hidden_dim: int,
        gate_biases: Optional[np.ndarray] = None,
        up_biases: Optional[np.ndarray] = None,
        down_biases: Optional[np.ndarray] = None,
        gate_zeros: Optional[np.ndarray] = None,
        up_zeros: Optional[np.ndarray] = None,
        down_zeros: Optional[np.ndarray] = None,
    ) -> MoEExpertsHandle:
        g_c = np.ascontiguousarray(gate_qw)
        u_c = np.ascontiguousarray(up_qw)
        d_c = np.ascontiguousarray(down_qw)
        if g_c.dtype.names == ("fp8_e4m3",):
            if u_c.dtype.names != ("fp8_e4m3",) or d_c.dtype.names != ("fp8_e4m3",):
                raise ValueError("Mismatched FP8 MoE expert dtypes")
            if (
                g_c.shape != (num_experts, expert_hidden_dim, dim)
                or u_c.shape != (num_experts, expert_hidden_dim, dim)
                or d_c.shape != (num_experts, dim, expert_hidden_dim)
            ):
                raise ValueError("FP8 MoE expert shape mismatch")
            for s_in in (gate_scales, up_scales, down_scales):
                if s_in.dtype != np.uint16 and s_in.dtype.kind != "f":
                    raise ValueError(f"Expected floating-point FP8 MoE scales, got dtype={s_in.dtype}")
            gs_f = self._coerce_scale_np_f32(gate_scales)
            us_f = self._coerce_scale_np_f32(up_scales)
            ds_f = self._coerce_scale_np_f32(down_scales)

            def _is_expert_fp8_scale(s: np.ndarray, out_rows: int) -> bool:
                return s.size == 1 or s.shape in (
                    (num_experts,),
                    (num_experts, 1),
                    (num_experts, 1, 1),
                    (num_experts, out_rows),
                    (num_experts, out_rows, 1),
                )

            if (
                self.supports_fp8
                and _is_expert_fp8_scale(gs_f, expert_hidden_dim)
                and _is_expert_fp8_scale(us_f, expert_hidden_dim)
                and _is_expert_fp8_scale(ds_f, dim)
                and (dim % 16 == 0)
                and (expert_hidden_dim % 16 == 0)
            ):
                def _exp_sc(s_np: np.ndarray, out_rows: int) -> torch.Tensor:
                    if s_np.size == 1:
                        s2 = np.broadcast_to(s_np.reshape(1, 1), (num_experts, out_rows)).copy()
                    elif s_np.size == num_experts:
                        s2 = np.broadcast_to(s_np.reshape(num_experts, 1), (num_experts, out_rows)).copy()
                    else:
                        s2 = np.ascontiguousarray(s_np.reshape(num_experts, out_rows))
                    return torch.as_tensor(s2, dtype=torch.float32, device=self.device).contiguous()

                gq = torch.as_tensor(np.ascontiguousarray(g_c.view(np.uint8)), dtype=torch.uint8, device=self.device)
                uq = torch.as_tensor(np.ascontiguousarray(u_c.view(np.uint8)), dtype=torch.uint8, device=self.device)
                dq = torch.as_tensor(np.ascontiguousarray(d_c.view(np.uint8)), dtype=torch.uint8, device=self.device)
                return MoEExpertsHandle(
                    num_experts=num_experts,
                    dim=dim,
                    expert_hidden_dim=expert_hidden_dim,
                    precision="fp8",
                    payload=(
                        "fp8",
                        gq,
                        _exp_sc(gs_f, expert_hidden_dim),
                        uq,
                        _exp_sc(us_f, expert_hidden_dim),
                        dq,
                        _exp_sc(ds_f, dim),
                    ),
                )
            from ..checkpoints import decode_fp8_e4m3_to_f32

            def _deq_fp8_3d(q_arr: np.ndarray, s_np: np.ndarray, lead: Tuple[int, int], k_dim: int) -> torch.Tensor:
                wf = decode_fp8_e4m3_to_f32(q_arr)
                if s_np.size == 1:
                    wf = wf * float(s_np.reshape(-1)[0])
                elif s_np.shape in ((lead[0],), (lead[0], 1), (lead[0], 1, 1)):
                    wf = wf * s_np.reshape(lead[0], 1, 1)
                elif s_np.shape == lead:
                    wf = wf * s_np[..., None]
                elif s_np.ndim == 3 and s_np.shape[:2] == lead and s_np.shape[2] > 0 and (k_dim % s_np.shape[2] == 0):
                    ng = int(s_np.shape[2])
                    wf = (wf.reshape(lead[0], lead[1], ng, k_dim // ng) * s_np[..., None]).reshape(
                        lead[0], lead[1], k_dim
                    )
                else:
                    raise ValueError(f"Unsupported FP8 MoE scale shape {s_np.shape}")
                return self._to_bf16_torch(wf)

            return MoEExpertsHandle(
                num_experts=num_experts,
                dim=dim,
                expert_hidden_dim=expert_hidden_dim,
                precision="bf16",
                payload=(
                    "bf16",
                    _deq_fp8_3d(g_c, gs_f, (num_experts, expert_hidden_dim), dim),
                    _deq_fp8_3d(u_c, us_f, (num_experts, expert_hidden_dim), dim),
                    _deq_fp8_3d(d_c, ds_f, (num_experts, dim), expert_hidden_dim),
                ),
            )

        row_bits = int(g_c.shape[-1]) * int(g_c.dtype.itemsize) * 8
        bits = row_bits // dim
        if bits == 8 and bits * dim == row_bits and g_c.dtype in (np.int8, np.uint8, np.uint32, np.int32):
            gq, gsc, gbi, g_gs = self._unpack_cuda_int8(
                g_c, gate_scales, gate_biases, gate_zeros, dim, (num_experts, expert_hidden_dim)
            )
            uq, usc, ubi, u_gs = self._unpack_cuda_int8(
                u_c, up_scales, up_biases, up_zeros, dim, (num_experts, expert_hidden_dim)
            )
            dq, dsc, dbi, d_gs = self._unpack_cuda_int8(
                d_c, down_scales, down_biases, down_zeros, expert_hidden_dim, (num_experts, dim)
            )
            if gbi is None and ubi is None and dbi is None and g_gs == dim and u_gs == dim and d_gs == expert_hidden_dim:
                return MoEExpertsHandle(
                    num_experts=num_experts,
                    dim=dim,
                    expert_hidden_dim=expert_hidden_dim,
                    precision="int8",
                    payload=("int8", gq, gsc, uq, usc, dq, dsc),
                )

            def _deq_3d(wq3: torch.Tensor, sc3: torch.Tensor, bi3: Optional[torch.Tensor], gs3: int, cols3: int) -> torch.Tensor:
                e_n, r_n = int(wq3.shape[0]), int(wq3.shape[1])
                ng3 = int(sc3.shape[-1])
                out3 = wq3.reshape(e_n, r_n, ng3, gs3).to(torch.bfloat16) * sc3.unsqueeze(-1)
                if bi3 is not None:
                    out3 = out3 + bi3.unsqueeze(-1)
                return out3.reshape(e_n, r_n, cols3).contiguous()

            return MoEExpertsHandle(
                num_experts=num_experts,
                dim=dim,
                expert_hidden_dim=expert_hidden_dim,
                precision="bf16",
                payload=(
                    "bf16",
                    _deq_3d(gq, gsc, gbi, g_gs, dim),
                    _deq_3d(uq, usc, ubi, u_gs, dim),
                    _deq_3d(dq, dsc, dbi, d_gs, expert_hidden_dim),
                ),
            )

        g_qw, g_sc, g_zr, gs_in = self._unpack_cuda_int4(
            g_c, gate_scales, gate_biases, gate_zeros, dim, (num_experts, expert_hidden_dim)
        )
        u_qw, u_sc, u_zr, u_gs = self._unpack_cuda_int4(
            u_c, up_scales, up_biases, up_zeros, dim, (num_experts, expert_hidden_dim)
        )
        d_qw, d_sc, d_zr, gs_hid = self._unpack_cuda_int4(
            d_c, down_scales, down_biases, down_zeros, expert_hidden_dim, (num_experts, dim)
        )
        if gs_in != u_gs:
            raise ValueError(f"Mismatched gate/up MoE group sizes ({gs_in} vs {u_gs})")
        if len({g_zr.dtype, u_zr.dtype, d_zr.dtype}) > 1:
            def _to_bf16_zeros(z_t: torch.Tensor, ng_expected: int) -> torch.Tensor:
                if z_t.dtype != torch.uint8:
                    return z_t
                lo = (z_t & 0x0F).to(torch.bfloat16)
                hi = (z_t >> 4).to(torch.bfloat16)
                return (
                    torch.stack([lo, hi], dim=-1)
                    .reshape(z_t.shape[0], z_t.shape[1], -1)[..., :ng_expected]
                    .contiguous()
                )

            g_zr = _to_bf16_zeros(g_zr, dim // gs_in)
            u_zr = _to_bf16_zeros(u_zr, dim // gs_in)
            d_zr = _to_bf16_zeros(d_zr, expert_hidden_dim // gs_hid)
        return MoEExpertsHandle(
            num_experts=num_experts,
            dim=dim,
            expert_hidden_dim=expert_hidden_dim,
            precision="int4",
            payload=("int4", g_qw, g_sc, g_zr, u_qw, u_sc, u_zr, d_qw, d_sc, d_zr, gs_in, gs_hid),
        )

    def group_limited_sigmoid_topk(
        self,
        logits: torch.Tensor,
        expert_bias: torch.Tensor,
        *,
        n_group: int = 1,
        topk_group: int = 1,
        top_k: int = 2,
        routed_scaling_factor: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        E = int(logits.size(-1))
        logits_2d = logits.reshape(-1, E).to(torch.float32)
        N = int(logits_2d.size(0))
        if N == 0:
            return (
                torch.empty((0, top_k), dtype=torch.int32, device=self.device),
                torch.empty((0, top_k), dtype=torch.float32, device=self.device),
            )
        scores = torch.sigmoid(logits_2d)
        s_bias = scores + expert_bias.to(device=self.device, dtype=torch.float32).reshape(1, E)
        if n_group > 1 and topk_group < n_group:
            per_group = E // n_group
            s_bias_g = s_bias.view(N, n_group, per_group)
            group_scores = s_bias_g.topk(min(2, per_group), dim=-1).values.sum(dim=-1)
            group_idx = torch.topk(group_scores, k=topk_group, dim=-1, sorted=False).indices
            group_mask = torch.zeros_like(group_scores, dtype=torch.bool).scatter_(1, group_idx, True)
            s_bias = s_bias_g.masked_fill(~group_mask.unsqueeze(-1), float("-inf")).reshape(N, E)
        top_indices = torch.topk(s_bias, k=top_k, dim=-1, sorted=False).indices
        scores_k = torch.gather(scores, dim=1, index=top_indices)
        if top_k > 1 and norm_topk_prob:
            scores_k = scores_k / (scores_k.sum(dim=-1, keepdim=True) + 1e-20)
        top_weights = scores_k * float(routed_scaling_factor)
        return top_indices.to(torch.int32), top_weights

    def moe_dispatch_experts(
        self,
        x: torch.Tensor,
        top_indices: torch.Tensor,
        top_weights: torch.Tensor,
        experts_handle: MoEExpertsHandle,
    ) -> torch.Tensor:
        orig_shape = x.shape
        D = int(orig_shape[-1])
        x_flat = x.reshape(-1, D)
        M = int(x_flat.shape[0])
        if M == 0:
            return x
        top_idx_i32 = top_indices.to(torch.int32)
        top_k = int(top_idx_i32.size(1))
        wts_f32 = top_weights.to(torch.float32)

        tag = experts_handle.payload[0]
        if tag == "int4":
            (
                _,
                g_qw,
                g_sc,
                g_zr,
                u_qw,
                u_sc,
                u_zr,
                d_qw,
                d_sc,
                d_zr,
                gs_in,
                gs_hid,
            ) = experts_handle.payload
            out_flat = _C.cuda.moe_int4_grouped_gemm(
                x_flat,
                top_idx_i32,
                wts_f32,
                g_qw,
                g_sc,
                g_zr,
                u_qw,
                u_sc,
                u_zr,
                d_qw,
                d_sc,
                d_zr,
                gs_in,
                gs_hid,
            )
            return out_flat.reshape(orig_shape)
        if tag == "bf16":
            _, gw, uw, dw = experts_handle.payload
            out_flat = _C.cuda.moe_bf16_grouped_gemm(
                x_flat, top_idx_i32, wts_f32, gw, uw, dw
            )
            return out_flat.reshape(orig_shape)
        if tag == "fp8":
            _, gq, gsc, uq, usc, dq, dsc = experts_handle.payload
            out_flat = _C.cuda.moe_fp8_grouped_gemm(
                x_flat, top_idx_i32, wts_f32, gq, gsc, uq, usc, dq, dsc
            )
            return out_flat.reshape(orig_shape)
        if tag == "int8":
            _, gq, gsc, uq, usc, dq, dsc = experts_handle.payload
            idx_l = top_idx_i32.to(torch.long)
            g_sel = gq.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype) * gsc.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype)
            u_sel = uq.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype) * usc.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype)
            d_sel = dq.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype) * dsc.index_select(0, idx_l.reshape(-1)).to(x_flat.dtype)
            x_rep = x_flat.unsqueeze(1).expand(M, top_k, D).reshape(M * top_k, D, 1)
            gate = torch.bmm(g_sel, x_rep).squeeze(-1)
            up = torch.bmm(u_sel, x_rep).squeeze(-1)
            act = (F.silu(gate) * up).unsqueeze(-1)
            down = torch.bmm(d_sel, act).squeeze(-1).reshape(M, top_k, D).to(torch.float32)
            out_flat = (down * wts_f32.unsqueeze(-1)).sum(dim=1).to(x_flat.dtype)
            return out_flat.reshape(orig_shape)
        raise ValueError(f"Unknown MoE experts tag: {tag}")

    def moe_grouped_gemm(
        self,
        x: torch.Tensor,
        router_handle: QuantizedLinearHandle,
        experts_handle: MoEExpertsHandle,
        top_k: int = 2,
    ) -> torch.Tensor:
        D = int(x.shape[-1])
        x_flat = x.reshape(-1, D)
        router_logits = self.quantized_linear(x_flat, router_handle).to(torch.float32)
        probs = torch.softmax(router_logits, dim=-1)
        top_weights, top_indices = torch.topk(probs, k=top_k, dim=-1)
        top_weights = top_weights / torch.clamp(top_weights.sum(dim=-1, keepdim=True), min=1e-8)
        return self.moe_dispatch_experts(x, top_indices.to(torch.int32), top_weights, experts_handle)

    def filter_logits_top_k_top_p(
        self,
        logits: torch.Tensor,
        *,
        top_k: int = -1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        V = int(logits.shape[-1])
        cur = logits.to(torch.float32)
        if 1 < top_k < V:
            kth_vals = torch.topk(cur, k=top_k, dim=-1).values[:, -1:]
            cur = cur.masked_fill(cur < kth_vals, -1e30)
        if 0.0 < top_p < 1.0:
            inv_t = 1.0 / max(float(temperature), 1e-5)
            sorted_vals, sorted_idx = torch.sort(cur, descending=True, dim=-1)
            probs = torch.softmax(sorted_vals * inv_t, dim=-1)
            cum_probs = torch.cumsum(probs, dim=-1)
            drop_sorted = (cum_probs - probs) >= float(top_p)
            drop_orig = torch.zeros_like(drop_sorted).scatter(-1, sorted_idx, drop_sorted)
            cur = cur.masked_fill(drop_orig, -1e30)
        return cur.to(logits.dtype)

    def device_gumbel_sample(
        self,
        logits: torch.Tensor,
        rng_state: torch.Tensor,
        temperature: Any = 1.0,
        step_salt: int = 0,
    ) -> torch.Tensor:
        if isinstance(temperature, torch.Tensor):
            return _C.cuda.device_gumbel_sample_vec(
                logits.contiguous(),
                rng_state.contiguous(),
                temperature.to(torch.float32).contiguous(),
                int(step_salt),
            )
        if float(temperature) <= 0.0:
            return torch.argmax(logits, dim=-1).to(torch.int32)
        return _C.cuda.device_gumbel_sample(
            logits.contiguous(), rng_state.contiguous(), float(temperature), int(step_salt)
        )

    def rms_norm(self, x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        variance = x.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        normed = x.to(torch.float32) * torch.rsqrt(variance + eps)
        return (normed * weight.to(torch.float32)).to(x.dtype)

    def layer_norm(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        eps: float = 1e-5,
    ) -> torch.Tensor:
        b = bias.to(torch.float32) if bias is not None else None
        out = F.layer_norm(
            x.to(torch.float32), (int(weight.shape[0]),), weight.to(torch.float32), b, eps
        )
        return out.to(x.dtype)

    def conv1d(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> torch.Tensor:
        y = F.conv1d(
            x.permute(0, 2, 1),
            weight,
            bias,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=groups,
        )
        return y.permute(0, 2, 1).contiguous()

    def conv_transpose1d(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> torch.Tensor:
        y = F.conv_transpose1d(
            x.permute(0, 2, 1), weight, bias, stride=stride, padding=padding
        )
        return y.permute(0, 2, 1).contiguous()

    def conv2d(
        self,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> torch.Tensor:
        y = F.conv2d(
            x.permute(0, 3, 1, 2), weight, bias, stride=stride, padding=padding
        )
        return y.permute(0, 2, 3, 1).contiguous()

    def silu(self, x: torch.Tensor) -> torch.Tensor:
        return F.silu(x)

    def gelu(self, x: torch.Tensor, approximate: bool = False) -> torch.Tensor:
        return F.gelu(x, approximate="tanh" if approximate else "none")

    def sigmoid(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(x)

    def sin(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sin(x.to(torch.float32)).to(x.dtype)

    def clamp(self, x: torch.Tensor, min_val: float, max_val: float) -> torch.Tensor:
        return torch.clamp(x, min=min_val, max=max_val)

    def mean(self, x: torch.Tensor, axis: int = -1, keepdims: bool = False) -> torch.Tensor:
        return x.to(torch.float32).mean(dim=axis, keepdim=keepdims).to(x.dtype)

    def l2_normalize(self, x: torch.Tensor, axis: int = -1, eps: float = 1e-12) -> torch.Tensor:
        return F.normalize(x.to(torch.float32), p=2.0, dim=axis, eps=float(eps)).to(x.dtype)

    def softplus_exp_decay(
        self, a: torch.Tensor, neg_a: torch.Tensor, dt_bias: torch.Tensor
    ) -> torch.Tensor:
        sp = F.softplus(a.to(torch.float32) + dt_bias.to(torch.float32))
        return torch.exp(neg_a.to(torch.float32) * sp).to(a.dtype)

    def pad_axis1(self, x: torch.Tensor, left: int, right: int = 0) -> torch.Tensor:
        if left == 0 and right == 0:
            return x
        pad_spec = [0] * (2 * (x.ndim - 2)) + [left, right]
        return F.pad(x, tuple(pad_spec))

    def apply_rotary_half_split(
        self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> torch.Tensor:
        half = x.size(-1) // 2
        xf = x.to(torch.float32)
        cf = cos.to(torch.float32)
        sf = sin.to(torch.float32)
        rot = torch.cat((-xf[..., half:], xf[..., :half]), dim=-1)
        return (xf * cf + rot * sf).to(x.dtype)

    def embedding(self, weight: Any, token_ids: torch.Tensor) -> torch.Tensor:
        flat_ids = token_ids.to(torch.long).reshape(-1)
        if isinstance(weight, QuantizedLinearHandle):
            tag = weight.payload[0]
            if tag == "bf16":
                gathered = torch.index_select(weight.payload[1], 0, flat_ids)
                return gathered.reshape(*token_ids.shape, weight.in_features)
            if tag == "int8":
                _, w_i8, w_sc, w_bi, gs = weight.payload
                q_sel = torch.index_select(w_i8, 0, flat_ids)
                s_sel = torch.index_select(w_sc, 0, flat_ids)
                b_sel = torch.index_select(w_bi, 0, flat_ids) if w_bi is not None else None
                deq = self._dequant_cuda_int8_2d(q_sel, s_sel, b_sel, gs, torch.bfloat16)
                return deq.reshape(*token_ids.shape, weight.in_features)
            if tag == "fp8":
                _, _u8, w_fp8, _w_fp8_t, w_sc = weight.payload
                s_sel = torch.index_select(w_sc, 0, flat_ids).unsqueeze(-1)
                q_sel = torch.index_select(w_fp8, 0, flat_ids).to(torch.float32) * s_sel
                return q_sel.to(torch.bfloat16).reshape(*token_ids.shape, weight.in_features)
            if tag == "int4":
                _, qw, sc, zr, gs = weight.payload
                num_groups = weight.in_features // gs
                raw_b = torch.index_select(qw, 0, flat_ids)
                lo = (raw_b & 0x0F).to(torch.bfloat16)
                hi = (raw_b >> 4).to(torch.bfloat16)
                q_grp = torch.stack([lo, hi], dim=-1).reshape(
                    flat_ids.shape[0], num_groups, gs
                )
                sc_sel = torch.index_select(sc, 0, flat_ids).unsqueeze(-1)
                zr_raw = torch.index_select(zr, 0, flat_ids)
                if zr_raw.dtype == torch.uint8:
                    z_lo = (zr_raw & 0x0F).to(torch.bfloat16)
                    z_hi = ((zr_raw >> 4) & 0x0F).to(torch.bfloat16)
                    zr_unpacked = torch.stack([z_lo, z_hi], dim=-1).reshape(
                        flat_ids.shape[0], -1
                    )[:, :num_groups]
                else:
                    zr_unpacked = zr_raw.to(torch.bfloat16)
                zr_sel = zr_unpacked.unsqueeze(-1)
                deq = ((q_grp - zr_sel) * sc_sel).reshape(*token_ids.shape, weight.in_features)
                return deq
            raise ValueError(f"Unsupported quantized embedding tag: {tag}")
        gathered = torch.index_select(weight, 0, flat_ids)
        return gathered.reshape(*token_ids.shape, *weight.shape[1:])

    def reshape(self, x: torch.Tensor, shape: Sequence[int]) -> torch.Tensor:
        return x.reshape(tuple(shape))

    def transpose(self, x: torch.Tensor, axes: Sequence[int]) -> torch.Tensor:
        return x.permute(*axes).contiguous()

    def sdpa(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        scale: float,
        mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if q.size(1) != k.size(1):
            if mask is None and _SDPA_HAS_ENABLE_GQA:
                return F.scaled_dot_product_attention(
                    q, k, v, attn_mask=None, scale=scale, is_causal=False, enable_gqa=True
                )
            rep = q.size(1) // k.size(1)
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
        return F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale, is_causal=False)

    def concat(self, tensors: Sequence[torch.Tensor], axis: int = 0) -> torch.Tensor:
        return torch.cat(list(tensors), dim=axis)

    def where_positive(
        self, cond_i32: torch.Tensor, x_true: torch.Tensor, x_false: torch.Tensor
    ) -> torch.Tensor:
        return torch.where(cond_i32 > 0, x_true, x_false)

    def pad_first_dim(self, x: torch.Tensor, target_size: int) -> torch.Tensor:
        cur = int(x.shape[0])
        if cur == target_size:
            return x
        if cur > target_size:
            raise ValueError(f"Input length {cur} exceeds target bucket size {target_size}")
        pad_spec = [0] * (2 * x.ndim)
        pad_spec[-1] = target_size - cur
        return F.pad(x, tuple(pad_spec))

    def slice_first_dim(self, x: torch.Tensor, count: int) -> torch.Tensor:
        return x[:count]

    def compile_slice(
        self, fn: Callable[..., Any], stateful_pools: Sequence[Any] = ()
    ) -> Callable[..., Any]:
        """Captures fixed-shape stage slice & decode calls into reusable CUDAGraphs."""
        max_cudagraph_rows = 2048
        tight_vram_row_cap = 256
        critical_vram_row_cap = 16
        graph_cache: Dict[Tuple[Any, ...], Tuple[torch.cuda.CUDAGraph, Tuple[torch.Tensor, ...], Any]] = {}
        kv_pools = [p for p in stateful_pools if isinstance(p, KVPoolBuffers)]
        last_kv_versions: List[int] = [kv.storage_version for kv in kv_pools]
        # Only compact read-modify-write recurrent/conv state tensors require snapshot/restore around
        # warmup+capture; write_paged_kv into KVPoolBuffers is idempotent on pre-allocated write_slots.
        rec_tensors: List[torch.Tensor] = [
            p for p in stateful_pools if isinstance(p, torch.Tensor)
        ]

        def _clone_static(arg: Any) -> Any:
            if isinstance(arg, torch.Tensor):
                return arg.clone()
            return arg

        def _copy_into(dst: Any, src: Any) -> None:
            if (
                isinstance(dst, torch.Tensor)
                and isinstance(src, torch.Tensor)
                and dst.data_ptr() != src.data_ptr()
            ):
                dst.copy_(src)

        def _signature_and_rows(args: Tuple[Any, ...]) -> Tuple[Tuple[Any, ...], int]:
            sig = []
            primary_rows = 0
            fallback_rows = 1
            for a in args:
                if isinstance(a, torch.Tensor):
                    sig.append(("T", tuple(a.shape), a.dtype))
                    n_el = int(a.numel())
                    if n_el > fallback_rows:
                        fallback_rows = n_el
                    if a.is_floating_point() and 2 <= a.ndim <= 3:
                        rows = n_el // max(1, int(a.shape[-1]))
                        if rows > primary_rows:
                            primary_rows = rows
                    elif a.dtype == torch.int64 and a.ndim == 1:
                        if n_el > primary_rows:
                            primary_rows = n_el
                elif isinstance(a, (int, float, bool, str)):
                    sig.append(("S", a))
                else:
                    return (), 0  # Non-graphable container argument; run eagerly.
            work_rows = primary_rows if primary_rows > 0 else fallback_rows
            return tuple(sig), work_rows

        def wrapped(*args: Any) -> Any:
            if kv_pools:
                cur_v = [kv.storage_version for kv in kv_pools]
                if cur_v != last_kv_versions:
                    graph_cache.clear()
                    last_kv_versions[:] = cur_v
            sig, work_rows = _signature_and_rows(args)
            if not sig or work_rows > max_cudagraph_rows:
                return fn(*args)

            entry = graph_cache.get(sig)
            if entry is None:
                if work_rows > critical_vram_row_cap:
                    free_bytes, _ = torch.cuda.mem_get_info(self.device)
                    if free_bytes < (1 << 30):
                        return fn(*args)
                    if work_rows > tight_vram_row_cap and free_bytes < (2 << 30):
                        return fn(*args)

                static_args = tuple(_clone_static(a) for a in args)
                saved_rec = [p.clone() for p in rec_tensors]
                if self._capture_stream is None:
                    self._capture_stream = torch.cuda.Stream(device=self.device)
                s = self._capture_stream
                s.wait_stream(torch.cuda.current_stream(self.device))
                with torch.cuda.stream(s):
                    _ = fn(*static_args)
                torch.cuda.current_stream(self.device).wait_stream(s)

                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=self._graph_mem_pool, stream=s):
                    static_out = fn(*static_args)
                torch.cuda.current_stream(self.device).wait_stream(s)
                for p, sv in zip(rec_tensors, saved_rec):
                    p.copy_(sv)
                graph_cache[sig] = (g, static_args, static_out)
                entry = graph_cache[sig]

            g, static_args, static_out = entry
            with torch.cuda.device(self.device):
                for dst, src in zip(static_args, args):
                    _copy_into(dst, src)
                g.replay()
            if isinstance(static_out, torch.Tensor):
                return static_out.clone()
            if isinstance(static_out, tuple):
                return tuple(o.clone() if isinstance(o, torch.Tensor) else o for o in static_out)
            return static_out

        return wrapped

    def eval_outputs(self, outputs: Any) -> None:
        _ = outputs
