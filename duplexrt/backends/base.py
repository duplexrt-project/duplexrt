"""Hardware backend interface for stateless tensor algebra and fused stateful/sparse kernels."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, List, Optional, Sequence, Tuple
import numpy as np

EMPTY_KV_TOBS_NS: int = -(1 << 63)


class KVPoolBuffers:
    def __init__(
        self,
        num_layers: int,
        max_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        k_layers: List[Any],
        v_layers: List[Any],
        pool_t_obs_ns: Any,
        pool_causal_rank: Any = None,
        allocated_pages: Optional[int] = None,
    ) -> None:
        self.num_layers = num_layers
        self.max_pages = max_pages
        self.allocated_pages = max_pages if allocated_pages is None else int(allocated_pages)
        self.storage_version: int = 0
        self.page_size = page_size
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.k_layers = k_layers
        self.v_layers = v_layers
        self._meta: List[Any] = [pool_t_obs_ns, pool_causal_rank]

    @property
    def pool_t_obs_ns(self) -> Any:
        return self._meta[0]

    @pool_t_obs_ns.setter
    def pool_t_obs_ns(self, value: Any) -> None:
        self._meta[0] = value

    @property
    def pool_causal_rank(self) -> Any:
        return self._meta[1]

    @pool_causal_rank.setter
    def pool_causal_rank(self, value: Any) -> None:
        self._meta[1] = value

    @property
    def state_tree(self) -> Tuple[List[Any], List[Any], List[Any]]:
        return (self.k_layers, self.v_layers, self._meta)


@dataclass
class QuantizedLinearHandle:
    in_features: int
    out_features: int
    precision: str
    payload: Any
    bias: Optional[Any] = None


@dataclass
class MoEExpertsHandle:
    num_experts: int
    dim: int
    expert_hidden_dim: int
    precision: str
    payload: Any


@dataclass
class CausalMetadataSlot:
    batch_bucket: int
    seq_bucket: int
    page_table_capacity: int
    write_slots_np: np.ndarray
    token_t_obs_ns_np: np.ndarray
    page_table_np: np.ndarray
    seq_lens_np: np.ndarray
    q_valid_lens_np: np.ndarray
    t_now_ns_np: np.ndarray
    t_now_grid_np: np.ndarray
    k_spatial_np: np.ndarray
    q_spatial_np: np.ndarray
    k_ranks_np: np.ndarray
    q_ranks_np: np.ndarray
    last_idx_np: np.ndarray
    rng_seeds_np: np.ndarray
    rng_temps_np: np.ndarray = field(default_factory=lambda: np.zeros((1,), dtype=np.float32))
    device_buffers: Any = None
    has_pending_lazy_graph: bool = False
    active_seq_len: int = 0
    active_page_limit: int = 0


class BackendDevice(ABC):
    """Hardware backend interface for tensor operations, compiled graphs, and stateful kernels."""

    name: str
    is_unified_memory: bool

    @property
    def prefer_eager_paged_prefill(self) -> bool:
        """True when variable-length multi-token paged-KV prefill runs faster eagerly at exact length than bucketed static-graph capture."""
        return False

    # --- Memory, Conversions & Synchronization ---

    @abstractmethod
    def to_device(self, arr: Any, dtype: str = "bf16") -> Any: ...

    @abstractmethod
    def to_numpy_f32(self, tensor: Any) -> np.ndarray: ...

    @abstractmethod
    def to_numpy_i32(self, tensor: Any) -> np.ndarray: ...

    def scalar_i32(self, tensor: Any) -> int:
        return int(self.to_numpy_i32(tensor).reshape(-1)[0])

    @abstractmethod
    def zeros(self, shape: Sequence[int], dtype: str = "bf16") -> Any: ...

    @abstractmethod
    def int32_tensor(self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None) -> Any: ...

    @abstractmethod
    def int64_tensor(self, values: Sequence[int] | np.ndarray, shape: Optional[Sequence[int]] = None) -> Any: ...

    def allocate_metadata_slot(
        self, batch_bucket: int, seq_bucket: int, page_table_capacity: int
    ) -> CausalMetadataSlot:
        q_slots = batch_bucket * seq_bucket
        return CausalMetadataSlot(
            batch_bucket=batch_bucket,
            seq_bucket=seq_bucket,
            page_table_capacity=page_table_capacity,
            write_slots_np=np.zeros((q_slots,), dtype=np.int32),
            token_t_obs_ns_np=np.zeros((q_slots,), dtype=np.int64),
            page_table_np=np.full((batch_bucket, page_table_capacity), -1, dtype=np.int32),
            seq_lens_np=np.zeros((batch_bucket,), dtype=np.int32),
            q_valid_lens_np=np.zeros((batch_bucket,), dtype=np.int32),
            t_now_ns_np=np.zeros((batch_bucket,), dtype=np.int64),
            t_now_grid_np=np.zeros((batch_bucket, seq_bucket), dtype=np.int64),
            k_spatial_np=np.zeros((q_slots, 2), dtype=np.int32),
            q_spatial_np=np.zeros((batch_bucket, seq_bucket, 2), dtype=np.int32),
            k_ranks_np=np.zeros((q_slots,), dtype=np.int32),
            q_ranks_np=np.zeros((batch_bucket, seq_bucket), dtype=np.int32),
            last_idx_np=np.zeros((batch_bucket,), dtype=np.int32),
            rng_seeds_np=np.zeros((batch_bucket,), dtype=np.int64),
            rng_temps_np=np.zeros((batch_bucket,), dtype=np.float32),
        )

    def wait_metadata_slot(self, slot: CausalMetadataSlot) -> None:
        _ = slot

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
        b_bkt = slot.batch_bucket
        eff_seq = slot.active_seq_len if slot.active_seq_len > 0 else slot.seq_bucket
        eff_pt = slot.active_page_limit if slot.active_page_limit > 0 else slot.page_table_capacity
        q_n = b_bkt * eff_seq
        tnow_src = slot.t_now_grid_np[:, :eff_seq] if grid_time else slot.t_now_ns_np
        out: List[Any] = [
            self.int32_tensor(slot.write_slots_np[:q_n]),
            self.int64_tensor(slot.token_t_obs_ns_np[:q_n]),
            self.int32_tensor(slot.page_table_np[:, :eff_pt]),
            self.int32_tensor(slot.seq_lens_np),
            self.int32_tensor(slot.q_valid_lens_np),
            self.int64_tensor(tnow_src),
        ]
        if include_spatial:
            out.append(self.int32_tensor(slot.k_spatial_np[:q_n]))
            out.append(self.int32_tensor(slot.q_spatial_np[:, :eff_seq]))
        if include_ranks:
            out.append(self.int32_tensor(slot.k_ranks_np[:q_n]))
            out.append(self.int32_tensor(slot.q_ranks_np[:, :eff_seq]))
        if include_last_idx:
            out.append(self.int32_tensor(slot.last_idx_np))
        if include_rng:
            out.append(self.int64_tensor(slot.rng_seeds_np))
        if include_rng_temps:
            out.append(self.to_device(slot.rng_temps_np, "fp32"))
        return tuple(out)

    @abstractmethod
    def synchronize(self) -> None: ...

    @abstractmethod
    def allocated_bytes(self) -> int: ...

    @abstractmethod
    def peak_allocated_bytes(self) -> int: ...

    @abstractmethod
    def reset_peak_memory(self) -> None: ...

    def reclaim_memory(self) -> None:
        """Synchronizes pending device work and reclaims unreachable cyclic host/device allocations."""
        import gc

        self.reset_background_slice_pacing()
        self.synchronize()
        gc.collect()

    def pace_background_slice(self, urgent_sync: bool) -> None:
        """Bounds in-flight background slices on the device queue to <= 1 slice (or 0 if urgent_sync)."""
        if urgent_sync:
            self.reset_background_slice_pacing()
            self.synchronize()

    def reset_background_slice_pacing(self) -> None:
        """Clears any tracked 1-deep background slice completion handle."""
        return None

    # --- State Pool Allocation & Snapshot Rollback ---

    @abstractmethod
    def allocate_kv_pool(
        self,
        num_layers: int,
        max_pages: int,
        page_size: int,
        num_kv_heads: int,
        head_dim: int,
        dtype: str = "bf16",
        initial_pages: Optional[int] = None,
    ) -> KVPoolBuffers: ...

    def ensure_kv_pool_capacity(self, kv_pool: KVPoolBuffers, required_pages: int) -> bool:
        """Grows device KV buffers on demand up to `kv_pool.max_pages`; returns True if resized."""
        if int(required_pages) > kv_pool.allocated_pages:
            raise RuntimeError(
                f"Backend {self.name} cannot grow KV pool from {kv_pool.allocated_pages} to {required_pages} pages"
            )
        return False

    @abstractmethod
    def allocate_recurrent_pool(self, max_slots: int, slot_shape: Sequence[int]) -> Any: ...

    @abstractmethod
    def apply_slot_copies(self, pool: Any, src_slots: Sequence[int], dst_slots: Sequence[int]) -> None: ...

    @abstractmethod
    def set_pool_t_obs_ns(
        self,
        kv_pool: KVPoolBuffers,
        phys_slots: Sequence[int] | np.ndarray,
        values_ns: int | Sequence[int] | np.ndarray,
    ) -> None: ...

    # --- Intrinsic 1: Paged Temporal Attention (with Spatial Tile Write & SRAM Relative-Time RoPE) ---

    @abstractmethod
    def write_paged_kv(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        k_in: Any,
        v_in: Any,
        write_slots: Any,
        token_t_obs_ns: Any,
        spatial_coords: Optional[Any] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        causal_ranks: Optional[Any] = None,
    ) -> None: ...

    @abstractmethod
    def paged_temporal_attention(
        self,
        kv_pool: KVPoolBuffers,
        layer_idx: int,
        q: Any,
        page_table: Any,
        seq_lens: Any,
        t_now_ns: Any,
        q_valid_lens: Optional[Any] = None,
        q_spatial_coords: Optional[Any] = None,
        rope_sections: Tuple[int, int, int] = (0, 0, 0),
        rope_base: float = 10000.0,
        time_scale_hz: float = 10.0,
        rope_half_split: bool = True,
        causal_tail: bool = True,
        rope_interleaved: bool | int = False,
        q_causal_ranks: Optional[Any] = None,
        rope_temporal_all_axes: bool = False,
    ) -> Any: ...

    # --- Intrinsic 2: Recurrent Chunk Scan (Linear Attention / Gated DeltaNet / SSM) ---

    @abstractmethod
    def recurrent_chunk_scan(
        self,
        state_pool: Any,
        q: Any,
        k: Any,
        v: Any,
        decay: Any,
        beta: Any,
        slot_ids: Any,
        valid_lens: Any,
        *,
        l2norm_q: bool = False,
    ) -> Any: ...

    # --- Intrinsic 3: Streaming Causal Conv1d ---

    @abstractmethod
    def streaming_causal_conv1d(
        self,
        conv_state_pool: Any,
        x: Any,
        weight: Any,
        bias: Any,
        slot_ids: Any,
        valid_lens: Any,
        apply_silu: bool = True,
    ) -> Any: ...

    # --- Intrinsic 4 & 5: Late-Bound Quantized Linear & Sparse MoE Grouped GEMM ---

    @abstractmethod
    def prepare_linear_weight(
        self,
        weight_f32: np.ndarray,
        bias_f32: Optional[np.ndarray] = None,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> QuantizedLinearHandle: ...

    @abstractmethod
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
    ) -> QuantizedLinearHandle: ...

    @abstractmethod
    def quantized_linear(self, x: Any, handle: QuantizedLinearHandle) -> Any: ...

    @abstractmethod
    def prepare_moe_experts(
        self,
        gate_f32: np.ndarray,
        up_f32: np.ndarray,
        down_f32: np.ndarray,
        precision: str = "bf16",
        group_size: int = 64,
    ) -> MoEExpertsHandle: ...

    @abstractmethod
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
    ) -> MoEExpertsHandle: ...

    @abstractmethod
    def moe_dispatch_experts(
        self,
        x: Any,
        top_indices: Any,
        top_weights: Any,
        experts_handle: MoEExpertsHandle,
    ) -> Any: ...

    @abstractmethod
    def group_limited_sigmoid_topk(
        self,
        logits: Any,
        expert_bias: Any,
        *,
        n_group: int = 1,
        topk_group: int = 1,
        top_k: int = 2,
        routed_scaling_factor: float = 1.0,
        norm_topk_prob: bool = True,
    ) -> Tuple[Any, Any]: ...

    @abstractmethod
    def moe_grouped_gemm(
        self,
        x: Any,
        router_handle: QuantizedLinearHandle,
        experts_handle: MoEExpertsHandle,
        top_k: int = 2,
    ) -> Any: ...

    # --- Intrinsic 6: In-Graph Fixed Loop & Zero-Sync Device Sampling ---

    @abstractmethod
    def device_gumbel_sample(
        self,
        logits: Any,
        rng_state: Any,
        temperature: Any = 1.0,
        step_salt: int = 0,
    ) -> Any: ...

    def filter_logits_top_k_top_p(
        self,
        logits: Any,
        *,
        top_k: int = -1,
        top_p: float = 1.0,
        temperature: float = 1.0,
    ) -> Any:
        """Applies optional `top_k` and temperature-scaled nucleus `top_p` logits masking prior to Gumbel sampling."""
        _ = (top_k, top_p, temperature)
        return logits

    def bind_current_thread(self) -> None:
        """Binds thread-local device state (e.g., active CUDA device index) on worker thread startup."""
        return None

    def materialize_state_tree(self, root: Any) -> None:
        """Materializes any lazy device arrays attached to `root` so cross-thread worker execution is safe."""
        _ = root

    def fixed_loop(self, num_steps: int, carry: Any, step_fn: Callable[[int, Any], Any]) -> Any:
        for s in range(num_steps):
            carry = step_fn(s, carry)
        return carry

    # --- Standard Stateless Tensor Algebra & Graph Compilation ---

    @abstractmethod
    def rms_norm(self, x: Any, weight: Any, eps: float = 1e-6) -> Any: ...

    @abstractmethod
    def layer_norm(
        self, x: Any, weight: Any, bias: Optional[Any] = None, eps: float = 1e-5
    ) -> Any: ...

    def prepare_conv1d_weight(self, weight: np.ndarray) -> Any:
        return self.to_device(weight, "bf16")

    def prepare_conv_transpose1d_weight(self, weight: np.ndarray) -> Any:
        return self.to_device(weight, "bf16")

    def prepare_conv2d_weight(self, weight: np.ndarray) -> Any:
        return self.to_device(weight, "bf16")

    @abstractmethod
    def conv1d(
        self,
        x: Any,
        weight: Any,
        bias: Optional[Any] = None,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
    ) -> Any: ...

    @abstractmethod
    def conv_transpose1d(
        self,
        x: Any,
        weight: Any,
        bias: Optional[Any] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> Any: ...

    @abstractmethod
    def conv2d(
        self,
        x: Any,
        weight: Any,
        bias: Optional[Any] = None,
        stride: int = 1,
        padding: int = 0,
    ) -> Any: ...

    @abstractmethod
    def silu(self, x: Any) -> Any: ...

    @abstractmethod
    def gelu(self, x: Any, approximate: bool = False) -> Any: ...

    @abstractmethod
    def sigmoid(self, x: Any) -> Any: ...

    @abstractmethod
    def sin(self, x: Any) -> Any: ...

    @abstractmethod
    def clamp(self, x: Any, min_val: float, max_val: float) -> Any: ...

    @abstractmethod
    def mean(self, x: Any, axis: int = -1, keepdims: bool = False) -> Any: ...

    @abstractmethod
    def l2_normalize(self, x: Any, axis: int = -1, eps: float = 1e-12) -> Any: ...

    @abstractmethod
    def softplus_exp_decay(self, a: Any, neg_a: Any, dt_bias: Any) -> Any: ...

    @abstractmethod
    def pad_axis1(self, x: Any, left: int, right: int = 0) -> Any: ...

    @abstractmethod
    def apply_rotary_half_split(self, x: Any, cos: Any, sin: Any) -> Any: ...

    @abstractmethod
    def embedding(self, weight: Any, token_ids: Any) -> Any: ...

    @abstractmethod
    def reshape(self, x: Any, shape: Sequence[int]) -> Any: ...

    @abstractmethod
    def transpose(self, x: Any, axes: Sequence[int]) -> Any: ...

    @abstractmethod
    def sdpa(
        self, q: Any, k: Any, v: Any, scale: float, mask: Optional[Any] = None
    ) -> Any: ...

    @abstractmethod
    def concat(self, tensors: Sequence[Any], axis: int = 0) -> Any: ...

    @abstractmethod
    def where_positive(self, cond_i32: Any, x_true: Any, x_false: Any) -> Any: ...

    @abstractmethod
    def pad_first_dim(self, x: Any, target_size: int) -> Any: ...

    @abstractmethod
    def slice_first_dim(self, x: Any, count: int) -> Any: ...

    @abstractmethod
    def compile_slice(
        self, fn: Callable[..., Any], stateful_pools: Sequence[Any] = ()
    ) -> Callable[..., Any]: ...

    @abstractmethod
    def eval_outputs(self, outputs: Any) -> Any: ...
