"""Hardware-neutral logical neural layers bound lazily to any BackendDevice."""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import numpy as np

from ..backends.base import BackendDevice, MoEExpertsHandle, QuantizedLinearHandle


def _raw_or_f32(weights: Any, key: str) -> np.ndarray:
    if hasattr(weights, "get_raw"):
        return weights.get_raw(key)
    arr = weights[key]
    if (
        arr.dtype in (np.uint16, np.uint32, np.int32, np.uint8, np.int8, np.uint64, np.int64)
        or arr.dtype.names == ("fp8_e4m3",)
    ):
        return arr
    return arr.astype(np.float32)


class Layer:
    """Base logical layer holding backend-agnostic weight parameters until bound."""

    def __init__(self) -> None:
        self._backend: Optional[BackendDevice] = None

    def _iter_child_layers(self, prefix: str) -> List[Tuple[str, "Layer"]]:
        out: List[Tuple[str, Layer]] = []
        for name, val in self.__dict__.items():
            if name.startswith("_"):
                continue
            sub_prefix = f"{prefix}.{name}" if prefix else name
            if isinstance(val, Layer):
                out.append((sub_prefix, val))
            elif isinstance(val, (list, tuple)):
                for idx, item in enumerate(val):
                    if isinstance(item, Layer):
                        out.append((f"{sub_prefix}.{idx}", item))
            elif isinstance(val, dict):
                for k, item in val.items():
                    if isinstance(item, Layer):
                        out.append((f"{sub_prefix}.{k}", item))
        return out

    def _count_tree_nodes(self) -> int:
        total = 1
        for _, child in self._iter_child_layers(""):
            total += child._count_tree_nodes()
        return total

    def bind(
        self,
        backend: BackendDevice,
        precision: str = "bf16",
        weights: Optional[Dict[str, np.ndarray]] = None,
        prefix: str = "",
        rng: Optional[np.random.Generator] = None,
        progress_cb: Optional[Callable[[str, int, int, str], None]] = None,
        _prog_state: Optional[List[int]] = None,
    ) -> None:
        self._backend = backend
        if rng is None:
            rng = np.random.default_rng(0)
        if progress_cb is not None and _prog_state is None:
            _prog_state = [0, max(1, self._count_tree_nodes())]
        self._bind_self(backend, precision, weights, prefix, rng)
        if progress_cb is not None and _prog_state is not None:
            _prog_state[0] += 1
            done, total = _prog_state[0], _prog_state[1]
            if done == total or (done % 32 == 0):
                pct = min(100, int(round(100.0 * done / total)))
                progress_cb("bind", done, total, f"Loading model onto GPU · {pct}%")
        for sub_prefix, child in self._iter_child_layers(prefix):
            child.bind(
                backend,
                precision,
                weights,
                sub_prefix,
                rng,
                progress_cb=progress_cb,
                _prog_state=_prog_state,
            )

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (backend, precision, weights, prefix, rng)

    def unbind(self) -> None:
        """Recursively releases bound device weights, handles, and compiled sublayer closures."""
        for _, child in self._iter_child_layers(""):
            child.unbind()
        for k in list(self.__dict__.keys()):
            if k == "_backend":
                self._backend = None
                continue
            v = self.__dict__[k]
            if v is None or isinstance(v, (int, float, bool, str, Layer)):
                continue
            if isinstance(v, (list, tuple)):
                if any(isinstance(x, Layer) for x in v):
                    continue
                if all(isinstance(x, (int, float, bool, str)) for x in v):
                    continue
            if isinstance(v, dict):
                v.clear()
            elif k != "cfg":
                self.__dict__[k] = None


VALID_QUANT_TIERS: Tuple[str, ...] = ("primary", "dense", "bf16")


def resolve_layer_precision(
    backend: BackendDevice,
    engine_precision: str,
    quant_tier: str,
    *,
    in_features: int,
    out_features: int,
) -> str:
    if quant_tier not in VALID_QUANT_TIERS:
        raise ValueError(
            f"Unsupported quant_tier '{quant_tier}'; expected one of {VALID_QUANT_TIERS}"
        )
    if engine_precision == "bf16" or quant_tier == "bf16":
        return "bf16"
    if engine_precision == "int8":
        return ("int8" if (in_features % 32 == 0) else "bf16") if backend.name == "metal" else "int8"
    if quant_tier == "primary":
        return engine_precision
    if engine_precision not in ("mxfp4", "int4", "fp8"):
        raise ValueError(f"Unsupported engine precision '{engine_precision}'")
    if backend.name == "metal":
        return "int8" if (in_features % 32 == 0) else "bf16"
    if (
        getattr(backend, "supports_fp8", False)
        and (in_features % 16 == 0)
        and (out_features % 16 == 0)
    ):
        return "fp8"
    return "int8"


class Linear(Layer):
    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        quant_tier: str = "primary",
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if quant_tier not in VALID_QUANT_TIERS:
            raise ValueError(
                f"Unsupported quant_tier '{quant_tier}'; expected one of {VALID_QUANT_TIERS}"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.use_bias = bias
        self.quant_tier = quant_tier
        self.group_size = group_size
        self.handle: Optional[QuantizedLinearHandle] = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.scales"
        qb_key = f"{prefix}.biases"
        qz_key = f"{prefix}.zeros"
        b_key = f"{prefix}.bias"

        b_np: Optional[np.ndarray] = None
        if self.use_bias:
            if weights is not None:
                if b_key not in weights:
                    raise KeyError(f"Missing checkpoint bias key '{b_key}'")
                b_np = _raw_or_f32(weights, b_key)
            else:
                b_np = np.zeros((self.out_features,), dtype=np.float32)

        if weights is not None and s_key in weights:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint quantized weight key '{w_key}'")
            qw_np = _raw_or_f32(weights, w_key)
            sc_np = _raw_or_f32(weights, s_key)
            qb_np = _raw_or_f32(weights, qb_key) if qb_key in weights else None
            qz_np = _raw_or_f32(weights, qz_key) if qz_key in weights else None
            self.handle = backend.prepare_prequantized_linear(
                qw_np,
                sc_np,
                in_features=self.in_features,
                out_features=self.out_features,
                qbiases=qb_np,
                qzeros=qz_np,
                bias_f32=b_np,
            )
            return

        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            scale = 1.0 / np.sqrt(float(self.in_features))
            w_np = (rng.standard_normal((self.out_features, self.in_features)) * scale).astype(
                np.float32
            )

        eff_prec = resolve_layer_precision(
            backend,
            precision,
            self.quant_tier,
            in_features=self.in_features,
            out_features=self.out_features,
        )
        self.handle = backend.prepare_linear_weight(
            w_np, b_np, precision=eff_prec, group_size=self.group_size
        )

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None and self.handle is not None
        return self._backend.quantized_linear(x, self.handle)


class RMSNorm(Layer):
    def __init__(self, dim: int, eps: float = 1e-6, *, weight_dtype: str = "bf16") -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight_dtype = weight_dtype
        self.weight: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, rng)
        w_key = f"{prefix}.weight"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            w_np = np.ones((self.dim,), dtype=np.float32)
        self.weight = backend.to_device(w_np, self.weight_dtype)

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self._backend.rms_norm(x, self.weight, self.eps)


class LayerNorm(Layer):
    def __init__(self, dim: int, eps: float = 1e-5, bias: bool = True) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.use_bias = bias
        self.weight: Any = None
        self.bias: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = (precision, rng)
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            w_np = np.ones((self.dim,), dtype=np.float32)
        self.weight = backend.to_device(w_np, "bf16")
        if self.use_bias:
            if weights is not None:
                if b_key not in weights:
                    raise KeyError(f"Missing checkpoint bias key '{b_key}'")
                b_np = _raw_or_f32(weights, b_key)
            else:
                b_np = np.zeros((self.dim,), dtype=np.float32)
            self.bias = backend.to_device(b_np, "bf16")
        else:
            self.bias = None

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self._backend.layer_norm(x, self.weight, self.bias, self.eps)


class Conv1d(Layer):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        dilation: int = 1,
        groups: int = 1,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.dilation = dilation
        self.groups = groups
        self.use_bias = bias
        self.weight: Any = None
        self.bias: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = precision
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint conv1d weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            c_in_g = self.in_channels // self.groups
            sc = 1.0 / np.sqrt(float(c_in_g * self.kernel_size))
            w_np = (rng.standard_normal((self.out_channels, c_in_g, self.kernel_size)) * sc).astype(
                np.float32
            )
        self.weight = backend.prepare_conv1d_weight(w_np)
        if self.use_bias:
            if weights is not None:
                if b_key not in weights:
                    raise KeyError(f"Missing checkpoint conv1d bias key '{b_key}'")
                b_np = _raw_or_f32(weights, b_key)
            else:
                b_np = np.zeros((self.out_channels,), dtype=np.float32)
            self.bias = backend.to_device(b_np, "bf16")
        else:
            self.bias = None

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self._backend.conv1d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
            dilation=self.dilation,
            groups=self.groups,
        )


class ConvTranspose1d(Layer):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias
        self.weight: Any = None
        self.bias: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = precision
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint conv_transpose1d weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            sc = 1.0 / np.sqrt(float(self.out_channels * self.kernel_size))
            w_np = (
                rng.standard_normal((self.in_channels, self.out_channels, self.kernel_size)) * sc
            ).astype(np.float32)
        self.weight = backend.prepare_conv_transpose1d_weight(w_np)
        if self.use_bias:
            if weights is not None:
                if b_key not in weights:
                    raise KeyError(f"Missing checkpoint conv_transpose1d bias key '{b_key}'")
                b_np = _raw_or_f32(weights, b_key)
            else:
                b_np = np.zeros((self.out_channels,), dtype=np.float32)
            self.bias = backend.to_device(b_np, "bf16")
        else:
            self.bias = None

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self._backend.conv_transpose1d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )


class Conv2d(Layer):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int,
        stride: int = 1,
        padding: int = 0,
        bias: bool = True,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.use_bias = bias
        self.weight: Any = None
        self.bias: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = precision
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint conv2d weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
        else:
            sc = 1.0 / np.sqrt(float(self.in_channels * self.kernel_size * self.kernel_size))
            w_np = (
                rng.standard_normal(
                    (self.out_channels, self.in_channels, self.kernel_size, self.kernel_size)
                )
                * sc
            ).astype(np.float32)
        self.weight = backend.prepare_conv2d_weight(w_np)
        if self.use_bias:
            if weights is not None:
                if b_key not in weights:
                    raise KeyError(f"Missing checkpoint conv2d bias key '{b_key}'")
                b_np = _raw_or_f32(weights, b_key)
            else:
                b_np = np.zeros((self.out_channels,), dtype=np.float32)
            self.bias = backend.to_device(b_np, "bf16")
        else:
            self.bias = None

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self._backend.conv2d(
            x,
            self.weight,
            self.bias,
            stride=self.stride,
            padding=self.padding,
        )


class Embedding(Layer):
    def __init__(
        self,
        vocab_size: int,
        dim: int,
        *,
        quant_tier: str = "bf16",
        group_size: int = 64,
    ) -> None:
        super().__init__()
        if quant_tier not in VALID_QUANT_TIERS:
            raise ValueError(
                f"Unsupported quant_tier '{quant_tier}'; expected one of {VALID_QUANT_TIERS}"
            )
        self.vocab_size = vocab_size
        self.dim = dim
        self.quant_tier = quant_tier
        self.group_size = group_size
        self.weight: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        w_key = f"{prefix}.weight"
        s_key = f"{prefix}.scales"
        if weights is not None:
            if w_key not in weights:
                raise KeyError(f"Missing checkpoint weight key '{w_key}'")
            w_np = _raw_or_f32(weights, w_key)
            if s_key in weights:
                sc_np = _raw_or_f32(weights, s_key)
                qb_np = (
                    _raw_or_f32(weights, f"{prefix}.biases")
                    if f"{prefix}.biases" in weights
                    else None
                )
                qz_np = (
                    _raw_or_f32(weights, f"{prefix}.zeros")
                    if f"{prefix}.zeros" in weights
                    else None
                )
                self.weight = backend.prepare_prequantized_linear(
                    w_np,
                    sc_np,
                    in_features=self.dim,
                    out_features=self.vocab_size,
                    qbiases=qb_np,
                    qzeros=qz_np,
                )
                return
        else:
            w_np = (rng.standard_normal((self.vocab_size, self.dim)) * 0.02).astype(np.float32)

        eff_prec = resolve_layer_precision(
            backend,
            precision,
            self.quant_tier,
            in_features=self.dim,
            out_features=self.vocab_size,
        )
        if eff_prec == "bf16":
            self.weight = backend.to_device(w_np, "bf16")
        else:
            self.weight = backend.prepare_linear_weight(
                w_np, None, precision=eff_prec, group_size=self.group_size
            )

    def __call__(self, token_ids: Any) -> Any:
        assert self._backend is not None
        return self._backend.embedding(self.weight, token_ids)


class SwiGLUFFN(Layer):
    def __init__(
        self, dim: int, hidden_dim: int, bias: bool = False, quant_tier: str = "primary"
    ) -> None:
        super().__init__()
        self.gate = Linear(dim, hidden_dim, bias=bias, quant_tier=quant_tier)
        self.up = Linear(dim, hidden_dim, bias=bias, quant_tier=quant_tier)
        self.down = Linear(hidden_dim, dim, bias=bias, quant_tier=quant_tier)

    def __call__(self, x: Any) -> Any:
        assert self._backend is not None
        return self.down(self._backend.silu(self.gate(x)) * self.up(x))


class MoE(Layer):
    def __init__(
        self,
        dim: int,
        expert_hidden_dim: int,
        num_experts: int = 8,
        top_k: int = 2,
        group_size: int = 64,
        shared_expert_dim: int = 0,
        expert_tier: str = "primary",
        shared_tier: str = "dense",
    ) -> None:
        super().__init__()
        if expert_tier not in VALID_QUANT_TIERS:
            raise ValueError(
                f"Unsupported expert_tier '{expert_tier}'; expected one of {VALID_QUANT_TIERS}"
            )
        self.dim = dim
        self.expert_hidden_dim = expert_hidden_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.group_size = group_size
        self.shared_expert_dim = shared_expert_dim
        self.expert_tier = expert_tier
        self.router = Linear(dim, num_experts, quant_tier="bf16")
        self.experts_handle: Optional[MoEExpertsHandle] = None
        if shared_expert_dim > 0:
            self.shared_expert: Optional[SwiGLUFFN] = SwiGLUFFN(
                dim, shared_expert_dim, bias=False, quant_tier=shared_tier
            )
            self.shared_expert_gate: Optional[Linear] = Linear(
                dim, 1, bias=False, quant_tier="bf16"
            )
        else:
            self.shared_expert = None
            self.shared_expert_gate = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        g_key = f"{prefix}.gate_weight"
        u_key = f"{prefix}.up_weight"
        d_key = f"{prefix}.down_weight"
        gs_key = f"{prefix}.gate_scales"
        us_key = f"{prefix}.up_scales"
        ds_key = f"{prefix}.down_scales"
        if weights is not None and gs_key in weights:
            for req_k in (g_key, u_key, d_key, gs_key, us_key, ds_key):
                if req_k not in weights:
                    raise KeyError(f"Missing checkpoint quantized MoE key '{req_k}'")
            self.experts_handle = backend.prepare_prequantized_moe_experts(
                _raw_or_f32(weights, g_key),
                _raw_or_f32(weights, gs_key),
                _raw_or_f32(weights, u_key),
                _raw_or_f32(weights, us_key),
                _raw_or_f32(weights, d_key),
                _raw_or_f32(weights, ds_key),
                num_experts=self.num_experts,
                dim=self.dim,
                expert_hidden_dim=self.expert_hidden_dim,
                gate_biases=_raw_or_f32(weights, f"{prefix}.gate_biases")
                if f"{prefix}.gate_biases" in weights
                else None,
                up_biases=_raw_or_f32(weights, f"{prefix}.up_biases")
                if f"{prefix}.up_biases" in weights
                else None,
                down_biases=_raw_or_f32(weights, f"{prefix}.down_biases")
                if f"{prefix}.down_biases" in weights
                else None,
                gate_zeros=_raw_or_f32(weights, f"{prefix}.gate_zeros")
                if f"{prefix}.gate_zeros" in weights
                else None,
                up_zeros=_raw_or_f32(weights, f"{prefix}.up_zeros")
                if f"{prefix}.up_zeros" in weights
                else None,
                down_zeros=_raw_or_f32(weights, f"{prefix}.down_zeros")
                if f"{prefix}.down_zeros" in weights
                else None,
            )
            return

        if weights is not None:
            for req_k in (g_key, u_key, d_key):
                if req_k not in weights:
                    raise KeyError(f"Missing checkpoint MoE weight key '{req_k}'")
            gate_np = _raw_or_f32(weights, g_key)
            up_np = _raw_or_f32(weights, u_key)
            down_np = _raw_or_f32(weights, d_key)
        else:
            sc_in = 1.0 / np.sqrt(float(self.dim))
            sc_hid = 1.0 / np.sqrt(float(self.expert_hidden_dim))
            gate_np = (
                rng.standard_normal((self.num_experts, self.expert_hidden_dim, self.dim)) * sc_in
            ).astype(np.float32)
            up_np = (
                rng.standard_normal((self.num_experts, self.expert_hidden_dim, self.dim)) * sc_in
            ).astype(np.float32)
            down_np = (
                rng.standard_normal((self.num_experts, self.dim, self.expert_hidden_dim)) * sc_hid
            ).astype(np.float32)

        eff_prec = resolve_layer_precision(
            backend,
            precision,
            self.expert_tier,
            in_features=self.dim,
            out_features=self.expert_hidden_dim,
        )
        self.experts_handle = backend.prepare_moe_experts(
            gate_np, up_np, down_np, precision=eff_prec, group_size=self.group_size
        )

    def __call__(self, x: Any) -> Any:
        assert (
            self._backend is not None
            and self.router.handle is not None
            and self.experts_handle is not None
        )
        routed = self._backend.moe_grouped_gemm(
            x,
            self.router.handle,
            self.experts_handle,
            top_k=self.top_k,
        )
        if self.shared_expert is not None and self.shared_expert_gate is not None:
            gate = self._backend.sigmoid(self.shared_expert_gate(x))
            routed = routed + gate * self.shared_expert(x)
        return routed


class StreamingCausalConv1d(Layer):
    def __init__(self, channels: int, kernel_size: int = 4, apply_silu: bool = True) -> None:
        super().__init__()
        self.channels = channels
        self.kernel_size = kernel_size
        self.apply_silu = apply_silu
        self.weight: Any = None
        self.bias: Any = None

    def _bind_self(
        self,
        backend: BackendDevice,
        precision: str,
        weights: Optional[Dict[str, np.ndarray]],
        prefix: str,
        rng: np.random.Generator,
    ) -> None:
        _ = precision
        w_key = f"{prefix}.weight"
        b_key = f"{prefix}.bias"
        if weights is not None:
            if w_key not in weights or b_key not in weights:
                raise KeyError(f"Missing checkpoint conv1d keys '{w_key}' or '{b_key}'")
            w_np = weights[w_key].astype(np.float32)
            b_np = weights[b_key].astype(np.float32)
        else:
            scale = 1.0 / np.sqrt(float(self.kernel_size))
            w_np = (rng.standard_normal((self.channels, self.kernel_size)) * scale).astype(
                np.float32
            )
            b_np = np.zeros((self.channels,), dtype=np.float32)

        self.weight = backend.to_device(w_np, "bf16")
        self.bias = backend.to_device(b_np, "bf16")

    def forward_with_pool(
        self,
        x: Any,
        conv_pool: Any,
        slot_ids: Any,
        valid_lens: Any,
    ) -> Any:
        assert self._backend is not None
        return self._backend.streaming_causal_conv1d(
            conv_pool,
            x,
            self.weight,
            self.bias,
            slot_ids,
            valid_lens,
            self.apply_silu,
        )


class TemporalAttentionBlock(Layer):
    """Transformer block backed by DuplexRT's Paged Temporal Attention intrinsic."""

    def __init__(
        self,
        dim: int,
        num_q_heads: int,
        num_kv_heads: int,
        head_dim: int,
        ffn_hidden_dim: int,
        layer_idx: int,
        use_moe: bool = False,
        num_experts: int = 4,
        top_k: int = 2,
        moe_shared_expert_dim: int = 0,
        qkv_bias: bool = False,
        o_bias: bool = False,
        qk_norm: bool = False,
        rms_eps: float = 1e-6,
        rope_sections: Optional[Tuple[int, int, int]] = None,
        rope_base: float = 10000.0,
        rope_half_split: bool = True,
        rope_interleaved: bool | int = False,
        rope_temporal_all_axes: bool = False,
        time_scale_hz: float = 10.0,
        attn_tier: str = "dense",
        ffn_tier: str = "primary",
        moe_shared_tier: str = "dense",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_q_heads = num_q_heads
        self.num_kv_heads = num_kv_heads
        self.head_dim = head_dim
        self.layer_idx = layer_idx
        self.rope_sections: Tuple[int, int, int] = (
            (head_dim // 2, 0, 0)
            if rope_sections is None
            else (int(rope_sections[0]), int(rope_sections[1]), int(rope_sections[2]))
        )
        self.rope_base = rope_base
        self.rope_half_split = rope_half_split
        self.rope_interleaved = rope_interleaved
        self.rope_temporal_all_axes = rope_temporal_all_axes
        self.time_scale_hz = time_scale_hz

        self.attn_norm = RMSNorm(dim, eps=rms_eps)
        self.q_proj = Linear(dim, num_q_heads * head_dim, bias=qkv_bias, quant_tier=attn_tier)
        self.k_proj = Linear(dim, num_kv_heads * head_dim, bias=qkv_bias, quant_tier=attn_tier)
        self.v_proj = Linear(dim, num_kv_heads * head_dim, bias=qkv_bias, quant_tier=attn_tier)
        self.q_norm: Optional[RMSNorm] = RMSNorm(head_dim, eps=rms_eps) if qk_norm else None
        self.k_norm: Optional[RMSNorm] = RMSNorm(head_dim, eps=rms_eps) if qk_norm else None
        self.o_proj = Linear(num_q_heads * head_dim, dim, bias=o_bias, quant_tier=attn_tier)

        self.ffn_norm = RMSNorm(dim, eps=rms_eps)
        self.ffn: Layer = (
            MoE(
                dim,
                ffn_hidden_dim,
                num_experts=num_experts,
                top_k=top_k,
                shared_expert_dim=moe_shared_expert_dim,
                expert_tier=ffn_tier,
                shared_tier=moe_shared_tier,
            )
            if use_moe
            else SwiGLUFFN(dim, ffn_hidden_dim, quant_tier=ffn_tier)
        )

    def project_kv(self, x: Any):
        assert self._backend is not None
        h = self.attn_norm(x)
        B, L, _ = [int(s) for s in h.shape]
        k = self._backend.reshape(self.k_proj(h), (B, L, self.num_kv_heads, self.head_dim))
        if self.k_norm is not None:
            k = self.k_norm(k)
        v = self._backend.reshape(self.v_proj(h), (B, L, self.num_kv_heads, self.head_dim))
        return h, k, v

    def attend_and_ffn(
        self,
        x: Any,
        normed_h: Any,
        kv_pool: Any,
        page_table: Any,
        seq_lens: Any,
        q_valid_lens: Any,
        t_now_ns: Any,
        q_spatial_coords: Optional[Any] = None,
        causal_tail: bool = True,
        q_causal_ranks: Optional[Any] = None,
    ) -> Any:
        assert self._backend is not None
        B, L, _ = [int(s) for s in normed_h.shape]
        q = self._backend.reshape(self.q_proj(normed_h), (B, L, self.num_q_heads, self.head_dim))
        if self.q_norm is not None:
            q = self.q_norm(q)
        attn_out = self._backend.paged_temporal_attention(
            kv_pool,
            self.layer_idx,
            q,
            page_table,
            seq_lens,
            t_now_ns,
            q_valid_lens=q_valid_lens,
            q_spatial_coords=q_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            time_scale_hz=self.time_scale_hz,
            rope_half_split=self.rope_half_split,
            rope_interleaved=self.rope_interleaved,
            causal_tail=causal_tail,
            q_causal_ranks=q_causal_ranks,
            rope_temporal_all_axes=self.rope_temporal_all_axes,
        )
        attn_flat = self._backend.reshape(attn_out, (B, L, self.num_q_heads * self.head_dim))
        x = x + self.o_proj(attn_flat)
        x = x + self.ffn(self.ffn_norm(x))
        return x

    def forward_paged(
        self,
        x: Any,
        kv_pool: Any,
        write_slots: Any,
        token_t_obs_ns: Any,
        page_table: Any,
        seq_lens: Any,
        q_valid_lens: Any,
        t_now_ns: Any,
        *,
        k_spatial_coords: Optional[Any] = None,
        q_spatial_coords: Optional[Any] = None,
        k_causal_ranks: Optional[Any] = None,
        q_causal_ranks: Optional[Any] = None,
        causal_tail: bool = True,
    ) -> Any:
        assert self._backend is not None
        be = self._backend
        B, L, _ = [int(s) for s in x.shape]
        h, k, v = self.project_kv(x)
        be.write_paged_kv(
            kv_pool,
            self.layer_idx,
            be.reshape(k, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(v, (B * L, self.num_kv_heads, self.head_dim)),
            be.reshape(write_slots, (B * L,)),
            be.reshape(token_t_obs_ns, (B * L,)),
            spatial_coords=k_spatial_coords,
            rope_sections=self.rope_sections,
            rope_base=self.rope_base,
            rope_half_split=self.rope_half_split,
            rope_interleaved=self.rope_interleaved,
            causal_ranks=k_causal_ranks,
        )
        return self.attend_and_ffn(
            x,
            h,
            kv_pool,
            page_table,
            seq_lens,
            q_valid_lens,
            t_now_ns,
            q_spatial_coords=q_spatial_coords,
            causal_tail=causal_tail,
            q_causal_ranks=q_causal_ranks,
        )


class GatedDeltaRecurrentBlock(Layer):
    """Hybrid Linear-Attention / Gated DeltaNet block backed by RecurrentStateSnapshots."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        head_dim: int,
        ffn_hidden_dim: int,
        attn_tier: str = "dense",
        ffn_tier: str = "primary",
    ) -> None:
        super().__init__()
        self.dim = dim
        self.num_heads = num_heads
        self.head_dim = head_dim

        self.norm = RMSNorm(dim)
        self.q_proj = Linear(dim, num_heads * head_dim, quant_tier=attn_tier)
        self.k_proj = Linear(dim, num_heads * head_dim, quant_tier=attn_tier)
        self.v_proj = Linear(dim, num_heads * head_dim, quant_tier=attn_tier)
        self.decay_proj = Linear(dim, num_heads, quant_tier="bf16")
        self.beta_proj = Linear(dim, num_heads, quant_tier="bf16")
        self.o_proj = Linear(num_heads * head_dim, dim, quant_tier=attn_tier)

        self.ffn_norm = RMSNorm(dim)
        self.ffn = SwiGLUFFN(dim, ffn_hidden_dim, quant_tier=ffn_tier)

    def forward_with_pool(
        self,
        x: Any,
        state_pool: Any,
        slot_ids: Any,
        valid_lens: Any,
    ) -> Any:
        assert self._backend is not None
        be = self._backend
        B, L, _ = [int(s) for s in x.shape]
        h = self.norm(x)
        q = be.reshape(self.q_proj(h), (B, L, self.num_heads, self.head_dim))
        k = be.reshape(self.k_proj(h), (B, L, self.num_heads, self.head_dim))
        v = be.reshape(self.v_proj(h), (B, L, self.num_heads, self.head_dim))
        decay = be.sigmoid(self.decay_proj(h))
        beta = be.sigmoid(self.beta_proj(h)) * 0.5

        scan_out = be.recurrent_chunk_scan(
            state_pool, q, k, v, decay, beta, slot_ids, valid_lens
        )
        scan_flat = be.reshape(scan_out, (B, L, self.num_heads * self.head_dim))
        x = x + self.o_proj(scan_flat)
        x = x + self.ffn(self.ffn_norm(x))
        return x
