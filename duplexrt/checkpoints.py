"""Zero-PyTorch streaming .safetensors archive & HuggingFace Hub checkpoint resolver."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
import importlib.util
import json
import os
from pathlib import Path
import queue
import struct
import sys
import threading
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple, Union
import urllib.error
import urllib.request
import numpy as np


ProgressCallback = Callable[[str, int, int, str], None]


FP8_E4M3_DTYPE = np.dtype([("fp8_e4m3", np.uint8)])


def _build_fp8_e4m3_lut() -> np.ndarray:
    u = np.arange(256, dtype=np.int32)
    sign = np.where((u >> 7) != 0, -1.0, 1.0).astype(np.float32)
    exp = (u >> 3) & 0x0F
    mant = (u & 0x07).astype(np.float32)
    val = np.where(
        exp == 0,
        mant * np.float32(2.0**-9),
        (np.float32(1.0) + mant * np.float32(0.125)) * np.exp2((exp - 7).astype(np.float32)),
    ).astype(np.float32)
    val[(exp == 15) & ((u & 0x07) == 7)] = np.float32(np.nan)
    return (sign * val).astype(np.float32)


_FP8_E4M3_LUT = _build_fp8_e4m3_lut()


def decode_fp8_e4m3_to_f32(arr: np.ndarray) -> np.ndarray:
    raw_u8 = np.ascontiguousarray(arr).view(np.uint8)
    return _FP8_E4M3_LUT[raw_u8]


_DTYPE_READERS: Dict[str, Any] = {
    "F32": "<f4",
    "F64": "<f8",
    "F16": "<f2",
    "F8_E4M3": FP8_E4M3_DTYPE,
    "I64": "<i8",
    "I32": "<i4",
    "I16": "<i2",
    "I8": "<i1",
    "U64": "<u8",
    "U32": "<u4",
    "U16": "<u2",
    "U8": "|u1",
    "BOOL": "|b1",
}

_RAW_INT_DTYPES = frozenset({"U32", "I32", "U8", "I8", "U64", "I64", "F8_E4M3"})


def _get_c_ext() -> Any:
    if "duplexrt._C" not in sys.modules:
        if sys.platform != "darwin" and importlib.util.find_spec("torch") is not None:
            import torch as _torch_preload

            del _torch_preload
    from . import _C

    return _C


def _pread_exact(fd: int, length: int, offset: int) -> bytes:
    if length <= 0:
        return b""
    chunks: List[bytes] = []
    rem = length
    cur_off = offset
    while rem > 0:
        got = os.pread(fd, rem, cur_off)
        if not got:
            raise EOFError(f"Unexpected EOF reading {length} bytes at offset {offset}")
        chunks.append(got)
        rem -= len(got)
        cur_off += len(got)
    return chunks[0] if len(chunks) == 1 else b"".join(chunks)


_HAS_POSIX_FADVISE_DONTNEED = hasattr(os, "posix_fadvise") and hasattr(
    os, "POSIX_FADV_DONTNEED"
)
_FADVISE_MIN_SINGLE_BYTES = 1 * 1024 * 1024
_FADVISE_MIN_STACK_SLICE_BYTES = 64 * 1024


def _drop_file_page_cache(
    fd: int, offset: int, byte_len: int, *, min_bytes: int = _FADVISE_MIN_SINGLE_BYTES
) -> None:
    """Advises POSIX kernels to evict streamed safetensors pages after staging."""
    if not _HAS_POSIX_FADVISE_DONTNEED or fd < 0:
        return
    if byte_len != 0 and byte_len < min_bytes:
        return
    try:
        os.posix_fadvise(fd, offset, byte_len, os.POSIX_FADV_DONTNEED)  # type: ignore[attr-defined]
    except OSError:
        pass


def _pread_single_into(fd: int, file_offset: int, byte_len: int, dst_u8: np.ndarray) -> None:
    if byte_len <= 0:
        return
    c_ext = _get_c_ext()
    stripe_threshold = 8 * 1024 * 1024
    if byte_len <= stripe_threshold:
        c_ext.pread_batch([fd], [file_offset], [byte_len], dst_u8, [0], 1)
        _drop_file_page_cache(fd, file_offset, byte_len)
        return
    num_stripes = min(8, (byte_len + (4 * 1024 * 1024) - 1) // (4 * 1024 * 1024))
    chunk = (byte_len + num_stripes - 1) // num_stripes
    fds: List[int] = []
    f_offs: List[int] = []
    lens: List[int] = []
    d_offs: List[int] = []
    for s in range(num_stripes):
        lo = s * chunk
        if lo >= byte_len:
            break
        ln = min(chunk, byte_len - lo)
        fds.append(fd)
        f_offs.append(file_offset + lo)
        lens.append(ln)
        d_offs.append(lo)
    c_ext.pread_batch(fds, f_offs, lens, dst_u8, d_offs, len(fds))
    _drop_file_page_cache(fd, file_offset, byte_len)


class _SafetensorsShard:
    """POSIX pread-backed single .safetensors shard supporting zero-PyTorch BF16/FP16/FP32 reads."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._file = open(path, "rb")
        self._fd = self._file.fileno()
        self._file_size = int(os.fstat(self._fd).st_size)
        if self._file_size < 8:
            raise ValueError(f"Corrupt safetensors file (too short): {path}")
        (header_len,) = struct.unpack("<Q", _pread_exact(self._fd, 8, 0))
        header_end = 8 + int(header_len)
        if header_end > self._file_size:
            raise ValueError(f"Corrupt safetensors header length in {path}")
        raw_header = json.loads(_pread_exact(self._fd, int(header_len), 8).decode("utf-8"))
        raw_header.pop("__metadata__", None)
        self._data_base = header_end
        self.entries: Dict[str, Dict[str, Any]] = raw_header

    def tensor_slice_info(self, key: str) -> Tuple[int, int, int, str, Tuple[int, ...]]:
        """Returns (fd, abs_file_offset, byte_len, dtype_str, shape) with bounds validation."""
        meta = self.entries[key]
        dt = str(meta["dtype"])
        shape = tuple(int(s) for s in meta["shape"])
        lo, hi = int(meta["data_offsets"][0]), int(meta["data_offsets"][1])
        byte_len = hi - lo
        abs_offset = self._data_base + lo
        if lo < 0 or byte_len < 0 or (abs_offset + byte_len) > self._file_size:
            raise ValueError(f"Invalid data_offsets for '{key}' in {self.path}")
        return self._fd, abs_offset, byte_len, dt, shape

    def read_tensor_raw(self, key: str) -> np.ndarray:
        """Reads tensor without expanding BF16 or packed quantized integers to FP32."""
        fd, offset, byte_len, dt, shape = self.tensor_slice_info(key)
        n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1
        if dt == "BF16":
            if byte_len != n_elem * 2:
                raise ValueError(f"BF16 byte length mismatch for '{key}' in {self.path}")
            out = np.empty(shape, dtype=np.uint16)
            _pread_single_into(fd, offset, byte_len, out.reshape(-1).view(np.uint8))
            if sys.byteorder != "little":
                out.byteswap(inplace=True)
            return out
        if dt in _RAW_INT_DTYPES:
            np_dt = np.dtype(_DTYPE_READERS[dt])
            if byte_len != n_elem * np_dt.itemsize:
                raise ValueError(f"{dt} byte length mismatch for '{key}' in {self.path}")
            raw = np.empty(shape, dtype=np_dt)
            _pread_single_into(fd, offset, byte_len, raw.reshape(-1).view(np.uint8))
            if dt == "F8_E4M3":
                return np.ascontiguousarray(raw)
            if np_dt.itemsize > 1 and sys.byteorder != "little":
                raw = raw.astype(np_dt.newbyteorder("="))
            return np.ascontiguousarray(raw.astype(np_dt.newbyteorder("="), copy=False))
        return self.read_tensor_f32(key)

    def read_tensor_f32(self, key: str) -> np.ndarray:
        fd, offset, byte_len, dt, shape = self.tensor_slice_info(key)
        n_elem = int(np.prod(shape, dtype=np.int64)) if shape else 1

        if dt == "BF16":
            if byte_len != n_elem * 2:
                raise ValueError(f"BF16 byte length mismatch for '{key}' in {self.path}")
            u16 = np.empty((n_elem,), dtype=np.uint16)
            _pread_single_into(fd, offset, byte_len, u16.view(np.uint8))
            if sys.byteorder != "little":
                u16.byteswap(inplace=True)
            f32 = (u16.astype(np.uint32) << np.uint32(16)).view(np.float32)
            return f32.reshape(shape)

        if dt == "F32":
            if byte_len != n_elem * 4:
                raise ValueError(f"F32 byte length mismatch for '{key}' in {self.path}")
            out_f32 = np.empty(shape, dtype=np.float32)
            _pread_single_into(fd, offset, byte_len, out_f32.reshape(-1).view(np.uint8))
            if sys.byteorder != "little":
                out_f32.byteswap(inplace=True)
            return out_f32

        if dt == "F8_E4M3":
            if byte_len != n_elem:
                raise ValueError(f"F8_E4M3 byte length mismatch for '{key}' in {self.path}")
            raw_u8 = np.empty(shape, dtype=np.uint8)
            _pread_single_into(fd, offset, byte_len, raw_u8.reshape(-1))
            return decode_fp8_e4m3_to_f32(raw_u8)

        np_dt_str = _DTYPE_READERS.get(dt)
        if np_dt_str is None:
            raise ValueError(f"Unsupported safetensors dtype '{dt}' for key '{key}'")
        np_dt = np.dtype(np_dt_str)
        if byte_len != n_elem * np_dt.itemsize:
            raise ValueError(f"{dt} byte length mismatch for '{key}' in {self.path}")
        raw = np.empty(shape, dtype=np_dt)
        _pread_single_into(fd, offset, byte_len, raw.reshape(-1).view(np.uint8))
        return raw.astype(np.float32, copy=True)

    def close(self) -> None:
        if getattr(self, "_file", None) is not None:
            _drop_file_page_cache(getattr(self, "_fd", -1), 0, 0)
            self._file.close()
            self._file = None  # type: ignore[assignment]
            self._fd = -1

    def __del__(self) -> None:
        try:
            self.close()
        except Exception:
            pass


def _hf_headers() -> Dict[str, str]:
    token = os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")
    headers = {"User-Agent": "duplexrt/0.1"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _find_cached_hf_file(repo_id: str, filename: str, dest_dir: Path) -> Optional[Path]:
    target = dest_dir / filename
    if target.exists() and target.stat().st_size > 0:
        return target

    hf_home = Path(
        os.environ.get("HF_HOME", str(Path.home() / ".cache" / "huggingface"))
    )
    hub_repo_dir = hf_home / "hub" / f"models--{repo_id.replace('/', '--')}" / "snapshots"
    if hub_repo_dir.is_dir():
        for snap in sorted(hub_repo_dir.iterdir(), reverse=True):
            cand = snap / filename
            if cand.exists() and cand.stat().st_size > 0:
                target.parent.mkdir(parents=True, exist_ok=True)
                if target.exists() or target.is_symlink():
                    target.unlink()
                target.symlink_to(cand.resolve())
                return target
    return None


def _download_hf_file(
    repo_id: str,
    filename: str,
    dest_dir: Path,
    *,
    required: bool = True,
    revision: str = "main",
    on_chunk_bytes: Optional[Callable[[int], None]] = None,
    abort_event: Optional[threading.Event] = None,
) -> Optional[Path]:
    if abort_event is not None and abort_event.is_set():
        return None
    cached = _find_cached_hf_file(repo_id, filename, dest_dir)
    if cached is not None:
        return cached

    target = dest_dir / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    endpoint = os.environ.get("HF_ENDPOINT", "https://huggingface.co").rstrip("/")
    url = f"{endpoint}/{repo_id}/resolve/{revision}/{filename}"
    part = target.with_suffix(target.suffix + ".part")
    existing = int(part.stat().st_size) if part.exists() else 0

    hdrs = _hf_headers()
    mode = "wb"
    if existing > 0:
        hdrs["Range"] = f"bytes={existing}-"
        mode = "ab"
    req = urllib.request.Request(url, headers=hdrs)

    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            status = getattr(resp, "status", 200)
            if status == 200 and existing > 0:
                mode = "wb"
            elif status == 206 and existing > 0 and on_chunk_bytes is not None:
                on_chunk_bytes(existing)
            total = int(resp.headers.get("Content-Length") or 0) + (existing if status == 206 else 0)
            is_large = total > 50 * 1024 * 1024
            if is_large and on_chunk_bytes is None:
                mb_tot = total / (1024.0 ** 2)
                print(
                    f"[DuplexRT] Downloading {repo_id}/{filename} ({mb_tot:.0f} MB)...",
                    file=sys.stderr,
                    flush=True,
                )
            with open(part, mode) as out_f:
                while True:
                    if abort_event is not None and abort_event.is_set():
                        return None
                    chunk = resp.read(256 * 1024)
                    if not chunk:
                        break
                    if abort_event is not None and abort_event.is_set():
                        return None
                    out_f.write(chunk)
                    if on_chunk_bytes is not None:
                        on_chunk_bytes(len(chunk))
        os.replace(part, target)
        return target
    except urllib.error.HTTPError as err:
        if err.code == 404 and not required:
            if part.exists():
                part.unlink(missing_ok=True)
            return None
        raise RuntimeError(
            f"Failed to download '{filename}' from HuggingFace repo '{repo_id}': HTTP {err.code}"
        ) from err


def resolve_model_artifacts(model_id_or_path: Union[str, Path]) -> Tuple[Path, Path, Dict[str, Any]]:
    """Resolves a local path or HuggingFace repo ID to (model_dir, weights_target, config_dict)."""
    p = Path(model_id_or_path).expanduser()
    if p.exists():
        if p.is_file():
            cfg_path = p.parent / "config.json"
            if not cfg_path.exists():
                raise FileNotFoundError(
                    f"Missing config.json in directory '{p.parent}' alongside '{p.name}'"
                )
            return p.parent, p, json.loads(cfg_path.read_text(encoding="utf-8"))
        cfg_path = p / "config.json"
        if not cfg_path.exists():
            raise FileNotFoundError(f"Missing config.json in local model directory '{p}'")
        return p, p, json.loads(cfg_path.read_text(encoding="utf-8"))

    repo_id = str(model_id_or_path).strip()
    if "/" not in repo_id:
        raise FileNotFoundError(
            f"'{model_id_or_path}' is neither an existing local path nor a valid 'org/repo' HuggingFace ID"
        )

    cache_root = Path(
        os.environ.get(
            "DUPLEXRT_CACHE_DIR",
            str(Path.home() / ".cache" / "duplexrt" / "models"),
        )
    )
    dest_dir = cache_root / repo_id.replace("/", "--")
    dest_dir.mkdir(parents=True, exist_ok=True)

    cfg_file = _download_hf_file(repo_id, "config.json", dest_dir, required=True)
    assert cfg_file is not None

    for aux in (
        "model.safetensors.index.json",
        "tokenizer.json",
        "tokenizer_config.json",
        "vocab.json",
        "merges.txt",
        "preprocessor_config.json",
        "generation_config.json",
        "chat_template.json",
    ):
        _download_hf_file(repo_id, aux, dest_dir, required=False)

    cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
    return dest_dir, dest_dir, cfg


def ensure_checkpoint_ready(
    model_id_or_path: Union[str, Path],
    *,
    progress_cb: Optional[ProgressCallback] = None,
    max_workers: int = 6,
) -> Tuple[Path, Path, Dict[str, Any]]:
    """Ensures all checkpoint metadata and .safetensors shards are present locally, reporting live progress."""
    p = Path(model_id_or_path).expanduser()
    if p.exists():
        return resolve_model_artifacts(p)

    repo_id = str(model_id_or_path).strip()
    model_dir, weights_dir, cfg = resolve_model_artifacts(repo_id)
    index_path = model_dir / "model.safetensors.index.json"
    if index_path.exists():
        idx_data = json.loads(index_path.read_text(encoding="utf-8"))
        total_bytes = int(idx_data.get("metadata", {}).get("total_size") or 0)
        shard_names = sorted(set(str(v) for v in idx_data.get("weight_map", {}).values()))
    else:
        total_bytes = 0
        shard_names = ["model.safetensors"]

    cached_shards: Dict[str, Path] = {}
    missing: List[str] = []
    for s in shard_names:
        hit = _find_cached_hf_file(repo_id, s, weights_dir)
        if hit is not None:
            cached_shards[s] = hit
        else:
            missing.append(s)
    if not missing:
        return model_dir, weights_dir, cfg

    done_bytes = sum(int(p.stat().st_size) for p in cached_shards.values())
    lock = threading.Lock()
    is_tty = sys.stderr.isatty()
    last_stderr_t = 0.0
    last_logged_bucket = -1

    def _on_bytes(delta: int) -> None:
        nonlocal done_bytes, last_stderr_t, last_logged_bucket
        with lock:
            done_bytes += int(delta)
            cur = min(done_bytes, total_bytes) if total_bytes > 0 else done_bytes
        gb_done = cur / (1024.0 ** 3)
        if total_bytes > 0:
            gb_tot = total_bytes / (1024.0 ** 3)
            pct = min(100, int(round(100.0 * cur / total_bytes)))
            detail = f"Downloading {repo_id.split('/')[-1]} · {pct}% ({gb_done:.1f}/{gb_tot:.1f} GB)"
        else:
            pct = -1
            detail = f"Downloading {repo_id.split('/')[-1]} · {gb_done:.1f} GB"

        if progress_cb is not None:
            progress_cb("download", cur, total_bytes, detail)
            return

        now_t = time.monotonic()
        with lock:
            if is_tty:
                if delta == 0 or (total_bytes > 0 and cur >= total_bytes) or (now_t - last_stderr_t >= 0.25):
                    last_stderr_t = now_t
                    sys.stderr.write(f"\r[DuplexRT] {detail:<64}")
                    sys.stderr.flush()
            else:
                bucket = (pct // 20) if pct >= 0 else int(gb_done)
                if bucket != last_logged_bucket:
                    last_logged_bucket = bucket
                    print(f"[DuplexRT] {detail}", file=sys.stderr, flush=True)

    _on_bytes(0)
    abort_event = threading.Event()
    work_q: "queue.Queue[str]" = queue.Queue()
    for s in missing:
        work_q.put(s)
    errors: List[BaseException] = []

    def _worker() -> None:
        while not abort_event.is_set():
            try:
                shard = work_q.get_nowait()
            except queue.Empty:
                return
            try:
                _download_hf_file(
                    repo_id,
                    shard,
                    weights_dir,
                    required=True,
                    on_chunk_bytes=_on_bytes,
                    abort_event=abort_event,
                )
            except BaseException as exc:
                with lock:
                    errors.append(exc)
                abort_event.set()
                return

    threads = [
        threading.Thread(target=_worker, name=f"mf-dl-{i}", daemon=True)
        for i in range(min(max_workers, len(missing)))
    ]
    for th in threads:
        th.start()
    try:
        while any(th.is_alive() for th in threads):
            for th in threads:
                th.join(timeout=0.05)
            if errors:
                raise errors[0]
        if errors:
            raise errors[0]
    except BaseException:
        abort_event.set()
        if progress_cb is None and is_tty:
            sys.stderr.write("\n")
            sys.stderr.flush()
        raise

    if progress_cb is None and is_tty:
        sys.stderr.write("\n")
        sys.stderr.flush()

    return model_dir, weights_dir, cfg


class SafetensorsArchive(Mapping[str, np.ndarray]):
    """Lazy, memory-mapped single- or multi-shard .safetensors archive."""

    def __init__(
        self,
        path_or_dir: Union[str, Path],
        *,
        repo_id: Optional[str] = None,
    ) -> None:
        self.base_path = Path(path_or_dir).expanduser()
        self.repo_id = repo_id
        self._shards: Dict[str, _SafetensorsShard] = {}
        self._key_to_shard_name: Dict[str, str] = {}
        self._staging_buffers: List[np.ndarray] = []

        if self.base_path.is_file():
            shard = _SafetensorsShard(self.base_path)
            name = self.base_path.name
            self._shards[name] = shard
            for k in shard.entries:
                self._key_to_shard_name[k] = name
            return

        if not self.base_path.is_dir():
            raise FileNotFoundError(f"Checkpoint path does not exist: {self.base_path}")

        index_path = self.base_path / "model.safetensors.index.json"
        if index_path.exists():
            index_data = json.loads(index_path.read_text(encoding="utf-8"))
            weight_map = index_data.get("weight_map", {})
            for k, shard_fname in weight_map.items():
                self._key_to_shard_name[str(k)] = str(shard_fname)
            return

        st_files = sorted(self.base_path.glob("*.safetensors"))
        if not st_files and self.repo_id is not None:
            single = _download_hf_file(
                self.repo_id, "model.safetensors", self.base_path, required=True
            )
            assert single is not None
            st_files = [single]

        if not st_files:
            raise FileNotFoundError(f"No .safetensors files found in '{self.base_path}'")

        for sf in st_files:
            shard = _SafetensorsShard(sf)
            self._shards[sf.name] = shard
            for k in shard.entries:
                self._key_to_shard_name[k] = sf.name

    def _get_shard(self, shard_fname: str) -> _SafetensorsShard:
        shard = self._shards.get(shard_fname)
        if shard is not None:
            return shard
        local_file = self.base_path / shard_fname
        if not local_file.exists():
            if self.repo_id is None:
                raise FileNotFoundError(f"Missing safetensors shard '{local_file}'")
            resolved = _download_hf_file(
                self.repo_id, shard_fname, self.base_path, required=True
            )
            assert resolved is not None
            local_file = resolved
        shard = _SafetensorsShard(local_file)
        self._shards[shard_fname] = shard
        return shard

    def _acquire_staging_buffer(
        self, shape: Tuple[int, ...], dtype: np.dtype[Any]
    ) -> np.ndarray:
        nbytes = int(np.prod(shape, dtype=np.int64)) * dtype.itemsize if shape else dtype.itemsize
        if nbytes >= 4 * 1024 * 1024:
            for idx in range(len(self._staging_buffers)):
                # Index directly without binding a loop variable so refcount == 2 strictly
                # guarantees only self._staging_buffers[idx] + getrefcount's argument exist.
                if (
                    sys.getrefcount(self._staging_buffers[idx]) == 2
                    and self._staging_buffers[idx].shape == shape
                    and self._staging_buffers[idx].dtype == dtype
                ):
                    return self._staging_buffers[idx]
        arr = np.empty(shape, dtype=dtype)
        if nbytes >= 4 * 1024 * 1024 and len(self._staging_buffers) < 6:
            self._staging_buffers.append(arr)
        return arr

    def _pread_stacked_raw_dtype(
        self, keys: Sequence[str]
    ) -> Tuple[np.ndarray, str]:
        if not keys:
            raise ValueError("stack_raw requires at least one tensor key")
        fds: List[int] = []
        f_offs: List[int] = []
        lens: List[int] = []
        d_offs: List[int] = []
        first_dt: Optional[str] = None
        first_shape: Optional[Tuple[int, ...]] = None
        elem_bytes = 0

        for idx, k in enumerate(keys):
            shard_fname = self._key_to_shard_name.get(k)
            if shard_fname is None:
                raise KeyError(f"Tensor '{k}' not found in safetensors archive")
            sh = self._get_shard(shard_fname)
            fd, abs_off, byte_len, dt, shape = sh.tensor_slice_info(k)
            if idx == 0:
                first_dt = dt
                first_shape = shape
                elem_bytes = byte_len
            else:
                if dt != first_dt or shape != first_shape or byte_len != elem_bytes:
                    raise ValueError(
                        f"Mismatched expert/stacked tensor metadata for '{k}': "
                        f"got ({dt}, {shape}), expected ({first_dt}, {first_shape})"
                    )
            fds.append(fd)
            f_offs.append(abs_off)
            lens.append(byte_len)
            d_offs.append(idx * elem_bytes)

        assert first_dt is not None and first_shape is not None
        n_elem = int(np.prod(first_shape, dtype=np.int64)) if first_shape else 1
        out_shape = (len(keys), *first_shape)

        if first_dt == "BF16":
            if elem_bytes != n_elem * 2:
                raise ValueError(f"BF16 byte length mismatch in stacked read for '{keys[0]}'")
            out = self._acquire_staging_buffer(out_shape, np.dtype(np.uint16))
        elif first_dt == "F32":
            if elem_bytes != n_elem * 4:
                raise ValueError(f"F32 byte length mismatch in stacked read for '{keys[0]}'")
            out = self._acquire_staging_buffer(out_shape, np.dtype(np.float32))
        else:
            np_dt_str = _DTYPE_READERS.get(first_dt)
            if np_dt_str is None:
                raise ValueError(f"Unsupported safetensors dtype '{first_dt}' for key '{keys[0]}'")
            np_dt = np.dtype(np_dt_str)
            if elem_bytes != n_elem * np_dt.itemsize:
                raise ValueError(f"{first_dt} byte length mismatch in stacked read for '{keys[0]}'")
            out = np.empty(out_shape, dtype=np_dt)

        if elem_bytes > 0:
            _get_c_ext().pread_batch(
                fds, f_offs, lens, out.reshape(-1).view(np.uint8), d_offs, 8
            )
            if len(fds) * elem_bytes >= _FADVISE_MIN_SINGLE_BYTES:
                for fd_i, off_i, len_i in zip(fds, f_offs, lens):
                    _drop_file_page_cache(
                        fd_i, off_i, len_i, min_bytes=_FADVISE_MIN_STACK_SLICE_BYTES
                    )
            if first_dt in ("BF16", "F32") and sys.byteorder != "little":
                out.byteswap(inplace=True)
        return out, first_dt

    def stack_raw(self, keys: Sequence[str]) -> np.ndarray:
        """Reads and stacks homogeneous tensors along axis 0 in parallel without intermediate copies."""
        out, dt = self._pread_stacked_raw_dtype(keys)
        if dt in ("BF16", "F32", "F8_E4M3"):
            return out
        if dt in _RAW_INT_DTYPES:
            return np.ascontiguousarray(out.astype(out.dtype.newbyteorder("="), copy=False))
        return out.astype(np.float32, copy=True)

    def stack_f32(self, keys: Sequence[str]) -> np.ndarray:
        """Reads and stacks homogeneous tensors along axis 0 as float32 in parallel."""
        out, dt = self._pread_stacked_raw_dtype(keys)
        if dt == "F32":
            return out
        if dt == "BF16":
            return (out.astype(np.uint32) << np.uint32(16)).view(np.float32)
        if dt == "F8_E4M3":
            return decode_fp8_e4m3_to_f32(out)
        return out.astype(np.float32, copy=True)

    def get_raw(self, key: str) -> np.ndarray:
        shard_fname = self._key_to_shard_name.get(key)
        if shard_fname is None:
            raise KeyError(f"Tensor '{key}' not found in safetensors archive")
        return self._get_shard(shard_fname).read_tensor_raw(key)

    def __getitem__(self, key: str) -> np.ndarray:
        shard_fname = self._key_to_shard_name.get(key)
        if shard_fname is None:
            raise KeyError(f"Tensor '{key}' not found in safetensors archive")
        return self._get_shard(shard_fname).read_tensor_f32(key)

    def __contains__(self, key: object) -> bool:
        return isinstance(key, str) and (key in self._key_to_shard_name)

    def __iter__(self) -> Iterator[str]:
        return iter(self._key_to_shard_name)

    def __len__(self) -> int:
        return len(self._key_to_shard_name)

    def close(self) -> None:
        for sh in self._shards.values():
            sh.close()
        self._shards.clear()
        self._staging_buffers.clear()


class MappedWeightArchive(Mapping[str, np.ndarray]):
    """Lazy key-remapping & tensor-reshaping view over a checkpoint archive."""

    def __init__(
        self,
        source: Mapping[str, np.ndarray],
        key_map: Dict[str, Any],
    ) -> None:
        self._source = source
        self._key_map = key_map

    def get_raw(self, key: str) -> np.ndarray:
        raw_fn = getattr(self._source, "get_raw", None)
        if key not in self._key_map:
            return raw_fn(key) if raw_fn is not None else self._source[key]
        spec = self._key_map[key]
        if isinstance(spec, list):
            stack_raw_fn = getattr(self._source, "stack_raw", None)
            if stack_raw_fn is not None:
                return stack_raw_fn(spec)
            getter = raw_fn if raw_fn is not None else self._source.__getitem__
            return np.stack([getter(k) for k in spec], axis=0)
        if isinstance(spec, tuple):
            src_key, transform = spec
            if callable(src_key):
                return src_key(self._source, True)
            base = raw_fn(src_key) if raw_fn is not None else self._source[src_key]
            return transform(base)
        if callable(spec):
            return spec(self._source, True)
        return raw_fn(spec) if raw_fn is not None else self._source[spec]

    def __getitem__(self, key: str) -> np.ndarray:
        if key not in self._key_map:
            return self._source[key]
        spec = self._key_map[key]
        if isinstance(spec, list):
            stack_f32_fn = getattr(self._source, "stack_f32", None)
            if stack_f32_fn is not None:
                return stack_f32_fn(spec)
            return np.stack([self._source[k] for k in spec], axis=0)
        if isinstance(spec, tuple):
            src_key, transform = spec
            if callable(src_key):
                return src_key(self._source, False)
            return transform(self._source[src_key])
        if callable(spec):
            return spec(self._source, False)
        return self._source[spec]

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, str):
            return False
        if key in self._key_map:
            spec = self._key_map[key]
            if isinstance(spec, list):
                return len(spec) > 0 and all(k in self._source for k in spec)
            if callable(spec):
                return True
            src_key = spec[0] if isinstance(spec, tuple) else spec
            if callable(src_key):
                return True
            return src_key in self._source
        return key in self._source

    def __iter__(self) -> Iterator[str]:
        yielded = set(self._key_map.keys())
        yield from self._key_map.keys()
        for k in self._source:
            if k not in yielded:
                yield k

    def __len__(self) -> int:
        return len(set(self._key_map.keys()) | set(self._source.keys()))


def open_weights_archive(
    weights: Union[str, Path, Mapping[str, np.ndarray]],
    *,
    repo_id: Optional[str] = None,
) -> Mapping[str, np.ndarray]:
    if isinstance(weights, (str, Path)):
        return SafetensorsArchive(weights, repo_id=repo_id)
    if isinstance(weights, Mapping):
        return weights
    raise TypeError(f"Unsupported weights type: {type(weights)}")
