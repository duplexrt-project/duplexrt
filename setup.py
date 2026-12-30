import importlib.util
import os
import shutil
import sys
from pathlib import Path
from setuptools import find_packages, setup

ROOT = Path(__file__).parent.resolve()

CORE_SOURCES = [
    "csrc/core/streams.cpp",
    "csrc/core/state_pool.cpp",
    "csrc/core/scheduler.cpp",
    "csrc/bindings.cpp",
]


def _find_nvcc() -> str | None:
    for env_var in ("CUDA_HOME", "CUDA_PATH"):
        cuda_dir = os.environ.get(env_var)
        if cuda_dir:
            candidate = os.path.join(cuda_dir, "bin", "nvcc")
            if os.path.exists(candidate):
                return candidate
    nvcc_on_path = shutil.which("nvcc")
    if nvcc_on_path is not None:
        return nvcc_on_path
    if os.path.exists("/usr/local/cuda/bin/nvcc"):
        return "/usr/local/cuda/bin/nvcc"
    return None


def build_extensions():
    disable_cuda = os.environ.get("DUPLEXRT_DISABLE_CUDA", "0") == "1"
    force_cuda = os.environ.get("DUPLEXRT_FORCE_CUDA", "0") == "1"
    nvcc_path = None if (sys.platform == "darwin" or disable_cuda) else _find_nvcc()
    if force_cuda and nvcc_path is None:
        raise RuntimeError(
            "DUPLEXRT_FORCE_CUDA=1 was set, but nvcc was not found on PATH, CUDA_HOME, or /usr/local/cuda"
        )
    use_cuda = nvcc_path is not None

    if use_cuda:
        if importlib.util.find_spec("torch") is None:
            raise RuntimeError(
                f"CUDA toolkit detected at '{nvcc_path}', so building duplexrt._C with CUDA requires "
                "PyTorch in the build environment. Install torch first and run "
                "`pip install -e . --no-build-isolation` (or set DUPLEXRT_DISABLE_CUDA=1 for CPU-only core)."
            )
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension, library_paths

        rpaths = [f"-Wl,-rpath,{p}" for p in library_paths()] if sys.platform != "win32" else []
        ext = CUDAExtension(
            name="duplexrt._C",
            sources=CORE_SOURCES + ["csrc/cuda/cuda_ops.cu"],
            include_dirs=[str(ROOT / "csrc")],
            extra_link_args=rpaths,
            extra_compile_args={
                "cxx": ["-O3", "-std=c++20", "-DDUPLEXRT_WITH_CUDA=1"],
                "nvcc": [
                    "-O3",
                    "-std=c++20",
                    "-DDUPLEXRT_WITH_CUDA=1",
                    "--expt-relaxed-constexpr",
                    "--use_fast_math",
                ],
            },
        )
        return [ext], {"build_ext": BuildExtension}

    from pybind11.setup_helpers import Pybind11Extension, build_ext

    cxx_flags = ["-O3", "-std=c++20", "-fvisibility=hidden"]
    link_flags = []
    if sys.platform == "darwin":
        cxx_flags.append("-mmacosx-version-min=14.0")
        link_flags.append("-mmacosx-version-min=14.0")

    ext = Pybind11Extension(
        "duplexrt._C",
        CORE_SOURCES,
        include_dirs=[str(ROOT / "csrc")],
        extra_compile_args=cxx_flags,
        extra_link_args=link_flags,
    )
    return [ext], {"build_ext": build_ext}


ext_modules, cmdclass = build_extensions()

setup(
    packages=find_packages(include=["duplexrt", "duplexrt.*"]),
    ext_modules=ext_modules,
    cmdclass=cmdclass,
)
