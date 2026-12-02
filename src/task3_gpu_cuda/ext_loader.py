
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
CSRC = HERE / "csrc"
EXT_NAME = "full_vocab_checker"
_EXT = None


def max_text():
    """Max code points of (generated text + one piece) the kernel supports."""
    return int(os.environ.get("GPU_CHECK_MAX_TEXT", "4096"))


def _arch_list():
    import torch
    arch = os.environ.get("TORCH_CUDA_ARCH_LIST")
    if not arch:
        major, minor = torch.cuda.get_device_capability()
        arch = f"{major}.{minor}"
        os.environ["TORCH_CUDA_ARCH_LIST"] = arch
    return arch


def load_extension(verbose=False):
    """Compile (first time) and import the extension; cached per process."""
    global _EXT
    if _EXT is not None:
        return _EXT
    import torch
    from torch.utils.cpp_extension import load
    if not torch.cuda.is_available():
        raise RuntimeError("full_vocab_gpu needs a CUDA GPU (torch.cuda.is_available() is False)")
    arch = _arch_list()
    tag = "sm_" + arch.replace(".", "").replace(" ", "_").replace(";", "_").replace("+PTX", "ptx")
    build_dir = HERE / "build" / f"{tag}_maxtext{max_text()}"
    build_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    print(f"[ext] building/loading {EXT_NAME} (TORCH_CUDA_ARCH_LIST={arch}) in {build_dir}",
          flush=True)
    _EXT = load(
        name=EXT_NAME,
        sources=[str(CSRC / "bindings.cpp"), str(CSRC / "checker_kernel.cu")],
        extra_cflags=["-O3"],
        extra_cuda_cflags=["-O3", "-lineinfo", f"-DMAX_TEXT={max_text()}"],
        extra_include_paths=[str(CSRC)],
        build_directory=str(build_dir),
        verbose=verbose,
    )
    print(f"[ext] ready in {time.perf_counter() - t0:.1f}s", flush=True)
    return _EXT


if __name__ == "__main__":
    load_extension(verbose="-v" in sys.argv)
