"""CUDA C++ sources of the GPU kernels, compiled at run time by CuPy (NVRTC)."""
from importlib.resources import files


def kernel_source(*names: str) -> str:
    """The named .cu files of this package, joined in order into one compilation unit."""
    return "\n".join(files(__name__).joinpath(n).read_text(encoding="utf-8") for n in names)
