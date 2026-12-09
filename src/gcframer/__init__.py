"""gcframer (GPU compositing framer): turn stills, image sequences and video clips into finished video, composited on the GPU.

    from gcframer import Timeline, Renderer, get_backend
    tl = Timeline.load("timeline.yaml")
    r = Renderer(tl, get_backend("auto"))
    frame = r.frame(0)          # (H, W, 3) uint8 RGB numpy array (a copy you can keep)
    gpu = r.frame_gpu(0)        # float32 0..1, still in GPU memory on the GPU backend
"""
__version__ = "0.6.0"

from .backends import CPUBackend, get_backend  # noqa: E402
from .render import Renderer  # noqa: E402
from .timeline import Anim, Timeline  # noqa: E402

__all__ = ["Timeline", "Renderer", "Anim", "get_backend", "CPUBackend", "__version__"]
