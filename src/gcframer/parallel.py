"""Render frames on several CPU cores at once.

The CPU backend spends most of a frame in numpy, which uses about three cores at best. Here worker processes each
own a Renderer and render contiguous chunks of frames; the frames come back in order, ready for the encoder. Workers
are started with "spawn" on every platform (the same behaviour on Linux, macOS and Windows; no forked threads).

Each worker keeps its own copy of the stills it uses, so memory grows with the number of workers: the default count
is limited by the free memory as well as the cores.
"""
from __future__ import annotations

import multiprocessing as mp
import os
from collections import deque
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np

_R = None                     # the worker's Renderer


def _init(tl, threads, video_hwaccel, budget):
    global _R
    from .backends import CPUBackend
    from .render import Renderer
    cv2.setNumThreads(threads)
    _R = Renderer(tl, CPUBackend(), budget_bytes=budget)
    _R.video_hwaccel = video_hwaccel


def _chunk(a, b):
    frames = np.stack([_R.frame(g, copy=False) for g in range(a, b)])
    return frames, _R.gaps


def _available_memory() -> int | None:
    try:
        with open("/proc/meminfo") as f:
            for line in f:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024
    except OSError:
        pass
    try:
        import psutil                                  # macOS, Windows (optional)
        return psutil.virtual_memory().available
    except ImportError:
        return None


def default_workers(tl, per_worker: int | None = None) -> int:
    """Cores / 2 (numpy and OpenCV still use a few threads each), at most what the free memory allows, at least 1."""
    n = max(1, (os.cpu_count() or 2) // 2)
    mem = _available_memory()
    if mem:
        per = per_worker or (600 << 20) + tl.width * tl.height * 3 * 4 * 12
        n = min(n, max(1, int(mem * 0.7) // per))
    return n


class ParallelFrames:
    """Frames [a, b) of a timeline rendered by `workers` processes, yielded in order as (H, W, 3) uint8 arrays.

        with ParallelFrames(tl, 6) as pf:
            for frame in pf.frames([(0, 240)]):
                encoder.write(frame)
    """

    def __init__(self, tl, workers: int, chunk: int | None = None, video_hwaccel=None, threads: int = 2,
                 budget_bytes: int = 1024 << 20):
        self.tl, self.workers = tl, max(1, workers)
        self.chunk = chunk or max(4, min(24, round(tl.fps / 2)))
        self.gaps: dict = {}
        self._ex = ProcessPoolExecutor(self.workers, mp_context=mp.get_context("spawn"), initializer=_init,
                                       initargs=(tl, threads, video_hwaccel, budget_bytes))

    def frames(self, ranges):
        jobs = [(s, min(s + self.chunk, b)) for a, b in ranges for s in range(a, b, self.chunk)]
        ahead = deque()
        it = iter(jobs)
        for job in it:                                  # keep every worker busy plus one chunk queued each
            ahead.append(self._ex.submit(_chunk, *job))
            if len(ahead) >= 2 * self.workers:
                break
        while ahead:
            frames, gaps = ahead.popleft().result()
            for sid, (gap, f0, f1) in gaps.items():
                rec = self.gaps.setdefault(sid, [0.0, f0, f1])
                rec[0], rec[1], rec[2] = max(rec[0], gap), min(rec[1], f0), max(rec[2], f1)
            nxt = next(it, None)
            if nxt is not None:
                ahead.append(self._ex.submit(_chunk, *nxt))
            yield from frames

    def close(self):
        self._ex.shutdown(wait=True, cancel_futures=True)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
