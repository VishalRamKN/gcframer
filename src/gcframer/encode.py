"""Video output.

Encoder: raw RGB frames piped to ffmpeg, H.264 out with NVENC (GPU) when available, libx264 otherwise. A writer
thread feeds ffmpeg so encoding overlaps with compositing.

GPUEncoder: NVENC straight from GPU memory (PyNvVideoCodec). The renderer's float frame is converted to NV12 by a
CUDA kernel and encoded on the GPU; only the compressed stream leaves it, and ffmpeg just puts it (and the audio)
into the container. Both write BT.709, limited-range video, tagged as such."""
from __future__ import annotations

import functools
import queue
import shutil
import subprocess
import threading

import numpy as np

from .kernels import kernel_source


@functools.lru_cache(maxsize=None)
def has_encoder(name: str) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    out = subprocess.run(["ffmpeg", "-hide_banner", "-encoders"], capture_output=True, text=True).stdout
    if f" {name} " not in out:
        return False
    # listed is not enough (no NVIDIA driver -> fails at open): try one tiny frame
    r = subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-f", "lavfi", "-i", "color=black:s=256x256:d=0.04",
                        "-frames:v", "1", "-c:v", name, "-f", "null", "-"], capture_output=True)
    return r.returncode == 0


def _audio_end(duration):
    """Stop at the video's length (the audio is padded to reach it). -shortest would do, but with a raw H.264
    input (no timestamps, the GPU path) ffmpeg 7 drops the audio stream altogether."""
    return ["-t", f"{duration:.6f}"] if duration else ["-shortest"]


BT709_TAGS = ["-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-color_range", "tv"]


def codec_args(codec: str, quality: int | None):
    if codec == "auto":
        codec = "nvenc" if has_encoder("h264_nvenc") else "x264"
    if codec == "nvenc":
        q = 18 if quality is None else quality
        return codec, ["-c:v", "h264_nvenc", "-preset", "p7", "-tune", "hq", "-rc", "vbr", "-cq", str(q), "-b:v", "0",
                       "-spatial-aq", "1", "-bf", "3"]
    if codec == "x264":
        q = 16 if quality is None else quality
        return codec, ["-c:v", "libx264", "-preset", "medium", "-crf", str(q)]
    raise ValueError(f"unknown codec {codec!r} (auto, nvenc, x264)")


class Encoder:
    def __init__(self, path: str, width: int, height: int, fps: int, codec: str = "auto", quality: int | None = None,
                 audio: str | None = None, audio_offset: float = 0.0, queue_size: int = 8,
                 duration: float | None = None):
        self.codec, cargs = codec_args(codec, quality)
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}",
               "-r", str(fps), "-i", "-"]
        if audio:
            if audio_offset:
                cmd += ["-ss", f"{audio_offset:.6f}"]
            cmd += ["-i", audio]
        cmd += cargs + ["-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p,setparams=color_primaries=bt709:color_trc=bt709:colorspace=bt709:range=tv"] + BT709_TAGS
        if audio:
            cmd += ["-af", "apad", "-c:a", "aac", "-b:a", "320k"] + _audio_end(duration)
        cmd += ["-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.q: queue.Queue = queue.Queue(queue_size)
        self.err: BaseException | None = None
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def _run(self):
        try:
            while (f := self.q.get()) is not None:
                self.proc.stdin.write(memoryview(f))
        except BaseException as e:      # broken pipe: ffmpeg died; reported in close()
            self.err = e
            while self.q.get() is not None:
                pass

    def write(self, frame):
        if self.err:
            raise RuntimeError(f"ffmpeg stopped: {self.err}")
        self.q.put(frame)

    def close(self):
        self.q.put(None)
        self.t.join()
        try:
            self.proc.stdin.close()
        except BrokenPipeError:
            pass
        rc = self.proc.wait()
        if rc != 0 or self.err:
            raise RuntimeError(f"ffmpeg failed (exit {rc}): {self.err or ''}")




def _nvenc_args(quality, fps):
    q = 18 if quality is None else quality
    # No B-frames: a raw H.264 stream with B-frames loses its last frames' timestamps when ffmpeg muxes it.
    # P5, not P7: same size and quality on the demo, and P7's extra GPU work slows the compositing beside it.
    return dict(codec="h264", fps=fps, preset="P5", tuning_info="high_quality", rc="vbr", cq=q, bf=0, aq=1, gop=250)


@functools.lru_cache(maxsize=None)
def gpu_encoder_available() -> bool:
    """PyNvVideoCodec and CuPy importable, NVENC opens, and ffmpeg is there to write the container."""
    if not shutil.which("ffmpeg"):
        return False
    try:
        import cupy  # noqa: F401
        import PyNvVideoCodec as nvc
        enc = nvc.CreateEncoder(256, 256, "NV12", False, **_nvenc_args(None, 24))
        enc.EndEncode()
        return True
    except Exception:
        return False


class GPUEncoder:
    codec = "nvenc, from GPU memory"

    def __init__(self, path: str, width: int, height: int, fps: int, quality: int | None = None,
                 audio: str | None = None, audio_offset: float = 0.0, duration: float | None = None):
        import cupy as cp
        import PyNvVideoCodec as nvc
        if width % 2 or height % 2:
            raise ValueError("encoding from GPU memory needs an even width and height")
        self.cp, self.W, self.H = cp, width, height
        # Same CUDA context as the renderer (no context switches), own stream (encoding overlaps compositing).
        self.stream = cp.cuda.Stream(non_blocking=True)
        self.enc = nvc.CreateEncoder(width, height, "NV12", False, cudacontext=cp.cuda.driver.ctxGetCurrent(),
                                     cudastream=self.stream.ptr, **_nvenc_args(quality, fps))
        self.kernel = cp.RawKernel(kernel_source("nv12.cu"), "rgb_to_nv12")
        # Two NV12 buffers: the renderer fills one while a writer thread has NVENC encode the other.
        self.bufs = []
        for _ in range(2):
            nv12 = cp.empty((height * 3 // 2, width), cp.uint8)
            self.bufs.append(_NV12Frame(nv12, [nv12[:height].reshape(height, width, 1),
                                               nv12[height:].reshape(height // 2, width // 2, 2)]))
        self.free: queue.Queue = queue.Queue()
        for b in self.bufs:
            self.free.put(b)
        self.todo: queue.Queue = queue.Queue()
        self.err: BaseException | None = None
        cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "h264", "-r", str(fps), "-i", "-"]
        if audio:
            if audio_offset:
                cmd += ["-ss", f"{audio_offset:.6f}"]
            cmd += ["-i", audio]
        cmd += ["-map", "0:v:0", "-c:v", "copy", "-bsf:v",
                "h264_metadata=colour_primaries=1:transfer_characteristics=1:matrix_coefficients=1:video_full_range_flag=0"]
        if audio:
            cmd += ["-map", "1:a:0", "-af", "apad", "-c:a", "aac", "-b:a", "320k"] + _audio_end(duration)
        cmd += ["-movflags", "+faststart", path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        self.t = threading.Thread(target=self._run, daemon=True)
        self.t.start()

    def write_gpu(self, frame):
        """Encode one (H, W, 3) float32 0..1 RGB frame held in GPU memory."""
        if self.err:
            raise RuntimeError(f"GPU encoding failed: {self.err}")
        cp = self.cp
        B = cp.ascontiguousarray(frame, dtype=cp.float32)
        W, H = self.W, self.H
        buf = self.free.get()                          # wait until the writer has finished with it
        self.kernel(((W // 2 + 15) // 16, (H // 2 + 15) // 16), (16, 16),
                    (B, buf.nv12, buf.planes[1], np.int32(W), np.int32(H)))
        cp.cuda.get_current_stream().synchronize()     # NVENC reads the buffer on its own stream
        self.todo.put(buf)

    def _run(self):
        while (buf := self.todo.get()) is not None:
            try:
                if self.err is None:
                    self._out(self.enc.Encode(buf))
            except BaseException as e:
                self.err = e
            self.free.put(buf)

    def _out(self, packets):
        try:
            for p in packets:
                self.proc.stdin.write(p["data"])
        except BrokenPipeError as e:
            raise RuntimeError("ffmpeg stopped while muxing") from e

    def close(self):
        self.todo.put(None)
        self.t.join()
        try:
            if self.err is None:
                self._out(self.enc.EndEncode())
        finally:
            try:
                self.proc.stdin.close()
            except BrokenPipeError:
                pass
            rc = self.proc.wait()
        if self.err is not None:
            raise RuntimeError(f"GPU encoding failed: {self.err}")
        if rc != 0:
            raise RuntimeError(f"ffmpeg failed while muxing (exit {rc})")


class _NV12Frame:
    """An NV12 buffer in GPU memory, in the form PyNvVideoCodec takes device frames: cuda() gives the planes,
    luma (H, W, 1) and chroma (H/2, W/2, 2)."""
    __slots__ = ("nv12", "planes")

    def __init__(self, nv12, planes):
        self.nv12, self.planes = nv12, planes

    def cuda(self):
        return self.planes
