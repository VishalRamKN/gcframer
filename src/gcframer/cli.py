"""gcframer command line.

  gcframer render TIMELINE -o out.mp4 [--backend auto|cpu|gpu] [--codec auto|nvenc|x264] [--shots ID,ID] [--frames A:B]
                  [--workers N]
  gcframer sheet  TIMELINE -o sheet.png [--shots ...]     start / middle / end frame of every shot
  gcframer bench  TIMELINE [--frames N] [--backend ...]   compositing speed, no encoding
  gcframer check  TIMELINE                                parse and report shots, frames, missing files
  gcframer lut    -o view.npz --config config.ocio --view AgX   bake a view LUT for EXR layers (needs OpenColorIO)

On the GPU backend, render encodes with NVENC straight from GPU memory when PyNvVideoCodec is installed
(--no-gpu-encode: copy frames to the host and encode through ffmpeg instead). Video layers decode with ffmpeg
on the CPU by default; --video-decode nvdec uses the GPU's decoder. The timeline's audio tracks are mixed by
ffmpeg first (see audio.py) and follow the rendered shots, in sync.

On the CPU backend, render and bench use several worker processes (--workers, default: half the cores, fewer if
memory is short; 1 renders in this process).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

import cv2
import numpy as np

from . import __version__
from .audio import prepare as prepare_audio
from .backends import get_backend
from .encode import Encoder, GPUEncoder, gpu_encoder_available
from .video import probe
from .parallel import ParallelFrames, default_workers
from .render import Renderer, unsupported_image
from .timeline import GroupLayer, ImageLayer, SpriteLayer, TextLayer, Timeline


def _frame_range(tl: Timeline, shots: str | None, frames: str | None):
    if frames:
        a, _, b = frames.partition(":")
        return [(int(a or 0), int(b) if b else tl.frame_count)]
    if shots:
        ids = shots.split(",")
        idx = {s.id: i for i, s in enumerate(tl.shots)}
        missing = [i for i in ids if i not in idx]
        if missing:
            raise SystemExit(f"unknown shot ids: {', '.join(missing)}")
        return [tl.frames_of(idx[i]) for i in ids]
    return [(0, tl.frame_count)]


def _workers(a, tl, be) -> int:
    if be.name != "cpu":
        return 1
    n = getattr(a, "workers", None)
    return default_workers(tl) if n is None else max(1, n)


def _renderer(a, tl, be):
    r = Renderer(tl, be)
    r.video_hwaccel = "cuda" if getattr(a, "video_decode", "cpu") == "nvdec" else None
    return r


def cmd_render(a):
    tl = Timeline.load(a.timeline)
    be = get_backend(a.backend)
    r = _renderer(a, tl, be)
    ranges = _frame_range(tl, a.shots, a.frames)
    with tempfile.TemporaryDirectory(prefix="gcframer-") as work:
        audio, offset = (None, 0.0) if a.no_audio else prepare_audio(tl, ranges, work)
        _render(a, tl, be, r, ranges, audio, offset)


def _render(a, tl, be, r, ranges, audio, offset):
    direct = (be.name == "gpu" and a.codec in ("auto", "nvenc") and not a.no_gpu_encode and r.overlay is None
              and tl.width % 2 == 0 and tl.height % 2 == 0 and gpu_encoder_available())
    n = sum(b - s for s, b in ranges)
    dur = n / tl.fps
    if direct:
        try:
            enc = GPUEncoder(a.output, tl.width, tl.height, tl.fps, a.quality, audio, offset, duration=dur)
        except Exception as e:                       # e.g. a size NVENC refuses: encode through ffmpeg instead
            print(f"gcframer: encoding from GPU memory failed ({str(e).strip().splitlines()[0]}); "
                  "using ffmpeg's encoder", flush=True)
            direct = False
    workers = 1 if direct or r.overlay is not None else _workers(a, tl, be)
    pf = ParallelFrames(tl, workers, video_hwaccel=r.video_hwaccel) if workers > 1 else None
    if direct:
        frames = (enc.write_gpu(r.frame_gpu(g)) for s, b in ranges for g in range(s, b))
    else:
        enc = Encoder(a.output, tl.width, tl.height, tl.fps, a.codec, a.quality, audio, offset, duration=dur)
        # the writer queue (8) is shorter than the GPU's buffer ring (16), so copy=False is safe
        src = pf.frames(ranges) if pf else (r.frame(g, copy=False) for s, b in ranges for g in range(s, b))
        frames = (enc.write(f) for f in src)
    print(f"gcframer {__version__}: {n} frames, {tl.width}x{tl.height}@{tl.fps}, backend {be.name}"
          + (f" ({workers} workers)" if pf else "") + f", codec {enc.codec}", flush=True)
    t0, done = time.time(), 0
    try:
        for _ in frames:
            done += 1
            if a.progress_json and (done % 12 == 0 or done == n):
                el = time.time() - t0
                print(json.dumps({"done": done, "total": n, "fps": round(done / el, 2)}), flush=True)
            elif not a.quiet and (done % 240 == 0 or done == n):
                el = time.time() - t0
                print(f"  {done}/{n}  {done / el:.1f} fps  eta {(n - done) / max(done / el, 1e-9):.0f} s", flush=True)
    finally:
        if pf:
            pf.close()
        enc.close()
        r.close()
    el = time.time() - t0
    print(f"wrote {a.output}: {n} frames in {el:.1f} s ({n / el:.1f} fps)")
    warn_gaps(pf.gaps if pf else r.gaps)


def warn_gaps(gaps):
    for sid, (gap, f0, f1) in gaps.items():
        print(f"warning: shot {sid!r}: the 3D move goes past the edge of the still: up to {100 * gap:.1f}% of the "
              f"frame uncovered (frames {f0}-{f1}); render the still with more overscan or make the move smaller",
              flush=True)


def cmd_sheet(a):
    tl = Timeline.load(a.timeline)
    r = _renderer(a, tl, get_backend(a.backend))
    ids = a.shots.split(",") if a.shots else [s.id for s in tl.shots]
    idx = {s.id: i for i, s in enumerate(tl.shots)}
    tw, th = 480, round(480 * tl.height / tl.width)
    rows = []
    for sid in ids:
        f0, f1 = tl.frames_of(idx[sid])
        f1 -= 1
        tiles = [cv2.resize(r.frame(int(f0 + (f1 - f0) * k)), (tw, th), interpolation=cv2.INTER_AREA) for k in (.04, .5, .96)]
        row = np.ascontiguousarray(np.hstack(tiles)[..., ::-1])
        cv2.putText(row, sid or str(idx[sid]), (8, 28), cv2.FONT_HERSHEY_SIMPLEX, .9, (0, 255, 255), 2)
        rows.append(row)
    cv2.imwrite(a.output, np.vstack(rows))
    print(f"wrote {a.output} ({len(rows)} shots)")


def cmd_bench(a):
    tl = Timeline.load(a.timeline)
    be = get_backend(a.backend)
    r = _renderer(a, tl, be)
    n = min(a.frames, tl.frame_count)
    step = max(1, tl.frame_count // n)
    fr = list(range(0, tl.frame_count, step))[:n]
    workers = _workers(a, tl, be)
    if workers > 1:                      # contiguous frames, as render does (chunks per worker)
        with ParallelFrames(tl, workers, video_hwaccel=r.video_hwaccel) as pf:
            for _ in pf.frames([(0, min(workers * pf.chunk, n))]):
                pass                     # warm-up: worker start, asset loads
            t0 = time.time()
            for _ in pf.frames([(0, n)]):
                pass
            el = time.time() - t0
        print(f"{be.name} ({workers} workers): {n} frames {tl.width}x{tl.height}, {el / n * 1000:.1f} ms/frame "
              f"({n / el:.1f} fps)")
        return
    for g in fr[:3]:
        r.frame(g)                       # warm-up: kernel compile, asset upload
    be.sync()
    t0 = time.time()
    for g in fr:
        r.frame(g)
    be.sync()
    el = time.time() - t0
    print(f"{be.name}: {len(fr)} frames {tl.width}x{tl.height}, {el / len(fr) * 1000:.1f} ms/frame ({len(fr) / el:.1f} fps)")


def cmd_check(a):
    tl = Timeline.load(a.timeline)
    missing = []

    def walk(layers):
        for L in layers:
            if isinstance(L, GroupLayer):
                walk(L.layers)
            elif isinstance(L, ImageLayer):
                missing.extend(p for p in (L.sequence or [L.src]) if not os.path.exists(p))
                missing.extend(filter(None, (unsupported_image(p, L.lut is not None) for p in (L.sequence or [L.src]))))
                if L.lut and not os.path.exists(L.lut) and L.lut not in missing:
                    missing.append(L.lut)
                if L.video and os.path.exists(L.src):
                    try:
                        probe(L.src)
                    except (RuntimeError, ValueError, FileNotFoundError) as e:
                        missing.append(f"{L.src} (unreadable: {e})")
            elif isinstance(L, SpriteLayer):
                missing.extend(p for p in L.frames + ([L.mask] if L.mask else []) if not os.path.exists(p))
                missing.extend(filter(None, map(unsupported_image, L.frames + ([L.mask] if L.mask else []))))
            elif isinstance(L, TextLayer) and L.font and not os.path.exists(L.font):
                try:                                     # not a file: may still be a system font name
                    from PIL import ImageFont
                    ImageFont.truetype(L.font, 12)
                except (ImportError, OSError):
                    missing.append(f"font {L.font}")
    for s in tl.shots:
        walk(s.layers)
    for t in tl.audio_tracks:
        if not os.path.exists(t.src) and t.src not in missing:
            missing.append(t.src)
    print(f"{len(tl.shots)} shots, {tl.duration:.2f} s, {tl.frame_count} frames at {tl.width}x{tl.height}@{tl.fps}")
    if missing:
        print("missing or unusable files:\n  " + "\n  ".join(missing))
        sys.exit(1)
    print("all files present")


def cmd_lut(a):
    from .lut import HI, LO, bake_ocio, save_view_lut
    try:
        import PyOpenColorIO  # noqa: F401
    except ImportError:
        raise SystemExit('gcframer lut needs OpenColorIO: pip install "gcframer[ocio]"')
    if not a.config and not os.environ.get("OCIO"):
        raise SystemExit("give --config (an OpenColorIO config.ocio) or set $OCIO")
    table = bake_ocio(a.config, a.display, a.view, a.look, a.exposure, a.gamma, a.source)
    save_view_lut(a.output, table, LO, HI)
    print(f"wrote {a.output}: {a.display} / {a.view}" + (f" / {a.look}" if a.look else "")
          + (f", exposure {a.exposure:+g}" if a.exposure else "") + (f", gamma {a.gamma:g}" if a.gamma != 1 else ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="gcframer", description="GPU compositor that turns stills into motion video.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, out=True):
        sp.add_argument("timeline")
        if out:
            sp.add_argument("-o", "--output", required=True)
        sp.add_argument("--backend", default="auto", choices=["auto", "cpu", "gpu"])
        sp.add_argument("--video-decode", default="cpu", choices=["cpu", "nvdec"],
                        help="decoder for video layers: ffmpeg on the CPU, or NVIDIA NVDEC")
        sp.add_argument("--workers", type=int, default=None,
                        help="CPU backend: worker processes (default: half the cores, fewer if memory is short)")

    sp = sub.add_parser("render", help="render to a video file")
    common(sp)
    sp.add_argument("--codec", default="auto", choices=["auto", "nvenc", "x264"])
    sp.add_argument("--quality", type=int, help="NVENC cq / x264 crf (default 18 / 16)")
    sp.add_argument("--no-gpu-encode", action="store_true",
                    help="with NVENC, copy frames to the host and encode through ffmpeg instead of straight from GPU memory")
    sp.add_argument("--shots", help="comma-separated shot ids")
    sp.add_argument("--frames", help="frame range A:B (end exclusive)")
    sp.add_argument("--no-audio", action="store_true")
    sp.add_argument("-q", "--quiet", action="store_true")
    sp.add_argument("--progress-json", action="store_true",
                    help='print progress as JSON lines {"done", "total", "fps"} (for tools such as the Blender add-on)')
    sp.set_defaults(fn=cmd_render)

    sp = sub.add_parser("sheet", help="contact sheet: start / middle / end of each shot")
    common(sp)
    sp.add_argument("--shots")
    sp.set_defaults(fn=cmd_sheet)

    sp = sub.add_parser("bench", help="compositing speed without encoding")
    common(sp, out=False)
    sp.add_argument("--frames", type=int, default=120)
    sp.set_defaults(fn=cmd_bench)

    sp = sub.add_parser("check", help="validate a timeline")
    sp.add_argument("timeline")
    sp.set_defaults(fn=cmd_check)

    sp = sub.add_parser("lut", help="bake a view LUT (scene-linear EXR -> display) from an OpenColorIO config")
    sp.add_argument("-o", "--output", required=True, help="the view LUT to write (.npz)")
    sp.add_argument("--config", help="config.ocio (default: $OCIO). Blender's is <blender>/<version>/datafiles/"
                                     "colormanagement/config.ocio")
    sp.add_argument("--display", default="sRGB")
    sp.add_argument("--view", default="Standard", help='e.g. "AgX", "Filmic", "Standard"')
    sp.add_argument("--look", default=None, help='e.g. "AgX - Punchy"')
    sp.add_argument("--exposure", type=float, default=0.0, help="stops")
    sp.add_argument("--gamma", type=float, default=1.0)
    sp.add_argument("--source", default=None, help="input colour space (default: the config's scene_linear)")
    sp.set_defaults(fn=cmd_lut)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
