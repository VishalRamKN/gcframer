"""Frame renderer: timeline + backend -> 8-bit RGB frames on the host (Renderer.frame), or float frames left in
GPU memory for encoding there (Renderer.frame_gpu). The per-pixel arithmetic is written once with `xp` (numpy on
the CPU backend, cupy on the GPU backend)."""
from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from typing import Callable, Optional

import cv2
import numpy as np

from .timeline import GroupLayer, ImageLayer, ParticlesLayer, Shot, SpriteLayer, TextLayer, Timeline, smoothstep


def ease(u):
    return float(smoothstep(u))


class Assets:
    """Images loaded once, kept on the backend (GPU memory for the GPU backend), least recently used dropped first."""

    def __init__(self, backend, budget_bytes: int = 1536 << 20):
        self.be, self.budget, self.used = backend, budget_bytes, 0
        self.cache: OrderedDict = OrderedDict()
        self._pool = None
        self._pending: dict = {}

    def preload(self, paths, premultiply: bool = True, gray: bool = False, conv=None):
        """Start decoding files in background threads (image sequences: the frames coming up next)."""
        for path in paths:
            key = (path, premultiply, gray, conv)
            if key in self.cache or key in self._pending:
                continue
            if self._pool is None:
                self._pool = ThreadPoolExecutor(max_workers=4, thread_name_prefix="decode")
            self._pending[key] = self._pool.submit(read_image, path, gray, conv)

    def get(self, path: str, premultiply: bool = True, gray: bool = False, conv=None):
        key = (path, premultiply, gray, conv)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        fut = self._pending.pop(key, None)
        arr = fut.result() if fut is not None else read_image(path, gray, conv)
        img = self.be.image(arr, premultiply)
        self.put(key, img)
        return img

    def put(self, key, img):
        self.cache[key] = img
        self.used += img.nbytes
        while self.used > self.budget and len(self.cache) > 1:
            _, old = self.cache.popitem(last=False)
            self.used -= old.nbytes


LINEAR_EXTS = (".hdr", ".pfm")
DISPLAY_HINT = ("gcframer expects display-referred 8- or 16-bit images (sRGB or AgX view transform baked in), "
                "e.g. PNG, or OpenEXR with a view LUT; see docs/blender.md")


def unsupported_image(path: str, has_lut: bool = True) -> Optional[str]:
    """Why `path` can't be used as an image layer, judging by its extension (None if it looks fine)."""
    p = path.lower()
    if p.endswith(LINEAR_EXTS):
        return f"{path}: linear/HDR images other than OpenEXR are not supported; {DISPLAY_HINT}"
    if p.endswith(".exr"):
        from . import exr
        if not exr.available():
            return f"{path}: {exr.HINT}"
        if not has_lut:
            return (f"{path}: an EXR is scene-linear and needs a view LUT to look right: set `lut` on the layer "
                    "or `view_lut` on the timeline (the Blender add-on writes one; or bake one with `gcframer lut`)")
    return None


def read_image(path: str, gray: bool = False, conv=None) -> np.ndarray:
    """An image file as RGB(A) (or gray) uint8/uint16. conv = (lut path or None, exposure, EXR layer or None):
    an EXR goes through exposure and the view LUT; any other image through the LUT (a display-to-display grade)."""
    lut_path, exposure, layer = conv or (None, 0.0, None)
    why = unsupported_image(path, has_lut=lut_path is not None)
    if why:
        raise ValueError(why)
    if path.lower().endswith(".exr"):
        from . import exr
        from .lut import load as load_lut
        rgba = exr.color(exr.read(path), layer, path)
        out = exr.to_display(rgba, load_lut(lut_path), exposure)
        return out[..., 0] if gray else out
    a = _read_display(path, gray)
    if lut_path:
        from .lut import load as load_lut
        one = np.float32(np.iinfo(a.dtype).max)
        rgb = load_lut(lut_path).apply(a[..., :3].astype(np.float32) / one)
        a = np.concatenate([np.round(np.clip(rgb, 0, 1) * 65535).astype(np.uint16),
                            (a[..., 3:].astype(np.float32) / one * 65535).round().astype(np.uint16)], axis=-1)
    return a


def read_depth(path: str, layer=None) -> np.ndarray:
    """Planar depth (h, w) float32 from an EXR's Z pass (of a render layer) or a .npy file."""
    if path.lower().endswith(".npy"):
        Z = np.load(path)
        if Z.ndim != 2:
            raise ValueError(f"{path}: depth must be a 2D array")
        return Z.astype(np.float32)
    if path.lower().endswith(".exr"):
        from . import exr
        Z = exr.depth(exr.read(path), layer)
        if Z is None:
            raise ValueError(f"{path}: no depth (Z) pass{' for layer ' + repr(layer) if layer else ''}; in Blender, "
                             "enable View Layer > Passes > Z")
        return Z
    raise ValueError(f"{path}: depth files are .exr (Z pass) or .npy")


def _read_display(path: str, gray: bool = False) -> np.ndarray:
    a = cv2.imread(path, cv2.IMREAD_UNCHANGED)
    if a is None:
        import os
        if os.path.exists(path):
            raise ValueError(f"{path}: could not decode the image")
        raise FileNotFoundError(path)
    if a.dtype not in (np.uint8, np.uint16):
        raise ValueError(f"{path}: {a.dtype} pixels are not supported; {DISPLAY_HINT}")
    if gray:
        return a if a.ndim == 2 else a[..., 0]
    if a.ndim == 2:
        return cv2.cvtColor(a, cv2.COLOR_GRAY2RGB)
    return cv2.cvtColor(a, cv2.COLOR_BGRA2RGBA if a.shape[2] == 4 else cv2.COLOR_BGR2RGB)


def plate_transform(w, h, W, H, z, px, py, fit="cover"):
    """Forward 2x3 map (plate pixels -> screen): cover (fill the frame) or contain (letterbox) fit, zoomed by z,
    panned by px, py in -1..1 of the spare room."""
    s = (max(W / w, H / h) if fit == "cover" else min(W / w, H / h)) * z
    mx, my = (w * s - W) / 2, (h * s - H) / 2
    return np.array([[s, 0, -mx - px * mx], [0, s, -my - py * my]], np.float64)


def invert(M):
    s, tx, ty, sy = M[0, 0], M[0, 2], M[1, 2], M[1, 1]
    return np.array([[1 / s, 0, -tx / s], [0, 1 / sy, -ty / sy]], np.float64)


def _lowbias32(xp, x):
    x = x ^ (x >> xp.uint32(16))
    x = x * xp.uint32(0x7FEB352D)
    x = x ^ (x >> xp.uint32(15))
    x = x * xp.uint32(0x846CA68B)
    return x ^ (x >> xp.uint32(16))


def hash_noise(xp, h: int, w: int, seed: int, frame: int):
    """Standard-normal noise from a counter hash: the same numbers on numpy and cupy, no RNG state."""
    base = xp.uint32((frame * 2654435761 + seed * 2246822519 + 374761393) & 0xFFFFFFFF)
    i = xp.arange(h * w, dtype=xp.uint32) * xp.uint32(2) + base
    u1 = ((_lowbias32(xp, i) >> xp.uint32(8)).astype(xp.float32) + 0.5) * np.float32(2 ** -24)
    u2 = ((_lowbias32(xp, i + xp.uint32(1)) >> xp.uint32(8)).astype(xp.float32) + 0.5) * np.float32(2 ** -24)
    n = xp.sqrt(np.float32(-2) * xp.log(u1)) * xp.cos(np.float32(2 * np.pi) * u2)
    return n.reshape(h, w, 1).astype(xp.float32)


def _box(x0, y0, x1, y1, W, H, align):
    """Screen box (ints, clipped to the frame, start snapped to multiples of align) or None when off screen."""
    x0 = max(0, int(np.floor(x0 / align)) * align)
    y0 = max(0, int(np.floor(y0 / align)) * align)
    x1 = min(W, x0 + int(np.ceil((x1 - x0) / align)) * align)
    y1 = min(H, y0 + int(np.ceil((y1 - y0) / align)) * align)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def rasterize_text(L: TextLayer, W: int, H: int):
    """Draw a text layer once on the host: (h, w, 4) float32 masks [backing, shadow, stroke, fill] and the offset
    of their top-left corner from the layer's position point, in pixels."""
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as e:
        raise RuntimeError("text layers need Pillow: pip install pillow") from e
    px = max(1, round(L.size * H))
    try:
        font = ImageFont.truetype(L.font, px) if L.font else ImageFont.load_default(px)
    except OSError as e:
        raise FileNotFoundError(f"font {L.font!r} not found") from e
    sw = max(1, round(L.stroke["width"] * H)) if L.stroke else 0
    lines = L.text.split("\n")
    asc, desc = font.getmetrics()
    lh = px * L.line_spacing
    widths = [font.getlength(t) for t in lines]
    bw, bh = max(widths), asc + (len(lines) - 1) * lh + desc          # layout box, top at -asc (first baseline at 0)
    ax, ay = L.anchor[0] * bw, -asc + L.anchor[1] * bh
    xs = [{"left": 0.0, "center": (bw - w) / 2, "right": bw - w}[L.align] for w in widths]
    ys = [i * lh for i in range(len(lines))]
    probe = ImageDraw.Draw(Image.new("L", (1, 1)))
    ink = np.array([probe.textbbox((x, y), t, font=font, anchor="ls", stroke_width=sw) for t, x, y in zip(lines, xs, ys) if t]
                   or [(0, -asc, 0, desc)], np.float64)
    x0, y0, x1, y1 = ink[:, 0].min(), ink[:, 1].min(), ink[:, 2].max(), ink[:, 3].max()
    if L.shadow:
        dx, dy = L.shadow["offset"][0] * H, L.shadow["offset"][1] * H
        r = 3 * L.shadow["blur"] * H + 2
        x0, y0, x1, y1 = min(x0, x0 + dx - r), min(y0, y0 + dy - r), max(x1, x1 + dx + r), max(y1, y1 + dy + r)
    if L.backing:
        pw, ph = L.backing["padding"][0] * H, L.backing["padding"][1] * H
        r = 3 * L.backing["softness"] * H + 2
        x0, y0 = min(x0, -pw - r), min(y0, -asc - ph - r)
        x1, y1 = max(x1, bw + pw + r), max(y1, -asc + bh + ph + r)
    cx, cy = int(np.floor(x0)), int(np.floor(y0))
    cw, ch = int(np.ceil(x1)) - cx + 1, int(np.ceil(y1)) - cy + 1

    def draw(stroke):
        im = Image.new("L", (cw, ch), 0)
        d = ImageDraw.Draw(im)
        for t, x, y in zip(lines, xs, ys):
            d.text((x - cx, y - cy), t, font=font, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
        return np.asarray(im, np.float32) / 255

    M = np.zeros((ch, cw, 4), np.float32)
    M[..., 3] = draw(0)
    outline = draw(sw) if sw else M[..., 3]
    if sw:
        M[..., 2] = outline
    if L.shadow:
        sh = cv2.warpAffine(outline, np.float32([[1, 0, dx], [0, 1, dy]]), (cw, ch), flags=cv2.INTER_LINEAR)
        if L.shadow["blur"] > 0:
            sh = cv2.GaussianBlur(sh, (0, 0), L.shadow["blur"] * H)
        M[..., 1] = np.clip(sh * L.shadow["gain"], 0, 1)
    if L.backing:
        bk = np.zeros((ch, cw), np.float32)
        bx0, by0 = int(round(-pw - cx)), int(round(-asc - ph - cy))
        bx1, by1 = int(round(bw + pw - cx)), int(round(-asc + bh + ph - cy))
        bk[max(by0, 0):by1, max(bx0, 0):bx1] = 1
        if L.backing["softness"] > 0:
            bk = cv2.GaussianBlur(bk, (0, 0), L.backing["softness"] * H)
        M[..., 0] = bk
    return M, cx - ax, cy - ay


def text_alpha(L: TextLayer, lt: float, duration: float) -> float:
    """Visibility of a text layer at shot time lt: opacity times its fade in / out between start and end."""
    end = L.end if L.end is not None else duration
    if lt < L.start or lt >= end:
        return 0.0
    a = float(L.opacity(lt))
    if L.fade_in > 0:
        a *= ease((lt - L.start) / L.fade_in)
    if L.fade_out > 0:
        a *= 1 - ease((lt - (end - L.fade_out)) / L.fade_out)
    return a


class Renderer:
    def __init__(self, tl: Timeline, backend, overlay: Optional[Callable] = None, budget_bytes: int = 1536 << 20):
        """overlay(shot, frame_index, rgb_uint8_host) -> rgb: optional hook for text or anything drawn on the host."""
        self.tl, self.be, self.xp = tl, backend, backend.xp
        self.assets = Assets(backend, budget_bytes)
        self.overlay = overlay
        self.W, self.H = tl.width, tl.height
        self._ember_seeds: dict = {}
        self._text_masks: dict = {}
        self._videos: dict = {}
        self._gaps: list = []              # 3D plates: (shot id, frame, uncovered share), read lazily (no GPU sync)
        self.video_hwaccel = None          # e.g. "cuda": decode video with NVDEC inside ffmpeg

    @property
    def gaps(self) -> dict:
        """3D shots whose plate left part of the frame uncovered: {shot id: [largest share, first, last frame]}."""
        summary = getattr(self, "_gap_summary", {})
        if self._gaps:
            vals = [float(v) for _, _, v in self._gaps]
            for (sid, g, _), gap in zip(self._gaps, vals):
                if gap > 0.002:
                    rec = summary.setdefault(sid, [0.0, g, g])
                    rec[0], rec[1], rec[2] = max(rec[0], gap), min(rec[1], g), max(rec[2], g)
            self._gaps = []
        self._gap_summary = summary
        return summary

    def close(self):
        """Stop any video decoders (they also stop when the renderer is garbage-collected)."""
        for r in self._videos.values():
            r.close()
        self._videos.clear()

    # ------------------------------------------------------------------ public
    def frame(self, g: int, copy: bool = True) -> np.ndarray:
        """Frame g of the timeline as an (H, W, 3) uint8 RGB host array.

        With copy=False the GPU backend returns one of a small ring of reused (pinned) buffers, which a later frame
        overwrites: faster, for callers that consume each frame before asking for the next 16."""
        o = self.frame_gpu(g)
        out = self.be.to_host(self.be.quantize(o))
        if copy and self.be.name == "gpu":
            out = np.array(out)
        if self.overlay is not None:
            out = self.overlay(self.tl.shots[self.tl.shot_at_frame(g)], g, out)
        return out

    def frame_gpu(self, g: int):
        """Frame g as an (H, W, 3) float32 0..1 array on the backend (cupy on the GPU), before quantising: the
        input for encoding straight from GPU memory. Crossfades between shots are applied; the overlay hook is not."""
        tl = self.tl
        t = g / tl.fps
        i = tl.shot_at_frame(g)
        s = tl.shots[i]
        o = self.graded(s, t, g)
        if i > 0 and s.transition > 0 and t - s.start < s.transition / 2:
            d = s.transition
            w = ease((t - (s.start - d / 2)) / d)
            o = o * np.float32(w) + self.graded(tl.shots[i - 1], t, g) * np.float32(1 - w)
        if i + 1 < len(tl.shots) and tl.shots[i + 1].transition > 0 and s.end - t < tl.shots[i + 1].transition / 2:
            d = tl.shots[i + 1].transition
            w = ease((t - (s.end - d / 2)) / d)
            o = o * np.float32(1 - w) + self.graded(tl.shots[i + 1], t, g) * np.float32(w)
        return o

    # ------------------------------------------------------------------ one shot
    def graded(self, s: Shot, t: float, g: int):
        xp, W, H = self.xp, self.W, self.H
        B = self.picture(s, t, g)
        lt = t - s.start
        if s.wash is not None:
            col, amt = s.wash
            a = float(np.clip(amt(lt), 0, 1))
            if a > 0:
                B = B + (xp.asarray(col) - B) * np.float32(a)
        if s.fade_in > 0:
            w = ease(lt / s.fade_in)
            if w < 1:
                fc = xp.asarray(np.float32(s.fade_color))
                B = fc + (B - fc) * np.float32(w)
        if s.fade_out > 0:
            w = 1 - ease((t - (s.end - s.fade_out)) / s.fade_out)
            if w < 1:
                fc = xp.asarray(np.float32(s.fade_color))
                B = fc + (B - fc) * np.float32(w)
        gr = s.grade
        n = None
        if gr.grain > 0:
            gs = max(1, gr.grain_scale)
            n = hash_noise(xp, H // gs, W // gs, gr.seed, g)
            if gs > 1:
                n = self.be.resize_linear(n, (W, H))
        B = self.be.grade(B, gr.saturation, n, gr.grain)
        for L in s.layers:                        # top-level text goes on after the grade: crisp, no grain
            if isinstance(L, TextLayer) and not L.graded:
                B = self._text(B, L, s, lt)
        return B

    def picture(self, s: Shot, t: float, g: int):
        xp, W, H = self.xp, self.W, self.H
        B = xp.empty((H, W, 3), xp.float32)
        B[...] = xp.asarray(np.float32(s.background))
        lt = t - s.start
        return self._layers(B, s.layers, s, lt, lt / s.duration, t, g, top=True)

    def _covers(self, L, s: Shot, lt) -> bool:
        """Does this layer fully replace what is under it? (opaque image at full opacity, or such a group)"""
        if float(L.opacity(lt)) < 1:
            return False
        if isinstance(L, ImageLayer) and L.depth is not None:
            return False                                    # reprojected: holes and edges may show what is below
        if isinstance(L, ImageLayer):
            if L.fit != "cover":
                return False
            if L.border == "constant" and (min((L.move or s.move).zoom) < 1 or (L.move or s.move).shifted):
                return False                                # zoomed out with empty borders: the layer below shows
            if L.video:
                return self._reader(L).channels == 3
            path = self._sequence_path(L, lt) if L.sequence else L.src
            return self.assets.get(path, premultiply=True, conv=L.conv).shape[2] == 3
        if isinstance(L, GroupLayer):
            return L.wipe is None and bool(L.layers) and self._covers(L.layers[0], s, lt)
        return False

    def _layers(self, B, layers, s: Shot, lt, u, t, g, top=False):
        xp, W, H = self.xp, self.W, self.H
        plates = {}
        first = 0
        for j in range(len(layers) - 1, 0, -1):           # skip whatever an opaque layer hides completely
            if self._covers(layers[j], s, lt) and not any(getattr(l, "plate", None) is not None and id(l.plate) in
                                                       {id(x) for x in layers[:j]} for l in layers[j:]):
                first = j
                break
        for L in layers[first:]:
            op = float(L.opacity(lt))
            if isinstance(L, ImageLayer) and L.depth is not None:
                path, img = self._source(L, lt)
                h, w = img.shape[:2]
                mesh = self._mesh(L, path, img)
                ref, cam = s.camera.reference_for(w, h), s.camera.path.at(lt)
                plates[id(L)] = ("3d", mesh, ref, cam, h)
                if op > 0:
                    B = self._image3d(B, L, img, mesh, ref, cam, lt, t, op, s, g)
            elif isinstance(L, ImageLayer):
                path, img = self._source(L, lt)
                h, w = img.shape[:2]
                mv = L.move or s.move
                z, px, py = mv.at(u)
                M = plate_transform(w, h, W, H, z, px, py, L.fit)
                if mv.shifted:
                    ox, oy = mv.offset_at(u)
                    M[0, 2] += ox * W
                    M[1, 2] += oy * H
                plates[id(L)] = (M, w, h)
                if op > 0:
                    B = self._image(B, L, path, img, M, lt, t, op)
            elif isinstance(L, SpriteLayer) and op > 0:
                B = self._sprite(B, L, self._place(L, plates, s, lt), lt, g, op)
            elif isinstance(L, ParticlesLayer) and op > 0:
                B = self._particles(B, L, self._place(L, plates, s, lt), lt, t, op)
            elif isinstance(L, TextLayer):
                if L.graded or not top:
                    B = self._text(B, L, s, lt)
            elif isinstance(L, GroupLayer):
                wmask = self._wipe(L.wipe, lt) if L.wipe else None
                if op <= 0 and wmask is None:
                    continue
                Bg = self._layers(B.copy(), L.layers, s, lt, u, t, g)
                if wmask is None:
                    B = Bg if op >= 1 else B * np.float32(1 - op) + Bg * np.float32(op)
                else:
                    wm = wmask * np.float32(op)
                    B = B * (1 - wm) + Bg * wm
        return B

    def _place(self, L, plates, s: Shot, lt):
        """Where a sprite or particle emitter goes: (x, y) on screen and the size of one unit in pixels (the plate's
        height for a 2D plate, a world unit at the point's distance in 3D), or None when behind the camera."""
        if L.point is not None:
            cam = s.camera.path.at(lt)
            P = np.asarray(L.point(lt), np.float64)
            unit_scale = 1.0
        else:
            plate = plates[id(L.plate)]
            ax, ay = L.anchor(lt)
            if not isinstance(plate[0], str):
                Mp, w, h = plate
                return Mp[0, 0] * ax * w + Mp[0, 2], Mp[1, 1] * ay * h + Mp[1, 2], h * Mp[0, 0]
            from .camera3d import anchor_point
            _, mesh, ref, cam, h = plate
            mesh = getattr(mesh, "host", mesh)
            hit = anchor_point(mesh, ref, ax * mesh.depth.shape[1], ay * mesh.depth.shape[0])
            if hit is None:
                return None
            P, z0 = hit
            unit_scale = h * z0 / ref.focal[1]          # the plate's height, in world units at the anchor's depth
        xy, z = cam.project(P[None])
        if z[0] <= 1e-6:
            return None
        return float(xy[0, 0]), float(xy[0, 1]), unit_scale * cam.focal[1] / float(z[0])

    def _mesh(self, L: ImageLayer, path, img):
        """The depth mesh of a 3D layer's still (built once, cached with the assets)."""
        from .camera3d import mesh_from_depth
        key = (path, "mesh", L.depth, L.cut, L.fill)
        hit = self.assets.cache.get(key)
        if hit is not None:
            self.assets.cache.move_to_end(key)
            return hit
        file = path[0] if isinstance(path, tuple) else path
        Z = read_depth(file if L.depth is True else L.depth, L.exr_layer if L.depth is True else None)
        h, w = img.shape[:2]
        if Z.shape != (h, w):
            raise ValueError(f"layer {L.name or L.src!r}: depth is {Z.shape[1]}x{Z.shape[0]}, the image {w}x{h}")
        alpha = None
        if img.shape[2] == 4:
            a = self.be.to_host(self._as_float(img)[..., 3])
            alpha = np.asarray(a, np.float32)
        mesh = self.be.mesh(mesh_from_depth(Z, alpha, L.cut, L.fill))
        self.assets.put(key, mesh)
        return mesh

    def _image3d(self, B, L: ImageLayer, img, mesh, ref, cam, lt, t, op, s, g):
        mx, my, cov = self.be.reproject(mesh, ref, cam, (self.W, self.H))
        if getattr(mesh, "host", mesh).opaque:            # a plate: what it leaves uncovered shows the background
            self._gaps.append((s.id, g, 1.0 - cov.mean(dtype=self.xp.float32)))
            if len(self._gaps) >= 4096:
                self.gaps                                # fold into the summary now and then
        G = self.be.remap(img, mx, my, cov, L.interp)
        lift = (float(L.lift_k(lt)), tuple(np.float32(L.lift_tint(lt)))) if L.has_lift else None
        return self.be.over(B, G, lift, float(L.gain(lt)) * L.flicker.gain(t), op)

    def _wipe(self, wp, lt):
        """(H, 1, 1) or (1, W, 1) blend weight for a group's wipe."""
        xp, W, H = self.xp, self.W, self.H
        n = W if wp["axis"] == "x" else H
        x = xp.linspace(0, 1, n, dtype=xp.float32)
        amp, freq = wp["wobble"]
        pos = float(wp["position"](lt)) + amp * np.sin(lt * freq)
        soft = max(wp["softness"], 1e-4)
        e = xp.clip((x - pos + soft / 2) / soft, 0, 1)
        m = e * e * (3 - 2 * e)
        if wp["invert"]:
            m = 1 - m
        m = xp.maximum(m, np.float32(np.clip(wp["fill"](lt), 0, 1)))
        return m.reshape(1, n, 1) if wp["axis"] == "x" else m.reshape(n, 1, 1)

    def _clip_index(self, L: ImageLayer, lt, fps, n):
        """Frame of a video or image sequence shown at shot time lt: in-point, speed, then loop or hold."""
        i = int(np.floor((L.video_start + lt * L.speed) * fps + 1e-6))
        if n:
            i = i % n if L.loop else min(max(i, 0), n - 1)
        return max(i, 0)

    def _sequence_path(self, L: ImageLayer, lt):
        return L.sequence[self._clip_index(L, lt, L.sequence_fps or self.tl.fps, len(L.sequence))]

    def _reader(self, L: ImageLayer):
        r = self._videos.get(id(L))
        if r is None:
            from .video import VideoReader
            r = self._videos[id(L)] = VideoReader(L.src, hwaccel=self.video_hwaccel)
        return r

    def _source(self, L: ImageLayer, lt):
        """(cache key, backend image) of an image layer at shot time lt. Video frames are uploaded, not cached."""
        if L.video:
            r = self._reader(L)
            i = self._clip_index(L, lt, r.fps, r.count)
            return None, self.be.image(r.frame(i), premultiply=True)
        if L.sequence:
            path = self._sequence_path(L, lt)
            ahead = {self._sequence_path(L, lt + k / self.tl.fps) for k in range(1, 7)} - {path}
            self.assets.preload(sorted(ahead), conv=L.conv)
        else:
            path = L.src
        return (path if L.conv is None else (path,) + L.conv), self.assets.get(path, premultiply=True, conv=L.conv)

    # ------------------------------------------------------------------ layers
    def _image(self, B, L: ImageLayer, path, img, M, lt, t, op):
        xp = self.xp
        k = int(1 / M[0, 0] + 1e-6) if M[0, 0] <= 0.5 + 1e-9 else 1       # strong minification: warp from an area-downscaled copy
        if k > 1:
            img = self._pyramid(path, img, k)
            M = M.copy()
            M[0, 2] += M[0, 0] * (k - 1) / 2      # a box-downscaled pixel i is centred on original k*i + (k-1)/2
            M[1, 2] += M[1, 1] * (k - 1) / 2
            M[0, 0] *= k
            M[1, 1] *= k
        if L.border == "constant" and img.shape[2] == 3:    # outside an opaque image: transparent, not black
            img = self._opaque_alpha(img)
        G = self.be.warp(img, invert(M), (self.W, self.H), L.interp, L.border)
        lift = (float(L.lift_k(lt)), tuple(np.float32(L.lift_tint(lt)))) if L.has_lift else None
        return self.be.over(B, G, lift, float(L.gain(lt)) * L.flicker.gain(t), op)

    def _opaque_alpha(self, img):
        """RGB image -> RGBA with alpha 1 (the GPU backend keeps images in their file's integer type, tagged)."""
        xp = self.xp
        a = getattr(img, "a", img)
        one = np.iinfo(a.dtype).max if a.dtype.kind == "u" else 1.0
        rgba = xp.concatenate([a, xp.full(a.shape[:2] + (1,), one, a.dtype)], axis=2)
        if hasattr(img, "premul"):
            t = type(img)(rgba)
            t.premul = img.premul
            return t
        return rgba

    def _sprite_frame(self, L: SpriteLayer, g: int):
        fps = self.tl.fps
        i = int(g * (L.fps or fps) / fps) + L.offset
        n = len(L.frames)
        if L.loop_start or L.loop_blend:
            span = n - L.loop_start
            k = i % span
            a = L.frames[L.loop_start + k]
            if L.loop_blend and k >= span - L.loop_blend:
                w = (k - (span - L.loop_blend)) / L.loop_blend
                b = L.frames[L.loop_start - L.loop_blend + k - (span - L.loop_blend)]
                return [(a, 1 - w), (b, w)]
            return [(a, 1.0)]
        return [(L.frames[i % n], 1.0)]

    def _sprite(self, B, L: SpriteLayer, place, lt, g, op):
        xp, W, H = self.xp, self.W, self.H
        if place is None:
            return B
        fx, fy, unit = place
        parts = self._sprite_frame(L, g)
        F = None
        for path, wt in parts:
            f = self._as_float(self.assets.get(path, premultiply=False))[..., :3]
            F = f * np.float32(wt) if F is None else F + f * np.float32(wt)
        if L.mask:
            F = F * self._as_float(self.assets.get(L.mask, premultiply=False, gray=True))
        sh, sw = F.shape[:2]
        s = float(L.height(lt)) * unit / sh
        if s <= 0:
            return B
        tx, ty = fx - L.pivot[0] * sw * s, fy - L.pivot[1] * sh * s
        ds = L.glow["downscale"] if L.glow else 1
        pad = 0 if not L.glow else 3 * L.glow["sigma"] * ds + 2 * ds
        box = _box(tx - pad, ty - pad, tx + sw * s + pad, ty + sh * s + pad, W, H, ds)
        if box is None:
            return B
        x0, y0, x1, y1 = box
        inv = np.array([[1 / s, 0, (x0 - tx) / s], [0, 1 / s, (y0 - ty) / s]])
        F = xp.clip(self.be.warp(F, inv, (x1 - x0, y1 - y0), L.interp, "constant"), 0, 1)
        if L.gamma != 1.0:
            F = xp.power(F, np.float32(L.gamma))
        F = F * xp.asarray(np.float32(L.color(lt))) * np.float32(op)
        B = xp.clip(B, 0, 1)
        keep = (1 - B[y0:y1, x0:x1]) * (1 - xp.clip(F, 0, L.clip))
        if L.glow:
            gl = self._glow(F, ds, L.glow["sigma"]) * np.float32(float(L.glow["strength"](lt)))
            keep = keep * (1 - xp.clip(gl, 0, L.glow["clip"]))
        B[y0:y1, x0:x1] = 1 - keep
        return B

    def _glow(self, F, ds, sigma):
        H, W = F.shape[:2]
        h, w = H // ds, W // ds
        small = F[:h * ds, :w * ds].reshape(h, ds, w, ds, F.shape[2]).mean(axis=(1, 3))
        return self.be.resize_linear(self.be.blur(small, sigma), (W, H))

    def _particles(self, B, L: ParticlesLayer, place, lt, t, op):
        xp, W, H = self.xp, self.W, self.H
        if place is None:
            return B
        fx, fy, unit = place
        n = int(L.count * float(np.clip(L.density(lt), 0, 1)))
        if n <= 0:
            return B
        E = self._ember_seeds.get(id(L))
        if E is None:
            E = self._ember_seeds[id(L)] = np.random.default_rng(L.seed).random((L.count, 5))
        E = E[:n]
        s = float(L.scale(lt)) * unit
        u = (t * (L.speed[0] + L.speed[1] * E[:, 0]) + E[:, 1]) % 1
        x = fx + s * ((E[:, 2] - .5) * L.spread + L.wobble * np.sin(t * (1 + E[:, 3] * 2) + E[:, 4] * 6.3) * u)
        y = fy - s * (u * L.rise + .05)
        b = np.sin(np.pi * np.minimum(1, u * 1.05)) * (.5 + .5 * np.sin(t * L.twinkle + E[:, 4] * 20))
        r = np.maximum(L.min_radius, s * L.radius * (.5 + E[:, 3]))
        ok = (b > .05) & (x >= 0) & (x < W) & (y >= 0) & (y < H)
        if not ok.any():
            return B
        x, y, r = x[ok], y[ok], r[ok]
        col = np.outer(b[ok] * op, np.asarray(L.color(lt), np.float64))
        pad = 2 + (4 * L.glow["sigma"] + 1 if L.glow else 0)
        x0, y0, x1, y1 = _box((x - r).min() - pad, (y - r).min() - pad, (x + r).max() + pad, (y + r).max() + pad, W, H, 1)
        Em = self.be.splat(y1 - y0, x1 - x0, x - x0, y - y0, r, col)
        if L.glow:
            Em = Em + self.be.blur(Em, L.glow["sigma"]) * np.float32(L.glow["strength"])
        B = xp.clip(B, 0, 1)
        B[y0:y1, x0:x1] = 1 - (1 - B[y0:y1, x0:x1]) * (1 - xp.clip(Em, 0, 1))
        return B

    def _text(self, B, L: TextLayer, s: Shot, lt):
        W, H = self.W, self.H
        a = text_alpha(L, lt, s.duration)
        if a <= 0:
            return B
        hit = self._text_masks.get(id(L))
        if hit is None:
            M, ox, oy = rasterize_text(L, W, H)
            hit = self._text_masks[id(L)] = (self.be.asarray(M), ox, oy)
        M, ox, oy = hit
        px, py = L.position(lt)
        x, y = px * W + ox, py * H + oy
        if L.position.constant:
            x, y = round(x), round(y)
        if abs(x - round(x)) > 1e-3 or abs(y - round(y)) > 1e-3:      # moving text: sub-pixel shift
            x0, y0 = int(np.floor(x)), int(np.floor(y))
            M = self.be.warp(M, [[1, 0, x0 - x], [0, 1, y0 - y]], (M.shape[1] + 1, M.shape[0] + 1), "linear", "constant")
        else:
            x0, y0 = int(round(x)), int(round(y))
        h, w = M.shape[:2]
        bx0, by0, bx1, by1 = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
        if bx1 <= bx0 or by1 <= by0:
            return B
        parts = [(0, 0, 0, 0.0)] * 4
        if L.backing:
            parts[0] = (*L.backing["color"](lt), a * float(L.backing["opacity"](lt)))
        if L.shadow:
            parts[1] = (*L.shadow["color"](lt), a * float(L.shadow["opacity"](lt)))
        if L.stroke:
            parts[2] = (*L.stroke["color"](lt), a)
        parts[3] = (*L.color(lt), a)
        return self.be.text_over(B, M, bx0, by0, bx0 - x0, by0 - y0, bx1 - bx0, by1 - by0, parts)

    def _pyramid(self, path, img, k):
        """Area-downscaled (box k x k) premultiplied float copy of an image, cached with the assets (unless path is
        None: a video frame)."""
        key = (path, "pyramid", k)
        hit = self.assets.cache.get(key) if path is not None else None
        if hit is not None:
            self.assets.cache.move_to_end(key)
            return hit
        a = self._as_float(img)
        if hasattr(img, "premul") and img.premul:
            a = a.copy()
            a[..., :3] *= a[..., 3:4]
        h, w = a.shape[0] // k, a.shape[1] // k
        small = a[:h * k, :w * k].reshape(h, k, w, k, a.shape[2]).mean(axis=(1, 3)).astype(self.xp.float32)
        small = self.xp.ascontiguousarray(small)
        if path is not None:
            self.assets.put(key, small)
        return small

    def _as_float(self, img):
        """Backend image -> float32 0..1 (H, W, C) array on the backend."""
        if hasattr(img, "premul"):              # GPU image kept in its file's integer type
            a = img.a
            if a.dtype == self.xp.uint8:
                return a.astype(self.xp.float32) * np.float32(1 / 255)
            if a.dtype == self.xp.uint16:
                return a.astype(self.xp.float32) * np.float32(1 / 65535)
            return a
        return img
