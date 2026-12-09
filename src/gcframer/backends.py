"""Compute backends. Both expose the same small set of image operations on (H, W, C) float32 arrays,
plus `xp` (numpy or cupy) for the per-pixel arithmetic the renderer writes once for both.

CPU: numpy + OpenCV. The reference, and the fallback when there is no NVIDIA GPU.
GPU: CuPy + custom CUDA kernels (affine warp with OpenCV's Lanczos4 / cubic / linear weights,
     particle splatting). Images stay on the GPU; only the finished 8-bit frame comes back, and not even that
     when the frame is encoded straight from GPU memory (encode.GPUEncoder).
"""
from __future__ import annotations

import numpy as np
import cv2

from .kernels import kernel_source

BORDER_CODE = {"constant": 0, "replicate": 1, "reflect": 2}
CV_BORDER = {"constant": cv2.BORDER_CONSTANT, "replicate": cv2.BORDER_REPLICATE, "reflect": cv2.BORDER_REFLECT}
CV_INTERP = {"linear": cv2.INTER_LINEAR, "cubic": cv2.INTER_CUBIC, "lanczos": cv2.INTER_LANCZOS4}


def gaussian_weights(sigma: float) -> np.ndarray:
    """The 1-D kernel cv2.GaussianBlur uses for float images when ksize=(0, 0)."""
    k = int(round(sigma * 4 * 2 + 1)) | 1
    return cv2.getGaussianKernel(k, sigma, cv2.CV_32F).ravel()


class CPUBackend:
    name = "cpu"
    xp = np

    def __init__(self, threads: int | None = None):
        if threads:
            cv2.setNumThreads(threads)

    # ------------------------------------------------------------------ transfers
    def image(self, arr: np.ndarray, premultiply: bool):
        """Host uint8/uint16/float image -> backend storage (float32 0..1, RGBA premultiplied if asked)."""
        a = to_float(arr)
        if premultiply and a.shape[2] == 4:
            a[..., :3] *= a[..., 3:4]
        return a

    def asarray(self, a):
        return np.asarray(a)

    def to_host(self, a):
        return a

    def sync(self):
        pass

    # ------------------------------------------------------------------ ops
    def warp(self, src, inv, size, interp="lanczos", border="reflect"):
        """out(x, y) = src(inv @ [x, y, 1]); pixel centres at integer coordinates (OpenCV convention)."""
        W, H = size
        out = cv2.warpAffine(src, np.asarray(inv, np.float32), (W, H),
                             flags=CV_INTERP[interp] | cv2.WARP_INVERSE_MAP, borderMode=CV_BORDER[border])
        return out[..., None] if out.ndim == 2 else out

    def mesh(self, mesh):
        return mesh

    def reproject(self, mesh, ref, cam, size, **kw):
        from .camera3d import rasterize
        return rasterize(mesh, ref, cam, size, **kw)

    def remap(self, src, map_x, map_y, covered, interp="lanczos"):
        """Premultiplied RGBA out(x, y) = src(map_x, map_y) (pixel centres at +0.5) where covered, else transparent."""
        if src.shape[2] == 3:
            src = np.concatenate([src, np.ones(src.shape[:2] + (1,), np.float32)], axis=2)
        out = cv2.remap(src, map_x - np.float32(0.5), map_y - np.float32(0.5), CV_INTERP[interp],
                        borderMode=cv2.BORDER_REPLICATE)
        out[~covered] = 0
        return out

    def resize_linear(self, img, size):
        out = cv2.resize(img, size, interpolation=cv2.INTER_LINEAR)
        return out[..., None] if out.ndim == 2 else out

    def blur(self, img, sigma):
        out = cv2.GaussianBlur(img, (0, 0), sigma)
        return out[..., None] if out.ndim == 2 else out

    # ------------------------------------------------------------------ fused per-pixel steps (numpy reference)
    def over(self, B, G, lift, gain, op):
        """Composite a warped layer G (RGB, or premultiplied RGBA) onto B: clip, optional soft lift
        k*x/(1+(k-1)x) * tint on straight colour, gain, opacity."""
        G = np.clip(G, 0, 1)
        if G.shape[2] == 1:
            G = np.repeat(G, 3, axis=2)
        col, al = (G, None) if G.shape[2] == 3 else (G[..., :3], G[..., 3:4])
        if lift is not None:
            k, tint = lift
            st = col if al is None else col / np.maximum(al, np.float32(1e-4))
            st = np.clip(st, 0, 1)
            col = np.clip(st * np.float32(k) / (1 + np.float32(k - 1) * st) * np.asarray(tint, np.float32), 0, 1)
            if al is not None:
                col = col * al
        if gain != 1.0:
            col = col * np.float32(gain)
        if al is None:
            return col if op >= 1 else B * np.float32(1 - op) + col * np.float32(op)
        if op < 1:
            al, col = al * np.float32(op), col * np.float32(op)
        return B * (1 - al) + col

    def grade(self, B, saturation, noise, grain):
        """clip, saturation around the channel mean, plus grain (noise: (H, W, 1) or None), clip."""
        B = np.clip(B, 0, 1)
        if saturation != 1.0:
            lum = B.mean(axis=2, keepdims=True)
            B = lum + (B - lum) * np.float32(saturation)
        if noise is not None:
            B = B + noise * np.float32(grain)
        return np.clip(B, 0, 1)

    def quantize(self, B):
        return (np.clip(B, 0, 1) * np.float32(255) + np.float32(0.5)).astype(np.uint8)

    def text_over(self, B, M, x0, y0, mx0, my0, w, h, parts):
        """Blend text masks M (mh, mw, 4: backing, shadow, stroke, fill) into B[y0:y0+h, x0:x0+w], reading M from
        (mx0, my0). parts: four (r, g, b, alpha), applied in channel order; alpha 0 skips one."""
        R = B[y0:y0 + h, x0:x0 + w]
        Ms = M[my0:my0 + h, mx0:mx0 + w]
        for k, (r, g, b, al) in enumerate(parts):
            if al > 0:
                R = R + (np.float32([r, g, b]) - R) * (Ms[..., k:k + 1] * np.float32(al))
        B[y0:y0 + h, x0:x0 + w] = R
        return B

    def splat(self, H, W, px, py, pr, pc):
        """Sum of anti-aliased discs: coverage = clip(r + 0.5 - distance, 0, 1), times colour."""
        out = np.zeros((H, W, 3), np.float32)
        for x, y, r, c in zip(px, py, pr, pc):
            x0, x1 = max(0, int(np.floor(x - r - 1))), min(W, int(np.ceil(x + r + 1)) + 1)
            y0, y1 = max(0, int(np.floor(y - r - 1))), min(H, int(np.ceil(y + r + 1)) + 1)
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
            cov = np.clip(r + 0.5 - np.sqrt((xx - x) ** 2 + (yy - y) ** 2), 0, 1)
            out[y0:y1, x0:x1] += cov[..., None] * np.asarray(c, np.float32)
        return out


def to_float(arr: np.ndarray) -> np.ndarray:
    if arr.ndim == 2:
        arr = arr[..., None]
    if arr.dtype == np.uint8:
        return arr.astype(np.float32) / 255
    if arr.dtype == np.uint16:
        return arr.astype(np.float32) / 65535
    return arr.astype(np.float32)



INTERP_CODE = {"linear": 0, "cubic": 1, "lanczos": 2}


def _bmap_np(p, n, border):
    """Host copy of the kernel's border mapping (-1 = outside, constant border)."""
    p = np.asarray(p, np.int64).copy()
    if border == 0:
        return np.where((p >= 0) & (p < n), p, -1)
    if border == 1:
        return np.clip(p, 0, n - 1)
    if n == 1:
        return np.zeros_like(p)
    for _ in range(64):
        bad = (p < 0) | (p >= n)
        if not bad.any():
            break
        p = np.where(p < 0, -p - 1, np.where(p >= n, 2 * n - p - 1, p))
    return p


class GPUBackend:
    name = "gpu"

    def __init__(self, device: int = 0):
        import cupy as cp
        import cupyx.scipy.ndimage as ndi
        self.cp, self.xp, self.ndi = cp, cp, ndi
        cp.cuda.Device(device).use()
        mod = cp.RawModule(code=kernel_source("warp.cu", "composite.cu", "reproject.cu"), options=("-std=c++14",))
        self._warp = {np.dtype(np.uint8): (mod.get_function("warp_u8"), 1 / 255),
                      np.dtype(np.uint16): (mod.get_function("warp_u16"), 1 / 65535),
                      np.dtype(np.float32): (mod.get_function("warp_f32"), 1.0)}
        self._hpass = {np.dtype(np.uint8): mod.get_function("hpass_u8"), np.dtype(np.uint16): mod.get_function("hpass_u16"),
                       np.dtype(np.float32): mod.get_function("hpass_f32")}
        self._vpass = mod.get_function("vpass")
        self._splat = mod.get_function("splat")
        self._text = mod.get_function("text_over")
        self._over, self._grade, self._quant = mod.get_function("over"), mod.get_function("grade"), mod.get_function("quantize")
        self._rp = {n: mod.get_function("rp_" + n) for n in ("vertices", "raster", "resolve")}
        self._rp_sample = {np.dtype(np.uint8): (mod.get_function("rp_sample_u8"), 1 / 255),
                           np.dtype(np.uint16): (mod.get_function("rp_sample_u16"), 1 / 65535),
                           np.dtype(np.float32): (mod.get_function("rp_sample_f32"), 1.0)}
        self._pinned, self._pin_i = [], 0
        self._gw: dict = {}

    def image(self, arr, premultiply):
        """Kept in its original integer type on the GPU (4x less memory than float); the warp converts.
        Premultiplication happens per tap inside the warp, so it is flagged rather than applied."""
        if arr.ndim == 2:
            arr = arr[..., None]
        if arr.dtype not in (np.uint8, np.uint16):
            arr = arr.astype(np.float32)
        t = _Tagged(self.cp.asarray(np.ascontiguousarray(arr)))
        t.premul = bool(premultiply and arr.shape[2] == 4)
        return t

    def asarray(self, a):
        return self.cp.asarray(a)


    def sync(self):
        self.cp.cuda.Stream.null.synchronize()

    def warp(self, src, inv, size, interp="lanczos", border="reflect"):
        cp = self.cp
        premul = 0
        if isinstance(src, _Tagged):
            premul, src = int(src.premul), src.a
        if src.ndim == 2:
            src = src[..., None]
        src = cp.ascontiguousarray(src)
        fn, scale = self._warp[np.dtype(src.dtype)]
        sh, sw, C = src.shape
        W, H = size
        out = cp.empty((H, W, C), cp.float32)
        inv = np.asarray(inv, np.float64)
        if inv[0, 1] == 0 and inv[1, 0] == 0 and inv[1, 1] > 0:
            return self._warp_separable(src, inv, W, H, C, out, interp, border, scale, premul)
        args =(src, np.int32(sw), np.int32(sh), np.int32(C), out, np.int32(W), np.int32(H),
                *(np.float32(v) for v in inv.ravel()[:6]),
                np.int32(INTERP_CODE[interp]), np.int32(BORDER_CODE[border]), np.float32(scale), np.int32(premul))
        fn(((W + 15) // 16, (H + 15) // 16), (16, 16), args)
        return out

    def _warp_separable(self, src, inv, W, H, C, out, interp, border, scale, premul):
        cp = self.cp
        sh, sw = src.shape[:2]
        n, o = {"linear": (2, 0), "cubic": (4, -1), "lanczos": (8, -3)}[interp]
        e, f = inv[1, 1], inv[1, 2]
        lo = int(np.floor(np.float32(f))) + o                       # rows read by output rows 0 .. H-1
        hi = int(np.floor(np.float32(e * (H - 1) + f))) + o + n - 1
        rows = _bmap_np(np.arange(lo, hi + 1), sh, BORDER_CODE[border])
        rows = rows[rows >= 0]
        if rows.size == 0:
            out.fill(0)
            return out
        rmin, R = int(rows.min()), int(rows.max() - rows.min() + 1)
        tmp = cp.empty((R, W, C), cp.float32)
        hp = self._hpass[np.dtype(src.dtype)]
        hp(((W + 31) // 32, (R + 7) // 8), (32, 8),
           (src, np.int32(sw), np.int32(sh), np.int32(C), tmp, np.int32(W), np.int32(rmin), np.int32(R),
            np.float32(inv[0, 0]), np.float32(inv[0, 2]), np.int32(INTERP_CODE[interp]), np.int32(BORDER_CODE[border]),
            np.float32(scale), np.int32(premul)))
        self._vpass(((W + 31) // 32, (H + 7) // 8), (32, 8),
                    (tmp, np.int32(sh), np.int32(C), out, np.int32(W), np.int32(H), np.int32(rmin),
                     np.float32(e), np.float32(f), np.int32(INTERP_CODE[interp]), np.int32(BORDER_CODE[border])))
        return out

    def resize_linear(self, img, size):
        """Same mapping as cv2.resize INTER_LINEAR: src = (dst + 0.5) * scale - 0.5, edges replicated."""
        sh, sw = img.shape[:2]
        W, H = size
        ax, ay = sw / W, sh / H
        inv = [[ax, 0, 0.5 * ax - 0.5], [0, ay, 0.5 * ay - 0.5]]
        return self.warp(img, inv, size, "linear", "replicate")

    def blur(self, img, sigma):
        w = self._gw.get(sigma)
        if w is None:
            w = self._gw[sigma] = self.cp.asarray(gaussian_weights(sigma))
        out = self.ndi.correlate1d(img, w, axis=0, mode="mirror")      # mirror = OpenCV BORDER_REFLECT_101
        return self.ndi.correlate1d(out, w, axis=1, mode="mirror")

    def mesh(self, mesh):
        """A depth mesh in GPU memory (the host copy stays for anchor lookups)."""
        return _GPUMesh(mesh, self.cp.asarray(mesh.depth), self.cp.asarray(np.ascontiguousarray(mesh.flags)))

    def reproject(self, mesh, ref, cam, size, max_box=8, fill_box=64, fill_push=1.02):
        """GPU version of camera3d.rasterize: (map_x, map_y, covered) on the device."""
        from .camera3d import rp_params
        cp = self.cp
        W, H = size
        h, w = mesh.depth.shape
        P = cp.asarray(rp_params(ref, cam))
        xy = cp.empty((h * w, 2), cp.float32)
        zt = cp.empty(h * w, cp.float32)
        n = h * w
        self._rp["vertices"](((n + 255) // 256,), (256,), (mesh.depth, np.int32(w), np.int32(h), P, xy, zt))
        buf = cp.full(W * H, 0xFFFFFFFFFFFFFFFF, cp.uint64)
        nt = 2 * (w - 1) * (h - 1)
        self._rp["raster"](((nt + 255) // 256,), (256,), (xy, zt, mesh.flags, np.int32(w), np.int32(h), np.int32(W),
                           np.int32(H), np.int32(max_box), np.int32(fill_box), np.float32(fill_push), buf))
        mx, my = cp.empty((H, W), cp.float32), cp.empty((H, W), cp.float32)
        cov = cp.empty((H, W), cp.uint8)
        self._rp["resolve"](((W * H + 255) // 256,), (256,), (buf, xy, zt, mesh.flags, np.int32(w), np.int32(h),
                            np.int32(W), np.int32(H), mx, my, cov))
        return mx, my, cov

    def remap(self, src, map_x, map_y, covered, interp="lanczos"):
        """Premultiplied RGBA out(x, y) = src(map_x, map_y) (pixel centres at +0.5) where covered, else transparent;
        borders replicate."""
        cp = self.cp
        premul = 0
        if isinstance(src, _Tagged):
            premul, src = int(src.premul), src.a
        if src.ndim == 2:
            src = src[..., None]
        src = cp.ascontiguousarray(src)
        fn, scale = self._rp_sample[np.dtype(src.dtype)]
        sh, sw, C = src.shape
        H, W = map_x.shape
        out = cp.empty((H, W, 4), cp.float32)
        mx, my = cp.asarray(map_x, cp.float32), cp.asarray(map_y, cp.float32)
        cov = cp.asarray(covered).astype(cp.uint8, copy=False)
        fn(((W * H + 255) // 256,), (256,), (src, np.int32(sw), np.int32(sh), np.int32(C), mx, my, cov, out,
                                             np.int64(W * H), np.int32(INTERP_CODE[interp]), np.float32(scale),
                                             np.int32(premul)))
        return out

    def _launch(self, fn, n, args):
        fn(((n + 255) // 256,), (256,), args)

    def over(self, B, G, lift, gain, op):
        cp = self.cp
        B = cp.ascontiguousarray(B)
        if B.dtype != cp.float32:
            B = B.astype(cp.float32)
        n = B.shape[0] * B.shape[1]
        k, tint = lift if lift is not None else (1.0, (1.0, 1.0, 1.0))
        self._launch(self._over, n, (B, cp.ascontiguousarray(G), np.int32(G.shape[2]), np.int64(n), np.int32(lift is not None),
                                     np.float32(k), *(np.float32(v) for v in tint), np.float32(gain), np.float32(op)))
        return B

    def grade(self, B, saturation, noise, grain):
        cp = self.cp
        B = cp.ascontiguousarray(B, dtype=cp.float32)
        if B is not None and not B.flags.owndata:
            B = B.copy()
        n = B.shape[0] * B.shape[1]
        nz = cp.ascontiguousarray(noise, dtype=cp.float32) if noise is not None else None
        self._launch(self._grade, n, (B, nz if nz is not None else np.uint64(0), np.int64(n), np.float32(saturation), np.float32(grain)))
        return B

    def quantize(self, B):
        cp = self.cp
        B = cp.ascontiguousarray(B, dtype=cp.float32)
        out = cp.empty(B.shape, cp.uint8)
        self._launch(self._quant, B.size, (B, out, np.int64(B.size)))
        return out

    def to_host(self, a):
        """Copy into a ring of pinned (page-locked) host buffers: faster than pageable memory. The ring is long enough
        that a frame is not overwritten while the encoder queue still holds it."""
        cp = self.cp
        import cupyx
        if a.dtype != cp.uint8:
            return cp.asnumpy(a)
        if not self._pinned or self._pinned[0].shape != a.shape:
            self._pinned = [cupyx.empty_pinned(a.shape, np.uint8) for _ in range(16)]
        buf = self._pinned[self._pin_i % len(self._pinned)]
        self._pin_i += 1
        a.get(out=buf)
        return buf

    def splat(self, H, W, px, py, pr, pc):
        cp = self.cp
        out = cp.empty((H, W, 3), cp.float32)
        n = len(px)
        if n == 0:
            out.fill(0)
            return out
        part = np.empty((n, 6), np.float32)
        part[:, 0], part[:, 1], part[:, 2] = px, py, pr
        part[:, 3:] = np.asarray(pc, np.float32).reshape(n, 3)
        self._splat(((W + 15) // 16, (H + 15) // 16), (16, 16), (cp.asarray(part), np.int32(n), out, np.int32(W), np.int32(H)))
        return out


    def text_over(self, B, M, x0, y0, mx0, my0, w, h, parts):
        cp = self.cp
        if not (B.flags.c_contiguous and B.dtype == cp.float32):
            B = cp.ascontiguousarray(B, dtype=cp.float32)
        M = cp.ascontiguousarray(M, dtype=cp.float32)
        self._text(((w + 31) // 32, (h + 7) // 8), (32, 8),
                   (B, np.int32(B.shape[1]), np.int32(x0), np.int32(y0), np.int32(w), np.int32(h), M, np.int32(M.shape[1]),
                    np.int32(mx0), np.int32(my0), *(np.float32(v) for p in parts for v in p)))
        return B


class _GPUMesh:
    """A depth mesh on the GPU, with its host copy."""
    __slots__ = ("host", "depth", "flags")

    def __init__(self, host, depth, flags):
        self.host, self.depth, self.flags = host, depth, flags

    @property
    def nbytes(self):
        return self.depth.nbytes + self.flags.nbytes + self.host.nbytes


class _Tagged:
    """A GPU image plus its premultiply flag (cupy arrays cannot carry attributes)."""
    __slots__ = ("a", "premul")

    def __init__(self, a):
        self.a, self.premul = a, False

    @property
    def shape(self):
        return self.a.shape

    @property
    def nbytes(self):
        return self.a.nbytes


def get_backend(name: str = "auto"):
    if name == "cpu":
        return CPUBackend()
    if name in ("gpu", "auto"):
        try:
            import cupy as cp
            if cp.cuda.runtime.getDeviceCount() > 0:
                return GPUBackend()
        except Exception as e:     # no cupy, no driver, no device
            if name == "gpu":
                raise RuntimeError(f"GPU backend unavailable: {e}") from e
        return CPUBackend()
    raise ValueError(f"unknown backend {name!r}")
