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


_WARP_SRC = r"""
__device__ __forceinline__ int bmap(int p, int n, int border) {
    if (p >= 0 && p < n) return p;
    if (border == 0) return -1;                       // constant (0)
    if (border == 1) return p < 0 ? 0 : n - 1;        // replicate
    if (n == 1) return 0;                             // reflect: fedcba|abcdef|fedcba
    while (p < 0 || p >= n) p = p < 0 ? -p - 1 : 2 * n - p - 1;
    return p;
}

__device__ __forceinline__ void weights(float f, float* w, int interp) {
    if (interp == 0) { w[0] = 1.f - f; w[1] = f; }
    else if (interp == 1) {                           // OpenCV cubic, A = -0.75
        const float A = -0.75f;
        w[0] = ((A * (f + 1) - 5 * A) * (f + 1) + 8 * A) * (f + 1) - 4 * A;
        w[1] = ((A + 2) * f - (A + 3)) * f * f + 1;
        w[2] = ((A + 2) * (1 - f) - (A + 3)) * (1 - f) * (1 - f) + 1;
        w[3] = 1.f - w[0] - w[1] - w[2];
    } else {                                          // OpenCV Lanczos4, normalised
        if (f < 1.1920929e-7f) { for (int i = 0; i < 8; i++) w[i] = 0.f; w[3] = 1.f; return; }
        float s = 0.f;
        for (int i = 0; i < 8; i++) {
            float d = (f + 3 - i) * 3.14159265358979f;
            w[i] = sinf(d * 0.25f) * sinf(d) / (d * d * 0.25f);
            s += w[i];
        }
        for (int i = 0; i < 8; i++) w[i] /= s;
    }
}

template <typename T>
__device__ void warp_impl(const T* __restrict__ src, int sw, int sh, int C,
                          float* __restrict__ dst, int dw, int dh,
                          float a, float b, float c, float d, float e, float f,
                          int interp, int border, float scale, int premul) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float sx = a * x + b * y + c, sy = d * x + e * y + f;
    int n = interp == 0 ? 2 : (interp == 1 ? 4 : 8), o = interp == 0 ? 0 : (interp == 1 ? -1 : -3);
    float fx0 = floorf(sx), fy0 = floorf(sy);
    int x0 = (int)fx0, y0 = (int)fy0;
    float wx[8], wy[8];
    weights(sx - fx0, wx, interp); weights(sy - fy0, wy, interp);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; j++) {
        int yy = bmap(y0 + o + j, sh, border);
        if (yy < 0) continue;
        for (int i = 0; i < n; i++) {
            int xx = bmap(x0 + o + i, sw, border);
            if (xx < 0) continue;
            float w = wx[i] * wy[j];
            const T* p = src + ((long)yy * sw + xx) * C;
            if (premul && C == 4) {
                float al = (float)p[3] * scale;
                for (int k = 0; k < 3; k++) acc[k] += w * (float)p[k] * scale * al;
                acc[3] += w * al;
            } else {
                for (int k = 0; k < C; k++) acc[k] += w * (float)p[k] * scale;
            }
        }
    }
    float* q = dst + ((long)y * dw + x) * C;
    for (int k = 0; k < C; k++) q[k] = acc[k];
}

extern "C" __global__ void warp_u8(const unsigned char* src, int sw, int sh, int C, float* dst, int dw, int dh,
        float a, float b, float c, float d, float e, float f, int interp, int border, float scale, int premul) {
    warp_impl<unsigned char>(src, sw, sh, C, dst, dw, dh, a, b, c, d, e, f, interp, border, scale, premul);
}
extern "C" __global__ void warp_u16(const unsigned short* src, int sw, int sh, int C, float* dst, int dw, int dh,
        float a, float b, float c, float d, float e, float f, int interp, int border, float scale, int premul) {
    warp_impl<unsigned short>(src, sw, sh, C, dst, dw, dh, a, b, c, d, e, f, interp, border, scale, premul);
}
extern "C" __global__ void warp_f32(const float* src, int sw, int sh, int C, float* dst, int dw, int dh,
        float a, float b, float c, float d, float e, float f, int interp, int border, float scale, int premul) {
    warp_impl<float>(src, sw, sh, C, dst, dw, dh, a, b, c, d, e, f, interp, border, scale, premul);
}

// Separable path for axis-aligned maps (zoom + pan, no rotation): 8 + 8 taps instead of 8 x 8 for Lanczos.
// Pass 1 filters source rows rmin..rmin+R-1 horizontally into tmp (R x dw x C); pass 2 filters tmp vertically.
template <typename T>
__device__ void hpass_impl(const T* __restrict__ src, int sw, int sh, int C, float* __restrict__ tmp, int dw, int rmin, int R,
                           float a, float c, int interp, int border, float scale, int premul) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || r >= R) return;
    float sx = a * x + c;
    int n = interp == 0 ? 2 : (interp == 1 ? 4 : 8), o = interp == 0 ? 0 : (interp == 1 ? -1 : -3);
    float fx0 = floorf(sx); int x0 = (int)fx0;
    float wx[8]; weights(sx - fx0, wx, interp);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const T* row = src + (long)(rmin + r) * sw * C;
    for (int i = 0; i < n; i++) {
        int xx = bmap(x0 + o + i, sw, border);
        if (xx < 0) continue;
        const T* p = row + (long)xx * C;
        if (premul && C == 4) {
            float al = (float)p[3] * scale;
            for (int k = 0; k < 3; k++) acc[k] += wx[i] * (float)p[k] * scale * al;
            acc[3] += wx[i] * al;
        } else {
            for (int k = 0; k < C; k++) acc[k] += wx[i] * (float)p[k] * scale;
        }
    }
    float* q = tmp + ((long)r * dw + x) * C;
    for (int k = 0; k < C; k++) q[k] = acc[k];
}
extern "C" __global__ void hpass_u8(const unsigned char* src, int sw, int sh, int C, float* tmp, int dw, int rmin, int R,
        float a, float c, int interp, int border, float scale, int premul) {
    hpass_impl<unsigned char>(src, sw, sh, C, tmp, dw, rmin, R, a, c, interp, border, scale, premul);
}
extern "C" __global__ void hpass_u16(const unsigned short* src, int sw, int sh, int C, float* tmp, int dw, int rmin, int R,
        float a, float c, int interp, int border, float scale, int premul) {
    hpass_impl<unsigned short>(src, sw, sh, C, tmp, dw, rmin, R, a, c, interp, border, scale, premul);
}
extern "C" __global__ void hpass_f32(const float* src, int sw, int sh, int C, float* tmp, int dw, int rmin, int R,
        float a, float c, int interp, int border, float scale, int premul) {
    hpass_impl<float>(src, sw, sh, C, tmp, dw, rmin, R, a, c, interp, border, scale, premul);
}
extern "C" __global__ void vpass(const float* __restrict__ tmp, int sh, int C, float* __restrict__ dst, int dw, int dh,
                                 int rmin, float e, float f, int interp, int border) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= dw || y >= dh) return;
    float sy = e * y + f;
    int n = interp == 0 ? 2 : (interp == 1 ? 4 : 8), o = interp == 0 ? 0 : (interp == 1 ? -1 : -3);
    float fy0 = floorf(sy); int y0 = (int)fy0;
    float wy[8]; weights(sy - fy0, wy, interp);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < n; j++) {
        int yy = bmap(y0 + o + j, sh, border);
        if (yy < 0) continue;
        const float* p = tmp + ((long)(yy - rmin) * dw + x) * C;
        for (int k = 0; k < C; k++) acc[k] += wy[j] * p[k];
    }
    float* q = dst + ((long)y * dw + x) * C;
    for (int k = 0; k < C; k++) q[k] = acc[k];
}

// ---------------------------------------------------------------- fused per-pixel steps (same math as the numpy reference)
__device__ __forceinline__ float clamp01(float v) { return fminf(fmaxf(v, 0.f), 1.f); }

extern "C" __global__ void over(float* __restrict__ B, const float* __restrict__ G, int C, long n, int has_lift,
                                float k, float t0, float t1, float t2, float gain, float op) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const float* g = G + i * C;
    float col[3], al = 1.f;
    if (C == 1) { col[0] = col[1] = col[2] = clamp01(g[0]); }
    else { for (int c = 0; c < 3; c++) col[c] = clamp01(g[c]); }
    if (C == 4) al = clamp01(g[3]);
    if (has_lift) {
        float tint[3] = {t0, t1, t2};
        for (int c = 0; c < 3; c++) {
            float st = C == 4 ? col[c] / fmaxf(al, 1e-4f) : col[c];
            st = clamp01(st);
            col[c] = clamp01(st * k / (1.f + (k - 1.f) * st) * tint[c]);
            if (C == 4) col[c] *= al;
        }
    }
    float* b = B + i * 3;
    for (int c = 0; c < 3; c++) {
        float v = col[c] * gain;
        if (C == 4) b[c] = b[c] * (1.f - al * op) + v * op;
        else b[c] = op >= 1.f ? v : b[c] * (1.f - op) + v * op;
    }
}

extern "C" __global__ void grade(float* __restrict__ B, const float* __restrict__ noise, long n, float sat, float grain) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* b = B + i * 3;
    float r = clamp01(b[0]), g = clamp01(b[1]), bl = clamp01(b[2]);
    if (sat != 1.f) {
        float lum = (r + g + bl) / 3.f;
        r = lum + (r - lum) * sat; g = lum + (g - lum) * sat; bl = lum + (bl - lum) * sat;
    }
    if (noise) { float d = noise[i] * grain; r += d; g += d; bl += d; }
    b[0] = clamp01(r); b[1] = clamp01(g); b[2] = clamp01(bl);
}

extern "C" __global__ void quantize(const float* __restrict__ B, unsigned char* __restrict__ out, long n) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = (unsigned char)(clamp01(B[i]) * 255.f + 0.5f);
}

// Text: up to four masks (backing, shadow, stroke, fill) blended in order, one pass over the text's box.
extern "C" __global__ void text_over(float* __restrict__ B, int W, int x0, int y0, int w, int h,
                                     const float* __restrict__ M, int mw, int mx0, int my0,
                                     float r0, float g0, float b0, float a0, float r1, float g1, float b1, float a1,
                                     float r2, float g2, float b2, float a2, float r3, float g3, float b3, float a3) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= w || y >= h) return;
    const float* m = M + ((long)(my0 + y) * mw + mx0 + x) * 4;
    float* p = B + ((long)(y0 + y) * W + x0 + x) * 3;
    float c[4][4] = {{r0, g0, b0, a0}, {r1, g1, b1, a1}, {r2, g2, b2, a2}, {r3, g3, b3, a3}};
    float v[3] = {p[0], p[1], p[2]};
    for (int k = 0; k < 4; k++) {
        if (c[k][3] <= 0.f) continue;
        float t = m[k] * c[k][3];
        for (int i = 0; i < 3; i++) v[i] = v[i] + (c[k][i] - v[i]) * t;
    }
    p[0] = v[0]; p[1] = v[1]; p[2] = v[2];
}

// One thread per pixel; loops over the particles (a few hundred), skipping those whose box misses it.
extern "C" __global__ void splat(const float* __restrict__ part, int n, float* __restrict__ dst, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;
    float r0 = 0.f, g0 = 0.f, b0 = 0.f;
    for (int i = 0; i < n; i++) {
        const float* p = part + i * 6;               // x, y, r, R, G, B
        float dx = x - p[0], dy = y - p[1], lim = p[2] + 0.5f;
        if (fabsf(dx) > lim || fabsf(dy) > lim) continue;
        float cov = fminf(fmaxf(lim - sqrtf(dx * dx + dy * dy), 0.f), 1.f);
        r0 += cov * p[3]; g0 += cov * p[4]; b0 += cov * p[5];
    }
    float* q = dst + ((long)y * W + x) * 3;
    q[0] = r0; q[1] = g0; q[2] = b0;
}

// ---------------------------------------------------------------- 3D reprojection (same algorithm as camera3d.rasterize)
// Vertices: still pixel centres with planar depth Z (inf = sky), moved from the reference camera's space to the
// target camera's (R, t) and projected. Triangles: two per square of pixels, ids k * nq + q (k = 0: a b c,
// k = 1: b d c), flags 0 none, 1 normal, 2 fill. The visibility buffer keeps the smallest (depth bits << 32 | id).
extern "C" __global__ void rp_vertices(const float* __restrict__ Z, int w, int h, const float* __restrict__ P,
                                       float2* __restrict__ xy, float* __restrict__ zt) {
    // P: R (9, row-major), t (3), reference fx fy cx cy, target fx fy cx cy
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)w * h) return;
    float u = (float)(i % w) + 0.5f, v = (float)(i / w) + 0.5f, z = Z[i];
    float dx = (u - P[14]) / P[12], dy = -(v - P[15]) / P[13], dz = -1.f;
    bool sky = isinf(z);
    float s = sky ? 1.f : z;
    float X = dx * s, Y = dy * s, W_ = dz * s;
    float cx = P[0] * X + P[1] * Y + P[2] * W_, cy = P[3] * X + P[4] * Y + P[5] * W_, cz = P[6] * X + P[7] * Y + P[8] * W_;
    if (!sky) { cx += P[9]; cy += P[10]; cz += P[11]; }
    float d = -cz;
    if (d > 1e-6f) {
        xy[i] = make_float2(P[18] + P[16] * cx / d, P[19] - P[17] * cy / d);
        zt[i] = sky ? __int_as_float(0x7f800000) : d;
    } else {
        xy[i] = make_float2(0.f, 0.f);
        zt[i] = -1.f;                                   // behind the camera
    }
}

__device__ __forceinline__ void rp_tri(long id, long nq, int w, long* vi) {
    int k = (int)(id / nq);
    long q = id - k * nq;
    long qi = q / (w - 1), qj = q - qi * (w - 1);
    long a = qi * w + qj, b = a + 1, c = a + w, d = c + 1;
    vi[0] = k ? b : a; vi[1] = k ? d : b; vi[2] = c;
}

__device__ __forceinline__ void rp_bary(const float2* p, float x, float y, float area, float* bc) {
    bc[0] = ((p[1].x - x) * (p[2].y - y) - (p[1].y - y) * (p[2].x - x)) / area;
    bc[1] = ((p[2].x - x) * (p[0].y - y) - (p[2].y - y) * (p[0].x - x)) / area;
    bc[2] = 1.f - bc[0] - bc[1];
}

extern "C" __global__ void rp_raster(const float2* __restrict__ xy, const float* __restrict__ zt,
                                     const unsigned char* __restrict__ flags, int w, int h, int W, int H,
                                     int max_box, int fill_box, float fill_push,
                                     unsigned long long* __restrict__ buf) {
    long nq = (long)(w - 1) * (h - 1);
    long id = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= 2 * nq) return;
    int k = (int)(id / nq);
    unsigned char fl = flags[(id - k * nq) * 2 + k];
    if (fl == 0) return;
    long vi[3]; rp_tri(id, nq, w, vi);
    float2 p[3]; float z[3];
    for (int j = 0; j < 3; j++) { p[j] = xy[vi[j]]; z[j] = zt[vi[j]]; if (z[j] < 0.f) return; }
    float area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
    if (!(area > 1e-12f)) return;                       // turned away from the camera (or degenerate)
    float mnx = fminf(p[0].x, fminf(p[1].x, p[2].x)), mxx = fmaxf(p[0].x, fmaxf(p[1].x, p[2].x));
    float mny = fminf(p[0].y, fminf(p[1].y, p[2].y)), mxy = fmaxf(p[0].y, fmaxf(p[1].y, p[2].y));
    float lx = ceilf(mnx - 0.5f), hx = floorf(mxx - 0.5f), ly = ceilf(mny - 0.5f), hy = floorf(mxy - 0.5f);
    float lim = fl == 2 ? (float)fill_box : (float)max_box;
    if (hx - lx + 1.f > lim || hy - ly + 1.f > lim) return;
    int x0 = max((int)lx, 0), x1 = min((int)hx, W - 1), y0 = max((int)ly, 0), y1 = min((int)hy, H - 1);
    bool sky = isinf(z[0]) && isinf(z[1]) && isinf(z[2]);
    float flat = fmaxf(z[0], fmaxf(z[1], z[2])) * fill_push;
    for (int py = y0; py <= y1; py++) {
        for (int px = x0; px <= x1; px++) {
            float bc[3]; rp_bary(p, px + 0.5f, py + 0.5f, area, bc);
            if (bc[0] < -1e-6f || bc[1] < -1e-6f || bc[2] < -1e-6f) continue;
            float dep;
            if (fl == 2) dep = flat;
            else if (sky) dep = 3.402823466e38f;
            else {
                float inv = bc[0] / z[0] + bc[1] / z[1] + bc[2] / z[2];
                dep = inv > 0.f ? 1.f / inv : __int_as_float(0x7f800000);
            }
            unsigned long long key = ((unsigned long long)__float_as_uint(dep) << 32) | (unsigned long long)id;
            atomicMin(buf + (long)py * W + px, key);
        }
    }
}

extern "C" __global__ void rp_resolve(const unsigned long long* __restrict__ buf, const float2* __restrict__ xy,
                                      const float* __restrict__ zt, const unsigned char* __restrict__ flags,
                                      int w, int h, int W, int H, float* __restrict__ mx, float* __restrict__ my,
                                      unsigned char* __restrict__ cov) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)W * H) return;
    unsigned long long key = buf[i];
    if (key == 0xFFFFFFFFFFFFFFFFull) { cov[i] = 0; mx[i] = my[i] = 0.f; return; }
    long nq = (long)(w - 1) * (h - 1), id = (long)(key & 0xFFFFFFFFull);
    int k = (int)(id / nq);
    bool fill = flags[(id - k * nq) * 2 + k] == 2;
    long vi[3]; rp_tri(id, nq, w, vi);
    float2 p[3]; float z[3];
    for (int j = 0; j < 3; j++) { p[j] = xy[vi[j]]; z[j] = zt[vi[j]]; }
    float area = (p[1].x - p[0].x) * (p[2].y - p[0].y) - (p[1].y - p[0].y) * (p[2].x - p[0].x);
    float bc[3]; rp_bary(p, (float)(i % W) + 0.5f, (float)(i / W) + 0.5f, area, bc);
    bool persp = !fill && !isinf(z[0]) && !isinf(z[1]) && !isinf(z[2]);
    float wt[3], s = 0.f;
    for (int j = 0; j < 3; j++) { wt[j] = persp ? bc[j] / z[j] : bc[j]; s += wt[j]; }
    float sx = 0.f, sy = 0.f;
    for (int j = 0; j < 3; j++) { sx += wt[j] / s * ((float)(vi[j] % w) + 0.5f); sy += wt[j] / s * ((float)(vi[j] / w) + 0.5f); }
    mx[i] = sx; my[i] = sy; cov[i] = 1;
}

template <typename T>
__device__ void rp_sample_impl(const T* __restrict__ src, int sw, int sh, int C, const float* __restrict__ mx,
                               const float* __restrict__ my, const unsigned char* __restrict__ cov,
                               float* __restrict__ dst, long n, int interp, float scale, int premul) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float* q = dst + i * 4;
    if (!cov[i]) { q[0] = q[1] = q[2] = q[3] = 0.f; return; }
    float sx = mx[i] - 0.5f, sy = my[i] - 0.5f;
    int m = interp == 0 ? 2 : (interp == 1 ? 4 : 8), o = interp == 0 ? 0 : (interp == 1 ? -1 : -3);
    float fx0 = floorf(sx), fy0 = floorf(sy);
    int x0 = (int)fx0, y0 = (int)fy0;
    float wx[8], wy[8];
    weights(sx - fx0, wx, interp); weights(sy - fy0, wy, interp);
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    for (int j = 0; j < m; j++) {
        int yy = bmap(y0 + o + j, sh, 1);
        for (int k = 0; k < m; k++) {
            int xx = bmap(x0 + o + k, sw, 1);
            float wgt = wx[k] * wy[j];
            const T* p = src + ((long)yy * sw + xx) * C;
            float al = C == 4 ? (float)p[3] * scale : 1.f;
            float pm = (premul && C == 4) ? al : 1.f;
            for (int c = 0; c < 3; c++) acc[c] += wgt * (float)p[c] * scale * pm;
            acc[3] += wgt * al;
        }
    }
    for (int c = 0; c < 4; c++) q[c] = acc[c];
}
extern "C" __global__ void rp_sample_u8(const unsigned char* src, int sw, int sh, int C, const float* mx, const float* my,
        const unsigned char* cov, float* dst, long n, int interp, float scale, int premul) {
    rp_sample_impl<unsigned char>(src, sw, sh, C, mx, my, cov, dst, n, interp, scale, premul);
}
extern "C" __global__ void rp_sample_u16(const unsigned short* src, int sw, int sh, int C, const float* mx, const float* my,
        const unsigned char* cov, float* dst, long n, int interp, float scale, int premul) {
    rp_sample_impl<unsigned short>(src, sw, sh, C, mx, my, cov, dst, n, interp, scale, premul);
}
extern "C" __global__ void rp_sample_f32(const float* src, int sw, int sh, int C, const float* mx, const float* my,
        const unsigned char* cov, float* dst, long n, int interp, float scale, int premul) {
    rp_sample_impl<float>(src, sw, sh, C, mx, my, cov, dst, n, interp, scale, premul);
}
"""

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
        mod = cp.RawModule(code=_WARP_SRC, options=("-std=c++14",))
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
