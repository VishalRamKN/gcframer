// Resampling: border modes, OpenCV's linear / cubic / Lanczos4 weights, the affine warp and its separable
// two-pass form. bmap() and weights() are shared by reproject.cu (compiled after this file).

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
