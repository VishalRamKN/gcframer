// Fused per-pixel steps: layer over, grade, quantise, text, particle splats.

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
