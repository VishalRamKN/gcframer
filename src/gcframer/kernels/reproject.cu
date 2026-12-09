// 3D reprojection of stills with depth. Uses bmap() and weights() from warp.cu.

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
