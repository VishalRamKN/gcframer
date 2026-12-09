// GPU encoding: RGB float frame -> NV12 (BT.709, limited range) for NVENC.

// One thread per 2x2 block: four BT.709 limited-range luma samples, and one chroma pair from the block's mean colour.
extern "C" __global__ void rgb_to_nv12(const float* __restrict__ B, unsigned char* __restrict__ Y,
                                       unsigned char* __restrict__ UV, int W, int H) {
    int x = blockIdx.x * blockDim.x + threadIdx.x, y = blockIdx.y * blockDim.y + threadIdx.y;
    if (2 * x >= W || 2 * y >= H) return;
    float sr = 0.f, sg = 0.f, sb = 0.f;
    for (int j = 0; j < 2; j++) for (int i = 0; i < 2; i++) {
        long o = (long)(2 * y + j) * W + 2 * x + i;
        const float* p = B + o * 3;
        float r = fminf(fmaxf(p[0], 0.f), 1.f), g = fminf(fmaxf(p[1], 0.f), 1.f), b = fminf(fmaxf(p[2], 0.f), 1.f);
        Y[o] = (unsigned char)(16.f + 219.f * (0.2126f * r + 0.7152f * g + 0.0722f * b) + 0.5f);
        sr += r; sg += g; sb += b;
    }
    sr *= 0.25f; sg *= 0.25f; sb *= 0.25f;
    float yl = 0.2126f * sr + 0.7152f * sg + 0.0722f * sb;
    long c = (long)y * W + 2 * x;
    UV[c] = (unsigned char)(128.f + 224.f * (sb - yl) / 1.8556f + 0.5f);
    UV[c + 1] = (unsigned char)(128.f + 224.f * (sr - yl) / 1.5748f + 0.5f);
}
