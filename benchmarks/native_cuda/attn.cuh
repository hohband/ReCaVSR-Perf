// Tensor-core flash-style attention kernels (inline PTX mma.m16n8k16 BF16).
// Supports: DiT paired local self-attention, DiT cross-attention, FlashDecoder GQA local.
#pragma once
#include "native_common.cuh"
#include "kernels.cuh"

__device__ __forceinline__ void mma_m16n8k16(float d[4],
                                             uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                             uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t rot_pair(uint32_t raw, float c, float s) {
    float a, b;
    unpack2(raw, a, b);
    return pack2f(a * c - b * s, a * s + b * c);
}

// Shared-memory V transpose swizzle: pair index of key column XOR'd with (dim>>3)&15.
// Eliminates the 16-way bank conflict on transposed bf16 stores while keeping uint32 pair
// loads conflict-free for the PV mma fragments.
__device__ __forceinline__ int shv_pair_swz(int dim, int pair) {
    return pair ^ ((dim >> 3) & 15);
}

struct DitAttnPlane {
    const bf16* k;
    const bf16* v;
    int pos;
};

struct DitSelfAttnParams {
    const bf16* q;
    bf16* out;
    const float* tcos; // [22][22] temporal pair cos
    const float* tsin; // [22][22] temporal pair sin
    int qpos[6];
    int T;
    int nplanes;
    DitAttnPlane planes[12];
};

// ---------------------------------------------------------------------------
// DiT paired local self-attention (B1: token grid 30x40, window 22x40, D=128).
// Grid: (spatial tiles 8x5=40, frame pairs T/2, heads 24), block 128.
// CTA rows = 64 = 2 query frames x 4 rows x 8 cols (4 warps x 16 rows).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void dit_self_attn_kernel(DitSelfAttnParams p) {
    constexpr int D = 128, TSTRIDE = 3072, SPAN = 1200, H = 30, W = 40, WH = 22;
    constexpr int BSH = 4, BSW = 8, KS = 136, VS = 72;
    constexpr float SCALE = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float NEG_INF = -INFINITY;

    __shared__ __align__(16) bf16 shK[64 * KS];
    __shared__ __align__(16) bf16 shV[D * VS];
    __shared__ int sKy[64];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int tile_y = blockIdx.x / 5;
    const int tile_x = blockIdx.x % 5;
    const int y0 = tile_y * BSH;
    const int x0 = tile_x * BSW;
    const int head = blockIdx.z;
    const int frame_local = warp >> 1;
    const int y_half = warp & 1;
    const int qframe = blockIdx.y * 2 + frame_local;
    const int T = p.T;
    const bool frame_valid = qframe < T;

    // Per-thread two rows (row0 = group, row1 = group+8 within warp's 16 rows)
    int qy0 = y0 + y_half * 2;
    int qx0 = x0 + group;
    int qy1 = qy0 + 1;
    int qx1 = qx0;
    bool valid0 = frame_valid && (qy0 < H) && (qx0 < W);
    bool valid1 = frame_valid && (qy1 < H) && (qx1 < W);
    if (!valid0) { qy0 = 0; qx0 = 0; }
    if (!valid1) { qy1 = 0; qx1 = 0; }
    int top0 = max(0, min(qy0 - WH / 2, H - WH));
    int top1 = max(0, min(qy1 - WH / 2, H - WH));
    int token0 = (qframe * SPAN + qy0 * W + qx0);
    int token1 = (qframe * SPAN + qy1 * W + qx1);
    int qpos = frame_valid ? p.qpos[qframe] : 0;

    // Load Q into registers with temporal RoPE (dims < 44).
    uint32_t qreg[8][4];
    const bf16* qrow0 = p.q + (size_t)token0 * TSTRIDE + head * D;
    const bf16* qrow1 = p.q + (size_t)token1 * TSTRIDE + head * D;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        int pair0 = kc * 8 + tid;
        int pair2 = pair0 + 4;
        float c0 = 1.f, s0 = 0.f, c2 = 1.f, s2 = 0.f;
        if (pair0 < 22) { c0 = p.tcos[qpos * 22 + pair0]; s0 = p.tsin[qpos * 22 + pair0]; }
        if (pair2 < 22) { c2 = p.tcos[qpos * 22 + pair2]; s2 = p.tsin[qpos * 22 + pair2]; }
        int d0 = kc * 16 + 2 * tid;
        uint32_t a0 = 0, a1 = 0, a2 = 0, a3 = 0;
        if (valid0) {
            a0 = *reinterpret_cast<const uint32_t*>(qrow0 + d0);
            a2 = *reinterpret_cast<const uint32_t*>(qrow0 + d0 + 8);
            if (pair0 < 22) a0 = rot_pair(a0, c0, s0);
            if (pair2 < 22) a2 = rot_pair(a2, c2, s2);
        }
        if (valid1) {
            a1 = *reinterpret_cast<const uint32_t*>(qrow1 + d0);
            a3 = *reinterpret_cast<const uint32_t*>(qrow1 + d0 + 8);
            if (pair0 < 22) a1 = rot_pair(a1, c0, s0);
            if (pair2 < 22) a3 = rot_pair(a3, c2, s2);
        }
        qreg[kc][0] = a0; qreg[kc][1] = a1; qreg[kc][2] = a2; qreg[kc][3] = a3;
    }

    // Running softmax state and output accumulators.
    float rmax0 = NEG_INF, rmax1 = NEG_INF;
    float rsum0 = 0.f, rsum1 = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = 0.f; acc[i][1] = 0.f; acc[i][2] = 0.f; acc[i][3] = 0.f; }

    // Key region for this spatial tile.
    int base_y = max(0, min(y0 - WH / 2, H - WH));
    int keyRows = min(H - base_y, WH + BSH - 1);
    int nkeys = keyRows * W;

    for (int pl = 0; pl < p.nplanes; ++pl) {
        const DitAttnPlane plane = p.planes[pl];
        const bf16* kbase = plane.k + head * D;
        const bf16* vbase = plane.v + head * D;
        const int tpos = plane.pos;
        for (int p0 = 0; p0 < nkeys; p0 += 64) {
            // Cooperative load of up to 64 keys into shared (K row-major, V transposed).
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                int chunk = threadIdx.x + j * 128;
                int key_idx = chunk >> 4;
                int dim0 = (chunk & 15) * 8;
                int pk = p0 + key_idx;
                uint4 kv = make_uint4(0, 0, 0, 0);
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (pk < nkeys) {
                    int krow = pk / W;
                    int ky = base_y + krow;
                    int kx = pk - krow * W;
                    size_t tok = (size_t)(ky * W + kx);
                    const bf16* kp = kbase + tok * TSTRIDE + dim0;
                    kv = *reinterpret_cast<const uint4*>(kp);
                    uint32_t* kr = reinterpret_cast<uint32_t*>(&kv);
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        int pair = (dim0 >> 1) + jj;
                        if (pair < 22) {
                            float c = p.tcos[tpos * 22 + pair];
                            float s = p.tsin[tpos * 22 + pair];
                            kr[jj] = rot_pair(kr[jj], c, s);
                        }
                    }
                    const bf16* vp = vbase + tok * TSTRIDE + dim0;
                    vv = *reinterpret_cast<const uint4*>(vp);
                }
                *reinterpret_cast<uint4*>(&shK[key_idx * KS + dim0]) = kv;
                const bf16* vels = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int dm = dim0 + q;
                    shV[dm * VS + (shv_pair_swz(dm, key_idx >> 1) << 1) + (key_idx & 1)] = vels[q];
                }
            }
            if (threadIdx.x < 64) {
                int pk = p0 + threadIdx.x;
                sKy[threadIdx.x] = (pk < nkeys) ? (base_y + pk / W) : -1000;
            }
            __syncthreads();

            // QK^T scores for 64 keys (8 tiles of 8).
            float sc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int key_in_tile = nt * 8 + group;
#pragma unroll
                for (int kc = 0; kc < 8; ++kc) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid + 8]);
                    mma_m16n8k16(d, qreg[kc][0], qreg[kc][1], qreg[kc][2], qreg[kc][3], b0, b1);
                }
                int j0 = nt * 8 + 2 * tid;
                int ky_a = sKy[j0];
                int ky_b = sKy[j0 + 1];
                bool ok0a = valid0 && (ky_a >= top0) && (ky_a < top0 + WH);
                bool ok0b = valid0 && (ky_b >= top0) && (ky_b < top0 + WH);
                bool ok1a = valid1 && (ky_a >= top1) && (ky_a < top1 + WH);
                bool ok1b = valid1 && (ky_b >= top1) && (ky_b < top1 + WH);
                sc[nt][0] = ok0a ? d[0] * SCALE : NEG_INF;
                sc[nt][1] = ok0b ? d[1] * SCALE : NEG_INF;
                sc[nt][2] = ok1a ? d[2] * SCALE : NEG_INF;
                sc[nt][3] = ok1b ? d[3] * SCALE : NEG_INF;
            }

            // Online softmax.
            float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            float nmax0 = fmaxf(rmax0, m0);
            float nmax1 = fmaxf(rmax1, m1);
            bool has0 = nmax0 > -3e38f;
            bool has1 = nmax1 > -3e38f;
            float safe0 = has0 ? nmax0 : 0.f;
            float safe1 = has1 ? nmax1 : 0.f;
            float corr0 = (rmax0 > -3e38f) ? exp2f(rmax0 - nmax0) : 0.f;
            float corr1 = (rmax1 > -3e38f) ? exp2f(rmax1 - nmax1) : 0.f;
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p0a = (sc[nt][0] > -3e38f) ? exp2f(sc[nt][0] - safe0) : 0.f;
                float p0b = (sc[nt][1] > -3e38f) ? exp2f(sc[nt][1] - safe0) : 0.f;
                float p1a = (sc[nt][2] > -3e38f) ? exp2f(sc[nt][2] - safe1) : 0.f;
                float p1b = (sc[nt][3] > -3e38f) ? exp2f(sc[nt][3] - safe1) : 0.f;
                sc[nt][0] = p0a; sc[nt][1] = p0b; sc[nt][2] = p1a; sc[nt][3] = p1b;
                sum0 += p0a + p0b;
                sum1 += p1a + p1b;
            }
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
            rsum0 = rsum0 * corr0 + sum0;
            rsum1 = rsum1 * corr1 + sum1;
            rmax0 = nmax0;
            rmax1 = nmax1;

            // Scale previous accumulators.
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                acc[i][0] *= corr0; acc[i][1] *= corr0;
                acc[i][2] *= corr1; acc[i][3] *= corr1;
            }
            // P * V (4 chunks of 16 keys; probs converted to BF16).
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t pa0 = pack2f(sc[2 * c][0], sc[2 * c][1]);
                uint32_t pa1 = pack2f(sc[2 * c][2], sc[2 * c][3]);
                uint32_t pa2 = pack2f(sc[2 * c + 1][0], sc[2 * c + 1][1]);
                uint32_t pa3 = pack2f(sc[2 * c + 1][2], sc[2 * c + 1][3]);
                int kb = c * 16;
#pragma unroll
                for (int nt2 = 0; nt2 < 16; ++nt2) {
                    int dim = nt2 * 8 + group;
                    int sw = (dim >> 3) & 15;
                    int p0 = (kb / 2 + tid) ^ sw;
                    int p1 = (kb / 2 + tid + 4) ^ sw;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p1]);
                    mma_m16n8k16(acc[nt2], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
            __syncthreads();
        }
    }

    // Store output.
    if (valid0) {
        float inv = 1.f / fmaxf(rsum0, 1e-20f);
        bf16* orow = p.out + (size_t)token0 * TSTRIDE + head * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 16; ++nt2) {
            int dim = nt2 * 8 + 2 * tid;
            uint32_t v0 = pack2f(acc[nt2][0] * inv, acc[nt2][1] * inv);
            *reinterpret_cast<uint32_t*>(orow + dim) = v0;
        }
    }
    if (valid1) {
        float inv = 1.f / fmaxf(rsum1, 1e-20f);
        bf16* orow = p.out + (size_t)token1 * TSTRIDE + head * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 16; ++nt2) {
            int dim = nt2 * 8 + 2 * tid;
            uint32_t v1 = pack2f(acc[nt2][2] * inv, acc[nt2][3] * inv);
            *reinterpret_cast<uint32_t*>(orow + dim) = v1;
        }
    }
}

// ---------------------------------------------------------------------------
// DiT cross-attention: Q [M,3072], K/V [512,3072], D=128, no mask/RoPE.
// Grid: (ceil(M/64), 24), block 128.
// ---------------------------------------------------------------------------
struct DitCrossAttnParams {
    const bf16* q;
    const bf16* k;
    const bf16* v;
    bf16* out;
    int M;
};

__global__ __launch_bounds__(128) void dit_cross_attn_kernel(DitCrossAttnParams p) {
    constexpr int D = 128, TSTRIDE = 3072, KEYS = 512, KS = 136, VS = 72;
    constexpr float SCALE = 0.08838834764831845f * 1.4426950408889634f;
    constexpr float NEG_INF = -INFINITY;

    __shared__ __align__(16) bf16 shK[64 * KS];
    __shared__ __align__(16) bf16 shV[D * VS];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;
    const int head = blockIdx.y;
    int token0 = blockIdx.x * 64 + warp * 16 + group;
    int token1 = token0 + 8;
    bool valid0 = token0 < p.M;
    bool valid1 = token1 < p.M;
    int t0 = valid0 ? token0 : 0;
    int t1 = valid1 ? token1 : 0;

    uint32_t qreg[8][4];
    const bf16* qrow0 = p.q + (size_t)t0 * TSTRIDE + head * D;
    const bf16* qrow1 = p.q + (size_t)t1 * TSTRIDE + head * D;
#pragma unroll
    for (int kc = 0; kc < 8; ++kc) {
        int d0 = kc * 16 + 2 * tid;
        qreg[kc][0] = valid0 ? *reinterpret_cast<const uint32_t*>(qrow0 + d0) : 0;
        qreg[kc][1] = valid1 ? *reinterpret_cast<const uint32_t*>(qrow1 + d0) : 0;
        qreg[kc][2] = valid0 ? *reinterpret_cast<const uint32_t*>(qrow0 + d0 + 8) : 0;
        qreg[kc][3] = valid1 ? *reinterpret_cast<const uint32_t*>(qrow1 + d0 + 8) : 0;
    }
    float rmax0 = NEG_INF, rmax1 = NEG_INF, rsum0 = 0.f, rsum1 = 0.f;
    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) { acc[i][0] = 0.f; acc[i][1] = 0.f; acc[i][2] = 0.f; acc[i][3] = 0.f; }

    for (int p0 = 0; p0 < KEYS; p0 += 64) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            int chunk = threadIdx.x + j * 128;
            int key_idx = chunk >> 4;
            int dim0 = (chunk & 15) * 8;
            int pk = p0 + key_idx;
            const bf16* kp = p.k + (size_t)pk * TSTRIDE + head * D + dim0;
            uint4 kv = *reinterpret_cast<const uint4*>(kp);
            const bf16* vp = p.v + (size_t)pk * TSTRIDE + head * D + dim0;
            uint4 vv = *reinterpret_cast<const uint4*>(vp);
            *reinterpret_cast<uint4*>(&shK[key_idx * KS + dim0]) = kv;
            const bf16* vels = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                int dm = dim0 + q;
                shV[dm * VS + (shv_pair_swz(dm, key_idx >> 1) << 1) + (key_idx & 1)] = vels[q];
            }
        }
        __syncthreads();
        float sc[8][4];
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float d[4] = {0.f, 0.f, 0.f, 0.f};
            int key_in_tile = nt * 8 + group;
#pragma unroll
            for (int kc = 0; kc < 8; ++kc) {
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid + 8]);
                mma_m16n8k16(d, qreg[kc][0], qreg[kc][1], qreg[kc][2], qreg[kc][3], b0, b1);
            }
            sc[nt][0] = d[0] * SCALE; sc[nt][1] = d[1] * SCALE;
            sc[nt][2] = d[2] * SCALE; sc[nt][3] = d[3] * SCALE;
        }
        float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
            m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
        }
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
        m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
        m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
        float nmax0 = fmaxf(rmax0, m0), nmax1 = fmaxf(rmax1, m1);
        float corr0 = exp2f(rmax0 - nmax0), corr1 = exp2f(rmax1 - nmax1);
        float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
        for (int nt = 0; nt < 8; ++nt) {
            float p00 = exp2f(sc[nt][0] - nmax0), p01 = exp2f(sc[nt][1] - nmax0);
            float p10 = exp2f(sc[nt][2] - nmax1), p11 = exp2f(sc[nt][3] - nmax1);
            sc[nt][0] = p00; sc[nt][1] = p01; sc[nt][2] = p10; sc[nt][3] = p11;
            sum0 += p00 + p01; sum1 += p10 + p11;
        }
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
        sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
        rsum0 = rsum0 * corr0 + sum0; rsum1 = rsum1 * corr1 + sum1;
        rmax0 = nmax0; rmax1 = nmax1;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            acc[i][0] *= corr0; acc[i][1] *= corr0;
            acc[i][2] *= corr1; acc[i][3] *= corr1;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint32_t pa0 = pack2f(sc[2 * c][0], sc[2 * c][1]);
            uint32_t pa1 = pack2f(sc[2 * c][2], sc[2 * c][3]);
            uint32_t pa2 = pack2f(sc[2 * c + 1][0], sc[2 * c + 1][1]);
            uint32_t pa3 = pack2f(sc[2 * c + 1][2], sc[2 * c + 1][3]);
            int kb = c * 16;
#pragma unroll
            for (int nt2 = 0; nt2 < 16; ++nt2) {
                int dim = nt2 * 8 + group;
                int sw = (dim >> 3) & 15;
                int p0 = (kb / 2 + tid) ^ sw;
                int p1 = (kb / 2 + tid + 4) ^ sw;
                uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p0]);
                uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p1]);
                mma_m16n8k16(acc[nt2], pa0, pa1, pa2, pa3, b0, b1);
            }
        }
        __syncthreads();
    }
    if (valid0) {
        float inv = 1.f / fmaxf(rsum0, 1e-20f);
        bf16* orow = p.out + (size_t)token0 * TSTRIDE + head * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 16; ++nt2) {
            int dim = nt2 * 8 + 2 * tid;
            *reinterpret_cast<uint32_t*>(orow + dim) = pack2f(acc[nt2][0] * inv, acc[nt2][1] * inv);
        }
    }
    if (valid1) {
        float inv = 1.f / fmaxf(rsum1, 1e-20f);
        bf16* orow = p.out + (size_t)token1 * TSTRIDE + head * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 16; ++nt2) {
            int dim = nt2 * 8 + 2 * tid;
            *reinterpret_cast<uint32_t*>(orow + dim) = pack2f(acc[nt2][2] * inv, acc[nt2][3] * inv);
        }
    }
}

// ---------------------------------------------------------------------------
// FlashDecoder GQA local attention (D=64, window 24x24, GQA 8q/2kv).
// q/out layout: [tokens][512] token-major (head*64 contiguous).
// cache layout: [2 kv heads][frames_max][4800][64].
// Grid: (300 spatial tiles, qf==1 ? 2 kv groups : 8 q heads), block 128.
// ---------------------------------------------------------------------------
struct FlashAttnParams {
    const bf16* q;
    bf16* out;
    const bf16* cache_k;
    const bf16* cache_v;
    const float* rope;
    int qf;
    int nf;
    int frames_max;
    int prev_frames;
};

__device__ __forceinline__ void flash_rope_cs(const float* rope, int t, int y, int x, int pair,
                                              float& c, float& s) {
    if (pair < 8) {
        int idx = t * 8 + pair;
        c = rope[idx];
        s = rope[64 + idx];
    } else if (pair < 20) {
        int j = pair - 8;
        int idx = y * 12 + j;
        c = rope[128 + idx];
        s = rope[128 + 720 + idx];
    } else {
        int j = pair - 20;
        int idx = x * 12 + j;
        c = rope[1568 + idx];
        s = rope[2528 + idx];
    }
}

__global__ __launch_bounds__(128, 4) void flash_attn_kernel(FlashAttnParams p) {
    constexpr int D = 64, H = 60, W = 80, SPAN = 4800, TSTRIDE = 512;
    constexpr int WH = 24, WW = 24, BSH = 4, BSW = 4, KS = 72, VS = 72;
    constexpr float SCALE = 0.125f * 1.4426950408889634f;
    constexpr float NEG_INF = -INFINITY;

    __shared__ __align__(16) bf16 shK[64 * KS];
    __shared__ __align__(16) bf16 shV[D * VS];
    __shared__ int sKy[64];
    __shared__ int sKx[64];

    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int group = lane >> 2;
    const int tid = lane & 3;

    const int tile = blockIdx.x;
    const int tile_y = tile / 20;
    const int tile_x = tile % 20;
    const int y0 = tile_y * BSH;
    const int x0 = tile_x * BSW;

    int qframe, qhead, kv_head;
    if (p.qf == 1) {
        kv_head = blockIdx.y;
        qhead = blockIdx.y * 4 + warp;
        qframe = 0;
    } else {
        qhead = blockIdx.y;
        kv_head = qhead >> 2;
        qframe = warp;
    }
    const int qpos = p.prev_frames + qframe;

    int qy0 = y0 + (group >> 2);
    int qx0 = x0 + (group & 3);
    int qy1 = qy0 + 2;
    int qx1 = qx0;
    int s0 = qy0 * W + qx0;
    int s1 = qy1 * W + qx1;
    int token0 = qframe * SPAN + s0;
    int token1 = qframe * SPAN + s1;

    // Load Q with 3D RoPE.
    uint32_t qreg[4][4];
    const bf16* qrow0 = p.q + (size_t)token0 * TSTRIDE + qhead * D;
    const bf16* qrow1 = p.q + (size_t)token1 * TSTRIDE + qhead * D;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        int pair0 = kc * 8 + tid;
        int pair2 = pair0 + 4;
        int d0 = kc * 16 + 2 * tid;
        float c00, s00, c01, s01, c10, s10, c11, s11;
        flash_rope_cs(p.rope, qpos, qy0, qx0, pair0, c00, s00);
        flash_rope_cs(p.rope, qpos, qy0, qx0, pair2, c01, s01);
        flash_rope_cs(p.rope, qpos, qy1, qx1, pair0, c10, s10);
        flash_rope_cs(p.rope, qpos, qy1, qx1, pair2, c11, s11);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(qrow0 + d0);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(qrow1 + d0);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(qrow0 + d0 + 8);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(qrow1 + d0 + 8);
        qreg[kc][0] = rot_pair(a0, c00, s00);
        qreg[kc][1] = rot_pair(a1, c10, s10);
        qreg[kc][2] = rot_pair(a2, c01, s01);
        qreg[kc][3] = rot_pair(a3, c11, s11);
    }

    float rmax0 = NEG_INF, rmax1 = NEG_INF, rsum0 = 0.f, rsum1 = 0.f;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = 0.f; acc[i][1] = 0.f; acc[i][2] = 0.f; acc[i][3] = 0.f; }

    // Key spatial rectangle.
    int ky_start = max(0, y0 - 12);
    int ky_end = min(H, y0 + 15);
    int kx_start = max(0, x0 - 12);
    int kx_end = min(W, x0 + 15);
    int krows = ky_end - ky_start;
    int kcols = kx_end - kx_start;
    int nkeys = krows * kcols;

    int top0 = qy0 - 12, bot0 = qy0 + 12;
    int top1 = qy1 - 12, bot1 = qy1 + 12;
    int left0 = qx0 - 12, right0 = qx0 + 12;
    int left1 = qx1 - 12, right1 = qx1 + 12;

    for (int f = 0; f < p.nf; ++f) {
        const bf16* kframe = p.cache_k + ((size_t)kv_head * p.frames_max + f) * SPAN * D;
        const bf16* vframe = p.cache_v + ((size_t)kv_head * p.frames_max + f) * SPAN * D;
        for (int p0 = 0; p0 < nkeys; p0 += 64) {
            // Load K/V tile (4 chunks of 8 dims per thread).
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                int chunk = threadIdx.x + j * 128;
                int key_idx = chunk >> 3; // 8 chunks per key (64 dims / 8)
                int dim0 = (chunk & 7) * 8;
                int pk = p0 + key_idx;
                uint4 kv = make_uint4(0, 0, 0, 0);
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (pk < nkeys) {
                    int ky = ky_start + pk / kcols;
                    int kx = kx_start + pk % kcols;
                    size_t tok = (size_t)(ky * W + kx);
                    uint4 raw = *reinterpret_cast<const uint4*>(kframe + tok * D + dim0);
                    kv = raw;
                    uint32_t* kr = reinterpret_cast<uint32_t*>(&kv);
#pragma unroll
                    for (int jj = 0; jj < 4; ++jj) {
                        int pair = (dim0 >> 1) + jj;
                        float c, s;
                        flash_rope_cs(p.rope, f, ky, kx, pair, c, s);
                        kr[jj] = rot_pair(kr[jj], c, s);
                    }
                    vv = *reinterpret_cast<const uint4*>(vframe + tok * D + dim0);
                }
                *reinterpret_cast<uint4*>(&shK[key_idx * KS + dim0]) = kv;
                const bf16* vels = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int dm = dim0 + q;
                    shV[dm * VS + (shv_pair_swz(dm, key_idx >> 1) << 1) + (key_idx & 1)] = vels[q];
                }
            }
            if (threadIdx.x < 64) {
                int pk = p0 + threadIdx.x;
                if (pk < nkeys) {
                    sKy[threadIdx.x] = ky_start + pk / kcols;
                    sKx[threadIdx.x] = kx_start + pk % kcols;
                } else {
                    sKy[threadIdx.x] = -1000;
                    sKx[threadIdx.x] = -1000;
                }
            }
            __syncthreads();
            float sc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int key_in_tile = nt * 8 + group;
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * tid + 8]);
                    mma_m16n8k16(d, qreg[kc][0], qreg[kc][1], qreg[kc][2], qreg[kc][3], b0, b1);
                }
                int j0 = nt * 8 + 2 * tid;
                int ya = sKy[j0], xa = sKx[j0];
                int yb = sKy[j0 + 1], xb = sKx[j0 + 1];
                bool ok0a = (ya >= top0) && (ya < bot0) && (xa >= left0) && (xa < right0);
                bool ok0b = (yb >= top0) && (yb < bot0) && (xb >= left0) && (xb < right0);
                bool ok1a = (ya >= top1) && (ya < bot1) && (xa >= left1) && (xa < right1);
                bool ok1b = (yb >= top1) && (yb < bot1) && (xb >= left1) && (xb < right1);
                sc[nt][0] = ok0a ? d[0] * SCALE : NEG_INF;
                sc[nt][1] = ok0b ? d[1] * SCALE : NEG_INF;
                sc[nt][2] = ok1a ? d[2] * SCALE : NEG_INF;
                sc[nt][3] = ok1b ? d[3] * SCALE : NEG_INF;
            }
            float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffff, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffff, m1, 2));
            float nmax0 = fmaxf(rmax0, m0), nmax1 = fmaxf(rmax1, m1);
            bool has0 = nmax0 > -3e38f, has1 = nmax1 > -3e38f;
            float safe0 = has0 ? nmax0 : 0.f, safe1 = has1 ? nmax1 : 0.f;
            float corr0 = (rmax0 > -3e38f) ? exp2f(rmax0 - nmax0) : 0.f;
            float corr1 = (rmax1 > -3e38f) ? exp2f(rmax1 - nmax1) : 0.f;
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p00 = (sc[nt][0] > -3e38f) ? exp2f(sc[nt][0] - safe0) : 0.f;
                float p01 = (sc[nt][1] > -3e38f) ? exp2f(sc[nt][1] - safe0) : 0.f;
                float p10 = (sc[nt][2] > -3e38f) ? exp2f(sc[nt][2] - safe1) : 0.f;
                float p11 = (sc[nt][3] > -3e38f) ? exp2f(sc[nt][3] - safe1) : 0.f;
                sc[nt][0] = p00; sc[nt][1] = p01; sc[nt][2] = p10; sc[nt][3] = p11;
                sum0 += p00 + p01; sum1 += p10 + p11;
            }
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffff, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffff, sum1, 2);
            rsum0 = rsum0 * corr0 + sum0; rsum1 = rsum1 * corr1 + sum1;
            rmax0 = nmax0; rmax1 = nmax1;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[i][0] *= corr0; acc[i][1] *= corr0;
                acc[i][2] *= corr1; acc[i][3] *= corr1;
            }
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t pa0 = pack2f(sc[2 * c][0], sc[2 * c][1]);
                uint32_t pa1 = pack2f(sc[2 * c][2], sc[2 * c][3]);
                uint32_t pa2 = pack2f(sc[2 * c + 1][0], sc[2 * c + 1][1]);
                uint32_t pa3 = pack2f(sc[2 * c + 1][2], sc[2 * c + 1][3]);
                int kb = c * 16;
#pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    int dim = nt2 * 8 + group;
                    int sw = (dim >> 3) & 15;
                    int p0 = (kb / 2 + tid) ^ sw;
                    int p1 = (kb / 2 + tid + 4) ^ sw;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p1]);
                    mma_m16n8k16(acc[nt2], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
            __syncthreads();
        }
    }
    {
        float inv0 = 1.f / fmaxf(rsum0, 1e-20f);
        float inv1 = 1.f / fmaxf(rsum1, 1e-20f);
        bf16* orow0 = p.out + (size_t)token0 * TSTRIDE + qhead * D;
        bf16* orow1 = p.out + (size_t)token1 * TSTRIDE + qhead * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 8; ++nt2) {
            int dim = nt2 * 8 + 2 * tid;
            *reinterpret_cast<uint32_t*>(orow0 + dim) = pack2f(acc[nt2][0] * inv0, acc[nt2][1] * inv0);
            *reinterpret_cast<uint32_t*>(orow1 + dim) = pack2f(acc[nt2][2] * inv1, acc[nt2][3] * inv1);
        }
    }
}
