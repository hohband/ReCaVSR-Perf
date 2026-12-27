#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Fast tiled FP16 GEMM using Apple Silicon simdgroup_matrix<half, 8, 8>.
//   X: [M, K] half
//   W: [N, K] half (row-major per output channel, i.e. computes X @ W^T + bias)
//   Y: [M, N] half
// Tile: 32x32 output per threadgroup (4 simdgroups arranged 2x2, each covers 16x16).
// Accumulation is FP32.
kernel void gemm_f16_simd(
    device const half* X         [[buffer(0)]],
    device const half* W         [[buffer(1)]],
    device const half* bias      [[buffer(2)]],
    device half*       Y         [[buffer(3)]],
    constant uint32_t& M         [[buffer(4)]],
    constant uint32_t& N         [[buffer(5)]],
    constant uint32_t& K         [[buffer(6)]],
    constant uint32_t& has_bias  [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 32;
    constexpr uint BN = 32;
    constexpr uint BK = 32;

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid / 2) * 16;
    uint sg_n = (sgid % 2) * 16;

    threadgroup half sh_x[BM * BK];
    threadgroup half sh_w[BN * BK]; // stored [N, K]

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Cooperative load X [BM, BK] and W [BN, BK] using 128 threads (4 simdgroups)
        for (uint idx = tid; idx < BM * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gm = m0 + r;
            uint gk = k0 + c;
            sh_x[idx] = (gm < M && gk < K) ? X[gm * K + gk] : half(0.0h);
        }
        for (uint idx = tid; idx < BN * BK; idx += 128) {
            uint r = idx / BK;
            uint c = idx % BK;
            uint gn = n0 + r;
            uint gk = k0 + c;
            sh_w[idx] = (gn < N && gk < K) ? W[gn * K + gk] : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK + kk, BK);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK + kk, BK);
            // W is [BN, BK], transpose=true loads [8, 8] as W^T
            simdgroup_load(b0, sh_w + (sg_n + 0) * BK + kk, BK, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8) * BK + kk, BK, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store via threadgroup scratch to safely handle boundary clipping and bias add.
    threadgroup float sh_out[BM * BN];
    simdgroup_store(acc00, sh_out + (sg_m + 0) * BN + (sg_n + 0), BN);
    simdgroup_store(acc01, sh_out + (sg_m + 0) * BN + (sg_n + 8), BN);
    simdgroup_store(acc10, sh_out + (sg_m + 8) * BN + (sg_n + 0), BN);
    simdgroup_store(acc11, sh_out + (sg_m + 8) * BN + (sg_n + 8), BN);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < BM * BN; idx += 128) {
        uint r = idx / BN;
        uint c = idx % BN;
        uint gm = m0 + r;
        uint gn = n0 + c;
        if (gm < M && gn < N) {
            float v = sh_out[idx];
            if (has_bias != 0) v += float(bias[gn]);
            Y[gm * N + gn] = half(v);
        }
    }
}

// ChannelRMSNorm3d for LQ4xProj: x [C, T, H, W] half, weight [C] half
kernel void channel_rmsnorm_f16(
    device const half* x       [[buffer(0)]],
    device const half* weight  [[buffer(1)]],
    device half*       out     [[buffer(2)]],
    constant uint32_t& C       [[buffer(3)]],
    constant uint32_t& spatial [[buffer(4)]], // T * H * W
    constant float&    eps     [[buffer(5)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= spatial) return;
    float sum_sq = 0.0f;
    for (uint32_t c = 0; c < C; ++c) {
        float v = float(x[c * spatial + gid]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrt(sum_sq / float(C) + eps);
    for (uint32_t c = 0; c < C; ++c) {
        uint32_t idx = c * spatial + gid;
        out[idx] = half(float(x[idx]) * inv_rms * float(weight[c]));
    }
}

// Convert normalized RGB [T, H, W, 3] float/half into pixel-unshuffled [T, 768, H/16, W/16] half
// Matches einops rearrange(x, "b c t (h ph) (w pw) -> b (c ph pw) t h w", ph=16, pw=16)
kernel void lq_pixel_unshuffle16_u8_to_f16(
    device const uchar* rgb_in [[buffer(0)]], // [T, H, W, 3]
    device half*        out    [[buffer(1)]], // [768, T, H16, W16]
    constant uint32_t&  T      [[buffer(2)]],
    constant uint32_t&  H      [[buffer(3)]],
    constant uint32_t&  W      [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]] // (w16, h16, t)
) {
    uint32_t W16 = W / 16;
    uint32_t H16 = H / 16;
    uint32_t x16 = gid.x;
    uint32_t y16 = gid.y;
    uint32_t t = gid.z;
    if (x16 >= W16 || y16 >= H16 || t >= T) return;

    uint32_t spatial_out = T * H16 * W16;
    uint32_t out_pos = (t * H16 + y16) * W16 + x16;
    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t ph = 0; ph < 16; ++ph) {
            uint32_t y = y16 * 16 + ph;
            for (uint32_t pw = 0; pw < 16; ++pw) {
                uint32_t x = x16 * 16 + pw;
                uint32_t ch = (c * 16 + ph) * 16 + pw;
                uchar u = rgb_in[((t * H + y) * W + x) * 3 + c];
                float v = (float(u) / 127.5f) - 1.0f;
                out[ch * spatial_out + out_pos] = half(v);
            }
        }
    }
}

// Residual elementwise add: dst += src
kernel void add_inplace_f16(
    device half*       dst   [[buffer(0)]],
    device const half* src   [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(float(dst[gid]) + float(src[gid]));
}

// Bias add for [M, N] half row-major
kernel void add_bias_f16(
    device half*       x    [[buffer(0)]],
    device const half* bias [[buffer(1)]],
    constant uint32_t& M    [[buffer(2)]],
    constant uint32_t& N    [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]]
) {
    if (gid.y >= M || gid.x >= N) return;
    uint32_t idx = gid.y * N + gid.x;
    x[idx] = half(float(x[idx]) + float(bias[gid.x]));
}
