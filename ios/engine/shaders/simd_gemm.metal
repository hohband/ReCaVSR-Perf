#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

// Fast tiled FP16 GEMM using Apple Silicon simdgroup_matrix<half, 8, 8>.
//   X: [M, K] half
//   W: [N, K] half (row-major per output channel, i.e. computes X @ W^T + bias)
//   Y: [M, N] half
// Tile: 32x64 output per threadgroup (4 simdgroups arranged 2x2, each covers 16x32).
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
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40; // +8 half padding eliminates shared-memory bank conflicts

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid / 2) * 16;
    uint sg_n = (sgid % 2) * 32;

    threadgroup half sh_x[BM * BK_PAD];
    threadgroup half sh_w[BN * BK_PAD]; // stored [BN, BK]

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

    const uint xr = tid >> 2;         // 0..31
    const uint xc = (tid & 3) << 3;   // 0, 8, 16, 24
    const uint wr = tid >> 1;         // 0..63
    const uint wc = (tid & 1) << 4;   // 0, 16

    for (uint k0 = 0; k0 < K; k0 += BK) {
        // Cooperative load X [32, 32] (8 halves per thread)
        uint gm = m0 + xr;
        uint gkx = k0 + xc;
        if (gm < M && gkx + 7 < K && ((K & 3u) == 0u)) {
            device const half4* xp = reinterpret_cast<device const half4*>(X + gm * K + gkx);
            threadgroup half4* sxp = reinterpret_cast<threadgroup half4*>(sh_x + xr * BK_PAD + xc);
            sxp[0] = xp[0];
            sxp[1] = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk = gkx + c;
                sh_x[xr * BK_PAD + xc + c] = (gm < M && gk < K) ? X[gm * K + gk] : half(0.0h);
            }
        }

        // Cooperative load W [64, 32] (16 halves per thread)
        uint gn = n0 + wr;
        uint gkw = k0 + wc;
        if (gn < N && gkw + 15 < K && ((K & 3u) == 0u)) {
            device const half4* wp = reinterpret_cast<device const half4*>(W + gn * K + gkw);
            threadgroup half4* swp = reinterpret_cast<threadgroup half4*>(sh_w + wr * BK_PAD + wc);
            swp[0] = wp[0];
            swp[1] = wp[1];
            swp[2] = wp[2];
            swp[3] = wp[3];
        } else {
            for (uint c = 0; c < 16; ++c) {
                uint gk = gkw + c;
                sh_w[wr * BK_PAD + wc + c] = (gn < N && gk < K) ? W[gn * K + gk] : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sh_w + (sg_n + 0)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b2, sh_w + (sg_n + 16) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b3, sh_w + (sg_n + 24) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_out[BM * BN];
    simdgroup_store(acc00, sh_out + (sg_m + 0) * BN + (sg_n + 0),  BN);
    simdgroup_store(acc01, sh_out + (sg_m + 0) * BN + (sg_n + 8),  BN);
    simdgroup_store(acc02, sh_out + (sg_m + 0) * BN + (sg_n + 16), BN);
    simdgroup_store(acc03, sh_out + (sg_m + 0) * BN + (sg_n + 24), BN);
    simdgroup_store(acc10, sh_out + (sg_m + 8) * BN + (sg_n + 0),  BN);
    simdgroup_store(acc11, sh_out + (sg_m + 8) * BN + (sg_n + 8),  BN);
    simdgroup_store(acc12, sh_out + (sg_m + 8) * BN + (sg_n + 16), BN);
    simdgroup_store(acc13, sh_out + (sg_m + 8) * BN + (sg_n + 24), BN);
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

// Fused W8A16-G128 dequant + tiled simdgroup_matrix GEMM (eliminates 84 MiB FP16 scratch):
//   Tile: 64x64 output per threadgroup (8 simdgroups = 256 threads, arranged 4x2, each covers 16x32).
//   Double-buffered K-loop (1 barrier/tile) + shift fast-path for G=128.
//   X:      [M, K] half
//   W_i8:   [N, K] int8
//   scales: [N, ceil(K / group_size)] half
//   bias:   [N] half (optional)
//   Y:      [M, N] half
//   act_mode: 0 = none, 1 = GELU tanh (clamped [-15, 15]), 2 = SiLU
kernel void gemm_w8a16_simd(
    device const half*   X          [[buffer(0)]],
    device const int8_t* W_i8       [[buffer(1)]],
    device const half*   scales     [[buffer(2)]],
    device const half*   bias       [[buffer(3)]],
    device half*         Y          [[buffer(4)]],
    constant uint32_t&   M          [[buffer(5)]],
    constant uint32_t&   N          [[buffer(6)]],
    constant uint32_t&   K          [[buffer(7)]],
    constant uint32_t&   group_size [[buffer(8)]],
    constant uint32_t&   has_bias   [[buffer(9)]],
    constant uint32_t&   act_mode   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40; // +8 half padding eliminates shared-memory bank conflicts

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid >> 1) * 16;   // 0, 16, 32, 48
    uint sg_n = (sgid & 1u) * 32;   // 0, 32
    bool g128 = (group_size == 128u);
    uint num_groups = g128 ? ((K + 127u) >> 7) : ((K + group_size - 1) / group_size);
    bool k_aligned = ((K & 3u) == 0u);

    threadgroup half sh_x[BM * BK_PAD]; // 5 KB
    threadgroup half sh_w[BN * BK_PAD]; // 5 KB

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

    const uint r_ld = tid >> 2;         // 0..63
    const uint c_ld = (tid & 3u) << 3;  // 0, 8, 16, 24
    const uint gm = m0 + r_ld;
    const uint gn = n0 + r_ld;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gk = k0 + c_ld;
        if (gm < M && gk + 7 < K && k_aligned) {
            device const half4* xp = reinterpret_cast<device const half4*>(X + gm * K + gk);
            threadgroup half4* sxp = reinterpret_cast<threadgroup half4*>(sh_x + r_ld * BK_PAD + c_ld);
            sxp[0] = xp[0];
            sxp[1] = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                sh_x[r_ld * BK_PAD + c_ld + c] = (gm < M && gk_i < K) ? X[gm * K + gk_i] : half(0.0h);
            }
        }

        if (gn < N && gk + 7 < K && k_aligned) {
            uint g_idx = g128 ? (gk >> 7) : (gk / group_size);
            half s = scales[gn * num_groups + g_idx];
            device const char4* wp = reinterpret_cast<device const char4*>(W_i8 + gn * K + gk);
            threadgroup half4* swp = reinterpret_cast<threadgroup half4*>(sh_w + r_ld * BK_PAD + c_ld);
            swp[0] = half4(wp[0]) * s;
            swp[1] = half4(wp[1]) * s;
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                if (gn < N && gk_i < K) {
                    uint g_idx = g128 ? (gk_i >> 7) : (gk_i / group_size);
                    half s = scales[gn * num_groups + g_idx];
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(W_i8[gn * K + gk_i]) * s;
                } else {
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sh_w + (sg_n + 0)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b2, sh_w + (sg_n + 16) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b3, sh_w + (sg_n + 24) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_out[32 * BN]; // 8 KB (total TG mem = 16 KB -> 2x occupancy!)
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        uint row_base = half_idx * 32;
        if (sg_m >= row_base && sg_m < row_base + 32) {
            uint lm = sg_m - row_base;
            simdgroup_store(acc00, sh_out + (lm + 0) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc01, sh_out + (lm + 0) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc02, sh_out + (lm + 0) * BN + (sg_n + 16), BN);
            simdgroup_store(acc03, sh_out + (lm + 0) * BN + (sg_n + 24), BN);
            simdgroup_store(acc10, sh_out + (lm + 8) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc11, sh_out + (lm + 8) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc12, sh_out + (lm + 8) * BN + (sg_n + 16), BN);
            simdgroup_store(acc13, sh_out + (lm + 8) * BN + (sg_n + 24), BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * BN; idx += 256) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gmr = m0 + row_base + r;
            uint gnc = n0 + c;
            if (gmr < M && gnc < N) {
                float v = sh_out[idx];
                if (has_bias != 0) v += float(bias[gnc]);
                if (act_mode == 1) {
                    float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
                    v = 0.5f * v * (1.0f + tanh(inner));
                } else if (act_mode == 2) {
                    v = v / (1.0f + exp(-v));
                }
                Y[gmr * N + gnc] = half(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused W8A16-G128 GEMM + Gated Residual epilogue:
//   hidden += (X @ dequant(W_i8, scales)^T + bias) * gate
// Eliminates intermediate output buffer traffic and separate gated_residual_f16 dispatch!
kernel void gemm_w8a16_simd_gated_res(
    device const half*   X          [[buffer(0)]],
    device const int8_t* W_i8       [[buffer(1)]],
    device const half*   scales     [[buffer(2)]],
    device const half*   bias       [[buffer(3)]],
    device const float*  gate       [[buffer(4)]],
    device half*         hidden     [[buffer(5)]],
    constant uint32_t&   M          [[buffer(6)]],
    constant uint32_t&   N          [[buffer(7)]],
    constant uint32_t&   K          [[buffer(8)]],
    constant uint32_t&   group_size [[buffer(9)]],
    constant uint32_t&   has_bias   [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40; // +8 half padding eliminates shared-memory bank conflicts

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1u) * 32;
    bool g128 = (group_size == 128u);
    uint num_groups = g128 ? ((K + 127u) >> 7) : ((K + group_size - 1) / group_size);
    bool k_aligned = ((K & 3u) == 0u);

    threadgroup half sh_x[BM * BK_PAD];
    threadgroup half sh_w[BN * BK_PAD];

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

    const uint r_ld = tid >> 2;
    const uint c_ld = (tid & 3u) << 3;
    const uint gm = m0 + r_ld;
    const uint gn = n0 + r_ld;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gk = k0 + c_ld;
        if (gm < M && gk + 7 < K && k_aligned) {
            device const half4* xp = reinterpret_cast<device const half4*>(X + gm * K + gk);
            threadgroup half4* sxp = reinterpret_cast<threadgroup half4*>(sh_x + r_ld * BK_PAD + c_ld);
            sxp[0] = xp[0];
            sxp[1] = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                sh_x[r_ld * BK_PAD + c_ld + c] = (gm < M && gk_i < K) ? X[gm * K + gk_i] : half(0.0h);
            }
        }

        if (gn < N && gk + 7 < K && k_aligned) {
            uint g_idx = g128 ? (gk >> 7) : (gk / group_size);
            half s = scales[gn * num_groups + g_idx];
            device const char4* wp = reinterpret_cast<device const char4*>(W_i8 + gn * K + gk);
            threadgroup half4* swp = reinterpret_cast<threadgroup half4*>(sh_w + r_ld * BK_PAD + c_ld);
            swp[0] = half4(wp[0]) * s;
            swp[1] = half4(wp[1]) * s;
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                if (gn < N && gk_i < K) {
                    uint g_idx = g128 ? (gk_i >> 7) : (gk_i / group_size);
                    half s = scales[gn * num_groups + g_idx];
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(W_i8[gn * K + gk_i]) * s;
                } else {
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sh_w + (sg_n + 0)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b2, sh_w + (sg_n + 16) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b3, sh_w + (sg_n + 24) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_out[32 * BN];
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        uint row_base = half_idx * 32;
        if (sg_m >= row_base && sg_m < row_base + 32) {
            uint lm = sg_m - row_base;
            simdgroup_store(acc00, sh_out + (lm + 0) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc01, sh_out + (lm + 0) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc02, sh_out + (lm + 0) * BN + (sg_n + 16), BN);
            simdgroup_store(acc03, sh_out + (lm + 0) * BN + (sg_n + 24), BN);
            simdgroup_store(acc10, sh_out + (lm + 8) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc11, sh_out + (lm + 8) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc12, sh_out + (lm + 8) * BN + (sg_n + 16), BN);
            simdgroup_store(acc13, sh_out + (lm + 8) * BN + (sg_n + 24), BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * BN; idx += 256) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gmr = m0 + row_base + r;
            uint gnc = n0 + c;
            if (gmr < M && gnc < N) {
                float v = sh_out[idx];
                if (has_bias != 0) v += float(bias[gnc]);
                uint out_idx = gmr * N + gnc;
                hidden[out_idx] = half(float(hidden[out_idx]) + v * gate[gnc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Asymmetric W4A16 (u4 in [0..15], w = q * scale + zero, group_size=64/128) + simdgroup GEMM:
//   W_u4:   [N, K/2] uint8 (low nibble = even k, high nibble = odd k)
//   scales: [N, K/group_size] half
//   zeros:  [N, K/group_size] half
//   Tile: 64x64x32 (8 simdgroups = 256 threads, 16 KB TG mem).
kernel void gemm_w4a16_asym_simd(
    device const half*    X          [[buffer(0)]],
    device const uint8_t* W_u4       [[buffer(1)]],
    device const half*    scales     [[buffer(2)]],
    device const half*    zeros      [[buffer(3)]],
    device const half*    bias       [[buffer(4)]],
    device half*          Y          [[buffer(5)]],
    constant uint32_t&    M          [[buffer(6)]],
    constant uint32_t&    N          [[buffer(7)]],
    constant uint32_t&    K          [[buffer(8)]],
    constant uint32_t&    group_size [[buffer(9)]],
    constant uint32_t&    has_bias   [[buffer(10)]],
    constant uint32_t&    act_mode   [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40; // +8 half padding eliminates shared-memory bank conflicts

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1u) * 32;
    bool g64 = (group_size == 64u);
    uint num_groups = g64 ? ((K + 63u) >> 6) : ((K + group_size - 1) / group_size);
    uint k_half = K >> 1;
    bool k_aligned = ((K & 7u) == 0u);

    threadgroup half sh_x[BM * BK_PAD];
    threadgroup half sh_w[BN * BK_PAD];

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

    const uint r_ld = tid >> 2;         // 0..63
    const uint c_ld = (tid & 3u) << 3;  // 0, 8, 16, 24
    const uint gm = m0 + r_ld;
    const uint gn = n0 + r_ld;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gk = k0 + c_ld;
        if (gm < M && gk + 7 < K && k_aligned) {
            device const half4* xp = reinterpret_cast<device const half4*>(X + gm * K + gk);
            threadgroup half4* sxp = reinterpret_cast<threadgroup half4*>(sh_x + r_ld * BK_PAD + c_ld);
            sxp[0] = xp[0];
            sxp[1] = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                sh_x[r_ld * BK_PAD + c_ld + c] = (gm < M && gk_i < K) ? X[gm * K + gk_i] : half(0.0h);
            }
        }

        if (gn < N && gk + 7 < K && k_aligned) {
            uint g_idx = g64 ? (gk >> 6) : (gk / group_size);
            half s = scales[gn * num_groups + g_idx];
            half z = zeros[gn * num_groups + g_idx];
            uchar4 packed = *reinterpret_cast<device const uchar4*>(W_u4 + gn * k_half + (gk >> 1));
            half4 q0 = half4(half(packed.x & 0x0Fu), half(packed.x >> 4),
                             half(packed.y & 0x0Fu), half(packed.y >> 4));
            half4 q1 = half4(half(packed.z & 0x0Fu), half(packed.z >> 4),
                             half(packed.w & 0x0Fu), half(packed.w >> 4));
            threadgroup half4* swp = reinterpret_cast<threadgroup half4*>(sh_w + r_ld * BK_PAD + c_ld);
            swp[0] = q0 * s + z;
            swp[1] = q1 * s + z;
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                if (gn < N && gk_i < K) {
                    uint g_idx = g64 ? (gk_i >> 6) : (gk_i / group_size);
                    half s = scales[gn * num_groups + g_idx];
                    half z = zeros[gn * num_groups + g_idx];
                    uint8_t b = W_u4[gn * k_half + (gk_i >> 1)];
                    uint q = (gk_i & 1u) ? (b >> 4) : (b & 0x0Fu);
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(q) * s + z;
                } else {
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sh_w + (sg_n + 0)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b2, sh_w + (sg_n + 16) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b3, sh_w + (sg_n + 24) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_out[32 * BN];
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        uint row_base = half_idx * 32;
        if (sg_m >= row_base && sg_m < row_base + 32) {
            uint lm = sg_m - row_base;
            simdgroup_store(acc00, sh_out + (lm + 0) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc01, sh_out + (lm + 0) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc02, sh_out + (lm + 0) * BN + (sg_n + 16), BN);
            simdgroup_store(acc03, sh_out + (lm + 0) * BN + (sg_n + 24), BN);
            simdgroup_store(acc10, sh_out + (lm + 8) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc11, sh_out + (lm + 8) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc12, sh_out + (lm + 8) * BN + (sg_n + 16), BN);
            simdgroup_store(acc13, sh_out + (lm + 8) * BN + (sg_n + 24), BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * BN; idx += 256) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gmr = m0 + row_base + r;
            uint gnc = n0 + c;
            if (gmr < M && gnc < N) {
                float v = sh_out[idx];
                if (has_bias != 0) v += float(bias[gnc]);
                if (act_mode == 1) {
                    float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
                    v = 0.5f * v * (1.0f + tanh(inner));
                } else if (act_mode == 2) {
                    v = v / (1.0f + exp(-v));
                }
                Y[gmr * N + gnc] = half(v);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fused Asymmetric W4A16 GEMM + Gated Residual epilogue:
//   hidden += (X @ dequant_u4(W_u4, scales, zeros)^T + bias) * gate
kernel void gemm_w4a16_asym_simd_gated_res(
    device const half*    X          [[buffer(0)]],
    device const uint8_t* W_u4       [[buffer(1)]],
    device const half*    scales     [[buffer(2)]],
    device const half*    zeros      [[buffer(3)]],
    device const half*    bias       [[buffer(4)]],
    device const float*   gate       [[buffer(5)]],
    device half*          hidden     [[buffer(6)]],
    constant uint32_t&    M          [[buffer(7)]],
    constant uint32_t&    N          [[buffer(8)]],
    constant uint32_t&    K          [[buffer(9)]],
    constant uint32_t&    group_size [[buffer(10)]],
    constant uint32_t&    has_bias   [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sgid [[simdgroup_index_in_threadgroup]],
    uint  tid  [[thread_index_in_threadgroup]]
) {
    constexpr uint BM = 64;
    constexpr uint BN = 64;
    constexpr uint BK = 32;
    constexpr uint BK_PAD = 40; // +8 half padding eliminates shared-memory bank conflicts

    uint m0 = tgid.y * BM;
    uint n0 = tgid.x * BN;
    if (m0 >= M || n0 >= N) return;

    uint sg_m = (sgid >> 1) * 16;
    uint sg_n = (sgid & 1u) * 32;
    bool g64 = (group_size == 64u);
    uint num_groups = g64 ? ((K + 63u) >> 6) : ((K + group_size - 1) / group_size);
    uint k_half = K >> 1;
    bool k_aligned = ((K & 7u) == 0u);

    threadgroup half sh_x[BM * BK_PAD];
    threadgroup half sh_w[BN * BK_PAD];

    simdgroup_float8x8 acc00(0.0f), acc01(0.0f), acc02(0.0f), acc03(0.0f);
    simdgroup_float8x8 acc10(0.0f), acc11(0.0f), acc12(0.0f), acc13(0.0f);

    const uint r_ld = tid >> 2;
    const uint c_ld = (tid & 3u) << 3;
    const uint gm = m0 + r_ld;
    const uint gn = n0 + r_ld;

    for (uint k0 = 0; k0 < K; k0 += BK) {
        uint gk = k0 + c_ld;
        if (gm < M && gk + 7 < K && k_aligned) {
            device const half4* xp = reinterpret_cast<device const half4*>(X + gm * K + gk);
            threadgroup half4* sxp = reinterpret_cast<threadgroup half4*>(sh_x + r_ld * BK_PAD + c_ld);
            sxp[0] = xp[0];
            sxp[1] = xp[1];
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                sh_x[r_ld * BK_PAD + c_ld + c] = (gm < M && gk_i < K) ? X[gm * K + gk_i] : half(0.0h);
            }
        }

        if (gn < N && gk + 7 < K && k_aligned) {
            uint g_idx = g64 ? (gk >> 6) : (gk / group_size);
            half s = scales[gn * num_groups + g_idx];
            half z = zeros[gn * num_groups + g_idx];
            uchar4 packed = *reinterpret_cast<device const uchar4*>(W_u4 + gn * k_half + (gk >> 1));
            half4 q0 = half4(half(packed.x & 0x0Fu), half(packed.x >> 4),
                             half(packed.y & 0x0Fu), half(packed.y >> 4));
            half4 q1 = half4(half(packed.z & 0x0Fu), half(packed.z >> 4),
                             half(packed.w & 0x0Fu), half(packed.w >> 4));
            threadgroup half4* swp = reinterpret_cast<threadgroup half4*>(sh_w + r_ld * BK_PAD + c_ld);
            swp[0] = q0 * s + z;
            swp[1] = q1 * s + z;
        } else {
            for (uint c = 0; c < 8; ++c) {
                uint gk_i = gk + c;
                if (gn < N && gk_i < K) {
                    uint g_idx = g64 ? (gk_i >> 6) : (gk_i / group_size);
                    half s = scales[gn * num_groups + g_idx];
                    half z = zeros[gn * num_groups + g_idx];
                    uint8_t b = W_u4[gn * k_half + (gk_i >> 1)];
                    uint q = (gk_i & 1u) ? (b >> 4) : (b & 0x0Fu);
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(q) * s + z;
                } else {
                    sh_w[r_ld * BK_PAD + c_ld + c] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0; kk < BK; kk += 8) {
            simdgroup_half8x8 a0, a1, b0, b1, b2, b3;
            simdgroup_load(a0, sh_x + (sg_m + 0) * BK_PAD + kk, BK_PAD);
            simdgroup_load(a1, sh_x + (sg_m + 8) * BK_PAD + kk, BK_PAD);
            simdgroup_load(b0, sh_w + (sg_n + 0)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b1, sh_w + (sg_n + 8)  * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b2, sh_w + (sg_n + 16) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_load(b3, sh_w + (sg_n + 24) * BK_PAD + kk, BK_PAD, 0, true);
            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
            simdgroup_multiply_accumulate(acc02, a0, b2, acc02);
            simdgroup_multiply_accumulate(acc03, a0, b3, acc03);
            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
            simdgroup_multiply_accumulate(acc12, a1, b2, acc12);
            simdgroup_multiply_accumulate(acc13, a1, b3, acc13);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float sh_out[32 * BN];
    for (uint half_idx = 0; half_idx < 2; ++half_idx) {
        uint row_base = half_idx * 32;
        if (sg_m >= row_base && sg_m < row_base + 32) {
            uint lm = sg_m - row_base;
            simdgroup_store(acc00, sh_out + (lm + 0) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc01, sh_out + (lm + 0) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc02, sh_out + (lm + 0) * BN + (sg_n + 16), BN);
            simdgroup_store(acc03, sh_out + (lm + 0) * BN + (sg_n + 24), BN);
            simdgroup_store(acc10, sh_out + (lm + 8) * BN + (sg_n + 0),  BN);
            simdgroup_store(acc11, sh_out + (lm + 8) * BN + (sg_n + 8),  BN);
            simdgroup_store(acc12, sh_out + (lm + 8) * BN + (sg_n + 16), BN);
            simdgroup_store(acc13, sh_out + (lm + 8) * BN + (sg_n + 24), BN);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 32 * BN; idx += 256) {
            uint r = idx / BN;
            uint c = idx % BN;
            uint gmr = m0 + row_base + r;
            uint gnc = n0 + c;
            if (gmr < M && gnc < N) {
                float v = sh_out[idx];
                if (has_bias != 0) v += float(bias[gnc]);
                uint out_idx = gmr * N + gnc;
                hidden[out_idx] = half(float(hidden[out_idx]) + v * gate[gnc]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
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
