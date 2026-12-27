#include <metal_stdlib>
using namespace metal;

// Packed symmetric INT4 (two signed [-7..7] values per byte, stored with +8 bias as unsigned 4-bit nibbles)
// Layout: weights [N, K/2] uint8, scales [N, ceil(K/group_size)] half, out [N, K] half.
kernel void dequant_w4a16_to_f16(
    device const uint8_t* w_packed   [[buffer(0)]],
    device const half*    scales     [[buffer(1)]],
    device half*          out_f16    [[buffer(2)]],
    constant uint32_t&    N          [[buffer(3)]],
    constant uint32_t&    K          [[buffer(4)]],
    constant uint32_t&    group_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t pair_col = gid.x; // each thread unpacks 2 elements along K
    uint32_t row = gid.y;
    uint32_t k_pairs = K >> 1;
    if (row >= N || pair_col >= k_pairs) return;

    uint32_t k0 = pair_col << 1;
    uint32_t k1 = k0 + 1;
    uint32_t num_groups = (K + group_size - 1) / group_size;

    uint8_t byte_val = w_packed[row * k_pairs + pair_col];
    int q0 = int(byte_val & 0x0Fu) - 8;
    int q1 = int((byte_val >> 4) & 0x0Fu) - 8;

    half s0 = scales[row * num_groups + (k0 / group_size)];
    half s1 = scales[row * num_groups + (k1 / group_size)];

    uint32_t out_base = row * K;
    out_f16[out_base + k0] = half(q0) * s0;
    out_f16[out_base + k1] = half(q1) * s1;
}

// Symmetric INT8 weight dequantization: weights [N, K] int8, scales [N, ceil(K/group_size)] half
kernel void dequant_w8a16_to_f16(
    device const int8_t*  w_i8       [[buffer(0)]],
    device const half*    scales     [[buffer(1)]],
    device half*          out_f16    [[buffer(2)]],
    constant uint32_t&    N          [[buffer(3)]],
    constant uint32_t&    K          [[buffer(4)]],
    constant uint32_t&    group_size [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t col = gid.x;
    uint32_t row = gid.y;
    if (row >= N || col >= K) return;

    uint32_t num_groups = (K + group_size - 1) / group_size;
    int8_t q = w_i8[row * K + col];
    half s = scales[row * num_groups + (col / group_size)];
    out_f16[row * K + col] = half(q) * s;
}

// FP32-accumulated RMSNorm over hidden dim D (one threadgroup per row).
kernel void rmsnorm_f16(
    device const half* x      [[buffer(0)]],
    device const half* weight [[buffer(1)]],
    device half*       out    [[buffer(2)]],
    constant uint32_t& D      [[buffer(3)]],
    constant float&    eps    [[buffer(4)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tcount               [[threads_per_threadgroup]]
) {
    threadgroup float partial[256];
    uint32_t base = row * D;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < D; i += tcount) {
        float v = float(x[base + i]);
        sum_sq += v * v;
    }
    partial[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tcount >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            partial[tid] += partial[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float inv_rms = rsqrt(partial[0] / float(D) + eps);
    for (uint32_t i = tid; i < D; i += tcount) {
        float v = float(x[base + i]) * inv_rms * float(weight[i]);
        out[base + i] = half(v);
    }
}

// In-place SwiGLU activation: gate = silu(gate) * up
kernel void swiglu_f16(
    device half*       gate [[buffer(0)]],
    device const half* up   [[buffer(1)]],
    constant uint32_t& count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float g = float(gate[gid]);
    float u = float(up[gid]);
    float sig = 1.0f / (1.0f + exp(-g));
    gate[gid] = half((g * sig) * u);
}
