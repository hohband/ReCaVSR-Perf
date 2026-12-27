#include <metal_stdlib>
using namespace metal;

// Fused W8A16 group-128 GEMM (prototype baseline before simdgroup_matrix tiling):
//   X:      [M, K] half
//   W_i8:   [N, K] int8  (row-major per output channel)
//   scales: [N, ceil(K/group_size)] half
//   bias:   optional [N] half (pass nullptr & has_bias=0 if unused)
//   Y:      [M, N] half
// Computes Y = X * dequant(W_i8, scales)^T + bias in FP32 accumulation.
kernel void gemm_w8a16_g128_f16(
    device const half*    X          [[buffer(0)]],
    device const int8_t*  W_i8       [[buffer(1)]],
    device const half*    scales     [[buffer(2)]],
    device const half*    bias       [[buffer(3)]],
    device half*          Y          [[buffer(4)]],
    constant uint32_t&    M          [[buffer(5)]],
    constant uint32_t&    N          [[buffer(6)]],
    constant uint32_t&    K          [[buffer(7)]],
    constant uint32_t&    group_size [[buffer(8)]],
    constant uint32_t&    has_bias   [[buffer(9)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t n = gid.x;
    uint32_t m = gid.y;
    if (m >= M || n >= N) return;

    uint32_t num_groups = (K + group_size - 1) / group_size;
    device const half* x_row = X + m * K;
    device const int8_t* w_row = W_i8 + n * K;
    device const half* s_row = scales + n * num_groups;

    float acc = 0.0f;
    for (uint32_t g = 0; g < num_groups; ++g) {
        uint32_t k_start = g * group_size;
        uint32_t k_end = min(k_start + group_size, K);
        float s = float(s_row[g]);
        float g_acc = 0.0f;
        for (uint32_t k = k_start; k < k_end; ++k) {
            g_acc += float(x_row[k]) * float(w_row[k]);
        }
        acc += g_acc * s;
    }

    if (has_bias != 0) {
        acc += float(bias[n]);
    }
    Y[m * N + n] = half(acc);
}

// FP32-accumulated LayerNorm + AdaLN modulation:
//   out = LayerNorm(x) * (1 + scale) + shift
kernel void adaln_layernorm_f16(
    device const half*  x     [[buffer(0)]],
    device const float* shift [[buffer(1)]],
    device const float* scale [[buffer(2)]],
    device half*        out   [[buffer(3)]],
    constant uint32_t&  D     [[buffer(4)]],
    constant float&     eps   [[buffer(5)]],
    uint row                  [[threadgroup_position_in_grid]],
    uint tid                  [[thread_index_in_threadgroup]],
    uint tcount               [[threads_per_threadgroup]]
) {
    threadgroup float p_sum[256];
    threadgroup float p_sq[256];

    uint32_t base = row * D;
    float sum = 0.0f;
    float sum_sq = 0.0f;
    for (uint32_t i = tid; i < D; i += tcount) {
        float v = float(x[base + i]);
        sum += v;
        sum_sq += v * v;
    }
    p_sum[tid] = sum;
    p_sq[tid] = sum_sq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = tcount >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) {
            p_sum[tid] += p_sum[tid + stride];
            p_sq[tid] += p_sq[tid + stride];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float mean = p_sum[0] / float(D);
    float var = max(0.0f, p_sq[0] / float(D) - mean * mean);
    float inv_std = rsqrt(var + eps);

    for (uint32_t i = tid; i < D; i += tcount) {
        float n = (float(x[base + i]) - mean) * inv_std;
        float y = n * (1.0f + scale[i]) + shift[i];
        out[base + i] = half(y);
    }
}

// Gated residual update in FP32: hidden = hidden + out * gate
kernel void gated_residual_f16(
    device half*        hidden [[buffer(0)]],
    device const half*  out    [[buffer(1)]],
    device const float* gate   [[buffer(2)]],
    constant uint32_t&  tokens [[buffer(3)]],
    constant uint32_t&  D      [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t d = gid.x;
    uint32_t t = gid.y;
    if (t >= tokens || d >= D) return;
    uint32_t idx = t * D + d;
    float h = float(hidden[idx]) + float(out[idx]) * gate[d];
    hidden[idx] = half(h);
}

// GELU (tanh approximation, matches Wan DiT FFN; clamped to avoid fast-math tanh NaN for |v| > ~10)
kernel void gelu_tanh_f16(
    device half*       x     [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = float(x[gid]);
    float inner = clamp(0.7978845608f * (v + 0.044715f * v * v * v), -15.0f, 15.0f);
    x[gid] = half(0.5f * v * (1.0f + tanh(inner)));
}

// SiLU in-place
kernel void silu_f16(
    device half*       x     [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    float v = float(x[gid]);
    x[gid] = half(v / (1.0f + exp(-v)));
}

// Apply rotary embedding to paired channels (in-place):
// x: [rows, head_dim], cos/sin: [rows, head_dim/2]
kernel void apply_rope_pair_f16(
    device half*       x        [[buffer(0)]],
    device const half* cos_tab  [[buffer(1)]],
    device const half* sin_tab  [[buffer(2)]],
    constant uint32_t& rows     [[buffer(3)]],
    constant uint32_t& half_dim [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t i = gid.x;
    uint32_t r = gid.y;
    if (r >= rows || i >= half_dim) return;

    uint32_t x_base = r * (half_dim << 1);
    uint32_t c_idx = r * half_dim + i;
    float x0 = float(x[x_base + i * 2]);
    float x1 = float(x[x_base + i * 2 + 1]);
    float c = float(cos_tab[c_idx]);
    float s = float(sin_tab[c_idx]);
    x[x_base + i * 2]     = half(x0 * c - x1 * s);
    x[x_base + i * 2 + 1] = half(x0 * s + x1 * c);
}

// Accumulate an RGB tile into a floating-point canvas with linear feather weighting
// used by mobile tiled single-image SR (96 px feather).
kernel void feather_accumulate_rgb(
    device const uchar* tile_rgb  [[buffer(0)]],
    device float*       canvas    [[buffer(1)]],
    device float*       weight_buf [[buffer(2)]],
    constant uint32_t&  tile_w    [[buffer(3)]],
    constant uint32_t&  tile_h    [[buffer(4)]],
    constant uint32_t&  canvas_w  [[buffer(5)]],
    constant uint32_t&  offset_x  [[buffer(6)]],
    constant uint32_t&  offset_y  [[buffer(7)]],
    constant uint32_t&  feather   [[buffer(8)]],
    constant uint32_t&  blend_l   [[buffer(9)]],
    constant uint32_t&  blend_r   [[buffer(10)]],
    constant uint32_t&  blend_t   [[buffer(11)]],
    constant uint32_t&  blend_b   [[buffer(12)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t x = gid.x;
    uint32_t y = gid.y;
    if (x >= tile_w || y >= tile_h) return;

    float w = 1.0f;
    float f = float(max(1u, feather));
    if (blend_l && x < feather) w = min(w, (float(x) + 0.5f) / f);
    if (blend_r && x + feather >= tile_w) w = min(w, (float(tile_w - 1 - x) + 0.5f) / f);
    if (blend_t && y < feather) w = min(w, (float(y) + 0.5f) / f);
    if (blend_b && y + feather >= tile_h) w = min(w, (float(tile_h - 1 - y) + 0.5f) / f);

    uint32_t src_idx = (y * tile_w + x) * 3;
    uint32_t dst_px = (offset_y + y) * canvas_w + (offset_x + x);
    uint32_t dst_idx = dst_px * 3;

    canvas[dst_idx + 0] += float(tile_rgb[src_idx + 0]) * w;
    canvas[dst_idx + 1] += float(tile_rgb[src_idx + 1]) * w;
    canvas[dst_idx + 2] += float(tile_rgb[src_idx + 2]) * w;
    weight_buf[dst_px]  += w;
}

// Finalize accumulated feather canvas -> cropped RGB24 uint8 output [out_h, out_w, 3]
kernel void normalize_canvas_to_rgb_u8(
    device const float* canvas     [[buffer(0)]],
    device const float* weight_buf [[buffer(1)]],
    device uchar*       rgb_out    [[buffer(2)]],
    constant uint32_t&  canvas_w   [[buffer(3)]],
    constant uint32_t&  out_w      [[buffer(4)]],
    constant uint32_t&  out_h      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]]
) {
    uint32_t x = gid.x;
    uint32_t y = gid.y;
    if (x >= out_w || y >= out_h) return;

    uint32_t src_px = y * canvas_w + x;
    float w = weight_buf[src_px];
    float inv = (w > 0.0f) ? (1.0f / w) : 0.0f;
    uint32_t src_idx = src_px * 3;
    uint32_t dst_idx = (y * out_w + x) * 3;
    rgb_out[dst_idx + 0] = uchar(clamp(round(canvas[src_idx + 0] * inv), 0.0f, 255.0f));
    rgb_out[dst_idx + 1] = uchar(clamp(round(canvas[src_idx + 1] * inv), 0.0f, 255.0f));
    rgb_out[dst_idx + 2] = uchar(clamp(round(canvas[src_idx + 2] * inv), 0.0f, 255.0f));
}
