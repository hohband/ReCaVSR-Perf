#include <metal_stdlib>
using namespace metal;

// Unshuffle one RGB uint8 frame [H*16, W*16, 3] into [H*W, 768] half in [-1, 1]
// Matches FlashDecoder lr_stem input layout: (c * 16 + ph) * 16 + pw.
kernel void fdec_lr_patch_unshuffle_u8_f16(
    device const uchar* rgb_in [[buffer(0)]],
    device half*        out    [[buffer(1)]],
    constant uint32_t&  H      [[buffer(2)]],
    constant uint32_t&  W      [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]] // (w_lat, h_lat)
) {
    uint32_t x = gid.x;
    uint32_t y = gid.y;
    if (x >= W || y >= H) return;

    uint32_t full_w = W * 16;
    uint32_t tok = y * W + x;
    device half* dst = out + tok * 768;

    for (uint32_t c = 0; c < 3; ++c) {
        for (uint32_t ph = 0; ph < 16; ++ph) {
            uint32_t py = y * 16 + ph;
            for (uint32_t pw = 0; pw < 16; ++pw) {
                uint32_t px = x * 16 + pw;
                uchar u = rgb_in[(py * full_w + px) * 3 + c];
                dst[(c * 16 + ph) * 16 + pw] = half(float(u) / 127.5f - 1.0f);
            }
        }
    }
}

// PixelShuffle(16) from FlashDecoder spatial_projection output [H*W, 768] half
// into RGB uint8 [H*16, W*16, 3] clamped to [-1, 1].
kernel void fdec_pixel_shuffle_to_u8(
    device const half*  in_feat [[buffer(0)]],
    device uchar*       rgb_out [[buffer(1)]],
    constant uint32_t&  H       [[buffer(2)]],
    constant uint32_t&  W       [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]] // (px, py)
) {
    uint32_t full_w = W * 16;
    uint32_t full_h = H * 16;
    uint32_t px = gid.x;
    uint32_t py = gid.y;
    if (px >= full_w || py >= full_h) return;

    uint32_t lx = px >> 4;
    uint32_t ly = py >> 4;
    uint32_t pw = px & 15;
    uint32_t ph = py & 15;
    uint32_t tok = ly * W + lx;
    device const half* src = in_feat + tok * 768;

    uint32_t out_idx = (py * full_w + px) * 3;
    for (uint32_t c = 0; c < 3; ++c) {
        float v = float(src[(c * 16 + ph) * 16 + pw]);
        v = clamp(v, -1.0f, 1.0f);
        rgb_out[out_idx + c] = uchar(clamp(round((v + 1.0f) * 127.5f), 0.0f, 255.0f));
    }
}

// Per-head RMSNorm over head_dim (e.g. FlashDecoder key_norm / value_norm with head_dim=64)
// x: [tokens * num_heads, head_dim] half, weight: [head_dim] half
kernel void rmsnorm_per_head_f16(
    device half*       x        [[buffer(0)]],
    device const half* weight   [[buffer(1)]],
    constant uint32_t& rows     [[buffer(2)]],
    constant uint32_t& head_dim [[buffer(3)]],
    constant float&    eps      [[buffer(4)]],
    uint row [[thread_position_in_grid]]
) {
    if (row >= rows) return;
    device half* ptr = x + row * head_dim;
    float sum_sq = 0.0f;
    for (uint32_t d = 0; d < head_dim; ++d) {
        float v = float(ptr[d]);
        sum_sq += v * v;
    }
    float inv_rms = rsqrt(sum_sq / float(head_dim) + eps);
    for (uint32_t d = 0; d < head_dim; ++d) {
        ptr[d] = half(float(ptr[d]) * inv_rms * float(weight[d]));
    }
}

// Apply FlashDecoder 3D RoPE using precomputed inv_freq buffers:
//   temporal_inv_freq: [8]  -> 16 dims (pairs 0..7)
//   height_inv_freq:   [12] -> 24 dims (pairs 8..19)
//   width_inv_freq:    [12] -> 24 dims (pairs 20..31)
// Total head_dim = 64.
// x: [T * H * W, num_heads, 64] half (in-place)
kernel void fdec_apply_rope_3d_f16(
    device half*       x       [[buffer(0)]],
    device const half* t_freq  [[buffer(1)]],
    device const half* h_freq  [[buffer(2)]],
    device const half* w_freq  [[buffer(3)]],
    constant uint32_t& t_start [[buffer(4)]],
    constant uint32_t& T       [[buffer(5)]],
    constant uint32_t& H       [[buffer(6)]],
    constant uint32_t& W       [[buffer(7)]],
    constant uint32_t& heads   [[buffer(8)]],
    uint2 gid [[thread_position_in_grid]] // (head, token_idx)
) {
    uint32_t h_idx = gid.x;
    uint32_t tok = gid.y;
    uint32_t tokens = T * H * W;
    if (h_idx >= heads || tok >= tokens) return;

    uint32_t x_pos = tok % W;
    uint32_t y_pos = (tok / W) % H;
    uint32_t t_pos = t_start + (tok / (H * W));

    device half* v = x + (tok * heads + h_idx) * 64;

    // Temporal: 8 pairs -> dims [0..15]
    for (uint32_t i = 0; i < 8; ++i) {
        float ang = float(t_pos) * float(t_freq[i]);
        float c = cos(ang), s = sin(ang);
        float a = float(v[i * 2]), b = float(v[i * 2 + 1]);
        v[i * 2]     = half(a * c - b * s);
        v[i * 2 + 1] = half(a * s + b * c);
    }
    // Height: 12 pairs -> dims [16..39]
    for (uint32_t i = 0; i < 12; ++i) {
        float ang = float(y_pos) * float(h_freq[i]);
        float c = cos(ang), s = sin(ang);
        uint32_t off = 16 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
    // Width: 12 pairs -> dims [40..63]
    for (uint32_t i = 0; i < 12; ++i) {
        float ang = float(x_pos) * float(w_freq[i]);
        float c = cos(ang), s = sin(ang);
        uint32_t off = 40 + i * 2;
        float a = float(v[off]), b = float(v[off + 1]);
        v[off]     = half(a * c - b * s);
        v[off + 1] = half(a * s + b * c);
    }
}

// Denormalize Wan2.2 latent from DiT space to FlashDecoder space:
//   out = latent * std + mean
// latent: [48, T, H, W] float -> out: [T*H*W, 48] half (token-major for latent_projection)
kernel void wan_denorm_latent_to_fdec_f16(
    device const float* latent [[buffer(0)]],
    device const float* mean   [[buffer(1)]],
    device const float* std_v  [[buffer(2)]],
    device half*        out    [[buffer(3)]],
    constant uint32_t&  T      [[buffer(4)]],
    constant uint32_t&  H      [[buffer(5)]],
    constant uint32_t&  W      [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]] // (c, tok)
) {
    uint32_t c = gid.x;
    uint32_t tok = gid.y;
    uint32_t tokens = T * H * W;
    if (c >= 48 || tok >= tokens) return;

    uint32_t x = tok % W;
    uint32_t y = (tok / W) % H;
    uint32_t t = tok / (H * W);
    uint32_t src_idx = ((c * T + t) * H + y) * W + x;
    float v = latent[src_idx] * std_v[c] + mean[c];
    out[tok * 48 + c] = half(v);
}

static inline uint32_t philox_hash_u32(uint32_t x) {
    x ^= x >> 16;
    x *= 0x7feb352du;
    x ^= x >> 15;
    x *= 0x846ca68bu;
    x ^= x >> 16;
    return x;
}

// Deterministic Box-Muller Gaussian noise buffer filler on GPU for reproducible seed.
kernel void fill_randn_f32(
    device float*      out   [[buffer(0)]],
    constant uint32_t& count [[buffer(1)]],
    constant uint32_t& seed  [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    uint32_t i0 = gid * 2;
    if (i0 >= count) return;

    float u1 = max(1e-7f, float(philox_hash_u32(i0 ^ (seed * 0x9e3779b9u))) / 4294967296.0f);
    float u2 = float(philox_hash_u32((i0 + 1) ^ (seed * 0x85ebca6bu))) / 4294967296.0f;
    float r = sqrt(-2.0f * log(u1));
    float theta = 6.28318530718f * u2;
    out[i0] = r * cos(theta);
    if (i0 + 1 < count) out[i0 + 1] = r * sin(theta);
}

// Convert FP32 buffer to FP16 on GPU (avoids CPU roundtrip for noise buffer)
kernel void f32_to_f16(
    device const float* src   [[buffer(0)]],
    device half*        dst   [[buffer(1)]],
    constant uint32_t&  count [[buffer(2)]],
    uint gid [[thread_position_in_grid]]
) {
    if (gid >= count) return;
    dst[gid] = half(src[gid]);
}

// Repeat [M, 48] half 4x along channel -> [M, 192] half for FlashDecoder lr_early_projection
kernel void fdec_repeat_lr48_to_192(
    device const half* src [[buffer(0)]],
    device half*       dst [[buffer(1)]],
    constant uint32_t& M   [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]] // (c192, m)
) {
    if (gid.x >= 192 || gid.y >= M) return;
    dst[gid.y * 192 + gid.x] = src[gid.y * 48 + (gid.x % 48)];
}

// Combine temporal_projection [M, 4*FD] + lr_late [M, FD] -> rh [4*M, FD]
kernel void fdec_temporal_add_lr_late(
    device const half* tp [[buffer(0)]],
    device const half* ll [[buffer(1)]],
    device half*       rh [[buffer(2)]],
    constant uint32_t& M  [[buffer(3)]],
    constant uint32_t& FD [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]] // (d, m, tf)
) {
    if (gid.x >= FD || gid.y >= M || gid.z >= 4) return;
    uint32_t d = gid.x, m = gid.y, tf = gid.z;
    float v = float(tp[m * (4 * FD) + tf * FD + d]) + float(ll[m * FD + d]);
    rh[(tf * M + m) * FD + d] = half(v);
}
