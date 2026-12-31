// DiT local ("paired latent") self attention.
//
// Reproduces recavsr_infer/kernels/local_attention.py::_paired_local:
//   * every query sees all current latent planes of its chunk plus the
//     physical KV slots selected by the static router;
//   * the spatial window is the half-open rectangle
//     [qy - h/2, qy + h/2) x [qx - w/2, qx + w/2) clipped to the token grid;
//   * the temporal rotary embedding is applied in FP32 on top of the cached
//     (spatially rotated) keys.
//
// The query slice, the accumulator and the online softmax statistics live in
// registers, so the arithmetic follows the reference (exp2 based online
// softmax with an FP32 accumulator).

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "rcsr/common.hpp"

namespace rcsr {

namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kQueriesPerWarp = 16;
constexpr int kKeyTile = 32;

__device__ __forceinline__ float bf16_at(const __nv_bfloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

}  // namespace

__global__ __launch_bounds__(kThreads) void attn_dit_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const int* __restrict__ slots,
    const int* __restrict__ ppos, const int* __restrict__ qpos,
    const float* __restrict__ tcos, const float* __restrict__ tsin,
    __nv_bfloat16* __restrict__ out, int frames, int height, int width, int heads,
    int dim, int window_h, int window_w, int cap, int tokens_per_latent,
    int rope_pairs) {
  __shared__ __nv_bfloat16 sK[kKeyTile][128];
  __shared__ __nv_bfloat16 sV[kKeyTile][128];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int head = blockIdx.z;
  const int spatial_tile = blockIdx.x;
  const int temporal_tile = blockIdx.y;

  const int bh = 4;
  const int bw = 8;
  const int tiles_x = (width + bw - 1) / bw;
  const int y0 = (spatial_tile / tiles_x) * bh;
  const int x0 = (spatial_tile % tiles_x) * bw;

  const int base_y = min(max(y0 - window_h / 2, 0), height - window_h);
  const int base_x = min(max(x0 - window_w / 2, 0), width - window_w);
  const int rows = min(height, window_h + bh - 1);
  const int cols = min(width, window_w + bw - 1);
  const int block_keys = rows * cols;

  const int query_local = lane >> 1;  // 0..15
  const int dim_half = lane & 1;      // 0..1
  const int half_dim = dim / 2;
  const int r = warp * kQueriesPerWarp + query_local;
  const int frame_local = temporal_tile * 2 + r / (bh * bw);
  const int spatial_local = r % (bh * bw);
  const int qy = y0 + spatial_local / bw;
  const int qx = x0 + spatial_local % bw;
  const int qtoken = frame_local * tokens_per_latent + qy * width + qx;
  const int tpos = qpos[frame_local];

  const int head_stride = heads * dim;
  const __nv_bfloat16* q_ptr =
      q + (size_t)qtoken * head_stride + (size_t)head * dim + dim_half * half_dim;

  // Load the query slice and apply the temporal rotary embedding.
  float q_reg[64];
#pragma unroll
  for (int i = 0; i < 64; i += 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(q_ptr + i);
    const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
    const int pair_base = i >> 1;
#pragma unroll
    for (int e = 0; e < 4; ++e) {
      // The rotary pair index is global over the head dimension: the second
      // half of the head starts at pair dim/4.
      const int pair = pair_base + (e >> 1) + dim_half * (half_dim / 2);
      float v = bf16_at(vals + e);
      if (pair < rope_pairs) {
        const float c = tcos[(size_t)tpos * rope_pairs + pair];
        const float s = tsin[(size_t)tpos * rope_pairs + pair];
        const float other = bf16_at(vals + (e ^ 1));
        const float even = (e & 1) ? other : v;
        const float odd = (e & 1) ? v : other;
        v = (e & 1) ? (even * s + odd * c) : (even * c - odd * s);
      }
      // The reference rounds the rotated query back to BF16 before the dot.
      q_reg[i + e] = __float2bfloat16(v);
    }
  }

  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  float running_max = -INFINITY;
  float running_sum = 0.f;

  const int query_top = min(max(qy - window_h / 2, 0), height - window_h);
  const int query_left = min(max(qx - window_w / 2, 0), width - window_w);
  const float scale = (float)(pow((double)dim, -0.5) * 1.4426950408889634);
  const int total_planes = cap + frames;

  for (int plane = 0; plane < total_planes; ++plane) {
    const __nv_bfloat16* src_k;
    const __nv_bfloat16* src_v;
    int slot;
    int ktpos;
    if (plane < cap) {
      slot = slots[plane];
      if (slot < 0) continue;
      ktpos = ppos[plane];
      src_k = pk + (size_t)slot * tokens_per_latent * head_stride + (size_t)head * dim;
      src_v = pv + (size_t)slot * tokens_per_latent * head_stride + (size_t)head * dim;
    } else {
      const int f = plane - cap;
      slot = f;
      ktpos = qpos[f];
      src_k = ck + (size_t)f * tokens_per_latent * head_stride + (size_t)head * dim;
      src_v = cv + (size_t)f * tokens_per_latent * head_stride + (size_t)head * dim;
    }
    // src_k / src_v already point at the first token of the plane, so the row
    // index inside the plane is the spatial offset only.
    const int plane_base = 0;

    for (int tile = 0; tile * kKeyTile < block_keys; ++tile) {
      const int tile_key0 = tile * kKeyTile;
      if (warp == 0) {
        // Stage the key tile (temporal rotary applied) and the value tile.
        for (int j = 0; j < kKeyTile; ++j) {
          const int p = tile_key0 + j;
          const bool valid = p < block_keys;
          int ky = 0, kx = 0;
          if (valid) {
            ky = base_y + p / cols;
            kx = base_x + p % cols;
          }
          const int token = plane_base + ky * width + kx;
          const __nv_bfloat16* ksrc = src_k + (size_t)token * head_stride;
          const __nv_bfloat16* vsrc = src_v + (size_t)token * head_stride;
          for (int d = lane * 4; d < 128; d += 32 * 4) {
            float v[4];
            if (valid) {
              const uint2 raw = *reinterpret_cast<const uint2*>(ksrc + d);
              const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
              for (int e = 0; e < 4; ++e) v[e] = bf16_at(vals + e);
            } else {
#pragma unroll
              for (int e = 0; e < 4; ++e) v[e] = 0.f;
            }
            if (valid) {
              const int pair0 = d >> 1;
#pragma unroll
              for (int e = 0; e < 4; e += 2) {
                const int pair = pair0 + (e >> 1);
                if (pair < rope_pairs) {
                  const float c = tcos[(size_t)ktpos * rope_pairs + pair];
                  const float s = tsin[(size_t)ktpos * rope_pairs + pair];
                  const float even = v[e];
                  const float odd = v[e + 1];
                  v[e] = even * c - odd * s;
                  v[e + 1] = even * s + odd * c;
                }
              }
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) sK[j][d + e] = __float2bfloat16(v[e]);
          }
          for (int d = lane * 4; d < 128; d += 32 * 4) {
            if (valid) {
              const uint2 raw = *reinterpret_cast<const uint2*>(vsrc + d);
              const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
              for (int e = 0; e < 4; ++e) sV[j][d + e] = vals[e];
            } else {
#pragma unroll
              for (int e = 0; e < 4; ++e) sV[j][d + e] = __float2bfloat16(0.f);
            }
          }
        }
      }
      __syncthreads();

      const int tile_count = min(kKeyTile, block_keys - tile_key0);
      for (int j = 0; j < tile_count; ++j) {
        const int p = tile_key0 + j;
        const int ky = base_y + p / cols;
        const int kx = base_x + p % cols;
        const bool allowed = p < block_keys && ky >= query_top &&
                             ky < query_top + window_h && kx >= query_left &&
                             kx < query_left + window_w && ky < height && kx < width;

        float partial = 0.f;
#pragma unroll
        for (int d = 0; d < 64; ++d) {
          partial += q_reg[d] * bf16_at(sK[j] + dim_half * half_dim + d);
        }
        partial += __shfl_xor_sync(0xffffffff, partial, 1);
        const float score = allowed ? partial * scale : -INFINITY;

        const float next_max = fmaxf(running_max, score);
        const float safe_max = (next_max == -INFINITY) ? 0.f : next_max;
        const float correction = exp2f(running_max - safe_max);
        const float prob = exp2f(score - safe_max);
        // The reference casts the probability to BF16 before the value dot.
        const float prob_bf16 = __bfloat162float(__float2bfloat16(prob));
        running_sum = running_sum * correction + prob;
        running_max = next_max;
        if (allowed) {
#pragma unroll
          for (int d = 0; d < 64; ++d) {
            acc[d] = acc[d] * correction + prob_bf16 * bf16_at(sV[j] + dim_half * half_dim + d);
          }
        }
      }
      __syncthreads();
    }
  }

  const float denom = fmaxf(running_sum, 1e-20f);
  // The tile grid covers whole 4x8 tiles, so the last row and column tiles
  // contain queries outside the token grid.  Their token index would alias the
  // first rows of the next latent frame, so they must not write any output.
  const bool good_q = (frame_local < frames) && (qy < height) && (qx < width);
  if (good_q) {
    __nv_bfloat16* out_ptr =
        out + (size_t)qtoken * head_stride + (size_t)head * dim + dim_half * half_dim;
#pragma unroll
    for (int d = 0; d < 64; ++d) {
      out_ptr[d] = __float2bfloat16(acc[d] / denom);
    }
  }
}

void attn_dit_local(const void* q, const void* ck, const void* cv, const void* pk,
                    const void* pv, const void* slots, const void* ppos,
                    const void* qpos, const void* cos, const void* sin, void* out,
                    int frames, int height, int width, int heads, int dim,
                    int window_h, int window_w, int cap, int tokens_per_latent,
                    int rope_pairs, cudaStream_t stream) {
  const int bh = 4;
  const int bw = 8;
  const int spatial_tiles = ((height + bh - 1) / bh) * ((width + bw - 1) / bw);
  dim3 grid(spatial_tiles, (frames + 1) / 2, heads);
  attn_dit_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q),
      reinterpret_cast<const __nv_bfloat16*>(ck),
      reinterpret_cast<const __nv_bfloat16*>(cv),
      reinterpret_cast<const __nv_bfloat16*>(pk), reinterpret_cast<const __nv_bfloat16*>(pv),
      reinterpret_cast<const int*>(slots), reinterpret_cast<const int*>(ppos),
      reinterpret_cast<const int*>(qpos), reinterpret_cast<const float*>(cos),
      reinterpret_cast<const float*>(sin), reinterpret_cast<__nv_bfloat16*>(out), frames,
      height, width, heads, dim, window_h, window_w, cap, tokens_per_latent, rope_pairs);
}

}  // namespace rcsr
