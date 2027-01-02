// FlashDecoder local GQA attention and the DiT cross-attention.
//
// The FlashDecoder kernel reproduces the semantics of
// recavsr_infer/models/flashdecoder/_local_attention_triton.py::_forward:
//   * 4x16 spatial query tiles, one query head per program;
//   * the key planes follow the block-causal group schedule
//     plane = ((qt + Q_OFFSET) / R - TW + 1) * R + source;
//   * the spatial window is the half-open rectangle
//     [qy - w/2, qy + w/2) x [qx - w/2, qx + w/2);
//   * the 3D rotary embedding is applied to the (unrotated) cached keys.
//
// The DiT cross-attention is a plain dense attention over the 512 prompt tokens.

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

// The temporal rotary frequencies of the FlashDecoder: inv_freq[k] =
// 1 / theta^(2k/16) with theta = 10000, which is what the reference computes
// from its own buffer.  The reference evaluates cos and sin from these
// frequencies, so the frame index may be any integer, while the packed table
// only holds the first eight positions.
__device__ __constant__ float kFdTemporalInvFreq[8] = {
    1.0f, 0.31622776601683794f, 0.1f, 0.03162277660168379f,
    0.01f, 0.003162277660168379f, 0.001f, 0.00031622776601683794f};

// Rotates one pair of the FlashDecoder head dimension.
// pair: 0..7 temporal, 8..19 height, 20..31 width.
__device__ __forceinline__ void fd_rope_pair(float& even, float& odd, int pair, int t,
                                             int h, int w, const float* cos_t,
                                             const float* sin_t, const float* cos_h,
                                             const float* sin_h, const float* cos_w,
                                             const float* sin_w) {
  float c, s;
  if (pair < 8) {
    const float angle = (float)t * kFdTemporalInvFreq[pair];
    c = cosf(angle);
    s = sinf(angle);
  } else if (pair < 20) {
    c = cos_h[(size_t)h * 24 + (pair - 8) * 2];
    s = sin_h[(size_t)h * 24 + (pair - 8) * 2];
  } else {
    c = cos_w[(size_t)w * 24 + (pair - 20) * 2];
    s = sin_w[(size_t)w * 24 + (pair - 20) * 2];
  }
  const float e = even;
  const float o = odd;
  even = e * c - o * s;
  odd = e * s + o * c;
}

}  // namespace

// ---------------------------------------------------------------------------
// FlashDecoder local attention.
//
// q / out : [HQ][tokens_total][dim] BF16
// k / v   : [HK][frames][tokens_per_frame][dim] BF16
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void attn_flash_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out,
    const float* __restrict__ cos_t, const float* __restrict__ sin_t,
    const float* __restrict__ cos_h, const float* __restrict__ sin_h,
    const float* __restrict__ cos_w, const float* __restrict__ sin_w, int height,
    int width, int qf, int nf, int q_offset, int group_size, int temporal_window,
    int window_size, int column_count, int column_shift, int dim, int tokens_per_frame,
    int query_frame_base, int heads, int kv_groups, int cache_frames) {
  __shared__ __align__(16) __nv_bfloat16 sK[kKeyTile][64];
  __shared__ __align__(16) __nv_bfloat16 sV[kKeyTile][64];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  // The head is the fastest moving part of the grid.  The blocks of one
  // spatial position then run together and they read the same key and value
  // planes, so the cache is fetched from DRAM once instead of once per head.
  const int head = blockIdx.x;
  const int kv_head = head / (heads / kv_groups);
  const int tiles_x = (width + 15) / 16;
  const int tiles_y = (height + 3) / 4;
  const int tile_x = blockIdx.y % tiles_x;
  const int tile_y = (blockIdx.y / tiles_x) % tiles_y;
  const int qt = blockIdx.y / (tiles_x * tiles_y);

  const int query_local = lane >> 1;
  const int dim_half = lane & 1;
  const int half_dim = dim / 2;
  const int r = warp * kQueriesPerWarp + query_local;
  const int qy = tile_y * 4 + (r % 64) / 16;
  const int qx = tile_x * 16 + r % 16;
  const int query_frame = query_frame_base + qt;
  // The tiles cover a whole number of tiles, so the last row and column can
  // reach past the frame.  Such a query has no token, and it must neither read
  // nor write outside the frame.
  const bool valid_query = (qy < height) && (qx < width);
  const int token = valid_query ? qy * width + qx : 0;

  const __nv_bfloat16* q_ptr = q + ((size_t)head * tokens_per_frame * qf + (size_t)qt *
                                                       tokens_per_frame +
                                   token) * dim +
                               dim_half * half_dim;

  float q_reg[32];
#pragma unroll
  for (int i = 0; i < 32; i += 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(q_ptr + i);
    const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) q_reg[i + e] = bf16_at(vals + e);
  }
#pragma unroll
  for (int p = 0; p < 16; ++p) {
    fd_rope_pair(q_reg[p * 2], q_reg[p * 2 + 1], dim_half * 16 + p, query_frame, qy, qx,
                 cos_t, sin_t, cos_h, sin_h, cos_w, sin_w);
  }
  // The reference rounds the rotated query back to BF16 before the dot product.
#pragma unroll
  for (int i = 0; i < 32; ++i) q_reg[i] = bf16_round_to_float(q_reg[i]);

  float acc[32];
#pragma unroll
  for (int i = 0; i < 32; ++i) acc[i] = 0.f;
  float running_max = -INFINITY;
  float running_sum = 0.f;

  const int q_top = qy - window_size / 2;
  const int q_left = qx - window_size / 2;
  const float scale = (float)(pow((double)dim, -0.5) * 1.4426950408889634);

  // The cache is laid out as [kv_head][frame][token][dim]; the head stride uses
  // the physical frame count, not the number of visible planes.
  const __nv_bfloat16* kbase = k + (size_t)kv_head * cache_frames * tokens_per_frame * dim;
  const __nv_bfloat16* vbase = v + (size_t)kv_head * cache_frames * tokens_per_frame * dim;

  const int plane_count = temporal_window * group_size;
  for (int src = 0; src < plane_count; ++src) {
    const int plane = ((qt + q_offset) / group_size - temporal_window + 1) * group_size + src;
    if (plane < 0 || plane >= nf) continue;

    // The key block must be identical for every warp of the block, otherwise
    // the barriers disagree and the kernel deadlocks.  The reference tiles the
    // keys with a compile-time column count, so the region is not clipped by
    // the remaining width.
    const int top = max(tile_y * 4 - window_size / 2, 0);
    const int left = max(tile_x * 16 - window_size / 2, 0);
    const int rows = max(1, min(window_size + 3, height));
    const int cols = column_count;
    // The union of the windows of the queries this warp owns.  All sixteen
    // queries of a warp share the same row and span sixteen consecutive
    // columns, so the union is a rectangle.  The bound has to be identical for
    // every lane of the warp, because the lanes meet in a __shfl_xor_sync.
    const int warp_qy = tile_y * 4 + warp;
    const int ky_lo = max(warp_qy - window_size / 2, 0);
    const int ky_hi = min(warp_qy + window_size / 2, height);
    const int kx_lo = max(tile_x * 16 - window_size / 2, 0);
    const int kx_hi = min(tile_x * 16 + 16 + window_size / 2, width);
    // The reference tiles the keys with a column count of at least 64, so the
    // staged region is much wider than the window.  Only the columns below
    // kx_hi can ever be allowed, and the bound does not depend on the warp, so
    // the whole block agrees on which tiles to drop.
    const int usable_cols = kx_hi - kx_lo;
    // A tile covers kKeyTile consecutive keys.  When the column count is a
    // multiple of the tile size the tiles line up with the rows, and the
    // columns a tile covers are known without a division.
    const int tiles_per_row = (cols % kKeyTile == 0) ? (cols / kKeyTile) : 0;

    for (int tile = 0; tile * kKeyTile < rows * cols; ++tile) {
      // A tile that lies outside the usable columns is dropped with a flag
      // instead of a continue statement: the barriers below have to be reached
      // by every thread of the block, and a continue would skip them for part
      // of the block only.
      const int tile_off = (tiles_per_row > 0) ? (tile % tiles_per_row) * kKeyTile : 0;
      const bool drop = (tiles_per_row > 0) && (tile_off >= usable_cols);
      const int tile_key0 = tile * kKeyTile;
      if (!drop) {
        // Every warp stages a quarter of the tile; a single staging warp would
        // serialise the whole block.
        for (int j = warp * (kKeyTile / 4); j < (warp + 1) * (kKeyTile / 4); ++j) {
          const int p = tile_key0 + j;
          const bool valid = p < rows * cols;
          int ky = 0, kx = 0;
          if (valid) {
            ky = top + (p >> column_shift);
            kx = left + (p & (cols - 1));
          }
          const int ktok = (size_t)plane * tokens_per_frame + ky * width + kx;
          const int d = lane * 2;
          float kv0 = 0.f, kv1 = 0.f;
          if (valid) {
            const __nv_bfloat16* src = kbase + ktok * dim + d;
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
            kv0 = bf16_at(vals);
            kv1 = bf16_at(vals + 1);
            fd_rope_pair(kv0, kv1, d >> 1, plane, ky, kx, cos_t, sin_t, cos_h, sin_h, cos_w,
                         sin_w);
          }
          sK[j][d] = __float2bfloat16(kv0);
          sK[j][d + 1] = __float2bfloat16(kv1);
          if (valid) {
            const __nv_bfloat16* src = vbase + ktok * dim + d;
            const uint2 raw = *reinterpret_cast<const uint2*>(src);
            const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
            sV[j][d] = vals[0];
            sV[j][d + 1] = vals[1];
          } else {
            sV[j][d] = __float2bfloat16(0.f);
            sV[j][d + 1] = __float2bfloat16(0.f);
          }
        }
      }
      __syncthreads();

      const int tile_count = min(kKeyTile, rows * cols - tile_key0);
      for (int j = 0; j < tile_count; ++j) {
        const int p = tile_key0 + j;
        const int ky = top + (p >> column_shift);
        const int kx = left + (p & (cols - 1));
        // A key outside the union of the windows of this warp's queries is
        // masked for every query, so it contributes nothing to the softmax and
        // can be skipped.  The order of the remaining keys is unchanged.
        if (ky < ky_lo || ky >= ky_hi || kx < kx_lo || kx >= kx_hi) continue;
        const bool allowed = ky >= qy - window_size / 2 && ky < qy + window_size / 2 &&
                             kx >= qx - window_size / 2 && kx < qx + window_size / 2 &&
                             ky < height && kx < width && p < rows * cols;
        float partial = 0.f;
        {
          // The key row is contiguous, so eight bf16 values are read at a
          // time instead of one 16 bit value per instruction.
          const __nv_bfloat16* kp = &sK[j][dim_half * half_dim];
#pragma unroll
          for (int d0 = 0; d0 < 32; d0 += 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(kp + d0);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float kv[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __bfloat1622float2(h[e]);
              kv[e * 2] = f.x;
              kv[e * 2 + 1] = f.y;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) partial += q_reg[d0 + e] * kv[e];
          }
        }
        partial += __shfl_xor_sync(0xffffffff, partial, 1);
        const float score = (allowed && valid_query) ? partial * scale : -INFINITY;
        const float next_max = fmaxf(running_max, score);
        const float safe_max = (next_max == -INFINITY) ? 0.f : next_max;
        const float correction = exp2f(running_max - safe_max);
        const float prob = exp2f(score - safe_max);
        running_sum = running_sum * correction + prob;
        running_max = next_max;
        if (allowed) {
          const __nv_bfloat16* vp = &sV[j][dim_half * half_dim];
#pragma unroll
          for (int d0 = 0; d0 < 32; d0 += 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(vp + d0);
            const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
            float vv[8];
#pragma unroll
            for (int e = 0; e < 4; ++e) {
              const float2 f = __bfloat1622float2(h[e]);
              vv[e * 2] = f.x;
              vv[e * 2 + 1] = f.y;
            }
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              acc[d0 + e] = acc[d0 + e] * correction + prob * vv[e];
            }
          }
        }
      }
      __syncthreads();
    }
  }

  const float denom = fmaxf(running_sum, 1e-20f);
  if (valid_query) {
    __nv_bfloat16* out_ptr =
        out + ((size_t)head * tokens_per_frame * qf + (size_t)qt * tokens_per_frame + token) * dim +
        dim_half * half_dim;
#pragma unroll
    for (int d = 0; d < 32; ++d) {
      out_ptr[d] = __float2bfloat16(acc[d] / denom);
    }
  }
}

void attn_flash_local(const void* q, const void* k, const void* v, void* out,
                      const void* cos_t, const void* sin_t, const void* cos_h,
                      const void* sin_h, const void* cos_w, const void* sin_w,
                      int height, int width, int qf, int nf, int q_offset,
                      int group_size, int temporal_window, int window_size, int dim,
                      int tokens_per_frame, int query_frame_base, int heads, int kv_groups,
                      int cache_frames, cudaStream_t stream) {
  // The reference tiles the keys with COLS = min(next_pow2(ww + 15), next_pow2(width)).
  int columns = 1;
  while (columns < window_size + 15) columns <<= 1;
  if (columns > width) {
    columns = 1;
    while (columns < width) columns <<= 1;
  }
  const int tiles_x = (width + 15) / 16;
  const int tiles_y = (height + 3) / 4;
  // The column count is a power of two, so the kernel can turn the division
  // and the modulo of the key index into a shift and a mask.
  int column_shift = 0;
  while ((1 << column_shift) < columns) ++column_shift;
  dim3 grid(heads, qf * tiles_x * tiles_y);
  attn_flash_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q),
      reinterpret_cast<const __nv_bfloat16*>(k),
      reinterpret_cast<const __nv_bfloat16*>(v),
      reinterpret_cast<__nv_bfloat16*>(out), reinterpret_cast<const float*>(cos_t),
      reinterpret_cast<const float*>(sin_t), reinterpret_cast<const float*>(cos_h),
      reinterpret_cast<const float*>(sin_h), reinterpret_cast<const float*>(cos_w),
      reinterpret_cast<const float*>(sin_w), height, width, qf, nf, q_offset, group_size,
      temporal_window, window_size, columns, column_shift, dim, tokens_per_frame,
      query_frame_base, heads, kv_groups, cache_frames);
}

// ---------------------------------------------------------------------------
// DiT cross-attention over the fixed prompt tokens.
// q / out : [rows][heads][dim] BF16, k / v : [keys][heads][dim] BF16
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void attn_dense_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k,
    const __nv_bfloat16* __restrict__ v, __nv_bfloat16* __restrict__ out, int keys,
    int heads, int dim) {
  __shared__ __align__(16) __nv_bfloat16 sK[kKeyTile][128];
  __shared__ __align__(16) __nv_bfloat16 sV[kKeyTile][128];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int head = blockIdx.z;
  const int row = blockIdx.y * 64 + warp * kQueriesPerWarp + (lane >> 1);
  const int dim_half = lane & 1;
  const int half_dim = dim / 2;
  const int head_stride = heads * dim;

  const __nv_bfloat16* q_ptr =
      q + (size_t)row * head_stride + (size_t)head * dim + dim_half * half_dim;
  float q_reg[64];
#pragma unroll
  for (int i = 0; i < 64; i += 4) {
    const uint2 raw = *reinterpret_cast<const uint2*>(q_ptr + i);
    const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
    for (int e = 0; e < 4; ++e) q_reg[i + e] = bf16_at(vals + e);
  }

  float acc[64];
#pragma unroll
  for (int i = 0; i < 64; ++i) acc[i] = 0.f;
  float running_max = -INFINITY;
  float running_sum = 0.f;
  const float scale = (float)(pow((double)dim, -0.5) * 1.4426950408889634);

  for (int tile = 0; tile * kKeyTile < keys; ++tile) {
    const int tile_key0 = tile * kKeyTile;
    {
      // Every warp stages a quarter of the tile; a single staging warp would
      // serialise the whole block.
      for (int j = warp * (kKeyTile / 4); j < (warp + 1) * (kKeyTile / 4); ++j) {
        const int key = tile_key0 + j;
        const bool valid = key < keys;
        const __nv_bfloat16* kp = k + (size_t)key * head_stride + (size_t)head * dim;
        const __nv_bfloat16* vp = v + (size_t)key * head_stride + (size_t)head * dim;
        for (int d = lane * 8; d < 128; d += 32 * 8) {
          if (valid) {
            const uint4 raw = *reinterpret_cast<const uint4*>(kp + d);
            const __nv_bfloat16* vals = reinterpret_cast<const __nv_bfloat16*>(&raw);
#pragma unroll
            for (int e = 0; e < 8; ++e) sK[j][d + e] = vals[e];
            const uint4 raw2 = *reinterpret_cast<const uint4*>(vp + d);
            const __nv_bfloat16* vals2 = reinterpret_cast<const __nv_bfloat16*>(&raw2);
#pragma unroll
            for (int e = 0; e < 8; ++e) sV[j][d + e] = vals2[e];
          } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) {
              sK[j][d + e] = __float2bfloat16(0.f);
              sV[j][d + e] = __float2bfloat16(0.f);
            }
          }
        }
      }
    }
    __syncthreads();

    const int tile_count = min(kKeyTile, keys - tile_key0);
    for (int j = 0; j < tile_count; ++j) {
      // The key and value rows are contiguous, so eight bf16 values are read
      // at a time instead of one 16 bit value per instruction.  The order of
      // the additions is unchanged.
      const __nv_bfloat16* kp = &sK[j][dim_half * half_dim];
      const __nv_bfloat16* vp = &sV[j][dim_half * half_dim];
      float partial = 0.f;
#pragma unroll
      for (int d0 = 0; d0 < 64; d0 += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(kp + d0);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float kv[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          kv[e * 2] = f.x;
          kv[e * 2 + 1] = f.y;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) partial += q_reg[d0 + e] * kv[e];
      }
      partial += __shfl_xor_sync(0xffffffff, partial, 1);
      const float score = partial * scale;
      const float next_max = fmaxf(running_max, score);
      const float safe_max = (next_max == -INFINITY) ? 0.f : next_max;
      const float correction = exp2f(running_max - safe_max);
      const float prob = exp2f(score - safe_max);
      running_sum = running_sum * correction + prob;
      running_max = next_max;
#pragma unroll
      for (int d0 = 0; d0 < 64; d0 += 8) {
        const uint4 raw = *reinterpret_cast<const uint4*>(vp + d0);
        const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&raw);
        float vv[8];
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          const float2 f = __bfloat1622float2(h[e]);
          vv[e * 2] = f.x;
          vv[e * 2 + 1] = f.y;
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) {
          acc[d0 + e] = acc[d0 + e] * correction + prob * vv[e];
        }
      }
    }
    __syncthreads();
  }

  const float denom = fmaxf(running_sum, 1e-20f);
  __nv_bfloat16* out_ptr =
      out + (size_t)row * head_stride + (size_t)head * dim + dim_half * half_dim;
#pragma unroll
  for (int d = 0; d < 64; ++d) {
    out_ptr[d] = __float2bfloat16(acc[d] / denom);
  }
}

void attn_dense(const void* q, const void* k, const void* v, void* out, int rows,
                int keys, int heads, int dim, cudaStream_t stream) {
  dim3 grid(1, (rows + 63) / 64, heads);
  attn_dense_kernel<<<grid, kThreads, 0, stream>>>(
      reinterpret_cast<const __nv_bfloat16*>(q),
      reinterpret_cast<const __nv_bfloat16*>(k),
      reinterpret_cast<const __nv_bfloat16*>(v),
      reinterpret_cast<__nv_bfloat16*>(out), keys, heads, dim);
}

}  // namespace rcsr
