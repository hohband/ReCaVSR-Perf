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
// Both the score product (Q * K^T) and the value product (P * V) run on the
// mma.m16n8k16 tensor cores, so the kernel is bound by the tensor core issue
// rate instead of by FP32 fused multiply-adds.
//
// Each warp owns 16 queries, which is exactly the M dimension of the mma.  A
// 16 key chunk produces the scores with two mma groups of eight keys and
// updates the online softmax once per chunk; the value product uses one mma per
// eight output dimensions with a 16 key contraction.
//
// The key and value tiles are double buffered: the next chunk is fetched from
// global memory into registers while the current chunk is being consumed, so
// only one barrier per chunk is needed and the global latency overlaps with the
// tensor core work.

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include "rcsr/common.hpp"
#include "rcsr/mma.hpp"

namespace rcsr {

namespace {

constexpr int kWarps = 4;
constexpr int kThreads = kWarps * 32;
constexpr int kQueriesPerWarp = 16;
constexpr int kKeyChunk = 16;  // the mma K dimension of the value product
constexpr int kKeyGroup = 8;   // the mma N dimension of the score product
constexpr int kDimBlock = 8;   // the mma N dimension of the value product
constexpr int kHeadDim = 128;  // the released checkpoint's attention head dimension
constexpr int kPairsPerRow = kHeadDim / 2;
constexpr int kStagePairs = kKeyChunk * kPairsPerRow / kThreads;  // pairs per thread

__device__ __forceinline__ float bf16_at(const __nv_bfloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

// Packs two floats into one 32 bit register holding a bf16 pair.
__device__ __forceinline__ uint32_t pack_bf16x2(float a, float b) {
  const __nv_bfloat162 packed = __floats2bfloat162_rn(a, b);
  union {
    __nv_bfloat162 v;
    uint32_t u;
  } bits;
  bits.v = packed;
  return bits.u;
}

// Unpacks a 32 bit register into its two bf16 halves.
__device__ __forceinline__ void unpack_bf16x2(uint32_t bits, __nv_bfloat16& lo,
                                               __nv_bfloat16& hi) {
  union {
    uint32_t u;
    __nv_bfloat162 v;
  } cast;
  cast.u = bits;
  lo = cast.v.x;
  hi = cast.v.y;
}

// Rotates one pair of the DiT head dimension.  Only the temporal part of the
// head is rotated here; the spatial part was applied before the kernel.
__device__ __forceinline__ void rope_pair(float& even, float& odd, int pair, int pos,
                                          const float* cos_t, const float* sin_t,
                                          int rope_pairs) {
  if (pair >= rope_pairs) return;
  const float c = cos_t[(size_t)pos * rope_pairs + pair];
  const float s = sin_t[(size_t)pos * rope_pairs + pair];
  const float e = even;
  const float o = odd;
  even = e * c - o * s;
  odd = e * s + o * c;
}

}  // namespace

// ---------------------------------------------------------------------------
// q / out : [tokens][heads][dim] BF16
// k / v   : [frames][tokens_per_frame][heads][dim] BF16
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(kThreads) void attn_dit_kernel(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ ck,
    const __nv_bfloat16* __restrict__ cv, const __nv_bfloat16* __restrict__ pk,
    const __nv_bfloat16* __restrict__ pv, const int* __restrict__ slots,
    const int* __restrict__ ppos, const int* __restrict__ qpos,
    const float* __restrict__ tcos, const float* __restrict__ tsin,
    __nv_bfloat16* __restrict__ out, int frames, int height, int width, int heads,
    int dim, int window_h, int window_w, int cap, int tokens_per_latent,
    int rope_pairs) {
  // The warp queries and the double buffered key / value chunks.
  __shared__ __nv_bfloat16 sQ[kWarps][kQueriesPerWarp][kHeadDim];
  __shared__ __nv_bfloat16 sK[2][kKeyChunk][kHeadDim];
  __shared__ __nv_bfloat16 sV[2][kHeadDim][kKeyChunk];

  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int head = blockIdx.z;
  const int group = lane >> 2;
  const int tig = lane & 3;

  const int bh = 4;
  const int bw = 8;
  const int spatial_tile = blockIdx.x;
  const int tiles_x = (width + bw - 1) / bw;
  const int tile_y = (spatial_tile / tiles_x) * bh;
  const int tile_x = (spatial_tile % tiles_x) * bw;
  const int qt = blockIdx.y;

  const int head_stride = heads * dim;

  // ---------------------------------------------------------------- queries
  // Stage the warp's 16 queries with the temporal rotary applied.  Every warp
  // owns its own rows, so the staging is warp local.
  for (int i = lane; i < kQueriesPerWarp * kPairsPerRow; i += 32) {
    const int qidx = i / kPairsPerRow;
    const int pair = i % kPairsPerRow;
    const int r = warp * kQueriesPerWarp + qidx;
    const int frame_local = qt * 2 + r / (bh * bw);
    const int spatial_local = r % (bh * bw);
    const int qy = tile_y + spatial_local / bw;
    const int qx = tile_x + spatial_local % bw;
    const int qtoken = frame_local * tokens_per_latent + qy * width + qx;
    const int tpos = qpos[frame_local];
    const __nv_bfloat16* src =
        q + (size_t)qtoken * head_stride + (size_t)head * dim + (size_t)pair * 2;
    float even = bf16_at(src);
    float odd = bf16_at(src + 1);
    rope_pair(even, odd, pair, tpos, tcos, tsin, rope_pairs);
    sQ[warp][qidx][pair * 2] = __float2bfloat16(even);
    sQ[warp][qidx][pair * 2 + 1] = __float2bfloat16(odd);
  }
  __syncthreads();

  // The query fragments of the score product: eight k steps of 16 dimensions.
  uint32_t qfrag[kHeadDim / 16][4];
#pragma unroll
  for (int s = 0; s < kHeadDim / 16; ++s) {
    load_a_frag(qfrag[s], &sQ[warp][0][0], kHeadDim, 0, s * 16);
  }

  const float scale = (float)(pow((double)dim, -0.5) * 1.4426950408889634);

  // The value accumulator: 16 queries x 128 dimensions spread over the warp.
  float acc[kHeadDim / kDimBlock][4];
#pragma unroll
  for (int b = 0; b < kHeadDim / kDimBlock; ++b) {
#pragma unroll
    for (int e = 0; e < 4; ++e) acc[b][e] = 0.f;
  }
  float running_max[2] = {-INFINITY, -INFINITY};
  float running_sum[2] = {0.f, 0.f};

  const int base_y = min(max(tile_y - window_h / 2, 0), height - window_h);
  const int base_x = min(max(tile_x - window_w / 2, 0), width - window_w);
  const int rows = min(height, window_h + bh - 1);
  const int cols = min(width, window_w + bw - 1);
  const int block_keys = rows * cols;

  // The spatial window of the two query rows this lane owns.
  const int qrow_a = warp * kQueriesPerWarp + group;
  const int qrow_b = qrow_a + 8;
  const int qy_a = tile_y + ((qrow_a % (bh * bw)) / bw);
  const int qx_a = tile_x + (qrow_a % bw);
  const int qy_b = tile_y + ((qrow_b % (bh * bw)) / bw);
  const int qx_b = tile_x + (qrow_b % bw);
  const int top_a = min(max(qy_a - window_h / 2, 0), height - window_h);
  const int left_a = min(max(qx_a - window_w / 2, 0), width - window_w);
  const int top_b = min(max(qy_b - window_h / 2, 0), height - window_h);
  const int left_b = min(max(qx_b - window_w / 2, 0), width - window_w);

  const __nv_bfloat16* kbase = pk + (size_t)head * dim;
  const __nv_bfloat16* vbase = pv + (size_t)head * dim;
  const __nv_bfloat16* cbase = ck + (size_t)head * dim;
  const __nv_bfloat16* vcur = cv + (size_t)head * dim;

  const int total_planes = cap + frames;
  for (int plane = 0; plane < total_planes; ++plane) {
    const __nv_bfloat16* src_k;
    const __nv_bfloat16* src_v;
    int ktpos;
    if (plane < cap) {
      const int slot = slots[plane];
      if (slot < 0) continue;
      ktpos = ppos[plane];
      src_k = kbase + (size_t)slot * tokens_per_latent * head_stride;
      src_v = vbase + (size_t)slot * tokens_per_latent * head_stride;
    } else {
      const int f = plane - cap;
      ktpos = qpos[f];
      src_k = cbase + (size_t)f * tokens_per_latent * head_stride;
      src_v = vcur + (size_t)f * tokens_per_latent * head_stride;
    }

    // Registers that hold the chunk fetched from global memory.
    uint32_t kstage[kStagePairs];
    uint32_t vstage[kStagePairs];

    auto fetch = [&](int chunk0) {
#pragma unroll
      for (int slot = 0; slot < kStagePairs; ++slot) {
        const int idx = threadIdx.x + slot * kThreads;
        const int key = idx / kPairsPerRow;
        const int pair = idx % kPairsPerRow;
        const int p = chunk0 + key;
        const bool valid = p < block_keys;
        int ky = 0, kx = 0;
        if (valid) {
          ky = base_y + p / cols;
          kx = base_x + p % cols;
        }
        float even = 0.f, odd = 0.f;
        float veven = 0.f, vodd = 0.f;
        if (valid) {
          const __nv_bfloat16* ksrc =
              src_k + ((size_t)ky * width + kx) * head_stride + (size_t)pair * 2;
          even = bf16_at(ksrc);
          odd = bf16_at(ksrc + 1);
          rope_pair(even, odd, pair, ktpos, tcos, tsin, rope_pairs);
          const __nv_bfloat16* vsrc =
              src_v + ((size_t)ky * width + kx) * head_stride + (size_t)pair * 2;
          veven = bf16_at(vsrc);
          vodd = bf16_at(vsrc + 1);
        }
        kstage[slot] = pack_bf16x2(even, odd);
        vstage[slot] = pack_bf16x2(veven, vodd);
      }
    };

    auto store = [&](int buffer) {
#pragma unroll
      for (int slot = 0; slot < kStagePairs; ++slot) {
        const int idx = threadIdx.x + slot * kThreads;
        const int key = idx / kPairsPerRow;
        const int pair = idx % kPairsPerRow;
        __nv_bfloat16 lo, hi;
        unpack_bf16x2(kstage[slot], lo, hi);
        sK[buffer][key][pair * 2] = lo;
        sK[buffer][key][pair * 2 + 1] = hi;
        unpack_bf16x2(vstage[slot], lo, hi);
        sV[buffer][pair * 2][key] = lo;
        sV[buffer][pair * 2 + 1][key] = hi;
      }
    };

    const int chunks = (block_keys + kKeyChunk - 1) / kKeyChunk;
    fetch(0);
    for (int chunk = 0; chunk < chunks; ++chunk) {
      const int buffer = chunk & 1;
      store(buffer);
      __syncthreads();
      // The next chunk is fetched while the current one is consumed.
      if (chunk + 1 < chunks) fetch((chunk + 1) * kKeyChunk);

      const int chunk0 = chunk * kKeyChunk;

      // ------------------------------------------------------------- scores
      float d0[4] = {0.f, 0.f, 0.f, 0.f};
      float d1[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int s = 0; s < kHeadDim / 16; ++s) {
        uint32_t b0[2], b1[2];
        load_b_frag(b0, &sK[buffer][0][0], kHeadDim, s * 16, 0);
        load_b_frag(b1, &sK[buffer][0][0], kHeadDim, s * 16, kKeyGroup);
        mma_m16n8k16(d0, qfrag[s], b0);
        mma_m16n8k16(d1, qfrag[s], b1);
      }

      // The window mask.  The scores of the group g cover the keys
      // g * 8 + tig * 2 (+ 1); the two query rows have their own windows.
      const int key_idx[4] = {tig * 2, tig * 2 + 1, kKeyGroup + tig * 2, kKeyGroup + tig * 2 + 1};
      bool ok_a[4];
      bool ok_b[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        const int p = chunk0 + key_idx[e];
        const int ky = base_y + p / cols;
        const int kx = base_x + p % cols;
        ok_a[e] = p < block_keys && ky >= top_a && ky < top_a + window_h && kx >= left_a &&
                  kx < left_a + window_w;
        ok_b[e] = p < block_keys && ky >= top_b && ky < top_b + window_h && kx >= left_b &&
                  kx < left_b + window_w;
      }
      d0[0] = ok_a[0] ? d0[0] * scale : -INFINITY;
      d0[1] = ok_a[1] ? d0[1] * scale : -INFINITY;
      d0[2] = ok_b[0] ? d0[2] * scale : -INFINITY;
      d0[3] = ok_b[1] ? d0[3] * scale : -INFINITY;
      d1[0] = ok_a[2] ? d1[0] * scale : -INFINITY;
      d1[1] = ok_a[3] ? d1[1] * scale : -INFINITY;
      d1[2] = ok_b[2] ? d1[2] * scale : -INFINITY;
      d1[3] = ok_b[3] ? d1[3] * scale : -INFINITY;

      // ----------------------------------------------------------- softmax
      float chunk_max0 = fmaxf(fmaxf(d0[0], d0[1]), fmaxf(d1[0], d1[1]));
      float chunk_max1 = fmaxf(fmaxf(d0[2], d0[3]), fmaxf(d1[2], d1[3]));
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        chunk_max0 = fmaxf(chunk_max0, __shfl_xor_sync(0xffffffff, chunk_max0, off));
        chunk_max1 = fmaxf(chunk_max1, __shfl_xor_sync(0xffffffff, chunk_max1, off));
      }
      const float next_max0 = fmaxf(running_max[0], chunk_max0);
      const float next_max1 = fmaxf(running_max[1], chunk_max1);
      const float safe_max0 = (next_max0 == -INFINITY) ? 0.f : next_max0;
      const float safe_max1 = (next_max1 == -INFINITY) ? 0.f : next_max1;
      const float correction0 = exp2f(running_max[0] - safe_max0);
      const float correction1 = exp2f(running_max[1] - safe_max1);
      const float p0 = exp2f(d0[0] - safe_max0);
      const float p1 = exp2f(d0[1] - safe_max0);
      const float p2 = exp2f(d0[2] - safe_max1);
      const float p3 = exp2f(d0[3] - safe_max1);
      const float q0 = exp2f(d1[0] - safe_max0);
      const float q1 = exp2f(d1[1] - safe_max0);
      const float q2 = exp2f(d1[2] - safe_max1);
      const float q3 = exp2f(d1[3] - safe_max1);
      float sum0 = p0 + p1 + q0 + q1;
      float sum1 = p2 + p3 + q2 + q3;
#pragma unroll
      for (int off = 1; off <= 2; off <<= 1) {
        sum0 += __shfl_xor_sync(0xffffffff, sum0, off);
        sum1 += __shfl_xor_sync(0xffffffff, sum1, off);
      }
      running_sum[0] = running_sum[0] * correction0 + sum0;
      running_sum[1] = running_sum[1] * correction1 + sum1;
      running_max[0] = next_max0;
      running_max[1] = next_max1;

      // ------------------------------------------------- value accumulation
      // The previous chunk is rescaled before the new contribution is added.
#pragma unroll
      for (int b = 0; b < kHeadDim / kDimBlock; ++b) {
        acc[b][0] *= correction0;
        acc[b][1] *= correction0;
        acc[b][2] *= correction1;
        acc[b][3] *= correction1;
      }
      uint32_t pfrag[4];
      pfrag[0] = pack_bf16x2(p0, p1);
      pfrag[1] = pack_bf16x2(p2, p3);
      pfrag[2] = pack_bf16x2(q0, q1);
      pfrag[3] = pack_bf16x2(q2, q3);
#pragma unroll
      for (int b = 0; b < kHeadDim / kDimBlock; ++b) {
        uint32_t vfrag[2];
        load_b_frag(vfrag, &sV[buffer][0][0], kKeyChunk, 0, b * kDimBlock);
        mma_m16n8k16(acc[b], pfrag, vfrag);
      }
    }
  }

  // ------------------------------------------------------------------ output
  const float denom0 = fmaxf(running_sum[0], 1e-20f);
  const float denom1 = fmaxf(running_sum[1], 1e-20f);
  const int frame_a = qt * 2 + qrow_a / (bh * bw);
  const int frame_b = qt * 2 + qrow_b / (bh * bw);
  const int spatial_a = qrow_a % (bh * bw);
  const int spatial_b = qrow_b % (bh * bw);
  const int token_a = frame_a * tokens_per_latent + qy_a * width + qx_a;
  const int token_b = frame_b * tokens_per_latent + qy_b * width + qx_b;
  const bool good_a = frame_a < frames && qy_a < height && qx_a < width;
  const bool good_b = frame_b < frames && qy_b < height && qx_b < width;
#pragma unroll
  for (int b = 0; b < kHeadDim / kDimBlock; ++b) {
    const int dim_base = b * kDimBlock + tig * 2;
    if (good_a) {
      __nv_bfloat16* dst = out + (size_t)token_a * head_stride + (size_t)head * dim + dim_base;
      dst[0] = __float2bfloat16(acc[b][0] / denom0);
      dst[1] = __float2bfloat16(acc[b][1] / denom0);
    }
    if (good_b) {
      __nv_bfloat16* dst = out + (size_t)token_b * head_stride + (size_t)head * dim + dim_base;
      dst[0] = __float2bfloat16(acc[b][2] / denom1);
      dst[1] = __float2bfloat16(acc[b][3] / denom1);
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
