// ReCaVSR native executor: DiT step, FlashDecoder step and streaming state.
#include "rcsr/model.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "rcsr/common.hpp"
#include "rcsr/gemm.hpp"
#include "rcsr/pack.hpp"

namespace rcsr {
namespace {

constexpr int kCh = 256;

__device__ __forceinline__ float bf16_at(const __nv_bfloat16* p) {
  return __bfloat162float(*reinterpret_cast<const __nv_bfloat16*>(p));
}

__global__ void patch_embed_kernel(const float* __restrict__ noise,
                                   const __nv_bfloat16* __restrict__ weight,
                                   const __nv_bfloat16* __restrict__ bias,
                                   __nv_bfloat16* __restrict__ out, int frames, int ch,
                                   int lh, int lw, int out_ch, int token_h, int token_w) {
  __shared__ __nv_bfloat16 sW[32][192];
  __shared__ __nv_bfloat16 sI[32][192];
  const int tok = blockIdx.x;
  const int ob = blockIdx.y * 32 + threadIdx.y;
  const int lane = threadIdx.x;
  const int tokens_per_frame = token_h * token_w;
  const int frame = tok / tokens_per_frame;
  const int rem = tok % tokens_per_frame;
  const int py = rem / token_w;
  const int px = rem % token_w;
  for (int i = threadIdx.y * 32 + lane; i < 32 * 192; i += 32) {
    sW[threadIdx.y][i] = weight[(size_t)(ob - blockIdx.y * 32) * 192 + (i % 192)];
  }
  for (int i = lane; i < 192; i += 32) {
    const int c = i / 4;
    const int r = (i % 4) / 2;
    const int s = i % 2;
    sI[threadIdx.y][i] = __float2bfloat16(
        noise[((size_t)frame * ch + c) * lh * lw + (size_t)(2 * py + r) * lw + (2 * px + s)]);
  }
  __syncthreads();
  float acc = bf16_at(bias + ob);
#pragma unroll
  for (int i = 0; i < 192; ++i) {
    acc += bf16_at(&sW[threadIdx.y][i]) * bf16_at(&sI[threadIdx.y][i]);
  }
  out[(size_t)tok * out_ch + ob] = __float2bfloat16(acc);
}

__global__ void mul_kernel(const __nv_bfloat16* __restrict__ a,
                          const __nv_bfloat16* __restrict__ b,
                          __nv_bfloat16* __restrict__ out, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = __float2bfloat16(bf16_at(a + idx) * bf16_at(b + idx));
}

// Materialises the 2x2 patch im2col matrix of the DiT patch embedding.
//   source : [1][C][T][lh][lw] FP32 (noise or the recycled latents)
//   A      : [tokens][C*4] BF16, k index = c*4 + r*2 + s
// The source is channel-major, exactly like the reference tensors: the flat
// offset of (c, t, y, x) is (c * src_frames + t) * lh * lw + y * lw + x.
__global__ void patch_im2col_kernel(const float* __restrict__ source,
                                    __nv_bfloat16* __restrict__ A, int ch, int lh,
                                    int lw, int tokens_per_frame, int tokens,
                                    int token_h, int token_w, int frame_offset,
                                    int src_frames) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= tokens * 4 * ch) return;
  const int tok = idx / (4 * ch);
  const int k = idx % (4 * ch);
  const int c = k / 4;
  const int r = (k % 4) / 2;
  const int s = k % 2;
  const int frame = tok / tokens_per_frame;
  const int rem = tok - frame * tokens_per_frame;
  const int py = rem / token_w;
  const int px = rem % token_w;
  const float v = source[((size_t)(c * src_frames + frame_offset + frame)) * lh * lw +
                        (size_t)(2 * py + r) * lw + (2 * px + s)];
  A[idx] = __float2bfloat16(v);
}

__global__ void add_kernel(const __nv_bfloat16* __restrict__ a,
                           const __nv_bfloat16* __restrict__ b,
                           __nv_bfloat16* __restrict__ out, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  out[idx] = __float2bfloat16(bf16_at(a + idx) + bf16_at(b + idx));
}

// Unpatchifies the DiT prediction and subtracts it from the noise.
//   noise : [1][C][T][lh][lw] FP32, channel-major (the reference layout)
//   proj  : [tokens][C*4] BF16, col index = c*4 + (y%2)*2 + (x%2)
__global__ void final_kernel(const float* __restrict__ noise, const __nv_bfloat16* __restrict__ proj,
                             float* __restrict__ out, int frames, int ch, int lh, int lw,
                             int token_h, int token_w, int proj_ch) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * ch * lh * lw;
  if (idx >= total) return;
  const int x = idx % lw;
  const int y = (idx / lw) % lh;
  const int f = (idx / ((size_t)lw * lh)) % frames;
  const int c = idx / ((size_t)lw * lh * frames);
  const int token = f * token_h * token_w + (y / 2) * token_w + (x / 2);
  // The reference reshapes the projection to (..., pt, ph, pw, channels), so the
  // channel axis is the innermost one and the patch position selects the block.
  const int chan_block = proj_ch / 4;
  const int col = (y % 2) * (2 * chan_block) + (x % 2) * chan_block + c;
  out[idx] = noise[idx] - bf16_at(proj + (size_t)token * proj_ch + col);
}

// Converts BF16 latents back to FP32 for the patch embedding.
__global__ void bf16_to_f32_kernel(const __nv_bfloat16* __restrict__ src,
                                   float* __restrict__ dst, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = bf16_at(src + idx);
}

// Copies the last `keep` latent frames of the finished block into the recycle
// buffer consumed by the next DiT step.  The reference keeps
// result[:, :, -BODY_LATENT_FRAMES:]; both buffers are channel-major
// [C][T][H][W].
__global__ void recycle_kernel(const float* __restrict__ latents, __nv_bfloat16* __restrict__ dst,
                               int frames, int keep, int ch, int lh, int lw) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = keep * ch * lh * lw;
  if (idx >= total) return;
  const int x = idx % lw;
  const int y = (idx / lw) % lh;
  const int c = (idx / ((size_t)lw * lh)) % ch;
  const int f = idx / ((size_t)lw * lh * ch);
  const int src_frame = frames - keep + f;
  dst[(size_t)(c * keep + f) * lh * lw + (size_t)y * lw + x] =
      __float2bfloat16(latents[(size_t)(c * frames + src_frame) * lh * lw + (size_t)y * lw + x]);
}

__global__ void cast_f32_bf16(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                              int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = __float2bfloat16(src[idx]);
}

__global__ void latent_norm_kernel(const float* __restrict__ src, const float* __restrict__ mean,
                                   const float* __restrict__ stdv,
                                   __nv_bfloat16* __restrict__ dst, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = __float2bfloat16(src[idx] * stdv[idx % 48] + mean[idx % 48]);
}

// Pixel shuffle 16x16 with the PyTorch semantics:
//   out[t][co][h*16 + r][w*16 + s2] = in[t][co*256 + r*16 + s2][h][w]
// The input is channel-last ([T][H][W][768]) because it comes straight out of
// the projection GEMM.
__global__ void pixel_shuffle16_kernel(const __nv_bfloat16* __restrict__ in,
                                       __nv_bfloat16* __restrict__ out, int C, int H, int W,
                                       int frames) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * C * 256 * H * W;
  if (idx >= total) return;
  const int c = idx % (C * 256);
  const int rest = idx / (C * 256);
  const int w = rest % W;
  const int h = (rest / W) % H;
  const int t = rest / (H * W);
  const int co = c / 256;
  const int cc = c % 256;
  const int r = cc / 16;    // the row inside the 16x16 block
  const int s2 = cc % 16;   // the column inside the 16x16 block
  out[((size_t)t * C * (H * 16) + (size_t)co * (H * 16) + h * 16 + r) * (W * 16) + w * 16 + s2] =
      in[idx];
}

// Upscale + normalise the decoded RGB frames into the LQ tensor.
__global__ void lq_upload_kernel(const uint8_t* __restrict__ rgb, __nv_bfloat16* __restrict__ out,
                                 int frames, int H, int W, int OH, int OW, float scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * OH * OW;
  if (idx >= total) return;
  const int x = idx % OW;
  const int y = (idx / OW) % OH;
  const int f = idx / (OH * OW);
  // Bilinear (OpenCV INTER_LINEAR) sampling of the source frame.
  const float sy = (y + 0.5f) / scale - 0.5f;
  const float sx = (x + 0.5f) / scale - 0.5f;
  int y0 = (int)std::floor(sy);
  int x0 = (int)std::floor(sx);
  float fy = sy - y0;
  float fx = sx - x0;
  if (y0 < 0) { y0 = 0; fy = 0.f; }
  if (y0 >= H - 1) { y0 = H - 1; fy = 0.f; }
  if (x0 < 0) { x0 = 0; fx = 0.f; }
  if (x0 >= W - 1) { x0 = W - 1; fx = 0.f; }
  const int y1 = min(y0 + 1, H - 1);
  const int x1 = min(x0 + 1, W - 1);
  const uint8_t* src = rgb + (size_t)f * H * W * 3;
  const float p00 = src[((size_t)y0 * W + x0) * 3 + 0];
  const float p01 = src[((size_t)y0 * W + x1) * 3 + 0];
  const float p10 = src[((size_t)y1 * W + x0) * 3 + 0];
  const float p11 = src[((size_t)y1 * W + x1) * 3 + 0];
  const float top = p00 * (1.f - fx) + p01 * fx;
  const float bot = p10 * (1.f - fx) + p11 * fx;
  const float v = top * (1.f - fy) + bot * fy;
  const float scaled = v / 127.5f - 1.0f;
  out[(size_t)f * OH * OW * 3 + (size_t)y * OW * 3 + x * 3 + 0] = __float2bfloat16(scaled);
  for (int c = 1; c < 3; ++c) {
    const float q00 = src[((size_t)y0 * W + x0) * 3 + c];
    const float q01 = src[((size_t)y0 * W + x1) * 3 + c];
    const float q10 = src[((size_t)y1 * W + x0) * 3 + c];
    const float q11 = src[((size_t)y1 * W + x1) * 3 + c];
    const float t2 = q00 * (1.f - fx) + q01 * fx;
    const float b2 = q10 * (1.f - fx) + q11 * fx;
    const float v2 = t2 * (1.f - fy) + b2 * fy;
    out[(size_t)f * OH * OW * 3 + (size_t)y * OW * 3 + x * 3 + c] =
        __float2bfloat16(v2 / 127.5f - 1.0f);
  }
}

}  // namespace

// ---------------------------------------------------------------------------
// Stage profiler
// ---------------------------------------------------------------------------
//
// The profiler brackets named regions with a pair of CUDA events and
// accumulates their duration.  The regions may be nested: every begin pushes a
// frame and every end pops it, so a region that spans a whole step also
// contains the per-layer regions.
//
// The events are only read back after the pipeline finished, so measuring does
// not synchronise the stream and does not change the schedule.

class StageTimer {
 public:
  void set_enabled(bool enabled) { enabled_ = enabled; }
  bool enabled() const { return enabled_; }

  void begin(const char* name, cudaStream_t stream) {
    if (!enabled_) return;
    cudaEvent_t ev = nullptr;
    RCSR_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDefault));
    RCSR_CUDA_CHECK(cudaEventRecord(ev, stream));
    stack_.push_back({std::string(name), ev});
  }

  void end(cudaStream_t stream) {
    if (!enabled_ || stack_.empty()) return;
    const Frame frame = stack_.back();
    stack_.pop_back();
    cudaEvent_t ev = nullptr;
    RCSR_CUDA_CHECK(cudaEventCreateWithFlags(&ev, cudaEventDefault));
    RCSR_CUDA_CHECK(cudaEventRecord(ev, stream));
    regions_.push_back({frame.name, frame.start, ev});
  }

  void report() {
    if (regions_.empty()) return;
    RCSR_CUDA_CHECK(cudaDeviceSynchronize());
    std::map<std::string, double> total;
    std::map<std::string, long long> calls;
    for (const Region& r : regions_) {
      float ms = 0.f;
      RCSR_CUDA_CHECK(cudaEventElapsedTime(&ms, r.start, r.stop));
      total[r.name] += ms;
      ++calls[r.name];
      cudaEventDestroy(r.start);
      cudaEventDestroy(r.stop);
    }
    std::vector<std::pair<std::string, double>> sorted;
    for (const auto& kv : total) sorted.push_back({kv.first, kv.second});
    std::sort(sorted.begin(), sorted.end(),
              [](const std::pair<std::string, double>& a,
                 const std::pair<std::string, double>& b) { return a.second > b.second; });
    double sum = 0.0;
    for (const auto& kv : sorted) sum += kv.second;
    std::fprintf(stderr, "[stage] total %.1f ms\n", sum);
    for (const auto& kv : sorted) {
      std::fprintf(stderr, "[stage] %-14s %9.1f ms  x%-5lld  %8.3f ms/call\n", kv.first.c_str(),
                   kv.second, calls[kv.first], kv.second / (double)calls[kv.first]);
    }
  }

 private:
  struct Frame {
    std::string name;
    cudaEvent_t start;
  };
  struct Region {
    std::string name;
    cudaEvent_t start;
    cudaEvent_t stop;
  };
  bool enabled_ = false;
  std::vector<Frame> stack_;
  std::vector<Region> regions_;
};

// ---------------------------------------------------------------------------
// Executor state
// ---------------------------------------------------------------------------

struct Impl {
  Pack pack;
  cudaStream_t stream = nullptr;
  int device = 0;

  int out_h = 0, out_w = 0, latent_h = 0, latent_w = 0;
  int token_h = 0, token_w = 0, tokens_per_latent = 0;
  int layers = 0, heads = 0, head_dim = 0, ffn_dim = 0, latent_channels = 0;
  int hidden_dim = 0;
  int window_h = 0, window_w = 0, rope_pairs = 0;
  int fd_dim = 0, fd_heads = 0, fd_kv_groups = 0, fd_hidden = 0;
  int fd_temporal = 4, fd_spatial = 16, fd_window = 2, fd_spatial_window = 24;
  int prefix_latent = 0, body_latent = 0, prefix_rgb = 0, body_rgb = 0;
  float eps = 1e-6f;

  void* d_lq = nullptr;
  void* d_lq_u8 = nullptr;
  void* d_rgb_in = nullptr;
  size_t rgb_in_capacity = 0;
  void* d_recycle_f32 = nullptr;
  void* d_unsh = nullptr;
  // The LQ streaming history lives in its own buffers: the FlashDecoder
  // borrows d_unsh and d_conv1 as scratch space and would otherwise wipe the
  // causal convolution state between two blocks.
  void* d_lq_hist_unsh = nullptr;
  void* d_lq_hist_c1 = nullptr;
  void* d_hidden = nullptr;
  void* d_hidden2 = nullptr;
  void* d_norm = nullptr;
  void* d_qkv = nullptr;
  void* d_q = nullptr;
  void* d_k = nullptr;
  void* d_v = nullptr;
  void* d_attn = nullptr;
  void* d_ffn = nullptr;
  void* d_proj = nullptr;
  void* d_latents = nullptr;
  void* d_recycle = nullptr;
  void* d_kv = nullptr;
  void* d_cross = nullptr;
  void* d_a = nullptr;
  void* d_lqcond = nullptr;
  void* d_conv1 = nullptr;
  void* d_conv2 = nullptr;
  void* d_fd = nullptr;
  void* d_fd_cache = nullptr;
  // The staging buffer of the normalised FlashDecoder keys.  It is separate
  // from the residual stream, because the refinement stack keeps its residual
  // state in the same buffer that holds the temporally projected frames.
  void* d_fd_key = nullptr;
  // The size of the FlashDecoder backbone cache inside d_fd_cache.  The
  // refinement cache follows it.
  size_t fd_cache_backbone_bytes = 0;
  void* d_scratch = nullptr;
  void* d_weights = nullptr;

  // Resolves a packed tensor and returns its device address.
  const void* dev(const std::string& name) const {
    const TensorInfo* info = pack.find(name);
    if (info == nullptr) return nullptr;
    return (const char*)d_weights + pack.offsetOf(pack.data(*info));
  }
  void* d_rgb = nullptr;

  std::vector<size_t> kv_offset;
  std::vector<int> kv_capacity;
  std::vector<std::map<int, int>> kv_slots;
  std::string error;
  std::string latent_dump;
  std::string hidden_dump;
  std::string fd_dump;
  int fd_dump_frames = 1;
  int hidden_dump_layers = 4;
  int detail_layer = -1;
  bool profile_attention = false;
  std::vector<double> attn_ms;
  std::vector<cudaEvent_t> attn_ev0;
  std::vector<cudaEvent_t> attn_ev1;
  bool profile_stages = false;
  StageTimer stages;
  double last_step_ms = 0.0;

  std::vector<const void*> qkv_w, qkv_b, attn1_w, attn1_b, nq_w, nk_w, crossq_w, crossq_b,
      crossout_w, crossout_b, cross_k, cross_v, ffnin_w, ffnin_b, ffnout_w, ffnout_b, n2_w,
      n2_b, modulation, cross_norm_q;
  void* d_qpos = nullptr;
  void* d_slots = nullptr;
  void* d_positions = nullptr;
  void* d_kvcache = nullptr;
  void* d_vcache = nullptr;
  const void* fd_latent_proj_w = nullptr;
  const void* fd_latent_proj_b = nullptr;
  const void* fd_temporal_proj_w = nullptr;
  const void* fd_temporal_proj_b = nullptr;
  const void* fd_spatial0_w = nullptr;
  const void* fd_spatial0_b = nullptr;
  const void* fd_spatial2_w = nullptr;
  const void* fd_spatial2_b = nullptr;
  const void* fd_lr_stem_w = nullptr;
  const void* fd_lr_stem_b = nullptr;
  const void* fd_lr_early_w = nullptr;
  const void* fd_lr_late_w = nullptr;
  int fd_depth = 12;
  int fd_refine_depth = 2;
  int fd_frame_index = 0;
  int fd_backbone_frames = 0;
  int fd_refine_frames = 0;
  int conv1_frames = 0;
  int conv1_outputs = 0;
  int conv2_frames = 0;
  int dit_frames = 0;
  std::string lq_dump;
  void* pinned = nullptr;
  size_t pinned_bytes = 0;
  bool unsh_hist_valid = false;
  std::vector<int> kv_action;
  const void* patch_w = nullptr;
  const void* patch_b = nullptr;
  const void* proj_out_w = nullptr;
  const void* proj_out_b = nullptr;
  const void* out_scale_shift = nullptr;
  const void* lqconv1_w = nullptr;
  const void* lqconv1_b = nullptr;
  const void* lqconv2_w = nullptr;
  const void* lqconv2_b = nullptr;
  const void* lqnorm1 = nullptr;
  const void* lqnorm2 = nullptr;
  const void* lqout_w = nullptr;
  const void* lqout_b = nullptr;
  const void* sr_w = nullptr;
  const void* sr_b = nullptr;
  const void* spatial_cos = nullptr;
  const void* spatial_sin = nullptr;
  const void* temporal_cos = nullptr;
  const void* temporal_sin = nullptr;
  const void* noise[6] = {nullptr};
  // Host copies of the packed noise tensors: the upload must not use a device pointer.
  const void* noise_host[6] = {nullptr};
  const void* fd_latent_mean = nullptr;
  const void* fd_latent_std = nullptr;
  const void* fd_rope[6] = {nullptr};
  std::vector<const void*> fdw;  // flattened FlashDecoder weights
};

Executor::Executor() : impl_(std::make_unique<Impl>()) {}
Executor::~Executor() { destroy(); }

namespace {
const void* pack_data(const Pack& pack, const std::string& name) {
  const TensorInfo* info = pack.find(name);
  return info ? pack.data(*info) : nullptr;
}

// Diagnostic device-to-host copy.
//
// The copy has to be issued on the work stream and the host buffer has to be
// pinned: with pageable memory the driver may perform the device side read
// long after the call, so the dump would capture a buffer that later kernels
// are already overwriting.
void dump_device_buffer(FILE* f, const void* src, size_t bytes, cudaStream_t stream,
                        void** pinned, size_t* pinned_bytes) {
  if (*pinned_bytes < bytes) {
    if (*pinned) RCSR_CUDA_CHECK(cudaFreeHost(*pinned));
    *pinned_bytes = bytes;
    RCSR_CUDA_CHECK(cudaHostAlloc(pinned, bytes, cudaHostAllocDefault));
  }
  RCSR_CUDA_CHECK(cudaMemcpyAsync(*pinned, src, bytes, cudaMemcpyDeviceToHost, stream));
  RCSR_CUDA_CHECK(cudaStreamSynchronize(stream));
  std::fwrite(*pinned, 1, bytes, f);
}

// Writes one FlashDecoder stage tensor to the diagnostic directory.
void dump_fd_tensor(const std::string& directory, const char* name, const void* src,
                    size_t bytes, cudaStream_t stream, void** pinned, size_t* pinned_bytes) {
  if (directory.empty()) return;
  char path[512];
  std::snprintf(path, sizeof(path), "%s/%s", directory.c_str(), name);
  FILE* f = std::fopen(path, "wb");
  if (!f) return;
  dump_device_buffer(f, src, bytes, stream, pinned, pinned_bytes);
  std::fclose(f);
}
}  // namespace

bool Executor::init(const std::string& pack_path, std::string* error) {
  Impl& e = *impl_;
  if (!e.pack.open(pack_path, error)) return false;
  auto G = [&](const char* k) { return static_cast<int>(e.pack.geom(k)); };
  e.out_h = G("out_h"); e.out_w = G("out_w");
  e.latent_h = G("latent_h"); e.latent_w = G("latent_w");
  e.token_h = G("token_h"); e.token_w = G("token_w");
  e.tokens_per_latent = e.token_h * e.token_w;
  e.layers = G("num_layers"); e.heads = G("heads"); e.head_dim = G("head_dim");
  e.hidden_dim = e.heads * e.head_dim;
  e.ffn_dim = G("ffn_dim"); e.latent_channels = G("latent_channels");
  e.window_h = G("window_h"); e.window_w = G("window_w");
  const int spatial_dim = 2 * (e.head_dim / 6);
  e.rope_pairs = (e.head_dim - 2 * spatial_dim) / 2;
  e.fd_dim = G("fd_dim"); e.fd_heads = G("fd_heads"); e.fd_kv_groups = G("fd_kv_groups");
  e.fd_hidden = G("fd_hidden");
  e.prefix_latent = G("prefix_latent_frames"); e.body_latent = G("body_latent_frames");
  e.prefix_rgb = G("prefix_rgb_frames"); e.body_rgb = G("body_rgb_frames");
  // The geometry block stores integers only, so the layer-norm epsilon is
  // packed as a scalar tensor.
  if (const TensorInfo* eps_info = e.pack.find("dit.eps")) {
    e.eps = *static_cast<const float*>(e.pack.data(*eps_info));
  }

  RCSR_CUDA_CHECK(cudaSetDevice(e.device));
  RCSR_CUDA_CHECK(cudaStreamCreate(&e.stream));

  const int max_frames = std::max(e.prefix_latent, e.body_latent);
  const int max_tokens = max_frames * e.tokens_per_latent;
  auto alloc = [&](void** p, size_t bytes) { RCSR_CUDA_CHECK(cudaMalloc(p, bytes)); };
  alloc(&e.d_lq, (size_t)e.prefix_rgb * 3 * e.out_h * e.out_w * 2);
  alloc(&e.d_lq_u8, (size_t)e.prefix_rgb * 3 * e.out_h * e.out_w);
  alloc(&e.d_recycle_f32, (size_t)e.latent_channels * max_frames * e.latent_h * e.latent_w * 4);
  alloc(&e.d_unsh, (size_t)(e.prefix_rgb + 4) * e.latent_h * e.latent_w * 768 * 2);
  alloc(&e.d_lq_hist_unsh, (size_t)3 * e.latent_h * e.latent_w * 768 * 2);
  alloc(&e.d_lq_hist_c1, (size_t)3 * e.latent_h * e.latent_w * 2048 * 2);
  alloc(&e.d_hidden, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_hidden2, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_norm, (size_t)max_tokens * e.hidden_dim * 4);
  alloc(&e.d_qkv, (size_t)max_tokens * 3 * e.hidden_dim * 2);
  alloc(&e.d_q, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_k, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_v, (size_t)max_tokens * e.hidden_dim * 2);
  // The FlashDecoder attention writes the result of every head of every token
  // of the whole temporal group, which is larger than the DiT needs.
  const size_t fd_attn_bytes = (size_t)e.fd_temporal * e.latent_h * e.latent_w * e.fd_heads *
                               e.fd_dim * 2;
  alloc(&e.d_attn, std::max((size_t)max_tokens * e.hidden_dim * 2, fd_attn_bytes));
  alloc(&e.d_ffn, (size_t)max_tokens * e.ffn_dim * 2);
  alloc(&e.d_proj, (size_t)max_tokens * 192 * 2);
  alloc(&e.d_latents, (size_t)e.latent_channels * max_frames * e.latent_h * e.latent_w * 4);
  alloc(&e.d_recycle, (size_t)e.latent_channels * 2 * e.latent_h * e.latent_w * 2);
  alloc(&e.d_cross, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_lqcond, (size_t)max_tokens * e.hidden_dim * 2);
  alloc(&e.d_conv1, (size_t)e.prefix_rgb * e.latent_h * e.latent_w * 2048 * 2);
  alloc(&e.d_conv2, (size_t)e.prefix_latent * e.token_h * e.token_w * 3072 * 2);
  alloc(&e.d_a, (size_t)1024 * 73728 * 2);
  alloc(&e.d_scratch, (size_t)max_tokens * e.fd_dim * 2 * 8);
  alloc(&e.d_rgb, (size_t)e.prefix_rgb * e.out_h * e.out_w * 3 * 2);

  const int32_t* caps = reinterpret_cast<const int32_t*>(pack_data(e.pack, "kv_capacity"));
  e.kv_capacity.resize(e.layers);
  e.kv_slots.resize(e.layers);
  size_t total = 0;
  for (int l = 0; l < e.layers; ++l) {
    e.kv_capacity[l] = caps ? caps[l] : 0;
    e.kv_offset.push_back(total);
    total += (size_t)e.kv_capacity[l] * e.tokens_per_latent * e.hidden_dim * 2 * 2;
  }
  alloc(&e.d_kv, total > 0 ? total : 1);

  // The FlashDecoder cache holds one history per layer: every layer has its
  // own key and value projection, so every layer keeps its own keys and
  // values.  One layer needs groups * cache_frames planes of tokens *
  // head_dim values, and the cache holds the keys and the values.
  const size_t fd_head_dim = (size_t)e.fd_dim / e.fd_heads;
  const size_t fd_plane = (size_t)e.latent_h * e.latent_w * fd_head_dim * 2;
  const size_t fd_back_stride = (size_t)e.fd_kv_groups * e.fd_window * fd_plane;
  const size_t fd_ref_stride =
      (size_t)e.fd_kv_groups * (e.fd_temporal * e.fd_window) * fd_plane;
  e.fd_cache_backbone_bytes = 2 * (size_t)e.fd_depth * fd_back_stride;
  const size_t fd_cache_bytes =
      e.fd_cache_backbone_bytes + 2 * (size_t)e.fd_refine_depth * fd_ref_stride;
  alloc(&e.d_fd_cache, fd_cache_bytes);
  // The FlashDecoder cache keeps the frames that exist, but the attention
  // still stages a whole tile of keys, so the planes that were never written
  // have to hold a defined value: otherwise the output depends on the memory
  // content of the allocation and the first run of a process differs from the
  // runs after it.  The same holds for the key cache of the DiT.
  cudaMemset(e.d_fd_cache, 0, fd_cache_bytes);
  cudaMemset(e.d_kv, 0, total > 0 ? total : 1);
  alloc(&e.d_fd, (size_t)e.fd_temporal * e.latent_h * e.latent_w * e.fd_dim * 2 * 8);
  alloc(&e.d_qpos, 64 * sizeof(int));
  alloc(&e.d_slots, 64 * sizeof(int));
  alloc(&e.d_positions, 64 * sizeof(int));
  alloc(&e.d_kvcache, (size_t)e.fd_temporal * e.latent_h * e.latent_w * e.fd_dim * 2);
  alloc(&e.d_vcache, (size_t)e.fd_temporal * e.latent_h * e.latent_w * e.fd_dim * 2);
  // The staging buffer of the normalised keys of the FlashDecoder.
  alloc(&e.d_fd_key, (size_t)e.fd_temporal * e.latent_h * e.latent_w * e.fd_kv_groups *
                           fd_head_dim * 2);

  e.fd_latent_proj_w = pack_data(e.pack, "fd.latent_projection.weight");
  e.fd_latent_proj_b = pack_data(e.pack, "fd.latent_projection.bias");
  e.fd_temporal_proj_w = pack_data(e.pack, "fd.temporal_projection.weight");
  e.fd_temporal_proj_b = pack_data(e.pack, "fd.temporal_projection.bias");
  e.fd_spatial0_w = pack_data(e.pack, "fd.spatial_projection.0.weight");
  e.fd_spatial0_b = pack_data(e.pack, "fd.spatial_projection.0.bias");
  e.fd_spatial2_w = pack_data(e.pack, "fd.spatial_projection.2.weight");
  e.fd_spatial2_b = pack_data(e.pack, "fd.spatial_projection.2.bias");
  e.fd_lr_stem_w = pack_data(e.pack, "fd.lr_stem.weight");
  e.fd_lr_stem_b = pack_data(e.pack, "fd.lr_stem.bias");
  e.fd_lr_early_w = pack_data(e.pack, "fd.lr_early_projection.weight");
  e.fd_lr_late_w = pack_data(e.pack, "fd.lr_late_projection.weight");
  {
    const int32_t* acts = reinterpret_cast<const int32_t*>(pack_data(e.pack, "kv_action"));
    e.kv_action.resize(e.layers);
    for (int l = 0; l < e.layers; ++l) e.kv_action[l] = acts ? acts[l] : 0;
  }

  e.patch_w = pack_data(e.pack, "dit.patch_emb.weight_gemm");
  e.patch_b = pack_data(e.pack, "dit.patch_emb.bias");
  e.proj_out_w = pack_data(e.pack, "dit.proj_out.weight");
  e.proj_out_b = pack_data(e.pack, "dit.proj_out.bias");
  e.out_scale_shift = pack_data(e.pack, "dit.out_scale_shift");
  e.lqconv1_w = pack_data(e.pack, "dit.lq.conv1.weight_gemm");
  e.lqconv1_b = pack_data(e.pack, "dit.lq.conv1.bias");
  e.lqconv2_w = pack_data(e.pack, "dit.lq.conv2.weight_gemm");
  e.lqconv2_b = pack_data(e.pack, "dit.lq.conv2.bias");
  e.lqnorm1 = pack_data(e.pack, "dit.lq.norm1.weight");
  e.lqnorm2 = pack_data(e.pack, "dit.lq.norm2.weight");
  e.lqout_w = pack_data(e.pack, "dit.lq.out_proj.weight");
  e.lqout_b = pack_data(e.pack, "dit.lq.out_proj.bias");
  e.sr_w = pack_data(e.pack, "dit.sr_proj.weight");
  e.sr_b = pack_data(e.pack, "dit.sr_proj.bias");
  e.spatial_cos = pack_data(e.pack, "rope.spatial_cos");
  e.spatial_sin = pack_data(e.pack, "rope.spatial_sin");
  e.temporal_cos = pack_data(e.pack, "rope.temporal_cos");
  e.temporal_sin = pack_data(e.pack, "rope.temporal_sin");
  for (int s = 0; s < 6; ++s) e.noise_host[s] = pack_data(e.pack, "noise" + std::to_string(s));
  e.fd_latent_mean = pack_data(e.pack, "fd.latent_mean");
  e.fd_latent_std = pack_data(e.pack, "fd.latent_std");
  const char* rope_names[6] = {"fd.rope.cos_t", "fd.rope.sin_t", "fd.rope.cos_h",
                               "fd.rope.sin_h", "fd.rope.cos_w", "fd.rope.sin_w"};
  for (int i = 0; i < 6; ++i) e.fd_rope[i] = pack_data(e.pack, rope_names[i]);

  e.qkv_w.resize(e.layers); e.qkv_b.resize(e.layers); e.attn1_w.resize(e.layers);
  e.attn1_b.resize(e.layers); e.nq_w.resize(e.layers); e.nk_w.resize(e.layers);
  e.crossq_w.resize(e.layers); e.crossq_b.resize(e.layers); e.crossout_w.resize(e.layers);
  e.crossout_b.resize(e.layers); e.cross_k.resize(e.layers); e.cross_v.resize(e.layers);
  e.ffnin_w.resize(e.layers); e.ffnin_b.resize(e.layers); e.ffnout_w.resize(e.layers);
  e.ffnout_b.resize(e.layers); e.n2_w.resize(e.layers); e.n2_b.resize(e.layers);
  e.modulation.resize(e.layers);
  e.cross_norm_q.resize(e.layers);
  for (int l = 0; l < e.layers; ++l) {
    const std::string p = "L" + std::to_string(l) + ".";
    e.cross_norm_q[l] = pack_data(e.pack, p + "cross_norm_q.weight");
    e.qkv_w[l] = pack_data(e.pack, p + "qkv.weight");
    e.qkv_b[l] = pack_data(e.pack, p + "qkv.bias");
    e.attn1_w[l] = pack_data(e.pack, p + "attn1_out.weight");
    e.attn1_b[l] = pack_data(e.pack, p + "attn1_out.bias");
    e.nq_w[l] = pack_data(e.pack, p + "norm_q.weight");
    e.nk_w[l] = pack_data(e.pack, p + "norm_k.weight");
    e.crossq_w[l] = pack_data(e.pack, p + "cross_q.weight");
    e.crossq_b[l] = pack_data(e.pack, p + "cross_q.bias");
    e.crossout_w[l] = pack_data(e.pack, p + "cross_out.weight");
    e.crossout_b[l] = pack_data(e.pack, p + "cross_out.bias");
    e.cross_k[l] = pack_data(e.pack, p + "cross_k");
    e.cross_v[l] = pack_data(e.pack, p + "cross_v");
    e.ffnin_w[l] = pack_data(e.pack, p + "ffn_in.weight");
    e.ffnin_b[l] = pack_data(e.pack, p + "ffn_in.bias");
    e.ffnout_w[l] = pack_data(e.pack, p + "ffn_out.weight");
    e.ffnout_b[l] = pack_data(e.pack, p + "ffn_out.bias");
    e.n2_w[l] = pack_data(e.pack, p + "norm2.weight");
    e.n2_b[l] = pack_data(e.pack, p + "norm2.bias");
    e.modulation[l] = pack_data(e.pack, p + "modulation");
  }

  // Copy the whole weight payload to the device once; every tensor is then
  // addressed by its offset inside the packed data section.
  e.d_weights = nullptr;
  RCSR_CUDA_CHECK(cudaMalloc(&e.d_weights, e.pack.dataSize()));
  RCSR_CUDA_CHECK(cudaMemcpy(e.d_weights, e.pack.base() + e.pack.dataBytes(),
                             e.pack.dataSize(), cudaMemcpyHostToDevice));
  auto D = [&](const void* host) -> const void* {
    if (host == nullptr) return nullptr;
    return (const char*)e.d_weights + e.pack.offsetOf(host);
  };
  e.patch_w = D(e.patch_w); e.patch_b = D(e.patch_b);
  e.proj_out_w = D(e.proj_out_w); e.proj_out_b = D(e.proj_out_b);
  e.out_scale_shift = D(e.out_scale_shift);
  e.lqconv1_w = D(e.lqconv1_w); e.lqconv1_b = D(e.lqconv1_b);
  e.lqconv2_w = D(e.lqconv2_w); e.lqconv2_b = D(e.lqconv2_b);
  e.lqnorm1 = D(e.lqnorm1); e.lqnorm2 = D(e.lqnorm2);
  e.lqout_w = D(e.lqout_w); e.lqout_b = D(e.lqout_b);
  e.sr_w = D(e.sr_w); e.sr_b = D(e.sr_b);
  e.spatial_cos = D(e.spatial_cos); e.spatial_sin = D(e.spatial_sin);
  e.temporal_cos = D(e.temporal_cos); e.temporal_sin = D(e.temporal_sin);
  for (int s = 0; s < 6; ++s) e.noise[s] = D(e.noise_host[s]);
  e.fd_latent_mean = D(e.fd_latent_mean); e.fd_latent_std = D(e.fd_latent_std);
  for (int i = 0; i < 6; ++i) e.fd_rope[i] = D(e.fd_rope[i]);
  e.fd_latent_proj_w = D(e.fd_latent_proj_w); e.fd_latent_proj_b = D(e.fd_latent_proj_b);
  e.fd_temporal_proj_w = D(e.fd_temporal_proj_w); e.fd_temporal_proj_b = D(e.fd_temporal_proj_b);
  e.fd_spatial0_w = D(e.fd_spatial0_w); e.fd_spatial0_b = D(e.fd_spatial0_b);
  e.fd_spatial2_w = D(e.fd_spatial2_w); e.fd_spatial2_b = D(e.fd_spatial2_b);
  e.fd_lr_stem_w = D(e.fd_lr_stem_w); e.fd_lr_stem_b = D(e.fd_lr_stem_b);
  e.fd_lr_early_w = D(e.fd_lr_early_w); e.fd_lr_late_w = D(e.fd_lr_late_w);
  for (int l = 0; l < e.layers; ++l) {
    e.qkv_w[l] = D(e.qkv_w[l]); e.qkv_b[l] = D(e.qkv_b[l]);
    e.attn1_w[l] = D(e.attn1_w[l]); e.attn1_b[l] = D(e.attn1_b[l]);
    e.nq_w[l] = D(e.nq_w[l]); e.nk_w[l] = D(e.nk_w[l]);
    e.crossq_w[l] = D(e.crossq_w[l]); e.crossq_b[l] = D(e.crossq_b[l]);
    e.crossout_w[l] = D(e.crossout_w[l]); e.crossout_b[l] = D(e.crossout_b[l]);
    e.cross_k[l] = D(e.cross_k[l]); e.cross_v[l] = D(e.cross_v[l]);
    e.ffnin_w[l] = D(e.ffnin_w[l]); e.ffnin_b[l] = D(e.ffnin_b[l]);
    e.ffnout_w[l] = D(e.ffnout_w[l]); e.ffnout_b[l] = D(e.ffnout_b[l]);
    e.n2_w[l] = D(e.n2_w[l]); e.n2_b[l] = D(e.n2_b[l]);
    e.modulation[l] = D(e.modulation[l]);
    e.cross_norm_q[l] = D(e.cross_norm_q[l]);
  }
  RCSR_CUDA_CHECK(cudaDeviceSynchronize());
  return true;
}

void Executor::set_latent_dump(const std::string& directory) {
  impl_->latent_dump = directory;
}

void Executor::set_profile_attention(bool enabled) {
  impl_->profile_attention = enabled;
}

void Executor::set_profile_stages(bool enabled) {
  impl_->profile_stages = enabled;
  impl_->stages.set_enabled(enabled);
}

void Executor::set_detail_layer(int layer) {
  impl_->detail_layer = layer;
}

void Executor::set_hidden_dump(const std::string& directory, int layers) {
  impl_->hidden_dump = directory;
  impl_->hidden_dump_layers = layers;
}

void Executor::set_lq_dump(const std::string& directory) {
  impl_->lq_dump = directory;
}

void Executor::set_fd_dump(const std::string& directory, int frames) {
  impl_->fd_dump = directory;
  impl_->fd_dump_frames = frames > 0 ? frames : 1;
}

void Executor::destroy() {
  if (!impl_) return;
  Impl& e = *impl_;
  auto f = [](void* p) { if (p) cudaFree(p); };
  f(e.d_lq); f(e.d_lq_u8); f(e.d_rgb_in); f(e.d_recycle_f32); f(e.d_unsh); f(e.d_lq_hist_unsh);
  f(e.d_lq_hist_c1); f(e.d_hidden); f(e.d_hidden2); f(e.d_norm); f(e.d_qkv); f(e.d_q);
  f(e.d_k); f(e.d_v); f(e.d_attn); f(e.d_ffn); f(e.d_proj); f(e.d_latents); f(e.d_recycle);
  f(e.d_kv); f(e.d_cross); f(e.d_a); f(e.d_lqcond); f(e.d_conv1); f(e.d_conv2); f(e.d_scratch);
  f(e.d_fd_cache); f(e.d_fd); f(e.d_fd_key); f(e.d_rgb); f(e.d_weights);
  if (e.stream) cudaStreamDestroy(e.stream);
  e.pack.close();
  impl_.reset();
}

int Executor::out_h() const { return impl_ ? impl_->out_h : 0; }
int Executor::out_w() const { return impl_ ? impl_->out_w : 0; }
double Executor::last_step_ms() const { return impl_ ? impl_->last_step_ms : 0.0; }
const char* Executor::last_error() const { return impl_ ? impl_->error.c_str() : ""; }

// ---------------------------------------------------------------------------
// Pipeline
// ---------------------------------------------------------------------------

namespace {

const int kActionRecent[7] = {0, 1, 2, 4, 0, 2, 4};
const bool kActionAnchor[7] = {false, false, false, false, true, true, true};

// Retains the chronological union of the recent frames and the periodic anchors.
std::vector<int> retained_frames(const std::vector<int>& candidates, int action,
                                 int initial, int stride, int anchors) {
  const int recent = kActionRecent[action];
  const bool use_anchor = kActionAnchor[action];
  std::vector<int> keep;
  if (recent > 0) {
    const int start = std::max(0, (int)candidates.size() - recent);
    for (int i = start; i < (int)candidates.size(); ++i) keep.push_back(candidates[i]);
  }
  if (use_anchor) {
    std::vector<int> anc;
    for (int i : candidates) {
      if (i >= initial && (i - initial) % stride == 0) anc.push_back(i);
    }
    const int start = std::max(0, (int)anc.size() - anchors);
    for (int i = start; i < (int)anc.size(); ++i) keep.push_back(anc[i]);
  }
  std::vector<int> out;
  for (int i : candidates) {
    if (std::find(keep.begin(), keep.end(), i) != keep.end()) out.push_back(i);
  }
  return out;
}

__global__ void rgb_to_lq_kernel(const uint8_t* __restrict__ rgb, uint8_t* __restrict__ out,
                                 int frames, int H, int W,
                                 int OH, int OW, float inv_scale) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = frames * OH * OW;
  if (idx >= total) return;
  const int x = idx % OW;
  const int y = (idx / OW) % OH;
  const int f = idx / (OH * OW);
  const float sy = (y + 0.5f) * inv_scale - 0.5f;
  const float sx = (x + 0.5f) * inv_scale - 0.5f;
  int y0 = (int)std::floor(sy);
  int x0 = (int)std::floor(sx);
  float fy = sy - y0;
  float fx = sx - x0;
  // OpenCV's INTER_LINEAR keeps the fractional weight for every source pixel
  // that exists; only coordinates outside the image are clamped.
  if (sy < 0.f) { y0 = 0; fy = 0.f; }
  else if (sy > (float)(H - 1)) { y0 = H - 2; fy = 1.f; }
  if (sx < 0.f) { x0 = 0; fx = 0.f; }
  else if (sx > (float)(W - 1)) { x0 = W - 2; fx = 1.f; }
  const int y1 = y0 + 1;
  const int x1 = x0 + 1;
  const uint8_t* src = rgb + (size_t)f * H * W * 3;
  uint8_t* dst = out + ((size_t)f * 3) * OH * OW;
  for (int c = 0; c < 3; ++c) {
    const float p00 = src[((size_t)y0 * W + x0) * 3 + c];
    const float p01 = src[((size_t)y0 * W + x1) * 3 + c];
    const float p10 = src[((size_t)y1 * W + x0) * 3 + c];
    const float p11 = src[((size_t)y1 * W + x1) * 3 + c];
    const float top = p00 * (1.f - fx) + p01 * fx;
    const float bot = p10 * (1.f - fx) + p11 * fx;
    const float v = top * (1.f - fy) + bot * fy;
    int r = (int)std::nearbyintf(v);
    if (r < 0) r = 0;
    if (r > 255) r = 255;
    dst[(size_t)c * OH * OW + (size_t)y * OW + x] = (uint8_t)r;
  }
}

__global__ void norm_u8_to_bf16(const uint8_t* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                                int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  dst[idx] = __float2bfloat16(src[idx] / 127.5f - 1.0f);
}

// Groups the FlashDecoder LR features into the (group, y, x, t, c) layout.
__global__ void group_features_kernel(const __nv_bfloat16* __restrict__ in,
                                      __nv_bfloat16* __restrict__ out, int groups, int tokens,
                                      int channels) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = groups * tokens * 4 * channels;
  if (idx >= total) return;
  const int c = idx % channels;
  const int rest = idx / channels;
  const int t = rest % 4;
  const int p = rest / 4;
  const int g = p / tokens;
  const int tok = p % tokens;
  const int src = (g * 4 + t) * tokens + tok;
  out[idx] = in[(size_t)src * channels + c];
}

}  // namespace

// Runs the full pipeline over one video.
bool Executor::run(const uint8_t* frames_in, int T, int H, int W, uint8_t* frames_out,
                    bool reset_state) {
  Impl& e = *impl_;
  cudaStream_t s = e.stream;
  if (reset_state) {
    for (auto& m : e.kv_slots) m.clear();
    e.fd_backbone_frames = 0;
    e.fd_refine_frames = 0;
    e.conv1_frames = 0;
    e.conv1_outputs = 0;
    e.conv2_frames = 0;
    e.dit_frames = 0;
    // The frame index of the FlashDecoder decides whether the first chunk
    // expands the low resolution frames to four and which temporal frame the
    // first latent frame emits.  Without the reset the first run of a process
    // differs from the runs after it.
    e.fd_frame_index = 0;
  }

  const int hidden_dim = e.hidden_dim;
  const int tokens_per_latent = e.tokens_per_latent;
  const int upscaled = e.out_h * e.out_w;

  // Scratch host buffers.
  std::vector<uint8_t> lq_u8((size_t)e.prefix_rgb * upscaled * 3);

  int block_start = 0;
  int step = 0;
  while (block_start < T) {
    const bool prefix = block_start == 0;
    const int rgb_frames = prefix ? e.prefix_rgb : e.body_rgb;
    const int valid = std::min(rgb_frames, T - block_start);
    const int latent_frames = prefix ? e.prefix_latent : e.body_latent;

    // --- prepare the upscaled LQ block (bilinear, OpenCV compatible) -------
    // The decoded frames live in host memory; upload the block first so the
    // resize kernel only touches device addresses.
    const size_t rgb_bytes = (size_t)valid * H * W * 3;
    if (rgb_bytes > e.rgb_in_capacity) {
      if (e.d_rgb_in) cudaFree(e.d_rgb_in);
      e.d_rgb_in = nullptr;
      RCSR_CUDA_CHECK(cudaMalloc(&e.d_rgb_in, rgb_bytes));
      e.rgb_in_capacity = rgb_bytes;
    }
    RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_rgb_in, frames_in + (size_t)block_start * H * W * 3,
                                   rgb_bytes, cudaMemcpyHostToDevice, s));
    rgb_to_lq_kernel<<<((size_t)valid * upscaled + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const uint8_t*>(e.d_rgb_in), reinterpret_cast<uint8_t*>(e.d_lq_u8),
        valid, H, W, e.out_h, e.out_w, (float)H / e.out_h);
    norm_u8_to_bf16<<<(((size_t)valid * upscaled * 3) + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const uint8_t*>(e.d_lq_u8), reinterpret_cast<__nv_bfloat16*>(e.d_lq),
        (int)((size_t)valid * upscaled * 3));

    // --- DiT step ---------------------------------------------------------
    const int tokens = latent_frames * tokens_per_latent;
    auto dump_input = [&](const char* tag, const void* src, int count) {
      if (e.hidden_dump.empty()) return;
      char name[512];
      std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.hidden_dump.c_str(), tag, step);
      FILE* f = std::fopen(name, "wb");
      if (!f) return;
      dump_device_buffer(f, src, sizeof(uint16_t) * count, s, &e.pinned, &e.pinned_bytes);
      std::fclose(f);
    };
    // 1. patch embedding of the noise
    RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_latents, e.noise_host[step], (size_t)e.latent_channels *
                                                                          latent_frames *
                                                                          e.latent_h * e.latent_w * 4,
                                   cudaMemcpyHostToDevice, s));
    {
      const int total = tokens * 4 * e.latent_channels;
      patch_im2col_kernel<<<(total + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const float*>(e.d_latents), reinterpret_cast<__nv_bfloat16*>(e.d_a),
          e.latent_channels, e.latent_h, e.latent_w, e.tokens_per_latent, tokens, e.token_h,
          e.token_w, 0, latent_frames);
      gemm_nt(e.d_a, e.patch_w, e.patch_b, e.d_hidden, tokens, hidden_dim,
              4 * e.latent_channels, GemmOut::BF16, GemmAct::NONE, s);
    }
    {
      const int ncount = latent_frames * e.latent_channels * e.latent_h * e.latent_w;
      char name[512];
      std::snprintf(name, sizeof(name), "%s/noise_uploaded_step0.bin", e.hidden_dump.c_str());
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_device_buffer(f, e.d_latents, sizeof(float) * ncount, s, &e.pinned,
                           &e.pinned_bytes);
        std::fclose(f);
      }
    }
    dump_input("patch_hidden", e.d_hidden, tokens * hidden_dim);
    // 2. LQ conditioning
    e.stages.begin("lq_project", s);
    lq_project(e, valid, rgb_frames, block_start, latent_frames, tokens, s);
    e.stages.end(s);
    dump_input("lqcond", e.d_lqcond, tokens * hidden_dim);
    {
      const int count = tokens * hidden_dim;
      add_kernel<<<(count + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(e.d_hidden),
          reinterpret_cast<const __nv_bfloat16*>(e.d_lqcond),
          reinterpret_cast<__nv_bfloat16*>(e.d_hidden), count);
    }
    if (step == 0) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_after_lq_step%d.bin", e.hidden_dump.c_str(), step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_device_buffer(f, e.d_hidden, sizeof(uint16_t) * (size_t)tokens * hidden_dim, s,
                           &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
    // 3. recycled previous latents.  The reference always adds
    //    sr_proj(patch_embedding(recycle)); for the first block the recycle is
    //    a zero tensor, so the term degenerates to the constant
    //    sr_proj(patch bias) and must still be applied.
    {
      const int rc_frames = (step > 0) ? e.body_latent : latent_frames;
      const int rc_tokens = rc_frames * tokens_per_latent;
      const int rc_count = e.latent_channels * rc_frames * e.latent_h * e.latent_w;
      if (step > 0) {
        bf16_to_f32_kernel<<<(rc_count + kCh - 1) / kCh, kCh, 0, s>>>(
            reinterpret_cast<const __nv_bfloat16*>(e.d_recycle),
            reinterpret_cast<float*>(e.d_recycle_f32), rc_count);
      } else {
        RCSR_CUDA_CHECK(cudaMemsetAsync(e.d_recycle_f32, 0, sizeof(float) * rc_count, s));
      }
      {
        const int rc_total = rc_tokens * 4 * e.latent_channels;
        patch_im2col_kernel<<<(rc_total + kCh - 1) / kCh, kCh, 0, s>>>(
            reinterpret_cast<const float*>(e.d_recycle_f32),
            reinterpret_cast<__nv_bfloat16*>(e.d_a), e.latent_channels, e.latent_h, e.latent_w,
            e.tokens_per_latent, rc_tokens, e.token_h, e.token_w, 0, rc_frames);
        gemm_nt(e.d_a, e.patch_w, e.patch_b, e.d_hidden2, rc_tokens, hidden_dim,
                4 * e.latent_channels, GemmOut::BF16, GemmAct::NONE, s);
      }
      if (step == 0) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_recycle_patch_step%d.bin", e.hidden_dump.c_str(), step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_device_buffer(f, e.d_hidden2, sizeof(uint16_t) * (size_t)rc_tokens * hidden_dim, s,
                             &e.pinned, &e.pinned_bytes);
          std::fclose(f);
        }
      }
      // The sr_proj projection must not use its input as the output: the GEMM
      // streams the A matrix through shared memory while the epilogue writes C.
      gemm_nt(e.d_hidden2, e.sr_w, e.sr_b, e.d_q, rc_tokens, hidden_dim, hidden_dim,
              GemmOut::BF16, GemmAct::NONE, s);
      if (step == 0) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_recycle_sr_step%d.bin", e.hidden_dump.c_str(), step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_device_buffer(f, e.d_q, sizeof(uint16_t) * (size_t)rc_tokens * hidden_dim, s,
                             &e.pinned, &e.pinned_bytes);
          std::fclose(f);
        }
      }
      add_kernel<<<(rc_tokens * hidden_dim + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(e.d_hidden),
          reinterpret_cast<const __nv_bfloat16*>(e.d_q),
          reinterpret_cast<__nv_bfloat16*>(e.d_hidden), rc_tokens * hidden_dim);
    }
    RCSR_CUDA_CHECK(cudaDeviceSynchronize());
    // 4. transformer blocks
    e.stages.begin("dit_blocks", s);
    dit_blocks(e, step, latent_frames, tokens, s);
    e.stages.end(s);
    // 5. output projection
    {
      const int count = tokens * hidden_dim;
      layernorm_fp32(e.d_hidden, nullptr, nullptr, e.d_norm, tokens, hidden_dim, e.eps, s);
      // The pack stores (scale_shift_table + temb) as [shift; scale]; the
      // reference applies norm * (1 + scale) + shift.
      scale_shift_out_bf16(e.d_norm, (const uint16_t*)e.out_scale_shift + hidden_dim,
                            e.out_scale_shift, e.d_hidden, tokens, hidden_dim, s);
      gemm_nt(e.d_hidden, e.proj_out_w, e.proj_out_b, e.d_proj, tokens, 192, hidden_dim,
              GemmOut::BF16, GemmAct::NONE, s);
      const int total = latent_frames * e.latent_channels * e.latent_h * e.latent_w;
      final_kernel<<<(total + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const float*>(e.d_latents),
          reinterpret_cast<const __nv_bfloat16*>(e.d_proj),
          reinterpret_cast<float*>(e.d_latents), latent_frames, e.latent_channels, e.latent_h,
          e.latent_w, e.token_h, e.token_w, 192);
      if (!e.latent_dump.empty()) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/latent_%02d.raw", e.latent_dump.c_str(), step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_device_buffer(f, e.d_latents, sizeof(float) * total, s, &e.pinned,
                             &e.pinned_bytes);
          std::fclose(f);
        }
      }
      const int keep = e.body_latent;
      recycle_kernel<<<(keep * e.latent_channels * e.latent_h * e.latent_w + kCh - 1) / kCh, kCh,
                       0, s>>>(
          reinterpret_cast<const float*>(e.d_latents),
          reinterpret_cast<__nv_bfloat16*>(e.d_recycle), latent_frames, keep, e.latent_channels,
          e.latent_h, e.latent_w);
    }

    RCSR_CUDA_CHECK(cudaDeviceSynchronize());
    // --- FlashDecoder -----------------------------------------------------
    int rgb_offset = 0;
    int lr_offset = 0;
    for (int f = 0; f < latent_frames; ++f) {
      const int take = (step == 0 && f == 0) ? 1 : 4;
      fd_step(e, f, latent_frames, take, lr_offset, rgb_offset, block_start, valid, s);
      rgb_offset += take;
      lr_offset += take;
    }
    // Copy the decoded block back to the host output buffer.
    {
      const size_t rgb_bytes = (size_t)rgb_offset * e.out_h * e.out_w * 3;
      RCSR_CUDA_CHECK(cudaMemcpyAsync(
          frames_out + (size_t)block_start * e.out_h * e.out_w * 3, e.d_rgb, rgb_bytes,
          cudaMemcpyDeviceToHost, s));
    }
    RCSR_CUDA_CHECK(cudaDeviceSynchronize());
    block_start += valid;
    ++step;
  }
  if (e.profile_attention && !e.attn_ms.empty()) {
    double total = 0.0;
    for (double v : e.attn_ms) total += v;
    std::fprintf(stderr, "[attn] per-layer ms:");
    for (size_t i = 0; i < e.attn_ms.size(); ++i) {
      std::fprintf(stderr, " %.1f", e.attn_ms[i]);
    }
    std::fprintf(stderr, "  (total %.1f ms)\n", total);
  }
  if (e.profile_stages) e.stages.report();
  (void)frames_out;
  return true;
}

// --- LQ conditioning projection --------------------------------------------
void Executor::lq_project(Impl& e, int valid, int rgb_frames, int block_start,
                          int latent_frames, int tokens, cudaStream_t s) {
  const int gy = e.latent_h, gx = e.latent_w;
  // Diagnostic dump of the LQ intermediates for the first block.
  auto dump_lq = [&](const char* tag, const void* src, size_t bytes) {
    if (e.lq_dump.empty()) return;
    char name[512];
    std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.lq_dump.c_str(), tag, e.dit_frames);
    FILE* f = std::fopen(name, "wb");
    if (!f) return;
    RCSR_CUDA_CHECK(cudaStreamSynchronize(s));
    std::vector<uint8_t> host(bytes);
    dump_device_buffer(f, src, bytes, s, &e.pinned, &e.pinned_bytes);
    std::fclose(f);
  };
  // --- unshuffle the current block into the buffer (history first) ---------
  const int seen1 = e.conv1_frames;
  const int base1 = std::max(0, seen1 - 3);
  const int off1 = seen1 - base1;  // 0 for the prefix, 3 afterwards
  lq_unshuffle(e.d_lq, (char*)e.d_unsh + (size_t)off1 * gy * gx * 768 * 2, valid, e.out_h,
               e.out_w, s);
  if (off1 != 0) {
    // Restore the three input frames the previous block left behind.  They live
    // in a dedicated buffer because the FlashDecoder borrows d_unsh.
    cudaMemcpyAsync(e.d_unsh, e.d_lq_hist_unsh, (size_t)3 * gy * gx * 768 * 2,
                    cudaMemcpyDeviceToDevice, s);
  }
  // --- convolution 1 -------------------------------------------------------
  e.stages.begin("lq_conv1", s);
  const int next1 = ((seen1 + 1) / 2) * 2;
  const int last1 = ((seen1 + valid - 1) / 2) * 2;
  const int t1 = 1 + (last1 - next1) / 2;
  const int K1 = 4 * 9 * 768;
  const int rows1 = t1 * gy * gx;
  const int chunk = 512;
  for (int r0 = 0; r0 < rows1; r0 += chunk) {
    const int n = std::min(chunk, rows1 - r0);
    lq_im2col_rgb(e.d_unsh, e.d_a, n, K1, gx, gy, 768, 4, next1 - 3, base1, 2, 1, 1, r0, s);
    if (r0 == 0) {
      dump_lq("lq_im2col_row0", e.d_a, (size_t)K1 * 2);
    }
    gemm_nt(e.d_a, e.lqconv1_w, e.lqconv1_b,
            (char*)e.d_conv1 + (size_t)(off1 * gy * gx * 2048 + r0 * 2048) * 2, n, 2048, K1,
            GemmOut::BF16, GemmAct::NONE, s);
    if (r0 == 0) {
      dump_lq("lq_conv1_raw_f0",
              (char*)e.d_conv1 + (size_t)(off1 * gy * gx * 2048 + r0 * 2048) * 2,
              (size_t)n * 2048 * 2);
    }
  }
  lq_channel_norm_silu((char*)e.d_conv1 + (size_t)off1 * gy * gx * 2048 * 2, rows1, 2048,
                        e.lqnorm1, 1e-6f, s);
  {
    // The reference refreshes the streaming history only after the convolution
    // consumed it, so the copy has to happen here and not before the kernel.
    // The prefix block must refresh as well: the next chunk needs the last
    // three input frames, not the first three.
    cudaMemcpyAsync(e.d_lq_hist_unsh,
                    (char*)e.d_unsh + (size_t)(off1 + valid - 3) * gy * gx * 768 * 2,
                    (size_t)3 * gy * gx * 768 * 2, cudaMemcpyDeviceToDevice, s);
  }
  dump_lq("lq_unsh_f0", (char*)e.d_unsh + (size_t)off1 * gy * gx * 768 * 2,
           (size_t)valid * gy * gx * 768 * 2);
  dump_lq("lq_norm1_weight", e.lqnorm1, (size_t)2048 * 2);
  dump_lq("lq_conv1_f0", (char*)e.d_conv1 + (size_t)off1 * gy * gx * 2048 * 2,
           (size_t)t1 * gy * gx * 2048 * 2);
  // --- convolution 2 -------------------------------------------------------
  e.stages.end(s);
  const int seen2 = e.conv1_outputs;   // convolution-1 frames already produced
  const int base2 = std::max(0, seen2 - 3);
  if (base2 != 0) {
    // Restore the three convolution-1 frames the previous block produced.
    cudaMemcpyAsync(e.d_conv1, e.d_lq_hist_c1, (size_t)3 * gy * gx * 2048 * 2,
                    cudaMemcpyDeviceToDevice, s);
  }
  dump_lq("lq_conv1_hist", e.d_conv1, (size_t)3 * gy * gx * 2048 * 2);
  const int next2 = ((seen2 + 1) / 2) * 2;
  const int last2 = ((seen2 + t1 - 1) / 2) * 2;
  const int t2 = 1 + (last2 - next2) / 2;
  const int K2 = 4 * 9 * 2048;
  const int rows2 = t2 * e.token_h * e.token_w;
  for (int r0 = 0; r0 < rows2; r0 += chunk) {
    const int n = std::min(chunk, rows2 - r0);
    // Convolution 2 runs on the 1/16 grid and emits the 1/32 token grid, so the
    // output grid (token_w x token_h) differs from the source grid.
    lq_im2col_tokens(e.d_conv1, e.d_a, n, K2, e.token_w, e.token_h, gx, gy, 2048, 4,
                      next2 - 3, base2, 2, 2, 2, r0, s);
    gemm_nt(e.d_a, e.lqconv2_w, e.lqconv2_b, (char*)e.d_conv2 + (size_t)r0 * 3072 * 2, n, 3072,
            K2, GemmOut::BF16, GemmAct::NONE, s);
    if (r0 == 0) {
      dump_lq("lq_conv2_raw_f0", (char*)e.d_conv2 + (size_t)r0 * 3072 * 2, (size_t)n * 3072 * 2);
    }
  }
  lq_channel_norm_silu(e.d_conv2, rows2, 3072, e.lqnorm2, 1e-6f, s);
  dump_lq("lq_conv2_f0", e.d_conv2, (size_t)t2 * e.token_h * e.token_w * 3072 * 2);
  {
    // The convolution-1 output becomes the history of the next convolution-2
    // call; the reference refreshes it only after the convolution consumed it.
    // The prefix block must refresh as well, otherwise the first body chunk
    // would attend to the three oldest convolution-1 frames.
    cudaMemcpyAsync(e.d_lq_hist_c1,
                    (char*)e.d_conv1 + (size_t)(off1 + t1 - 3) * gy * gx * 2048 * 2,
                    (size_t)3 * gy * gx * 2048 * 2, cudaMemcpyDeviceToDevice, s);
  }
  gemm_nt(e.d_conv2, e.lqout_w, e.lqout_b, e.d_lqcond, rows2, 3072, 3072, GemmOut::BF16,
          GemmAct::NONE, s);
  e.stages.end(s);
  e.conv1_frames += valid;
  e.conv1_outputs += t1;
  e.conv2_frames += t2;
  (void)rgb_frames;
  (void)block_start;
  (void)latent_frames;
  (void)tokens;
}

// --- transformer blocks -----------------------------------------------------
void Executor::dit_blocks(Impl& e, int step, int latent_frames, int tokens, cudaStream_t s) {
  const int hidden_dim = e.hidden_dim;
  const int tokens_per_latent = e.tokens_per_latent;
  // rolling RoPE origin
  const int origin = std::max(0, e.dit_frames + latent_frames - 22);
  std::vector<int> qpos(latent_frames);
  for (int i = 0; i < latent_frames; ++i) qpos[i] = e.dit_frames - origin + i;
  RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_qpos, qpos.data(), qpos.size() * 4,
                                   cudaMemcpyHostToDevice, s));
  RCSR_CUDA_CHECK(cudaStreamSynchronize(s));

  // Optional hidden-state dump (first step only) for layer wise bisection.
  auto dump_hidden = [&](const char* tag) {
    if (e.hidden_dump.empty()) return;
    char name[512];
    std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.hidden_dump.c_str(), tag, step);
    FILE* f = std::fopen(name, "wb");
    if (!f) return;
    dump_device_buffer(f, e.d_hidden, sizeof(uint16_t) * (size_t)tokens * hidden_dim, s,
                       &e.pinned, &e.pinned_bytes);
    std::fclose(f);
  };

  // Per layer KV bookkeeping.
  std::vector<int> candidates;
  dump_hidden("hidden_in");
  for (int l = 0; l < e.layers; ++l) {
    const float* mod = reinterpret_cast<const float*>(e.modulation[l]);
    const float* shift = mod;
    const float* scale = mod + 3072;
    const float* gate = mod + 2 * 3072;
    const float* cshift = mod + 3 * 3072;
    const float* cscale = mod + 4 * 3072;
    const float* cgate = mod + 5 * 3072;

    // 1. normalisation + modulation
    layernorm_fp32(e.d_hidden, nullptr, nullptr, e.d_norm, tokens, hidden_dim, e.eps, s);
    scale_shift_bf16(e.d_norm, scale, shift, e.d_hidden2, tokens, hidden_dim, s);
    // 2. fused QKV projection
    e.stages.begin("dit_qkv_gemm", s);
    gemm_nt(e.d_hidden2, e.qkv_w[l], e.qkv_b[l], e.d_qkv, tokens, 3 * hidden_dim, hidden_dim,
            GemmOut::BF16, GemmAct::NONE, s);
    e.stages.end(s);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_norm0", "dit_qkv0"};
      const void* srcs[2] = {e.d_hidden2, e.d_qkv};
      const size_t counts[2] = {(size_t)tokens * hidden_dim, (size_t)tokens * 3 * hidden_dim};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_device_buffer(f, srcs[t], sizeof(uint16_t) * counts[t], s, &e.pinned,
                           &e.pinned_bytes);
        std::fclose(f);
      }
    }
    // 3. split, QK norm, spatial rotary
    e.stages.begin("dit_split_rope", s);
    split_rope_qkv(e.d_qkv, e.nq_w[l], e.nk_w[l], e.spatial_cos, e.spatial_sin, e.d_q, e.d_k,
                   e.d_v, tokens, e.heads, e.head_dim, tokens_per_latent, e.eps, s);
    e.stages.end(s);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_q0", "dit_k0"};
      const void* srcs[2] = {e.d_q, e.d_k};
      const size_t counts[2] = {(size_t)tokens * hidden_dim, (size_t)tokens * hidden_dim};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_device_buffer(f, srcs[t], sizeof(uint16_t) * counts[t], s, &e.pinned,
                           &e.pinned_bytes);
        std::fclose(f);
      }
    }
    // 4. self attention over the retained KV slots
    {
      std::vector<int> ids;
      for (auto& kv : e.kv_slots[l]) ids.push_back(kv.first);
      std::sort(ids.begin(), ids.end());
      std::vector<int> slots(e.kv_capacity[l], -1);
      std::vector<int> positions(e.kv_capacity[l], 0);
      for (size_t i = 0; i < ids.size(); ++i) {
        slots[i] = e.kv_slots[l][ids[i]];
        positions[i] = ids[i] - origin;
      }
      RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_slots, slots.data(), slots.size() * 4,
                                       cudaMemcpyHostToDevice, s));
      RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_positions, positions.data(), positions.size() * 4,
                                       cudaMemcpyHostToDevice, s));
      if (e.profile_attention) {
        if (e.attn_ev0.empty()) {
          e.attn_ev0.resize(e.layers);
          e.attn_ev1.resize(e.layers);
          for (int i = 0; i < e.layers; ++i) {
            RCSR_CUDA_CHECK(cudaEventCreateWithFlags(&e.attn_ev0[i], cudaEventDefault));
            RCSR_CUDA_CHECK(cudaEventCreateWithFlags(&e.attn_ev1[i], cudaEventDefault));
          }
          e.attn_ms.assign(e.layers, 0.0);
        }
        RCSR_CUDA_CHECK(cudaEventRecord(e.attn_ev0[l], s));
      }
      char* base = reinterpret_cast<char*>(e.d_kv) + e.kv_offset[l];
      const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
      attn_dit_local(e.d_q, e.d_k, e.d_v, base, base + (size_t)e.kv_capacity[l] * plane,
                     (const int*)e.d_slots, (const int*)e.d_positions, (const int*)e.d_qpos,
                     e.temporal_cos, e.temporal_sin,
                     e.d_attn,
                     latent_frames, e.token_h, e.token_w, e.heads, e.head_dim, e.window_h,
                     e.window_w, e.kv_capacity[l], tokens_per_latent, e.rope_pairs, s);
      if (e.profile_attention) {
        RCSR_CUDA_CHECK(cudaEventRecord(e.attn_ev1[l], s));
        RCSR_CUDA_CHECK(cudaEventSynchronize(e.attn_ev1[l]));
        float ms = 0.f;
        RCSR_CUDA_CHECK(cudaEventElapsedTime(&ms, e.attn_ev0[l], e.attn_ev1[l]));
        e.attn_ms[l] += ms;
      }
      if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
        RCSR_CUDA_CHECK(cudaMemcpyAsync(e.d_scratch, e.d_attn,
                                        sizeof(uint16_t) * tokens * hidden_dim,
                                        cudaMemcpyDeviceToDevice, s));
      }
      if (l == e.detail_layer && !e.hidden_dump.empty()) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_attn_layer%d_step%d.bin",
                      e.hidden_dump.c_str(), l, step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_device_buffer(f, e.d_attn, sizeof(uint16_t) * (size_t)tokens * hidden_dim, s,
                             &e.pinned, &e.pinned_bytes);
          std::fclose(f);
        }
      }
    }
    // 5. output projection + gated residual
    e.stages.begin("dit_attn_out", s);
    gemm_nt(e.d_attn, e.attn1_w[l], e.attn1_b[l], e.d_hidden2, tokens, hidden_dim, hidden_dim,
            GemmOut::BF16, GemmAct::NONE, s);
    e.stages.end(s);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_attnout0_step%d.bin", e.hidden_dump.c_str(), step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_device_buffer(f, e.d_hidden2, sizeof(uint16_t) * ((size_t)tokens * hidden_dim), s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      // The cross attention reuses d_attn, so the self attention output was
      // copied into a scratch buffer right after the attention kernel.
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_attn0_step%d.bin", e.hidden_dump.c_str(), step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_device_buffer(f, e.d_scratch, sizeof(uint16_t) * ((size_t)tokens * hidden_dim), s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
    residual_gate_bf16(e.d_hidden, e.d_hidden2, gate, e.d_hidden, tokens, hidden_dim, s);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_blk0_mid_step%d.bin", e.hidden_dump.c_str(), step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_device_buffer(f, e.d_hidden, sizeof(uint16_t) * ((size_t)tokens * hidden_dim), s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
    // 6. cross attention
    e.stages.begin("dit_cross_attn", s);
    layernorm_fp32(e.d_hidden, e.n2_w[l], e.n2_b[l], e.d_norm, tokens, hidden_dim, e.eps, s);
    const int ncount = tokens * hidden_dim;
    cast_f32_bf16<<<(ncount + kCh - 1) / kCh, kCh, 0, s>>>(
        (const float*)e.d_norm, (__nv_bfloat16*)e.d_hidden2, ncount);
    gemm_nt(e.d_hidden2, e.crossq_w[l], e.crossq_b[l], e.d_cross, tokens, hidden_dim, hidden_dim,
            GemmOut::BF16, GemmAct::NONE, s);
    rmsnorm_bf16(e.d_cross, e.cross_norm_q[l], e.d_cross, tokens, hidden_dim, e.eps, s);
    e.stages.begin("cross_dense", s);
    attn_dense(e.d_cross, e.cross_k[l], e.cross_v[l], e.d_attn, tokens, 512, e.heads, e.head_dim,
               s);
    e.stages.end(s);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_scratch0", "dit_attn_after_cross"};
      const void* srcs[2] = {e.d_scratch, e.d_attn};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_device_buffer(f, srcs[t], sizeof(uint16_t) * ((size_t)tokens * hidden_dim), s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
    gemm_nt(e.d_attn, e.crossout_w[l], e.crossout_b[l], e.d_hidden2, tokens, hidden_dim,
            hidden_dim, GemmOut::BF16, GemmAct::NONE, s);
    residual_add_bf16(e.d_hidden, e.d_hidden2, e.d_hidden, tokens * hidden_dim, s);
    e.stages.end(s);
    // 7. feed forward
    e.stages.begin("dit_ffn", s);
    layernorm_fp32(e.d_hidden, nullptr, nullptr, e.d_norm, tokens, hidden_dim, e.eps, s);
    scale_shift_bf16(e.d_norm, cscale, cshift, e.d_hidden2, tokens, hidden_dim, s);
    gemm_nt(e.d_hidden2, e.ffnin_w[l], e.ffnin_b[l], e.d_ffn, tokens, e.ffn_dim, hidden_dim,
            GemmOut::BF16, GemmAct::GELU_TANH, s);
    gemm_nt(e.d_ffn, e.ffnout_w[l], e.ffnout_b[l], e.d_hidden2, tokens, hidden_dim, e.ffn_dim,
            GemmOut::BF16, GemmAct::NONE, s);
    residual_gate_bf16(e.d_hidden, e.d_hidden2, cgate, e.d_hidden, tokens, hidden_dim, s);
    e.stages.end(s);

    RCSR_CUDA_CHECK(cudaStreamSynchronize(s));
    if (l < e.hidden_dump_layers) {
      char tag[32];
      std::snprintf(tag, sizeof(tag), "hidden_out_%02d", l);
      dump_hidden(tag);
    }
    // 8. commit the new KV planes
    {
      std::vector<int> cand;
      for (auto& kv : e.kv_slots[l]) cand.push_back(kv.first);
      for (int i = 0; i < latent_frames; ++i) cand.push_back(e.dit_frames + i);
      std::sort(cand.begin(), cand.end());
      cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
      const std::vector<int> selected = retained_frames(cand, e.kv_action[l], 5, 6, 2);
      std::map<int, int>& book = e.kv_slots[l];
      std::vector<bool> used(e.kv_capacity[l], false);
      // Erasing while iterating invalidates the iterator, so the evicted
      // frames are collected first and removed afterwards.
      std::vector<int> evicted;
      for (auto& kv : book) {
        if (std::find(selected.begin(), selected.end(), kv.first) == selected.end()) {
          evicted.push_back(kv.first);
        } else {
          used[kv.second] = true;
        }
      }
      for (int frame : evicted) book.erase(frame);
      int next_slot = 0;
      for (int frame : selected) {
        if (book.count(frame)) continue;
        while (next_slot < (int)used.size() && used[next_slot]) ++next_slot;
        if (next_slot >= (int)used.size()) break;
        used[next_slot] = true;
        const int offset = (frame - e.dit_frames) * e.tokens_per_latent * hidden_dim;
        char* base = reinterpret_cast<char*>(e.d_kv) + e.kv_offset[l];
        const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
        // The destination is the physical slot plane; only the source picks the
        // frame inside the current block.
        cudaMemcpyAsync(base + (size_t)next_slot * plane,
                        (char*)e.d_k + (size_t)offset * 2,
                        (size_t)e.tokens_per_latent * hidden_dim * 2,
                        cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(base + (size_t)e.kv_capacity[l] * plane + (size_t)next_slot * plane,
                        (char*)e.d_v + (size_t)offset * 2,
                        (size_t)e.tokens_per_latent * hidden_dim * 2,
                        cudaMemcpyDeviceToDevice, s);
        book[frame] = next_slot;
      }
    }
  }
  {
    // Diagnostic dump of the KV cache planes for the layers with a router.
    if (!e.hidden_dump.empty()) {
      const int probe_layers[4] = {2, 4, 7, 9};
      for (int pi = 0; pi < 4; ++pi) {
        const int l = probe_layers[pi];
        if (e.kv_capacity[l] == 0) continue;
        const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
        char name[512];
        std::snprintf(name, sizeof(name), "%s/kv_key_step%d_layer%d.bin",
                      e.hidden_dump.c_str(), step, l);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_device_buffer(f, reinterpret_cast<char*>(e.d_kv) + e.kv_offset[l],
                           (size_t)e.kv_capacity[l] * plane, s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
        std::snprintf(name, sizeof(name), "%s/kv_value_step%d_layer%d.bin",
                      e.hidden_dump.c_str(), step, l);
        f = std::fopen(name, "wb");
        if (!f) continue;
        dump_device_buffer(f, reinterpret_cast<char*>(e.d_kv) + e.kv_offset[l] +
                                         (size_t)e.kv_capacity[l] * plane,
                           (size_t)e.kv_capacity[l] * plane, s, &e.pinned, &e.pinned_bytes);
        std::fclose(f);
      }
    }
  }
  e.dit_frames += latent_frames;
}

// --- FlashDecoder step ------------------------------------------------------
__global__ void latent_permute_kernel(const float* __restrict__ src,
                                     __nv_bfloat16* __restrict__ dst, int C, int H, int W,
                                     const float* __restrict__ mean, const float* __restrict__ stdv,
                                     int frame_offset, int frames) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = C * H * W;
  if (idx >= total) return;
  const int w = idx % W;
  const int h = (idx / W) % H;
  const int c = idx / (W * H);
  // The latents of the DiT are laid out as [channel][frame][height][width],
  // the same layout that the patch embedding reads.  The decoder used to
  // assume [frame][channel][height][width], so it read the wrong elements
  // and decoded noise instead of the latent frame.
  const float v = src[(size_t)c * frames * H * W + (size_t)frame_offset * H * W +
                      (size_t)h * W + w] * stdv[c] + mean[c];
  dst[((size_t)(h * W + w)) * C + c] = __float2bfloat16(v);
}

__global__ void permute_temporal_kernel(const __nv_bfloat16* __restrict__ in,
                                        __nv_bfloat16* __restrict__ out, int T, int HW,
                                        int dim, int factor) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = T * HW * dim;
  if (idx >= total) return;
  const int d = idx % dim;
  const int rest = idx / dim;
  const int hw = rest % HW;
  const int t = rest / HW;
  out[((size_t)t * HW + hw) * dim + d] = in[idx];
}

__global__ void clamp_rgb_kernel(const __nv_bfloat16* __restrict__ in,
                                 uint8_t* __restrict__ out, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  float v = bf16_at(in + idx);
  v = fminf(fmaxf(v, -1.f), 1.f);
  int r = (int)std::nearbyintf((v + 1.f) * 127.5f);
  if (r < 0) r = 0;
  if (r > 255) r = 255;
  out[idx] = (uint8_t)r;
}

void Executor::fd_step(Impl& e, int f, int latent_frames, int take, int lr_offset,
                       int rgb_offset, int block_start, int valid, cudaStream_t s) {
  const int dim = e.fd_dim;
  const int tokens = e.latent_h * e.latent_w;  // 4800
  const int heads = e.fd_heads;
  const int groups = e.fd_kv_groups;

  // 1. normalised latent frame, permuted to [tokens][48]
  const int latent_total = e.latent_channels * e.latent_h * e.latent_w;
  latent_permute_kernel<<<(latent_total + kCh - 1) / kCh, kCh, 0, s>>>(
      reinterpret_cast<const float*>(e.d_latents),
      reinterpret_cast<__nv_bfloat16*>(e.d_scratch), e.latent_channels, e.latent_h, e.latent_w,
      reinterpret_cast<const float*>(e.fd_latent_mean),
      reinterpret_cast<const float*>(e.fd_latent_std), f, latent_frames);
  gemm_nt(e.d_scratch, e.fd_latent_proj_w, e.fd_latent_proj_b, e.d_fd, tokens, dim,
          e.latent_channels, GemmOut::BF16, GemmAct::NONE, s);
  if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
    char name[128];
    std::snprintf(name, sizeof(name), "fd_latproj_%02d.bin", e.fd_frame_index);
    dump_fd_tensor(e.fd_dump, name, e.d_fd, sizeof(uint16_t) * tokens * dim, s, &e.pinned,
                   &e.pinned_bytes);
  }

  // 2. LR conditioning
  // The reference expands the first chunk to four LR frames (the first frame
  // repeated three times) so that the early projection always covers one group.
  const int lr_frames = (e.fd_frame_index == 0) ? 4 : take;
  lq_unshuffle((const char*)e.d_lq + (size_t)lr_offset * 3 * e.out_h * e.out_w * 2, e.d_unsh,
               take, e.out_h, e.out_w, s);
  if (lr_frames != take) {
    for (int r = 1; r < lr_frames; ++r) {
      cudaMemcpyAsync((char*)e.d_unsh + (size_t)r * e.latent_h * e.latent_w * 768 * 2, e.d_unsh,
                      (size_t)e.latent_h * e.latent_w * 768 * 2, cudaMemcpyDeviceToDevice, s);
    }
  }
  gemm_nt(e.d_unsh, e.fd_lr_stem_w, e.fd_lr_stem_b, e.d_conv1, lr_frames * tokens, 48, 768,
          GemmOut::BF16, GemmAct::NONE, s);
  // grouped early projection: [groups*tokens][192]
  group_features_kernel<<<(lr_frames * tokens * 4 * 48 + kCh - 1) / kCh, kCh, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(e.d_conv1),
      reinterpret_cast<__nv_bfloat16*>(e.d_conv2), lr_frames / 4, tokens, 48);
  gemm_nt(e.d_conv2, e.fd_lr_early_w, nullptr, e.d_lqcond, (lr_frames / 4) * tokens, dim, 192,
          GemmOut::BF16, GemmAct::NONE, s);
  if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
    char name[128];
    std::snprintf(name, sizeof(name), "fd_early_%02d.bin", e.fd_frame_index);
    dump_fd_tensor(e.fd_dump, name, e.d_lqcond, sizeof(uint16_t) * (lr_frames / 4) * tokens * dim,
                   s, &e.pinned, &e.pinned_bytes);
  }
  gemm_nt(e.d_conv1, e.fd_lr_late_w, nullptr, e.d_cross, lr_frames * tokens, dim, 48,
          GemmOut::BF16, GemmAct::NONE, s);
  // add the early projection to the backbone hidden states
  {
    const int count = tokens * dim;
    add_kernel<<<(count + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_fd),
        reinterpret_cast<const __nv_bfloat16*>(e.d_lqcond),
        reinterpret_cast<__nv_bfloat16*>(e.d_fd), count);
  }

  if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
    char name[128];
    std::snprintf(name, sizeof(name), "fd_in_%02d.bin", e.fd_frame_index);
    dump_fd_tensor(e.fd_dump, name, e.d_fd, sizeof(uint16_t) * tokens * dim, s, &e.pinned,
                   &e.pinned_bytes);
  }
  // 3. backbone
  e.stages.begin("fd_backbone", s);
  fd_stack(e, false, e.fd_frame_index, 1, tokens, s);
  e.stages.end(s);
  // 4. temporal projection and refinement
  gemm_nt(e.d_fd, e.fd_temporal_proj_w, e.fd_temporal_proj_b, e.d_conv1, tokens, e.fd_temporal * dim,
          dim, GemmOut::BF16, GemmAct::NONE, s);
  permute_temporal_kernel<<<(e.fd_temporal * tokens * dim + kCh - 1) / kCh, kCh, 0, s>>>(
      reinterpret_cast<const __nv_bfloat16*>(e.d_conv1),
      reinterpret_cast<__nv_bfloat16*>(e.d_conv2), e.fd_temporal, tokens, dim, e.fd_temporal);
  {
    const int count = lr_frames * tokens * dim;
    add_kernel<<<(count + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_conv2),
        reinterpret_cast<const __nv_bfloat16*>(e.d_cross),
        reinterpret_cast<__nv_bfloat16*>(e.d_conv2), count);
  }
  if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
    char name[128];
    std::snprintf(name, sizeof(name), "fd_tp_%02d.bin", e.fd_frame_index);
    dump_fd_tensor(e.fd_dump, name, e.d_conv2,
                   sizeof(uint16_t) * e.fd_temporal * tokens * dim, s, &e.pinned, &e.pinned_bytes);
  }
  e.stages.begin("fd_refine", s);
  fd_stack(e, true, e.fd_frame_index, e.fd_temporal, tokens, s);
  e.stages.end(s);

  // 5. spatial projection + pixel shuffle + clamp
  e.stages.begin("fd_spatial", s);
  gemm_nt(e.d_conv2, e.fd_spatial0_w, e.fd_spatial0_b, e.d_conv1, e.fd_temporal * tokens,
          e.fd_hidden, dim, GemmOut::BF16, GemmAct::SILU, s);
  gemm_nt(e.d_conv1, e.fd_spatial2_w, e.fd_spatial2_b, e.d_conv2, e.fd_temporal * tokens, 768,
          e.fd_hidden, GemmOut::BF16, GemmAct::NONE, s);
  if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
    char name[128];
    std::snprintf(name, sizeof(name), "fd_sp_%02d.bin", e.fd_frame_index);
    dump_fd_tensor(e.fd_dump, name, e.d_conv2,
                   sizeof(uint16_t) * e.fd_temporal * tokens * 768, s, &e.pinned, &e.pinned_bytes);
  }
  {
    const int total = e.fd_temporal * tokens * 768;
    pixel_shuffle16_kernel<<<(total + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_conv2),
        reinterpret_cast<__nv_bfloat16*>(e.d_fd), 3, e.latent_h, e.latent_w, e.fd_temporal);
    // The first latent frame only emits the last temporal frame; every later
    // frame emits all of them.
    const bool first = e.fd_frame_index == 0;
    const int rgb_frames = first ? 1 : e.fd_temporal;
    const size_t src = first ? (size_t)(e.fd_temporal - 1) * 3 * e.out_h * e.out_w : 0;
    const int rgb_total = rgb_frames * 3 * e.out_h * e.out_w;
    clamp_rgb_kernel<<<(rgb_total + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_fd) + src,
        reinterpret_cast<uint8_t*>(e.d_rgb) + (size_t)rgb_offset * e.out_h * e.out_w * 3,
        rgb_total);
  }
  e.stages.end(s);
  e.fd_frame_index += 1;
  (void)latent_frames;
  (void)block_start;
  (void)valid;
  (void)heads;
  (void)groups;
}

// --- FlashDecoder transformer stack ----------------------------------------
__global__ void permute_heads_kernel(const __nv_bfloat16* __restrict__ in,
                                     __nv_bfloat16* __restrict__ out, int tokens, int heads,
                                     int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * heads * dim;
  if (idx >= total) return;
  const int d = idx % dim;
  const int rest = idx / dim;
  const int h = rest % heads;
  const int t = rest / heads;
  out[((size_t)h * tokens + t) * dim + d] = in[idx];
}

// [heads][tokens][dim] -> [tokens][heads][dim]
__global__ void permute_heads_inverse_kernel(const __nv_bfloat16* __restrict__ in,
                                             __nv_bfloat16* __restrict__ out, int tokens,
                                             int heads, int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * heads * dim;
  if (idx >= total) return;
  const int d = idx % dim;
  const int rest = idx / dim;
  const int t = rest % tokens;
  const int h = rest / tokens;
  out[(size_t)t * heads * dim + (size_t)h * dim + d] = in[idx];
}

// SwiGLU: out = silu(gate) * up
__global__ void swiglu_kernel(const __nv_bfloat16* __restrict__ gate,
                               const __nv_bfloat16* __restrict__ up,
                               __nv_bfloat16* __restrict__ out, int count) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= count) return;
  const float g = bf16_round_to_float(silu(bf16_at(gate + idx)));
  out[idx] = __float2bfloat16(g * bf16_at(up + idx));
}

__global__ void permute_groups_kernel(const __nv_bfloat16* __restrict__ in,
                                      __nv_bfloat16* __restrict__ out, int tokens, int groups,
                                      int dim) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * groups * dim;
  if (idx >= total) return;
  const int d = idx % dim;
  const int rest = idx / dim;
  const int g = rest % groups;
  const int t = rest / groups;
  out[((size_t)g * tokens + t) * dim + d] = in[idx];
}

// RMSNorm over the head dimension of a [tokens][heads][dim] layout.
// The weight is the one of nn.RMSNorm(dim): it is shared by every head, so
// it holds dim elements and not one vector per head.  Reading it per head
// took the values of the tensor that follows it in the weight pack.
__global__ void rmsnorm_heads_kernel(const __nv_bfloat16* __restrict__ x,
                                     const __nv_bfloat16* __restrict__ weight,
                                     __nv_bfloat16* __restrict__ y, int tokens, int heads,
                                     int dim, float eps) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  const int total = tokens * heads;
  if (idx >= total) return;
  const __nv_bfloat16* p = x + (size_t)idx * dim;
  float sumsq = 0.f;
  for (int d = 0; d < dim; ++d) {
    const float v = bf16_at(p + d);
    sumsq += v * v;
  }
  const float inv = rsqrtf(sumsq / (float)dim + eps);
  __nv_bfloat16* o = y + (size_t)idx * dim;
  for (int d = 0; d < dim; ++d) {
    const float v = bf16_at(p + d);
    o[d] = __float2bfloat16(v * inv * bf16_at(weight + d));
  }
}

void Executor::fd_stack(Impl& e, bool refinement, int step, int current_frames,
                        int tokens, cudaStream_t s) {
  const int dim = e.fd_dim;
  const int heads = e.fd_heads;
  const int groups = e.fd_kv_groups;
  const int head_dim = dim / heads;
  const int max_frames = refinement ? e.fd_temporal * e.fd_window : e.fd_window;
  const int group_size = refinement ? e.fd_temporal : 1;
  // The reference derives the temporal window as max_frames // current_frames,
  // which is the cache window for both the backbone and the refinement stack.
  const int temporal_window = e.fd_window;
  const int depth = refinement ? e.fd_refine_depth : e.fd_depth;
  const int cache_frames = refinement ? e.fd_temporal * e.fd_window : e.fd_window;
  const size_t cache_plane = (size_t)tokens * head_dim * 2;
  // The residual stream of the stack.  The backbone keeps the hidden state of
  // the latent frame; the reference feeds the refinement with the temporally
  // projected frames and the spatial projection consumes the output of the
  // refinement, so the refinement owns the residual stream of the projected
  // frames.
  char* resid = reinterpret_cast<char*>(refinement ? e.d_conv2 : e.d_fd);
  // Every layer has its own key and value projection, so every layer keeps
  // its own history.  The cache of one layer holds groups * cache_frames
  // planes, the keys first and the values behind them.
  const size_t layer_stride = (size_t)groups * cache_frames * cache_plane;
  const size_t stack_stride = (size_t)depth * layer_stride;
  char* base = reinterpret_cast<char*>(e.d_fd_cache) +
               (refinement ? e.fd_cache_backbone_bytes : 0);
  // The reference keeps the last (max_frames - current_frames) cached frames and
  // appends the current ones, so the key tensor holds at most max_frames planes.
  const int keep_frames = cache_frames - current_frames;
  // The reference trims the cache to the last keep_frames frames and lets the
  // attention see exactly the frames that exist.  Using the full window from
  // the second step on let the attention read planes that were never written,
  // which made the output depend on the memory content of the cache.
  const int prev = std::min(step * current_frames, keep_frames);  // cached planes retained
  const int nf = prev + current_frames;          // key planes visible to attention

  for (int l = 0; l < depth; ++l) {
    const std::string tag = std::string(refinement ? "fd.refine." : "fd.backbone.") +
                            std::to_string(l) + ".";
    const void* anorm = e.dev(tag + "attention_norm.weight");
    const void* qw = e.dev(tag + "query.weight");
    const void* qb = e.dev(tag + "query.bias");
    const void* kw = e.dev(tag + "key.weight");
    const void* kb = e.dev(tag + "key.bias");
    const void* vw = e.dev(tag + "value.weight");
    const void* vb = e.dev(tag + "value.bias");
    const void* knorm = e.dev(tag + "key_norm.weight");
    const void* vnorm = e.dev(tag + "value_norm.weight");
    const void* ow = e.dev(tag + "output.weight");
    const void* ob = e.dev(tag + "output.bias");
    const void* fnorm = e.dev(tag + "ffn_norm.weight");
    const void* gw = e.dev(tag + "gate.weight");
    const void* gb = e.dev(tag + "gate.bias");
    const void* uw = e.dev(tag + "up.weight");
    const void* ub = e.dev(tag + "up.bias");
    const void* dw = e.dev(tag + "down.weight");
    const void* db = e.dev(tag + "down.bias");

    // attention norm + projections
    e.stages.begin("fd_proj", s);
    rmsnorm_bf16(resid, anorm, e.d_hidden2, current_frames * tokens, dim, 1e-5f, s);
    gemm_nt(e.d_hidden2, qw, qb, e.d_qkv, current_frames * tokens, dim, dim, GemmOut::BF16,
            GemmAct::NONE, s);
    gemm_nt(e.d_hidden2, kw, kb, e.d_cross, current_frames * tokens, groups * head_dim, dim,
            GemmOut::BF16, GemmAct::NONE, s);
    gemm_nt(e.d_hidden2, vw, vb, e.d_conv1, current_frames * tokens, groups * head_dim, dim,
            GemmOut::BF16, GemmAct::NONE, s);
    e.stages.end(s);
    // per-head norms
    rmsnorm_heads_kernel<<<(current_frames * tokens * groups + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_cross),
        reinterpret_cast<const __nv_bfloat16*>(knorm),
        reinterpret_cast<__nv_bfloat16*>(e.d_fd_key), current_frames * tokens, groups, head_dim,
        1e-5f);
    rmsnorm_heads_kernel<<<(current_frames * tokens * groups + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_conv1),
        reinterpret_cast<const __nv_bfloat16*>(vnorm),
        reinterpret_cast<__nv_bfloat16*>(e.d_scratch), current_frames * tokens, groups, head_dim,
        1e-5f);
    if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
      char vname[128];
      std::snprintf(vname, sizeof(vname), "fd_val_%s_%02d_%02d.bin",
                    refinement ? "rf" : "bb", e.fd_frame_index, l);
      dump_fd_tensor(e.fd_dump, vname, e.d_scratch,
                     sizeof(uint16_t) * current_frames * tokens * groups * head_dim, s,
                     &e.pinned, &e.pinned_bytes);
    }
    // write the current frames into the cache
    {
      const int kv_total = current_frames * tokens * groups * head_dim;
      if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
        char kname[128];
        std::snprintf(kname, sizeof(kname), "fd_key_%s_%02d_%02d.bin",
                      refinement ? "rf" : "bb", e.fd_frame_index, l);
        dump_fd_tensor(e.fd_dump, kname, e.d_fd_key,
                       sizeof(uint16_t) * current_frames * tokens * groups * head_dim, s,
                       &e.pinned, &e.pinned_bytes);
      }
      permute_groups_kernel<<<(kv_total + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(e.d_fd_key),
          reinterpret_cast<__nv_bfloat16*>(e.d_kvcache), current_frames * tokens, groups,
          head_dim);
      permute_groups_kernel<<<(kv_total + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(e.d_scratch),
          reinterpret_cast<__nv_bfloat16*>(e.d_vcache), current_frames * tokens, groups,
          head_dim);
      // cache layout: [layer][group][frame][token][dim]
      char* kbase = base + (size_t)l * layer_stride;
      char* vbase = base + stack_stride + (size_t)l * layer_stride;
      // The reference trims the cache to the last keep_frames planes before it
      // appends the current frames, so the retained planes are the previous
      // frames of this layer and the attention sees them in front of the
      // current frames.  The trim therefore has to run before the write: after
      // the write the current frames sit at the end of the cache and the trim
      // would drop the history instead of the oldest frames.
      {
        const int old_total = (step > 0)
                                  ? std::min((step - 1) * current_frames, keep_frames) +
                                        current_frames
                                  : 0;
        if (prev > 0 && old_total > prev) {
          for (int g = 0; g < groups; ++g) {
            for (int j = 0; j < prev; ++j) {
              cudaMemcpyAsync(kbase + ((size_t)g * cache_frames + j) * cache_plane,
                              kbase + ((size_t)g * cache_frames + (old_total - prev + j)) * cache_plane,
                              (size_t)tokens * head_dim * 2, cudaMemcpyDeviceToDevice, s);
              cudaMemcpyAsync(vbase + ((size_t)g * cache_frames + j) * cache_plane,
                              vbase + ((size_t)g * cache_frames + (old_total - prev + j)) * cache_plane,
                              (size_t)tokens * head_dim * 2, cudaMemcpyDeviceToDevice, s);
            }
          }
        }
      }
      for (int i = 0; i < current_frames; ++i) {
        const int frame = prev + i;
        for (int g = 0; g < groups; ++g) {
          // The staging buffer holds the keys and values as
          // [group][frame * token][head_dim], so the frame i of the group g
          // starts at (g * current_frames * tokens + i * tokens) * head_dim.
          // The index used to be the transpose of that, which copied the
          // values of another group into the cache.
          cudaMemcpyAsync(kbase + ((size_t)g * cache_frames + frame) * cache_plane +
                              (size_t)i * tokens * head_dim * 2,
                          (char*)e.d_kvcache +
                              ((size_t)g * current_frames * tokens + (size_t)i * tokens) *
                                  head_dim * 2,
                          (size_t)tokens * head_dim * 2, cudaMemcpyDeviceToDevice, s);
          cudaMemcpyAsync(vbase + ((size_t)g * cache_frames + frame) * cache_plane +
                              (size_t)i * tokens * head_dim * 2,
                          (char*)e.d_vcache +
                              ((size_t)g * current_frames * tokens + (size_t)i * tokens) *
                                  head_dim * 2,
                          (size_t)tokens * head_dim * 2, cudaMemcpyDeviceToDevice, s);
        }
      }
    }
    // attention: the kernel expects the [head][token][dim] layout
    e.stages.begin("fd_attn", s);
    permute_heads_kernel<<<(current_frames * tokens * heads * dim + kCh - 1) / kCh, kCh, 0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_qkv),
        reinterpret_cast<__nv_bfloat16*>(e.d_ffn), current_frames * tokens, heads, dim);
    // The queries are the permuted projection in d_ffn and the attention writes
    // its result to d_attn, which the inverse permutation below reads.  The
    // CUDA backend passes the two buffers the other way round: it permutes the
    // queries into d_ffn, hands d_attn to the kernel as the query and d_ffn as
    // the output, and then permutes d_attn back.
    attn_flash_local(e.d_ffn, base + (size_t)l * layer_stride,
                     base + stack_stride + (size_t)l * layer_stride,
                     e.d_attn, e.fd_rope[0], e.fd_rope[1], e.fd_rope[2], e.fd_rope[3], e.fd_rope[4],
                     e.fd_rope[5], e.latent_h, e.latent_w, current_frames, nf, prev, group_size,
                     temporal_window, e.fd_spatial_window, head_dim, tokens, prev, heads, groups,
                     cache_frames, s);
    e.stages.end(s);
    permute_heads_inverse_kernel<<<(current_frames * tokens * heads * dim + kCh - 1) / kCh, kCh,
                                   0, s>>>(
        reinterpret_cast<const __nv_bfloat16*>(e.d_attn),
        reinterpret_cast<__nv_bfloat16*>(e.d_conv1), current_frames * tokens, heads, dim);
    gemm_nt(e.d_conv1, ow, ob, e.d_hidden2, current_frames * tokens, dim, dim, GemmOut::BF16,
            GemmAct::NONE, s);
    if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
      char aname[128];
      std::snprintf(aname, sizeof(aname), "fd_attnout_%s_%02d_%02d.bin",
                    refinement ? "rf" : "bb", e.fd_frame_index, l);
      dump_fd_tensor(e.fd_dump, aname, e.d_hidden2,
                     sizeof(uint16_t) * current_frames * tokens * dim, s, &e.pinned,
                     &e.pinned_bytes);
    }
    {
      const int count = current_frames * tokens * dim;
      add_kernel<<<(count + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(resid),
          reinterpret_cast<const __nv_bfloat16*>(e.d_hidden2),
          reinterpret_cast<__nv_bfloat16*>(resid), count);
    }
    // 6. feed forward (SwiGLU)
    e.stages.begin("fd_ffn", s);
    rmsnorm_bf16(resid, fnorm, e.d_hidden2, current_frames * tokens, dim, 1e-5f, s);
    {
      const int ff_rows = current_frames * tokens;
      char* gate = reinterpret_cast<char*>(e.d_ffn);
      char* up = gate + (size_t)ff_rows * e.fd_hidden * 2;
      gemm_nt(e.d_hidden2, gw, gb, gate, ff_rows, e.fd_hidden, dim, GemmOut::BF16,
              GemmAct::NONE, s);
      gemm_nt(e.d_hidden2, uw, ub, up, ff_rows, e.fd_hidden, dim, GemmOut::BF16,
              GemmAct::NONE, s);
      swiglu_kernel<<<((size_t)ff_rows * e.fd_hidden + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(gate),
          reinterpret_cast<const __nv_bfloat16*>(up),
          reinterpret_cast<__nv_bfloat16*>(gate), ff_rows * e.fd_hidden);
      gemm_nt(gate, dw, db, e.d_hidden2, ff_rows, dim, e.fd_hidden, GemmOut::BF16,
              GemmAct::NONE, s);
    }
    e.stages.end(s);
    {
      const int count = current_frames * tokens * dim;
      add_kernel<<<(count + kCh - 1) / kCh, kCh, 0, s>>>(
          reinterpret_cast<const __nv_bfloat16*>(resid),
          reinterpret_cast<const __nv_bfloat16*>(e.d_hidden2),
          reinterpret_cast<__nv_bfloat16*>(resid), count);
    }
    if (!e.fd_dump.empty() && e.fd_frame_index < e.fd_dump_frames) {
      char name[128];
      std::snprintf(name, sizeof(name),
                    refinement ? "fd_rf_%02d_%02d.bin" : "fd_bb_%02d_%02d.bin", e.fd_frame_index, l);
      dump_fd_tensor(e.fd_dump, name, resid, sizeof(uint16_t) * current_frames * tokens * dim, s,
                     &e.pinned, &e.pinned_bytes);
    }
  }
}

}  // namespace rcsr
