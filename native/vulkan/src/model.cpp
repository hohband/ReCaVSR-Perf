// ReCaVSR native executor: the Vulkan host orchestration.
//
// This is the host side port of native/cuda/src/model.cu.  The kernels are not
// in this file: they live in the shader families (kern_gemm, kern_norms,
// kern_attn, kern_lq, kern_misc), which mirror the CUDA kernels one to one.
// The arithmetic and the order of the operations are the ones of the CUDA
// backend: the same number of DiT blocks, the same KV slot bookkeeping and
// the same rounding points.
//
// Two host differences are worth naming up front:
//
//  * The Vulkan host layer has no copy command, so the device to device
//    copies of the CUDA backend (the LQ history, the KV commit, the
//    FlashDecoder cache) are done with the elementwise multiply kernel and a
//    buffer of ones: bf16(x * 1.0) is x bit for bit.
//
//  * The LQ tensor is transposed.  The CUDA backend keeps the LQ tensor planar
//    ([frame][3][H][W]) and converts it to BF16 before the unshuffle; the
//    Vulkan unshuffle reads 8 bit samples in the channel last layout
//    ([frame][H][W][3]) and folds the [-1, 1] scaling in.  The transposition
//    uses the group permutation kernel, which maps [tokens][groups][dim] to
//    [groups][tokens][dim] and is exactly [3][pixels] to [pixels][3] for one
//    frame.  The BF16 round trip is exact: an integer sample in [0, 255]
//    survives bf16(x / 127.5 - 1) and the inverse scaling unchanged.

#include "rcsrvk/model.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#include "rcsrvk/kern_attn.hpp"
#include "rcsrvk/kern_gemm.hpp"
#include "rcsrvk/kern_lq.hpp"
#include "rcsrvk/kern_misc.hpp"
#include "rcsrvk/kern_norms.hpp"
#include "rcsrvk/pack.hpp"
#include "rcsrvk/vk.hpp"

namespace rcsvk {
namespace {

// The elementwise kernels of the CUDA backend use a 256 thread block.
constexpr int kCh = 256;

// The weight package is uploaded in chunks, so that the staging buffer of a
// single upload stays small (the package holds ten gigabytes of BF16 weights).
constexpr size_t kWeightChunk = 256u << 20;

const int kActionRecent[7] = {0, 1, 2, 4, 0, 2, 4};
const bool kActionAnchor[7] = {false, false, false, false, true, true, true};

// Retains the chronological union of the recent frames and the periodic
// anchors.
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

// A view that starts `bytes` into `buffer`.  The descriptor offset of a view
// is its offset, so the view can be bound like any other buffer.
Buffer view_at(const Buffer& buffer, VkDeviceSize bytes) {
  Buffer view = buffer;
  view.offset = buffer.offset + bytes;
  view.size = buffer.size > bytes ? buffer.size - bytes : 0;
  view.owned = false;
  return view;
}

// The address of a packed tensor inside the mapped package, or null when the
// package does not hold it.
const void* pack_data(const Pack& pack, const std::string& name) {
  const TensorInfo* info = pack.find(name);
  return info ? pack.data(*info) : nullptr;
}

// Push constant block of shaders/rmsnorm.comp.
//
// The RMSNorm kernel is the one shader whose launcher lives in this file: the
// shader names this file as the home of the matching host struct.
struct RmsnormParams {
  int rows;
  int cols;
  float eps;
  int has_weight;
};

}  // namespace

// ---------------------------------------------------------------------------
// Executor state
// ---------------------------------------------------------------------------

struct Impl {
  Pack pack;
  Device device;
  GemmKernels gemm;
  NormsKernels norms;
  AttnKernels attn;
  LqKernels lq;
  MiscKernels misc;

  int out_h = 0, out_w = 0, latent_h = 0, latent_w = 0;
  int token_h = 0, token_w = 0, tokens_per_latent = 0;
  int layers = 0, heads = 0, head_dim = 0, ffn_dim = 0, latent_channels = 0;
  int hidden_dim = 0;
  int window_h = 0, window_w = 0, rope_pairs = 0;
  int fd_dim = 0, fd_heads = 0, fd_kv_groups = 0, fd_hidden = 0;
  int fd_temporal = 4, fd_spatial = 16, fd_window = 2, fd_spatial_window = 24;
  int fd_depth = 12;
  int fd_refine_depth = 2;
  int prefix_latent = 0, body_latent = 0, prefix_rgb = 0, body_rgb = 0;
  float eps = 1e-6f;

  // The RMSNorm kernel: the launcher lives here, the shader is
  // shaders/rmsnorm.comp.
  Pipeline rmsnorm{};

  // The weights: one allocation for the whole package, one view per tensor.
  Buffer b_weights;
  std::unordered_map<std::string, Buffer> weight_views;

  // The INT8 weights.  The BF16 weights of the DiT are 10.60 GB and do not
  // fit into the 8 GB of the target card, so the weight matrices of the GEMMs
  // are quantised on the host when the package is opened and the BF16 copy is
  // never uploaded to the device.
  bool int8_weights = false;
  struct QuantizedWeight {
    Buffer values;  // INT8 [N][K]
    Buffer scales;  // FP32 [N]
  };
  std::unordered_map<uint64_t, QuantizedWeight> int8_cache;
  // The byte offset of every tensor inside the compact BF16 buffer.  The
  // quantised tensors are not in it, so they keep the offset of the package.
  std::unordered_map<std::string, uint64_t> compact_offsets;

  // Streamed weights.  The INT8 weights of the feed forward layers are
  // 2.64 GB, which does not fit next to the activations on the 8 GB target.
  // They stay in the host memory and are uploaded into a small staging buffer
  // right before the GEMM that needs them; the executor submits every dispatch
  // on its own, so the upload is ordered before the GEMM.
  bool stream_weights = false;
  std::unordered_map<uint64_t, std::vector<int8_t>> stream_values;
  std::unordered_map<uint64_t, std::vector<float>> stream_scales;
  Buffer b_stream_values;  // INT8 staging buffer
  Buffer b_stream_scales;  // FP32 staging buffer

  // A tensor is the weight of a GEMM when it is a two dimensional matrix
  // whose name ends in ".weight" or ".weight_gemm".  The tables (the
  // modulation, the rotary embeddings and the output normalisation) have
  // other names and stay in BF16.
  static bool is_gemm_weight(const TensorInfo& info) {
    if (info.ndim != 2) return false;
    const std::string& name = info.name;
    const size_t n = name.size();
    if (n >= 7 && name.compare(n - 7, 7, ".weight") == 0) return true;
    if (n >= 12 && name.compare(n - 12, 12, ".weight_gemm") == 0) return true;
    return false;
  }

  // The feed forward weights of the DiT are the largest part of the model; on
  // the 8 GB target they are streamed instead of being resident.
  static bool is_streamed_weight(const TensorInfo& info) {
    if (info.ndim != 2) return false;
    return info.name.find(".ffn_in.weight") != std::string::npos ||
           info.name.find(".ffn_out.weight") != std::string::npos;
  }

  // Quantises the weight that the given view points at and returns the INT8
  // values and the per output channel scales.  The weights are prepared when
  // the package is opened, because a device upload cannot happen while a
  // command buffer is being recorded.
  bool quantize_weight(const Buffer& view, Buffer* values, Buffer* scales) {
    if (!int8_weights || view.handle == VK_NULL_HANDLE) return false;
    auto cached = int8_cache.find(view.offset);
    if (cached != int8_cache.end()) {
      *values = cached->second.values;
      *scales = cached->second.scales;
      return true;
    }
    // A streamed weight is uploaded into the staging buffer now.  The upload
    // submits and waits, so the data is on the device before the GEMM that
    // follows is submitted.
    auto host_values = stream_values.find(view.offset);
    if (host_values == stream_values.end()) return false;
    auto host_scales = stream_scales.find(view.offset);
    if (host_scales == stream_scales.end()) return false;
    if (!device.upload(b_stream_values, host_values->second.data(),
                       host_values->second.size())) {
      return false;
    }
    if (!device.upload(b_stream_scales, host_scales->second.data(),
                       host_scales->second.size() * sizeof(float))) {
      return false;
    }
    *values = b_stream_values;
    *scales = b_stream_scales;
    return true;
  }

  // Quantises one weight matrix and uploads it.
  void prepare_quantized(const TensorInfo& info) {
    if (info.ndim != 2) return;
    const size_t rows = static_cast<size_t>(info.dims[0]);
    const size_t cols = static_cast<size_t>(info.dims[1]);
    if (rows == 0 || cols == 0) return;
    std::vector<int8_t> host_values;
    std::vector<float> host_scales;
    quantize_bf16_per_row(pack.data(info), rows, cols, &host_values, &host_scales);
    const uint64_t offset = pack.offsetOf(pack.data(info));
    if (stream_weights && is_streamed_weight(info)) {
      // The weight stays in the host memory and is uploaded on demand.
      stream_values.emplace(offset, std::move(host_values));
      stream_scales.emplace(offset, std::move(host_scales));
      return;
    }
    QuantizedWeight q{};
    const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (!device.createBuffer(&q.values, host_values.size(), usage, false)) return;
    if (!device.createBuffer(&q.scales, host_scales.size() * sizeof(float), usage, false)) {
      return;
    }
    if (!device.upload(q.values, host_values.data(), host_values.size())) return;
    if (!device.upload(q.scales, host_scales.data(),
                       host_scales.size() * sizeof(float))) {
      return;
    }
    int8_cache.emplace(offset, q);
  }

  // The activations.
  Buffer b_lq_u8;       // LQ tensor, planar 8 bit
  Buffer b_rgb_in;      // the uploaded RGB frames, host visible
  Buffer b_recycle_f32;
  Buffer b_unsh;
  // The LQ streaming history lives in its own buffers: the FlashDecoder
  // borrows b_unsh and b_conv1 as scratch space and would otherwise wipe the
  // causal convolution state between two blocks.
  Buffer b_lq_hist_unsh;
  Buffer b_lq_hist_c1;
  Buffer b_hidden;
  Buffer b_hidden2;
  Buffer b_norm;
  Buffer b_qkv;
  Buffer b_q;
  Buffer b_k;
  Buffer b_v;
  Buffer b_attn;
  Buffer b_ffn;
  Buffer b_proj;
  Buffer b_latents;
  Buffer b_recycle;
  Buffer b_kv;
  Buffer b_cross;
  Buffer b_a;
  Buffer b_lqcond;
  Buffer b_conv1;
  Buffer b_conv2;
  Buffer b_fd;
  Buffer b_fd_cache;
  Buffer b_scratch;
  Buffer b_rgb;
  Buffer b_kvcache;
  Buffer b_vcache;

  // The control data of the self attention; host visible, written with memcpy.
  Buffer b_qpos;
  Buffer b_slots;
  Buffer b_positions;

  // A buffer of ones and a buffer of zeros, used by the device to device
  // copies and by the zero fill.
  Buffer b_helper;
  size_t helper_ones = 0;
  size_t helper_zeros = 0;

  std::vector<size_t> kv_offset;
  std::vector<int> kv_capacity;
  std::vector<std::map<int, int>> kv_slots;
  std::vector<int> kv_action;

  std::string error;
  std::string latent_dump;
  std::string hidden_dump;
  std::string lq_dump;
  int hidden_dump_layers = 4;
  int detail_layer = -1;
  bool profile_attention = false;
  bool profile_stages = false;
  double last_step_ms = 0.0;

  int fd_frame_index = 0;
  int fd_backbone_frames = 0;
  int fd_refine_frames = 0;
  int conv1_frames = 0;
  int conv1_outputs = 0;
  int conv2_frames = 0;
  int dit_frames = 0;

  // Host copies of the packed noise tensors: the upload must not use a device
  // pointer.
  const void* noise_host[6] = {nullptr};

  // The view of a packed tensor.  A tensor that the package does not hold
  // resolves to an empty buffer, which the kernels read as "no operand".
  Buffer weight(const std::string& name) {
    auto it = weight_views.find(name);
    if (it != weight_views.end()) return it->second;
    Buffer view{};
    const TensorInfo* info = pack.find(name);
    if (info != nullptr && b_weights.handle != VK_NULL_HANDLE) {
      uint64_t offset = pack.offsetOf(pack.data(*info));
      auto moved = compact_offsets.find(name);
      if (moved != compact_offsets.end()) offset = moved->second;
      view.handle = b_weights.handle;
      view.memory = b_weights.memory;
      view.size = info->bytes;
      view.offset = offset;
      view.owned = false;
    }
    weight_views.emplace(name, view);
    return view;
  }

  // A view of the ones and of the zeros.
  Buffer ones() const { return view_at(b_helper, 0); }
  Buffer zeros() const { return view_at(b_helper, helper_ones * 2); }

  // A device to device copy of `count` BF16 elements.  The Vulkan host layer
  // has no copy command, so the copy is the elementwise multiply with a
  // buffer of ones, which reproduces the source bit for bit.
  void copy_bf16(const Buffer& src, const Buffer& dst, int count) {
    if (count <= 0) return;
    misc.mul_kernel(src, ones(), dst, count);
  }

  // Writes `count` BF16 zeros.
  void zero_bf16(const Buffer& dst, int count) {
    if (count <= 0) return;
    misc.add_kernel(zeros(), zeros(), dst, count);
  }

  // RMSNorm over the last dimension; BF16 in, BF16 out.  The weight is
  // optional: an empty buffer switches the affine off.
  void rmsnorm_bf16(const Buffer& x, const Buffer& w, const Buffer& y, int M, int N,
                    float eps) {
    if (M <= 0 || N <= 0) return;
    const bool has_weight = w.handle != VK_NULL_HANDLE;
    RmsnormParams pc{M, N, eps, has_weight ? 1 : 0};
    device.bind(rmsnorm, 0, x);
    device.bind(rmsnorm, 1, has_weight ? w : x);
    device.bind(rmsnorm, 2, y);
    device.dispatch(rmsnorm, static_cast<uint32_t>(M), 1, 1, &pc, sizeof(pc));
  }
};

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

namespace {

// Writes a device buffer to a file.
//
// The pending dispatches are flushed first: a dispatch that was only recorded
// has not written the buffer yet, so the dump would capture stale data.  The
// dump hooks are diagnostic only, so the extra submission does not matter.
void dump_buffer(Impl& e, FILE* file, const Buffer& src, VkDeviceSize bytes) {
  if (file == nullptr || bytes == 0) return;
  std::string flush_error;
  if (!e.device.submitAndWait(&flush_error)) {
    e.error = flush_error;
    return;
  }
  std::vector<uint8_t> host(static_cast<size_t>(bytes));
  // The download offset is relative to the allocation, so a view needs its own
  // offset passed in.
  e.device.download(host.data(), src, bytes, src.offset);
  std::fwrite(host.data(), 1, static_cast<size_t>(bytes), file);
}

}  // namespace

Executor::Executor() : impl_(std::make_unique<Impl>()) {}
Executor::~Executor() { destroy(); }

bool Executor::init(const std::string& pack_path, std::string* error) {
  if (!impl_) impl_.reset(new Impl());
  Impl& e = *impl_;
  e.int8_weights = int8_weights;
  e.stream_weights = stream_weights;
  // A streamed weight is uploaded into the staging buffer right before the
  // GEMM that needs it, so every dispatch has to be submitted on its own.
  e.device.setSyncEveryDispatch(sync_dispatch || e.stream_weights);
  std::fprintf(stderr, "[vk] opening the pack %s\n", pack_path.c_str());
  std::fflush(stderr);
  if (!e.pack.open(pack_path, error)) return false;
  std::fprintf(stderr, "[vk] pack opened, %d layers, %d tokens per latent\n", e.layers,
               e.tokens_per_latent);
  std::fflush(stderr);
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

  if (!e.device.init(-1, error)) return false;
  std::fprintf(stderr, "[vk] device ready: %s\n", e.device.name().c_str());
  std::fflush(stderr);
  if (!e.gemm.init(e.device) || !e.norms.init(e.device) || !e.attn.init(e.device) ||
      !e.lq.init(e.device) || !e.misc.init(e.device)) {
    if (error) *error = "cannot create the Vulkan compute pipelines";
    return false;
  }
  std::fprintf(stderr, "[vk] pipelines created\n");
  std::fflush(stderr);
  {
    // The RMSNorm launcher lives in this file, so its pipeline is created
    // here as well.
    const SpirvModule* module = find_spirv("rmsnorm");
    if (module == nullptr) {
      if (error) *error = "the rmsnorm shader is missing from the SPIR-V registry";
      return false;
    }
    if (!e.device.createPipeline(&e.rmsnorm, module->code, module->words, 3,
                                 sizeof(RmsnormParams))) {
      if (error) *error = "cannot create the RMSNorm pipeline";
      return false;
    }
  }

  const int max_frames = std::max(e.prefix_latent, e.body_latent);
  const int max_tokens = max_frames * e.tokens_per_latent;
  // The LQ tensor and the RGB output hold one block; the CUDA backend sizes
  // them after the prefix, which is the larger of the two block sizes.
  const int max_rgb_frames = std::max(e.prefix_rgb, e.body_rgb);
  const int lq_tokens = e.latent_h * e.latent_w;  // the FlashDecoder token count
  const int lq_pixels = e.out_h * e.out_w;
  const int lq_per_frame = 3 * lq_pixels;

  // The allocations are tracked by name so that the executor can report where
  // the device memory goes; the 8 GB target needs that breakdown.
  std::vector<std::pair<std::string, VkDeviceSize>> allocation_log;
  auto alloc = [&](Buffer* buffer, VkDeviceSize bytes, const char* name,
                   bool host_visible = false) {
    if (bytes == 0) bytes = 4;
    if (!e.device.createBuffer(buffer, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                              host_visible)) {
      if (error) *error = "cannot allocate a Vulkan buffer";
      return false;
    }
    allocation_log.emplace_back(name, bytes);
    return true;
  };

  // The LQ tensor and its transposed copy.  The CUDA backend keeps the planar
  // 8 bit and the planar BF16 copy; the Vulkan unshuffle needs the channel
  // last 8 bit copy.
  if (!alloc(&e.b_lq_u8, (VkDeviceSize)max_rgb_frames * lq_per_frame, "b_lq_u8")) return false;
  if (!alloc(&e.b_recycle_f32,
             (VkDeviceSize)e.latent_channels * max_frames * e.latent_h * e.latent_w * 4, "b_recycle_f32")) {
    return false;
  }
  if (!alloc(&e.b_unsh, (VkDeviceSize)(e.prefix_rgb + 4) * lq_tokens * 768 * 2, "b_unsh")) return false;
  if (!alloc(&e.b_lq_hist_unsh, (VkDeviceSize)3 * lq_tokens * 768 * 2, "b_lq_hist_unsh")) return false;
  if (!alloc(&e.b_lq_hist_c1, (VkDeviceSize)3 * lq_tokens * 2048 * 2, "b_lq_hist_c1")) return false;
  if (!alloc(&e.b_hidden, (VkDeviceSize)max_tokens * e.hidden_dim * 2, "b_hidden")) return false;
  if (!alloc(&e.b_hidden2, (VkDeviceSize)max_tokens * e.hidden_dim * 2, "b_hidden2")) return false;
  if (!alloc(&e.b_norm, (VkDeviceSize)max_tokens * e.hidden_dim * 4, "b_norm")) return false;
  if (!alloc(&e.b_qkv, std::max((VkDeviceSize)max_tokens * 3 * e.hidden_dim * 2,
                                (VkDeviceSize)e.fd_temporal * lq_tokens * e.fd_dim * 2), "b_qkv")) {
    return false;
  }
  if (!alloc(&e.b_q, (VkDeviceSize)max_tokens * e.hidden_dim * 2, "b_q")) return false;
  if (!alloc(&e.b_k, (VkDeviceSize)max_tokens * e.hidden_dim * 2, "b_k")) return false;
  if (!alloc(&e.b_v, (VkDeviceSize)max_tokens * e.hidden_dim * 2, "b_v")) return false;
  if (!alloc(&e.b_attn, std::max((VkDeviceSize)max_tokens * e.hidden_dim * 2,
                                 (VkDeviceSize)e.fd_temporal * lq_tokens * e.fd_dim * 2), "b_attn")) {
    return false;
  }
  // The FlashDecoder keeps the gate and the up projection in one buffer, so
  // the DiT size is not always enough.
  if (!alloc(&e.b_ffn, std::max((VkDeviceSize)max_tokens * e.ffn_dim * 2,
                                (VkDeviceSize)2 * e.fd_temporal * lq_tokens * e.fd_hidden * 2), "b_ffn")) {
    return false;
  }
  if (!alloc(&e.b_proj, (VkDeviceSize)max_tokens * 192 * 2, "b_proj")) return false;
  if (!alloc(&e.b_latents,
             (VkDeviceSize)e.latent_channels * max_frames * e.latent_h * e.latent_w * 4, "b_latents")) {
    return false;
  }
  if (!alloc(&e.b_recycle, (VkDeviceSize)e.latent_channels * 2 * e.latent_h * e.latent_w * 2, "b_recycle")) {
    return false;
  }
  if (!alloc(&e.b_cross, std::max((VkDeviceSize)max_tokens * e.hidden_dim * 2,
                                   (VkDeviceSize)e.fd_temporal * lq_tokens * e.fd_dim * 2), "b_cross")) {
    return false;
  }
  if (!alloc(&e.b_a, (VkDeviceSize)1024 * 73728 * 2, "b_a")) return false;
  if (!alloc(&e.b_lqcond, std::max((VkDeviceSize)max_tokens * e.hidden_dim * 2,
                                   (VkDeviceSize)lq_tokens * e.fd_dim * 2), "b_lqcond")) {
    return false;
  }
  if (!alloc(&e.b_conv1, std::max((VkDeviceSize)(e.prefix_rgb / 2 + 4) * lq_tokens * 2048 * 2,
                                  (VkDeviceSize)e.fd_temporal * lq_tokens *
                                      std::max(e.fd_hidden, e.fd_dim) * 2), "b_conv1")) {
    return false;
  }
  if (!alloc(&e.b_conv2, std::max((VkDeviceSize)e.prefix_latent * e.tokens_per_latent * 3072 * 2,
                                  (VkDeviceSize)e.fd_temporal * lq_tokens *
                                      std::max(768, e.fd_dim) * 2), "b_conv2")) {
    return false;
  }
  if (!alloc(&e.b_scratch, std::max((VkDeviceSize)max_tokens * e.fd_dim * 8,
                                    (VkDeviceSize)max_tokens * e.hidden_dim) * 2, "b_scratch")) {
    return false;
  }
  if (!alloc(&e.b_rgb, (VkDeviceSize)max_rgb_frames * e.out_h * e.out_w * 3, "b_rgb")) return false;
  if (!alloc(&e.b_fd, std::max((VkDeviceSize)e.fd_temporal * e.latent_h * e.latent_w * e.fd_dim * 2 * 2,
                               (VkDeviceSize)e.fd_temporal * lq_tokens * 768 * 2), "b_fd")) {
    return false;
  }
  if (!alloc(&e.b_kvcache, (VkDeviceSize)e.fd_temporal * lq_tokens * e.fd_dim * 2, "b_kvcache")) return false;
  if (!alloc(&e.b_vcache, (VkDeviceSize)e.fd_temporal * lq_tokens * e.fd_dim * 2, "b_vcache")) return false;

  // The KV cache: the keys of a layer, then the values of a layer.
  const int32_t* caps = reinterpret_cast<const int32_t*>(pack_data(e.pack, "kv_capacity"));
  e.kv_capacity.resize(e.layers);
  e.kv_slots.resize(e.layers);
  size_t total = 0;
  for (int l = 0; l < e.layers; ++l) {
    e.kv_capacity[l] = caps ? caps[l] : 0;
    e.kv_offset.push_back(total);
    total += (size_t)e.kv_capacity[l] * e.tokens_per_latent * e.hidden_dim * 2 * 2;
  }
  if (!alloc(&e.b_kv, total > 0 ? total : 1, "b_kv")) return false;

  // The FlashDecoder key and value cache.
  const size_t fd_back =
      (size_t)e.fd_kv_groups * e.fd_window * e.latent_h * e.latent_w * e.fd_dim * 2;
  const size_t fd_ref = (size_t)e.fd_kv_groups * (e.fd_temporal * e.fd_window) *
                        e.latent_h * e.latent_w * e.fd_dim * 2;
  if (!alloc(&e.b_fd_cache, (fd_back + fd_ref) * 2, "b_fd_cache")) return false;

  // The control data of the self attention and the helper buffer of the
  // device to device copies.  All three are host visible and written with
  // memcpy, so that the block stays one submission.
  if (!alloc(&e.b_qpos, 64 * sizeof(int), "b_qpos", true)) return false;
  if (!alloc(&e.b_slots, 64 * sizeof(int), "b_slots", true)) return false;
  if (!alloc(&e.b_positions, 64 * sizeof(int), "b_positions", true)) return false;
  e.helper_ones = (size_t)3 * lq_tokens * 768;
  e.helper_zeros = (size_t)e.latent_channels * max_frames * lq_tokens;
  if (!alloc(&e.b_helper, (e.helper_ones + e.helper_zeros) * 2, "b_helper", true)) return false;
  {
    // The ones and the zeros of the helper buffer.
    std::vector<uint16_t> ones(e.helper_ones, 0x3f80);
    std::vector<uint16_t> zeros(e.helper_zeros, 0x0000);
    std::memcpy(e.b_helper.mapped, ones.data(), ones.size() * 2);
    std::memcpy(static_cast<uint8_t*>(e.b_helper.mapped) + e.helper_ones * 2, zeros.data(),
                zeros.size() * 2);
  }

  // The router actions of the layers.
  {
    const int32_t* acts = reinterpret_cast<const int32_t*>(pack_data(e.pack, "kv_action"));
    e.kv_action.resize(e.layers);
    for (int l = 0; l < e.layers; ++l) e.kv_action[l] = acts ? acts[l] : 0;
  }

  // The noise tensors of the six steps.
  for (int s = 0; s < 6; ++s) e.noise_host[s] = pack_data(e.pack, "noise" + std::to_string(s));

  // The whole weight payload goes to the device once; every tensor is then
  // addressed by its offset inside the packed data section.
  std::fprintf(stderr, "[vk] buffers allocated, uploading %.2f GB of weights\n",
               e.pack.dataSize() / (1024.0 * 1024.0 * 1024.0));
  std::fflush(stderr);
  // The 8 GB target needs the breakdown of the device memory, so every
  // allocation is reported with its size.
  auto print_memory_report = [&]() {
    std::vector<std::pair<std::string, VkDeviceSize>> sorted = allocation_log;
    std::sort(sorted.begin(), sorted.end(),
              [](const std::pair<std::string, VkDeviceSize>& a,
                 const std::pair<std::string, VkDeviceSize>& b) { return a.second > b.second; });
    std::fprintf(stderr, "[vk] device memory by buffer (MiB):\n");
    for (const auto& entry : sorted) {
      std::fprintf(stderr, "[vk]   %-24s %9.2f\n", entry.first.c_str(),
                   entry.second / (1024.0 * 1024.0));
    }
    double total = 0.0;
    for (const auto& entry : allocation_log) total += entry.second;
    std::fprintf(stderr, "[vk]   %-24s %9.2f\n", "TOTAL", total / (1024.0 * 1024.0));
    std::fflush(stderr);
  };
  if (e.int8_weights) {
    // Only the tensors that are not the weight of a GEMM are copied to the
    // device in BF16; the GEMM weights are quantised to INT8 when they are
    // used, so the 10.60 GB of BF16 weights never reach the video memory.
    std::vector<uint8_t> compact;
    std::vector<const TensorInfo*> keep;
    for (const auto& entry : e.pack.tensors()) {
      if (Impl::is_gemm_weight(entry.second)) continue;
      // The raw five dimensional convolution weights are kept in the package
      // for reference, but the executor only uses their "_weight_gemm"
      // counterpart, so they stay out of the device copy (326 MB).
      if (entry.second.ndim == 5 &&
          e.pack.find(entry.second.name + "_gemm") != nullptr) {
        continue;
      }
      keep.push_back(&entry.second);
    }
    std::fprintf(stderr, "[vk]   %zu tensors are not GEMM weights\n", keep.size());
    std::fflush(stderr);
    for (const TensorInfo* info : keep) {
      e.compact_offsets.emplace(info->name, compact.size());
      const uint8_t* src = static_cast<const uint8_t*>(e.pack.data(*info));
      if (info->bytes > (8u << 20)) {
        std::fprintf(stderr, "[vk]   copy %-40s %llu bytes at %llu\n", info->name.c_str(),
                     static_cast<unsigned long long>(info->bytes),
                     static_cast<unsigned long long>(e.pack.offsetOf(src)));
        std::fflush(stderr);
      }
      compact.insert(compact.end(), src, src + info->bytes);
    }
    std::fprintf(stderr, "[vk]   compact buffer = %.2f MB\n",
                 compact.size() / (1024.0 * 1024.0));
    std::fflush(stderr);
    // The GEMM weights are quantised now, before any command buffer is
    // recorded: a device upload is a submission and cannot happen in the
    // middle of a recording.
    size_t quantised = 0;
    for (const auto& entry : e.pack.tensors()) {
      if (!Impl::is_gemm_weight(entry.second)) continue;
      e.prepare_quantized(entry.second);
      ++quantised;
    }
    std::fprintf(stderr, "[vk]   %zu GEMM weights quantised to INT8\n", quantised);
    std::fflush(stderr);
    if (e.stream_weights) {
      // The staging buffers hold the largest streamed weight and its scales.
      size_t max_values = 0;
      size_t max_scales = 0;
      for (const auto& entry : e.stream_values) {
        max_values = std::max(max_values, entry.second.size());
      }
      for (const auto& entry : e.stream_scales) {
        max_scales = std::max(max_scales, entry.second.size() * sizeof(float));
      }
      size_t host_bytes = 0;
      for (const auto& entry : e.stream_values) host_bytes += entry.second.size();
      std::fprintf(stderr,
                   "[vk]   %zu weights streamed from the host (%.2f MB), staging buffer %.2f MB\n",
                   e.stream_values.size(), host_bytes / (1024.0 * 1024.0),
                   max_values / (1024.0 * 1024.0));
      std::fflush(stderr);
      const VkBufferUsageFlags usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
      if (!e.device.createBuffer(&e.b_stream_values, max_values, usage, false)) {
        if (error) *error = "cannot allocate the streaming buffer";
        return false;
      }
      if (!e.device.createBuffer(&e.b_stream_scales, max_scales, usage, false)) {
        if (error) *error = "cannot allocate the streaming scale buffer";
        return false;
      }
    }
    std::fprintf(stderr, "[vk] device local memory in use: %.2f GiB of %.2f GiB\n",
                 e.device.usedDeviceLocalBytes() / (1024.0 * 1024.0 * 1024.0),
                 e.device.deviceLocalMemory() / (1024.0 * 1024.0 * 1024.0));
    std::fflush(stderr);
    if (!alloc(&e.b_weights, compact.size() ? compact.size() : 4, "b_weights")) return false;
    if (!compact.empty() &&
        !e.device.upload(e.b_weights, compact.data(), compact.size())) {
      if (error) *error = "cannot upload the weight package";
      return false;
    }
    std::fprintf(stderr, "[vk] %.2f MB of BF16 weights kept, the GEMM weights are INT8\n",
                 compact.size() / (1024.0 * 1024.0));
    std::fflush(stderr);
    e.gemm.int8_provider = [&e](const Buffer& view, Buffer* values, Buffer* scales) {
      return e.quantize_weight(view, values, scales);
    };
    print_memory_report();
    return true;
  }
  if (!alloc(&e.b_weights, e.pack.dataSize(), "b_weights")) return false;
  {
    const uint8_t* source = e.pack.base() + e.pack.dataBytes();
    const size_t bytes = e.pack.dataSize();
    for (size_t offset = 0; offset < bytes; offset += kWeightChunk) {
      const size_t chunk = std::min(kWeightChunk, bytes - offset);
      if (!e.device.upload(e.b_weights, source + offset, chunk, offset)) {
        if (error) *error = "cannot upload the weight package";
        return false;
      }
    }
  }
  std::fprintf(stderr, "[vk] weights uploaded\n");
  std::fflush(stderr);
  print_memory_report();
  std::fprintf(stderr, "[vk] device local memory in use: %.2f GiB of %.2f GiB\n",
               e.device.usedDeviceLocalBytes() / (1024.0 * 1024.0 * 1024.0),
               e.device.deviceLocalMemory() / (1024.0 * 1024.0 * 1024.0));
  std::fflush(stderr);
  return true;
}

void Executor::set_latent_dump(const std::string& directory) {
  if (impl_) impl_->latent_dump = directory;
}

void Executor::set_profile_attention(bool enabled) {
  if (!impl_) return;
  impl_->profile_attention = enabled;
  if (enabled) {
    std::fprintf(stderr,
                 "[vulkan] the per layer attention timer needs a timestamp hook in the "
                 "device layer, which is not available yet\n");
  }
}

void Executor::set_profile_stages(bool enabled) {
  if (!impl_) return;
  impl_->profile_stages = enabled;
  if (enabled) {
    std::fprintf(stderr,
                 "[vulkan] the stage profiler needs a timestamp hook in the device layer, "
                 "which is not available yet\n");
  }
}

void Executor::set_detail_layer(int layer) {
  if (impl_) impl_->detail_layer = layer;
}

void Executor::set_hidden_dump(const std::string& directory, int layers) {
  if (!impl_) return;
  impl_->hidden_dump = directory;
  impl_->hidden_dump_layers = layers;
}

void Executor::set_lq_dump(const std::string& directory) {
  if (impl_) impl_->lq_dump = directory;
}

void Executor::destroy() {
  if (!impl_) return;
  Impl& e = *impl_;
  const Buffer* buffers[] = {
      &e.b_weights,   &e.b_lq_u8,
      &e.b_rgb_in,    &e.b_recycle_f32, &e.b_unsh,    &e.b_lq_hist_unsh, &e.b_lq_hist_c1,
      &e.b_hidden,    &e.b_hidden2,    &e.b_norm,    &e.b_qkv,       &e.b_q,
      &e.b_k,         &e.b_v,          &e.b_attn,    &e.b_ffn,       &e.b_proj,
      &e.b_latents,   &e.b_recycle,    &e.b_kv,      &e.b_cross,     &e.b_a,
      &e.b_lqcond,    &e.b_conv1,      &e.b_conv2,   &e.b_fd,        &e.b_fd_cache,
      &e.b_scratch,   &e.b_rgb,        &e.b_kvcache, &e.b_vcache,    &e.b_qpos,
      &e.b_slots,    &e.b_positions,   &e.b_helper,
      &e.b_stream_values, &e.b_stream_scales};
  for (const Buffer* buffer : buffers) {
    if (buffer->owned) e.device.destroyBuffer(const_cast<Buffer*>(buffer));
  }
  e.gemm.destroy();
  e.norms.destroy();
  e.attn.destroy();
  e.lq.destroy();
  e.misc.destroy();
  e.device.destroyPipeline(&e.rmsnorm);
  e.device.destroy();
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

bool Executor::run(const uint8_t* frames_in, int T, int H, int W, uint8_t* frames_out,
                    bool reset_state) {
  Impl& e = *impl_;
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
  const int lq_tokens = e.latent_h * e.latent_w;
  const int lq_per_frame = 3 * upscaled;

  int block_start = 0;
  int step = 0;
  while (block_start < T) {
    const bool prefix = block_start == 0;
    const int rgb_frames = prefix ? e.prefix_rgb : e.body_rgb;
    const int valid = std::min(rgb_frames, T - block_start);
    const int latent_frames = prefix ? e.prefix_latent : e.body_latent;
    std::fprintf(stderr, "[vk] block %d start (prefix=%d frames=%d latent=%d tokens=%d)\n",
                 step, prefix ? 1 : 0, valid, latent_frames,
                 latent_frames * tokens_per_latent);
    std::fflush(stderr);

    // --- the RGB frames of the block -------------------------------------
    // The frames are host visible, so the upload is a memcpy and the block
    // stays one submission.
    const size_t rgb_bytes = (size_t)valid * H * W * 3;
    if (e.b_rgb_in.size < rgb_bytes) {
      e.device.destroyBuffer(&e.b_rgb_in);
      if (!e.device.createBuffer(&e.b_rgb_in, rgb_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                 true)) {
        e.error = "cannot allocate the RGB input buffer";
        return false;
      }
    }
    std::memcpy(e.b_rgb_in.mapped, frames_in + (size_t)block_start * H * W * 3, rgb_bytes);

    if (!e.device.beginRecording()) {
      e.error = "cannot start the command buffer";
      return false;
    }

    // --- prepare the upscaled LQ block (bilinear, OpenCV compatible) ------
    // 1. the bilinear upscale into the planar 8 bit tensor,
    e.misc.rgb_to_lq_kernel(e.b_rgb_in, e.b_lq_u8, valid, H, W, e.out_h, e.out_w,
                            (float)H / e.out_h);
    // 2. the unshuffle reads the planar 8 bit tensor and folds in the
    // [-1, 1] normalisation, exactly like the CUDA chain (rgb_to_lq,
    // norm_u8_to_bf16, unshuffle) does.

    {
      std::string split_error;
      if (!e.device.submitAndWait(&split_error)) {
        e.error = "lq projection: " + split_error;
        return false;
      }
    }
    std::fprintf(stderr, "[vk]   lq stage A submitted\n");
    std::fflush(stderr);
    // --- DiT step ---------------------------------------------------------
    const int tokens = latent_frames * tokens_per_latent;
    auto dump_input = [&](const char* tag, const Buffer& src, int count) {
      if (e.hidden_dump.empty()) return;
      char name[512];
      std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.hidden_dump.c_str(), tag, step);
      FILE* f = std::fopen(name, "wb");
      if (!f) return;
      dump_buffer(e, f, src, sizeof(uint16_t) * (size_t)count);
      std::fclose(f);
    };
    // 1. patch embedding of the noise
    {
      const size_t noise_bytes = (size_t)e.latent_channels * latent_frames * e.latent_h *
                                 e.latent_w * 4;
      if (!e.device.upload(e.b_latents, e.noise_host[step], noise_bytes)) {
        e.error = "cannot upload the noise tensor";
        return false;
      }
      const int total = tokens * 4 * e.latent_channels;
      e.misc.patch_im2col_kernel(e.b_latents, e.b_a, e.latent_channels, e.latent_h, e.latent_w,
                                 e.tokens_per_latent, tokens, e.token_h, e.token_w, 0,
                                 latent_frames);
      e.gemm.gemm_nt(e.b_a, e.weight("dit.patch_emb.weight_gemm"),
                     e.weight("dit.patch_emb.bias"), e.b_hidden, tokens, hidden_dim,
                     4 * e.latent_channels, GemmOut::BF16, GemmAct::NONE);
    }
    {
      const int ncount = latent_frames * e.latent_channels * e.latent_h * e.latent_w;
      char name[512];
      std::snprintf(name, sizeof(name), "%s/noise_uploaded_step0.bin", e.hidden_dump.c_str());
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_buffer(e, f, e.b_latents, sizeof(float) * (size_t)ncount);
        std::fclose(f);
      }
    }
    dump_input("patch_hidden", e.b_hidden, tokens * hidden_dim);
    // 2. LQ conditioning
    lq_project(e, valid, rgb_frames, block_start, latent_frames, tokens);
    std::fprintf(stderr, "[vk]   lq projection done\n");
    std::fflush(stderr);
    {
      std::string split_error;
      if (!e.device.submitAndWait(&split_error)) {
        e.error = "lq projection: " + split_error;
        return false;
      }
    }
    std::fprintf(stderr, "[vk]   lq projection submitted\n");
    std::fflush(stderr);
    dump_input("lqcond", e.b_lqcond, tokens * hidden_dim);
    {
      const int count = tokens * hidden_dim;
      e.misc.add_kernel(e.b_hidden, e.b_lqcond, e.b_hidden, count);
    }
    if (step == 0) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_after_lq_step%d.bin", e.hidden_dump.c_str(),
                    step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_buffer(e, f, e.b_hidden, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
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
        e.misc.bf16_to_f32_kernel(e.b_recycle, e.b_recycle_f32, rc_count);
      } else {
        e.zero_bf16(e.b_recycle_f32, rc_count);
      }
      {
        const int rc_total = rc_tokens * 4 * e.latent_channels;
        e.misc.patch_im2col_kernel(e.b_recycle_f32, e.b_a, e.latent_channels, e.latent_h,
                                   e.latent_w, e.tokens_per_latent, rc_tokens, e.token_h,
                                   e.token_w, 0, rc_frames);
        e.gemm.gemm_nt(e.b_a, e.weight("dit.patch_emb.weight_gemm"),
                       e.weight("dit.patch_emb.bias"), e.b_hidden2, rc_tokens, hidden_dim,
                       4 * e.latent_channels, GemmOut::BF16, GemmAct::NONE);
      }
      if (step == 0) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_recycle_patch_step%d.bin",
                      e.hidden_dump.c_str(), step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_buffer(e, f, e.b_hidden2, sizeof(uint16_t) * (size_t)rc_tokens * hidden_dim);
          std::fclose(f);
        }
      }
      // The sr_proj projection must not use its input as the output: the GEMM
      // streams the A matrix through shared memory while the epilogue writes C.
      e.gemm.gemm_nt(e.b_hidden2, e.weight("dit.sr_proj.weight"), e.weight("dit.sr_proj.bias"),
                     e.b_q, rc_tokens, hidden_dim, hidden_dim, GemmOut::BF16, GemmAct::NONE);
      if (step == 0) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_recycle_sr_step%d.bin", e.hidden_dump.c_str(),
                      step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_buffer(e, f, e.b_q, sizeof(uint16_t) * (size_t)rc_tokens * hidden_dim);
          std::fclose(f);
        }
      }
      e.misc.add_kernel(e.b_hidden, e.b_q, e.b_hidden, rc_tokens * hidden_dim);
    }
    // 4. transformer blocks
    dit_blocks(e, step, latent_frames, tokens);
    std::fprintf(stderr, "[vk]   dit blocks done\n");
    std::fflush(stderr);
    {
      std::string split_error;
      if (!e.device.submitAndWait(&split_error)) {
        e.error = "dit blocks: " + split_error;
        return false;
      }
    }
    std::fprintf(stderr, "[vk]   dit blocks submitted\n");
    std::fflush(stderr);
    // 5. output projection
    {
      const int count = tokens * hidden_dim;
      e.norms.layernorm_fp32(e.b_hidden, Buffer{}, Buffer{}, e.b_norm, tokens, hidden_dim, e.eps);
      // The pack stores (scale_shift_table + temb) as [shift; scale]; the
      // reference applies norm * (1 + scale) + shift.
      const Buffer table = e.weight("dit.out_scale_shift");
      e.norms.scale_shift_out_bf16(e.b_norm, view_at(table, (VkDeviceSize)hidden_dim * 2),
                                   table, e.b_hidden, tokens, hidden_dim);
      e.gemm.gemm_nt(e.b_hidden, e.weight("dit.proj_out.weight"), e.weight("dit.proj_out.bias"),
                     e.b_proj, tokens, 192, hidden_dim, GemmOut::BF16, GemmAct::NONE);
      const int total = latent_frames * e.latent_channels * e.latent_h * e.latent_w;
      e.misc.final_kernel(e.b_latents, e.b_proj, e.b_latents, latent_frames, e.latent_channels,
                          e.latent_h, e.latent_w, e.token_h, e.token_w, 192);
      if (!e.latent_dump.empty()) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/latent_%02d.raw", e.latent_dump.c_str(), step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_buffer(e, f, e.b_latents, sizeof(float) * (size_t)total);
          std::fclose(f);
        }
      }
      const int keep = e.body_latent;
      e.misc.recycle_kernel(e.b_latents, e.b_recycle, latent_frames, keep, e.latent_channels,
                            e.latent_h, e.latent_w);
    }

    // --- FlashDecoder -----------------------------------------------------
    int rgb_offset = 0;
    int lr_offset = 0;
    for (int f = 0; f < latent_frames; ++f) {
      const int take = (step == 0 && f == 0) ? 1 : 4;
      std::fprintf(stderr, "[vk]   fd frame %d/%d\n", f, latent_frames);
      std::fflush(stderr);
      fd_step(e, f, latent_frames, take, lr_offset, rgb_offset, block_start, valid);
      rgb_offset += take;
      lr_offset += take;
    }

    // --- the block is done: one submission, then the frames come back ------
    {
      const auto started = std::chrono::steady_clock::now();
      std::string submit_error;
      if (!e.device.submitAndWait(&submit_error)) {
        e.error = submit_error;
        return false;
      }
      const size_t out_bytes = (size_t)rgb_offset * e.out_h * e.out_w * 3;
      e.device.download(frames_out + (size_t)block_start * e.out_h * e.out_w * 3, e.b_rgb,
                        out_bytes);
      e.last_step_ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started)
              .count();
    }
    block_start += valid;
    ++step;
  }
  return true;
}

// --- LQ conditioning projection --------------------------------------------
void Executor::lq_project(Impl& e, int valid, int rgb_frames, int block_start,
                          int latent_frames, int tokens) {
  const int gy = e.latent_h, gx = e.latent_w;
  // Diagnostic dump of the LQ intermediates for the first block.
  auto dump_lq = [&](const char* tag, const Buffer& src, size_t bytes) {
    if (e.lq_dump.empty()) return;
    char name[512];
    std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.lq_dump.c_str(), tag, e.dit_frames);
    FILE* f = std::fopen(name, "wb");
    if (!f) return;
    dump_buffer(e, f, src, bytes);
    std::fclose(f);
  };
  // --- unshuffle the current block into the buffer (history first) ---------
  const int seen1 = e.conv1_frames;
  const int base1 = std::max(0, seen1 - 3);
  const int off1 = seen1 - base1;  // 0 for the prefix, 3 afterwards
  e.lq.lq_unshuffle(e.b_lq_u8,
                    view_at(e.b_unsh, (VkDeviceSize)off1 * gy * gx * 768 * 2), valid, e.out_h,
                    e.out_w);
  {
    // The unshuffle is separated from the convolution by a submission.  The LQ
    // path reads the streaming history and writes it back with a copy, and
    // without the synchronisation the driver intermittently loses the device
    // (VK_ERROR_DEVICE_LOST) on the first convolution.
    std::string split_error;
    if (!e.device.submitAndWait(&split_error)) {
      e.error = "lq unshuffle: " + split_error;
      return;
    }
  }
  if (off1 != 0) {
    // Restore the three input frames the previous block left behind.  They live
    // in a dedicated buffer because the FlashDecoder borrows b_unsh.
    e.copy_bf16(e.b_lq_hist_unsh, e.b_unsh, 3 * gy * gx * 768);
  }
  // --- convolution 1 -------------------------------------------------------
  const int next1 = ((seen1 + 1) / 2) * 2;
  const int last1 = ((seen1 + valid - 1) / 2) * 2;
  const int t1 = 1 + (last1 - next1) / 2;
  const int K1 = 4 * 9 * 768;
  const int rows1 = t1 * gy * gx;
  const int chunk = 512;
  for (int r0 = 0; r0 < rows1; r0 += chunk) {
    const int n = std::min(chunk, rows1 - r0);
    e.lq.lq_im2col_rgb(e.b_unsh, e.b_a, n, K1, gx, gy, 768, 4, next1 - 3, base1, 2, 1, 1, r0);
    if (r0 == 0) {
      dump_lq("lq_im2col_row0", e.b_a, (size_t)K1 * 2);
    }
    e.gemm.gemm_nt(e.b_a, e.weight("dit.lq.conv1.weight_gemm"), e.weight("dit.lq.conv1.bias"),
                   view_at(e.b_conv1,
                           (VkDeviceSize)(off1 * gy * gx * 2048 + r0 * 2048) * 2),
                   n, 2048, K1, GemmOut::BF16, GemmAct::NONE);
    if (r0 == 0) {
      dump_lq("lq_conv1_raw_f0",
              view_at(e.b_conv1, (VkDeviceSize)(off1 * gy * gx * 2048 + r0 * 2048) * 2),
              (size_t)n * 2048 * 2);
    }
  }
  e.lq.lq_channel_norm_silu(
      view_at(e.b_conv1, (VkDeviceSize)off1 * gy * gx * 2048 * 2), e.weight("dit.lq.norm1.weight"),
      rows1, 2048, 1e-6f);
  {
    std::string split_error;
    if (!e.device.submitAndWait(&split_error)) {
      e.error = "lq convolution 1: " + split_error;
      return;
    }
  }
  std::fprintf(stderr, "[vk]   lq stage B submitted\n");
  std::fflush(stderr);
  {
    // The reference refreshes the streaming history only after the convolution
    // consumed it, so the copy has to happen here and not before the kernel.
    // The prefix block must refresh as well: the next chunk needs the last
    // three input frames, not the first three.
    e.copy_bf16(view_at(e.b_unsh, (VkDeviceSize)(off1 + valid - 3) * gy * gx * 768 * 2),
                e.b_lq_hist_unsh, 3 * gy * gx * 768);
  }
  dump_lq("lq_unsh_f0", view_at(e.b_unsh, (VkDeviceSize)off1 * gy * gx * 768 * 2),
          (size_t)valid * gy * gx * 768 * 2);
  dump_lq("lq_norm1_weight", e.weight("dit.lq.norm1.weight"), (size_t)2048 * 2);
  dump_lq("lq_conv1_f0", view_at(e.b_conv1, (VkDeviceSize)off1 * gy * gx * 2048 * 2),
          (size_t)t1 * gy * gx * 2048 * 2);
  // --- convolution 2 -------------------------------------------------------
  const int seen2 = e.conv1_outputs;   // convolution-1 frames already produced
  const int base2 = std::max(0, seen2 - 3);
  if (base2 != 0) {
    // Restore the three convolution-1 frames the previous block produced.
    e.copy_bf16(e.b_lq_hist_c1, e.b_conv1, 3 * gy * gx * 2048);
  }
  dump_lq("lq_conv1_hist", e.b_conv1, (size_t)3 * gy * gx * 2048 * 2);
  const int next2 = ((seen2 + 1) / 2) * 2;
  const int last2 = ((seen2 + t1 - 1) / 2) * 2;
  const int t2 = 1 + (last2 - next2) / 2;
  const int K2 = 4 * 9 * 2048;
  const int rows2 = t2 * e.token_h * e.token_w;
  for (int r0 = 0; r0 < rows2; r0 += chunk) {
    const int n = std::min(chunk, rows2 - r0);
    // Convolution 2 runs on the 1/16 grid and emits the 1/32 token grid, so the
    // output grid (token_w x token_h) differs from the source grid.
    e.lq.lq_im2col_tokens(e.b_conv1, e.b_a, n, K2, e.token_w, e.token_h, gx, gy, 2048, 4,
                          next2 - 3, base2, 2, 2, 2, r0);
    e.gemm.gemm_nt(e.b_a, e.weight("dit.lq.conv2.weight_gemm"), e.weight("dit.lq.conv2.bias"),
                   view_at(e.b_conv2, (VkDeviceSize)r0 * 3072 * 2), n, 3072, K2, GemmOut::BF16,
                   GemmAct::NONE);
    if (r0 == 0) {
      dump_lq("lq_conv2_raw_f0", view_at(e.b_conv2, (VkDeviceSize)r0 * 3072 * 2),
              (size_t)n * 3072 * 2);
    }
  }
  e.lq.lq_channel_norm_silu(e.b_conv2, e.weight("dit.lq.norm2.weight"), rows2, 3072, 1e-6f);
  dump_lq("lq_conv2_f0", e.b_conv2, (size_t)t2 * e.token_h * e.token_w * 3072 * 2);
  {
    // The convolution-1 output becomes the history of the next convolution-2
    // call; the reference refreshes it only after the convolution consumed it.
    // The prefix block must refresh as well, otherwise the first body chunk
    // would attend to the three oldest convolution-1 frames.
    e.copy_bf16(view_at(e.b_conv1, (VkDeviceSize)(off1 + t1 - 3) * gy * gx * 2048 * 2),
                e.b_lq_hist_c1, 3 * gy * gx * 2048);
  }
  e.gemm.gemm_nt(e.b_conv2, e.weight("dit.lq.out_proj.weight"), e.weight("dit.lq.out_proj.bias"),
                 e.b_lqcond, rows2, 3072, 3072, GemmOut::BF16, GemmAct::NONE);
  e.conv1_frames += valid;
  e.conv1_outputs += t1;
  e.conv2_frames += t2;
  (void)rgb_frames;
  (void)block_start;
  (void)latent_frames;
  (void)tokens;
}

// --- transformer blocks -----------------------------------------------------
void Executor::dit_blocks(Impl& e, int step, int latent_frames, int tokens) {
  const int hidden_dim = e.hidden_dim;
  const int tokens_per_latent = e.tokens_per_latent;
  // rolling RoPE origin
  const int origin = std::max(0, e.dit_frames + latent_frames - 22);
  std::vector<int> qpos(latent_frames);
  for (int i = 0; i < latent_frames; ++i) qpos[i] = e.dit_frames - origin + i;
  // The query positions are host visible, so the upload is a memcpy and the
  // block stays one submission.
  std::memcpy(e.b_qpos.mapped, qpos.data(), qpos.size() * sizeof(int));

  // Optional hidden-state dump (first step only) for layer wise bisection.
  auto dump_hidden = [&](const char* tag) {
    if (e.hidden_dump.empty()) return;
    char name[512];
    std::snprintf(name, sizeof(name), "%s/%s_step%d.bin", e.hidden_dump.c_str(), tag, step);
    FILE* f = std::fopen(name, "wb");
    if (!f) return;
    dump_buffer(e, f, e.b_hidden, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
    std::fclose(f);
  };

  // Per layer KV bookkeeping.
  std::vector<int> candidates;
  dump_hidden("hidden_in");
  for (int l = 0; l < e.layers; ++l) {
    const Buffer mod = e.weight("L" + std::to_string(l) + ".modulation");
    const VkDeviceSize chunk = 3072 * sizeof(float);
    const Buffer shift = mod;
    const Buffer scale = view_at(mod, chunk);
    const Buffer gate = view_at(mod, 2 * chunk);
    const Buffer cshift = view_at(mod, 3 * chunk);
    const Buffer cscale = view_at(mod, 4 * chunk);
    const Buffer cgate = view_at(mod, 5 * chunk);

    // 1. normalisation + modulation
    e.norms.layernorm_fp32(e.b_hidden, Buffer{}, Buffer{}, e.b_norm, tokens, hidden_dim, e.eps);
    e.norms.scale_shift_bf16(e.b_norm, scale, shift, e.b_hidden2, tokens, hidden_dim);
    // 2. fused QKV projection
    e.gemm.gemm_nt(e.b_hidden2, e.weight("L" + std::to_string(l) + ".qkv.weight"),
                   e.weight("L" + std::to_string(l) + ".qkv.bias"), e.b_qkv, tokens,
                   3 * hidden_dim, hidden_dim, GemmOut::BF16, GemmAct::NONE);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_norm0", "dit_qkv0"};
      const Buffer srcs[2] = {e.b_hidden2, e.b_qkv};
      const size_t counts[2] = {(size_t)tokens * hidden_dim, (size_t)tokens * 3 * hidden_dim};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_buffer(e, f, srcs[t], sizeof(uint16_t) * counts[t]);
        std::fclose(f);
      }
    }
    // 3. split, QK norm, spatial rotary
    e.norms.split_rope_qkv(e.b_qkv, e.weight("L" + std::to_string(l) + ".norm_q.weight"),
                           e.weight("L" + std::to_string(l) + ".norm_k.weight"),
                           e.weight("rope.spatial_cos"), e.weight("rope.spatial_sin"), e.b_q,
                           e.b_k, e.b_v, tokens, e.heads, e.head_dim, tokens_per_latent, e.eps);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_q0", "dit_k0"};
      const Buffer srcs[2] = {e.b_q, e.b_k};
      const size_t counts[2] = {(size_t)tokens * hidden_dim, (size_t)tokens * hidden_dim};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_buffer(e, f, srcs[t], sizeof(uint16_t) * counts[t]);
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
      std::memcpy(e.b_slots.mapped, slots.data(), slots.size() * sizeof(int));
      std::memcpy(e.b_positions.mapped, positions.data(), positions.size() * sizeof(int));
      const Buffer base = view_at(e.b_kv, e.kv_offset[l]);
      const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
      e.attn.attn_dit_local(e.b_q, e.b_k, e.b_v, base,
                            view_at(base, (size_t)e.kv_capacity[l] * plane), e.b_slots,
                            e.b_positions, e.b_qpos, e.weight("rope.temporal_cos"),
                            e.weight("rope.temporal_sin"), e.b_attn, latent_frames, e.token_h,
                            e.token_w, e.heads, e.head_dim, e.window_h, e.window_w,
                            e.kv_capacity[l], tokens_per_latent, e.rope_pairs);
      if (l == e.detail_layer && !e.hidden_dump.empty()) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/dit_attn_layer%d_step%d.bin",
                      e.hidden_dump.c_str(), l, step);
        FILE* f = std::fopen(name, "wb");
        if (f) {
          dump_buffer(e, f, e.b_attn, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
          std::fclose(f);
        }
      }
      if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
        // The cross attention reuses b_attn, so the self attention output is
        // copied into the scratch buffer right after the attention kernel.
        e.copy_bf16(e.b_attn, e.b_scratch, tokens * hidden_dim);
      }
    }
    // 5. output projection + gated residual
    e.gemm.gemm_nt(e.b_attn, e.weight("L" + std::to_string(l) + ".attn1_out.weight"),
                   e.weight("L" + std::to_string(l) + ".attn1_out.bias"), e.b_hidden2, tokens,
                   hidden_dim, hidden_dim, GemmOut::BF16, GemmAct::NONE);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_attnout0_step%d.bin", e.hidden_dump.c_str(),
                    step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_buffer(e, f, e.b_hidden2, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
        std::fclose(f);
      }
    }
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      // The cross attention reuses b_attn, so the self attention output was
      // copied into a scratch buffer right after the attention kernel.
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_attn0_step%d.bin", e.hidden_dump.c_str(), step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_buffer(e, f, e.b_scratch, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
        std::fclose(f);
      }
    }
    e.norms.residual_gate_bf16(e.b_hidden, e.b_hidden2, gate, e.b_hidden, tokens, hidden_dim);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      char name[512];
      std::snprintf(name, sizeof(name), "%s/dit_blk0_mid_step%d.bin", e.hidden_dump.c_str(),
                    step);
      FILE* f = std::fopen(name, "wb");
      if (f) {
        dump_buffer(e, f, e.b_hidden, sizeof(uint16_t) * (size_t)tokens * hidden_dim);
        std::fclose(f);
      }
    }
    // 6. cross attention
    e.norms.layernorm_fp32(e.b_hidden, e.weight("L" + std::to_string(l) + ".norm2.weight"),
                           e.weight("L" + std::to_string(l) + ".norm2.bias"), e.b_norm, tokens,
                           hidden_dim, e.eps);
    const int ncount = tokens * hidden_dim;
    e.misc.cast_f32_bf16_kernel(e.b_norm, e.b_hidden2, ncount);
    e.gemm.gemm_nt(e.b_hidden2, e.weight("L" + std::to_string(l) + ".cross_q.weight"),
                   e.weight("L" + std::to_string(l) + ".cross_q.bias"), e.b_cross, tokens,
                   hidden_dim, hidden_dim, GemmOut::BF16, GemmAct::NONE);
    e.rmsnorm_bf16(e.b_cross, e.weight("L" + std::to_string(l) + ".cross_norm_q.weight"),
                   e.b_cross, tokens, hidden_dim, e.eps);
    e.attn.attn_dense(e.b_cross, e.weight("L" + std::to_string(l) + ".cross_k"),
                      e.weight("L" + std::to_string(l) + ".cross_v"), e.b_attn, tokens, 512,
                      e.heads, e.head_dim);
    if (step == 0 && l == 0 && !e.hidden_dump.empty()) {
      const char* tags[2] = {"dit_scratch0", "dit_attn_after_cross"};
      const Buffer srcs[2] = {e.b_scratch, e.b_attn};
      for (int t = 0; t < 2; ++t) {
        char name[512];
        std::snprintf(name, sizeof(name), "%s/%s.bin", e.hidden_dump.c_str(), tags[t]);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_buffer(e, f, srcs[t], sizeof(uint16_t) * (size_t)tokens * hidden_dim);
        std::fclose(f);
      }
    }
    e.gemm.gemm_nt(e.b_attn, e.weight("L" + std::to_string(l) + ".cross_out.weight"),
                   e.weight("L" + std::to_string(l) + ".cross_out.bias"), e.b_hidden2, tokens,
                   hidden_dim, hidden_dim, GemmOut::BF16, GemmAct::NONE);
    e.norms.residual_add_bf16(e.b_hidden, e.b_hidden2, e.b_hidden, tokens * hidden_dim);
    // 7. feed forward
    e.norms.layernorm_fp32(e.b_hidden, Buffer{}, Buffer{}, e.b_norm, tokens, hidden_dim, e.eps);
    e.norms.scale_shift_bf16(e.b_norm, cscale, cshift, e.b_hidden2, tokens, hidden_dim);
    e.gemm.gemm_nt(e.b_hidden2, e.weight("L" + std::to_string(l) + ".ffn_in.weight"),
                   e.weight("L" + std::to_string(l) + ".ffn_in.bias"), e.b_ffn, tokens,
                   e.ffn_dim, hidden_dim, GemmOut::BF16, GemmAct::GELU_TANH);
    e.gemm.gemm_nt(e.b_ffn, e.weight("L" + std::to_string(l) + ".ffn_out.weight"),
                   e.weight("L" + std::to_string(l) + ".ffn_out.bias"), e.b_hidden2, tokens,
                   hidden_dim, e.ffn_dim, GemmOut::BF16, GemmAct::NONE);
    e.norms.residual_gate_bf16(e.b_hidden, e.b_hidden2, cgate, e.b_hidden, tokens, hidden_dim);
    {
      std::string split_error;
      if (!e.device.submitAndWait(&split_error)) {
        e.error = "dit layer " + std::to_string(l) + ": " + split_error;
        return;
      }
    }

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
        const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
        // The destination is the physical slot plane; only the source picks the
        // frame inside the current block.
        e.copy_bf16(view_at(e.b_k, (VkDeviceSize)offset * 2),
                    view_at(e.b_kv, e.kv_offset[l] + (size_t)next_slot * plane),
                    e.tokens_per_latent * hidden_dim);
        e.copy_bf16(view_at(e.b_v, (VkDeviceSize)offset * 2),
                    view_at(e.b_kv, e.kv_offset[l] + (size_t)e.kv_capacity[l] * plane +
                                     (size_t)next_slot * plane),
                    e.tokens_per_latent * hidden_dim);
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
        if (l >= e.layers || e.kv_capacity[l] == 0) continue;
        const size_t plane = (size_t)e.tokens_per_latent * hidden_dim * 2;
        char name[512];
        std::snprintf(name, sizeof(name), "%s/kv_key_step%d_layer%d.bin", e.hidden_dump.c_str(),
                      step, l);
        FILE* f = std::fopen(name, "wb");
        if (!f) continue;
        dump_buffer(e, f, view_at(e.b_kv, e.kv_offset[l]), (size_t)e.kv_capacity[l] * plane);
        std::fclose(f);
        std::snprintf(name, sizeof(name), "%s/kv_value_step%d_layer%d.bin",
                      e.hidden_dump.c_str(), step, l);
        f = std::fopen(name, "wb");
        if (!f) continue;
        dump_buffer(e, f,
                    view_at(e.b_kv, e.kv_offset[l] + (size_t)e.kv_capacity[l] * plane),
                    (size_t)e.kv_capacity[l] * plane);
        std::fclose(f);
      }
    }
  }
  e.dit_frames += latent_frames;
}

// --- FlashDecoder step ------------------------------------------------------
void Executor::fd_step(Impl& e, int f, int latent_frames, int take, int lr_offset,
                       int rgb_offset, int block_start, int valid) {
  const int dim = e.fd_dim;
  const int tokens = e.latent_h * e.latent_w;  // 4800
  const int heads = e.fd_heads;
  const int groups = e.fd_kv_groups;

  // 1. normalised latent frame, permuted to [tokens][48]
  const int latent_total = e.latent_channels * e.latent_h * e.latent_w;
  e.misc.latent_permute_kernel(e.b_latents, e.b_scratch, e.latent_channels, e.latent_h,
                               e.latent_w, e.weight("fd.latent_mean"),
                               e.weight("fd.latent_std"), f);
  (void)latent_total;
  e.gemm.gemm_nt(e.b_scratch, e.weight("fd.latent_projection.weight"),
                 e.weight("fd.latent_projection.bias"), e.b_fd, tokens, dim, e.latent_channels,
                 GemmOut::BF16, GemmAct::NONE);

  // 2. LR conditioning
  // The reference expands the first chunk to four LR frames (the first frame
  // repeated three times) so that the early projection always covers one group.
  const int lr_frames = (e.fd_frame_index == 0) ? 4 : take;
  e.lq.lq_unshuffle(view_at(e.b_lq_u8, (VkDeviceSize)lr_offset * 3 * e.out_h * e.out_w),
                    e.b_unsh, take, e.out_h, e.out_w);
  if (lr_frames != take) {
    for (int r = 1; r < lr_frames; ++r) {
      e.copy_bf16(e.b_unsh, view_at(e.b_unsh, (VkDeviceSize)r * e.latent_h * e.latent_w * 768 * 2),
                  e.latent_h * e.latent_w * 768);
    }
  }
  e.gemm.gemm_nt(e.b_unsh, e.weight("fd.lr_stem.weight"), e.weight("fd.lr_stem.bias"),
                 e.b_conv1, lr_frames * tokens, 48, 768, GemmOut::BF16, GemmAct::NONE);
  // grouped early projection: [groups*tokens][192]
  e.misc.group_features_kernel(e.b_conv1, e.b_conv2, lr_frames / 4, tokens, 48);
  e.gemm.gemm_nt(e.b_conv2, e.weight("fd.lr_early_projection.weight"), Buffer{}, e.b_lqcond,
                 (lr_frames / 4) * tokens, dim, 192, GemmOut::BF16, GemmAct::NONE);
  e.gemm.gemm_nt(e.b_conv1, e.weight("fd.lr_late_projection.weight"), Buffer{}, e.b_cross,
                 lr_frames * tokens, dim, 48, GemmOut::BF16, GemmAct::NONE);
  // add the early projection to the backbone hidden states
  {
    const int count = tokens * dim;
    e.misc.add_kernel(e.b_fd, e.b_lqcond, e.b_fd, count);
  }

  // 3. backbone
  fd_stack(e, false, e.fd_frame_index, 1, tokens);
  // 4. temporal projection and refinement
  e.gemm.gemm_nt(e.b_fd, e.weight("fd.temporal_projection.weight"),
                 e.weight("fd.temporal_projection.bias"), e.b_conv1, tokens, e.fd_temporal * dim,
                 dim, GemmOut::BF16, GemmAct::NONE);
  e.misc.permute_temporal_kernel(e.b_conv1, e.b_conv2, e.fd_temporal, tokens, dim,
                                 e.fd_temporal);
  {
    const int count = lr_frames * tokens * dim;
    e.misc.add_kernel(e.b_conv2, e.b_cross, e.b_conv2, count);
  }
  fd_stack(e, true, e.fd_frame_index, e.fd_temporal, tokens);

  // 5. spatial projection + pixel shuffle + clamp
  e.gemm.gemm_nt(e.b_conv2, e.weight("fd.spatial_projection.0.weight"),
                 e.weight("fd.spatial_projection.0.bias"), e.b_conv1, e.fd_temporal * tokens,
                 e.fd_hidden, dim, GemmOut::BF16, GemmAct::SILU);
  e.gemm.gemm_nt(e.b_conv1, e.weight("fd.spatial_projection.2.weight"),
                 e.weight("fd.spatial_projection.2.bias"), e.b_conv2, e.fd_temporal * tokens, 768,
                 e.fd_hidden, GemmOut::BF16, GemmAct::NONE);
  {
    const int total = e.fd_temporal * tokens * 768;
    e.misc.pixel_shuffle16_kernel(e.b_conv2, e.b_fd, 3, e.latent_h, e.latent_w, e.fd_temporal);
    // The first latent frame only emits the last temporal frame; every later
    // frame emits all of them.
    const bool first = e.fd_frame_index == 0;
    const int rgb_frames = first ? 1 : e.fd_temporal;
    const size_t src = first ? (size_t)(e.fd_temporal - 1) * 3 * e.out_h * e.out_w : 0;
    const int rgb_total = rgb_frames * 3 * e.out_h * e.out_w;
    e.misc.clamp_rgb_kernel(view_at(e.b_fd, src),
                            view_at(e.b_rgb, (VkDeviceSize)rgb_offset * e.out_h * e.out_w * 3),
                            rgb_total);
  }
  e.fd_frame_index += 1;
  (void)latent_frames;
  (void)block_start;
  (void)valid;
  (void)heads;
  (void)groups;
}

// --- FlashDecoder transformer stack ----------------------------------------
void Executor::fd_stack(Impl& e, bool refinement, int step, int current_frames, int tokens) {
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
  const size_t base_offset =
      refinement ? (size_t)e.fd_kv_groups * e.fd_window * e.latent_h * e.latent_w * dim * 2 : 0;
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
    const Buffer anorm = e.weight(tag + "attention_norm.weight");
    const Buffer qw = e.weight(tag + "query.weight");
    const Buffer qb = e.weight(tag + "query.bias");
    const Buffer kw = e.weight(tag + "key.weight");
    const Buffer kb = e.weight(tag + "key.bias");
    const Buffer vw = e.weight(tag + "value.weight");
    const Buffer vb = e.weight(tag + "value.bias");
    const Buffer knorm = e.weight(tag + "key_norm.weight");
    const Buffer vnorm = e.weight(tag + "value_norm.weight");
    const Buffer ow = e.weight(tag + "output.weight");
    const Buffer ob = e.weight(tag + "output.bias");
    const Buffer fnorm = e.weight(tag + "ffn_norm.weight");
    const Buffer gw = e.weight(tag + "gate.weight");
    const Buffer gb = e.weight(tag + "gate.bias");
    const Buffer uw = e.weight(tag + "up.weight");
    const Buffer ub = e.weight(tag + "up.bias");
    const Buffer dw = e.weight(tag + "down.weight");
    const Buffer db = e.weight(tag + "down.bias");

    // attention norm + projections
    e.rmsnorm_bf16(e.b_fd, anorm, e.b_hidden2, current_frames * tokens, dim, 1e-5f);
    e.gemm.gemm_nt(e.b_hidden2, qw, qb, e.b_qkv, current_frames * tokens, dim, dim, GemmOut::BF16,
                   GemmAct::NONE);
    e.gemm.gemm_nt(e.b_hidden2, kw, kb, e.b_cross, current_frames * tokens, groups * head_dim,
                   dim, GemmOut::BF16, GemmAct::NONE);
    e.gemm.gemm_nt(e.b_hidden2, vw, vb, e.b_conv1, current_frames * tokens, groups * head_dim,
                   dim, GemmOut::BF16, GemmAct::NONE);
    // per-head norms
    e.misc.rmsnorm_heads_kernel(e.b_cross, knorm, e.b_conv2, current_frames * tokens, groups,
                                head_dim, 1e-5f);
    e.misc.rmsnorm_heads_kernel(e.b_conv1, vnorm, e.b_scratch, current_frames * tokens, groups,
                                head_dim, 1e-5f);
    // write the current frames into the cache
    {
      const int kv_total = current_frames * tokens * groups * head_dim;
      e.misc.permute_groups_kernel(e.b_conv2, e.b_kvcache, current_frames * tokens, groups,
                                   head_dim);
      e.misc.permute_groups_kernel(e.b_scratch, e.b_vcache, current_frames * tokens, groups,
                                   head_dim);
      // cache layout: [group][frame][token][dim]
      const Buffer kbase = view_at(e.b_fd_cache, base_offset);
      const Buffer vbase =
          view_at(e.b_fd_cache, base_offset + (size_t)e.fd_kv_groups * cache_frames * cache_plane);
      for (int i = 0; i < current_frames; ++i) {
        const int frame = prev + i;
        for (int g = 0; g < groups; ++g) {
          // The staging buffer holds the keys and values as
          // [group][frame * token][head_dim], so the frame i of the group g
          // starts at (g * current_frames * tokens + i * tokens) * head_dim.
          // The index used to be the transpose of that, which copied the
          // values of another group into the cache.
          e.copy_bf16(
              view_at(e.b_kvcache,
                      ((size_t)g * current_frames * tokens + (size_t)i * tokens) * head_dim * 2),
              view_at(kbase, ((size_t)g * cache_frames + frame) * cache_plane +
                                 (size_t)i * tokens * head_dim * 2),
              tokens * head_dim);
          e.copy_bf16(
              view_at(e.b_vcache,
                      ((size_t)g * current_frames * tokens + (size_t)i * tokens) * head_dim * 2),
              view_at(vbase, ((size_t)g * cache_frames + frame) * cache_plane +
                                 (size_t)i * tokens * head_dim * 2),
              tokens * head_dim);
        }
      }
      // The cache keeps the last keep_frames planes: the oldest ones are
      // dropped and the retained ones move to the front of the cache.  The
      // current frames were written first, so they are part of the retained
      // set.
      {
        const int total = prev + current_frames;
        if (total > keep_frames) {
          const int drop = total - keep_frames;
          for (int g = 0; g < groups; ++g) {
            for (int j = 0; j < keep_frames; ++j) {
              e.copy_bf16(
                  view_at(kbase, ((size_t)g * cache_frames + drop + j) * cache_plane),
                  view_at(kbase, ((size_t)g * cache_frames + j) * cache_plane), tokens * head_dim);
              e.copy_bf16(
                  view_at(vbase, ((size_t)g * cache_frames + drop + j) * cache_plane),
                  view_at(vbase, ((size_t)g * cache_frames + j) * cache_plane), tokens * head_dim);
            }
          }
        }
      }
      (void)kv_total;
    }
    // attention: the kernel expects the [head][token][dim] layout
    e.misc.permute_heads_kernel(e.b_qkv, e.b_ffn, current_frames * tokens, heads, dim);
    // The kernel reads the queries from `q` and writes the result to `out`.  The
    // CUDA backend passes the two buffers the other way round: it permutes the
    // queries into b_ffn, hands b_attn to the kernel as the query and b_ffn as
    // the output, and then permutes b_attn back.  The Vulkan port binds them
    // the way the kernel contract demands, so that the queries are the ones
    // that were just permuted and the result is the one that is permuted back.
    {
      const Buffer kbase = view_at(e.b_fd_cache, base_offset);
      const Buffer vbase =
          view_at(e.b_fd_cache, base_offset + (size_t)e.fd_kv_groups * cache_frames * cache_plane);
      e.attn.attn_flash_local(e.b_ffn, kbase, vbase, e.b_attn, e.weight("fd.rope.cos_t"),
                              e.weight("fd.rope.sin_t"), e.weight("fd.rope.cos_h"),
                              e.weight("fd.rope.sin_h"), e.weight("fd.rope.cos_w"),
                              e.weight("fd.rope.sin_w"), e.latent_h, e.latent_w, current_frames,
                              nf, prev, group_size, temporal_window, e.fd_spatial_window, head_dim,
                              tokens, prev, heads, groups, cache_frames);
    }
    e.misc.permute_heads_inverse_kernel(e.b_attn, e.b_conv1, current_frames * tokens, heads, dim);
    e.gemm.gemm_nt(e.b_conv1, ow, ob, e.b_hidden2, current_frames * tokens, dim, dim,
                   GemmOut::BF16, GemmAct::NONE);
    {
      const int count = current_frames * tokens * dim;
      e.misc.add_kernel(e.b_fd, e.b_hidden2, e.b_fd, count);
    }
    // 6. feed forward (SwiGLU)
    e.rmsnorm_bf16(e.b_fd, fnorm, e.b_hidden2, current_frames * tokens, dim, 1e-5f);
    {
      const int ff_rows = current_frames * tokens;
      const Buffer gate = e.b_ffn;
      const Buffer up = view_at(e.b_ffn, (VkDeviceSize)ff_rows * e.fd_hidden * 2);
      e.gemm.gemm_nt(e.b_hidden2, gw, gb, gate, ff_rows, e.fd_hidden, dim, GemmOut::BF16,
                     GemmAct::NONE);
      e.gemm.gemm_nt(e.b_hidden2, uw, ub, up, ff_rows, e.fd_hidden, dim, GemmOut::BF16,
                     GemmAct::NONE);
      e.misc.swiglu_kernel(gate, up, gate, ff_rows * e.fd_hidden);
      e.gemm.gemm_nt(gate, dw, db, e.b_hidden2, ff_rows, dim, e.fd_hidden, GemmOut::BF16,
                     GemmAct::NONE);
    }
    {
      const int count = current_frames * tokens * dim;
      e.misc.add_kernel(e.b_fd, e.b_hidden2, e.b_fd, count);
    }
  }
}

}  // namespace rcsvk
