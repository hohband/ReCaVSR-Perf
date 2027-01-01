// Host launcher for the normalisation and elementwise compute kernels.
//
// Mirrors native/cuda/src/norms.cu: the same kernels, the same arguments and
// the same rounding points, but driven through the Vulkan compute path.
//
// The push constant structs below are the host mirror of the blocks declared
// in the shaders (shaders/norm_*.comp); the field order and the field types
// are part of the shader contract.
#pragma once

#include "rcsrvk/vk.hpp"

namespace rcsvk {

// norm_layernorm.comp
struct NormsLayernormParams {
  int rows;
  int cols;
  float eps;
  int has_weight;
  int has_bias;
};

// norm_scale_shift.comp, norm_scale_shift_out.comp, norm_residual_gate.comp
struct NormsMatParams {
  int rows;
  int cols;
};

// norm_residual_add.comp, norm_silu.comp
struct NormsCountParams {
  int count;
};

// norm_split_rope.comp
struct NormsSplitRopeParams {
  int rows;
  int heads;
  int dim;
  int tokens_per_latent;
  float eps;
};

// The byte sizes are part of the shader contract: the SPIR-V push constant
// blocks are int, int, float, int, int / int, int / int / int, int, int, int,
// int, float.
static_assert(sizeof(NormsLayernormParams) == 20, "layernorm push block mismatch");
static_assert(sizeof(NormsMatParams) == 8, "matrix push block mismatch");
static_assert(sizeof(NormsCountParams) == 4, "count push block mismatch");
static_assert(sizeof(NormsSplitRopeParams) == 20, "split rope push block mismatch");

// The normalisation and elementwise kernels of the ReCaVSR executor.
struct NormsKernels {
  Device* device = nullptr;
  Pipeline layernorm{}, scale_shift{}, scale_shift_out{}, residual_gate{},
              residual_add{}, silu{}, split_rope{};

  // Creates every pipeline from the embedded SPIR-V modules.  The module names
  // are the shader file stems.
  bool init(Device& d) {
    device = &d;

    struct Spec {
      const char* name;
      uint32_t bindings;
      uint32_t push_bytes;
    };
    const Spec specs[] = {
        {"norm_layernorm", 4, sizeof(NormsLayernormParams)},
        {"norm_scale_shift", 4, sizeof(NormsMatParams)},
        {"norm_scale_shift_out", 4, sizeof(NormsMatParams)},
        {"norm_residual_gate", 4, sizeof(NormsMatParams)},
        {"norm_residual_add", 3, sizeof(NormsCountParams)},
        {"norm_silu", 2, sizeof(NormsCountParams)},
        {"norm_split_rope", 8, sizeof(NormsSplitRopeParams)},
    };
    Pipeline* slots[] = {&layernorm,     &scale_shift, &scale_shift_out,
                          &residual_gate, &residual_add, &silu,
                          &split_rope};

    for (size_t i = 0; i < sizeof(specs) / sizeof(specs[0]); ++i) {
      const SpirvModule* module = find_spirv(specs[i].name);
      if (module == nullptr) return false;
      if (!d.createPipeline(slots[i], module->code, module->words, specs[i].bindings,
                            specs[i].push_bytes)) {
        return false;
      }
    }
    return true;
  }

  void destroy() {
    if (device == nullptr) return;
    device->destroyPipeline(&layernorm);
    device->destroyPipeline(&scale_shift);
    device->destroyPipeline(&scale_shift_out);
    device->destroyPipeline(&residual_gate);
    device->destroyPipeline(&residual_add);
    device->destroyPipeline(&silu);
    device->destroyPipeline(&split_rope);
    device = nullptr;
  }

  // LayerNorm over the last dimension; FP32 output.  The weight and the bias
  // are optional: an empty Buffer (handle == VK_NULL_HANDLE) switches the
  // affine off, which is what the CUDA model does for the norm only blocks.
  void layernorm_fp32(const Buffer& x, const Buffer& w, const Buffer& b,
                      const Buffer& y, int M, int N, float eps) {
    if (device == nullptr || M <= 0) return;

    const bool has_weight = w.handle != VK_NULL_HANDLE;
    const bool has_bias = b.handle != VK_NULL_HANDLE;

    NormsLayernormParams pc{};
    pc.rows = M;
    pc.cols = N;
    pc.eps = eps;
    pc.has_weight = has_weight ? 1 : 0;
    pc.has_bias = has_bias ? 1 : 0;

    device->bind(layernorm, 0, x);
    // A descriptor has to name a real buffer, so an absent weight or bias is
    // bound to the input and switched off with the flag above.
    device->bind(layernorm, 1, has_weight ? w : x);
    device->bind(layernorm, 2, has_bias ? b : x);
    device->bind(layernorm, 3, y);
    device->dispatch(layernorm, static_cast<uint32_t>(M), 1, 1, &pc, sizeof(pc));
  }

  // y = x * (1 + scale) + shift, FP32 scale and shift, BF16 output.
  void scale_shift_bf16(const Buffer& x, const Buffer& scale, const Buffer& shift,
                        const Buffer& y, int M, int N) {
    if (device == nullptr) return;
    const int total = M * N;
    if (total <= 0) return;

    NormsMatParams pc{};
    pc.rows = M;
    pc.cols = N;

    device->bind(scale_shift, 0, x);
    device->bind(scale_shift, 1, scale);
    device->bind(scale_shift, 2, shift);
    device->bind(scale_shift, 3, y);
    device->dispatch(scale_shift, groups_for(total), 1, 1, &pc, sizeof(pc));
  }

  // Same, but the scale and the shift are BF16 (final output normalisation).
  void scale_shift_out_bf16(const Buffer& x, const Buffer& scale, const Buffer& shift,
                            const Buffer& y, int M, int N) {
    if (device == nullptr) return;
    const int total = M * N;
    if (total <= 0) return;

    NormsMatParams pc{};
    pc.rows = M;
    pc.cols = N;

    device->bind(scale_shift_out, 0, x);
    device->bind(scale_shift_out, 1, scale);
    device->bind(scale_shift_out, 2, shift);
    device->bind(scale_shift_out, 3, y);
    device->dispatch(scale_shift_out, groups_for(total), 1, 1, &pc, sizeof(pc));
  }

  // out = (hidden + x * gate), rounded to BF16.
  void residual_gate_bf16(const Buffer& hidden, const Buffer& x, const Buffer& gate,
                          const Buffer& out, int M, int N) {
    if (device == nullptr) return;
    const int total = M * N;
    if (total <= 0) return;

    NormsMatParams pc{};
    pc.rows = M;
    pc.cols = N;

    device->bind(residual_gate, 0, hidden);
    device->bind(residual_gate, 1, x);
    device->bind(residual_gate, 2, gate);
    device->bind(residual_gate, 3, out);
    device->dispatch(residual_gate, groups_for(total), 1, 1, &pc, sizeof(pc));
  }

  // out = a + b, rounded to BF16.
  void residual_add_bf16(const Buffer& a, const Buffer& b, const Buffer& out,
                         int count) {
    if (device == nullptr || count <= 0) return;

    NormsCountParams pc{};
    pc.count = count;

    device->bind(residual_add, 0, a);
    device->bind(residual_add, 1, b);
    device->bind(residual_add, 2, out);
    device->dispatch(residual_add, groups_for(count), 1, 1, &pc, sizeof(pc));
  }

  // y = silu(x), rounded to BF16.
  void silu_bf16(const Buffer& x, const Buffer& y, int count) {
    if (device == nullptr || count <= 0) return;

    NormsCountParams pc{};
    pc.count = count;

    device->bind(silu, 0, x);
    device->bind(silu, 1, y);
    device->dispatch(silu, groups_for(count), 1, 1, &pc, sizeof(pc));
  }

  // Splits the fused QKV projection, applies the QK RMSNorm and the spatial
  // rotary embedding.
  void split_rope_qkv(const Buffer& qkv, const Buffer& norm_q, const Buffer& norm_k,
                      const Buffer& cos, const Buffer& sin, const Buffer& q_out,
                      const Buffer& k_out, const Buffer& v_out, int M, int heads,
                      int dim, int tokens_per_latent, float eps) {
    if (device == nullptr || M <= 0) return;

    NormsSplitRopeParams pc{};
    pc.rows = M;
    pc.heads = heads;
    pc.dim = dim;
    pc.tokens_per_latent = tokens_per_latent;
    pc.eps = eps;

    device->bind(split_rope, 0, qkv);
    device->bind(split_rope, 1, norm_q);
    device->bind(split_rope, 2, norm_k);
    device->bind(split_rope, 3, cos);
    device->bind(split_rope, 4, sin);
    device->bind(split_rope, 5, q_out);
    device->bind(split_rope, 6, k_out);
    device->bind(split_rope, 7, v_out);
    device->dispatch(split_rope, static_cast<uint32_t>(M), 1, 1, &pc, sizeof(pc));
  }

 private:
  // The elementwise kernels use one invocation per element and a workgroup
  // size of 256, so the dispatch covers the element count in groups of 256.
  static uint32_t groups_for(int count) {
    return static_cast<uint32_t>((count + 255) / 256);
  }
};

}  // namespace rcsvk
