// The GEMM used by every linear stage of the Vulkan executor.
//
//   C[M,N] = A[M,K] * B[N,K]^T (+ bias[N])
//
// A and B are row major BF16 (the layout PyTorch uses for nn.Linear weights).
#pragma once

#include "rcsrvk/vk.hpp"

namespace rcsvk {

enum class GemmOut { BF16 = 0, FP32 = 1 };
enum class GemmAct { NONE = 0, GELU_TANH = 1, SILU = 2 };

// Push constant layout of shaders/gemm_nt.comp.
struct GemmParams {
  int m;
  int n;
  int k;
  int out_mode;
  int act_mode;
  int has_bias;
};

struct GemmKernels {
  Device* device = nullptr;
  Pipeline pipeline{};

  bool init(Device& d) {
    device = &d;
    const SpirvModule* module = find_spirv("gemm_nt");
    if (module == nullptr) return false;
    return d.createPipeline(&pipeline, module->code, module->words, 4, sizeof(GemmParams));
  }

  void destroy() {
    if (device != nullptr) device->destroyPipeline(&pipeline);
    device = nullptr;
  }

  // bias may be an empty buffer; when present it holds N BF16 values.
  // The output buffer holds M*N BF16 values for GemmOut::BF16 and M*N FP32
  // values for GemmOut::FP32.
  void gemm_nt(const Buffer& a, const Buffer& b, const Buffer& bias, const Buffer& c,
               int M, int N, int K, GemmOut out, GemmAct act) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int tiles_m = (M + 127) / 128;
    const int tiles_n = (N + 127) / 128;
    const int groups = tiles_m * tiles_n;
    GemmParams params{M, N, K, static_cast<int>(out), static_cast<int>(act),
                      bias.handle != VK_NULL_HANDLE ? 1 : 0};
    device->bind(pipeline, 0, a);
    device->bind(pipeline, 1, b);
    device->bind(pipeline, 2, bias);
    device->bind(pipeline, 3, c);
    device->dispatch(pipeline, static_cast<uint32_t>(groups), 1, 1, &params,
                     sizeof(params));
  }
};

}  // namespace rcsvk
