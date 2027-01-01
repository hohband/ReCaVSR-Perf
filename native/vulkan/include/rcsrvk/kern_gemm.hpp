// The GEMM used by every linear stage of the Vulkan executor.
//
//   C[M,N] = A[M,K] * B[N,K]^T (+ bias[N])
//
// A and B are row major BF16 (the layout PyTorch uses for nn.Linear weights).
#pragma once

#include <cstdint>
#include <functional>
#include <vector>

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

// Push constant layout of shaders/gemm_nt_i8.comp.
struct GemmI8Params {
  int m;
  int n;
  int k;
  int out_mode;
  int act_mode;
  int has_bias;
};

// Quantises a row major BF16 matrix [rows, cols] into INT8 with one FP32
// scale per row.  `source` points at the BF16 payload of the packed tensor.
void quantize_bf16_per_row(const void* source, size_t rows, size_t cols,
                           std::vector<int8_t>* values, std::vector<float>* scales);

// The INT8 weight GEMM: C[M,N] = A[M,K] * Bq[N,K]^T * scale[N].
struct GemmI8Kernels {
  Device* device = nullptr;
  Pipeline pipeline{};

  bool init(Device& d) {
    device = &d;
    const SpirvModule* module = find_spirv("gemm_nt_i8");
    if (module == nullptr) return false;
    return d.createPipeline(&pipeline, module->code, module->words, 5, sizeof(GemmI8Params));
  }

  void destroy() {
    if (device != nullptr) device->destroyPipeline(&pipeline);
    device = nullptr;
  }

  void gemm_nt_i8(const Buffer& a, const Buffer& b, const Buffer& scale, const Buffer& bias,
                  const Buffer& c, int M, int N, int K, GemmOut out, GemmAct act) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    const int tiles_m = (M + 127) / 128;
    const int tiles_n = (N + 127) / 128;
    GemmI8Params params{M, N, K, static_cast<int>(out), static_cast<int>(act),
                        bias.handle != VK_NULL_HANDLE ? 1 : 0};
    device->bind(pipeline, 0, a);
    device->bind(pipeline, 1, b);
    device->bind(pipeline, 2, bias);
    device->bind(pipeline, 3, c);
    device->bind(pipeline, 4, scale);
    device->dispatch(pipeline, static_cast<uint32_t>(tiles_m * tiles_n), 1, 1, &params,
                     sizeof(params));
  }
};

struct GemmKernels {
  Device* device = nullptr;
  Pipeline pipeline{};
  GemmI8Kernels int8;

  // When it is set, the weight operand of every GEMM is quantised to INT8 on
  // the host and the GEMM runs on the quantised weights.  The provider gets
  // the weight view and returns the INT8 values and the per output channel
  // scales; it returns false when the weight cannot be quantised.
  std::function<bool(const Buffer&, Buffer*, Buffer*)> int8_provider;

  bool init(Device& d) {
    device = &d;
    const SpirvModule* module = find_spirv("gemm_nt");
    if (module == nullptr) return false;
    if (!d.createPipeline(&pipeline, module->code, module->words, 4, sizeof(GemmParams))) {
      return false;
    }
    return int8.init(d);
  }

  void destroy() {
    if (device != nullptr) device->destroyPipeline(&pipeline);
    int8.destroy();
    device = nullptr;
  }

  // bias may be an empty buffer; when present it holds N BF16 values.
  // The output buffer holds M*N BF16 values for GemmOut::BF16 and M*N FP32
  // values for GemmOut::FP32.
  void gemm_nt(const Buffer& a, const Buffer& b, const Buffer& bias, const Buffer& c,
               int M, int N, int K, GemmOut out, GemmAct act) {
    if (M <= 0 || N <= 0 || K <= 0) return;
    if (int8_provider && b.handle != VK_NULL_HANDLE) {
      Buffer values{};
      Buffer scales{};
      if (int8_provider(b, &values, &scales)) {
        int8.gemm_nt_i8(a, values, scales, bias, c, M, N, K, out, act);
        return;
      }
    }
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
