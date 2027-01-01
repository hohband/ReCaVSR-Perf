// The INT8 weight GEMM of the Vulkan executor.
//
//   C[M,N] = A[M,K] * Bq[N,K]^T * scale[N]
//
// The BF16 weights of the DiT are 10.60 GB, which does not fit into the
// 8 GB of an RX 9060 XT.  The quantised weights are 5.30 GB and leave room
// for the activations, the KV cache and the workspace.
//
// The quantisation is symmetric per output channel:
//
//   scale[n] = max_k |B[n,k]| / 127
//   Bq[n,k] = round(B[n,k] / scale[n])
//
// A is the BF16 activation matrix, Bq the INT8 weight matrix (row major,
// [N,K]) and scale holds one FP32 value per row of B.
#pragma once

#include <cstdint>
#include <vector>

#include "rcsrvk/kern_gemm.hpp"
#include "rcsrvk/vk.hpp"

namespace rcsvk {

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

}  // namespace rcsvk
