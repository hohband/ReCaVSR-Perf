// Shared CUDA helpers for the ReCaVSR native executor.
#pragma once

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>

#ifndef RCSR_HOST_DEVICE
#define RCSR_HOST_DEVICE __host__ __device__
#endif

namespace rcsr {

#define RCSR_CUDA_CHECK(expr)                                                  \
  do {                                                                         \
    cudaError_t status__ = (expr);                                             \
    if (status__ != cudaSuccess) {                                            \
      std::fprintf(stderr, "CUDA error %s at %s:%d -> %s\n",                   \
                   cudaGetErrorString(status__), __FILE__, __LINE__, #expr);    \
      std::abort();                                                            \
    }                                                                          \
  } while (0)

// Raw bfloat16 bit helpers (host + device).  The executor treats BF16 payloads
// as opaque 16-bit little-endian blobs so the pack format stays trivial.
RCSR_HOST_DEVICE inline uint16_t float_to_bf16_rn(float value) {
#if defined(__CUDA_ARCH__)
  return __bfloat16_as_ushort(__float2bfloat16(value));
#else
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  uint32_t lsb = (bits >> 16) & 1u;
  uint32_t rounded = bits + 0x7fffu + lsb;
  return static_cast<uint16_t>(rounded >> 16);
#endif
}

RCSR_HOST_DEVICE inline float bf16_to_float(uint16_t value) {
#if defined(__CUDA_ARCH__)
  return __bfloat162float(*reinterpret_cast<__nv_bfloat16*>(&value));
#else
  uint32_t bits = static_cast<uint32_t>(value) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
#endif
}

// Rounds a float to bfloat16 precision and returns it as a float.  Use this
// instead of bf16_to_float(__float2bfloat16(x)): the latter converts the
// *value* to uint16_t and therefore truncates it instead of keeping the bits.
RCSR_HOST_DEVICE inline float bf16_round_to_float(float value) {
#if defined(__CUDA_ARCH__)
  return __bfloat162float(__float2bfloat16(value));
#else
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  const uint32_t rounded = bits + 0x7fffu + lsb;
  const uint16_t half = static_cast<uint16_t>(rounded >> 16);
  return bf16_to_float(half);
#endif
}

// torch.nn.GELU(approximate="tanh") evaluated in FP32, matching the PyTorch
// CUDA kernel (opmath float, tanhf).
RCSR_HOST_DEVICE inline float gelu_tanh(float x) {
  const float beta = 0.7978845608028654f;  // sqrt(2/pi)
  const float kappa = 0.044715f;
  float cube = x * x * x;
  float inner = beta * (x + kappa * cube);
  return 0.5f * x * (1.0f + tanhf(inner));
}

RCSR_HOST_DEVICE inline float silu(float x) {
  return x * (1.0f / (1.0f + expf(-x)));
}

}  // namespace rcsr
