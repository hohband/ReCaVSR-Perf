// Shared GLSL helpers for the ReCaVSR Vulkan compute shaders.
//
// The weight package stores BF16 payloads.  A BF16 value is exactly the high
// 16 bits of the corresponding FP32 bit pattern, so the conversion needs no
// arithmetic extension: it is a shift plus a bit reinterpretation.
//
// The storage buffers hold 16 bit elements, which needs the
// storageBuffer16BitAccess feature (core in Vulkan 1.1).  Every shader that
// includes this file must enable GL_EXT_shader_explicit_arithmetic_types and
// GL_EXT_shader_16bit_storage.
#ifndef RCSR_COMMON_GLSL
#define RCSR_COMMON_GLSL

float rcsr_bf16_to_f32(uint16_t bits) { return uintBitsToFloat(uint(bits) << 16); }

uint16_t rcsr_f32_to_bf16(float v) {
  uint bits = floatBitsToUint(v);
  uint lsb = (bits >> 16) & 1u;
  uint rounded = bits + 0x7fffu + lsb;
  return uint16_t(rounded >> 16);
}

// Rounds a float to BF16 precision and returns the rounded value.
float rcsr_bf16_round(float v) { return rcsr_bf16_to_f32(rcsr_f32_to_bf16(v)); }

// torch.nn.GELU(approximate="tanh") in FP32, matching the PyTorch CUDA kernel.
float rcsr_gelu_tanh(float x) {
  const float beta = 0.7978845608028654;
  const float kappa = 0.044715;
  float cube = x * x * x;
  float inner = beta * (x + kappa * cube);
  return 0.5 * x * (1.0 + tanh(inner));
}

float rcsr_silu(float x) { return x * (1.0 / (1.0 + exp(-x))); }

#endif  // RCSR_COMMON_GLSL
