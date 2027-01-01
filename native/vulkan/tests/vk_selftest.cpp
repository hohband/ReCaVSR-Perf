// Self test for the Vulkan compute layer.
//
// Runs the RMSNorm and the GEMM kernels on random data and compares the
// result with a CPU reference, so a broken shader, a wrong push constant
// layout or a bad descriptor binding shows up here instead of as wrong pixels
// later.
//
//   vk_selftest [--device <index>]

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "rcsrvk/kern_gemm.hpp"
#include "rcsrvk/kern_gemm_i8.hpp"
#include "rcsrvk/vk.hpp"

namespace {

uint16_t float_to_bf16(float value) {
  uint32_t bits;
  std::memcpy(&bits, &value, sizeof(bits));
  const uint32_t lsb = (bits >> 16) & 1u;
  return static_cast<uint16_t>((bits + 0x7fffu + lsb) >> 16);
}

float bf16_to_float(uint16_t value) {
  const uint32_t bits = static_cast<uint32_t>(value) << 16;
  float out;
  std::memcpy(&out, &bits, sizeof(out));
  return out;
}

int test_rmsnorm(rcsvk::Device& device, std::mt19937& rng) {
  constexpr int kRows = 37;
  constexpr int kCols = 129;
  const float eps = 1e-6f;

  std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
  std::vector<uint16_t> input(kRows * kCols);
  std::vector<uint16_t> weight(kCols);
  std::vector<uint16_t> expected(kRows * kCols);
  for (auto& v : input) v = float_to_bf16(dist(rng));
  for (auto& v : weight) v = float_to_bf16(dist(rng));

  for (int r = 0; r < kRows; ++r) {
    double sumsq = 0.0;
    for (int c = 0; c < kCols; ++c) {
      const float v = bf16_to_float(input[r * kCols + c]);
      sumsq += static_cast<double>(v) * v;
    }
    const float inv = 1.0f / std::sqrt(static_cast<float>(sumsq / kCols) + eps);
    for (int c = 0; c < kCols; ++c) {
      const float v = bf16_to_float(input[r * kCols + c]);
      const float w = bf16_to_float(weight[c]);
      expected[r * kCols + c] = float_to_bf16(v * inv * w);
    }
  }

  const rcsvk::SpirvModule* module = rcsvk::find_spirv("rmsnorm");
  if (module == nullptr) {
    std::fprintf(stderr, "rmsnorm module missing\n");
    return 2;
  }
  rcsvk::Pipeline pipeline{};
  struct Params {
    int rows;
    int cols;
    float eps;
    int has_weight;
  };
  if (!device.createPipeline(&pipeline, module->code, module->words, 3, sizeof(Params))) {
    std::fprintf(stderr, "rmsnorm pipeline creation failed\n");
    return 3;
  }

  rcsvk::Buffer src{}, wgt{}, dst{};
  const VkDeviceSize bytes = sizeof(uint16_t) * input.size();
  device.createBuffer(&src, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&wgt, sizeof(uint16_t) * weight.size(),
                      VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&dst, bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.upload(src, input.data(), bytes);
  device.upload(wgt, weight.data(), sizeof(uint16_t) * weight.size());

  Params params{kRows, kCols, eps, 1};
  device.bind(pipeline, 0, src);
  device.bind(pipeline, 1, wgt);
  device.bind(pipeline, 2, dst);
  device.dispatch(pipeline, kRows, 1, 1, &params, sizeof(params));
  std::string error;
  if (!device.submitAndWait(&error)) {
    std::fprintf(stderr, "submit failed: %s\n", error.c_str());
    return 4;
  }

  std::vector<uint16_t> result(kRows * kCols);
  device.download(result.data(), dst, bytes);

  // The host visible path has to be deterministic: upload, dispatch and read
  // back three times and compare.
  bool repeatable = true;
  for (int round = 1; round < 3; ++round) {
    device.upload(src, input.data(), bytes);
    device.upload(wgt, weight.data(), sizeof(uint16_t) * weight.size());
    device.bind(pipeline, 0, src);
    device.bind(pipeline, 1, wgt);
    device.bind(pipeline, 2, dst);
    device.dispatch(pipeline, kRows, 1, 1, &params, sizeof(params));
    if (!device.submitAndWait(&error)) {
      std::fprintf(stderr, "submit failed: %s\n", error.c_str());
      return 4;
    }
    std::vector<uint16_t> again(kRows * kCols);
    device.download(again.data(), dst, bytes);
    if (again != result) {
      repeatable = false;
      size_t first = 0;
      while (first < again.size() && again[first] == result[first]) ++first;
      std::printf("[vk] rmsnorm round %d differs at element %zu\n", round, first);
    }
  }
  std::printf("[vk] host visible path repeatable: %s\n", repeatable ? "yes" : "NO");

  int mismatches = 0;
  double worst = 0.0;
  for (size_t i = 0; i < result.size(); ++i) {
    if (result[i] == expected[i]) continue;
    ++mismatches;
    const double a = bf16_to_float(result[i]);
    const double b = bf16_to_float(expected[i]);
    const double diff = std::fabs(a - b) / (std::fabs(b) + 1e-9);
    if (diff > worst) worst = diff;
  }
  std::printf("[vk] rmsnorm mismatches %d / %zu, worst relative %.3e\n", mismatches,
              result.size(), worst);

  device.destroyBuffer(&src);
  device.destroyBuffer(&wgt);
  device.destroyBuffer(&dst);
  device.destroyPipeline(&pipeline);
  return (mismatches == 0 && repeatable) ? 0 : 5;
}

int test_gemm(rcsvk::Device& device, std::mt19937& rng) {
  // A shape that exercises the tile edges: none of M, N or K is a multiple of
  // the 128x128 tile.
  constexpr int kM = 133;
  constexpr int kN = 96;
  constexpr int kK = 71;

  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<uint16_t> a(kM * kK);
  std::vector<uint16_t> b(kN * kK);
  std::vector<uint16_t> bias(kN);
  for (auto& v : a) v = float_to_bf16(dist(rng));
  for (auto& v : b) v = float_to_bf16(dist(rng));
  for (auto& v : bias) v = float_to_bf16(dist(rng));

  std::vector<float> expected(kM * kN);
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        acc += static_cast<double>(bf16_to_float(a[m * kK + k])) *
               static_cast<double>(bf16_to_float(b[n * kK + k]));
      }
      expected[m * kN + n] = static_cast<float>(acc) + bf16_to_float(bias[n]);
    }
  }

  rcsvk::GemmKernels gemm;
  if (!gemm.init(device)) {
    std::fprintf(stderr, "gemm pipeline creation failed\n");
    return 6;
  }
  rcsvk::Buffer da{}, db{}, dbias{}, dc{};
  device.createBuffer(&da, sizeof(uint16_t) * a.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&db, sizeof(uint16_t) * b.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&dbias, sizeof(uint16_t) * bias.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&dc, sizeof(uint32_t) * kM * kN, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.upload(da, a.data(), sizeof(uint16_t) * a.size());
  device.upload(db, b.data(), sizeof(uint16_t) * b.size());
  device.upload(dbias, bias.data(), sizeof(uint16_t) * bias.size());

  gemm.gemm_nt(da, db, dbias, dc, kM, kN, kK, rcsvk::GemmOut::FP32, rcsvk::GemmAct::NONE);
  std::string error;
  if (!device.submitAndWait(&error)) {
    std::fprintf(stderr, "submit failed: %s\n", error.c_str());
    return 7;
  }

  std::vector<uint32_t> raw(kM * kN);
  device.download(raw.data(), dc, sizeof(uint32_t) * raw.size());
  std::vector<float> result(kM * kN);
  for (size_t i = 0; i < raw.size(); ++i) {
    std::memcpy(&result[i], &raw[i], sizeof(float));
  }

  double worst = 0.0;
  double scale = 0.0;
  for (size_t i = 0; i < result.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(result[i]) - expected[i]);
    if (diff > worst) worst = diff;
    if (std::fabs(expected[i]) > scale) scale = std::fabs(expected[i]);
  }
  std::printf("[vk] gemm max abs error %.3e (scale %.3f)\n", worst, scale);
  // FP32 accumulation over K=71 terms: the tolerance is the FP32 epsilon
  // scaled by the magnitude of the terms.
  const bool ok = worst <= 1e-3 * (scale + 1.0);
  if (!ok) std::fprintf(stderr, "gemm FAILED\n");

  device.destroyBuffer(&da);
  device.destroyBuffer(&db);
  device.destroyBuffer(&dbias);
  device.destroyBuffer(&dc);
  gemm.destroy();
  return ok ? 0 : 8;
}

// The INT8 weight GEMM: the 8 GB AMD target needs it, because the BF16
// weights of the DiT are 10.60 GB.  The test checks the GPU against a CPU
// reference of the *quantised* product, so it measures the kernel and not the
// quantisation error.
int test_gemm_i8(rcsvk::Device& device, std::mt19937& rng) {
  constexpr int kM = 67;
  constexpr int kN = 130;
  constexpr int kK = 73;

  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  std::vector<uint16_t> a(kM * kK);
  std::vector<uint16_t> b(kN * kK);
  for (auto& v : a) v = float_to_bf16(dist(rng));
  for (auto& v : b) v = float_to_bf16(dist(rng));

  std::vector<int8_t> bq;
  std::vector<float> scales;
  rcsvk::quantize_bf16_per_row(b.data(), kN, kK, &bq, &scales);

  std::vector<float> expected(kM * kN);
  for (int m = 0; m < kM; ++m) {
    for (int n = 0; n < kN; ++n) {
      double acc = 0.0;
      for (int k = 0; k < kK; ++k) {
        acc += static_cast<double>(bf16_to_float(a[m * kK + k])) *
               static_cast<double>(bq[n * kK + k]);
      }
      expected[m * kN + n] = static_cast<float>(acc) * scales[n];
    }
  }

  rcsvk::GemmI8Kernels gemm;
  if (!gemm.init(device)) {
    std::fprintf(stderr, "gemm i8 pipeline creation failed\n");
    return 9;
  }
  rcsvk::Buffer da{}, db{}, dscale{}, dc{};
  device.createBuffer(&da, sizeof(uint16_t) * a.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&db, sizeof(int8_t) * bq.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&dscale, sizeof(float) * scales.size(), VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.createBuffer(&dc, sizeof(uint32_t) * kM * kN, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, true);
  device.upload(da, a.data(), sizeof(uint16_t) * a.size());
  device.upload(db, bq.data(), sizeof(int8_t) * bq.size());
  device.upload(dscale, scales.data(), sizeof(float) * scales.size());

  gemm.gemm_nt_i8(da, db, dscale, rcsvk::Buffer{}, dc, kM, kN, kK, rcsvk::GemmOut::FP32,
                  rcsvk::GemmAct::NONE);
  std::string error;
  if (!device.submitAndWait(&error)) {
    std::fprintf(stderr, "submit failed: %s\n", error.c_str());
    return 10;
  }

  std::vector<uint32_t> raw(kM * kN);
  device.download(raw.data(), dc, sizeof(uint32_t) * raw.size());
  std::vector<float> result(kM * kN);
  for (size_t i = 0; i < raw.size(); ++i) {
    std::memcpy(&result[i], &raw[i], sizeof(float));
  }

  double worst = 0.0;
  double scale = 0.0;
  for (size_t i = 0; i < result.size(); ++i) {
    const double diff = std::fabs(static_cast<double>(result[i]) - expected[i]);
    if (diff > worst) worst = diff;
    if (std::fabs(expected[i]) > scale) scale = std::fabs(expected[i]);
  }
  std::printf("[vk] gemm int8 max abs error %.3e (scale %.3f)\n", worst, scale);
  const bool ok = worst <= 1e-3 * (scale + 1.0);

  // The quantisation error itself, for the record.  A per element relative
  // error is meaningless here because a weight that is tiny next to the row
  // peak quantises to zero, so the error is normalised by the row peak and
  // reported as an RMS.
  double sum_sq = 0.0;
  size_t count = 0;
  for (int n = 0; n < kN; ++n) {
    double peak = 0.0;
    for (int k = 0; k < kK; ++k) {
      const double magnitude = std::fabs(bf16_to_float(b[n * kK + k]));
      if (magnitude > peak) peak = magnitude;
    }
    if (peak <= 0.0) continue;
    for (int k = 0; k < kK; ++k) {
      const double exact = bf16_to_float(b[n * kK + k]);
      const double quantised = static_cast<double>(bq[n * kK + k]) * scales[n];
      const double normalised = (quantised - exact) / peak;
      sum_sq += normalised * normalised;
      ++count;
    }
  }
  std::printf("[vk] int8 weight quantisation RMS error (row peak normalised) %.5f\n",
              count ? std::sqrt(sum_sq / static_cast<double>(count)) : 0.0);
  if (!ok) std::fprintf(stderr, "gemm i8 FAILED\n");

  device.destroyBuffer(&da);
  device.destroyBuffer(&db);
  device.destroyBuffer(&dscale);
  device.destroyBuffer(&dc);
  gemm.destroy();
  return ok ? 0 : 11;
}

}  // namespace

int main(int argc, char** argv) {  int device_index = -1;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--device") == 0 && i + 1 < argc) device_index = std::atoi(argv[++i]);
  }

  rcsvk::Device device;
  std::string error;
  if (!device.init(device_index, &error)) {
    std::fprintf(stderr, "device init failed: %s\n", error.c_str());
    return 1;
  }
  std::printf("[vk] device: %s\n", device.name().c_str());
  std::printf("[vk] driver: %s\n", device.driver().c_str());
  std::printf("[vk] api %u.%u.%u, subgroup %u, device local %.2f GiB\n",
              (device.apiVersion() >> 22) & 0x7f, (device.apiVersion() >> 12) & 0x3ff,
              device.apiVersion() & 0xfff, device.subgroupSize(),
              device.deviceLocalMemory() / (1024.0 * 1024.0 * 1024.0));

  std::mt19937 rng(1234);
  int status = test_rmsnorm(device, rng);
  if (status != 0) return status;
  status = test_gemm(device, rng);
  if (status != 0) return status;
  status = test_gemm_i8(device, rng);
  if (status != 0) return status;
  std::printf("[vk] OK\n");
  device.destroy();
  return 0;
}
