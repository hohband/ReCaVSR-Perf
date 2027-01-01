// ReCaVSR native Vulkan executor (portable compute backend).
//
//   recavsr_vulkan --pack <model pack> --input <raw rgb> --output <raw rgb>
//                   [--frames N] [--width W] [--height H] [--warmup N] [--runs N]
//                   [--json <report>] [--device <index>]
//
// The input file holds T raw RGB frames (uint8, H x W x 3, tightly packed);
// the output file holds the same number of frames at the model output size.

#include <windows.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "rcsrvk/model.hpp"

namespace {

std::vector<uint8_t> read_file(const std::string& path) {
  FILE* f = std::fopen(path.c_str(), "rb");
  if (!f) {
    std::fprintf(stderr, "cannot open %s\n", path.c_str());
    std::exit(2);
  }
  std::fseek(f, 0, SEEK_END);
  long n = std::ftell(f);
  std::fseek(f, 0, SEEK_SET);
  std::vector<uint8_t> data((size_t)n);
  if (n > 0 && std::fread(data.data(), 1, (size_t)n, f) != (size_t)n) {
    std::fprintf(stderr, "short read on %s\n", path.c_str());
    std::exit(2);
  }
  std::fclose(f);
  return data;
}

void write_file(const std::string& path, const void* data, size_t bytes) {
  FILE* f = std::fopen(path.c_str(), "wb");
  if (!f) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(2);
  }
  std::fwrite(data, 1, bytes, f);
  std::fclose(f);
}

}  // namespace

int main(int argc, char** argv) {
  std::string pack_path, input_path, output_path, json_path, latent_dump, hidden_dump, lq_dump;
  int hidden_layers = 4;
  int detail_layer = -1;
  int device_index = -1;
  bool profile_attn = false;
  bool profile_stage = false;
  bool int8_weights = false;
  bool stream_weights = false;
  bool sync_dispatch = true;
  int frames = 61, width = 320, height = 240, warmup = 1, runs = 3;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() -> std::string { return (i + 1 < argc) ? argv[++i] : ""; };
    if (a == "--pack") pack_path = next();
    else if (a == "--input") input_path = next();
    else if (a == "--output") output_path = next();
    else if (a == "--json") json_path = next();
    else if (a == "--dump-latents") latent_dump = next();
    else if (a == "--dump-hidden") hidden_dump = next();
    else if (a == "--dump-hidden-layers") hidden_layers = std::atoi(next().c_str());
    else if (a == "--dump-detail-layer") detail_layer = std::atoi(next().c_str());
    else if (a == "--profile-attn") profile_attn = true;
    else if (a == "--profile-stage") profile_stage = true;
    else if (a == "--dump-lq") lq_dump = next();
    else if (a == "--int8-weights") int8_weights = true;
    else if (a == "--stream-weights") stream_weights = true;
    else if (a == "--no-sync-dispatch") sync_dispatch = false;
    else if (a == "--sync-dispatch") sync_dispatch = true;
    else if (a == "--frames") frames = std::atoi(next().c_str());
    else if (a == "--width") width = std::atoi(next().c_str());
    else if (a == "--height") height = std::atoi(next().c_str());
    else if (a == "--warmup") warmup = std::atoi(next().c_str());
    else if (a == "--runs") runs = std::atoi(next().c_str());
  }
  if (pack_path.empty() || input_path.empty() || output_path.empty()) {
    std::fprintf(stderr,
                 "usage: %s --pack <pack> --input <raw> --output <raw> [--frames N]\n"
                 "          [--width W] [--height H] [--warmup N] [--runs N] [--json <file>]\n",
                 argv[0]);
    return 2;
  }

  rcsvk::Executor exec;
  std::string error;
  exec.set_int8_weights(int8_weights);
  exec.set_stream_weights(stream_weights);
  exec.set_sync_dispatch(sync_dispatch);
  if (!exec.init(pack_path, &error)) {
    std::fprintf(stderr, "init failed: %s\n", error.c_str());
    return 3;
  }
  if (!latent_dump.empty()) {
    exec.set_latent_dump(latent_dump);
    ::CreateDirectoryA(latent_dump.c_str(), nullptr);
  }
  if (!hidden_dump.empty()) {
    exec.set_hidden_dump(hidden_dump, hidden_layers);
    exec.set_detail_layer(detail_layer);
    ::CreateDirectoryA(hidden_dump.c_str(), nullptr);
  }
  exec.set_profile_attention(profile_attn);
  exec.set_profile_stages(profile_stage);
  if (!lq_dump.empty()) {
    exec.set_lq_dump(lq_dump);
    ::CreateDirectoryA(lq_dump.c_str(), nullptr);
  }
  const int out_h = exec.out_h();
  const int out_w = exec.out_w();

  std::vector<uint8_t> in = read_file(input_path);
  const size_t need = (size_t)frames * height * width * 3;
  if (in.size() < need) {
    std::fprintf(stderr, "input too short: %zu < %zu\n", in.size(), need);
    return 4;
  }
  std::vector<uint8_t> out((size_t)frames * out_h * out_w * 3);

  std::vector<double> steady;
  for (int i = 0; i < warmup + runs; ++i) {
    const auto t0 = std::chrono::steady_clock::now();
    if (!exec.run(in.data(), frames, height, width, out.data(), true)) {
      std::fprintf(stderr, "run failed: %s\n", exec.last_error());
      return 5;
    }
    const auto t1 = std::chrono::steady_clock::now();
    const double s = std::chrono::duration<double>(t1 - t0).count();
    std::printf("[recavsr_vulkan] %s run %d: %.3f s\n", i < warmup ? "warmup" : "steady", i + 1,
                s);
    std::fflush(stdout);
    if (i >= warmup) steady.push_back(s);
  }
  write_file(output_path, out.data(), out.size());

  std::vector<double> sorted = steady;
  std::sort(sorted.begin(), sorted.end());
  const double median = sorted.empty() ? 0.0 : sorted[sorted.size() / 2];
  std::printf("[recavsr_vulkan] steady median %.3f s (min %.3f, max %.3f), fps %.3f\n", median,
              sorted.empty() ? 0.0 : sorted.front(), sorted.empty() ? 0.0 : sorted.back(),
              median > 0 ? frames / median : 0.0);
  if (!json_path.empty()) {
    FILE* f = std::fopen(json_path.c_str(), "w");
    if (f) {
      std::fprintf(f, "{\n  \"frames\": %d,\n  \"out_h\": %d,\n  \"out_w\": %d,\n", frames, out_h,
                   out_w);
      std::fprintf(f, "  \"steady_s\": [");
      for (size_t i = 0; i < steady.size(); ++i) std::fprintf(f, "%s%.6f", i ? ", " : "", steady[i]);
      std::fprintf(f, "],\n  \"median_s\": %.6f\n}\n", median);
      std::fclose(f);
    }
  }
  exec.destroy();
  return 0;
}
