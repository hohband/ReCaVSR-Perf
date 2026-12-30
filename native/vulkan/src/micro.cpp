// Standalone operator microbenchmark for the ReCaVSR Vulkan runtime.
// Usage:
//   micro --shader <file.spv> --iters N --dispatch X [--buf id=bytes ...] [--u0 v ... --u15 v]
// Buffers are bound at the same descriptor indices the production executor uses,
// so the shaders in shaders/ can be measured without the full pipeline.
#define VK_NO_PROTOTYPES
#define NOMINMAX
#include "runtime.hpp"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>
int main(int argc, char** argv) {
  try {
    std::string shader;
    uint32_t iters = 20, dispatch = 1, dispatch_y = 1;
    std::map<uint32_t, size_t> bufsizes;
    rvk::PC pc;
    for (int i = 1; i < argc; i++) {
      std::string a = argv[i];
      auto next = [&]() { return std::string(argv[++i]); };
      if (a == "--shader") shader = next();
      else if (a == "--iters") iters = std::stoul(next());
      else if (a == "--dispatch") dispatch = std::stoul(next());
      else if (a == "--dispatch_y") dispatch_y = std::stoul(next());
      else if (a == "--buf") { std::string s = next(); auto p = s.find('='); bufsizes[std::stoul(s.substr(0, p))] = std::stoull(s.substr(p + 1)); }
      else if (a.rfind("--u", 0) == 0 && a.size() > 3) { int idx = std::stoi(a.substr(3)); pc[idx] = (uint32_t)std::stoul(next()); }
      else { std::fprintf(stderr, "unknown arg %s\n", a.c_str()); return 1; }
    }
    if (shader.empty()) { std::fprintf(stderr, "usage: micro --shader <spv> ...\n"); return 1; }
    rvk::Runtime rt;
    std::vector<rvk::Buffer> owned(57);
    for (uint32_t id = 0; id < 57; id++) {
      size_t sz = 1 << 20;
      auto it = bufsizes.find(id);
      if (it != bufsizes.end()) sz = it->second;
      owned[id] = rt.alloc(sz, false);
      std::vector<uint8_t> zero(std::min<size_t>(sz, 1 << 20), 0);
      rt.upload(owned[id], zero.data(), zero.size());
    }
    std::vector<rvk::Buffer*> bind;
    for (auto& b : owned) bind.push_back(&b);
    rt.set_buffers(bind);
    uint32_t pipe = rt.pipeline(shader);
    rt.begin();
    rt.dispatch(pipe, pc, dispatch, dispatch_y);
    rt.end();
    auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < iters; i++) { rt.begin(); rt.dispatch(pipe, pc, dispatch, dispatch_y); rt.end(); }
    auto t1 = std::chrono::steady_clock::now();
    double ms = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
    std::printf("{\"shader\":\"%s\",\"iters\":%u,\"dispatch\":%u,\"y\":%u,\"ms_per_iter\":%.4f}\n",
                shader.c_str(), iters, dispatch, dispatch_y, ms);
    return 0;
  } catch (const std::exception& e) { std::fprintf(stderr, "ERROR %s\n", e.what()); return 2; }
}
