#include "recavsr_metal.h"

#include <chrono>
#include <cstdio>
#include <vector>

static void on_progress(void*, uint32_t step, uint32_t total, const char* stage, float p) {
    if (step == 1 || step % 10 == 0 || step == total) {
        std::printf("  [%s] %u/%u (%.0f%%)\n", stage, step, total, p * 100.0f);
    }
}

int main(int argc, char** argv) {
    const char* pkg = (argc > 1) ? argv[1] : "ios/work/pkg_v1/recavsr_ios_v1.bin";
    const char* man = (argc > 2) ? argv[2] : "ios/work/pkg_v1/manifest.json";

    RecaVSRDeviceProfile profile{};
    recavsr_query_device_profile(&profile);
    std::printf("[device] %s (tier=%d, working_set=%.2f GiB)\n",
                profile.device_name,
                static_cast<int>(profile.tier),
                profile.recommended_max_working_set_bytes / (1024.0 * 1024.0 * 1024.0));

    RecaVSRConfig cfg{};
    cfg.package_path = pkg;
    cfg.manifest_path = man;
    cfg.resident_layers = 0; // test pure 0-resident streaming (iPhone 8 GB safe mode)
    cfg.spatial_window_h = 22;
    cfg.spatial_window_w = 40;
    cfg.seed = 42;

    RecaVSRContext* ctx = nullptr;
    auto t0 = std::chrono::steady_clock::now();
    RecaVSRStatus st = recavsr_create(&cfg, &ctx);
    if (st != RECAVSR_OK) {
        std::fprintf(stderr, "recavsr_create failed: %d\n", st);
        return 1;
    }
    double load_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t0).count();
    std::printf("[init]   OK in %.1f ms (0 resident layers, pure mmap streaming)\n", load_ms);

    recavsr_reset_stream(ctx, 480, 640, 42);
    std::vector<uint8_t> dummy_in(21ULL * 480 * 640 * 3, 128);
    std::vector<uint8_t> dummy_out(21ULL * 480 * 640 * 3, 0);

    auto t1 = std::chrono::steady_clock::now();
    st = recavsr_process_video_block(ctx, dummy_in.data(), 21, 480, 640, 21,
                                     dummy_out.data(), on_progress, nullptr);
    double run_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - t1).count();
    std::printf("[run]    status=%d | 30-layer streaming W8A16 pass = %.1f ms\n", st, run_ms);

    recavsr_destroy(ctx);
    return (st == RECAVSR_OK) ? 0 : 2;
}
