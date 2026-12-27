#include "recavsr_metal.h"

#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    const char* metallib = (argc > 1) ? argv[1] : "recavsr_kernels.metallib";

    RecaVSRDeviceProfile profile{};
    RecaVSRStatus st = recavsr_query_device_profile(&profile);
    if (st != RECAVSR_OK) {
        std::fprintf(stderr, "query_device_profile failed: %d\n", st);
        return 1;
    }

    std::printf("[device] %s\n", profile.device_name);
    std::printf("[memory] recommended_working_set=%.2f GiB available=%.2f GiB\n",
                profile.recommended_max_working_set_bytes / (1024.0 * 1024.0 * 1024.0),
                profile.process_available_bytes / (1024.0 * 1024.0 * 1024.0));
    std::printf("[preset] tier=%d resident_layers=%u default_tile=%u max_vid_px=%u\n",
                static_cast<int>(profile.tier),
                profile.default_resident_layers,
                profile.default_image_tile,
                profile.max_video_output_pixels);

    char summary[256] = {0};
    st = recavsr_run_metal_smoke_test(metallib, summary, sizeof(summary));
    std::printf("[smoke]  %s (status=%d)\n", summary, st);
    return (st == RECAVSR_OK) ? 0 : 2;
}
