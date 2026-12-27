#include "weight_streamer.hpp"

#include <cstdio>
#include <cstring>
#include <vector>

int main(int argc, char** argv) {
    const char* path = (argc > 1) ? argv[1] : "ios/work/pkg_v1/recavsr_ios_v1.bin";
    try {
        recavsr::MappedWeightFile wf;
        wf.open(path);

        if (wf.size() < sizeof(recavsr::WeightPackageHeader)) {
            std::fprintf(stderr, "File too small\n");
            return 1;
        }
        recavsr::WeightPackageHeader hdr{};
        std::memcpy(&hdr, wf.ptr(0), sizeof(hdr));

        if (hdr.magic != recavsr::kWeightPackageMagic || hdr.version != recavsr::kWeightPackageVersion) {
            std::fprintf(stderr, "Invalid magic/version: 0x%08x v%u\n", hdr.magic, hdr.version);
            return 2;
        }
        if (hdr.total_file_bytes != wf.size()) {
            std::fprintf(stderr, "Size mismatch: header=%llu actual=%zu\n",
                         static_cast<unsigned long long>(hdr.total_file_bytes), wf.size());
            return 3;
        }

        std::printf("[pkg] OK magic=RCVR v%u layers=%u quant=%u size=%.3f GiB\n",
                    hdr.version, hdr.num_layers, hdr.default_quant_type,
                    hdr.total_file_bytes / (1024.0 * 1024.0 * 1024.0));
        std::printf("[pkg] fdec: offset=%llu bytes=%.2f MiB (aligned=%s)\n",
                    static_cast<unsigned long long>(hdr.flash_decoder_offset),
                    hdr.flash_decoder_bytes / (1024.0 * 1024.0),
                    (hdr.flash_decoder_offset % recavsr::kApplePageSize == 0) ? "yes" : "NO");
        std::printf("[pkg] static: offset=%llu bytes=%.2f MiB (aligned=%s)\n",
                    static_cast<unsigned long long>(hdr.static_assets_offset),
                    hdr.static_assets_bytes / (1024.0 * 1024.0),
                    (hdr.static_assets_offset % recavsr::kApplePageSize == 0) ? "yes" : "NO");

        const auto* table = reinterpret_cast<const recavsr::LayerSliceDesc*>(wf.ptr(hdr.layer_table_offset));
        uint64_t total_layer_bytes = 0;
        for (uint32_t i = 0; i < hdr.num_layers; ++i) {
            const auto& d = table[i];
            if (d.file_offset % recavsr::kApplePageSize != 0 || d.file_offset + d.byte_size > wf.size()) {
                std::fprintf(stderr, "Bad layer %u slice!\n", i);
                return 4;
            }
            total_layer_bytes += d.byte_size;
        }

        // Smoke prefetch + release hint on layer 0
        wf.prefetch_range(table[0].file_offset, table[0].byte_size);
        volatile uint8_t touch = *wf.ptr(table[0].file_offset);
        (void)touch;
        wf.release_range(table[0].file_offset, table[0].byte_size);

        std::printf("[pkg] verified all %u layer slices (all 16KB-aligned, total=%.3f GiB)\n",
                    hdr.num_layers, total_layer_bytes / (1024.0 * 1024.0 * 1024.0));
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 5;
    }
}
