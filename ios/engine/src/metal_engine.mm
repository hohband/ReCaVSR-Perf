#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <os/proc.h>

#include "recavsr_metal.h"
#include "arena.hpp"
#include "weight_streamer.hpp"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

RecaVSRStatus recavsr_query_device_profile(RecaVSRDeviceProfile* out_profile) {
    if (!out_profile) return RECAVSR_ERR_INVALID_ARG;
    std::memset(out_profile, 0, sizeof(*out_profile));

    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    if (!dev) return RECAVSR_ERR_METAL;

    uint64_t working_set = [dev recommendedMaxWorkingSetSize];
    uint64_t avail = 0;
#if TARGET_OS_IOS
    avail = static_cast<uint64_t>(os_proc_available_memory());
#else
    avail = working_set;
#endif

    out_profile->recommended_max_working_set_bytes = working_set;
    out_profile->process_available_bytes = avail;
    std::snprintf(out_profile->device_name, sizeof(out_profile->device_name),
                  "%s", dev.name.UTF8String ? dev.name.UTF8String : "Apple GPU");

    constexpr uint64_t kGiB = 1024ULL * 1024ULL * 1024ULL;
    if (working_set >= 14ULL * kGiB) {
        out_profile->tier = RECAVSR_TIER_DESKTOP_MAC;
        out_profile->default_resident_layers = 30;
        out_profile->default_image_tile = 1024;
        out_profile->max_video_output_pixels = 1920 * 1080;
    } else if (avail >= 7ULL * kGiB || working_set >= 8ULL * kGiB) {
        out_profile->tier = RECAVSR_TIER_BALANCED_12GB;
        out_profile->default_resident_layers = 0;
        out_profile->default_image_tile = 1024;
        out_profile->max_video_output_pixels = 1440 * 1080;
    } else {
        out_profile->tier = RECAVSR_TIER_LOW_MEM_8GB;
        out_profile->default_resident_layers = 0;
        out_profile->default_image_tile = 768;
        out_profile->max_video_output_pixels = 1280 * 960;
    }
    return RECAVSR_OK;
}

RecaVSRStatus recavsr_run_metal_smoke_test(
    const char* metallib_path,
    char* out_summary,
    size_t out_summary_size
) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return RECAVSR_ERR_METAL;

        NSError* err = nil;
        NSString* pathStr = [NSString stringWithUTF8String:metallib_path];
        NSURL* url = [NSURL fileURLWithPath:pathStr];
        id<MTLLibrary> lib = nil;
        if ([pathStr.lowercaseString hasSuffix:@".metal"]) {
            NSString* src = [NSString stringWithContentsOfURL:url
                                                     encoding:NSUTF8StringEncoding
                                                        error:&err];
            if (!src) {
                if (out_summary && out_summary_size > 0) {
                    std::snprintf(out_summary, out_summary_size, "read .metal failed: %s",
                                  err.localizedDescription.UTF8String);
                }
                return RECAVSR_ERR_IO;
            }
            lib = [dev newLibraryWithSource:src options:nil error:&err];
        } else {
            lib = [dev newLibraryWithURL:url error:&err];
        }
        if (!lib) {
            if (out_summary && out_summary_size > 0) {
                std::snprintf(out_summary, out_summary_size, "MTLLibrary load failed: %s",
                              err.localizedDescription.UTF8String);
            }
            return RECAVSR_ERR_METAL;
        }

        id<MTLFunction> fn = [lib newFunctionWithName:@"dequant_w4a16_to_f16"];
        if (!fn) return RECAVSR_ERR_METAL;
        id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) return RECAVSR_ERR_METAL;

        const uint32_t N = 64;
        const uint32_t K = 128;
        const uint32_t G = 64;
        const uint32_t k_pairs = K / 2;
        const uint32_t num_groups = K / G;

        recavsr::StaticArena arena(1024 * 1024, 256);
        auto a_w = arena.alloc(N * k_pairs, "w_packed");
        auto a_s = arena.alloc(N * num_groups * sizeof(__fp16), "scales");
        auto a_o = arena.alloc(N * K * sizeof(__fp16), "out_f16");

        id<MTLBuffer> buf = [dev newBufferWithLength:arena.high_water()
                                             options:MTLResourceStorageModeShared];
        if (!buf) return RECAVSR_ERR_OOM;

        auto* base = static_cast<uint8_t*>(buf.contents);
        auto* w_packed = base + a_w.offset;
        auto* scales = reinterpret_cast<__fp16*>(base + a_s.offset);
        auto* out_f16 = reinterpret_cast<__fp16*>(base + a_o.offset);

        // Deterministic synthetic W4 values in [-7..7]
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t g = 0; g < num_groups; ++g) {
                scales[r * num_groups + g] = static_cast<__fp16>(0.01f * (1.0f + float((r + g) % 5)));
            }
            for (uint32_t p = 0; p < k_pairs; ++p) {
                int q0 = int((r * 7 + p * 3) % 15) - 7;
                int q1 = int((r * 5 + p * 11) % 15) - 7;
                w_packed[r * k_pairs + p] = static_cast<uint8_t>((q0 + 8) | ((q1 + 8) << 4));
            }
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:pso];
        [enc setBuffer:buf offset:a_w.offset atIndex:0];
        [enc setBuffer:buf offset:a_s.offset atIndex:1];
        [enc setBuffer:buf offset:a_o.offset atIndex:2];
        [enc setBytes:&N length:sizeof(N) atIndex:3];
        [enc setBytes:&K length:sizeof(K) atIndex:4];
        [enc setBytes:&G length:sizeof(G) atIndex:5];

        MTLSize grid = MTLSizeMake(k_pairs, N, 1);
        MTLSize tg = MTLSizeMake(16, 16, 1);
        [enc dispatchThreads:grid threadsPerThreadgroup:tg];
        [enc endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];

        // Verify exact match against CPU reference
        float max_err = 0.0f;
        for (uint32_t r = 0; r < N; ++r) {
            for (uint32_t p = 0; p < k_pairs; ++p) {
                uint8_t b = w_packed[r * k_pairs + p];
                int q0 = int(b & 0x0Fu) - 8;
                int q1 = int((b >> 4) & 0x0Fu) - 8;
                uint32_t k0 = p * 2;
                uint32_t k1 = k0 + 1;
                float ref0 = float(static_cast<__fp16>(q0) * scales[r * num_groups + k0 / G]);
                float ref1 = float(static_cast<__fp16>(q1) * scales[r * num_groups + k1 / G]);
                max_err = std::max(max_err, std::fabs(float(out_f16[r * K + k0]) - ref0));
                max_err = std::max(max_err, std::fabs(float(out_f16[r * K + k1]) - ref1));
            }
        }

        if (out_summary && out_summary_size > 0) {
            std::snprintf(out_summary, out_summary_size,
                          "OK gpu=%s arena_bytes=%zu max_err=%.6f",
                          dev.name.UTF8String, arena.high_water(), max_err);
        }
        return (max_err <= 1e-3f) ? RECAVSR_OK : RECAVSR_ERR_METAL;
    }
}
