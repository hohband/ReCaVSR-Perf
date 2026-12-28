#pragma once

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    RECAVSR_OK = 0,
    RECAVSR_ERR_INVALID_ARG = -1,
    RECAVSR_ERR_IO = -2,
    RECAVSR_ERR_METAL = -3,
    RECAVSR_ERR_OOM = -4,
    RECAVSR_ERR_CANCELLED = -5,
    RECAVSR_ERR_UNSUPPORTED = -6,
} RecaVSRStatus;

typedef enum {
    RECAVSR_TIER_LOW_MEM_8GB = 0,   // 0-1 resident layers, 512/768 image tile
    RECAVSR_TIER_BALANCED_12GB = 1, // multi resident layers, 768/1024 image tile
    RECAVSR_TIER_DESKTOP_MAC = 2,   // high residency, 1152 image tile
} RecaVSRDeviceTier;

typedef enum {
    RECAVSR_QUANT_BF16 = 0,
    RECAVSR_QUANT_W8A16_G128 = 1,
    RECAVSR_QUANT_W4A16_G128 = 2,
    RECAVSR_QUANT_W4A16_G64 = 3,
} RecaVSRQuantType;

typedef struct {
    RecaVSRDeviceTier tier;
    uint64_t recommended_max_working_set_bytes;
    uint64_t process_available_bytes;
    uint32_t default_resident_layers;
    uint32_t default_image_tile;
    uint32_t max_video_output_pixels;
    char device_name[128];
} RecaVSRDeviceProfile;

typedef struct {
    const char* package_path;    // path to recavsr_ios_v1.bin
    const char* manifest_path;   // path to manifest.json
    uint32_t resident_layers;    // 0 = pure streaming, up to 30
    uint32_t spatial_window_h;   // default 22 tokens
    uint32_t spatial_window_w;   // default 40 tokens
    uint32_t seed;               // default 42
} RecaVSRConfig;

typedef void (*RecaVSRProgressCallback)(
    void* user_data,
    uint32_t step_index,
    uint32_t total_steps,
    const char* stage_label,
    float progress_0_to_1
);

typedef struct RecaVSRContext RecaVSRContext;

// Query current Apple Silicon GPU / memory capabilities and recommended preset.
RecaVSRStatus recavsr_query_device_profile(RecaVSRDeviceProfile* out_profile);

// Lifecycle
RecaVSRStatus recavsr_create(const RecaVSRConfig* cfg, RecaVSRContext** out_ctx);
void recavsr_destroy(RecaVSRContext* ctx);

// Runtime controls (safe to call from main thread on memory warnings)
void recavsr_cancel(RecaVSRContext* ctx);
void recavsr_reset_cancel(RecaVSRContext* ctx);
RecaVSRStatus recavsr_trim_memory(RecaVSRContext* ctx);

// Configure max DiT KV-cache frames for streaming video (0 disables KV-cache for OOM fallback / spatial tiling).
void recavsr_set_video_kv_frames(RecaVSRContext* ctx, uint32_t max_frames);

// Streaming state reset before a new video or image tile
RecaVSRStatus recavsr_reset_stream(
    RecaVSRContext* ctx,
    uint32_t padded_height,
    uint32_t padded_width,
    uint32_t seed
);

// Single-block inference (prefix=21 RGB -> 6 latents, body=8 RGB -> 2 latents)
// rgb_in:  uint8 NHWC [in_frames, padded_h, padded_w, 3]
// rgb_out: uint8 NHWC [valid_out_frames, padded_h, padded_w, 3]
RecaVSRStatus recavsr_process_video_block(
    RecaVSRContext* ctx,
    const uint8_t* rgb_in,
    uint32_t in_frames,
    uint32_t padded_h,
    uint32_t padded_w,
    uint32_t valid_out_frames,
    uint8_t* rgb_out,
    RecaVSRProgressCallback cb,
    void* user_data
);

// Layer-major multi-tile batch inference:
// Streams each of the 30 DiT layers ONCE across all tile_count tiles, cutting SSD I/O
// and weight DRAM traffic by tile_count x while keeping activation memory bounded.
RecaVSRStatus recavsr_process_tiles_batch(
    RecaVSRContext* ctx,
    const uint8_t* const* rgb_in_tiles,
    uint32_t tile_count,
    uint32_t padded_h,
    uint32_t padded_w,
    uint8_t* const* rgb_out_tiles,
    RecaVSRProgressCallback cb,
    void* user_data
);

typedef struct {
    const uint8_t* rgb;
    uint32_t origin_x;
    uint32_t origin_y;
    uint32_t tile_w;
    uint32_t tile_h;
    uint32_t blend_l;
    uint32_t blend_r;
    uint32_t blend_t;
    uint32_t blend_b;
} RecaVSRTileBlendDesc;

// GPU-accelerated linear feather blending of overlapping RGB24 tiles -> cropped out_w x out_h RGB24.
// Replaces CPU float canvas loop (~0.5-1.5s & ~45 MiB Swift array) with <5 ms Metal compute pass.
RecaVSRStatus recavsr_blend_tiles_gpu(
    RecaVSRContext* ctx,
    const RecaVSRTileBlendDesc* tiles,
    uint32_t tile_count,
    uint32_t pad_w,
    uint32_t pad_h,
    uint32_t out_w,
    uint32_t out_h,
    uint32_t feather,
    uint8_t* rgb_out
);

// Internal smoke-test hook for validating Metal shaders & W4A16 dequant math.
RecaVSRStatus recavsr_run_metal_smoke_test(
    const char* metallib_path,
    char* out_summary,
    size_t out_summary_size
);

#ifdef __cplusplus
}
#endif
