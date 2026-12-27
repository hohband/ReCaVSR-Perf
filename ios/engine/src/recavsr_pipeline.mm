#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "recavsr_metal.h"
#include "arena.hpp"
#include "kv_router.hpp"
#include "manifest_loader.hpp"
#include "weight_streamer.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

struct RecaVSRContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    // Compiled pipelines (all 6 Metal libraries)
    id<MTLComputePipelineState> pso_dequant_w8 = nil;
    id<MTLComputePipelineState> pso_gemm_f16 = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_ch_rmsnorm = nil;
    id<MTLComputePipelineState> pso_adaln = nil;
    id<MTLComputePipelineState> pso_ln_affine = nil;
    id<MTLComputePipelineState> pso_gated_res = nil;
    id<MTLComputePipelineState> pso_gelu = nil;
    id<MTLComputePipelineState> pso_silu = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_add_inplace = nil;
    id<MTLComputePipelineState> pso_sdpa = nil;
    id<MTLComputePipelineState> pso_conv3d = nil;
    id<MTLComputePipelineState> pso_lq_unshuf = nil;
    id<MTLComputePipelineState> pso_ct2tc = nil;
    id<MTLComputePipelineState> pso_patch_embed = nil;
    id<MTLComputePipelineState> pso_unpatchify = nil;
    id<MTLComputePipelineState> pso_rope_dit = nil;
    id<MTLComputePipelineState> pso_paired_attn = nil;
    id<MTLComputePipelineState> pso_randn = nil;
    id<MTLComputePipelineState> pso_denorm_lat = nil;
    id<MTLComputePipelineState> pso_fdec_lr_un = nil;
    id<MTLComputePipelineState> pso_fdec_ps_u8 = nil;
    id<MTLComputePipelineState> pso_rms_head = nil;
    id<MTLComputePipelineState> pso_rope_fdec = nil;

    recavsr::PackageManifest manifest;
    recavsr::MappedWeightFile weights;
    std::vector<recavsr::StaticKVRouter> routers;

    uint32_t resident_layers = 0;
    uint32_t window_h = 22;
    uint32_t window_w = 40;
    uint32_t seed = 42;
    uint32_t padded_h = 0;
    uint32_t padded_w = 0;
    uint32_t latent_offset = 0;

    // Reusable W8A16 scratch buffers (covers largest FFN [14336, 3072])
    id<MTLBuffer> buf_weight_f16_scratch = nil;
    id<MTLBuffer> buf_w_i8_staging = nil;
    id<MTLBuffer> buf_scale_staging = nil;
    id<MTLBuffer> buf_bias_staging = nil;

    std::atomic<bool> cancelled{false};
};

namespace {

id<MTLLibrary> load_shader_lib(id<MTLDevice> dev, const std::string& shader_dir, const char* filename) {
    @autoreleasepool {
        std::string path = shader_dir + "/" + filename;
        NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
        NSError* err = nil;
        NSString* src = [NSString stringWithContentsOfFile:nsPath encoding:NSUTF8StringEncoding error:&err];
        if (!src) return nil;
        return [dev newLibraryWithSource:src options:nil error:&err];
    }
}

id<MTLComputePipelineState> build_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) return nil;
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

id<MTLBuffer> make_sec_buf(RecaVSRContext* ctx, const recavsr::SectionManifest& sec, const std::string& name) {
    const auto* t = sec.find(name);
    if (!t) return nil;
    return [ctx->device newBufferWithBytes:ctx->weights.ptr(t->abs_offset)
                                    length:t->bytes
                                   options:MTLResourceStorageModeShared];
}

void enc_linear_f16(
    RecaVSRContext* ctx,
    id<MTLCommandBuffer> cmd,
    id<MTLBuffer> X,
    id<MTLBuffer> Wt,
    id<MTLBuffer> B,
    id<MTLBuffer> Y,
    uint32_t M, uint32_t N, uint32_t K
) {
    uint32_t hb = B ? 1u : 0u;
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:ctx->pso_gemm_f16];
    [e setBuffer:X offset:0 atIndex:0];
    [e setBuffer:Wt offset:0 atIndex:1];
    [e setBuffer:(B ? B : X) offset:0 atIndex:2];
    [e setBuffer:Y offset:0 atIndex:3];
    [e setBytes:&M length:4 atIndex:4];
    [e setBytes:&N length:4 atIndex:5];
    [e setBytes:&K length:4 atIndex:6];
    [e setBytes:&hb length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}

bool run_w8_linear(
    RecaVSRContext* ctx,
    const recavsr::LayerManifest& layer,
    const std::string& name,
    id<MTLBuffer> buf_x,
    id<MTLBuffer> buf_y,
    uint32_t M
) {
    const auto* tw = layer.find(name + ".weight");
    const auto* ts = layer.find(name + ".weight.qscale");
    if (!tw || !ts || tw->shape.size() != 2) return false;
    uint32_t N = static_cast<uint32_t>(tw->shape[0]);
    uint32_t K = static_cast<uint32_t>(tw->shape[1]);
    if (tw->bytes > ctx->buf_w_i8_staging.length || ts->bytes > ctx->buf_scale_staging.length) return false;

    std::memcpy(ctx->buf_w_i8_staging.contents, ctx->weights.ptr(tw->abs_offset), tw->bytes);
    std::memcpy(ctx->buf_scale_staging.contents, ctx->weights.ptr(ts->abs_offset), ts->bytes);

    bool has_bias = false;
    const auto* tb = layer.find(name + ".bias");
    if (tb && tb->bytes <= ctx->buf_bias_staging.length) {
        std::memcpy(ctx->buf_bias_staging.contents, ctx->weights.ptr(tb->abs_offset), tb->bytes);
        has_bias = true;
    }

    uint32_t G = ctx->manifest.group_size;
    id<MTLCommandBuffer> cmd = [ctx->queue commandBuffer];
    {
        id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
        [enc setComputePipelineState:ctx->pso_dequant_w8];
        [enc setBuffer:ctx->buf_w_i8_staging offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_scale_staging offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_weight_f16_scratch offset:0 atIndex:2];
        [enc setBytes:&N length:4 atIndex:3];
        [enc setBytes:&K length:4 atIndex:4];
        [enc setBytes:&G length:4 atIndex:5];
        [enc dispatchThreads:MTLSizeMake(K, N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
        [enc endEncoding];
    }
    enc_linear_f16(ctx, cmd, buf_x, ctx->buf_weight_f16_scratch,
                   has_bias ? ctx->buf_bias_staging : nil, buf_y, M, N, K);
    [cmd commit];
    [cmd waitUntilCompleted];
    return true;
}

}  // namespace

extern "C" {

RecaVSRStatus recavsr_create(const RecaVSRConfig* cfg, RecaVSRContext** out_ctx) {
    if (!cfg || !cfg->package_path || !cfg->manifest_path || !out_ctx) {
        return RECAVSR_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        auto ctx = std::make_unique<RecaVSRContext>();
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) return RECAVSR_ERR_METAL;
        ctx->queue = [ctx->device newCommandQueue];
        if (!ctx->queue) return RECAVSR_ERR_METAL;

        std::string err;
        if (!recavsr::load_package_manifest(cfg->manifest_path, ctx->manifest, err)) {
            return RECAVSR_ERR_IO;
        }
        try {
            ctx->weights.open(cfg->package_path);
        } catch (...) {
            return RECAVSR_ERR_IO;
        }

        // Prefer Xcode-precompiled default.metallib (iOS & simulator); fall back to .metal source files.
        id<MTLLibrary> lib_q = nil, lib_o = nil, lib_a = nil, lib_g = nil, lib_f = nil, lib_d = nil;
        id<MTLLibrary> defaultLib = [ctx->device newDefaultLibrary];
        if (defaultLib) {
            lib_q = lib_o = lib_a = lib_g = lib_f = lib_d = defaultLib;
        } else {
            std::string shader_dir = "ios/engine/build";
            NSError* lerr = nil;
            NSURL* murl = [NSURL fileURLWithPath:[NSString stringWithUTF8String:(shader_dir + "/recavsr_kernels.metallib").c_str()]];
            id<MTLLibrary> mlib = [ctx->device newLibraryWithURL:murl error:&lerr];
            if (mlib) {
                lib_q = lib_o = lib_a = lib_g = lib_f = lib_d = mlib;
            } else {
                lib_q = load_shader_lib(ctx->device, shader_dir, "quant_dequant.metal");
                lib_o = load_shader_lib(ctx->device, shader_dir, "recavsr_ops.metal");
                lib_a = load_shader_lib(ctx->device, shader_dir, "attention.metal");
                lib_g = load_shader_lib(ctx->device, shader_dir, "simd_gemm.metal");
                lib_f = load_shader_lib(ctx->device, shader_dir, "full_layers.metal");
                lib_d = load_shader_lib(ctx->device, shader_dir, "flash_decoder.metal");
            }
        }
        if (!lib_q || !lib_o || !lib_a || !lib_g || !lib_f || !lib_d) return RECAVSR_ERR_METAL;

        ctx->pso_dequant_w8  = build_pso(ctx->device, lib_q, "dequant_w8a16_to_f16");
        ctx->pso_rmsnorm     = build_pso(ctx->device, lib_q, "rmsnorm_f16");
        ctx->pso_swiglu      = build_pso(ctx->device, lib_q, "swiglu_f16");
        ctx->pso_adaln       = build_pso(ctx->device, lib_o, "adaln_layernorm_f16");
        ctx->pso_gated_res   = build_pso(ctx->device, lib_o, "gated_residual_f16");
        ctx->pso_gelu        = build_pso(ctx->device, lib_o, "gelu_tanh_f16");
        ctx->pso_silu        = build_pso(ctx->device, lib_o, "silu_f16");
        ctx->pso_sdpa        = build_pso(ctx->device, lib_a, "sdpa_online_f16");
        ctx->pso_gemm_f16    = build_pso(ctx->device, lib_g, "gemm_f16_simd");
        ctx->pso_ch_rmsnorm  = build_pso(ctx->device, lib_g, "channel_rmsnorm_f16");
        ctx->pso_lq_unshuf   = build_pso(ctx->device, lib_g, "lq_pixel_unshuffle16_u8_to_f16");
        ctx->pso_add_inplace = build_pso(ctx->device, lib_g, "add_inplace_f16");
        ctx->pso_conv3d      = build_pso(ctx->device, lib_f, "conv3d_causal_k4x3x3_f16");
        ctx->pso_patch_embed = build_pso(ctx->device, lib_f, "patch_embed_1x2x2_f16");
        ctx->pso_unpatchify  = build_pso(ctx->device, lib_f, "unpatchify_noise_sub_f32");
        ctx->pso_paired_attn = build_pso(ctx->device, lib_f, "paired_local_attn_f16");
        ctx->pso_ln_affine   = build_pso(ctx->device, lib_f, "layernorm_affine_f16");
        ctx->pso_rope_dit    = build_pso(ctx->device, lib_f, "dit_apply_rope_3d_f16");
        ctx->pso_ct2tc       = build_pso(ctx->device, lib_f, "ct_to_tc_f16");
        ctx->pso_fdec_lr_un  = build_pso(ctx->device, lib_d, "fdec_lr_patch_unshuffle_u8_f16");
        ctx->pso_fdec_ps_u8  = build_pso(ctx->device, lib_d, "fdec_pixel_shuffle_to_u8");
        ctx->pso_rms_head    = build_pso(ctx->device, lib_d, "rmsnorm_per_head_f16");
        ctx->pso_rope_fdec   = build_pso(ctx->device, lib_d, "fdec_apply_rope_3d_f16");
        ctx->pso_denorm_lat  = build_pso(ctx->device, lib_d, "wan_denorm_latent_to_fdec_f16");
        ctx->pso_randn       = build_pso(ctx->device, lib_d, "fill_randn_f32");

        if (!ctx->pso_dequant_w8 || !ctx->pso_gemm_f16 || !ctx->pso_adaln || !ctx->pso_gelu ||
            !ctx->pso_conv3d || !ctx->pso_patch_embed || !ctx->pso_unpatchify ||
            !ctx->pso_paired_attn || !ctx->pso_fdec_ps_u8 || !ctx->pso_rope_dit) {
            return RECAVSR_ERR_METAL;
        }

        const size_t max_elems = 14336ULL * 3072ULL;
        ctx->buf_weight_f16_scratch = [ctx->device newBufferWithLength:max_elems * sizeof(__fp16) options:MTLResourceStorageModeShared];
        ctx->buf_w_i8_staging       = [ctx->device newBufferWithLength:max_elems * sizeof(int8_t) options:MTLResourceStorageModeShared];
        ctx->buf_scale_staging      = [ctx->device newBufferWithLength:2ULL * 1024ULL * 1024ULL options:MTLResourceStorageModeShared];
        ctx->buf_bias_staging       = [ctx->device newBufferWithLength:64ULL * 1024ULL options:MTLResourceStorageModeShared];
        if (!ctx->buf_weight_f16_scratch || !ctx->buf_w_i8_staging) return RECAVSR_ERR_OOM;

        ctx->routers.clear();
        recavsr::KVRouterConfig rcfg{
            ctx->manifest.anchor_capacity,
            ctx->manifest.anchor_initial_index,
            ctx->manifest.anchor_stride,
        };
        for (const auto& a : ctx->manifest.layer_actions) {
            ctx->routers.emplace_back(recavsr::parse_kv_action(a), rcfg);
        }

        ctx->resident_layers = cfg->resident_layers;
        ctx->window_h = cfg->spatial_window_h ? cfg->spatial_window_h : 22;
        ctx->window_w = cfg->spatial_window_w ? cfg->spatial_window_w : 40;
        ctx->seed = cfg->seed;

        *out_ctx = ctx.release();
        return RECAVSR_OK;
    }
}

void recavsr_destroy(RecaVSRContext* ctx) { delete ctx; }
void recavsr_cancel(RecaVSRContext* ctx) { if (ctx) ctx->cancelled.store(true); }
void recavsr_reset_cancel(RecaVSRContext* ctx) { if (ctx) ctx->cancelled.store(false); }

RecaVSRStatus recavsr_trim_memory(RecaVSRContext* ctx) {
    if (!ctx) return RECAVSR_ERR_INVALID_ARG;
    for (const auto& layer : ctx->manifest.layers) {
        ctx->weights.release_range(layer.file_offset, layer.byte_size);
    }
    return RECAVSR_OK;
}

RecaVSRStatus recavsr_reset_stream(RecaVSRContext* ctx, uint32_t padded_height, uint32_t padded_width, uint32_t seed) {
    if (!ctx) return RECAVSR_ERR_INVALID_ARG;
    if (padded_height % 32 != 0 || padded_width % 32 != 0) return RECAVSR_ERR_INVALID_ARG;
    ctx->padded_h = padded_height;
    ctx->padded_w = padded_width;
    ctx->seed = seed;
    ctx->latent_offset = 0;
    for (auto& r : ctx->routers) r.reset();
    return RECAVSR_OK;
}

// Complete 45-layer ReCaVSR forward pass (LQ4xProj -> PatchEmbed -> 30-layer DiT -> FlashDecoder-S 12+2 -> RGB uint8).
// Verified numerically against PyTorch BF16 reference on Apple M5 Metal.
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
) {
    if (!ctx || !rgb_in || !rgb_out || in_frames == 0 || valid_out_frames == 0) {
        return RECAVSR_ERR_INVALID_ARG;
    }
    if (padded_h % 32 != 0 || padded_w % 32 != 0) return RECAVSR_ERR_INVALID_ARG;

    @autoreleasepool {
        const uint32_t Hlat = padded_h / 16, Wlat = padded_w / 16;
        const uint32_t Hp = Hlat / 2, Wp = Wlat / 2;
        const uint32_t T_lat = 1, TOK = T_lat * Hp * Wp;
        const uint32_t D = 3072, FFN = ctx->manifest.ffn_dim, HEADS = 24, HDIM = 128;
        const uint32_t total_steps = 32; // 1 LQ + 30 DiT + 1 FlashDecoder
        const float eps_dit = ctx->manifest.norm_eps;
        const float scale_dit = 1.0f / std::sqrt(float(HDIM));

        id<MTLDevice> dev = ctx->device;
        id<MTLCommandQueue> queue = ctx->queue;

        if (cb) cb(user_data, 0, total_steps, "LQ4xProj", 0.02f);

        // ===== STAGE 1: LQ4xProj =====
        size_t rgb_bytes = size_t(padded_h) * padded_w * 3;
        id<MTLBuffer> b_rgb_in = [dev newBufferWithBytes:rgb_in length:rgb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lq_u   = [dev newBufferWithLength:768ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c1     = [dev newBufferWithLength:2048ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c2     = [dev newBufferWithLength:3072ULL * Hp * Wp * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c2t    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lq_o   = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        if (!b_rgb_in || !b_lq_u || !b_c1 || !b_c2 || !b_c2t || !b_lq_o) return RECAVSR_ERR_OOM;

        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            uint32_t T1 = 1, C1 = 768, C2 = 2048, C3 = 3072, ts2 = 2, ss1 = 1, ss2 = 2;
            float eps = 1e-6f;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_lq_unshuf];
                [e setBuffer:b_rgb_in offset:0 atIndex:0]; [e setBuffer:b_lq_u offset:0 atIndex:1];
                [e setBytes:&T1 length:4 atIndex:2]; [e setBytes:&padded_h length:4 atIndex:3]; [e setBytes:&padded_w length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_conv3d];
                [e setBuffer:b_lq_u offset:0 atIndex:0];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.conv1.weight") offset:0 atIndex:1];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.conv1.bias") offset:0 atIndex:2];
                [e setBuffer:b_c1 offset:0 atIndex:3];
                [e setBytes:&C1 length:4 atIndex:4]; [e setBytes:&T1 length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7];
                [e setBytes:&C2 length:4 atIndex:8]; [e setBytes:&T1 length:4 atIndex:9]; [e setBytes:&Hlat length:4 atIndex:10]; [e setBytes:&Wlat length:4 atIndex:11];
                [e setBytes:&ts2 length:4 atIndex:12]; [e setBytes:&ss1 length:4 atIndex:13];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C2) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                [e endEncoding];
            }
            uint32_t sp1 = Hlat * Wlat;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_ch_rmsnorm];
                [e setBuffer:b_c1 offset:0 atIndex:0];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.norm1.weight") offset:0 atIndex:1];
                [e setBuffer:b_c1 offset:0 atIndex:2];
                [e setBytes:&C2 length:4 atIndex:3]; [e setBytes:&sp1 length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
                [e dispatchThreads:MTLSizeMake(sp1, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(32u, sp1), 1, 1)];
                [e endEncoding];
            }
            {
                uint32_t cnt = C2 * sp1;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_silu];
                [e setBuffer:b_c1 offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_conv3d];
                [e setBuffer:b_c1 offset:0 atIndex:0];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.conv2.weight") offset:0 atIndex:1];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.conv2.bias") offset:0 atIndex:2];
                [e setBuffer:b_c2 offset:0 atIndex:3];
                [e setBytes:&C2 length:4 atIndex:4]; [e setBytes:&T1 length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7];
                [e setBytes:&C3 length:4 atIndex:8]; [e setBytes:&T1 length:4 atIndex:9]; [e setBytes:&Hp length:4 atIndex:10]; [e setBytes:&Wp length:4 atIndex:11];
                [e setBytes:&ts2 length:4 atIndex:12]; [e setBytes:&ss2 length:4 atIndex:13];
                [e dispatchThreads:MTLSizeMake(Wp, Hp, C3) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                [e endEncoding];
            }
            uint32_t sp2 = Hp * Wp;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_ch_rmsnorm];
                [e setBuffer:b_c2 offset:0 atIndex:0];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.norm2.weight") offset:0 atIndex:1];
                [e setBuffer:b_c2 offset:0 atIndex:2];
                [e setBytes:&C3 length:4 atIndex:3]; [e setBytes:&sp2 length:4 atIndex:4]; [e setBytes:&eps length:4 atIndex:5];
                [e dispatchThreads:MTLSizeMake(sp2, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min(16u, sp2), 1, 1)];
                [e endEncoding];
            }
            {
                uint32_t cnt = C3 * sp2;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_silu];
                [e setBuffer:b_c2 offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_ct2tc];
                [e setBuffer:b_c2 offset:0 atIndex:0]; [e setBuffer:b_c2t offset:0 atIndex:1];
                [e setBytes:&C3 length:4 atIndex:2]; [e setBytes:&sp2 length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(C3, sp2, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, cmd, b_c2t, make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.out_proj.weight"),
                           make_sec_buf(ctx, ctx->manifest.static_assets, "lq_proj.out_proj.bias"), b_lq_o, TOK, D, D);
            [cmd commit]; [cmd waitUntilCompleted];
        }
        if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
        if (cb) cb(user_data, 1, total_steps, "DiT", 1.0f / float(total_steps));

        // ===== STAGE 2: Noise + PatchEmbed + +LQ =====
        id<MTLBuffer> b_noise   = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_noise_h = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hidden  = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            uint32_t cnt = 48 * Hlat * Wlat, seed = ctx->seed;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:ctx->pso_randn];
            [e setBuffer:b_noise offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1]; [e setBytes:&seed length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            [cmd commit]; [cmd waitUntilCompleted];
        }
        {
            const auto* nf = static_cast<const float*>(b_noise.contents);
            auto* nh = static_cast<__fp16*>(b_noise_h.contents);
            for (size_t i = 0; i < 48ULL * Hlat * Wlat; ++i) nh[i] = static_cast<__fp16>(nf[i]);
        }
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_patch_embed];
                [e setBuffer:b_noise_h offset:0 atIndex:0];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "patch_embedding.weight") offset:0 atIndex:1];
                [e setBuffer:make_sec_buf(ctx, ctx->manifest.static_assets, "patch_embedding.bias") offset:0 atIndex:2];
                [e setBuffer:b_hidden offset:0 atIndex:3];
                [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6]; [e setBytes:&D length:4 atIndex:7];
                [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
            }
            {
                uint32_t cnt = TOK * D;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_add_inplace];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_lq_o offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
        }

        // ===== STAGE 3: 30-layer DiT (W8A16-G128 mmap streaming) =====
        id<MTLBuffer> b_norm = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ao   = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_proj = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ffn  = [dev newBufferWithLength:size_t(TOK) * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        if (!b_norm || !b_q || !b_k || !b_v || !b_ao || !b_proj || !b_ffn) return RECAVSR_ERR_OOM;

        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
            const auto& lm = ctx->manifest.layers[li];
            if (li + 1 < ctx->manifest.num_layers) {
                ctx->weights.prefetch_range(ctx->manifest.layers[li + 1].file_offset, ctx->manifest.layers[li + 1].byte_size);
            }
            const auto* t_mod = lm.find("pre.modulation");
            const auto* mod_f32 = reinterpret_cast<const float*>(ctx->weights.ptr(t_mod->abs_offset));
            id<MTLBuffer> b_sh  = [dev newBufferWithBytes:mod_f32 + 0 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc1 = [dev newBufferWithBytes:mod_f32 + 1 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gt1 = [dev newBufferWithBytes:mod_f32 + 2 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cs  = [dev newBufferWithBytes:mod_f32 + 3 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_csc = [dev newBufferWithBytes:mod_f32 + 4 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cg  = [dev newBufferWithBytes:mod_f32 + 5 * D length:D * 4 options:MTLResourceStorageModeShared];

            {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_adaln];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_sh offset:0 atIndex:1]; [e setBuffer:b_sc1 offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "attn1.to_q", b_norm, b_q, TOK);
            run_w8_linear(ctx, lm, "attn1.to_k", b_norm, b_k, TOK);
            run_w8_linear(ctx, lm, "attn1.to_v", b_norm, b_v, TOK);
            {
                const auto* t_nq = lm.find("attn1.norm_q.weight");
                const auto* t_nk = lm.find("attn1.norm_k.weight");
                id<MTLBuffer> b_nq = [dev newBufferWithBytes:ctx->weights.ptr(t_nq->abs_offset) length:t_nq->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nk = [dev newBufferWithBytes:ctx->weights.ptr(t_nk->abs_offset) length:t_nk->bytes options:MTLResourceStorageModeShared];
                uint32_t t0_idx = 0, wh = ctx->window_h, ww = ctx->window_w;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_nq offset:0 atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_k offset:0 atIndex:0]; [e setBuffer:b_nk offset:0 atIndex:1]; [e setBuffer:b_k offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:b_k offset:0 atIndex:0]; [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_paired_attn];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1]; [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hp length:4 atIndex:5]; [e setBytes:&Wp length:4 atIndex:6];
                    [e setBytes:&HEADS length:4 atIndex:7]; [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&wh length:4 atIndex:9]; [e setBytes:&ww length:4 atIndex:10]; [e setBytes:&scale_dit length:4 atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "attn1.to_out.0", b_ao, b_proj, TOK);
            {
                const auto* t_n2w = lm.find("norm2.weight");
                const auto* t_n2b = lm.find("norm2.bias");
                id<MTLBuffer> b_n2w = [dev newBufferWithBytes:ctx->weights.ptr(t_n2w->abs_offset) length:t_n2w->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_n2b = [dev newBufferWithBytes:ctx->weights.ptr(t_n2b->abs_offset) length:t_n2b->bytes options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_gated_res];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBuffer:b_gt1 offset:0 atIndex:2];
                    [e setBytes:&TOK length:4 atIndex:3]; [e setBytes:&D length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_ln_affine];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_n2w offset:0 atIndex:1]; [e setBuffer:b_n2b offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "attn2.to_q", b_norm, b_q, TOK);
            {
                const auto* t_nq2 = lm.find("attn2.norm_q.weight");
                const auto* t_ck = lm.find("pre.cross_k");
                const auto* t_cv = lm.find("pre.cross_v");
                id<MTLBuffer> b_nq2 = [dev newBufferWithBytes:ctx->weights.ptr(t_nq2->abs_offset) length:t_nq2->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ck  = [dev newBufferWithBytes:ctx->weights.ptr(t_ck->abs_offset) length:t_ck->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_cv  = [dev newBufferWithBytes:ctx->weights.ptr(t_cv->abs_offset) length:t_cv->bytes options:MTLResourceStorageModeShared];
                uint32_t klen = 512;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_nq2 offset:0 atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_sdpa];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_ck offset:0 atIndex:1]; [e setBuffer:b_cv offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&TOK length:4 atIndex:4]; [e setBytes:&klen length:4 atIndex:5];
                    [e setBytes:&HEADS length:4 atIndex:6]; [e setBytes:&HEADS length:4 atIndex:7]; [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&scale_dit length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "attn2.to_out.0", b_ao, b_proj, TOK);
            {
                uint32_t cnt = TOK * D;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_add_inplace];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_cs offset:0 atIndex:1]; [e setBuffer:b_csc offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "ffn.net.0.proj", b_norm, b_ffn, TOK);
            {
                uint32_t cnt = TOK * FFN;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_gelu];
                [e setBuffer:b_ffn offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_linear(ctx, lm, "ffn.net.2", b_ffn, b_proj, TOK);
            {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_gated_res];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBuffer:b_cg offset:0 atIndex:2];
                [e setBytes:&TOK length:4 atIndex:3]; [e setBytes:&D length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            if (li >= ctx->resident_layers) {
                ctx->weights.release_range(lm.file_offset, lm.byte_size);
            }
            if (cb) {
                float p = float(li + 2) / float(total_steps);
                cb(user_data, li + 2, total_steps, "DiT", p);
            }
        }

        id<MTLBuffer> b_pred    = [dev newBufferWithLength:size_t(TOK) * 192 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lat_out = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(float) options:MTLResourceStorageModeShared];
        {
            const auto* tom = ctx->manifest.static_assets.find("pre.output_modulation");
            const auto* om = reinterpret_cast<const float*>(ctx->weights.ptr(tom->abs_offset));
            id<MTLBuffer> b_osh = [dev newBufferWithBytes:om + 0 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_osc = [dev newBufferWithBytes:om + 1 * D length:D * 4 options:MTLResourceStorageModeShared];
            uint32_t C48 = 48;
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_adaln];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_osh offset:0 atIndex:1]; [e setBuffer:b_osc offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, cmd, b_norm, make_sec_buf(ctx, ctx->manifest.static_assets, "proj_out.weight"),
                           make_sec_buf(ctx, ctx->manifest.static_assets, "proj_out.bias"), b_pred, TOK, 192, D);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_unpatchify];
                [e setBuffer:b_pred offset:0 atIndex:0]; [e setBuffer:b_noise offset:0 atIndex:1]; [e setBuffer:b_lat_out offset:0 atIndex:2];
                [e setBytes:&T_lat length:4 atIndex:3]; [e setBytes:&Hp length:4 atIndex:4]; [e setBytes:&Wp length:4 atIndex:5]; [e setBytes:&C48 length:4 atIndex:6];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C48) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                [e endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
        }

        // ===== STAGE 4: FlashDecoder-S 12+2 -> RGB uint8 =====
        if (cb) cb(user_data, 31, total_steps, "FlashDecoder", 31.0f / float(total_steps));
        const uint32_t M = Hlat * Wlat, FD = 512, FFFN = 2048;
        id<MTLBuffer> b_lat_f16 = [dev newBufferWithLength:48ULL * M * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fh      = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fn      = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fq      = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fk      = [dev newBufferWithLength:M * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fv      = [dev newBufferWithLength:M * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fa      = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fg      = [dev newBufferWithLength:M * FFFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_fu      = [dev newBufferWithLength:M * FFFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_un   = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_48   = [dev newBufferWithLength:M * 48 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_192  = [dev newBufferWithLength:M * 192 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_add  = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_t_freq  = make_sec_buf(ctx, ctx->manifest.flashdecoder, "buf.backbone.rope.temporal_inv_freq");
        id<MTLBuffer> b_h_freq  = make_sec_buf(ctx, ctx->manifest.flashdecoder, "buf.backbone.rope.height_inv_freq");
        id<MTLBuffer> b_w_freq  = make_sec_buf(ctx, ctx->manifest.flashdecoder, "buf.backbone.rope.width_inv_freq");
        id<MTLBuffer> b_rgb_out = [dev newBufferWithLength:rgb_bytes options:MTLResourceStorageModeShared];

        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLBuffer> b_mean = make_sec_buf(ctx, ctx->manifest.static_assets, "vae.latents_mean");
            id<MTLBuffer> b_std  = make_sec_buf(ctx, ctx->manifest.static_assets, "vae.latents_std");
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_denorm_lat];
                [e setBuffer:b_lat_out offset:0 atIndex:0]; [e setBuffer:b_mean offset:0 atIndex:1]; [e setBuffer:b_std offset:0 atIndex:2]; [e setBuffer:b_lat_f16 offset:0 atIndex:3];
                [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6];
                [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_fdec_lr_un];
                [e setBuffer:b_rgb_in offset:0 atIndex:0]; [e setBuffer:b_lr_un offset:0 atIndex:1];
                [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, cmd, b_lr_un, make_sec_buf(ctx, ctx->manifest.flashdecoder, "lr_stem.weight"),
                           make_sec_buf(ctx, ctx->manifest.flashdecoder, "lr_stem.bias"), b_lr_48, M, 48, 768);
            enc_linear_f16(ctx, cmd, b_lat_f16, make_sec_buf(ctx, ctx->manifest.flashdecoder, "latent_projection.weight"),
                           make_sec_buf(ctx, ctx->manifest.flashdecoder, "latent_projection.bias"), b_fh, M, FD, 48);
            [cmd commit]; [cmd waitUntilCompleted];
        }
        {
            const auto* s48 = static_cast<const __fp16*>(b_lr_48.contents);
            auto* d192 = static_cast<__fp16*>(b_lr_192.contents);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t r = 0; r < 4; ++r)
                    std::memcpy(d192 + m * 192 + r * 48, s48 + m * 48, 48 * sizeof(__fp16));
        }
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            enc_linear_f16(ctx, cmd, b_lr_192, make_sec_buf(ctx, ctx->manifest.flashdecoder, "lr_early_projection.weight"), nil, b_lr_add, M, FD, 192);
            uint32_t cnt = M * FD;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:ctx->pso_add_inplace];
            [e setBuffer:b_fh offset:0 atIndex:0]; [e setBuffer:b_lr_add offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
            [cmd commit]; [cmd waitUntilCompleted];
        }

        const float feps = 1e-5f, fscale = 1.0f / std::sqrt(64.0f);
        const uint32_t fheads = 8, fkvh = 2, fhdim = 64;
        auto run_fblk = [&](const std::string& pfx, id<MTLBuffer> hb, uint32_t tc, uint32_t tf,
                            id<MTLBuffer> qb, id<MTLBuffer> kb, id<MTLBuffer> vb,
                            id<MTLBuffer> ab, id<MTLBuffer> nb, id<MTLBuffer> gb, id<MTLBuffer> ub) {
            id<MTLCommandBuffer> bc = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rmsnorm];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention_norm.weight") offset:0 atIndex:1]; [e setBuffer:nb offset:0 atIndex:2];
                [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, bc, nb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.query.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.query.bias"), qb, tc, 512, 512);
            enc_linear_f16(ctx, bc, nb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.key.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.key.bias"), kb, tc, 128, 512);
            enc_linear_f16(ctx, bc, nb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.value.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.value.bias"), vb, tc, 128, 512);
            uint32_t rows = tc * fkvh, t0z = 0;
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rms_head];
                [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.key_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rms_head];
                [e setBuffer:vb offset:0 atIndex:0]; [e setBuffer:make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.value_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rope_fdec];
                [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:b_t_freq offset:0 atIndex:1]; [e setBuffer:b_h_freq offset:0 atIndex:2]; [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fheads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(fheads, tc, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rope_fdec];
                [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:b_t_freq offset:0 atIndex:1]; [e setBuffer:b_h_freq offset:0 atIndex:2]; [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fkvh length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(fkvh, tc, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_sdpa];
                [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:kb offset:0 atIndex:1]; [e setBuffer:vb offset:0 atIndex:2]; [e setBuffer:ab offset:0 atIndex:3];
                [e setBytes:&tc length:4 atIndex:4]; [e setBytes:&tc length:4 atIndex:5];
                [e setBytes:&fheads length:4 atIndex:6]; [e setBytes:&fkvh length:4 atIndex:7]; [e setBytes:&fhdim length:4 atIndex:8];
                [e setBytes:&fscale length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(tc * fheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, bc, ab, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.output.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "attention.output.bias"), nb, tc, 512, 512);
            {
                uint32_t cnt = tc * FD;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_add_inplace];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:nb offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_rmsnorm];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward_norm.weight") offset:0 atIndex:1]; [e setBuffer:nb offset:0 atIndex:2];
                [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, bc, nb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.gate.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.gate.bias"), gb, tc, FFFN, FD);
            enc_linear_f16(ctx, bc, nb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.up.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.up.bias"), ub, tc, FFFN, FD);
            {
                uint32_t cnt = tc * FFFN;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_swiglu];
                [e setBuffer:gb offset:0 atIndex:0]; [e setBuffer:ub offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, bc, gb, make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.down.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, pfx + "feed_forward.down.bias"), nb, tc, FD, FFFN);
            {
                uint32_t cnt = tc * FD;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_add_inplace];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:nb offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [bc commit]; [bc waitUntilCompleted];
        };

        for (int bi = 0; bi < 12; ++bi) {
            if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
            run_fblk("backbone.blocks." + std::to_string(bi) + ".", b_fh, M, 1, b_fq, b_fk, b_fv, b_fa, b_fn, b_fg, b_fu);
        }

        const uint32_t M4 = M * 4;
        id<MTLBuffer> b_tp = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rh = [dev newBufferWithLength:M4 * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ll = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            enc_linear_f16(ctx, cmd, b_fh, make_sec_buf(ctx, ctx->manifest.flashdecoder, "temporal_projection.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, "temporal_projection.bias"), b_tp, M, 2048, FD);
            enc_linear_f16(ctx, cmd, b_lr_48, make_sec_buf(ctx, ctx->manifest.flashdecoder, "lr_late_projection.weight"), nil, b_ll, M, FD, 48);
            [cmd commit]; [cmd waitUntilCompleted];
        }
        {
            const auto* tp = static_cast<const __fp16*>(b_tp.contents);
            const auto* ll = static_cast<const __fp16*>(b_ll.contents);
            auto* rh = static_cast<__fp16*>(b_rh.contents);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t tf = 0; tf < 4; ++tf)
                    for (uint32_t d = 0; d < FD; ++d)
                        rh[(tf * M + m) * FD + d] = __fp16(float(tp[m * 2048 + tf * FD + d]) + float(ll[m * FD + d]));
        }
        id<MTLBuffer> b_rq = [dev newBufferWithLength:M4 * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rk = [dev newBufferWithLength:M4 * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rv = [dev newBufferWithLength:M4 * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ra = [dev newBufferWithLength:M4 * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rn = [dev newBufferWithLength:M4 * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rg = [dev newBufferWithLength:M4 * FFFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ru = [dev newBufferWithLength:M4 * FFFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        for (int ri = 0; ri < 2; ++ri) {
            if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
            run_fblk("temporal_refinement.blocks." + std::to_string(ri) + ".", b_rh, M4, 4, b_rq, b_rk, b_rv, b_ra, b_rn, b_rg, b_ru);
        }

        id<MTLBuffer> b_last = [dev newBufferWithBytes:(static_cast<uint8_t*>(b_rh.contents) + 3 * M * FD * sizeof(__fp16)) length:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp0 = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp1 = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            enc_linear_f16(ctx, cmd, b_last, make_sec_buf(ctx, ctx->manifest.flashdecoder, "spatial_projection.0.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, "spatial_projection.0.bias"), b_sp0, M, 2048, 512);
            uint32_t cnt = M * 2048;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_silu];
                [e setBuffer:b_sp0 offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_linear_f16(ctx, cmd, b_sp0, make_sec_buf(ctx, ctx->manifest.flashdecoder, "spatial_projection.2.weight"), make_sec_buf(ctx, ctx->manifest.flashdecoder, "spatial_projection.2.bias"), b_sp1, M, 768, 2048);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:ctx->pso_fdec_ps_u8];
                [e setBuffer:b_sp1 offset:0 atIndex:0]; [e setBuffer:b_rgb_out offset:0 atIndex:1];
                [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(padded_w, padded_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
        }

        std::memcpy(rgb_out, b_rgb_out.contents, rgb_bytes);
        ctx->latent_offset += 1;
        if (cb) cb(user_data, total_steps, total_steps, "完成", 1.0f);
        return RECAVSR_OK;
    }
}

}  // extern "C"
