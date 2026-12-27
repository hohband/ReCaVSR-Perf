#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <mach/mach.h>

#include "recavsr_metal.h"
#include "arena.hpp"
#include "kv_router.hpp"
#include "manifest_loader.hpp"
#include "weight_streamer.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

static double current_phys_footprint_mib() {
    task_vm_info_data_t info{};
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return double(info.phys_footprint) / (1024.0 * 1024.0);
    }
    return -1.0;
}

struct RecaVSRContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    // Compiled pipelines (all 6 Metal libraries)
    id<MTLComputePipelineState> pso_dequant_w8 = nil;
    id<MTLComputePipelineState> pso_gemm_f16 = nil;
    id<MTLComputePipelineState> pso_gemm_w8 = nil;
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
    id<MTLComputePipelineState> pso_im2col = nil;
    id<MTLComputePipelineState> pso_scatter_mc = nil;
    id<MTLComputePipelineState> pso_lq_unshuf = nil;
    id<MTLComputePipelineState> pso_ct2tc = nil;
    id<MTLComputePipelineState> pso_patch_embed = nil;
    id<MTLComputePipelineState> pso_unpatchify = nil;
    id<MTLComputePipelineState> pso_rope_dit = nil;
    id<MTLComputePipelineState> pso_paired_attn = nil;
    id<MTLComputePipelineState> pso_randn = nil;
    id<MTLComputePipelineState> pso_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_denorm_lat = nil;
    id<MTLComputePipelineState> pso_fdec_lr_un = nil;
    id<MTLComputePipelineState> pso_fdec_rep_lr = nil;
    id<MTLComputePipelineState> pso_fdec_tp_add = nil;
    id<MTLComputePipelineState> pso_fdec_ps_u8 = nil;
    id<MTLComputePipelineState> pso_rms_head = nil;
    id<MTLComputePipelineState> pso_rope_fdec = nil;

    recavsr::PackageManifest manifest;
    recavsr::MappedWeightFile weights;
    recavsr::AsyncPreadStreamer streamer;
    std::vector<recavsr::StaticKVRouter> routers;

    uint32_t resident_layers = 0;
    uint32_t window_h = 22;
    uint32_t window_w = 40;
    uint32_t seed = 42;
    uint32_t padded_h = 0;
    uint32_t padded_w = 0;
    uint32_t latent_offset = 0;

    // Single reusable StaticArena backing buffer across all stages & tiles.
    id<MTLBuffer> arena_buf = nil;
    size_t arena_capacity = 0;

    // Reusable double-buffered layer streaming buffers (2 x ~146 MiB) for DiT & FlashDecoder.
    id<MTLBuffer> stream_buf[2] = {nil, nil};
    size_t stream_buf_capacity = 0;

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

// Zero-copy 16 KB page-aligned MTLBuffer view over read-only mmap weight file.
// Uses 0 bytes of dirty anonymous RAM (phys_footprint) on Apple Silicon.
id<MTLBuffer> wrap_mmap_section(
    id<MTLDevice> dev,
    const recavsr::MappedWeightFile& wf,
    uint64_t file_offset,
    uint64_t byte_size
) {
    if (!wf.is_open() || file_offset + byte_size > wf.size() || byte_size == 0) return nil;
    if ((file_offset % recavsr::kApplePageSize) == 0 && (byte_size % recavsr::kApplePageSize) == 0) {
        void* ptr = const_cast<uint8_t*>(wf.ptr(file_offset));
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr
                                                 length:byte_size
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (b) return b;
    }
    return [dev newBufferWithBytes:wf.ptr(file_offset)
                            length:byte_size
                           options:MTLResourceStorageModeShared];
}

void enc_linear_f16(
    RecaVSRContext* ctx,
    id<MTLCommandBuffer> cmd,
    id<MTLBuffer> X, size_t x_off,
    id<MTLBuffer> Wt, size_t w_off,
    id<MTLBuffer> B, size_t b_off,
    id<MTLBuffer> Y, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K
) {
    uint32_t hb = B ? 1u : 0u;
    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:ctx->pso_gemm_f16];
    [e setBuffer:X offset:x_off atIndex:0];
    [e setBuffer:Wt offset:w_off atIndex:1];
    [e setBuffer:(B ? B : X) offset:(B ? b_off : x_off) atIndex:2];
    [e setBuffer:Y offset:y_off atIndex:3];
    [e setBytes:&M length:4 atIndex:4];
    [e setBytes:&N length:4 atIndex:5];
    [e setBytes:&K length:4 atIndex:6];
    [e setBytes:&hb length:4 atIndex:7];
    [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
}

bool enc_w8_linear(
    RecaVSRContext* ctx,
    id<MTLCommandBuffer> cmd,
    const recavsr::LayerManifest& layer,
    id<MTLBuffer> layer_buf,
    const std::string& name,
    id<MTLBuffer> buf_x, size_t x_off,
    id<MTLBuffer> buf_y, size_t y_off,
    uint32_t M,
    uint32_t act_mode = 0
) {
    const auto* tw = layer.find(name + ".weight");
    const auto* ts = layer.find(name + ".weight.qscale");
    if (!tw || !ts || tw->shape.size() != 2) return false;
    uint32_t N = static_cast<uint32_t>(tw->shape[0]);
    uint32_t K = static_cast<uint32_t>(tw->shape[1]);
    const auto* tb = layer.find(name + ".bias");
    uint32_t hb = tb ? 1u : 0u;
    uint32_t G = ctx->manifest.group_size;

    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:ctx->pso_gemm_w8];
    [e setBuffer:buf_x offset:x_off atIndex:0];
    [e setBuffer:layer_buf offset:tw->offset atIndex:1];
    [e setBuffer:layer_buf offset:ts->offset atIndex:2];
    [e setBuffer:(tb ? layer_buf : buf_x) offset:(tb ? tb->offset : x_off) atIndex:3];
    [e setBuffer:buf_y offset:y_off atIndex:4];
    [e setBytes:&M length:4 atIndex:5];
    [e setBytes:&N length:4 atIndex:6];
    [e setBytes:&K length:4 atIndex:7];
    [e setBytes:&G length:4 atIndex:8];
    [e setBytes:&hb length:4 atIndex:9];
    [e setBytes:&act_mode length:4 atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 31) / 32, 1)
       threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [e endEncoding];
    return true;
}

// Unified static lifetime-aliasing layout across all 4 stages.
struct PipelineArenaLayout {
    size_t total_bytes = 0;
    size_t dit_peak_bytes = 0;
    size_t fdec_peak_bytes = 0;

    // Persistent across stages
    recavsr::StaticArena::Allocation rgb_in;
    recavsr::StaticArena::Allocation noise;
    recavsr::StaticArena::Allocation lat_out;

    // Stage 1: LQ4xProj (chunked im2col + GEMM)
    recavsr::StaticArena::Allocation hidden;
    recavsr::StaticArena::Allocation lq_o;
    recavsr::StaticArena::Allocation lq_u;
    recavsr::StaticArena::Allocation c1;
    recavsr::StaticArena::Allocation c2_mc;
    recavsr::StaticArena::Allocation im2col;
    recavsr::StaticArena::Allocation conv1_tmp;
    uint32_t conv1_chunk = 0;
    uint32_t conv2_chunk = 0;

    // Stage 2: PatchEmbed scratch (aliases Stage 1 scratch)
    recavsr::StaticArena::Allocation noise_h;

    // Stage 3: DiT (aliased Attention & Chunked FFN)
    recavsr::StaticArena::Allocation dit_norm;
    recavsr::StaticArena::Allocation dit_q;
    recavsr::StaticArena::Allocation dit_k;
    recavsr::StaticArena::Allocation dit_v;
    recavsr::StaticArena::Allocation dit_ao;
    recavsr::StaticArena::Allocation dit_ffn_chunk;
    recavsr::StaticArena::Allocation dit_proj_chunk;
    recavsr::StaticArena::Allocation dit_pred;
    uint32_t dit_ffn_chunk_rows = 0;

    // Stage 4: FlashDecoder-S 12+2 (aliased Backbone, Refine & Chunked FFN)
    recavsr::StaticArena::Allocation f_lr_48;
    recavsr::StaticArena::Allocation f_fh;
    recavsr::StaticArena::Allocation f_lat_f16;
    recavsr::StaticArena::Allocation f_lr_un;
    recavsr::StaticArena::Allocation f_lr_192;
    recavsr::StaticArena::Allocation f_lr_add;

    recavsr::StaticArena::Allocation f_fn;
    recavsr::StaticArena::Allocation f_fq;
    recavsr::StaticArena::Allocation f_fk;
    recavsr::StaticArena::Allocation f_fv;
    recavsr::StaticArena::Allocation f_fa;
    recavsr::StaticArena::Allocation f_fg;
    recavsr::StaticArena::Allocation f_fu;
    uint32_t fdec_bb_ffn_chunk = 0;

    recavsr::StaticArena::Allocation f_rh;
    recavsr::StaticArena::Allocation f_tp;
    recavsr::StaticArena::Allocation f_ll;
    recavsr::StaticArena::Allocation f_rn;
    recavsr::StaticArena::Allocation f_rq;
    recavsr::StaticArena::Allocation f_rk;
    recavsr::StaticArena::Allocation f_rv;
    recavsr::StaticArena::Allocation f_ra;
    recavsr::StaticArena::Allocation f_rg;
    recavsr::StaticArena::Allocation f_ru;
    uint32_t fdec_rf_ffn_chunk = 0;

    recavsr::StaticArena::Allocation f_sp0;
    recavsr::StaticArena::Allocation f_sp1;
    recavsr::StaticArena::Allocation f_rgb_out;
};

PipelineArenaLayout plan_pipeline_arena(
    uint32_t padded_h, uint32_t padded_w, uint32_t D, uint32_t FFN
) {
    PipelineArenaLayout L{};
    const uint32_t Hlat = padded_h / 16, Wlat = padded_w / 16;
    const uint32_t Hp = Hlat / 2, Wp = Wlat / 2;
    const uint32_t M = Hlat * Wlat, M4 = M * 4, TOK = Hp * Wp;
    const uint32_t FD = 512, FFFN = 2048;
    const size_t rgb_bytes = size_t(padded_h) * padded_w * 3;

    recavsr::StaticArena arena(0, 256);

    // Base persistent allocations (rgb_in + noise + lat_out)
    L.rgb_in  = arena.alloc(rgb_bytes, "rgb_in");
    L.noise   = arena.alloc(48ULL * M * sizeof(float), "noise");
    L.lat_out = arena.alloc(48ULL * M * sizeof(float), "lat_out");
    const size_t mark_base = arena.mark();

    // ----- Stage 1 & 2 & 3 (LQ4xProj + DiT) -----
    L.hidden = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "hidden");
    const size_t mark_after_hidden = arena.mark();

    // Stage 1: LQ4xProj
    L.lq_o = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "lq_o");
    const size_t mark_after_lqo = arena.mark();
    L.lq_u  = arena.alloc(768ULL * M * sizeof(__fp16), "lq_u");
    L.c1    = arena.alloc(2048ULL * M * sizeof(__fp16), "c1");
    L.c2_mc = arena.alloc(size_t(TOK) * 3072ULL * sizeof(__fp16), "c2_mc");
    L.conv1_chunk = std::min(M, 512u);
    L.conv2_chunk = std::min(TOK, 256u);
    size_t im2col_bytes = std::max(
        size_t(L.conv1_chunk) * 768ULL * 36ULL * sizeof(__fp16),
        size_t(L.conv2_chunk) * 2048ULL * 36ULL * sizeof(__fp16));
    L.im2col    = arena.alloc(im2col_bytes, "im2col");
    L.conv1_tmp = arena.alloc(size_t(L.conv1_chunk) * 2048ULL * sizeof(__fp16), "conv1_tmp");

    // Stage 2: PatchEmbed (reuses Stage 1 scratch after lq_o)
    arena.rewind(mark_after_lqo);
    L.noise_h = arena.alloc(48ULL * M * sizeof(__fp16), "noise_h");

    // Stage 3: DiT 30 layers (reuses everything after hidden)
    arena.rewind(mark_after_hidden);
    L.dit_norm = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "dit_norm");
    const size_t mark_dit_scratch = arena.mark();

    // Sub-phase 3a: Attention (q, k, v, ao)
    L.dit_q  = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "dit_q");
    L.dit_k  = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "dit_k");
    L.dit_v  = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "dit_v");
    L.dit_ao = arena.alloc(size_t(TOK) * D * sizeof(__fp16), "dit_ao");

    // Sub-phase 3b: Chunked FFN (aliases dit_q..dit_ao)
    arena.rewind(mark_dit_scratch);
    L.dit_ffn_chunk_rows = std::min(TOK, 256u);
    L.dit_ffn_chunk  = arena.alloc(size_t(L.dit_ffn_chunk_rows) * FFN * sizeof(__fp16), "dit_ffn_chunk");
    L.dit_proj_chunk = arena.alloc(size_t(L.dit_ffn_chunk_rows) * D * sizeof(__fp16), "dit_proj_chunk");

    // Sub-phase 3c: proj_out (aliases dit_q)
    arena.rewind(mark_dit_scratch);
    L.dit_pred = arena.alloc(size_t(TOK) * 192ULL * sizeof(__fp16), "dit_pred");
    L.dit_peak_bytes = arena.high_water();

    // ----- Stage 4: FlashDecoder-S 12+2 (rewinds back to mark_base!) -----
    arena.rewind(mark_base);
    size_t fdec_start_hw = 0;
    auto track_fdec = [&]() { fdec_start_hw = std::max(fdec_start_hw, arena.used()); };

    L.f_lr_48 = arena.alloc(size_t(M) * 48ULL * sizeof(__fp16), "f_lr_48");
    L.f_fh    = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_fh");
    const size_t mark_fdec_bb = arena.mark();

    // Prelude scratch
    L.f_lat_f16 = arena.alloc(size_t(M) * 48ULL * sizeof(__fp16), "f_lat_f16");
    L.f_lr_un   = arena.alloc(size_t(M) * 768ULL * sizeof(__fp16), "f_lr_un");
    L.f_lr_192  = arena.alloc(size_t(M) * 192ULL * sizeof(__fp16), "f_lr_192");
    L.f_lr_add  = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_lr_add");
    track_fdec();

    // Backbone 12 blocks (Attention + Chunked FFN aliased)
    arena.rewind(mark_fdec_bb);
    L.f_fn = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_fn");
    const size_t mark_fdec_bb_op = arena.mark();
    L.f_fq = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_fq");
    L.f_fk = arena.alloc(size_t(M) * 128ULL * sizeof(__fp16), "f_fk");
    L.f_fv = arena.alloc(size_t(M) * 128ULL * sizeof(__fp16), "f_fv");
    L.f_fa = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_fa");
    track_fdec();

    arena.rewind(mark_fdec_bb_op);
    L.fdec_bb_ffn_chunk = std::min(M, 1024u);
    L.f_fg = arena.alloc(size_t(L.fdec_bb_ffn_chunk) * FFFN * sizeof(__fp16), "f_fg");
    L.f_fu = arena.alloc(size_t(L.fdec_bb_ffn_chunk) * FFFN * sizeof(__fp16), "f_fu");
    track_fdec();

    // Temporal projection + Refine 2 blocks
    // Keep f_rh alive after temporal projection; f_tp and f_ll are temporary.
    arena.rewind(mark_fdec_bb);
    L.f_rh = arena.alloc(size_t(M4) * FD * sizeof(__fp16), "f_rh");
    const size_t mark_fdec_rf = arena.mark();
    L.f_tp = arena.alloc(size_t(M) * 2048ULL * sizeof(__fp16), "f_tp");
    L.f_ll = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_ll");
    track_fdec();

    // Refine 2 blocks (Attention + Chunked FFN aliased)
    arena.rewind(mark_fdec_rf);
    L.f_rn = arena.alloc(size_t(M4) * FD * sizeof(__fp16), "f_rn");
    const size_t mark_fdec_rf_op = arena.mark();
    L.f_rq = arena.alloc(size_t(M4) * FD * sizeof(__fp16), "f_rq");
    L.f_rk = arena.alloc(size_t(M4) * 128ULL * sizeof(__fp16), "f_rk");
    L.f_rv = arena.alloc(size_t(M4) * 128ULL * sizeof(__fp16), "f_rv");
    L.f_ra = arena.alloc(size_t(M4) * FD * sizeof(__fp16), "f_ra");
    track_fdec();

    arena.rewind(mark_fdec_rf_op);
    L.fdec_rf_ffn_chunk = std::min(M4, 1024u);
    L.f_rg = arena.alloc(size_t(L.fdec_rf_ffn_chunk) * FFFN * sizeof(__fp16), "f_rg");
    L.f_ru = arena.alloc(size_t(L.fdec_rf_ffn_chunk) * FFFN * sizeof(__fp16), "f_ru");
    track_fdec();

    // Final spatial projection + pixel shuffle (f_rh still alive; uses last frame slice)
    arena.rewind(mark_fdec_rf);
    L.f_sp0     = arena.alloc(size_t(M) * 2048ULL * sizeof(__fp16), "f_sp0");
    L.f_sp1     = arena.alloc(size_t(M) * 768ULL * sizeof(__fp16), "f_sp1");
    L.f_rgb_out = arena.alloc(rgb_bytes, "f_rgb_out");
    track_fdec();

    L.fdec_peak_bytes = fdec_start_hw;
    L.total_bytes = arena.high_water();
    return L;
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
            ctx->streamer.open(cfg->package_path);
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
        ctx->pso_gemm_w8     = build_pso(ctx->device, lib_g, "gemm_w8a16_simd");
        ctx->pso_ch_rmsnorm  = build_pso(ctx->device, lib_g, "channel_rmsnorm_f16");
        ctx->pso_lq_unshuf   = build_pso(ctx->device, lib_g, "lq_pixel_unshuffle16_u8_to_f16");
        ctx->pso_add_inplace = build_pso(ctx->device, lib_g, "add_inplace_f16");
        ctx->pso_conv3d      = build_pso(ctx->device, lib_f, "conv3d_causal_k4x3x3_f16");
        ctx->pso_im2col      = build_pso(ctx->device, lib_f, "im2col_causal_k4x3x3_f16");
        ctx->pso_scatter_mc  = build_pso(ctx->device, lib_f, "scatter_mc_to_cm_f16");
        ctx->pso_patch_embed = build_pso(ctx->device, lib_f, "patch_embed_1x2x2_f16");
        ctx->pso_unpatchify  = build_pso(ctx->device, lib_f, "unpatchify_noise_sub_f32");
        ctx->pso_paired_attn = build_pso(ctx->device, lib_f, "paired_local_attn_f16");
        ctx->pso_ln_affine   = build_pso(ctx->device, lib_f, "layernorm_affine_f16");
        ctx->pso_rope_dit    = build_pso(ctx->device, lib_f, "dit_apply_rope_3d_f16");
        ctx->pso_ct2tc       = build_pso(ctx->device, lib_f, "ct_to_tc_f16");
        ctx->pso_fdec_lr_un  = build_pso(ctx->device, lib_d, "fdec_lr_patch_unshuffle_u8_f16");
        ctx->pso_fdec_rep_lr = build_pso(ctx->device, lib_d, "fdec_repeat_lr48_to_192");
        ctx->pso_fdec_tp_add = build_pso(ctx->device, lib_d, "fdec_temporal_add_lr_late");
        ctx->pso_fdec_ps_u8  = build_pso(ctx->device, lib_d, "fdec_pixel_shuffle_to_u8");
        ctx->pso_rms_head    = build_pso(ctx->device, lib_d, "rmsnorm_per_head_f16");
        ctx->pso_rope_fdec   = build_pso(ctx->device, lib_d, "fdec_apply_rope_3d_f16");
        ctx->pso_denorm_lat  = build_pso(ctx->device, lib_d, "wan_denorm_latent_to_fdec_f16");
        ctx->pso_randn       = build_pso(ctx->device, lib_d, "fill_randn_f32");
        ctx->pso_f32_to_f16  = build_pso(ctx->device, lib_d, "f32_to_f16");

        if (!ctx->pso_gemm_f16 || !ctx->pso_gemm_w8 || !ctx->pso_adaln || !ctx->pso_gelu ||
            !ctx->pso_im2col || !ctx->pso_scatter_mc || !ctx->pso_patch_embed || !ctx->pso_unpatchify ||
            !ctx->pso_paired_attn || !ctx->pso_fdec_ps_u8 || !ctx->pso_rope_dit ||
            !ctx->pso_f32_to_f16 || !ctx->pso_fdec_rep_lr || !ctx->pso_fdec_tp_add) {
            return RECAVSR_ERR_METAL;
        }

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
    ctx->weights.release_range(ctx->manifest.static_assets.file_offset, ctx->manifest.static_assets.byte_size);
    ctx->weights.release_range(ctx->manifest.flashdecoder.file_offset, ctx->manifest.flashdecoder.byte_size);
    ctx->arena_buf = nil;
    ctx->arena_capacity = 0;
    ctx->stream_buf[0] = nil;
    ctx->stream_buf[1] = nil;
    ctx->stream_buf_capacity = 0;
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
// Uses unified StaticArena aliasing, zero-copy mmap MTLBuffers, fused W8A16 GEMM,
// chunked im2col Conv3d, chunked FFN, async background layer prefetching, and MADV_DONTNEED eviction.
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
        const uint32_t T_lat = 1, M = Hlat * Wlat, M4 = M * 4, TOK = T_lat * Hp * Wp;
        const uint32_t D = 3072, FFN = ctx->manifest.ffn_dim, HEADS = 24, HDIM = 128;
        const uint32_t FD = 512, FFFN = 2048;
        const uint32_t total_steps = 32; // 1 LQ + 30 DiT + 1 FlashDecoder
        const float eps_dit = ctx->manifest.norm_eps;
        const float scale_dit = 1.0f / std::sqrt(float(HDIM));
        const size_t rgb_bytes = size_t(padded_h) * padded_w * 3;

        id<MTLDevice> dev = ctx->device;
        id<MTLCommandQueue> queue = ctx->queue;

        // Plan & allocate (or reuse) the single unified StaticArena backing buffer
        // and the double-buffered F_NOCACHE layer streaming buffers.
        PipelineArenaLayout L = plan_pipeline_arena(padded_h, padded_w, D, FFN);
        if (!ctx->arena_buf || ctx->arena_capacity < L.total_bytes) {
            ctx->arena_buf = [dev newBufferWithLength:L.total_bytes options:MTLResourceStorageModeShared];
            if (!ctx->arena_buf) return RECAVSR_ERR_OOM;
            ctx->arena_capacity = L.total_bytes;
        }
        id<MTLBuffer> A = ctx->arena_buf;

        size_t max_stream_bytes = ctx->manifest.flashdecoder.byte_size;
        for (const auto& lm : ctx->manifest.layers) {
            max_stream_bytes = std::max(max_stream_bytes, size_t(lm.byte_size));
        }
        if (!ctx->stream_buf[0] || !ctx->stream_buf[1] || ctx->stream_buf_capacity < max_stream_bytes) {
            ctx->stream_buf[0] = [dev newBufferWithLength:max_stream_bytes options:MTLResourceStorageModeShared];
            ctx->stream_buf[1] = [dev newBufferWithLength:max_stream_bytes options:MTLResourceStorageModeShared];
            if (!ctx->stream_buf[0] || !ctx->stream_buf[1]) return RECAVSR_ERR_OOM;
            ctx->stream_buf_capacity = max_stream_bytes;
        }

        const bool verbose = (std::getenv("RECAVSR_VERBOSE") != nullptr);
        const auto t_start = std::chrono::steady_clock::now();
        if (verbose) {
            std::fprintf(stderr,
                         "[arena] %ux%u total=%.2f MiB (DiT_peak=%.2f MiB, FDec_peak=%.2f MiB) | foot=%.1f MiB\n",
                         padded_w, padded_h,
                         L.total_bytes / (1024.0 * 1024.0),
                         L.dit_peak_bytes / (1024.0 * 1024.0),
                         L.fdec_peak_bytes / (1024.0 * 1024.0),
                         current_phys_footprint_mib());
        }

        // Copy input RGB into arena base
        std::memcpy(static_cast<uint8_t*>(A.contents) + L.rgb_in.offset, rgb_in, rgb_bytes);

        if (cb) cb(user_data, 0, total_steps, "LQ4xProj", 0.02f);

        // ===== STAGE 1 & 2: LQ4xProj (chunked im2col + simdgroup GEMM) + Noise + PatchEmbed =====
        const auto& sa = ctx->manifest.static_assets;
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!sa_buf) return RECAVSR_ERR_OOM;

                auto sa_off = [&](const std::string& name) -> size_t {
                    const auto* t = sa.find(name);
                    return t ? size_t(t->offset) : 0;
                };

                // Async double-buffered pread of DiT layer 0 into stream_buf[0] while Stage 1+2 runs on GPU!
                if (!ctx->manifest.layers.empty()) {
                    ctx->streamer.read_async(ctx->stream_buf[0].contents,
                                             ctx->manifest.layers[0].file_offset,
                                             ctx->manifest.layers[0].byte_size);
                }

                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                uint32_t T1 = 1, C1 = 768, C2 = 2048, C3 = 3072, ts2 = 2, ss1 = 1, ss2 = 2;
                float eps = 1e-6f;

                // 1a. Pixel unshuffle RGB -> [768, 1, Hlat, Wlat]
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_lq_unshuf];
                    [e setBuffer:A offset:L.rgb_in.offset atIndex:0];
                    [e setBuffer:A offset:L.lq_u.offset atIndex:1];
                    [e setBytes:&T1 length:4 atIndex:2];
                    [e setBytes:&padded_h length:4 atIndex:3];
                    [e setBytes:&padded_w length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }

                // 1b. Conv1 (chunked im2col + GEMM + contiguous RMSNorm + SiLU + scatter to [2048, M])
                const uint32_t K1 = C1 * 36;
                const size_t w_c1 = sa_off("lq_proj.conv1.weight");
                const size_t b_c1 = sa_off("lq_proj.conv1.bias");
                const size_t n1_w = sa_off("lq_proj.norm1.weight");
                for (uint32_t c0 = 0; c0 < M; c0 += L.conv1_chunk) {
                    uint32_t cm = std::min(L.conv1_chunk, M - c0);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_im2col];
                        [e setBuffer:A offset:L.lq_u.offset atIndex:0];
                        [e setBuffer:A offset:L.im2col.offset atIndex:1];
                        [e setBytes:&C1 length:4 atIndex:2];
                        [e setBytes:&T1 length:4 atIndex:3];
                        [e setBytes:&Hlat length:4 atIndex:4];
                        [e setBytes:&Wlat length:4 atIndex:5];
                        [e setBytes:&T1 length:4 atIndex:6];
                        [e setBytes:&Hlat length:4 atIndex:7];
                        [e setBytes:&Wlat length:4 atIndex:8];
                        [e setBytes:&ts2 length:4 atIndex:9];
                        [e setBytes:&ss1 length:4 atIndex:10];
                        [e setBytes:&c0 length:4 atIndex:11];
                        [e setBytes:&cm length:4 atIndex:12];
                        [e dispatchThreads:MTLSizeMake(K1, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.im2col.offset, sa_buf, w_c1, sa_buf, b_c1,
                                   A, L.conv1_tmp.offset, cm, C2, K1);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0];
                        [e setBuffer:sa_buf offset:n1_w atIndex:1];
                        [e setBuffer:A offset:L.conv1_tmp.offset atIndex:2];
                        [e setBytes:&C2 length:4 atIndex:3];
                        [e setBytes:&eps length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        uint32_t cnt = cm * C2;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_silu];
                        [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0];
                        [e setBytes:&cnt length:4 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_scatter_mc];
                        [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0];
                        [e setBuffer:A offset:L.c1.offset atIndex:1];
                        [e setBytes:&C2 length:4 atIndex:2];
                        [e setBytes:&M length:4 atIndex:3];
                        [e setBytes:&c0 length:4 atIndex:4];
                        [e setBytes:&cm length:4 atIndex:5];
                        [e dispatchThreads:MTLSizeMake(C2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                }

                // 1c. Conv2 (chunked im2col + GEMM directly into token-major [TOK, 3072])
                const uint32_t K2 = C2 * 36;
                const size_t w_c2 = sa_off("lq_proj.conv2.weight");
                const size_t b_c2 = sa_off("lq_proj.conv2.bias");
                for (uint32_t c0 = 0; c0 < TOK; c0 += L.conv2_chunk) {
                    uint32_t cm = std::min(L.conv2_chunk, TOK - c0);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_im2col];
                        [e setBuffer:A offset:L.c1.offset atIndex:0];
                        [e setBuffer:A offset:L.im2col.offset atIndex:1];
                        [e setBytes:&C2 length:4 atIndex:2];
                        [e setBytes:&T1 length:4 atIndex:3];
                        [e setBytes:&Hlat length:4 atIndex:4];
                        [e setBytes:&Wlat length:4 atIndex:5];
                        [e setBytes:&T1 length:4 atIndex:6];
                        [e setBytes:&Hp length:4 atIndex:7];
                        [e setBytes:&Wp length:4 atIndex:8];
                        [e setBytes:&ts2 length:4 atIndex:9];
                        [e setBytes:&ss2 length:4 atIndex:10];
                        [e setBytes:&c0 length:4 atIndex:11];
                        [e setBytes:&cm length:4 atIndex:12];
                        [e dispatchThreads:MTLSizeMake(K2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.im2col.offset, sa_buf, w_c2, sa_buf, b_c2,
                                   A, L.c2_mc.offset + size_t(c0) * C3 * sizeof(__fp16), cm, C3, K2);
                }

                // 1d. Norm2 + SiLU + out_proj (already token-major [TOK, 3072]!)
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:A offset:L.c2_mc.offset atIndex:0];
                    [e setBuffer:sa_buf offset:sa_off("lq_proj.norm2.weight") atIndex:1];
                    [e setBuffer:A offset:L.c2_mc.offset atIndex:2];
                    [e setBytes:&C3 length:4 atIndex:3];
                    [e setBytes:&eps length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = TOK * C3;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_silu];
                    [e setBuffer:A offset:L.c2_mc.offset atIndex:0];
                    [e setBytes:&cnt length:4 atIndex:1];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                enc_linear_f16(ctx, cmd, A, L.c2_mc.offset,
                               sa_buf, sa_off("lq_proj.out_proj.weight"),
                               sa_buf, sa_off("lq_proj.out_proj.bias"),
                               A, L.lq_o.offset, TOK, D, D);

                // 2. Noise + f32->f16 + PatchEmbed + add LQ (in same command buffer!)
                {
                    uint32_t cnt = 48 * M, seed = ctx->seed;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_randn];
                    [e setBuffer:A offset:L.noise.offset atIndex:0];
                    [e setBytes:&cnt length:4 atIndex:1];
                    [e setBytes:&seed length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = 48 * M;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_f32_to_f16];
                    [e setBuffer:A offset:L.noise.offset atIndex:0];
                    [e setBuffer:A offset:L.noise_h.offset atIndex:1];
                    [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_patch_embed];
                    [e setBuffer:A offset:L.noise_h.offset atIndex:0];
                    [e setBuffer:sa_buf offset:sa_off("patch_embedding.weight") atIndex:1];
                    [e setBuffer:sa_buf offset:sa_off("patch_embedding.bias") atIndex:2];
                    [e setBuffer:A offset:L.hidden.offset atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4];
                    [e setBytes:&Hlat length:4 atIndex:5];
                    [e setBytes:&Wlat length:4 atIndex:6];
                    [e setBytes:&D length:4 atIndex:7];
                    [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = TOK * D;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_add_inplace];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:A offset:L.lq_o.offset atIndex:1];
                    [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            // Immediately drop 585+ MiB of lq_proj conv weights from page cache before DiT starts!
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }
        const auto t_after_lq = std::chrono::steady_clock::now();
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(t_after_lq - t_start).count();
            std::fprintf(stderr, "[prof] Stage1+2 (LQ4xProj+PatchEmbed): %.1f ms | foot=%.1f MiB\n",
                         ms, current_phys_footprint_mib());
        }
        if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
        if (cb) cb(user_data, 1, total_steps, "DiT", 1.0f / float(total_steps));

        // ===== STAGE 3: 30-layer DiT (1 cmd buffer / layer, fused W8A16 GEMM, chunked FFN, async double-buf pread) =====
        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            if (ctx->cancelled.load()) {
                ctx->streamer.wait();
                return RECAVSR_ERR_CANCELLED;
            }
            const auto& lm = ctx->manifest.layers[li];
            const uint32_t cur = li & 1u;
            const uint32_t nxt = (li + 1u) & 1u;

            // Wait for layer li to finish async pread into stream_buf[cur].
            if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;

            // Overlap background F_NOCACHE pread of layer li+1 (or FlashDecoder) into stream_buf[nxt]
            // while GPU computes layer li from stream_buf[cur].
            if (li + 1 < ctx->manifest.num_layers) {
                ctx->streamer.read_async(ctx->stream_buf[nxt].contents,
                                         ctx->manifest.layers[li + 1].file_offset,
                                         ctx->manifest.layers[li + 1].byte_size);
            } else {
                ctx->streamer.read_async(ctx->stream_buf[nxt].contents,
                                         ctx->manifest.flashdecoder.file_offset,
                                         ctx->manifest.flashdecoder.byte_size);
            }

            @autoreleasepool {
                id<MTLBuffer> lbuf = ctx->stream_buf[cur];

                const auto* t_mod = lm.find("pre.modulation");
                const auto* t_nq  = lm.find("attn1.norm_q.weight");
                const auto* t_nk  = lm.find("attn1.norm_k.weight");
                const auto* t_n2w = lm.find("norm2.weight");
                const auto* t_n2b = lm.find("norm2.bias");
                const auto* t_nq2 = lm.find("attn2.norm_q.weight");
                const auto* t_ck  = lm.find("pre.cross_k");
                const auto* t_cv  = lm.find("pre.cross_v");
                if (!t_mod || !t_nq || !t_nk || !t_n2w || !t_n2b || !t_nq2 || !t_ck || !t_cv) {
                    return RECAVSR_ERR_IO;
                }

                const size_t mod_sh  = t_mod->offset + 0ULL * D * sizeof(float);
                const size_t mod_sc1 = t_mod->offset + 1ULL * D * sizeof(float);
                const size_t mod_gt1 = t_mod->offset + 2ULL * D * sizeof(float);
                const size_t mod_cs  = t_mod->offset + 3ULL * D * sizeof(float);
                const size_t mod_csc = t_mod->offset + 4ULL * D * sizeof(float);
                const size_t mod_cg  = t_mod->offset + 5ULL * D * sizeof(float);

                id<MTLCommandBuffer> cmd = [queue commandBuffer];

                // 3.1 AdaLN1 -> Q, K, V
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:lbuf offset:mod_sh atIndex:1];
                    [e setBuffer:lbuf offset:mod_sc1 atIndex:2];
                    [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                    [e setBytes:&D length:4 atIndex:4];
                    [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                if (!enc_w8_linear(ctx, cmd, lm, lbuf, "attn1.to_q", A, L.dit_norm.offset, A, L.dit_q.offset, TOK) ||
                    !enc_w8_linear(ctx, cmd, lm, lbuf, "attn1.to_k", A, L.dit_norm.offset, A, L.dit_k.offset, TOK) ||
                    !enc_w8_linear(ctx, cmd, lm, lbuf, "attn1.to_v", A, L.dit_norm.offset, A, L.dit_v.offset, TOK)) {
                    return RECAVSR_ERR_IO;
                }

                // 3.2 Q/K RMSNorm + 3D RoPE + Paired Local Self-Attention (1 simdgroup = 32 threads)
                uint32_t t0_idx = 0, wh = ctx->window_h, ww = ctx->window_w;
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                    [e setBuffer:lbuf offset:t_nq->offset atIndex:1];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:2];
                    [e setBytes:&D length:4 atIndex:3];
                    [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:A offset:L.dit_k.offset atIndex:0];
                    [e setBuffer:lbuf offset:t_nk->offset atIndex:1];
                    [e setBuffer:A offset:L.dit_k.offset atIndex:2];
                    [e setBytes:&D length:4 atIndex:3];
                    [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                    [e setBytes:&t0_idx length:4 atIndex:1];
                    [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3];
                    [e setBytes:&Wp length:4 atIndex:4];
                    [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:A offset:L.dit_k.offset atIndex:0];
                    [e setBytes:&t0_idx length:4 atIndex:1];
                    [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3];
                    [e setBytes:&Wp length:4 atIndex:4];
                    [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_paired_attn];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                    [e setBuffer:A offset:L.dit_k.offset atIndex:1];
                    [e setBuffer:A offset:L.dit_v.offset atIndex:2];
                    [e setBuffer:A offset:L.dit_ao.offset atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4];
                    [e setBytes:&Hp length:4 atIndex:5];
                    [e setBytes:&Wp length:4 atIndex:6];
                    [e setBytes:&HEADS length:4 atIndex:7];
                    [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&wh length:4 atIndex:9];
                    [e setBytes:&ww length:4 atIndex:10];
                    [e setBytes:&scale_dit length:4 atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding];
                }

                // 3.3 Self-Attn OutProj (reuses dit_q as output) + Gated Residual + LN2
                if (!enc_w8_linear(ctx, cmd, lm, lbuf, "attn1.to_out.0", A, L.dit_ao.offset, A, L.dit_q.offset, TOK)) {
                    return RECAVSR_ERR_IO;
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_gated_res];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:1];
                    [e setBuffer:lbuf offset:mod_gt1 atIndex:2];
                    [e setBytes:&TOK length:4 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_ln_affine];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:lbuf offset:t_n2w->offset atIndex:1];
                    [e setBuffer:lbuf offset:t_n2b->offset atIndex:2];
                    [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                    [e setBytes:&D length:4 atIndex:4];
                    [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }

                // 3.4 Cross-Attention (Q + RMSNorm + SDPA with zero-copy pre.cross_k/v + OutProj + Add)
                if (!enc_w8_linear(ctx, cmd, lm, lbuf, "attn2.to_q", A, L.dit_norm.offset, A, L.dit_q.offset, TOK)) {
                    return RECAVSR_ERR_IO;
                }
                uint32_t klen = 512;
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                    [e setBuffer:lbuf offset:t_nq2->offset atIndex:1];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:2];
                    [e setBytes:&D length:4 atIndex:3];
                    [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_sdpa];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                    [e setBuffer:lbuf offset:t_ck->offset atIndex:1];
                    [e setBuffer:lbuf offset:t_cv->offset atIndex:2];
                    [e setBuffer:A offset:L.dit_ao.offset atIndex:3];
                    [e setBytes:&TOK length:4 atIndex:4];
                    [e setBytes:&klen length:4 atIndex:5];
                    [e setBytes:&HEADS length:4 atIndex:6];
                    [e setBytes:&HEADS length:4 atIndex:7];
                    [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&scale_dit length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                    [e endEncoding];
                }
                if (!enc_w8_linear(ctx, cmd, lm, lbuf, "attn2.to_out.0", A, L.dit_ao.offset, A, L.dit_q.offset, TOK)) {
                    return RECAVSR_ERR_IO;
                }
                {
                    uint32_t cnt = TOK * D;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_add_inplace];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:A offset:L.dit_q.offset atIndex:1];
                    [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }

                // 3.5 AdaLN2 + Chunked FFN (fused GELU in W8A16 GEMM, aliases dit_q..dit_ao) + Gated Residual
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:lbuf offset:mod_cs atIndex:1];
                    [e setBuffer:lbuf offset:mod_csc atIndex:2];
                    [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                    [e setBytes:&D length:4 atIndex:4];
                    [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                for (uint32_t c0 = 0; c0 < TOK; c0 += L.dit_ffn_chunk_rows) {
                    uint32_t cm = std::min(L.dit_ffn_chunk_rows, TOK - c0);
                    size_t row_off = size_t(c0) * D * sizeof(__fp16);
                    if (!enc_w8_linear(ctx, cmd, lm, lbuf, "ffn.net.0.proj",
                                       A, L.dit_norm.offset + row_off,
                                       A, L.dit_ffn_chunk.offset, cm, /*act_mode=*/1) ||
                        !enc_w8_linear(ctx, cmd, lm, lbuf, "ffn.net.2",
                                       A, L.dit_ffn_chunk.offset,
                                       A, L.dit_proj_chunk.offset, cm, /*act_mode=*/0)) {
                        return RECAVSR_ERR_IO;
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_gated_res];
                        [e setBuffer:A offset:L.hidden.offset + row_off atIndex:0];
                        [e setBuffer:A offset:L.dit_proj_chunk.offset atIndex:1];
                        [e setBuffer:lbuf offset:mod_cg atIndex:2];
                        [e setBytes:&cm length:4 atIndex:3];
                        [e setBytes:&D length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(D, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                }

                [cmd commit];
                [cmd waitUntilCompleted];
            }

            if (li >= ctx->resident_layers) {
                ctx->weights.release_range(lm.file_offset, lm.byte_size);
            }
            if (verbose && (li == 0 || li == 14 || li == 29)) {
                std::fprintf(stderr, "[prof] DiT L%02u done | foot=%.1f MiB\n", li, current_phys_footprint_mib());
            }
            if (cb) {
                float p = float(li + 2) / float(total_steps);
                cb(user_data, li + 2, total_steps, "DiT", p);
            }
        }

        // 3.6 Final AdaLN + proj_out + unpatchify -> lat_out
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!sa_buf) return RECAVSR_ERR_OOM;
                const auto* tom = sa.find("pre.output_modulation");
                const auto* tpw = sa.find("proj_out.weight");
                const auto* tpb = sa.find("proj_out.bias");
                if (!tom || !tpw || !tpb) return RECAVSR_ERR_IO;

                uint32_t C48 = 48;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:A offset:L.hidden.offset atIndex:0];
                    [e setBuffer:sa_buf offset:tom->offset + 0ULL * D * sizeof(float) atIndex:1];
                    [e setBuffer:sa_buf offset:tom->offset + 1ULL * D * sizeof(float) atIndex:2];
                    [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                    [e setBytes:&D length:4 atIndex:4];
                    [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                enc_linear_f16(ctx, cmd, A, L.dit_norm.offset, sa_buf, tpw->offset, sa_buf, tpb->offset,
                               A, L.dit_pred.offset, TOK, 192, D);
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_unpatchify];
                    [e setBuffer:A offset:L.dit_pred.offset atIndex:0];
                    [e setBuffer:A offset:L.noise.offset atIndex:1];
                    [e setBuffer:A offset:L.lat_out.offset atIndex:2];
                    [e setBytes:&T_lat length:4 atIndex:3];
                    [e setBytes:&Hp length:4 atIndex:4];
                    [e setBytes:&Wp length:4 atIndex:5];
                    [e setBytes:&C48 length:4 atIndex:6];
                    [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C48) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                    [e endEncoding];
                }
                [cmd commit];
                [cmd waitUntilCompleted];
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }
        const auto t_after_dit = std::chrono::steady_clock::now();
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(t_after_dit - t_after_lq).count();
            std::fprintf(stderr, "[prof] Stage3 (DiT 30L): %.1f ms | foot=%.1f MiB\n",
                         ms, current_phys_footprint_mib());
        }

        // ===== STAGE 4: FlashDecoder-S 12+2 -> RGB uint8 (reuses double-buf slot + StaticArena + chunked FFN) =====
        if (ctx->cancelled.load()) {
            ctx->streamer.wait();
            return RECAVSR_ERR_CANCELLED;
        }
        if (cb) cb(user_data, 31, total_steps, "FlashDecoder", 31.0f / float(total_steps));

        const auto& fd = ctx->manifest.flashdecoder;
        if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
        {
            @autoreleasepool {
                id<MTLBuffer> fd_buf = ctx->stream_buf[ctx->manifest.num_layers & 1u];
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!fd_buf || !sa_buf) return RECAVSR_ERR_OOM;

                auto fd_off = [&](const std::string& name) -> size_t {
                    const auto* t = fd.find(name);
                    return t ? size_t(t->offset) : 0;
                };
                const size_t t_freq_off = fd_off("buf.backbone.rope.temporal_inv_freq");
                const size_t h_freq_off = fd_off("buf.backbone.rope.height_inv_freq");
                const size_t w_freq_off = fd_off("buf.backbone.rope.width_inv_freq");
                const auto* t_mean = sa.find("vae.latents_mean");
                const auto* t_std  = sa.find("vae.latents_std");
                if (!t_mean || !t_std) return RECAVSR_ERR_IO;

                // 4.1 Prelude (all on GPU in 1 command buffer — zero CPU copies)
                {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_denorm_lat];
                        [e setBuffer:A offset:L.lat_out.offset atIndex:0];
                        [e setBuffer:sa_buf offset:t_mean->offset atIndex:1];
                        [e setBuffer:sa_buf offset:t_std->offset atIndex:2];
                        [e setBuffer:A offset:L.f_lat_f16.offset atIndex:3];
                        [e setBytes:&T_lat length:4 atIndex:4];
                        [e setBytes:&Hlat length:4 atIndex:5];
                        [e setBytes:&Wlat length:4 atIndex:6];
                        [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_fdec_lr_un];
                        [e setBuffer:A offset:L.rgb_in.offset atIndex:0];
                        [e setBuffer:A offset:L.f_lr_un.offset atIndex:1];
                        [e setBytes:&Hlat length:4 atIndex:2];
                        [e setBytes:&Wlat length:4 atIndex:3];
                        [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.f_lr_un.offset,
                                   fd_buf, fd_off("lr_stem.weight"), fd_buf, fd_off("lr_stem.bias"),
                                   A, L.f_lr_48.offset, M, 48, 768);
                    enc_linear_f16(ctx, cmd, A, L.f_lat_f16.offset,
                                   fd_buf, fd_off("latent_projection.weight"), fd_buf, fd_off("latent_projection.bias"),
                                   A, L.f_fh.offset, M, FD, 48);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_fdec_rep_lr];
                        [e setBuffer:A offset:L.f_lr_48.offset atIndex:0];
                        [e setBuffer:A offset:L.f_lr_192.offset atIndex:1];
                        [e setBytes:&M length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(192, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.f_lr_192.offset,
                                   fd_buf, fd_off("lr_early_projection.weight"), nil, 0,
                                   A, L.f_lr_add.offset, M, FD, 192);
                    {
                        uint32_t cnt = M * FD;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_add_inplace];
                        [e setBuffer:A offset:L.f_fh.offset atIndex:0];
                        [e setBuffer:A offset:L.f_lr_add.offset atIndex:1];
                        [e setBytes:&cnt length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }
                ctx->weights.release_range(sa.file_offset, sa.byte_size);

                const float feps = 1e-5f, fscale = 1.0f / std::sqrt(64.0f);
                const uint32_t fheads = 8, fkvh = 2, fhdim = 64;

                auto enc_fblk = [&](id<MTLCommandBuffer> bc, const std::string& pfx,
                                    size_t h_off, uint32_t tc, uint32_t tf,
                                    size_t q_off, size_t k_off, size_t v_off,
                                    size_t a_off, size_t n_off, size_t g_off, size_t u_off,
                                    uint32_t ffn_chunk) {
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:h_off atIndex:0];
                        [e setBuffer:fd_buf offset:fd_off(pfx + "attention_norm.weight") atIndex:1];
                        [e setBuffer:A offset:n_off atIndex:2];
                        [e setBytes:&FD length:4 atIndex:3];
                        [e setBytes:&feps length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(tc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, bc, A, n_off, fd_buf, fd_off(pfx + "attention.query.weight"), fd_buf, fd_off(pfx + "attention.query.bias"), A, q_off, tc, 512, 512);
                    enc_linear_f16(ctx, bc, A, n_off, fd_buf, fd_off(pfx + "attention.key.weight"),   fd_buf, fd_off(pfx + "attention.key.bias"),   A, k_off, tc, 128, 512);
                    enc_linear_f16(ctx, bc, A, n_off, fd_buf, fd_off(pfx + "attention.value.weight"), fd_buf, fd_off(pfx + "attention.value.bias"), A, v_off, tc, 128, 512);
                    uint32_t rows = tc * fkvh, t0z = 0;
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rms_head];
                        [e setBuffer:A offset:k_off atIndex:0];
                        [e setBuffer:fd_buf offset:fd_off(pfx + "attention.key_norm.weight") atIndex:1];
                        [e setBytes:&rows length:4 atIndex:2];
                        [e setBytes:&fhdim length:4 atIndex:3];
                        [e setBytes:&feps length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rms_head];
                        [e setBuffer:A offset:v_off atIndex:0];
                        [e setBuffer:fd_buf offset:fd_off(pfx + "attention.value_norm.weight") atIndex:1];
                        [e setBytes:&rows length:4 atIndex:2];
                        [e setBytes:&fhdim length:4 atIndex:3];
                        [e setBytes:&feps length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rope_fdec];
                        [e setBuffer:A offset:q_off atIndex:0];
                        [e setBuffer:fd_buf offset:t_freq_off atIndex:1];
                        [e setBuffer:fd_buf offset:h_freq_off atIndex:2];
                        [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                        [e setBytes:&t0z length:4 atIndex:4];
                        [e setBytes:&tf length:4 atIndex:5];
                        [e setBytes:&Hlat length:4 atIndex:6];
                        [e setBytes:&Wlat length:4 atIndex:7];
                        [e setBytes:&fheads length:4 atIndex:8];
                        [e dispatchThreads:MTLSizeMake(fheads, tc, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rope_fdec];
                        [e setBuffer:A offset:k_off atIndex:0];
                        [e setBuffer:fd_buf offset:t_freq_off atIndex:1];
                        [e setBuffer:fd_buf offset:h_freq_off atIndex:2];
                        [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                        [e setBytes:&t0z length:4 atIndex:4];
                        [e setBytes:&tf length:4 atIndex:5];
                        [e setBytes:&Hlat length:4 atIndex:6];
                        [e setBytes:&Wlat length:4 atIndex:7];
                        [e setBytes:&fkvh length:4 atIndex:8];
                        [e dispatchThreads:MTLSizeMake(fkvh, tc, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_sdpa];
                        [e setBuffer:A offset:q_off atIndex:0];
                        [e setBuffer:A offset:k_off atIndex:1];
                        [e setBuffer:A offset:v_off atIndex:2];
                        [e setBuffer:A offset:a_off atIndex:3];
                        [e setBytes:&tc length:4 atIndex:4];
                        [e setBytes:&tc length:4 atIndex:5];
                        [e setBytes:&fheads length:4 atIndex:6];
                        [e setBytes:&fkvh length:4 atIndex:7];
                        [e setBytes:&fhdim length:4 atIndex:8];
                        [e setBytes:&fscale length:4 atIndex:9];
                        [e dispatchThreadgroups:MTLSizeMake(tc * fheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, bc, A, a_off, fd_buf, fd_off(pfx + "attention.output.weight"), fd_buf, fd_off(pfx + "attention.output.bias"), A, n_off, tc, 512, 512);
                    {
                        uint32_t cnt = tc * FD;
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_add_inplace];
                        [e setBuffer:A offset:h_off atIndex:0];
                        [e setBuffer:A offset:n_off atIndex:1];
                        [e setBytes:&cnt length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }

                    // Chunked FFN (aliases q..a scratch, eliminates 134 MiB full gate+up buffers!)
                    const size_t fn_w   = fd_off(pfx + "feed_forward_norm.weight");
                    const size_t g_w    = fd_off(pfx + "feed_forward.gate.weight");
                    const size_t g_b    = fd_off(pfx + "feed_forward.gate.bias");
                    const size_t u_w    = fd_off(pfx + "feed_forward.up.weight");
                    const size_t u_b    = fd_off(pfx + "feed_forward.up.bias");
                    const size_t d_w    = fd_off(pfx + "feed_forward.down.weight");
                    const size_t d_b    = fd_off(pfx + "feed_forward.down.bias");
                    for (uint32_t c0 = 0; c0 < tc; c0 += ffn_chunk) {
                        uint32_t cm = std::min(ffn_chunk, tc - c0);
                        size_t row_off = size_t(c0) * FD * sizeof(__fp16);
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rmsnorm];
                            [e setBuffer:A offset:h_off + row_off atIndex:0];
                            [e setBuffer:fd_buf offset:fn_w atIndex:1];
                            [e setBuffer:A offset:n_off atIndex:2];
                            [e setBytes:&FD length:4 atIndex:3];
                            [e setBytes:&feps length:4 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, bc, A, n_off, fd_buf, g_w, fd_buf, g_b, A, g_off, cm, FFFN, FD);
                        enc_linear_f16(ctx, bc, A, n_off, fd_buf, u_w, fd_buf, u_b, A, u_off, cm, FFFN, FD);
                        {
                            uint32_t cnt = cm * FFFN;
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_swiglu];
                            [e setBuffer:A offset:g_off atIndex:0];
                            [e setBuffer:A offset:u_off atIndex:1];
                            [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, bc, A, g_off, fd_buf, d_w, fd_buf, d_b, A, n_off, cm, FD, FFFN);
                        {
                            uint32_t cnt = cm * FD;
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_add_inplace];
                            [e setBuffer:A offset:h_off + row_off atIndex:0];
                            [e setBuffer:A offset:n_off atIndex:1];
                            [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                    }
                };

                // 4.2 Backbone 12 blocks (batched 4 blocks per command buffer to minimize CPU-GPU syncs)
                for (int bi = 0; bi < 12; bi += 4) {
                    if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
                    id<MTLCommandBuffer> bc = [queue commandBuffer];
                    for (int k = 0; k < 4 && (bi + k) < 12; ++k) {
                        enc_fblk(bc, "backbone.blocks." + std::to_string(bi + k) + ".",
                                 L.f_fh.offset, M, 1,
                                 L.f_fq.offset, L.f_fk.offset, L.f_fv.offset,
                                 L.f_fa.offset, L.f_fn.offset, L.f_fg.offset, L.f_fu.offset,
                                 L.fdec_bb_ffn_chunk);
                    }
                    [bc commit];
                    [bc waitUntilCompleted];
                }

                if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;

                // 4.3 Temporal projection + 2 Refinement blocks + Spatial projection + PixelShuffle (1 cmd buffer!)
                {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    enc_linear_f16(ctx, cmd, A, L.f_fh.offset,
                                   fd_buf, fd_off("temporal_projection.weight"),
                                   fd_buf, fd_off("temporal_projection.bias"),
                                   A, L.f_tp.offset, M, 2048, FD);
                    enc_linear_f16(ctx, cmd, A, L.f_lr_48.offset,
                                   fd_buf, fd_off("lr_late_projection.weight"), nil, 0,
                                   A, L.f_ll.offset, M, FD, 48);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_fdec_tp_add];
                        [e setBuffer:A offset:L.f_tp.offset atIndex:0];
                        [e setBuffer:A offset:L.f_ll.offset atIndex:1];
                        [e setBuffer:A offset:L.f_rh.offset atIndex:2];
                        [e setBytes:&M length:4 atIndex:3];
                        [e setBytes:&FD length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(FD, M, 4) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }

                    for (int ri = 0; ri < 2; ++ri) {
                        enc_fblk(cmd, "temporal_refinement.blocks." + std::to_string(ri) + ".",
                                 L.f_rh.offset, M4, 4,
                                 L.f_rq.offset, L.f_rk.offset, L.f_rv.offset,
                                 L.f_ra.offset, L.f_rn.offset, L.f_rg.offset, L.f_ru.offset,
                                 L.fdec_rf_ffn_chunk);
                    }

                    // Spatial projection on last temporal frame (frame 3 of 0..3)
                    const size_t last_frame_off = L.f_rh.offset + 3ULL * M * FD * sizeof(__fp16);
                    enc_linear_f16(ctx, cmd, A, last_frame_off,
                                   fd_buf, fd_off("spatial_projection.0.weight"),
                                   fd_buf, fd_off("spatial_projection.0.bias"),
                                   A, L.f_sp0.offset, M, 2048, 512);
                    {
                        uint32_t cnt = M * 2048;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_silu];
                        [e setBuffer:A offset:L.f_sp0.offset atIndex:0];
                        [e setBytes:&cnt length:4 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.f_sp0.offset,
                                   fd_buf, fd_off("spatial_projection.2.weight"),
                                   fd_buf, fd_off("spatial_projection.2.bias"),
                                   A, L.f_sp1.offset, M, 768, 2048);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_fdec_ps_u8];
                        [e setBuffer:A offset:L.f_sp1.offset atIndex:0];
                        [e setBuffer:A offset:L.f_rgb_out.offset atIndex:1];
                        [e setBytes:&Hlat length:4 atIndex:2];
                        [e setBytes:&Wlat length:4 atIndex:3];
                        [e dispatchThreads:MTLSizeMake(padded_w, padded_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                        [e endEncoding];
                    }
                    [cmd commit];
                    [cmd waitUntilCompleted];
                }
            }
            ctx->weights.release_range(fd.file_offset, fd.byte_size);
        }
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_after_dit).count();
            std::fprintf(stderr, "[prof] Stage4 (FlashDecoder 12+2L): %.1f ms | foot=%.1f MiB\n",
                         ms, current_phys_footprint_mib());
        }

        std::memcpy(rgb_out, static_cast<const uint8_t*>(A.contents) + L.f_rgb_out.offset, rgb_bytes);
        ctx->latent_offset += 1;
        if (cb) cb(user_data, total_steps, total_steps, "完成", 1.0f);
        return RECAVSR_OK;
    }
}

}  // extern "C"
