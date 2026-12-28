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

static bool commit_and_check(id<MTLCommandBuffer> cmd, const char* tag) {
    [cmd commit];
    [cmd waitUntilCompleted];
    if (cmd.status != MTLCommandBufferStatusCompleted) {
        NSError* err = cmd.error;
        std::fprintf(stderr, "[metal] ERROR in %s: status=%ld err=%s\n",
                     tag ? tag : "?",
                     long(cmd.status),
                     err ? [[err localizedDescription] UTF8String] : "(none)");
        return false;
    }
    return true;
}

struct RecaVSRContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;

    // Compiled pipelines (all 6 Metal libraries)
    id<MTLComputePipelineState> pso_dequant_w8 = nil;
    id<MTLComputePipelineState> pso_gemm_f16 = nil;
    id<MTLComputePipelineState> pso_gemm_w8 = nil;
    id<MTLComputePipelineState> pso_gemm_w8_gr = nil;
    id<MTLComputePipelineState> pso_gemm_w4 = nil;
    id<MTLComputePipelineState> pso_gemm_w4_gr = nil;
    id<MTLComputePipelineState> pso_rmsnorm = nil;
    id<MTLComputePipelineState> pso_ch_rmsnorm = nil;
    id<MTLComputePipelineState> pso_adaln = nil;
    id<MTLComputePipelineState> pso_ln_affine = nil;
    id<MTLComputePipelineState> pso_gated_res = nil;
    id<MTLComputePipelineState> pso_gelu = nil;
    id<MTLComputePipelineState> pso_silu = nil;
    id<MTLComputePipelineState> pso_swiglu = nil;
    id<MTLComputePipelineState> pso_add_inplace = nil;
    id<MTLComputePipelineState> pso_add_bias = nil;
    id<MTLComputePipelineState> pso_feather_acc = nil;
    id<MTLComputePipelineState> pso_norm_canvas = nil;
    id<MTLComputePipelineState> pso_sdpa = nil;
    id<MTLComputePipelineState> pso_sdpa_cross = nil;
    id<MTLComputePipelineState> pso_conv3d = nil;
    id<MTLComputePipelineState> pso_im2col = nil;
    id<MTLComputePipelineState> pso_scatter_mc = nil;
    id<MTLComputePipelineState> pso_lq_unshuf = nil;
    id<MTLComputePipelineState> pso_ct2tc = nil;
    id<MTLComputePipelineState> pso_patch_embed = nil;
    id<MTLComputePipelineState> pso_unpatchify = nil;
    id<MTLComputePipelineState> pso_rope_dit = nil;
    id<MTLComputePipelineState> pso_paired_attn = nil;
    id<MTLComputePipelineState> pso_paired_attn_tiled = nil;
    id<MTLComputePipelineState> pso_randn = nil;
    id<MTLComputePipelineState> pso_f32_to_f16 = nil;
    id<MTLComputePipelineState> pso_denorm_lat = nil;
    id<MTLComputePipelineState> pso_fdec_lr_un = nil;
    id<MTLComputePipelineState> pso_fdec_rep_lr = nil;
    id<MTLComputePipelineState> pso_fdec_tp_add = nil;
    id<MTLComputePipelineState> pso_fdec_ps_u8 = nil;
    id<MTLComputePipelineState> pso_rms_head = nil;
    id<MTLComputePipelineState> pso_rope_fdec = nil;
    id<MTLComputePipelineState> pso_fdec_attn = nil;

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

    // Phase 4A+: 3-slot ring sub-layer streaming slots (3 x ~61.0 MiB = ~183 MiB total)
    // Enables 100% overlap of Attention / ffn0 / ffn2 / next-layer Attention with ZERO sync I/O stalls!
    id<MTLBuffer> stream_buf[3] = {nil, nil, nil};
    size_t stream_buf_capacity = 0;

    // Phase 3: Optional resident DiT layer buffers for high-memory devices (12 GB+ / Mac).
    std::vector<id<MTLBuffer>> resident_bufs;

    // Item 4: Per-layer DiT streaming KV-cache (indexed by layer_index; allocated only when router != None)
    std::vector<id<MTLBuffer>> dit_k_cache;
    std::vector<id<MTLBuffer>> dit_v_cache;
    std::vector<uint32_t> dit_kv_cached_frames;
    uint32_t dit_kv_max_frames = 2; // 2 recent/anchor latents (saves 420+ MiB vs 6 on 6 GB iPhones)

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
    id<MTLBuffer> chunk_buf,
    uint64_t chunk_base_off,
    const std::string& name,
    id<MTLBuffer> buf_x, size_t x_off,
    id<MTLBuffer> buf_y, size_t y_off,
    uint32_t M,
    uint32_t act_mode = 0
) {
    const auto* tw = layer.find(name + ".weight");
    const auto* ts = layer.find(name + ".weight.qscale");
    if (!tw || !ts || tw->shape.size() != 2) return false;
    if (tw->offset < chunk_base_off || ts->offset < chunk_base_off) return false;
    const auto* tb = layer.find(name + ".bias");
    uint32_t hb = (tb && tb->offset >= chunk_base_off) ? 1u : 0u;

    if (tw->dtype == "u4") {
        const auto* tz = layer.find(name + ".weight.qzero");
        if (!tz || tz->offset < chunk_base_off) return false;
        uint32_t N = static_cast<uint32_t>(tw->shape[0]);
        uint32_t K = static_cast<uint32_t>(tw->shape[1]) * 2u; // packed 2 nibbles/byte
        uint32_t ng = static_cast<uint32_t>(ts->shape.back());
        uint32_t G = (ng > 0) ? (K / ng) : 64u;
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        [e setComputePipelineState:ctx->pso_gemm_w4];
        [e setBuffer:buf_x offset:x_off atIndex:0];
        [e setBuffer:chunk_buf offset:(tw->offset - chunk_base_off) atIndex:1];
        [e setBuffer:chunk_buf offset:(ts->offset - chunk_base_off) atIndex:2];
        [e setBuffer:chunk_buf offset:(tz->offset - chunk_base_off) atIndex:3];
        [e setBuffer:(hb ? chunk_buf : buf_x) offset:(hb ? (tb->offset - chunk_base_off) : x_off) atIndex:4];
        [e setBuffer:buf_y offset:y_off atIndex:5];
        [e setBytes:&M length:4 atIndex:6];
        [e setBytes:&N length:4 atIndex:7];
        [e setBytes:&K length:4 atIndex:8];
        [e setBytes:&G length:4 atIndex:9];
        [e setBytes:&hb length:4 atIndex:10];
        [e setBytes:&act_mode length:4 atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        return true;
    }

    uint32_t N = static_cast<uint32_t>(tw->shape[0]);
    uint32_t K = static_cast<uint32_t>(tw->shape[1]);
    uint32_t G = ctx->manifest.group_size;

    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:ctx->pso_gemm_w8];
    [e setBuffer:buf_x offset:x_off atIndex:0];
    [e setBuffer:chunk_buf offset:(tw->offset - chunk_base_off) atIndex:1];
    [e setBuffer:chunk_buf offset:(ts->offset - chunk_base_off) atIndex:2];
    [e setBuffer:(hb ? chunk_buf : buf_x) offset:(hb ? (tb->offset - chunk_base_off) : x_off) atIndex:3];
    [e setBuffer:buf_y offset:y_off atIndex:4];
    [e setBytes:&M length:4 atIndex:5];
    [e setBytes:&N length:4 atIndex:6];
    [e setBytes:&K length:4 atIndex:7];
    [e setBytes:&G length:4 atIndex:8];
    [e setBytes:&hb length:4 atIndex:9];
    [e setBytes:&act_mode length:4 atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    return true;
}

bool enc_w8_linear_gated_res(
    RecaVSRContext* ctx,
    id<MTLCommandBuffer> cmd,
    const recavsr::LayerManifest& layer,
    id<MTLBuffer> chunk_buf,
    uint64_t chunk_base_off,
    const std::string& name,
    id<MTLBuffer> buf_x, size_t x_off,
    id<MTLBuffer> buf_gate, size_t gate_off,
    id<MTLBuffer> buf_hidden, size_t hidden_off,
    uint32_t M
) {
    const auto* tw = layer.find(name + ".weight");
    const auto* ts = layer.find(name + ".weight.qscale");
    if (!tw || !ts || tw->shape.size() != 2) return false;
    if (tw->offset < chunk_base_off || ts->offset < chunk_base_off) return false;
    const auto* tb = layer.find(name + ".bias");
    uint32_t hb = (tb && tb->offset >= chunk_base_off) ? 1u : 0u;

    if (tw->dtype == "u4") {
        const auto* tz = layer.find(name + ".weight.qzero");
        if (!tz || tz->offset < chunk_base_off) return false;
        uint32_t N = static_cast<uint32_t>(tw->shape[0]);
        uint32_t K = static_cast<uint32_t>(tw->shape[1]) * 2u;
        uint32_t ng = static_cast<uint32_t>(ts->shape.back());
        uint32_t G = (ng > 0) ? (K / ng) : 64u;
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        [e setComputePipelineState:ctx->pso_gemm_w4_gr];
        [e setBuffer:buf_x offset:x_off atIndex:0];
        [e setBuffer:chunk_buf offset:(tw->offset - chunk_base_off) atIndex:1];
        [e setBuffer:chunk_buf offset:(ts->offset - chunk_base_off) atIndex:2];
        [e setBuffer:chunk_buf offset:(tz->offset - chunk_base_off) atIndex:3];
        [e setBuffer:(hb ? chunk_buf : buf_x) offset:(hb ? (tb->offset - chunk_base_off) : x_off) atIndex:4];
        [e setBuffer:buf_gate offset:gate_off atIndex:5];
        [e setBuffer:buf_hidden offset:hidden_off atIndex:6];
        [e setBytes:&M length:4 atIndex:7];
        [e setBytes:&N length:4 atIndex:8];
        [e setBytes:&K length:4 atIndex:9];
        [e setBytes:&G length:4 atIndex:10];
        [e setBytes:&hb length:4 atIndex:11];
        [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
        return true;
    }

    uint32_t N = static_cast<uint32_t>(tw->shape[0]);
    uint32_t K = static_cast<uint32_t>(tw->shape[1]);
    uint32_t G = ctx->manifest.group_size;

    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
    [e setComputePipelineState:ctx->pso_gemm_w8_gr];
    [e setBuffer:buf_x offset:x_off atIndex:0];
    [e setBuffer:chunk_buf offset:(tw->offset - chunk_base_off) atIndex:1];
    [e setBuffer:chunk_buf offset:(ts->offset - chunk_base_off) atIndex:2];
    [e setBuffer:(hb ? chunk_buf : buf_x) offset:(hb ? (tb->offset - chunk_base_off) : x_off) atIndex:3];
    [e setBuffer:buf_gate offset:gate_off atIndex:4];
    [e setBuffer:buf_hidden offset:hidden_off atIndex:5];
    [e setBytes:&M length:4 atIndex:6];
    [e setBytes:&N length:4 atIndex:7];
    [e setBytes:&K length:4 atIndex:8];
    [e setBytes:&G length:4 atIndex:9];
    [e setBytes:&hb length:4 atIndex:10];
    [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
       threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    return true;
}

// Helper for static_assets linear/conv GEMM: supports both FP16 and W8A16-G128 (i8) seamlessly!
void enc_sec_linear_auto(
    RecaVSRContext* ctx,
    id<MTLCommandBuffer> cmd,
    const recavsr::SectionManifest& sec,
    id<MTLBuffer> sec_buf,
    const std::string& w_name,
    const std::string& b_name,
    id<MTLBuffer> X, size_t x_off,
    id<MTLBuffer> Y, size_t y_off,
    uint32_t M, uint32_t N, uint32_t K
) {
    const auto* tw = sec.find(w_name);
    const auto* tb = b_name.empty() ? nullptr : sec.find(b_name);
    if (!tw) return;
    if (tw->dtype == "i8") {
        const auto* ts = sec.find(w_name + ".qscale");
        if (!ts) return;
        uint32_t G = ctx->manifest.group_size, hb = tb ? 1u : 0u, act = 0u;
        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
        [e setComputePipelineState:ctx->pso_gemm_w8];
        [e setBuffer:X offset:x_off atIndex:0];
        [e setBuffer:sec_buf offset:tw->offset atIndex:1];
        [e setBuffer:sec_buf offset:ts->offset atIndex:2];
        [e setBuffer:(tb ? sec_buf : X) offset:(tb ? tb->offset : x_off) atIndex:3];
        [e setBuffer:Y offset:y_off atIndex:4];
        [e setBytes:&M length:4 atIndex:5];
        [e setBytes:&N length:4 atIndex:6];
        [e setBytes:&K length:4 atIndex:7];
        [e setBytes:&G length:4 atIndex:8];
        [e setBytes:&hb length:4 atIndex:9];
        [e setBytes:&act length:4 atIndex:10];
        [e dispatchThreadgroups:MTLSizeMake((N + 63) / 64, (M + 63) / 64, 1)
           threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding];
    } else {
        enc_linear_f16(ctx, cmd, X, x_off, sec_buf, tw->offset,
                       tb ? sec_buf : nil, tb ? tb->offset : 0, Y, y_off, M, N, K);
    }
}

// Unified static lifetime-aliasing layout across all 4 stages (supports multi-tile batching!).
struct PipelineArenaLayout {
    size_t total_bytes = 0;
    size_t dit_peak_bytes = 0;
    size_t fdec_peak_bytes = 0;
    uint32_t dit_micro_batch = 1; // number of tiles processed together in DiT attention/GEMMs

    // Persistent across stages
    recavsr::StaticArena::Allocation rgb_in;    // 1 tile RGB scratch
    recavsr::StaticArena::Allocation noise;     // 1 shared noise tensor (all tiles share seed)
    recavsr::StaticArena::Allocation lat_out;   // [tile_count, 48, M] float
    recavsr::StaticArena::Allocation dit_mod;   // 6 * D float (72 KB, survives sub-layer swap)

    // Stage 1 & 2: LQ4xProj + PatchEmbed (per-tile into hidden[tile_count])
    recavsr::StaticArena::Allocation hidden;    // [tile_count, TOK, D] half
    recavsr::StaticArena::Allocation lq_o;      // [TOK, D] half
    recavsr::StaticArena::Allocation lq_u;
    recavsr::StaticArena::Allocation c1;
    recavsr::StaticArena::Allocation c2_mc;
    recavsr::StaticArena::Allocation im2col;
    recavsr::StaticArena::Allocation conv1_tmp;
    uint32_t conv1_chunk = 0;
    uint32_t conv2_chunk = 0;
    recavsr::StaticArena::Allocation noise_h;

    // Stage 3: DiT (aliased Attention for dit_micro_batch tiles & Chunked FFN)
    recavsr::StaticArena::Allocation dit_norm;
    recavsr::StaticArena::Allocation dit_q;
    recavsr::StaticArena::Allocation dit_k;
    recavsr::StaticArena::Allocation dit_v;
    recavsr::StaticArena::Allocation dit_ao;
    recavsr::StaticArena::Allocation dit_ffn_chunk;
    recavsr::StaticArena::Allocation dit_proj_chunk;
    recavsr::StaticArena::Allocation dit_pred;
    uint32_t dit_ffn_chunk_rows = 0;

    // Stage 4: FlashDecoder-S 12+2 (per-tile, rewinds back to mark_base!)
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
    uint32_t padded_h, uint32_t padded_w, uint32_t tile_count, uint32_t D, uint32_t FFN
) {
    PipelineArenaLayout L{};
    const uint32_t Hlat = padded_h / 16, Wlat = padded_w / 16;
    const uint32_t Hp = Hlat / 2, Wp = Wlat / 2;
    const uint32_t M = Hlat * Wlat, M4 = M * 4, TOK = Hp * Wp;
    const uint32_t FD = 512, FFFN = 2048;
    const size_t rgb_bytes = size_t(padded_h) * padded_w * 3;

    // Keep DiT micro-batch activation tokens <= 2304 (~67 MiB scratch) so 6 GB iPhones stay safe.
    uint32_t max_mb = std::max(1u, 2304u / std::max(1u, TOK));
    L.dit_micro_batch = std::min(tile_count, std::min(max_mb, 4u));
    const uint32_t MB_TOK = L.dit_micro_batch * TOK;

    recavsr::StaticArena arena(0, 256);

    // Base persistent allocations
    L.rgb_in  = arena.alloc(rgb_bytes, "rgb_in");
    L.noise   = arena.alloc(48ULL * M * sizeof(float), "noise");
    L.noise_h = arena.alloc(48ULL * M * sizeof(__fp16), "noise_h");
    L.lat_out = arena.alloc(size_t(tile_count) * 48ULL * M * sizeof(float), "lat_out");
    L.dit_mod = arena.alloc(6ULL * D * sizeof(float), "dit_mod");
    const size_t mark_base = arena.mark();

    // ----- Stage 1 & 2 & 3 (LQ4xProj + DiT) -----
    L.hidden = arena.alloc(size_t(tile_count) * TOK * D * sizeof(__fp16), "hidden");
    const size_t mark_after_hidden = arena.mark();

    // Stage 1: LQ4xProj (runs 1 tile at a time)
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

    // Stage 3: DiT 30 layers (micro-batched across dit_micro_batch tiles!)
    arena.rewind(mark_after_hidden);
    L.dit_norm = arena.alloc(size_t(MB_TOK) * D * sizeof(__fp16), "dit_norm");
    const size_t mark_dit_scratch = arena.mark();

    // Sub-phase 3a: Attention
    L.dit_q  = arena.alloc(size_t(MB_TOK) * D * sizeof(__fp16), "dit_q");
    L.dit_k  = arena.alloc(size_t(MB_TOK) * D * sizeof(__fp16), "dit_k");
    L.dit_v  = arena.alloc(size_t(MB_TOK) * D * sizeof(__fp16), "dit_v");
    L.dit_ao = arena.alloc(size_t(MB_TOK) * D * sizeof(__fp16), "dit_ao");

    // Sub-phase 3b: Chunked FFN (aliases dit_q..dit_ao; larger chunk 512 when micro-batched for better GEMM!)
    arena.rewind(mark_dit_scratch);
    L.dit_ffn_chunk_rows = std::min(MB_TOK, (L.dit_micro_batch > 1) ? 512u : 256u);
    L.dit_ffn_chunk  = arena.alloc(size_t(L.dit_ffn_chunk_rows) * FFN * sizeof(__fp16), "dit_ffn_chunk");
    L.dit_proj_chunk = arena.alloc(size_t(L.dit_ffn_chunk_rows) * D * sizeof(__fp16), "dit_proj_chunk");

    // Sub-phase 3c: proj_out (1 tile at a time)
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

    L.f_lat_f16 = arena.alloc(size_t(M) * 48ULL * sizeof(__fp16), "f_lat_f16");
    L.f_lr_un   = arena.alloc(size_t(M) * 768ULL * sizeof(__fp16), "f_lr_un");
    L.f_lr_192  = arena.alloc(size_t(M) * 192ULL * sizeof(__fp16), "f_lr_192");
    L.f_lr_add  = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_lr_add");
    track_fdec();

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

    arena.rewind(mark_fdec_bb);
    L.f_rh = arena.alloc(size_t(M4) * FD * sizeof(__fp16), "f_rh");
    const size_t mark_fdec_rf = arena.mark();
    L.f_tp = arena.alloc(size_t(M) * 2048ULL * sizeof(__fp16), "f_tp");
    L.f_ll = arena.alloc(size_t(M) * FD * sizeof(__fp16), "f_ll");
    track_fdec();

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

    arena.rewind(mark_fdec_rf);
    L.f_sp0     = arena.alloc(size_t(M) * 2048ULL * sizeof(__fp16), "f_sp0");
    L.f_sp1     = arena.alloc(size_t(M) * 768ULL * sizeof(__fp16), "f_sp1");
    L.f_rgb_out = arena.alloc(rgb_bytes, "f_rgb_out");
    track_fdec();

    L.fdec_peak_bytes = fdec_start_hw;
    L.total_bytes = arena.high_water();
    return L;
}

// Compute the 3 contiguous sub-layer byte spans inside a DiT layer for Phase 4A streaming.
struct LayerSubSpans {
    uint64_t attn_off = 0, attn_len = 0;
    uint64_t ffn0_off = 0, ffn0_len = 0;
    uint64_t ffn2_off = 0, ffn2_len = 0;
    bool valid = false;
};

LayerSubSpans compute_layer_sub_spans(const recavsr::LayerManifest& lm) {
    LayerSubSpans s{};
    const auto* t_f0 = lm.find("ffn.net.0.proj.weight");
    const auto* t_f2 = lm.find("ffn.net.2.weight");
    if (!t_f0 || !t_f2 || t_f0->offset == 0 || t_f2->offset <= t_f0->offset || t_f2->offset >= lm.byte_size) {
        return s;
    }
    s.attn_off = 0;
    s.attn_len = t_f0->offset;
    s.ffn0_off = t_f0->offset;
    s.ffn0_len = t_f2->offset - t_f0->offset;
    s.ffn2_off = t_f2->offset;
    s.ffn2_len = lm.byte_size - t_f2->offset;
    s.valid = true;
    return s;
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
        ctx->pso_sdpa_cross  = build_pso(ctx->device, lib_a, "sdpa_cross_tiled_d128_f16");
        ctx->pso_gemm_f16    = build_pso(ctx->device, lib_g, "gemm_f16_simd");
        ctx->pso_gemm_w8     = build_pso(ctx->device, lib_g, "gemm_w8a16_simd");
        ctx->pso_gemm_w8_gr  = build_pso(ctx->device, lib_g, "gemm_w8a16_simd_gated_res");
        ctx->pso_gemm_w4     = build_pso(ctx->device, lib_g, "gemm_w4a16_asym_simd");
        ctx->pso_gemm_w4_gr  = build_pso(ctx->device, lib_g, "gemm_w4a16_asym_simd_gated_res");
        ctx->pso_ch_rmsnorm  = build_pso(ctx->device, lib_g, "channel_rmsnorm_f16");
        ctx->pso_lq_unshuf   = build_pso(ctx->device, lib_g, "lq_pixel_unshuffle16_u8_to_f16");
        ctx->pso_add_inplace = build_pso(ctx->device, lib_g, "add_inplace_f16");
        ctx->pso_add_bias    = build_pso(ctx->device, lib_g, "add_bias_f16");
        ctx->pso_feather_acc = build_pso(ctx->device, lib_o, "feather_accumulate_rgb");
        ctx->pso_norm_canvas = build_pso(ctx->device, lib_o, "normalize_canvas_to_rgb_u8");
        ctx->pso_conv3d      = build_pso(ctx->device, lib_f, "conv3d_causal_k4x3x3_f16");
        ctx->pso_im2col      = build_pso(ctx->device, lib_f, "im2col_causal_k4x3x3_f16");
        ctx->pso_scatter_mc  = build_pso(ctx->device, lib_f, "scatter_mc_to_cm_f16");
        ctx->pso_patch_embed = build_pso(ctx->device, lib_f, "patch_embed_1x2x2_f16");
        ctx->pso_unpatchify  = build_pso(ctx->device, lib_f, "unpatchify_noise_sub_f32");
        ctx->pso_paired_attn = build_pso(ctx->device, lib_f, "paired_local_attn_f16");
        ctx->pso_paired_attn_tiled = build_pso(ctx->device, lib_f, "paired_local_attn_tiled_d128_f16");
        ctx->pso_ln_affine   = build_pso(ctx->device, lib_f, "layernorm_affine_f16");
        ctx->pso_rope_dit    = build_pso(ctx->device, lib_f, "dit_apply_rope_3d_f16");
        ctx->pso_ct2tc       = build_pso(ctx->device, lib_f, "ct_to_tc_f16");
        ctx->pso_fdec_lr_un  = build_pso(ctx->device, lib_d, "fdec_lr_patch_unshuffle_u8_f16");
        ctx->pso_fdec_rep_lr = build_pso(ctx->device, lib_d, "fdec_repeat_lr48_to_192");
        ctx->pso_fdec_tp_add = build_pso(ctx->device, lib_d, "fdec_temporal_add_lr_late");
        ctx->pso_fdec_ps_u8  = build_pso(ctx->device, lib_d, "fdec_pixel_shuffle_to_u8");
        ctx->pso_rms_head    = build_pso(ctx->device, lib_d, "rmsnorm_per_head_f16");
        ctx->pso_rope_fdec   = build_pso(ctx->device, lib_d, "fdec_apply_rope_3d_f16");
        ctx->pso_fdec_attn   = build_pso(ctx->device, lib_d, "fdec_local_gqa_attn_f16");
        ctx->pso_denorm_lat  = build_pso(ctx->device, lib_d, "wan_denorm_latent_to_fdec_f16");
        ctx->pso_randn       = build_pso(ctx->device, lib_d, "fill_randn_f32");
        ctx->pso_f32_to_f16  = build_pso(ctx->device, lib_d, "f32_to_f16");

        if (!ctx->pso_gemm_f16 || !ctx->pso_gemm_w8 || !ctx->pso_gemm_w8_gr ||
            !ctx->pso_gemm_w4 || !ctx->pso_gemm_w4_gr || !ctx->pso_sdpa_cross ||
            !ctx->pso_add_bias || !ctx->pso_feather_acc || !ctx->pso_norm_canvas ||
            !ctx->pso_paired_attn_tiled ||
            !ctx->pso_adaln || !ctx->pso_gelu ||
            !ctx->pso_im2col || !ctx->pso_scatter_mc || !ctx->pso_patch_embed || !ctx->pso_unpatchify ||
            !ctx->pso_paired_attn || !ctx->pso_fdec_ps_u8 || !ctx->pso_rope_dit ||
            !ctx->pso_f32_to_f16 || !ctx->pso_fdec_rep_lr || !ctx->pso_fdec_tp_add || !ctx->pso_fdec_attn) {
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

        ctx->resident_layers = std::min<uint32_t>(cfg->resident_layers, ctx->manifest.num_layers);
        ctx->resident_bufs.resize(ctx->resident_layers, nil);
        ctx->dit_k_cache.assign(ctx->manifest.num_layers, nil);
        ctx->dit_v_cache.assign(ctx->manifest.num_layers, nil);
        ctx->dit_kv_cached_frames.assign(ctx->manifest.num_layers, 0);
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
    ctx->stream_buf[2] = nil;
    ctx->stream_buf_capacity = 0;
    for (auto& rb : ctx->resident_bufs) rb = nil;
    for (auto& kc : ctx->dit_k_cache) kc = nil;
    for (auto& vc : ctx->dit_v_cache) vc = nil;
    std::fill(ctx->dit_kv_cached_frames.begin(), ctx->dit_kv_cached_frames.end(), 0);
    return RECAVSR_OK;
}

void recavsr_set_video_kv_frames(RecaVSRContext* ctx, uint32_t max_frames) {
    if (!ctx) return;
    ctx->dit_kv_max_frames = max_frames;
    if (max_frames == 0) {
        std::fill(ctx->dit_k_cache.begin(), ctx->dit_k_cache.end(), nil);
        std::fill(ctx->dit_v_cache.begin(), ctx->dit_v_cache.end(), nil);
        std::fill(ctx->dit_kv_cached_frames.begin(), ctx->dit_kv_cached_frames.end(), 0);
    }
}

RecaVSRStatus recavsr_reset_stream(RecaVSRContext* ctx, uint32_t padded_height, uint32_t padded_width, uint32_t seed) {
    if (!ctx) return RECAVSR_ERR_INVALID_ARG;
    if (padded_height % 32 != 0 || padded_width % 32 != 0) return RECAVSR_ERR_INVALID_ARG;
    ctx->padded_h = padded_height;
    ctx->padded_w = padded_width;
    ctx->seed = seed;
    ctx->latent_offset = 0;
    for (auto& r : ctx->routers) r.reset();
    std::fill(ctx->dit_kv_cached_frames.begin(), ctx->dit_kv_cached_frames.end(), 0);
    return RECAVSR_OK;
}

// Complete 45-layer ReCaVSR forward pass supporting Layer-Major Multi-Tile Batching:
//   - Phase 1: FlashDecoder 24x24 local spatial window + 16x GQA/T K/V reuse
//   - Phase 2: Layer-major multi-tile batching (streams each DiT layer ONCE across all tiles)
//   - Phase 3: 64x64 W8A16 GEMM + optional resident layer cache
//   - Phase 4A: Sub-layer double-buffered F_NOCACHE streaming (2 x 61.5 MiB = 123 MiB)
RecaVSRStatus recavsr_process_tiles_batch(
    RecaVSRContext* ctx,
    const uint8_t* const* rgb_in_tiles,
    uint32_t tile_count,
    uint32_t padded_h,
    uint32_t padded_w,
    uint8_t* const* rgb_out_tiles,
    RecaVSRProgressCallback cb,
    void* user_data
) {
    if (!ctx || !rgb_in_tiles || !rgb_out_tiles || tile_count == 0) {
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
        const size_t hidden_tile_bytes = size_t(TOK) * D * sizeof(__fp16);
        const size_t lat_tile_bytes = 48ULL * M * sizeof(float);

        id<MTLDevice> dev = ctx->device;
        id<MTLCommandQueue> queue = ctx->queue;

        // Plan & allocate (or reuse) unified StaticArena
        PipelineArenaLayout L = plan_pipeline_arena(padded_h, padded_w, tile_count, D, FFN);
        if (!ctx->arena_buf || ctx->arena_capacity < L.total_bytes) {
            ctx->arena_buf = [dev newBufferWithLength:L.total_bytes options:MTLResourceStorageModeShared];
            if (!ctx->arena_buf) return RECAVSR_ERR_OOM;
            ctx->arena_capacity = L.total_bytes;
        }
        id<MTLBuffer> A = ctx->arena_buf;

        // Precompute sub-layer spans for Phase 4A streaming (max sub-span is ~61.0 MiB!)
        std::vector<LayerSubSpans> spans(ctx->manifest.num_layers);
        size_t max_sub_bytes = 0;
        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            spans[li] = compute_layer_sub_spans(ctx->manifest.layers[li]);
            if (spans[li].valid) {
                max_sub_bytes = std::max(max_sub_bytes, size_t(spans[li].attn_len));
                max_sub_bytes = std::max(max_sub_bytes, size_t(spans[li].ffn0_len));
                max_sub_bytes = std::max(max_sub_bytes, size_t(spans[li].ffn2_len));
            } else {
                max_sub_bytes = std::max(max_sub_bytes, size_t(ctx->manifest.layers[li].byte_size));
            }
        }

        if (ctx->resident_layers < ctx->manifest.num_layers) {
            if (!ctx->stream_buf[0] || !ctx->stream_buf[1] || !ctx->stream_buf[2] || ctx->stream_buf_capacity < max_sub_bytes) {
                ctx->stream_buf[0] = [dev newBufferWithLength:max_sub_bytes options:MTLResourceStorageModeShared];
                ctx->stream_buf[1] = [dev newBufferWithLength:max_sub_bytes options:MTLResourceStorageModeShared];
                ctx->stream_buf[2] = [dev newBufferWithLength:max_sub_bytes options:MTLResourceStorageModeShared];
                if (!ctx->stream_buf[0] || !ctx->stream_buf[1] || !ctx->stream_buf[2]) return RECAVSR_ERR_OOM;
                ctx->stream_buf_capacity = max_sub_bytes;
            }
        }

        const bool verbose = (std::getenv("RECAVSR_VERBOSE") != nullptr);
        const auto t_start = std::chrono::steady_clock::now();
        if (verbose) {
            std::fprintf(stderr,
                         "[arena] %ux%u tiles=%u (mb=%u) total=%.2f MiB (DiT=%.2f, FDec=%.2f) stream_slot=%.2f MiB | foot=%.1f MiB\n",
                         padded_w, padded_h, tile_count, L.dit_micro_batch,
                         L.total_bytes / (1024.0 * 1024.0),
                         L.dit_peak_bytes / (1024.0 * 1024.0),
                         L.fdec_peak_bytes / (1024.0 * 1024.0),
                         ctx->stream_buf_capacity / (1024.0 * 1024.0),
                         current_phys_footprint_mib());
        }

        if (cb) cb(user_data, 0, total_steps, "LQ4xProj", 0.02f);

        // ===== STAGE 1 & 2: LQ4xProj + Noise + PatchEmbed (runs ONCE per tile while static_assets is mapped) =====
        const auto& sa = ctx->manifest.static_assets;
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!sa_buf) return RECAVSR_ERR_OOM;

                auto sa_off = [&](const std::string& name) -> size_t {
                    const auto* t = sa.find(name);
                    return t ? size_t(t->offset) : 0;
                };

                // Start async pread of Layer 0 Chunk 0 (Attention) while Stage 1+2 runs!
                if (!ctx->manifest.layers.empty() && ctx->resident_layers == 0) {
                    const auto& l0 = ctx->manifest.layers[0];
                    uint64_t len0 = spans[0].valid ? spans[0].attn_len : l0.byte_size;
                    ctx->streamer.read_async(ctx->stream_buf[0].contents, l0.file_offset, len0);
                }

                uint32_t T1 = 1, C1 = 768, C2 = 2048, C3 = 3072, ts2 = 2, ss1 = 1, ss2 = 2;
                float eps = 1e-6f;
                const uint32_t K1 = C1 * 36, K2 = C2 * 36;
                const size_t w_c1 = sa_off("lq_proj.conv1.weight"), b_c1 = sa_off("lq_proj.conv1.bias"), n1_w = sa_off("lq_proj.norm1.weight");
                const size_t w_c2 = sa_off("lq_proj.conv2.weight"), b_c2 = sa_off("lq_proj.conv2.bias"), n2_w = sa_off("lq_proj.norm2.weight");
                const size_t w_op = sa_off("lq_proj.out_proj.weight"), b_op = sa_off("lq_proj.out_proj.bias");
                const size_t w_pe = sa_off("patch_embedding.weight"), b_pe = sa_off("patch_embedding.bias");

                for (uint32_t ti = 0; ti < tile_count; ++ti) {
                    if (ctx->cancelled.load()) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_CANCELLED;
                    }
                    std::memcpy(static_cast<uint8_t*>(A.contents) + L.rgb_in.offset, rgb_in_tiles[ti], rgb_bytes);

                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    // Generate shared noise once on tile 0
                    if (ti == 0) {
                        uint32_t cnt = 48 * M, seed = ctx->seed;
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_randn];
                            [e setBuffer:A offset:L.noise.offset atIndex:0];
                            [e setBytes:&cnt length:4 atIndex:1];
                            [e setBytes:&seed length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_f32_to_f16];
                            [e setBuffer:A offset:L.noise.offset atIndex:0];
                            [e setBuffer:A offset:L.noise_h.offset atIndex:1];
                            [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                    }

                    // 1a. Pixel unshuffle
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

                    // 1b. Conv1 (chunked im2col + GEMM + RMSNorm + SiLU + scatter)
                    for (uint32_t c0 = 0; c0 < M; c0 += L.conv1_chunk) {
                        uint32_t cm = std::min(L.conv1_chunk, M - c0);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_im2col];
                            [e setBuffer:A offset:L.lq_u.offset atIndex:0];
                            [e setBuffer:A offset:L.im2col.offset atIndex:1];
                            [e setBytes:&C1 length:4 atIndex:2]; [e setBytes:&T1 length:4 atIndex:3];
                            [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                            [e setBytes:&T1 length:4 atIndex:6]; [e setBytes:&Hlat length:4 atIndex:7]; [e setBytes:&Wlat length:4 atIndex:8];
                            [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss1 length:4 atIndex:10];
                            [e setBytes:&c0 length:4 atIndex:11]; [e setBytes:&cm length:4 atIndex:12];
                            [e dispatchThreads:MTLSizeMake(K1, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                        enc_sec_linear_auto(ctx, cmd, sa, sa_buf, "lq_proj.conv1.weight", "lq_proj.conv1.bias",
                                            A, L.im2col.offset, A, L.conv1_tmp.offset, cm, C2, K1);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rmsnorm];
                            [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0];
                            [e setBuffer:sa_buf offset:n1_w atIndex:1];
                            [e setBuffer:A offset:L.conv1_tmp.offset atIndex:2];
                            [e setBytes:&C2 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        {
                            uint32_t cnt = cm * C2;
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_silu];
                            [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_scatter_mc];
                            [e setBuffer:A offset:L.conv1_tmp.offset atIndex:0];
                            [e setBuffer:A offset:L.c1.offset atIndex:1];
                            [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&M length:4 atIndex:3];
                            [e setBytes:&c0 length:4 atIndex:4]; [e setBytes:&cm length:4 atIndex:5];
                            [e dispatchThreads:MTLSizeMake(C2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                    }

                    // 1c. Conv2 (chunked im2col + GEMM directly into [TOK, 3072])
                    for (uint32_t c0 = 0; c0 < TOK; c0 += L.conv2_chunk) {
                        uint32_t cm = std::min(L.conv2_chunk, TOK - c0);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_im2col];
                            [e setBuffer:A offset:L.c1.offset atIndex:0];
                            [e setBuffer:A offset:L.im2col.offset atIndex:1];
                            [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&T1 length:4 atIndex:3];
                            [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                            [e setBytes:&T1 length:4 atIndex:6]; [e setBytes:&Hp length:4 atIndex:7]; [e setBytes:&Wp length:4 atIndex:8];
                            [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss2 length:4 atIndex:10];
                            [e setBytes:&c0 length:4 atIndex:11]; [e setBytes:&cm length:4 atIndex:12];
                            [e dispatchThreads:MTLSizeMake(K2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                        enc_sec_linear_auto(ctx, cmd, sa, sa_buf, "lq_proj.conv2.weight", "lq_proj.conv2.bias",
                                            A, L.im2col.offset, A, L.c2_mc.offset + size_t(c0) * C3 * sizeof(__fp16), cm, C3, K2);
                    }

                    // 1d. Norm2 + SiLU + out_proj
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:L.c2_mc.offset atIndex:0];
                        [e setBuffer:sa_buf offset:n2_w atIndex:1];
                        [e setBuffer:A offset:L.c2_mc.offset atIndex:2];
                        [e setBytes:&C3 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        uint32_t cnt = TOK * C3;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_silu];
                        [e setBuffer:A offset:L.c2_mc.offset atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, cmd, A, L.c2_mc.offset, sa_buf, w_op, sa_buf, b_op, A, L.lq_o.offset, TOK, D, D);

                    // 2. PatchEmbed(shared noise_h) + add lq_o -> hidden[ti]
                    size_t h_ti_off = L.hidden.offset + size_t(ti) * hidden_tile_bytes;
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_patch_embed];
                        [e setBuffer:A offset:L.noise_h.offset atIndex:0];
                        [e setBuffer:sa_buf offset:w_pe atIndex:1];
                        [e setBuffer:sa_buf offset:b_pe atIndex:2];
                        [e setBuffer:A offset:h_ti_off atIndex:3];
                        [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5];
                        [e setBytes:&Wlat length:4 atIndex:6]; [e setBytes:&D length:4 atIndex:7];
                        [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    {
                        uint32_t cnt = TOK * D;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_add_inplace];
                        [e setBuffer:A offset:h_ti_off atIndex:0];
                        [e setBuffer:A offset:L.lq_o.offset atIndex:1];
                        [e setBytes:&cnt length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    if (!commit_and_check(cmd, "LQ4xProj_PatchEmbed")) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_METAL;
                    }
                }
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }
        const auto t_after_lq = std::chrono::steady_clock::now();
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(t_after_lq - t_start).count();
            std::fprintf(stderr, "[prof] Stage1+2 (LQ4xProj+PatchEmbed x%u): %.1f ms | foot=%.1f MiB\n",
                         tile_count, ms, current_phys_footprint_mib());
        }
        if (ctx->cancelled.load()) { ctx->streamer.wait(); return RECAVSR_ERR_CANCELLED; }
        if (cb) cb(user_data, 1, total_steps, "DiT", 1.0f / float(total_steps));

        // ===== STAGE 3: 30-layer DiT (Layer-Major Multi-Tile + Sub-Layer Streaming + 64x64 W8A16 GEMM) =====
        const size_t mod_sh  = L.dit_mod.offset + 0ULL * D * sizeof(float);
        const size_t mod_sc1 = L.dit_mod.offset + 1ULL * D * sizeof(float);
        const size_t mod_gt1 = L.dit_mod.offset + 2ULL * D * sizeof(float);
        const size_t mod_cs  = L.dit_mod.offset + 3ULL * D * sizeof(float);
        const size_t mod_csc = L.dit_mod.offset + 4ULL * D * sizeof(float);
        const size_t mod_cg  = L.dit_mod.offset + 5ULL * D * sizeof(float);

        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            if (ctx->cancelled.load()) {
                ctx->streamer.wait();
                return RECAVSR_ERR_CANCELLED;
            }
            const auto& lm = ctx->manifest.layers[li];
            const auto& sp = spans[li];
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

            const bool is_resident = (li < ctx->resident_layers);
            id<MTLBuffer> attn_buf = nil;
            id<MTLBuffer> ffn0_buf = nil;
            id<MTLBuffer> ffn2_buf = nil;
            uint64_t attn_base = 0, ffn0_base = 0, ffn2_base = 0;

            if (is_resident) {
                if (!ctx->resident_bufs[li]) {
                    ctx->resident_bufs[li] = [dev newBufferWithLength:lm.byte_size options:MTLResourceStorageModeShared];
                    if (!ctx->resident_bufs[li]) return RECAVSR_ERR_OOM;
                    if (!ctx->streamer.read_sync(ctx->resident_bufs[li].contents, lm.file_offset, lm.byte_size)) {
                        return RECAVSR_ERR_IO;
                    }
                }
                attn_buf = ffn0_buf = ffn2_buf = ctx->resident_bufs[li];
                attn_base = ffn0_base = ffn2_base = 0;
                std::memcpy(static_cast<uint8_t*>(A.contents) + L.dit_mod.offset,
                            static_cast<const uint8_t*>(attn_buf.contents) + t_mod->offset,
                            6ULL * D * sizeof(float));
                // If next layer is the first streamed layer, kick off its async pread now
                if (li + 1 == ctx->resident_layers && li + 1 < ctx->manifest.num_layers) {
                    const auto& lnext = ctx->manifest.layers[li + 1];
                    uint64_t len_n = spans[li + 1].valid ? spans[li + 1].attn_len : lnext.byte_size;
                    ctx->streamer.read_async(ctx->stream_buf[0].contents, lnext.file_offset, len_n);
                }
            } else {
                // Phase 4A: Sub-layer double-buffered streaming (slot[0] has Chunk 0 Attention)
                if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
                attn_buf = ctx->stream_buf[0];
                attn_base = 0;
                std::memcpy(static_cast<uint8_t*>(A.contents) + L.dit_mod.offset,
                            static_cast<const uint8_t*>(attn_buf.contents) + t_mod->offset,
                            6ULL * D * sizeof(float));
                if (sp.valid) {
                    // Overlap background pread of Chunk 1 (ffn.net.0.proj) into slot[1] while GPU runs Attention!
                    ctx->streamer.read_async(ctx->stream_buf[1].contents, lm.file_offset + sp.ffn0_off, sp.ffn0_len);
                }
            }

            // ----- 3A: Attention + Cross-Attention + AdaLN2 across all tile micro-batches -----
            // Commit per micro-batch so mobile GPUs (A16/A17/A18) never hit the iOS GPU command-buffer watchdog!
            for (uint32_t b0 = 0; b0 < tile_count; b0 += L.dit_micro_batch) {
                @autoreleasepool {
                    if (ctx->cancelled.load()) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_CANCELLED;
                    }
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    uint32_t bn = std::min(L.dit_micro_batch, tile_count - b0);
                    uint32_t BTOK = bn * TOK;
                    size_t h_off = L.hidden.offset + size_t(b0) * hidden_tile_bytes;

                    // AdaLN1 -> Q, K, V (batched across bn tiles in 1 GEMM!)
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_adaln];
                        [e setBuffer:A offset:h_off atIndex:0];
                        [e setBuffer:A offset:mod_sh atIndex:1];
                        [e setBuffer:A offset:mod_sc1 atIndex:2];
                        [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                        [e setBytes:&D length:4 atIndex:4];
                        [e setBytes:&eps_dit length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e endEncoding];
                    }
                    if (!enc_w8_linear(ctx, cmd, lm, attn_buf, attn_base, "attn1.to_q", A, L.dit_norm.offset, A, L.dit_q.offset, BTOK) ||
                        !enc_w8_linear(ctx, cmd, lm, attn_buf, attn_base, "attn1.to_k", A, L.dit_norm.offset, A, L.dit_k.offset, BTOK) ||
                        !enc_w8_linear(ctx, cmd, lm, attn_buf, attn_base, "attn1.to_v", A, L.dit_norm.offset, A, L.dit_v.offset, BTOK)) {
                        return RECAVSR_ERR_IO;
                    }

                    // Q/K RMSNorm (batched across BTOK)
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                        [e setBuffer:attn_buf offset:(t_nq->offset - attn_base) atIndex:1];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:2];
                        [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:L.dit_k.offset atIndex:0];
                        [e setBuffer:attn_buf offset:(t_nk->offset - attn_base) atIndex:1];
                        [e setBuffer:A offset:L.dit_k.offset atIndex:2];
                        [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }

                    // 3D RoPE + Paired Local Self-Attention per tile in micro-batch (same spatial coords)
                    uint32_t t0_idx = 0, wh = ctx->window_h, ww = ctx->window_w;
                    for (uint32_t bi = 0; bi < bn; ++bi) {
                        size_t toff = size_t(bi) * hidden_tile_bytes;
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rope_dit];
                            [e setBuffer:A offset:L.dit_q.offset + toff atIndex:0];
                            [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                            [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                            [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rope_dit];
                            [e setBuffer:A offset:L.dit_k.offset + toff atIndex:0];
                            [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                            [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                            [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_paired_attn_tiled];
                            [e setBuffer:A offset:L.dit_q.offset + toff atIndex:0];
                            [e setBuffer:A offset:L.dit_k.offset + toff atIndex:1];
                            [e setBuffer:A offset:L.dit_v.offset + toff atIndex:2];
                            [e setBuffer:A offset:L.dit_ao.offset + toff atIndex:3];
                            [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&T_lat length:4 atIndex:5];
                            [e setBytes:&Hp length:4 atIndex:6]; [e setBytes:&Wp length:4 atIndex:7];
                            [e setBytes:&HEADS length:4 atIndex:8];
                            [e setBytes:&wh length:4 atIndex:9]; [e setBytes:&ww length:4 atIndex:10]; [e setBytes:&scale_dit length:4 atIndex:11];
                            [e dispatchThreadgroups:MTLSizeMake((Wp + 3) / 4, T_lat * Hp, HEADS) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                    }

                    // Self-Attn OutProj + Fused Gated Residual + LN2
                    if (!enc_w8_linear_gated_res(ctx, cmd, lm, attn_buf, attn_base, "attn1.to_out.0",
                                                 A, L.dit_ao.offset, A, mod_gt1, A, h_off, BTOK)) {
                        return RECAVSR_ERR_IO;
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_ln_affine];
                        [e setBuffer:A offset:h_off atIndex:0];
                        [e setBuffer:attn_buf offset:(t_n2w->offset - attn_base) atIndex:1];
                        [e setBuffer:attn_buf offset:(t_n2b->offset - attn_base) atIndex:2];
                        [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                        [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e endEncoding];
                    }

                    // Cross-Attention (batched Q + RMSNorm + SDPA + OutProj + Add)
                    if (!enc_w8_linear(ctx, cmd, lm, attn_buf, attn_base, "attn2.to_q", A, L.dit_norm.offset, A, L.dit_q.offset, BTOK)) {
                        return RECAVSR_ERR_IO;
                    }
                    uint32_t klen = 512;
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                        [e setBuffer:attn_buf offset:(t_nq2->offset - attn_base) atIndex:1];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:2];
                        [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_sdpa_cross];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:0];
                        [e setBuffer:attn_buf offset:(t_ck->offset - attn_base) atIndex:1];
                        [e setBuffer:attn_buf offset:(t_cv->offset - attn_base) atIndex:2];
                        [e setBuffer:A offset:L.dit_ao.offset atIndex:3];
                        [e setBytes:&BTOK length:4 atIndex:4]; [e setBytes:&klen length:4 atIndex:5];
                        [e setBytes:&HEADS length:4 atIndex:6]; [e setBytes:&scale_dit length:4 atIndex:7];
                        [e dispatchThreadgroups:MTLSizeMake((BTOK + 3) / 4, HEADS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    if (!enc_w8_linear(ctx, cmd, lm, attn_buf, attn_base, "attn2.to_out.0", A, L.dit_ao.offset, A, L.dit_q.offset, BTOK)) {
                        return RECAVSR_ERR_IO;
                    }
                    {
                        uint32_t cnt = BTOK * D;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_add_inplace];
                        [e setBuffer:A offset:h_off atIndex:0];
                        [e setBuffer:A offset:L.dit_q.offset atIndex:1];
                        [e setBytes:&cnt length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    if (!commit_and_check(cmd, "DiT_3A_attn")) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_METAL;
                    }
                }
            }

            // ----- 3B & 3C: Zero-Bubble 3-Slot Ring FFN (overlaps ffn2 pread with ffn0 chunk 0, and next-layer attn with ffn2!) -----
            if (!is_resident) {
                if (sp.valid) {
                    if (!ctx->streamer.wait()) return RECAVSR_ERR_IO; // Chunk 1 (ffn0) ready in slot[1]
                    // Kick off async pread of Chunk 2 (ffn2) into slot[2] BEFORE running AdaLN2 + ffn0 chunk 0!
                    ctx->streamer.read_async(ctx->stream_buf[2].contents, lm.file_offset + sp.ffn2_off, sp.ffn2_len);
                    ffn0_buf = ctx->stream_buf[1]; ffn0_base = sp.ffn0_off;
                    ffn2_buf = ctx->stream_buf[2]; ffn2_base = sp.ffn2_off;
                } else {
                    ffn0_buf = ffn2_buf = attn_buf;
                    ffn0_base = ffn2_base = 0;
                }
            }

            // Overlap first micro-batch's AdaLN2 + ffn0 chunk 0 on GPU while slot[2] (ffn2) finishes pread!
            {
                uint32_t bn0 = std::min(L.dit_micro_batch, tile_count);
                uint32_t BTOK0 = bn0 * TOK;
                uint32_t cm0 = std::min(L.dit_ffn_chunk_rows, BTOK0);
                @autoreleasepool {
                    id<MTLCommandBuffer> cmd0 = [queue commandBuffer];
                    {
                        id<MTLComputeCommandEncoder> e = [cmd0 computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_adaln];
                        [e setBuffer:A offset:L.hidden.offset atIndex:0];
                        [e setBuffer:A offset:mod_cs atIndex:1];
                        [e setBuffer:A offset:mod_csc atIndex:2];
                        [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                        [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                        [e dispatchThreadgroups:MTLSizeMake(BTOK0, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [e endEncoding];
                    }
                    if (!enc_w8_linear(ctx, cmd0, lm, ffn0_buf, ffn0_base, "ffn.net.0.proj",
                                       A, L.dit_norm.offset, A, L.dit_ffn_chunk.offset, cm0, /*act_mode=*/1)) {
                        return RECAVSR_ERR_IO;
                    }
                    if (!commit_and_check(cmd0, "DiT_3B_ffn0_chunk0")) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_METAL;
                    }
                }

                // Wait for ffn2 in slot[2] (already mostly/fully completed during cmd0!)
                if (!is_resident && sp.valid) {
                    if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
                    // Immediately start async pread of NEXT layer's Chunk 0 (Attention) into slot[0] while GPU finishes FFN!
                    if (li + 1 < ctx->manifest.num_layers) {
                        const auto& lnext = ctx->manifest.layers[li + 1];
                        uint64_t len_n = spans[li + 1].valid ? spans[li + 1].attn_len : lnext.byte_size;
                        ctx->streamer.read_async(ctx->stream_buf[0].contents, lnext.file_offset, len_n);
                    }
                }

                // Finish micro-batch 0 (chunk 0 ffn2 + remaining chunks), then commit each subsequent micro-batch separately
                // to stay well under the iOS GPU watchdog timeout.
                @autoreleasepool {
                    id<MTLCommandBuffer> cmd = [queue commandBuffer];
                    if (!enc_w8_linear_gated_res(ctx, cmd, lm, ffn2_buf, ffn2_base, "ffn.net.2",
                                                 A, L.dit_ffn_chunk.offset, A, mod_cg, A, L.hidden.offset, cm0)) {
                        return RECAVSR_ERR_IO;
                    }
                    for (uint32_t c0 = cm0; c0 < BTOK0; c0 += L.dit_ffn_chunk_rows) {
                        uint32_t cm = std::min(L.dit_ffn_chunk_rows, BTOK0 - c0);
                        size_t row_off = size_t(c0) * D * sizeof(__fp16);
                        if (!enc_w8_linear(ctx, cmd, lm, ffn0_buf, ffn0_base, "ffn.net.0.proj",
                                           A, L.dit_norm.offset + row_off, A, L.dit_ffn_chunk.offset, cm, /*act_mode=*/1) ||
                            !enc_w8_linear_gated_res(ctx, cmd, lm, ffn2_buf, ffn2_base, "ffn.net.2",
                                                     A, L.dit_ffn_chunk.offset, A, mod_cg, A, L.hidden.offset + row_off, cm)) {
                            return RECAVSR_ERR_IO;
                        }
                    }
                    if (!commit_and_check(cmd, "DiT_3B_mb0")) {
                        ctx->streamer.wait();
                        return RECAVSR_ERR_METAL;
                    }
                }
                for (uint32_t b0 = L.dit_micro_batch; b0 < tile_count; b0 += L.dit_micro_batch) {
                    @autoreleasepool {
                        if (ctx->cancelled.load()) {
                            ctx->streamer.wait();
                            return RECAVSR_ERR_CANCELLED;
                        }
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        uint32_t bn = std::min(L.dit_micro_batch, tile_count - b0);
                        uint32_t BTOK = bn * TOK;
                        size_t h_off = L.hidden.offset + size_t(b0) * hidden_tile_bytes;
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_adaln];
                            [e setBuffer:A offset:h_off atIndex:0];
                            [e setBuffer:A offset:mod_cs atIndex:1];
                            [e setBuffer:A offset:mod_csc atIndex:2];
                            [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                            [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                            [e dispatchThreadgroups:MTLSizeMake(BTOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                            [e endEncoding];
                        }
                        for (uint32_t c0 = 0; c0 < BTOK; c0 += L.dit_ffn_chunk_rows) {
                            uint32_t cm = std::min(L.dit_ffn_chunk_rows, BTOK - c0);
                            size_t row_off = size_t(c0) * D * sizeof(__fp16);
                            if (!enc_w8_linear(ctx, cmd, lm, ffn0_buf, ffn0_base, "ffn.net.0.proj",
                                               A, L.dit_norm.offset + row_off, A, L.dit_ffn_chunk.offset, cm, /*act_mode=*/1) ||
                                !enc_w8_linear_gated_res(ctx, cmd, lm, ffn2_buf, ffn2_base, "ffn.net.2",
                                                         A, L.dit_ffn_chunk.offset, A, mod_cg, A, h_off + row_off, cm)) {
                                return RECAVSR_ERR_IO;
                            }
                        }
                        if (!commit_and_check(cmd, "DiT_3B_mb")) {
                            ctx->streamer.wait();
                            return RECAVSR_ERR_METAL;
                        }
                    }
                }
            }

            if (verbose && (li == 0 || li == 14 || li == 29)) {
                std::fprintf(stderr, "[prof] DiT L%02u done | foot=%.1f MiB\n", li, current_phys_footprint_mib());
            }
            if (cb) {
                float p = float(li + 2) / float(total_steps);
                cb(user_data, li + 2, total_steps, "DiT", p);
            }
        }

        // 3.6 Final AdaLN + proj_out + unpatchify for all tiles
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!sa_buf) return RECAVSR_ERR_OOM;
                const auto* tom = sa.find("pre.output_modulation");
                const auto* tpw = sa.find("proj_out.weight");
                const auto* tpb = sa.find("proj_out.bias");
                if (!tom || !tpw || !tpb) return RECAVSR_ERR_IO;

                uint32_t C48 = 48;
                for (uint32_t ti = 0; ti < tile_count; ++ti) {
                    @autoreleasepool {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        size_t h_off = L.hidden.offset + size_t(ti) * hidden_tile_bytes;
                        size_t lat_off = L.lat_out.offset + size_t(ti) * lat_tile_bytes;
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_adaln];
                            [e setBuffer:A offset:h_off atIndex:0];
                            [e setBuffer:sa_buf offset:tom->offset + 0ULL * D * sizeof(float) atIndex:1];
                            [e setBuffer:sa_buf offset:tom->offset + 1ULL * D * sizeof(float) atIndex:2];
                            [e setBuffer:A offset:L.dit_norm.offset atIndex:3];
                            [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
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
                            [e setBuffer:A offset:lat_off atIndex:2];
                            [e setBytes:&T_lat length:4 atIndex:3]; [e setBytes:&Hp length:4 atIndex:4];
                            [e setBytes:&Wp length:4 atIndex:5]; [e setBytes:&C48 length:4 atIndex:6];
                            [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C48) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                            [e endEncoding];
                        }
                        if (!commit_and_check(cmd, "DiT_3.6_proj_out")) return RECAVSR_ERR_METAL;
                    }
                }
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }
        const auto t_after_dit = std::chrono::steady_clock::now();
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(t_after_dit - t_after_lq).count();
            std::fprintf(stderr, "[prof] Stage3 (DiT 30L x%u): %.1f ms | foot=%.1f MiB\n",
                         tile_count, ms, current_phys_footprint_mib());
        }

        // ===== STAGE 4: FlashDecoder-S 12+2 (24x24 local GQA window + chunked FFN, once per tile) =====
        if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
        if (cb) cb(user_data, 31, total_steps, "FlashDecoder", 31.0f / float(total_steps));

        const auto& fd = ctx->manifest.flashdecoder;
        {
            @autoreleasepool {
                id<MTLBuffer> fd_buf = wrap_mmap_section(dev, ctx->weights, fd.file_offset, fd.byte_size);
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

                const float feps = 1e-5f, fscale = 1.0f / std::sqrt(64.0f);
                const uint32_t fheads = 8, fkvh = 2, fhdim = 64, fwin_h = 24, fwin_w = 24;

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
                        [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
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
                        [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rms_head];
                        [e setBuffer:A offset:v_off atIndex:0];
                        [e setBuffer:fd_buf offset:fd_off(pfx + "attention.value_norm.weight") atIndex:1];
                        [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                        [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rope_fdec];
                        [e setBuffer:A offset:q_off atIndex:0];
                        [e setBuffer:fd_buf offset:t_freq_off atIndex:1]; [e setBuffer:fd_buf offset:h_freq_off atIndex:2]; [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                        [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5];
                        [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fheads length:4 atIndex:8];
                        [e dispatchThreads:MTLSizeMake(fheads, tc, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rope_fdec];
                        [e setBuffer:A offset:k_off atIndex:0];
                        [e setBuffer:fd_buf offset:t_freq_off atIndex:1]; [e setBuffer:fd_buf offset:h_freq_off atIndex:2]; [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                        [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5];
                        [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fkvh length:4 atIndex:8];
                        [e dispatchThreads:MTLSizeMake(fkvh, tc, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_fdec_attn];
                        [e setBuffer:A offset:q_off atIndex:0];
                        [e setBuffer:A offset:k_off atIndex:1];
                        [e setBuffer:A offset:v_off atIndex:2];
                        [e setBuffer:A offset:a_off atIndex:3];
                        [e setBytes:&tf length:4 atIndex:4];
                        [e setBytes:&Hlat length:4 atIndex:5];
                        [e setBytes:&Wlat length:4 atIndex:6];
                        [e setBytes:&fheads length:4 atIndex:7];
                        [e setBytes:&fkvh length:4 atIndex:8];
                        [e setBytes:&fwin_h length:4 atIndex:9];
                        [e setBytes:&fwin_w length:4 atIndex:10];
                        [e setBytes:&fscale length:4 atIndex:11];
                        [e dispatchThreadgroups:MTLSizeMake(M * fkvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    enc_linear_f16(ctx, bc, A, a_off, fd_buf, fd_off(pfx + "attention.output.weight"), fd_buf, fd_off(pfx + "attention.output.bias"), A, n_off, tc, 512, 512);
                    {
                        uint32_t cnt = tc * FD;
                        id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_add_inplace];
                        [e setBuffer:A offset:h_off atIndex:0]; [e setBuffer:A offset:n_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }

                    const size_t fn_w = fd_off(pfx + "feed_forward_norm.weight");
                    const std::string g_wn = pfx + "feed_forward.gate.weight", g_bn = pfx + "feed_forward.gate.bias";
                    const std::string u_wn = pfx + "feed_forward.up.weight",   u_bn = pfx + "feed_forward.up.bias";
                    const std::string d_wn = pfx + "feed_forward.down.weight", d_bn = pfx + "feed_forward.down.bias";
                    for (uint32_t c0 = 0; c0 < tc; c0 += ffn_chunk) {
                        uint32_t cm = std::min(ffn_chunk, tc - c0);
                        size_t row_off = size_t(c0) * FD * sizeof(__fp16);
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rmsnorm];
                            [e setBuffer:A offset:h_off + row_off atIndex:0];
                            [e setBuffer:fd_buf offset:fn_w atIndex:1];
                            [e setBuffer:A offset:n_off atIndex:2];
                            [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                            [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_sec_linear_auto(ctx, bc, fd, fd_buf, g_wn, g_bn, A, n_off, A, g_off, cm, FFFN, FD);
                        enc_sec_linear_auto(ctx, bc, fd, fd_buf, u_wn, u_bn, A, n_off, A, u_off, cm, FFFN, FD);
                        {
                            uint32_t cnt = cm * FFFN;
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_swiglu];
                            [e setBuffer:A offset:g_off atIndex:0]; [e setBuffer:A offset:u_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_sec_linear_auto(ctx, bc, fd, fd_buf, d_wn, d_bn, A, g_off, A, n_off, cm, FD, FFFN);
                        {
                            uint32_t cnt = cm * FD;
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_add_inplace];
                            [e setBuffer:A offset:h_off + row_off atIndex:0]; [e setBuffer:A offset:n_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                    }
                };

                for (uint32_t ti = 0; ti < tile_count; ++ti) {
                    if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
                    if (cb) {
                        float p_start = 0.88f + 0.10f * (float(ti) / float(std::max(1u, tile_count)));
                        cb(user_data, ti, tile_count, "TileDecodeStart", p_start);
                    }
                    std::memcpy(static_cast<uint8_t*>(A.contents) + L.rgb_in.offset, rgb_in_tiles[ti], rgb_bytes);
                    size_t lat_off = L.lat_out.offset + size_t(ti) * lat_tile_bytes;

                    // 4.1 Prelude
                    {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_denorm_lat];
                            [e setBuffer:A offset:lat_off atIndex:0];
                            [e setBuffer:sa_buf offset:t_mean->offset atIndex:1];
                            [e setBuffer:sa_buf offset:t_std->offset atIndex:2];
                            [e setBuffer:A offset:L.f_lat_f16.offset atIndex:3];
                            [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6];
                            [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_lr_un];
                            [e setBuffer:A offset:L.rgb_in.offset atIndex:0];
                            [e setBuffer:A offset:L.f_lr_un.offset atIndex:1];
                            [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_lr_un.offset, fd_buf, fd_off("lr_stem.weight"), fd_buf, fd_off("lr_stem.bias"), A, L.f_lr_48.offset, M, 48, 768);
                        enc_linear_f16(ctx, cmd, A, L.f_lat_f16.offset, fd_buf, fd_off("latent_projection.weight"), fd_buf, fd_off("latent_projection.bias"), A, L.f_fh.offset, M, FD, 48);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_rep_lr];
                            [e setBuffer:A offset:L.f_lr_48.offset atIndex:0]; [e setBuffer:A offset:L.f_lr_192.offset atIndex:1];
                            [e setBytes:&M length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(192, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_lr_192.offset, fd_buf, fd_off("lr_early_projection.weight"), nil, 0, A, L.f_lr_add.offset, M, FD, 192);
                        {
                            uint32_t cnt = M * FD;
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_add_inplace];
                            [e setBuffer:A offset:L.f_fh.offset atIndex:0]; [e setBuffer:A offset:L.f_lr_add.offset atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        if (!commit_and_check(cmd, "FDec_prelude")) return RECAVSR_ERR_METAL;
                    }

                    // 4.2 Backbone 12 blocks (batched 2 per cmd buffer for iOS GPU watchdog safety)
                    for (int bi = 0; bi < 12; bi += 2) {
                        if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
                        id<MTLCommandBuffer> bc = [queue commandBuffer];
                        for (int k = 0; k < 2 && (bi + k) < 12; ++k) {
                            enc_fblk(bc, "backbone.blocks." + std::to_string(bi + k) + ".",
                                     L.f_fh.offset, M, 1,
                                     L.f_fq.offset, L.f_fk.offset, L.f_fv.offset,
                                     L.f_fa.offset, L.f_fn.offset, L.f_fg.offset, L.f_fu.offset,
                                     L.fdec_bb_ffn_chunk);
                        }
                        if (!commit_and_check(bc, "FDec_backbone")) return RECAVSR_ERR_METAL;
                    }

                    // 4.3 Temporal + 2 Refine blocks + Spatial + PixelShuffle
                    {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        enc_linear_f16(ctx, cmd, A, L.f_fh.offset, fd_buf, fd_off("temporal_projection.weight"), fd_buf, fd_off("temporal_projection.bias"), A, L.f_tp.offset, M, 2048, FD);
                        enc_linear_f16(ctx, cmd, A, L.f_lr_48.offset, fd_buf, fd_off("lr_late_projection.weight"), nil, 0, A, L.f_ll.offset, M, FD, 48);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_tp_add];
                            [e setBuffer:A offset:L.f_tp.offset atIndex:0]; [e setBuffer:A offset:L.f_ll.offset atIndex:1]; [e setBuffer:A offset:L.f_rh.offset atIndex:2];
                            [e setBytes:&M length:4 atIndex:3]; [e setBytes:&FD length:4 atIndex:4];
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
                        const size_t last_frame_off = L.f_rh.offset + 3ULL * M * FD * sizeof(__fp16);
                        enc_linear_f16(ctx, cmd, A, last_frame_off, fd_buf, fd_off("spatial_projection.0.weight"), fd_buf, fd_off("spatial_projection.0.bias"), A, L.f_sp0.offset, M, 2048, 512);
                        {
                            uint32_t cnt = M * 2048;
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_silu];
                            [e setBuffer:A offset:L.f_sp0.offset atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_sp0.offset, fd_buf, fd_off("spatial_projection.2.weight"), fd_buf, fd_off("spatial_projection.2.bias"), A, L.f_sp1.offset, M, 768, 2048);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_ps_u8];
                            [e setBuffer:A offset:L.f_sp1.offset atIndex:0]; [e setBuffer:A offset:L.f_rgb_out.offset atIndex:1];
                            [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(padded_w, padded_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [e endEncoding];
                        }
                        if (!commit_and_check(cmd, "FDec_refine_spatial")) return RECAVSR_ERR_METAL;
                    }
                    std::memcpy(rgb_out_tiles[ti], static_cast<const uint8_t*>(A.contents) + L.f_rgb_out.offset, rgb_bytes);
                    if (cb) {
                        float p_done = 0.88f + 0.10f * (float(ti + 1) / float(std::max(1u, tile_count)));
                        cb(user_data, ti, tile_count, "TileDecodeDone", p_done);
                    }
                }
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
            ctx->weights.release_range(fd.file_offset, fd.byte_size);
        }
        if (verbose) {
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_after_dit).count();
            std::fprintf(stderr, "[prof] Stage4 (FlashDecoder 12+2L x%u): %.1f ms | foot=%.1f MiB\n",
                         tile_count, ms, current_phys_footprint_mib());
        }

        ctx->latent_offset += 1;
        if (cb) cb(user_data, total_steps, total_steps, "完成", 1.0f);
        return RECAVSR_OK;
    }
}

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

    // Single-frame fast path (images & single-latent preview)
    if (in_frames == 1 && valid_out_frames == 1) {
        const uint8_t* in_ptr = rgb_in;
        uint8_t* out_ptr = rgb_out;
        return recavsr_process_tiles_batch(ctx, &in_ptr, 1, padded_h, padded_w, &out_ptr, cb, user_data);
    }

    // Item 4: Multi-frame video streaming block (prefix=21 RGB -> 6 latents, body=8 RGB -> 2 latents)
    // Uses StaticKVRouter per-layer DiT KV-cache + FlashDecoder 4-frame temporal decode per latent!
    @autoreleasepool {
        const uint32_t Hlat = padded_h / 16, Wlat = padded_w / 16;
        const uint32_t Hp = Hlat / 2, Wp = Wlat / 2;
        const uint32_t M = Hlat * Wlat, M4 = M * 4, HWp = Hp * Wp;
        const bool is_prefix = (ctx->latent_offset == 0 && in_frames > 8u);
        const uint32_t Tout1 = is_prefix ? ((in_frames + 1u) / 2u) : (in_frames / 2u);
        const uint32_t T_lat = std::max(1u, is_prefix ? ((Tout1 + 1u) / 2u) : (Tout1 / 2u));
        const uint32_t TOK = T_lat * HWp;
        const uint32_t D = 3072, FFN = ctx->manifest.ffn_dim, HEADS = 24, HDIM = 128;
        const uint32_t FD = 512, FFFN = 2048;
        const uint32_t total_steps = 32;
        const float eps_dit = ctx->manifest.norm_eps;
        const float scale_dit = 1.0f / std::sqrt(float(HDIM));
        const size_t frame_rgb_bytes = size_t(padded_h) * padded_w * 3;
        const size_t kv_frame_bytes = size_t(HWp) * D * sizeof(__fp16);

        id<MTLDevice> dev = ctx->device;
        id<MTLCommandQueue> queue = ctx->queue;

        // Allocate compact multi-frame buffers (Stage 1+2 temps are freed inside the block scope below)
        id<MTLBuffer> b_rgb_in = [dev newBufferWithBytes:rgb_in length:size_t(in_frames) * frame_rgb_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_noise  = [dev newBufferWithLength:48ULL * T_lat * M * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_noiseh = [dev newBufferWithLength:48ULL * T_lat * M * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hidden = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lat    = [dev newBufferWithLength:48ULL * T_lat * M * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_mod    = [dev newBufferWithLength:6ULL * D * sizeof(float) options:MTLResourceStorageModeShared];
        if (!b_rgb_in || !b_noise || !b_noiseh || !b_hidden || !b_lat || !b_mod) {
            std::fprintf(stderr, "[video] OOM allocating base buffers | foot=%.1f MiB\n", current_phys_footprint_mib());
            return RECAVSR_ERR_OOM;
        }

        // Stage 1+2: Multi-frame causal LQ4xProj + PatchEmbed
        if (cb) cb(user_data, 0, total_steps, "LQ4xProj(Video)", 0.02f);
        const auto& sa = ctx->manifest.static_assets;
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                if (!sa_buf) return RECAVSR_ERR_OOM;
                auto sa_off = [&](const std::string& name) -> size_t {
                    const auto* t = sa.find(name);
                    return t ? size_t(t->offset) : 0;
                };
                uint32_t C1 = 768, C2 = 2048, C3 = 3072, ts2 = 2, ss1 = 1, ss2 = 2;
                float eps = 1e-6f;
                uint32_t M1 = Tout1 * M, K1 = C1 * 36, K2 = C2 * 36;
                uint32_t c1_chunk = std::min(M1, 512u), c2_chunk = std::min(TOK, 256u);
                id<MTLBuffer> b_lqu = [dev newBufferWithLength:768ULL * in_frames * M * sizeof(__fp16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_c1  = [dev newBufferWithLength:2048ULL * M1 * sizeof(__fp16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_c2  = [dev newBufferWithLength:size_t(TOK) * C3 * sizeof(__fp16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_lqo = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_col = [dev newBufferWithLength:std::max(size_t(c1_chunk)*K1, size_t(c2_chunk)*K2)*sizeof(__fp16) options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_tmp = [dev newBufferWithLength:size_t(c1_chunk) * C2 * sizeof(__fp16) options:MTLResourceStorageModeShared];
                if (!b_lqu || !b_c1 || !b_c2 || !b_lqo || !b_col || !b_tmp) return RECAVSR_ERR_OOM;

                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_lq_unshuf];
                    [e setBuffer:b_rgb_in offset:0 atIndex:0]; [e setBuffer:b_lqu offset:0 atIndex:1];
                    [e setBytes:&in_frames length:4 atIndex:2]; [e setBytes:&padded_h length:4 atIndex:3]; [e setBytes:&padded_w length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(Wlat, Hlat, in_frames) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                for (uint32_t c0 = 0; c0 < M1; c0 += c1_chunk) {
                    uint32_t cm = std::min(c1_chunk, M1 - c0);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_im2col];
                        [e setBuffer:b_lqu offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                        [e setBytes:&C1 length:4 atIndex:2]; [e setBytes:&in_frames length:4 atIndex:3];
                        [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                        [e setBytes:&Tout1 length:4 atIndex:6]; [e setBytes:&Hlat length:4 atIndex:7]; [e setBytes:&Wlat length:4 atIndex:8];
                        [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss1 length:4 atIndex:10];
                        [e setBytes:&c0 length:4 atIndex:11]; [e setBytes:&cm length:4 atIndex:12];
                        [e dispatchThreads:MTLSizeMake(K1, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    enc_sec_linear_auto(ctx, cmd, sa, sa_buf, "lq_proj.conv1.weight", "lq_proj.conv1.bias", b_col, 0, b_tmp, 0, cm, C2, K1);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_rmsnorm];
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:sa_buf offset:sa_off("lq_proj.norm1.weight") atIndex:1]; [e setBuffer:b_tmp offset:0 atIndex:2];
                        [e setBytes:&C2 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                        [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        uint32_t cnt = cm * C2;
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_silu];
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                        [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        [e endEncoding];
                    }
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_scatter_mc];
                        [e setBuffer:b_tmp offset:0 atIndex:0]; [e setBuffer:b_c1 offset:0 atIndex:1];
                        [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&M1 length:4 atIndex:3];
                        [e setBytes:&c0 length:4 atIndex:4]; [e setBytes:&cm length:4 atIndex:5];
                        [e dispatchThreads:MTLSizeMake(C2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                }
                for (uint32_t c0 = 0; c0 < TOK; c0 += c2_chunk) {
                    uint32_t cm = std::min(c2_chunk, TOK - c0);
                    {
                        id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                        [e setComputePipelineState:ctx->pso_im2col];
                        [e setBuffer:b_c1 offset:0 atIndex:0]; [e setBuffer:b_col offset:0 atIndex:1];
                        [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&Tout1 length:4 atIndex:3];
                        [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                        [e setBytes:&T_lat length:4 atIndex:6]; [e setBytes:&Hp length:4 atIndex:7]; [e setBytes:&Wp length:4 atIndex:8];
                        [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss2 length:4 atIndex:10];
                        [e setBytes:&c0 length:4 atIndex:11]; [e setBytes:&cm length:4 atIndex:12];
                        [e dispatchThreads:MTLSizeMake(K2, cm, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                        [e endEncoding];
                    }
                    enc_sec_linear_auto(ctx, cmd, sa, sa_buf, "lq_proj.conv2.weight", "lq_proj.conv2.bias",
                                        b_col, 0, b_c2, size_t(c0) * C3 * sizeof(__fp16), cm, C3, K2);
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_c2 offset:0 atIndex:0]; [e setBuffer:sa_buf offset:sa_off("lq_proj.norm2.weight") atIndex:1]; [e setBuffer:b_c2 offset:0 atIndex:2];
                    [e setBytes:&C3 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = TOK * C3;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_silu];
                    [e setBuffer:b_c2 offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                enc_linear_f16(ctx, cmd, b_c2, 0, sa_buf, sa_off("lq_proj.out_proj.weight"), sa_buf, sa_off("lq_proj.out_proj.bias"), b_lqo, 0, TOK, D, D);
                {
                    uint32_t cnt = 48 * T_lat * M, seed = ctx->seed + ctx->latent_offset * 131u;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_randn];
                    [e setBuffer:b_noise offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1]; [e setBytes:&seed length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = 48 * T_lat * M;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_f32_to_f16];
                    [e setBuffer:b_noise offset:0 atIndex:0]; [e setBuffer:b_noiseh offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_patch_embed];
                    [e setBuffer:b_noiseh offset:0 atIndex:0];
                    [e setBuffer:sa_buf offset:sa_off("patch_embedding.weight") atIndex:1];
                    [e setBuffer:sa_buf offset:sa_off("patch_embedding.bias") atIndex:2];
                    [e setBuffer:b_hidden offset:0 atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6]; [e setBytes:&D length:4 atIndex:7];
                    [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding];
                }
                {
                    uint32_t cnt = TOK * D;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_add_inplace];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_lqo offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                if (!commit_and_check(cmd, "Video_LQ4xProj")) return RECAVSR_ERR_METAL;
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }

        // Stage 3: 30-layer DiT with StaticKVRouter per-layer KV-cache
        if (cb) cb(user_data, 1, total_steps, "DiT(Video)", 1.0f / float(total_steps));
        uint32_t max_tkv = T_lat + ctx->dit_kv_max_frames;
        id<MTLBuffer> b_norm = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:size_t(max_tkv) * kv_frame_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:size_t(max_tkv) * kv_frame_bytes options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ao   = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        uint32_t ffn_chunk = std::min(TOK, 256u);
        id<MTLBuffer> b_ffn  = [dev newBufferWithLength:size_t(ffn_chunk) * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        if (!b_norm || !b_q || !b_k || !b_v || !b_ao || !b_ffn) return RECAVSR_ERR_OOM;

        // Reuse 3-slot sub-layer streamer
        std::vector<LayerSubSpans> spans(ctx->manifest.num_layers);
        size_t max_sub_bytes = 0;
        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            spans[li] = compute_layer_sub_spans(ctx->manifest.layers[li]);
            if (spans[li].valid) {
                max_sub_bytes = std::max({max_sub_bytes, size_t(spans[li].attn_len), size_t(spans[li].ffn0_len), size_t(spans[li].ffn2_len)});
            } else {
                max_sub_bytes = std::max(max_sub_bytes, size_t(ctx->manifest.layers[li].byte_size));
            }
        }
        if (!ctx->stream_buf[0] || !ctx->stream_buf[1] || !ctx->stream_buf[2] || ctx->stream_buf_capacity < max_sub_bytes) {
            if (max_sub_bytes == 0) return RECAVSR_ERR_IO;
            for (int s = 0; s < 3; ++s) {
                ctx->stream_buf[s] = [dev newBufferWithLength:max_sub_bytes options:MTLResourceStorageModeShared];
                if (!ctx->stream_buf[s] || !ctx->stream_buf[s].contents) {
                    std::fprintf(stderr, "[video] OOM allocating stream_buf[%d] (%.2f MiB) | foot=%.1f MiB\n",
                                 s, max_sub_bytes / (1024.0 * 1024.0), current_phys_footprint_mib());
                    return RECAVSR_ERR_OOM;
                }
            }
            ctx->stream_buf_capacity = max_sub_bytes;
        }
        if (!ctx->manifest.layers.empty()) {
            const auto& l0 = ctx->manifest.layers[0];
            ctx->streamer.read_async(ctx->stream_buf[0].contents, l0.file_offset, spans[0].valid ? spans[0].attn_len : l0.byte_size);
        }

        const size_t m_sh = 0, m_sc1 = D*4, m_gt1 = 2*D*4, m_cs = 3*D*4, m_csc = 4*D*4, m_cg = 5*D*4;
        for (uint32_t li = 0; li < ctx->manifest.num_layers; ++li) {
            if (ctx->cancelled.load()) { ctx->streamer.wait(); return RECAVSR_ERR_CANCELLED; }
            const auto& lm = ctx->manifest.layers[li];
            const auto& sp = spans[li];
            if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
            id<MTLBuffer> attn_buf = ctx->stream_buf[0];
            if (!attn_buf || !attn_buf.contents) {
                std::fprintf(stderr, "[video] null attn_buf at layer %u\n", li);
                return RECAVSR_ERR_OOM;
            }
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
            std::memcpy(b_mod.contents, static_cast<const uint8_t*>(attn_buf.contents) + t_mod->offset, 6ULL * D * sizeof(float));
            if (sp.valid) ctx->streamer.read_async(ctx->stream_buf[1].contents, lm.file_offset + sp.ffn0_off, sp.ffn0_len);

            // Prepend historical KV-cache frames if this layer's StaticKVRouter retains history
            uint32_t hist_frames = 0;
            bool uses_kv = (ctx->dit_kv_max_frames > 0 && li < ctx->routers.size() && ctx->routers[li].action() != recavsr::KVCacheAction::None);
            if (uses_kv && ctx->dit_kv_cached_frames[li] > 0 && ctx->dit_k_cache[li] && ctx->dit_v_cache[li]) {
                hist_frames = std::min(ctx->dit_kv_cached_frames[li], ctx->dit_kv_max_frames);
                std::memcpy(b_k.contents, ctx->dit_k_cache[li].contents, size_t(hist_frames) * kv_frame_bytes);
                std::memcpy(b_v.contents, ctx->dit_v_cache[li].contents, size_t(hist_frames) * kv_frame_bytes);
            }
            size_t cur_kv_off = size_t(hist_frames) * kv_frame_bytes;
            uint32_t T_kv = hist_frames + T_lat;

            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_mod offset:m_sh atIndex:1];
                    [e setBuffer:b_mod offset:m_sc1 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                enc_w8_linear(ctx, cmd, lm, attn_buf, 0, "attn1.to_q", b_norm, 0, b_q, 0, TOK);
                enc_w8_linear(ctx, cmd, lm, attn_buf, 0, "attn1.to_k", b_norm, 0, b_k, cur_kv_off, TOK);
                enc_w8_linear(ctx, cmd, lm, attn_buf, 0, "attn1.to_v", b_norm, 0, b_v, cur_kv_off, TOK);
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:attn_buf offset:t_nq->offset atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_k offset:cur_kv_off atIndex:0]; [e setBuffer:attn_buf offset:t_nk->offset atIndex:1]; [e setBuffer:b_k offset:cur_kv_off atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                uint32_t t0_idx = ctx->latent_offset, wh = ctx->window_h, ww = ctx->window_w;
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBytes:&t0_idx length:4 atIndex:1];
                    [e setBytes:&T_lat length:4 atIndex:2]; [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rope_dit];
                    [e setBuffer:b_k offset:cur_kv_off atIndex:0]; [e setBytes:&t0_idx length:4 atIndex:1];
                    [e setBytes:&T_lat length:4 atIndex:2]; [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_paired_attn_tiled];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1]; [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&T_kv length:4 atIndex:5];
                    [e setBytes:&Hp length:4 atIndex:6]; [e setBytes:&Wp length:4 atIndex:7]; [e setBytes:&HEADS length:4 atIndex:8];
                    [e setBytes:&wh length:4 atIndex:9]; [e setBytes:&ww length:4 atIndex:10]; [e setBytes:&scale_dit length:4 atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake((Wp + 3) / 4, T_lat * Hp, HEADS) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                enc_w8_linear_gated_res(ctx, cmd, lm, attn_buf, 0, "attn1.to_out.0", b_ao, 0, b_mod, m_gt1, b_hidden, 0, TOK);
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_ln_affine];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:attn_buf offset:t_n2w->offset atIndex:1];
                    [e setBuffer:attn_buf offset:t_n2b->offset atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                enc_w8_linear(ctx, cmd, lm, attn_buf, 0, "attn2.to_q", b_norm, 0, b_q, 0, TOK);
                uint32_t klen = 512;
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_rmsnorm];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:attn_buf offset:t_nq2->offset atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_sdpa_cross];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:attn_buf offset:t_ck->offset atIndex:1];
                    [e setBuffer:attn_buf offset:t_cv->offset atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&TOK length:4 atIndex:4]; [e setBytes:&klen length:4 atIndex:5]; [e setBytes:&HEADS length:4 atIndex:6]; [e setBytes:&scale_dit length:4 atIndex:7];
                    [e dispatchThreadgroups:MTLSizeMake((TOK + 3) / 4, HEADS, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                enc_w8_linear(ctx, cmd, lm, attn_buf, 0, "attn2.to_out.0", b_ao, 0, b_q, 0, TOK);
                {
                    uint32_t cnt = TOK * D;
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_add_inplace];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_q offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                if (!commit_and_check(cmd, "Video_DiT_attn")) {
                    ctx->streamer.wait();
                    return RECAVSR_ERR_METAL;
                }
            }

            // Persist most recent KV frames into per-layer KV-cache for next video block
            if (uses_kv) {
                uint32_t keep = std::min(T_kv, ctx->dit_kv_max_frames);
                size_t need_bytes = size_t(ctx->dit_kv_max_frames) * kv_frame_bytes;
                if (!ctx->dit_k_cache[li] || ctx->dit_k_cache[li].length < need_bytes) {
                    ctx->dit_k_cache[li] = [dev newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
                    ctx->dit_v_cache[li] = [dev newBufferWithLength:need_bytes options:MTLResourceStorageModeShared];
                }
                if (ctx->dit_k_cache[li] && ctx->dit_v_cache[li]) {
                    size_t src_off = size_t(T_kv - keep) * kv_frame_bytes;
                    std::memcpy(ctx->dit_k_cache[li].contents, static_cast<const uint8_t*>(b_k.contents) + src_off, size_t(keep) * kv_frame_bytes);
                    std::memcpy(ctx->dit_v_cache[li].contents, static_cast<const uint8_t*>(b_v.contents) + src_off, size_t(keep) * kv_frame_bytes);
                    ctx->dit_kv_cached_frames[li] = keep;
                }
            }

            // FFN with 3-slot zero-bubble overlap
            if (sp.valid) {
                if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
                ctx->streamer.read_async(ctx->stream_buf[2].contents, lm.file_offset + sp.ffn2_off, sp.ffn2_len);
            }
            id<MTLBuffer> f0_buf = sp.valid ? ctx->stream_buf[1] : attn_buf;
            id<MTLBuffer> f2_buf = sp.valid ? ctx->stream_buf[2] : attn_buf;
            uint64_t f0_base = sp.valid ? sp.ffn0_off : 0, f2_base = sp.valid ? sp.ffn2_off : 0;

            uint32_t cm0 = std::min(ffn_chunk, TOK);
            @autoreleasepool {
                id<MTLCommandBuffer> cmd0 = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd0 computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_mod offset:m_cs atIndex:1];
                    [e setBuffer:b_mod offset:m_csc atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                enc_w8_linear(ctx, cmd0, lm, f0_buf, f0_base, "ffn.net.0.proj", b_norm, 0, b_ffn, 0, cm0, 1);
                if (!commit_and_check(cmd0, "Video_DiT_ffn0_chunk0")) {
                    ctx->streamer.wait();
                    return RECAVSR_ERR_METAL;
                }
            }
            if (sp.valid) {
                if (!ctx->streamer.wait()) return RECAVSR_ERR_IO;
                if (li + 1 < ctx->manifest.num_layers) {
                    const auto& lnext = ctx->manifest.layers[li + 1];
                    ctx->streamer.read_async(ctx->stream_buf[0].contents, lnext.file_offset, spans[li + 1].valid ? spans[li + 1].attn_len : lnext.byte_size);
                }
            }
            @autoreleasepool {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                enc_w8_linear_gated_res(ctx, cmd, lm, f2_buf, f2_base, "ffn.net.2", b_ffn, 0, b_mod, m_cg, b_hidden, 0, cm0);
                for (uint32_t c0 = cm0; c0 < TOK; c0 += ffn_chunk) {
                    uint32_t cm = std::min(ffn_chunk, TOK - c0);
                    size_t ro = size_t(c0) * D * sizeof(__fp16);
                    enc_w8_linear(ctx, cmd, lm, f0_buf, f0_base, "ffn.net.0.proj", b_norm, ro, b_ffn, 0, cm, 1);
                    enc_w8_linear_gated_res(ctx, cmd, lm, f2_buf, f2_base, "ffn.net.2", b_ffn, 0, b_mod, m_cg, b_hidden, ro, cm);
                }
                if (!commit_and_check(cmd, "Video_DiT_ffn")) {
                    ctx->streamer.wait();
                    return RECAVSR_ERR_METAL;
                }
            }
            if (cb) cb(user_data, li + 2, total_steps, "DiT(Video)", float(li + 2) / float(total_steps));
        }

        // Unpatchify all T_lat latents
        {
            @autoreleasepool {
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                id<MTLBuffer> b_pred = [dev newBufferWithLength:size_t(TOK) * 192 * sizeof(__fp16) options:MTLResourceStorageModeShared];
                const auto* tom = sa.find("pre.output_modulation");
                const auto* tpw = sa.find("proj_out.weight");
                const auto* tpb = sa.find("proj_out.bias");
                uint32_t C48 = 48;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_adaln];
                    [e setBuffer:b_hidden offset:0 atIndex:0];
                    [e setBuffer:sa_buf offset:tom->offset atIndex:1]; [e setBuffer:sa_buf offset:tom->offset + D*4 atIndex:2];
                    [e setBuffer:b_norm offset:0 atIndex:3]; [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                enc_linear_f16(ctx, cmd, b_norm, 0, sa_buf, tpw->offset, sa_buf, tpb->offset, b_pred, 0, TOK, 192, D);
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:ctx->pso_unpatchify];
                    [e setBuffer:b_pred offset:0 atIndex:0]; [e setBuffer:b_noise offset:0 atIndex:1]; [e setBuffer:b_lat offset:0 atIndex:2];
                    [e setBytes:&T_lat length:4 atIndex:3]; [e setBytes:&Hp length:4 atIndex:4]; [e setBytes:&Wp length:4 atIndex:5]; [e setBytes:&C48 length:4 atIndex:6];
                    [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C48 * T_lat) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                    [e endEncoding];
                }
                if (!commit_and_check(cmd, "Video_DiT_proj_out")) return RECAVSR_ERR_METAL;
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
        }

        // Stage 4: FlashDecoder per latent -> emit up to valid_out_frames RGB frames
        if (cb) cb(user_data, 31, total_steps, "FlashDecoder(Video)", 31.0f / float(total_steps));
        const auto& fd = ctx->manifest.flashdecoder;
        uint32_t out_emitted = 0;
        {
            @autoreleasepool {
                id<MTLBuffer> fd_buf = wrap_mmap_section(dev, ctx->weights, fd.file_offset, fd.byte_size);
                id<MTLBuffer> sa_buf = wrap_mmap_section(dev, ctx->weights, sa.file_offset, sa.byte_size);
                auto fd_off = [&](const std::string& name) -> size_t {
                    const auto* t = fd.find(name);
                    return t ? size_t(t->offset) : 0;
                };
                const auto* t_mean = sa.find("vae.latents_mean");
                const auto* t_std  = sa.find("vae.latents_std");
                const size_t t_freq_off = fd_off("buf.backbone.rope.temporal_inv_freq");
                const size_t h_freq_off = fd_off("buf.backbone.rope.height_inv_freq");
                const size_t w_freq_off = fd_off("buf.backbone.rope.width_inv_freq");

                // Reuse single-tile arena for FlashDecoder
                PipelineArenaLayout L = plan_pipeline_arena(padded_h, padded_w, 1, D, FFN);
                if (!ctx->arena_buf || ctx->arena_capacity < L.total_bytes) {
                    ctx->arena_buf = [dev newBufferWithLength:L.total_bytes options:MTLResourceStorageModeShared];
                    ctx->arena_capacity = L.total_bytes;
                }
                id<MTLBuffer> A = ctx->arena_buf;
                const float feps = 1e-5f, fscale = 1.0f / std::sqrt(64.0f);
                const uint32_t fheads = 8, fkvh = 2, fhdim = 64, fwin_h = 24, fwin_w = 24;

                // Extract each latent frame [48, Hlat, Wlat] from b_lat [48, T_lat, Hlat, Wlat] and decode 1 or 4 RGB frames
                const float* lat_all = static_cast<const float*>(b_lat.contents);
                float* lat_1 = reinterpret_cast<float*>(static_cast<uint8_t*>(A.contents) + L.lat_out.offset);

                for (uint32_t lt = 0; lt < T_lat && out_emitted < valid_out_frames; ++lt) {
                    for (uint32_t c = 0; c < 48; ++c) {
                        std::memcpy(lat_1 + c * M, lat_all + (c * T_lat + lt) * M, M * sizeof(float));
                    }
                    uint32_t lr_idx = std::min(in_frames - 1u, (is_prefix && lt == 0) ? 0u : (is_prefix ? (1u + (lt - 1u) * 4u) : (lt * 4u)));
                    std::memcpy(static_cast<uint8_t*>(A.contents) + L.rgb_in.offset, rgb_in + size_t(lr_idx) * frame_rgb_bytes, frame_rgb_bytes);

                    auto run_fblk_vid = [&](id<MTLCommandBuffer> bc, const std::string& pfx, size_t h_off, uint32_t tc, uint32_t tf,
                                            size_t q_off, size_t k_off, size_t v_off, size_t a_off, size_t n_off, size_t g_off, size_t u_off, uint32_t fch) {
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rmsnorm];
                            [e setBuffer:A offset:h_off atIndex:0]; [e setBuffer:fd_buf offset:fd_off(pfx + "attention_norm.weight") atIndex:1]; [e setBuffer:A offset:n_off atIndex:2];
                            [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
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
                            [e setBuffer:A offset:k_off atIndex:0]; [e setBuffer:fd_buf offset:fd_off(pfx + "attention.key_norm.weight") atIndex:1];
                            [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                            [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rms_head];
                            [e setBuffer:A offset:v_off atIndex:0]; [e setBuffer:fd_buf offset:fd_off(pfx + "attention.value_norm.weight") atIndex:1];
                            [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                            [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rope_fdec];
                            [e setBuffer:A offset:q_off atIndex:0]; [e setBuffer:fd_buf offset:t_freq_off atIndex:1]; [e setBuffer:fd_buf offset:h_freq_off atIndex:2]; [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                            [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fheads length:4 atIndex:8];
                            [e dispatchThreads:MTLSizeMake(fheads, tc, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_rope_fdec];
                            [e setBuffer:A offset:k_off atIndex:0]; [e setBuffer:fd_buf offset:t_freq_off atIndex:1]; [e setBuffer:fd_buf offset:h_freq_off atIndex:2]; [e setBuffer:fd_buf offset:w_freq_off atIndex:3];
                            [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fkvh length:4 atIndex:8];
                            [e dispatchThreads:MTLSizeMake(fkvh, tc, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_attn];
                            [e setBuffer:A offset:q_off atIndex:0]; [e setBuffer:A offset:k_off atIndex:1]; [e setBuffer:A offset:v_off atIndex:2]; [e setBuffer:A offset:a_off atIndex:3];
                            [e setBytes:&tf length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6];
                            [e setBytes:&fheads length:4 atIndex:7]; [e setBytes:&fkvh length:4 atIndex:8]; [e setBytes:&fwin_h length:4 atIndex:9]; [e setBytes:&fwin_w length:4 atIndex:10]; [e setBytes:&fscale length:4 atIndex:11];
                            [e dispatchThreadgroups:MTLSizeMake(M * fkvh, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, bc, A, a_off, fd_buf, fd_off(pfx + "attention.output.weight"), fd_buf, fd_off(pfx + "attention.output.bias"), A, n_off, tc, 512, 512);
                        {
                            uint32_t cnt = tc * FD;
                            id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_add_inplace];
                            [e setBuffer:A offset:h_off atIndex:0]; [e setBuffer:A offset:n_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        for (uint32_t c0 = 0; c0 < tc; c0 += fch) {
                            uint32_t cm = std::min(fch, tc - c0);
                            size_t ro = size_t(c0) * FD * sizeof(__fp16);
                            {
                                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                                [e setComputePipelineState:ctx->pso_rmsnorm];
                                [e setBuffer:A offset:h_off + ro atIndex:0]; [e setBuffer:fd_buf offset:fd_off(pfx + "feed_forward_norm.weight") atIndex:1]; [e setBuffer:A offset:n_off atIndex:2];
                                [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                                [e dispatchThreadgroups:MTLSizeMake(cm, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e endEncoding];
                            }
                            enc_sec_linear_auto(ctx, bc, fd, fd_buf, pfx + "feed_forward.gate.weight", pfx + "feed_forward.gate.bias", A, n_off, A, g_off, cm, FFFN, FD);
                            enc_sec_linear_auto(ctx, bc, fd, fd_buf, pfx + "feed_forward.up.weight",   pfx + "feed_forward.up.bias",   A, n_off, A, u_off, cm, FFFN, FD);
                            {
                                uint32_t cnt = cm * FFFN;
                                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                                [e setComputePipelineState:ctx->pso_swiglu];
                                [e setBuffer:A offset:g_off atIndex:0]; [e setBuffer:A offset:u_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e endEncoding];
                            }
                            enc_sec_linear_auto(ctx, bc, fd, fd_buf, pfx + "feed_forward.down.weight", pfx + "feed_forward.down.bias", A, g_off, A, n_off, cm, FD, FFFN);
                            {
                                uint32_t cnt = cm * FD;
                                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                                [e setComputePipelineState:ctx->pso_add_inplace];
                                [e setBuffer:A offset:h_off + ro atIndex:0]; [e setBuffer:A offset:n_off atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                                [e endEncoding];
                            }
                        }
                    };

                    // Prelude + 12 Backbone + Temporal + 2 Refine
                    uint32_t T1 = 1;
                    {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_denorm_lat];
                            [e setBuffer:A offset:L.lat_out.offset atIndex:0]; [e setBuffer:sa_buf offset:t_mean->offset atIndex:1];
                            [e setBuffer:sa_buf offset:t_std->offset atIndex:2]; [e setBuffer:A offset:L.f_lat_f16.offset atIndex:3];
                            [e setBytes:&T1 length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6];
                            [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [e endEncoding];
                        }
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_lr_un];
                            [e setBuffer:A offset:L.rgb_in.offset atIndex:0]; [e setBuffer:A offset:L.f_lr_un.offset atIndex:1];
                            [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_lr_un.offset, fd_buf, fd_off("lr_stem.weight"), fd_buf, fd_off("lr_stem.bias"), A, L.f_lr_48.offset, M, 48, 768);
                        enc_linear_f16(ctx, cmd, A, L.f_lat_f16.offset, fd_buf, fd_off("latent_projection.weight"), fd_buf, fd_off("latent_projection.bias"), A, L.f_fh.offset, M, FD, 48);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_rep_lr];
                            [e setBuffer:A offset:L.f_lr_48.offset atIndex:0]; [e setBuffer:A offset:L.f_lr_192.offset atIndex:1]; [e setBytes:&M length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(192, M, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_lr_192.offset, fd_buf, fd_off("lr_early_projection.weight"), nil, 0, A, L.f_lr_add.offset, M, FD, 192);
                        {
                            uint32_t cnt = M * FD;
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_add_inplace];
                            [e setBuffer:A offset:L.f_fh.offset atIndex:0]; [e setBuffer:A offset:L.f_lr_add.offset atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        if (!commit_and_check(cmd, "Video_FDec_prelude")) return RECAVSR_ERR_METAL;
                    }
                    // Commit FlashDecoder backbone in small 2-block batches for A16 watchdog safety
                    for (int bi = 0; bi < 12; bi += 2) {
                        @autoreleasepool {
                            if (ctx->cancelled.load()) return RECAVSR_ERR_CANCELLED;
                            id<MTLCommandBuffer> bc = [queue commandBuffer];
                            for (int k = 0; k < 2 && (bi + k) < 12; ++k) {
                                run_fblk_vid(bc, "backbone.blocks." + std::to_string(bi + k) + ".", L.f_fh.offset, M, 1,
                                             L.f_fq.offset, L.f_fk.offset, L.f_fv.offset, L.f_fa.offset, L.f_fn.offset, L.f_fg.offset, L.f_fu.offset, L.fdec_bb_ffn_chunk);
                            }
                            if (!commit_and_check(bc, "Video_FDec_backbone")) return RECAVSR_ERR_METAL;
                        }
                    }
                    @autoreleasepool {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        enc_linear_f16(ctx, cmd, A, L.f_fh.offset, fd_buf, fd_off("temporal_projection.weight"), fd_buf, fd_off("temporal_projection.bias"), A, L.f_tp.offset, M, 2048, FD);
                        enc_linear_f16(ctx, cmd, A, L.f_lr_48.offset, fd_buf, fd_off("lr_late_projection.weight"), nil, 0, A, L.f_ll.offset, M, FD, 48);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_tp_add];
                            [e setBuffer:A offset:L.f_tp.offset atIndex:0]; [e setBuffer:A offset:L.f_ll.offset atIndex:1]; [e setBuffer:A offset:L.f_rh.offset atIndex:2];
                            [e setBytes:&M length:4 atIndex:3]; [e setBytes:&FD length:4 atIndex:4];
                            [e dispatchThreads:MTLSizeMake(FD, M, 4) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                            [e endEncoding];
                        }
                        for (int ri = 0; ri < 2; ++ri) {
                            run_fblk_vid(cmd, "temporal_refinement.blocks." + std::to_string(ri) + ".", L.f_rh.offset, M4, 4,
                                         L.f_rq.offset, L.f_rk.offset, L.f_rv.offset, L.f_ra.offset, L.f_rn.offset, L.f_rg.offset, L.f_ru.offset, L.fdec_rf_ffn_chunk);
                        }
                        if (!commit_and_check(cmd, "Video_FDec_refine")) return RECAVSR_ERR_METAL;
                    }

                    // Decode 1 frame (frame 3) for prefix latent 0, or all 4 temporal frames for subsequent latents
                    uint32_t tf_start = (is_prefix && lt == 0) ? 3u : 0u;
                    for (uint32_t tf = tf_start; tf < 4u && out_emitted < valid_out_frames; ++tf) {
                        id<MTLCommandBuffer> cmd = [queue commandBuffer];
                        size_t f_off = L.f_rh.offset + size_t(tf) * M * FD * sizeof(__fp16);
                        enc_linear_f16(ctx, cmd, A, f_off, fd_buf, fd_off("spatial_projection.0.weight"), fd_buf, fd_off("spatial_projection.0.bias"), A, L.f_sp0.offset, M, 2048, 512);
                        {
                            uint32_t cnt = M * 2048;
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_silu];
                            [e setBuffer:A offset:L.f_sp0.offset atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                            [e endEncoding];
                        }
                        enc_linear_f16(ctx, cmd, A, L.f_sp0.offset, fd_buf, fd_off("spatial_projection.2.weight"), fd_buf, fd_off("spatial_projection.2.bias"), A, L.f_sp1.offset, M, 768, 2048);
                        {
                            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                            [e setComputePipelineState:ctx->pso_fdec_ps_u8];
                            [e setBuffer:A offset:L.f_sp1.offset atIndex:0]; [e setBuffer:A offset:L.f_rgb_out.offset atIndex:1];
                            [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                            [e dispatchThreads:MTLSizeMake(padded_w, padded_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                            [e endEncoding];
                        }
                        if (!commit_and_check(cmd, "Video_FDec_spatial")) return RECAVSR_ERR_METAL;
                        std::memcpy(rgb_out + size_t(out_emitted) * frame_rgb_bytes,
                                    static_cast<const uint8_t*>(A.contents) + L.f_rgb_out.offset,
                                    frame_rgb_bytes);
                        ++out_emitted;
                    }
                }
            }
            ctx->weights.release_range(sa.file_offset, sa.byte_size);
            ctx->weights.release_range(fd.file_offset, fd.byte_size);
        }

        ctx->latent_offset += T_lat;
        if (cb) cb(user_data, total_steps, total_steps, "完成(Video)", 1.0f);
        return RECAVSR_OK;
    }
}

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
) {
    if (!ctx || !tiles || !rgb_out || tile_count == 0 || pad_w == 0 || pad_h == 0 || out_w == 0 || out_h == 0) {
        return RECAVSR_ERR_INVALID_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = ctx->device;
        id<MTLCommandQueue> queue = ctx->queue;
        size_t canvas_px = size_t(pad_w) * pad_h;
        size_t canvas_bytes = canvas_px * 3 * sizeof(float);
        size_t weight_bytes = canvas_px * sizeof(float);
        size_t out_bytes = size_t(out_w) * out_h * 3;
        size_t max_buf = size_t(dev.maxBufferLength);

        id<MTLBuffer> b_canvas = nil;
        id<MTLBuffer> b_weight = nil;
        id<MTLBuffer> b_out    = nil;
        if (canvas_bytes <= max_buf && weight_bytes <= max_buf && out_bytes <= max_buf) {
            b_canvas = [dev newBufferWithLength:canvas_bytes options:MTLResourceStorageModeShared];
            b_weight = [dev newBufferWithLength:weight_bytes options:MTLResourceStorageModeShared];
            b_out    = [dev newBufferWithLength:out_bytes options:MTLResourceStorageModeShared];
        }
        if (!b_canvas || !b_weight || !b_out) {
            // Safe row-by-row CPU fallback when canvas exceeds Metal maxBufferLength or GPU memory
            b_canvas = nil;
            b_weight = nil;
            b_out = nil;
            const float f = float(std::max<uint32_t>(1, feather));
            std::vector<float> row_rgb(size_t(out_w) * 3);
            std::vector<float> row_w(out_w);
            for (uint32_t y = 0; y < out_h; ++y) {
                std::fill(row_rgb.begin(), row_rgb.end(), 0.0f);
                std::fill(row_w.begin(), row_w.end(), 0.0f);
                for (uint32_t i = 0; i < tile_count; ++i) {
                    const auto& t = tiles[i];
                    if (!t.rgb || y < t.origin_y || y >= t.origin_y + t.tile_h) continue;
                    const uint32_t ly = y - t.origin_y;
                    float wy = 1.0f;
                    if (t.blend_t && ly < feather) wy = std::min(wy, (float(ly) + 0.5f) / f);
                    if (t.blend_b && ly + feather >= t.tile_h) wy = std::min(wy, (float(t.tile_h - 1 - ly) + 0.5f) / f);
                    const uint32_t max_x = std::min(t.tile_w, (t.origin_x < out_w) ? (out_w - t.origin_x) : 0u);
                    const uint8_t* src_row = t.rgb + size_t(ly) * t.tile_w * 3;
                    for (uint32_t lx = 0; lx < max_x; ++lx) {
                        float w = wy;
                        if (t.blend_l && lx < feather) w = std::min(w, (float(lx) + 0.5f) / f);
                        if (t.blend_r && lx + feather >= t.tile_w) w = std::min(w, (float(t.tile_w - 1 - lx) + 0.5f) / f);
                        const uint32_t gx = t.origin_x + lx;
                        row_rgb[gx * 3 + 0] += float(src_row[lx * 3 + 0]) * w;
                        row_rgb[gx * 3 + 1] += float(src_row[lx * 3 + 1]) * w;
                        row_rgb[gx * 3 + 2] += float(src_row[lx * 3 + 2]) * w;
                        row_w[gx] += w;
                    }
                }
                uint8_t* dst_row = rgb_out + size_t(y) * out_w * 3;
                for (uint32_t x = 0; x < out_w; ++x) {
                    const float inv = (row_w[x] > 0.0f) ? (1.0f / row_w[x]) : 0.0f;
                    dst_row[x * 3 + 0] = uint8_t(std::clamp(std::lround(row_rgb[x * 3 + 0] * inv), 0L, 255L));
                    dst_row[x * 3 + 1] = uint8_t(std::clamp(std::lround(row_rgb[x * 3 + 1] * inv), 0L, 255L));
                    dst_row[x * 3 + 2] = uint8_t(std::clamp(std::lround(row_rgb[x * 3 + 2] * inv), 0L, 255L));
                }
            }
            return RECAVSR_OK;
        }
        std::memset(b_canvas.contents, 0, b_canvas.length);
        std::memset(b_weight.contents, 0, b_weight.length);

        size_t max_tile_bytes = 0;
        for (uint32_t i = 0; i < tile_count; ++i) {
            if (!tiles[i].rgb) continue;
            max_tile_bytes = std::max(max_tile_bytes, size_t(tiles[i].tile_w) * tiles[i].tile_h * 3);
        }
        id<MTLBuffer> b_tile = [dev newBufferWithLength:std::max<size_t>(1, max_tile_bytes) options:MTLResourceStorageModeShared];
        if (!b_tile) return RECAVSR_ERR_OOM;

        for (uint32_t i = 0; i < tile_count; ++i) {
            const auto& t = tiles[i];
            if (!t.rgb) continue;
            size_t tbytes = size_t(t.tile_w) * t.tile_h * 3;
            std::memcpy(b_tile.contents, t.rgb, tbytes);
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:ctx->pso_feather_acc];
            [e setBuffer:b_tile offset:0 atIndex:0];
            [e setBuffer:b_canvas offset:0 atIndex:1];
            [e setBuffer:b_weight offset:0 atIndex:2];
            [e setBytes:&t.tile_w length:4 atIndex:3];
            [e setBytes:&t.tile_h length:4 atIndex:4];
            [e setBytes:&pad_w length:4 atIndex:5];
            [e setBytes:&t.origin_x length:4 atIndex:6];
            [e setBytes:&t.origin_y length:4 atIndex:7];
            [e setBytes:&feather length:4 atIndex:8];
            [e setBytes:&t.blend_l length:4 atIndex:9];
            [e setBytes:&t.blend_r length:4 atIndex:10];
            [e setBytes:&t.blend_t length:4 atIndex:11];
            [e setBytes:&t.blend_b length:4 atIndex:12];
            [e dispatchThreads:MTLSizeMake(t.tile_w, t.tile_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
            if (!commit_and_check(cmd, "blend_tiles_gpu_tile")) return RECAVSR_ERR_METAL;
        }
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:ctx->pso_norm_canvas];
            [e setBuffer:b_canvas offset:0 atIndex:0];
            [e setBuffer:b_weight offset:0 atIndex:1];
            [e setBuffer:b_out offset:0 atIndex:2];
            [e setBytes:&pad_w length:4 atIndex:3];
            [e setBytes:&out_w length:4 atIndex:4];
            [e setBytes:&out_h length:4 atIndex:5];
            [e dispatchThreads:MTLSizeMake(out_w, out_h, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
            if (!commit_and_check(cmd, "blend_tiles_gpu_norm")) return RECAVSR_ERR_METAL;
        }
        std::memcpy(rgb_out, b_out.contents, out_bytes);
        return RECAVSR_OK;
    }
}

}  // extern "C"
