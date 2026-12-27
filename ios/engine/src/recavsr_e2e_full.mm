#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <CoreGraphics/CoreGraphics.h>
#import <ImageIO/ImageIO.h>
#import <UniformTypeIdentifiers/UniformTypeIdentifiers.h>

#include "manifest_loader.hpp"
#include "weight_streamer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static id<MTLComputePipelineState> pso_of(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { std::fprintf(stderr, "Missing kernel: %s\n", name); return nil; }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) { std::fprintf(stderr, "PSO fail %s: %s\n", name, err.localizedDescription.UTF8String); }
    return pso;
}

static bool save_png_rgb(const std::string& path, const uint8_t* rgb, uint32_t w, uint32_t h) {
    std::vector<uint8_t> rgba(size_t(w) * h * 4, 255);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        rgba[i * 4 + 0] = rgb[i * 3 + 0];
        rgba[i * 4 + 1] = rgb[i * 3 + 1];
        rgba[i * 4 + 2] = rgb[i * 3 + 2];
    }
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
                                             uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big));
    CGImageRef img = CGBitmapContextCreateImage(ctx);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageDestinationRef dst = CGImageDestinationCreateWithURL(
        (__bridge CFURLRef)url, (__bridge CFStringRef)UTTypePNG.identifier, 1, nullptr);
    if (!dst) { CGImageRelease(img); return false; }
    CGImageDestinationAddImage(dst, img, nullptr);
    bool ok = CGImageDestinationFinalize(dst);
    CFRelease(dst);
    CGImageRelease(img);
    return ok;
}

static bool load_and_resize_png(const std::string& path, uint32_t dw, uint32_t dh, std::vector<uint8_t>& out) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;
    std::vector<uint8_t> rgba(size_t(dw) * dh * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), dw, dh, 8, dw * 4, cs,
                                             uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big));
    CGContextSetInterpolationQuality(ctx, kCGInterpolationHigh);
    CGContextDrawImage(ctx, CGRectMake(0, 0, dw, dh), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    out.resize(size_t(dw) * dh * 3);
    for (size_t i = 0; i < size_t(dw) * dh; ++i) {
        out[i * 3 + 0] = rgba[i * 4 + 0];
        out[i * 3 + 1] = rgba[i * 4 + 1];
        out[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return true;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string in_png   = (argc > 1) ? argv[1] : "ios/work/samples/smoke_160x120_f0.png";
        std::string out_png  = (argc > 2) ? argv[2] : "ios/work/samples/e2e_full_128.png";
        std::string bin_path = "ios/work/pkg_v1/recavsr_ios_v1.bin";
        std::string man_path = "ios/work/pkg_v1/manifest.json";
        std::string lib_path = "ios/engine/build/recavsr_kernels.metallib";

        // Fast full-graph geometry: 128x128 RGB -> 8x8 latent -> 4x4 DiT tokens (16 tokens)
        const uint32_t RGB_W = 128, RGB_H = 128;
        const uint32_t Hlat = RGB_H / 16, Wlat = RGB_W / 16;   // 8 x 8
        const uint32_t Hp = Hlat / 2, Wp = Wlat / 2;           // 4 x 4
        const uint32_t T_lat = 1, TOK = T_lat * Hp * Wp;       // 16 DiT tokens
        const uint32_t D = 3072, FFN = 14336, HEADS = 24, HDIM = 128;
        const uint32_t G = 128;

        std::vector<uint8_t> lr_rgb;
        if (!load_and_resize_png(in_png, RGB_W, RGB_H, lr_rgb)) {
            std::fprintf(stderr, "Load PNG failed: %s\n", in_png.c_str());
            return 1;
        }

        recavsr::PackageManifest man;
        std::string err;
        if (!recavsr::load_package_manifest(man_path, man, err)) {
            std::fprintf(stderr, "Manifest error: %s\n", err.c_str());
            return 2;
        }
        recavsr::MappedWeightFile wf;
        wf.open(bin_path);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* nsErr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]] error:&nsErr];
        if (!lib) return 3;

        auto p_dq     = pso_of(dev, lib, "dequant_w8a16_to_f16");
        auto p_gemm   = pso_of(dev, lib, "gemm_f16_simd");
        auto p_gemmw8 = pso_of(dev, lib, "gemm_w8a16_simd");
        auto p_im2col = pso_of(dev, lib, "im2col_causal_k4x3x3_f16");
        auto p_scat   = pso_of(dev, lib, "scatter_mc_to_cm_f16");
        auto p_rms    = pso_of(dev, lib, "rmsnorm_f16");
        auto p_ch_rms = pso_of(dev, lib, "channel_rmsnorm_f16");
        auto p_adaln  = pso_of(dev, lib, "adaln_layernorm_f16");
        auto p_ln_aff = pso_of(dev, lib, "layernorm_affine_f16");
        auto p_gated  = pso_of(dev, lib, "gated_residual_f16");
        auto p_gelu   = pso_of(dev, lib, "gelu_tanh_f16");
        auto p_silu   = pso_of(dev, lib, "silu_f16");
        auto p_swiglu = pso_of(dev, lib, "swiglu_f16");
        auto p_add    = pso_of(dev, lib, "add_inplace_f16");
        auto p_sdpa   = pso_of(dev, lib, "sdpa_online_f16");
        auto p_conv3d = pso_of(dev, lib, "conv3d_causal_k4x3x3_f16");
        auto p_unshuf = pso_of(dev, lib, "lq_pixel_unshuffle16_u8_to_f16");
        auto p_ct2tc  = pso_of(dev, lib, "ct_to_tc_f16");
        auto p_patch  = pso_of(dev, lib, "patch_embed_1x2x2_f16");
        auto p_unpat  = pso_of(dev, lib, "unpatchify_noise_sub_f32");
        auto p_rope_d = pso_of(dev, lib, "dit_apply_rope_3d_f16");
        auto p_pattn  = pso_of(dev, lib, "paired_local_attn_f16");
        auto p_randn  = pso_of(dev, lib, "fill_randn_f32");
        auto p_denorm = pso_of(dev, lib, "wan_denorm_latent_to_fdec_f16");
        auto p_lr_un  = pso_of(dev, lib, "fdec_lr_patch_unshuffle_u8_f16");
        auto p_ps_u8  = pso_of(dev, lib, "fdec_pixel_shuffle_to_u8");
        auto p_rms_h  = pso_of(dev, lib, "rmsnorm_per_head_f16");
        auto p_rope_f = pso_of(dev, lib, "fdec_apply_rope_3d_f16");
        if (!p_dq || !p_gemm || !p_adaln || !p_ln_aff || !p_rope_d || !p_pattn || !p_ct2tc) return 4;

        auto make_sec = [&](const recavsr::SectionManifest& sec, const std::string& name) -> id<MTLBuffer> {
            const auto* t = sec.find(name);
            if (!t) { std::fprintf(stderr, "Missing tensor: %s\n", name.c_str()); return nil; }
            return [dev newBufferWithBytes:wf.ptr(t->abs_offset) length:t->bytes options:MTLResourceStorageModeShared];
        };

        auto enc_lin = [&](id<MTLCommandBuffer> cmd, id<MTLBuffer> X, id<MTLBuffer> Wt,
                           id<MTLBuffer> B, id<MTLBuffer> Y, uint32_t m, uint32_t n, uint32_t k) {
            uint32_t hb = B ? 1u : 0u;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_gemm];
            [e setBuffer:X offset:0 atIndex:0];
            [e setBuffer:Wt offset:0 atIndex:1];
            [e setBuffer:(B ? B : X) offset:0 atIndex:2];
            [e setBuffer:Y offset:0 atIndex:3];
            [e setBytes:&m length:4 atIndex:4];
            [e setBytes:&n length:4 atIndex:5];
            [e setBytes:&k length:4 atIndex:6];
            [e setBytes:&hb length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((n + 31) / 32, (m + 31) / 32, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
        };

        // Shared staging for W8A16 fused dequant-GEMM (no 84 MiB FP16 scratch!)
        const size_t max_w_elems = size_t(FFN) * D;
        id<MTLBuffer> b_wi8 = [dev newBufferWithLength:max_w_elems options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sc  = [dev newBufferWithLength:2ULL * 1024 * 1024 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_bs  = [dev newBufferWithLength:64ULL * 1024 options:MTLResourceStorageModeShared];

        auto run_w8_lin = [&](const recavsr::LayerManifest& lm, const std::string& name,
                              id<MTLBuffer> X, id<MTLBuffer> Y, uint32_t m) {
            const auto* tw = lm.find(name + ".weight");
            const auto* ts = lm.find(name + ".weight.qscale");
            const auto* tb = lm.find(name + ".bias");
            uint32_t n = (uint32_t)tw->shape[0], k = (uint32_t)tw->shape[1];
            std::memcpy(b_wi8.contents, wf.ptr(tw->abs_offset), tw->bytes);
            std::memcpy(b_sc.contents, wf.ptr(ts->abs_offset), ts->bytes);
            uint32_t hb = 0, act = 0;
            if (tb) { std::memcpy(b_bs.contents, wf.ptr(tb->abs_offset), tb->bytes); hb = 1; }
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_gemmw8];
                [e setBuffer:X offset:0 atIndex:0];
                [e setBuffer:b_wi8 offset:0 atIndex:1];
                [e setBuffer:b_sc offset:0 atIndex:2];
                [e setBuffer:(hb ? b_bs : X) offset:0 atIndex:3];
                [e setBuffer:Y offset:0 atIndex:4];
                [e setBytes:&m length:4 atIndex:5];
                [e setBytes:&n length:4 atIndex:6];
                [e setBytes:&k length:4 atIndex:7];
                [e setBytes:&G length:4 atIndex:8];
                [e setBytes:&hb length:4 atIndex:9];
                [e setBytes:&act length:4 atIndex:10];
                [e dispatchThreadgroups:MTLSizeMake((n + 63) / 64, (m + 31) / 32, 1)
                   threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
        };

        auto t_total = std::chrono::steady_clock::now();

        // ===== STAGE 1: LQ4xProj (real Conv3d causal + ChannelRMSNorm + SiLU + out_proj) =====
        auto t1 = std::chrono::steady_clock::now();
        id<MTLBuffer> b_rgb_in = [dev newBufferWithBytes:lr_rgb.data() length:lr_rgb.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lq_u = [dev newBufferWithLength:768ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c1   = [dev newBufferWithLength:2048ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c2   = [dev newBufferWithLength:3072ULL * Hp * Wp * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_c2t  = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lq_o = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            uint32_t T1 = 1, C1 = 768, C2 = 2048, C3 = 3072, ts2 = 2, ss1 = 1, ss2 = 2;
            float eps = 1e-6f;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_unshuf];
                [e setBuffer:b_rgb_in offset:0 atIndex:0];
                [e setBuffer:b_lq_u offset:0 atIndex:1];
                [e setBytes:&T1 length:4 atIndex:2];
                [e setBytes:&RGB_H length:4 atIndex:3];
                [e setBytes:&RGB_W length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            uint32_t sp1 = Hlat * Wlat, K1 = C1 * 36, zero = 0;
            id<MTLBuffer> b_col1 = [dev newBufferWithLength:size_t(sp1) * K1 * sizeof(__fp16) options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_c1mc = [dev newBufferWithLength:size_t(sp1) * C2 * sizeof(__fp16) options:MTLResourceStorageModeShared];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_im2col];
                [e setBuffer:b_lq_u offset:0 atIndex:0]; [e setBuffer:b_col1 offset:0 atIndex:1];
                [e setBytes:&C1 length:4 atIndex:2]; [e setBytes:&T1 length:4 atIndex:3]; [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                [e setBytes:&T1 length:4 atIndex:6]; [e setBytes:&Hlat length:4 atIndex:7]; [e setBytes:&Wlat length:4 atIndex:8];
                [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss1 length:4 atIndex:10];
                [e setBytes:&zero length:4 atIndex:11]; [e setBytes:&sp1 length:4 atIndex:12];
                [e dispatchThreads:MTLSizeMake(K1, sp1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_col1, make_sec(man.static_assets, "lq_proj.conv1.weight"),
                    make_sec(man.static_assets, "lq_proj.conv1.bias"), b_c1mc, sp1, C2, K1);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:b_c1mc offset:0 atIndex:0];
                [e setBuffer:make_sec(man.static_assets, "lq_proj.norm1.weight") offset:0 atIndex:1];
                [e setBuffer:b_c1mc offset:0 atIndex:2];
                [e setBytes:&C2 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(sp1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                uint32_t cnt = C2 * sp1;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_silu];
                [e setBuffer:b_c1mc offset:0 atIndex:0];
                [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_scat];
                [e setBuffer:b_c1mc offset:0 atIndex:0]; [e setBuffer:b_c1 offset:0 atIndex:1];
                [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&sp1 length:4 atIndex:3];
                [e setBytes:&zero length:4 atIndex:4]; [e setBytes:&sp1 length:4 atIndex:5];
                [e dispatchThreads:MTLSizeMake(C2, sp1, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
            }
            uint32_t sp2 = Hp * Wp, K2 = C2 * 36;
            id<MTLBuffer> b_col2 = [dev newBufferWithLength:size_t(sp2) * K2 * sizeof(__fp16) options:MTLResourceStorageModeShared];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_im2col];
                [e setBuffer:b_c1 offset:0 atIndex:0]; [e setBuffer:b_col2 offset:0 atIndex:1];
                [e setBytes:&C2 length:4 atIndex:2]; [e setBytes:&T1 length:4 atIndex:3]; [e setBytes:&Hlat length:4 atIndex:4]; [e setBytes:&Wlat length:4 atIndex:5];
                [e setBytes:&T1 length:4 atIndex:6]; [e setBytes:&Hp length:4 atIndex:7]; [e setBytes:&Wp length:4 atIndex:8];
                [e setBytes:&ts2 length:4 atIndex:9]; [e setBytes:&ss2 length:4 atIndex:10];
                [e setBytes:&zero length:4 atIndex:11]; [e setBytes:&sp2 length:4 atIndex:12];
                [e dispatchThreads:MTLSizeMake(K2, sp2, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_col2, make_sec(man.static_assets, "lq_proj.conv2.weight"),
                    make_sec(man.static_assets, "lq_proj.conv2.bias"), b_c2t, sp2, C3, K2);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:b_c2t offset:0 atIndex:0];
                [e setBuffer:make_sec(man.static_assets, "lq_proj.norm2.weight") offset:0 atIndex:1];
                [e setBuffer:b_c2t offset:0 atIndex:2];
                [e setBytes:&C3 length:4 atIndex:3]; [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(sp2, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                uint32_t cnt = C3 * sp2;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_silu];
                [e setBuffer:b_c2t offset:0 atIndex:0];
                [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_c2t, make_sec(man.static_assets, "lq_proj.out_proj.weight"),
                    make_sec(man.static_assets, "lq_proj.out_proj.bias"), b_lq_o, TOK, D, D);
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        double lq_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
        auto check_f16 = [](const char* tag, id<MTLBuffer> buf, size_t cnt) {
            const auto* p = static_cast<const __fp16*>(buf.contents);
            float mn = 1e9f, mx = -1e9f; int bad = 0;
            for (size_t i = 0; i < cnt; ++i) {
                float v = float(p[i]);
                if (!std::isfinite(v)) { bad++; continue; }
                mn = std::min(mn, v); mx = std::max(mx, v);
            }
            std::printf("  [chk] %-18s min=%10.3f max=%10.3f bad=%d\n", tag, mn, mx, bad);
        };
        std::printf("[stage1] LQ4xProj OK in %.1f ms\n", lq_ms);
        check_f16("lq_out", b_lq_o, size_t(TOK) * D);

        // ===== STAGE 2: Noise + PatchEmbed + +LQ =====
        id<MTLBuffer> b_noise = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_noise_h = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hidden = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            uint32_t cnt = 48 * Hlat * Wlat, seed = 42;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_randn];
            [e setBuffer:b_noise offset:0 atIndex:0];
            [e setBytes:&cnt length:4 atIndex:1];
            [e setBytes:&seed length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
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
                [e setComputePipelineState:p_patch];
                [e setBuffer:b_noise_h offset:0 atIndex:0];
                [e setBuffer:make_sec(man.static_assets, "patch_embedding.weight") offset:0 atIndex:1];
                [e setBuffer:make_sec(man.static_assets, "patch_embedding.bias") offset:0 atIndex:2];
                [e setBuffer:b_hidden offset:0 atIndex:3];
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
                [e setComputePipelineState:p_add];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:b_lq_o offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [cmd commit];
            [cmd waitUntilCompleted];
        }
        check_f16("hidden_in", b_hidden, size_t(TOK) * D);

        // ===== STAGE 3: Full 30-layer DiT (W8A16-G128 mmap streaming) =====
        auto t3 = std::chrono::steady_clock::now();
        id<MTLBuffer> b_norm = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v    = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ao   = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_proj = [dev newBufferWithLength:size_t(TOK) * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ffn  = [dev newBufferWithLength:size_t(TOK) * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        const float eps_dit = man.norm_eps;
        const float scale_dit = 1.0f / std::sqrt(float(HDIM));

        for (uint32_t li = 0; li < man.num_layers; ++li) {
            const auto& lm = man.layers[li];
            if (li + 1 < man.num_layers) {
                wf.prefetch_range(man.layers[li + 1].file_offset, man.layers[li + 1].byte_size);
            }
            const auto* t_mod = lm.find("pre.modulation");
            const auto* mod_f32 = reinterpret_cast<const float*>(wf.ptr(t_mod->abs_offset));
            id<MTLBuffer> b_sh  = [dev newBufferWithBytes:mod_f32 + 0 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_sc1 = [dev newBufferWithBytes:mod_f32 + 1 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_gt1 = [dev newBufferWithBytes:mod_f32 + 2 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cs  = [dev newBufferWithBytes:mod_f32 + 3 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_csc = [dev newBufferWithBytes:mod_f32 + 4 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_cg  = [dev newBufferWithBytes:mod_f32 + 5 * D length:D * 4 options:MTLResourceStorageModeShared];

            // AdaLN norm1
            {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_adaln];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:b_sh offset:0 atIndex:1];
                [e setBuffer:b_sc1 offset:0 atIndex:2];
                [e setBuffer:b_norm offset:0 atIndex:3];
                [e setBytes:&D length:4 atIndex:4];
                [e setBytes:&eps_dit length:4 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            if (li <= 1) check_f16(li==0?"L0.norm1":"L1.norm1", b_norm, size_t(TOK) * D);
            // Q/K/V
            run_w8_lin(lm, "attn1.to_q", b_norm, b_q, TOK);
            run_w8_lin(lm, "attn1.to_k", b_norm, b_k, TOK);
            run_w8_lin(lm, "attn1.to_v", b_norm, b_v, TOK);
            if (li <= 1) check_f16(li==0?"L0.q":"L1.q", b_q, size_t(TOK) * D);
            // QK RMSNorm + 3D RoPE + Paired Local Attention
            {
                const auto* t_nq = lm.find("attn1.norm_q.weight");
                const auto* t_nk = lm.find("attn1.norm_k.weight");
                id<MTLBuffer> b_nq = [dev newBufferWithBytes:wf.ptr(t_nq->abs_offset) length:t_nq->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_nk = [dev newBufferWithBytes:wf.ptr(t_nk->abs_offset) length:t_nk->bytes options:MTLResourceStorageModeShared];
                uint32_t t0_idx = 0, wh = 22, ww = 40;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_rms];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_nq offset:0 atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_rms];
                    [e setBuffer:b_k offset:0 atIndex:0]; [e setBuffer:b_nk offset:0 atIndex:1]; [e setBuffer:b_k offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_rope_d];
                    [e setBuffer:b_q offset:0 atIndex:0];
                    [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_rope_d];
                    [e setBuffer:b_k offset:0 atIndex:0];
                    [e setBytes:&t0_idx length:4 atIndex:1]; [e setBytes:&T_lat length:4 atIndex:2];
                    [e setBytes:&Hp length:4 atIndex:3]; [e setBytes:&Wp length:4 atIndex:4]; [e setBytes:&HEADS length:4 atIndex:5];
                    [e dispatchThreads:MTLSizeMake(HEADS, TOK, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_pattn];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_k offset:0 atIndex:1]; [e setBuffer:b_v offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hp length:4 atIndex:5]; [e setBytes:&Wp length:4 atIndex:6];
                    [e setBytes:&HEADS length:4 atIndex:7]; [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&wh length:4 atIndex:9]; [e setBytes:&ww length:4 atIndex:10]; [e setBytes:&scale_dit length:4 atIndex:11];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_lin(lm, "attn1.to_out.0", b_ao, b_proj, TOK);
            if (li <= 1) {
                check_f16(li==0?"L0.attn1_o":"L1.attn1_o", b_ao, size_t(TOK) * D);
                check_f16(li==0?"L0.attn1_p":"L1.attn1_p", b_proj, size_t(TOK) * D);
            }
            // Gated residual + norm2
            {
                const auto* t_n2w = lm.find("norm2.weight");
                const auto* t_n2b = lm.find("norm2.bias");
                id<MTLBuffer> b_n2w = [dev newBufferWithBytes:wf.ptr(t_n2w->abs_offset) length:t_n2w->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_n2b = [dev newBufferWithBytes:wf.ptr(t_n2b->abs_offset) length:t_n2b->bytes options:MTLResourceStorageModeShared];
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_gated];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBuffer:b_gt1 offset:0 atIndex:2];
                    [e setBytes:&TOK length:4 atIndex:3]; [e setBytes:&D length:4 atIndex:4];
                    [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_ln_aff];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_n2w offset:0 atIndex:1]; [e setBuffer:b_n2b offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            // Cross-attention (precomputed cross_k/cross_v, 512 text tokens)
            run_w8_lin(lm, "attn2.to_q", b_norm, b_q, TOK);
            {
                const auto* t_nq2 = lm.find("attn2.norm_q.weight");
                const auto* t_ck = lm.find("pre.cross_k");
                const auto* t_cv = lm.find("pre.cross_v");
                id<MTLBuffer> b_nq2 = [dev newBufferWithBytes:wf.ptr(t_nq2->abs_offset) length:t_nq2->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_ck = [dev newBufferWithBytes:wf.ptr(t_ck->abs_offset) length:t_ck->bytes options:MTLResourceStorageModeShared];
                id<MTLBuffer> b_cv = [dev newBufferWithBytes:wf.ptr(t_cv->abs_offset) length:t_cv->bytes options:MTLResourceStorageModeShared];
                uint32_t klen = 512;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_rms];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_nq2 offset:0 atIndex:1]; [e setBuffer:b_q offset:0 atIndex:2];
                    [e setBytes:&D length:4 atIndex:3]; [e setBytes:&eps_dit length:4 atIndex:4];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_sdpa];
                    [e setBuffer:b_q offset:0 atIndex:0]; [e setBuffer:b_ck offset:0 atIndex:1]; [e setBuffer:b_cv offset:0 atIndex:2]; [e setBuffer:b_ao offset:0 atIndex:3];
                    [e setBytes:&TOK length:4 atIndex:4]; [e setBytes:&klen length:4 atIndex:5];
                    [e setBytes:&HEADS length:4 atIndex:6]; [e setBytes:&HEADS length:4 atIndex:7]; [e setBytes:&HDIM length:4 atIndex:8];
                    [e setBytes:&scale_dit length:4 atIndex:9];
                    [e dispatchThreadgroups:MTLSizeMake(TOK * HEADS, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            run_w8_lin(lm, "attn2.to_out.0", b_ao, b_proj, TOK);
            // Residual + AdaLN norm3
            {
                uint32_t cnt = TOK * D;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_add];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                    [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [e endEncoding];
                }
                {
                    id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                    [e setComputePipelineState:p_adaln];
                    [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_cs offset:0 atIndex:1]; [e setBuffer:b_csc offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                    [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                    [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    [e endEncoding];
                }
                [cmd commit]; [cmd waitUntilCompleted];
            }
            // FFN
            run_w8_lin(lm, "ffn.net.0.proj", b_norm, b_ffn, TOK);
            if (li <= 1) check_f16(li==0?"L0.ffn0":"L1.ffn0", b_ffn, size_t(TOK) * FFN);
            {
                uint32_t cnt = TOK * FFN;
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_gelu];
                [e setBuffer:b_ffn offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            if (li <= 1) check_f16(li==0?"L0.gelu":"L1.gelu", b_ffn, size_t(TOK) * FFN);
            run_w8_lin(lm, "ffn.net.2", b_ffn, b_proj, TOK);
            if (li <= 1) check_f16(li==0?"L0.ffn2":"L1.ffn2", b_proj, size_t(TOK) * D);
            {
                id<MTLCommandBuffer> cmd = [queue commandBuffer];
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_gated];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_proj offset:0 atIndex:1]; [e setBuffer:b_cg offset:0 atIndex:2];
                [e setBytes:&TOK length:4 atIndex:3]; [e setBytes:&D length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(D, TOK, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)];
                [e endEncoding];
                [cmd commit]; [cmd waitUntilCompleted];
            }
            wf.release_range(lm.file_offset, lm.byte_size);
            if (li == 0 || li == 1 || li == 5 || li == 15 || li == 29) {
                char tag[32]; std::snprintf(tag, sizeof(tag), "dit_L%02u", li);
                check_f16(tag, b_hidden, size_t(TOK) * D);
            }
        }

        // Output norm + modulation + proj_out + unpatchify (noise - prediction)
        id<MTLBuffer> b_pred = [dev newBufferWithLength:size_t(TOK) * 192 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lat_out = [dev newBufferWithLength:48ULL * Hlat * Wlat * sizeof(float) options:MTLResourceStorageModeShared];
        {
            const auto* tom = man.static_assets.find("pre.output_modulation");
            const auto* om = reinterpret_cast<const float*>(wf.ptr(tom->abs_offset));
            id<MTLBuffer> b_osh = [dev newBufferWithBytes:om + 0 * D length:D * 4 options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_osc = [dev newBufferWithBytes:om + 1 * D length:D * 4 options:MTLResourceStorageModeShared];
            uint32_t C48 = 48;
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_adaln];
                [e setBuffer:b_hidden offset:0 atIndex:0]; [e setBuffer:b_osh offset:0 atIndex:1]; [e setBuffer:b_osc offset:0 atIndex:2]; [e setBuffer:b_norm offset:0 atIndex:3];
                [e setBytes:&D length:4 atIndex:4]; [e setBytes:&eps_dit length:4 atIndex:5];
                [e dispatchThreadgroups:MTLSizeMake(TOK, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_norm, make_sec(man.static_assets, "proj_out.weight"),
                    make_sec(man.static_assets, "proj_out.bias"), b_pred, TOK, 192, D);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_unpat];
                [e setBuffer:b_pred offset:0 atIndex:0]; [e setBuffer:b_noise offset:0 atIndex:1]; [e setBuffer:b_lat_out offset:0 atIndex:2];
                [e setBytes:&T_lat length:4 atIndex:3]; [e setBytes:&Hp length:4 atIndex:4]; [e setBytes:&Wp length:4 atIndex:5]; [e setBytes:&C48 length:4 atIndex:6];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, C48) threadsPerThreadgroup:MTLSizeMake(4, 4, 16)];
                [e endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
        }
        double dit_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();
        float lmin = 1e9f, lmax = -1e9f; int nans = 0;
        const auto* lf = static_cast<const float*>(b_lat_out.contents);
        for (size_t i = 0; i < 48ULL * Hlat * Wlat; ++i) {
            if (!std::isfinite(lf[i])) { nans++; continue; }
            lmin = std::min(lmin, lf[i]);
            lmax = std::max(lmax, lf[i]);
        }
        std::printf("[stage3] Full 30-layer DiT OK in %.1f ms | latent min=%.3f max=%.3f nans=%d\n",
                    dit_ms, lmin, lmax, nans);

        // ===== STAGE 4: FlashDecoder-S 12+2 -> RGB uint8 =====
        auto t4 = std::chrono::steady_clock::now();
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
        id<MTLBuffer> b_t_freq  = make_sec(man.flashdecoder, "buf.backbone.rope.temporal_inv_freq");
        id<MTLBuffer> b_h_freq  = make_sec(man.flashdecoder, "buf.backbone.rope.height_inv_freq");
        id<MTLBuffer> b_w_freq  = make_sec(man.flashdecoder, "buf.backbone.rope.width_inv_freq");
        id<MTLBuffer> b_rgb_out = [dev newBufferWithLength:lr_rgb.size() options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            id<MTLBuffer> b_mean = make_sec(man.static_assets, "vae.latents_mean");
            id<MTLBuffer> b_std  = make_sec(man.static_assets, "vae.latents_std");
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_denorm];
                [e setBuffer:b_lat_out offset:0 atIndex:0]; [e setBuffer:b_mean offset:0 atIndex:1]; [e setBuffer:b_std offset:0 atIndex:2]; [e setBuffer:b_lat_f16 offset:0 atIndex:3];
                [e setBytes:&T_lat length:4 atIndex:4]; [e setBytes:&Hlat length:4 atIndex:5]; [e setBytes:&Wlat length:4 atIndex:6];
                [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_lr_un];
                [e setBuffer:b_rgb_in offset:0 atIndex:0]; [e setBuffer:b_lr_un offset:0 atIndex:1];
                [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(Wlat, Hlat, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_lr_un, make_sec(man.flashdecoder, "lr_stem.weight"), make_sec(man.flashdecoder, "lr_stem.bias"), b_lr_48, M, 48, 768);
            enc_lin(cmd, b_lat_f16, make_sec(man.flashdecoder, "latent_projection.weight"), make_sec(man.flashdecoder, "latent_projection.bias"), b_fh, M, FD, 48);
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
            enc_lin(cmd, b_lr_192, make_sec(man.flashdecoder, "lr_early_projection.weight"), nil, b_lr_add, M, FD, 192);
            uint32_t cnt = M * FD;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_add];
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
                [e setComputePipelineState:p_rms];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:make_sec(man.flashdecoder, pfx + "attention_norm.weight") offset:0 atIndex:1]; [e setBuffer:nb offset:0 atIndex:2];
                [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, nb, make_sec(man.flashdecoder, pfx + "attention.query.weight"), make_sec(man.flashdecoder, pfx + "attention.query.bias"), qb, tc, 512, 512);
            enc_lin(bc, nb, make_sec(man.flashdecoder, pfx + "attention.key.weight"), make_sec(man.flashdecoder, pfx + "attention.key.bias"), kb, tc, 128, 512);
            enc_lin(bc, nb, make_sec(man.flashdecoder, pfx + "attention.value.weight"), make_sec(man.flashdecoder, pfx + "attention.value.bias"), vb, tc, 128, 512);
            uint32_t rows = tc * fkvh, t0z = 0;
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:make_sec(man.flashdecoder, pfx + "attention.key_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:vb offset:0 atIndex:0]; [e setBuffer:make_sec(man.flashdecoder, pfx + "attention.value_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2]; [e setBytes:&fhdim length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rope_f];
                [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:b_t_freq offset:0 atIndex:1]; [e setBuffer:b_h_freq offset:0 atIndex:2]; [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fheads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(fheads, tc, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rope_f];
                [e setBuffer:kb offset:0 atIndex:0]; [e setBuffer:b_t_freq offset:0 atIndex:1]; [e setBuffer:b_h_freq offset:0 atIndex:2]; [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0z length:4 atIndex:4]; [e setBytes:&tf length:4 atIndex:5]; [e setBytes:&Hlat length:4 atIndex:6]; [e setBytes:&Wlat length:4 atIndex:7]; [e setBytes:&fkvh length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(fkvh, tc, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_sdpa];
                [e setBuffer:qb offset:0 atIndex:0]; [e setBuffer:kb offset:0 atIndex:1]; [e setBuffer:vb offset:0 atIndex:2]; [e setBuffer:ab offset:0 atIndex:3];
                [e setBytes:&tc length:4 atIndex:4]; [e setBytes:&tc length:4 atIndex:5];
                [e setBytes:&fheads length:4 atIndex:6]; [e setBytes:&fkvh length:4 atIndex:7]; [e setBytes:&fhdim length:4 atIndex:8];
                [e setBytes:&fscale length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(tc * fheads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, ab, make_sec(man.flashdecoder, pfx + "attention.output.weight"), make_sec(man.flashdecoder, pfx + "attention.output.bias"), nb, tc, 512, 512);
            {
                uint32_t cnt = tc * FD;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:nb offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:make_sec(man.flashdecoder, pfx + "feed_forward_norm.weight") offset:0 atIndex:1]; [e setBuffer:nb offset:0 atIndex:2];
                [e setBytes:&FD length:4 atIndex:3]; [e setBytes:&feps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tc, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, nb, make_sec(man.flashdecoder, pfx + "feed_forward.gate.weight"), make_sec(man.flashdecoder, pfx + "feed_forward.gate.bias"), gb, tc, FFFN, FD);
            enc_lin(bc, nb, make_sec(man.flashdecoder, pfx + "feed_forward.up.weight"), make_sec(man.flashdecoder, pfx + "feed_forward.up.bias"), ub, tc, FFFN, FD);
            {
                uint32_t cnt = tc * FFFN;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_swiglu];
                [e setBuffer:gb offset:0 atIndex:0]; [e setBuffer:ub offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, gb, make_sec(man.flashdecoder, pfx + "feed_forward.down.weight"), make_sec(man.flashdecoder, pfx + "feed_forward.down.bias"), nb, tc, FD, FFFN);
            {
                uint32_t cnt = tc * FD;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:hb offset:0 atIndex:0]; [e setBuffer:nb offset:0 atIndex:1]; [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [bc commit]; [bc waitUntilCompleted];
        };

        for (int bi = 0; bi < 12; ++bi)
            run_fblk("backbone.blocks." + std::to_string(bi) + ".", b_fh, M, 1, b_fq, b_fk, b_fv, b_fa, b_fn, b_fg, b_fu);

        const uint32_t M4 = M * 4;
        id<MTLBuffer> b_tp = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rh = [dev newBufferWithLength:M4 * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ll = [dev newBufferWithLength:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            enc_lin(cmd, b_fh, make_sec(man.flashdecoder, "temporal_projection.weight"), make_sec(man.flashdecoder, "temporal_projection.bias"), b_tp, M, 2048, FD);
            enc_lin(cmd, b_lr_48, make_sec(man.flashdecoder, "lr_late_projection.weight"), nil, b_ll, M, FD, 48);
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
        for (int ri = 0; ri < 2; ++ri)
            run_fblk("temporal_refinement.blocks." + std::to_string(ri) + ".", b_rh, M4, 4, b_rq, b_rk, b_rv, b_ra, b_rn, b_rg, b_ru);

        id<MTLBuffer> b_last = [dev newBufferWithBytes:(static_cast<uint8_t*>(b_rh.contents) + 3 * M * FD * sizeof(__fp16)) length:M * FD * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp0 = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp1 = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        {
            id<MTLCommandBuffer> cmd = [queue commandBuffer];
            enc_lin(cmd, b_last, make_sec(man.flashdecoder, "spatial_projection.0.weight"), make_sec(man.flashdecoder, "spatial_projection.0.bias"), b_sp0, M, 2048, 512);
            uint32_t cnt = M * 2048;
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_silu];
                [e setBuffer:b_sp0 offset:0 atIndex:0]; [e setBytes:&cnt length:4 atIndex:1];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(cmd, b_sp0, make_sec(man.flashdecoder, "spatial_projection.2.weight"), make_sec(man.flashdecoder, "spatial_projection.2.bias"), b_sp1, M, 768, 2048);
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_ps_u8];
                [e setBuffer:b_sp1 offset:0 atIndex:0]; [e setBuffer:b_rgb_out offset:0 atIndex:1];
                [e setBytes:&Hlat length:4 atIndex:2]; [e setBytes:&Wlat length:4 atIndex:3];
                [e dispatchThreads:MTLSizeMake(RGB_W, RGB_H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
                [e endEncoding];
            }
            [cmd commit]; [cmd waitUntilCompleted];
        }
        double fdec_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t4).count();
        double tot_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_total).count();

        save_png_rgb(out_png, static_cast<const uint8_t*>(b_rgb_out.contents), RGB_W, RGB_H);
        save_png_rgb("ios/work/samples/e2e_lr_128.png", lr_rgb.data(), RGB_W, RGB_H);
        std::printf("[stage4] FlashDecoder 12+2 OK in %.1f ms\n", fdec_ms);
        std::printf("[TOTAL]  REAL FULL ReCaVSR (LQ4xProj + DiT 30L + FlashDecoder 12+2L) -> %s in %.1f ms\n",
                    out_png.c_str(), tot_ms);
        return 0;
    }
}
