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
#include <fstream>
#include <string>
#include <vector>

static id<MTLComputePipelineState> pso_of(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) { std::fprintf(stderr, "Missing kernel: %s\n", name); return nil; }
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

static bool load_png_rgb(const std::string& path, std::vector<uint8_t>& out, uint32_t& w, uint32_t& h) {
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]];
    CGImageSourceRef src = CGImageSourceCreateWithURL((__bridge CFURLRef)url, nullptr);
    if (!src) return false;
    CGImageRef img = CGImageSourceCreateImageAtIndex(src, 0, nullptr);
    CFRelease(src);
    if (!img) return false;
    w = (uint32_t)CGImageGetWidth(img);
    h = (uint32_t)CGImageGetHeight(img);
    std::vector<uint8_t> rgba(size_t(w) * h * 4, 255);
    CGColorSpaceRef cs = CGColorSpaceCreateDeviceRGB();
    CGContextRef ctx = CGBitmapContextCreate(rgba.data(), w, h, 8, w * 4, cs,
                                             uint32_t(kCGImageAlphaPremultipliedLast) | uint32_t(kCGBitmapByteOrder32Big));
    CGContextDrawImage(ctx, CGRectMake(0, 0, w, h), img);
    CGContextRelease(ctx);
    CGColorSpaceRelease(cs);
    CGImageRelease(img);
    out.resize(size_t(w) * h * 3);
    for (size_t i = 0; i < size_t(w) * h; ++i) {
        out[i * 3 + 0] = rgba[i * 4 + 0];
        out[i * 3 + 1] = rgba[i * 4 + 1];
        out[i * 3 + 2] = rgba[i * 4 + 2];
    }
    return true;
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

static std::vector<uint8_t> resize_bilinear_u8(const uint8_t* src, uint32_t sw, uint32_t sh, uint32_t dw, uint32_t dh) {
    std::vector<uint8_t> dst(size_t(dw) * dh * 3);
    for (uint32_t y = 0; y < dh; ++y) {
        float fy = (y + 0.5f) * float(sh) / float(dh) - 0.5f;
        int y0 = std::clamp((int)std::floor(fy), 0, (int)sh - 1);
        int y1 = std::min(y0 + 1, (int)sh - 1);
        float wy = std::clamp(fy - y0, 0.0f, 1.0f);
        for (uint32_t x = 0; x < dw; ++x) {
            float fx = (x + 0.5f) * float(sw) / float(dw) - 0.5f;
            int x0 = std::clamp((int)std::floor(fx), 0, (int)sw - 1);
            int x1 = std::min(x0 + 1, (int)sw - 1);
            float wx = std::clamp(fx - x0, 0.0f, 1.0f);
            for (int c = 0; c < 3; ++c) {
                float v00 = src[(y0 * sw + x0) * 3 + c];
                float v01 = src[(y0 * sw + x1) * 3 + c];
                float v10 = src[(y1 * sw + x0) * 3 + c];
                float v11 = src[(y1 * sw + x1) * 3 + c];
                float v = (v00 * (1 - wx) + v01 * wx) * (1 - wy) + (v10 * (1 - wx) + v11 * wx) * wy;
                dst[(y * dw + x) * 3 + c] = (uint8_t)std::clamp(std::round(v), 0.0f, 255.0f);
            }
        }
    }
    return dst;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string in_png   = (argc > 1) ? argv[1] : "ios/work/samples/smoke_160x120_f0.png";
        std::string lat_bin  = (argc > 2) ? argv[2] : "ios/work/ref_b0/lat_f0.f32";
        std::string out_png  = (argc > 3) ? argv[3] : "ios/work/samples/b0_metal_sr_640x480.png";
        std::string bin_path = "ios/work/pkg_v1/recavsr_ios_v1.bin";
        std::string man_path = "ios/work/pkg_v1/manifest.json";
        std::string lib_path = "ios/engine/build/recavsr_kernels.metallib";

        std::vector<uint8_t> in_rgb;
        uint32_t iw = 0, ih = 0;
        if (!load_png_rgb(in_png, in_rgb, iw, ih)) {
            std::fprintf(stderr, "Failed to load %s\n", in_png.c_str());
            return 1;
        }
        const uint32_t RGB_W = iw * 4, RGB_H = ih * 4;
        const uint32_t H = RGB_H / 16, W = RGB_W / 16, M = H * W; // B0: 30x40 = 1200 tokens
        std::vector<uint8_t> lr_up = resize_bilinear_u8(in_rgb.data(), iw, ih, RGB_W, RGB_H);

        std::vector<float> lat_f32(48 * M);
        {
            std::ifstream f(lat_bin, std::ios::binary);
            if (!f.read(reinterpret_cast<char*>(lat_f32.data()), lat_f32.size() * sizeof(float))) {
                std::fprintf(stderr, "Failed to read latent %s\n", lat_bin.c_str());
                return 2;
            }
        }

        recavsr::PackageManifest man;
        std::string err;
        if (!recavsr::load_package_manifest(man_path, man, err)) {
            std::fprintf(stderr, "Manifest error: %s\n", err.c_str());
            return 3;
        }
        recavsr::MappedWeightFile wf;
        wf.open(bin_path);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* nsErr = nil;
        id<MTLLibrary> lib = [dev newLibraryWithURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:lib_path.c_str()]] error:&nsErr];
        if (!lib) return 4;

        auto p_gemm   = pso_of(dev, lib, "gemm_f16_simd");
        auto p_add    = pso_of(dev, lib, "add_inplace_f16");
        auto p_rms    = pso_of(dev, lib, "rmsnorm_f16");
        auto p_swiglu = pso_of(dev, lib, "swiglu_f16");
        auto p_silu   = pso_of(dev, lib, "silu_f16");
        auto p_sdpa   = pso_of(dev, lib, "sdpa_online_f16");
        auto p_lr_un  = pso_of(dev, lib, "fdec_lr_patch_unshuffle_u8_f16");
        auto p_ps_u8  = pso_of(dev, lib, "fdec_pixel_shuffle_to_u8");
        auto p_rms_h  = pso_of(dev, lib, "rmsnorm_per_head_f16");
        auto p_rope3d = pso_of(dev, lib, "fdec_apply_rope_3d_f16");
        auto p_denorm = pso_of(dev, lib, "wan_denorm_latent_to_fdec_f16");

        auto make_fdec = [&](const std::string& name) -> id<MTLBuffer> {
            const auto* t = man.flashdecoder.find(name);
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

        const uint32_t D = 512, FFN = 2048;
        id<MTLBuffer> b_rgb_in  = [dev newBufferWithBytes:lr_up.data() length:lr_up.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rgb_out = [dev newBufferWithLength:lr_up.size() options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lat_f32 = [dev newBufferWithBytes:lat_f32.data() length:lat_f32.size() * sizeof(float) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lat_f16 = [dev newBufferWithLength:48 * M * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_hidden  = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_norm    = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_q       = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_k       = [dev newBufferWithLength:M * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_v       = [dev newBufferWithLength:M * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_attn    = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_gate    = [dev newBufferWithLength:M * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_up      = [dev newBufferWithLength:M * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_un   = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_48   = [dev newBufferWithLength:M * 48 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_192  = [dev newBufferWithLength:M * 192 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_add  = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_t_freq  = make_fdec("buf.backbone.rope.temporal_inv_freq");
        id<MTLBuffer> b_h_freq  = make_fdec("buf.backbone.rope.height_inv_freq");
        id<MTLBuffer> b_w_freq  = make_fdec("buf.backbone.rope.width_inv_freq");

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        {
            const auto* tm = man.static_assets.find("vae.latents_mean");
            const auto* ts = man.static_assets.find("vae.latents_std");
            id<MTLBuffer> b_mean = [dev newBufferWithBytes:wf.ptr(tm->abs_offset) length:tm->bytes options:MTLResourceStorageModeShared];
            id<MTLBuffer> b_std  = [dev newBufferWithBytes:wf.ptr(ts->abs_offset) length:ts->bytes options:MTLResourceStorageModeShared];
            uint32_t T = 1;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_denorm];
            [e setBuffer:b_lat_f32 offset:0 atIndex:0];
            [e setBuffer:b_mean offset:0 atIndex:1];
            [e setBuffer:b_std offset:0 atIndex:2];
            [e setBuffer:b_lat_f16 offset:0 atIndex:3];
            [e setBytes:&T length:4 atIndex:4];
            [e setBytes:&H length:4 atIndex:5];
            [e setBytes:&W length:4 atIndex:6];
            [e dispatchThreads:MTLSizeMake(48, M, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_lr_un];
            [e setBuffer:b_rgb_in offset:0 atIndex:0];
            [e setBuffer:b_lr_un offset:0 atIndex:1];
            [e setBytes:&H length:4 atIndex:2];
            [e setBytes:&W length:4 atIndex:3];
            [e dispatchThreads:MTLSizeMake(W, H, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
            [e endEncoding];
        }
        enc_lin(cmd, b_lr_un, make_fdec("lr_stem.weight"), make_fdec("lr_stem.bias"), b_lr_48, M, 48, 768);
        enc_lin(cmd, b_lat_f16, make_fdec("latent_projection.weight"), make_fdec("latent_projection.bias"), b_hidden, M, D, 48);
        [cmd commit];
        [cmd waitUntilCompleted];

        {
            const auto* src48 = static_cast<const __fp16*>(b_lr_48.contents);
            auto* dst192 = static_cast<__fp16*>(b_lr_192.contents);
            for (uint32_t m = 0; m < M; ++m)
                for (uint32_t r = 0; r < 4; ++r)
                    std::memcpy(dst192 + m * 192 + r * 48, src48 + m * 48, 48 * sizeof(__fp16));
        }

        const float eps = 1e-5f;
        const float attn_scale = 1.0f / std::sqrt(64.0f);
        const uint32_t heads = 8, kv_heads = 2, hdim = 64;

        auto run_block = [&](const std::string& pfx, id<MTLBuffer> hbuf, uint32_t tok_cnt, uint32_t T_frames,
                             id<MTLBuffer> qbuf, id<MTLBuffer> kbuf, id<MTLBuffer> vbuf,
                             id<MTLBuffer> abuf, id<MTLBuffer> nbuf, id<MTLBuffer> gbuf, id<MTLBuffer> ubuf) {
            id<MTLCommandBuffer> bc = [queue commandBuffer];
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:hbuf offset:0 atIndex:0];
                [e setBuffer:make_fdec(pfx + "attention_norm.weight") offset:0 atIndex:1];
                [e setBuffer:nbuf offset:0 atIndex:2];
                [e setBytes:&D length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tok_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, nbuf, make_fdec(pfx + "attention.query.weight"), make_fdec(pfx + "attention.query.bias"), qbuf, tok_cnt, 512, 512);
            enc_lin(bc, nbuf, make_fdec(pfx + "attention.key.weight"), make_fdec(pfx + "attention.key.bias"), kbuf, tok_cnt, 128, 512);
            enc_lin(bc, nbuf, make_fdec(pfx + "attention.value.weight"), make_fdec(pfx + "attention.value.bias"), vbuf, tok_cnt, 128, 512);
            uint32_t rows = tok_cnt * kv_heads;
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:kbuf offset:0 atIndex:0];
                [e setBuffer:make_fdec(pfx + "attention.key_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2];
                [e setBytes:&hdim length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:vbuf offset:0 atIndex:0];
                [e setBuffer:make_fdec(pfx + "attention.value_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2];
                [e setBytes:&hdim length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            uint32_t t0_idx = 0;
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rope3d];
                [e setBuffer:qbuf offset:0 atIndex:0];
                [e setBuffer:b_t_freq offset:0 atIndex:1];
                [e setBuffer:b_h_freq offset:0 atIndex:2];
                [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0_idx length:4 atIndex:4];
                [e setBytes:&T_frames length:4 atIndex:5];
                [e setBytes:&H length:4 atIndex:6];
                [e setBytes:&W length:4 atIndex:7];
                [e setBytes:&heads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(heads, tok_cnt, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rope3d];
                [e setBuffer:kbuf offset:0 atIndex:0];
                [e setBuffer:b_t_freq offset:0 atIndex:1];
                [e setBuffer:b_h_freq offset:0 atIndex:2];
                [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t0_idx length:4 atIndex:4];
                [e setBytes:&T_frames length:4 atIndex:5];
                [e setBytes:&H length:4 atIndex:6];
                [e setBytes:&W length:4 atIndex:7];
                [e setBytes:&kv_heads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(kv_heads, tok_cnt, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_sdpa];
                [e setBuffer:qbuf offset:0 atIndex:0];
                [e setBuffer:kbuf offset:0 atIndex:1];
                [e setBuffer:vbuf offset:0 atIndex:2];
                [e setBuffer:abuf offset:0 atIndex:3];
                [e setBytes:&tok_cnt length:4 atIndex:4];
                [e setBytes:&tok_cnt length:4 atIndex:5];
                [e setBytes:&heads length:4 atIndex:6];
                [e setBytes:&kv_heads length:4 atIndex:7];
                [e setBytes:&hdim length:4 atIndex:8];
                [e setBytes:&attn_scale length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(tok_cnt * heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, abuf, make_fdec(pfx + "attention.output.weight"), make_fdec(pfx + "attention.output.bias"), nbuf, tok_cnt, 512, 512);
            {
                uint32_t cnt = tok_cnt * D;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:hbuf offset:0 atIndex:0];
                [e setBuffer:nbuf offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:hbuf offset:0 atIndex:0];
                [e setBuffer:make_fdec(pfx + "feed_forward_norm.weight") offset:0 atIndex:1];
                [e setBuffer:nbuf offset:0 atIndex:2];
                [e setBytes:&D length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(tok_cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, nbuf, make_fdec(pfx + "feed_forward.gate.weight"), make_fdec(pfx + "feed_forward.gate.bias"), gbuf, tok_cnt, FFN, D);
            enc_lin(bc, nbuf, make_fdec(pfx + "feed_forward.up.weight"), make_fdec(pfx + "feed_forward.up.bias"), ubuf, tok_cnt, FFN, D);
            {
                uint32_t cnt = tok_cnt * FFN;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_swiglu];
                [e setBuffer:gbuf offset:0 atIndex:0];
                [e setBuffer:ubuf offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            enc_lin(bc, gbuf, make_fdec(pfx + "feed_forward.down.weight"), make_fdec(pfx + "feed_forward.down.bias"), nbuf, tok_cnt, D, FFN);
            {
                uint32_t cnt = tok_cnt * D;
                id<MTLComputeCommandEncoder> e = [bc computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:hbuf offset:0 atIndex:0];
                [e setBuffer:nbuf offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            [bc commit];
            [bc waitUntilCompleted];
        };

        // Early LR injection
        cmd = [queue commandBuffer];
        enc_lin(cmd, b_lr_192, make_fdec("lr_early_projection.weight"), nil, b_lr_add, M, D, 192);
        {
            uint32_t cnt = M * D;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_add];
            [e setBuffer:b_hidden offset:0 atIndex:0];
            [e setBuffer:b_lr_add offset:0 atIndex:1];
            [e setBytes:&cnt length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];

        // 12 Backbone blocks
        for (int bi = 0; bi < 12; ++bi) {
            run_block("backbone.blocks." + std::to_string(bi) + ".",
                      b_hidden, M, 1, b_q, b_k, b_v, b_attn, b_norm, b_gate, b_up);
        }

        // Temporal projection [M, 512] -> [M, 2048] -> rearrange to [4*M, 512]
        const uint32_t M4 = M * 4;
        id<MTLBuffer> b_tproj = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rh    = [dev newBufferWithLength:M4 * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_lr_l  = [dev newBufferWithLength:M * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        cmd = [queue commandBuffer];
        enc_lin(cmd, b_hidden, make_fdec("temporal_projection.weight"), make_fdec("temporal_projection.bias"), b_tproj, M, 2048, 512);
        enc_lin(cmd, b_lr_48, make_fdec("lr_late_projection.weight"), nil, b_lr_l, M, D, 48);
        [cmd commit];
        [cmd waitUntilCompleted];
        {
            const auto* tp = static_cast<const __fp16*>(b_tproj.contents);
            const auto* lr = static_cast<const __fp16*>(b_lr_l.contents);
            auto* rh = static_cast<__fp16*>(b_rh.contents);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t tf = 0; tf < 4; ++tf) {
                    const auto* src = tp + m * 2048 + tf * D;
                    const auto* lrs = lr + m * D;
                    auto* dst = rh + (tf * M + m) * D;
                    for (uint32_t d = 0; d < D; ++d) {
                        dst[d] = __fp16(float(src[d]) + float(lrs[d]));
                    }
                }
            }
        }

        // 2 Temporal Refinement blocks (removes 16x16 grid & restores sharpness/color)
        id<MTLBuffer> b_rq = [dev newBufferWithLength:M4 * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rk = [dev newBufferWithLength:M4 * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rv = [dev newBufferWithLength:M4 * 128 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ra = [dev newBufferWithLength:M4 * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rn = [dev newBufferWithLength:M4 * D * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rg = [dev newBufferWithLength:M4 * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_ru = [dev newBufferWithLength:M4 * FFN * sizeof(__fp16) options:MTLResourceStorageModeShared];
        for (int ri = 0; ri < 2; ++ri) {
            run_block("temporal_refinement.blocks." + std::to_string(ri) + ".",
                      b_rh, M4, 4, b_rq, b_rk, b_rv, b_ra, b_rn, b_rg, b_ru);
        }

        // Spatial projection on last frame (tf=3) — matches frame_index == 0 in FlashDecoder
        id<MTLBuffer> b_last = [dev newBufferWithBytes:(static_cast<uint8_t*>(b_rh.contents) + 3 * M * D * sizeof(__fp16))
                                                length:M * D * sizeof(__fp16)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp0 = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp1 = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        cmd = [queue commandBuffer];
        enc_lin(cmd, b_last, make_fdec("spatial_projection.0.weight"), make_fdec("spatial_projection.0.bias"), b_sp0, M, 2048, 512);
        {
            uint32_t cnt = M * 2048;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_silu];
            [e setBuffer:b_sp0 offset:0 atIndex:0];
            [e setBytes:&cnt length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
        }
        enc_lin(cmd, b_sp0, make_fdec("spatial_projection.2.weight"), make_fdec("spatial_projection.2.bias"), b_sp1, M, 768, 2048);
        {
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_ps_u8];
            [e setBuffer:b_sp1 offset:0 atIndex:0];
            [e setBuffer:b_rgb_out offset:0 atIndex:1];
            [e setBytes:&H length:4 atIndex:2];
            [e setBytes:&W length:4 atIndex:3];
            [e dispatchThreads:MTLSizeMake(RGB_W, RGB_H, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [e endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        save_png_rgb(out_png, static_cast<const uint8_t*>(b_rgb_out.contents), RGB_W, RGB_H);
        save_png_rgb("ios/work/samples/b0_lr_640x480.png", lr_up.data(), RGB_W, RGB_H);
        std::printf("[golden] Saved %s (%ux%u) in %.1f ms\n", out_png.c_str(), RGB_W, RGB_H, ms);
        return 0;
    }
}
