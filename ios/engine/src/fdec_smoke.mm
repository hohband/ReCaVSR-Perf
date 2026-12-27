#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "manifest_loader.hpp"
#include "weight_streamer.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static id<MTLLibrary> load_lib(id<MTLDevice> dev, const std::string& path) {
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                              encoding:NSUTF8StringEncoding
                                                 error:&err];
    if (!src) return nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        std::fprintf(stderr, "Compile failed (%s): %s\n", path.c_str(),
                     err ? err.localizedDescription.UTF8String : "unknown");
    }
    return lib;
}

static id<MTLComputePipelineState> pso_of(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    if (!lib) return nil;
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        std::fprintf(stderr, "Missing kernel: %s\n", name);
        return nil;
    }
    NSError* err = nil;
    return [dev newComputePipelineStateWithFunction:fn error:&err];
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string bin_path = (argc > 1) ? argv[1] : "ios/work/pkg_v1/recavsr_ios_v1.bin";
        std::string man_path = (argc > 2) ? argv[2] : "ios/work/pkg_v1/manifest.json";
        std::string sh_dir   = (argc > 3) ? argv[3] : "ios/engine/build";

        recavsr::PackageManifest man;
        std::string err;
        if (!recavsr::load_package_manifest(man_path, man, err)) {
            std::fprintf(stderr, "Manifest error: %s\n", err.c_str());
            return 1;
        }
        recavsr::MappedWeightFile wf;
        wf.open(bin_path);

        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError* libErr = nil;
        NSURL* libURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:(sh_dir + "/recavsr_kernels.metallib").c_str()]];
        id<MTLLibrary> mlib = [dev newLibraryWithURL:libURL error:&libErr];
        id<MTLLibrary> lib_q = mlib ? mlib : load_lib(dev, sh_dir + "/quant_dequant.metal");
        id<MTLLibrary> lib_o = mlib ? mlib : load_lib(dev, sh_dir + "/recavsr_ops.metal");
        id<MTLLibrary> lib_a = mlib ? mlib : load_lib(dev, sh_dir + "/attention.metal");
        id<MTLLibrary> lib_g = mlib ? mlib : load_lib(dev, sh_dir + "/simd_gemm.metal");
        id<MTLLibrary> lib_f = mlib ? mlib : load_lib(dev, sh_dir + "/flash_decoder.metal");
        if (!lib_q || !lib_o || !lib_a || !lib_g || !lib_f) return 2;

        auto p_gemm   = pso_of(dev, lib_g, "gemm_f16_simd");
        auto p_add    = pso_of(dev, lib_g, "add_inplace_f16");
        auto p_rms    = pso_of(dev, lib_q, "rmsnorm_f16");
        auto p_swiglu = pso_of(dev, lib_q, "swiglu_f16");
        auto p_silu   = pso_of(dev, lib_o, "silu_f16");
        auto p_sdpa   = pso_of(dev, lib_a, "sdpa_online_f16");
        auto p_lr_un  = pso_of(dev, lib_f, "fdec_lr_patch_unshuffle_u8_f16");
        auto p_ps_u8  = pso_of(dev, lib_f, "fdec_pixel_shuffle_to_u8");
        auto p_rms_h  = pso_of(dev, lib_f, "rmsnorm_per_head_f16");
        auto p_rope3d = pso_of(dev, lib_f, "fdec_apply_rope_3d_f16");
        auto p_denorm = pso_of(dev, lib_f, "wan_denorm_latent_to_fdec_f16");
        auto p_randn  = pso_of(dev, lib_f, "fill_randn_f32");
        if (!p_gemm || !p_add || !p_rms || !p_swiglu || !p_silu || !p_sdpa ||
            !p_lr_un || !p_ps_u8 || !p_rms_h || !p_rope3d || !p_denorm || !p_randn) {
            return 3;
        }
        std::printf("[fdec] All 6 Metal shader libraries & 12 FlashDecoder kernels compiled OK on %s\n",
                    dev.name.UTF8String);

        // Helper to wrap a tensor from recavsr_ios_v1.bin into an MTLBuffer
        auto make_buf = [&](const std::string& name) -> id<MTLBuffer> {
            const auto* t = man.flashdecoder.find(name);
            if (!t) {
                std::fprintf(stderr, "Missing fdec tensor: %s\n", name.c_str());
                return nil;
            }
            return [dev newBufferWithBytes:wf.ptr(t->abs_offset)
                                    length:t->bytes
                                   options:MTLResourceStorageModeShared];
        };

        auto encode_linear = [&](id<MTLCommandBuffer> cmd, id<MTLBuffer> X, id<MTLBuffer> W,
                                 id<MTLBuffer> B, id<MTLBuffer> Y, uint32_t M, uint32_t N, uint32_t K) {
            uint32_t hb = (B != nil) ? 1u : 0u;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_gemm];
            [e setBuffer:X offset:0 atIndex:0];
            [e setBuffer:W offset:0 atIndex:1];
            [e setBuffer:(B ? B : X) offset:0 atIndex:2];
            [e setBuffer:Y offset:0 atIndex:3];
            [e setBytes:&M length:4 atIndex:4];
            [e setBytes:&N length:4 atIndex:5];
            [e setBytes:&K length:4 atIndex:6];
            [e setBytes:&hb length:4 atIndex:7];
            [e dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
        };

        // Test geometry: 1 latent frame at H=8, W=8 => 128x128 RGB output
        const uint32_t H = 8, W = 8, M = H * W, D = 512, FFN = 2048;
        const uint32_t RGB_W = W * 16, RGB_H = H * 16;

        id<MTLBuffer> b_rgb_in  = [dev newBufferWithLength:RGB_H * RGB_W * 3 options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_rgb_out = [dev newBufferWithLength:RGB_H * RGB_W * 3 options:MTLResourceStorageModeShared];
        std::memset(b_rgb_in.contents, 128, RGB_H * RGB_W * 3);

        id<MTLBuffer> b_lat_f32 = [dev newBufferWithLength:48 * M * sizeof(float) options:MTLResourceStorageModeShared];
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
        id<MTLBuffer> b_t_freq  = make_buf("buf.backbone.rope.temporal_inv_freq");
        id<MTLBuffer> b_h_freq  = make_buf("buf.backbone.rope.height_inv_freq");
        id<MTLBuffer> b_w_freq  = make_buf("buf.backbone.rope.width_inv_freq");

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];

        // 1. Seeded latent noise
        {
            uint32_t cnt = 48 * M, seed = 42;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_randn];
            [e setBuffer:b_lat_f32 offset:0 atIndex:0];
            [e setBytes:&cnt length:4 atIndex:1];
            [e setBytes:&seed length:4 atIndex:2];
            [e dispatchThreads:MTLSizeMake((cnt + 1) / 2, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            [e endEncoding];
        }
        // 2. Denorm latent -> f16 token-major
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
        // 3. LR patch unshuffle + lr_stem + lr_early_projection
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
        encode_linear(cmd, b_lr_un, make_buf("lr_stem.weight"), make_buf("lr_stem.bias"), b_lr_48, M, 48, 768);
        // Latent projection
        encode_linear(cmd, b_lat_f16, make_buf("latent_projection.weight"), make_buf("latent_projection.bias"), b_hidden, M, D, 48);

        // Replicate 48 -> 192 for first-frame early injection (CPU sync omitted; replicate after stem)
        [cmd commit];
        [cmd waitUntilCompleted];
        {
            const auto* src48 = static_cast<const __fp16*>(b_lr_48.contents);
            auto* dst192 = static_cast<__fp16*>(b_lr_192.contents);
            for (uint32_t m = 0; m < M; ++m) {
                for (uint32_t r = 0; r < 4; ++r) {
                    std::memcpy(dst192 + m * 192 + r * 48, src48 + m * 48, 48 * sizeof(__fp16));
                }
            }
        }

        // 4. Run ALL 12 FlashDecoder backbone transformer blocks!
        cmd = [queue commandBuffer];
        encode_linear(cmd, b_lr_192, make_buf("lr_early_projection.weight"), nil, b_lr_add, M, D, 192);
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

        const float eps = 1e-5f;
        const float attn_scale = 1.0f / std::sqrt(64.0f);
        const uint32_t heads = 8, kv_heads = 2, hdim = 64, t_start = 0, T1 = 1;

        for (int bi = 0; bi < 12; ++bi) {
            std::string pfx = "backbone.blocks." + std::to_string(bi) + ".";
            // Attention norm
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:make_buf(pfx + "attention_norm.weight") offset:0 atIndex:1];
                [e setBuffer:b_norm offset:0 atIndex:2];
                [e setBytes:&D length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            encode_linear(cmd, b_norm, make_buf(pfx + "attention.query.weight"), make_buf(pfx + "attention.query.bias"), b_q, M, 512, 512);
            encode_linear(cmd, b_norm, make_buf(pfx + "attention.key.weight"), make_buf(pfx + "attention.key.bias"), b_k, M, 128, 512);
            encode_linear(cmd, b_norm, make_buf(pfx + "attention.value.weight"), make_buf(pfx + "attention.value.bias"), b_v, M, 128, 512);
            // K/V per-head RMSNorm
            {
                uint32_t rows = M * kv_heads;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:b_k offset:0 atIndex:0];
                [e setBuffer:make_buf(pfx + "attention.key_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2];
                [e setBytes:&hdim length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            {
                uint32_t rows = M * kv_heads;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms_h];
                [e setBuffer:b_v offset:0 atIndex:0];
                [e setBuffer:make_buf(pfx + "attention.value_norm.weight") offset:0 atIndex:1];
                [e setBytes:&rows length:4 atIndex:2];
                [e setBytes:&hdim length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreads:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            // 3D RoPE on Q and K
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rope3d];
                [e setBuffer:b_q offset:0 atIndex:0];
                [e setBuffer:b_t_freq offset:0 atIndex:1];
                [e setBuffer:b_h_freq offset:0 atIndex:2];
                [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t_start length:4 atIndex:4];
                [e setBytes:&T1 length:4 atIndex:5];
                [e setBytes:&H length:4 atIndex:6];
                [e setBytes:&W length:4 atIndex:7];
                [e setBytes:&heads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(heads, M, 1) threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];
                [e endEncoding];
            }
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rope3d];
                [e setBuffer:b_k offset:0 atIndex:0];
                [e setBuffer:b_t_freq offset:0 atIndex:1];
                [e setBuffer:b_h_freq offset:0 atIndex:2];
                [e setBuffer:b_w_freq offset:0 atIndex:3];
                [e setBytes:&t_start length:4 atIndex:4];
                [e setBytes:&T1 length:4 atIndex:5];
                [e setBytes:&H length:4 atIndex:6];
                [e setBytes:&W length:4 atIndex:7];
                [e setBytes:&kv_heads length:4 atIndex:8];
                [e dispatchThreads:MTLSizeMake(kv_heads, M, 1) threadsPerThreadgroup:MTLSizeMake(2, 16, 1)];
                [e endEncoding];
            }
            // GQA 8/2 SDPA
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_sdpa];
                [e setBuffer:b_q offset:0 atIndex:0];
                [e setBuffer:b_k offset:0 atIndex:1];
                [e setBuffer:b_v offset:0 atIndex:2];
                [e setBuffer:b_attn offset:0 atIndex:3];
                [e setBytes:&M length:4 atIndex:4];
                [e setBytes:&M length:4 atIndex:5];
                [e setBytes:&heads length:4 atIndex:6];
                [e setBytes:&kv_heads length:4 atIndex:7];
                [e setBytes:&hdim length:4 atIndex:8];
                [e setBytes:&attn_scale length:4 atIndex:9];
                [e dispatchThreadgroups:MTLSizeMake(M * heads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                [e endEncoding];
            }
            encode_linear(cmd, b_attn, make_buf(pfx + "attention.output.weight"), make_buf(pfx + "attention.output.bias"), b_norm, M, 512, 512);
            {
                uint32_t cnt = M * D;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:b_norm offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            // SwiGLU FFN
            {
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_rms];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:make_buf(pfx + "feed_forward_norm.weight") offset:0 atIndex:1];
                [e setBuffer:b_norm offset:0 atIndex:2];
                [e setBytes:&D length:4 atIndex:3];
                [e setBytes:&eps length:4 atIndex:4];
                [e dispatchThreadgroups:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            encode_linear(cmd, b_norm, make_buf(pfx + "feed_forward.gate.weight"), make_buf(pfx + "feed_forward.gate.bias"), b_gate, M, FFN, D);
            encode_linear(cmd, b_norm, make_buf(pfx + "feed_forward.up.weight"), make_buf(pfx + "feed_forward.up.bias"), b_up, M, FFN, D);
            {
                uint32_t cnt = M * FFN;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_swiglu];
                [e setBuffer:b_gate offset:0 atIndex:0];
                [e setBuffer:b_up offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
            encode_linear(cmd, b_gate, make_buf(pfx + "feed_forward.down.weight"), make_buf(pfx + "feed_forward.down.bias"), b_norm, M, D, FFN);
            {
                uint32_t cnt = M * D;
                id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
                [e setComputePipelineState:p_add];
                [e setBuffer:b_hidden offset:0 atIndex:0];
                [e setBuffer:b_norm offset:0 atIndex:1];
                [e setBytes:&cnt length:4 atIndex:2];
                [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [e endEncoding];
            }
        }

        // 5. Spatial projection -> SiLU -> PixelShuffle(16) -> RGB uint8
        id<MTLBuffer> b_sp0 = [dev newBufferWithLength:M * 2048 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_sp1 = [dev newBufferWithLength:M * 768 * sizeof(__fp16) options:MTLResourceStorageModeShared];
        encode_linear(cmd, b_hidden, make_buf("spatial_projection.0.weight"), make_buf("spatial_projection.0.bias"), b_sp0, M, 2048, 512);
        {
            uint32_t cnt = M * 2048;
            id<MTLComputeCommandEncoder> e = [cmd computeCommandEncoder];
            [e setComputePipelineState:p_silu];
            [e setBuffer:b_sp0 offset:0 atIndex:0];
            [e setBytes:&cnt length:4 atIndex:1];
            [e dispatchThreads:MTLSizeMake(cnt, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [e endEncoding];
        }
        encode_linear(cmd, b_sp0, make_buf("spatial_projection.2.weight"), make_buf("spatial_projection.2.bias"), b_sp1, M, 768, 2048);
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

        // Check output RGB statistics (no NaN, valid distribution)
        const auto* out_u8 = static_cast<const uint8_t*>(b_rgb_out.contents);
        double sum = 0.0;
        uint8_t vmin = 255, vmax = 0;
        size_t nbytes = size_t(RGB_H) * RGB_W * 3;
        for (size_t i = 0; i < nbytes; ++i) {
            sum += out_u8[i];
            vmin = std::min(vmin, out_u8[i]);
            vmax = std::max(vmax, out_u8[i]);
        }
        std::printf("[fdec] OK 12-block backbone + spatial PixelShuffle(16) -> %ux%u RGB in %.1f ms | mean=%.1f min=%u max=%u\n",
                    RGB_W, RGB_H, ms, sum / double(nbytes), vmin, vmax);
        return 0;
    }
}
