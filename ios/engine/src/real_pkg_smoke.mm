#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "manifest_loader.hpp"
#include "weight_streamer.hpp"
#include "kv_router.hpp"
#include "arena.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static id<MTLLibrary> compile_metal_file(id<MTLDevice> dev, const std::string& path, std::string& err_out) {
    NSString* nsPath = [NSString stringWithUTF8String:path.c_str()];
    NSError* err = nil;
    NSString* src = [NSString stringWithContentsOfFile:nsPath encoding:NSUTF8StringEncoding error:&err];
    if (!src) {
        err_out = err ? err.localizedDescription.UTF8String : "read failed";
        return nil;
    }
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:nil error:&err];
    if (!lib) {
        err_out = err ? err.localizedDescription.UTF8String : "compile failed";
        return nil;
    }
    return lib;
}

static id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        std::fprintf(stderr, "Missing kernel: %s\n", name);
        return nil;
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "PSO build failed for %s: %s\n", name, err.localizedDescription.UTF8String);
        return nil;
    }
    return pso;
}

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string bin_path = (argc > 1) ? argv[1] : "ios/work/pkg_v1/recavsr_ios_v1.bin";
        std::string man_path = (argc > 2) ? argv[2] : "ios/work/pkg_v1/manifest.json";
        std::string shader_dir = (argc > 3) ? argv[3] : "ios/engine/build";

        // 1. Parse manifest.json
        recavsr::PackageManifest man;
        std::string err;
        if (!recavsr::load_package_manifest(man_path, man, err)) {
            std::fprintf(stderr, "Manifest load failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("[manifest] OK format=%s layers=%zu fdec_tensors=%zu static_tensors=%zu\n",
                    man.format.c_str(), man.layers.size(),
                    man.flashdecoder.tensors.size(), man.static_assets.tensors.size());

        // 2. Verify KV router slots across 30 layers
        uint32_t total_kv_slots = 0;
        for (const auto& a : man.layer_actions) {
            recavsr::StaticKVRouter r(recavsr::parse_kv_action(a),
                {man.anchor_capacity, man.anchor_initial_index, man.anchor_stride});
            total_kv_slots += r.capacity();
        }
        std::printf("[router]   total physical KV slots across 30 layers = %u\n", total_kv_slots);

        // 3. Compile all 4 Metal shader libraries
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return 2;
        const char* files[] = {"quant_dequant.metal", "recavsr_ops.metal", "attention.metal", "simd_gemm.metal"};
        id<MTLLibrary> libs[4];
        for (int i = 0; i < 4; ++i) {
            std::string p = shader_dir + "/" + files[i];
            libs[i] = compile_metal_file(dev, p, err);
            if (!libs[i]) {
                std::fprintf(stderr, "Shader compile failed (%s): %s\n", files[i], err.c_str());
                return 3;
            }
        }
        std::printf("[shaders]  all 4 .metal libraries compiled on %s\n", dev.name.UTF8String);

        auto pso_dq = make_pso(dev, libs[0], "dequant_w8a16_to_f16");
        auto pso_gemm = make_pso(dev, libs[3], "gemm_f16_simd");
        if (!pso_dq || !pso_gemm) return 4;

        // 4. mmap real package and test Layer 0 attn1.to_q [3072, 3072] W8A16 dequant + simdgroup GEMM
        recavsr::MappedWeightFile wf;
        wf.open(bin_path);
        const auto& l0 = man.layers[0];
        const auto* tw = l0.find("attn1.to_q.weight");
        const auto* ts = l0.find("attn1.to_q.weight.qscale");
        const auto* tb = l0.find("attn1.to_q.bias");
        if (!tw || !ts || !tb) {
            std::fprintf(stderr, "Missing Layer 0 attn1.to_q tensors\n");
            return 5;
        }

        const uint32_t M = 64;   // batch of tokens
        const uint32_t N = 3072;
        const uint32_t K = 3072;
        const uint32_t G = 128;
        const uint32_t has_bias = 1;

        id<MTLBuffer> buf_w_i8 = [dev newBufferWithBytes:wf.ptr(tw->abs_offset)
                                                  length:tw->bytes
                                                 options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_s = [dev newBufferWithBytes:wf.ptr(ts->abs_offset)
                                               length:ts->bytes
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_b = [dev newBufferWithBytes:wf.ptr(tb->abs_offset)
                                               length:tb->bytes
                                              options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_w_f16 = [dev newBufferWithLength:size_t(N) * K * sizeof(__fp16)
                                                   options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_x = [dev newBufferWithLength:size_t(M) * K * sizeof(__fp16)
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> buf_y = [dev newBufferWithLength:size_t(M) * N * sizeof(__fp16)
                                               options:MTLResourceStorageModeShared];

        auto* x_ptr = static_cast<__fp16*>(buf_x.contents);
        for (size_t i = 0; i < size_t(M) * K; ++i) {
            x_ptr[i] = static_cast<__fp16>(0.01f * std::sin(float(i % 97)));
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];

        auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cmd = [queue commandBuffer];
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_dq];
            [enc setBuffer:buf_w_i8 offset:0 atIndex:0];
            [enc setBuffer:buf_s offset:0 atIndex:1];
            [enc setBuffer:buf_w_f16 offset:0 atIndex:2];
            [enc setBytes:&N length:4 atIndex:3];
            [enc setBytes:&K length:4 atIndex:4];
            [enc setBytes:&G length:4 atIndex:5];
            [enc dispatchThreads:MTLSizeMake(K, N, 1) threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];
            [enc endEncoding];
        }
        {
            id<MTLComputeCommandEncoder> enc = [cmd computeCommandEncoder];
            [enc setComputePipelineState:pso_gemm];
            [enc setBuffer:buf_x offset:0 atIndex:0];
            [enc setBuffer:buf_w_f16 offset:0 atIndex:1];
            [enc setBuffer:buf_b offset:0 atIndex:2];
            [enc setBuffer:buf_y offset:0 atIndex:3];
            [enc setBytes:&M length:4 atIndex:4];
            [enc setBytes:&N length:4 atIndex:5];
            [enc setBytes:&K length:4 atIndex:6];
            [enc setBytes:&has_bias length:4 atIndex:7];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31) / 32, (M + 31) / 32, 1)
               threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cmd commit];
        [cmd waitUntilCompleted];
        auto t1 = std::chrono::steady_clock::now();
        double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // Check 8 sample outputs against exact CPU reference
        const auto* wi = reinterpret_cast<const int8_t*>(wf.ptr(tw->abs_offset));
        const auto* sp = reinterpret_cast<const __fp16*>(wf.ptr(ts->abs_offset));
        const auto* bp = reinterpret_cast<const __fp16*>(wf.ptr(tb->abs_offset));
        const auto* y_ptr = static_cast<const __fp16*>(buf_y.contents);
        uint32_t ng = K / G;

        float max_err = 0.0f;
        for (int s = 0; s < 8; ++s) {
            uint32_t m = (s * 7) % M;
            uint32_t n = (s * 383) % N;
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) {
                float wv = float(static_cast<__fp16>(wi[n * K + k]) * sp[n * ng + k / G]);
                acc += float(x_ptr[m * K + k]) * wv;
            }
            acc += float(bp[n]);
            float gpu = float(y_ptr[m * N + n]);
            max_err = std::max(max_err, std::fabs(gpu - acc));
        }

        std::printf("[real]     Layer0 attn1.to_q [64x3072 @ 3072x3072^T + bias] %.2f ms | max_err=%.5f\n",
                    ms, max_err);
        return (max_err < 0.05f) ? 0 : 6;
    }
}
