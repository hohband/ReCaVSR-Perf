// INT8 W8A8-G128 FlashDecoder-S path: quantized linears, fused epilogues/norms,
// pre-rotated K, ring-buffered KV caches and an aliased 84.7 MiB workspace arena.
// Kept separate from flash.cuh so the original BF16 reference path stays byte-exact.
#pragma once
#include "native_common.cuh"
#include "kernels.cuh"
#include "cutlass_ops.cuh"
#include "quant_gemm.cuh"
#include "attn.cuh"

struct FlashI8Mat {
    const int8_t* Wq = nullptr;
    const float* ws = nullptr;
    const bf16* b = nullptr;
    int N = 0, K = 0;
};

struct FlashI8Bf16Mat {
    const bf16* W = nullptr;
    const bf16* b = nullptr;
    int N = 0, K = 0;
};

struct FlashI8Layer {
    const float* attn_norm_w = nullptr;
    const float* ff_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    const float* v_norm_w = nullptr;
    FlashI8Mat qkv, o, gate, up, down;
    FlashI8Bf16Mat qkv_bf, o_bf, gate_bf, up_bf, down_bf;
    bf16* cache_k = nullptr;
    bf16* cache_v = nullptr;
    int frames_max = 0;
};

struct FlashI8Model {
    FlashI8Bf16Mat latent_proj, lr_stem;
    const bf16* lr_early_w = nullptr;
    const bf16* lr_late_w = nullptr;
    FlashI8Mat temporal_proj, spatial1, spatial2;
    FlashI8Bf16Mat temporal_bf, spatial1_bf, spatial2_bf;
    bool temporal_bf16 = false, spatial1_bf16 = false, spatial2_bf16 = false;
    bool rf_attn_bf16 = false, rf_ffn_bf16 = false;
    bool bb_attn_bf16 = false, bb_ffn_bf16 = false;
    bf16* mean_bf = nullptr;
    bf16* std_bf = nullptr;
    FlashI8Layer bb[FLASH_DEPTH];
    FlashI8Layer rf[FLASH_REFINE];
    float* rope = nullptr;
};

inline std::vector<bf16> flash_i8_f32_to_bf16(const SafeTensors& st, const std::string& name,
                                              size_t expect) {
    const STInfo& in = st.info(name);
    if (in.dtype != "F32") throw std::runtime_error("expected F32 for " + name + ", got " + in.dtype);
    if (in.numel() != expect) throw std::runtime_error("shape mismatch for " + name);
    const float* src = (const float*)st.ptr(name);
    std::vector<bf16> out(expect);
    for (size_t i = 0; i < expect; ++i) out[i] = __float2bfloat16_rn(src[i]);
    return out;
}

inline FlashI8Bf16Mat flash_i8_load_bf16mat(const SafeTensors& st, const std::string& prefix,
                                            int N, int K, bool has_bias) {
    auto hw = flash_i8_f32_to_bf16(st, prefix + ".weight", (size_t)N * K);
    FlashI8Bf16Mat m;
    m.N = N; m.K = K;
    m.W = gpu_alloc<bf16>(hw.size());
    CUDA_CHECK(cudaMemcpy((void*)m.W, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    if (has_bias) {
        auto hb = flash_i8_f32_to_bf16(st, prefix + ".bias", (size_t)N);
        m.b = gpu_alloc<bf16>(hb.size());
        CUDA_CHECK(cudaMemcpy((void*)m.b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    }
    return m;
}

inline const bf16* flash_i8_load_bf16raw(const SafeTensors& st, const std::string& name,
                                         size_t expect) {
    auto hw = flash_i8_f32_to_bf16(st, name, expect);
    bf16* p = gpu_alloc<bf16>(hw.size());
    CUDA_CHECK(cudaMemcpy((void*)p, hw.data(), hw.size() * 2, cudaMemcpyHostToDevice));
    return p;
}

// Quantize F32(->BF16) weights to symmetric per-row per-128-K-group INT8 + FP32 scales.
inline void flash_i8_upload_quant_bf16(const std::vector<bf16>& hw, int N, int K,
                                       FlashI8Mat& m) {
    if (K % 128 != 0) throw std::runtime_error("flash i8: K must be multiple of 128");
    const size_t ng = (size_t)K / 128;
    std::vector<int8_t> hq((size_t)N * K);
    std::vector<float> hs((size_t)N * ng);
    quantize_bf16_rows_host(hw.data(), hq.data(), hs.data(), N, K);
    m.N = N; m.K = K;
    m.Wq = gpu_alloc<int8_t>((size_t)N * K);
    m.ws = gpu_alloc<float>((size_t)N * ng);
    CUDA_CHECK(cudaMemcpy((void*)m.Wq, hq.data(), hq.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)m.ws, hs.data(), hs.size() * 4, cudaMemcpyHostToDevice));
}

inline FlashI8Mat flash_i8_load_mat(const SafeTensors& st, const std::string& prefix,
                                    int N, int K, bool has_bias) {
    auto hw = flash_i8_f32_to_bf16(st, prefix + ".weight", (size_t)N * K);
    FlashI8Mat m;
    flash_i8_upload_quant_bf16(hw, N, K, m);
    if (has_bias) {
        auto hb = flash_i8_f32_to_bf16(st, prefix + ".bias", (size_t)N);
        m.b = gpu_alloc<bf16>(hb.size());
        CUDA_CHECK(cudaMemcpy((void*)m.b, hb.data(), hb.size() * 2, cudaMemcpyHostToDevice));
    }
    return m;
}

// Concatenate Q+K+V weights/biases into one BF16 [768][512] GEMM.
inline void flash_i8_load_qkv_bf16(const SafeTensors& st, const std::string& pfx, FlashI8Bf16Mat& m) {
    constexpr int N = 768, K = 512;
    auto hq = flash_i8_f32_to_bf16(st, pfx + "query.weight", (size_t)512 * K);
    auto hk = flash_i8_f32_to_bf16(st, pfx + "key.weight", (size_t)128 * K);
    auto hv = flash_i8_f32_to_bf16(st, pfx + "value.weight", (size_t)128 * K);
    auto hbq = flash_i8_f32_to_bf16(st, pfx + "query.bias", (size_t)512);
    auto hbk = flash_i8_f32_to_bf16(st, pfx + "key.bias", (size_t)128);
    auto hbv = flash_i8_f32_to_bf16(st, pfx + "value.bias", (size_t)128);
    std::vector<bf16> w((size_t)N * K), b((size_t)N);
    std::memcpy(w.data(), hq.data(), hq.size() * 2);
    std::memcpy(w.data() + (size_t)512 * K, hk.data(), hk.size() * 2);
    std::memcpy(w.data() + (size_t)640 * K, hv.data(), hv.size() * 2);
    std::memcpy(b.data(), hbq.data(), hbq.size() * 2);
    std::memcpy(b.data() + 512, hbk.data(), hbk.size() * 2);
    std::memcpy(b.data() + 640, hbv.data(), hbv.size() * 2);
    m.N = N; m.K = K;
    m.W = gpu_alloc<bf16>(w.size());
    m.b = gpu_alloc<bf16>(b.size());
    CUDA_CHECK(cudaMemcpy((void*)m.W, w.data(), w.size() * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)m.b, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
}

// Concatenate Q(512)+K(128)+V(128) weights/biases into one [768][512] INT8 GEMM.
inline void flash_i8_load_qkv(const SafeTensors& st, const std::string& pfx, FlashI8Mat& m) {
    constexpr int N = 768, K = 512;
    const int ng = K / 128;
    auto hq = flash_i8_f32_to_bf16(st, pfx + "query.weight", (size_t)512 * K);
    auto hk = flash_i8_f32_to_bf16(st, pfx + "key.weight", (size_t)128 * K);
    auto hv = flash_i8_f32_to_bf16(st, pfx + "value.weight", (size_t)128 * K);
    auto hbq = flash_i8_f32_to_bf16(st, pfx + "query.bias", (size_t)512);
    auto hbk = flash_i8_f32_to_bf16(st, pfx + "key.bias", (size_t)128);
    auto hbv = flash_i8_f32_to_bf16(st, pfx + "value.bias", (size_t)128);
    std::vector<int8_t> q((size_t)N * K);
    std::vector<float> s((size_t)N * ng);
    quantize_bf16_rows_host(hq.data(), q.data(), s.data(), 512, K);
    quantize_bf16_rows_host(hk.data(), q.data() + (size_t)512 * K, s.data() + (size_t)512 * ng, 128, K);
    quantize_bf16_rows_host(hv.data(), q.data() + (size_t)640 * K, s.data() + (size_t)640 * ng, 128, K);
    std::vector<bf16> b((size_t)N);
    std::memcpy(b.data(), hbq.data(), hbq.size() * 2);
    std::memcpy(b.data() + 512, hbk.data(), hbk.size() * 2);
    std::memcpy(b.data() + 640, hbv.data(), hbv.size() * 2);
    m.N = N; m.K = K;
    m.Wq = gpu_alloc<int8_t>((size_t)N * K);
    m.ws = gpu_alloc<float>((size_t)N * ng);
    m.b = gpu_alloc<bf16>((size_t)N);
    CUDA_CHECK(cudaMemcpy((void*)m.Wq, q.data(), q.size(), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)m.ws, s.data(), s.size() * 4, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy((void*)m.b, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
}

inline void flash_i8_load(FlashI8Model& m, const std::string& model_dir, cudaStream_t stream) {
    AllocCatScope fw(CAT_FLASH_WEIGHTS);
    SafeTensors st;
    st.open(model_dir + "/flashdecoder.safetensors");

    m.latent_proj = flash_i8_load_bf16mat(st, "latent_projection", 512, 48, true);
    m.lr_stem = flash_i8_load_bf16mat(st, "lr_stem", 48, 768, true);
    m.lr_early_w = flash_i8_load_bf16raw(st, "lr_early_projection.weight", (size_t)512 * 192);
    m.lr_late_w = flash_i8_load_bf16raw(st, "lr_late_projection.weight", (size_t)512 * 48);
    // Default selective precision (quality-preserving, memory-saving):
    // attention projections and temporal/spatial projections stay BF16 (highly
    // sensitive to quantization), while both FFN gate/up/down stack is W8A8-G128.
    // Environment override FLASH_I8_BF16_MASK exists only for ablation runs.
    const char* mask_env = std::getenv("FLASH_I8_BF16_MASK");
    int mask = mask_env ? atoi(mask_env) : 47;
    m.temporal_bf16 = (mask & 1) != 0;
    m.spatial1_bf16 = (mask & 2) != 0;
    m.spatial2_bf16 = (mask & 4) != 0;
    m.rf_attn_bf16 = (mask & 8) != 0;
    m.rf_ffn_bf16 = (mask & 16) != 0;
    m.bb_attn_bf16 = (mask & 32) != 0;
    m.bb_ffn_bf16 = (mask & 64) != 0;
    if (m.temporal_bf16) m.temporal_bf = flash_i8_load_bf16mat(st, "temporal_projection", 2048, 512, true);
    else m.temporal_proj = flash_i8_load_mat(st, "temporal_projection", 2048, 512, true);
    if (m.spatial1_bf16) m.spatial1_bf = flash_i8_load_bf16mat(st, "spatial_projection.0", 2048, 512, true);
    else m.spatial1 = flash_i8_load_mat(st, "spatial_projection.0", 2048, 512, true);
    if (m.spatial2_bf16) m.spatial2_bf = flash_i8_load_bf16mat(st, "spatial_projection.2", 768, 2048, true);
    else m.spatial2 = flash_i8_load_mat(st, "spatial_projection.2", 768, 2048, true);

    auto load_layers = [&](const std::string& pfx, int count, FlashI8Layer* layers,
                           int frames_max, bool attn_bf16, bool ffn_bf16) {
        for (int i = 0; i < count; ++i) {
            FlashI8Layer& L = layers[i];
            std::string p = pfx + std::to_string(i) + ".";
            L.attn_norm_w = upload_f32(st, p + "attention_norm.weight");
            L.ff_norm_w = upload_f32(st, p + "feed_forward_norm.weight");
            L.k_norm_w = upload_f32(st, p + "attention.key_norm.weight");
            L.v_norm_w = upload_f32(st, p + "attention.value_norm.weight");
            if (attn_bf16) {
                flash_i8_load_qkv_bf16(st, p + "attention.", L.qkv_bf);
                L.o_bf = flash_i8_load_bf16mat(st, p + "attention.output", 512, 512, true);
            } else {
                flash_i8_load_qkv(st, p + "attention.", L.qkv);
                L.o = flash_i8_load_mat(st, p + "attention.output", 512, 512, true);
            }
            if (ffn_bf16) {
                L.gate_bf = flash_i8_load_bf16mat(st, p + "feed_forward.gate", 2048, 512, true);
                L.up_bf = flash_i8_load_bf16mat(st, p + "feed_forward.up", 2048, 512, true);
                L.down_bf = flash_i8_load_bf16mat(st, p + "feed_forward.down", 512, 2048, true);
            } else {
                L.gate = flash_i8_load_mat(st, p + "feed_forward.gate", 2048, 512, true);
                L.up = flash_i8_load_mat(st, p + "feed_forward.up", 2048, 512, true);
                L.down = flash_i8_load_mat(st, p + "feed_forward.down", 512, 2048, true);
            }
            L.frames_max = frames_max;
            size_t n = (size_t)2 * frames_max * LAT_SPAN * 64;
            AllocCatScope fc(CAT_FLASH_KV_CACHES);
            L.cache_k = gpu_alloc<bf16>(n);
            L.cache_v = gpu_alloc<bf16>(n);
        }
    };
    load_layers("backbone.blocks.", FLASH_DEPTH, m.bb, 2, m.bb_attn_bf16, m.bb_ffn_bf16);
    load_layers("temporal_refinement.blocks.", FLASH_REFINE, m.rf, 8, m.rf_attn_bf16, m.rf_ffn_bf16);

    auto mean = json_number_array(model_dir + "/vae_config.json", "latents_mean");
    auto stdv = json_number_array(model_dir + "/vae_config.json", "latents_std");
    if (mean.size() != 48 || stdv.size() != 48) throw std::runtime_error("bad vae mean/std");
    std::vector<bf16> mb(48), sb(48);
    for (int i = 0; i < 48; ++i) {
        mb[i] = __float2bfloat16_rn(mean[i]);
        sb[i] = __float2bfloat16_rn(stdv[i]);
    }
    m.mean_bf = gpu_alloc<bf16>(48);
    m.std_bf = gpu_alloc<bf16>(48);
    CUDA_CHECK(cudaMemcpyAsync(m.mean_bf, mb.data(), 48 * 2, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(m.std_bf, sb.data(), 48 * 2, cudaMemcpyHostToDevice, stream));

    float inv_t[8], inv_h[12], inv_w[12];
    auto fill_inv = [](float* dst, int n, int dim) {
        for (int i = 0; i < n; ++i) {
            float e = (float)(2 * i) / (float)dim;
            dst[i] = 1.0f / powf(10000.0f, e);
        }
    };
    fill_inv(inv_t, 8, 16);
    fill_inv(inv_h, 12, 24);
    fill_inv(inv_w, 12, 24);
    float* d_inv = nullptr;
    { AllocCatScope tc(CAT_MISC_TEMPS); d_inv = gpu_alloc<float>(8 + 12 + 12); }
    CUDA_CHECK(cudaMemcpyAsync(d_inv, inv_t, 8 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv + 8, inv_h, 12 * 4, cudaMemcpyHostToDevice, stream));
    CUDA_CHECK(cudaMemcpyAsync(d_inv + 20, inv_w, 12 * 4, cudaMemcpyHostToDevice, stream));
    m.rope = gpu_alloc<float>(3488);
    init_flash_rope_kernel<<<14, 256, 0, stream>>>(d_inv, d_inv + 8, d_inv + 20, m.rope);
    CUDA_CHECK(cudaStreamSynchronize(stream));
    gpu_free(d_inv, 32);
}

// ---------------------------------------------------------------------------
// Workspace: one 84.67 MiB aliased arena (vs 220.3 MiB baseline).
// Slot map (sizes/offsets all 256B aligned):
//  S0 28.125 MiB: qkv [19200][768] bf16; prelude early+late; FFN swiglu_q chunk;
//                 spatial sp_mid_q chunk + pixels chunk.
//  S1 18.75 MiB : attn/tp_tmp/gate/sp_mid chunk; single-frame u8 staging after sp_mid.
//  S2 18.75 MiB : rf_hidden; prelude lr_feat; backbone attn then swiglu_q chunk.
//  S3 9.668 MiB : norm_q/attn_q int8+scales (full refine rows); backbone hidden + chunk slot.
//  S4 9.375 MiB : k_rot [8][2][4800][64] bf16; prelude raw/lr_grouped.
// ---------------------------------------------------------------------------
struct FlashI8Workspace {
    uint8_t* arena = nullptr;
    size_t arena_bytes = 0;

    bf16 *raw, *lr_feat, *lr_grouped, *early, *late;
    bf16 *bb_hidden, *bb_qkv, *bb_attn, *bb_gate;
    bf16 *tp_tmp, *rf_hidden, *rf_qkv, *rf_attn, *rf_gate, *rf_sp_mid, *rf_pixels;
    int8_t *bb_norm_q, *bb_attn_q, *bb_swiglu_q;
    float *bb_norm_scale, *bb_attn_scale, *bb_swiglu_scale;
    int8_t *rf_norm_q, *rf_attn_q, *rf_swiglu_q, *rf_sp_mid_q;
    float *rf_norm_scale, *rf_attn_scale, *rf_swiglu_scale, *rf_sp_mid_scale;
    bf16* k_rot;
    uint8_t* staging;

    void init() {
        AllocCatScope cat(CAT_FLASH_WORKSPACE);
        const size_t S0 = (size_t)4 * LAT_SPAN * 768 * 2;                 // 29,491,200
        const size_t S1 = (size_t)4 * LAT_SPAN * 512 * 2;                 // 19,660,800
        const size_t S2 = S1;
        const size_t S3 = (size_t)4 * LAT_SPAN * 512 + (size_t)4 * LAT_SPAN * 4 * 4; // 10,137,600
        const size_t S4 = (size_t)8 * 2 * LAT_SPAN * 64 * 2;              // 9,830,400
        arena_bytes = S0 + S1 + S2 + S3 + S4;                             // 88,780,800
        arena = gpu_alloc<uint8_t>(arena_bytes);
        uint8_t* s0 = arena;
        uint8_t* s1 = s0 + S0;
        uint8_t* s2 = s1 + S1;
        uint8_t* s3 = s2 + S2;
        uint8_t* s4 = s3 + S3;

        raw = (bf16*)s4;
        lr_grouped = (bf16*)s4;
        k_rot = (bf16*)s4;
        lr_feat = (bf16*)s2;
        early = (bf16*)s0;
        late = (bf16*)(s0 + (size_t)LAT_SPAN * 768 * 2);                 // 7,372,800
        bb_hidden = (bf16*)s3;
        bb_qkv = (bf16*)s0;
        bb_attn = (bf16*)s2;
        bb_gate = (bf16*)s1;
        tp_tmp = (bf16*)s1;
        rf_hidden = (bf16*)s2;
        rf_qkv = (bf16*)s0;
        rf_attn = (bf16*)s1;
        rf_gate = (bf16*)s1;
        rf_sp_mid = (bf16*)s1;
        rf_pixels = (bf16*)(s0 + (size_t)LAT_SPAN * 2048 + (size_t)LAT_SPAN * 16 * 4);

        bb_norm_q = (int8_t*)(s3 + (size_t)LAT_SPAN * 512 * 2);
        bb_norm_scale = (float*)(s3 + (size_t)LAT_SPAN * 512 * 2 + (size_t)LAT_SPAN * 512);
        bb_attn_q = bb_norm_q;
        bb_attn_scale = bb_norm_scale;
        bb_swiglu_q = (int8_t*)s2;
        bb_swiglu_scale = (float*)(s2 + (size_t)LAT_SPAN * 2048);

        rf_norm_q = (int8_t*)s3;
        rf_norm_scale = (float*)(s3 + (size_t)4 * LAT_SPAN * 512);
        rf_attn_q = rf_norm_q;
        rf_attn_scale = rf_norm_scale;
        rf_swiglu_q = (int8_t*)s0;
        rf_swiglu_scale = (float*)(s0 + (size_t)LAT_SPAN * 2048);
        rf_sp_mid_q = (int8_t*)s0;
        rf_sp_mid_scale = (float*)(s0 + (size_t)LAT_SPAN * 2048);
        staging = (uint8_t*)s1;
    }
};

// ---------------------------------------------------------------------------
// Fused RMSNorm (512, FP32 weight) + BF16 rounding + per-128-group INT8 quant
// matches rmsnorm_plain_kernel followed by quantize_act_g128_kernel.
// One 128-thread block per row; warp g (0..3) owns K-group g (128 elems).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128) void flash_rmsnorm_quant512_kernel(
    const bf16* __restrict__ x, int rows, const float* __restrict__ weight,
    float eps, int8_t* __restrict__ out_q, float* __restrict__ out_scale) {
    int row = blockIdx.x;
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int base = tid * 4;
    const bf16* xr = x + (size_t)row * 512;
    float v[4];
    float sumsq = 0.f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        float f = bf2f(xr[base + i]);
        v[i] = f;
        sumsq += f * f;
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
        sumsq += __shfl_xor_sync(0xffffffffu, sumsq, off);
    __shared__ float wsum[4];
    if (lane == 0) wsum[warp] = sumsq;
    __syncthreads();
    float total = wsum[0] + wsum[1] + wsum[2] + wsum[3];
    float inv = rsqrtf(total / 512.f + eps);
    float nf[4];
    uint32_t m = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int c = base + i;
        float n = v[i] * inv * weight[c];
        bf16 nb = f2bf(n);
        uint32_t bits = (uint32_t)(*reinterpret_cast<uint16_t*>(&nb)) & 0x7fffu;
        if (bits > m) m = bits;
        nf[i] = bf2f(nb);
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        uint32_t o = __shfl_xor_sync(0xffffffffu, m, off);
        if (o > m) m = o;
    }
    float maxf = __uint_as_float(m << 16);
    float scale = maxf * (1.0f / 127.0f);
    float invq = maxf > 0.f ? 127.0f / maxf : 0.f;
    if (lane == 0) out_scale[(size_t)row * 4 + warp] = scale;
    uint32_t pack = 0;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        int qv = __float2int_rn(nf[i] * invq);
        pack |= ((uint32_t)clamp_i8_pack(qv)) << (8 * i);
    }
    *reinterpret_cast<uint32_t*>(out_q + (size_t)row * 512 + base) = pack;
}

inline void launch_rmsnorm_quant512(cudaStream_t stream, const bf16* x, int rows,
                                    const float* weight, float eps,
                                    int8_t* out_q, float* out_scale) {
    if (rows <= 0) return;
    std::string prof_tag;
    if (g_prof) prof_tag = "flash_normq_M" + std::to_string(rows);
    ProfScope pscope(g_prof ? prof_tag.c_str() : "", stream);
    flash_rmsnorm_quant512_kernel<<<rows, 128, 0, stream>>>(x, rows, weight, eps, out_q, out_scale);
}

// ---------------------------------------------------------------------------
// Head RMSNorm (64) + scatter into ring-slot cache from combined QKV output.
// src layout [tokens][768] with K at +512, V at +640; cache [2][frames_max][4800][64].
// ---------------------------------------------------------------------------
__global__ void flash_norm_scatter_i8_kernel(const bf16* __restrict__ src, int tokens, int src_col,
                                             int write_base, int frames_max,
                                             const float* __restrict__ weight, float eps,
                                             bf16* __restrict__ cache) {
    int total = tokens * 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int g = idx & 1;
    int tok = idx >> 1;
    int frame = tok / LAT_SPAN;
    int spatial = tok - frame * LAT_SPAN;
    const bf16* row = src + (size_t)tok * 768 + src_col + g * 64;
    float vals[64];
    float sum = 0.f;
#pragma unroll
    for (int d = 0; d < 64; ++d) {
        float v = bf2f(row[d]);
        vals[d] = v;
        sum += v * v;
    }
    float inv = rsqrtf(sum / 64.f + eps);
    int slot = (write_base + frame) % frames_max;
    bf16* dst = cache + (((size_t)g * frames_max + slot) * LAT_SPAN + spatial) * 64;
#pragma unroll
    for (int d = 0; d < 64; ++d) dst[d] = f2bf(vals[d] * inv * weight[d]);
}

// ---------------------------------------------------------------------------
// Precompute 3D-RoPE-rotated K for every key frame once per layer per step.
// Input cache_k: [2][frames_max][4800][64]; output krot: [nf][2][4800][64].
// One warp per (f, kv_head, spatial) row; lane owns one dim pair (uint32).
// ---------------------------------------------------------------------------
__global__ void flash_rope_precompute_kernel(const bf16* __restrict__ cache_k,
                                             int frames_max, int ring_base, int nf,
                                             const float* __restrict__ rope,
                                             bf16* __restrict__ krot) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int row = (int)(blockIdx.x * (blockDim.x >> 5) + warp);
    const int total = nf * 2 * LAT_SPAN;
    if (row >= total) return;
    int s = row % LAT_SPAN;
    int q = row / LAT_SPAN;
    int head = q & 1;
    int f = q >> 1;
    int slot = (ring_base + f) % frames_max;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(
        cache_k + (((size_t)head * frames_max + slot) * LAT_SPAN + s) * 64);
    uint32_t* dst = reinterpret_cast<uint32_t*>(
        krot + (((size_t)f * 2 + head) * LAT_SPAN + s) * 64);
    int y = s / 80, x = s - y * 80;
    float c, sv;
    if (lane < 8) {
        int idx = f * 8 + lane;
        c = rope[idx];
        sv = rope[64 + idx];
    } else if (lane < 20) {
        int j = lane - 8;
        int idx = y * 12 + j;
        c = rope[128 + idx];
        sv = rope[128 + 720 + idx];
    } else {
        int j = lane - 20;
        int idx = x * 12 + j;
        c = rope[1568 + idx];
        sv = rope[2528 + idx];
    }
    dst[lane] = rot_pair(src[lane], c, sv);
}

// ---------------------------------------------------------------------------
// FlashDecoder attention with pre-rotated K, ring V slots and lazy softmax rescale.
// QF==1 (backbone): grid (300,2), 4 warps = 4 qheads of one kv head, 1 qframe.
// QF==4 (refine)  : grid (300,8), 4 warps = 4 qframes of one qhead (kv_head=qhead>>2).
// Q layout: [tokens][768] (head*64 at +0); out: [tokens][512]; cache_v ring slot.
// ---------------------------------------------------------------------------
struct FlashI8AttnParams {
    const bf16* q;
    bf16* out;
    const bf16* krot;
    const bf16* cache_v;
    const float* rope;
    int qf;
    int nf;
    int frames_max;
    int ring_base;
    int prev_frames;
};

template <int QF>
__global__ __launch_bounds__(128, 4)
void flash_attn_i8_kernel(FlashI8AttnParams p) {
    constexpr int D = 64, H = 60, W = 80, SPAN = 4800, QSTRIDE = 768, OSTRIDE = 512;
    constexpr int BSH = 4, BSW = 4, KS = 72, VS = 72;
    constexpr int NT = 128;
    constexpr int CHUNKS = 4;
    constexpr float SCALE = 0.125f * 1.4426950408889634f;
    constexpr float NEG_INF = -INFINITY;

    __shared__ __align__(16) bf16 shK[64 * KS];
    __shared__ __align__(16) bf16 shV[D * VS];
    __shared__ int sKy[64];
    __shared__ int sKx[64];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group = lane >> 2;
    const int l4 = lane & 3;

    const int tile = blockIdx.x;
    const int tile_y = tile / 20;
    const int tile_x = tile % 20;
    const int y0 = tile_y * BSH;
    const int x0 = tile_x * BSW;

    int kv_head, qhead, qframe;
    if (QF == 1) {
        kv_head = blockIdx.y;
        qhead = kv_head * 4 + warp;
        qframe = 0;
    } else {
        qhead = blockIdx.y;
        kv_head = qhead >> 2;
        qframe = warp;
    }
    const int qpos = p.prev_frames + qframe;

    int qy0 = y0 + (group >> 2);
    int qx0 = x0 + (group & 3);
    int qy1 = qy0 + 2;
    int qx1 = qx0;
    int s0 = qy0 * W + qx0;
    int s1 = qy1 * W + qx1;
    int token0 = qframe * SPAN + s0;
    int token1 = qframe * SPAN + s1;

    // Load Q with 3D RoPE.
    uint32_t qreg[4][4];
    const bf16* qrow0 = p.q + (size_t)token0 * QSTRIDE + qhead * D;
    const bf16* qrow1 = p.q + (size_t)token1 * QSTRIDE + qhead * D;
#pragma unroll
    for (int kc = 0; kc < 4; ++kc) {
        int pair0 = kc * 8 + l4;
        int pair2 = pair0 + 4;
        int d0 = kc * 16 + 2 * l4;
        float c00, s00, c01, s01, c10, s10, c11, s11;
        flash_rope_cs(p.rope, qpos, qy0, qx0, pair0, c00, s00);
        flash_rope_cs(p.rope, qpos, qy0, qx0, pair2, c01, s01);
        flash_rope_cs(p.rope, qpos, qy1, qx1, pair0, c10, s10);
        flash_rope_cs(p.rope, qpos, qy1, qx1, pair2, c11, s11);
        uint32_t a0 = *reinterpret_cast<const uint32_t*>(qrow0 + d0);
        uint32_t a1 = *reinterpret_cast<const uint32_t*>(qrow1 + d0);
        uint32_t a2 = *reinterpret_cast<const uint32_t*>(qrow0 + d0 + 8);
        uint32_t a3 = *reinterpret_cast<const uint32_t*>(qrow1 + d0 + 8);
        qreg[kc][0] = rot_pair(a0, c00, s00);
        qreg[kc][1] = rot_pair(a1, c10, s10);
        qreg[kc][2] = rot_pair(a2, c01, s01);
        qreg[kc][3] = rot_pair(a3, c11, s11);
    }

    float rmax0 = NEG_INF, rmax1 = NEG_INF;
    float rsum0 = 0.f, rsum1 = 0.f;
    float acc[8][4];
#pragma unroll
    for (int i = 0; i < 8; ++i) { acc[i][0] = 0.f; acc[i][1] = 0.f; acc[i][2] = 0.f; acc[i][3] = 0.f; }

    int ky_start = max(0, y0 - 12);
    int ky_end = min(H, y0 + 15);
    int kx_start = max(0, x0 - 12);
    int kx_end = min(W, x0 + 15);
    int krows = ky_end - ky_start;
    int kcols = kx_end - kx_start;
    int nkeys = krows * kcols;

    int top0 = qy0 - 12, bot0 = qy0 + 12;
    int top1 = qy1 - 12, bot1 = qy1 + 12;
    int left0 = qx0 - 12, right0 = qx0 + 12;
    int left1 = qx1 - 12, right1 = qx1 + 12;

    for (int f = 0; f < p.nf; ++f) {
        const bf16* kframe = p.krot + ((size_t)f * 2 + kv_head) * SPAN * D;
        int slot = (p.ring_base + f) % p.frames_max;
        const bf16* vframe = p.cache_v + (((size_t)kv_head * p.frames_max + slot) * SPAN) * D;
        for (int p0 = 0; p0 < nkeys; p0 += 64) {
#pragma unroll
            for (int j = 0; j < CHUNKS; ++j) {
                int chunk = tid + j * NT;
                int key_idx = chunk >> 3;
                int dim0 = (chunk & 7) * 8;
                int pk = p0 + key_idx;
                uint4 kv = make_uint4(0, 0, 0, 0);
                uint4 vv = make_uint4(0, 0, 0, 0);
                if (pk < nkeys) {
                    int ky = ky_start + pk / kcols;
                    int kx = kx_start + pk % kcols;
                    size_t tok = (size_t)(ky * W + kx);
                    kv = *reinterpret_cast<const uint4*>(kframe + tok * D + dim0);
                    vv = *reinterpret_cast<const uint4*>(vframe + tok * D + dim0);
                }
                *reinterpret_cast<uint4*>(&shK[key_idx * KS + dim0]) = kv;
                const bf16* vels = reinterpret_cast<const bf16*>(&vv);
#pragma unroll
                for (int q = 0; q < 8; ++q) {
                    int dm = dim0 + q;
                    shV[dm * VS + (shv_pair_swz(dm, key_idx >> 1) << 1) + (key_idx & 1)] = vels[q];
                }
            }
            if (tid < 64) {
                int pk = p0 + tid;
                if (pk < nkeys) {
                    sKy[tid] = ky_start + pk / kcols;
                    sKx[tid] = kx_start + pk % kcols;
                } else {
                    sKy[tid] = -1000;
                    sKx[tid] = -1000;
                }
            }
            __syncthreads();
            float sc[8][4];
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float d[4] = {0.f, 0.f, 0.f, 0.f};
                int key_in_tile = nt * 8 + group;
#pragma unroll
                for (int kc = 0; kc < 4; ++kc) {
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * l4]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shK[key_in_tile * KS + kc * 16 + 2 * l4 + 8]);
                    mma_m16n8k16(d, qreg[kc][0], qreg[kc][1], qreg[kc][2], qreg[kc][3], b0, b1);
                }
                int j0 = nt * 8 + 2 * l4;
                int ya = sKy[j0], xa = sKx[j0];
                int yb = sKy[j0 + 1], xb = sKx[j0 + 1];
                bool ok0a = (ya >= top0) && (ya < bot0) && (xa >= left0) && (xa < right0);
                bool ok0b = (yb >= top0) && (yb < bot0) && (xb >= left0) && (xb < right0);
                bool ok1a = (ya >= top1) && (ya < bot1) && (xa >= left1) && (xa < right1);
                bool ok1b = (yb >= top1) && (yb < bot1) && (xb >= left1) && (xb < right1);
                sc[nt][0] = ok0a ? d[0] * SCALE : NEG_INF;
                sc[nt][1] = ok0b ? d[1] * SCALE : NEG_INF;
                sc[nt][2] = ok1a ? d[2] * SCALE : NEG_INF;
                sc[nt][3] = ok1b ? d[3] * SCALE : NEG_INF;
            }
            float m0 = NEG_INF, m1 = NEG_INF;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                m0 = fmaxf(m0, fmaxf(sc[nt][0], sc[nt][1]));
                m1 = fmaxf(m1, fmaxf(sc[nt][2], sc[nt][3]));
            }
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 1));
            m0 = fmaxf(m0, __shfl_xor_sync(0xffffffffu, m0, 2));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 1));
            m1 = fmaxf(m1, __shfl_xor_sync(0xffffffffu, m1, 2));
            float nmax0 = fmaxf(rmax0, m0);
            float nmax1 = fmaxf(rmax1, m1);
            bool has0 = nmax0 > -3e38f;
            bool has1 = nmax1 > -3e38f;
            float safe0 = has0 ? nmax0 : 0.f;
            float safe1 = has1 ? nmax1 : 0.f;
            float sum0 = 0.f, sum1 = 0.f;
#pragma unroll
            for (int nt = 0; nt < 8; ++nt) {
                float p00 = (sc[nt][0] > -3e38f) ? exp2f(sc[nt][0] - safe0) : 0.f;
                float p01 = (sc[nt][1] > -3e38f) ? exp2f(sc[nt][1] - safe0) : 0.f;
                float p10 = (sc[nt][2] > -3e38f) ? exp2f(sc[nt][2] - safe1) : 0.f;
                float p11 = (sc[nt][3] > -3e38f) ? exp2f(sc[nt][3] - safe1) : 0.f;
                sc[nt][0] = p00; sc[nt][1] = p01; sc[nt][2] = p10; sc[nt][3] = p11;
                sum0 += p00 + p01;
                sum1 += p10 + p11;
            }
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 1);
            sum0 += __shfl_xor_sync(0xffffffffu, sum0, 2);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 1);
            sum1 += __shfl_xor_sync(0xffffffffu, sum1, 2);
            // Lazy rescale: skip the multiply when the running max did not increase
            // (corr == 1 exactly for a finite unchanged max; all-zero acc when -inf).
            bool upd0 = nmax0 > rmax0;
            bool upd1 = nmax1 > rmax1;
            if (upd0) {
                float corr0 = (rmax0 > -3e38f) ? exp2f(rmax0 - nmax0) : 0.f;
                rsum0 = rsum0 * corr0 + sum0;
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[i][0] *= corr0; acc[i][1] *= corr0; }
            } else {
                rsum0 += sum0;
            }
            if (upd1) {
                float corr1 = (rmax1 > -3e38f) ? exp2f(rmax1 - nmax1) : 0.f;
                rsum1 = rsum1 * corr1 + sum1;
#pragma unroll
                for (int i = 0; i < 8; ++i) { acc[i][2] *= corr1; acc[i][3] *= corr1; }
            } else {
                rsum1 += sum1;
            }
            rmax0 = nmax0;
            rmax1 = nmax1;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint32_t pa0 = pack2f(sc[2 * c][0], sc[2 * c][1]);
                uint32_t pa1 = pack2f(sc[2 * c][2], sc[2 * c][3]);
                uint32_t pa2 = pack2f(sc[2 * c + 1][0], sc[2 * c + 1][1]);
                uint32_t pa3 = pack2f(sc[2 * c + 1][2], sc[2 * c + 1][3]);
                int kb = c * 16;
#pragma unroll
                for (int nt2 = 0; nt2 < 8; ++nt2) {
                    int dim = nt2 * 8 + group;
                    int sw = (dim >> 3) & 15;
                    int p0 = (kb / 2 + l4) ^ sw;
                    int p1 = (kb / 2 + l4 + 4) ^ sw;
                    uint32_t b0 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p0]);
                    uint32_t b1 = *reinterpret_cast<const uint32_t*>(&shV[dim * VS + 2 * p1]);
                    mma_m16n8k16(acc[nt2], pa0, pa1, pa2, pa3, b0, b1);
                }
            }
            __syncthreads();
        }
    }
    {
        float inv0 = 1.f / fmaxf(rsum0, 1e-20f);
        float inv1 = 1.f / fmaxf(rsum1, 1e-20f);
        bf16* orow0 = p.out + (size_t)token0 * OSTRIDE + qhead * D;
        bf16* orow1 = p.out + (size_t)token1 * OSTRIDE + qhead * D;
#pragma unroll
        for (int nt2 = 0; nt2 < 8; ++nt2) {
            int dim = nt2 * 8 + 2 * l4;
            *reinterpret_cast<uint32_t*>(orow0 + dim) = pack2f(acc[nt2][0] * inv0, acc[nt2][1] * inv0);
            *reinterpret_cast<uint32_t*>(orow1 + dim) = pack2f(acc[nt2][2] * inv1, acc[nt2][3] * inv1);
        }
    }
}

// Single output frame pixel shuffle + clamp + uint8 (matches pixel_shuffle_u8_kernel
// for one (fo, tf) slice, output contiguous [3][960][1280]).
__global__ void pixel_shuffle_frame_u8_kernel(const bf16* __restrict__ pixels,
                                              uint8_t* __restrict__ out_frame) {
    size_t total = (size_t)3 * OUT_H * OUT_W;
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (; idx < total; idx += stride) {
        int X = (int)(idx % OUT_W);
        size_t q = idx / OUT_W;
        int Y = (int)(q % OUT_H);
        int c = (int)(q / OUT_H);
        int yl = Y >> 4, ph = Y & 15;
        int xl = X >> 4, pw = X & 15;
        int token = yl * LAT_W + xl;
        int ch = (c << 8) | (ph << 4) | pw;
        float v = bf2f(pixels[(size_t)token * 768 + ch]);
        v = fminf(fmaxf(v, -1.f), 1.f);
        float u = rintf((v + 1.f) * 127.5f);
        u = fminf(fmaxf(u, 0.f), 255.f);
        out_frame[idx] = (uint8_t)(int)u;
    }
}

inline int flash_i8_step(FlashI8Model& m, FlashI8Workspace& w, int frame_index,
                         const float* latent_frame, const bf16* lr_frames, int n_lr,
                         uint8_t* host_out_pinned, int global_frame_offset, cudaStream_t stream) {
    const bool first = (frame_index == 0);
    const int prev_bb = first ? 0 : 1;
    const int prev_rf = first ? 0 : 4;
    const int nf_bb = prev_bb + 1;
    const int nf_rf = prev_rf + 4;
    const int out_n = first ? 1 : 4;
    // Ring-buffer slots: caches never shift; new frames overwrite the oldest slots.
    const int write_base_bb = frame_index % 2;
    const int ring_base_bb = (write_base_bb - prev_bb + 2) % 2;
    const int write_base_rf = (4 * frame_index) % 8;
    const int ring_base_rf = (write_base_rf - prev_rf + 8) % 8;

    // ---- Prelude (small projections keep BF16) ----
    flash_raw_norm_kernel<<<900, 256, 0, stream>>>(latent_frame, m.mean_bf, m.std_bf, w.raw);
    cutlass_gemm_bias(stream, w.raw, LAT_SPAN, 48, m.latent_proj.W, nullptr, w.bb_hidden, 512);
    add_bias_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, m.latent_proj.b, LAT_SPAN, 512);
    cutlass_gemm_bias(stream, lr_frames, n_lr * LAT_SPAN, 768, m.lr_stem.W, nullptr, w.lr_feat, 48);
    add_bias_bf16_kernel<<<512, 256, 0, stream>>>(w.lr_feat, m.lr_stem.b, n_lr * LAT_SPAN, 48);
    lr_grouped_kernel<<<512, 256, 0, stream>>>(w.lr_feat, n_lr, w.lr_grouped);
    cutlass_gemm_bias(stream, w.lr_grouped, LAT_SPAN, 192, m.lr_early_w, nullptr, w.early, 512);
    cutlass_gemm_bias(stream, w.lr_feat, n_lr * LAT_SPAN, 48, m.lr_late_w, nullptr, w.late, 512);
    add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.early, w.bb_hidden, (size_t)LAT_SPAN * 512);

    // ---- Backbone (12 blocks, 1 frame = 4800 tokens) ----
    for (int li = 0; li < FLASH_DEPTH; ++li) {
        FlashI8Layer& L = m.bb[li];
        if (m.bb_attn_bf16) {
            rmsnorm_plain_kernel<512, 128, true><<<LAT_SPAN, 128, 0, stream>>>(
                w.bb_hidden, LAT_SPAN, L.attn_norm_w, 1e-5f, w.bb_attn);
            cutlass_gemm_bias(stream, w.bb_attn, LAT_SPAN, 512, L.qkv_bf.W, L.qkv_bf.b,
                              w.bb_qkv, 768);
        } else {
            launch_rmsnorm_quant512(stream, w.bb_hidden, LAT_SPAN, L.attn_norm_w, 1e-5f,
                                    w.bb_norm_q, w.bb_norm_scale);
            launch_int8_gemm_g128(stream, w.bb_norm_q, w.bb_norm_scale, LAT_SPAN, 512,
                                  L.qkv.Wq, L.qkv.ws, L.qkv.b, w.bb_qkv, 768);
        }
        flash_norm_scatter_i8_kernel<<<(LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.bb_qkv, LAT_SPAN, 512, write_base_bb, 2, L.k_norm_w, 1e-5f, L.cache_k);
        flash_norm_scatter_i8_kernel<<<(LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.bb_qkv, LAT_SPAN, 640, write_base_bb, 2, L.v_norm_w, 1e-5f, L.cache_v);
        {
            int total_rows = nf_bb * 2 * LAT_SPAN;
            ProfScope pscope(g_prof ? "flash_rope_bb" : "", stream);
            flash_rope_precompute_kernel<<<(total_rows + 7) / 8, 256, 0, stream>>>(
                L.cache_k, 2, ring_base_bb, nf_bb, m.rope, w.k_rot);
        }
        FlashI8AttnParams ap{w.bb_qkv, w.bb_attn, w.k_rot, L.cache_v, m.rope,
                             1, nf_bb, 2, ring_base_bb, prev_bb};
        {
            ProfScope pscope(g_prof ? "flash_attn_bb" : "", stream);
            flash_attn_i8_kernel<1><<<dim3(300, 2, 1), 128, 0, stream>>>(ap);
        }
        if (m.bb_attn_bf16) {
            cutlass_gemm_bias(stream, w.bb_attn, LAT_SPAN, 512, L.o_bf.W, L.o_bf.b,
                              w.bb_qkv, 512);
            add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.bb_qkv, w.bb_hidden,
                                                     (size_t)LAT_SPAN * 512);
        } else {
            launch_quantize_act_g128(stream, w.bb_attn, w.bb_attn_q, w.bb_attn_scale,
                                     LAT_SPAN, 512);
            launch_int8_gemm_g128(stream, w.bb_attn_q, w.bb_attn_scale, LAT_SPAN, 512,
                                  L.o.Wq, L.o.ws, L.o.b, w.bb_hidden, 512, w.bb_hidden);
        }
        if (m.bb_ffn_bf16) {
            rmsnorm_plain_kernel<512, 128, true><<<LAT_SPAN, 128, 0, stream>>>(
                w.bb_hidden, LAT_SPAN, L.ff_norm_w, 1e-5f, w.bb_qkv);
            cutlass_gemm_bias(stream, w.bb_qkv, LAT_SPAN, 512, L.gate_bf.W, L.gate_bf.b,
                              w.bb_gate, 2048);
            cutlass_gemm_bias(stream, w.bb_qkv, LAT_SPAN, 512, L.up_bf.W, L.up_bf.b,
                              (bf16*)w.bb_attn, 2048);
            swiglu_kernel<<<1024, 256, 0, stream>>>(w.bb_gate, (bf16*)w.bb_attn, w.bb_gate,
                                                    (size_t)LAT_SPAN * 2048);
            cutlass_gemm_bias(stream, w.bb_gate, LAT_SPAN, 2048, L.down_bf.W, L.down_bf.b,
                              w.bb_qkv, 512);
            add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.bb_qkv, w.bb_hidden,
                                                     (size_t)LAT_SPAN * 512);
        } else {
            launch_rmsnorm_quant512(stream, w.bb_hidden, LAT_SPAN, L.ff_norm_w, 1e-5f,
                                    w.bb_norm_q, w.bb_norm_scale);
            launch_int8_gemm_g128(stream, w.bb_norm_q, w.bb_norm_scale, LAT_SPAN, 512,
                                  L.gate.Wq, L.gate.ws, L.gate.b, w.bb_gate, 2048);
            launch_int8_gemm_swiglu(stream, w.bb_norm_q, w.bb_norm_scale, LAT_SPAN, 512,
                                    L.up.Wq, L.up.ws, L.up.b, w.bb_gate, 2048, w.bb_gate);
            launch_quantize_act_g128(stream, w.bb_gate, w.bb_swiglu_q, w.bb_swiglu_scale,
                                     LAT_SPAN, 2048);
            launch_int8_gemm_g128(stream, w.bb_swiglu_q, w.bb_swiglu_scale, LAT_SPAN, 2048,
                                  L.down.Wq, L.down.ws, L.down.b, w.bb_hidden, 512, w.bb_hidden);
        }
    }

    // ---- Temporal projection -> [4][4800][512] refine input ----
    if (m.temporal_bf16) {
        cutlass_gemm_bias(stream, w.bb_hidden, LAT_SPAN, 512, m.temporal_bf.W, m.temporal_bf.b,
                          w.tp_tmp, 2048);
    } else {
        launch_quantize_act_g128(stream, w.bb_hidden, w.bb_norm_q, w.bb_norm_scale, LAT_SPAN, 512);
        launch_int8_gemm_g128(stream, w.bb_norm_q, w.bb_norm_scale, LAT_SPAN, 512,
                              m.temporal_proj.Wq, m.temporal_proj.ws, m.temporal_proj.b,
                              w.tp_tmp, 2048);
    }
    permute_tp_add_late_kernel<<<1024, 256, 0, stream>>>(w.tp_tmp, w.late, n_lr, w.rf_hidden);

    // ---- Refinement (2 blocks, 4 frames = 19200 tokens, FFN chunked 4800 rows) ----
    const int rf_rows = 4 * LAT_SPAN;
    for (int li = 0; li < FLASH_REFINE; ++li) {
        FlashI8Layer& L = m.rf[li];
        if (m.rf_attn_bf16) {
            rmsnorm_plain_kernel<512, 128, true><<<rf_rows, 128, 0, stream>>>(
                w.rf_hidden, rf_rows, L.attn_norm_w, 1e-5f, w.rf_attn);
            cutlass_gemm_bias(stream, w.rf_attn, rf_rows, 512, L.qkv_bf.W, L.qkv_bf.b,
                              w.rf_qkv, 768);
        } else {
            launch_rmsnorm_quant512(stream, w.rf_hidden, rf_rows, L.attn_norm_w, 1e-5f,
                                    w.rf_norm_q, w.rf_norm_scale);
            launch_int8_gemm_g128(stream, w.rf_norm_q, w.rf_norm_scale, rf_rows, 512,
                                  L.qkv.Wq, L.qkv.ws, L.qkv.b, w.rf_qkv, 768);
        }
        flash_norm_scatter_i8_kernel<<<(rf_rows * 2 + 255) / 256, 256, 0, stream>>>(
            w.rf_qkv, rf_rows, 512, write_base_rf, 8, L.k_norm_w, 1e-5f, L.cache_k);
        flash_norm_scatter_i8_kernel<<<(rf_rows * 2 + 255) / 256, 256, 0, stream>>>(
            w.rf_qkv, rf_rows, 640, write_base_rf, 8, L.v_norm_w, 1e-5f, L.cache_v);
        {
            int total_rows = nf_rf * 2 * LAT_SPAN;
            ProfScope pscope(g_prof ? "flash_rope_rf" : "", stream);
            flash_rope_precompute_kernel<<<(total_rows + 7) / 8, 256, 0, stream>>>(
                L.cache_k, 8, ring_base_rf, nf_rf, m.rope, w.k_rot);
        }
        FlashI8AttnParams ap{w.rf_qkv, w.rf_attn, w.k_rot, L.cache_v, m.rope,
                             4, nf_rf, 8, ring_base_rf, prev_rf};
        {
            ProfScope pscope(g_prof ? "flash_attn_rf" : "", stream);
            flash_attn_i8_kernel<4><<<dim3(300, 8, 1), 128, 0, stream>>>(ap);
        }
        if (m.rf_attn_bf16) {
            cutlass_gemm_bias(stream, w.rf_attn, rf_rows, 512, L.o_bf.W, L.o_bf.b,
                              (bf16*)w.rf_qkv, 512);
            add_bf16_kernel<<<1024, 256, 0, stream>>>(w.rf_hidden, (bf16*)w.rf_qkv, w.rf_hidden,
                                                      (size_t)rf_rows * 512);
        } else {
            launch_quantize_act_g128(stream, w.rf_attn, w.rf_attn_q, w.rf_attn_scale,
                                     rf_rows, 512);
            launch_int8_gemm_g128(stream, w.rf_attn_q, w.rf_attn_scale, rf_rows, 512,
                                  L.o.Wq, L.o.ws, L.o.b, w.rf_hidden, 512, w.rf_hidden);
        }

        for (int r0 = 0; r0 < rf_rows; r0 += LAT_SPAN) {
            int nr = min(LAT_SPAN, rf_rows - r0);
            bf16* hslice = w.rf_hidden + (size_t)r0 * 512;
            if (m.rf_ffn_bf16) {
                rmsnorm_plain_kernel<512, 128, true><<<nr, 128, 0, stream>>>(
                    hslice, nr, L.ff_norm_w, 1e-5f, (bf16*)w.k_rot);
                cutlass_gemm_bias(stream, (bf16*)w.k_rot, nr, 512, L.gate_bf.W, L.gate_bf.b,
                                  w.rf_gate, 2048);
                cutlass_gemm_bias(stream, (bf16*)w.k_rot, nr, 512, L.up_bf.W, L.up_bf.b,
                                  (bf16*)w.rf_qkv, 2048);
                swiglu_kernel<<<1024, 256, 0, stream>>>(
                    w.rf_gate, (bf16*)w.rf_qkv, w.rf_gate, (size_t)nr * 2048);
                cutlass_gemm_bias(stream, w.rf_gate, nr, 2048, L.down_bf.W, L.down_bf.b,
                                  (bf16*)w.rf_qkv, 512);
                add_bf16_kernel<<<512, 256, 0, stream>>>(
                    hslice, (bf16*)w.rf_qkv, hslice, (size_t)nr * 512);
            } else {
                launch_rmsnorm_quant512(stream, hslice, nr, L.ff_norm_w, 1e-5f,
                                        w.rf_norm_q, w.rf_norm_scale);
                launch_int8_gemm_g128(stream, w.rf_norm_q, w.rf_norm_scale, nr, 512,
                                      L.gate.Wq, L.gate.ws, L.gate.b, w.rf_gate, 2048);
                launch_int8_gemm_swiglu(stream, w.rf_norm_q, w.rf_norm_scale, nr, 512,
                                        L.up.Wq, L.up.ws, L.up.b, w.rf_gate, 2048, w.rf_gate);
                launch_quantize_act_g128(stream, w.rf_gate, w.rf_swiglu_q, w.rf_swiglu_scale,
                                         nr, 2048);
                launch_int8_gemm_g128(stream, w.rf_swiglu_q, w.rf_swiglu_scale, nr, 2048,
                                      L.down.Wq, L.down.ws, L.down.b, hslice, 512, hslice);
            }
        }
    }

    // ---- Spatial projection per output frame (4800 rows), fused SiLU, pixel shuffle ----
    const size_t frame_bytes = (size_t)3 * OUT_H * OUT_W;
    for (int fo = 0; fo < out_n; ++fo) {
        int tf = first ? 3 : fo;
        bf16* hslice = w.rf_hidden + (size_t)tf * LAT_SPAN * 512;
        if (m.spatial1_bf16) {
            cutlass_gemm_bias(stream, hslice, LAT_SPAN, 512, m.spatial1_bf.W, m.spatial1_bf.b,
                              w.rf_sp_mid, 2048);
            silu_inplace_kernel<<<1024, 256, 0, stream>>>(w.rf_sp_mid, (size_t)LAT_SPAN * 2048);
        } else {
            launch_quantize_act_g128(stream, hslice, w.rf_norm_q, w.rf_norm_scale, LAT_SPAN, 512);
            launch_int8_gemm_silu(stream, w.rf_norm_q, w.rf_norm_scale, LAT_SPAN, 512,
                                  m.spatial1.Wq, m.spatial1.ws, m.spatial1.b, w.rf_sp_mid, 2048);
        }
        if (m.spatial2_bf16) {
            cutlass_gemm_bias(stream, w.rf_sp_mid, LAT_SPAN, 2048, m.spatial2_bf.W, m.spatial2_bf.b,
                              w.rf_pixels, 768);
        } else {
            launch_quantize_act_g128(stream, w.rf_sp_mid, w.rf_sp_mid_q, w.rf_sp_mid_scale,
                                     LAT_SPAN, 2048);
            launch_int8_gemm_g128(stream, w.rf_sp_mid_q, w.rf_sp_mid_scale, LAT_SPAN, 2048,
                                  m.spatial2.Wq, m.spatial2.ws, m.spatial2.b, w.rf_pixels, 768);
        }
        pixel_shuffle_frame_u8_kernel<<<1024, 256, 0, stream>>>(w.rf_pixels, w.staging);
        CUDA_CHECK(cudaMemcpyAsync(host_out_pinned + (size_t)(global_frame_offset + fo) * frame_bytes,
                                   w.staging, frame_bytes, cudaMemcpyDeviceToHost, stream));
    }
    return out_n;
}
