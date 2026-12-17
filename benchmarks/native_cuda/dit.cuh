// DiT weights, conditioning precompute, LQ4xProj streaming, and 30-layer DiT step.
#pragma once
#include "native_common.cuh"
#include "kernels.cuh"
#include "cutlass_ops.cuh"
#include "attn.cuh"

struct Mat {
    const bf16* W = nullptr;
    const bf16* b = nullptr;
    int N = 0, K = 0;
};

inline Mat load_mat(const SafeTensors& st, const std::string& prefix, int N, int K, bool has_bias = true) {
    Mat m;
    m.N = N; m.K = K;
    m.W = upload_bf16(st, prefix + ".weight", (size_t)N * K);
    if (has_bias) m.b = upload_bf16(st, prefix + ".bias", (size_t)N);
    return m;
}

const int DIT_RECENT[DIT_LAYERS] = {
    0,0,1,0,2,0,2,4,0,2, 4,4,2,4,0,4,2,4,2,4,
    2,0,2,2,0,2,0,1,0,0};
const int DIT_ANCHOR[DIT_LAYERS] = {
    0,0,0,0,0,0,0,0,0,1, 0,1,0,1,1,1,0,1,1,0,
    0,0,1,0,0,0,0,0,0,0};
// capacities: recent + (anchor ? 2 : 0)

struct DitLayerWeights {
    Mat q, k, v, o;
    const bf16* norm_q = nullptr;
    const bf16* norm_k = nullptr;
    Mat cq, ck, cv, co;
    const bf16* cnorm_q = nullptr;
    const bf16* cnorm_k = nullptr;
    const bf16* norm2_w = nullptr;
    const bf16* norm2_b = nullptr;
    Mat ffn_up, ffn_down;
    float* mod = nullptr;       // [6][3072] FP32
    bf16* cross_k = nullptr;    // [512][3072]
    bf16* cross_v = nullptr;    // [512][3072]
    int recent = 0, use_anchor = 0, cap = 0;
    bf16* cache_k = nullptr;
    bf16* cache_v = nullptr;
    int frame_to_slot[64];
    int next_frame = 0;
};

struct LayerWeightOffs {
    size_t qw, qb, kw, kb, vw, vb, ow, ob;
    size_t norm_q, norm_k;
    size_t cqw, cqb, ckw, ckb, cvw, cvb, cow, cob;
    size_t cnorm_q, cnorm_k;
    size_t norm2_w, norm2_b;
    size_t upw, upb, downw, downb;
    size_t total;
};

inline LayerWeightOffs make_layer_weight_offs() {
    LayerWeightOffs o{};
    size_t c = 0;
    auto A = [&](size_t bytes) { size_t r = c; c = (c + bytes + 255) & ~size_t(255); return r; };
    const size_t W = (size_t)DIT_DIM * DIT_DIM * 2;
    const size_t B = (size_t)DIT_DIM * 2;
    const size_t FW = (size_t)DIT_FFN * DIT_DIM * 2;
    const size_t FB = (size_t)DIT_FFN * 2;
    o.qw = A(W); o.qb = A(B);
    o.kw = A(W); o.kb = A(B);
    o.vw = A(W); o.vb = A(B);
    o.ow = A(W); o.ob = A(B);
    o.norm_q = A(B); o.norm_k = A(B);
    o.cqw = A(W); o.cqb = A(B);
    o.ckw = A(W); o.ckb = A(B);
    o.cvw = A(W); o.cvb = A(B);
    o.cow = A(W); o.cob = A(B);
    o.cnorm_q = A(B); o.cnorm_k = A(B);
    o.norm2_w = A(B); o.norm2_b = A(B);
    o.upw = A(FW); o.upb = A(FB);
    o.downw = A(FW); o.downb = A(B);
    o.total = c;
    return o;
}

inline const LayerWeightOffs& layer_weight_offs() {
    static const LayerWeightOffs o = make_layer_weight_offs();
    return o;
}

inline void bind_layer_weight_ptrs(DitLayerWeights& L, uint8_t* base) {
    const auto& o = layer_weight_offs();
    L.q.W = (const bf16*)(base + o.qw); L.q.b = (const bf16*)(base + o.qb); L.q.N = DIT_DIM; L.q.K = DIT_DIM;
    L.k.W = (const bf16*)(base + o.kw); L.k.b = (const bf16*)(base + o.kb); L.k.N = DIT_DIM; L.k.K = DIT_DIM;
    L.v.W = (const bf16*)(base + o.vw); L.v.b = (const bf16*)(base + o.vb); L.v.N = DIT_DIM; L.v.K = DIT_DIM;
    L.o.W = (const bf16*)(base + o.ow); L.o.b = (const bf16*)(base + o.ob); L.o.N = DIT_DIM; L.o.K = DIT_DIM;
    L.norm_q = (const bf16*)(base + o.norm_q);
    L.norm_k = (const bf16*)(base + o.norm_k);
    L.cq.W = (const bf16*)(base + o.cqw); L.cq.b = (const bf16*)(base + o.cqb); L.cq.N = DIT_DIM; L.cq.K = DIT_DIM;
    L.ck.W = (const bf16*)(base + o.ckw); L.ck.b = (const bf16*)(base + o.ckb); L.ck.N = DIT_DIM; L.ck.K = DIT_DIM;
    L.cv.W = (const bf16*)(base + o.cvw); L.cv.b = (const bf16*)(base + o.cvb); L.cv.N = DIT_DIM; L.cv.K = DIT_DIM;
    L.co.W = (const bf16*)(base + o.cow); L.co.b = (const bf16*)(base + o.cob); L.co.N = DIT_DIM; L.co.K = DIT_DIM;
    L.cnorm_q = (const bf16*)(base + o.cnorm_q);
    L.cnorm_k = (const bf16*)(base + o.cnorm_k);
    L.norm2_w = (const bf16*)(base + o.norm2_w);
    L.norm2_b = (const bf16*)(base + o.norm2_b);
    L.ffn_up.W = (const bf16*)(base + o.upw); L.ffn_up.b = (const bf16*)(base + o.upb); L.ffn_up.N = DIT_FFN; L.ffn_up.K = DIT_DIM;
    L.ffn_down.W = (const bf16*)(base + o.downw); L.ffn_down.b = (const bf16*)(base + o.downb); L.ffn_down.N = DIT_DIM; L.ffn_down.K = DIT_FFN;
}

inline void copy_layer_weights_from_st(const SafeTensors& st, int li, uint8_t* dst,
                                       bool dst_pinned, cudaStream_t stream) {
    const auto& o = layer_weight_offs();
    const std::string p = "blocks." + std::to_string(li) + ".";
    auto cp = [&](const char* name, size_t off, size_t expect_numel) {
        const STInfo& in = st.info(p + name);
        if (in.dtype != "BF16") throw std::runtime_error("expected BF16 for " + p + name);
        if (in.numel() != expect_numel) throw std::runtime_error("shape mismatch for " + p + name);
        const size_t bytes = expect_numel * 2;
        const void* src = st.ptr(p + name);
        if (dst_pinned) {
            std::memcpy(dst + off, src, bytes);
        } else {
            (void)stream;
            CUDA_CHECK(cudaMemcpy(dst + off, src, bytes, cudaMemcpyHostToDevice));
        }
    };
    const size_t W = (size_t)DIT_DIM * DIT_DIM;
    const size_t FFW = (size_t)DIT_FFN * DIT_DIM;
    cp("attn1.to_q.weight", o.qw, W); cp("attn1.to_q.bias", o.qb, DIT_DIM);
    cp("attn1.to_k.weight", o.kw, W); cp("attn1.to_k.bias", o.kb, DIT_DIM);
    cp("attn1.to_v.weight", o.vw, W); cp("attn1.to_v.bias", o.vb, DIT_DIM);
    cp("attn1.to_out.0.weight", o.ow, W); cp("attn1.to_out.0.bias", o.ob, DIT_DIM);
    cp("attn1.norm_q.weight", o.norm_q, DIT_DIM);
    cp("attn1.norm_k.weight", o.norm_k, DIT_DIM);
    cp("attn2.to_q.weight", o.cqw, W); cp("attn2.to_q.bias", o.cqb, DIT_DIM);
    cp("attn2.to_k.weight", o.ckw, W); cp("attn2.to_k.bias", o.ckb, DIT_DIM);
    cp("attn2.to_v.weight", o.cvw, W); cp("attn2.to_v.bias", o.cvb, DIT_DIM);
    cp("attn2.to_out.0.weight", o.cow, W); cp("attn2.to_out.0.bias", o.cob, DIT_DIM);
    cp("attn2.norm_q.weight", o.cnorm_q, DIT_DIM);
    cp("attn2.norm_k.weight", o.cnorm_k, DIT_DIM);
    cp("norm2.weight", o.norm2_w, DIT_DIM);
    cp("norm2.bias", o.norm2_b, DIT_DIM);
    cp("ffn.net.0.proj.weight", o.upw, FFW); cp("ffn.net.0.proj.bias", o.upb, DIT_FFN);
    cp("ffn.net.2.weight", o.downw, FFW); cp("ffn.net.2.bias", o.downb, DIT_DIM);
}

struct DitModelWeights {
    Mat patch_emb;  // W [3072,192], b [3072]
    Mat sr_proj;    // [3072,3072]
    Mat proj_out;   // [192,3072]
    // lq_proj
    const bf16* conv1_w = nullptr; // packed [2048,3,3,3072]
    const bf16* conv1_b = nullptr;
    const bf16* conv2_w = nullptr; // packed [3072,3,3,8192]
    const bf16* conv2_b = nullptr;
    const bf16* norm1_w = nullptr; // [2048]
    const bf16* norm2_w = nullptr; // [3072]
    Mat lq_out;                    // [3072,3072]
    // conditioning
    Mat time_l1, time_l2, time_proj, text_l1, text_l2;
    bf16* out_mod = nullptr; // [2][3072] BF16 (shift, scale)
    bf16* prompt = nullptr;  // [512][4096]
    float* temporal_cos = nullptr; // [22][22]
    float* temporal_sin = nullptr;
    float* spatial_cos_pair = nullptr; // [1200][64]
    float* spatial_sin_pair = nullptr;
    DitLayerWeights layers[DIT_LAYERS];
    // Low-memory layer weight storage / streaming state.
    bool low_memory = false;
    int resident_layers = DIT_LAYERS;
    int streamed_layers = 0;
    size_t layer_bytes = 0;
    bf16* stream_slot[2] = {nullptr, nullptr};
    uint8_t* host_pool = nullptr;
    std::vector<uint8_t*> layer_host;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t ev_ready[2] = {nullptr, nullptr};
    cudaEvent_t ev_slot_free[2] = {nullptr, nullptr};
    cudaEvent_t ev_step_start = nullptr;
};

inline size_t dit_step_capacity(int cap) {
    if (cap <= 0) return 0;
    return (size_t)cap * TOK_SPAN * DIT_DIM;
}

// Model init part 1: non-layer weights, per-layer caches, and conditioning slot allocations.
// DiT layer weight matrices are loaded later by dit_prepare_layer_storage() so the resident budget
// can be computed from the exact footprint of everything else.
inline void dit_load_nonlayer(DitModelWeights& m, const std::string& model_dir, cudaStream_t stream) {
    AllocCatScope nw(CAT_DIT_OTHER_WEIGHTS);
    SafeTensors st;
    st.open(model_dir + "/transformer.safetensors");
    m.patch_emb.W = upload_bf16(st, "patch_embedding.weight", (size_t)DIT_DIM * 192);
    m.patch_emb.b = upload_bf16(st, "patch_embedding.bias", DIT_DIM);
    m.patch_emb.N = DIT_DIM; m.patch_emb.K = 192;
    m.sr_proj = load_mat(st, "sr_proj", DIT_DIM, DIT_DIM);
    m.proj_out = load_mat(st, "proj_out", 192, DIT_DIM);

    // LQ4xProj: pack conv weights to KRSC with temporal frames folded into channels.
    {
        int O1 = 2048, C1 = 768;
        size_t n1 = (size_t)O1 * C1 * 4 * 9;
        bf16* tmp = nullptr;
        { AllocCatScope tmpcat(CAT_MISC_TEMPS); tmp = gpu_alloc<bf16>(n1); }
        CUDA_CHECK(cudaMemcpy(tmp, st.ptr("lq_proj.conv1.weight"), n1 * 2, cudaMemcpyHostToDevice));
        m.conv1_w = gpu_alloc<bf16>(n1);
        pack_conv_weight_kernel<<<512, 256, 0, stream>>>(tmp, O1, C1, (bf16*)m.conv1_w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gpu_free(tmp, n1);
        m.conv1_b = upload_bf16(st, "lq_proj.conv1.bias", O1);

        int O2 = 3072, C2 = 2048;
        size_t n2 = (size_t)O2 * C2 * 4 * 9;
        { AllocCatScope tmpcat(CAT_MISC_TEMPS); tmp = gpu_alloc<bf16>(n2); }
        CUDA_CHECK(cudaMemcpy(tmp, st.ptr("lq_proj.conv2.weight"), n2 * 2, cudaMemcpyHostToDevice));
        m.conv2_w = gpu_alloc<bf16>(n2);
        pack_conv_weight_kernel<<<512, 256, 0, stream>>>(tmp, O2, C2, (bf16*)m.conv2_w);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gpu_free(tmp, n2);
        m.conv2_b = upload_bf16(st, "lq_proj.conv2.bias", O2);
        m.norm1_w = upload_bf16(st, "lq_proj.norm1.weight", O1);
        m.norm2_w = upload_bf16(st, "lq_proj.norm2.weight", O2);
        m.lq_out = load_mat(st, "lq_proj.out_proj", DIT_DIM, DIT_DIM);
    }

    m.time_l1 = load_mat(st, "condition_embedder.time_embedder.linear_1", DIT_DIM, 256);
    m.time_l2 = load_mat(st, "condition_embedder.time_embedder.linear_2", DIT_DIM, DIT_DIM);
    m.time_proj = load_mat(st, "condition_embedder.time_proj", 6 * DIT_DIM, DIT_DIM);
    m.text_l1 = load_mat(st, "condition_embedder.text_embedder.linear_1", DIT_DIM, 4096);
    m.text_l2 = load_mat(st, "condition_embedder.text_embedder.linear_2", DIT_DIM, DIT_DIM);

    for (int i = 0; i < DIT_LAYERS; ++i) {
        DitLayerWeights& L = m.layers[i];
        L.recent = DIT_RECENT[i];
        L.use_anchor = DIT_ANCHOR[i];
        L.cap = L.recent + (L.use_anchor ? 2 : 0);
        for (int f = 0; f < 64; ++f) L.frame_to_slot[f] = -1;
        L.next_frame = 0;
        if (L.cap > 0) {
            size_t n = dit_step_capacity(L.cap);
            AllocCatScope kvc(CAT_DIT_KV_CACHES);
            L.cache_k = gpu_alloc<bf16>(n);
            L.cache_v = gpu_alloc<bf16>(n);
        }
        AllocCatScope cond(CAT_DIT_CONDITIONING);
        L.mod = gpu_alloc<float>(6 * DIT_DIM);
        L.cross_k = gpu_alloc<bf16>((size_t)512 * DIT_DIM);
        L.cross_v = gpu_alloc<bf16>((size_t)512 * DIT_DIM);
    }
    (void)stream;
}

// Model init part 2: allocate GPU layer slots (all resident in full mode, or resident + 2 stream
// slots in low-memory mode), and host-pinned storage for streamed layers.
inline void dit_prepare_layer_storage(DitModelWeights& m, const std::string& model_dir,
                                      size_t memory_budget_bytes, bool low_memory,
                                      cudaStream_t stream) {
    SafeTensors st;
    st.open(model_dir + "/transformer.safetensors");
    m.layer_bytes = layer_weight_offs().total;
    int slots = DIT_LAYERS;
    if (low_memory) {
        size_t cur = g_gpu_bytes;
        size_t reserve = (size_t)48 * 1024 * 1024; // conditioning temporary buffers
        size_t avail = (memory_budget_bytes > cur + reserve) ? (memory_budget_bytes - cur - reserve) : 0;
        slots = (int)(avail / m.layer_bytes);
        if (slots > DIT_LAYERS) slots = DIT_LAYERS;
        if (slots < 2) {
            throw std::runtime_error("memory budget too small: need room for two streaming slots (free " +
                                     std::to_string((double)avail / 1048576.0) + " MiB after non-layer allocations)");
        }
    }
    int resident, streamed;
    if (slots >= DIT_LAYERS) {
        resident = DIT_LAYERS;
        streamed = 0;
    } else {
        resident = slots - 2;
        streamed = DIT_LAYERS - resident;
    }
    m.low_memory = (streamed > 0);
    m.resident_layers = resident;
    m.streamed_layers = streamed;
    m.layer_host.assign(DIT_LAYERS, nullptr);

    {
        AllocCatScope lw(CAT_DIT_LAYER_WEIGHTS);
        for (int i = 0; i < resident; ++i) {
            uint8_t* buf = (uint8_t*)gpu_alloc<uint8_t>(m.layer_bytes);
            copy_layer_weights_from_st(st, i, buf, false, stream);
            bind_layer_weight_ptrs(m.layers[i], buf);
        }
    }
    if (streamed > 0) {
        for (int k = 0; k < streamed; ++k) {
            int li = resident + k;
            uint8_t* hb = nullptr;
            CUDA_CHECK(cudaHostAlloc((void**)&hb, m.layer_bytes, cudaHostAllocDefault));
            copy_layer_weights_from_st(st, li, hb, true, stream);
            m.layer_host[li] = hb;
        }
        m.host_pool = m.layer_host[resident];
        {
            AllocCatScope sl(CAT_DIT_STREAM_SLOTS);
            for (int s = 0; s < 2; ++s) m.stream_slot[s] = (bf16*)gpu_alloc<uint8_t>(m.layer_bytes);
        }
        CUDA_CHECK(cudaStreamCreateWithFlags(&m.copy_stream, cudaStreamNonBlocking));
        for (int s = 0; s < 2; ++s) {
            CUDA_CHECK(cudaEventCreateWithFlags(&m.ev_ready[s], cudaEventDisableTiming));
            CUDA_CHECK(cudaEventCreateWithFlags(&m.ev_slot_free[s], cudaEventDisableTiming));
        }
        CUDA_CHECK(cudaEventCreateWithFlags(&m.ev_step_start, cudaEventDisableTiming));
    }
    printf("[native] layer weights: %d resident GPU, %d streamed via host pinned (%.2f MiB/layer, %.2f GiB host pinned)\n",
           resident, streamed, m.layer_bytes / 1048576.0,
           (double)streamed * m.layer_bytes / 1073741824.0);
}

// Timestep sinusoidal embedding on host (matches diffusers Timesteps flip_sin_to_cos).
inline std::vector<float> make_timestep_embedding(float t, int dim) {
    int half = dim / 2;
    std::vector<float> out(dim);
    for (int i = 0; i < half; ++i) {
        float exponent = -logf(10000.f) * (float)i / (float)half;
        float e = expf(exponent) * t;
        out[i] = cosf(e);           // flip_sin_to_cos => [cos, sin]
        out[half + i] = sinf(e);
    }
    return out;
}

// Compute modulation [6][3072] FP32 from BF16 sst and timestep_proj.
__global__ void compute_mod_kernel(const bf16* sst, const bf16* tproj, float* mod, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    mod[i] = bf2f(sst[i]) + bf2f(tproj[i]);
}

__global__ void compute_out_mod_kernel(const bf16* sst2, const bf16* temb, bf16* out, int dim) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * dim) return;
    int c = i % dim;
    out[i] = f2bf(bf2f(sst2[i]) + bf2f(temb[c]));
}

// Conditioning + cross K/V precompute. Prompt tensor lives in `m.prompt`.
inline void dit_init_conditioning(DitModelWeights& m, const std::string& model_dir,
                                  cudaStream_t stream) {
    AllocCatScope tmpcat(CAT_MISC_TEMPS);
    SafeTensors st;
    st.open(model_dir + "/transformer.safetensors");
    // 1) Time embedding
    auto emb_f = make_timestep_embedding(1000.0f, 256);
    std::vector<bf16> emb_bf(256);
    for (int i = 0; i < 256; ++i) emb_bf[i] = f2bf(emb_f[i]);
    bf16* emb = gpu_alloc<bf16>(256);
    CUDA_CHECK(cudaMemcpy(emb, emb_bf.data(), 256 * 2, cudaMemcpyHostToDevice));
    bf16 *tmp = gpu_alloc<bf16>(DIT_DIM), *temb = gpu_alloc<bf16>(DIT_DIM);
    bf16* tproj = gpu_alloc<bf16>(6 * DIT_DIM);
    cutlass_gemm_bias(stream, emb, 1, 256, m.time_l1.W, m.time_l1.b, tmp, DIT_DIM);
    silu_inplace_kernel<<<4, 256, 0, stream>>>(tmp, DIT_DIM);
    cutlass_gemm_bias(stream, tmp, 1, DIT_DIM, m.time_l2.W, m.time_l2.b, temb, DIT_DIM);
    // time_proj input = silu(temb)
    bf16* tmp2 = gpu_alloc<bf16>(DIT_DIM);
    CUDA_CHECK(cudaMemcpyAsync(tmp2, temb, DIT_DIM * 2, cudaMemcpyDeviceToDevice, stream));
    silu_inplace_kernel<<<4, 256, 0, stream>>>(tmp2, DIT_DIM);
    cutlass_gemm_bias(stream, tmp2, 1, DIT_DIM, m.time_proj.W, m.time_proj.b, tproj, 6 * DIT_DIM);

    // 2) Text embedding
    bf16* enc = gpu_alloc<bf16>((size_t)512 * DIT_DIM);
    cutlass_gemm_bias(stream, m.prompt, 512, 4096, m.text_l1.W, m.text_l1.b, enc, DIT_DIM);
    gelu_tanh_inplace_kernel<<<128, 256, 0, stream>>>(enc, (size_t)512 * DIT_DIM);
    bf16* proj = gpu_alloc<bf16>((size_t)512 * DIT_DIM);
    cutlass_gemm_bias(stream, enc, 512, DIT_DIM, m.text_l2.W, m.text_l2.b, proj, DIT_DIM);

    // 3) Per-layer cross KV + modulation
    bf16 *ck_tmp = gpu_alloc<bf16>((size_t)512 * DIT_DIM);
    std::vector<bf16> sst_host;
    for (int i = 0; i < DIT_LAYERS; ++i) {
        DitLayerWeights& L = m.layers[i];
        std::string p = "blocks." + std::to_string(i) + ".";
        if (i >= m.resident_layers) {
            CUDA_CHECK(cudaMemcpyAsync(m.stream_slot[0], m.layer_host[i], m.layer_bytes,
                                       cudaMemcpyHostToDevice, stream));
            bind_layer_weight_ptrs(L, (uint8_t*)m.stream_slot[0]);
        }
        // cross K: linear + RMSNorm (BF16 weight) -> cross_k
        cutlass_gemm_bias(stream, proj, 512, DIT_DIM, L.ck.W, L.ck.b, ck_tmp, DIT_DIM);
        rmsnorm_plain_kernel<DIT_DIM, 256, false><<<512, 256, 0, stream>>>(ck_tmp, 512, L.cnorm_k, 1e-6f, L.cross_k);
        // cross V: linear
        cutlass_gemm_bias(stream, proj, 512, DIT_DIM, L.cv.W, L.cv.b, L.cross_v, DIT_DIM);
        // modulation
        const STInfo& in = st.info(p + "scale_shift_table");
        bf16* sst = gpu_alloc<bf16>(6 * DIT_DIM);
        CUDA_CHECK(cudaMemcpyAsync(sst, st.ptr(p + "scale_shift_table"), 6 * DIT_DIM * 2, cudaMemcpyHostToDevice, stream));
        compute_mod_kernel<<<(6 * DIT_DIM + 255) / 256, 256, 0, stream>>>(sst, tproj, L.mod, 6 * DIT_DIM);
        // free sst after stream sync later; keep list? Use one temp then reuse after sync.
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gpu_free(sst, 6 * DIT_DIM);
    }
    // 4) Output modulation: scale_shift_table [1,2,3072] + temb
    {
        AllocCatScope cond(CAT_DIT_CONDITIONING);
        bf16* sst2 = nullptr;
        { AllocCatScope tc(CAT_MISC_TEMPS); sst2 = gpu_alloc<bf16>(2 * DIT_DIM); }
        CUDA_CHECK(cudaMemcpyAsync(sst2, st.ptr("scale_shift_table"), 2 * DIT_DIM * 2, cudaMemcpyHostToDevice, stream));
        m.out_mod = gpu_alloc<bf16>(2 * DIT_DIM);
        compute_out_mod_kernel<<<(2 * DIT_DIM + 255) / 256, 256, 0, stream>>>(sst2, temb, m.out_mod, DIT_DIM);
        CUDA_CHECK(cudaStreamSynchronize(stream));
        gpu_free(sst2, 2 * DIT_DIM);
    }
    gpu_free(emb, 256); gpu_free(tmp, DIT_DIM); gpu_free(temb, DIT_DIM); gpu_free(tmp2, DIT_DIM);
    gpu_free(tproj, 6 * DIT_DIM); gpu_free(enc, (size_t)512 * DIT_DIM);
    gpu_free(proj, (size_t)512 * DIT_DIM); gpu_free(ck_tmp, (size_t)512 * DIT_DIM);
}

// RoPE table dump loader: spatial_cos_pair, spatial_sin_pair, temporal_cos, temporal_sin.
inline void load_dit_rope(DitModelWeights& m, const std::string& path) {
    AllocCatScope cond(CAT_DIT_CONDITIONING);
    std::vector<uint8_t> bytes = read_file_bytes(path);
    size_t need = (size_t)(1200 * 64 * 2 + 22 * 22 * 2) * 4;
    if (bytes.size() < need) throw std::runtime_error("rope_dit.bin too small");
    const float* p = (const float*)bytes.data();
    auto upload = [&](const float* src, size_t n) -> float* {
        float* d = gpu_alloc<float>(n);
        CUDA_CHECK(cudaMemcpy(d, src, n * 4, cudaMemcpyHostToDevice));
        return d;
    };
    m.spatial_cos_pair = upload(p, 1200 * 64); p += 1200 * 64;
    m.spatial_sin_pair = upload(p, 1200 * 64); p += 1200 * 64;
    m.temporal_cos = upload(p, 22 * 22); p += 22 * 22;
    m.temporal_sin = upload(p, 22 * 22);
}

// ---------------------------------------------------------------------------
// LQ4xProj persistent state and workspace
// ---------------------------------------------------------------------------
struct LqRunner {
    bf16* lr_buf = nullptr;    // [21][4800][768]
    bf16* lr_prev2 = nullptr;  // [2][4800][768]
    bf16* c1_buf = nullptr;    // [11][4800][2048]
    bf16* c1_prev2 = nullptr;  // [2][4800][2048]
    bf16* conv1_out = nullptr; // [4800][2048]
    bf16* conv2_out = nullptr; // [1200][3072]
    bf16* gather1 = nullptr;   // [4800][3072]
    bf16* gather2 = nullptr;   // [4800][8192]
    bf16* tokens_tmp = nullptr; // [7200][3072]
    bf16* tokens_out = nullptr; // [7200][3072]

    void init() {
        AllocCatScope cat(CAT_LQ_WORKSPACE);
        lr_buf = gpu_alloc<bf16>((size_t)21 * LAT_SPAN * 768);
        lr_prev2 = gpu_alloc<bf16>((size_t)2 * LAT_SPAN * 768);
        c1_buf = gpu_alloc<bf16>((size_t)11 * LAT_SPAN * 2048);
        c1_prev2 = gpu_alloc<bf16>((size_t)2 * LAT_SPAN * 2048);
        conv1_out = gpu_alloc<bf16>((size_t)LAT_SPAN * 2048);
        conv2_out = gpu_alloc<bf16>((size_t)TOK_SPAN * 3072);
        gather1 = gpu_alloc<bf16>((size_t)LAT_SPAN * 3072);
        gather2 = gpu_alloc<bf16>((size_t)LAT_SPAN * 8192);
        tokens_tmp = gpu_alloc<bf16>((size_t)6 * TOK_SPAN * 3072);
        tokens_out = gpu_alloc<bf16>((size_t)6 * TOK_SPAN * 3072);
    }

    // Returns tokens_out [T*1200][3072], fills lr_buf [block_frames][4800][768].
    void forward(const DitModelWeights& m, const uint8_t* raw_frames, int block_start,
                 int valid, int block_frames, bool prefix, cudaStream_t stream) {
        constexpr int T = LAT_SPAN;
        if (prefix) {
            int ntok = block_frames * T;
            resize_unshuffle_kernel<<<ntok, 256, 0, stream>>>(
                raw_frames, 0, block_frames, 0, block_frames,
                (float)IN_H / OUT_H, (float)IN_W / OUT_W, IN_H, IN_W, lr_buf);
            if (!g_dump_dir.empty()) {
                dump_gpu("lr_buf_0.bin", lr_buf, (size_t)5 * LAT_SPAN * 768 * 2);
            }
            const int c1_frames = 11;
            for (int t = 0; t < c1_frames; ++t) {
                int f0 = max(0, min(2 * t - 3, 20));
                int f1 = max(0, min(2 * t - 2, 20));
                int f2 = max(0, min(2 * t - 1, 20));
                int f3 = max(0, min(2 * t, 20));
                gather_temporal_kernel<<<512, 256, 0, stream>>>(
                    lr_buf, LAT_H, LAT_W, 768, T * 768, f0, f1, f2, f3, gather1);
                cutlass_conv3x3_bias(stream, gather1, LAT_H, LAT_W, 4 * 768,
                                     m.conv1_w, m.conv1_b, conv1_out, 2048, 1, 1);
                channel_rmsnorm_silu_kernel<2048><<<LAT_SPAN, 256, 0, stream>>>(
                    conv1_out, m.norm1_w, 1e-6f, c1_buf + (size_t)t * LAT_SPAN * 2048, LAT_SPAN);
            }
            const int c2_frames = 6;
            for (int o = 0; o < c2_frames; ++o) {
                int f0 = max(0, min(2 * o - 3, 10));
                int f1 = max(0, min(2 * o - 2, 10));
                int f2 = max(0, min(2 * o - 1, 10));
                int f3 = max(0, min(2 * o, 10));
                gather_temporal_kernel<<<512, 256, 0, stream>>>(
                    c1_buf, LAT_H, LAT_W, 2048, T * 2048, f0, f1, f2, f3, gather2);
                cutlass_conv3x3_bias(stream, gather2, LAT_H, LAT_W, 4 * 2048,
                                     m.conv2_w, m.conv2_b, conv2_out, 3072, 2, 1);
                channel_rmsnorm_silu_kernel<3072><<<TOK_SPAN, 256, 0, stream>>>(
                    conv2_out, m.norm2_w, 1e-6f,
                    tokens_tmp + (size_t)o * TOK_SPAN * 3072, TOK_SPAN);
            }
            CUDA_CHECK(cudaMemcpyAsync(c1_prev2, c1_buf + (size_t)9 * LAT_SPAN * 2048,
                                       2 * (size_t)LAT_SPAN * 2048 * 2, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(lr_prev2, lr_buf + (size_t)19 * LAT_SPAN * 768,
                                       2 * (size_t)LAT_SPAN * 768 * 2, cudaMemcpyDeviceToDevice, stream));
        } else {
            // lr_buf slots 0,1 = prev2; slots 2..9 = 8 new frames
            CUDA_CHECK(cudaMemcpyAsync(lr_buf, lr_prev2, 2 * (size_t)LAT_SPAN * 768 * 2,
                                       cudaMemcpyDeviceToDevice, stream));
            resize_unshuffle_kernel<<<8 * LAT_SPAN, 256, 0, stream>>>(
                raw_frames, block_start, valid, 2, 8,
                (float)IN_H / OUT_H, (float)IN_W / OUT_W, IN_H, IN_W, lr_buf);
            // c1_buf slots 0,1 = prev2; slots 2..5 = 4 new c1 frames
            CUDA_CHECK(cudaMemcpyAsync(c1_buf, c1_prev2, 2 * (size_t)LAT_SPAN * 2048 * 2,
                                       cudaMemcpyDeviceToDevice, stream));
            for (int t = 0; t < 4; ++t) {
                int f0 = 2 * t, f1 = 2 * t + 1, f2 = 2 * t + 2, f3 = 2 * t + 3;
                gather_temporal_kernel<<<512, 256, 0, stream>>>(
                    lr_buf, LAT_H, LAT_W, 768, T * 768, f0, f1, f2, f3, gather1);
                cutlass_conv3x3_bias(stream, gather1, LAT_H, LAT_W, 4 * 768,
                                     m.conv1_w, m.conv1_b, conv1_out, 2048, 1, 1);
                channel_rmsnorm_silu_kernel<2048><<<LAT_SPAN, 256, 0, stream>>>(
                    conv1_out, m.norm1_w, 1e-6f,
                    c1_buf + (size_t)(2 + t) * LAT_SPAN * 2048, LAT_SPAN);
            }
            for (int o = 0; o < 2; ++o) {
                int f0 = 2 * o, f1 = 2 * o + 1, f2 = 2 * o + 2, f3 = 2 * o + 3;
                gather_temporal_kernel<<<512, 256, 0, stream>>>(
                    c1_buf, LAT_H, LAT_W, 2048, T * 2048, f0, f1, f2, f3, gather2);
                cutlass_conv3x3_bias(stream, gather2, LAT_H, LAT_W, 4 * 2048,
                                     m.conv2_w, m.conv2_b, conv2_out, 3072, 2, 1);
                channel_rmsnorm_silu_kernel<3072><<<TOK_SPAN, 256, 0, stream>>>(
                    conv2_out, m.norm2_w, 1e-6f,
                    tokens_tmp + (size_t)o * TOK_SPAN * 3072, TOK_SPAN);
            }
            CUDA_CHECK(cudaMemcpyAsync(c1_prev2, c1_buf + (size_t)4 * LAT_SPAN * 2048,
                                       2 * (size_t)LAT_SPAN * 2048 * 2, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(lr_prev2, lr_buf + (size_t)8 * LAT_SPAN * 768,
                                       2 * (size_t)LAT_SPAN * 768 * 2, cudaMemcpyDeviceToDevice, stream));
        }
        int Tlat = prefix ? PREFIX_LATENT : BODY_LATENT;
        cutlass_gemm_bias(stream, tokens_tmp, Tlat * TOK_SPAN, DIT_DIM,
                          m.lq_out.W, m.lq_out.b, tokens_out, DIT_DIM);
        if (prefix || block_start == 21) {
            int tag = prefix ? 0 : 6;
            dump_gpu("lq_tokens_" + std::to_string(tag) + ".bin", tokens_out,
                     (size_t)Tlat * TOK_SPAN * DIT_DIM * 2);
        }
    }
};

// ---------------------------------------------------------------------------
// DiT workspace and step
// ---------------------------------------------------------------------------
struct DitWorkspace {
    bf16 *hidden, *tmp1, *tmp2, *tmp3, *tmp4, *tmp5, *tmp6;
    bf16* ffn;      // [7200][14336]
    bf16* aux;        // [7200][192]
    bf16* recycle_zero; // [6][48][4800]
    bf16* recycle_out;  // [2][48][4800]
    float* result;      // [6][48][4800]

    void init() {
        AllocCatScope cat(CAT_DIT_WORKSPACE);
        size_t m = (size_t)6 * TOK_SPAN;
        hidden = gpu_alloc<bf16>(m * DIT_DIM);
        tmp1 = gpu_alloc<bf16>(m * DIT_DIM);
        tmp2 = gpu_alloc<bf16>(m * DIT_DIM);
        tmp3 = gpu_alloc<bf16>(m * DIT_DIM);
        tmp4 = gpu_alloc<bf16>(m * DIT_DIM);
        tmp5 = gpu_alloc<bf16>(m * DIT_DIM);
        tmp6 = gpu_alloc<bf16>(m * DIT_DIM);
        ffn = gpu_alloc<bf16>(m * DIT_FFN);
        aux = gpu_alloc<bf16>(m * 192);
        recycle_zero = gpu_alloc<bf16>((size_t)6 * 48 * LAT_SPAN);
        recycle_out = gpu_alloc<bf16>((size_t)2 * 48 * LAT_SPAN);
        result = gpu_alloc<float>((size_t)6 * 48 * LAT_SPAN);
        CUDA_CHECK(cudaMemset(recycle_zero, 0, (size_t)6 * 48 * LAT_SPAN * 2));
    }
};

inline std::vector<int> retained_frames_list(const std::vector<int>& indices, int recent,
                                             bool use_anchor, int initial = 5, int stride = 6,
                                             int anchors = 2) {
    std::vector<int> keep;
    int n = (int)indices.size();
    if (recent > 0) {
        for (int i = max(0, n - recent); i < n; ++i) keep.push_back(indices[i]);
    }
    if (use_anchor) {
        std::vector<int> anch;
        for (int v : indices) if (v >= initial && (v - initial) % stride == 0) anch.push_back(v);
        int s = max(0, (int)anch.size() - anchors);
        for (int i = s; i < (int)anch.size(); ++i) keep.push_back(anch[i]);
    }
    std::sort(keep.begin(), keep.end());
    keep.erase(std::unique(keep.begin(), keep.end()), keep.end());
    std::vector<int> out;
    for (int v : indices) {
        if (std::binary_search(keep.begin(), keep.end(), v)) out.push_back(v);
    }
    return out;
}

struct DitSession {
    int latent_start = 0;
    void reset() { latent_start = 0; }
};

// Layer-weight streaming pipeline (low-memory mode). Two GPU slots are filled asynchronously
// from host-pinned per-layer BF16 buffers while the compute stream runs resident/previous layers.
inline void dit_stream_begin_step(DitModelWeights& m, cudaStream_t stream) {
    if (m.streamed_layers <= 0) return;
    CUDA_CHECK(cudaEventRecord(m.ev_step_start, stream));
    CUDA_CHECK(cudaStreamWaitEvent(m.copy_stream, m.ev_step_start, 0));
    int n0 = m.streamed_layers < 2 ? m.streamed_layers : 2;
    for (int k = 0; k < n0; ++k) {
        int li = m.resident_layers + k;
        CUDA_CHECK(cudaMemcpyAsync(m.stream_slot[k], m.layer_host[li], m.layer_bytes,
                                    cudaMemcpyHostToDevice, m.copy_stream));
        CUDA_CHECK(cudaEventRecord(m.ev_ready[k], m.copy_stream));
    }
}

inline void dit_stream_begin_layer(DitModelWeights& m, int li, cudaStream_t stream) {
    if (m.streamed_layers <= 0 || li < m.resident_layers) return;
    int k = li - m.resident_layers;
    int slot = k & 1;
    CUDA_CHECK(cudaStreamWaitEvent(stream, m.ev_ready[slot], 0));
    bind_layer_weight_ptrs(m.layers[li], (uint8_t*)m.stream_slot[slot]);
}

inline void dit_stream_end_layer(DitModelWeights& m, int li, cudaStream_t stream) {
    if (m.streamed_layers <= 0 || li < m.resident_layers) return;
    int k = li - m.resident_layers;
    int slot = k & 1;
    int nk = k + 2;
    if (nk >= m.streamed_layers) return;
    CUDA_CHECK(cudaEventRecord(m.ev_slot_free[slot], stream));
    CUDA_CHECK(cudaStreamWaitEvent(m.copy_stream, m.ev_slot_free[slot], 0));
    int nli = m.resident_layers + nk;
    CUDA_CHECK(cudaMemcpyAsync(m.stream_slot[slot], m.layer_host[nli], m.layer_bytes,
                                cudaMemcpyHostToDevice, m.copy_stream));
    CUDA_CHECK(cudaEventRecord(m.ev_ready[slot], m.copy_stream));
}

// One full DiT step: LQ tokens already computed; noise [T][48][60][80] FP32;
// recycle [T][48][60][80] BF16. Writes result FP32 [T][48][60][80], recycle_out [2][48][60][80] BF16.
inline void dit_step(DitModelWeights& m, DitWorkspace& w, LqRunner& lq, DitSession& sess,
                     const float* noise, const bf16* recycle, int T, cudaStream_t stream) {
    int M = T * TOK_SPAN;
    int start = sess.latent_start;
    int origin = max(0, start + T - 22);
    int qpos[6] = {0, 0, 0, 0, 0, 0};
    for (int i = 0; i < T; ++i) qpos[i] = start - origin + i;

    // Patch embedding noise & recycle, sr_proj, hidden init.
    im2col_patch_kernel<true><<<512, 256, 0, stream>>>(noise, T, w.aux);
    cutlass_gemm_bias(stream, w.aux, M, 192, m.patch_emb.W, m.patch_emb.b, w.tmp2, DIT_DIM);
    im2col_patch_kernel<false><<<512, 256, 0, stream>>>(recycle, T, w.aux);
    cutlass_gemm_bias(stream, w.aux, M, 192, m.patch_emb.W, m.patch_emb.b, w.tmp3, DIT_DIM);
    cutlass_gemm_bias(stream, w.tmp3, M, DIT_DIM, m.sr_proj.W, m.sr_proj.b, w.tmp4, DIT_DIM);
    hidden_init_kernel<<<512, 256, 0, stream>>>(w.tmp2, lq.tokens_out, w.tmp4, w.hidden, (size_t)M * DIT_DIM);
    if (start == 0 || start == 6) {
        std::string tag = std::to_string(start);
        dump_gpu("hidden_in_" + tag + ".bin", w.hidden, (size_t)M * DIT_DIM * 2);
    }

    dit_stream_begin_step(m, stream);
    for (int li = 0; li < DIT_LAYERS; ++li) {
        DitLayerWeights& L = m.layers[li];
        dit_stream_begin_layer(m, li, stream);
        const float* mod = L.mod;
        // 1) norm1 + modulation
        layernorm_dit_kernel<<<M, 256, 0, stream>>>(w.hidden, M, nullptr, nullptr,
                                                     mod, mod + DIT_DIM, nullptr, nullptr,
                                                     1e-6f, 0, w.tmp1);
        // QKV
        cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, L.q.W, L.q.b, w.tmp2, DIT_DIM);
        cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, L.k.W, L.k.b, w.tmp3, DIT_DIM);
        cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, L.v.W, L.v.b, w.tmp4, DIT_DIM);
        // RMSNorm + spatial RoPE for Q and K
        rmsnorm_spatial_rope_kernel<<<M, 256, 0, stream>>>(w.tmp2, M, L.norm_q,
            m.spatial_cos_pair, m.spatial_sin_pair, 1e-6f, w.tmp1); // q_rot
        rmsnorm_spatial_rope_kernel<<<M, 256, 0, stream>>>(w.tmp3, M, L.norm_k,
            m.spatial_cos_pair, m.spatial_sin_pair, 1e-6f, w.tmp5); // k_rot
        // Self-attention planes
        DitSelfAttnParams ap{};
        ap.q = w.tmp1; ap.out = w.tmp2; ap.tcos = m.temporal_cos; ap.tsin = m.temporal_sin;
        ap.T = T;
        for (int i = 0; i < 6; ++i) ap.qpos[i] = qpos[i];
        int np = 0;
        for (int f = 0; f < 64; ++f) {
            if (L.frame_to_slot[f] >= 0) {
                int slot = L.frame_to_slot[f];
                int pos = f - origin;
                if (pos < 0 || pos >= 22) throw std::runtime_error("KV frame outside RoPE window");
                ap.planes[np].k = L.cache_k + (size_t)slot * TOK_SPAN * DIT_DIM;
                ap.planes[np].v = L.cache_v + (size_t)slot * TOK_SPAN * DIT_DIM;
                ap.planes[np].pos = pos;
                ++np;
            }
        }
        for (int f = 0; f < T; ++f) {
            ap.planes[np].k = w.tmp5 + (size_t)f * TOK_SPAN * DIT_DIM;
            ap.planes[np].v = w.tmp4 + (size_t)f * TOK_SPAN * DIT_DIM;
            ap.planes[np].pos = qpos[f];
            ++np;
        }
        ap.nplanes = np;
        if (np > 12) throw std::runtime_error("too many attention planes");
        dim3 grid_self(40, T / 2, DIT_HEADS);
        dit_self_attn_kernel<<<grid_self, 128, 0, stream>>>(ap);
        // Commit new retained frames to KV cache
        {
            std::vector<int> cand;
            for (int f = 0; f < 64; ++f) if (L.frame_to_slot[f] >= 0) cand.push_back(f);
            for (int i = 0; i < T; ++i) cand.push_back(start + i);
            std::vector<int> selected = retained_frames_list(cand, L.recent, L.use_anchor != 0);
            std::vector<int> new_map(64, -1);
            std::vector<bool> slot_used(L.cap, false);
            for (int f : selected) {
                if (f < start && L.frame_to_slot[f] >= 0) {
                    new_map[f] = L.frame_to_slot[f];
                    slot_used[new_map[f]] = true;
                }
            }
            std::vector<int> free_slots;
            for (int s = 0; s < L.cap; ++s) if (!slot_used[s]) free_slots.push_back(s);
            int fi = 0;
            for (int f : selected) {
                if (f < start && L.frame_to_slot[f] >= 0) continue;
                int slot = free_slots[fi++];
                int offset = f - start;
                if (offset < 0) throw std::runtime_error("cache retention resurrection");
                size_t plane = (size_t)TOK_SPAN * DIT_DIM;
                CUDA_CHECK(cudaMemcpyAsync(L.cache_k + (size_t)slot * plane,
                                           w.tmp5 + (size_t)offset * plane, plane * 2,
                                           cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(L.cache_v + (size_t)slot * plane,
                                           w.tmp4 + (size_t)offset * plane, plane * 2,
                                           cudaMemcpyDeviceToDevice, stream));
                new_map[f] = slot;
            }
            for (int f = 0; f < 64; ++f) L.frame_to_slot[f] = new_map[f];
            L.next_frame = start + T;
        }
        // O projection + gated residual
        cutlass_gemm_bias(stream, w.tmp2, M, DIT_DIM, L.o.W, L.o.b, w.tmp6, DIT_DIM);
        residual_gate_kernel<<<512, 256, 0, stream>>>(w.hidden, w.tmp6, mod + 2 * DIT_DIM, M, DIT_DIM, true);

        // 2) Cross-attention
        layernorm_dit_kernel<<<M, 256, 0, stream>>>(w.hidden, M, L.norm2_w, L.norm2_b,
                                                     nullptr, nullptr, nullptr, nullptr,
                                                     1e-6f, 1, w.tmp1);
        cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, L.cq.W, L.cq.b, w.tmp2, DIT_DIM);
        rmsnorm_plain_kernel<DIT_DIM, 256, false><<<M, 256, 0, stream>>>(w.tmp2, M, L.cnorm_q, 1e-6f, w.tmp1);
        DitCrossAttnParams cp{w.tmp1, L.cross_k, L.cross_v, w.tmp2, M};
        dim3 grid_cross((M + 63) / 64, DIT_HEADS);
        dit_cross_attn_kernel<<<grid_cross, 128, 0, stream>>>(cp);
        cutlass_gemm_bias(stream, w.tmp2, M, DIT_DIM, L.co.W, L.co.b, w.tmp6, DIT_DIM);
        residual_gate_kernel<<<512, 256, 0, stream>>>(w.hidden, w.tmp6, nullptr, M, DIT_DIM, false);

        // 3) FFN
        layernorm_dit_kernel<<<M, 256, 0, stream>>>(w.hidden, M, nullptr, nullptr,
                                                     mod + 3 * DIT_DIM, mod + 4 * DIT_DIM,
                                                     nullptr, nullptr, 1e-6f, 0, w.tmp1);
        cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, L.ffn_up.W, L.ffn_up.b, w.ffn, DIT_FFN);
        gelu_tanh_inplace_kernel<<<1024, 256, 0, stream>>>(w.ffn, (size_t)M * DIT_FFN);
        cutlass_gemm_bias(stream, w.ffn, M, DIT_FFN, L.ffn_down.W, L.ffn_down.b, w.tmp6, DIT_DIM);
        residual_gate_kernel<<<512, 256, 0, stream>>>(w.hidden, w.tmp6, mod + 5 * DIT_DIM, M, DIT_DIM, true);
        if ((start == 0 || start == 6) && (li == 0 || li == 1 || li == 14 || li == 29)) {
            char buf[64];
            snprintf(buf, sizeof(buf), "hidden_l%02d_%d.bin", li, start);
            dump_gpu(buf, w.hidden, (size_t)M * DIT_DIM * 2);
        }
        dit_stream_end_layer(m, li, stream);
    }

    // Output norm + projection + noise subtraction
    layernorm_dit_kernel<<<M, 256, 0, stream>>>(w.hidden, M, nullptr, nullptr,
                                                 nullptr, nullptr, m.out_mod, m.out_mod + DIT_DIM,
                                                 1e-6f, 2, w.tmp1);
    cutlass_gemm_bias(stream, w.tmp1, M, DIT_DIM, m.proj_out.W, m.proj_out.b, w.aux, 192);
    proj_out_result_kernel<<<512, 256, 0, stream>>>(w.aux, noise, T, w.result, w.recycle_out);
    if (!g_dump_dir.empty()) {
        dump_gpu("latent_" + std::to_string(start) + ".bin", w.result,
                 (size_t)T * 48 * LAT_SPAN * 4);
    }
    sess.latent_start = start + T;
}
