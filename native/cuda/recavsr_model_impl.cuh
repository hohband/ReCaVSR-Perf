// ReCaVSR native CUDA executor: DiT / FlashDecoder step implementation.
#pragma once
#include "recavsr_model.cuh"
#include <cmath>
#include <map>
#ifdef NATIVE_DEBUG_LAUNCH
#define CKLAUNCH() CK_CUDA(cudaGetLastError())
#else
#define CKLAUNCH() do {} while (0)
#endif

// mod points at ONE layer's [6][3072] modulation table (layers are not contiguous in the package).
__global__ void one_plus_kernel2(const float* mod, float* ops, int layer, int layers) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 3072) return;
    ops[(long)layer * 3072 + i] = 1.f + mod[1 * 3072 + i];                 // 1+scale
    ops[(long)layers * 3072 + layer * 3072 + i] = 1.f + mod[4 * 3072 + i]; // 1+cscale
}
__global__ void bf16_to_f32_kernel(const bf16* x, float* y, long n) {
    long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 2;
    if (i + 1 < n) {
        uint32_t v = *reinterpret_cast<const uint32_t*>(x + i);
        y[i] = lo_f(v);
        y[i + 1] = hi_f(v);
    } else if (i < n) {
        y[i] = ldf(x + i);
    }
}

void RecavsrModel::init_ops() {
    for (int l = 0; l < layers; l++) {
        one_plus_kernel2<<<(3072 + 255) / 256, 256, 0, stream>>>(L[l].modulation, ops_dev, l, layers);
        CKLAUNCH();
    }
    nrm_ops_f32 = arena.alloc_n<float>(3072);
    nrm_shift_f32 = arena.alloc_n<float>(3072);
    c1n_f32 = arena.alloc_n<float>(2048);
    c2n_f32 = arena.alloc_n<float>(3072);
    bf16_to_f32_kernel<<<(3072 * 2 + 255) / 256, 256, 0, stream>>>(nrm_ops, nrm_ops_f32, 3072);
        CKLAUNCH();
    bf16_to_f32_kernel<<<(3072 * 2 + 255) / 256, 256, 0, stream>>>(nrm_shift, nrm_shift_f32, 3072);
        CKLAUNCH();
    bf16_to_f32_kernel<<<(2048 + 255) / 256, 256, 0, stream>>>(c1n, c1n_f32, 2048);
        CKLAUNCH();
    bf16_to_f32_kernel<<<(3072 + 255) / 256, 256, 0, stream>>>(c2n, c2n_f32, 3072);
        CKLAUNCH();
    d_krot = arena.alloc_n<bf16>(8L * 4800 * 128);
    CK_CUDA(cudaMemcpy(&fd_eps_host, fd_eps, 4, cudaMemcpyDeviceToHost));
    if (fabsf(fd_eps_host - 1e-5f) > 1e-9f) { fprintf(stderr, "unexpected fd eps %g\n", fd_eps_host); exit(2); }
}

static inline int cdiv(long a, long b) { return (int)((a + b - 1) / b); }

template <int D>
static void attention_launch(AttParams<D>& ap, dim3 grid, int smem_bytes, cudaStream_t stream) {
    constexpr float LOG2E = 1.4426950408889634f;
    if constexpr (D == 128) {
        // DiT self attention (raster, full width, shifted window, temporal RoPE on K)
        auto k = local_attention_kernel<128, false, true, true, true, 0>;
        static int cfg = 0;
        if (!cfg) { int d = 0, o = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&o, cudaDevAttrMaxSharedMemoryPerBlockOptin, d); cudaFuncAttributes a{}; cudaFuncGetAttributes(&a, k); CK_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, o - (int)a.sharedSizeBytes)); cfg = 1; }
        k<<<grid, 256, smem_bytes, stream>>>(ap);
        CKLAUNCH();
    } else {
        auto k = local_attention_kernel<64, true, false, false, false, 16>;
        static int cfg = 0;
        if (!cfg) { int d = 0, o = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&o, cudaDevAttrMaxSharedMemoryPerBlockOptin, d); cudaFuncAttributes a{}; cudaFuncGetAttributes(&a, k); CK_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, o - (int)a.sharedSizeBytes)); cfg = 1; }
        k<<<grid, 256, smem_bytes, stream>>>(ap);
        CKLAUNCH();
    }
}

// Cross attention: same kernel, no RoPE, all keys visible (WH=QH, WW=KW).
static void cross_attention_launch(AttParams<128>& ap, int T, cudaStream_t stream) {
    auto k = local_attention_kernel<128, false, true, true, false, 0>;
    static int cfg = 0;
    if (!cfg) { int d = 0, o = 0; cudaGetDevice(&d); cudaDeviceGetAttribute(&o, cudaDevAttrMaxSharedMemoryPerBlockOptin, d); cudaFuncAttributes a{}; cudaFuncGetAttributes(&a, k); CK_CUDA(cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, o - (int)a.sharedSizeBytes)); cfg = 1; }
    k<<<dim3(cdiv(T, 128), 1, 24), 256, (128 * 128 + 2 * 64 * 128) * 2, stream>>>(ap);
        CKLAUNCH();
}

void RecavsrModel::dit_step(int step, const float* lq_f32, int t_rgb, PhaseTimer& pt) {
    const int T2 = (step == 0) ? 6 : 2;
    const long T = (long)T2 * 1200;
    const int seen1 = (step == 0) ? 0 : 21 + 8 * (step - 1);
    const int hist1 = std::min(3, seen1);
    const int comb_start = seen1 - hist1;
    const size_t FRAME = 960L * 1280;  // one channel-frame of LQ (channel-major host layout [3][T][H][W])
    // lq_comb is [3][24][960][1280]: channel c, frame slot b = hist1 + t; the host block is [3][T][H][W].
    for (int c = 0; c < 3; c++) {
        if (hist1)
            CK_CUDA(cudaMemcpyAsync(lq_comb + (long)c * 24 * FRAME, lq_hist + (long)c * 3 * FRAME,
                                    (size_t)hist1 * FRAME * 2, cudaMemcpyDeviceToDevice, stream));
        for (int t = 0; t < t_rgb; t++) {
            f32_to_bf16_kernel<<<cdiv((long)FRAME, 512), 256, 0, stream>>>(
                lq_f32 + ((long)c * t_rgb + t) * FRAME, lq_comb, ((long)c * 24 + hist1 + t) * FRAME, (long)FRAME);
            CKLAUNCH();
        }
    }
    // save RGB history for the next step (last 3 frames of this block), per channel
    for (int c = 0; c < 3; c++)
        for (int j = 0; j < 3; j++)
            CK_CUDA(cudaMemcpyAsync(lq_hist + ((long)c * 3 + j) * FRAME, lq_comb + ((long)c * 24 + hist1 + t_rgb - 3 + j) * FRAME,
                                    (size_t)FRAME * 2, cudaMemcpyDeviceToDevice, stream));
    // conv1
    const int next_end1 = ((seen1 + 1) / 2) * 2;
    const int last_in1 = seen1 + t_rgb - 1;
    const int last_end1 = (last_in1 / 2) * 2;
    const int t_first1 = next_end1 / 2;
    const int T1 = 1 + (last_end1 - next_end1) / 2;
    const int seen2 = t_first1;
    const int hist2 = std::min(3, seen2);
    const int c1_start = seen2 - hist2;
    bf16* c1_new = c1_comb + (long)hist2 * 4800 * 2048;
    if (hist2)
        CK_CUDA(cudaMemcpyAsync(c1_comb, c1_hist, (size_t)hist2 * 4800 * 2048 * 2, cudaMemcpyDeviceToDevice, stream));
    {
        const int CH1 = 2048;
        for (int r0 = 0; r0 < T1 * 4800; r0 += CH1) {
            int rows = std::min(CH1, T1 * 4800 - r0);
            im2col_conv1_kernel<<<rows, 256, 0, stream>>>(lq_comb, comb_start, t_first1, 960, 1280, r0, im2col);
        CKLAUNCH();
            GemmParams gp{c1_new + (long)r0 * 2048, rows, 2048, 27648, 0, 0, 0, c1b, nullptr, nullptr, nullptr};
            gemm<Epilogue::Bias>(im2col, c1w, gp, stream);
        }
        D(("dit" + std::to_string(step) + "_conv1").c_str(), c1_new, (long)T1 * 4800 * 2048);
        rmsnorm_f32w_kernel<true><<<T1 * 4800, 128, 0, stream>>>(c1_new, c1n_f32, c1_new, 2048, 1e-6f);
        CKLAUNCH();
        D(("dit" + std::to_string(step) + "_act1").c_str(), c1_new, (long)T1 * 4800 * 2048);
    }
    CK_CUDA(cudaMemcpyAsync(c1_hist, c1_new + (long)(T1 - 3) * 4800 * 2048, (size_t)3 * 4800 * 2048 * 2,
                            cudaMemcpyDeviceToDevice, stream));
    // conv2 -> norm3 buffer -> norm+silu -> out_proj -> lq_tok
    {
        const int next_end2 = ((seen2 + 1) / 2) * 2;
        const int last_in2 = seen2 + T1 - 1;
        const int last_end2 = (last_in2 / 2) * 2;
        const int t_first2 = next_end2 / 2;
        const int T2c = 1 + (last_end2 - next_end2) / 2;
        if (T2c != T2) { fprintf(stderr, "conv2 frame count mismatch %d vs %d\n", T2c, T2); exit(3); }
        const int CH2 = 512;
        for (int r0 = 0; r0 < T2 * 1200; r0 += CH2) {
            int rows = std::min(CH2, T2 * 1200 - r0);
            im2col_conv2_kernel<<<rows, 256, 0, stream>>>(c1_comb, c1_start, t_first2, r0, im2col);
        CKLAUNCH();
            GemmParams gp{norm3 + (long)r0 * 3072, rows, 3072, 73728, 0, 0, 0, c2b, nullptr, nullptr, nullptr};
            gemm<Epilogue::Bias>(im2col, c2w, gp, stream);
        }
    }
    D(("dit" + std::to_string(step) + "_conv2").c_str(), norm3, T * 3072);
    rmsnorm_f32w_kernel<true><<<T, 128, 0, stream>>>(norm3, c2n_f32, norm3, 3072, 1e-6f);
        CKLAUNCH();
    D(("dit" + std::to_string(step) + "_act2").c_str(), norm3, T * 3072);
    {
        GemmParams gp{lq_tok, (int)T, 3072, 3072, 0, 0, 0, b_outp, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(norm3, w_outp, gp, stream);
    }
    pt.mark(stream);  // lq_proj done
    D("dit" + std::to_string(step) + "_lq_proj", lq_tok, T * 3072);
    // patch embeddings
    {
        long n = T * 192;
        im2col_patch_kernel<<<cdiv(n, 512), 256, 0, stream>>>(noise[step], pe_noise, T2, n);
        CKLAUNCH();
        im2col_patch_bf16_kernel<<<cdiv(n, 512), 256, 0, stream>>>(recycle, pe_recycle, T2, n);
        CKLAUNCH();
        GemmParams g1{h_, (int)T, 3072, 192, 0, 0, 0, b_pe, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(pe_noise, w_pe, g1, stream);
        GemmParams g2{nbuf, (int)T, 3072, 192, 0, 0, 0, b_pe, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(pe_recycle, w_pe, g2, stream);
        GemmParams g3{h2_, (int)T, 3072, 3072, 0, 0, 0, b_sr, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(nbuf, w_sr, g3, stream);
        long n2 = T * 3072;
        add_bf16_kernel<<<cdiv(n2, 512), 256, 0, stream>>>(h_, lq_tok, h_, n2);
        CKLAUNCH();
        add_bf16_kernel<<<cdiv(n2, 512), 256, 0, stream>>>(h_, h2_, h_, n2);
        CKLAUNCH();
    }
    D("dit" + std::to_string(step) + "_hidden0", h_, T * 3072);
    pt.mark(stream);  // embeddings done
    const int start = (step == 0) ? 0 : 6 + 2 * (step - 1);
    int qpos[6];
    for (int j = 0; j < T2; j++) qpos[j] = start + j;
    CK_CUDA(cudaMemcpyAsync(qpos_dev, qpos, sizeof(int) * T2, cudaMemcpyHostToDevice, stream));
    const float scale_log2e = 1.4426950408889634f / sqrtf(128.f);
    for (int l = 0; l < layers; l++) {
        if (l >= resident_layers) { ensure_layer(l); bind_layer(l, (l - resident_layers) & 1); }
        const LayerW& w = L[l];
        layernorm_mod_kernel<<<T, 256, 0, stream>>>(h_, ops_dev + (long)l * 3072, w.modulation, nbuf, 3072);
        CKLAUNCH();
        {
            GemmParams gp{qkv, (int)T, 9216, 3072, 0, 0, 0, w.bqkv, nullptr, nullptr, nullptr};
            gemm<Epilogue::Bias>(nbuf, w.wqkv, gp, stream);
        }
        rmsnorm_rope_kernel<true, true><<<T, 128, 0, stream>>>(qkv, 9216, w.nq, sp_cos, sp_sin, t_cos, t_sin, qpos_dev, q_rot, 3072, 22, 1200);
        CKLAUNCH();
        rmsnorm_rope_kernel<true, false><<<T, 128, 0, stream>>>(qkv + 3072, 9216, w.nk, sp_cos, sp_sin, t_cos, t_sin, qpos_dev, k_rot, 3072, 22, 1200);
        CKLAUNCH();
        {
            long n = T * 3072;
            copy_strided_rows_kernel<<<cdiv(n, 2048), 256, 0, stream>>>(qkv + 6144, 9216, v_cur, T, 3072);
            CKLAUNCH();
        }
        if (l == 0 || l == 1 || l == 9 || l == 14) {
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm1", nbuf, T * 3072);
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_qkv", qkv, T * 9216);
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_q_rot", q_rot, T * 3072);
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_k_rot", k_rot, T * 3072);
        }
        // self attention
        {
            AttParams<128> ap{};
            ap.q = q_rot;
            ap.out = attn;
            ap.q_tok_stride = 3072;
            ap.q_head_stride = 128;
            ap.HQ = 24;
            ap.HK = 24;
            ap.key_stride = 3072;
            ap.kv_head_stride = 128;
            ap.QH = TH; ap.QW = TW; ap.KH = TH; ap.KW = TW; ap.WH = WH; ap.WW = WW;
            ap.T = (int)T;
            ap.scale_log2e = scale_log2e;
            ap.TD = 22;
            ap.t_cos = t_cos;
            ap.t_sin = t_sin;
            int n = 0;
            for (const PlaneRef& pr : sched.planes[step][l]) {
                if (pr.cur) {
                    ap.k[n] = k_rot + pr.k_off;
                    ap.v[n] = v_cur + pr.v_off;
                } else {
                    ap.k[n] = kv_k[l] + pr.k_off;
                    ap.v[n] = kv_v[l] + pr.v_off;
                }
                ap.tpos[n] = pr.tpos;
                n++;
            }
            ap.n_planes = n;
            attention_launch<128>(ap, dim3(cdiv(T, 128), 1, 24), (128 * 128 + 2 * 64 * 128) * 2, stream);
        }
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_attn_out", attn, T * 3072);
        {
            GemmParams gp{h2_, (int)T, 3072, 3072, 0, 0, 0, w.b_out1, nullptr, h_, w.modulation + 2 * 3072};
            gemm<Epilogue::GateResidual>(attn, w.w_out1, gp, stream);
        }
        std::swap(h_, h2_);
        if (l == 0 || l == 1 || l == 9 || l == 14) {
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_h1", h_, T * 3072);
        }
        layernorm_affine_kernel<<<T, 256, 0, stream>>>(h_, w.norm2_w, w.norm2_b, nbuf, 3072);
        CKLAUNCH();
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm2", nbuf, T * 3072);
        {
            GemmParams gp{cross_q, (int)T, 3072, 3072, 0, 0, 0, w.bq2, nullptr, nullptr, nullptr};
            gemm<Epilogue::Bias>(nbuf, w.wq2, gp, stream);
        }
        rmsnorm_rope_kernel<false, false><<<T, 128, 0, stream>>>(cross_q, 3072, w.nq2, sp_cos, sp_sin, t_cos, t_sin, qpos_dev, cross_q, 3072, 22, 1200);
        CKLAUNCH();
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_cross_q", cross_q, T * 3072);
        {
            AttParams<128> ap{};
            ap.q = cross_q;
            ap.out = cross_attn;
            ap.q_tok_stride = 3072;
            ap.q_head_stride = 128;
            ap.HQ = 24;
            ap.HK = 24;
            ap.key_stride = 3072;  // cross_k/cross_v are packed [512 tokens][24 heads][128]
            ap.kv_head_stride = 128;
            ap.QH = (int)T; ap.QW = 1; ap.KH = 1; ap.KW = 512; ap.WH = (int)T; ap.WW = 512;
            ap.T = (int)T;
            ap.scale_log2e = scale_log2e;
            ap.TD = 0;
            ap.n_planes = 1;
            ap.k[0] = w.cross_k;
            ap.v[0] = w.cross_v;
            ap.tpos[0] = 0;
            cross_attention_launch(ap, (int)T, stream);
        }
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_cross_attn", cross_attn, T * 3072);
        {
            GemmParams gp{h2_, (int)T, 3072, 3072, 0, 0, 0, w.b_out2, nullptr, h_, nullptr};
            gemm<Epilogue::Residual>(cross_attn, w.w_out2, gp, stream);
        }
        std::swap(h_, h2_);
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_h2", h_, T * 3072);
        layernorm_mod_kernel<<<T, 256, 0, stream>>>(h_, ops_dev + (long)layers * 3072 + (long)l * 3072, w.modulation + 3 * 3072, norm3, 3072);
        CKLAUNCH();
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_norm3", norm3, T * 3072);
        {
            GemmParams gp{ff1, (int)T, 14336, 3072, 0, 0, 0, w.bff1, nullptr, nullptr, nullptr};
            gemm<Epilogue::Gelu>(norm3, w.wff1, gp, stream);
        }
        if (l == 0 || l == 1 || l == 9 || l == 14) D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_ffn1_act", ff1, T * 14336L);
        {
            GemmParams gp{h2_, (int)T, 3072, 14336, 0, 0, 0, w.bff2, nullptr, h_, w.modulation + 5 * 3072};
            gemm<Epilogue::GateResidual>(ff1, w.wff2, gp, stream);
        }
        std::swap(h_, h2_);
        release_layer(l);  // all kernels of this layer are enqueued; the ring slot may be refilled
        if (l == 0 || l == 9 || l == 14 || l == 1 || l == 29)
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_out_hidden", h_, T * 3072);
        if (l == 0 || l == 1 || l == 9 || l == 14) {
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_k", k_rot, T * 3072);
            D("dit" + std::to_string(step) + "_block" + std::to_string(l) + "_v", v_cur, T * 3072);
        }
        for (auto& c : sched.commits[step][l]) {
            long src = (long)c.first * 1200 * 3072;   // plane within the contiguous k_rot / v_cur buffers
            long dst = (long)c.second * 1200 * 3072;
            CK_CUDA(cudaMemcpyAsync(kv_k[l] + dst, k_rot + src, (size_t)1200 * 3072 * 2, cudaMemcpyDeviceToDevice, stream));
            CK_CUDA(cudaMemcpyAsync(kv_v[l] + dst, v_cur + src, (size_t)1200 * 3072 * 2, cudaMemcpyDeviceToDevice, stream));
        }
    }
    pt.mark(stream);  // blocks done
    D("dit" + std::to_string(step) + "_hidden_final", h_, T * 3072);
    layernorm_mod_kernel<<<T, 256, 0, stream>>>(h_, nrm_ops_f32, nrm_shift_f32, nbuf, 3072);
        CKLAUNCH();
    D("dit" + std::to_string(step) + "_norm_mod", nbuf, T * 3072);  // LN(hidden)*(1+scale)+shift (torch ref "norm_out" is the plain LN)
    {
        GemmParams gp{pred, (int)T, 192, 3072, 0, 0, 0, b_proj, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(nbuf, w_proj, gp, stream);
    }
    D("dit" + std::to_string(step) + "_prediction", pred, T * 192);
    D("dit" + std::to_string(step) + "_noise", noise[step], 48L * T2 * 4800, false);
    {
        long n = 48L * T2 * 4800;
        unpatchify_result_kernel<<<cdiv(n, 256), 256, 0, stream>>>(pred, noise[step], result, recycle, T2);
        CKLAUNCH();
    }
    pt.mark(stream);  // output done
    D("dit" + std::to_string(step) + "_recycle", recycle, 48L * 6 * 4800, false);
    D("dit" + std::to_string(step) + "_result", result, 48L * T2 * 4800, false);
}

void RecavsrModel::fd_block(const FdStackW& st, int i, bf16*& h, bf16* h_scratch, int rows, int qf,
                            int prev_frames, int max_planes, bf16* kcache, bf16* vcache, bf16* krot,
                            float eps) {
    const FdBlockW& w = st.blk[i];
    const int nf = prev_frames + qf;
    const int cache_first = std::max(0, prev_frames - (max_planes - qf));
    const int n_planes = nf - cache_first;
    const std::string dbg_pfx = "dec" + std::to_string(prev_frames / qf) + "_" + (max_planes == 2 ? "bb" : "rf") + std::to_string(i) + "_";
    // validation dumps for the decoder blocks that also have PyTorch references (steps 0, 1, 4; blocks bb0/bb11/rf0/rf1)
    const bool dbg = dumper && dumper->enabled && (prev_frames / qf < 2 || prev_frames / qf == 4) && (max_planes == 2 ? (i == 0 || i == 11) : (i == 0 || i == 1));
    rmsnorm_f32w_kernel<false><<<rows, 128, 0, stream>>>(h, w.att_norm, d_n, 512, eps);
        CKLAUNCH();
    if (dbg) D(dbg_pfx + "normed", d_n, (long)rows * 512);
    {
        GemmParams gp{d_qkv, rows, 768, 512, 0, 0, 0, w.bqkv, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_n, w.wqkv, gp, stream);
    }
    if (dbg) D(dbg_pfx + "qkv", d_qkv, (long)rows * 768);
    const int tokpf = 4800;
    for (int j = 0; j < qf; j++) {
        int frame = prev_frames + j;
        int slot = frame % max_planes;
        bf16* kp = kcache + (long)slot * tokpf * 128;
        bf16* vp = vcache + (long)slot * tokpf * 128;
        const bf16* qkv_j = d_qkv + (long)j * tokpf * 768;
        rmsnorm64_strided_kernel<<<tokpf * 2, 64, 0, stream>>>(qkv_j, 768, 512, w.k_norm, kp, eps);
        CKLAUNCH();
        rmsnorm64_strided_kernel<<<tokpf * 2, 64, 0, stream>>>(qkv_j, 768, 640, w.v_norm, vp, eps);
        CKLAUNCH();
    }
    if (dbg) { D(dbg_pfx + "kcache", kcache, (long)max_planes * tokpf * 128); D(dbg_pfx + "vcache", vcache, (long)max_planes * tokpf * 128); }
    // Q rope
    copy_rows_kernel<<<cdiv((long)rows * 64, 256), 256, 0, stream>>>(d_qkv, 768, 0, d_qrot, 64);
        CKLAUNCH();
    rope3d_kernel<<<rows, 256, 0, stream>>>(d_qrot, st.cos_t, st.sin_t, st.cos_h, st.sin_h, st.cos_w, st.sin_w, 8, LAT_W, tokpf, prev_frames - cache_first);
        CKLAUNCH();
    if (dbg) D(dbg_pfx + "qrot", d_qrot, (long)rows * 512);
    // K rope for all visible planes (positions relative to the cache start)
    for (int p = cache_first; p < nf; p++) {
        int slot = p % max_planes;
        bf16* src = kcache + (long)slot * tokpf * 128;
        bf16* dst = krot + (long)(p - cache_first) * tokpf * 128;
        CK_CUDA(cudaMemcpyAsync(dst, src, (size_t)tokpf * 128 * 2, cudaMemcpyDeviceToDevice, stream));
        rope3d_kernel<<<tokpf, 256, 0, stream>>>(dst, st.cos_t, st.sin_t, st.cos_h, st.sin_h, st.cos_w, st.sin_w, 2, LAT_W, tokpf, p - cache_first);
        CKLAUNCH();
    }
    {
        AttParams<64> ap{};
        ap.q = d_qrot;
        ap.out = d_attn;
        ap.q_tok_stride = 512;
        ap.q_head_stride = 64;
        ap.HQ = 8;
        ap.HK = 2;
        ap.key_stride = 128;
        ap.kv_head_stride = 64;
        ap.QH = LAT_H; ap.QW = LAT_W; ap.KH = LAT_H; ap.KW = LAT_W; ap.WH = 24; ap.WW = 24;
        ap.T = rows;
        ap.scale_log2e = 1.4426950408889634f / sqrtf(64.f);
        ap.TD = 0;
        ap.n_planes = n_planes;
        for (int p = cache_first; p < nf; p++) {
            int slot = p % max_planes;
            ap.k[p - cache_first] = krot + (long)(p - cache_first) * tokpf * 128;
            ap.v[p - cache_first] = vcache + (long)slot * tokpf * 128;
            ap.tpos[p - cache_first] = 0;
        }
        if (dbg) D(dbg_pfx + "krot", krot, (long)n_planes * tokpf * 128);
        attention_launch<64>(ap, dim3(cdiv(LAT_W, 16), cdiv(LAT_H, 8), qf * 8), (128 * 64 + 2 * 64 * 64) * 2, stream);
    }
    if (dbg) D(dbg_pfx + "attn", d_attn, (long)rows * 512);
    {
        GemmParams gp{h_scratch, rows, 512, 512, 0, 0, 0, w.b_out, nullptr, h, nullptr};
        gemm<Epilogue::Residual>(d_attn, w.w_out, gp, stream);
    }
    std::swap(h, h_scratch);
    if (dbg) D(dbg_pfx + "attnproj", h, (long)rows * 512);
    rmsnorm_f32w_kernel<false><<<rows, 128, 0, stream>>>(h, w.ffn_norm, d_n, 512, eps);
        CKLAUNCH();
    {
        GemmParams gp{d_gateup, rows, 4096, 512, 0, 0, 0, w.b_gu, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_n, w.w_gu, gp, stream);
    }
    swiglu_kernel<<<rows, 256, 0, stream>>>(d_gateup, d_ff, 2048);
        CKLAUNCH();
    {
        GemmParams gp{h_scratch, rows, 512, 2048, 0, 0, 0, w.b_down, nullptr, h, nullptr};
        gemm<Epilogue::Residual>(d_ff, w.w_down, gp, stream);
    }
    std::swap(h, h_scratch);
}

void RecavsrModel::decode_step(int dec_step, int lat_T2, int lat_index, int lr_frame0_comb,
                               int frames_out, uint8_t* host_out) {
    const bool first = dec_step == 0;
    const int take = first ? 1 : 4;
    const float eps_v = fd_eps_host;
    latent_norm_kernel<<<cdiv(4800L * 48, 256), 256, 0, stream>>>(result, lat_T2, lat_index, fd_mean, fd_std, d_lat);
        CKLAUNCH();
    if ((dec_step < 2 || dec_step == 4)) D("dec" + std::to_string(dec_step) + "_lat", d_lat, 4800L * 48);
    {
        GemmParams gp{d_h, 4800, 512, 48, 0, 0, 0, fd_blp, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_lat, fd_wlp, gp, stream);
    }
    if ((dec_step < 2 || dec_step == 4)) D("dec" + std::to_string(dec_step) + "_latproj", d_h, 4800L * 512);
    {
        long total = (long)take * 4800 * 96;
        lr_pack_stem_kernel<<<cdiv(total, 256), 256, 0, stream>>>(lq_comb, lr_frame0_comb, take, d_packed);
        CKLAUNCH();
        if ((dec_step < 2 || dec_step == 4)) D("dec" + std::to_string(dec_step) + "_lr_packed", d_packed, take * 4800L * 768);
        GemmParams gp{d_feat, take * 4800, 48, 768, 0, 0, 0, fd_bstem, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_packed, fd_wstem, gp, stream);
    }
    if ((dec_step < 2 || dec_step == 4)) D("dec" + std::to_string(dec_step) + "_lr_features", d_feat, take * 4800L * 48);
    if (first) {
        for (int j = 0; j < 4; j++)
            CK_CUDA(cudaMemcpyAsync(d_feat4 + (long)j * 4800 * 48, d_feat, (size_t)4800 * 48 * 2, cudaMemcpyDeviceToDevice, stream));
    } else {
        CK_CUDA(cudaMemcpyAsync(d_feat4, d_feat, (size_t)4 * 4800 * 48 * 2, cudaMemcpyDeviceToDevice, stream));
    }
    group_early_kernel<<<cdiv(4800L * 24, 256), 256, 0, stream>>>(d_feat4, 1, d_grouped);
        CKLAUNCH();
    {
        GemmParams gp{d_early, 4800, 512, 192, 0, 0, 0, nullptr, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_grouped, fd_wearly, gp, stream);
        GemmParams gp2{d_late, 4 * 4800, 512, 48, 0, 0, 0, nullptr, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_feat4, fd_wlate, gp2, stream);
    }
    if (dec_step < 2 || dec_step == 4) { D("dec" + std::to_string(dec_step) + "_lr_early", d_early, 4800L * 512); D("dec" + std::to_string(dec_step) + "_lr_late", d_late, 4L * 4800 * 512); D("dec" + std::to_string(dec_step) + "_grouped", d_grouped, 4800L * 192); }
    add_bf16_kernel<<<cdiv(4800L * 512, 512), 256, 0, stream>>>(d_h, d_early, d_h, 4800L * 512);
        CKLAUNCH();
    D("dec" + std::to_string(dec_step) + "_h0", d_h, 4800L * 512);
    // backbone
    bf16* h = d_h;
    bf16* hs = d_h2;
    for (int i = 0; i < backbone.depth; i++) {
        fd_block(backbone, i, h, hs, 4800, 1, dec_step, 2, bb_k[i], bb_v[i], d_krot, eps_v);
        if (i == 0 || i == 11) D("dec" + std::to_string(dec_step) + "_bb" + std::to_string(i) + "_out", h, 4800L * 512);
    }
    {
        GemmParams gp{d_tp, 4800, 2048, 512, 0, 0, 0, fd_btp, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(h, fd_wtp, gp, stream);
    }
    tp_permute_add_kernel<<<cdiv(4L * 4800 * 64, 256), 256, 0, stream>>>(d_tp, d_late, d_tpout);
        CKLAUNCH();
    // refinement
    bf16* h2p = d_tpout;
    bf16* hs2 = d_h;  // scratch (19200 rows needed) -> d_h is only 4*4800 rows = 19200 OK
    for (int i = 0; i < refinement.depth; i++) {
        fd_block(refinement, i, h2p, hs2, 4 * 4800, 4, dec_step * 4, 8, rf_k[i], rf_v[i], d_krot, eps_v);
        if (i == 0 || i == 1) D("dec" + std::to_string(dec_step) + "_rf" + std::to_string(i) + "_out", h2p, 4L * 4800 * 512);
    }
    {
        GemmParams gp{d_sp0, 4 * 4800, 2048, 512, 0, 0, 0, fd_bsp0, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(h2p, fd_wsp0, gp, stream);
    }
    silu_rows_kernel<<<4 * 4800, 256, 0, stream>>>(d_sp0, d_sp1, 2048);
        CKLAUNCH();
    {
        GemmParams gp{d_sp2, 4 * 4800, 768, 2048, 0, 0, 0, fd_bsp2, nullptr, nullptr, nullptr};
        gemm<Epilogue::Bias>(d_sp1, fd_wsp2, gp, stream);
    }
    const int f0 = first ? 3 : 0;
    for (int f = 0; f < frames_out; f++)
        pixel_shuffle_kernel<<<cdiv(960L * 1280, 256), 256, 0, stream>>>(d_sp2, f0 + f, d_rgb + (long)f * 960 * 1280 * 3);
        CKLAUNCH();
    CK_CUDA(cudaMemcpyAsync(host_out, d_rgb, (size_t)frames_out * 960 * 1280 * 3, cudaMemcpyDeviceToHost, stream));
    {
    }
}
