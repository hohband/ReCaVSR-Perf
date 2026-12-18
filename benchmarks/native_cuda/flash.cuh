// FlashDecoder-S native weights, workspace, and streaming decode step.
#pragma once
#include "native_common.cuh"
#include "kernels.cuh"
#include "cutlass_ops.cuh"
#include "attn.cuh"

struct FlashLayer {
    const float* attn_norm_w = nullptr;
    const float* ff_norm_w = nullptr;
    const float* k_norm_w = nullptr;
    const float* v_norm_w = nullptr;
    Mat q, k, v, o;
    Mat gate, up, down;
    bf16* cache_k = nullptr;
    bf16* cache_v = nullptr;
    int frames_max = 0;
};

struct FlashModelWeights {
    const bf16 *lr_stem_w = nullptr, *lr_stem_b = nullptr;
    const bf16 *lr_early_w = nullptr, *lr_late_w = nullptr;
    Mat latent_proj, temporal_proj, spatial1, spatial2;
    bf16* mean_bf = nullptr;
    bf16* std_bf = nullptr;
    FlashLayer bb[FLASH_DEPTH];
    FlashLayer rf[FLASH_REFINE];
    float* rope = nullptr;
};

inline Mat load_mat_f32_to_bf16(const SafeTensors& st, const std::string& prefix, int N, int K, bool has_bias = true) {
    Mat m;
    m.N = N; m.K = K;
    m.W = upload_f32_as_bf16(st, prefix + ".weight");
    if (st.info(prefix + ".weight").numel() != (size_t)N * K)
        throw std::runtime_error("unexpected shape for " + prefix);
    if (has_bias) m.b = upload_f32_as_bf16(st, prefix + ".bias");
    return m;
}

inline void flash_load(FlashModelWeights& m, const std::string& model_dir, cudaStream_t stream) {
    AllocCatScope fw(CAT_FLASH_WEIGHTS);
    SafeTensors st;
    st.open(model_dir + "/flashdecoder.safetensors");
    m.latent_proj = load_mat_f32_to_bf16(st, "latent_projection", 512, 48);
    m.temporal_proj = load_mat_f32_to_bf16(st, "temporal_projection", 2048, 512);
    m.spatial1 = load_mat_f32_to_bf16(st, "spatial_projection.0", 2048, 512);
    m.spatial2 = load_mat_f32_to_bf16(st, "spatial_projection.2", 768, 2048);
    m.lr_stem_w = upload_f32_as_bf16(st, "lr_stem.weight");
    m.lr_stem_b = upload_f32_as_bf16(st, "lr_stem.bias");
    m.lr_early_w = upload_f32_as_bf16(st, "lr_early_projection.weight");
    m.lr_late_w = upload_f32_as_bf16(st, "lr_late_projection.weight");

    auto load_layers = [&](const std::string& pfx, int count, FlashLayer* layers, int frames_max) {
        for (int i = 0; i < count; ++i) {
            FlashLayer& L = layers[i];
            std::string p = pfx + std::to_string(i) + ".";
            L.attn_norm_w = upload_f32(st, p + "attention_norm.weight");
            L.ff_norm_w = upload_f32(st, p + "feed_forward_norm.weight");
            L.k_norm_w = upload_f32(st, p + "attention.key_norm.weight");
            L.v_norm_w = upload_f32(st, p + "attention.value_norm.weight");
            L.q = load_mat_f32_to_bf16(st, p + "attention.query", 512, 512);
            L.k = load_mat_f32_to_bf16(st, p + "attention.key", 128, 512);
            L.v = load_mat_f32_to_bf16(st, p + "attention.value", 128, 512);
            L.o = load_mat_f32_to_bf16(st, p + "attention.output", 512, 512);
            L.gate = load_mat_f32_to_bf16(st, p + "feed_forward.gate", 2048, 512);
            L.up = load_mat_f32_to_bf16(st, p + "feed_forward.up", 2048, 512);
            L.down = load_mat_f32_to_bf16(st, p + "feed_forward.down", 512, 2048);
            L.frames_max = frames_max;
            size_t n = (size_t)2 * frames_max * LAT_SPAN * 64;
            AllocCatScope fc(CAT_FLASH_KV_CACHES);
            L.cache_k = gpu_alloc<bf16>(n);
            L.cache_v = gpu_alloc<bf16>(n);
        }
    };
    load_layers("backbone.blocks.", FLASH_DEPTH, m.bb, 2);
    load_layers("temporal_refinement.blocks.", FLASH_REFINE, m.rf, 8);

    // Latent mean/std from vae_config.json as BF16 (runtime casts them to BF16).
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

    // 3D RoPE tables (16/24/24 dims, theta=10000).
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

struct FlashWorkspace {
    bf16 *raw;        // [4800][48]
    bf16 *lr_feat;    // [4*4800][48]
    bf16 *lr_grouped; // [4800][192]
    bf16 *early;      // [4800][512]
    bf16 *late;       // [4*4800][512]
    bf16 *bb_hidden, *bb_norm, *bb_q, *bb_k, *bb_v, *bb_attn, *bb_out;
    bf16 *bb_gate, *bb_up; // [4800][2048]
    bf16 *tp_tmp;          // [4800][2048]
    bf16 *hidden, *norm, *q, *k, *v, *attn, *out; // [19200][...]
    bf16 *ffn_gate, *ffn_up; // [19200][2048]
    bf16 *sp_mid;            // [19200][2048]
    bf16 *pixels;            // [19200][768]
    uint8_t* u8_staging;     // [4][3][960][1280]

    void init() {
        AllocCatScope cat(CAT_FLASH_WORKSPACE);
        size_t bb = (size_t)LAT_SPAN, rf = (size_t)4 * LAT_SPAN;
        // Single aliased arena: 3 x [rf][512] + 2 x [rf][2048] bf16 (~206.25 MiB).
        // Phases are strictly sequential (prelude/backbone -> refine -> spatial), so buffers
        // with disjoint lifetimes share regions. Saves ~259 MiB vs separate allocations.
        const size_t R512 = rf * 512;
        const size_t R2048 = rf * 2048;
        bf16* pool = gpu_alloc<bf16>(3 * R512 + 2 * R2048);
        // Region 0 (R512): prelude buffers, then hidden [rf][512].
        raw = pool;
        lr_feat = raw + bb * 48;
        lr_grouped = lr_feat + rf * 48;
        early = lr_grouped + bb * 192;
        hidden = pool;
        // Region 1 (R512): norm / attn alias; backbone hidden/norm/q/attn.
        norm = pool + R512;
        attn = norm;
        bb_hidden = pool + R512;
        bb_norm = bb_hidden + bb * 512;
        bb_q = bb_norm + bb * 512;
        bb_attn = bb_q + bb * 512;
        // Region 2 (R512): q / out alias.
        q = pool + 2 * R512;
        out = q;
        // Region 3 (R2048): ffn_gate / pixels / refine k,v; backbone late/bb_out/bb_k/bb_v.
        ffn_gate = pool + 3 * R512;
        k = ffn_gate;
        v = k + rf * 128;
        pixels = ffn_gate;
        late = pool + 3 * R512;
        bb_out = late + rf * 512;
        bb_k = bb_out + bb * 512;
        bb_v = bb_k + bb * 128;
        // Region 4 (R2048): ffn_up / sp_mid; backbone gate/up/tp_tmp.
        ffn_up = pool + 3 * R512 + R2048;
        sp_mid = ffn_up;
        bb_gate = pool + 3 * R512 + R2048;
        bb_up = bb_gate + bb * 2048;
        tp_tmp = bb_up + bb * 2048;
        u8_staging = gpu_alloc<uint8_t>((size_t)4 * 3 * OUT_H * OUT_W);
    }
};

// Decode one latent frame. Returns number of RGB frames emitted (1 for first step, 4 later).
inline int flash_step(FlashModelWeights& m, FlashWorkspace& w, int frame_index,
                      const float* latent_frame, const bf16* lr_frames, int n_lr,
                      uint8_t* host_out_pinned, int global_frame_offset, cudaStream_t stream) {
    const bool first = (frame_index == 0);
    const int prev_bb = first ? 0 : 1;
    const int prev_rf = first ? 0 : 4;
    const int nf_bb = prev_bb + 1;
    const int nf_rf = prev_rf + 4;
    const int out_n = first ? 1 : 4;
    bool do_dump = (frame_index <= 1);
    std::string ftag = "f" + std::to_string(frame_index) + "_";

    flash_raw_norm_kernel<<<900, 256, 0, stream>>>(latent_frame, m.mean_bf, m.std_bf, w.raw);
    // PyTorch eager Linear on the non-contiguous [1,H,W,C] view takes the strided path:
    // GEMM is rounded to BF16 before the BF16 bias add. Match that rounding boundary.
    cutlass_gemm_bias(stream, w.raw, LAT_SPAN, 48, m.latent_proj.W, nullptr, w.bb_hidden, 512);
    add_bias_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, m.latent_proj.b, LAT_SPAN, 512);
    cutlass_gemm_bias(stream, lr_frames, n_lr * LAT_SPAN, 768, m.lr_stem_w, nullptr, w.lr_feat, 48);
    add_bias_bf16_kernel<<<512, 256, 0, stream>>>(w.lr_feat, m.lr_stem_b, n_lr * LAT_SPAN, 48);
    lr_grouped_kernel<<<512, 256, 0, stream>>>(w.lr_feat, n_lr, w.lr_grouped);
    cutlass_gemm_bias(stream, w.lr_grouped, LAT_SPAN, 192, m.lr_early_w, nullptr, w.early, 512);
    cutlass_gemm_bias(stream, w.lr_feat, n_lr * LAT_SPAN, 48, m.lr_late_w, nullptr, w.late, 512);
    add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.early, w.bb_hidden, (size_t)LAT_SPAN * 512);
    if (do_dump) {
        dump_gpu(ftag + "raw.bin", w.raw, (size_t)LAT_SPAN * 48 * 2);
        dump_gpu(ftag + "lr_feat.bin", w.lr_feat, (size_t)n_lr * LAT_SPAN * 48 * 2);
        dump_gpu(ftag + "early.bin", w.early, (size_t)LAT_SPAN * 512 * 2);
        dump_gpu(ftag + "late.bin", w.late, (size_t)n_lr * LAT_SPAN * 512 * 2);
        dump_gpu(ftag + "bb_in.bin", w.bb_hidden, (size_t)LAT_SPAN * 512 * 2);
    }

    for (int li = 0; li < FLASH_DEPTH; ++li) {
        FlashLayer& L = m.bb[li];
        rmsnorm_plain_kernel<512, 128, true><<<LAT_SPAN, 128, 0, stream>>>(
            w.bb_hidden, LAT_SPAN, L.attn_norm_w, 1e-5f, w.bb_norm);
        cutlass_gemm_bias(stream, w.bb_norm, LAT_SPAN, 512, L.q.W, L.q.b, w.bb_q, 512);
        cutlass_gemm_bias(stream, w.bb_norm, LAT_SPAN, 512, L.k.W, L.k.b, w.bb_k, 128);
        cutlass_gemm_bias(stream, w.bb_norm, LAT_SPAN, 512, L.v.W, L.v.b, w.bb_v, 128);
        flash_norm_scatter_kernel<<<(LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.bb_k, LAT_SPAN, prev_bb, 2, L.k_norm_w, 1e-5f, L.cache_k);
        flash_norm_scatter_kernel<<<(LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.bb_v, LAT_SPAN, prev_bb, 2, L.v_norm_w, 1e-5f, L.cache_v);
        FlashAttnParams ap{w.bb_q, w.bb_attn, L.cache_k, L.cache_v, m.rope, 1, nf_bb, 2, prev_bb};
        {
            ProfScope pscope(g_prof ? "flash_attn_bb" : "", stream);
            flash_attn_kernel<<<dim3(300, 2, 1), 128, 0, stream>>>(ap);
        }
        if (do_dump && li == 0) dump_gpu(ftag + "bb_attn0_out.bin", w.bb_attn, (size_t)LAT_SPAN * 512 * 2);
        cutlass_gemm_bias(stream, w.bb_attn, LAT_SPAN, 512, L.o.W, L.o.b, w.bb_out, 512);
        if (do_dump && li == 0) dump_gpu(ftag + "bb_out0.bin", w.bb_out, (size_t)LAT_SPAN * 512 * 2);
        add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.bb_out, w.bb_hidden, (size_t)LAT_SPAN * 512);
        rmsnorm_plain_kernel<512, 128, true><<<LAT_SPAN, 128, 0, stream>>>(
            w.bb_hidden, LAT_SPAN, L.ff_norm_w, 1e-5f, w.bb_norm);
        cutlass_gemm_bias(stream, w.bb_norm, LAT_SPAN, 512, L.gate.W, L.gate.b, w.bb_gate, 2048);
        cutlass_gemm_bias(stream, w.bb_norm, LAT_SPAN, 512, L.up.W, L.up.b, w.bb_up, 2048);
        swiglu_kernel<<<512, 256, 0, stream>>>(w.bb_gate, w.bb_up, w.bb_gate, (size_t)LAT_SPAN * 2048);
        cutlass_gemm_bias(stream, w.bb_gate, LAT_SPAN, 2048, L.down.W, L.down.b, w.bb_out, 512);
        add_bf16_kernel<<<512, 256, 0, stream>>>(w.bb_hidden, w.bb_out, w.bb_hidden, (size_t)LAT_SPAN * 512);
        if (do_dump && (li == 0 || li == FLASH_DEPTH - 1)) {
            dump_gpu(ftag + "bb_l" + std::to_string(li) + ".bin", w.bb_hidden, (size_t)LAT_SPAN * 512 * 2);
        }
        if (prev_bb > 0) {
            size_t plane = (size_t)LAT_SPAN * 64;
            for (int g = 0; g < 2; ++g) {
                size_t base = (size_t)g * 2 * plane;
                CUDA_CHECK(cudaMemcpyAsync(L.cache_k + base, L.cache_k + base + plane, plane * 2, cudaMemcpyDeviceToDevice, stream));
                CUDA_CHECK(cudaMemcpyAsync(L.cache_v + base, L.cache_v + base + plane, plane * 2, cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    cutlass_gemm_bias(stream, w.bb_hidden, LAT_SPAN, 512, m.temporal_proj.W, m.temporal_proj.b, w.tp_tmp, 2048);
    permute_tp_add_late_kernel<<<1024, 256, 0, stream>>>(w.tp_tmp, w.late, n_lr, w.hidden);
    if (do_dump) dump_gpu(ftag + "rf_in.bin", w.hidden, (size_t)4 * LAT_SPAN * 512 * 2);

    for (int li = 0; li < FLASH_REFINE; ++li) {
        FlashLayer& L = m.rf[li];
        rmsnorm_plain_kernel<512, 128, true><<<4 * LAT_SPAN, 128, 0, stream>>>(
            w.hidden, 4 * LAT_SPAN, L.attn_norm_w, 1e-5f, w.norm);
        cutlass_gemm_bias(stream, w.norm, 4 * LAT_SPAN, 512, L.q.W, L.q.b, w.q, 512);
        cutlass_gemm_bias(stream, w.norm, 4 * LAT_SPAN, 512, L.k.W, L.k.b, w.k, 128);
        cutlass_gemm_bias(stream, w.norm, 4 * LAT_SPAN, 512, L.v.W, L.v.b, w.v, 128);
        flash_norm_scatter_kernel<<<(4 * LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.k, 4 * LAT_SPAN, prev_rf, 8, L.k_norm_w, 1e-5f, L.cache_k);
        flash_norm_scatter_kernel<<<(4 * LAT_SPAN * 2 + 255) / 256, 256, 0, stream>>>(
            w.v, 4 * LAT_SPAN, prev_rf, 8, L.v_norm_w, 1e-5f, L.cache_v);
        FlashAttnParams ap{w.q, w.attn, L.cache_k, L.cache_v, m.rope, 4, nf_rf, 8, prev_rf};
        {
            ProfScope pscope(g_prof ? "flash_attn_rf" : "", stream);
            flash_attn_kernel<<<dim3(300, 8, 1), 128, 0, stream>>>(ap);
        }
        if (do_dump && li == 1) dump_gpu(ftag + "rf_attn1_out.bin", w.attn, (size_t)4 * LAT_SPAN * 512 * 2);
        cutlass_gemm_bias(stream, w.attn, 4 * LAT_SPAN, 512, L.o.W, L.o.b, w.out, 512);
        if (do_dump && li == 1) dump_gpu(ftag + "rf_out1.bin", w.out, (size_t)4 * LAT_SPAN * 512 * 2);
        add_bf16_kernel<<<1024, 256, 0, stream>>>(w.hidden, w.out, w.hidden, (size_t)4 * LAT_SPAN * 512);
        rmsnorm_plain_kernel<512, 128, true><<<4 * LAT_SPAN, 128, 0, stream>>>(
            w.hidden, 4 * LAT_SPAN, L.ff_norm_w, 1e-5f, w.norm);
        cutlass_gemm_bias(stream, w.norm, 4 * LAT_SPAN, 512, L.gate.W, L.gate.b, w.ffn_gate, 2048);
        cutlass_gemm_bias(stream, w.norm, 4 * LAT_SPAN, 512, L.up.W, L.up.b, w.ffn_up, 2048);
        swiglu_kernel<<<1024, 256, 0, stream>>>(w.ffn_gate, w.ffn_up, w.ffn_gate, (size_t)4 * LAT_SPAN * 2048);
        cutlass_gemm_bias(stream, w.ffn_gate, 4 * LAT_SPAN, 2048, L.down.W, L.down.b, w.out, 512);
        add_bf16_kernel<<<1024, 256, 0, stream>>>(w.hidden, w.out, w.hidden, (size_t)4 * LAT_SPAN * 512);
        if (do_dump) dump_gpu(ftag + "rf_l" + std::to_string(li) + ".bin", w.hidden, (size_t)4 * LAT_SPAN * 512 * 2);
        if (prev_rf > 0) {
            size_t plane = (size_t)LAT_SPAN * 64;
            for (int g = 0; g < 2; ++g) {
                size_t base = (size_t)g * 8 * plane;
                for (int f = 0; f < 4; ++f) {
                    CUDA_CHECK(cudaMemcpyAsync(L.cache_k + base + (size_t)f * plane,
                                               L.cache_k + base + (size_t)(4 + f) * plane,
                                               plane * 2, cudaMemcpyDeviceToDevice, stream));
                    CUDA_CHECK(cudaMemcpyAsync(L.cache_v + base + (size_t)f * plane,
                                               L.cache_v + base + (size_t)(4 + f) * plane,
                                               plane * 2, cudaMemcpyDeviceToDevice, stream));
                }
            }
        }
    }

    cutlass_gemm_bias(stream, w.hidden, 4 * LAT_SPAN, 512, m.spatial1.W, m.spatial1.b, w.sp_mid, 2048);
    silu_inplace_kernel<<<1024, 256, 0, stream>>>(w.sp_mid, (size_t)4 * LAT_SPAN * 2048);
    cutlass_gemm_bias(stream, w.sp_mid, 4 * LAT_SPAN, 2048, m.spatial2.W, m.spatial2.b, w.pixels, 768);
    if (do_dump) dump_gpu(ftag + "pixels.bin", w.pixels, (size_t)4 * LAT_SPAN * 768 * 2);
    pixel_shuffle_u8_kernel<<<1024, 256, 0, stream>>>(w.pixels, first ? 1 : 0, w.u8_staging, 0, out_n);
    size_t frame_bytes = (size_t)3 * OUT_H * OUT_W;
    CUDA_CHECK(cudaMemcpyAsync(host_out_pinned + (size_t)global_frame_offset * frame_bytes,
                               w.u8_staging, (size_t)out_n * frame_bytes,
                               cudaMemcpyDeviceToHost, stream));
    return out_n;
}
