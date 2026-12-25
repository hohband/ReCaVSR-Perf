// ReCaVSR native CUDA executor: package loading, static schedule, DiT step, FlashDecoder step.
#pragma once
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <sstream>
#include <functional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "recavsr_ops.cuh"
#include "../common/recavsr_common.h"

// ---------------------------------------------------------------------------
// Validation dump support (writes float32 .npy-like raw files; compared by native/tools).
// ---------------------------------------------------------------------------
struct Dumper {
    bool enabled = false;
    std::string dir;
    cudaStream_t stream = nullptr;  // model stream: must be idle before reading device buffers
    void dump(const std::string& name, const void* dev, long count, bool bf) const {
        if (!enabled) return;
        if (stream) CK_CUDA(cudaStreamSynchronize(stream));
        std::vector<float> host(count);
        if (bf) {
            std::vector<bf16> tmp(count);
            CK_CUDA(cudaMemcpy(tmp.data(), dev, count * 2, cudaMemcpyDeviceToHost));
            for (long i = 0; i < count; i++) host[i] = __bfloat162float(tmp[i]);
        } else {
            CK_CUDA(cudaMemcpy(host.data(), dev, count * 4, cudaMemcpyDeviceToHost));
        }
        std::ofstream f(dir + "/" + name + ".f32", std::ios::binary);
        f.write(reinterpret_cast<const char*>(host.data()), count * 4);
    }
};

struct Package {
    std::vector<TensorInfo> entries;
    std::unordered_map<std::string, int> index;
    std::unordered_map<std::string, std::string> meta;
    char* base = nullptr;  // device blob (compacted: entries selected for streaming are not uploaded)
    size_t blob_bytes = 0;
    double load_seconds = 0;
    // streaming support: per-entry device offset (-1 = not on device) and a compacted pinned-host mirror
    // of the streamed entries (manifest order; a layer's weights are contiguous in both layouts).
    std::vector<long long> dev_off;
    char* host_base = nullptr;  // pinned
    std::vector<long long> host_off;
    size_t device_bytes = 0, host_bytes = 0;
    int resident_layers = -1;          // DiT layers kept resident (>= 0 when streaming is used)
    std::vector<std::string> streamed;  // names of entries kept on the host only

    const TensorInfo& info(const std::string& n) const { return entries[index.at(n)]; }
    template <class T>
    T* get(const std::string& n) const {
        long long o = dev_off[index.at(n)];
        if (o < 0) { fprintf(stderr, "tensor %s is streamed (not resident)\n", n.c_str()); exit(2); }
        return reinterpret_cast<T*>(base + o);
    }
    bool is_streamed(const std::string& n) const { return dev_off[index.at(n)] < 0; }
    template <class T>
    T* get_host(const std::string& n) const {  // pinned-host copy of a streamed entry
        return reinterpret_cast<T*>(host_base + host_off[index.at(n)]);
    }
    long long host_offset(const std::string& n) const { return host_off[index.at(n)]; }
    std::string meta_s(const std::string& k) const { return meta.at(k); }
    int meta_i(const std::string& k) const { return std::stoi(meta.at(k)); }

    // skip(name) decides per entry whether it stays on the host (streamed) instead of the device blob.
    static Package load(const std::string& dir, cudaStream_t stream, const std::function<bool(const std::string&)>& skip = {}) {
        auto t0 = std::chrono::steady_clock::now();
        Package p;
        Manifest mf = Manifest::parse(dir + "/recavsr_b1.manifest");
        p.entries = mf.entries;
        p.index = mf.index;
        p.meta = mf.meta;
        std::ifstream bf(dir + "/recavsr_b1.blob", std::ios::binary | std::ios::ate);
        if (!bf) { fprintf(stderr, "cannot open blob\n"); exit(2); }
        p.blob_bytes = bf.tellg();
        bf.seekg(0);
        // compacted layouts (manifest order)
        p.dev_off.assign(p.entries.size(), -1);
        p.host_off.assign(p.entries.size(), -1);
        {
            long long d = 0, h = 0;
            for (size_t i = 0; i < p.entries.size(); i++) {
                auto& e = p.entries[i];
                auto align256 = [](long long v) { return (v + 255) / 256 * 256; };
                if (skip && skip(e.name)) { p.host_off[i] = h; h = align256(h + e.size); p.streamed.push_back(e.name); }
                else { p.dev_off[i] = d; d = align256(d + e.size); }
            }
            p.device_bytes = (size_t)d; p.host_bytes = (size_t)h;
        }
        CK_CUDA(cudaMalloc(&p.base, std::max<size_t>(p.device_bytes, 16)));
        if (p.host_bytes) CK_CUDA(cudaMallocHost(&p.host_base, p.host_bytes));
        const size_t CH = 32u << 20;
        const int NBUF = 4;
        std::vector<char*> pin(NBUF);
        for (int i = 0; i < NBUF; i++) CK_CUDA(cudaMallocHost(&pin[i], CH));
        std::vector<cudaEvent_t> ev(NBUF);
        for (int i = 0; i < NBUF; i++) ev[i] = nullptr;
        // The manifest is in blob order, so the device layout is the blob with the streamed ranges
        // removed: copy the resident runs (contiguous in the blob) chunk by chunk.
        std::vector<bool> keep(p.entries.size());
        for (size_t i = 0; i < p.entries.size(); i++) keep[i] = p.dev_off[i] >= 0;
        std::vector<std::pair<long long, long long>> runs;  // [blob start, length) of resident data
        {
            long long cur = -1, len = 0;
            for (size_t i = 0; i < p.entries.size(); i++) {
                if (keep[i]) {
                    if (cur >= 0 && cur + len == p.entries[i].offset) len += p.entries[i].size;
                    else { if (cur >= 0) runs.push_back({cur, len}); cur = p.entries[i].offset; len = p.entries[i].size; }
                }
            }
            if (cur >= 0) runs.push_back({cur, len});
        }
        int b = 0;
        for (auto& r : runs) {
            bf.seekg(r.first);  // sequential read within a run (no per-chunk seeks: they defeat read-ahead)
            long long roff = r.first, remaining = r.second;
            long long doff = 0;  // blob offset -> compacted device offset of the run start
            for (size_t i = 0; i < p.entries.size(); i++) if (keep[i] && p.entries[i].offset == r.first) doff = p.dev_off[i];
            while (remaining > 0) {
                size_t n = std::min<size_t>(CH, remaining);
                if (ev[b]) {  // this pinned buffer's previous copy must be complete before refill
                    CK_CUDA(cudaEventSynchronize(ev[b]));
                    cudaEventDestroy(ev[b]);
                    ev[b] = nullptr;
                }
                bf.read(pin[b], n);
                long long cdoff = doff;  // entries are 256-aligned in the compacted layout: find the entry containing roff
                for (size_t i = 0; i < p.entries.size(); i++) if (keep[i] && p.entries[i].offset <= roff && p.entries[i].offset + p.entries[i].size > roff) cdoff = p.dev_off[i] + (roff - p.entries[i].offset);
                CK_CUDA(cudaMemcpyAsync(p.base + cdoff, pin[b], n, cudaMemcpyHostToDevice, stream));
                cudaEventCreate(&ev[b]);
                CK_CUDA(cudaEventRecord(ev[b], stream));
                roff += n; remaining -= (long long)n;
                b = (b + 1) % NBUF;
            }
        }
        // streamed ranges -> pinned host mirror (sequential read)
        for (size_t i = 0; i < p.entries.size(); i++) {
            if (keep[i]) continue;
            bf.seekg(p.entries[i].offset);
            bf.read(p.host_base + p.host_off[i], p.entries[i].size);
        }
        CK_CUDA(cudaStreamSynchronize(stream));
        for (int i = 0; i < NBUF; i++) {
            if (ev[i]) cudaEventDestroy(ev[i]);
            cudaFreeHost(pin[i]);
        }
        p.load_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return p;
    }
};

// ---------------------------------------------------------------------------
// Device arena
// ---------------------------------------------------------------------------
struct Arena {
    char* base = nullptr;
    size_t capacity = 0, used = 0;
    void reserve(size_t bytes) {
        capacity = bytes;
        CK_CUDA(cudaMalloc(&base, bytes));
    }
    void* alloc(size_t bytes, size_t align = 256) {
        used = (used + align - 1) / align * align;
        if (used + bytes > capacity) {
            fprintf(stderr, "arena exhausted: need %zu, cap %zu\n", used + bytes, capacity);
            exit(3);
        }
        void* p = base + used;
        used += bytes;
        return p;
    }
    template <class T>
    T* alloc_n(long n, size_t align = 256) {
        return reinterpret_cast<T*>(alloc(n * sizeof(T), align));
    }
};

struct LayerW {
    // Per-layer weight pointers. For streamed layers only modulation/cross_k/cross_v are permanent; the
    // 17 DiT weight pointers are re-bound to the ring slot before the layer runs (see bind_layer).
    static constexpr const char* NAMES[17] = {"attn1.to_qkv.weight", "attn1.to_qkv.bias", "attn1.norm_q.weight", "attn1.norm_k.weight",
        "attn1.to_out.weight", "attn1.to_out.bias", "norm2.weight", "norm2.bias", "attn2.to_q.weight", "attn2.to_q.bias",
        "attn2.norm_q.weight", "attn2.to_out.weight", "attn2.to_out.bias", "ffn.net0.weight", "ffn.net0.bias", "ffn.net2.weight", "ffn.net2.bias"};
    const float* modulation;
    const bf16 *cross_k, *cross_v;
    const bf16 *wqkv, *bqkv, *nq, *nk, *w_out1, *b_out1;
    const bf16 *norm2_w, *norm2_b, *wq2, *bq2, *nq2, *w_out2, *b_out2;
    const bf16 *wff1, *bff1, *wff2, *bff2;
    float* ops;  // [2][3072]: 1+scale, 1+cscale
    long long rel[17] = {0};  // byte offsets of the 17 weights relative to the layer's weight range
};

struct FdBlockW {
    const bf16 *wqkv, *bqkv, *w_out, *b_out, *w_gu, *b_gu, *w_down, *b_down;
    const float *k_norm, *v_norm, *att_norm, *ffn_norm;
};

struct FdStackW {
    FdBlockW blk[12];
    int depth;
    const float *cos_t, *sin_t, *cos_h, *sin_h, *cos_w, *sin_w;
};

// ---------------------------------------------------------------------------
// Timer helpers
// ---------------------------------------------------------------------------
struct PhaseTimer {
    cudaEvent_t ev[64];
    float ms[64];
    int n = 0;
    void init() {
        for (int i = 0; i < 64; i++) cudaEventCreate(&ev[i]);
    }
    void mark(cudaStream_t s) {
        if (n < 64) cudaEventRecord(ev[n++], s);
    }
    void collect() {
        for (int i = 1; i < n; i++) cudaEventElapsedTime(&ms[i - 1], ev[i - 1], ev[i]);
    }
};

struct RecavsrModel {
    Package* pkg;
    Arena arena;
    std::vector<LayerW> L;
    Router router;
    LayerSchedule sched;
    // global weights
    const bf16 *w_pe, *b_pe, *w_sr, *b_sr, *c1w, *c1b, *c2w, *c2b, *c1n, *c2n, *w_outp, *b_outp;
    const bf16 *nrm_shift, *nrm_ops;
    const bf16 *w_proj, *b_proj;
    const float *sp_cos, *sp_sin, *t_cos, *t_sin;
    const float* noise[6];
    FdStackW backbone, refinement;
    const bf16 *fd_wlp, *fd_blp, *fd_wstem, *fd_bstem, *fd_wearly, *fd_wlate, *fd_wtp, *fd_btp,
        *fd_wsp0, *fd_bsp0, *fd_wsp2, *fd_bsp2, *fd_mean, *fd_std;
    const float* fd_eps;
    float *nrm_ops_f32, *nrm_shift_f32, *c1n_f32, *c2n_f32;
    bf16* d_krot;
    float fd_eps_host = 1e-5f;
    // geometry
    int H = 960, W = 1280, TH = 30, TW = 40, QH = 30, QW = 40, WH = 22, WW = 40, LAT_H = 60,
        LAT_W = 80;
    int layers = 30;
    // DiT buffers
    bf16 *lq_comb, *lq_hist, *c1_comb, *c1_hist, *im2col, *lq_tok, *pe_noise, *pe_recycle,
        *noise_bf16, *recycle;
    bf16 *h_, *h2_, *nbuf, *q_rot, *k_rot, *v_cur, *attn, *cross_q, *cross_attn, *norm3, *qkv, *ff1, *pred;
    float* result;
    float* ops_dev;  // [30][2][3072]
    int* qpos_dev;
    std::vector<bf16*> kv_k, kv_v;  // per layer [cap][1200][24][128]
    // decoder buffers
    bf16 *d_lat, *d_h, *d_h2, *d_n, *d_qkv, *d_qrot, *d_attn, *d_gateup, *d_ff, *d_packed, *d_feat,
        *d_feat4, *d_grouped, *d_early, *d_late, *d_tp, *d_tpout, *d_sp0, *d_sp1, *d_sp2;
    uint8_t* d_rgb;
    std::vector<bf16*> bb_k, bb_v, rf_k, rf_v;  // per layer planes: bb [2][4800][2][64], rf [8][...]
    size_t device_bytes_weights = 0, device_bytes_arena = 0;
    // --- DiT weight streaming (resident_layers < layers) -----------------------------------------
    int resident_layers = layers;           // layers [0, resident_layers) stay in the device blob
    std::vector<long long> layer_host0;     // pinned-host offset of the layer's weight range
    std::vector<size_t> layer_bytes;        // size of the layer's weight range
    bf16* ring[2] = {nullptr, nullptr};     // device ring (2 slots)
    size_t ring_slot_bytes = 0;
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t slot_ready[2] = {nullptr, nullptr}, slot_free[2] = {nullptr, nullptr};
    int slot_holds[2] = {-1, -1};
    size_t host_pinned_weights_bytes = 0;
    Dumper* dumper = nullptr;
    cudaStream_t stream = nullptr;

    void D(const std::string& name, const void* p, long n, bool bf = true) {
        if (dumper) dumper->dump(name, p, n, bf);
    }

    void init(Package* p, cudaStream_t s, Dumper* dmp) {
        pkg = p;
        stream = s;
        dumper = dmp;
        if (dumper) dumper->stream = s;
        H = p->meta_i("height");
        W = p->meta_i("width");
        TH = p->meta_i("token_h");
        TW = p->meta_i("token_w");
        LAT_H = H / 16;
        LAT_W = W / 16;
        router.initial = p->meta_i("kv_anchor_initial");
        router.stride = p->meta_i("kv_anchor_stride");
        router.anchors = p->meta_i("kv_anchor_capacity");
        router.parse(p->meta_s("kv_router_actions"));
        layers = (int)router.capacity.size();
        L.resize(layers);
        resident_layers = p->resident_layers >= 0 ? p->resident_layers : layers;
        device_bytes_weights = p->device_bytes;
        host_pinned_weights_bytes = p->host_bytes;
#define GB(n) p->get<bf16>(n)   // resident entries only
#define GF(n) p->get<float>(n)
        w_pe = GB("patch_embedding.weight");
        b_pe = GB("patch_embedding.bias");
        w_sr = GB("sr_proj.weight");
        b_sr = GB("sr_proj.bias");
        c1w = GB("lq_proj.conv1.weight");
        c1b = GB("lq_proj.conv1.bias");
        c2w = GB("lq_proj.conv2.weight");
        c2b = GB("lq_proj.conv2.bias");
        c1n = GB("lq_proj.norm1.weight");
        c2n = GB("lq_proj.norm2.weight");
        w_outp = GB("lq_proj.out_proj.weight");
        b_outp = GB("lq_proj.out_proj.bias");
        nrm_shift = GB("norm_out.shift");
        nrm_ops = GB("norm_out.one_plus_scale");
        w_proj = GB("proj_out.weight");
        b_proj = GB("proj_out.bias");
        sp_cos = GF("rope.spatial_pair_cos");
        sp_sin = GF("rope.spatial_pair_sin");
        t_cos = GF("rope.temporal_cos");
        t_sin = GF("rope.temporal_sin");
        for (int i = 0; i < 6; i++) noise[i] = GF("noise." + std::to_string(i));
        layer_host0.assign(layers, 0);
        layer_bytes.assign(layers, 0);
        for (int i = 0; i < layers; i++) {
            std::string b = "blocks." + std::to_string(i) + ".";
            L[i].modulation = GF(b + "modulation");
            L[i].cross_k = GB(b + "cross_k");
            L[i].cross_v = GB(b + "cross_v");
            if (i >= resident_layers) {
                // streamed: record the relative layout inside the layer's weight range (= first weight .. last weight)
                long long h0 = p->host_offset(b + LayerW::NAMES[0]);
                long long h1 = p->host_offset(b + LayerW::NAMES[16]) + p->info(b + LayerW::NAMES[16]).size;
                layer_host0[i] = h0;
                layer_bytes[i] = (size_t)(h1 - h0);
                for (int k = 0; k < 17; k++) L[i].rel[k] = p->host_offset(b + LayerW::NAMES[k]) - h0;
                continue;
            }
            L[i].wqkv = GB(b + "attn1.to_qkv.weight");
            L[i].bqkv = GB(b + "attn1.to_qkv.bias");
            L[i].nq = GB(b + "attn1.norm_q.weight");
            L[i].nk = GB(b + "attn1.norm_k.weight");
            L[i].w_out1 = GB(b + "attn1.to_out.weight");
            L[i].b_out1 = GB(b + "attn1.to_out.bias");
            L[i].norm2_w = GB(b + "norm2.weight");
            L[i].norm2_b = GB(b + "norm2.bias");
            L[i].wq2 = GB(b + "attn2.to_q.weight");
            L[i].bq2 = GB(b + "attn2.to_q.bias");
            L[i].nq2 = GB(b + "attn2.norm_q.weight");
            L[i].w_out2 = GB(b + "attn2.to_out.weight");
            L[i].b_out2 = GB(b + "attn2.to_out.bias");
            L[i].wff1 = GB(b + "ffn.net0.weight");
            L[i].bff1 = GB(b + "ffn.net0.bias");
            L[i].wff2 = GB(b + "ffn.net2.weight");
            L[i].bff2 = GB(b + "ffn.net2.bias");
        }
        fd_wlp = GB("fd.latent_projection.weight");
        fd_blp = GB("fd.latent_projection.bias");
        fd_wstem = GB("fd.lr_stem.weight");
        fd_bstem = GB("fd.lr_stem.bias");
        fd_wearly = GB("fd.lr_early_projection.weight");
        fd_wlate = GB("fd.lr_late_projection.weight");
        fd_wtp = GB("fd.temporal_projection.weight");
        fd_btp = GB("fd.temporal_projection.bias");
        fd_wsp0 = GB("fd.spatial_projection.0.weight");
        fd_bsp0 = GB("fd.spatial_projection.0.bias");
        fd_wsp2 = GB("fd.spatial_projection.2.weight");
        fd_bsp2 = GB("fd.spatial_projection.2.bias");
        fd_mean = GB("fd.latents_mean");
        fd_std = GB("fd.latents_std");
        fd_eps = GF("fd.eps");
        auto load_stack = [&](FdStackW& st, const std::string& name, int depth) {
            st.depth = depth;
            for (int i = 0; i < depth; i++) {
                std::string b = "fd." + name + "." + std::to_string(i) + ".";
                st.blk[i].wqkv = GB(b + "qkv.weight");
                st.blk[i].bqkv = GB(b + "qkv.bias");
                st.blk[i].k_norm = GF(b + "key_norm.weight");
                st.blk[i].v_norm = GF(b + "value_norm.weight");
                st.blk[i].w_out = GB(b + "output.weight");
                st.blk[i].b_out = GB(b + "output.bias");
                st.blk[i].att_norm = GF(b + "attention_norm.weight");
                st.blk[i].ffn_norm = GF(b + "feed_forward_norm.weight");
                st.blk[i].w_gu = GB(b + "gate_up.weight");
                st.blk[i].b_gu = GB(b + "gate_up.bias");
                st.blk[i].w_down = GB(b + "down.weight");
                st.blk[i].b_down = GB(b + "down.bias");
            }
            std::string r = "fd." + name + ".rope.";
            st.cos_t = GF(r + "cos_t");
            st.sin_t = GF(r + "sin_t");
            st.cos_h = GF(r + "cos_h");
            st.sin_h = GF(r + "sin_h");
            st.cos_w = GF(r + "cos_w");
            st.sin_w = GF(r + "sin_w");
        };
        load_stack(backbone, "backbone", 12);
        load_stack(refinement, "refinement", 2);
#undef GB
#undef GF
        build_schedule();
        allocate();
        init_ops();
        if (resident_layers < layers) {
            ring_slot_bytes = 0;
            for (int i = resident_layers; i < layers; i++) ring_slot_bytes = std::max(ring_slot_bytes, layer_bytes[i]);
            ring_slot_bytes = (ring_slot_bytes + 255) / 256 * 256;
            for (int s = 0; s < 2; s++) {
                CK_CUDA(cudaMalloc(&ring[s], ring_slot_bytes));
                CK_CUDA(cudaEventCreateWithFlags(&slot_ready[s], cudaEventDisableTiming));
                CK_CUDA(cudaEventCreateWithFlags(&slot_free[s], cudaEventDisableTiming));
            }
            CK_CUDA(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
            for (int s = 0; s < 2; s++) CK_CUDA(cudaEventRecord(slot_free[s], stream));  // both slots initially free
            device_bytes_weights += 2 * ring_slot_bytes;
        }
    }
    // Re-bind the 17 DiT weight pointers of a streamed layer to the slot that holds its weights.
    void bind_layer(int l, int slot) {
        const bf16* base = ring[slot];
        LayerW& w = L[l];
        w.wqkv = base + w.rel[0] / 2; w.bqkv = base + w.rel[1] / 2; w.nq = base + w.rel[2] / 2; w.nk = base + w.rel[3] / 2;
        w.w_out1 = base + w.rel[4] / 2; w.b_out1 = base + w.rel[5] / 2; w.norm2_w = base + w.rel[6] / 2; w.norm2_b = base + w.rel[7] / 2;
        w.wq2 = base + w.rel[8] / 2; w.bq2 = base + w.rel[9] / 2; w.nq2 = base + w.rel[10] / 2; w.w_out2 = base + w.rel[11] / 2;
        w.b_out2 = base + w.rel[12] / 2; w.wff1 = base + w.rel[13] / 2; w.bff1 = base + w.rel[14] / 2; w.wff2 = base + w.rel[15] / 2;
        w.bff2 = base + w.rel[16] / 2;
    }
    // Make layer l's weights available in a ring slot (copy on the copy stream, ordered by events). The copy
    // waits only for the previous reader of the same slot, so it overlaps the previous layer's compute.
    void ensure_layer(int l) {
        if (l < resident_layers) return;
        int slot = (l - resident_layers) & 1;
        if (slot_holds[slot] == l) return;
        CK_CUDA(cudaStreamWaitEvent(copy_stream, slot_free[slot], 0));
        CK_CUDA(cudaMemcpyAsync(ring[slot], pkg->host_base + layer_host0[l], layer_bytes[l], cudaMemcpyHostToDevice, copy_stream));
        CK_CUDA(cudaEventRecord(slot_ready[slot], copy_stream));
        CK_CUDA(cudaStreamWaitEvent(stream, slot_ready[slot], 0));
        slot_holds[slot] = l;
    }
    // Called after the last kernel that reads layer l's weights was enqueued on the compute stream.
    void release_layer(int l) {
        if (l < resident_layers) return;
        int slot = (l - resident_layers) & 1;
        CK_CUDA(cudaEventRecord(slot_free[slot], stream));
    }

    void build_schedule() { sched = ::build_schedule(router); }
    void allocate() {
        const long T = 7200;
        size_t need = 0;
        auto add = [&](size_t b) { need += b + 512; };
        add(3L * 24 * 960 * 1280 * 2);            // lq_comb
        add(3L * 3 * 960 * 1280 * 2);             // lq_hist
        add(14L * 4800 * 2048 * 2);               // c1_comb
        add(3L * 4800 * 2048 * 2);                // c1_hist
        add(160ull << 20);                        // im2col
        for (int i = 0; i < 11; i++) add(T * 3072 * 2);  // h,h2,n,q_rot,k_rot,v_cur,attn,cross_q,cross_attn,norm3,lq_tok
        add(T * 9216 * 2);
        add(T * 14336 * 2);
        add(T * 192 * 2 * 2);
        add(48L * 6 * 4800 * 2 * 2);
        add(48L * 6 * 4800 * 4);
        for (int l = 0; l < layers; l++) add((size_t)router.capacity[l] * 2 * 1200 * 3072 * 2);
        // decoder
        add(4800L * 48 * 2 * 2);
        for (int i = 0; i < 4; i++) add(4L * 4800 * 512 * 2);  // h, h2, n, qrot, attn (5)
        add(4L * 4800 * 512 * 2);
        add(4L * 4800 * 768 * 2);
        add(4L * 4800 * 4096 * 2);
        add(4L * 4800 * 2048 * 2 * 3);  // ff, sp0, sp1
        add(4L * 4800 * 768 * 2 * 2);   // packed, sp2
        add(4L * 4800 * 48 * 2 * 2);
        add(4800L * 192 * 2);
        add(4800L * 512 * 2);
        add(4L * 4800 * 512 * 2 * 2);  // late, tpout
        add(4800L * 2048 * 2);
        add(4L * 960 * 1280 * 3);
        add(12L * 2 * 4800 * 128 * 2 * 2);  // backbone K/V (2 planes)
        add(2L * 8 * 4800 * 128 * 2 * 2);   // refinement K/V (8 planes)
        add(30L * 2 * 3072 * 4);
        need += (256ull << 20);  // slack for small runtime-derived buffers
        arena.reserve(need);
        device_bytes_arena = need;
        lq_comb = arena.alloc_n<bf16>(3L * 24 * 960 * 1280);
        lq_hist = arena.alloc_n<bf16>(3L * 3 * 960 * 1280);
        c1_comb = arena.alloc_n<bf16>(14L * 4800 * 2048);
        c1_hist = arena.alloc_n<bf16>(3L * 4800 * 2048);
        im2col = arena.alloc_n<bf16>(160ull << 19);
        h_ = arena.alloc_n<bf16>(T * 3072);
        h2_ = arena.alloc_n<bf16>(T * 3072);
        nbuf = arena.alloc_n<bf16>(T * 3072);
        q_rot = arena.alloc_n<bf16>(T * 3072);
        k_rot = arena.alloc_n<bf16>(T * 3072);
        v_cur = arena.alloc_n<bf16>(T * 3072);
        attn = arena.alloc_n<bf16>(T * 3072);
        cross_q = arena.alloc_n<bf16>(T * 3072);
        cross_attn = arena.alloc_n<bf16>(T * 3072);
        norm3 = arena.alloc_n<bf16>(T * 3072);
        lq_tok = arena.alloc_n<bf16>(T * 3072);
        qkv = arena.alloc_n<bf16>(T * 9216);
        ff1 = arena.alloc_n<bf16>(T * 14336);
        pe_noise = arena.alloc_n<bf16>(T * 192);
        pe_recycle = arena.alloc_n<bf16>(T * 192);
        pred = arena.alloc_n<bf16>(T * 192);
        noise_bf16 = arena.alloc_n<bf16>(48L * 6 * 4800);
        recycle = arena.alloc_n<bf16>(48L * 6 * 4800);  // step 0 reads a 6-frame zero recycle
        result = arena.alloc_n<float>(48L * 6 * 4800);
        qpos_dev = arena.alloc_n<int>(16);
        ops_dev = arena.alloc_n<float>(30L * 2 * 3072);
        kv_k.resize(layers);
        kv_v.resize(layers);
        for (int l = 0; l < layers; l++) {
            if (router.capacity[l] == 0) { kv_k[l] = nullptr; kv_v[l] = nullptr; continue; }
            kv_k[l] = arena.alloc_n<bf16>((long)router.capacity[l] * 1200 * 3072);
            kv_v[l] = arena.alloc_n<bf16>((long)router.capacity[l] * 1200 * 3072);
        }
        d_lat = arena.alloc_n<bf16>(4800L * 48);
        d_h = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_h2 = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_n = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_qrot = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_attn = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_qkv = arena.alloc_n<bf16>(4L * 4800 * 768);
        d_gateup = arena.alloc_n<bf16>(4L * 4800 * 4096);
        d_ff = arena.alloc_n<bf16>(4L * 4800 * 2048);
        d_packed = arena.alloc_n<bf16>(4L * 4800 * 768);
        d_feat = arena.alloc_n<bf16>(4L * 4800 * 48);
        d_feat4 = arena.alloc_n<bf16>(4L * 4800 * 48);
        d_grouped = arena.alloc_n<bf16>(4800L * 192);
        d_early = arena.alloc_n<bf16>(4800L * 512);
        d_late = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_tp = arena.alloc_n<bf16>(4800L * 2048);
        d_tpout = arena.alloc_n<bf16>(4L * 4800 * 512);
        d_sp0 = arena.alloc_n<bf16>(4L * 4800 * 2048);
        d_sp1 = arena.alloc_n<bf16>(4L * 4800 * 2048);
        d_sp2 = arena.alloc_n<bf16>(4L * 4800 * 768);
        d_rgb = arena.alloc_n<uint8_t>(4L * 960 * 1280 * 3);
        bb_k.resize(12); bb_v.resize(12); rf_k.resize(2); rf_v.resize(2);
        for (int i = 0; i < 12; i++) {
            bb_k[i] = arena.alloc_n<bf16>(2L * 4800 * 128);
            bb_v[i] = arena.alloc_n<bf16>(2L * 4800 * 128);
        }
        for (int i = 0; i < 2; i++) {
            rf_k[i] = arena.alloc_n<bf16>(8L * 4800 * 128);
            rf_v[i] = arena.alloc_n<bf16>(8L * 4800 * 128);
        }
        device_bytes_arena = arena.used;
    }

    void init_ops();
    void fd_block(const FdStackW& st, int i, bf16*& h, bf16* h_scratch, int rows, int qf,
                  int prev_frames, int max_planes, bf16* kcache, bf16* vcache, bf16* krot, float eps);

    // ------------------------------------------------------------------ DiT step
    // lq_f32: host pinned [3][T_rgb][960][1280]; writes recycle/latent result buffers.
    void dit_step(int step, const float* lq_f32, int t_rgb, PhaseTimer& pt);

    // one latent frame -> up to 4 RGB frames written to host_out (uint8 RGB HWC, frames_out frames)
    // lr frame offset within the current lq block
    void decode_step(int dec_step, int lat_T2, int lat_index, int lr_frame0_comb, int frames_out, uint8_t* host_out);
};
