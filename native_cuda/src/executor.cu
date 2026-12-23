#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cutlass/cutlass.h>
#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include <cutlass/bfloat16.h>

#include <windows.h>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cmath>
#include <chrono>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#include <algorithm>
#include <numeric>
#include <atomic>
#include <thread>

#include "kernels.h"

using bf16 = __nv_bfloat16;
using Clock = std::chrono::steady_clock;

using GemmBF16 = cutlass::gemm::device::Gemm<
    cutlass::bfloat16_t, cutlass::layout::RowMajor,
    cutlass::bfloat16_t, cutlass::layout::ColumnMajor,
    float, cutlass::layout::RowMajor, float,
    cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
    cutlass::gemm::GemmShape<128, 128, 32>,
    cutlass::gemm::GemmShape<64, 64, 32>,
    cutlass::gemm::GemmShape<16, 8, 16>,
    cutlass::epilogue::thread::LinearCombination<float, 4, float, float>,
    cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<>, 3, 8, 8>;

#define CK(x) do { cudaError_t e__ = (x); if (e__ != cudaSuccess) { throw std::runtime_error(std::string("CUDA error at line ") + std::to_string(__LINE__) + ": " + cudaGetErrorString(e__)); } } while (0)

static double now_s() {
    return std::chrono::duration<double>(Clock::now().time_since_epoch()).count();
}

struct Entry { long long offset = 0, bytes = 0; std::string dtype; };

struct NVMLMem { unsigned long long total, free, used; };
struct NVMLApi {
    HMODULE dll = nullptr;
    int (*init_v2)() = nullptr;
    int (*dev_idx)(unsigned, void**) = nullptr;
    int (*mem_info)(void*, NVMLMem*) = nullptr;
    int (*shutdown_fn)() = nullptr;
    bool ok = false;
    void load() {
        const char* paths[] = {"nvml.dll", "C:\\Windows\\System32\\nvml.dll", "C:\\Program Files\\NVIDIA Corporation\\NVSMI\\nvml.dll"};
        for (auto p : paths) { dll = LoadLibraryA(p); if (dll) break; }
        if (!dll) return;
        init_v2 = (int(*)())GetProcAddress(dll, "nvmlInit_v2");
        dev_idx = (int(*)(unsigned, void**))GetProcAddress(dll, "nvmlDeviceGetHandleByIndex_v2");
        mem_info = (int(*)(void*, NVMLMem*))GetProcAddress(dll, "nvmlDeviceGetMemoryInfo");
        shutdown_fn = (int(*)())GetProcAddress(dll, "nvmlShutdown");
        ok = init_v2 && dev_idx && mem_info && (init_v2() == 0);
    }
    unsigned long long used_bytes() {
        if (!ok) return 0;
        void* h = nullptr; NVMLMem m{0,0,0};
        if (dev_idx(0, &h) == 0 && mem_info(h, &m) == 0) return m.used;
        return 0;
    }
};

struct Model {
    std::string pack_dir;
    long long pack_total_bytes = 0;
    char* d_arena = nullptr;
    bool stream_weights = false;
    int partial_resident_pct = 0;
    bool layer_stream_mode = false;
    long long weight_cache_budget_bytes = 0, resident_weight_bytes = 0;
    static constexpr size_t LAYER_W_STRIDE = 289406976ULL;
    static constexpr size_t LAYER_W_OFF[6] = {0ULL, 56623104ULL, 75497472ULL, 94371840ULL, 113246208ULL, 201326592ULL};
    void* layer_slots[8] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int ls_slots = 2, ls_next_prefetch = 1;
    unsigned char* host_layer_pinned = nullptr;
    cudaStream_t ls_stream = nullptr;
    cudaEvent_t ls_init_done[8] = {nullptr}, ls_slot_done[8] = {nullptr};
    cudaEvent_t ls_ready[30];
    std::vector<cudaEvent_t> ls_evpool;
    size_t ls_pool_idx = 0;
    int ls_cur_slot = 0;
    int ls_resident_layers = 0;
    size_t host_layer_bytes = 0;
    void* resident_layer_pool = nullptr;
    size_t compact_resident_bytes = 0;

    static bool is_ls_weight(const std::string& name) {
        if (name.size() < 5 || name[0] != 'b') return false;
        size_t dot = name.find('.');
        if (dot == std::string::npos || dot < 2) return false;
        for (size_t i = 1; i < dot; ++i) if (!isdigit((unsigned char)name[i])) return false;
        std::string suf = name.substr(dot);
        return suf == ".qkv.w" || suf == ".selfout.w" || suf == ".cq.w" || suf == ".crossout.w" || suf == ".ff1.w" || suf == ".ff2.w";
    }
    void* dit_w(int li, int slot_idx, const std::string& resident_name) {
        if (!layer_stream_mode) return w(resident_name);
        if (li < ls_resident_layers) return (char*)resident_layer_pool + (size_t)li * LAYER_W_STRIDE + LAYER_W_OFF[slot_idx];
        return (char*)layer_slots[ls_cur_slot] + LAYER_W_OFF[slot_idx];
    }
    void linear_ptr(const void* A, const void* wptr, const std::string& bname, void* out_bf, int M, int N, int K) {
        run_gemm(A, wptr, gemm_c, M, N, K);
        launch_bias_bf16(gemm_c, bname.empty() ? nullptr : w(bname), out_bf, (long long)M * N, N);
    }
    void reset_ls_for_run() {
        if (!layer_stream_mode) return;
        ls_pool_idx = 0;
        for (int i = 0; i < ls_slots; ++i) ls_slot_done[i] = ls_init_done[i];
    }
    void ls_prefetch(int layer_idx, int slot) {
        // layer_idx is an actual layer index in [ls_resident_layers, 30).
        if (layer_idx < ls_resident_layers || layer_idx >= 30) throw std::runtime_error("Bad ls_prefetch layer index");
        size_t slot_host_off = (size_t)(layer_idx - ls_resident_layers) * LAYER_W_STRIDE;
        CK(cudaEventSynchronize(ls_slot_done[slot]));
        CK(cudaMemcpyAsync(layer_slots[slot], host_layer_pinned + slot_host_off,
                           LAYER_W_STRIDE, cudaMemcpyHostToDevice, ls_stream));
        if (ls_pool_idx >= ls_evpool.size()) throw std::runtime_error("Layer stream event pool exhausted");
        cudaEvent_t re = ls_evpool[ls_pool_idx++];
        CK(cudaEventRecord(re, ls_stream));
        ls_ready[layer_idx] = re;
    }
    unsigned char* host_pack = nullptr;
    void* d_wslot = nullptr;
    void* d_wslots[2] = {nullptr, nullptr};
    cudaStream_t copy_stream = nullptr;
    cudaEvent_t init_done[2] = {nullptr, nullptr}, slot_done[2] = {nullptr, nullptr};
    std::vector<cudaEvent_t> evpool;
    size_t evpool_idx = 0;
    int next_wslot = 0, last_wslot = -1;
    std::string last_wname; int last_wslot_cache = -1;
    bool last_streamed = false;
    size_t host_pack_bytes = 0, max_weight_bytes = 0;
    std::unordered_map<std::string, size_t> offsets;
    std::map<std::string, Entry> entries;
    GemmBF16 gemm;

    // Fixed buffers allocated once outside timed loops.
    size_t allocated_sum = 0;
    std::vector<void*> allocs;
    void* alloc(size_t bytes) {
        bytes = (bytes + 255) & ~size_t(255);
        void* p = nullptr;
        CK(cudaMalloc(&p, bytes));
        allocs.push_back(p); allocated_sum += bytes;
        return p;
    }
    void* w(const std::string& name) {
        auto it = offsets.find(name);
        if (it == offsets.end()) throw std::runtime_error("Missing pack tensor: " + name);
        return d_arena + it->second;
    }
    static bool is_matrix_weight(const std::string& name) {
        return name.size() >= 2 && name.compare(name.size() - 2, 2, ".w") == 0;
    }
    void reset_stream_events_for_run() {
        evpool_idx = 0;
        slot_done[0] = init_done[0]; slot_done[1] = init_done[1];
        last_wname.clear(); last_wslot_cache = -1;
        last_streamed = false;
    }
    cudaEvent_t new_pool_event() {
        if (evpool_idx >= evpool.size()) throw std::runtime_error("Streaming event pool exhausted");
        return evpool[evpool_idx++];
    }
    void* weight_dev(const std::string& name) {
        if (!stream_weights) return w(name);
        if (offsets.find(name) != offsets.end()) return w(name);
        if (name == last_wname && last_wslot_cache == 0) return d_wslots[0];
        CK(cudaStreamSynchronize(0));
        CK(cudaMemcpyAsync(d_wslots[0], host_pack + entries.at(name).offset, (size_t)entries.at(name).bytes, cudaMemcpyHostToDevice, 0));
        CK(cudaStreamSynchronize(0));
        last_wname = name; last_wslot_cache = 0;
        return d_wslots[0];
    }
    void linear(const void* A, const std::string& wname, const std::string& bname, void* out_bf, int M, int N, int K) {
        void* c = gemm_c;
        run_gemm(A, weight_dev(wname), c, M, N, K);
        launch_bias_bf16(c, bname.empty() ? nullptr : w(bname), out_bf, (long long)M * N, N);
    }
    void run_gemm(const void* A, const void* B, void* C, int M, int N, int K) {
        GemmBF16::Arguments args(cutlass::gemm::GemmCoord(M, N, K),
            {(const cutlass::bfloat16_t*)A, K},
            {(const cutlass::bfloat16_t*)B, K},
            {(float*)C, N}, {(float*)C, N}, {1.0f, 0.0f});
        cutlass::Status st = gemm(args, nullptr, (cudaStream_t)0);
        if (st != cutlass::Status::kSuccess) {
            throw std::runtime_error("CUTLASS GEMM failed status=" + std::to_string((int)st) + " M=" + std::to_string(M) + " N=" + std::to_string(N) + " K=" + std::to_string(K));
        }
        if (getenv("NATIVE_SYNC_DEBUG")) { CK(cudaStreamSynchronize(0)); } else CK(cudaGetLastError());
    }

    // Device buffers (all activation scratch is preallocated and reused).
    void *d_lq_video = nullptr, *d_noise = nullptr, *d_im2col = nullptr, *gemm_c = nullptr;
    void *hidden = nullptr, *norm = nullptr, *qkv_b = nullptr, *q_rot = nullptr, *k_sp = nullptr, *attn = nullptr;
    void *proj = nullptr, *ff1 = nullptr, *patchA = nullptr, *rec_patch = nullptr, *sr_out = nullptr;
    void *lq_act2 = nullptr, *lq_out = nullptr, *conv1_feat = nullptr, *ctxK = nullptr, *ctxV = nullptr;
    void *nextCacheK = nullptr, *nextCacheV = nullptr, *latents_full = nullptr, *d_meta = nullptr, *d_meta_all = nullptr, *d_out_u8 = nullptr;
        void *h_stage = nullptr, *h_out_u8 = nullptr, *h_meta = nullptr, *h_lat = nullptr;
    size_t h_out_bytes = 0;

    std::vector<cudaEvent_t> ev = std::vector<cudaEvent_t>(128);
    NVMLApi nvml;
    uint64_t nvml_base_used = 0;

    // Diagnostic-only interval profiler (disabled in timed production runs).
    bool prof_enabled = false;
    bool defer_save = false;
    std::vector<unsigned char*> defer_host;
    int prof_step = 0;
    size_t prof_interval_count = 0, prof_ev_next = 0;
    std::vector<cudaEvent_t> prof_pool;
    std::vector<std::pair<int,int>> prof_ev_pairs;
    std::vector<int> prof_stage_ids;
    std::vector<std::string> prof_names = {
        "lq_total", "front_patch_sr", "norms_all", "qkv_linear", "qprep_context", "self_attention",
        "self_out_linear_gate", "norm2_crossq_rms", "cross_attention", "crossout_add",
        "norm3_ff1_gelu", "ff2_residual", "final_norm_proj_unpatch", "decoder_total"
    };
    static const int NUM_PROF_STAGES = 14;
    void enable_profiling() {
        prof_enabled = true;
        prof_pool.resize(40000);
        for (auto& e : prof_pool) CK(cudaEventCreateWithFlags(&e, cudaEventDefault));
    }
    void pstart(int st) {
        if (!prof_enabled) return;
        int e = (int)prof_ev_next++;
        CK(cudaEventRecord(prof_pool[e]));
        prof_ev_pairs.push_back({e, -1});
        prof_stage_ids.push_back(st);
        prof_interval_count++;
    }
    void pend(int st) {
        if (!prof_enabled) return;
        int e = (int)prof_ev_next++;
        CK(cudaEventRecord(prof_pool[e]));
        prof_ev_pairs[prof_interval_count - 1].second = e;
    }
    std::string stage_profile_json() {
        CK(cudaDeviceSynchronize());
        double acc_s0[14] = {0}, acc_body[14] = {0};
        int cnt_s0[14] = {0}, cnt_body[14] = {0};
        for (size_t i = 0; i < prof_ev_pairs.size(); ++i) {
            float ms = 0; CK(cudaEventElapsedTime(&ms, prof_pool[prof_ev_pairs[i].first], prof_pool[prof_ev_pairs[i].second]));
            // Determine whether interval belonged to step 0 using stored flag packed in stage? Track via separate vector below.
        }
        // Re-run using per-interval step vector if present; fallback computes all intervals total only.
        double total[14] = {0}; int cnt[14] = {0};
        for (size_t i = 0; i < prof_ev_pairs.size(); ++i) {
            float ms = 0; cudaEventElapsedTime(&ms, prof_pool[prof_ev_pairs[i].first], prof_pool[prof_ev_pairs[i].second]);
            int st = prof_stage_ids[i]; total[st] += ms / 1000.0; cnt[st]++;
        }
        (void)acc_s0; (void)acc_body; (void)cnt_s0; (void)cnt_body;
        std::ostringstream o; o.precision(7); o << std::fixed << "{";
        for (int i = 0; i < NUM_PROF_STAGES; ++i) { if (i) o << ","; o << "\"" << prof_names[i] << "\":{\"total_s\":" << total[i] << ",\"calls\":" << cnt[i] << "}"; }
        return o.str() + "}";
    }

    struct KVLayer { std::string action; int cap = 0; void *k = nullptr, *v = nullptr; std::vector<int> ids; };
    std::vector<KVLayer> kv;
    struct FDCache { void *k = nullptr, *v = nullptr; int max_tokens = 0; };
    std::vector<FDCache> fd_b_cache, fd_r_cache;
    static constexpr int span = 1200; // 30 x 40 DiT tokens per latent
    static constexpr int fspan = 60 * 80; // FlashDecoder latent token plane (60 x 80)
    static constexpr int PW = 64;     // padded DiT context width (multiple of 32)

    void load_layer_stream_pack() {
        std::ifstream mf(pack_dir + "/pack_manifest.txt");
        if (!mf) throw std::runtime_error("Cannot open pack_manifest.txt");
        std::string magic; long long nent = 0;
        mf >> magic >> nent >> pack_total_bytes;
        if (magic != "RCVPACK1") throw std::runtime_error("Bad pack magic");
        std::vector<Entry> resident_entries;
        std::map<std::string, Entry> all_entries;
        for (long long i = 0; i < nent; ++i) {
            std::string name, dtype; long long off, bytes; mf >> name >> off >> bytes >> dtype;
            Entry e{off, bytes, dtype}; all_entries[name] = e;
            if (!is_ls_weight(name)) resident_entries.push_back(e);
        }
        size_t compact = 0;
        // Map names sorted by original file offset for sequential disk read.
        std::vector<std::pair<long long, std::string>> order;
        for (auto& kv : all_entries) if (!is_ls_weight(kv.first)) order.push_back({kv.second.offset, kv.first});
        std::sort(order.begin(), order.end());
        for (auto& pr : order) {
            Entry e = all_entries[pr.second];
            compact = (compact + 255) & ~size_t(255);
            offsets[pr.second] = compact; compact += (size_t)e.bytes;
        }
        compact = (compact + 255) & ~size_t(255);
        compact_resident_bytes = compact;
        d_arena = (char*)alloc(compact);
        if (ls_slots < 2 || ls_slots > 8) throw std::runtime_error("layer slots must be in [2,8]");
        if (ls_resident_layers < 0 || ls_resident_layers > 28) throw std::runtime_error("layer cache layers must be in [0,28]");
        for (int i = 0; i < ls_slots; ++i) layer_slots[i] = alloc(LAYER_W_STRIDE);
        if (ls_resident_layers > 0) resident_layer_pool = alloc((size_t)ls_resident_layers * LAYER_W_STRIDE);
        resident_weight_bytes = compact + (size_t)(ls_slots + ls_resident_layers) * LAYER_W_STRIDE;

        double t0 = now_s();
        FILE* f = fopen((pack_dir + "/dit_bf16.pack").c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open pack file");
        size_t st_chunk = 64ULL << 20; void* hstage = nullptr;
        CK(cudaHostAlloc(&hstage, st_chunk, cudaHostAllocDefault));
        for (auto& pr : order) {
            Entry e = all_entries[pr.second];
            size_t dst_off = offsets[pr.second];
            CK(cudaStreamSynchronize(0));
            fseek(f, 0, SEEK_SET); // avoid 32-bit seek; use _fseeki64 below
            _fseeki64(f, e.offset, SEEK_SET);
            size_t left = (size_t)e.bytes, done = 0;
            while (left) {
                size_t want = std::min(st_chunk, left);
                if (fread(hstage, 1, want, f) != want) throw std::runtime_error("Short read resident tensor");
                CK(cudaMemcpyAsync(d_arena + dst_off + done, hstage, want, cudaMemcpyHostToDevice, 0));
                CK(cudaStreamSynchronize(0));
                done += want; left -= want;
            }
        }
        CK(cudaFreeHost(hstage));
        // Pinned host pool only for streamed layers; persistent layers live on device and are not pinned on host.
        size_t n_streamed_host = (size_t)(30 - ls_resident_layers);
        host_layer_bytes = n_streamed_host * LAYER_W_STRIDE;
        CK(cudaHostAlloc((void**)&host_layer_pinned, host_layer_bytes, cudaHostAllocDefault));
        const char* wnames[6] = {"qkv.w", "selfout.w", "cq.w", "crossout.w", "ff1.w", "ff2.w"};
        const size_t expected_sz[6] = {56623104ULL, 18874368ULL, 18874368ULL, 18874368ULL, 88080384ULL, 88080384ULL};
        std::vector<unsigned char> persist_buf;
        if (ls_resident_layers > 0) persist_buf.resize(LAYER_W_STRIDE);
        for (int li = 0; li < 30; ++li) {
            bool persist_layer = (li < ls_resident_layers);
            unsigned char* dst_base = persist_layer ? persist_buf.data() : (host_layer_pinned + (size_t)(li - ls_resident_layers) * LAYER_W_STRIDE);
            for (int s = 0; s < 6; ++s) {
                std::string nm = "b" + std::to_string(li) + "." + wnames[s];
                Entry e = all_entries.at(nm);
                if ((size_t)e.bytes != expected_sz[s]) throw std::runtime_error("Layer weight size mismatch");
                _fseeki64(f, e.offset, SEEK_SET);
                if (fread(dst_base + LAYER_W_OFF[s], 1, (size_t)e.bytes, f) != (size_t)e.bytes)
                    throw std::runtime_error("Short read layer stream weight");
            }
            if (persist_layer) {
                CK(cudaMemcpyAsync((char*)resident_layer_pool + (size_t)li * LAYER_W_STRIDE, dst_base,
                                   LAYER_W_STRIDE, cudaMemcpyHostToDevice, 0));
                CK(cudaStreamSynchronize(0));
            }
        }
        fclose(f);
        // Verify no overlap by expected offsets table.
        const size_t expected_off[6] = {0, 56623104ULL, 75497472ULL, 94371840ULL, 113246208ULL, 201326592ULL};
        for (int i = 0; i < 6; ++i) if (LAYER_W_OFF[i] != expected_off[i]) throw std::runtime_error("Bad layer offset table");
        CK(cudaStreamCreateWithFlags(&ls_stream, cudaStreamNonBlocking));
        ls_evpool.resize(512);
        for (auto& e : ls_evpool) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
        for (int i = 0; i < ls_slots; ++i) { CK(cudaEventCreateWithFlags(&ls_init_done[i], cudaEventDisableTiming)); CK(cudaEventRecord(ls_init_done[i], 0)); }
        CK(cudaDeviceSynchronize()); CK(cudaStreamSynchronize(ls_stream));
        last_pack_load_s = now_s() - t0;
    }

    void load_pack() {
        if (layer_stream_mode) { load_layer_stream_pack(); return; }
        std::ifstream mf(pack_dir + "/pack_manifest.txt");
        if (!mf) throw std::runtime_error("Cannot open pack_manifest.txt");
        std::string magic; long long nent = 0;
        mf >> magic >> nent >> pack_total_bytes;
        if (magic != "RCVPACK1") throw std::runtime_error("Bad pack magic");
        size_t compact = 0;
        int matrix_index = 0;
        for (long long i = 0; i < nent; ++i) {
            std::string name, dtype; long long off, bytes;
            mf >> name >> off >> bytes >> dtype;
            entries[name] = {off, bytes, dtype};
            bool matrix = is_matrix_weight(name);
            bool stream_it = matrix && ((matrix_index * 37) % 100 >= partial_resident_pct);
            ++matrix_index;
            if (stream_weights && stream_it) {
                max_weight_bytes = std::max(max_weight_bytes, (size_t)bytes);
            } else {
                compact = (compact + 255) & ~size_t(255);
                offsets[name] = compact;
                compact += (size_t)bytes;
            }
        }
        if (stream_weights) {
            compact = (compact + 255) & ~size_t(255);
            // Allocate compact resident arena and one streaming matrix slot; pack arena is host-side.
            // Temporarily use alloc() via d_arena pointer assignment.
            d_arena = (char*)alloc(compact);
            d_wslot = d_wslots[0] = alloc(max_weight_bytes);
            
            host_pack_bytes = (size_t)pack_total_bytes;
            CK(cudaHostAlloc((void**)&host_pack, host_pack_bytes, cudaHostAllocDefault));
            if (!host_pack) throw std::runtime_error("Cannot allocate pinned host weight pack (9.2 GiB RAM needed)");
            CK(cudaStreamCreateWithFlags(&copy_stream, cudaStreamNonBlocking));
            evpool.resize(16384);
            for (auto& e : evpool) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
            for (int i = 0; i < 2; ++i) {
                CK(cudaEventCreateWithFlags(&init_done[i], cudaEventDisableTiming));
                CK(cudaEventRecord(init_done[i], 0));
            }
            double t0 = now_s();
            FILE* f = fopen((pack_dir + "/dit_bf16.pack").c_str(), "rb");
            if (!f) throw std::runtime_error("Cannot open pack file");
            size_t pos = 0, chunk = 256ULL << 20;
            while (pos < host_pack_bytes) {
                size_t want = std::min(chunk, host_pack_bytes - pos);
                if (fread(host_pack + pos, 1, want, f) != want) throw std::runtime_error("Short read host pack");
                pos += want;
            }
            fclose(f);
            for (const auto& kv : entries) {
                if (offsets.find(kv.first) != offsets.end()) {
                    size_t doff = offsets[kv.first];
                    CK(cudaMemcpy(d_arena + doff, host_pack + kv.second.offset, (size_t)kv.second.bytes, cudaMemcpyHostToDevice));
                }
            }
            CK(cudaDeviceSynchronize());
            CK(cudaStreamSynchronize(copy_stream));
            nvml_base_used = nvml.used_bytes();
            last_pack_load_s = now_s() - t0;
            return;
        }
        double t0 = now_s();
        d_arena = (char*)alloc((size_t)pack_total_bytes);
        size_t chunk = 128ULL << 20;
        CK(cudaHostAlloc(&h_stage, chunk, cudaHostAllocDefault));
        FILE* f = fopen((pack_dir + "/dit_bf16.pack").c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open pack file");
        long long pos = 0;
        while (pos < pack_total_bytes) {
            size_t want = (size_t)std::min<long long>(chunk, pack_total_bytes - pos);
            size_t got = fread(h_stage, 1, want, f);
            if (got != want) throw std::runtime_error("Short read from pack");
            CK(cudaMemcpyAsync(d_arena + pos, h_stage, got, cudaMemcpyHostToDevice, 0));
            CK(cudaStreamSynchronize(0));
            pos += (long long)got;
        }
        fclose(f);
        CK(cudaFreeHost(h_stage)); h_stage = nullptr;
        nvml_base_used = nvml.used_bytes();
        last_pack_load_s = now_s() - t0;
    }
    double last_pack_load_s = 0;

    static std::vector<int> dit_caps(const std::vector<std::string>& actions) {
        std::map<std::string, int> rec = {{"none",0},{"recent_1",1},{"recent_2",2},{"recent_4",4},{"anchor",0},{"recent_2_anchor",2},{"recent_4_anchor",4}};
        std::vector<int> out;
        for (auto& a : actions) out.push_back(rec[a] + (a.find("anchor") != std::string::npos ? 2 : 0));
        return out;
    }

    void init_buffers(bool lq_only) {
        // Resident inputs (copied once before benchmark timing).
        size_t lq_elems = (size_t)3 * 61 * 960 * 1280;
        size_t noise_elems = (size_t)48 * 16 * 60 * 80;
        d_lq_video = alloc(lq_elems * 2);
        d_noise = alloc(noise_elems * 4);
        read_into_device(pack_dir + "/lq_video_bf16.bin", d_lq_video, lq_elems * 2);
        read_into_device(pack_dir + "/noise_fp32.bin", d_noise, noise_elems * 4);

        d_im2col = alloc((size_t)1024 * 73728 * 2);
        gemm_c = alloc((size_t)7200 * 14336 * 4);
        size_t S = (size_t)7200;
        hidden = alloc(S * 3072 * 2); norm = alloc(S * 3072 * 2);
        qkv_b = alloc(S * 9216 * 2); q_rot = alloc(S * 3072 * 2); k_sp = alloc(S * 3072 * 2);
        attn = alloc(S * 3072 * 2); proj = alloc(S * 3072 * 2); ff1 = alloc(S * 14336 * 2);
        patchA = alloc(S * 192 * 2); rec_patch = alloc(S * 3072 * 2); sr_out = attn; // SR branch consumed before attention scratch is live
        lq_act2 = alloc(S * 3072 * 2); lq_out = alloc(S * 3072 * 2);
        conv1_feat = alloc((size_t)16 * 60 * 80 * 2048 * 2); // 16-plane ring holds all causal halo
        ctxK = alloc((size_t)8 * 30 * PW * 3072 * 2); ctxV = alloc((size_t)8 * 30 * PW * 3072 * 2); // B1 max live context planes = 7
        nextCacheK = alloc((size_t)6 * span * 3072 * 2); nextCacheV = alloc((size_t)6 * span * 3072 * 2);
        latents_full = alloc((size_t)48 * 16 * 60 * 80 * 2);
        d_meta = alloc(128 * sizeof(int));
        h_out_bytes = (size_t)61 * 960 * 1280 * 3;
        d_out_u8 = alloc(h_out_bytes);
        CK(cudaHostAlloc(&h_out_u8, h_out_bytes, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_lat, (size_t)48 * 16 * 60 * 80 * 2, cudaHostAllocDefault));
        CK(cudaHostAlloc(&h_meta, 512, cudaHostAllocDefault));

        std::vector<std::string> actions = {
            "none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor",
            "recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor",
            "recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none","recent_2","none","recent_1","none","none"};
        auto caps = dit_caps(actions);
        for (int i = 0; i < 30; ++i) {
            KVLayer l; l.action = actions[i]; l.cap = caps[i];
            if (l.cap > 0) { l.k = alloc((size_t)l.cap * span * 3072 * 2); l.v = alloc((size_t)l.cap * span * 3072 * 2); }
            kv.push_back(l);
        }
        for (int i = 0; i < 12; ++i) { FDCache c; c.max_tokens = fspan; c.k = alloc((size_t)fspan * 128 * 2); c.v = alloc((size_t)fspan * 128 * 2); fd_b_cache.push_back(c); }
        for (int i = 0; i < 2; ++i) { FDCache c; c.max_tokens = 4 * fspan; c.k = alloc((size_t)4 * fspan * 128 * 2); c.v = alloc((size_t)4 * fspan * 128 * 2); fd_r_cache.push_back(c); }

        if (!layer_stream_mode) resident_weight_bytes = (size_t)pack_total_bytes;
        precompute_metadata();
        for (int i = 0; i < 128; ++i) CK(cudaEventCreate(&ev[i]));
        CK(cudaDeviceSynchronize());
    }

    static void read_into_device(const std::string& path, void* dst, size_t expected) {
        FILE* f = fopen(path.c_str(), "rb");
        if (!f) throw std::runtime_error("Cannot open input binary: " + path);
        size_t chunk = 64ULL << 20;
        void* h = malloc(chunk);
        size_t off = 0;
        while (off < expected) {
            size_t want = std::min(chunk, expected - off);
            if (fread(h, 1, want, f) != want) throw std::runtime_error("Short input binary read");
            CK(cudaMemcpyAsync((char*)dst + off, h, want, cudaMemcpyHostToDevice, 0));
            CK(cudaStreamSynchronize(0));
            off += want;
        }
        fclose(f); free(h);
    }

    void precompute_metadata() {
        d_meta_all = alloc(6 * 30 * 64 * sizeof(int));
        std::vector<int> all(6 * 30 * 64, 0);
        std::vector<std::vector<int>> ids(30);
        std::vector<std::string> actions = {
            "none","none","recent_1","none","recent_2","none","recent_2","recent_4","none","recent_2_anchor",
            "recent_4","recent_4_anchor","recent_2","recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor",
            "recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2","none","recent_2","none","recent_1","none","none"};
        int start_lat = 0;
        for (int step = 0; step < 6; ++step) {
            int qt = (step == 0) ? 6 : 2;
            int origin = std::max(0, start_lat + qt - 22);
            int qpos[8] = {0}; for (int t = 0; t < qt; ++t) qpos[t] = start_lat + t - origin;
            for (int li = 0; li < 30; ++li) {
                auto& old = ids[li];
                int ppast = (int)old.size();
                if (ppast + qt > 8) throw std::runtime_error("Context plane arena (8) exceeded");
                std::vector<int> cand = old;
                for (int t = 0; t < qt; ++t) cand.push_back(start_lat + t);
                std::vector<int> sel = retained(cand, actions[li]);
                int* hm = &all[(step * 30 + li) * 64];
                for (int t = 0; t < qt; ++t) hm[t] = qpos[t];
                for (int j = 0; j < ppast; ++j) hm[8 + j] = old[j] - origin;
                for (int t = 0; t < qt; ++t) hm[8 + ppast + t] = qpos[t];
                for (int j = 0; j < (int)sel.size(); ++j) {
                    auto it = std::lower_bound(old.begin(), old.end(), sel[j]);
                    if (it != old.end() && *it == sel[j]) hm[24 + j] = (int)(it - old.begin());
                    else hm[24 + j] = 1000 + (sel[j] - start_lat);
                }
                old = sel;
            }
            start_lat += qt;
        }
        CK(cudaMemcpy(d_meta_all, all.data(), all.size() * sizeof(int), cudaMemcpyHostToDevice));
    }

    struct LQState { int lq_s1 = 0, conv1_seen = 0; };

    static std::pair<int,int> endpoints(int seen, int chunk_len, int stride) {
        int next = ((seen + stride - 1) / stride) * stride;
        int last = ((seen + chunk_len - 1) / stride) * stride;
        return {next, last};
    }

    void run_lq_block(int step, LQState& ls) {
        int rgb_len = (step == 0) ? 21 : 8;
        auto e1 = endpoints(ls.lq_s1, rgb_len, 2);
        int base_e1 = e1.first, num1 = (e1.second - e1.first) / 2 + 1;
        int m1 = num1 * 60 * 80;
        for (int m0 = 0; m0 < m1; m0 += 1024) {
            int mc = std::min(1024, m1 - m0);
            launch_conv1_im2col(d_lq_video, d_im2col, m0, mc, 61, 960, 1280, base_e1);
            run_gemm(d_im2col, weight_dev("lq1.w"), gemm_c, mc, 2048, 27648);
            launch_conv_norm_silu(gemm_c, w("lq1.b"), w("lq1.norm"), conv1_feat, mc, 2048, (long long)(base_e1 / 2) * 4800 + m0, 16);
        }
        ls.lq_s1 += rgb_len;
        auto e2 = endpoints(ls.conv1_seen, num1, 2);
        int base_e2 = e2.first, num2 = (e2.second - e2.first) / 2 + 1;
        int expected_qt = (step == 0) ? 6 : 2;
        if (num2 != expected_qt) throw std::runtime_error("LQ conv2 frame mismatch");
        int m2 = num2 * span;
        for (int m0 = 0; m0 < m2; m0 += 1024) {
            int mc = std::min(1024, m2 - m0);
            launch_conv2_im2col(conv1_feat, d_im2col, m0, mc, base_e2, 16);
            run_gemm(d_im2col, weight_dev("lq2.w"), gemm_c, mc, 3072, 73728);
            launch_conv_norm_silu(gemm_c, w("lq2.b"), w("lq2.norm"), lq_act2, mc, 3072, m0, 0);
        }
        ls.conv1_seen += num1;
        run_gemm(lq_act2, weight_dev("lqout.w"), gemm_c, m2, 3072, 3072);
        launch_bias_bf16(gemm_c, w("lqout.b"), lq_out, (long long)m2 * 3072, 3072);
    }

    static std::vector<int> retained(const std::vector<int>& candidates, const std::string& action) {
        std::map<std::string, int> rec = {{"none",0},{"recent_1",1},{"recent_2",2},{"recent_4",4},{"anchor",0},{"recent_2_anchor",2},{"recent_4_anchor",4}};
        int rw = rec[action];
        std::vector<int> ids = candidates;
        std::sort(ids.begin(), ids.end()); ids.erase(std::unique(ids.begin(), ids.end()), ids.end());
        std::vector<bool> keep(ids.size(), false);
        for (int j = std::max(0, (int)ids.size() - rw); j < (int)ids.size(); ++j) keep[j] = true;
        if (action.find("anchor") != std::string::npos) {
            std::vector<int> anc;
            for (int i = 0; i < (int)ids.size(); ++i) if (ids[i] >= 5 && (ids[i] - 5) % 6 == 0) anc.push_back(i);
            for (int j = std::max(0, (int)anc.size() - 2); j < (int)anc.size(); ++j) keep[anc[j]] = true;
        }
        std::vector<int> out;
        for (int i = 0; i < (int)ids.size(); ++i) if (keep[i]) out.push_back(ids[i]);
        return out;
    }

    void run_dit_video() {
        for (auto& l : kv) l.ids.clear();
        LQState ls;
        int latent_offset = 0;
        std::vector<int> noff(6, 0);
        int p_elems = 48 * 6 * 60 * 80, b_elems = 48 * 2 * 60 * 80;
        noff[0] = 0;
        for (int i = 1; i < 6; ++i) noff[i] = noff[i - 1] + (i == 1 ? p_elems : b_elems);

        CK(cudaEventRecord(ev[102]));
        for (int step = 0; step < 6; ++step) {
            if (layer_stream_mode) {
                int n_streamed = 30 - ls_resident_layers;
                int init_layers = std::min(ls_slots - 1, n_streamed);
                for (int s = 0; s < init_layers; ++s) ls_prefetch(ls_resident_layers + s, s % ls_slots);
                ls_next_prefetch = init_layers;
            }
            int qt = (step == 0) ? 6 : 2;
            int n_tok = qt * span;
            int start_lat = latent_offset;
            CK(cudaEventRecord(ev[2 * step]));
            CK(cudaEventRecord(ev[40 + 2 * step]));
            pstart(0);
            run_lq_block(step, ls);
            pend(0);
            CK(cudaEventRecord(ev[40 + 2 * step + 1]));

            pstart(1);
            const float* noise_ptr = (const float*)((char*)d_noise + (long long)noff[step] * 4);
            launch_patchify_f32(noise_ptr, patchA, qt, 60, 80);
            linear(patchA, "patch.w", "patch.b", hidden, n_tok, 3072, 192);
            if (step == 0) launch_patchify_bf16(latents_full, patchA, qt, 0, 16, 60, 80, true);
            else launch_patchify_bf16(latents_full, patchA, qt, start_lat - 2, 16, 60, 80, false);
            linear(patchA, "patch.w", "patch.b", rec_patch, n_tok, 3072, 192);
            linear(rec_patch, "sr.w", "sr.b", sr_out, n_tok, 3072, 3072);
            launch_add_bf16(hidden, lq_out, norm, (long long)n_tok * 3072);
            launch_add_bf16(norm, sr_out, hidden, (long long)n_tok * 3072);
            pend(1);

            int origin = std::max(0, start_lat + qt - 22);
            int qpos[8] = {0};
            for (int t = 0; t < qt; ++t) qpos[t] = start_lat + t - origin;

            for (int li = 0; li < 30; ++li) {
                KVLayer& L = kv[li];
                int ppast = (int)L.ids.size();
                std::vector<int> sel;
                int* mptr = (int*)((char*)d_meta_all + (step * 30 + li) * 64 * sizeof(int));
                if (layer_stream_mode && li >= ls_resident_layers) { ls_cur_slot = (li - ls_resident_layers) % ls_slots; CK(cudaStreamWaitEvent(0, ls_ready[li], 0)); }
                // Derive selected count from retained ids (same deterministic host schedule, no H2D copy).
                {
                    std::vector<int> cand = L.ids; for (int t = 0; t < qt; ++t) cand.push_back(start_lat + t);
                    sel = retained(cand, L.action);
                }

                std::string p = "b" + std::to_string(li) + ".";
                const float* mod = (const float*)w(p + "mod");
                pstart(2);
                launch_ln_mod(hidden, nullptr, nullptr, mod + 0, mod + 3072, norm, n_tok, 3072, 1e-6f);
                pend(2); pstart(3);
                linear_ptr(norm, dit_w(li, 0, p + "qkv.w"), p + "qkv.b", qkv_b, n_tok, 9216, 3072);
                pend(3); pstart(4);
                launch_dit_q_prep(qkv_b, w(p + "nq"), w(p + "nk"), w("spatial.cos"), w("spatial.sin"),
                                  w("temporal.cos"), w("temporal.sin"), mptr, n_tok, span, 30, 40, q_rot, k_sp);
                launch_dit_context(L.k ? L.k : ctxK, L.v ? L.v : ctxV, k_sp, qkv_b,
                                   (int*)(mptr + 8), w("temporal.cos"), w("temporal.sin"),
                                   ctxK, ctxV, ppast, qt, 30, 40, PW, span);
                pend(4); pstart(5);
                launch_self_attention_dit(q_rot, ctxK, ctxV, attn, qt, 30, 40, PW, ppast + qt, 24, 22, 40);
                pend(5);
                pstart(4);
                if (!sel.empty()) {
                    launch_commit_dit_cache(L.k ? L.k : ctxK, L.v ? L.v : ctxV, k_sp, qkv_b,
                                            (int*)(mptr + 24), nextCacheK, nextCacheV,
                                            (int)sel.size(), 30, 40, span);
                    size_t cb = (size_t)sel.size() * span * 3072 * 2;
                    CK(cudaMemcpyAsync(L.k, nextCacheK, cb, cudaMemcpyDeviceToDevice, 0));
                    CK(cudaMemcpyAsync(L.v, nextCacheV, cb, cudaMemcpyDeviceToDevice, 0));
                }
                L.ids = sel;
                pend(4);

                pstart(6);
                linear_ptr(attn, dit_w(li, 1, p + "selfout.w"), p + "selfout.b", proj, n_tok, 3072, 3072);
                launch_gated_residual(hidden, proj, mod + 2 * 3072, n_tok, 3072);
                pend(6); pstart(7);

                launch_ln_mod(hidden, w(p + "ln2w"), w(p + "ln2b"), nullptr, nullptr, norm, n_tok, 3072, 1e-6f);
                linear_ptr(norm, dit_w(li, 2, p + "cq.w"), p + "cq.b", q_rot, n_tok, 3072, 3072);
                launch_rms_rows(q_rot, norm, w(p + "cnq"), n_tok, 3072, 3072, 3072, 1e-6f);
                pend(7); pstart(8);
                launch_cross_attention_dit(norm, w(p + "crossk"), w(p + "crossv"), attn, qt, 30, 40, 24, 512);
                pend(8); pstart(9);
                linear_ptr(attn, dit_w(li, 3, p + "crossout.w"), p + "crossout.b", proj, n_tok, 3072, 3072);
                launch_add_bf16(hidden, proj, hidden, (long long)n_tok * 3072);
                pend(9); pstart(10);

                launch_ln_mod(hidden, nullptr, nullptr, mod + 3 * 3072, mod + 4 * 3072, norm, n_tok, 3072, 1e-6f);
                run_gemm(norm, dit_w(li, 4, p + "ff1.w"), gemm_c, n_tok, 14336, 3072);
                launch_gelu_bias(gemm_c, w(p + "ff1.b"), ff1, (long long)n_tok * 14336, 14336);
                pend(10); pstart(11);
                run_gemm(ff1, dit_w(li, 5, p + "ff2.w"), gemm_c, n_tok, 3072, 14336);
                launch_ffn_residual(gemm_c, w(p + "ff2.b"), hidden, mod + 5 * 3072, n_tok, 3072);
                pend(11);
                if (layer_stream_mode && li >= ls_resident_layers) {
                    // Slot finish event for this layer's compute on compute stream.
                    if (ls_pool_idx >= ls_evpool.size()) throw std::runtime_error("Layer stream slot event pool exhausted");
                    cudaEvent_t de = ls_evpool[ls_pool_idx++];
                    CK(cudaEventRecord(de, 0));
                    ls_slot_done[ls_cur_slot] = de;
                    if (ls_next_prefetch < 30 - ls_resident_layers) {
                        ls_prefetch(ls_resident_layers + ls_next_prefetch, ls_next_prefetch % ls_slots);
                        ++ls_next_prefetch;
                    }
                }
            }

            launch_ln_mod(hidden, nullptr, nullptr, w("out.shift"), w("out.scale"), norm, n_tok, 3072, 1e-6f);
            run_gemm(norm, weight_dev("projout.w"), gemm_c, n_tok, 192, 3072);
            launch_dit_unpatch_noise(gemm_c, w("projout.b"), noise_ptr, latents_full, qt, start_lat, 60 * 80, 60, 80);
            CK(cudaEventRecord(ev[2 * step + 1]));
            latent_offset += qt;
        }
        CK(cudaEventRecord(ev[103]));
    }

    void run_fd_block(bool backbone, int layer_idx, void* hbuf, int QT, int Pprev) {
        int cur_planes = backbone ? 1 : 4;
        int rows = QT * fspan;
        int cur_tokens = cur_planes * fspan;
        FDCache& C = backbone ? fd_b_cache[layer_idx] : fd_r_cache[layer_idx];
        std::string p = std::string(backbone ? "fdb." : "fdr.") + std::to_string(layer_idx) + ".";
        int PW_fd = 96;
        launch_rms_rows(hbuf, norm, w(p + "anorm"), rows, 512, 512, 512, 1e-5f);
        run_gemm(norm, weight_dev(p + "qkv.w"), gemm_c, rows, 768, 512);
        launch_bias_bf16(gemm_c, w(p + "qkv.b"), qkv_b, (long long)rows * 768, 768);
        launch_fd_kv_norm(qkv_b, w(p + "kn"), w(p + "vn"), rows, 1e-5f);
        launch_fd_q_rope(qkv_b, w("fd.rope.cos"), w("fd.rope.sin"), q_rot, rows, fspan, 60, 80, Pprev);
        launch_fd_context(C.k, C.v, qkv_b, w("fd.rope.cos"), w("fd.rope.sin"), ctxK, ctxV,
                          Pprev, cur_planes, 60, 80, PW_fd);
        launch_self_attention_fd(q_rot, ctxK, ctxV, attn, QT, 60, 80, PW_fd, Pprev + cur_planes);
        linear(attn, p + "ao.w", p + "ao.b", proj, rows, 512, 512);
        launch_add_bf16(hbuf, proj, hbuf, (long long)rows * 512);

        launch_rms_rows(hbuf, norm, w(p + "fnorm"), rows, 512, 512, 512, 1e-5f);
        run_gemm(norm, weight_dev(p + "gu.w"), gemm_c, rows, 4096, 512);
        launch_swiglu_bias(gemm_c, w(p + "gu.b"), ff1, rows, 2048);
        run_gemm(ff1, weight_dev(p + "down.w"), gemm_c, rows, 512, 2048);
        launch_bias_bf16(gemm_c, w(p + "down.b"), proj, (long long)rows * 512, 512);
        launch_add_bf16(hbuf, proj, hbuf, (long long)rows * 512);
        launch_fd_commit_cache(qkv_b, C.k, C.v, cur_tokens);
    }

    void run_decoder_video() {
        const int H = 60, W = 80, PW_fd = 96; (void)PW_fd;
        for (int t = 0; t < 16; ++t) {
            CK(cudaEventRecord(ev[60 + 2 * t]));
            // Buffers reuse post-DiT scratch; DiT activations are no longer live.
            void* fd_lat = rec_patch;          // fspan*48
            void* stem_in = qkv_b;             // 4*fspan*768
            void* stem_feat = proj;            // 4*fspan*48
            void* early_in = patchA;           // fspan*192 (fits 7200*192)
            void* early = lq_out;              // fspan*512
            void* late = lq_act2;              // 4*fspan*512
            launch_fd_latent_prep(latents_full, w("fd.mean"), w("fd.std"), fd_lat, t, H, W);
            launch_fd_stem_input(d_lq_video, stem_in, t, H, W, 61);
            run_gemm(stem_in, weight_dev("fd.lr_stem.w"), gemm_c, 4 * fspan, 48, 768);
            launch_bias_bf16(gemm_c, w("fd.lr_stem.b"), stem_feat, (long long)4 * fspan * 48, 48);
            launch_fd_early_pack(stem_feat, early_in, H, W);
            run_gemm(early_in, weight_dev("fd.lr_early.w"), gemm_c, fspan, 512, 192);
            launch_bias_bf16(gemm_c, nullptr, early, (long long)fspan * 512, 512);
            run_gemm(stem_feat, weight_dev("fd.lr_late.w"), gemm_c, 4 * fspan, 512, 48);
            launch_bias_bf16(gemm_c, nullptr, late, (long long)4 * fspan * 512, 512);

            linear(fd_lat, "fd.latent_proj.w", "fd.latent_proj.b", sr_out, fspan, 512, 48);
            launch_add_bf16(sr_out, early, hidden, (long long)fspan * 512);
            int pp_b = (t == 0) ? 0 : 1;
            for (int i = 0; i < 12; ++i) run_fd_block(true, i, hidden, 1, pp_b);

            linear(hidden, "fd.tp.w", "fd.tp.b", rec_patch, fspan, 2048, 512);
            launch_fd_temporal_reorder_add(rec_patch, late, hidden, fspan);
            int pp_r = (t == 0) ? 0 : 4;
            for (int i = 0; i < 2; ++i) run_fd_block(false, i, hidden, 4, pp_r);

            run_gemm(hidden, weight_dev("fd.sp0.w"), gemm_c, 4 * fspan, 2048, 512);
            launch_bias_silu(gemm_c, w("fd.sp0.b"), ff1, (long long)4 * fspan * 2048, 2048);
            run_gemm(ff1, weight_dev("fd.sp2.w"), gemm_c, 4 * fspan, 768, 2048);
            launch_bias_bf16(gemm_c, w("fd.sp2.b"), qkv_b, (long long)4 * fspan * 768, 768);
            launch_fd_pixels_u8(qkv_b, d_out_u8, t, fspan, 1280);
            CK(cudaEventRecord(ev[60 + 2 * t + 1]));
        }
    }

    struct RunResult {
        double loop_wall = 0, total_gpu = 0, dit_gpu = 0, lq_gpu = 0, dec_gpu = 0;
        std::vector<double> dit_steps, lq_steps, dec_steps;
        uint64_t fnv = 0;
        size_t free_after = 0, total_mem = 0;
    };

    void run_once(bool save_output_file, const std::string& out_path, RunResult& rr, int steady_idx = -1) {
        CK(cudaDeviceSynchronize());
        if (stream_weights) reset_stream_events_for_run();
        reset_ls_for_run();
        double wall0 = now_s();
        CK(cudaEventRecord(ev[101]));
        run_dit_video();
        CK(cudaEventRecord(ev[104]));
        run_decoder_video();
        CK(cudaEventRecord(ev[105]));
        CK(cudaMemcpyAsync(h_out_u8, d_out_u8, h_out_bytes, cudaMemcpyDeviceToHost, 0));
        CK(cudaEventRecord(ev[106]));
        CK(cudaEventSynchronize(ev[106]));
        double wall1 = now_s();
        rr.loop_wall = wall1 - wall0;
        float ms = 0;
        CK(cudaEventElapsedTime(&ms, ev[101], ev[106])); rr.total_gpu = ms / 1000.0;
        CK(cudaEventElapsedTime(&ms, ev[102], ev[103])); rr.dit_gpu = ms / 1000.0;
        CK(cudaEventElapsedTime(&ms, ev[104], ev[105])); rr.dec_gpu = ms / 1000.0;
        rr.dit_steps.clear(); rr.lq_steps.clear(); rr.dec_steps.clear();
        for (int i = 0; i < 6; ++i) {
            cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]); rr.dit_steps.push_back(ms / 1000.0);
            cudaEventElapsedTime(&ms, ev[40 + 2 * i], ev[40 + 2 * i + 1]); rr.lq_steps.push_back(ms / 1000.0);
        }
        for (int i = 0; i < 16; ++i) { cudaEventElapsedTime(&ms, ev[60 + 2 * i], ev[60 + 2 * i + 1]); rr.dec_steps.push_back(ms / 1000.0); }
        if (save_output_file && defer_save && steady_idx >= 0) {
            CK(cudaMemcpy(defer_host[steady_idx], d_out_u8, h_out_bytes, cudaMemcpyDeviceToHost));
        } else if (save_output_file) {
            FILE* f = fopen(out_path.c_str(), "wb");
            if (!f) throw std::runtime_error("Cannot write output: " + out_path);
            if (fwrite(h_out_u8, 1, h_out_bytes, f) != h_out_bytes) throw std::runtime_error("Short output write");
            fclose(f);
            size_t lat_bytes = (size_t)48 * 16 * 60 * 80 * 2;
            CK(cudaMemcpy(h_lat, latents_full, lat_bytes, cudaMemcpyDeviceToHost));
            std::string lp = out_path + ".latents_bf16";
            FILE* lf = fopen(lp.c_str(), "wb");
            if (lf) { fwrite(h_lat, 1, lat_bytes, lf); fclose(lf); }
        }
        uint64_t h = 1469598103934665603ULL;
        const uint8_t* p = (const uint8_t*)h_out_u8;
        for (size_t i = 0; i < h_out_bytes; i += 4096) { h ^= p[i]; h *= 1099511628211ULL; }
        h ^= (uint8_t)p[h_out_bytes - 1]; rr.fnv = h;
        size_t total = 0; CK(cudaMemGetInfo((size_t*)&rr.free_after, &total)); rr.total_mem = total;
    }

    void run_lq_only(const std::string& out_path) {
        LQState ls;
        int dst_row = 0;
        size_t bytes_total = 0;
        std::vector<uint8_t> host;
        for (int s = 0; s < 6; ++s) {
            run_lq_block(s, ls);
            int qt = s == 0 ? 6 : 2, rows = qt * span;
            size_t bytes = (size_t)rows * 3072 * 2;
            size_t old = host.size(); host.resize(old + bytes);
            CK(cudaMemcpyAsync(host.data() + old, lq_out, bytes, cudaMemcpyDeviceToHost, 0));
            CK(cudaStreamSynchronize(0));
            dst_row += rows; bytes_total += bytes;
        }
        FILE* f = fopen(out_path.c_str(), "wb");
        if (!f || fwrite(host.data(), 1, host.size(), f) != host.size()) throw std::runtime_error("Cannot write LQ dump");
        fclose(f);
        (void)bytes_total;
    }
};

static double median(std::vector<double> v) {
    if (v.empty()) return 0;
    std::sort(v.begin(), v.end());
    size_t n = v.size();
    return n % 2 ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}
static double vmin(const std::vector<double>& v) { return *std::min_element(v.begin(), v.end()); }
static double vmax(const std::vector<double>& v) { return *std::max_element(v.begin(), v.end()); }
static std::string jarr(const std::vector<double>& v) {
    std::ostringstream os; os.precision(8); os << std::fixed << "[";
    for (size_t i = 0; i < v.size(); ++i) { if (i) os << ","; os << v[i]; }
    return os.str() + "]";
}
static std::string uarr(const std::vector<uint64_t>& v) {
    std::ostringstream os; os << "["; for (size_t i=0;i<v.size();++i){if(i)os<<",";os<<v[i];} return os.str()+"]";
}

int main(int argc, char** argv) {
    std::string pack_dir = "native_cuda/pack", json_path, out_prefix, lq_out;
    int warmups = 2, runs = 3, partial_pct = 0;
    long long budget_mib = 0, weight_cache_budget_mib = 0, l2_persist_mib = 0; int layer_cache_layers_cli = 0, sim_int8_group = 0, sim_int8_lq = 0;
    int layer_slots_cli = 2;
    bool lq_only = false, stream_weights = false, profile_stages = false, layer_stream_flag = false, defer_save_flag = false;     for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { if (i + 1 >= argc) throw std::runtime_error("Missing arg after " + a); return argv[++i]; };
        if (a == "--pack-dir") pack_dir = next();
        else if (a == "--json") json_path = next();
        else if (a == "--output-prefix") out_prefix = next();
        else if (a == "--warmups") warmups = std::stoi(next());
        else if (a == "--runs") runs = std::stoi(next());
        else if (a == "--lq-only") lq_only = true;
        else if (a == "--profile-stages") profile_stages = true;
        else if (a == "--old-attn") set_fast_attention(0);
        else if (a == "--lq-out") lq_out = next();
        else if (a == "--budget-mib") budget_mib = std::stoll(next());
        else if (a == "--layer-stream") layer_stream_flag = true;
        else if (a == "--defer-save") defer_save_flag = true;
        else if (a == "--sim-int8-group") sim_int8_group = std::stoi(next());
        else if (a == "--sim-int8-lq") sim_int8_lq = 1;
        else if (a == "--layer-slots") layer_slots_cli = std::stoi(next());
        else if (a == "--layer-cache-layers") layer_cache_layers_cli = std::stoi(next());
        else if (a == "--weight-cache-budget-mib") weight_cache_budget_mib = std::stoll(next());
        else if (a == "--l2-persist-mib") l2_persist_mib = std::stoll(next());
        else if (a == "--stream-weights") stream_weights = true;
        else if (a == "--partial-resident-pct") { partial_pct = std::stoi(next()); stream_weights = true; }
        else if (a == "--device-info") {
            int dev = 0; cudaDeviceProp p{}; CK(cudaGetDeviceProperties(&p, dev));
            int drv = 0, rt = 0; cudaDriverGetVersion(&drv); cudaRuntimeGetVersion(&rt);
            printf("{\"name\":\"%s\",\"cc\":\"%d.%d\",\"sms\":%d,\"total_mib\":%.1f,\"driver\":%d,\"runtime\":%d}\n",
                   p.name, p.major, p.minor, p.multiProcessorCount, p.totalGlobalMem / 1048576.0, drv, rt);
            return 0;
        }
    }
    try {
        double proc_t0 = now_s();
        CK(cudaFree(0));
        Model m; m.pack_dir = pack_dir; m.stream_weights = stream_weights; m.partial_resident_pct = partial_pct; m.nvml.load();
        m.defer_save = defer_save_flag;
        m.layer_stream_mode = layer_stream_flag; m.ls_slots = layer_slots_cli; m.ls_resident_layers = layer_stream_flag ? layer_cache_layers_cli : 0;
        m.weight_cache_budget_bytes = weight_cache_budget_mib * 1048576LL;
        if (l2_persist_mib >= 0) CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, (size_t)(l2_persist_mib * 1048576LL)));
        size_t actual_l2_limit = 0; cudaDeviceGetLimit(&actual_l2_limit, cudaLimitPersistingL2CacheSize);
        double nvml_before = m.nvml.used_bytes() / 1048576.0;
        m.load_pack();
        if (sim_int8_group > 0) {
            const char* ws[6] = {"qkv.w","selfout.w","cq.w","crossout.w","ff1.w","ff2.w"};
            const int NN[6] = {9216,3072,3072,3072,14336,3072};
            const int KK[6] = {3072,3072,3072,3072,3072,14336};
            for (int li = 0; li < 30; ++li) for (int j = 0; j < 6; ++j) {
                std::string nm = "b" + std::to_string(li) + "." + ws[j];
                launch_sim_int8_quant((char*)m.d_arena + m.offsets[nm], NN[j], KK[j], sim_int8_group);
            }
            CK(cudaDeviceSynchronize());
        }
        if (sim_int8_lq) {
            int g = sim_int8_group > 0 ? sim_int8_group : 128;
            launch_sim_int8_quant((char*)m.d_arena + m.offsets["lq1.w"], 2048, 27648, g);
            launch_sim_int8_quant((char*)m.d_arena + m.offsets["lq2.w"], 3072, 73728, g);
            launch_sim_int8_quant((char*)m.d_arena + m.offsets["lqout.w"], 3072, 3072, g);
            CK(cudaDeviceSynchronize());
        }
        m.init_buffers(lq_only);
        if (m.defer_save && !out_prefix.empty()) {
            m.defer_host.resize(runs, nullptr);
            for (int i = 0; i < runs; ++i) CK(cudaHostAlloc((void**)&m.defer_host[i], m.h_out_bytes, cudaHostAllocDefault));
        }
        double load_s = now_s() - proc_t0;
        size_t free_init = 0, total_init = 0; CK(cudaMemGetInfo(&free_init, &total_init));
        double budget_check_bytes = (double)m.allocated_sum;
        bool budget_ok = (!budget_mib || budget_check_bytes <= (size_t)budget_mib * 1048576ULL) &&
                         (!m.weight_cache_budget_bytes || m.resident_weight_bytes <= (size_t)m.weight_cache_budget_bytes);

        if (profile_stages) {
            m.enable_profiling();
            Model::RunResult rr; m.run_once(false, "", rr);
            std::ostringstream pj;
            pj << "{\"loop_s\":" << rr.loop_wall << ",\"dit_s\":" << rr.dit_gpu << ",\"dec_s\":" << rr.dec_gpu << ",\"stages\":" << m.stage_profile_json() << "}\n";
            if (!json_path.empty()) { std::ofstream po(json_path); po << pj.str(); }
            std::cout << pj.str(); return 0;
        }

        std::atomic<bool> stop_mon{false};
        std::atomic<uint64_t> peak_nvml{0};
        std::thread mon;
        if (m.nvml.ok) {
            peak_nvml = m.nvml.used_bytes();
            mon = std::thread([&]() { while (!stop_mon.load()) { uint64_t u = m.nvml.used_bytes(); uint64_t old = peak_nvml; while (u > old && !peak_nvml.compare_exchange_weak(old, u)) {} std::this_thread::sleep_for(std::chrono::milliseconds(25)); } });
        }

        std::vector<Model::RunResult> warm, steady;
        if (lq_only) {
            if (lq_out.empty()) lq_out = "native_cuda/outputs/lq_native.u16";
            m.run_lq_only(lq_out);
        } else {
            for (int i = 0; i < warmups; ++i) { Model::RunResult r; m.run_once(false, "", r); warm.push_back(r); fprintf(stderr, "[native] warmup %d loop=%.4f dit=%.4f dec=%.4f\n", i, r.loop_wall, r.dit_gpu, r.dec_gpu); }
            for (int i = 0; i < runs; ++i) {
                std::string op = out_prefix.empty() ? "" : (out_prefix + ".steady_" + std::to_string(i) + ".u8");
                Model::RunResult r; m.run_once(!op.empty(), op, r, i); steady.push_back(r);
                fprintf(stderr, "[native] steady %d loop=%.4f gpu=%.4f dit=%.4f lq=%.4f dec=%.4f\n", i, r.loop_wall, r.total_gpu, r.dit_gpu, r.lq_gpu, r.dec_gpu);
            }
        }
        if (m.defer_save && !out_prefix.empty()) {
            for (int i = 0; i < runs; ++i) {
                std::string op = out_prefix + ".steady_" + std::to_string(i) + ".u8";
                FILE* f = fopen(op.c_str(), "wb");
                if (!f) throw std::runtime_error("Cannot write deferred output");
                if (fwrite(m.defer_host[i], 1, m.h_out_bytes, f) != m.h_out_bytes) throw std::runtime_error("Short deferred write");
                fclose(f);
            }
        }
        stop_mon.store(true); if (mon.joinable()) mon.join();
        size_t free_end = 0, total_end = 0; CK(cudaMemGetInfo(&free_end, &total_end));

        std::vector<double> loops, dits, decs, totg, lqs;
        std::vector<uint64_t> hashes;
        for (auto& r : steady) { loops.push_back(r.loop_wall); dits.push_back(r.dit_gpu); decs.push_back(r.dec_gpu); totg.push_back(r.total_gpu); lqs.push_back(r.lq_steps.empty() ? 0.0 : std::accumulate(r.lq_steps.begin(), r.lq_steps.end(), 0.0)); hashes.push_back(r.fnv); }
        bool all_hash_equal = true;
        for (auto h : hashes) if (h != hashes[0]) all_hash_equal = false;
        size_t budget_mib_out = budget_mib;
        std::ostringstream js;
        js.precision(8); js << std::fixed;
        js << "{\n  \"backend\":\"native_cuda_cutlass_wmma\",\n  \"pack_load_s\":" << m.last_pack_load_s
           << ",\"process_to_ready_s\":" << load_s << ",\"nvml_before_load_mib\":" << nvml_before
           << ",\"allocated_cuda_bytes_sum\":" << (uint64_t)m.allocated_sum
           << ",\"allocated_cuda_gib\":" << (double)m.allocated_sum / 1073741824.0
           << ",\"cuda_free_after_load_mib\":" << free_init / 1048576.0
           << ",\"cuda_total_mib\":" << total_init / 1048576.0
           << ",\"cuda_free_end_mib\":" << free_end / 1048576.0
           << ",\"nvml_peak_used_mib\":" << peak_nvml.load() / 1048576.0
           << ",\"weight_streaming\":" << (stream_weights || layer_stream_flag ? "true" : "false")
           << ",\"layer_weight_streaming\":" << (layer_stream_flag ? "true" : "false")
           << ",\"resident_weight_cache_bytes\":" << (uint64_t)m.resident_weight_bytes
           << ",\"resident_weight_cache_gib\":" << (double)m.resident_weight_bytes / 1073741824.0
           << ",\"weight_cache_budget_bytes\":" << m.weight_cache_budget_bytes
           << ",\"l2_persist_limit_bytes\":" << (uint64_t)actual_l2_limit
           << ",\"layer_cache_resident_layers\":" << m.ls_resident_layers
           << ",\"partial_resident_pct\":" << partial_pct
           << ",\"host_weight_pack_mib\":" << (m.host_pack_bytes + m.host_layer_bytes) / 1048576.0
           << ",\"pinned_host_bytes\":" << (uint64_t)((m.h_out_u8 ? (m.h_out_bytes + (size_t)48*16*60*80*2 + 512) : 0) + m.host_pack_bytes + m.host_layer_bytes + (m.defer_host.empty() ? 0ULL : (uint64_t)(m.defer_host.size() * m.h_out_bytes)))
           << ",\"defer_save\":" << (m.defer_save ? "true" : "false")
           << ",\"budget_mib\":" << budget_mib_out << ",\"budget_ok\":" << (budget_ok ? "true" : "false")
           << ",\"sim_int8_group\":" << sim_int8_group << ",\"sim_int8_lq\":" << (sim_int8_lq ? "true" : "false")
           << ",\"defer_save_host_pinned_bytes\":" << (uint64_t)(m.defer_host.empty() ? 0 : m.defer_host.size() * m.h_out_bytes)
           << ",\"lq_only\":" << (lq_only ? "true" : "false")
           << ",\"warmups_loop_s\":" << "[";
        for (size_t i = 0; i < warm.size(); ++i) { if (i) js << ","; js << warm[i].loop_wall; }
        js << "],\"steady_loop_wall_s\":{\"median\":" << median(loops) << ",\"min\":" << vmin(loops.empty() ? std::vector<double>(1,0) : loops)
           << ",\"max\":" << vmax(loops.empty() ? std::vector<double>(1,0) : loops) << ",\"values\":" << jarr(loops) << "}"
           << ",\"steady_total_gpu_s\":" << jarr(totg)
           << ",\"dit_gpu_s\":{\"median\":" << (dits.empty()?0:median(dits)) << ",\"values\":" << jarr(dits) << "}"
           << ",\"decoder_gpu_s\":{\"median\":" << (decs.empty()?0:median(decs)) << ",\"values\":" << jarr(decs) << "}"
           << ",\"steady_lq_gpu_s\":" << jarr(lqs)
           << ",\"fps_from_loop_median\":" << (loops.empty() ? 0 : 61.0 / median(loops))
           << ",\"steady_fnv\":" << uarr(hashes) << ",\"all_steady_fnv_equal\":" << (all_hash_equal ? "true" : "false")
           << ",\"dit_step_values_first_steady_s\":" << (steady.empty() ? "[]" : jarr(steady[0].dit_steps))
           << ",\"decoder_step_values_first_steady_s\":" << (steady.empty() ? "[]" : jarr(steady[0].dec_steps))
           << "\n}\n";
        if (!json_path.empty()) { std::ofstream o(json_path); o << js.str(); }
        std::cout << js.str();
        if (!budget_ok) {
            fprintf(stderr, "Budget exceeded: allocated %.1f / budget %lld MiB; resident weight cache %.1f / weight cache budget %.1f MiB\n", budget_check_bytes / 1048576.0, budget_mib, m.resident_weight_bytes / 1048576.0, m.weight_cache_budget_bytes / 1048576.0);
            return 42;
        }
        return 0;
    } catch (const std::exception& e) {
        fprintf(stderr, "FATAL: %s\n", e.what());
        return 2;
    }
}
