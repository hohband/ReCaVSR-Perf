// =============================================================================
// ReCaVSR Native CUDA Executor (sm_120 RTX 5060 Ti 16 GB)
// ZERO external runtime inference libraries:
//   - No PyTorch, no ONNX Runtime, no TensorRT, no cuBLAS, no cuDNN, no Triton
//   - Links only CUDA static runtime (-cudart static) and Windows/driver libs
// =============================================================================

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

#include "kernels_misc.cuh"
#include "kernels_gemm.cuh"
#include "kernels_w8a16.cuh"
#include "kernels_attn.cuh"
#include "kernels_attn_fast.cuh"
#include "kernels_ops.cuh"

#define CUDA_CHECK(call)                                                        \
    do {                                                                        \
        cudaError_t _e = (call);                                                \
        if (_e != cudaSuccess) {                                                \
            fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,       \
                    cudaGetErrorString(_e));                                    \
            exit(1);                                                            \
        }                                                                       \
    } while (0)

// -----------------------------------------------------------------------------
// Tiny zero-dep manifest parser (matches pack_weights.py JSON format)
// -----------------------------------------------------------------------------
struct TensorEntry {
    std::string name;
    int64_t offset = 0;
    int64_t bytes = 0;
    int dtype_code = 0; // 0=f32, 1=bf16, 2=f16, 3=e4m3, 4=i8
    std::vector<int64_t> shape;
};

static std::string read_text_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) { fprintf(stderr, "Cannot open %s\n", path.c_str()); exit(1); }
    return std::string((std::istreambuf_iterator<char>(ifs)),
                       std::istreambuf_iterator<char>());
}

static bool extract_string(const std::string& s, size_t pos, const char* key, std::string& out) {
    size_t k = s.find(key, pos);
    if (k == std::string::npos) return false;
    size_t q1 = s.find('"', k + strlen(key));
    if (q1 == std::string::npos) return false;
    size_t q2 = s.find('"', q1 + 1);
    if (q2 == std::string::npos) return false;
    out = s.substr(q1 + 1, q2 - q1 - 1);
    return true;
}

static bool extract_int64(const std::string& s, size_t pos, const char* key, int64_t& out) {
    size_t k = s.find(key, pos);
    if (k == std::string::npos) return false;
    size_t c = s.find(':', k + strlen(key));
    if (c == std::string::npos) return false;
    out = std::strtoll(s.c_str() + c + 1, nullptr, 10);
    return true;
}

static std::map<std::string, TensorEntry> parse_manifest(
    const std::string& path, std::string& out_mode, int64_t& out_total_bytes,
    std::vector<int>& out_kv_caps, int& out_anchor_init, int& out_anchor_stride, int& out_anchor_cap,
    std::vector<std::string>& out_actions)
{
    std::string txt = read_text_file(path);
    extract_string(txt, 0, "\"mode\"", out_mode);
    extract_int64(txt, 0, "\"total_bytes\"", out_total_bytes);

    int64_t ai = 5, as = 6, ac = 2;
    size_t anchor_pos = txt.find("\"anchor\"");
    if (anchor_pos != std::string::npos) {
        extract_int64(txt, anchor_pos, "\"initial_index\"", ai);
        extract_int64(txt, anchor_pos, "\"stride_latents\"", as);
        extract_int64(txt, anchor_pos, "\"capacity_latents\"", ac);
    }
    out_anchor_init = (int)ai;
    out_anchor_stride = (int)as;
    out_anchor_cap = (int)ac;

    // Parse kv_caps array
    out_kv_caps.clear();
    size_t cp = txt.find("\"kv_caps\"");
    if (cp != std::string::npos) {
        size_t b1 = txt.find('[', cp), b2 = txt.find(']', b1);
        const char* p = txt.c_str() + b1 + 1;
        const char* end = txt.c_str() + b2;
        while (p < end) {
            while (p < end && (*p == ' ' || *p == ',' || *p == '\n' || *p == '\r' || *p == '\t')) ++p;
            if (p >= end) break;
            char* next = nullptr;
            long v = std::strtol(p, &next, 10);
            if (next == p) break;
            out_kv_caps.push_back((int)v);
            p = next;
        }
    }

    // Parse layer_actions array
    out_actions.clear();
    size_t ap = txt.find("\"layer_actions\"");
    if (ap != std::string::npos) {
        size_t b1 = txt.find('[', ap), b2 = txt.find(']', b1);
        size_t cur = b1 + 1;
        while (cur < b2) {
            size_t q1 = txt.find('"', cur);
            if (q1 == std::string::npos || q1 >= b2) break;
            size_t q2 = txt.find('"', q1 + 1);
            out_actions.push_back(txt.substr(q1 + 1, q2 - q1 - 1));
            cur = q2 + 1;
        }
    }

    // Parse entries
    std::map<std::string, TensorEntry> map;
    size_t ep = txt.find("\"entries\"");
    if (ep == std::string::npos) { fprintf(stderr, "No entries in manifest\n"); exit(1); }
    size_t cur = txt.find('[', ep);
    while (true) {
        size_t o1 = txt.find('{', cur);
        if (o1 == std::string::npos) break;
        size_t o2 = txt.find('}', o1);
        if (o2 == std::string::npos) break;
        std::string obj = txt.substr(o1, o2 - o1 + 1);
        TensorEntry e;
        extract_string(obj, 0, "\"name\"", e.name);
        extract_int64(obj, 0, "\"offset\"", e.offset);
        extract_int64(obj, 0, "\"bytes\"", e.bytes);
        int64_t dc = 0;
        extract_int64(obj, 0, "\"dtype_code\"", dc);
        e.dtype_code = (int)dc;
        map[e.name] = e;
        cur = o2 + 1;
    }
    return map;
}

// -----------------------------------------------------------------------------
// Static KV Cache router (exact match to recavsr_infer/runtime/cache.py)
// -----------------------------------------------------------------------------
struct KVLayerState {
    std::string action;
    int recent = 0;
    bool use_anchor = false;
    int capacity = 0;
    int anchor_init = 5;
    int anchor_stride = 6;
    int anchor_cap = 2;
    int next_frame = 0;

    __nv_bfloat16* d_key = nullptr;   // [cap * span, 24, 128]
    __nv_bfloat16* d_val = nullptr;
    int32_t* d_slots = nullptr;       // [cap]
    int32_t* d_ppos = nullptr;        // [cap]

    std::vector<std::pair<int, int>> frame_to_slot; // sorted by frame_id

    void init(const std::string& act, int cap, int ai, int as, int ac) {
        action = act;
        capacity = cap;
        anchor_init = ai;
        anchor_stride = as;
        anchor_cap = ac;
        if (act == "none") { recent = 0; use_anchor = false; }
        else if (act == "recent_1") { recent = 1; use_anchor = false; }
        else if (act == "recent_2") { recent = 2; use_anchor = false; }
        else if (act == "recent_4") { recent = 4; use_anchor = false; }
        else if (act == "anchor") { recent = 0; use_anchor = true; }
        else if (act == "recent_2_anchor") { recent = 2; use_anchor = true; }
        else if (act == "recent_4_anchor") { recent = 4; use_anchor = true; }
    }

    void reset() {
        frame_to_slot.clear();
        next_frame = 0;
    }

    void upload_history(int origin, cudaStream_t stream) {
        if (capacity == 0) return;
        std::vector<int32_t> slots(capacity, -1);
        std::vector<int32_t> ppos(capacity, 0);
        for (size_t i = 0; i < frame_to_slot.size(); ++i) {
            slots[i] = frame_to_slot[i].second;
            ppos[i] = frame_to_slot[i].first - origin;
        }
        CUDA_CHECK(cudaMemcpyAsync(d_slots, slots.data(), capacity * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
        CUDA_CHECK(cudaMemcpyAsync(d_ppos, ppos.data(), capacity * sizeof(int32_t), cudaMemcpyHostToDevice, stream));
    }

    void commit(const __nv_bfloat16* d_ck, const __nv_bfloat16* d_cv, int frames, int start, int span, cudaStream_t stream) {
        std::vector<int> candidates;
        for (auto& kv : frame_to_slot) candidates.push_back(kv.first);
        for (int f = 0; f < frames; ++f) candidates.push_back(start + f);

        std::vector<int> keep;
        if (recent > 0) {
            int n = (int)candidates.size();
            for (int i = std::max(0, n - recent); i < n; ++i) keep.push_back(candidates[i]);
        }
        if (use_anchor) {
            std::vector<int> anc;
            for (int idx : candidates) {
                if (idx >= anchor_init && ((idx - anchor_init) % anchor_stride == 0)) anc.push_back(idx);
            }
            int n = (int)anc.size();
            for (int i = std::max(0, n - anchor_cap); i < n; ++i) keep.push_back(anc[i]);
        }
        auto is_kept = [&](int id) {
            return std::find(keep.begin(), keep.end(), id) != keep.end();
        };

        std::vector<int> selected;
        for (int id : candidates) {
            if (is_kept(id) && std::find(selected.begin(), selected.end(), id) == selected.end()) {
                selected.push_back(id);
            }
        }
        next_frame += frames;
        if (capacity == 0) return;

        // Filter existing
        std::vector<std::pair<int, int>> next_map;
        std::vector<bool> used(capacity, false);
        for (auto& kv : frame_to_slot) {
            if (is_kept(kv.first)) {
                next_map.push_back(kv);
                used[kv.second] = true;
            }
        }
        int64_t plane_elems = (int64_t)span * 3072;
        size_t plane_bytes = (size_t)plane_elems * sizeof(__nv_bfloat16);
        for (int id : selected) {
            bool found = false;
            for (auto& kv : next_map) if (kv.first == id) { found = true; break; }
            if (found) continue;
            int slot = -1;
            for (int s = 0; s < capacity; ++s) if (!used[s]) { slot = s; break; }
            used[slot] = true;
            int offset = id - start;
            CUDA_CHECK(cudaMemcpyAsync(d_key + (int64_t)slot * plane_elems,
                                       d_ck + (int64_t)offset * plane_elems,
                                       plane_bytes, cudaMemcpyDeviceToDevice, stream));
            CUDA_CHECK(cudaMemcpyAsync(d_val + (int64_t)slot * plane_elems,
                                       d_cv + (int64_t)offset * plane_elems,
                                       plane_bytes, cudaMemcpyDeviceToDevice, stream));
            next_map.push_back({id, slot});
        }
        std::sort(next_map.begin(), next_map.end());
        frame_to_slot = next_map;
    }
};

// Helper: generic small linear layer on BF16 (for FlashDecoder dim=512, hidden=2048, or patch_embed)
__global__ void k_linear_bf16_generic(
    const __nv_bfloat16* __restrict__ A,   // [M, K]
    const __nv_bfloat16* __restrict__ B,   // [N, K]
    const float* __restrict__ bias,        // [N] or nullptr
    __nv_bfloat16* __restrict__ C,         // [M, N]
    int M, int N, int K)
{
    int col = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y * blockDim.y + threadIdx.y;
    if (row >= M || col >= N) return;
    const __nv_bfloat16* ar = A + (int64_t)row * K;
    const __nv_bfloat16* br = B + (int64_t)col * K;
    float acc = 0.0f;
    for (int k = 0; k < K; ++k) {
        acc += __bfloat162float(ar[k]) * __bfloat162float(br[k]);
    }
    if (bias) acc += bias[col];
    C[(int64_t)row * N + col] = __float2bfloat16_rn(acc);
}

static inline void launch_linear_bf16(
    const __nv_bfloat16* A, const __nv_bfloat16* B, const float* bias,
    __nv_bfloat16* C, int M, int N, int K, cudaStream_t stream)
{
    if (M >= 64 && N >= 128 && K >= 64 && (K % 32 == 0)) {
        launch_gemm_bf16<EPI_BIAS>(A, B, bias, nullptr, C, M, N, K, stream);
    } else {
        dim3 block(16, 16);
        dim3 grid((N + 15) / 16, (M + 15) / 16);
        k_linear_bf16_generic<<<grid, block, 0, stream>>>(A, B, bias, C, M, N, K);
    }
}

// -----------------------------------------------------------------------------
// Simple BF16 GEMM / E4M3 GEMM self-test vs exact FP32 reference
// -----------------------------------------------------------------------------
static int run_gemm_selftest() {
    printf("=== GEMM Self-Test (BF16 & E4M3 sm_120 MMA) ===\n");
    const int M = 256, N = 256, K = 256;
    std::vector<float> hA(M * K), hB(N * K), hBias(N), hRef(M * N, 0.0f);
    srand(123);
    for (auto& v : hA) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : hB) v = ((float)rand() / RAND_MAX - 0.5f) * 2.0f;
    for (auto& v : hBias) v = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;

    std::vector<__nv_bfloat16> hA_bf(M * K), hB_bf(N * K), hC_bf(M * N);
    for (int i = 0; i < M * K; ++i) hA_bf[i] = __float2bfloat16_rn(hA[i]);
    for (int i = 0; i < N * K; ++i) hB_bf[i] = __float2bfloat16_rn(hB[i]);
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += __bfloat162float(hA_bf[m * K + k]) * __bfloat162float(hB_bf[n * K + k]);
            }
            hRef[m * N + n] = acc + hBias[n];
        }
    }
    __nv_bfloat16 *dA, *dB, *dC;
    float* dBias;
    CUDA_CHECK(cudaMalloc(&dA, M * K * 2));
    CUDA_CHECK(cudaMalloc(&dB, N * K * 2));
    CUDA_CHECK(cudaMalloc(&dC, M * N * 2));
    CUDA_CHECK(cudaMalloc(&dBias, N * 4));
    CUDA_CHECK(cudaMemcpy(dA, hA_bf.data(), M * K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dB, hB_bf.data(), N * K * 2, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dBias, hBias.data(), N * 4, cudaMemcpyHostToDevice));

    launch_gemm_bf16<EPI_BIAS>(dA, dB, dBias, nullptr, dC, M, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC_bf.data(), dC, M * N * 2, cudaMemcpyDeviceToHost));

    double max_err = 0.0, sum_err = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double e = fabs((double)__bfloat162float(hC_bf[i]) - (double)hRef[i]);
        max_err = std::max(max_err, e);
        sum_err += e;
    }
    printf("  BF16 MMA: mean_abs=%.6f max_abs=%.6f\n", sum_err / (M * N), max_err);

    // E4M3 test
    uint8_t *dA8, *dB8;
    float *dSa, *dSb;
    CUDA_CHECK(cudaMalloc(&dA8, M * K));
    CUDA_CHECK(cudaMalloc(&dB8, N * K));
    CUDA_CHECK(cudaMalloc(&dSa, M * 4));
    CUDA_CHECK(cudaMalloc(&dSb, N * 4));
    k_quant_bf16_to_e4m3_row<<<M, 128>>>(dA, dA8, dSa, K);
    k_quant_bf16_to_e4m3_row<<<N, 128>>>(dB, dB8, dSb, K);
    launch_gemm_e4m3<EPI_BIAS>(dA8, dB8, dSa, dSb, dBias, nullptr, dC, M, N, K, 0);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(hC_bf.data(), dC, M * N * 2, cudaMemcpyDeviceToHost));
    double max_err8 = 0.0, sum_err8 = 0.0;
    for (int i = 0; i < M * N; ++i) {
        double e = fabs((double)__bfloat162float(hC_bf[i]) - (double)hRef[i]);
        max_err8 = std::max(max_err8, e);
        sum_err8 += e;
    }
    printf("  E4M3 MMA: mean_abs=%.6f max_abs=%.6f\n", sum_err8 / (M * N), max_err8);

    cudaFree(dA); cudaFree(dB); cudaFree(dC); cudaFree(dBias);
    cudaFree(dA8); cudaFree(dB8); cudaFree(dSa); cudaFree(dSb);
    return (max_err < 0.25 && max_err8 < 1.5) ? 0 : 1;
}

// -----------------------------------------------------------------------------
// Main ReCaVSR Executor
// -----------------------------------------------------------------------------
struct Args {
    std::string weights_bin;
    std::string weights_manifest;
    std::string lr_up_rgb_bin;
    std::string noise_dir;
    std::string out_rgb_bin;
    std::string json_out;
    std::string dump_latents_dir;
    int warmups = 1;
    int runs = 3;
    int w8a8_mode = 0; // 0=W8A16, 1=all INT8 W8A8, 2=FFN-only INT8 W8A8
    int frames = 61;
    int out_h = 960;
    int out_w = 1280;
    bool selftest = false;
};

static Args parse_args(int argc, char** argv) {
    Args a;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--gemm-selftest") a.selftest = true;
        else if (k == "--weights-bin" && i + 1 < argc) a.weights_bin = argv[++i];
        else if (k == "--manifest" && i + 1 < argc) a.weights_manifest = argv[++i];
        else if (k == "--lr-up" && i + 1 < argc) a.lr_up_rgb_bin = argv[++i];
        else if (k == "--noise-dir" && i + 1 < argc) a.noise_dir = argv[++i];
        else if (k == "--out" && i + 1 < argc) a.out_rgb_bin = argv[++i];
        else if (k == "--json-out" && i + 1 < argc) a.json_out = argv[++i];
        else if (k == "--dump-latents" && i + 1 < argc) a.dump_latents_dir = argv[++i];
        else if (k == "--warmups" && i + 1 < argc) a.warmups = atoi(argv[++i]);
        else if (k == "--runs" && i + 1 < argc) a.runs = atoi(argv[++i]);
        else if (k == "--w8a8") a.w8a8_mode = 1;
        else if (k == "--w8a8-ffn") a.w8a8_mode = 2;
        else if (k == "--w8a8-w1") a.w8a8_mode = 3;
        else if (k == "--w8a8-ffn-mid") a.w8a8_mode = 4;
        else if (k == "--w8a8-ffn-mid6") a.w8a8_mode = 5;
        else if (k == "--w8a8-w1-w2mid8") a.w8a8_mode = 6;
        else if (k == "--w8a8-w1-w2mid10") a.w8a8_mode = 7;
        else if (k == "--w8a8-w1-w2mid12") a.w8a8_mode = 8;
    }
    return a;
}

int main(int argc, char** argv) {
    Args args = parse_args(argc, argv);
    if (args.selftest) return run_gemm_selftest();

    if (args.weights_bin.empty() || args.weights_manifest.empty() || args.lr_up_rgb_bin.empty()) {
        fprintf(stderr, "Usage: %s --weights-bin X --manifest Y --lr-up Z --noise-dir D --out O [--json-out J]\n", argv[0]);
        return 1;
    }

    auto t_proc0 = std::chrono::steady_clock::now();
    std::string mode;
    int64_t total_wbytes = 0;
    std::vector<int> kv_caps;
    std::vector<std::string> layer_actions;
    int anchor_init = 5, anchor_stride = 6, anchor_cap = 2;
    auto entries = parse_manifest(args.weights_manifest, mode, total_wbytes, kv_caps,
                                  anchor_init, anchor_stride, anchor_cap, layer_actions);
    const bool is_fp8 = (mode == "fp8");
    const bool is_int8 = (mode == "int8");
    printf("[init] mode=%s weights=%.3f GB tensors=%zu layers=%zu\n",
           mode.c_str(), total_wbytes / 1e9, entries.size(), layer_actions.size());

    // Stream weight file directly to GPU in 64 MB chunks (low host RAM!)
    uint8_t* d_weights = nullptr;
    CUDA_CHECK(cudaMalloc(&d_weights, (size_t)total_wbytes));
    {
        std::ifstream wf(args.weights_bin, std::ios::binary);
        if (!wf) { fprintf(stderr, "Cannot open weights %s\n", args.weights_bin.c_str()); return 1; }
        const size_t CHUNK = 64 * 1024 * 1024;
        std::vector<uint8_t> hbuf(CHUNK);
        int64_t off = 0;
        while (off < total_wbytes) {
            size_t want = (size_t)std::min<int64_t>(CHUNK, total_wbytes - off);
            wf.read((char*)hbuf.data(), want);
            if ((size_t)wf.gcount() != want) { fprintf(stderr, "Short read at %lld\n", (long long)off); return 1; }
            CUDA_CHECK(cudaMemcpy(d_weights + off, hbuf.data(), want, cudaMemcpyHostToDevice));
            off += want;
        }
    }
    auto t_load1 = std::chrono::steady_clock::now();
    double load_s = std::chrono::duration<double>(t_load1 - t_proc0).count();
    printf("[init] weights loaded to GPU in %.2f s\n", load_s);

    auto get_ptr = [&](const std::string& name) -> uint8_t* {
        auto it = entries.find(name);
        if (it == entries.end()) { fprintf(stderr, "Missing tensor: %s\n", name.c_str()); exit(1); }
        return d_weights + it->second.offset;
    };
    auto f32_ptr = [&](const std::string& name) { return reinterpret_cast<const float*>(get_ptr(name)); };
    auto bf16_ptr = [&](const std::string& name) { return reinterpret_cast<const __nv_bfloat16*>(get_ptr(name)); };
    auto u8_ptr = [&](const std::string& name) { return reinterpret_cast<const uint8_t*>(get_ptr(name)); };

    // Geometry (B1 fixed: 61 frames, 960x1280, latent 60x80, token 30x40)
    const int H = args.out_h, W = args.out_w;
    const int LH = H / 16, LW = W / 16;   // 60, 80
    const int TH = H / 32, TW = W / 32;   // 30, 40
    const int SPAN = TH * TW;             // 1200
    const int FD_SPAN = LH * LW;          // 4800
    const int D = 3072, FFN = 14336, HEADS = 24, HD = 128;
    const int WH = 22, WW = 40;
    const int N_LAYERS = 30;
    const int MAX_T = 6;
    const int MAX_M = MAX_T * SPAN;       // 7200

    // Load host LR RGB input [61, 960, 1280, 3]
    size_t lr_bytes = (size_t)args.frames * H * W * 3;
    std::vector<uint8_t> h_lr(lr_bytes);
    {
        std::ifstream f(args.lr_up_rgb_bin, std::ios::binary);
        if (!f) { fprintf(stderr, "Cannot open lr_up %s\n", args.lr_up_rgb_bin.c_str()); return 1; }
        f.read((char*)h_lr.data(), lr_bytes);
    }
    // Load 6 noise steps from noise_dir (B1_step_00.bin .. or B1_noise_0.bin)
    const int block_rgb[6] = {21, 8, 8, 8, 8, 8};
    const int block_lat[6] = {6, 2, 2, 2, 2, 2};
    std::vector<float*> d_noise(6, nullptr);
    for (int s = 0; s < 6; ++s) {
        size_t nelems = (size_t)48 * block_lat[s] * LH * LW;
        std::vector<float> hn(nelems);
        char p1[512], p2[512];
        snprintf(p1, sizeof(p1), "%s/B1_noise_%02d.bin", args.noise_dir.c_str(), s);
        snprintf(p2, sizeof(p2), "%s/B1_noise_%d.bin", args.noise_dir.c_str(), s);
        std::ifstream nf(p1, std::ios::binary);
        if (!nf) nf.open(p2, std::ios::binary);
        if (!nf) { fprintf(stderr, "Cannot open noise for step %d (%s or %s)\n", s, p1, p2); return 1; }
        nf.read((char*)hn.data(), nelems * 4);
        CUDA_CHECK(cudaMalloc(&d_noise[s], nelems * 4));
        CUDA_CHECK(cudaMemcpy(d_noise[s], hn.data(), nelems * 4, cudaMemcpyHostToDevice));
    }

    // Allocate exact-sized KV caches
    std::vector<KVLayerState> kv(N_LAYERS);
    size_t kv_total_bytes = 0;
    for (int i = 0; i < N_LAYERS; ++i) {
        kv[i].init(layer_actions[i], kv_caps[i], anchor_init, anchor_stride, anchor_cap);
        if (kv[i].capacity > 0) {
            size_t b = (size_t)kv[i].capacity * SPAN * D * sizeof(__nv_bfloat16);
            CUDA_CHECK(cudaMalloc(&kv[i].d_key, b));
            CUDA_CHECK(cudaMalloc(&kv[i].d_val, b));
            CUDA_CHECK(cudaMalloc(&kv[i].d_slots, kv[i].capacity * sizeof(int32_t)));
            CUDA_CHECK(cudaMalloc(&kv[i].d_ppos, kv[i].capacity * sizeof(int32_t)));
            kv_total_bytes += b * 2;
        }
    }
    printf("[init] KV cache total: %.1f MiB\n", kv_total_bytes / (1024.0 * 1024.0));

    // Allocate reusable DiT workspace arena
    __nv_bfloat16 *d_hidden, *d_norm, *d_arena, *d_qkv, *d_q, *d_k, *d_v, *d_attn_out, *d_ffn_mid, *d_tmp_emb;
    __nv_bfloat16 *d_patch_in, *d_recycle, *d_lq_unshuf, *d_lq_c1, *d_lq_c2, *d_lq_h1, *d_lq_h2, *d_lq_col;
    uint8_t *d_lr_chunk, *d_act_e4m3;
    float *d_act_scale, *d_result_lat;
    int32_t *d_qpos;
    CUDA_CHECK(cudaMalloc(&d_hidden, (size_t)MAX_M * D * 2));
    CUDA_CHECK(cudaMalloc(&d_norm, (size_t)MAX_M * D * 2));
    // Contiguous arena backing qkv(126.6) + q(42.2) + k(42.2) = 211 MiB; reused for d_lq_unshuf(147.7 MiB) before DiT!
    CUDA_CHECK(cudaMalloc(&d_arena, (size_t)MAX_M * D * 5 * 2));
    d_qkv = d_arena;
    d_q   = d_arena + (size_t)MAX_M * D * 3;
    d_k   = d_arena + (size_t)MAX_M * D * 4;
    CUDA_CHECK(cudaMalloc(&d_v, (size_t)MAX_M * D * 2));
    CUDA_CHECK(cudaMalloc(&d_attn_out, (size_t)MAX_M * D * 2));
    CUDA_CHECK(cudaMalloc(&d_ffn_mid, (size_t)MAX_M * FFN * 2));
    d_tmp_emb = d_norm; // dead during patch embed! saves 42.2 MiB
    CUDA_CHECK(cudaMalloc(&d_patch_in, (size_t)MAX_M * 192 * 2));
    CUDA_CHECK(cudaMalloc(&d_recycle, (size_t)48 * 2 * LH * LW * 2));
    CUDA_CHECK(cudaMalloc(&d_result_lat, (size_t)48 * MAX_T * LH * LW * 4));
    CUDA_CHECK(cudaMalloc(&d_qpos, MAX_T * sizeof(int32_t)));

    // LQ streaming buffers (max chunk = 21 frames for prefix)
    CUDA_CHECK(cudaMalloc(&d_lr_chunk, (size_t)21 * H * W * 3));
    d_lq_unshuf = d_arena; // 147.7 MiB fits in 211 MiB d_arena! saves 147.7 MiB
    CUDA_CHECK(cudaMalloc(&d_lq_c1, (size_t)11 * LH * LW * 2048 * 2));
    d_lq_c2 = d_norm;      // 42.2 MiB aliases d_norm (dead during LQ)! saves 42.2 MiB
    CUDA_CHECK(cudaMalloc(&d_lq_h1, (size_t)3 * LH * LW * 768 * 2));
    CUDA_CHECK(cudaMalloc(&d_lq_h2, (size_t)3 * LH * LW * 2048 * 2));
    // Reuse d_ffn_mid (196.9 MiB) for chunked im2col! (512 * 2048 * 36 * 2 = 72 MiB!)
    const int IM2COL_MAX_ROWS = 512;
    d_lq_col = d_ffn_mid;

    __nv_bfloat16* d_w_stage = nullptr;
    const bool has_fp8 = (mode == "fp8" || mode == "int8_ffn_fp8" || mode == "bf16_ffn_fp8");
    const bool is_mixed = (mode == "int8_ffn_fp8" || mode == "bf16_ffn_fp8");
    if (has_fp8 || args.w8a8_mode > 0) {
        if (is_mixed || args.w8a8_mode > 0) {
            d_act_e4m3 = reinterpret_cast<uint8_t*>(d_qkv); // zero extra VRAM for FFN!
        } else {
            size_t max_e4m3 = std::max((size_t)MAX_M * FFN, (size_t)IM2COL_MAX_ROWS * 2048 * 36);
            CUDA_CHECK(cudaMalloc(&d_act_e4m3, max_e4m3));
        }
        CUDA_CHECK(cudaMalloc(&d_act_scale, (size_t)MAX_M * 4));
    }
    // Fused W8A16 GEMM eliminates the 84 MiB d_w_stage buffer completely!

    // Alias FlashDecoder activations onto already-allocated DiT scratch buffers (never run concurrently! saves >400 MiB)
    const int FD_DIM = 512, FD_HID = 2048, FD_KV = 128;
    const int FD_MAX_TOK = 4 * FD_SPAN; // 19200
    __nv_bfloat16 *d_fd_h   = d_hidden;
    __nv_bfloat16 *d_fd_n   = d_norm;
    __nv_bfloat16 *d_fd_q   = d_q;
    __nv_bfloat16 *d_fd_ao  = d_attn_out;
    __nv_bfloat16 *d_fd_g   = d_ffn_mid;
    __nv_bfloat16 *d_fd_u   = d_qkv;
    __nv_bfloat16 *d_fd_tp  = d_k;
    __nv_bfloat16 *d_fd_lat = d_patch_in;
    __nv_bfloat16 *d_fd_lr_p= d_v;
    __nv_bfloat16 *d_fd_lr_f = nullptr;
    CUDA_CHECK(cudaMalloc(&d_fd_lr_f, (size_t)4 * FD_SPAN * 48 * 2)); // 1.8 MiB dedicated (survives backbone)
    __nv_bfloat16 *d_fd_lr_e= d_attn_out;
    __nv_bfloat16 *d_fd_lr_l= d_v;
    __nv_bfloat16 *d_fd_pix = d_qkv;
    uint8_t* d_fd_out_rgb = d_lr_chunk; // safe! lr_chunk already copied to d_fd_lr_p before pixel shuffle!

    std::vector<__nv_bfloat16*> d_fd_bb_k(12), d_fd_bb_v(12), d_fd_rf_k(2), d_fd_rf_v(2);
    for (int i = 0; i < 12; ++i) {
        CUDA_CHECK(cudaMalloc(&d_fd_bb_k[i], (size_t)2 * FD_SPAN * FD_KV * 2));
        CUDA_CHECK(cudaMalloc(&d_fd_bb_v[i], (size_t)2 * FD_SPAN * FD_KV * 2));
    }
    for (int i = 0; i < 2; ++i) {
        CUDA_CHECK(cudaMalloc(&d_fd_rf_k[i], (size_t)8 * FD_SPAN * FD_KV * 2));
        CUDA_CHECK(cudaMalloc(&d_fd_rf_v[i], (size_t)8 * FD_SPAN * FD_KV * 2));
    }

    std::vector<uint8_t> h_out_rgb((size_t)args.frames * H * W * 3);

    auto run_linear = [&](const __nv_bfloat16* A, const std::string& wname,
                          const float* bias, const float* gate,
                          __nv_bfloat16* C, int M, int N, int K, int epi, cudaStream_t st) {
        int dc = entries.at(wname).dtype_code;
        if (dc == 4) { // i8: native W8A8 MMA or fused W8A16!
            const int8_t* W8 = reinterpret_cast<const int8_t*>(u8_ptr(wname));
            const float* wsc = f32_ptr(wname + ".scale");
            bool is_ffn = (wname.find(".ffn.") != std::string::npos);
            bool is_w1  = (wname.find(".ffn.w1") != std::string::npos);
            int lyr = -1;
            if (wname.size() > 1 && wname[0] == 'b' && wname[1] >= '0' && wname[1] <= '9') lyr = atoi(wname.c_str() + 1);
            bool use_w8a8 = (args.w8a8_mode == 1 && wname.find("lq.conv") == std::string::npos) ||
                            (args.w8a8_mode == 2 && is_ffn) ||
                            (args.w8a8_mode == 3 && is_w1) ||
                            (args.w8a8_mode == 4 && is_ffn && lyr >= 2 && lyr <= 27) ||
                            (args.w8a8_mode == 5 && is_ffn && lyr >= 3 && lyr <= 26) ||
                            (args.w8a8_mode == 6 && (is_w1 || (is_ffn && lyr >= 4 && lyr <= 25))) ||
                            (args.w8a8_mode == 7 && (is_w1 || (is_ffn && lyr >= 5 && lyr <= 24))) ||
                            (args.w8a8_mode == 8 && (is_w1 || (is_ffn && lyr >= 6 && lyr <= 23)));
            if (use_w8a8) {
                // Zero-VRAM scratch: FFN uses d_qkv (126.6 MiB > 98.4 MiB); attention uses d_ffn_mid (196.9 MiB > 21.1 MiB)!
                int8_t* d_a8 = is_ffn ? reinterpret_cast<int8_t*>(d_qkv) : reinterpret_cast<int8_t*>(d_ffn_mid);
                k_quant_bf16_to_i8_row<<<M, 128, 0, st>>>(A, d_a8, d_act_scale, K);
                if (epi == EPI_BIAS) launch_gemm_i8<EPI_BIAS>(d_a8, W8, d_act_scale, wsc, bias, nullptr, C, M, N, K, st);
                else if (epi == EPI_BIAS_GELU) launch_gemm_i8<EPI_BIAS_GELU>(d_a8, W8, d_act_scale, wsc, bias, nullptr, C, M, N, K, st);
                else if (epi == EPI_BIAS_ADD) launch_gemm_i8<EPI_BIAS_ADD>(d_a8, W8, d_act_scale, wsc, bias, nullptr, C, M, N, K, st);
                else if (epi == EPI_BIAS_GATE_ADD) launch_gemm_i8<EPI_BIAS_GATE_ADD>(d_a8, W8, d_act_scale, wsc, bias, gate, C, M, N, K, st);
                else if (epi == EPI_BIAS_SILU) launch_gemm_i8<EPI_BIAS_SILU>(d_a8, W8, d_act_scale, wsc, bias, nullptr, C, M, N, K, st);
                return;
            }
            if (epi == EPI_BIAS) launch_gemm_w8a16<EPI_BIAS>(A, W8, wsc, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GELU) launch_gemm_w8a16<EPI_BIAS_GELU>(A, W8, wsc, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_ADD) launch_gemm_w8a16<EPI_BIAS_ADD>(A, W8, wsc, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GATE_ADD) launch_gemm_w8a16<EPI_BIAS_GATE_ADD>(A, W8, wsc, bias, gate, C, M, N, K, st);
            else if (epi == EPI_BIAS_SILU) launch_gemm_w8a16<EPI_BIAS_SILU>(A, W8, wsc, bias, nullptr, C, M, N, K, st);
            return;
        }
        if (dc == 1) { // bf16
            const __nv_bfloat16* B = bf16_ptr(wname);
            if (epi == EPI_BIAS) launch_gemm_bf16<EPI_BIAS>(A, B, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GELU) launch_gemm_bf16<EPI_BIAS_GELU>(A, B, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_ADD) launch_gemm_bf16<EPI_BIAS_ADD>(A, B, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GATE_ADD) launch_gemm_bf16<EPI_BIAS_GATE_ADD>(A, B, bias, gate, C, M, N, K, st);
            else if (epi == EPI_BIAS_SILU) launch_gemm_bf16<EPI_BIAS_SILU>(A, B, bias, nullptr, C, M, N, K, st);
        } else {
            k_quant_bf16_to_e4m3_row<<<M, 128, 0, st>>>(A, d_act_e4m3, d_act_scale, K);
            const uint8_t* B = u8_ptr(wname);
            const float* bscale = f32_ptr(wname + ".scale");
            if (epi == EPI_BIAS) launch_gemm_e4m3<EPI_BIAS>(d_act_e4m3, B, d_act_scale, bscale, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GELU) launch_gemm_e4m3<EPI_BIAS_GELU>(d_act_e4m3, B, d_act_scale, bscale, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_ADD) launch_gemm_e4m3<EPI_BIAS_ADD>(d_act_e4m3, B, d_act_scale, bscale, bias, nullptr, C, M, N, K, st);
            else if (epi == EPI_BIAS_GATE_ADD) launch_gemm_e4m3<EPI_BIAS_GATE_ADD>(d_act_e4m3, B, d_act_scale, bscale, bias, gate, C, M, N, K, st);
            else if (epi == EPI_BIAS_SILU) launch_gemm_e4m3<EPI_BIAS_SILU>(d_act_e4m3, B, d_act_scale, bscale, bias, nullptr, C, M, N, K, st);
        }
    };

    const float* sp_cos = f32_ptr("rope.spatial_cos");
    const float* sp_sin = f32_ptr("rope.spatial_sin");
    const float* tm_cos = f32_ptr("rope.temporal_cos");
    const float* tm_sin = f32_ptr("rope.temporal_sin");

    cudaStream_t stream = 0;
    cudaEvent_t ev_s, ev_e;
    CUDA_CHECK(cudaEventCreate(&ev_s));
    CUDA_CHECK(cudaEventCreate(&ev_e));

    auto run_once = [&](double& out_loop_s, double& out_dit_s, double& out_dec_s) {
        // Reset states
        for (int i = 0; i < N_LAYERS; ++i) kv[i].reset();
        int latent_offset = 0;
        int lq_seen1 = 0, lq_h1_len = 0;
        int lq_seen2 = 0, lq_h2_len = 0;
        int fd_frame_idx = 0;
        int rgb_written = 0;
        out_dit_s = 0.0;
        out_dec_s = 0.0;

        auto t0 = std::chrono::steady_clock::now();
        int rgb_cursor = 0;
        for (int step = 0; step < 6; ++step) {
            int T_rgb = block_rgb[step];
            int T_lat = block_lat[step];
            int M = T_lat * SPAN;

            CUDA_CHECK(cudaEventRecord(ev_s, stream));
            // 1. Copy LR chunk to GPU
            size_t chunk_bytes = (size_t)T_rgb * H * W * 3;
            CUDA_CHECK(cudaMemcpyAsync(d_lr_chunk, h_lr.data() + (size_t)rgb_cursor * H * W * 3,
                                       chunk_bytes, cudaMemcpyHostToDevice, stream));

            // 2. Patch embed noise -> d_hidden
            int64_t patch_elems = (int64_t)M * 192;
            k_patchify_latent_bf16<<<(patch_elems + 255) / 256, 256, 0, stream>>>(d_noise[step], d_patch_in, T_lat, LH, LW);
            launch_linear_bf16(d_patch_in, bf16_ptr("dit.patch_embedding.weight"),
                               f32_ptr("dit.patch_embedding.bias"), d_hidden, M, D, 192, stream);

            // 2b. SR recycle condition: sr_proj(patch_embedding(recycle))
            if (step == 0) {
                CUDA_CHECK(cudaMemsetAsync(d_patch_in, 0, (size_t)M * 192 * 2, stream));
            } else {
                k_patchify_latent_from_bf16<<<(patch_elems + 255) / 256, 256, 0, stream>>>(d_recycle, d_patch_in, T_lat, LH, LW);
            }
            launch_linear_bf16(d_patch_in, bf16_ptr("dit.patch_embedding.weight"),
                               f32_ptr("dit.patch_embedding.bias"), d_tmp_emb, M, D, 192, stream);
            launch_gemm_bf16<EPI_BIAS_ADD>(d_tmp_emb, bf16_ptr("dit.sr_proj.weight"),
                                           f32_ptr("dit.sr_proj.bias"), nullptr, d_hidden, M, D, D, stream);

            // 3. LQ4xProj streaming: unshuffle16 -> conv1 (chunked im2col) -> norm1+silu -> conv2 -> norm2+silu -> out_proj
            auto dbg_dump = [&](const char* tag, const __nv_bfloat16* ptr, int n = 3072) {
                if (step != 0 || args.dump_latents_dir.empty()) return;
                std::vector<__nv_bfloat16> hb(n);
                CUDA_CHECK(cudaMemcpy(hb.data(), ptr, n * 2, cudaMemcpyDeviceToHost));
                std::vector<float> hf(n);
                for (int i = 0; i < n; ++i) hf[i] = __bfloat162float(hb[i]);
                char dp[512]; snprintf(dp, sizeof(dp), "%s/dbg_%s.bin", args.dump_latents_dir.c_str(), tag);
                std::ofstream df(dp, std::ios::binary); df.write((const char*)hf.data(), n * 4);
            };
            dbg_dump("after_patch_sr", d_hidden);
            int64_t u_elems = (int64_t)T_rgb * LH * LW * 768;
            k_rgb_u8_to_unshuffle16_bf16<<<(u_elems + 255) / 256, 256, 0, stream>>>(d_lr_chunk, d_lq_unshuf, T_rgb, H, W);
            int T_c1 = (step == 0) ? 11 : 4;
            int total_c1_rows = T_c1 * LH * LW;
            for (int r0 = 0; r0 < total_c1_rows; r0 += IM2COL_MAX_ROWS) {
                int rc = std::min(IM2COL_MAX_ROWS, total_c1_rows - r0);
                k_causal_conv3d_im2col_bf16<<<rc, 256, 0, stream>>>(
                    d_lq_unshuf, lq_h1_len ? d_lq_h1 : nullptr, lq_h1_len, lq_seen1,
                    d_lq_col, r0, T_rgb, LH, LW, 768, 2, 1, T_c1, LH, LW);
                run_linear(d_lq_col, "lq.conv1.weight", f32_ptr("lq.conv1.bias"), nullptr,
                           d_lq_c1 + (int64_t)r0 * 2048, rc, 2048, 768 * 36, EPI_BIAS, stream);
            }
            k_rmsnorm_silu_bf16<<<total_c1_rows, 256, 0, stream>>>(d_lq_c1, f32_ptr("lq.norm1.weight"), d_lq_c1, 2048, 1e-6f);
            // Update conv1 history (last 3 frames of d_lq_unshuf)
            {
                size_t frame1_bytes = (size_t)LH * LW * 768 * 2;
                CUDA_CHECK(cudaMemcpyAsync(d_lq_h1, d_lq_unshuf + (int64_t)(T_rgb - 3) * LH * LW * 768,
                                           3 * frame1_bytes, cudaMemcpyDeviceToDevice, stream));
                lq_seen1 += T_rgb;
                lq_h1_len = 3;
            }

            // conv2 (chunked im2col)
            for (int r0 = 0; r0 < M; r0 += IM2COL_MAX_ROWS) {
                int rc = std::min(IM2COL_MAX_ROWS, M - r0);
                k_causal_conv3d_im2col_bf16<<<rc, 256, 0, stream>>>(
                    d_lq_c1, lq_h2_len ? d_lq_h2 : nullptr, lq_h2_len, lq_seen2,
                    d_lq_col, r0, T_c1, LH, LW, 2048, 2, 2, T_lat, TH, TW);
                run_linear(d_lq_col, "lq.conv2.weight", f32_ptr("lq.conv2.bias"), nullptr,
                           d_lq_c2 + (int64_t)r0 * 3072, rc, 3072, 2048 * 36, EPI_BIAS, stream);
            }
            k_rmsnorm_silu_bf16<<<M, 256, 0, stream>>>(d_lq_c2, f32_ptr("lq.norm2.weight"), d_lq_c2, 3072, 1e-6f);
            // Update conv2 history (last 3 frames of d_lq_c1)
            {
                size_t frame2_bytes = (size_t)LH * LW * 2048 * 2;
                CUDA_CHECK(cudaMemcpyAsync(d_lq_h2, d_lq_c1 + (int64_t)(T_c1 - 3) * LH * LW * 2048,
                                           3 * frame2_bytes, cudaMemcpyDeviceToDevice, stream));
                lq_seen2 += T_c1;
                lq_h2_len = 3;
            }
            // out_proj + add directly into d_hidden!
            run_linear(d_lq_c2, "lq.out_proj.weight", f32_ptr("lq.out_proj.bias"), nullptr, d_hidden, M, D, D, EPI_BIAS_ADD, stream);
            dbg_dump("after_lq", d_hidden);

            // 4. Rolling RoPE positions
            int origin = std::max(0, latent_offset + T_lat - 22);
            std::vector<int32_t> h_qpos(T_lat);
            for (int f = 0; f < T_lat; ++f) h_qpos[f] = latent_offset - origin + f;
            CUDA_CHECK(cudaMemcpyAsync(d_qpos, h_qpos.data(), T_lat * sizeof(int32_t), cudaMemcpyHostToDevice, stream));

            // 5. 30 DiT blocks
            for (int l = 0; l < N_LAYERS; ++l) {
                std::string pfx = "b" + std::to_string(l);
                const float* mod = f32_ptr(pfx + ".mod");
                const float* shift = mod + 0 * D;
                const float* scale = mod + 1 * D;
                const float* gate = mod + 2 * D;
                const float* cshift = mod + 3 * D;
                const float* cscale = mod + 4 * D;
                const float* cgate = mod + 5 * D;

                // Norm1 + modulation
                k_layernorm_mod_bf16<<<M, 256, 0, stream>>>(d_hidden, shift, scale, d_norm, D, 1e-6f);
                // Fused QKV
                run_linear(d_norm, pfx + ".a1.qkv_w", f32_ptr(pfx + ".a1.qkv_b"), nullptr, d_qkv, M, D * 3, D, EPI_BIAS, stream);
                // Q, K RMSNorm + spatial RoPE; copy V
                k_rmsnorm_spatial_rope_bf16<<<M, 256, 0, stream>>>(d_qkv, D * 3, 0, f32_ptr(pfx + ".a1.norm_q"), sp_cos, sp_sin, d_q, D, HD, SPAN, 1e-6f);
                k_rmsnorm_spatial_rope_bf16<<<M, 256, 0, stream>>>(d_qkv, D * 3, D, f32_ptr(pfx + ".a1.norm_k"), sp_cos, sp_sin, d_k, D, HD, SPAN, 1e-6f);
                k_copy_strided_bf16<<<((int64_t)M * D + 255) / 256, 256, 0, stream>>>(d_qkv, D * 3, 2 * D, d_v, M, D);

                // Self-attention (Tensor Core FlashAttention!)
                kv[l].upload_history(origin, stream);
                dim3 g_sa(1, ((TH + 1) / 2) * T_lat, HEADS);
                k_dit_self_attn_2row_mma_bf16<128, 44><<<g_sa, 192, 0, stream>>>(
                    d_q, d_k, d_v, kv[l].d_key, kv[l].d_val,
                    kv[l].d_slots, kv[l].d_ppos, d_qpos, tm_cos, tm_sin,
                    d_attn_out, TH, TW, T_lat, kv[l].capacity, HEADS, WH, WW);
                // O proj + fused gated residual add
                run_linear(d_attn_out, pfx + ".a1.o_w", f32_ptr(pfx + ".a1.o_b"), gate, d_hidden, M, D, D, EPI_BIAS_GATE_ADD, stream);
                kv[l].commit(d_k, d_v, T_lat, latent_offset, SPAN, stream);

                // Norm2 + Cross-Attention (Tensor Core FlashAttention!)
                k_layernorm_affine_bf16<<<M, 256, 0, stream>>>(d_hidden, f32_ptr(pfx + ".norm2.w"), f32_ptr(pfx + ".norm2.b"), d_norm, D, 1e-6f);
                run_linear(d_norm, pfx + ".a2.q_w", f32_ptr(pfx + ".a2.q_b"), nullptr, d_qkv, M, D, D, EPI_BIAS, stream);
                k_rmsnorm_spatial_rope_bf16<<<M, 256, 0, stream>>>(d_qkv, D, 0, f32_ptr(pfx + ".a2.norm_q"), nullptr, nullptr, d_q, D, HD, SPAN, 1e-6f);
                dim3 g_ca((M + 63) / 64, HEADS);
                k_dit_cross_attn_mma_bf16<<<g_ca, 128, 0, stream>>>(
                    d_q, bf16_ptr(pfx + ".cross_k"), bf16_ptr(pfx + ".cross_v"),
                    d_attn_out, M, 512, HEADS);
                run_linear(d_attn_out, pfx + ".a2.o_w", f32_ptr(pfx + ".a2.o_b"), nullptr, d_hidden, M, D, D, EPI_BIAS_ADD, stream);

                // Norm3 + FFN (fused GELU + fused gated residual!)
                k_layernorm_mod_bf16<<<M, 256, 0, stream>>>(d_hidden, cshift, cscale, d_norm, D, 1e-6f);
                run_linear(d_norm, pfx + ".ffn.w1", f32_ptr(pfx + ".ffn.b1"), nullptr, d_ffn_mid, M, FFN, D, EPI_BIAS_GELU, stream);
                run_linear(d_ffn_mid, pfx + ".ffn.w2", f32_ptr(pfx + ".ffn.b2"), cgate, d_hidden, M, D, FFN, EPI_BIAS_GATE_ADD, stream);
                if (l == 0) dbg_dump("after_b0", d_hidden);
            }

            // 6. Final norm_out + proj_out + unpatch + residual (noise - pred) + save recycle
            k_layernorm_mod_bf16<<<M, 256, 0, stream>>>(d_hidden, f32_ptr("dit.out_shift"), f32_ptr("dit.out_scale"), d_norm, D, 1e-6f);
            {
                dim3 g_po(M, (192 + 63) / 64);
                k_proj_out_unpatch_residual_f32<<<g_po, 64, 0, stream>>>(
                    d_norm, f32_ptr("dit.proj_out.weight"), f32_ptr("dit.proj_out.bias"),
                    d_noise[step], d_result_lat, d_recycle, M, T_lat, LH, LW);
            }
            CUDA_CHECK(cudaEventRecord(ev_e, stream));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms_dit = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_dit, ev_s, ev_e));
            out_dit_s += ms_dit * 1e-3;
            if (!args.dump_latents_dir.empty()) {
                size_t ne = (size_t)48 * T_lat * LH * LW;
                std::vector<float> hl(ne);
                CUDA_CHECK(cudaMemcpy(hl.data(), d_result_lat, ne * 4, cudaMemcpyDeviceToHost));
                char lp[512];
                snprintf(lp, sizeof(lp), "%s/step_%02d.bin", args.dump_latents_dir.c_str(), step);
                std::ofstream lf(lp, std::ios::binary);
                lf.write((const char*)hl.data(), ne * 4);
            }

            // 7. FlashDecoder step(s)
            CUDA_CHECK(cudaEventRecord(ev_s, stream));
            int lr_off = 0;
            for (int f = 0; f < T_lat; ++f) {
                int take = (fd_frame_idx == 0) ? 1 : 4;
                // 7a. Encode LR for this latent step: pixel_unshuffle(16) -> lr_stem(768->48)
                size_t lr_take_bytes = (size_t)take * H * W * 3;
                CUDA_CHECK(cudaMemcpyAsync(d_lr_chunk, h_lr.data() + (size_t)(rgb_cursor + lr_off) * H * W * 3,
                                           lr_take_bytes, cudaMemcpyHostToDevice, stream));
                k_rgb_u8_to_unshuffle16_bf16<<<((int64_t)take * FD_SPAN * 768 + 255) / 256, 256, 0, stream>>>(
                    d_lr_chunk, d_fd_lr_p, take, H, W);
                launch_linear_bf16(d_fd_lr_p, bf16_ptr("fd.lr_stem.weight"), f32_ptr("fd.lr_stem.bias"),
                                   d_fd_lr_f, take * FD_SPAN, 48, 768, stream);
                if (fd_frame_idx == 0) {
                    // Replicate frame 0 into frames 1, 2, 3
                    size_t f0_bytes = (size_t)FD_SPAN * 48 * 2;
                    for (int rep = 1; rep < 4; ++rep) {
                        CUDA_CHECK(cudaMemcpyAsync(d_fd_lr_f + (size_t)rep * FD_SPAN * 48, d_fd_lr_f,
                                                   f0_bytes, cudaMemcpyDeviceToDevice, stream));
                    }
                }
                k_fd_group_lr_early_bf16<<<((int64_t)FD_SPAN * 192 + 255) / 256, 256, 0, stream>>>(
                    d_fd_lr_f, d_fd_lr_e, FD_SPAN);

                // 7b. latent_projection + lr_early_projection
                k_denorm_latent_frame_bf16<<<(FD_SPAN * 48 + 255) / 256, 256, 0, stream>>>(
                    d_result_lat, T_lat, f, f32_ptr("vae.latents_mean"), f32_ptr("vae.latents_std"),
                    d_fd_lat, LH, LW);
                launch_linear_bf16(d_fd_lat, bf16_ptr("fd.latent_projection.weight"),
                                   f32_ptr("fd.latent_projection.bias"), d_fd_h, FD_SPAN, FD_DIM, 48, stream);
                launch_gemm_bf16<EPI_BIAS_ADD>(d_fd_lr_e, bf16_ptr("fd.lr_early_projection.weight"),
                                               nullptr, nullptr, d_fd_h, FD_SPAN, FD_DIM, 192, stream);

                // 7c. Backbone 12 layers (max_frames=2, current_frames=1)
                int bb_prev = (fd_frame_idx == 0) ? 0 : 1;
                int bb_nf = bb_prev + 1;
                for (int bi = 0; bi < 12; ++bi) {
                    std::string bp = "fd.backbone.blocks." + std::to_string(bi);
                    k_rmsnorm_rows_bf16<<<FD_SPAN, 128, 0, stream>>>(d_fd_h, f32_ptr(bp + ".attention_norm.weight"), d_fd_n, FD_SPAN, FD_DIM, 1e-5f);
                    launch_linear_bf16(d_fd_n, bf16_ptr(bp + ".attention.query.weight"), f32_ptr(bp + ".attention.query.bias"), d_fd_q, FD_SPAN, FD_DIM, FD_DIM, stream);
                    __nv_bfloat16* kb = d_fd_bb_k[bi] + (size_t)bb_prev * FD_SPAN * FD_KV;
                    __nv_bfloat16* vb = d_fd_bb_v[bi] + (size_t)bb_prev * FD_SPAN * FD_KV;
                    launch_linear_bf16(d_fd_n, bf16_ptr(bp + ".attention.key.weight"), f32_ptr(bp + ".attention.key.bias"), kb, FD_SPAN, FD_KV, FD_DIM, stream);
                    launch_linear_bf16(d_fd_n, bf16_ptr(bp + ".attention.value.weight"), f32_ptr(bp + ".attention.value.bias"), vb, FD_SPAN, FD_KV, FD_DIM, stream);
                    k_rmsnorm_rows_bf16<<<FD_SPAN * 2, 32, 0, stream>>>(kb, f32_ptr(bp + ".attention.key_norm.weight"), kb, FD_SPAN * 2, 64, 1e-5f);
                    k_rmsnorm_rows_bf16<<<FD_SPAN * 2, 32, 0, stream>>>(vb, f32_ptr(bp + ".attention.value_norm.weight"), vb, FD_SPAN * 2, 64, 1e-5f);
                    dim3 g_fd((LW + 15) / 16, LH, 2);
                    k_flash_local_attn_mma_bf16<<<g_fd, 128, 0, stream>>>(d_fd_q, d_fd_bb_k[bi], d_fd_bb_v[bi], d_fd_ao, LH, LW, 1, bb_nf, 24, 24);
                    launch_gemm_bf16<EPI_BIAS_ADD>(d_fd_ao, bf16_ptr(bp + ".attention.output.weight"), f32_ptr(bp + ".attention.output.bias"), nullptr, d_fd_h, FD_SPAN, FD_DIM, FD_DIM, stream);
                    if (bb_prev == 1) {
                        CUDA_CHECK(cudaMemcpyAsync(d_fd_bb_k[bi], kb, (size_t)FD_SPAN * FD_KV * 2, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_fd_bb_v[bi], vb, (size_t)FD_SPAN * FD_KV * 2, cudaMemcpyDeviceToDevice, stream));
                    }
                    k_rmsnorm_rows_bf16<<<FD_SPAN, 128, 0, stream>>>(d_fd_h, f32_ptr(bp + ".feed_forward_norm.weight"), d_fd_n, FD_SPAN, FD_DIM, 1e-5f);
                    launch_linear_bf16(d_fd_n, bf16_ptr(bp + ".feed_forward.gate.weight"), f32_ptr(bp + ".feed_forward.gate.bias"), d_fd_g, FD_SPAN, FD_HID, FD_DIM, stream);
                    launch_linear_bf16(d_fd_n, bf16_ptr(bp + ".feed_forward.up.weight"), f32_ptr(bp + ".feed_forward.up.bias"), d_fd_u, FD_SPAN, FD_HID, FD_DIM, stream);
                    k_swiglu_bf16<<<((int64_t)FD_SPAN * FD_HID + 255) / 256, 256, 0, stream>>>(d_fd_g, d_fd_u, d_fd_g, (int64_t)FD_SPAN * FD_HID);
                    launch_gemm_bf16<EPI_BIAS_ADD>(d_fd_g, bf16_ptr(bp + ".feed_forward.down.weight"), f32_ptr(bp + ".feed_forward.down.bias"), nullptr, d_fd_h, FD_SPAN, FD_DIM, FD_HID, stream);
                }

                // 7d. Temporal projection + permute + lr_late_projection
                launch_linear_bf16(d_fd_h, bf16_ptr("fd.temporal_projection.weight"), f32_ptr("fd.temporal_projection.bias"), d_fd_tp, FD_SPAN, 4 * FD_DIM, FD_DIM, stream);
                k_fd_temporal_permute_bf16<<<((int64_t)4 * FD_SPAN * FD_DIM + 255) / 256, 256, 0, stream>>>(d_fd_tp, d_fd_h, FD_SPAN, FD_DIM);
                launch_linear_bf16(d_fd_lr_f, bf16_ptr("fd.lr_late_projection.weight"), nullptr, d_fd_lr_l, 4 * FD_SPAN, FD_DIM, 48, stream);
                k_add_inplace_bf16<<<((int64_t)4 * FD_SPAN * FD_DIM + 255) / 256, 256, 0, stream>>>(d_fd_h, d_fd_lr_l, (int64_t)4 * FD_SPAN * FD_DIM);

                // 7e. Temporal refinement 2 layers (max_frames=8, current_frames=4)
                int rf_prev = (fd_frame_idx == 0) ? 0 : 4;
                int rf_nf = rf_prev + 4;
                int rf_tok = 4 * FD_SPAN;
                for (int ri = 0; ri < 2; ++ri) {
                    std::string rp = "fd.temporal_refinement.blocks." + std::to_string(ri);
                    k_rmsnorm_rows_bf16<<<rf_tok, 128, 0, stream>>>(d_fd_h, f32_ptr(rp + ".attention_norm.weight"), d_fd_n, rf_tok, FD_DIM, 1e-5f);
                    launch_linear_bf16(d_fd_n, bf16_ptr(rp + ".attention.query.weight"), f32_ptr(rp + ".attention.query.bias"), d_fd_q, rf_tok, FD_DIM, FD_DIM, stream);
                    __nv_bfloat16* kr = d_fd_rf_k[ri] + (size_t)rf_prev * FD_SPAN * FD_KV;
                    __nv_bfloat16* vr = d_fd_rf_v[ri] + (size_t)rf_prev * FD_SPAN * FD_KV;
                    launch_linear_bf16(d_fd_n, bf16_ptr(rp + ".attention.key.weight"), f32_ptr(rp + ".attention.key.bias"), kr, rf_tok, FD_KV, FD_DIM, stream);
                    launch_linear_bf16(d_fd_n, bf16_ptr(rp + ".attention.value.weight"), f32_ptr(rp + ".attention.value.bias"), vr, rf_tok, FD_KV, FD_DIM, stream);
                    k_rmsnorm_rows_bf16<<<rf_tok * 2, 32, 0, stream>>>(kr, f32_ptr(rp + ".attention.key_norm.weight"), kr, rf_tok * 2, 64, 1e-5f);
                    k_rmsnorm_rows_bf16<<<rf_tok * 2, 32, 0, stream>>>(vr, f32_ptr(rp + ".attention.value_norm.weight"), vr, rf_tok * 2, 64, 1e-5f);
                    dim3 g_rf((LW + 15) / 16, LH * 4, 2);
                    k_flash_local_attn_mma_bf16<<<g_rf, 128, 0, stream>>>(d_fd_q, d_fd_rf_k[ri], d_fd_rf_v[ri], d_fd_ao, LH, LW, 4, rf_nf, 24, 24);
                    launch_gemm_bf16<EPI_BIAS_ADD>(d_fd_ao, bf16_ptr(rp + ".attention.output.weight"), f32_ptr(rp + ".attention.output.bias"), nullptr, d_fd_h, rf_tok, FD_DIM, FD_DIM, stream);
                    if (rf_prev == 4) {
                        CUDA_CHECK(cudaMemcpyAsync(d_fd_rf_k[ri], kr, (size_t)rf_tok * FD_KV * 2, cudaMemcpyDeviceToDevice, stream));
                        CUDA_CHECK(cudaMemcpyAsync(d_fd_rf_v[ri], vr, (size_t)rf_tok * FD_KV * 2, cudaMemcpyDeviceToDevice, stream));
                    }
                    k_rmsnorm_rows_bf16<<<rf_tok, 128, 0, stream>>>(d_fd_h, f32_ptr(rp + ".feed_forward_norm.weight"), d_fd_n, rf_tok, FD_DIM, 1e-5f);
                    launch_linear_bf16(d_fd_n, bf16_ptr(rp + ".feed_forward.gate.weight"), f32_ptr(rp + ".feed_forward.gate.bias"), d_fd_g, rf_tok, FD_HID, FD_DIM, stream);
                    launch_linear_bf16(d_fd_n, bf16_ptr(rp + ".feed_forward.up.weight"), f32_ptr(rp + ".feed_forward.up.bias"), d_fd_u, rf_tok, FD_HID, FD_DIM, stream);
                    k_swiglu_bf16<<<((int64_t)rf_tok * FD_HID + 255) / 256, 256, 0, stream>>>(d_fd_g, d_fd_u, d_fd_g, (int64_t)rf_tok * FD_HID);
                    launch_gemm_bf16<EPI_BIAS_ADD>(d_fd_g, bf16_ptr(rp + ".feed_forward.down.weight"), f32_ptr(rp + ".feed_forward.down.bias"), nullptr, d_fd_h, rf_tok, FD_DIM, FD_HID, stream);
                }

                // 7f. Spatial projection (Linear -> SiLU -> Linear) + pixel_shuffle(16) -> uint8 RGB
                launch_gemm_bf16<EPI_BIAS_SILU>(d_fd_h, bf16_ptr("fd.spatial_projection.0.weight"), f32_ptr("fd.spatial_projection.0.bias"), nullptr, d_fd_g, rf_tok, FD_HID, FD_DIM, stream);
                launch_linear_bf16(d_fd_g, bf16_ptr("fd.spatial_projection.2.weight"), f32_ptr("fd.spatial_projection.2.bias"), d_fd_pix, rf_tok, 768, FD_HID, stream);
                k_fd_pixel_shuffle_u8<<<((int64_t)take * H * W * 3 + 255) / 256, 256, 0, stream>>>(d_fd_pix, d_fd_out_rgb, LH, LW, fd_frame_idx == 0);
                CUDA_CHECK(cudaMemcpyAsync(h_out_rgb.data() + (size_t)rgb_written * H * W * 3,
                                           d_fd_out_rgb, (size_t)take * H * W * 3, cudaMemcpyDeviceToHost, stream));
                rgb_written += take;
                lr_off += take;
                fd_frame_idx++;
            }
            CUDA_CHECK(cudaEventRecord(ev_e, stream));
            CUDA_CHECK(cudaEventSynchronize(ev_e));
            float ms_dec = 0.0f;
            CUDA_CHECK(cudaEventElapsedTime(&ms_dec, ev_s, ev_e));
            out_dec_s += ms_dec * 1e-3;

            latent_offset += T_lat;
            rgb_cursor += T_rgb;
        }
        auto t1 = std::chrono::steady_clock::now();
        out_loop_s = std::chrono::duration<double>(t1 - t0).count();
    };

    for (int w = 0; w < args.warmups; ++w) {
        double ls, ds, fs;
        run_once(ls, ds, fs);
        printf("[warmup %d/%d] loop=%.3f s (dit=%.3f s, dec=%.3f s)\n", w + 1, args.warmups, ls, ds, fs);
    }
    std::vector<double> loops, dits, decs;
    std::vector<uint64_t> run_hashes;
    auto fnv1a64 = [](const uint8_t* data, size_t n) -> uint64_t {
        uint64_t h = 14695981039346656037ULL;
        for (size_t i = 0; i < n; ++i) { h ^= data[i]; h *= 1099511628211ULL; }
        return h;
    };
    for (int r = 0; r < args.runs; ++r) {
        double ls, ds, fs;
        run_once(ls, ds, fs);
        uint64_t hh = fnv1a64(h_out_rgb.data(), h_out_rgb.size());
        loops.push_back(ls); dits.push_back(ds); decs.push_back(fs); run_hashes.push_back(hh);
        printf("[steady %d/%d] loop=%.3f s (%.3f fps) dit=%.3f s dec=%.3f s fnv64=%016llx\n",
               r + 1, args.runs, ls, args.frames / ls, ds, fs, (unsigned long long)hh);
    }
    bool det = true;
    for (size_t i = 1; i < run_hashes.size(); ++i) if (run_hashes[i] != run_hashes[0]) det = false;
    printf("[determinism] %s (%zu runs)\n", det ? "BIT_EXACT_MATCH" : "MISMATCH", run_hashes.size());

    size_t free_b = 0, total_b = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
    printf("[mem] used=%.1f MiB / total=%.1f MiB (free=%.1f MiB)\n",
           (total_b - free_b) / (1024.0 * 1024.0), total_b / (1024.0 * 1024.0), free_b / (1024.0 * 1024.0));

    if (!args.out_rgb_bin.empty()) {
        std::ofstream of(args.out_rgb_bin, std::ios::binary);
        of.write((const char*)h_out_rgb.data(), h_out_rgb.size());
        printf("[out] wrote %s (%zu bytes)\n", args.out_rgb_bin.c_str(), h_out_rgb.size());
    }
    return 0;
}
