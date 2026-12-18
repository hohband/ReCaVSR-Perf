// Shared host/device helpers for the native ReCaVSR CUDA executor.
#pragma once
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <unordered_map>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <algorithm>
#include <memory>
#include <map>
#include <functional>

#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>

using bf16 = __nv_bfloat16;

#define CUDA_CHECK(expr) do { \
    cudaError_t _e = (expr); \
    if (_e != cudaSuccess) { \
        fprintf(stderr, "CUDA error %d (%s) at %s:%d\n", (int)_e, cudaGetErrorString(_e), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

#define CUTLASS_CHECK(expr) do { \
    auto _s = (expr); \
    if (_s != cutlass::Status::kSuccess) { \
        fprintf(stderr, "CUTLASS error (%s) at %s:%d\n", cutlassGetStatusString(_s), __FILE__, __LINE__); \
        exit(1); \
    } \
} while (0)

__host__ __device__ inline float bf2f(bf16 x) { return __bfloat162float(x); }
__host__ __device__ inline bf16 f2bf(float x) { return __float2bfloat16_rn(x); }

__device__ __forceinline__ uint32_t pack2f(float a, float b) {
    __nv_bfloat162 v = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<uint32_t*>(&v);
}
__device__ __forceinline__ void unpack2(uint32_t r, float& a, float& b) {
    __nv_bfloat162 v = *reinterpret_cast<__nv_bfloat162*>(&r);
    a = __bfloat162float(v.x);
    b = __bfloat162float(v.y);
}
__device__ __forceinline__ uint32_t pair_sub_bf16_round(float a, float b) {
    // returns two bf16 values rounded from floats
    return pack2f(a, b);
}

// ---------------------------------------------------------------------------
// Minimal safetensors reader (mmap + header parse)
// ---------------------------------------------------------------------------
struct STInfo {
    std::string dtype;
    std::vector<int64_t> shape;
    size_t off = 0;
    size_t len = 0;
    size_t numel() const {
        size_t n = 1;
        for (auto s : shape) n *= (size_t)s;
        return n;
    }
};

class SafeTensors {
public:
    SafeTensors() = default;
    ~SafeTensors() { close(); }
    SafeTensors(const SafeTensors&) = delete;
    SafeTensors& operator=(const SafeTensors&) = delete;

    void open(const std::string& path) {
        close();
        path_ = path;
        HANDLE h = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                               OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("cannot open " + path);
        LARGE_INTEGER fs; if (!GetFileSizeEx(h, &fs)) throw std::runtime_error("GetFileSizeEx failed");
        file_size_ = (size_t)fs.QuadPart;
        mapping_ = CreateFileMappingA(h, nullptr, PAGE_READONLY, 0, 0, nullptr);
        CloseHandle(h);
        if (!mapping_) throw std::runtime_error("CreateFileMapping failed for " + path);
        view_ = (const uint8_t*)MapViewOfFile(mapping_, FILE_MAP_READ, 0, 0, 0);
        if (!view_) throw std::runtime_error("MapViewOfFile failed for " + path);
        mapped_ = true;
        uint64_t n = 0;
        memcpy(&n, view_, 8);
        if (n == 0 || n > file_size_ - 8) throw std::runtime_error("bad safetensors header length");
        header_.assign((const char*)view_ + 8, (size_t)n);
        data_offset_ = 8 + (size_t)n;
        parse_header();
    }

    void close() {
        if (view_) { UnmapViewOfFile((LPCVOID)view_); view_ = nullptr; }
        if (mapping_) { CloseHandle(mapping_); mapping_ = nullptr; }
        mapped_ = false;
        infos_.clear();
    }

    bool has(const std::string& key) const { return infos_.count(key) != 0; }
    const STInfo& info(const std::string& key) const {
        auto it = infos_.find(key);
        if (it == infos_.end()) throw std::runtime_error("missing tensor: " + key);
        return it->second;
    }
    const void* ptr(const std::string& key) const {
        return view_ + data_offset_ + info(key).off;
    }
    size_t numel(const std::string& key) const { return info(key).numel(); }

private:
    void parse_header() {
        size_t pos = 0;
        auto skip_ws = [&]() {
            while (pos < header_.size() && (header_[pos] == ' ' || header_[pos] == '\n' || header_[pos] == '\r' || header_[pos] == '\t')) ++pos;
        };
        auto skip_ws_and_comma = [&]() {
            skip_ws();
            if (pos < header_.size() && header_[pos] == ',') { ++pos; skip_ws(); }
        };
        auto parse_string = [&]() -> std::string {
            if (header_[pos] != '"') throw std::runtime_error("json string expected");
            ++pos;
            std::string s;
            while (pos < header_.size() && header_[pos] != '"') {
                char c = header_[pos++];
                if (c == '\\' && pos < header_.size()) {
                    char e = header_[pos++];
                    if (e == 'n') s.push_back('\n');
                    else if (e == 't') s.push_back('\t');
                    else s.push_back(e);
                } else s.push_back(c);
            }
            if (pos >= header_.size()) throw std::runtime_error("unterminated string");
            ++pos;
            return s;
        };
        auto parse_int = [&]() -> int64_t {
            skip_ws();
            bool neg = false;
            if (header_[pos] == '-') { neg = true; ++pos; }
            int64_t v = 0;
            while (pos < header_.size() && header_[pos] >= '0' && header_[pos] <= '9') { v = v * 10 + (header_[pos++] - '0'); }
            return neg ? -v : v;
        };
        skip_ws();
        if (pos >= header_.size() || header_[pos] != '{') throw std::runtime_error("bad json");
        ++pos;
        while (true) {
            skip_ws_and_comma();
            if (pos >= header_.size()) break;
            if (header_[pos] == '}') break;
            std::string key = parse_string();
            skip_ws();
            if (header_[pos] != ':') throw std::runtime_error("json colon expected");
            ++pos;
            skip_ws();
            if (header_[pos] != '{') throw std::runtime_error("json object expected");
            size_t obj_start = pos;
            // find matching closing brace (handles nested arrays only; no nested objects except metadata)
            int depth = 0;
            size_t p = pos;
            bool in_str = false;
            while (p < header_.size()) {
                char c = header_[p];
                if (in_str) {
                    if (c == '\\') { p += 2; continue; }
                    if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{') depth++;
                    else if (c == '}') { depth--; if (depth == 0) { ++p; break; } }
                }
                ++p;
            }
            std::string obj = header_.substr(obj_start, p - obj_start);
            pos = p;
            if (key == "__metadata__") continue;
            STInfo info;
            // dtype
            size_t q = obj.find("\"dtype\"");
            if (q == std::string::npos) throw std::runtime_error("missing dtype for " + key);
            q = obj.find('"', q + 8);
            size_t qe = obj.find('"', q + 1);
            info.dtype = obj.substr(q + 1, qe - q - 1);
            // shape
            q = obj.find("\"shape\"");
            q = obj.find('[', q);
            qe = obj.find(']', q);
            {
                std::string arr = obj.substr(q + 1, qe - q - 1);
                size_t a = 0;
                while (a < arr.size()) {
                    while (a < arr.size() && (arr[a] == ' ' || arr[a] == ',')) ++a;
                    if (a >= arr.size()) break;
                    bool neg = false;
                    if (arr[a] == '-') { neg = true; ++a; }
                    int64_t v = 0;
                    while (a < arr.size() && arr[a] >= '0' && arr[a] <= '9') v = v * 10 + (arr[a++] - '0');
                    info.shape.push_back(neg ? -v : v);
                }
            }
            // data_offsets
            q = obj.find("\"data_offsets\"");
            q = obj.find('[', q);
            qe = obj.find(']', q);
            {
                std::string arr = obj.substr(q + 1, qe - q - 1);
                size_t comma = arr.find(',');
                if (comma == std::string::npos) throw std::runtime_error("bad data_offsets");
                info.off = (size_t)strtoull(arr.substr(0, comma).c_str(), nullptr, 10);
                size_t end = (size_t)strtoull(arr.substr(comma + 1).c_str(), nullptr, 10);
                info.len = end - info.off;
            }
            infos_.emplace(key, std::move(info));
        }
    }

    std::string path_;
    HANDLE mapping_ = nullptr;
    const uint8_t* view_ = nullptr;
    bool mapped_ = false;
    size_t file_size_ = 0;
    size_t data_offset_ = 0;
    std::string header_;
    std::unordered_map<std::string, STInfo> infos_;
};

// ---------------------------------------------------------------------------
// GPU allocation helpers / global tensor registry + category accounting
// ---------------------------------------------------------------------------
enum AllocCat : int {
    CAT_DIT_LAYER_WEIGHTS = 0,
    CAT_DIT_STREAM_SLOTS,
    CAT_DIT_OTHER_WEIGHTS,
    CAT_DIT_CONDITIONING,
    CAT_DIT_KV_CACHES,
    CAT_DIT_WORKSPACE,
    CAT_LQ_WORKSPACE,
    CAT_FLASH_WEIGHTS,
    CAT_FLASH_KV_CACHES,
    CAT_FLASH_WORKSPACE,
    CAT_INPUTS,
    CAT_MISC_TEMPS,
    CAT_COUNT
};
inline const char* const kAllocCatNames[CAT_COUNT] = {
    "dit_layer_weights_resident", "dit_stream_slots", "dit_other_weights",
    "dit_conditioning_kv_mod_rope", "dit_kv_caches", "dit_workspace",
    "lq_workspace", "flash_weights", "flash_kv_caches", "flash_workspace",
    "inputs", "misc_temps"
};
inline size_t g_gpu_bytes = 0;
inline size_t g_gpu_peak = 0;
inline size_t g_cat_current[CAT_COUNT] = {0};
inline size_t g_cat_peak[CAT_COUNT] = {0};
inline size_t g_cat_at_peak[CAT_COUNT] = {0};
inline int g_alloc_cat = CAT_MISC_TEMPS;
struct AllocCatScope {
    int prev;
    explicit AllocCatScope(int c) : prev(g_alloc_cat) { g_alloc_cat = c; }
    ~AllocCatScope() { g_alloc_cat = prev; }
};
struct AllocTrack { size_t bytes; int cat; };
inline std::unordered_map<void*, AllocTrack> g_alloc_track;

template <typename T>
T* gpu_alloc(size_t n) {
    size_t bytes = n * sizeof(T);
    size_t padded = (bytes + 255) & ~size_t(255);
    void* p = nullptr;
    CUDA_CHECK(cudaMalloc(&p, padded));
    int cat = g_alloc_cat;
    if (cat < 0 || cat >= CAT_COUNT) cat = CAT_MISC_TEMPS;
    g_alloc_track[p] = AllocTrack{padded, cat};
    g_gpu_bytes += padded;
    g_cat_current[cat] += padded;
    if (g_cat_current[cat] > g_cat_peak[cat]) g_cat_peak[cat] = g_cat_current[cat];
    if (g_gpu_bytes > g_gpu_peak) {
        g_gpu_peak = g_gpu_bytes;
        for (int i = 0; i < CAT_COUNT; ++i) g_cat_at_peak[i] = g_cat_current[i];
    }
    return (T*)p;
}
inline void gpu_free(void* p, size_t n, size_t elem_size) {
    if (!p) return;
    size_t bytes = (n * elem_size + 255) & ~size_t(255);
    auto it = g_alloc_track.find(p);
    if (it != g_alloc_track.end()) {
        g_gpu_bytes -= it->second.bytes;
        g_cat_current[it->second.cat] -= it->second.bytes;
        g_alloc_track.erase(it);
    } else {
        g_gpu_bytes -= bytes;
    }
    CUDA_CHECK(cudaFree(p));
}
inline void print_gpu_breakdown(FILE* f, const char* title, const size_t* vals) {
    size_t total = 0;
    for (int i = 0; i < CAT_COUNT; ++i) total += vals[i];
    fprintf(f, "[native] %s (total %.2f GiB / %.1f MiB):\n", title,
            (double)total / 1073741824.0, (double)total / 1048576.0);
    for (int i = 0; i < CAT_COUNT; ++i) {
        if (vals[i] == 0) continue;
        fprintf(f, "[native]   %-28s %8.1f MiB (%.3f GiB)\n", kAllocCatNames[i],
                vals[i] / 1048576.0, vals[i] / 1073741824.0);
    }
}
template <typename T>
void gpu_free(T* p, size_t n) { gpu_free((void*)p, n, sizeof(T)); }

// Upload BF16 tensor from a safetensors file.
inline bf16* upload_bf16(const SafeTensors& st, const std::string& name, size_t expect_numel = (size_t)-1) {
    const STInfo& in = st.info(name);
    if (in.dtype != "BF16") throw std::runtime_error("expected BF16 for " + name + ", got " + in.dtype);
    if (expect_numel != (size_t)-1 && in.numel() != expect_numel)
        throw std::runtime_error("shape mismatch for " + name);
    bf16* p = gpu_alloc<bf16>(in.numel());
    CUDA_CHECK(cudaMemcpy(p, st.ptr(name), in.numel() * 2, cudaMemcpyHostToDevice));
    return p;
}

inline float* upload_f32(const SafeTensors& st, const std::string& name) {
    const STInfo& in = st.info(name);
    if (in.dtype != "F32") throw std::runtime_error("expected F32 for " + name + ", got " + in.dtype);
    float* p = gpu_alloc<float>(in.numel());
    CUDA_CHECK(cudaMemcpy(p, st.ptr(name), in.numel() * 4, cudaMemcpyHostToDevice));
    return p;
}

// Upload F32 master tensor converted to BF16 (round-to-nearest-even) on host.
inline bf16* upload_f32_as_bf16(const SafeTensors& st, const std::string& name) {
    const STInfo& in = st.info(name);
    if (in.dtype != "F32") throw std::runtime_error("expected F32 for " + name + ", got " + in.dtype);
    size_t n = in.numel();
    const float* src = (const float*)st.ptr(name);
    std::vector<bf16> tmp(n);
    for (size_t i = 0; i < n; ++i) tmp[i] = __float2bfloat16_rn(src[i]);
    bf16* p = gpu_alloc<bf16>(n);
    CUDA_CHECK(cudaMemcpy(p, tmp.data(), n * 2, cudaMemcpyHostToDevice));
    return p;
}

inline void upload_f32_direct_gpu(const SafeTensors& st, const std::string& name, float* dst) {
    const STInfo& in = st.info(name);
    if (in.dtype != "F32") throw std::runtime_error("expected F32 for " + name);
    CUDA_CHECK(cudaMemcpy(dst, st.ptr(name), in.numel() * 4, cudaMemcpyHostToDevice));
}

// Simple array parser for model JSON numbers.
inline std::vector<float> json_number_array(const std::string& path, const std::string& key) {
    std::ifstream f(path);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::stringstream ss; ss << f.rdbuf();
    std::string s = ss.str();
    size_t p = s.find("\"" + key + "\"");
    if (p == std::string::npos) throw std::runtime_error("key not found in json: " + key);
    p = s.find('[', p);
    size_t e = s.find(']', p);
    if (p == std::string::npos || e == std::string::npos) throw std::runtime_error("bad array for " + key);
    std::string arr = s.substr(p + 1, e - p - 1);
    std::vector<float> out;
    size_t i = 0;
    while (i < arr.size()) {
        while (i < arr.size() && (arr[i] == ' ' || arr[i] == ',' || arr[i] == '\n' || arr[i] == '\r' || arr[i] == '\t')) ++i;
        if (i >= arr.size()) break;
        char* endp = nullptr;
        float v = strtof(arr.c_str() + i, &endp);
        if (endp == arr.c_str() + i) break;
        out.push_back(v);
        i = (size_t)(endp - arr.c_str());
    }
    return out;
}

inline std::string g_dump_dir;

// Optional lightweight CUDA-event profiling (enabled with --profile).
inline bool g_prof = false;
struct ProfAgg { int calls = 0; double ms = 0.0; };
inline std::map<std::string, ProfAgg> g_prof_agg;
struct ProfSpan { cudaEvent_t a, b; std::string tag; };
inline std::vector<ProfSpan> g_prof_spans;
struct ProfScope {
    bool on;
    cudaEvent_t a = nullptr, b = nullptr;
    cudaStream_t s = nullptr;
    std::string tag;
    ProfScope(const char* t, cudaStream_t stream) : on(g_prof), s(stream), tag(t) {
        if (on) {
            cudaEventCreate(&a);
            cudaEventCreate(&b);
            cudaEventRecord(a, stream);
        }
    }
    ~ProfScope() {
        if (on) {
            cudaEventRecord(b, s);
            g_prof_spans.push_back(ProfSpan{a, b, tag});
        }
    }
};
inline void prof_reset() {
    for (auto& sp : g_prof_spans) { cudaEventDestroy(sp.a); cudaEventDestroy(sp.b); }
    g_prof_spans.clear();
    g_prof_agg.clear();
}
inline void prof_harvest() {
    for (auto& sp : g_prof_spans) {
        float ms = 0.f;
        if (cudaEventSynchronize(sp.b) == cudaSuccess && cudaEventElapsedTime(&ms, sp.a, sp.b) == cudaSuccess) {
            auto& ag = g_prof_agg[sp.tag];
            ag.calls++;
            ag.ms += ms;
        }
        cudaEventDestroy(sp.a);
        cudaEventDestroy(sp.b);
    }
    g_prof_spans.clear();
}
inline void prof_print(FILE* f) {
    fprintf(f, "[native] profile buckets:\n");
    std::vector<std::pair<std::string, ProfAgg>> v(g_prof_agg.begin(), g_prof_agg.end());
    std::sort(v.begin(), v.end(), [](const auto& x, const auto& y) { return x.second.ms > y.second.ms; });
    for (auto& kv : v) {
        fprintf(f, "[native]   %-34s calls=%5d total=%8.2f ms avg=%7.3f ms\n",
                kv.first.c_str(), kv.second.calls, kv.second.ms,
                kv.second.ms / (kv.second.calls ? kv.second.calls : 1));
    }
}
inline void dump_gpu(const std::string& name, const void* ptr, size_t bytes) {
    if (g_dump_dir.empty()) return;
    std::vector<uint8_t> tmp(bytes);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(tmp.data(), ptr, bytes, cudaMemcpyDeviceToHost));
    std::ofstream f(g_dump_dir + "/" + name, std::ios::binary);
    if (!f) throw std::runtime_error("cannot write dump " + name);
    f.write((const char*)tmp.data(), (std::streamsize)bytes);
}
inline std::vector<uint8_t> read_file_bytes(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open " + path);
    std::streamsize n = f.tellg();
    f.seekg(0);
    std::vector<uint8_t> buf((size_t)n);
    if (!f.read((char*)buf.data(), n)) throw std::runtime_error("read failed " + path);
    return buf;
}
