#include "kernels.cuh"
#include "attention_scalar.cuh"
#include "attention_warp.cuh"
#include "attention_mma.cuh"

extern "C" void gemm_api(const BF16*, const BF16*, const BF16*, BF16*, int, int, int, int, cudaStream_t);
extern "C" void attention_dit_api(const BF16*, const BF16*, const BF16*, const BF16*, const BF16*, const int*, BF16*, int, int, int, int, int, cudaStream_t);

#include <windows.h>
#include <psapi.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {

struct MappedFile {
    HANDLE file = INVALID_HANDLE_VALUE;
    HANDLE mapping = nullptr;
    const uint8_t* data = nullptr;
    uint64_t size = 0;
    explicit MappedFile(const std::string& path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
        if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot open " + path);
        LARGE_INTEGER value{};
        if (!GetFileSizeEx(file, &value)) throw std::runtime_error("GetFileSizeEx failed");
        size = value.QuadPart;
        mapping = CreateFileMappingA(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        if (!mapping) throw std::runtime_error("CreateFileMapping failed");
        data = static_cast<const uint8_t*>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
        if (!data) throw std::runtime_error("MapViewOfFile failed");
    }
    ~MappedFile() {
        if (data) UnmapViewOfFile(data);
        if (mapping) CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE) CloseHandle(file);
    }
};

struct TensorView {
    std::string dtype;
    std::vector<int> shape;
    uint64_t offset = 0;
    uint64_t bytes = 0;
};

struct Pack {
    MappedFile mapped;
    std::string header;
    explicit Pack(const std::string& path) : mapped(path) {
        if (mapped.size < 16 || std::memcmp(mapped.data, "RCVSR001", 8) != 0)
            throw std::runtime_error("Invalid model pack");
        uint64_t bytes = 0;
        std::memcpy(&bytes, mapped.data + 8, 8);
        header.assign(reinterpret_cast<const char*>(mapped.data + 16), bytes);
    }
    TensorView view(const std::string& name) const {
        const std::string needle = "\"name\":\"" + name + "\"";
        size_t p = header.find(needle);
        if (p == std::string::npos) throw std::runtime_error("Missing tensor " + name);
        TensorView out;
        auto field = [&](const std::string& key) {
            size_t pos = header.find("\"" + key + "\":", p);
            if (pos == std::string::npos) throw std::runtime_error("Missing field " + key);
            return pos + key.size() + 3;
        };
        size_t dt = field("dtype");
        out.dtype = header.substr(dt + 1, header.find('"', dt + 1) - dt - 1);
        size_t sh = field("shape");
        size_t end = header.find(']', sh);
        std::string dims = header.substr(sh + 1, end - sh - 1);
        size_t cur = 0;
        while (cur < dims.size()) {
            size_t comma = dims.find(',', cur);
            out.shape.push_back(std::stoi(dims.substr(cur, comma - cur)));
            if (comma == std::string::npos) break;
            cur = comma + 1;
        }
        out.offset = std::stoull(header.substr(field("offset")));
        out.bytes = std::stoull(header.substr(field("bytes")));
        return out;
    }
    template <typename T>
    const T* get(const std::string& name) const {
        const auto v = view(name);
        if (v.offset + v.bytes > mapped.size) throw std::runtime_error("Tensor outside file");
        return reinterpret_cast<const T*>(mapped.data + v.offset);
    }
};

struct DeviceBuffer {
    void* ptr = nullptr;
    size_t bytes = 0;
    static size_t allocated;
    static size_t peak;
    explicit DeviceBuffer(size_t size = 0) { reset(size); }
    ~DeviceBuffer() { if (ptr) cudaFree(ptr); }
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    DeviceBuffer(DeviceBuffer&& other) noexcept : ptr(other.ptr), bytes(other.bytes) {
        other.ptr = nullptr; other.bytes = 0;
    }
    DeviceBuffer& operator=(DeviceBuffer&& other) noexcept {
        if (this != &other) {
            reset(0);
            ptr = other.ptr; bytes = other.bytes;
            other.ptr = nullptr; other.bytes = 0;
        }
        return *this;
    }
    void reset(size_t size) {
        if (size == bytes) return;
        if (ptr) { CUDA_CHECK(cudaFree(ptr)); allocated -= bytes; }
        ptr = nullptr; bytes = 0;
        if (size) {
            CUDA_CHECK(cudaMalloc(&ptr, size));
            bytes = size;
            allocated += size;
            peak = std::max(peak, allocated);
        }
    }
    template <typename T>
    T* as() { return static_cast<T*>(ptr); }
    template <typename T>
    const T* as() const { return static_cast<const T*>(ptr); }
};
size_t DeviceBuffer::allocated = 0;
size_t DeviceBuffer::peak = 0;

DeviceBuffer upload_buffer(const void* source, size_t bytes) {
    DeviceBuffer out(bytes);
    CUDA_CHECK(cudaMemcpy(out.ptr, source, bytes, cudaMemcpyHostToDevice));
    return out;
}

template <typename T>
DeviceBuffer upload_pack(const Pack& pack, const std::string& name) {
    const auto v = pack.view(name);
    return upload_buffer(pack.get<T>(name), v.bytes);
}

struct Linear {
    DeviceBuffer weight;
    DeviceBuffer bias;
    const BF16* w = nullptr;
    const BF16* b = nullptr;
    const BF16* host_w = nullptr;
    const BF16* host_b = nullptr;
    size_t host_w_bytes = 0, host_b_bytes = 0;
};

Linear load_linear(const Pack& pack, const std::string& name, bool bias = true) {
    Linear out;
    out.weight = upload_pack<BF16>(pack, name + "_w");
    out.w = out.weight.as<BF16>();
    if (bias) {
        out.bias = upload_pack<BF16>(pack, name + "_b");
        out.b = out.bias.as<BF16>();
    }
    return out;
}

Linear map_linear(const Pack& pack, const std::string& name, bool bias = true) {
    Linear out;
    const auto weight = pack.view(name + "_w");
    out.host_w = pack.get<BF16>(name + "_w");
    out.host_w_bytes = weight.bytes;
    if (bias) {
        const auto b = pack.view(name + "_b");
        out.host_b = pack.get<BF16>(name + "_b");
        out.host_b_bytes = b.bytes;
    }
    return out;
}

struct Cache {
    DeviceBuffer key, value;
    int cap = 0;
};

struct DiTLayer {
    Linear qkv, out1, q2, out2, ffn1, ffn2;
    DeviceBuffer norm2w, norm2b, normq1, normk1, normq2, mods, crossk, crossv;
    const BF16 *n2w, *n2b, *nq1, *nk1, *nq2, *ck, *cv;
    const float* modulation;
    Cache cache;
    int cap = 0;
    std::string action;
};

struct DecoderLayer {
    Linear q, k, v, out, gate, up, down;
    DeviceBuffer attn_norm, ffn_norm, key_norm, value_norm, cache_k, cache_v;
    const float *an, *fn, *kn, *vn;
};

struct Tables {
    DeviceBuffer cos, sin;
};

struct StepMeta {
    std::map<std::string, std::vector<int>> valid, positions, source, slots;
};

int action_cap(const std::string& action) {
    if (action == "none") return 0;
    if (action == "recent_1") return 1;
    if (action == "recent_2" || action == "anchor") return 2;
    if (action == "recent_4" || action == "recent_2_anchor") return 4;
    if (action == "recent_4_anchor") return 6;
    throw std::runtime_error("Unknown action " + action);
}

std::vector<int> retained(const std::vector<int>& ids, const std::string& action) {
    int recent = 0;
    bool anchor = false;
    if (action == "recent_1") recent = 1;
    else if (action == "recent_2") recent = 2;
    else if (action == "recent_4") recent = 4;
    else if (action == "anchor") anchor = true;
    else if (action == "recent_2_anchor") { recent = 2; anchor = true; }
    else if (action == "recent_4_anchor") { recent = 4; anchor = true; }
    std::vector<int> anchor_ids;
    if (anchor) {
        for (int id : ids)
            if (id >= 5 && (id - 5) % 6 == 0) anchor_ids.push_back(id);
    }
    const int anchor_first = anchor_ids.size() > 2 ? anchor_ids[anchor_ids.size() - 2] : 0;
    std::vector<int> keep;
    for (int id : ids) {
        bool take = recent && id >= ids.back() - recent + 1;
        if (anchor && id >= anchor_first &&
            std::find(anchor_ids.begin(), anchor_ids.end(), id) != anchor_ids.end()) take = true;
        if (take) keep.push_back(id);
    }
    return keep;
}

struct Planner {
    std::string action;
    int cap;
    std::map<int, int> frame_to_slot;
    int next = 0;
    void metadata(int origin, StepMeta& out) const {
        auto& valid = out.valid[action];
        auto& positions = out.positions[action];
        auto& slots = out.slots[action];
        valid.assign(cap, 0); positions.assign(cap, 0); slots.assign(cap, -1);
        for (const auto& [frame, slot] : frame_to_slot) {
            valid[slot] = 1;
            positions[slot] = frame - origin;
            slots[slot] = slot;
        }
    }
    void commit(int start, int frames, StepMeta& out) {
        std::vector<int> candidates;
        for (const auto& [frame, slot] : frame_to_slot) candidates.push_back(frame);
        for (int i = start; i < start + frames; ++i) candidates.push_back(i);
        auto selected = retained(candidates, action);
        std::map<int, int> remain;
        for (int frame : selected)
            if (frame_to_slot.count(frame)) remain[frame] = frame_to_slot[frame];
        std::vector<bool> used(cap, false);
        for (const auto& [frame, slot] : remain) used[slot] = true;
        auto& src = out.source[action];
        src.assign(cap, -1);
        for (int frame : selected) {
            if (remain.count(frame)) continue;
            int slot = 0;
            while (used[slot]) ++slot;
            used[slot] = true;
            src[slot] = frame - start;
            remain[frame] = slot;
        }
        frame_to_slot = remain;
        next += frames;
    }
};

__global__ void kv_commit_kernel(
    BF16* cache_k, BF16* cache_v, const BF16* current_k, const BF16* current_v,
    const int* source, int cap, int span, int dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= cap * span * dim) return;
    const int slot = index / (span * dim);
    const int src = source[slot];
    if (src < 0) return;
    const int offset = index % (span * dim);
    cache_k[index] = current_k[src * span * dim + offset];
    cache_v[index] = current_v[src * span * dim + offset];
}

__global__ void silu_kernel(BF16* x, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        const float v = bf2f(x[i]);
        x[i] = f2bf(v / (1.0f + expf(-v)));
    }
}

void silu(BF16* x, int count) {
    silu_kernel<<<(count + 255) / 256, 256>>>(x, count);
    CUDA_CHECK(cudaGetLastError());
}

__global__ void copy_fused_v_kernel(const BF16* qkv, BF16* output, int tokens, int dim) {
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= tokens * dim) return;
    const int d = index % dim, token = index / dim;
    output[index] = qkv[(int64_t)token * 3 * dim + 2 * dim + d];
}

__global__ void latent_prepare_kernel(
    const float* latent, const BF16* mean, const BF16* std, BF16* out,
    int span, int frames, int latent_index) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= span * 48) return;
    const int pixel = i % span, c = i / span;
    const BF16 raw = f2bf(latent[(c * frames + latent_index) * span + pixel]);
    const BF16 scaled = f2bf(bf2f(raw) * bf2f(std[c]));
    const BF16 result_value = f2bf(bf2f(scaled) + bf2f(mean[c]));
    out[pixel * 48 + c] = result_value;
}

__global__ void lr_pack_kernel(const BF16* lq, BF16* out, int span, int height, int width,
                               bool first, int lq_offset, int total_frames) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * span * 768) return;
    const int k = i % 768;
    const int m = i / 768;
    const int pixel = m % span, f = m / span;
    const int y = pixel / width, x = pixel % width;
    const int ph = (k / 16) % 16, pw = k % 16, c = k / 256;
    const int iy = y * 16 + ph, ix = x * 16 + pw;
    const int source_frame = first ? 0 : lq_offset + f;
    out[i] = lq[(((int64_t)c * total_frames + source_frame) * (height * 16) + iy) * (width * 16) + ix];
}

__global__ void early_pack_kernel(const BF16* features, BF16* out, int span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= span * 192) return;
    const int k = i % 192, pixel = i / 192;
    out[i] = features[(k / 48) * span * 48 + pixel * 48 + k % 48];
}

__global__ void temporal_add_kernel(
    const BF16* projected, const BF16* late, BF16* hidden, int span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 4 * span * 512) return;
    const int c = i % 512, pixel = (i / 512) % span, f = i / (512 * span);
    const int p = pixel * 2048 + f * 512 + c;
    hidden[i] = f2bf(bf2f(projected[p]) + bf2f(late[i]));
}

__global__ void rgb_finish_kernel(
    const BF16* packed, uint8_t* output, int output_offset, int skip,
    int latent_h, int latent_w) {
    const int H = latent_h * 16, W = latent_w * 16;
    const int frames = 4 - skip;
    const int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= frames * H * W * 3) return;
    const int c = index % 3;
    const int x = (index / 3) % W;
    const int y = (index / 3) / W % H;
    const int f = (index / 3) / ((int64_t)W * H) + skip;
    const int ly = y / 16, lx = x / 16, ph = y % 16, pw = x % 16;
    const int pixel = ly * latent_w + lx;
    const float v = bf2f(packed[(f * latent_h * latent_w + pixel) * 768 + c * 256 + ph * 16 + pw]);
    const int rounded = int(roundf((fminf(fmaxf(v, -1.0f), 1.0f) + 1.0f) * 127.5f));
    output[((int64_t)(output_offset + f - skip) * H * W + y * W + x) * 3 + c] = uint8_t(rounded);
}

static void debug_dump(const char* name, const void* data, size_t bytes);

class Executor {
public:
    Executor(const std::string& pack_path, const std::string& input_path)
        : pack(pack_path), input(input_path) {
        if (std::memcmp(input.data, "RCVIN001", 8) != 0)
            throw std::runtime_error("Invalid input pack");
        stream_weights = getenv("RECAVSR_STREAM_WEIGHTS") != nullptr;
        if (getenv("RECAVSR_PIN_PACK")) {
            CUDA_CHECK(cudaHostRegister(const_cast<uint8_t*>(pack.mapped.data), pack.mapped.size,
                                        cudaHostRegisterReadOnly));
            pinned_bytes = pack.mapped.size;
        }
        load_weights();
        allocate();
        prepare_tables();
        prepare_input();
        prepare_metadata();
    }
    ~Executor() {
        if (pinned_bytes) cudaHostUnregister(const_cast<uint8_t*>(pack.mapped.data));
    }

    void run(int run_index, const std::string& output_path);

private:
    Pack pack;
    MappedFile input;
    static constexpr int H = 960, W = 1280, LH = 60, LW = 80, SPAN = 1200;
    static constexpr int DIM = 3072, FFN = 14336;
    Linear patch, sr, lq_out, lq_conv1, lq_conv2, back_proj;
    DeviceBuffer lq_norm1, lq_norm2, back_shift, back_scale, back_mod, dec_mean, dec_std;
    std::vector<DiTLayer> layers;
    std::array<DecoderLayer, 14> decoder;
    Linear dec_latent, dec_temporal, dec_spatial0, dec_spatial1, dec_lr_stem, dec_lr_early, dec_lr_late;
    DeviceBuffer source_u8, noise_all, output_u8;
    DeviceBuffer lq, previous_lq, result, recycle, hidden, hidden2, norm, qkv, qnorm, knorm;
    DeviceBuffer qrot, krot, kspat, past_rot, vnorm, attn, ffn, temp, temp2, im2col, c1, c1_prev;
    DeviceBuffer tables_spatial_cos, tables_spatial_sin, tables_combined_cos, tables_combined_sin;
    DeviceBuffer tables_past_cos, tables_past_sin, meta_src, meta_slots;
    DeviceBuffer dec_hidden, dec_norm, dec_q, dec_k, dec_v, dec_allk, dec_allv, dec_attn;
    DeviceBuffer dec_gate, dec_up, dec_features, dec_early, dec_late, dec_packed, dec_temp;
    DeviceBuffer dec_qcos, dec_qsin, dec_kcos, dec_ksin;
    std::array<Tables, 6> current_tables, spatial_tables;
    std::map<std::pair<int, std::string>, Tables> past_tables;
    Tables bbq_first, bbq_later, bbk_first, bbk_later;
    Tables rfq_first, rfq_later, rfk_first, rfk_later;
    std::array<StepMeta, 6> metadata;
    std::vector<uint8_t> host_output;
    double dit_ms = 0.0, decoder_ms = 0.0;
    bool stream_weights = false;
    uint64_t pinned_bytes = 0, streamed_bytes = 0;

    void load_weights();
    void stage_layer(DiTLayer& layer);
    void release_layer(DiTLayer& layer);
    void allocate();
    void prepare_tables();
    void prepare_input();
    void prepare_metadata();
    void dit_step(int step, int start, int valid, int frames);
    void decode_step(int latent_index, int lq_offset, int output_offset);
    void reset_state();
    double wall();
};

void Executor::load_weights() {
    patch = load_linear(pack, "front.patch");
    sr = load_linear(pack, "front.sr");
    lq_out = load_linear(pack, "front.lq_out");
    lq_conv1 = load_linear(pack, "front.lq_conv1");
    lq_conv2 = load_linear(pack, "front.lq_conv2");
    back_proj = load_linear(pack, "back.proj");
    lq_norm1 = upload_pack<BF16>(pack, "front.lq_norm1_w");
    lq_norm2 = upload_pack<BF16>(pack, "front.lq_norm2_w");
    back_shift = upload_pack<float>(pack, "back.shift");
    back_scale = upload_pack<float>(pack, "back.scale");
    back_mod.reset(2 * DIM * sizeof(float));
    CUDA_CHECK(cudaMemcpy(back_mod.ptr, back_shift.ptr, DIM * sizeof(float), cudaMemcpyDeviceToDevice));
    CUDA_CHECK(cudaMemcpy(back_mod.as<float>() + DIM, back_scale.ptr, DIM * sizeof(float), cudaMemcpyDeviceToDevice));
    const std::string actions[] = {
        "none","none","recent_1","none","recent_2","none","recent_2","recent_4",
        "none","recent_2_anchor","recent_4","recent_4_anchor","recent_2",
        "recent_4_anchor","anchor","recent_4_anchor","recent_2","recent_4_anchor",
        "recent_2_anchor","recent_4","recent_2","none","recent_2_anchor","recent_2",
        "none","recent_2","none","recent_1","none","none"
    };
    layers.resize(30);
    for (int i = 0; i < 30; ++i) {
        const std::string p = "layer" + std::string(i < 10 ? "0" : "") + std::to_string(i) + ".";
        auto& l = layers[i];
        if (stream_weights) {
            l.qkv = map_linear(pack, p + "a1_qkv");
            l.out1 = map_linear(pack, p + "a1_out");
            l.q2 = map_linear(pack, p + "a2_q");
            l.out2 = map_linear(pack, p + "a2_out");
            l.ffn1 = map_linear(pack, p + "ffn1");
            l.ffn2 = map_linear(pack, p + "ffn2");
        } else {
            l.qkv = load_linear(pack, p + "a1_qkv");
            l.out1 = load_linear(pack, p + "a1_out");
            l.q2 = load_linear(pack, p + "a2_q");
            l.out2 = load_linear(pack, p + "a2_out");
            l.ffn1 = load_linear(pack, p + "ffn1");
            l.ffn2 = load_linear(pack, p + "ffn2");
        }
        l.norm2w = upload_pack<BF16>(pack, p + "norm2_w");
        l.norm2b = upload_pack<BF16>(pack, p + "norm2_b");
        l.normq1 = upload_pack<BF16>(pack, p + "a1_norm_q_w");
        l.normk1 = upload_pack<BF16>(pack, p + "a1_norm_k_w");
        l.normq2 = upload_pack<BF16>(pack, p + "a2_norm_q_w");
        l.mods = upload_pack<float>(pack, p + "mods");
        l.crossk = upload_pack<BF16>(pack, p + "cross_k");
        l.crossv = upload_pack<BF16>(pack, p + "cross_v");
        l.n2w = l.norm2w.as<BF16>(); l.n2b = l.norm2b.as<BF16>();
        l.nq1 = l.normq1.as<BF16>(); l.nk1 = l.normk1.as<BF16>(); l.nq2 = l.normq2.as<BF16>();
        l.modulation = l.mods.as<float>(); l.ck = l.crossk.as<BF16>(); l.cv = l.crossv.as<BF16>();
        l.action = actions[i]; l.cap = action_cap(l.action);
        if (l.cap) {
            l.cache.key.reset((size_t)l.cap * SPAN * DIM * 2);
            l.cache.value.reset((size_t)l.cap * SPAN * DIM * 2);
        }
    }
    dec_latent = load_linear(pack, "dec.latent");
    dec_temporal = load_linear(pack, "dec.temporal");
    dec_spatial0 = load_linear(pack, "dec.spatial0");
    dec_spatial1 = load_linear(pack, "dec.spatial1");
    dec_lr_stem = load_linear(pack, "dec.lr_stem");
    dec_lr_early = load_linear(pack, "dec.lr_early", false);
    dec_lr_late = load_linear(pack, "dec.lr_late", false);
    dec_mean = upload_pack<BF16>(pack, "dec.latent_mean");
    dec_std = upload_pack<BF16>(pack, "dec.latent_std");
    for (int i = 0; i < 14; ++i) {
        const bool backbone = i < 12;
        const int index = backbone ? i : i - 12;
        const std::string p = "dec." + std::string(backbone ? "backbone" : "temporal_refinement") +
            (index < 10 ? "0" : "") + std::to_string(index) + ".";
        auto& l = decoder[i];
        l.q = load_linear(pack, p + "q"); l.k = load_linear(pack, p + "k");
        l.v = load_linear(pack, p + "v"); l.out = load_linear(pack, p + "out");
        l.gate = load_linear(pack, p + "gate"); l.up = load_linear(pack, p + "up");
        l.down = load_linear(pack, p + "down");
        l.attn_norm = upload_pack<float>(pack, p + "attn_norm");
        l.ffn_norm = upload_pack<float>(pack, p + "ffn_norm");
        l.key_norm = upload_pack<float>(pack, p + "key_norm");
        l.value_norm = upload_pack<float>(pack, p + "value_norm");
        l.an = l.attn_norm.as<float>(); l.fn = l.ffn_norm.as<float>();
        l.kn = l.key_norm.as<float>(); l.vn = l.value_norm.as<float>();
    }
}

void Executor::stage_layer(DiTLayer& layer) {
    if (!stream_weights) return;
    for (Linear* linear : {&layer.qkv, &layer.out1, &layer.q2, &layer.out2, &layer.ffn1, &layer.ffn2}) {
        linear->weight.reset(linear->host_w_bytes);
        CUDA_CHECK(cudaMemcpy(linear->weight.ptr, linear->host_w, linear->host_w_bytes, cudaMemcpyHostToDevice));
        linear->w = linear->weight.as<BF16>();
        streamed_bytes += linear->host_w_bytes;
        if (linear->host_b) {
            linear->bias.reset(linear->host_b_bytes);
            CUDA_CHECK(cudaMemcpy(linear->bias.ptr, linear->host_b, linear->host_b_bytes, cudaMemcpyHostToDevice));
            linear->b = linear->bias.as<BF16>();
            streamed_bytes += linear->host_b_bytes;
        }
    }
}

void Executor::release_layer(DiTLayer& layer) {
    if (!stream_weights) return;
    for (Linear* linear : {&layer.qkv, &layer.out1, &layer.q2, &layer.out2, &layer.ffn1, &layer.ffn2}) {
        linear->weight.reset(0);
        linear->bias.reset(0);
        linear->w = linear->b = nullptr;
    }
}

void Executor::allocate() {
    const int max_tokens = 6 * SPAN;
    source_u8.reset(61 * 240 * 320 * 3);
    output_u8.reset((size_t)61 * H * W * 3);
    host_output.resize((size_t)61 * H * W * 3);
    lq.reset((size_t)21 * 3 * H * W * 2);
    previous_lq.reset((size_t)2 * 3 * H * W * 2);
    result.reset((size_t)6 * 48 * LH * LW * 4);
    recycle.reset((size_t)6 * 48 * LH * LW * 2);
    hidden.reset((size_t)max_tokens * DIM * 2);
    hidden2.reset((size_t)max_tokens * DIM * 2);
    norm.reset((size_t)max_tokens * DIM * 2);
    qkv.reset((size_t)max_tokens * 3 * DIM * 2);
    qnorm.reset((size_t)max_tokens * DIM * 2);
    knorm.reset((size_t)max_tokens * DIM * 2);
    qrot.reset((size_t)max_tokens * DIM * 2);
    krot.reset((size_t)max_tokens * DIM * 2);
    kspat.reset((size_t)max_tokens * DIM * 2);
    vnorm.reset((size_t)max_tokens * DIM * 2);
    past_rot.reset((size_t)max_tokens * DIM * 2);
    attn.reset((size_t)max_tokens * DIM * 2);
    ffn.reset((size_t)max_tokens * FFN * 2);
    temp.reset((size_t)max_tokens * DIM * 2);
    temp2.reset((size_t)max_tokens * DIM * 2);
    im2col.reset((size_t)52800 * 27648 * 2);
    c1.reset((size_t)52800 * 2048 * 2);
    c1_prev.reset((size_t)2 * 4800 * 2048 * 2);
    meta_src.reset(6 * sizeof(int));
    meta_slots.reset(6 * sizeof(int));
    const int dec_tokens = 4 * LH * LW;
    dec_hidden.reset((size_t)dec_tokens * 512 * 2);
    dec_norm.reset((size_t)dec_tokens * 512 * 2);
    dec_q.reset((size_t)dec_tokens * 512 * 2);
    dec_k.reset((size_t)dec_tokens * 128 * 2);
    dec_v.reset((size_t)dec_tokens * 128 * 2);
    dec_allk.reset((size_t)8 * LH * LW * 128 * 2);
    dec_allv.reset((size_t)8 * LH * LW * 128 * 2);
    dec_attn.reset((size_t)dec_tokens * 512 * 2);
    dec_gate.reset((size_t)dec_tokens * 2048 * 2);
    dec_up.reset((size_t)dec_tokens * 2048 * 2);
    dec_features.reset((size_t)dec_tokens * 48 * 2);
    dec_early.reset((size_t)dec_tokens * 512 * 2);
    dec_late.reset((size_t)dec_tokens * 512 * 2);
    dec_packed.reset((size_t)dec_tokens * 768 * 2);
    dec_temp.reset((size_t)LH * LW * 2048 * 2);
    for (int i = 0; i < 14; ++i) {
        const int tokens = i < 12 ? LH * LW : 4 * LH * LW;
        decoder[i].cache_k.reset((size_t)tokens * 128 * 2);
        decoder[i].cache_v.reset((size_t)tokens * 128 * 2);
    }
}

static Tables make_dit_table(int frames, int start, bool spatial_only) {
    const int tokens = frames * 1200;
    std::vector<float> values((size_t)tokens * 64 * 2);
    float* cs = values.data();
    float* sn = cs + (size_t)tokens * 64;
    for (int token = 0; token < tokens; ++token) {
        const int f = token / 1200, pixel = token % 1200;
        const int y = pixel / 40, x = pixel % 40;
        for (int p = 0; p < 64; ++p) {
            double angle = 0.0;
            bool zero_sin = true, one_cos = true;
            if (!spatial_only && p < 22) {
                angle = (start + f) * std::pow(10000.0, -2.0 * p / 44.0);
                one_cos = zero_sin = false;
            } else if (spatial_only && p >= 22 && p < 43) {
                angle = y * std::pow(10000.0, -2.0 * (p - 22) / 42.0);
                one_cos = zero_sin = false;
            } else if (spatial_only && p >= 43) {
                angle = x * std::pow(10000.0, -2.0 * (p - 43) / 42.0);
                one_cos = zero_sin = false;
            }
            cs[(size_t)token * 64 + p] = one_cos ? 1.0f : float(std::cos(angle));
            sn[(size_t)token * 64 + p] = zero_sin ? 0.0f : float(std::sin(angle));
        }
    }
    Tables out;
    const size_t bytes = (size_t)tokens * 64 * 4;
    out.cos = upload_buffer(cs, bytes);
    out.sin = upload_buffer(sn, bytes);
    return out;
}

static Tables make_past_table(int cap, const std::vector<int>& positions) {
    const int tokens = cap * 1200;
    std::vector<float> values((size_t)tokens * 64 * 2, 0.0f);
    float* cs = values.data();
    float* sn = cs + (size_t)tokens * 64;
    for (int slot = 0; slot < cap; ++slot) {
        for (int pixel = 0; pixel < 1200; ++pixel) {
            const int token = slot * 1200 + pixel;
            for (int p = 0; p < 64; ++p) {
                if (p < 22) {
                    const double angle = positions[slot] * std::pow(10000.0, -2.0 * p / 44.0);
                    cs[(size_t)token * 64 + p] = float(std::cos(angle));
                    sn[(size_t)token * 64 + p] = float(std::sin(angle));
                } else {
                    cs[(size_t)token * 64 + p] = 1.0f;
                }
            }
        }
    }
    Tables out;
    const size_t bytes = (size_t)tokens * 64 * 4;
    out.cos = upload_buffer(cs, bytes);
    out.sin = upload_buffer(sn, bytes);
    return out;
}

static Tables make_dec_table(int frames, int tmax, const std::vector<int>& tpos) {
    const int span = 60 * 80;
    const int tokens = frames * span;
    std::vector<float> values((size_t)tokens * 32 * 2);
    float* cs = values.data();
    float* sn = cs + (size_t)tokens * 32;
    for (int token = 0; token < tokens; ++token) {
        const int f = token / span, pixel = token % span;
        const int y = pixel / 80, x = pixel % 80;
        for (int p = 0; p < 32; ++p) {
            double angle;
            if (p < 8) angle = tpos[f] * std::pow(10000.0, -2.0 * p / 16.0);
            else if (p < 20) angle = y * std::pow(10000.0, -2.0 * (p - 8) / 24.0);
            else angle = x * std::pow(10000.0, -2.0 * (p - 20) / 24.0);
            cs[(size_t)token * 32 + p] = float(std::cos(angle));
            sn[(size_t)token * 32 + p] = float(std::sin(angle));
        }
    }
    Tables out;
    const size_t bytes = (size_t)tokens * 32 * 4;
    out.cos = upload_buffer(cs, bytes);
    out.sin = upload_buffer(sn, bytes);
    return out;
}

void Executor::prepare_tables() {
    for (int step = 0; step < 6; ++step) {
        const int frames = step == 0 ? 6 : 2;
        const int start = step == 0 ? 0 : 6 + (step - 1) * 2;
        spatial_tables[step] = make_dit_table(frames, start, true);
        current_tables[step] = make_dit_table(frames, start, false);
    }
    bbq_first = make_dec_table(1, 2, {0});
    bbq_later = make_dec_table(1, 2, {1});
    bbk_first = make_dec_table(1, 2, {0});
    bbk_later = make_dec_table(2, 2, {0, 1});
    rfq_first = make_dec_table(4, 8, {0, 1, 2, 3});
    rfq_later = make_dec_table(4, 8, {4, 5, 6, 7});
    rfk_first = make_dec_table(4, 8, {0, 1, 2, 3});
    rfk_later = make_dec_table(8, 8, {0, 1, 2, 3, 4, 5, 6, 7});
}

void Executor::prepare_input() {
    uint64_t header_bytes = 0;
    std::memcpy(&header_bytes, input.data + 8, 8);
    const uint64_t offset = 16 + header_bytes;
    CUDA_CHECK(cudaMemcpy(source_u8.ptr, input.data + offset,
                          61 * 240 * 320 * 3, cudaMemcpyHostToDevice));
    const size_t rgb_bytes = 61 * 240 * 320 * 3;
    std::vector<size_t> sizes = {
        (size_t)48 * 6 * LH * LW * 4,
        (size_t)48 * 2 * LH * LW * 4,
        (size_t)48 * 2 * LH * LW * 4,
        (size_t)48 * 2 * LH * LW * 4,
        (size_t)48 * 2 * LH * LW * 4,
        (size_t)48 * 2 * LH * LW * 4,
    };
    size_t total = 0;
    for (size_t size : sizes) total += size;
    noise_all.reset(total);
    CUDA_CHECK(cudaMemcpy(noise_all.ptr, input.data + offset + rgb_bytes,
                          total, cudaMemcpyHostToDevice));
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t bytes = (size_t)48 * LH * LW * 4;
        std::vector<float> values(bytes / 4);
        CUDA_CHECK(cudaMemcpy(values.data(), noise_all.ptr, bytes, cudaMemcpyDeviceToHost));
        debug_dump("noise_after_upload.f32", values.data(), bytes);
    }
}

void Executor::prepare_metadata() {
    std::map<std::string, Planner> planners;
    for (const auto& layer : layers)
        if (layer.cap && !planners.count(layer.action))
            planners[layer.action] = Planner{layer.action, layer.cap, {}, 0};
    for (int step = 0; step < 6; ++step) {
        const int frames = step == 0 ? 6 : 2;
        const int start = step == 0 ? 0 : 6 + (step - 1) * 2;
        const int origin = std::max(0, start + frames - 22);
        for (auto& [action, planner] : planners) {
            planner.metadata(origin, metadata[step]);
            planner.commit(start, frames, metadata[step]);
            past_tables[{step, action}] = make_past_table(
                planner.cap, metadata[step].positions[action]);
        }
    }
}

void Executor::reset_state() {
    for (auto& layer : layers) {
        if (layer.cap) {
            CUDA_CHECK(cudaMemset(layer.cache.key.ptr, 0, layer.cache.key.bytes));
            CUDA_CHECK(cudaMemset(layer.cache.value.ptr, 0, layer.cache.value.bytes));
        }
    }
    CUDA_CHECK(cudaMemset(c1_prev.ptr, 0, c1_prev.bytes));
    CUDA_CHECK(cudaMemset(recycle.ptr, 0, recycle.bytes));
    CUDA_CHECK(cudaMemset(previous_lq.ptr, 0, previous_lq.bytes));
    for (auto& layer : decoder) {
        CUDA_CHECK(cudaMemset(layer.cache_k.ptr, 0, layer.cache_k.bytes));
        CUDA_CHECK(cudaMemset(layer.cache_v.ptr, 0, layer.cache_v.bytes));
    }
    dit_ms = decoder_ms = 0.0;
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t bytes = (size_t)48 * LH * LW * 4;
        std::vector<float> values(bytes / 4);
        CUDA_CHECK(cudaMemcpy(values.data(), noise_all.ptr, bytes, cudaMemcpyDeviceToHost));
        debug_dump("noise_after_reset.f32", values.data(), bytes);
    }
}

__global__ void float_to_bf16_kernel(const float* input, BF16* output, int frames, int span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * 48 * span) return;
    const int pixel = i % span;
    const int f = (i / span) % 2;
    const int c = i / (2 * span);
    output[i] = f2bf(input[(c * frames + frames - 2 + f) * span + pixel]);
}

__global__ void tail_bf16_kernel(const BF16* input, BF16* output, int frames, int channels, int span) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= 2 * channels * span) return;
    const int pixel = i % span;
    const int f = (i / span) % 2;
    const int c = i / (2 * span);
    output[i] = input[(c * frames + frames - 2 + f) * span + pixel];
}

static void debug_dump(const char* name, const void* data, size_t bytes) {
    const char* directory = getenv("RECAVSR_DEBUG_DIR");
    if (!directory) return;
    const std::string path = std::string(directory) + "\\" + name;
    std::ofstream stream(path, std::ios::binary | std::ios::trunc);
    stream.write(static_cast<const char*>(data), bytes);
}

static void debug_tensor_bf16(const char* name, const BF16* data, size_t count) {
    if (!getenv("RECAVSR_DEBUG_DIR")) return;
    std::vector<BF16> values(count);
    CUDA_CHECK(cudaMemcpy(values.data(), data, count * 2, cudaMemcpyDeviceToHost));
    debug_dump(name, values.data(), count * 2);
}

void Executor::dit_step(int step, int start, int valid, int rgb_frames) {
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin));
    const int frames = step == 0 ? 6 : 2;
    const int tokens = frames * SPAN;
    const bool prefix = step == 0;
    const size_t noise_size = (size_t)48 * frames * LH * LW * 4;
    const size_t prefix_noise = (size_t)48 * 6 * LH * LW * 4;
    const size_t body_noise = (size_t)48 * 2 * LH * LW * 4;
    const float* noise = noise_all.as<float>() + (prefix ? 0 : prefix_noise / 4 + (step - 1) * (body_noise / 4));
    (void)noise_size;
    resize_bilinear(source_u8.as<uint8_t>(), lq.as<BF16>(), start, valid, rgb_frames,
                    240, 320, H, W);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t bytes = (size_t)48 * LH * LW * 4;
        std::vector<float> values(bytes / 4);
        CUDA_CHECK(cudaMemcpy(values.data(), noise, bytes, cudaMemcpyDeviceToHost));
        debug_dump("noise_device.f32", values.data(), bytes);
    }
    patchify(noise, im2col.as<BF16>(), frames, LH, LW, true);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        std::vector<BF16> values(tokens * 192);
        CUDA_CHECK(cudaMemcpy(values.data(), im2col.ptr, values.size() * 2, cudaMemcpyDeviceToHost));
        debug_dump("patch_a_0.bf16", values.data(), values.size() * 2);
    }
    gemm(im2col.as<BF16>(), patch.w, patch.b, hidden.as<BF16>(), tokens, DIM, 192);
    patchify(recycle.ptr, im2col.as<BF16>(), frames, LH, LW, false);
    gemm(im2col.as<BF16>(), patch.w, patch.b, hidden2.as<BF16>(), tokens, DIM, 192);
    gemm(hidden2.as<BF16>(), sr.w, sr.b, temp2.as<BF16>(), tokens, DIM, DIM);
    add(hidden.as<BF16>(), temp2.as<BF16>(), tokens * DIM);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        std::vector<BF16> values(tokens * DIM);
        CUDA_CHECK(cudaMemcpy(values.data(), hidden.ptr, values.size() * 2, cudaMemcpyDeviceToHost));
        debug_dump("initial_0.bf16", values.data(), values.size() * 2);
    }
    if (getenv("RECAVSR_STOP_AFTER_INITIAL")) return;

    const int c1_frames = prefix ? 11 : 4;
    im2col_lq(lq.as<BF16>(), previous_lq.as<BF16>(), im2col.as<BF16>(),
              c1_frames, LH, LW, 768, 4, 2, 1, rgb_frames, prefix, true);
    gemm(im2col.as<BF16>(), lq_conv1.w, lq_conv1.b, c1.as<BF16>(),
         c1_frames * LH * LW, 2048, 27648);
    rms_norm(c1.as<BF16>(), 2048, lq_norm1.ptr, c1.as<BF16>(),
             c1_frames * LH * LW, 2048, 1e-6f);
    silu(c1.as<BF16>(), c1_frames * LH * LW * 2048);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t count = (size_t)c1_frames * LH * LW * 2048;
        std::vector<BF16> values(count);
        CUDA_CHECK(cudaMemcpy(values.data(), c1.ptr, count * 2, cudaMemcpyDeviceToHost));
        debug_dump("c1_0.bf16", values.data(), count * 2);
    }
    im2col_lq(c1.as<BF16>(), c1_prev.as<BF16>(), im2col.as<BF16>(),
              frames, 30, 40, 2048, 4, 2, 2, c1_frames, prefix, false);
    gemm(im2col.as<BF16>(), lq_conv2.w, lq_conv2.b, temp.as<BF16>(),
         tokens, DIM, 73728);
    rms_norm(temp.as<BF16>(), DIM, lq_norm2.ptr, temp.as<BF16>(), tokens, DIM, 1e-6f);
    silu(temp.as<BF16>(), tokens * DIM);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        std::vector<BF16> values(tokens * DIM);
        CUDA_CHECK(cudaMemcpy(values.data(), temp.ptr, values.size() * 2, cudaMemcpyDeviceToHost));
        debug_dump("c2_0.bf16", values.data(), values.size() * 2);
    }
    gemm(temp.as<BF16>(), lq_out.w, lq_out.b, temp2.as<BF16>(), tokens, DIM, DIM);
    add(hidden.as<BF16>(), temp2.as<BF16>(), tokens * DIM);
    CUDA_CHECK(cudaMemcpy(c1_prev.ptr, c1.as<BF16>() + (size_t)(c1_frames - 2) * LH * LW * 2048,
                          (size_t)2 * LH * LW * 2048 * 2, cudaMemcpyDeviceToDevice));
    tail_bf16_kernel<<<(2 * 3 * H * W + 255) / 256, 256>>>(
        lq.as<BF16>(), previous_lq.as<BF16>(), rgb_frames, 3, H * W);
    CUDA_CHECK(cudaGetLastError());

    if (getenv("RECAVSR_DEBUG_DIR")) {
        std::vector<BF16> values(tokens * DIM);
        CUDA_CHECK(cudaMemcpy(values.data(), hidden.ptr, values.size() * 2, cudaMemcpyDeviceToHost));
        debug_dump((std::string("front_") + std::to_string(step) + ".bf16").c_str(), values.data(), values.size() * 2);
    }
    for (int index = 0; index < 30; ++index) {
        auto& l = layers[index];
        stage_layer(l);
        layer_norm(hidden.as<BF16>(), nullptr, nullptr, l.modulation,
                   norm.as<BF16>(), tokens, DIM, 1e-6f);
        if (index == 0) debug_tensor_bf16("norm.bf16", norm.as<BF16>(), tokens * DIM);
        gemm(norm.as<BF16>(), l.qkv.w, l.qkv.b, qkv.as<BF16>(), tokens, 3 * DIM, DIM);
        if (index == 0) CUDA_CHECK(cudaDeviceSynchronize());
        if (index == 0) {
            debug_tensor_bf16("q_linear.bf16", qkv.as<BF16>(), tokens * 3 * DIM);
            debug_tensor_bf16("norm_after_qkv.bf16", norm.as<BF16>(), tokens * DIM);
        }
        if (index == 0 && getenv("RECAVSR_STOP_AFTER_QKV")) return;
        rms_norm(qkv.as<BF16>(), 3 * DIM, l.nq1, qnorm.as<BF16>(), tokens, DIM, 1e-6f);
        rms_norm(qkv.as<BF16>() + DIM, 3 * DIM, l.nk1, knorm.as<BF16>(), tokens, DIM, 1e-6f);
        rope_apply(qnorm.as<BF16>(), spatial_tables[step].cos.as<float>(),
                   spatial_tables[step].sin.as<float>(), qrot.as<BF16>(), nullptr,
                   tokens, 24, 128);
        rope_apply(qrot.as<BF16>(), current_tables[step].cos.as<float>(),
                   current_tables[step].sin.as<float>(), qnorm.as<BF16>(), nullptr,
                   tokens, 24, 128);
        rope_apply(knorm.as<BF16>(), spatial_tables[step].cos.as<float>(),
                   spatial_tables[step].sin.as<float>(), kspat.as<BF16>(), nullptr,
                   tokens, 24, 128);
        rope_apply(kspat.as<BF16>(), current_tables[step].cos.as<float>(),
                   current_tables[step].sin.as<float>(), krot.as<BF16>(), nullptr,
                   tokens, 24, 128);
        if (index == 0) {
            debug_tensor_bf16("q_temporal.bf16", qnorm.as<BF16>(), tokens * DIM);
            debug_tensor_bf16("k_temporal.bf16", krot.as<BF16>(), tokens * DIM);
        }
        const int* slots = nullptr;
        if (l.cap) {
            const auto& table = past_tables[{step, l.action}];
            rope_apply(l.cache.key.as<BF16>(), table.cos.as<float>(), table.sin.as<float>(),
                       past_rot.as<BF16>(), nullptr, l.cap * SPAN, 24, 128);
            CUDA_CHECK(cudaMemcpy(meta_slots.ptr, metadata[step].slots[l.action].data(),
                                  l.cap * sizeof(int), cudaMemcpyHostToDevice));
            slots = meta_slots.as<int>();
        }
        if (index == 0 && getenv("RECAVSR_DEBUG_DIR")) CUDA_CHECK(cudaMemset(attn.ptr, 0, attn.bytes));
        copy_fused_v_kernel<<<(tokens * DIM + 255) / 256, 256>>>(
            qkv.as<BF16>(), vnorm.as<BF16>(), tokens, DIM);
        CUDA_CHECK(cudaGetLastError());
        if (getenv("RECAVSR_MMA_ATTENTION"))
            attention_dit_mma(qnorm.as<BF16>(), krot.as<BF16>(), vnorm.as<BF16>(),
                              past_rot.as<BF16>(), l.cap ? l.cache.value.as<BF16>() : nullptr,
                              slots, attn.as<BF16>(), frames, 30, 40, l.cap);
        else if (getenv("RECAVSR_WARP_ATTENTION"))
            attention_dit_warp(qnorm.as<BF16>(), krot.as<BF16>(), vnorm.as<BF16>(),
                               past_rot.as<BF16>(), l.cap ? l.cache.value.as<BF16>() : nullptr,
                               slots, attn.as<BF16>(), frames, 30, 40, l.cap);
        else
            attention_dit_scalar(qnorm.as<BF16>(), krot.as<BF16>(), vnorm.as<BF16>(),
                                 past_rot.as<BF16>(), l.cap ? l.cache.value.as<BF16>() : nullptr,
                                 slots, attn.as<BF16>(), frames, 30, 40, l.cap);
        if (index == 0) CUDA_CHECK(cudaDeviceSynchronize());
        if (index == 0) {
            debug_tensor_bf16("attention.bf16", attn.as<BF16>(), tokens * DIM);
            if (getenv("RECAVSR_STOP_AFTER_ATTN")) return;
        }
        gemm(attn.as<BF16>(), l.out1.w, l.out1.b, norm.as<BF16>(), tokens, DIM, DIM);
        if (index == 0) debug_tensor_bf16("attention_proj.bf16", norm.as<BF16>(), tokens * DIM);
        residual(hidden.as<BF16>(), norm.as<BF16>(), l.modulation + 2 * DIM, tokens * DIM, DIM);
        if (index == 0) {
            debug_tensor_bf16("hidden_self.bf16", hidden.as<BF16>(), tokens * DIM);
            if (getenv("RECAVSR_STOP_AFTER_SELF")) return;
        }
        layer_norm(hidden.as<BF16>(), l.n2w, l.n2b, nullptr, norm.as<BF16>(), tokens, DIM, 1e-6f);
        gemm(norm.as<BF16>(), l.q2.w, l.q2.b, qnorm.as<BF16>(), tokens, DIM, DIM);
        rms_norm(qnorm.as<BF16>(), DIM, l.nq2, qrot.as<BF16>(), tokens, DIM, 1e-6f);
        if (getenv("RECAVSR_WARP_ATTENTION"))
            attention_cross_warp(qrot.as<BF16>(), l.ck, l.cv, attn.as<BF16>(), tokens);
        else
            attention_cross_scalar(qrot.as<BF16>(), l.ck, l.cv, attn.as<BF16>(), tokens);
        if (index == 0) debug_tensor_bf16("cross.bf16", attn.as<BF16>(), tokens * DIM);
        gemm(attn.as<BF16>(), l.out2.w, l.out2.b, norm.as<BF16>(), tokens, DIM, DIM);
        residual(hidden.as<BF16>(), norm.as<BF16>(), nullptr, tokens * DIM, DIM);
        if (index == 0) debug_tensor_bf16("hidden_cross.bf16", hidden.as<BF16>(), tokens * DIM);
        layer_norm(hidden.as<BF16>(), nullptr, nullptr, l.modulation + 3 * DIM,
                   norm.as<BF16>(), tokens, DIM, 1e-6f);
        gemm(norm.as<BF16>(), l.ffn1.w, l.ffn1.b, ffn.as<BF16>(), tokens, FFN, DIM, 1);
        if (index == 0) debug_tensor_bf16("ffn.bf16", ffn.as<BF16>(), tokens * FFN);
        gemm(ffn.as<BF16>(), l.ffn2.w, l.ffn2.b, norm.as<BF16>(), tokens, DIM, FFN);
        if (index == 0) debug_tensor_bf16("ffn_out.bf16", norm.as<BF16>(), tokens * DIM);
        residual(hidden.as<BF16>(), norm.as<BF16>(), l.modulation + 5 * DIM, tokens * DIM, DIM);
        if (index == 0 && getenv("RECAVSR_STOP_AFTER_LAYER")) return;
        if (l.cap) {
            CUDA_CHECK(cudaMemcpy(meta_src.ptr, metadata[step].source[l.action].data(),
                                  l.cap * sizeof(int), cudaMemcpyHostToDevice));
            const int count = l.cap * SPAN * DIM;
            kv_commit_kernel<<<(count + 255) / 256, 256>>>(
                l.cache.key.as<BF16>(), l.cache.value.as<BF16>(), kspat.as<BF16>(),
                vnorm.as<BF16>(), meta_src.as<int>(), l.cap, SPAN, DIM);
            CUDA_CHECK(cudaGetLastError());
        }
        if (getenv("RECAVSR_DEBUG_DIR")) {
            std::vector<BF16> values(tokens * DIM);
            CUDA_CHECK(cudaMemcpy(values.data(), hidden.ptr, values.size() * 2, cudaMemcpyDeviceToHost));
            debug_dump((std::string("layer_") + std::to_string(index) + ".bf16").c_str(), values.data(), values.size() * 2);
        }
        release_layer(l);
    }
    layer_norm(hidden.as<BF16>(), nullptr, nullptr, back_mod.as<float>(),
               norm.as<BF16>(), tokens, DIM, 1e-6f);
    if (getenv("RECAVSR_DEBUG_DIR")) debug_tensor_bf16("back_norm.bf16", norm.as<BF16>(), tokens * DIM);
    gemm(norm.as<BF16>(), back_proj.w, back_proj.b, temp.as<BF16>(), tokens, 192, DIM);
    if (getenv("RECAVSR_DEBUG_DIR")) debug_tensor_bf16("prediction.bf16", temp.as<BF16>(), tokens * 192);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t bytes = (size_t)frames * 48 * LH * LW * 4;
        std::vector<float> values(bytes / 4);
        CUDA_CHECK(cudaMemcpy(values.data(), noise, bytes, cudaMemcpyDeviceToHost));
        debug_dump("noise_back.f32", values.data(), bytes);
    }
    if (getenv("RECAVSR_DEBUG_DIR"))
        printf("UNPATCH_PTR prediction=%p noise=%p result=%p\n", temp.ptr, noise, result.ptr);
    unpatchify(temp.as<BF16>(), noise, result.as<float>(), frames, LH, LW);
    if (getenv("RECAVSR_DEBUG_DIR")) {
        const size_t bytes = (size_t)frames * 48 * LH * LW * 4;
        std::vector<float> values(bytes / 4);
        CUDA_CHECK(cudaMemcpy(values.data(), result.ptr, bytes, cudaMemcpyDeviceToHost));
        debug_dump((std::string("latent_") + std::to_string(step) + ".f32").c_str(), values.data(), bytes);
    }
    const int recycle_count = 2 * 48 * LH * LW;
    float_to_bf16_kernel<<<(recycle_count + 255) / 256, 256>>>(
        result.as<float>(), recycle.as<BF16>(), frames, LH * LW);
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    dit_ms += elapsed;
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
}

void Executor::decode_step(int latent_index, int lq_offset, int output_offset) {
    cudaEvent_t begin, end;
    CUDA_CHECK(cudaEventCreate(&begin));
    CUDA_CHECK(cudaEventCreate(&end));
    CUDA_CHECK(cudaEventRecord(begin));
    const bool first = output_offset == 0;
    if (getenv("RECAVSR_DEBUG_DIR")) printf("DEC_FIRST=%d output_offset=%d\n", int(first), output_offset);
    constexpr int span = LH * LW;
    const int lq_total_frames = output_offset < 21 ? 21 : 8;
    lr_pack_kernel<<<(4 * span * 768 + 255) / 256, 256>>>(
        lq.as<BF16>(), dec_packed.as<BF16>(), span, LH, LW, first, lq_offset, lq_total_frames);
    CUDA_CHECK(cudaGetLastError());
    gemm(dec_packed.as<BF16>(), dec_lr_stem.w, dec_lr_stem.b,
         dec_features.as<BF16>(), 4 * span, 48, 768);
    early_pack_kernel<<<(span * 192 + 255) / 256, 256>>>(
        dec_features.as<BF16>(), dec_packed.as<BF16>(), span);
    CUDA_CHECK(cudaGetLastError());
    gemm(dec_packed.as<BF16>(), dec_lr_early.w, nullptr,
         dec_early.as<BF16>(), span, 512, 192);
    gemm(dec_features.as<BF16>(), dec_lr_late.w, nullptr,
         dec_late.as<BF16>(), 4 * span, 512, 48);
    const int latent_frames = output_offset < 21 ? 6 : 2;
    latent_prepare_kernel<<<(span * 48 + 255) / 256, 256>>>(
        result.as<float>(), dec_mean.as<BF16>(), dec_std.as<BF16>(), dec_q.as<BF16>(),
        span, latent_frames, latent_index);
    CUDA_CHECK(cudaGetLastError());
    gemm(dec_q.as<BF16>(), dec_latent.w, dec_latent.b, dec_hidden.as<BF16>(), span, 512, 48);
    add(dec_hidden.as<BF16>(), dec_early.as<BF16>(), span * 512);
    if (first) debug_tensor_bf16("dec_input.bf16", dec_q.as<BF16>(), span * 48);
    if (first) debug_tensor_bf16("dec_hidden.bf16", dec_hidden.as<BF16>(), span * 512);

    auto run_block = [&](int index, int query_frames) {
        auto& l = decoder[index];
        const int qtokens = query_frames * span;
        const int total_frames = first ? query_frames : query_frames * 2;
        const int all_tokens = total_frames * span;
        rms_norm(dec_hidden.as<BF16>(), 512, l.an, dec_norm.as<BF16>(),
                 qtokens, 512, 1e-5f, true);
        gemm(dec_norm.as<BF16>(), l.q.w, l.q.b, dec_q.as<BF16>(), qtokens, 512, 512);
        gemm(dec_norm.as<BF16>(), l.k.w, l.k.b, dec_k.as<BF16>(), qtokens, 128, 512);
        gemm(dec_norm.as<BF16>(), l.v.w, l.v.b, dec_v.as<BF16>(), qtokens, 128, 512);
        rms_norm(dec_k.as<BF16>(), 64, l.kn, dec_k.as<BF16>(),
                 qtokens * 2, 64, 1e-5f, true);
        rms_norm(dec_v.as<BF16>(), 64, l.vn, dec_v.as<BF16>(),
                 qtokens * 2, 64, 1e-5f, true);
        if (first) {
            CUDA_CHECK(cudaMemcpy(dec_allk.ptr, dec_k.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dec_allv.ptr, dec_v.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
        } else {
            CUDA_CHECK(cudaMemcpy(dec_allk.ptr, l.cache_k.ptr, l.cache_k.bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dec_allv.ptr, l.cache_v.ptr, l.cache_v.bytes, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dec_allk.as<BF16>() + (size_t)qtokens * 128,
                                  dec_k.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
            CUDA_CHECK(cudaMemcpy(dec_allv.as<BF16>() + (size_t)qtokens * 128,
                                  dec_v.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
        }
        const Tables* qt = nullptr;
        const Tables* kt = nullptr;
        if (index < 12) {
            qt = first ? &bbq_first : &bbq_later;
            kt = first ? &bbk_first : &bbk_later;
        } else {
            qt = first ? &rfq_first : &rfq_later;
            kt = first ? &rfk_first : &rfk_later;
        }
        rope_apply(dec_q.as<BF16>(), qt->cos.as<float>(), qt->sin.as<float>(),
                   dec_q.as<BF16>(), nullptr, qtokens, 8, 64);
        rope_apply(dec_allk.as<BF16>(), kt->cos.as<float>(), kt->sin.as<float>(),
                   dec_allk.as<BF16>(), nullptr, all_tokens, 2, 64);
        if (getenv("RECAVSR_MMA_ATTENTION") ||
            (getenv("RECAVSR_FLASH_MMA") && query_frames == 4))
            attention_flash_mma(dec_q.as<BF16>(), dec_allk.as<BF16>(), dec_allv.as<BF16>(),
                                dec_attn.as<BF16>(), query_frames, total_frames, LH, LW);
        else if (getenv("RECAVSR_FLASH_PAIR"))
            attention_flash_pair(dec_q.as<BF16>(), dec_allk.as<BF16>(), dec_allv.as<BF16>(),
                                 dec_attn.as<BF16>(), query_frames, total_frames, LH, LW);
        else if (getenv("RECAVSR_WARP_ATTENTION"))
            attention_flash_warp(dec_q.as<BF16>(), dec_allk.as<BF16>(), dec_allv.as<BF16>(),
                                 dec_attn.as<BF16>(), query_frames, total_frames, LH, LW);
        else
            attention_flash_scalar(dec_q.as<BF16>(), dec_allk.as<BF16>(), dec_allv.as<BF16>(),
                                   dec_attn.as<BF16>(), query_frames, total_frames, LH, LW);
        gemm(dec_attn.as<BF16>(), l.out.w, l.out.b, dec_norm.as<BF16>(), qtokens, 512, 512);
        residual(dec_hidden.as<BF16>(), dec_norm.as<BF16>(), nullptr, qtokens * 512, 512);
        rms_norm(dec_hidden.as<BF16>(), 512, l.fn, dec_norm.as<BF16>(),
                 qtokens, 512, 1e-5f, true);
        gemm(dec_norm.as<BF16>(), l.gate.w, l.gate.b, dec_gate.as<BF16>(), qtokens, 2048, 512);
        gemm(dec_norm.as<BF16>(), l.up.w, l.up.b, dec_up.as<BF16>(), qtokens, 2048, 512);
        mul_silu(dec_gate.as<BF16>(), dec_up.as<BF16>(), dec_gate.as<BF16>(), qtokens * 2048);
        gemm(dec_gate.as<BF16>(), l.down.w, l.down.b, dec_norm.as<BF16>(), qtokens, 512, 2048);
        residual(dec_hidden.as<BF16>(), dec_norm.as<BF16>(), nullptr, qtokens * 512, 512);
        CUDA_CHECK(cudaMemcpy(l.cache_k.ptr, dec_k.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
        CUDA_CHECK(cudaMemcpy(l.cache_v.ptr, dec_v.ptr, (size_t)qtokens * 128 * 2, cudaMemcpyDeviceToDevice));
    };
    for (int i = 0; i < 12; ++i) run_block(i, 1);
    gemm(dec_hidden.as<BF16>(), dec_temporal.w, dec_temporal.b,
         dec_temp.as<BF16>(), span, 2048, 512);
    temporal_add_kernel<<<(4 * span * 512 + 255) / 256, 256>>>(
        dec_temp.as<BF16>(), dec_late.as<BF16>(), dec_hidden.as<BF16>(), span);
    CUDA_CHECK(cudaGetLastError());
    run_block(12, 4);
    run_block(13, 4);
    if (first) debug_tensor_bf16("dec_final_hidden.bf16", dec_hidden.as<BF16>(), (size_t)4 * span * 512);
    gemm(dec_hidden.as<BF16>(), dec_spatial0.w, dec_spatial0.b,
         dec_gate.as<BF16>(), 4 * span, 2048, 512, 2);
    gemm(dec_gate.as<BF16>(), dec_spatial1.w, dec_spatial1.b,
         dec_packed.as<BF16>(), 4 * span, 768, 2048);
    if (first) debug_tensor_bf16("dec_packed.bf16", dec_packed.as<BF16>(), (size_t)4 * span * 768);
    rgb_finish_kernel<<<((4 - (first ? 3 : 0)) * H * W * 3 + 255) / 256, 256>>>(
        dec_packed.as<BF16>(), output_u8.as<uint8_t>(), output_offset,
        first ? 3 : 0, LH, LW);
    CUDA_CHECK(cudaGetLastError());
    if (first) {
        std::vector<uint8_t> values(32);
        CUDA_CHECK(cudaMemcpy(values.data(), output_u8.ptr, values.size(), cudaMemcpyDeviceToHost));
        debug_dump("rgb_first.u8", values.data(), values.size());
    }
    CUDA_CHECK(cudaEventRecord(end));
    CUDA_CHECK(cudaEventSynchronize(end));
    float elapsed = 0.0f;
    CUDA_CHECK(cudaEventElapsedTime(&elapsed, begin, end));
    decoder_ms += elapsed;
    CUDA_CHECK(cudaEventDestroy(begin));
    CUDA_CHECK(cudaEventDestroy(end));
}

double Executor::wall() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

void Executor::run(int run_index, const std::string& output_path) {
    streamed_bytes = 0;
    reset_state();
    CUDA_CHECK(cudaDeviceSynchronize());
    const double started = wall();
    int latent_base = 0;
    const int max_steps = getenv("RECAVSR_MAX_STEPS") ? atoi(getenv("RECAVSR_MAX_STEPS")) : 6;
    for (int step = 0; step < max_steps; ++step) {
        const int start = step == 0 ? 0 : 21 + (step - 1) * 8;
        const int rgb_frames = step == 0 ? 21 : 8;
        dit_step(step, start, rgb_frames, rgb_frames);
        const int latents = step == 0 ? 6 : 2;
        for (int j = 0; j < latents; ++j) {
            const int global_latent = latent_base + j;
            const int output_offset = global_latent == 0 ? 0 : 1 + (global_latent - 1) * 4;
            const int lq_offset = step == 0 ? (j == 0 ? 0 : 1 + (j - 1) * 4) : j * 4;
            decode_step(j, lq_offset, output_offset);
        }
        latent_base += latents;
        std::cout << "run=" << run_index << " step=" << step + 1 << "/6\n" << std::flush;
    }
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(host_output.data(), output_u8.ptr, host_output.size(), cudaMemcpyDeviceToHost));
    const double elapsed = wall() - started;
    HANDLE file = CreateFileA(output_path.c_str(), GENERIC_WRITE, 0, nullptr,
                              CREATE_NEW, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file == INVALID_HANDLE_VALUE) throw std::runtime_error("Cannot create new output " + output_path);
    DWORD written = 0;
    if (!WriteFile(file, host_output.data(), static_cast<DWORD>(host_output.size()), &written, nullptr) ||
        written != host_output.size()) {
        CloseHandle(file);
        throw std::runtime_error("Failed to write output");
    }
    CloseHandle(file);
    size_t free_bytes = 0, total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));
    PROCESS_MEMORY_COUNTERS_EX memory{};
    memory.cb = sizeof(memory);
    GetProcessMemoryInfo(GetCurrentProcess(), reinterpret_cast<PROCESS_MEMORY_COUNTERS*>(&memory), sizeof(memory));
    std::ofstream report(output_path + ".json");
    report << "{\n"
           << "  \"run\": " << run_index << ",\n"
           << "  \"frames\": 61,\n"
           << "  \"loop_s\": " << elapsed << ",\n"
           << "  \"dit_event_sum_ms\": " << dit_ms << ",\n"
           << "  \"decoder_event_sum_ms\": " << decoder_ms << ",\n"
           << "  \"fps\": " << 61.0 / elapsed << ",\n"
           << "  \"allocator_peak_bytes\": " << DeviceBuffer::peak << ",\n"
           << "  \"weight_streaming\": " << (stream_weights ? "true" : "false") << ",\n"
           << "  \"streamed_bytes_this_run\": " << streamed_bytes << ",\n"
           << "  \"pinned_host_bytes\": " << pinned_bytes << ",\n"
           << "  \"device_free_bytes_before_exit\": " << free_bytes << ",\n"
           << "  \"device_total_bytes\": " << total_bytes << ",\n"
           << "  \"process_peak_working_set_bytes\": " << memory.PeakWorkingSetSize << ",\n"
           << "  \"output_bytes\": " << host_output.size() << "\n}\n";
    std::cout << "run=" << run_index << " loop_s=" << elapsed
              << " dit_ms=" << dit_ms << " decoder_ms=" << decoder_ms << "\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string pack_path, input_path, output_dir;
        int warmups = 2, runs = 3;
        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            auto next = [&]() { return std::string(argv[++i]); };
            if (arg == "--pack") pack_path = next();
            else if (arg == "--input") input_path = next();
            else if (arg == "--output-dir") output_dir = next();
            else if (arg == "--warmups") warmups = std::stoi(next());
            else if (arg == "--runs") runs = std::stoi(next());
            else throw std::runtime_error("Unknown argument " + arg);
        }
        if (pack_path.empty() || input_path.empty() || output_dir.empty())
            throw std::runtime_error("Required: --pack --input --output-dir [--warmups 2 --runs 3]");
        if (CreateDirectoryA(output_dir.c_str(), nullptr) == 0)
            throw std::runtime_error("Output directory must not already exist: " + output_dir);
        Executor executor(pack_path, input_path);
        for (int i = 0; i < warmups; ++i)
            executor.run(-1 - i, output_dir + "\\warmup_" + std::to_string(i) + ".rgb");
        for (int i = 0; i < runs; ++i)
            executor.run(i, output_dir + "\\run_" + std::to_string(i) + ".rgb");
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "EXECUTOR_ERROR: " << error.what() << "\n";
        return 1;
    }
}
