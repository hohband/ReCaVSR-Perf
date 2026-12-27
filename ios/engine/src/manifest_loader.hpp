#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace recavsr {

struct TensorDesc {
    std::string name;
    std::string dtype;  // "f32", "f16", "i8"
    std::vector<int64_t> shape;
    uint64_t offset = 0;      // relative to section start
    uint64_t abs_offset = 0;  // absolute offset in recavsr_ios_v1.bin
    uint64_t bytes = 0;

    int64_t numel() const {
        int64_t n = 1;
        for (int64_t d : shape) n *= d;
        return n;
    }
};

struct LayerManifest {
    uint32_t layer_index = 0;
    std::string quant_type;
    uint32_t group_size = 128;
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    std::unordered_map<std::string, TensorDesc> tensors;

    const TensorDesc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};

struct SectionManifest {
    uint64_t file_offset = 0;
    uint64_t byte_size = 0;
    std::unordered_map<std::string, TensorDesc> tensors;

    const TensorDesc* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }
};

struct PackageManifest {
    std::string format;
    uint32_t version = 1;
    std::string quant_mode;
    uint32_t group_size = 128;
    uint64_t total_bytes = 0;
    std::string sha256;

    // Model geometry config
    uint32_t num_layers = 30;
    uint32_t num_attention_heads = 24;
    uint32_t attention_head_dim = 128;
    uint32_t ffn_dim = 14336;
    uint32_t in_channels = 48;
    uint32_t out_channels = 48;
    float norm_eps = 1e-6f;

    // Static KV router config
    uint32_t anchor_capacity = 2;
    uint32_t anchor_initial_index = 5;
    uint32_t anchor_stride = 6;
    std::vector<std::string> layer_actions;

    // Sections
    std::vector<LayerManifest> layers;
    SectionManifest flashdecoder;
    SectionManifest static_assets;
};

// Implemented in manifest_loader.mm using Foundation's NSJSONSerialization.
bool load_package_manifest(const std::string& json_path, PackageManifest& out, std::string& err);

}  // namespace recavsr
