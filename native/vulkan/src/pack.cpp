#include "rcsrvk/pack.hpp"

#include <cstring>
#include <cstdlib>

namespace rcsvk {
namespace {

constexpr char kMagic[8] = {'R', 'C', 'V', 'S', 'P', 'K', '0', '1'};
constexpr size_t kHeaderBytes = 4096;
constexpr size_t kIndexEntryBytes = 160;

uint32_t readU32(const uint8_t* p) {
  uint32_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

uint64_t readU64(const uint8_t* p) {
  uint64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

int64_t readI64(const uint8_t* p) {
  int64_t v;
  std::memcpy(&v, p, sizeof(v));
  return v;
}

}  // namespace

bool Pack::open(const std::string& path, std::string* error) {
  close();
  FILE* file = std::fopen(path.c_str(), "rb");
  if (file == nullptr) {
    if (error) *error = "cannot open pack: " + path;
    return false;
  }
  _fseeki64(file, 0, SEEK_END);
  const __int64 size = _ftelli64(file);
  _fseeki64(file, 0, SEEK_SET);
  if (size <= 0) {
    std::fclose(file);
    if (error) *error = "empty pack: " + path;
    return false;
  }
  total_bytes_ = static_cast<size_t>(size);
  data_ = static_cast<uint8_t*>(std::malloc(total_bytes_));
  if (data_ == nullptr) {
    std::fclose(file);
    if (error) *error = "out of memory mapping pack";
    return false;
  }
  if (std::fread(data_, 1, total_bytes_, file) != total_bytes_) {
    std::fclose(file);
    close();
    if (error) *error = "short read on pack";
    return false;
  }
  std::fclose(file);

  if (std::memcmp(data_, kMagic, 8) != 0) {
    close();
    if (error) *error = "bad pack magic";
    return false;
  }
  const uint32_t version = readU32(data_ + 8);
  if (version != 1) {
    close();
    if (error) *error = "unsupported pack version";
    return false;
  }
  const uint32_t count = readU32(data_ + 12);
  const uint64_t index_offset = readU64(data_ + 16);
  const uint64_t data_offset = readU64(data_ + 24);
  const uint64_t geom_count = readU64(data_ + 32);
  geometry_.clear();
  for (uint64_t i = 0; i < geom_count; ++i) {
    const uint8_t* entry = data_ + 40 + i * 40;
    const char* raw_key = reinterpret_cast<const char*>(entry);
    const std::string key(raw_key, ::strnlen(raw_key, 32));
    geometry_.emplace(key, readI64(entry + 32));
  }

  const uint8_t* index = data_ + index_offset;
  for (uint32_t i = 0; i < count; ++i) {
    const uint8_t* entry = index + i * kIndexEntryBytes;
    TensorInfo info;
    const char* raw_name = reinterpret_cast<const char*>(entry);
    info.name.assign(raw_name, ::strnlen(raw_name, 96));
    info.dtype = static_cast<DType>(readU32(entry + 96));
    info.ndim = readU32(entry + 100);
    for (int d = 0; d < 5; ++d) info.dims[d] = readI64(entry + 104 + d * 8);
    info.offset = readU64(entry + 144);
    info.count = readU64(entry + 152);
    size_t elements = 1;
    for (uint32_t d = 0; d < info.ndim; ++d) elements *= static_cast<size_t>(info.dims[d]);
    size_t element = 2;
    switch (info.dtype) {
      case DType::FP32:
      case DType::INT32:
        element = 4;
        break;
      case DType::INT8:
      case DType::UINT8:
        element = 1;
        break;
      default:
        element = 2;
        break;
    }
    info.bytes = elements * element;
    tensors_.emplace(info.name, info);
  }
  data_bytes_ = static_cast<size_t>(data_offset);
  (void)kHeaderBytes;
  return true;
}

void Pack::close() {
  if (data_ != nullptr) {
    std::free(data_);
    data_ = nullptr;
  }
  data_bytes_ = 0;
  total_bytes_ = 0;
  tensors_.clear();
  geometry_.clear();
}

const TensorInfo* Pack::find(const std::string& name) const {
  auto it = tensors_.find(name);
  return it == tensors_.end() ? nullptr : &it->second;
}

const TensorInfo* Pack::findByDataOffset(uint64_t offset) const {
  for (const auto& entry : tensors_) {
    if (data_bytes_ + entry.second.offset == offset) return &entry.second;
  }
  return nullptr;
}

const void* Pack::data(const TensorInfo& info) const {
  return data_ + data_bytes_ + info.offset;
}

int64_t Pack::geom(const std::string& key, int64_t fallback) const {
  auto it = geometry_.find(key);
  return it == geometry_.end() ? fallback : it->second;
}

}  // namespace rcsvk
