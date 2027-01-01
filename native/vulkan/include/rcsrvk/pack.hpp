// Reader for the RCVSPK01 binary weight package produced by tools/pack_weights.py.
#pragma once

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace rcsvk {

enum class DType : uint32_t {
  FP32 = 0,
  BF16 = 1,
  FP16 = 2,
  INT8 = 3,
  INT32 = 4,
  UINT8 = 5,
};

struct TensorInfo {
  std::string name;
  DType dtype = DType::FP32;
  uint32_t ndim = 0;
  // The package stores up to five dimensions.  The array has to hold five,
  // otherwise the reader writes the fifth dimension over the offset.
  int64_t dims[5] = {0, 0, 0, 0, 0};
  uint64_t offset = 0;  // relative to the data section
  uint64_t count = 0;
  size_t bytes = 0;
};

class Pack {
 public:
  // Maps the package into memory (read-only) so weights can be copied straight
  // to the device without an intermediate heap copy.
  bool open(const std::string& path, std::string* error);
  void close();

  const TensorInfo* find(const std::string& name) const;
  // Every tensor of the package, so that the executor can walk them.
  const std::unordered_map<std::string, TensorInfo>& tensors() const { return tensors_; }
  // The tensor whose payload starts at the given byte offset inside the data
  // section, or nullptr.  The executor uses it to map a weight view back to
  // the tensor it was created from.
  const TensorInfo* findByDataOffset(uint64_t offset) const;
  const void* data(const TensorInfo& info) const;
  const uint8_t* base() const { return data_; }
  // Offset of the data section inside the mapped file.
  size_t dataBytes() const { return data_bytes_; }
  // Size of the data section (all packed tensors).
  size_t dataSize() const { return total_bytes_ - data_bytes_; }
  size_t totalBytes() const { return total_bytes_; }
  // Byte offset of a mapped tensor inside the data section.
  size_t offsetOf(const void* ptr) const {
    return static_cast<size_t>(static_cast<const uint8_t*>(ptr) - data_) - data_bytes_;
  }

  int64_t geom(const std::string& key, int64_t fallback = 0) const;
  const std::unordered_map<std::string, int64_t>& geometry() const {
    return geometry_;
  }

 private:
  uint8_t* data_ = nullptr;
  size_t data_bytes_ = 0;
  size_t total_bytes_ = 0;
  std::unordered_map<std::string, TensorInfo> tensors_;
  std::unordered_map<std::string, int64_t> geometry_;
};

}  // namespace rcsvk
