#pragma once

#include <cstdint>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace recavsr {

// On-disk binary header for recavsr_ios_v1.bin (16 KB page-aligned for Apple Silicon mmap/pread).
constexpr uint32_t kWeightPackageMagic = 0x52435652;  // 'RCVR'
constexpr uint32_t kWeightPackageVersion = 1;
constexpr uint64_t kApplePageSize = 16384;

struct WeightPackageHeader {
    uint32_t magic;
    uint32_t version;
    uint32_t num_layers;
    uint32_t default_quant_type;
    uint64_t total_file_bytes;
    uint64_t layer_table_offset;
    uint64_t layer_table_count;
    uint64_t flash_decoder_offset;
    uint64_t flash_decoder_bytes;
    uint64_t static_assets_offset; // precomputed modulation, cross_k, cross_v, RoPE
    uint64_t static_assets_bytes;
    uint8_t  reserved[40];
};

struct LayerSliceDesc {
    uint32_t layer_index;
    uint32_t quant_type;
    uint64_t file_offset; // 16 KB aligned
    uint64_t byte_size;
};

// Read-only mmap-backed weight file wrapper with explicit madvise hints for iOS streaming.
class MappedWeightFile {
public:
    MappedWeightFile() = default;
    ~MappedWeightFile() { close(); }

    MappedWeightFile(const MappedWeightFile&) = delete;
    MappedWeightFile& operator=(const MappedWeightFile&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("Failed to open weight file: " + path);
        }
        struct stat st{};
        if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
            ::close(fd_);
            fd_ = -1;
            throw std::runtime_error("Invalid weight file size: " + path);
        }
        size_ = static_cast<size_t>(st.st_size);
        void* p = ::mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
        if (p == MAP_FAILED) {
            ::close(fd_);
            fd_ = -1;
            size_ = 0;
            throw std::runtime_error("mmap failed for weight file: " + path);
        }
        data_ = static_cast<const uint8_t*>(p);
        // Hint random/controlled prefetching so iOS does not hoard inactive layers in page cache.
        ::madvise(const_cast<uint8_t*>(data_), size_, MADV_RANDOM);
    }

    void close() {
        if (data_) {
            ::munmap(const_cast<uint8_t*>(data_), size_);
            data_ = nullptr;
            size_ = 0;
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
    }

    void prefetch_range(uint64_t offset, uint64_t length) const {
        if (!data_ || offset >= size_) return;
        uint64_t clamped = std::min<uint64_t>(length, size_ - offset);
        ::madvise(const_cast<uint8_t*>(data_ + offset), clamped, MADV_WILLNEED);
    }

    void release_range(uint64_t offset, uint64_t length) const {
        if (!data_ || offset >= size_) return;
        uint64_t clamped = std::min<uint64_t>(length, size_ - offset);
        ::madvise(const_cast<uint8_t*>(data_ + offset), clamped, MADV_DONTNEED);
    }

    const uint8_t* ptr(uint64_t offset = 0) const { return data_ + offset; }
    size_t size() const { return size_; }
    bool is_open() const { return data_ != nullptr; }

private:
    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;
};

}  // namespace recavsr
