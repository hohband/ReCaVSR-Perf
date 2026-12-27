#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <fcntl.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <thread>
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

// Read-only mmap-backed weight file wrapper with async background prefetching
// and explicit madvise(MADV_DONTNEED) eviction for iOS Jetsam safety.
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
        start_prefetch_worker();
    }

    void close() {
        stop_prefetch_worker();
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

    // Non-blocking madvise hint (fast synchronous kernel hint).
    void prefetch_range(uint64_t offset, uint64_t length) const {
        if (!data_ || offset >= size_) return;
        uint64_t clamped = std::min<uint64_t>(length, size_ - offset);
        ::madvise(const_cast<uint8_t*>(data_ + offset), clamped, MADV_WILLNEED);
    }

    // Asynchronous background prefetch: issues MADV_WILLNEED and faults 16 KB pages
    // on a dedicated worker thread while the GPU executes the current layer.
    void prefetch_async(uint64_t offset, uint64_t length) {
        if (!data_ || offset >= size_) return;
        uint64_t clamped = std::min<uint64_t>(length, size_ - offset);
        {
            std::lock_guard<std::mutex> lk(pf_mu_);
            pf_req_offset_ = offset;
            pf_req_length_ = clamped;
            pf_req_gen_.fetch_add(1, std::memory_order_release);
            pf_has_req_ = true;
        }
        pf_cv_.notify_one();
    }

    // Immediately drop clean file-backed pages from page cache / RSS to avoid iOS Jetsam.
    void release_range(uint64_t offset, uint64_t length) const {
        if (!data_ || offset >= size_) return;
        uint64_t clamped = std::min<uint64_t>(length, size_ - offset);
        // Align down to Apple 16 KB page boundary for reliable MADV_DONTNEED.
        uint64_t aligned_off = offset & ~(kApplePageSize - 1);
        uint64_t aligned_end = std::min<uint64_t>(
            size_, (offset + clamped + kApplePageSize - 1) & ~(kApplePageSize - 1));
        if (aligned_end > aligned_off) {
            ::madvise(const_cast<uint8_t*>(data_ + aligned_off),
                      aligned_end - aligned_off, MADV_DONTNEED);
        }
    }

    const uint8_t* ptr(uint64_t offset = 0) const { return data_ + offset; }
    size_t size() const { return size_; }
    int fd() const { return fd_; }
    bool is_open() const { return data_ != nullptr; }

private:
    void start_prefetch_worker() {
        pf_stop_.store(false, std::memory_order_release);
        pf_thread_ = std::thread([this]() {
            while (true) {
                uint64_t off = 0, len = 0;
                uint64_t gen = 0;
                {
                    std::unique_lock<std::mutex> lk(pf_mu_);
                    pf_cv_.wait(lk, [this]() { return pf_stop_.load(std::memory_order_acquire) || pf_has_req_; });
                    if (pf_stop_.load(std::memory_order_acquire)) break;
                    off = pf_req_offset_;
                    len = pf_req_length_;
                    gen = pf_req_gen_.load(std::memory_order_acquire);
                    pf_has_req_ = false;
                }
                if (!data_ || off >= size_ || len == 0) continue;
                ::madvise(const_cast<uint8_t*>(data_ + off), len, MADV_WILLNEED);
                // Fault pages in background so GPU avoids synchronous page faults.
                volatile uint8_t sink = 0;
                const uint8_t* base = data_ + off;
                for (uint64_t p = 0; p < len; p += kApplePageSize) {
                    if (pf_stop_.load(std::memory_order_relaxed) ||
                        pf_req_gen_.load(std::memory_order_relaxed) != gen) {
                        break;
                    }
                    sink = base[p];
                }
                (void)sink;
            }
        });
    }

    void stop_prefetch_worker() {
        if (pf_thread_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(pf_mu_);
                pf_stop_.store(true, std::memory_order_release);
            }
            pf_cv_.notify_all();
            pf_thread_.join();
        }
        pf_has_req_ = false;
    }

    int fd_ = -1;
    const uint8_t* data_ = nullptr;
    size_t size_ = 0;

    std::thread pf_thread_;
    std::mutex pf_mu_;
    std::condition_variable pf_cv_;
    std::atomic<bool> pf_stop_{false};
    std::atomic<uint64_t> pf_req_gen_{0};
    uint64_t pf_req_offset_ = 0;
    uint64_t pf_req_length_ = 0;
    bool pf_has_req_ = false;
};

// Dedicated asynchronous double-buffered pread() streamer using F_NOCACHE (Apple Darwin).
// Streams layer weights directly into two reusable MTLBuffers without polluting the OS page
// cache or accumulating Metal/IOAccelerator phys_footprint across 30 DiT layers.
class AsyncPreadStreamer {
public:
    AsyncPreadStreamer() = default;
    ~AsyncPreadStreamer() { close(); }

    AsyncPreadStreamer(const AsyncPreadStreamer&) = delete;
    AsyncPreadStreamer& operator=(const AsyncPreadStreamer&) = delete;

    void open(const std::string& path) {
        close();
        fd_ = ::open(path.c_str(), O_RDONLY);
        if (fd_ < 0) {
            throw std::runtime_error("AsyncPreadStreamer failed to open: " + path);
        }
#ifdef F_NOCACHE
        // Bypass unified buffer cache so 4.96 GiB streaming never bloats RSS / Jetsam.
        ::fcntl(fd_, F_NOCACHE, 1);
#endif
        stop_.store(false, std::memory_order_release);
        worker_ = std::thread([this]() { run_loop(); });
    }

    void close() {
        if (worker_.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu_);
                stop_.store(true, std::memory_order_release);
            }
            cv_.notify_all();
            worker_.join();
        }
        if (fd_ >= 0) {
            ::close(fd_);
            fd_ = -1;
        }
        busy_ = false;
        has_job_ = false;
    }

    void read_async(void* dst, uint64_t file_offset, uint64_t byte_size) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return !busy_ && !has_job_; });
        dst_ = dst;
        offset_ = file_offset;
        length_ = byte_size;
        last_ok_ = true;
        has_job_ = true;
        busy_ = true;
        lk.unlock();
        cv_.notify_one();
    }

    bool wait() {
        std::unique_lock<std::mutex> lk(mu_);
        cv_done_.wait(lk, [this]() { return !busy_ && !has_job_; });
        return last_ok_;
    }

    bool read_sync(void* dst, uint64_t file_offset, uint64_t byte_size) {
        read_async(dst, file_offset, byte_size);
        return wait();
    }

    bool is_open() const { return fd_ >= 0; }

private:
    void run_loop() {
        while (true) {
            void* dst = nullptr;
            uint64_t off = 0, len = 0;
            {
                std::unique_lock<std::mutex> lk(mu_);
                cv_.wait(lk, [this]() { return stop_.load(std::memory_order_acquire) || has_job_; });
                if (stop_.load(std::memory_order_acquire)) break;
                dst = dst_;
                off = offset_;
                len = length_;
                has_job_ = false;
            }
            bool ok = true;
            if (fd_ >= 0 && dst && len > 0) {
                uint8_t* p = static_cast<uint8_t*>(dst);
                uint64_t done = 0;
                while (done < len) {
                    size_t chunk = static_cast<size_t>(std::min<uint64_t>(len - done, 64ULL * 1024ULL * 1024ULL));
                    ssize_t n = ::pread(fd_, p + done, chunk, static_cast<off_t>(off + done));
                    if (n <= 0) { ok = false; break; }
                    done += static_cast<uint64_t>(n);
                }
            }
            {
                std::lock_guard<std::mutex> lk(mu_);
                last_ok_ = ok;
                busy_ = false;
            }
            cv_done_.notify_all();
        }
    }

    int fd_ = -1;
    std::thread worker_;
    std::mutex mu_;
    std::condition_variable cv_;
    std::condition_variable cv_done_;
    std::atomic<bool> stop_{false};
    void* dst_ = nullptr;
    uint64_t offset_ = 0;
    uint64_t length_ = 0;
    bool has_job_ = false;
    bool busy_ = false;
    bool last_ok_ = true;
};

}  // namespace recavsr
