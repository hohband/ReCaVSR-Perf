#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

namespace recavsr {

// Simple monotonic / watermark-scoped offset allocator over one backing buffer.
// Matches the static lifetime-aliasing pattern used in native_cuda & vulkan_executor.
class StaticArena {
public:
    explicit StaticArena(size_t capacity_bytes = 0, size_t default_align = 256)
        : capacity_(capacity_bytes), default_align_(default_align) {}

    struct Allocation {
        size_t offset = 0;
        size_t size = 0;
        const char* tag = nullptr;
    };

    Allocation alloc(size_t bytes, const char* tag = nullptr, size_t align = 0) {
        size_t a = align ? align : default_align_;
        size_t aligned = align_up(cursor_, a);
        size_t next = aligned + bytes;
        if (capacity_ > 0 && next > capacity_) {
            throw std::runtime_error(
                std::string("StaticArena OOM for ") + (tag ? tag : "unnamed") +
                ": need " + std::to_string(next) + " > cap " + std::to_string(capacity_)
            );
        }
        cursor_ = next;
        high_water_ = std::max(high_water_, cursor_);
        return {aligned, bytes, tag};
    }

    size_t mark() const { return cursor_; }

    void rewind(size_t saved_mark) {
        if (saved_mark <= cursor_) {
            cursor_ = saved_mark;
        }
    }

    void reset() { cursor_ = 0; }

    size_t used() const { return cursor_; }
    size_t high_water() const { return high_water_; }
    size_t capacity() const { return capacity_; }

    static size_t align_up(size_t v, size_t a) {
        return (v + (a - 1)) & ~(a - 1);
    }

private:
    size_t capacity_ = 0;
    size_t default_align_ = 256;
    size_t cursor_ = 0;
    size_t high_water_ = 0;
};

}  // namespace recavsr
