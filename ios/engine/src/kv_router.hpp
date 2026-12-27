#pragma once

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace recavsr {

enum class KVCacheAction : uint8_t {
    None = 0,
    Recent1,
    Recent2,
    Recent4,
    Anchor,
    Recent2Anchor,
    Recent4Anchor,
};

inline KVCacheAction parse_kv_action(const std::string& s) {
    if (s == "none") return KVCacheAction::None;
    if (s == "recent_1") return KVCacheAction::Recent1;
    if (s == "recent_2") return KVCacheAction::Recent2;
    if (s == "recent_4") return KVCacheAction::Recent4;
    if (s == "anchor") return KVCacheAction::Anchor;
    if (s == "recent_2_anchor") return KVCacheAction::Recent2Anchor;
    if (s == "recent_4_anchor") return KVCacheAction::Recent4Anchor;
    return KVCacheAction::None;
}

struct KVRouterConfig {
    uint32_t anchor_capacity = 2;
    uint32_t anchor_initial_index = 5;
    uint32_t anchor_stride = 6;
};

// Tracks rolling physical KV slot assignments per DiT layer, matching
// recavsr_infer/runtime/cache.py and checkpoints/model_config.json.
class StaticKVRouter {
public:
    using Config = KVRouterConfig;

    StaticKVRouter(KVCacheAction action, Config cfg = {})
        : action_(action), cfg_(cfg) {
        recent_cap_ = recent_capacity_for(action);
        anchor_cap_ = has_anchor(action) ? cfg_.anchor_capacity : 0;
        total_slots_ = recent_cap_ + anchor_cap_;
        reset();
    }

    static uint32_t recent_capacity_for(KVCacheAction a) {
        switch (a) {
            case KVCacheAction::Recent1: return 1;
            case KVCacheAction::Recent2:
            case KVCacheAction::Recent2Anchor: return 2;
            case KVCacheAction::Recent4:
            case KVCacheAction::Recent4Anchor: return 4;
            default: return 0;
        }
    }

    static bool has_anchor(KVCacheAction a) {
        return a == KVCacheAction::Anchor ||
               a == KVCacheAction::Recent2Anchor ||
               a == KVCacheAction::Recent4Anchor;
    }

    void reset() {
        recent_slots_.clear();
        anchor_slots_.clear();
        recent_positions_.clear();
        anchor_positions_.clear();
        next_free_ = 0;
    }

    uint32_t capacity() const { return total_slots_; }
    KVCacheAction action() const { return action_; }

    // Return currently active physical slots and their latent frame indices.
    void active_view(std::vector<int32_t>& out_slots,
                     std::vector<int32_t>& out_positions) const {
        out_slots.clear();
        out_positions.clear();
        for (size_t i = 0; i < anchor_slots_.size(); ++i) {
            out_slots.push_back(anchor_slots_[i]);
            out_positions.push_back(anchor_positions_[i]);
        }
        for (size_t i = 0; i < recent_slots_.size(); ++i) {
            out_slots.push_back(recent_slots_[i]);
            out_positions.push_back(recent_positions_[i]);
        }
    }

    // Commit one latent frame index into the router and return the physical slot written
    // (or -1 if this layer does not cache the frame).
    int32_t commit_frame(int32_t latent_index) {
        if (total_slots_ == 0) return -1;

        bool is_anchor = false;
        if (anchor_cap_ > 0 && latent_index >= static_cast<int32_t>(cfg_.anchor_initial_index)) {
            uint32_t diff = static_cast<uint32_t>(latent_index - cfg_.anchor_initial_index);
            if (cfg_.anchor_stride > 0 && (diff % cfg_.anchor_stride == 0)) {
                is_anchor = true;
            }
        }

        if (is_anchor) {
            int32_t slot = -1;
            if (anchor_slots_.size() < anchor_cap_) {
                slot = static_cast<int32_t>(next_free_++);
            } else {
                slot = anchor_slots_.front();
                anchor_slots_.erase(anchor_slots_.begin());
                anchor_positions_.erase(anchor_positions_.begin());
            }
            anchor_slots_.push_back(slot);
            anchor_positions_.push_back(latent_index);
            return slot;
        }

        if (recent_cap_ > 0) {
            int32_t slot = -1;
            if (recent_slots_.size() < recent_cap_) {
                slot = static_cast<int32_t>(next_free_++);
            } else {
                slot = recent_slots_.front();
                recent_slots_.erase(recent_slots_.begin());
                recent_positions_.erase(recent_positions_.begin());
            }
            recent_slots_.push_back(slot);
            recent_positions_.push_back(latent_index);
            return slot;
        }

        return -1;
    }

private:
    KVCacheAction action_;
    Config cfg_;
    uint32_t recent_cap_ = 0;
    uint32_t anchor_cap_ = 0;
    uint32_t total_slots_ = 0;
    uint32_t next_free_ = 0;
    std::vector<int32_t> recent_slots_;
    std::vector<int32_t> anchor_slots_;
    std::vector<int32_t> recent_positions_;
    std::vector<int32_t> anchor_positions_;
};

}  // namespace recavsr
