// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "shader/lichii_sass_bridge.h"

#include <cstdint>
#include <cstddef>
#include <utility>
#include <vector>

namespace mariachii::gpu {

// Single owner. Compiler workers return stable indices, never pointers into the
// table. A failed allocation reuses its entry instead of consuming a new key.
class PipelineIndex {
public:
    struct Key {
        uint64_t vs, fs, state;
        bool operator==(const Key& other) const {
            return vs == other.vs && fs == other.fs && state == other.state;
        }
    };
    struct Lookup {
        uint32_t index;
        uint32_t pipeline;
        bool compile;
    };

    void Reset() {
        entries_.clear();
        entries_.reserve(8192);
        buckets_.assign(16384, kEmpty);
    }

    Lookup Begin(Key key, uint64_t frame) {
        size_t slot = FindSlot(key);
        uint32_t index = buckets_[slot];
        if (index != kEmpty) {
            auto& e = entries_[index];
            if (e.retry_frame == kNever || frame < e.retry_frame)
                return {index, e.pipeline, false};
            e.retry_frame = kNever;
        } else {
            if (entries_.size() * 2 >= buckets_.size()) {
                buckets_.assign(buckets_.size() * 2, kEmpty);
                for (uint32_t i = 0; i < entries_.size(); ++i)
                    buckets_[FindSlot(entries_[i].key)] = i;
                slot = FindSlot(key);
            }
            index = static_cast<uint32_t>(entries_.size());
            buckets_[slot] = index;
            entries_.push_back({key, kNever, 0u});
        }
        return {index, 0u, true};
    }

    void Publish(uint32_t index, uint32_t pipeline) {
        entries_[index].pipeline = pipeline;
        entries_[index].retry_frame = kNever;
    }

    void Retry(uint32_t index, uint64_t frame) {
        entries_[index].retry_frame = frame;
    }

private:
    static constexpr uint32_t kEmpty = UINT32_MAX;
    static constexpr uint64_t kNever = UINT64_MAX;
    struct Entry {
        Key key;
        uint64_t retry_frame;
        uint32_t pipeline;
    };
    std::vector<Entry> entries_;
    std::vector<uint32_t> buckets_;

    size_t FindSlot(Key key) const {
        uint64_t h = key.vs * 0x9e3779b97f4a7c15ull ^ key.fs * 0xbf58476d1ce4e5b9ull ^ key.state;
        h ^= h >> 33;
        size_t slot = h & (buckets_.size() - 1);
        while (buckets_[slot] != kEmpty && !(entries_[buckets_[slot]].key == key))
            slot = (slot + 1) & (buckets_.size() - 1);
        return slot;
    }
};

// Only the recorder inserts entries. Resolve workers share read-only lookups
// until the parallel pass finishes.
class ComputePipelineIndex {
public:
    struct Entry {
        uint32_t shared_mem = 0;
        uint64_t cs_va = 0;
        uint64_t wg_key = 0;
        uint32_t pipe_id = 0; // 0 = failed
        std::vector<shader::UnboundSsboSlot> unbound_slots;
        std::vector<uint64_t> keep_ssbo_keys;
    };

    void Reset() {
        entries_.clear();
        buckets_.assign(4096, -1);
    }

    bool Initialized() const { return !buckets_.empty(); }
    Entry& operator[](size_t i) { return entries_[i]; }
    const Entry& operator[](size_t i) const { return entries_[i]; }

    int32_t Find(uint64_t cs_va, uint64_t wg_key, uint32_t shared_mem) const {
        return buckets_[FindSlot(cs_va, wg_key, shared_mem)];
    }

    void Insert(Entry&& e) {
        // Keep at least one empty slot so lookup never needs a probe limit.
        if (entries_.size() * 2 >= buckets_.size()) {
            buckets_.assign(buckets_.size() * 2, -1);
            for (size_t i = 0; i < entries_.size(); ++i) {
                const auto& old = entries_[i];
                buckets_[FindSlot(old.cs_va, old.wg_key, old.shared_mem)] = static_cast<int32_t>(i);
            }
        }
        const size_t slot = FindSlot(e.cs_va, e.wg_key, e.shared_mem);
        entries_.push_back(std::move(e));
        buckets_[slot] = static_cast<int32_t>(entries_.size() - 1);
    }

private:
    std::vector<Entry> entries_;
    std::vector<int32_t> buckets_;

    size_t FindSlot(uint64_t cs_va, uint64_t wg_key, uint32_t shared_mem) const {
        uint64_t h = (cs_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ shared_mem;
        h ^= h >> 33;
        h *= 0xff51afd7ed558ccdull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (buckets_.size() - 1);
        while (buckets_[slot] >= 0) {
            const auto& e = entries_[buckets_[slot]];
            if (e.cs_va == cs_va && e.wg_key == wg_key && e.shared_mem == shared_mem)
                break;
            slot = (slot + 1) & (buckets_.size() - 1);
        }
        return slot;
    }
};

} // namespace mariachii::gpu
