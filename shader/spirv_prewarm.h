// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <utility>
#include <vector>

namespace mariachii::shader {

// Only cache offsets are persisted. Bind them to the live index before
// issuing any reads. The demand path still validates the shader environment.
class SpirvPrewarm {
public:
    struct Location {
        uint64_t payload_off;
        uint32_t payload_bytes;
        uint64_t checksum;
    };
    static constexpr size_t kCount = 2048;
    static constexpr size_t kPayloadLimit = 2u << 20;
    static constexpr size_t kBudget = 24u << 20;

    bool Load(const char* path) {
        if (count_ || observed_) return false;
        auto* f = std::fopen(path, "rb");
        if (!f) return false;
        uint64_t h[2]{};
        const bool ok = std::fread(h, sizeof(h), 1, f) == 1 && h[0] == kMagic &&
                        h[1] > 0 && h[1] <= kCount &&
                        std::fread(order_.data(), sizeof(uint64_t), h[1], f) == h[1] &&
                        std::fgetc(f) == EOF && !std::ferror(f);
        std::fclose(f);
        if (!ok) return false;
        for (size_t i = 0; i < h[1]; ++i) {
            const auto off = order_[i];
            if (!off || Find(off)) continue;
            auto& s = slots_[count_];
            s.loc.payload_off = off;
            lookup_[Bucket(off)] = static_cast<uint16_t>(++count_);
        }
        return count_ != 0;
    }

    void Validate(const Location& loc, uint64_t end, bool compute = false) {
        if (loc.payload_off >= end || !loc.payload_bytes || loc.payload_bytes > kPayloadLimit ||
            loc.payload_bytes > end - loc.payload_off) return;
        if (auto* s = Find(loc.payload_off)) {
            s->loc = loc;
            s->compute = compute;
        }
    }

    // Before starting the prefetch thread. Never consume a foreground slot
    // or teach the next read plan about speculative accesses.
    template<class Visit>
    void VisitCompute(Visit visit) const {
        for (size_t i = 0; i < count_; ++i) {
            const auto& s = slots_[i];
            if (s.compute && !visit(s.loc)) break;
        }
    }

    // Single producer. It never takes the foreground cache lock. A demand
    // miss during a read falls through immediately, cancelling publication.
    template<class Reader>
    void Fill(Reader read, size_t budget = kBudget) {
        Follow(read, [] { return false; }, budget);
    }

    // Follow the previous session's read order as the foreground consumes
    // entries. Only the producer can wait. Keep the same memory ceiling even
    // when the scene working set is larger than the startup window.
    template<class Reader, class Pause>
    void Follow(Reader read, Pause pause, size_t budget = kBudget) {
        const size_t window = std::min(budget, kPayloadLimit);
        if (!window) return;
        for (size_t i = 0; i < count_ && !stop_.load(std::memory_order_acquire); ++i) {
            auto& s = slots_[i];
            if (!s.loc.payload_bytes || s.state.load(std::memory_order_acquire) != Empty) continue;
            while (budget < window) {
                budget += reclaimed_.exchange(0, std::memory_order_acquire);
                if (budget >= window) break;
                if (stop_.load(std::memory_order_acquire) || !pause()) return;
            }
            if (s.state.load(std::memory_order_acquire) != Empty) continue;
            const size_t limit = std::min(budget, kPayloadLimit);
            std::vector<uint8_t> bytes;
            if (!read(s.loc, bytes, limit) || bytes.empty() || bytes.capacity() > limit) continue;
            const size_t size = bytes.capacity();
            s.data.swap(bytes);
            unsigned expected = Empty;
            if (s.state.compare_exchange_strong(expected, Ready, std::memory_order_release)) {
                budget -= size;
                ++prepared_;
            } else {
                s.data.swap(bytes);
            }
        }
    }

    // Call under the regular cache lock. A payload is transferred once,
    // avoiding a second allocation and freeing the preload as it is used.
    bool Take(const Location& loc, std::vector<uint8_t>& out) {
        auto* s = Find(loc.payload_off);
        if (!s || !loc.payload_bytes || s->loc.payload_bytes != loc.payload_bytes ||
            s->loc.checksum != loc.checksum ||
            s->state.exchange(Consumed, std::memory_order_acq_rel) != Ready) return false;
        const size_t size = s->data.capacity();
        out = std::move(s->data);
        reclaimed_.fetch_add(size, std::memory_order_release);
        ++used_;
        return true;
    }

    void Remember(const Location& loc) {
        if (observed_ >= kCount || !loc.payload_off || !loc.payload_bytes ||
            loc.payload_bytes > kPayloadLimit) return;
        size_t b = Hash(loc.payload_off);
        while (seen_[b]) {
            if (seen_[b] == loc.payload_off) return;
            b = (b + 1) & kMask;
        }
        seen_[b] = order_[observed_++] = loc.payload_off;
    }

    void Stop() { stop_.store(true, std::memory_order_release); }
    size_t Prepared() const { return prepared_; } // after producer joins
    size_t Used() const { return used_; }
    size_t Observed() const { return observed_; }
    bool Save(const char* path) const {
        if (!observed_ || observed_ < count_ / 2) return false;
        auto* f = std::fopen(path, "wb");
        if (!f) return false;
        const uint64_t h[] = {kMagic, observed_};
        const bool ok = std::fwrite(h, sizeof(h), 1, f) == 1 &&
                        std::fwrite(order_.data(), sizeof(uint64_t), observed_, f) == observed_;
        return std::fclose(f) == 0 && ok;
    }

private:
    enum : unsigned { Empty, Ready, Consumed };
    struct Slot {
        Location loc{};
        std::vector<uint8_t> data;
        std::atomic<unsigned> state{Empty};
        bool compute = false;
    };
    static constexpr uint64_t kMagic = 0x000100065650534dull;
    static constexpr size_t kMask = 2 * kCount - 1;
    static size_t Hash(uint64_t off) {
        return (off * 0x9e3779b97f4a7c15ull) >> (64u - std::bit_width(kMask));
    }
    size_t Bucket(uint64_t off) const {
        size_t b = Hash(off);
        while (lookup_[b] && slots_[lookup_[b] - 1].loc.payload_off != off) b = (b + 1) & kMask;
        return b;
    }
    Slot* Find(uint64_t off) {
        const auto i = lookup_[Bucket(off)];
        return i ? &slots_[i - 1] : nullptr;
    }
    std::array<Slot, kCount> slots_{};
    std::array<uint16_t, kMask + 1> lookup_{};
    std::array<uint64_t, kMask + 1> seen_{};
    std::array<uint64_t, kCount> order_{};
    size_t count_ = 0, observed_ = 0, prepared_ = 0, used_ = 0;
    std::atomic<bool> stop_{false};
    std::atomic<size_t> reclaimed_{0};
};

} // namespace mariachii::shader
