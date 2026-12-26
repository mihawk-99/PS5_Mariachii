// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace mariachii::gpu {

// Index ranges belong to a sealed guest address space. A dirty-table pair
// cannot certify an entry once we have skipped a frame.
struct IndexBounds {
    uint64_t address, frame, mapping;
    uint32_t count, width;
    uint32_t minimum, maximum;
    uint32_t first, middle, last;

    static uint32_t Hash(uint64_t cpu, uint32_t n, uint32_t bytes) {
        const auto key = (cpu ^ (static_cast<uint64_t>(n) << 32) ^ bytes) * 0x9e3779b97f4a7c15ull;
        return static_cast<uint32_t>(key >> 32);
    }

    bool Matches(uint64_t cpu, uint32_t n, uint32_t bytes) const {
        return address == cpu && count == n && width == bytes;
    }

    template<class Clean>
    bool Check(const uint8_t* data, uint64_t cpu, uint32_t n, uint32_t bytes,
               uint64_t seq, uint64_t epoch, Clean clean) {
        if (bytes == 1) return Resolve<uint8_t>(data, cpu, n, seq, epoch, clean);
        if (bytes == 2) return Resolve<uint16_t>(data, cpu, n, seq, epoch, clean);
        return Resolve<uint32_t>(data, cpu, n, seq, epoch, clean);
    }

    template<class T>
    static uint32_t Read(const uint8_t* data, uint32_t at) {
        T value;
        std::memcpy(&value, data + at * sizeof(T), sizeof(T));
        return value;
    }

    // Keep the boundary probes as an additional check. Only an unbroken
    // history of clean pages (including aliases) permits inter-frame reuse.
    template<class T, class Clean>
    bool Resolve(const uint8_t* data, uint64_t cpu, uint32_t n, uint64_t seq,
                 uint64_t epoch, Clean clean) {
        const auto a = Read<T>(data, 0);
        const auto b = Read<T>(data, n / 2);
        const auto c = Read<T>(data, n - 1);
        if (frame && Matches(cpu, n, sizeof(T)) && mapping == epoch &&
            a == first && b == middle && c == last &&
            (frame == seq || (frame + 1 == seq && clean(cpu, n * sizeof(T))))) {
            frame = seq;
            return true;
        }
        uint32_t lo = UINT32_MAX, hi = 0;
        Scan<T>(data, n, lo, hi);
        *this = {cpu, seq, epoch, n, sizeof(T), lo, hi, a, b, c};
        return false;
    }

    template<class T>
    static void Scan(const uint8_t* data, uint32_t n, uint32_t& lo, uint32_t& hi) {
        uint32_t i = 0;
#ifdef __AVX2__
        if constexpr (sizeof(T) == 2) {
            if (n >= 16u) {
                const __m256i all_ff = _mm256_set1_epi16(-1);
                __m256i vlo = all_ff;
                __m256i vhi = _mm256_setzero_si256();
                for (; i + 16u <= n; i += 16u) {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i * 2u));
                    const __m256i rst = _mm256_cmpeq_epi16(v, all_ff);
                    vlo = _mm256_min_epu16(vlo, v);
                    vhi = _mm256_max_epu16(vhi, _mm256_andnot_si256(rst, v));
                }
                alignas(32) uint16_t lo_lanes[16], hi_lanes[16];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lo_lanes), vlo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(hi_lanes), vhi);
                for (uint32_t k = 0; k < 16u; ++k) {
                    if (lo_lanes[k] != 0xFFFFu && lo_lanes[k] < lo) lo = lo_lanes[k];
                    if (hi_lanes[k] > hi) hi = hi_lanes[k];
                }
            }
        } else if constexpr (sizeof(T) == 4) {
            if (n >= 8u) {
                const __m256i all_ff = _mm256_set1_epi32(-1);
                __m256i vlo = all_ff;
                __m256i vhi = _mm256_setzero_si256();
                for (; i + 8u <= n; i += 8u) {
                    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(data + i * 4u));
                    const __m256i rst = _mm256_cmpeq_epi32(v, all_ff);
                    vlo = _mm256_min_epu32(vlo, v);
                    vhi = _mm256_max_epu32(vhi, _mm256_andnot_si256(rst, v));
                }
                alignas(32) uint32_t lo_lanes[8], hi_lanes[8];
                _mm256_store_si256(reinterpret_cast<__m256i*>(lo_lanes), vlo);
                _mm256_store_si256(reinterpret_cast<__m256i*>(hi_lanes), vhi);
                for (uint32_t k = 0; k < 8u; ++k) {
                    if (lo_lanes[k] != 0xFFFFFFFFu && lo_lanes[k] < lo) lo = lo_lanes[k];
                    if (hi_lanes[k] > hi) hi = hi_lanes[k];
                }
            }
        }
#endif
        for (; i < n; ++i) {
            const auto v = Read<T>(data, i);
            if (sizeof(T) > 1 && v == static_cast<uint32_t>(static_cast<T>(-1))) continue;
            lo = std::min(lo, v);
            hi = std::max(hi, v);
        }
    }

    template<class T, class Translate>
    bool ScanMapped(uint64_t address, uint32_t count, Translate translate) {
        uint32_t lo = UINT32_MAX;
        uint32_t hi = 0;
        uint64_t remaining = static_cast<uint64_t>(count) * sizeof(T);
        if (!count || address > UINT64_MAX - remaining) return false;
        uint8_t partial[sizeof(T)];
        size_t filled = 0;
        while (remaining > 0) {
            uint64_t span = 0;
            const uint8_t* data = translate(address, &span);
            if (!data || span == 0) return false;
            size_t bytes = static_cast<size_t>(std::min(span, remaining));
            address += bytes;
            remaining -= bytes;
            if (filled > 0) {
                const size_t take = std::min(sizeof(T) - filled, bytes);
                std::memcpy(partial + filled, data, take);
                filled += take;
                data += take;
                bytes -= take;
                if (filled < sizeof(T)) continue;
                Scan<T>(partial, 1, lo, hi);
            }
            const auto words = static_cast<uint32_t>(bytes / sizeof(T));
            Scan<T>(data, words, lo, hi);
            filled = bytes % sizeof(T);
            if (filled > 0) std::memcpy(partial, data + words * sizeof(T), filled);
        }
        // A fragmented range cannot be reused under the first CPU mapping's key.
        *this = {};
        minimum = lo;
        maximum = hi;
        return true;
    }
};

// One range per frame, independent of pass, pipeline, and worker assignment.
// The renderer publishes the list before the seal check. Each worker owns
// whole ranges and consumers only read results after the worker join.
struct IndexPlan {
    static constexpr uint32_t kSlots = 16384u;
    static constexpr uint16_t kNone = UINT16_MAX;
    struct alignas(64) Slot {
        IndexBounds bounds;
        uint32_t epoch;
        bool unchanged;
    };
    Slot slots[kSlots]{};
    uint16_t work[kSlots]{};
    uint32_t epoch = 0, count = 0;

    void Begin() {
        if (++epoch == 0) {
            for (auto& s : slots) s.epoch = 0;
            epoch = 1;
        }
        count = 0;
    }

    uint16_t Append(uint64_t address, uint32_t n, uint32_t bytes) {
        const auto start = IndexBounds::Hash(address, n, bytes) >> 18;
        uint16_t free = kNone;
        for (unsigned probe = 0; probe < 12; ++probe) {
            auto id = static_cast<uint16_t>((start + probe) & (kSlots - 1u));
            auto& s = slots[id];
            if (s.bounds.Matches(address, n, bytes)) {
                if (s.epoch == epoch) return id;
                free = id;
                break;
            }
            if (s.epoch != epoch && free == kNone) free = id;
            if (!s.epoch) break;
        }
        if (free == kNone) return kNone;
        auto& s = slots[free];
        if (!s.bounds.Matches(address, n, bytes)) s.bounds = {address, 0, 0, n, bytes, 0, 0, 0, 0, 0};
        s.epoch = epoch;
        s.unchanged = false;
        work[count++] = free;
        return free;
    }

    template<class Clean>
    bool Validate(uint16_t id, const uint8_t* data, uint64_t seq, uint64_t mapping, Clean clean) {
        auto& s = slots[id];
        auto& b = s.bounds;
        const uint32_t lo = b.minimum, hi = b.maximum;
        const bool predicted = b.frame != 0;
        const bool hit = b.Check(data, b.address, b.count, b.width, seq, mapping, clean);
        s.unchanged = predicted && lo == b.minimum && hi == b.maximum;
        return hit;
    }
};

} // namespace mariachii::gpu
