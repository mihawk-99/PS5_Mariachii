// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace mariachii::platform {

// RADV grows ordinary 32-bit shader arenas up to 8 MiB. A compilation can
// borrow a whole run without returning it to the allocator for a racing
// texture upload to take. The kernel still owns each physical allocation.
class ShaderReserve {
public:
    static constexpr size_t kAlignment = 2u << 20;
    static constexpr size_t kArena = 8u << 20;
    static constexpr size_t kCount = 4;
    static constexpr size_t kNone = kCount;

    // Init and shutdown run outside the compiler workers' lifetime.
    template<class Allocate>
    size_t Init(Allocate allocate) {
        size_t count = 0;
        for (auto& run : runs_) {
            int64_t base = -1;
            if (!allocate(base)) break;
            run.base = base;
            run.remaining = kArena;
            run.owner.store(0, std::memory_order_release);
            ++count;
        }
        return count;
    }

    template<class Release>
    void Shutdown(Release release) {
        for (auto& run : runs_) {
            run.owner.store(kClosed, std::memory_order_release);
            if (run.remaining) release(run.base, run.remaining);
            run.remaining = 0;
        }
    }

    size_t Claim(uintptr_t thread) {
        if (!thread || thread == kClosed) return kNone;
        for (size_t i = 0; i < kCount; ++i) {
            uintptr_t idle = 0;
            if (runs_[i].owner.compare_exchange_strong(idle, thread, std::memory_order_acquire))
                return i;
        }
        return kNone;
    }

    // Called only after a compatible allocation failed inside vkCreate*Pipelines.
    // A successful transfer gives RADV sole ownership, including final release.
    bool Transfer(uintptr_t thread, int64_t lo, int64_t hi, size_t bytes, size_t alignment, int64_t* result) {
        if (!thread || thread == kClosed || !result || lo < 0 || hi < lo ||
            !bytes || bytes > kArena || bytes % kAlignment || alignment != kAlignment) return false;
        for (auto& run : runs_) {
            if (run.owner.load(std::memory_order_acquire) != thread) continue;
            if (bytes > run.remaining || run.base < lo || run.base > hi - static_cast<int64_t>(bytes)) continue;
            *result = run.base;
            run.base += static_cast<int64_t>(bytes);
            run.remaining -= bytes;
            return true;
        }
        return false;
    }

    template<class Release>
    void Return(size_t slot, Release release) {
        if (slot == kNone) return;
        auto& run = runs_[slot];
        if (run.remaining == kArena) {
            run.owner.store(0, std::memory_order_release);
        } else {
            run.owner.store(kClosed, std::memory_order_release);
            if (run.remaining) release(run.base, run.remaining);
            run.remaining = 0;
        }
    }

private:
    static constexpr uintptr_t kClosed = UINTPTR_MAX;
    struct Run {
        std::atomic<uintptr_t> owner{kClosed};
        int64_t base = -1;
        size_t remaining = 0;
    };
    Run runs_[kCount]{};
};

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
extern ShaderReserve shader_dm_reserve;
#endif

} // namespace mariachii::platform
