// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/memory_account.h"
#include "platform/shader_reserve.h"
#include "platform/upload_reserve.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/libc.h>
#include <pthread.h>
#endif

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace mariachii::platform {

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
ShaderReserve shader_dm_reserve{};
#endif

const char* MemPoolName(MemPool pool) {
    switch (pool) {
        case MemPool::GuestWarm: return "guest_warm";
        case MemPool::GuestPoolFree: return "guest_free";
        case MemPool::TexSlabsUsed: return "tex_slabs_used";
        case MemPool::TexSlabsFree: return "tex_slabs_free";
        case MemPool::TexDedicated: return "tex_dedicated";
        case MemPool::RtArenasUsed: return "rt_used";
        case MemPool::RtArenasFree: return "rt_free";
        case MemPool::GpuFixedRings: return "gpu_rings";
        case MemPool::GpuSparseChunks: return "gpu_sparse";
        case MemPool::HeapPw: return "heap_pw";
        case MemPool::PackedDm: return "packed_dm";
        case MemPool::JitDirect: return "jit_dm";
        case MemPool::ShaderReserve: return "shader_res";
        case MemPool::VolPool: return "vol_pool";
        case MemPool::DepthDedicated: return "depth_ded";
        case MemPool::FlexPack: return "flex_pack";
        case MemPool::JitReserved: return "jit_reserved";
        case MemPool::JitFlex: return "jit_flex";
        case MemPool::SparseReserved: return "sparse_reserved";
        case MemPool::TexRetired: return "tex_retired";
        case MemPool::Count: break;
    }
    return "unknown";
}

const char* StallWaitKindName(StallWaitKind kind) {
    switch (kind) {
        case StallWaitKind::None: return "idle";
        case StallWaitKind::DmFallbackWait: return "dm_fallback_wait";
        case StallWaitKind::UnitLockSpin: return "guest_unit_lock";
        case StallWaitKind::HostIoWait: return "host_io_wait";
        case StallWaitKind::VkFenceWait: return "vk_fence_wait";
        case StallWaitKind::VkQueueLock: return "vk_queue_lock";
        case StallWaitKind::PipelineCompile: return "pipeline_compile";
        case StallWaitKind::GuestCoreWait: return "guest_core_wait";
        case StallWaitKind::TexCacheWait: return "tex_cache_wait";
    }
    return "unknown_wait";
}

namespace {

constexpr size_t kPoolCount = static_cast<size_t>(MemPool::Count);
constexpr uint64_t kMiB = 1024ull * 1024ull;
constexpr uint64_t kBudgetHoldMs = 50ull;
constexpr uint64_t kPeriodicLogMs = 30'000ull;
constexpr uint32_t kMaxStallSlots = 128u;

struct alignas(64) AlignedPoolCounter {
    std::atomic<uint64_t> bytes{0};
};

AlignedPoolCounter g_pools[kPoolCount]{};

std::atomic<uint64_t> g_dm_total_bytes{0};
std::atomic<uint64_t> g_dm_free_bytes{0};
std::atomic<uint64_t> g_dm_largest_bytes{0};
std::atomic<uint32_t> g_dm_valid{0};
std::atomic<int64_t> g_initial_dm_delta{INT64_MAX};

std::atomic<uint64_t> g_tracked_dm_at_refresh{0};

std::atomic<uint64_t> g_budget_override_bytes{0};
std::atomic<uint32_t> g_env_checked{0};

// Nonblocking cache. Refresh invalidates the revision even during a concurrent copy.
std::atomic_flag g_hold_lock = ATOMIC_FLAG_INIT;
std::atomic<uint64_t> g_budget_revision{0};
uint64_t g_hold_revision = 0;
uint64_t g_hold_frame_id = 0;
uint64_t g_hold_at_ms = 0;
uint64_t g_hold_tracked_dm = 0;
DmBudgetFigures g_hold_figs{};

std::atomic<uint64_t> g_last_periodic_log_ms{0};
std::atomic<uint32_t> g_over_budget_latched{0};

// Stall watchdog globals
std::atomic<uint64_t> g_coarse_ms{0};
std::atomic<uint64_t> g_last_present_ms{0};
std::atomic<uint32_t> g_stall_dumped{0};
std::atomic<uint32_t> g_next_logical_tid{1};
StallSlot g_stall_slots[kMaxStallSlots]{};

void EnsureBudgetEnvChecked() {
    if (g_env_checked.load(std::memory_order_acquire) != 0u) return;
    uint64_t override_bytes = 0;
    if (const char* env = std::getenv("MARIACHII_DM_BUDGET_MIB")) {
        char* endp = nullptr;
        const unsigned long long v = std::strtoull(env, &endp, 10);
        if (endp != env && v >= 512ull && v <= 65536ull) {
            override_bytes = static_cast<uint64_t>(v) * kMiB;
        }
    }
    uint64_t expected = 0;
    if (override_bytes > 0) {
        g_budget_override_bytes.compare_exchange_strong(
            expected, override_bytes, std::memory_order_relaxed);
    }
    g_env_checked.store(1u, std::memory_order_release);
}

uint64_t SumTrackedDmBytes() {
    uint64_t sum = 0;
    for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::FlexPack); ++i) {
        sum += g_pools[i].bytes.load(std::memory_order_relaxed);
    }
    return sum;
}

DmBudgetFigures ComputeFreshBudgetFigures() {
    EnsureBudgetEnvChecked();
    DmBudgetFigures f{};
    const bool have_dm = (g_dm_valid.load(std::memory_order_acquire) != 0u);
    const uint64_t override_b = g_budget_override_bytes.load(std::memory_order_relaxed);

    if (have_dm) {
        const uint64_t total = g_dm_total_bytes.load(std::memory_order_relaxed);
        const uint64_t base_free = g_dm_free_bytes.load(std::memory_order_relaxed);
        const uint64_t largest = g_dm_largest_bytes.load(std::memory_order_relaxed);
        const uint64_t cur_tracked = SumTrackedDmBytes();
        const uint64_t base_tracked = g_tracked_dm_at_refresh.load(std::memory_order_relaxed);
        const int64_t delta = static_cast<int64_t>(cur_tracked) - static_cast<int64_t>(base_tracked);
        const uint64_t base_used = (total > base_free) ? (total - base_free) : 0ull;

        uint64_t est_used = base_used;
        if (delta > 0) {
            const uint64_t add = static_cast<uint64_t>(delta);
            est_used = (base_used + add < total) ? (base_used + add) : total;
        } else if (delta < 0) {
            const uint64_t sub = static_cast<uint64_t>(-delta);
            est_used = (base_used > sub) ? (base_used - sub) : 0ull;
        }
        f.pool_total_bytes = total;
        f.usage_bytes = est_used;
        f.free_bytes = (total > est_used) ? (total - est_used) : 0ull;
        f.largest_free_bytes = (largest <= f.free_bytes) ? largest : f.free_bytes;
        f.valid = (total > 0ull);
    } else {
        // Host / pre-refresh fallback: synthesize from tracked DM pools against override or 8 GiB.
        const uint64_t tracked = SumTrackedDmBytes();
        const uint64_t synthetic_total = (override_b > 0ull) ? override_b : (8192ull * kMiB);
        f.pool_total_bytes = synthetic_total;
        f.usage_bytes = tracked;
        f.free_bytes = (synthetic_total > tracked) ? (synthetic_total - tracked) : 0ull;
        f.largest_free_bytes = f.free_bytes;
        f.valid = true;
    }

    uint64_t eff_pool = f.pool_total_bytes;
    if (override_b > 0ull && override_b < eff_pool) {
        eff_pool = override_b;
    }
    // Match Mariachii's tuned 192 MiB emergency floor and 256 MiB proactive target reserve
    // so steady-state gameplay never triggers premature texture eviction sweeps.
    const uint64_t hard_floor = (eff_pool > 384ull * kMiB) ? (192ull * kMiB) : (eff_pool / 8ull);
    uint64_t target_reserve = (eff_pool > 512ull * kMiB) ? (256ull * kMiB) : (eff_pool / 4ull);
    if (target_reserve > eff_pool / 2ull) target_reserve = eff_pool / 2ull;

    f.budget_bytes = (eff_pool > hard_floor) ? (eff_pool - hard_floor) : eff_pool;
    f.target_bytes = (eff_pool > target_reserve) ? (eff_pool - target_reserve) : eff_pool;
    f.over_target_bytes = (f.usage_bytes > f.target_bytes) ? (f.usage_bytes - f.target_bytes) : 0ull;
    f.over_budget_bytes = (f.usage_bytes > f.budget_bytes) ? (f.usage_bytes - f.budget_bytes) : 0ull;
    return f;
}

void ApplyPlacedDelta(DmBudgetFigures* f, uint64_t placed_extra) {
    if (!f || placed_extra == 0ull) return;
    f->usage_bytes += placed_extra;
    if (f->pool_total_bytes > 0ull && f->usage_bytes > f->pool_total_bytes) {
        f->usage_bytes = f->pool_total_bytes;
    }
    f->free_bytes = (f->pool_total_bytes > f->usage_bytes)
                        ? (f->pool_total_bytes - f->usage_bytes)
                        : 0ull;
    if (f->largest_free_bytes > f->free_bytes) {
        f->largest_free_bytes = f->free_bytes;
    }
    f->over_target_bytes =
        (f->usage_bytes > f->target_bytes) ? (f->usage_bytes - f->target_bytes) : 0ull;
    f->over_budget_bytes =
        (f->usage_bytes > f->budget_bytes) ? (f->usage_bytes - f->budget_bytes) : 0ull;
}

struct ThreadSlotHolder {
    StallSlot* slot = nullptr;
    ~ThreadSlotHolder() {
        if (slot) {
            slot->kind.store(static_cast<uint32_t>(StallWaitKind::None), std::memory_order_release);
            slot->depth.store(0u, std::memory_order_relaxed);
            slot->arg.store(0ull, std::memory_order_relaxed);
            slot->since_ms.store(0ull, std::memory_order_relaxed);
            slot->name[0].store('\0', std::memory_order_relaxed);
            slot->occupied.store(0u, std::memory_order_release);
            slot = nullptr;
        }
    }
};

thread_local ThreadSlotHolder g_tls_slot{};

} // namespace

namespace MemoryAccount {

namespace {

// The PS5 graphics driver rounds size to 16 KiB even when alignment is 64 KiB
// or 2 MiB. One byte per page covers 16 GiB without allocation in fault handlers.
constexpr size_t kDmPage = PS5_KERNEL_PAGE_SIZE;
constexpr size_t kDmPages = (16ull << 30) / kDmPage;
constexpr uint8_t kSites = 64;
struct DirectSite {
    std::atomic<uintptr_t> caller{0};
    std::atomic<uint64_t> pages{0};
};
static_assert(std::atomic<uint8_t>::is_always_lock_free);
std::atomic<uint8_t> g_owner[kDmPages]{};
DirectSite g_direct_sites[kSites]{};
std::atomic<uint64_t> g_direct_live{}, g_direct_peak{}, g_direct_faults{};
std::atomic<uint64_t> g_gpu_pending{};
std::atomic<uint64_t> g_image_queries{}, g_image_fallbacks{}, g_image_query_ns{};
std::atomic<uint64_t> g_image_reclaims{}, g_image_denials{}, g_image_reclaim_ns{};
std::atomic<uint64_t> g_last_image_denial_ns{};

bool ValidExtent(int64_t base, size_t bytes) {
    const bool valid = base >= 0 && bytes && !(base % kDmPage) && !(bytes % kDmPage) &&
                       bytes <= kDmPages * kDmPage && static_cast<uint64_t>(base) <= kDmPages * kDmPage - bytes;
    if (!valid) g_direct_faults.fetch_add(1, std::memory_order_relaxed);
    return valid;
}

void RecordAllocation(int64_t base, size_t bytes, uintptr_t pc) {
    if (!ValidExtent(base, bytes)) return;
    uint8_t key = 1;
    for (; key < kSites; ++key) {
        auto& owner = g_direct_sites[key].caller;
        uintptr_t known = owner.load(std::memory_order_relaxed);
        if (!known && owner.compare_exchange_strong(known, pc, std::memory_order_relaxed)) break;
        if (known == pc) break;
    }
    if (key == kSites) {
        key = 0;
        g_direct_faults.fetch_add(1, std::memory_order_relaxed);
    }
    const size_t first = static_cast<size_t>(base) / kDmPage;
    for (size_t i = 0; i < bytes / kDmPage; ++i) g_owner[first + i].store(key, std::memory_order_relaxed);
    g_direct_sites[key].pages.fetch_add(bytes / kDmPage, std::memory_order_relaxed);
    const uint64_t live = g_direct_live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
    uint64_t peak = g_direct_peak.load(std::memory_order_relaxed);
    while (live > peak && !g_direct_peak.compare_exchange_weak(peak, live, std::memory_order_relaxed)) {}
}

// Snapshot BEFORE release. The kernel can immediately reassign the same pages
// to another thread. Never clear or inspect owner bytes after it returns.
struct ReleaseCharge {
    uint32_t counts[kSites]{};
    uint64_t mask = 0;
    ReleaseCharge(int64_t base, size_t bytes) {
        if (!ValidExtent(base, bytes)) return;
        const size_t first = static_cast<size_t>(base) / kDmPage;
        for (size_t i = 0; i < bytes / kDmPage; ++i) {
            const uint8_t key = g_owner[first + i].load(std::memory_order_relaxed);
            ++counts[key];
            mask |= 1ull << key;
        }
    }
    void Commit() const {
        uint64_t returned = 0;
        for (uint64_t bits = mask; bits; bits &= bits - 1) {
            const int key = __builtin_ctzll(bits);
            auto& pages = g_direct_sites[key].pages;
            uint64_t current = pages.load(std::memory_order_relaxed);
            while (current >= counts[key] &&
                   !pages.compare_exchange_weak(current, current - counts[key], std::memory_order_relaxed)) {}
            if (current >= counts[key]) returned += counts[key];
            else g_direct_faults.fetch_add(1, std::memory_order_relaxed);
        }
        g_direct_live.fetch_sub(returned * kDmPage, std::memory_order_relaxed);
    }
};

} // namespace

DirectStats DirectUsage() {
    return {g_direct_live.load(std::memory_order_relaxed), g_direct_peak.load(std::memory_order_relaxed),
            g_direct_faults.load(std::memory_order_relaxed)};
}

static bool ReadHeadroom(uint64_t& free_bytes, uint64_t* largest_hint, uint64_t pending) {
    const uint64_t start = NowNs();
    const int64_t baseline = g_initial_dm_delta.load(std::memory_order_relaxed);
    const uint64_t total = g_dm_total_bytes.load(std::memory_order_relaxed);
    const DirectStats direct = DirectUsage();
    bool valid = true;
    if (total && baseline >= 0 && static_cast<uint64_t>(baseline) < total && !direct.faults) {
        const uint64_t available = total - static_cast<uint64_t>(baseline);
        free_bytes = available > direct.live_bytes ? available - direct.live_bytes : 0;
        if (largest_hint) {
            const uint64_t largest = g_dm_largest_bytes.load(std::memory_order_relaxed);
            *largest_hint = largest < free_bytes ? largest : free_bytes;
        }
    } else {
        // ps5_memory_query walks every free extent. Keep it off the normal slab
        // miss path, but retain an authoritative fallback before startup or on error.
        g_image_fallbacks.fetch_add(1, std::memory_order_relaxed);
        ps5_memory_stats stats{};
        valid = ps5_memory_query(&stats);
        if (valid) {
            UpdateCachedDmStats(stats.total_bytes, stats.free_bytes, stats.largest_bytes);
            free_bytes = stats.free_bytes;
            if (largest_hint) *largest_hint = stats.largest_bytes;
        }
    }
    if (valid && pending) {
        free_bytes = free_bytes > pending ? free_bytes - pending : 0;
        if (largest_hint && *largest_hint > free_bytes) *largest_hint = free_bytes;
    }
    g_image_queries.fetch_add(1, std::memory_order_relaxed);
    g_image_query_ns.fetch_add(NowNs() - start, std::memory_order_relaxed);
    return valid;
}

bool QueryImageHeadroom(uint64_t& free_bytes, uint64_t* largest_hint) {
    return ReadHeadroom(free_bytes, largest_hint, g_gpu_pending.load(std::memory_order_acquire));
}

GpuRequest::GpuRequest(uint64_t bytes) {
    if (bytes && bytes <= kDmPages * kDmPage) {
        bytes_ = (bytes + kDmPage - 1) & ~(kDmPage - 1);
        before_ = g_gpu_pending.fetch_add(bytes_, std::memory_order_acq_rel);
    }
}

GpuRequest::~GpuRequest() {
    if (bytes_) g_gpu_pending.fetch_sub(bytes_, std::memory_order_release);
}

bool GpuRequest::Leaves(uint64_t reserve) const {
    uint64_t available = 0;
    return bytes_ && ReadHeadroom(available, nullptr, before_) &&
           available >= bytes_ && available - bytes_ >= reserve;
}

void RecordImageReclaim(uint64_t elapsed_ns, bool denied) {
    g_image_reclaims.fetch_add(1, std::memory_order_relaxed);
    g_image_reclaim_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    if (denied) {
        g_image_denials.fetch_add(1, std::memory_order_relaxed);
        g_last_image_denial_ns.store(NowNs(), std::memory_order_release);
    }
}

uint64_t LastImageDenialNs() {
    return g_last_image_denial_ns.load(std::memory_order_acquire);
}

#ifdef MARIACHII_HOST_BUILD
void HostDirectAlloc(int64_t base, size_t bytes, uintptr_t caller) { RecordAllocation(base, bytes, caller); }
void HostDirectFree(int64_t base, size_t bytes) { ReleaseCharge(base, bytes).Commit(); }
#else
extern "C" int32_t __real_sceKernelAllocateDirectMemory(int64_t, int64_t, size_t, size_t, int, int64_t*);
extern "C" int32_t __real_sceKernelReleaseDirectMemory(int64_t, size_t);
extern "C" bool __real_ps5_memory_query(struct ps5_memory_stats* stats);

static UploadReserve upload_reserve;

void InitUploadReserve() {
    if (upload_reserve.Base() >= 0) return;
    int64_t base = -1;
    if (sceKernelAllocateDirectMemory(0, sceKernelGetDirectMemorySize(), UploadReserve::kBytes,
                                     UploadReserve::kAlign, PS5_KERNEL_DIRECT_TYPE_CPU, &base) == 0) {
        if (upload_reserve.Init(base)) return;
        sceKernelReleaseDirectMemory(base, UploadReserve::kBytes);
    }
    Log("memory: window32 upload reserve unavailable");
}

void ShutdownUploadReserve() {
    upload_reserve.Shutdown([](int64_t base, size_t bytes) {
        if (sceKernelReleaseDirectMemory(base, bytes) != 0) Log("memory: upload reserve release failed");
    });
}

// Match the open RADV PS5 winsys entry point without depending on its private
// memory layout. Only retry a failed window allocation. Both attempts go
// through the driver's normal placement checks and cleanup.
struct radv_ps5_memory;
extern "C" bool __real_radv_ps5_memory_alloc(uint64_t, uint64_t, bool, radv_ps5_memory*);
extern "C" bool __wrap_radv_ps5_memory_alloc(uint64_t bytes, uint64_t alignment, bool window32,
                                             radv_ps5_memory* out) {
    if (__real_radv_ps5_memory_alloc(bytes, alignment, window32, out)) return true;
    if (!UploadReserve::Eligible(bytes, alignment, window32)) return false;
    return upload_reserve.Retry((uintptr_t)pthread_self(), bytes, [&] {
        return __real_radv_ps5_memory_alloc(bytes, alignment, window32, out);
    });
}

// libps5platform's recursive ps5_memory_query() aborts (returns false) once free DM splits into
// >64 recursion depth or >8192 syscalls (e.g. after 64 KiB subunit reclamation). Once our startup
// baseline is calibrated with zero tracking faults, __wrap_sceKernel{Allocate,Release}DirectMemory
// tracks exact live DM bytes in O(1), so we answer free_bytes directly and obtain exact
// largest_bytes in ONE sceKernelAvailableDirectMemorySize() syscall (~2 us, never fails).
extern "C" bool __wrap_ps5_memory_query(struct ps5_memory_stats* stats) {
    if (!stats) return false;
    const uint64_t total = g_dm_total_bytes.load(std::memory_order_relaxed);
    const int64_t baseline = g_initial_dm_delta.load(std::memory_order_relaxed);
    const DirectStats direct = DirectUsage();
    auto query_largest_and_flex = [&](uint64_t tot_bytes, uint64_t free_est) {
        std::memset(stats, 0, sizeof(*stats));
        stats->total_bytes = tot_bytes;
        int64_t phys_out = 0;
        size_t largest_out = 0;
        const int32_t rc = sceKernelAvailableDirectMemorySize(
            0, static_cast<int64_t>(tot_bytes), kDmPage, &phys_out, &largest_out);
        const uint64_t largest = (rc == 0) ? static_cast<uint64_t>(largest_out) : 0ull;
        const uint64_t free_b = (free_est >= largest) ? free_est : largest;
        stats->free_bytes = (free_b <= tot_bytes) ? free_b : tot_bytes;
        stats->largest_bytes = (largest <= stats->free_bytes) ? largest : stats->free_bytes;
        size_t flex_out = 0;
        if (sceKernelAvailableFlexibleMemorySize(&flex_out) == 0) {
            stats->flexible_bytes = static_cast<uint64_t>(flex_out);
        }
        stats->free_ranges = (stats->free_bytes == 0u) ? 0u : ((stats->largest_bytes >= stats->free_bytes) ? 1u : 2u);
    };
    if (total > 0u && baseline >= 0 && static_cast<uint64_t>(baseline) < total && !direct.faults) {
        const uint64_t avail = total - static_cast<uint64_t>(baseline);
        const uint64_t free_est = (avail > direct.live_bytes) ? (avail - direct.live_bytes) : 0ull;
        query_largest_and_flex(total, free_est);
        return true;
    }
    if (__real_ps5_memory_query(stats)) return true;
    // Fallback if __real_ps5_memory_query overflows recursion/syscall caps before calibration or after faults.
    const int64_t dm_sz = sceKernelGetDirectMemorySize();
    if (dm_sz <= 0) return false;
    const uint64_t tot = static_cast<uint64_t>(dm_sz);
    const uint64_t base_u = (baseline >= 0 && static_cast<uint64_t>(baseline) < tot)
                                ? static_cast<uint64_t>(baseline)
                                : 0ull;
    const uint64_t avail = tot - base_u;
    const uint64_t free_est = (avail > direct.live_bytes) ? (avail - direct.live_bytes) : 0ull;
    query_largest_and_flex(tot, free_est);
    return true;
}

extern "C" int32_t __wrap_sceKernelAllocateDirectMemory(int64_t lo, int64_t hi, size_t bytes, size_t alignment,
                                                        int type, int64_t* result) {
    const int32_t rc = __real_sceKernelAllocateDirectMemory(lo, hi, bytes, alignment, type, result);
    if (rc == 0 && result) {
        RecordAllocation(*result, bytes, reinterpret_cast<uintptr_t>(__builtin_return_address(0)));
    } else if (rc != 0 && type == PS5_KERNEL_DIRECT_TYPE_CPU) {
        // These pages were charged when reserved. Do not count them twice.
        const auto caller = (uintptr_t)pthread_self();
        if (upload_reserve.Take(caller, lo, hi, bytes, alignment, result)) return 0;
        if (alignment == ShaderReserve::kAlignment &&
            shader_dm_reserve.Transfer(caller, lo, hi, bytes, alignment, result)) return 0;
    }
    return rc;
}

extern "C" int32_t __wrap_sceKernelReleaseDirectMemory(int64_t base, size_t bytes) {
    switch (upload_reserve.Return(base, bytes)) {
        case UploadReserve::Release::Returned: return 0;
        case UploadReserve::Release::Invalid: return -1;
        case UploadReserve::Release::Foreign: break;
    }
    const ReleaseCharge charge(base, bytes);
    const int32_t rc = __real_sceKernelReleaseDirectMemory(base, bytes);
    if (!rc) charge.Commit();
    return rc;
}

// All PCs are relative to a local symbol in the matching unstripped PIE. Emit
// integer page counts so rounding cannot manufacture an unattributed residual.
static void LogDirectSites(uint64_t frame, bool sample_heap) {
    ps5_memory_stats actual{};
    const uint64_t start = NowNs();
    if (!ps5_memory_query(&actual)) return;
    const uint64_t sample_us = (NowNs() - start) / 1000;
    const uintptr_t anchor = reinterpret_cast<uintptr_t>(&__wrap_sceKernelAllocateDirectMemory);
    const auto delta = [anchor](uintptr_t pc) { return static_cast<long long>(pc - anchor); };
    char sites[1400]{};
    size_t pos = 0;
    for (const auto& site : g_direct_sites) {
        const uint64_t pages = site.pages.load(std::memory_order_relaxed);
        if (!pages) continue;
        const uintptr_t caller = site.caller.load(std::memory_order_relaxed);
        const int n = std::snprintf(sites + pos, sizeof(sites) - pos, " %lld=%llu",
                                    caller ? delta(caller) : 0ll, static_cast<unsigned long long>(pages));
        if (n <= 0 || static_cast<size_t>(n) >= sizeof(sites) - pos) return;
        pos += static_cast<size_t>(n);
    }
    const DirectStats stats = DirectUsage();
    auto pages = [](uint64_t bytes) { return static_cast<unsigned long long>(bytes / kDmPage); };
    // The SDK samples locked malloc arenas. A watchdog dump must never wait for them.
    char heap_info[224]{};
    if (sample_heap) {
        struct ps5_heap_stats heap{};
        ps5_heap_stats(&heap);
        unsigned live = 0, cached = 0;
        ps5_thread_stacks(&live, &cached);
        std::snprintf(heap_info, sizeof(heap_info),
                      " heap_va=%llu heap_live=%llu heap_mapped=%llu heap_peak=%llu stack_live=%llu stack_cached=%llu",
                      pages(heap.range_bytes), pages(heap.in_use_bytes), pages(heap.mapped_bytes), pages(heap.peak_bytes),
                      pages(live * PS5_THREAD_STACK_BYTES), pages(cached * PS5_THREAD_STACK_BYTES));
    }
    const int64_t initial = g_initial_dm_delta.load(std::memory_order_relaxed);
    char baseline[48]{};
    if (initial != INT64_MAX)
        std::snprintf(baseline, sizeof(baseline), " initial_delta=%lld", static_cast<long long>(initial / int64_t(kDmPage)));
    Log("dm_sites: frame=%llu unit=16384 total=%llu free=%llu largest=%llu ranges=%u "
        "live=%llu peak=%llu errors=%llu release=%lld%s%s jit_reserved=%llu jit_dm=%llu jit_flex=%llu "
        "sparse_reserved=%llu tex_retired=%llu sites%s",
        static_cast<unsigned long long>(frame), pages(actual.total_bytes), pages(actual.free_bytes),
        pages(actual.largest_bytes), actual.free_ranges, pages(stats.live_bytes), pages(stats.peak_bytes),
        static_cast<unsigned long long>(stats.faults), delta(reinterpret_cast<uintptr_t>(&__wrap_sceKernelReleaseDirectMemory)),
        baseline, heap_info, pages(GetPoolBytes(MemPool::JitReserved)), pages(GetPoolBytes(MemPool::JitDirect)),
        pages(GetPoolBytes(MemPool::JitFlex)), pages(GetPoolBytes(MemPool::SparseReserved)),
        pages(GetPoolBytes(MemPool::TexRetired)), sites);
    auto count = [](const std::atomic<uint64_t>& v) {
        return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
    };
    Log("dm_image: frame=%llu sample_us=%llu cumulative queries=%llu query_us=%llu fallbacks=%llu "
        "reclaims=%llu reclaim_us=%llu denied=%llu",
        static_cast<unsigned long long>(frame), static_cast<unsigned long long>(sample_us),
        count(g_image_queries), count(g_image_query_ns) / 1000, count(g_image_fallbacks),
        count(g_image_reclaims), count(g_image_reclaim_ns) / 1000, count(g_image_denials));
}
#endif

void AddPoolBytes(MemPool pool, int64_t delta_bytes) {
    const uint32_t idx = static_cast<uint32_t>(pool);
    if (idx >= kPoolCount || delta_bytes == 0) return;

    auto& cell = g_pools[idx].bytes;
    if (delta_bytes > 0) {
        cell.fetch_add(static_cast<uint64_t>(delta_bytes), std::memory_order_relaxed);
    } else {
        const uint64_t sub = static_cast<uint64_t>(-delta_bytes);
        uint64_t cur = cell.load(std::memory_order_relaxed);
        for (;;) {
            const uint64_t applied = (cur >= sub) ? sub : cur;
            const uint64_t next = cur - applied;
            if (cell.compare_exchange_weak(cur, next, std::memory_order_relaxed)) {
                break;
            }
        }
    }
}

void SetPoolBytes(MemPool pool, uint64_t bytes) {
    const uint32_t idx = static_cast<uint32_t>(pool);
    if (idx >= kPoolCount) return;
    g_pools[idx].bytes.store(bytes, std::memory_order_relaxed);
}

uint64_t GetPoolBytes(MemPool pool) {
    const uint32_t idx = static_cast<uint32_t>(pool);
    if (idx >= kPoolCount) return 0ull;
    return g_pools[idx].bytes.load(std::memory_order_relaxed);
}

void OnDmStatsRefreshed(uint64_t total_bytes, uint64_t free_bytes, uint64_t largest_bytes) {
    if (!g_dm_valid.load(std::memory_order_relaxed)) {
        int64_t empty = INT64_MAX;
        g_initial_dm_delta.compare_exchange_strong(empty, static_cast<int64_t>(total_bytes - free_bytes) -
            static_cast<int64_t>(DirectUsage().live_bytes), std::memory_order_relaxed);
    }
    g_dm_total_bytes.store(total_bytes, std::memory_order_relaxed);
    g_dm_free_bytes.store(free_bytes, std::memory_order_relaxed);
    g_dm_largest_bytes.store(largest_bytes, std::memory_order_relaxed);
    g_tracked_dm_at_refresh.store(SumTrackedDmBytes(), std::memory_order_relaxed);
    g_dm_valid.store(1u, std::memory_order_release);
    g_budget_revision.fetch_add(1, std::memory_order_release);
}

void SetBudgetOverrideMiB(uint64_t mib) {
    g_budget_override_bytes.store(mib * kMiB, std::memory_order_relaxed);
    g_env_checked.store(1u, std::memory_order_release);
    // Invalidate hold so the next QueryDmBudget picks up the new override immediately.
    g_budget_revision.fetch_add(1, std::memory_order_release);
}

DmBudgetFigures QueryDmBudget(uint64_t frame_id) {
    const uint64_t now_ms = StallWatchdog::CoarseNowMs();

    // A sequence check alone cannot make concurrent plain C++ struct copies safe.
    // On contention skip both cache read and write, without waiting for another thread.
    const bool own_cache = !g_hold_lock.test_and_set(std::memory_order_acquire);
    const uint64_t revision = g_budget_revision.load(std::memory_order_acquire);
    if (own_cache && g_hold_revision == revision && g_hold_figs.valid) {
        const bool same_frame = frame_id && g_hold_frame_id == frame_id;
        const bool within_hold = g_hold_at_ms && now_ms >= g_hold_at_ms &&
                                 now_ms - g_hold_at_ms < kBudgetHoldMs;
        if (same_frame || within_hold) {
            const uint64_t held_tracked = g_hold_tracked_dm;
            DmBudgetFigures snap = g_hold_figs;
            g_hold_lock.clear(std::memory_order_release);
            const uint64_t cur_tracked = SumTrackedDmBytes();
            if (cur_tracked > held_tracked) ApplyPlacedDelta(&snap, cur_tracked - held_tracked);
            return snap;
        }
    }

    const uint64_t fresh_tracked = SumTrackedDmBytes();
    DmBudgetFigures fresh = ComputeFreshBudgetFigures();
    if (own_cache) {
        g_hold_revision = revision;
        g_hold_frame_id = frame_id;
        g_hold_at_ms = now_ms;
        g_hold_tracked_dm = fresh_tracked;
        g_hold_figs = fresh;
        g_hold_lock.clear(std::memory_order_release);
    }

    if (fresh.over_budget_bytes > 0ull) {
        if (g_over_budget_latched.exchange(1u, std::memory_order_acq_rel) == 0u) {
            LogScoreboard("OVER-BUDGET", frame_id);
        }
    } else if (fresh.over_target_bytes == 0ull) {
        g_over_budget_latched.store(0u, std::memory_order_release);
    }
    return fresh;
}

MemoryScoreboardSnapshot Snapshot(uint64_t frame_id) {
    MemoryScoreboardSnapshot s{};
    uint64_t tracked = 0ull;
    for (size_t i = 0; i < kPoolCount; ++i) {
        const uint64_t b = g_pools[i].bytes.load(std::memory_order_relaxed);
        s.pool_bytes[i] = b;
        if (i < static_cast<size_t>(MemPool::FlexPack)) {
            tracked += b;
        }
    }
    s.tracked_dm_bytes = tracked;
    s.budget = ComputeFreshBudgetFigures();
    s.untracked_dm_bytes =
        (s.budget.usage_bytes > tracked) ? (s.budget.usage_bytes - tracked) : 0ull;
    (void)frame_id;
    return s;
}

void LogScoreboard(const char* tag, uint64_t frame_id) {
    const MemoryScoreboardSnapshot s = Snapshot(frame_id);
    auto mib = [](uint64_t b) -> unsigned long long {
        return static_cast<unsigned long long>((b + (kMiB / 2ull)) / kMiB);
    };
    size_t flex_free_bytes = 0u;
    (void)sceKernelAvailableFlexibleMemorySize(&flex_free_bytes);
    const DirectStats dstats = DirectUsage();
    const int64_t init_delta = g_initial_dm_delta.load(std::memory_order_relaxed);
    int64_t sites_delta_mib = 0;
    if (s.budget.valid && init_delta != INT64_MAX) {
        const int64_t sites_used = static_cast<int64_t>(dstats.live_bytes) + init_delta;
        const int64_t diff_bytes = sites_used - static_cast<int64_t>(s.budget.usage_bytes);
        sites_delta_mib = diff_bytes / static_cast<int64_t>(kMiB);
    }
    Log("mem_acct[%s]: dm_used=%llu/%llu MiB (free=%llu largest_free=%llu target=%llu budget=%llu over=%llu MiB sites_delta=%lld MiB) | "
        "guest=%llu(+%llu free) tex_slab=%llu(+%llu free) tex_ded=%llu rt=%llu(+%llu free) "
        "vol=%llu depth_ded=%llu rings=%llu sparse=%llu heap_pw=%llu packed_dm=%llu jit_dm=%llu shader_res=%llu untracked=%llu MiB | "
        "flex_pack=%llu flex_free=%llu MiB",
        tag ? tag : "tick",
        mib(s.budget.usage_bytes), mib(s.budget.pool_total_bytes),
        mib(s.budget.free_bytes), mib(s.budget.largest_free_bytes),
        mib(s.budget.target_bytes), mib(s.budget.budget_bytes),
        mib(s.budget.over_budget_bytes),
        static_cast<long long>(sites_delta_mib),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::GuestWarm)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::GuestPoolFree)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::TexSlabsUsed)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::TexSlabsFree)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::TexDedicated)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::RtArenasUsed)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::RtArenasFree)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::VolPool)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::DepthDedicated)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::GpuFixedRings)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::GpuSparseChunks)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::HeapPw)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::PackedDm)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::JitDirect)]),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::ShaderReserve)]),
        mib(s.untracked_dm_bytes),
        mib(s.pool_bytes[static_cast<size_t>(MemPool::FlexPack)]),
        mib(flex_free_bytes));
#ifndef MARIACHII_HOST_BUILD
    LogDirectSites(frame_id, !tag || std::strcmp(tag, "stall") != 0);
    if (upload_reserve.Granted() || upload_reserve.Misses()) {
        Log("memory: window32 cumulative loan_kib=%llu failed_retries=%llu",
            static_cast<unsigned long long>(upload_reserve.Granted() >> 10),
            static_cast<unsigned long long>(upload_reserve.Misses()));
    }
#endif
}

void MaybeLogPeriodic(uint64_t frame_id) {
    const uint64_t now_ms = StallWatchdog::CoarseNowMs();
    uint64_t prev = g_last_periodic_log_ms.load(std::memory_order_relaxed);
    if (prev == 0ull) {
        g_last_periodic_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed);
        return;
    }
    if (now_ms >= prev + kPeriodicLogMs) {
        if (g_last_periodic_log_ms.compare_exchange_strong(prev, now_ms, std::memory_order_relaxed)) {
            LogScoreboard("30s", frame_id);
        }
    }
}

} // namespace MemoryAccount

namespace StallWatchdog {

void TickCoarseClock(uint64_t now_ms) {
    if (now_ms == 0ull) now_ms = 1ull;
    g_coarse_ms.store(now_ms, std::memory_order_relaxed);
    uint64_t expected = 0ull;
    g_last_present_ms.compare_exchange_strong(expected, now_ms, std::memory_order_relaxed);
}

uint64_t CoarseNowMs() {
    const uint64_t c = g_coarse_ms.load(std::memory_order_relaxed);
    if (c != 0ull) return c;
    return NowNs() / 1'000'000ull;
}

StallSlot* TryGetInitializedThreadSlot() noexcept {
    return g_tls_slot.slot;
}

static void PublishName(StallSlot* slot, const char* name) {
    size_t i = 0;
    for (; i + 1 < StallSlot::kNameBytes && name[i]; ++i)
        slot->name[i].store(name[i], std::memory_order_relaxed);
    slot->name[i].store('\0', std::memory_order_relaxed);
}

StallSlot* GetCurrentThreadSlot() {
    if (g_tls_slot.slot != nullptr) return g_tls_slot.slot;
    for (uint32_t i = 0; i < kMaxStallSlots; ++i) {
        uint32_t expected = 0u;
        if (g_stall_slots[i].occupied.compare_exchange_strong(
                expected, 1u, std::memory_order_acq_rel)) {
            StallSlot* s = &g_stall_slots[i];
            const uint32_t ltid = g_next_logical_tid.fetch_add(1u, std::memory_order_relaxed);
            s->logical_tid.store(ltid, std::memory_order_relaxed);
            s->kind.store(static_cast<uint32_t>(StallWaitKind::None), std::memory_order_relaxed);
            s->depth.store(0u, std::memory_order_relaxed);
            s->arg.store(0ull, std::memory_order_relaxed);
            s->since_ms.store(0ull, std::memory_order_relaxed);
            char name[StallSlot::kNameBytes];
            std::snprintf(name, sizeof(name), "thr-%u", ltid);
            PublishName(s, name);
            g_tls_slot.slot = s;
            return s;
        }
    }
    return nullptr;
}

void SetCurrentThreadName(const char* name) {
    StallSlot* s = GetCurrentThreadSlot();
    if (!s || !name) return;
    PublishName(s, name);
}

void OnFramePresented() {
    g_last_present_ms.store(CoarseNowMs(), std::memory_order_relaxed);
    g_stall_dumped.store(0u, std::memory_order_release);
}

uint32_t ActiveWaitCount() {
    uint32_t n = 0u;
    for (uint32_t i = 0; i < kMaxStallSlots; ++i) {
        if (g_stall_slots[i].occupied.load(std::memory_order_acquire) == 0u) continue;
        if (g_stall_slots[i].kind.load(std::memory_order_acquire) !=
            static_cast<uint32_t>(StallWaitKind::None)) {
            ++n;
        }
    }
    return n;
}

void DumpActiveWaits(const char* reason) {
    const uint64_t now_ms = CoarseNowMs();
    const uint64_t last_p = g_last_present_ms.load(std::memory_order_relaxed);
    const uint64_t since_p = (last_p > 0ull && now_ms >= last_p) ? (now_ms - last_p) : 0ull;
    uint32_t active = 0u;
    Log("stall_watchdog: === DUMP (%s | since_last_present=%llu ms) ===",
        reason ? reason : "manual", static_cast<unsigned long long>(since_p));
    for (uint32_t i = 0; i < kMaxStallSlots; ++i) {
        if (g_stall_slots[i].occupied.load(std::memory_order_acquire) == 0u) continue;
        const uint32_t k = g_stall_slots[i].kind.load(std::memory_order_acquire);
        if (k == static_cast<uint32_t>(StallWaitKind::None)) continue;
        const uint32_t tid = g_stall_slots[i].logical_tid.load(std::memory_order_relaxed);
        const uint64_t arg = g_stall_slots[i].arg.load(std::memory_order_relaxed);
        const uint64_t since = g_stall_slots[i].since_ms.load(std::memory_order_relaxed);
        const uint64_t held = (since > 0ull && now_ms >= since) ? (now_ms - since) : 0ull;
        // Copy before formatting. The owner may rename, exit, or release its slot for reuse.
        char name[StallSlot::kNameBytes]{};
        for (size_t j = 0; j + 1 < sizeof(name); ++j) {
            name[j] = g_stall_slots[i].name[j].load(std::memory_order_relaxed);
            if (!name[j]) break;
        }
        if (tid != g_stall_slots[i].logical_tid.load(std::memory_order_relaxed) ||
            k != g_stall_slots[i].kind.load(std::memory_order_acquire)) continue;
        Log("stall_watchdog:   slot=%u tid=%u name=%s waiting=%s arg=0x%llx held_ms=%llu",
            i, tid, name,
            StallWaitKindName(static_cast<StallWaitKind>(k)),
            static_cast<unsigned long long>(arg),
            static_cast<unsigned long long>(held));
        ++active;
    }
    if (active == 0u) {
        Log("stall_watchdog:   (0 instrumented host threads currently blocked)");
    }
    MemoryAccount::LogScoreboard("stall");
}

bool CheckAndDumpIfStalled(uint64_t threshold_ms) {
    const uint64_t now_ms = CoarseNowMs();
    uint64_t last_p = g_last_present_ms.load(std::memory_order_relaxed);
    if (last_p == 0ull) {
        g_last_present_ms.compare_exchange_strong(last_p, now_ms, std::memory_order_relaxed);
        return false;
    }
    if (now_ms < last_p + threshold_ms) return false;
    if (g_stall_dumped.exchange(1u, std::memory_order_acq_rel) != 0u) return false;
    DumpActiveWaits("present_timeout");
    return true;
}

} // namespace StallWatchdog

} // namespace mariachii::platform
