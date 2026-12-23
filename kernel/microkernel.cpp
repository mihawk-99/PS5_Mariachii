// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/microkernel.h"
#include "kernel/cpu_trace.h"
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
#include "kernel/guest_trace.h"
#endif
#include "platform/hot_config.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>

#if !defined(MARIACHII_PUBLIC_BUILD) && defined(MARIACHII_HOST_BUILD)
#include <cstdio>
#endif
#include <cstring>
#include <immintrin.h>
#include <new>
#include <sched.h>
#include <unistd.h>

extern "C" int scePthreadSetprio(pthread_t thread, int prio);

namespace mariachii::kernel {

namespace {

int HorizonToPs5Prio(int32_t /*hprio*/) {
    // PS5 scePthreadSetprio uses strict non-timesharing SCHED_FIFO real-time priorities (256..767).
    // Horizon 0..63 per-core priority preemption is already enforced deterministically by CoreSched
    // (LockCore / YieldPreempted). Keeping all guest threads at one uniform host priority (600, below
    // GPU/WSI 340..384 and above background packers 720..730) prevents real-time starvation of lower-
    // priority guest threads while they hold short emulator/libc locks (ArbBucket, ipc_mtx, malloc).
    return sched::kPrioGuestUniform;
}

void InitPiMutex(pthread_mutex_t* mtx) {
    pthread_mutexattr_t attr;
    pthread_mutexattr_init(&attr);
    pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
    if (pthread_mutex_init(mtx, &attr) != 0) {
        pthread_mutex_init(mtx, nullptr);
    }
    pthread_mutexattr_destroy(&attr);
}

constexpr uint64_t kResultSuccess = 0;
constexpr uint64_t kResultInvalidState = 0xFA01; // Kernel::ResultInvalidState (mod=1, desc=125)
constexpr uint64_t kResultInvalidHandle = 0xE401; // Kernel::ResultInvalidHandle (mod=1, desc=114)
constexpr uint64_t kResultTimedOut = 0xEA01;
constexpr uint64_t kResultCancelled = 0xEC01;    // Kernel::ResultCancelled (mod=1, desc=118)

#ifndef MARIACHII_PUBLIC_BUILD
enum class DevCondClass : uint8_t {
    Unbound = 0,
    Fixed = 1,
    CoreSched = 2,
    ArbBucket = 3,
    MtxBucket = 4,
};

struct CondBindSlot {
    std::atomic<uintptr_t> cv{0};
    std::atomic<uintptr_t> fixed_mtx{0};
    std::atomic<uint64_t> active_packed{0}; // [63:48] = active waiters, [47:0] = bound mutex ptr
    std::atomic<uint8_t> cv_class{0};
};

constexpr size_t kDevCondTableSize = 16384u; // power of 2; covers all kernel CVs with <45% load
constexpr size_t kDevCondTableMask = kDevCondTableSize - 1u;
constexpr uint64_t kDevPtr48Mask = 0x0000FFFFFFFFFFFFull;

CondBindSlot g_dev_cond_table[kDevCondTableSize]{};
std::atomic<uint32_t> g_dev_cond_instances{0u};
std::atomic<uint64_t> g_dev_cond_binding_violations{0u};

size_t HashCondPtr(uintptr_t ptr) {
    uint64_t x = static_cast<uint64_t>(ptr);
    x ^= x >> 33;
    x *= 0xff51afd7ed558ccdull;
    x ^= x >> 33;
    x *= 0xc4ceb9fe1a85ec53ull;
    x ^= x >> 33;
    return static_cast<size_t>(x) & kDevCondTableMask;
}

CondBindSlot* FindOrInsertCondSlot(const pthread_cond_t* cv) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(cv);
    if (key == 0u) return nullptr;
    const size_t start = HashCondPtr(key);
    for (size_t probe = 0u; probe < kDevCondTableSize; ++probe) {
        CondBindSlot& slot = g_dev_cond_table[(start + probe) & kDevCondTableMask];
        uintptr_t cur = slot.cv.load(std::memory_order_acquire);
        if (cur == key) return &slot;
        if (cur == 0u) {
            if (slot.cv.compare_exchange_strong(cur, key, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                return &slot;
            }
            if (cur == key) return &slot;
        }
    }
    return nullptr;
}

CondBindSlot* FindCondSlot(const pthread_cond_t* cv) {
    const uintptr_t key = reinterpret_cast<uintptr_t>(cv);
    if (key == 0u) return nullptr;
    const size_t start = HashCondPtr(key);
    for (size_t probe = 0u; probe < kDevCondTableSize; ++probe) {
        CondBindSlot& slot = g_dev_cond_table[(start + probe) & kDevCondTableMask];
        const uintptr_t cur = slot.cv.load(std::memory_order_acquire);
        if (cur == key) return &slot;
        if (cur == 0u) return nullptr;
    }
    return nullptr;
}

void ClearAllCondSlots() {
    for (size_t i = 0u; i < kDevCondTableSize; ++i) {
        g_dev_cond_table[i].active_packed.store(0ull, std::memory_order_relaxed);
        g_dev_cond_table[i].fixed_mtx.store(0u, std::memory_order_relaxed);
        g_dev_cond_table[i].cv_class.store(0u, std::memory_order_relaxed);
        g_dev_cond_table[i].cv.store(0u, std::memory_order_release);
    }
}

void ReportCondBindingViolation(const char* site, const char* reason,
                                const pthread_cond_t* cv,
                                const pthread_mutex_t* mtx,
                                const pthread_mutex_t* prev_mtx) {
    const uint64_t count =
        g_dev_cond_binding_violations.fetch_add(1u, std::memory_order_relaxed) + 1u;
    if (count <= 32u || (count & 1023u) == 0u) {
        platform::Log("FATAL/INVARIANT [microkernel]: condvar-mutex binding violation at %s (%s): "
                      "cv=%p mtx=%p prev_mtx=%p violations=%llu",
                      site ? site : "?", reason ? reason : "?",
                      static_cast<const void*>(cv), static_cast<const void*>(mtx),
                      static_cast<const void*>(prev_mtx),
                      static_cast<unsigned long long>(count));
    }
#ifdef MARIACHII_HOST_BUILD
    std::fprintf(stderr,
                 "FATAL/INVARIANT [microkernel]: condvar-mutex binding violation at %s (%s): "
                 "cv=%p mtx=%p prev_mtx=%p violations=%llu\n",
                 site ? site : "?", reason ? reason : "?",
                 static_cast<const void*>(cv), static_cast<const void*>(mtx),
                 static_cast<const void*>(prev_mtx),
                 static_cast<unsigned long long>(count));
    std::fflush(stderr);
    __builtin_trap();
#endif
}
#endif // !MARIACHII_PUBLIC_BUILD

} // namespace

#ifdef MARIACHII_PUBLIC_BUILD
#define MARIACHII_COND_WAIT(cv, mtx, site) pthread_cond_wait((cv), (mtx))
#define MARIACHII_COND_TIMEDWAIT(cv, mtx, ts, site) pthread_cond_timedwait((cv), (mtx), (ts))
#define MARIACHII_COND_CLEAR(cv) ((void)0)
#else
#define MARIACHII_COND_WAIT(cv, mtx, site) CondWaitChecked((cv), (mtx), (site))
#define MARIACHII_COND_TIMEDWAIT(cv, mtx, ts, site) CondTimedWaitChecked((cv), (mtx), (ts), (site))
#define MARIACHII_COND_CLEAR(cv) ClearCondMutexBinding((cv))

uint64_t Microkernel::DevCondBindingViolations() {
    return g_dev_cond_binding_violations.load(std::memory_order_relaxed);
}

Microkernel::ScopedCondMutexBinding::~ScopedCondMutexBinding() {
    if (!active || slot == nullptr) return;
    auto* s = static_cast<CondBindSlot*>(slot);
    uint64_t cur = s->active_packed.load(std::memory_order_acquire);
    for (;;) {
        const uint32_t waiters = static_cast<uint32_t>(cur >> 48);
        if (waiters <= 1u) {
            if (s->active_packed.compare_exchange_weak(
                    cur, 0ull, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        } else {
            const uint64_t next =
                (static_cast<uint64_t>(waiters - 1u) << 48) | (cur & kDevPtr48Mask);
            if (s->active_packed.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                break;
            }
        }
    }
}

Microkernel::ScopedCondMutexBinding Microkernel::AssertCondMutexBinding(
    pthread_cond_t* cv, pthread_mutex_t* mtx, const char* site) {
    if (cv == nullptr || mtx == nullptr) {
        ReportCondBindingViolation(site, "null condvar or mutex pointer", cv, mtx, nullptr);
        return ScopedCondMutexBinding{nullptr, false};
    }

    const auto cv_addr = reinterpret_cast<uintptr_t>(cv);
    const auto mtx_addr = reinterpret_cast<uintptr_t>(mtx);

    auto is_core_sched_mtx = [&]() -> bool {
        const auto b = reinterpret_cast<uintptr_t>(&core_sched_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&core_sched_[8]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &core_sched_[(mtx_addr - b) / sizeof(CoreSched)].mtx;
    };
    auto is_arb_bucket_mtx = [&]() -> bool {
        if (buckets_ == nullptr) return false;
        const auto b = reinterpret_cast<uintptr_t>(&buckets_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&buckets_[kArbBuckets]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &buckets_[(mtx_addr - b) / sizeof(ArbBucket)].mtx;
    };
    auto is_mtx_bucket_mtx = [&]() -> bool {
        const auto b = reinterpret_cast<uintptr_t>(&mtx_buckets_[0]);
        const auto e = reinterpret_cast<uintptr_t>(&mtx_buckets_[kSyncBuckets]);
        return mtx_addr >= b && mtx_addr < e &&
               mtx == &mtx_buckets_[(mtx_addr - b) / sizeof(MtxBucket)].mtx;
    };

    // Determine expected wait class and verify immediate ownership invariants.
    DevCondClass expected_class = DevCondClass::Fixed;
    if (cv == &main_sched_cv_) {
        expected_class = DevCondClass::CoreSched;
    } else if (cv == &main_addr_cv_) {
        expected_class = DevCondClass::ArbBucket;
    } else if (cv == &main_mutex_cv_) {
        expected_class = DevCondClass::MtxBucket;
    } else {
        const auto gt_b = reinterpret_cast<uintptr_t>(&guest_threads_[0]);
        const auto gt_e = reinterpret_cast<uintptr_t>(&guest_threads_[kMaxGuestThreads]);
        if (cv_addr >= gt_b && cv_addr < gt_e) {
            const size_t idx = (cv_addr - gt_b) / sizeof(ManagedThread);
            if (cv == &guest_threads_[idx].sched_cv) expected_class = DevCondClass::CoreSched;
            else if (cv == &guest_threads_[idx].addr_cv) expected_class = DevCondClass::ArbBucket;
            else if (cv == &guest_threads_[idx].mutex_cv) expected_class = DevCondClass::MtxBucket;
        }
    }

    if (expected_class == DevCondClass::CoreSched) {
        if (!is_core_sched_mtx()) {
            ReportCondBindingViolation(site, "sched_cv waited with non-CoreSched mutex", cv, mtx, nullptr);
        }
    } else if (expected_class == DevCondClass::ArbBucket) {
        if (!is_arb_bucket_mtx()) {
            ReportCondBindingViolation(site, "addr_cv waited with non-ArbBucket mutex", cv, mtx, nullptr);
        }
    } else if (expected_class == DevCondClass::MtxBucket) {
        if (!is_mtx_bucket_mtx()) {
            ReportCondBindingViolation(site, "mutex_cv waited with non-MtxBucket mutex", cv, mtx, nullptr);
        }
    } else {
        if (cv == &event_cv_ && mtx != &event_mtx_) {
            ReportCondBindingViolation(site, "event_cv_ waited with wrong mutex", cv, mtx, &event_mtx_);
        } else if (cv == &rescue_cv_ && mtx != &rescue_mtx_) {
            ReportCondBindingViolation(site, "rescue_cv_ waited with wrong mutex", cv, mtx, &rescue_mtx_);
        } else if (buckets_ != nullptr) {
            const auto b = reinterpret_cast<uintptr_t>(&buckets_[0]);
            const auto e = reinterpret_cast<uintptr_t>(&buckets_[kArbBuckets]);
            if (cv_addr >= b && cv_addr < e) {
                const size_t idx = (cv_addr - b) / sizeof(ArbBucket);
                if (cv == &buckets_[idx].cv && mtx != &buckets_[idx].mtx) {
                    ReportCondBindingViolation(site, "ArbBucket::cv waited with wrong mutex",
                                               cv, mtx, &buckets_[idx].mtx);
                }
            }
        }
        const auto mb_b = reinterpret_cast<uintptr_t>(&mtx_buckets_[0]);
        const auto mb_e = reinterpret_cast<uintptr_t>(&mtx_buckets_[kSyncBuckets]);
        if (cv_addr >= mb_b && cv_addr < mb_e) {
            const size_t idx = (cv_addr - mb_b) / sizeof(MtxBucket);
            if (cv == &mtx_buckets_[idx].cv && mtx != &mtx_buckets_[idx].mtx) {
                ReportCondBindingViolation(site, "MtxBucket::cv waited with wrong mutex",
                                           cv, mtx, &mtx_buckets_[idx].mtx);
            }
        }
        const auto cb_b = reinterpret_cast<uintptr_t>(&cv_buckets_[0]);
        const auto cb_e = reinterpret_cast<uintptr_t>(&cv_buckets_[kSyncBuckets]);
        if (cv_addr >= cb_b && cv_addr < cb_e) {
            const size_t idx = (cv_addr - cb_b) / sizeof(CvBucket);
            if (cv == &cv_buckets_[idx].cv && mtx != &cv_buckets_[idx].mtx) {
                ReportCondBindingViolation(site, "CvBucket::cv waited with wrong mutex",
                                           cv, mtx, &cv_buckets_[idx].mtx);
            }
        }
    }

    CondBindSlot* slot = FindOrInsertCondSlot(cv);
    if (slot == nullptr) {
        return ScopedCondMutexBinding{nullptr, false};
    }

    uint8_t cur_cls = slot->cv_class.load(std::memory_order_acquire);
    if (cur_cls == 0u) {
        if (slot->cv_class.compare_exchange_strong(cur_cls, static_cast<uint8_t>(expected_class),
                                                   std::memory_order_acq_rel,
                                                   std::memory_order_acquire)) {
            cur_cls = static_cast<uint8_t>(expected_class);
        }
    }
    if (cur_cls != static_cast<uint8_t>(expected_class)) {
        ReportCondBindingViolation(site, "condvar wait-class changed across calls", cv, mtx, nullptr);
    }

    // For fixed-mutex condvars, lock in the exact first mutex permanently until Clear/Shutdown.
    if (expected_class == DevCondClass::Fixed) {
        uintptr_t cur_fixed = slot->fixed_mtx.load(std::memory_order_acquire);
        if (cur_fixed == 0u) {
            if (slot->fixed_mtx.compare_exchange_strong(cur_fixed, mtx_addr,
                                                        std::memory_order_acq_rel,
                                                        std::memory_order_acquire)) {
                cur_fixed = mtx_addr;
            }
        }
        if (cur_fixed != mtx_addr) {
            ReportCondBindingViolation(site, "fixed condvar waited with different mutex",
                                       cv, mtx, reinterpret_cast<const pthread_mutex_t*>(cur_fixed));
        }
    }

    // For ALL condvars (fixed and per-thread private), enforce POSIX dynamic single-mutex
    // binding across any concurrent waiters via lock-free 64-bit packed CAS.
    const uint64_t mtx64 = static_cast<uint64_t>(mtx_addr);
    if ((mtx64 & ~kDevPtr48Mask) == 0ull) {
        uint64_t cur = slot->active_packed.load(std::memory_order_acquire);
        for (;;) {
            const uint32_t waiters = static_cast<uint32_t>(cur >> 48);
            const uint64_t bound48 = cur & kDevPtr48Mask;
            if (waiters == 0u) {
                const uint64_t next = (1ull << 48) | mtx64;
                if (slot->active_packed.compare_exchange_weak(
                        cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                    return ScopedCondMutexBinding{slot, true};
                }
                continue;
            }
            if (bound48 != mtx64) {
                ReportCondBindingViolation(
                    site, "concurrent wait on same condvar with different mutex",
                    cv, mtx,
                    reinterpret_cast<const pthread_mutex_t*>(static_cast<uintptr_t>(bound48)));
                return ScopedCondMutexBinding{nullptr, false};
            }
            if (waiters >= 0xFFFFu) {
                return ScopedCondMutexBinding{nullptr, false};
            }
            const uint64_t next = (static_cast<uint64_t>(waiters + 1u) << 48) | bound48;
            if (slot->active_packed.compare_exchange_weak(
                    cur, next, std::memory_order_acq_rel, std::memory_order_acquire)) {
                return ScopedCondMutexBinding{slot, true};
            }
        }
    }
    return ScopedCondMutexBinding{nullptr, false};
}

void Microkernel::ClearCondMutexBinding(pthread_cond_t* cv) {
    CondBindSlot* slot = FindCondSlot(cv);
    if (slot == nullptr) return;
    const uint64_t active = slot->active_packed.exchange(0ull, std::memory_order_acq_rel);
    if (active != 0ull) {
        ReportCondBindingViolation(
            "ClearCondMutexBinding", "condvar destroyed while waiters still active",
            cv, nullptr,
            reinterpret_cast<const pthread_mutex_t*>(
                static_cast<uintptr_t>(active & kDevPtr48Mask)));
    }
    slot->fixed_mtx.store(0u, std::memory_order_release);
    slot->cv_class.store(0u, std::memory_order_release);
}

int Microkernel::CondWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx, const char* site) {
#ifdef MARIACHII_HOST_BUILD
    const auto guard = AssertCondMutexBinding(cv, mtx, site);
#else
    (void)site;
#endif
    return pthread_cond_wait(cv, mtx);
}

int Microkernel::CondTimedWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx,
                                      const struct timespec* ts, const char* site) {
#ifdef MARIACHII_HOST_BUILD
    const auto guard = AssertCondMutexBinding(cv, mtx, site);
#else
    (void)site;
#endif
    return pthread_cond_timedwait(cv, mtx, ts);
}
#endif // MARIACHII_PUBLIC_BUILD

Microkernel::Microkernel() {
#ifndef MARIACHII_PUBLIC_BUILD
    g_dev_cond_instances.fetch_add(1u, std::memory_order_acq_rel);
#endif
    InitPiMutex(&rescue_mtx_);
    pthread_cond_init(&rescue_cv_, nullptr);
}

Microkernel::~Microkernel() {
    Shutdown();
    MARIACHII_COND_CLEAR(&rescue_cv_);
    pthread_cond_destroy(&rescue_cv_);
    pthread_mutex_destroy(&rescue_mtx_);
#ifndef MARIACHII_PUBLIC_BUILD
    if (g_dev_cond_instances.fetch_sub(1u, std::memory_order_acq_rel) == 1u) {
        ClearAllCondSlots();
    }
#endif
}

bool Microkernel::Init(cpu::A64Jit* jit, uint8_t* fastmem_base, platform::VideoOut* video_out,
                       gpu::Stage1FrontEnd* stage1, gpu::ParallelRecorder* recorder,
                       memory::GuestMemory* guest_mem) {
    if (initialized_) {
        return true;
    }
    jit_ = jit;
    std::memset(rescue_due_, 0, sizeof(rescue_due_));
    fastmem_base_ = fastmem_base;
    recorder_ = recorder;
    guest_mem_ = guest_mem;
    hw_alias_count_ = 0;
    // Allocate 4 rotating 2 MiB (16 KiB-page) dirty tables = 8 MiB total for zero-RFO JIT marking
    bool all_dp_ok = true;
    for (int i = 0; i < 4; ++i) {
        dirty_tables_[i] = static_cast<uint8_t*>(std::calloc(cpu::kDirtyPageEntries, 1));
        if (dirty_tables_[i] == nullptr) all_dp_ok = false;
    }
    dirty_pages_ = dirty_tables_[0];
    active_dirty_idx_.store(0u, std::memory_order_relaxed);
    active_dirty_table_.store(all_dp_ok ? dirty_tables_[0] : nullptr, std::memory_order_release);
    if (jit_ != nullptr && all_dp_ok) {
        jit_->SetDirtyPageTable(dirty_tables_[0]);
        jit_->SetDirtyPageTablePtr(&active_dirty_table_);
    }
    if (jit_ != nullptr) {
        for (uint32_t c = 0u; c < 6u; ++c) {
            jit_->RegisterCorePreemptPtr(c, &core_sched_[c].preempt_req);
        }
        jit_->SetFastSvcCallback(&Microkernel::FastSvcCallback, this);
    }
    heap_mapped_units_ = 0;
    lazy_phys_mapped_units_ = 0;
    thread_tls_first_unit_ = kDefaultThreadTlsFirstUnit;
    phys_first_unit_ = kDefaultPhysFirstUnit;
    phys_next_unit_ = phys_first_unit_;
    lazy_phys_ranges_.clear();
    lazy_phys_free_.clear();
    tls_pool_mapped_ = false;
    tracked_unit_count_ = 0;
    mem_regions_.clear();
    mem_attr_spans_.clear();
    mem_perm_spans_.clear();
    mem_svc80_spans_.clear();
    has_mem_meta_spans_.store(0u, std::memory_order_relaxed);
    mem_regions_.reserve(1024);
    mem_regions_disjoint_ = true;
    for (auto& e : tmem_entries_) e = {};
    for (auto& ev : event_signaled_) ev.store(false, std::memory_order_relaxed);
    std::memset(sync_cancelled_, 0, sizeof(sync_cancelled_));
    event_signaled_[0].store(true, std::memory_order_relaxed); // 0x50000 = appletOE focus event
    stop_requested_.store(false, std::memory_order_release);
    for (auto& t : guest_threads_) t = {};
    for (auto& rec : exited_threads_) {
        rec = {};
    }
    exited_thread_write_idx_ = 0;
    exited_thread_count_ = 0;
    last_stall_dump_sig_ = 0;
    last_stall_dump_ns_ = 0;
    last_stall_dump_suppressed_ = 0;
    buckets_ = new (std::nothrow) ArbBucket[kArbBuckets];
    tracked_unit_vas_ = new (std::nothrow) uint64_t[kTrackedTableSize]{};
    tracked_unit_ids_ = new (std::nothrow) uint32_t[kTrackedTableSize]{};
    phys_free_units_ = new (std::nothrow) uint32_t[kPhysUnitCount];
    phys_free_count_ = 0;
    if (buckets_ == nullptr || tracked_unit_vas_ == nullptr || tracked_unit_ids_ == nullptr ||
        phys_free_units_ == nullptr) {
        delete[] buckets_;
        delete[] tracked_unit_vas_;
        delete[] tracked_unit_ids_;
        delete[] phys_free_units_;
        buckets_ = nullptr;
        tracked_unit_vas_ = nullptr;
        tracked_unit_ids_ = nullptr;
        phys_free_units_ = nullptr;
        return false;
    }
    InitPiMutex(&thread_mtx_);
    InitPiMutex(&exited_log_mtx_);
    InitPiMutex(&mem_mtx_);
    InitPiMutex(&event_mtx_);
    for (auto& cs : core_sched_) InitPiMutex(&cs.mtx);
    pthread_cond_init(&main_sched_cv_, nullptr);
    pthread_cond_init(&main_mutex_cv_, nullptr);
    pthread_cond_init(&main_addr_cv_, nullptr);
    for (auto& gt : guest_threads_) {
        pthread_cond_init(&gt.sched_cv, nullptr);
        pthread_cond_init(&gt.mutex_cv, nullptr);
        pthread_cond_init(&gt.addr_cv, nullptr);
    }
    for (auto& mb : mtx_buckets_) InitPiMutex(&mb.mtx);
    for (auto& cb : cv_buckets_) InitPiMutex(&cb.mtx);
    for (size_t i = 0; i < kArbBuckets; ++i) {
        InitPiMutex(&buckets_[i].mtx);
        pthread_cond_init(&buckets_[i].cv, nullptr);
    }
    ipc_.Init(fastmem_base_, video_out, stage1, recorder, guest_mem_);
    ipc_.SetJit(jit_);
    ipc_.SetMicrokernel(this);
    if (jit_ != nullptr) {
        ipc_.SetJitStatsCallback(
            [](void* ctx, uint64_t* out_compiles, uint32_t* out_reclaims) {
                const auto* j = static_cast<const cpu::A64Jit*>(ctx);
                if (out_compiles != nullptr) *out_compiles = j->GetStats().compiles;
                if (out_reclaims != nullptr) *out_reclaims = j->JitEpoch();
            },
            jit_);
    }
    if (active_dirty_table_.load(std::memory_order_relaxed) != nullptr) {
        ipc_.SetDirtyPageRing(dirty_tables_, &active_dirty_table_, &active_dirty_idx_);
        // Stage1 runs on gpu_thread_ behind guest Present rotation: bind it to frame-aligned dirty_tables_[idx]
        // (advanced by IpcHle::GpuThreadLoop after ExecutePresentOnGpuThread) so Frame F DMA/inline writes mark ring[F].
        if (stage1 != nullptr) stage1->SetDirtyPageTable(dirty_tables_[0], fastmem_base_, dirty_tables_[1], dirty_tables_[3]);
        if (recorder != nullptr) recorder->SetDirtyPageRing(dirty_tables_);
    }
    bound_recorder_ = recorder;
    // Keep A64Jit read-watch detached during live play so guest LDR/LDP paths stay zero-overhead
    // (deadline-aware passive overlap + SsboOscillationGuard handle sync without JIT bloom checks).
    if (jit_ != nullptr) {
        jit_->SetReadWatch(nullptr, nullptr, nullptr);
    }
    if (recorder != nullptr) {
        recorder->SetReadWatcher(nullptr);
    }
    ipc_.SetGuestClock([](void* ctx) -> uint64_t {
        const auto* k = static_cast<Microkernel*>(ctx);
        if (k->jit_ == nullptr) return platform::NowNs();
        const uint64_t ticks = k->jit_->CurrentGuestTick();
        const uint64_t hz = k->jit_->GuestCounterHz();
        if (hz == cpu::A64Jit::kSwitch2CounterHz) {
            return ticks * 32ull; // exact: 1e9 / 31,250,000 = 32 ns per tick
        }
        return static_cast<uint64_t>((static_cast<unsigned __int128>(ticks) * 1'000'000'000ull) / hz);
    }, this);
    ipc_.SetGuestTickClock([](void* ctx) -> uint64_t {
        const auto* k = static_cast<Microkernel*>(ctx);
        if (k->jit_ == nullptr) {
            return static_cast<uint64_t>((static_cast<unsigned __int128>(platform::NowNs()) *
                                          cpu::A64Jit::kSwitch2CounterHz) /
                                         1'000'000'000ull);
        }
        return k->jit_->CurrentGuestTick();
    }, this);
    ipc_.SetEventSignaler([](void* ctx, uint32_t h) {
        auto* self = static_cast<Microkernel*>(ctx);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            pthread_mutex_lock(&self->event_mtx_);
            self->event_signaled_[h - 0x50000u].store(true, std::memory_order_release);
            pthread_cond_broadcast(&self->event_cv_);
            pthread_mutex_unlock(&self->event_mtx_);
        }
    }, this);
    ipc_.SetEventClearer([](void* ctx, uint32_t h) {
        auto* self = static_cast<Microkernel*>(ctx);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            self->event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
        }
    });
    ipc_.SetTmemLookup([](void* ctx, uint32_t h, uint64_t* out_va, uint64_t* out_size) -> bool {
        return static_cast<Microkernel*>(ctx)->LookupTransferMemory(h, out_va, out_size);
    }, this);
    ipc_.SetRoMapper(
        [](void* ctx, uint64_t nro_addr, uint64_t nro_size, uint64_t bss_addr, uint64_t bss_size,
           uint64_t* out_load_addr) -> uint64_t {
            return static_cast<Microkernel*>(ctx)->MapManualLoadModule(nro_addr, nro_size, bss_addr,
                                                                       bss_size, out_load_addr);
        },
        [](void* ctx, uint64_t load_addr) -> uint64_t {
            return static_cast<Microkernel*>(ctx)->UnmapManualLoadModule(load_addr);
        },
        this);
    ipc_.SetCpuMemMetaLookup(
        [](void* ctx, uint64_t cpu_va, uint8_t* out_perm, uint32_t* out_attr, uint32_t* out_svc80) {
            static_cast<const Microkernel*>(ctx)->QueryCpuMemoryMeta(cpu_va, out_perm, out_attr, out_svc80);
        },
        this);
    guest_exited_process_.store(false, std::memory_order_relaxed);
    // Reserve the 1 MiB guest thread TLS pool in StackRegion before any svcMapMemory
    // so ASLR thread stacks never overlap live TLS pages.
    RegisterMemoryRegion(kThreadTlsBaseVa, kMaxGuestThreads * 0x1000ull, 12, 3);
    initialized_ = true;
    return true;
}

bool Microkernel::ConfigureBackingLayout(size_t next_free_unit) {
    if (tls_pool_mapped_ || !lazy_phys_ranges_.empty() || tracked_unit_count_ > 0 ||
        phys_next_unit_ != phys_first_unit_) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | called after backing allocation began");
        return false;
    }
    const size_t tls_u =
        (next_free_unit > kDefaultThreadTlsFirstUnit) ? next_free_unit : kDefaultThreadTlsFirstUnit;
    if (tls_u > kHeapFirstUnit || kThreadTlsUnits > kHeapFirstUnit - tls_u) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | next_free_unit=%zu overflows heap=%zu",
                      next_free_unit, kHeapFirstUnit);
        return false;
    }
    const size_t cand_phys = tls_u + kThreadTlsUnits;
    const size_t phys_u = (cand_phys > kDefaultPhysFirstUnit) ? cand_phys : kDefaultPhysFirstUnit;
    if (phys_u >= kHeapFirstUnit) {
        platform::Log("kernel: ConfigureBackingLayout FAIL | phys_first_unit=%zu reaches heap=%zu",
                      phys_u, kHeapFirstUnit);
        return false;
    }
    thread_tls_first_unit_ = tls_u;
    phys_first_unit_ = phys_u;
    phys_next_unit_ = phys_u;
    if (tls_u != kDefaultThreadTlsFirstUnit || phys_u != kDefaultPhysFirstUnit) {
        platform::Log("kernel: backing layout raised | tls_unit=%zu phys_unit=%zu heap_unit=%zu (phys_avail=%zu MiB)",
                      thread_tls_first_unit_, phys_first_unit_, kHeapFirstUnit,
                      ((kHeapFirstUnit - phys_first_unit_) * memory::kUnitSize) >> 20);
    }
    return true;
}

bool Microkernel::ConfigureHeapOverride(uint64_t bytes) {
    if (guest_mem_ == nullptr || bytes == 0 || bytes > kHeapRegionSize) return false;
    const uint64_t aligned =
        (bytes + memory::kUnitSize - 1ull) & ~(static_cast<uint64_t>(memory::kUnitSize) - 1ull);
    guest_mem_->SetLazyFastmemRange(kHeapBaseVa, aligned, kHeapFirstUnit);
    heap_mapped_units_ = static_cast<size_t>(aligned / memory::kUnitSize);
    return true;
}

bool Microkernel::LookupTransferMemory(uint32_t handle, uint64_t* out_va, uint64_t* out_size) {
    pthread_mutex_lock(&mem_mtx_);
    for (size_t i = 0; i < kMaxTransferMems; ++i) {
        if (tmem_entries_[i].handle == handle) {
            if (out_va) *out_va = tmem_entries_[i].va;
            if (out_size) *out_size = tmem_entries_[i].size;
            pthread_mutex_unlock(&mem_mtx_);
            return true;
        }
    }
    pthread_mutex_unlock(&mem_mtx_);
    return false;
}

uint64_t Microkernel::MapManualLoadModule(uint64_t nro_addr, uint64_t nro_size, uint64_t bss_addr,
                                          uint64_t bss_size, uint64_t* out_load_addr) {
    constexpr uint64_t kRoInvalidAddress = (1025ull << 9) | 22ull;
    constexpr uint64_t kRoInvalidSize = (1026ull << 9) | 22ull;
    constexpr uint64_t kRoInvalidNro = (4ull << 9) | 22ull;
    constexpr uint64_t kRoOutOfAddressSpace = (2ull << 9) | 22ull;
    if (out_load_addr) *out_load_addr = 0;
    if (!fastmem_base_) return kRoOutOfAddressSpace;
    if (nro_addr == 0 || (nro_addr & 0xFFFull) != 0 || (bss_addr & 0xFFFull) != 0) {
        return kRoInvalidAddress;
    }
    if (nro_size < 0x80ull || (nro_size & 0xFFFull) != 0 || (bss_size & 0xFFFull) != 0) {
        return kRoInvalidSize;
    }
    const uint64_t total_size = nro_size + bss_size;
    if (total_size < nro_size || nro_addr + nro_size < nro_addr ||
        nro_addr + nro_size > memory::kFastmemSize) {
        return kRoInvalidSize;
    }
    if (bss_size != 0 && (bss_addr == 0 || bss_addr + bss_size < bss_addr ||
                          bss_addr + bss_size > memory::kFastmemSize)) {
        return kRoInvalidAddress;
    }

    // Parse and validate NRO0 header at nro_addr.
    uint32_t hdr[16]{};
    std::memcpy(hdr, fastmem_base_ + nro_addr, sizeof(hdr));
    const uint32_t magic = hdr[4];     // +0x10 "NRO0"
    const uint32_t hdr_size = hdr[6];  // +0x18
    const uint32_t text_ofs = hdr[8];  // +0x20
    const uint32_t text_sz = hdr[9];   // +0x24
    const uint32_t ro_ofs = hdr[10];   // +0x28
    const uint32_t ro_sz = hdr[11];    // +0x2C
    const uint32_t rw_ofs = hdr[12];   // +0x30
    const uint32_t rw_sz = hdr[13];    // +0x34
    const uint32_t hdr_bss = hdr[14];  // +0x38
    if (magic != 0x304F524Eu || hdr_size != nro_size || hdr_bss != bss_size ||
        (text_sz & 0xFFFu) != 0 || (ro_sz & 0xFFFu) != 0 || (rw_sz & 0xFFFu) != 0 ||
        text_ofs != 0 || text_ofs + text_sz != ro_ofs ||
        ro_ofs + ro_sz != rw_ofs || rw_ofs + rw_sz != nro_size) {
        platform::Log("ldr:ro: MapManualLoadModule reject invalid NRO0 magic=0x%x sz=0x%x/0x%llx bss=0x%x/0x%llx",
                      magic, hdr_size, static_cast<unsigned long long>(nro_size),
                      hdr_bss, static_cast<unsigned long long>(bss_size));
        return kRoInvalidNro;
    }

    const uint64_t unit_sz = memory::kUnitSize;
    const uint64_t alloc_stride = (total_size + unit_sz - 1ull) & ~(unit_sz - 1ull);
    uint64_t load_addr = 0;

    pthread_mutex_lock(&mem_mtx_);
    auto try_find_in = [&](uint64_t range_begin, uint64_t range_end, uint64_t start_va) -> uint64_t {
        uint64_t va = (start_va >= range_begin && start_va < range_end) ? start_va : range_begin;
        va = (va + unit_sz - 1ull) & ~(unit_sz - 1ull);
        while (va + alloc_stride <= range_end && va + alloc_stride > va) {
            if (!HasOverlappingRegionLocked(va, alloc_stride)) return va;
            va += unit_sz;
        }
        return 0;
    };
    load_addr = try_find_in(0x20000000ull, 0x3F000000ull, ro_next_va_);
    if (load_addr == 0) {
        load_addr = try_find_in(0x60000000ull, 0xF0000000ull, ro_next_va_);
    }
    if (load_addr == 0) {
        load_addr = try_find_in(0x20000000ull, 0x3F000000ull, 0x20000000ull);
    }
    if (load_addr == 0) {
        pthread_mutex_unlock(&mem_mtx_);
        platform::Log("ldr:ro: MapManualLoadModule out of address space for 0x%llx bytes",
                      static_cast<unsigned long long>(total_size));
        return kRoOutOfAddressSpace;
    }

    // Reserve section regions atomically under mem_mtx_ matching Horizon CodeStatic/CodeMutable perms.
    bool reg_ok = true;
    if (text_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr, text_sz, 3u, 5u);
    if (ro_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr + text_sz, ro_sz, 3u, 1u);
    const uint64_t mut_sz = static_cast<uint64_t>(rw_sz) + bss_size;
    if (mut_sz > 0) reg_ok = reg_ok && InsertMemoryRegionLocked(load_addr + text_sz + ro_sz, mut_sz, 4u, 3u);
    if (!reg_ok) {
        if (text_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr, text_sz, 3u);
        if (ro_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz, ro_sz, 3u);
        if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz + ro_sz, mut_sz, 4u);
        pthread_mutex_unlock(&mem_mtx_);
        return kRoOutOfAddressSpace;
    }
    ro_next_va_ = load_addr + alloc_stride;
    pthread_mutex_unlock(&mem_mtx_);

    if (guest_mem_ != nullptr && !EnsureFastmemRangeMapped(load_addr, static_cast<size_t>(total_size))) {
        pthread_mutex_lock(&mem_mtx_);
        if (text_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr, text_sz, 3u);
        if (ro_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz, ro_sz, 3u);
        if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(load_addr + text_sz + ro_sz, mut_sz, 4u);
        pthread_mutex_unlock(&mem_mtx_);
        return kRoOutOfAddressSpace;
    }

    std::memcpy(fastmem_base_ + load_addr, fastmem_base_ + nro_addr, static_cast<size_t>(nro_size));
    if (bss_size > 0) {
        std::memcpy(fastmem_base_ + load_addr + nro_size, fastmem_base_ + bss_addr, static_cast<size_t>(bss_size));
    }
    cpu::MarkGuestDirtyPages(ActiveDirtyPages(), load_addr, static_cast<size_t>(total_size));

    pthread_mutex_lock(&mem_mtx_);
    ro_modules_.push_back({load_addr, nro_addr, nro_size, bss_addr, bss_size, text_sz, ro_sz, rw_sz});
    pthread_mutex_unlock(&mem_mtx_);

    if (out_load_addr) *out_load_addr = load_addr;
    platform::Log("ldr:ro: MapManualLoadModule nro=0x%llx(0x%llx) bss=0x%llx(0x%llx) -> load=0x%llx (text=0x%x ro=0x%x rw=0x%x)",
                  static_cast<unsigned long long>(nro_addr), static_cast<unsigned long long>(nro_size),
                  static_cast<unsigned long long>(bss_addr), static_cast<unsigned long long>(bss_size),
                  static_cast<unsigned long long>(load_addr), text_sz, ro_sz, rw_sz);
    return kResultSuccess;
}

uint64_t Microkernel::UnmapManualLoadModule(uint64_t load_addr) {
    constexpr uint64_t kRoInvalidAddress = (1025ull << 9) | 22ull;
    constexpr uint64_t kRoNotLoaded = (8ull << 9) | 22ull;
    if (load_addr == 0 || (load_addr & 0xFFFull) != 0) return kRoInvalidAddress;

    RoModuleMapping mod{};
    bool found = false;
    pthread_mutex_lock(&mem_mtx_);
    for (size_t i = 0; i < ro_modules_.size(); ++i) {
        if (ro_modules_[i].load_addr == load_addr) {
            mod = ro_modules_[i];
            ro_modules_.erase(ro_modules_.begin() + static_cast<ptrdiff_t>(i));
            found = true;
            break;
        }
    }
    if (!found) {
        pthread_mutex_unlock(&mem_mtx_);
        return kRoNotLoaded;
    }
    const uint64_t total_size = mod.nro_size + mod.bss_size;
    if (mod.text_size > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr, mod.text_size, 3u);
    if (mod.ro_size > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr + mod.text_size, mod.ro_size, 3u);
    const uint64_t mut_sz = mod.rw_size + mod.bss_size;
    if (mut_sz > 0) (void)RemoveMemoryRegionRangeLocked(mod.load_addr + mod.text_size + mod.ro_size, mut_sz, 4u);
    if (guest_mem_ != nullptr) {
        ReleaseFastmemRangeLocked(mod.load_addr, static_cast<size_t>(total_size));
    }
    pthread_mutex_unlock(&mem_mtx_);

    platform::Log("ldr:ro: UnmapManualLoadModule load=0x%llx sz=0x%llx",
                  static_cast<unsigned long long>(mod.load_addr),
                  static_cast<unsigned long long>(total_size));
    return kResultSuccess;
}

void Microkernel::RequestStop() {
    pthread_mutex_lock(&event_mtx_);
    stop_requested_.store(true, std::memory_order_release);
    pthread_cond_broadcast(&event_cv_);
    pthread_mutex_unlock(&event_mtx_);
    pthread_mutex_lock(&rescue_mtx_);
    pthread_cond_signal(&rescue_cv_);
    pthread_mutex_unlock(&rescue_mtx_);
    for (uint32_t c = 0u; c < 8u; ++c) {
        auto& cs = core_sched_[c];
        pthread_mutex_lock(&cs.mtx);
        SetCorePreemptLocked(c, true);
        WakeCoreWaitersLocked(cs, /*wake_all=*/true);
        pthread_mutex_unlock(&cs.mtx);
    }
    if (buckets_ != nullptr) {
        for (size_t i = 0; i < kArbBuckets; ++i) {
            pthread_mutex_lock(&buckets_[i].mtx);
            for (auto* w = buckets_[i].head; w; w = w->next) {
                if (w->wake_cv) pthread_cond_signal(w->wake_cv);
            }
            pthread_cond_broadcast(&buckets_[i].cv);
            pthread_mutex_unlock(&buckets_[i].mtx);
        }
    }
    for (auto& cb : cv_buckets_) {
        pthread_mutex_lock(&cb.mtx);
        pthread_cond_broadcast(&cb.cv);
        pthread_mutex_unlock(&cb.mtx);
    }
    for (auto& mb : mtx_buckets_) {
        pthread_mutex_lock(&mb.mtx);
        for (auto* w = mb.head; w; w = w->next) {
            if (w->wake_cv) pthread_cond_signal(w->wake_cv);
        }
        pthread_cond_broadcast(&mb.cv);
        pthread_mutex_unlock(&mb.mtx);
    }
    // All three per-thread CV classes (sched_cv under cs.mtx, addr_cv under b.mtx,
    // mutex_cv under mb.mtx) have now been signaled under their owning mutexes.
    ipc_.SignalStop();
}

void Microkernel::Shutdown() {
    RequestStop();
    for (auto& t : guest_threads_) {
        if (t.used && t.started && !t.joined) {
            JoinThread(t.handle);
            t.joined = true;
        }
    }
    if (jit_ != nullptr) {
        jit_->SetFastSvcCallback(nullptr, nullptr);
    }
    ipc_.Shutdown();
    for (auto& gt : guest_threads_) {
        MARIACHII_COND_CLEAR(&gt.sched_cv);
        MARIACHII_COND_CLEAR(&gt.mutex_cv);
        MARIACHII_COND_CLEAR(&gt.addr_cv);
        pthread_cond_destroy(&gt.sched_cv);
        pthread_cond_destroy(&gt.mutex_cv);
        pthread_cond_destroy(&gt.addr_cv);
    }
    MARIACHII_COND_CLEAR(&main_sched_cv_);
    MARIACHII_COND_CLEAR(&main_mutex_cv_);
    MARIACHII_COND_CLEAR(&main_addr_cv_);
    pthread_cond_destroy(&main_sched_cv_);
    pthread_cond_destroy(&main_mutex_cv_);
    pthread_cond_destroy(&main_addr_cv_);
    if (buckets_ != nullptr) {
        for (size_t i = 0; i < kArbBuckets; ++i) {
            MARIACHII_COND_CLEAR(&buckets_[i].cv);
            pthread_cond_destroy(&buckets_[i].cv);
            pthread_mutex_destroy(&buckets_[i].mtx);
        }
    }
#ifndef MARIACHII_PUBLIC_BUILD
    MARIACHII_COND_CLEAR(&event_cv_);
    for (auto& cs : core_sched_) MARIACHII_COND_CLEAR(&cs.cv);
    for (auto& mb : mtx_buckets_) MARIACHII_COND_CLEAR(&mb.cv);
    for (auto& cb : cv_buckets_) MARIACHII_COND_CLEAR(&cb.cv);
#endif
    delete[] buckets_;
    buckets_ = nullptr;
    delete[] tracked_unit_vas_;
    tracked_unit_vas_ = nullptr;
    delete[] tracked_unit_ids_;
    tracked_unit_ids_ = nullptr;
    delete[] phys_free_units_;
    phys_free_units_ = nullptr;
    phys_free_count_ = 0;
    active_dirty_table_.store(nullptr, std::memory_order_release);
    for (int i = 0; i < 4; ++i) {
        if (dirty_tables_[i] != nullptr) {
            std::free(dirty_tables_[i]);
            dirty_tables_[i] = nullptr;
        }
    }
    dirty_pages_ = nullptr;
    if (bound_recorder_ != nullptr) {
        bound_recorder_->SetReadWatcher(nullptr);
        bound_recorder_ = nullptr;
    }
    if (jit_ != nullptr) {
        jit_->SetReadWatch(nullptr, nullptr, nullptr);
    }
    if (ssbo_read_watcher_) {
        ssbo_read_watcher_->Reset();
    }
    hw_alias_count_ = 0;
    ro_modules_.clear();
    ro_next_va_ = 0x20000000ull;
    mem_regions_.clear();
    mem_attr_spans_.clear();
    mem_perm_spans_.clear();
    mem_svc80_spans_.clear();
    has_mem_meta_spans_.store(0u, std::memory_order_relaxed);
    mem_regions_.shrink_to_fit();
    mem_regions_disjoint_ = true;
    initialized_ = false;
}

namespace {
inline size_t TrackedSlotFor(uint64_t unit_va, size_t mask) {
    return static_cast<size_t>(((unit_va >> 16) * 0x9e3779b97f4a7c15ull) >> 47) & mask;
}
} // namespace

bool Microkernel::EnsureFastmemRangeMappedLocked(uint64_t va, size_t size, bool zero_if_already) {
    if (!guest_mem_ || !tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    const uint64_t end_va = va + size;
    const uint64_t start_u = va & ~(kU - 1);
    const uint64_t end_u = (end_va + kU - 1) & ~(kU - 1);
    constexpr size_t kMask = kTrackedTableSize - 1;
    for (uint64_t cur = start_u; cur < end_u; cur += kU) {
        const uint64_t seg_lo = (va > cur) ? va : cur;
        const uint64_t seg_hi = (end_va < cur + kU) ? end_va : (cur + kU);
        const size_t seg_len = static_cast<size_t>(seg_hi - seg_lo);
        size_t idx = TrackedSlotFor(cur, kMask);
        bool already = false;
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == cur) {
                already = true;
                break;
            }
            idx = (idx + 1) & kMask;
        }
        if (already) {
            if (zero_if_already) {
                std::memset(fastmem_base_ + seg_lo, 0, seg_len);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), seg_lo, seg_len);
            }
            continue;
        }
        // If this 64 KiB unit is already backed by a live lazy range (e.g. a 4 KiB-aligned
        // edge shared with a retained tail of an unmapped SVC 0x2c range), reuse that lazy
        // unit and zero only the newly mapped subrange so live neighbor sub-pages stay intact.
        if (FindLazyAliasSourceLocked(cur, kU, nullptr)) {
            if (!guest_mem_->EnsureFastmemRangeResident(cur, kU)) {
                return false;
            }
            std::memset(fastmem_base_ + seg_lo, 0, seg_len);
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), seg_lo, seg_len);
            continue;
        }
        // Reuse a unit given back by Unmap*, else take a fresh one. Never run past kHeapFirstUnit:
        // those units back the lazy heap, so handing them out here would alias heap memory.
        size_t unit_id;
        if (phys_free_count_ > 0) {
            unit_id = phys_free_units_[--phys_free_count_];
        } else if (phys_next_unit_ < kHeapFirstUnit) {
            unit_id = phys_next_unit_++;
        } else if (!lazy_phys_free_.empty()) {
            auto& back = lazy_phys_free_.back();
            unit_id = back.first_unit + back.count - 1u;
            if (--back.count == 0u) lazy_phys_free_.pop_back();
        } else {
            static std::atomic<bool> logged_full{false};
            if (!logged_full.exchange(true, std::memory_order_relaxed)) {
                const size_t phys_cap = (kHeapFirstUnit > phys_first_unit_) ? (kHeapFirstUnit - phys_first_unit_) : 0u;
                platform::Log("kernel: map FAIL | all %zu phys units in use (%zu MiB), va=0x%llx size=0x%zx",
                              phys_cap, (phys_cap * memory::kUnitSize) >> 20,
                              static_cast<unsigned long long>(va), size);
            }
            return false;
        }
        if (!guest_mem_->EnsureWarm(unit_id) || !guest_mem_->MapFastmemUnit(cur, unit_id)) {
            phys_free_units_[phys_free_count_++] = static_cast<uint32_t>(unit_id); // not mapped anywhere
            return false;
        }
        std::memset(fastmem_base_ + cur, 0, memory::kUnitSize); // fresh and reused units both start zeroed
        cpu::MarkGuestDirtyPages(ActiveDirtyPages(), cur, memory::kUnitSize);
        if (tracked_unit_count_ < kTrackedTableSize - 1024) {
            tracked_unit_vas_[idx] = cur;
            tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id);
            ++tracked_unit_count_;
        }
    }
    return true;
}

bool Microkernel::EnsureFastmemRangeMapped(uint64_t va, size_t size, bool zero_if_already) {
    pthread_mutex_lock(&mem_mtx_);
    const bool ok = EnsureFastmemRangeMappedLocked(va, size, zero_if_already);
    pthread_mutex_unlock(&mem_mtx_);
    return ok;
}

bool Microkernel::FindLazyAliasSourceLocked(uint64_t src, size_t size, size_t* out_first_unit) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if ((src & (kU - 1)) != 0 || (size & (kU - 1)) != 0 || src + size < src) return false;
    const uint64_t heap_bytes = static_cast<uint64_t>(heap_mapped_units_) * kU;
    if (src >= kHeapBaseVa && src + size <= kHeapBaseVa + heap_bytes) {
        if (out_first_unit) {
            *out_first_unit = kHeapFirstUnit + static_cast<size_t>((src - kHeapBaseVa) >> memory::kUnitShift);
        }
        return true;
    }
    for (const auto& r : lazy_phys_ranges_) {
        if (src >= r.va && src + size <= r.va + r.size) {
            if (out_first_unit) {
                *out_first_unit = r.first_unit + static_cast<size_t>((src - r.va) >> memory::kUnitShift);
            }
            return true;
        }
    }
    return false;
}

bool Microkernel::FindAliasSourceUnitLocked(uint64_t unit_va, size_t* out_unit_id) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if ((unit_va & (kU - 1)) != 0 || unit_va + kU < unit_va) return false;
    const uint64_t heap_bytes = static_cast<uint64_t>(heap_mapped_units_) * kU;
    if (unit_va >= kHeapBaseVa && unit_va + kU <= kHeapBaseVa + heap_bytes) {
        if (out_unit_id) {
            *out_unit_id = kHeapFirstUnit + static_cast<size_t>((unit_va - kHeapBaseVa) >> memory::kUnitShift);
        }
        return true;
    }
    for (const auto& r : lazy_phys_ranges_) {
        if (unit_va >= r.va && unit_va + kU <= r.va + r.size) {
            if (out_unit_id) {
                *out_unit_id = r.first_unit + static_cast<size_t>((unit_va - r.va) >> memory::kUnitShift);
            }
            return true;
        }
    }
    if (tracked_unit_vas_ != nullptr) {
        constexpr size_t kMask = kTrackedTableSize - 1;
        size_t idx = TrackedSlotFor(unit_va, kMask);
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == unit_va) {
                if (out_unit_id) {
                    *out_unit_id = static_cast<size_t>(tracked_unit_ids_[idx] & ~kTrackedAliasBit);
                }
                return true;
            }
            idx = (idx + 1) & kMask;
        }
    }
    return false;
}

bool Microkernel::CanAliasRangeLocked(uint64_t src, size_t size) const {
    constexpr uint64_t kU = memory::kUnitSize;
    if (size == 0 || (src & (kU - 1)) != 0 || (size & (kU - 1)) != 0 || src + size < src) return false;
    if (FindLazyAliasSourceLocked(src, size, nullptr)) return true;
    for (uint64_t off = 0; off < size; off += kU) {
        if (!FindAliasSourceUnitLocked(src + off, nullptr)) return false;
    }
    return true;
}

bool Microkernel::MapLazyPhysicalRangeLocked(uint64_t va, size_t size, bool* out_slots_full,
                                             bool* out_limit_reached) {
    if (out_slots_full) *out_slots_full = false;
    if (out_limit_reached) *out_limit_reached = false;
    if (!guest_mem_ || va == 0 || size == 0 || va + size < va || va + size > memory::kFastmemSize) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    if ((va & (kU - 1)) != 0 || (size & (kU - 1)) != 0) return false;
    const size_t num_units = size >> memory::kUnitShift;
    if (HasOverlappingRegionLocked(va, size)) {
        return false;
    }
    // Never create an overlapping lazy range if a prior partial 4 KiB unmap kept a neighbor unit in lazy_phys_ranges_.
    for (const auto& r : lazy_phys_ranges_) {
        if (va < r.va + r.size && va + size > r.va) {
            return false;
        }
    }
    if (tracked_unit_count_ > 0 && num_units <= 4096u) {
        ReleaseFastmemRangeLocked(va, size);
    }
    size_t coalesce_idx = SIZE_MAX;
    size_t first_unit = 0;
    bool from_free = false;
    size_t free_idx = 0;
    // Prefer forward-coalescing onto an existing lazy range whose backing units extend contiguously,
    // so contiguous small-chunk svcMapPhysicalMemory loops stay in 1 lazy slot with 0 eager DM.
    for (size_t i = 0; i < lazy_phys_ranges_.size(); ++i) {
        const auto& r = lazy_phys_ranges_[i];
        if (r.va + r.size != va) continue;
        const size_t tail_unit = r.first_unit + static_cast<size_t>(r.size >> memory::kUnitShift);
        if (tail_unit == phys_next_unit_ && phys_next_unit_ + num_units <= kHeapFirstUnit) {
            coalesce_idx = i;
            first_unit = tail_unit;
            break;
        }
        for (size_t fi = 0; fi < lazy_phys_free_.size(); ++fi) {
            if (lazy_phys_free_[fi].first_unit == tail_unit && lazy_phys_free_[fi].count >= num_units) {
                coalesce_idx = i;
                first_unit = tail_unit;
                from_free = true;
                free_idx = fi;
                break;
            }
        }
        if (coalesce_idx != SIZE_MAX) break;
    }
    if (coalesce_idx == SIZE_MAX) {
        for (size_t i = 0; i < lazy_phys_free_.size(); ++i) {
            if (lazy_phys_free_[i].count >= num_units) {
                first_unit = lazy_phys_free_[i].first_unit;
                from_free = true;
                free_idx = i;
                break;
            }
        }
        if (!from_free) {
            if (phys_next_unit_ + num_units > kHeapFirstUnit) {
                if (out_limit_reached) *out_limit_reached = true;
                platform::Log("kernel: MapPhysicalMemory lazy FAIL | out of backing units (req=%zu avail=%zu) va=0x%llx sz=%.1f MiB",
                              num_units, (phys_next_unit_ < kHeapFirstUnit) ? (kHeapFirstUnit - phys_next_unit_) : 0u,
                              static_cast<unsigned long long>(va), static_cast<double>(size) / (1024.0 * 1024.0));
                return false;
            }
            first_unit = phys_next_unit_;
        }
    }
    if (!guest_mem_->AddLazyFastmemRange(va, size, first_unit)) {
        if (out_slots_full) *out_slots_full = true;
        platform::Log("kernel: MapPhysicalMemory lazy FAIL | AddLazyFastmemRange slots full va=0x%llx sz=%.1f MiB",
                      static_cast<unsigned long long>(va), static_cast<double>(size) / (1024.0 * 1024.0));
        return false;
    }
    if (!InsertMemoryRegionLocked(va, size, 5, 3)) {
        (void)guest_mem_->RemoveLazyFastmemSubrange(va, size);
        return false;
    }
    if (from_free) {
        if (lazy_phys_free_[free_idx].count == num_units) {
            lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(free_idx));
        } else {
            lazy_phys_free_[free_idx].first_unit += num_units;
            lazy_phys_free_[free_idx].count -= num_units;
        }
    } else {
        phys_next_unit_ += num_units;
    }
    uint64_t log_base = va;
    uint64_t log_size = size;
    bool should_log = true;
    if (coalesce_idx != SIZE_MAX) {
        const uint64_t prev_sz = lazy_phys_ranges_[coalesce_idx].size;
        lazy_phys_ranges_[coalesce_idx].size += size;
        log_base = lazy_phys_ranges_[coalesce_idx].va;
        log_size = lazy_phys_ranges_[coalesce_idx].size;
        // Log coalesced growth only on 512 MiB milestones to avoid spamming tight 1 MiB mapping loops.
        should_log = (prev_sz >> 29) != (log_size >> 29);
    } else {
        lazy_phys_ranges_.push_back({va, size, first_unit});
    }
    lazy_phys_mapped_units_ += num_units;
    if (should_log) {
        platform::Log("kernel: MapPhysicalMemory(%.1f MiB) -> 0x%llx (lazy touch-on-demand, units=[%zu..%zu)%s)",
                      static_cast<double>(log_size) / (1024.0 * 1024.0),
                      static_cast<unsigned long long>(log_base),
                      (coalesce_idx != SIZE_MAX) ? (first_unit + num_units - static_cast<size_t>(log_size >> memory::kUnitShift)) : first_unit,
                      first_unit + num_units,
                      (coalesce_idx != SIZE_MAX) ? " coalesced" : "");
    }
    return true;
}

bool Microkernel::MapLazyPhysicalRange(uint64_t va, size_t size, bool* out_slots_full,
                                       bool* out_limit_reached) {
    pthread_mutex_lock(&mem_mtx_);
    const bool ok = MapLazyPhysicalRangeLocked(va, size, out_slots_full, out_limit_reached);
    pthread_mutex_unlock(&mem_mtx_);
    return ok;
}

bool Microkernel::UnmapLazyPhysicalRangeLocked(uint64_t va, size_t size) {
    if (!guest_mem_ || va == 0 || size == 0 || va + size < va) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    const uint64_t unmap_end = va + size;
    bool unmapped_any = false;
    // Collect maximal 64 KiB runs inside each overlapping lazy range that have NO remaining
    // live mem_regions_ overlap (guaranteeing mem_regions_ and lazy_ranges_ never diverge).
    struct FreeSub {
        uint64_t sub_va = 0;
        uint64_t sub_end = 0;
    };
    std::vector<FreeSub> subs;
    for (size_t i = 0; i < lazy_phys_ranges_.size(); ) {
        const LazyPhysRange r = lazy_phys_ranges_[i];
        const uint64_t rend = r.va + r.size;
        if (unmap_end <= r.va || va >= rend) {
            ++i;
            continue;
        }
        const uint64_t scan_lo = std::max(r.va, va & ~(kU - 1));
        const uint64_t scan_hi = std::min(rend, (unmap_end + kU - 1) & ~(kU - 1));
        subs.clear();
        uint64_t run_lo = 0;
        for (uint64_t u = scan_lo; u < scan_hi; u += kU) {
            if (!HasOverlappingRegionLocked(u, kU)) {
                if (run_lo == 0) run_lo = u;
            } else if (run_lo != 0) {
                subs.push_back({run_lo, u});
                run_lo = 0;
            }
        }
        if (run_lo != 0) {
            subs.push_back({run_lo, scan_hi});
        }
        if (subs.empty()) {
            ++i;
            continue;
        }
        // Apply subrange removals to this lazy range from right to left so r.va stays valid
        // for earlier splits, or rebuild surviving fragments cleanly.
        bool any_removed = false;
        std::vector<LazyPhysRange> kept;
        uint64_t cur_va = r.va;
        size_t cur_unit = r.first_unit;
        for (const auto& s : subs) {
            const uint64_t sub_sz = s.sub_end - s.sub_va;
            size_t rel_first = 0;
            size_t rel_count = 0;
            if (!guest_mem_->RemoveLazyFastmemSubrange(s.sub_va, sub_sz, &rel_first, &rel_count)) {
                continue;
            }
            any_removed = true;
            unmapped_any = true;
            if (s.sub_va > cur_va) {
                kept.push_back({cur_va, s.sub_va - cur_va, cur_unit});
            }
            cur_va = s.sub_end;
            cur_unit = r.first_unit + static_cast<size_t>((cur_va - r.va) >> memory::kUnitShift);
            if (rel_count <= lazy_phys_mapped_units_) {
                lazy_phys_mapped_units_ -= rel_count;
            } else {
                lazy_phys_mapped_units_ = 0;
            }
            if (rel_count > 0) {
                // Insert sorted & coalesce adjacent freed backing spans.
                size_t pos = 0;
                while (pos < lazy_phys_free_.size() && lazy_phys_free_[pos].first_unit < rel_first) ++pos;
                lazy_phys_free_.insert(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos), {rel_first, rel_count});
                if (pos + 1 < lazy_phys_free_.size() &&
                    lazy_phys_free_[pos].first_unit + lazy_phys_free_[pos].count == lazy_phys_free_[pos + 1].first_unit) {
                    lazy_phys_free_[pos].count += lazy_phys_free_[pos + 1].count;
                    lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos + 1));
                }
                if (pos > 0 &&
                    lazy_phys_free_[pos - 1].first_unit + lazy_phys_free_[pos - 1].count == lazy_phys_free_[pos].first_unit) {
                    lazy_phys_free_[pos - 1].count += lazy_phys_free_[pos].count;
                    lazy_phys_free_.erase(lazy_phys_free_.begin() + static_cast<ptrdiff_t>(pos));
                }
                while (!lazy_phys_free_.empty() &&
                       lazy_phys_free_.back().first_unit + lazy_phys_free_.back().count == phys_next_unit_) {
                    phys_next_unit_ = lazy_phys_free_.back().first_unit;
                    lazy_phys_free_.pop_back();
                }
            }
        }
        if (!any_removed) {
            ++i;
            continue;
        }
        if (cur_va < rend) {
            kept.push_back({cur_va, rend - cur_va, cur_unit});
        }
        if (kept.empty()) {
            lazy_phys_ranges_.erase(lazy_phys_ranges_.begin() + static_cast<ptrdiff_t>(i));
        } else {
            lazy_phys_ranges_[i] = kept[0];
            for (size_t k = 1; k < kept.size(); ++k) {
                lazy_phys_ranges_.push_back(kept[k]);
            }
            ++i;
        }
    }
    return unmapped_any;
}

bool Microkernel::AliasHeapRangeToFastmem(uint64_t dst, uint64_t src, size_t size) {
    if (!guest_mem_ || !tracked_unit_vas_ || dst == 0 || src == 0 || size == 0) return false;
    constexpr uint64_t kU = memory::kUnitSize;
    if ((dst & (kU - 1)) != 0 || (src & (kU - 1)) != 0 || (size & (kU - 1)) != 0) return false;
    pthread_mutex_lock(&mem_mtx_);
    size_t src_first_unit = 0;
    const bool contiguous_lazy = FindLazyAliasSourceLocked(src, size, &src_first_unit);
    if (!contiguous_lazy && !CanAliasRangeLocked(src, size)) {
        pthread_mutex_unlock(&mem_mtx_);
        return false;
    }
    constexpr size_t kMask = kTrackedTableSize - 1;
    uint64_t mapped_off = 0;
    for (uint64_t off = 0; off < size; off += kU) {
        const uint64_t cur_dst = dst + off;
        const uint64_t cur_src = src + off;
        size_t unit_id = 0;
        if (contiguous_lazy) {
            unit_id = src_first_unit + static_cast<size_t>(off >> memory::kUnitShift);
        } else if (!FindAliasSourceUnitLocked(cur_src, &unit_id)) {
            pthread_mutex_unlock(&mem_mtx_);
            return false;
        }
        if (!guest_mem_->PinAndAliasUnit(unit_id, cur_src, cur_dst)) {
            if (mapped_off > 0) {
                // Roll back units already pinned and mapped by this call before failing.
                (void)guest_mem_->ReserveFastmemRange(dst, static_cast<size_t>(mapped_off));
                for (uint64_t roff = 0; roff < mapped_off; roff += kU) {
                    const uint64_t rdst = dst + roff;
                    size_t ridx = TrackedSlotFor(rdst, kMask);
                    while (tracked_unit_vas_[ridx] != 0 && tracked_unit_vas_[ridx] != rdst) {
                        ridx = (ridx + 1) & kMask;
                    }
                    if (tracked_unit_vas_[ridx] == rdst) {
                        const uint32_t raw_ruid = tracked_unit_ids_[ridx];
                        if ((raw_ruid & kTrackedAliasBit) != 0u) guest_mem_->UnpinUnit(raw_ruid & ~kTrackedAliasBit);
                        size_t hole = ridx;
                        size_t j = ridx;
                        for (;;) {
                            j = (j + 1) & kMask;
                            if (tracked_unit_vas_[j] == 0) break;
                            const size_t home = TrackedSlotFor(tracked_unit_vas_[j], kMask);
                            const bool stays = (hole <= j) ? (hole < home && home <= j) : (hole < home || home <= j);
                            if (!stays) {
                                tracked_unit_vas_[hole] = tracked_unit_vas_[j];
                                tracked_unit_ids_[hole] = tracked_unit_ids_[j];
                                hole = j;
                            }
                        }
                        tracked_unit_vas_[hole] = 0;
                        tracked_unit_ids_[hole] = 0;
                        --tracked_unit_count_;
                    }
                }
            }
            pthread_mutex_unlock(&mem_mtx_);
            return false;
        }
        size_t idx = TrackedSlotFor(cur_dst, kMask);
        bool exists = false;
        while (tracked_unit_vas_[idx] != 0) {
            if (tracked_unit_vas_[idx] == cur_dst) {
                const uint32_t old_raw = tracked_unit_ids_[idx];
                tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id) | kTrackedAliasBit;
                if ((old_raw & kTrackedAliasBit) != 0u) {
                    guest_mem_->UnpinUnit(old_raw & ~kTrackedAliasBit);
                } else if (old_raw >= phys_first_unit_ && old_raw < kHeapFirstUnit && phys_free_count_ < kPhysUnitCount) {
                    phys_free_units_[phys_free_count_++] = old_raw;
                }
                exists = true;
                break;
            }
            idx = (idx + 1) & kMask;
        }
        if (!exists && tracked_unit_count_ < kTrackedTableSize - 1024) {
            tracked_unit_vas_[idx] = cur_dst;
            tracked_unit_ids_[idx] = static_cast<uint32_t>(unit_id) | kTrackedAliasBit;
            ++tracked_unit_count_;
        }
        mapped_off += kU;
    }
    pthread_mutex_unlock(&mem_mtx_);
    return true;
}

bool Microkernel::IsHeapAliasedVa(uint64_t va) {
    if (!tracked_unit_vas_ || va == 0) return false;
    const uint64_t u_va = va & ~(static_cast<uint64_t>(memory::kUnitSize) - 1);
    pthread_mutex_lock(&mem_mtx_);
    constexpr size_t kMask = kTrackedTableSize - 1;
    size_t idx = TrackedSlotFor(u_va, kMask);
    bool aliased = false;
    while (tracked_unit_vas_[idx] != 0) {
        if (tracked_unit_vas_[idx] == u_va) {
            aliased = ((tracked_unit_ids_[idx] & kTrackedAliasBit) != 0u);
            break;
        }
        idx = (idx + 1) & kMask;
    }
    pthread_mutex_unlock(&mem_mtx_);
    return aliased;
}

bool Microkernel::HasOverlappingRegionLocked(uint64_t va, uint64_t size) const {
    if (size == 0 || mem_regions_.empty()) return false;
    const uint64_t end = va + size;
    if (end < va) return true;
    size_t lo = 0;
    size_t hi = mem_regions_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (mem_regions_[mid].base < end) lo = mid + 1;
        else hi = mid;
    }
    if (lo == 0) return false;
    if (mem_regions_disjoint_) {
        const auto& r = mem_regions_[lo - 1];
        return r.base + r.size > va;
    }
    for (size_t i = lo; i > 0; --i) {
        const auto& r = mem_regions_[i - 1];
        if (r.base + r.size > va) return true;
    }
    return false;
}

bool Microkernel::IsRangeCoveredByTypeLocked(uint64_t va, uint64_t size, uint32_t expected_type) const {
    if (size == 0 || va + size < va || mem_regions_.empty()) return false;
    uint64_t cursor = va;
    const uint64_t end = va + size;
    size_t start_idx = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        start_idx = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    for (size_t i = start_idx; i < mem_regions_.size() && cursor < end; ++i) {
        const auto& r = mem_regions_[i];
        if (r.base + r.size <= cursor) continue;
        if (r.base > cursor) return false;
        if (r.type != expected_type) return false;
        const uint64_t r_end = r.base + r.size;
        cursor = (r_end < end) ? r_end : end;
    }
    return cursor == end;
}

bool Microkernel::RemoveMemoryRegionRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type) {
    if (!IsRangeCoveredByTypeLocked(va, size, expected_type)) return false;
    const uint64_t end = va + size;
    size_t i = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        i = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    size_t erase_first = mem_regions_.size();
    size_t erase_last = mem_regions_.size();
    while (i < mem_regions_.size()) {
        auto& r = mem_regions_[i];
        if (r.base >= end) break;
        const uint64_t r_end = r.base + r.size;
        if (r_end <= va) {
            ++i;
            continue;
        }
        if (va <= r.base && end >= r_end) {
            if (erase_first == mem_regions_.size()) erase_first = i;
            erase_last = i + 1;
            ++i;
        } else if (va <= r.base && end < r_end) {
            r.base = end;
            r.size = r_end - end;
            break;
        } else if (va > r.base && end >= r_end) {
            r.size = va - r.base;
            ++i;
        } else {
            // Split interior unmap into [r.base, va) and [end, r_end).
            if (mem_regions_.size() >= kMaxMemRegions) return false;
            const GuestMemoryRegion right{end, r_end - end, r.type, r.perm};
            r.size = va - r.base;
            mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(i + 1), right);
            break;
        }
    }
    if (erase_first < erase_last) {
        mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(erase_first),
                           mem_regions_.begin() + static_cast<ptrdiff_t>(erase_last));
    }
    if (!mem_attr_spans_.empty()) UpdateSpanLocked(mem_attr_spans_, va, size, UINT32_MAX, 0);
    if (!mem_perm_spans_.empty()) UpdateSpanLocked(mem_perm_spans_, va, size, UINT32_MAX, 0);
    if (!mem_svc80_spans_.empty()) UpdateSpanLocked(mem_svc80_spans_, va, size, UINT32_MAX, 0);
    return true;
}

bool Microkernel::RemoveMemoryRegionsOfTypeInRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type) {
    if (size == 0 || va + size < va || mem_regions_.empty()) return false;
    const uint64_t end = va + size;
    size_t i = 0;
    if (mem_regions_disjoint_) {
        size_t lo = 0;
        size_t hi = mem_regions_.size();
        while (lo < hi) {
            const size_t mid = lo + (hi - lo) / 2;
            if (mem_regions_[mid].base <= va) lo = mid + 1;
            else hi = mid;
        }
        i = (lo > 0 && mem_regions_[lo - 1].base + mem_regions_[lo - 1].size > va) ? (lo - 1) : lo;
    }
    bool removed_any = false;
    while (i < mem_regions_.size()) {
        auto& r = mem_regions_[i];
        if (r.base >= end) break;
        const uint64_t r_end = r.base + r.size;
        if (r_end <= va || r.type != expected_type) {
            ++i;
            continue;
        }
        const uint64_t cut_lo = (va > r.base) ? va : r.base;
        const uint64_t cut_hi = (end < r_end) ? end : r_end;
        removed_any = true;
        if (cut_lo <= r.base && cut_hi >= r_end) {
            mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(i));
        } else if (cut_lo <= r.base && cut_hi < r_end) {
            r.base = cut_hi;
            r.size = r_end - cut_hi;
            ++i;
        } else if (cut_lo > r.base && cut_hi >= r_end) {
            r.size = cut_lo - r.base;
            ++i;
        } else {
            if (mem_regions_.size() >= kMaxMemRegions) break;
            const GuestMemoryRegion right{cut_hi, r_end - cut_hi, r.type, r.perm};
            r.size = cut_lo - r.base;
            mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(i + 1), right);
            i += 2;
        }
        if (!mem_attr_spans_.empty()) UpdateSpanLocked(mem_attr_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
        if (!mem_perm_spans_.empty()) UpdateSpanLocked(mem_perm_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
        if (!mem_svc80_spans_.empty()) UpdateSpanLocked(mem_svc80_spans_, cut_lo, cut_hi - cut_lo, UINT32_MAX, 0);
    }
    return removed_any;
}

void Microkernel::UpdateSpanLocked(std::vector<GuestMemoryAttrSpan>& spans, uint64_t addr, uint64_t size,
                                   uint32_t mask, uint32_t val) {
    if (size == 0 || addr + size <= addr) return;
    const uint64_t end = addr + size;
    std::vector<GuestMemoryAttrSpan> next;
    next.reserve(spans.size() + 3u);
    auto push_span = [&](uint64_t b, uint64_t s, uint32_t a) {
        if (s == 0 || a == 0u) return;
        if (!next.empty() && next.back().base + next.back().size == b && next.back().attr == a) {
            next.back().size += s;
        } else {
            next.push_back({b, s, a});
        }
    };
    uint64_t cur = addr;
    for (const auto& sp : spans) {
        const uint64_t sp_end = sp.base + sp.size;
        if (sp_end <= addr) {
            push_span(sp.base, sp.size, sp.attr);
            continue;
        }
        if (sp.base >= end) {
            if (cur < end) {
                push_span(cur, end - cur, val & mask);
                cur = end;
            }
            push_span(sp.base, sp.size, sp.attr);
            continue;
        }
        if (sp.base < addr) {
            push_span(sp.base, addr - sp.base, sp.attr);
        }
        const uint64_t ov_start = sp.base > addr ? sp.base : addr;
        const uint64_t ov_end = sp_end < end ? sp_end : end;
        if (cur < ov_start) {
            push_span(cur, ov_start - cur, val & mask);
        }
        push_span(ov_start, ov_end - ov_start, (sp.attr & ~mask) | (val & mask));
        cur = ov_end;
        if (sp_end > end) {
            push_span(end, sp_end - end, sp.attr);
        }
    }
    if (cur < end) {
        push_span(cur, end - cur, val & mask);
    }
    spans.swap(next);
}

void Microkernel::QuerySpanLocked(const std::vector<GuestMemoryAttrSpan>& spans, uint64_t query_addr,
                                  uint64_t* io_base, uint64_t* io_size, uint32_t* out_attr) {
    if (spans.empty() || *io_size == 0) {
        *out_attr = 0u;
        return;
    }
    uint64_t b = *io_base;
    uint64_t e = b + *io_size;
    size_t lo = 0;
    size_t hi = spans.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (spans[mid].base <= query_addr) lo = mid + 1;
        else hi = mid;
    }
    if (lo > 0) {
        const auto& left = spans[lo - 1];
        const uint64_t left_end = left.base + left.size;
        if (query_addr < left_end) {
            if (left.base > b) b = left.base;
            if (left_end < e) e = left_end;
            *io_base = b;
            *io_size = (e > b) ? (e - b) : 0ull;
            *out_attr = left.attr;
            return;
        }
        if (left_end > b) b = left_end;
    }
    if (lo < spans.size()) {
        const uint64_t right_base = spans[lo].base;
        if (right_base < e) e = right_base;
    }
    *io_base = b;
    *io_size = (e > b) ? (e - b) : 0ull;
    *out_attr = 0u;
}

void Microkernel::ApplyMemoryAttributeQueryLocked(uint64_t addr, uint64_t* base, uint64_t* size,
                                                  uint32_t* attr, uint32_t* perm) const {
    QuerySpanLocked(mem_attr_spans_, addr, base, size, attr);
    uint32_t encoded = 0;
    QuerySpanLocked(mem_perm_spans_, addr, base, size, &encoded);
    if (encoded) *perm = encoded - 1u;
}

void Microkernel::QueryCpuMemoryMeta(uint64_t cpu_va, uint8_t* out_perm, uint32_t* out_attr, uint32_t* out_svc80) const {
    if (out_perm) *out_perm = 3u;
    if (out_attr) *out_attr = 0u;
    if (out_svc80) *out_svc80 = 0u;
    if (cpu_va == 0ull || has_mem_meta_spans_.load(std::memory_order_acquire) == 0u) return;
    pthread_mutex_lock(const_cast<pthread_mutex_t*>(&mem_mtx_));
    uint64_t b = cpu_va & ~0xFFFull;
    uint64_t s = 0x1000ull;
    if (out_perm && !mem_perm_spans_.empty()) {
        uint32_t enc = 0u;
        QuerySpanLocked(mem_perm_spans_, cpu_va, &b, &s, &enc);
        if (enc != 0u) *out_perm = static_cast<uint8_t>(enc - 1u);
    }
    if (out_attr && !mem_attr_spans_.empty()) {
        b = cpu_va & ~0xFFFull;
        s = 0x1000ull;
        QuerySpanLocked(mem_attr_spans_, cpu_va, &b, &s, out_attr);
    }
    if (out_svc80 && !mem_svc80_spans_.empty()) {
        b = cpu_va & ~0xFFFull;
        s = 0x1000ull;
        QuerySpanLocked(mem_svc80_spans_, cpu_va, &b, &s, out_svc80);
    }
    pthread_mutex_unlock(const_cast<pthread_mutex_t*>(&mem_mtx_));
}

bool Microkernel::InsertMemoryRegionLocked(uint64_t base, uint64_t size, uint32_t type, uint32_t perm) {
    if (size == 0 || base + size < base) return true;
    uint64_t end = base + size;
    // Sorted by ascending base; coalesce adjacent/overlapping regions with identical (type, perm)
    // matching Horizon KMemoryBlockManager so contiguous svcMapPhysicalMemory slabs stay compact.
    size_t lo = 0;
    size_t hi = mem_regions_.size();
    while (lo < hi) {
        const size_t mid = lo + (hi - lo) / 2;
        if (mem_regions_[mid].base < base) lo = mid + 1;
        else hi = mid;
    }
    size_t merged_idx = lo;
    if (lo > 0) {
        auto& left = mem_regions_[lo - 1];
        const uint64_t left_end = left.base + left.size;
        if (left.type == type && left.perm == perm && left_end >= base) {
            uint64_t merged_end = (left_end > end) ? left_end : end;
            size_t k = lo;
            while (k < mem_regions_.size() && mem_regions_[k].type == type &&
                   mem_regions_[k].perm == perm && mem_regions_[k].base <= merged_end) {
                const uint64_t ke = mem_regions_[k].base + mem_regions_[k].size;
                if (ke > merged_end) merged_end = ke;
                ++k;
            }
            left.size = merged_end - left.base;
            if (k > lo) {
                mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(lo),
                                   mem_regions_.begin() + static_cast<ptrdiff_t>(k));
            }
            merged_idx = lo - 1;
            if (merged_idx + 1 < mem_regions_.size() &&
                mem_regions_[merged_idx].base + mem_regions_[merged_idx].size > mem_regions_[merged_idx + 1].base) {
                mem_regions_disjoint_ = false;
            }
            return true;
        }
    }
    size_t k = lo;
    while (k < mem_regions_.size() && mem_regions_[k].type == type &&
           mem_regions_[k].perm == perm && mem_regions_[k].base <= end) {
        const uint64_t ke = mem_regions_[k].base + mem_regions_[k].size;
        if (ke > end) end = ke;
        ++k;
    }
    if (k > lo) {
        mem_regions_[lo] = {base, end - base, type, perm};
        if (k > lo + 1) {
            mem_regions_.erase(mem_regions_.begin() + static_cast<ptrdiff_t>(lo + 1),
                               mem_regions_.begin() + static_cast<ptrdiff_t>(k));
        }
        merged_idx = lo;
    } else {
        if (mem_regions_.size() >= kMaxMemRegions) return false;
        mem_regions_.insert(mem_regions_.begin() + static_cast<ptrdiff_t>(lo),
                            GuestMemoryRegion{base, size, type, perm});
        merged_idx = lo;
    }
    if ((merged_idx > 0 &&
         mem_regions_[merged_idx - 1].base + mem_regions_[merged_idx - 1].size > mem_regions_[merged_idx].base) ||
        (merged_idx + 1 < mem_regions_.size() &&
         mem_regions_[merged_idx].base + mem_regions_[merged_idx].size > mem_regions_[merged_idx + 1].base)) {
        mem_regions_disjoint_ = false;
    }
    return true;
}

void Microkernel::RemoveHwAliasSubrangeLocked(uint64_t dst, uint64_t size) {
    if (size == 0 || dst + size < dst) return;
    const uint64_t end = dst + size;
    for (size_t ai = 0; ai < hw_alias_count_; ) {
        const HwAliasRange old = hw_aliases_[ai];
        const uint64_t o_end = old.dst + old.size;
        if (o_end <= dst || old.dst >= end) {
            ++ai;
            continue;
        }
        hw_aliases_[ai] = hw_aliases_[--hw_alias_count_];
        if (recorder_ != nullptr) {
            recorder_->RemoveHwAliasRange(old.dst, old.size);
        }
        if (old.dst < dst) {
            const uint64_t lsz = dst - old.dst;
            if (hw_alias_count_ < kMaxHwAliases) {
                hw_aliases_[hw_alias_count_++] = {old.dst, old.src, lsz};
            }
            if (recorder_ != nullptr) {
                recorder_->AddHwAliasRange(old.dst, old.src, lsz);
            }
        }
        if (o_end > end) {
            const uint64_t roff = end - old.dst;
            const uint64_t rsz = o_end - end;
            if (hw_alias_count_ < kMaxHwAliases) {
                hw_aliases_[hw_alias_count_++] = {end, old.src + roff, rsz};
            }
            if (recorder_ != nullptr) {
                recorder_->AddHwAliasRange(end, old.src + roff, rsz);
            }
        }
    }
}

void Microkernel::ReleaseFastmemRangeLocked(uint64_t va, size_t size) {
    if (!tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return;
    // Check every overlapped 64 KiB unit; per-unit HasOverlappingRegionLocked protects shared sub-pages.
    const uint64_t kU = memory::kUnitSize;
    const uint64_t start_u = va & ~(kU - 1);
    const uint64_t end_u = (va + size + kU - 1) & ~(kU - 1);
    constexpr size_t kMask = kTrackedTableSize - 1;
    uint64_t run_va = 0;
    size_t run_len = 0;
    uint32_t pending_free[512];
    size_t pending_cnt = 0;
    uint32_t pending_unpin[512];
    size_t unpin_cnt = 0;
    auto flush_run = [&]() {
        if (run_len > 0) {
            if (guest_mem_ != nullptr) {
                (void)guest_mem_->ReserveFastmemRange(run_va, run_len);
                // Unpin strictly AFTER the alias VA PTEs have been replaced with reserved entries.
                for (size_t i = 0; i < unpin_cnt; ++i) {
                    guest_mem_->UnpinUnit(pending_unpin[i]);
                }
            }
            for (size_t i = 0; i < pending_cnt; ++i) {
                if (phys_free_count_ < kPhysUnitCount) {
                    phys_free_units_[phys_free_count_++] = pending_free[i];
                }
            }
            run_va = 0;
            run_len = 0;
            pending_cnt = 0;
            unpin_cnt = 0;
        }
    };
    for (uint64_t cur = start_u; cur < end_u; cur += kU) {
        if (HasOverlappingRegionLocked(cur, kU)) {
            flush_run();
            continue;
        }
        size_t idx = TrackedSlotFor(cur, kMask);
        while (tracked_unit_vas_[idx] != 0 && tracked_unit_vas_[idx] != cur) {
            idx = (idx + 1) & kMask;
        }
        if (tracked_unit_vas_[idx] == 0) {
            flush_run();
            continue; // never mapped, or not tracked (table full)
        }
        const uint32_t raw_uid = tracked_unit_ids_[idx];
        if (run_len == 0) {
            run_va = cur;
        } else if (cur != run_va + run_len || pending_cnt >= 512 || unpin_cnt >= 512) {
            flush_run();
            run_va = cur;
        }
        run_len += kU;
        if ((raw_uid & kTrackedAliasBit) != 0u) {
            if (guest_mem_ != nullptr) {
                pending_unpin[unpin_cnt++] = raw_uid & ~kTrackedAliasBit;
            }
        } else if (raw_uid >= phys_first_unit_ && raw_uid < kHeapFirstUnit) {
            pending_free[pending_cnt++] = raw_uid;
        }
        // Backward-shift delete keeps every remaining entry reachable from its home slot.
        size_t hole = idx;
        size_t j = idx;
        for (;;) {
            j = (j + 1) & kMask;
            if (tracked_unit_vas_[j] == 0) break;
            const size_t home = TrackedSlotFor(tracked_unit_vas_[j], kMask);
            const bool stays = (hole <= j) ? (hole < home && home <= j) : (hole < home || home <= j);
            if (!stays) {
                tracked_unit_vas_[hole] = tracked_unit_vas_[j];
                tracked_unit_ids_[hole] = tracked_unit_ids_[j];
                hole = j;
            }
        }
        tracked_unit_vas_[hole] = 0;
        tracked_unit_ids_[hole] = 0;
        --tracked_unit_count_;
    }
    flush_run();
}

void Microkernel::ReleaseFastmemRange(uint64_t va, size_t size) {
    if (!tracked_unit_vas_ || va == 0 || size == 0 || va + size < va) return;
    const uint64_t kU = memory::kUnitSize;
    const uint64_t start_u = (va + kU - 1) & ~(kU - 1);
    const uint64_t end_u = (va + size) & ~(kU - 1);
    if (end_u > start_u) {
        ipc_.OnCpuMemoryUnmap(start_u, end_u - start_u);
    }
    pthread_mutex_lock(&mem_mtx_);
    ReleaseFastmemRangeLocked(va, size);
    pthread_mutex_unlock(&mem_mtx_);
}

bool Microkernel::SpawnThread(GuestThreadHandle& handle, uint32_t core_id, uint64_t entry_pc,
                              uint64_t sp, uint64_t arg0, uint64_t arg1, uint64_t tls_va) {
    handle.core_id = core_id % 6u;
    handle.finished = false;
    handle.exit_reason = cpu::HaltReason::None;
    handle.host_stack_base = nullptr;
    handle.host_stack_map_bytes = 0;
    jit_->InitState(handle.state, handle.core_id, entry_pc, sp);
    handle.state.x[0] = arg0;
    handle.state.x[1] = arg1;
    handle.state.tpidrro_el0 = tls_va;

    auto* ctx = new (std::nothrow) ThreadStartCtx{this, &handle};
    if (ctx == nullptr) {
        return false;
    }
#ifndef MARIACHII_HOST_BUILD
    // Horizon guest threads execute on their own guest stack (state.sp) and only use the host
    // pthread stack for JIT/SVC/IPC calls (never RADV shader compilation). Allocate a guarded
    // 512 KiB host stack instead of PS5 Platform's default 2 MiB DM stack pool (saves 1.5 MiB
    // of Direct Memory per guest thread — ~140+ MiB on heavily threaded Switch 2 titles).
    constexpr size_t kGuestHostStackGuard = 65536u;
    constexpr size_t kGuestHostStackBytes = 512u * 1024u;
    constexpr size_t kGuestHostStackMapBytes = kGuestHostStackGuard + kGuestHostStackBytes;
    pthread_attr_t attr;
    bool use_custom_stack = false;
    void* stack_base = nullptr;
    if (ps5_vrange_reserve(kGuestHostStackMapBytes, nullptr, 65536u, &stack_base) == 0 && stack_base != nullptr) {
        void* stack_mem = static_cast<uint8_t*>(stack_base) + kGuestHostStackGuard;
        if (ps5_vrange_commit(stack_mem, kGuestHostStackBytes, PS5_SHM_READ | PS5_SHM_WRITE) == 0 &&
            pthread_attr_init(&attr) == 0) {
            if (pthread_attr_setstack(&attr, stack_mem, kGuestHostStackBytes) == 0) {
                handle.host_stack_base = stack_base;
                handle.host_stack_map_bytes = kGuestHostStackMapBytes;
                use_custom_stack = true;
            } else {
                pthread_attr_destroy(&attr);
                ps5_vrange_release(stack_base, kGuestHostStackMapBytes);
            }
        } else {
            ps5_vrange_release(stack_base, kGuestHostStackMapBytes);
        }
    }
    const int rc = pthread_create(&handle.host_thread, use_custom_stack ? &attr : nullptr, GuestThreadEntry, ctx);
    if (use_custom_stack) {
        pthread_attr_destroy(&attr);
    }
    if (rc != 0) {
        if (handle.host_stack_base != nullptr) {
            ps5_vrange_release(handle.host_stack_base, handle.host_stack_map_bytes);
            handle.host_stack_base = nullptr;
            handle.host_stack_map_bytes = 0;
        }
        delete ctx;
        return false;
    }
#else
    if (pthread_create(&handle.host_thread, nullptr, GuestThreadEntry, ctx) != 0) {
        delete ctx;
        return false;
    }
#endif
    // Pin child to the guest CPU's allowed host set (via HOT_PARAM(aff_guest_mask),
    // zero CPU-5 overlap) immediately so caller never starves child startup.
    const uint32_t c = handle.core_id % 6u;
    scePthreadSetaffinity(handle.host_thread,
                          sched::GuestDispatchMask(1ull << c, c, HOT_PARAM(aff_guest_mask),
                                                   HOT_PARAM(aff_guest_assist_cpu)));
    return true;
}

void Microkernel::JoinThread(GuestThreadHandle& handle) {
    pthread_join(handle.host_thread, nullptr);
#ifndef MARIACHII_HOST_BUILD
    if (handle.host_stack_base != nullptr) {
        ps5_vrange_release(handle.host_stack_base, handle.host_stack_map_bytes);
        handle.host_stack_base = nullptr;
        handle.host_stack_map_bytes = 0;
    }
#endif
}

namespace {
uint64_t HostAffinityMaskForCoreMask(uint64_t cmask, uint32_t fallback_core) {
    return sched::GuestDispatchMask(cmask, fallback_core, HOT_PARAM(aff_guest_mask),
                                    HOT_PARAM(aff_guest_assist_cpu));
}
} // namespace

uint32_t Microkernel::ReapplyLiveGuestAffinities() {
    struct LiveEntry {
        pthread_t thread{};
        uint64_t core_mask = 1ull;
        uint32_t core_id = 0u;
    };
    LiveEntry live[kMaxGuestThreads + 1u]{};
    uint32_t count = 0u;
    pthread_mutex_lock(&thread_mtx_);
    if (main_host_thread_valid_) {
        const uint32_t ideal = static_cast<uint32_t>(main_thread_ideal_core_ >= 0 ? main_thread_ideal_core_ : 0) % 6u;
        const uint64_t cmask = (main_thread_core_mask_ & 0x3Fu) ? (main_thread_core_mask_ & 0x3Fu) : (1ull << ideal);
        live[count++] = {main_host_thread_, cmask, ideal};
    }
    for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
        const ManagedThread& t = guest_threads_[i];
        if (!t.used || !t.started || t.joined) continue;
        if (__atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) continue;
        const uint32_t core = t.core_id % 6u;
        const uint64_t cmask = (t.core_mask & 0x3Fu) ? (t.core_mask & 0x3Fu) : (1ull << core);
        live[count++] = {t.handle.host_thread, cmask, core};
    }
    pthread_mutex_unlock(&thread_mtx_);
    uint32_t updated = 0u;
    for (uint32_t i = 0u; i < count; ++i) {
        const uint64_t host_mask = HostAffinityMaskForCoreMask(live[i].core_mask, live[i].core_id);
        if (scePthreadSetaffinity(live[i].thread, host_mask) == 0) {
            ++updated;
        }
    }
    return updated;
}

void* Microkernel::GuestThreadEntry(void* raw) {
    auto* ctx = static_cast<ThreadStartCtx*>(raw);
    Microkernel* self = ctx->kernel;
    GuestThreadHandle* h = ctx->handle;
    delete ctx;

    // 1:1 physical Zen 2 core pair mapping across the thread's allowed core_mask (CPUs 0..11,
    // leaving CPU 12 exclusive to gpu_thread); CoreSched preserves strict 1-thread-at-a-time
    // per guest core while allowing multi-core threads to migrate to any idle allowed core.
    uint32_t ideal_c = h->core_id % 6u;
    uint64_t cmask = 1ull << ideal_c;
    self->CurrentThreadIdealAndMask(h->state, &ideal_c, &cmask);
    const uint64_t host_mask = HostAffinityMaskForCoreMask(cmask, ideal_c);
    scePthreadSetaffinity(pthread_self(), host_mask);
    scePthreadSetprio(pthread_self(), HorizonToPs5Prio(self->CurrentThreadPriority(h->state)));

    h->exit_reason = self->RunGuestThread(h->state);
    uint32_t exit_slot = 0xFFFFu;
    uint32_t exit_tag = 0u;
    uint32_t brk_reason = 0u;
    uint32_t brk_res = 0u;
    bool hit_break = false;
    bool hit_exit_svc = false;
    pthread_mutex_lock(&self->thread_mtx_);
    for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
        if (&self->guest_threads_[i].handle == h) {
            exit_slot = i;
            exit_tag = 0x30000u | (static_cast<uint32_t>(self->guest_threads_[i].gen) << 8) | i;
            brk_reason = self->guest_threads_[i].last_break_reason;
            brk_res = self->guest_threads_[i].last_break_res;
            hit_break = self->guest_threads_[i].hit_break;
            hit_exit_svc = self->guest_threads_[i].hit_exit_svc;
            break;
        }
    }
    pthread_mutex_unlock(&self->thread_mtx_);
    self->RecordExitedThread(exit_slot, exit_tag, *h, brk_reason, brk_res, hit_break, hit_exit_svc);
    const bool abnormal_exit =
        (h->exit_reason != cpu::HaltReason::Return || h->state.pc == 0 || hit_break ||
         (!hit_exit_svc && !self->stop_requested_.load(std::memory_order_acquire)));
    if (abnormal_exit) {
        platform::Log("kernel: worker thread core=%u tag=0x%x exited reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx x0=0x%llx x1=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u",
                      h->core_id, exit_tag, static_cast<unsigned>(h->exit_reason), h->state.svc_num,
                      static_cast<unsigned long long>(h->state.pc),
                      static_cast<unsigned long long>(h->state.x[30]),
                      static_cast<unsigned long long>(h->state.sp),
                      static_cast<unsigned long long>(h->state.x[29]),
                      static_cast<unsigned long long>(h->state.x[0]),
                      static_cast<unsigned long long>(h->state.x[1]),
                      hit_break ? 1u : 0u, brk_reason, brk_res, hit_exit_svc ? 1u : 0u);
        if (h->exit_reason == cpu::HaltReason::InvalidInsn || h->state.pc == 0) {
            uint64_t fp = h->state.x[29];
            uint64_t prev_fp = 0ull;
            for (uint32_t fi = 0u; fi < 16u; ++fi) {
                if (fp < kStackRegionVa || fp + 16ull > kStackRegionVa + kStackRegionSize ||
                    (fp & 7ull) != 0ull || fp <= prev_fp) {
                    break;
                }
                uint64_t next_fp = 0ull;
                uint64_t ret_lr = 0ull;
                std::memcpy(&next_fp, self->fastmem_base_ + fp, 8);
                std::memcpy(&ret_lr, self->fastmem_base_ + fp + 8u, 8);
                platform::Log("kernel:   bt[%u] fp=0x%llx lr=0x%llx",
                              fi, static_cast<unsigned long long>(fp), static_cast<unsigned long long>(ret_lr));
                prev_fp = fp;
                fp = next_fp;
            }
        }
        if (h->state.pc == 0 && h->state.sp >= kStackRegionVa && h->state.sp < kStackRegionVa + kStackRegionSize) {
            for (uint64_t off = 0; off < 0x180; off += 8) {
                uint64_t v = 0;
                std::memcpy(&v, self->fastmem_base_ + h->state.sp + off, 8);
                if (v >= loader::MultiNsoLoader::kBaseVa && v < loader::MultiNsoLoader::kCodeRegionEndVa) {
                    platform::Log("kernel:   stk+0x%llx = 0x%llx",
                                  static_cast<unsigned long long>(off), static_cast<unsigned long long>(v));
                }
            }
        }
    }
    // Publish under event_mtx_ and wake WaitSynchronization callers waiting on this thread's handle.
    pthread_mutex_lock(&self->event_mtx_);
    __atomic_store_n(&h->finished, true, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&self->event_cv_);
    pthread_mutex_unlock(&self->event_mtx_);
    return nullptr;
}

bool Microkernel::AnyCoreIdleInMask(uint64_t mask) const {
    const uint64_t m = mask & 0x3Fu;
    for (uint32_t a = 0u; a < 6u; ++a) {
        if ((m & (1ull << a)) != 0u && core_sched_[a].is_idle.load(std::memory_order_acquire) != 0u) {
            return true;
        }
    }
    return false;
}

int32_t Microkernel::BestRunnablePrioLocked(const CoreSched& cs) const {
    int32_t best = cs.best_waiter_prio;
    for (uint32_t i = 0u; i < cs.stack_depth; ++i) {
        if (cs.stack[i].prio < best) best = cs.stack[i].prio;
    }
    return best;
}

int32_t Microkernel::FindLowestStarvedPrioLocked(const CoreSched& cs, int32_t min_strict_below) const {
    int32_t best = 64;
    if (cs.stack_depth > 0u) {
        const int32_t sp = cs.stack[cs.stack_depth - 1u].prio;
        if (sp > min_strict_below && sp < best) best = sp;
    }
    for (int32_t i = min_strict_below + 1; i < 64; ++i) {
        if (cs.prio_waiters[i] != 0u) {
            if (i < best) best = i;
            break;
        }
    }
    return best;
}

void Microkernel::SanitizeStarveRescueLocked(CoreSched& cs) const {
    if (cs.starve_rescue_budget == 0u) return;
    bool has_target = (cs.stack_depth > 0u && cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio);
    if (!has_target) {
        for (int32_t i = cs.starve_rescue_min_prio; i < 64; ++i) {
            if (cs.prio_waiters[i] != 0u) {
                has_target = true;
                break;
            }
        }
    }
    if (!has_target) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
    }
}

bool Microkernel::ShouldPreemptCoreLocked(uint32_t c) const {
    const CoreSched& cs = core_sched_[c & 7u];
    if (cs.active_cnt < CoreSched::kMaxActive) return false;
    if (cs.starve_rescue_budget > 0u && cs.max_active_prio >= 0 &&
        cs.max_active_prio < cs.starve_rescue_min_prio) {
        return true;
    }
    if (cs.starve_grace_until_ns != 0u && platform::NowNs() < cs.starve_grace_until_ns) {
        return false;
    }
    const int32_t best = BestRunnablePrioLocked(cs);
    if (best < cs.max_active_prio) return true;
    if (cs.max_active_prio >= 0 &&
        (cs.rr_expired_mask & (1ull << cs.max_active_prio)) != 0u &&
        cs.prio_waiters[cs.max_active_prio] > 0u) {
        return true;
    }
    // Horizon OS idle-core migration: if an equal-or-higher-priority thread is waiting on this core
    // while the active thread is allowed to run on another currently-idle core, nudge the active
    // thread to migrate off so pinned waiters (e.g. core-0 main) are never starved behind a
    // multi-core worker while other cores sit idle.
    const uint64_t alt_m = cs.active_alt_mask.load(std::memory_order_relaxed);
    if (best <= cs.max_active_prio && alt_m != 0u &&
        AnyCoreIdleInMask(alt_m)) {
        return true;
    }
    return false;
}

pthread_cond_t* Microkernel::ThreadSchedCv(const cpu::CpuState& state) {
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        return &guest_threads_[slot].sched_cv;
    }
    return &main_sched_cv_;
}

void Microkernel::WakeCoreWaitersLocked(CoreSched& cs, bool wake_all) {
    if (wake_all || stop_requested_.load(std::memory_order_acquire)) {
        for (uint32_t si = 0u; si < cs.stack_depth; ++si) {
            if (cs.stack[si].cv != nullptr) pthread_cond_signal(cs.stack[si].cv);
        }
        if (cs.waiter_count > 0u) {
            for (int32_t pr = 0; pr < 64; ++pr) {
                for (auto* w = cs.prio_head[pr]; w != nullptr; w = w->next) {
                    if (w->cv != nullptr) pthread_cond_signal(w->cv);
                }
            }
        }
        pthread_cond_broadcast(&cs.cv);
        return;
    }
    if (cs.handoff_waiters > 0u) {
        pthread_cond_broadcast(&cs.cv);
    }
    if (cs.active_cnt >= CoreSched::kMaxActive) return;
    if (cs.starve_rescue_budget > 0u) {
        if (cs.stack_depth > 0u && cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio) {
            if (cs.stack[cs.stack_depth - 1u].cv != nullptr) {
                pthread_cond_signal(cs.stack[cs.stack_depth - 1u].cv);
            }
            return;
        }
        for (int32_t pr = cs.starve_rescue_min_prio; pr < 64; ++pr) {
            if (cs.prio_head[pr] != nullptr) {
                if (cs.prio_head[pr]->cv != nullptr) pthread_cond_signal(cs.prio_head[pr]->cv);
                return;
            }
        }
        return;
    }
    const int32_t stack_p = (cs.stack_depth > 0u) ? cs.stack[cs.stack_depth - 1u].prio : 64;
    const int32_t wait_p = cs.best_waiter_prio;
    if (stack_p <= wait_p && stack_p < 64) {
        if (cs.stack[cs.stack_depth - 1u].cv != nullptr) {
            pthread_cond_signal(cs.stack[cs.stack_depth - 1u].cv);
        }
    } else if (wait_p < 64 && cs.prio_head[wait_p] != nullptr) {
        if (cs.prio_head[wait_p]->cv != nullptr) {
            pthread_cond_signal(cs.prio_head[wait_p]->cv);
        }
    }
}

void Microkernel::NotifyMultiWaitersCoreIdle(uint32_t idle_core) {
    if (idle_core >= 6u) return;
    const uint64_t bit = 1ull << idle_core;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if (c == idle_core) continue;
        const bool multi_wait = (core_sched_[c].multi_wait_mask.load(std::memory_order_seq_cst) & bit) != 0u;
        const bool active_can_migrate =
            core_sched_[c].has_waiters.load(std::memory_order_acquire) != 0u &&
            (core_sched_[c].active_alt_mask.load(std::memory_order_acquire) & bit) != 0u;
        if (multi_wait || active_can_migrate) {
            pthread_mutex_lock(&core_sched_[c].mtx);
            if (multi_wait && core_sched_[c].waiter_count > 0u) {
                WakeCoreWaitersLocked(core_sched_[c], /*wake_all=*/true);
            }
            if (ShouldPreemptCoreLocked(c)) {
                SetCorePreemptLocked(c, true);
            }
            pthread_mutex_unlock(&core_sched_[c].mtx);
        }
    }
}

void Microkernel::WakeCoresInMask(uint64_t core_mask) {
    const uint64_t m = core_mask & 0x3Fu;
    for (uint32_t c = 0u; c < 6u; ++c) {
        if ((m & (1ull << c)) == 0u) continue;
        CoreSched& cs = core_sched_[c];
        pthread_mutex_lock(&cs.mtx);
        if (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u) {
            WakeCoreWaitersLocked(cs, /*wake_all=*/true);
        }
        pthread_mutex_unlock(&cs.mtx);
    }
}

void Microkernel::SetCorePreemptLocked(uint32_t c, bool val) {
    CoreSched& cs = core_sched_[c & 7u];
    cs.running_priority.store(cs.max_active_prio, std::memory_order_relaxed);
    if (cs.sleepers) ArmSleepHintLocked(c);
    const uint32_t cur = cs.preempt_req.load(std::memory_order_relaxed);
    if (val) {
        if ((cur & 1u) == 0u) cs.preempt_req.fetch_or(1u, std::memory_order_release);
    } else {
        if ((cur & 1u) != 0u) cs.preempt_req.fetch_and(~1u, std::memory_order_release);
    }
}

// A newly signalled thread can be behind an equal host-priority FIFO thread
// on the same logical CPU. Until it runs it cannot join the guest run queue.
// Nudge the current host at a JIT safepoint. LockCore still owns admission.
uint32_t Microkernel::WakeTarget(uint32_t core, int32_t priority) {
    if (core >= 6u) return 0;
    const int32_t active = core_sched_[core].running_priority.load(std::memory_order_relaxed);
    const uint32_t mode = HOT_PARAM(guest_wake_yield);
    // A guest admitted between the signal and the waiter's return from its
    // queue can occupy the same FIFO host CPU. Allow one host yield at entry.
    if (mode == 3u && active < 0 && static_cast<uint32_t>(priority) < 64u) {
        core_sched_[core].ready_priorities.fetch_or(1ull << priority, std::memory_order_release);
        return 0u;
    }
    if (active < priority) return 0;
    return mode && (active > priority || mode == 2u) ? 1u << core : 0u;
}

void Microkernel::NotifyReadyHosts(uint32_t mask) {
    while (mask) {
        const uint32_t core = static_cast<uint32_t>(__builtin_ctz(mask));
        mask &= mask - 1u;
        core_sched_[core].preempt_req.fetch_or(kHostWake, std::memory_order_release);
    }
}

uint32_t Microkernel::LockCore(uint32_t core_id, uint64_t core_mask, int32_t prio, cpu::CpuState& state,
                               int32_t* out_prio) {
    cpu_trace::Span task(cpu_trace::Work::Schedule, core_id);
    uint32_t target = core_id % 6u;
    uint64_t mask = core_mask & 0x3Fu;
    if (mask == 0u) mask = 1ull << target;
    if ((mask & (1ull << target)) == 0u) {
        target = static_cast<uint32_t>(__builtin_ctzll(mask));
    }
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    auto is_blocked = [&](CoreSched& cs_ref, CoreSched::WaiterNode* self) -> bool {
        SanitizeStarveRescueLocked(cs_ref);
        if (cs_ref.active_cnt >= CoreSched::kMaxActive) return true;
        if (cs_ref.starve_rescue_budget > 0u) {
            if (p < cs_ref.starve_rescue_min_prio) return true;
            if (cs_ref.stack_depth > 0u &&
                cs_ref.stack[cs_ref.stack_depth - 1u].prio >= cs_ref.starve_rescue_min_prio) {
                return true;
            }
            for (int32_t i = cs_ref.starve_rescue_min_prio; i < p; ++i) {
                if (cs_ref.prio_waiters[i] != 0u) return true;
            }
            if (cs_ref.prio_head[p] != nullptr && cs_ref.prio_head[p] != self) return true;
            return false;
        }
        if (p > cs_ref.best_waiter_prio) return true;
        if (cs_ref.stack_depth > 0 && p >= cs_ref.stack[cs_ref.stack_depth - 1].prio) return true;
        if (cs_ref.prio_head[p] != nullptr && cs_ref.prio_head[p] != self) return true;
        return false;
    };
    auto claim_locked = [&](CoreSched& cs_ref, uint32_t c) {
        if (cs_ref.starve_rescue_budget > 0u && p >= cs_ref.starve_rescue_min_prio) {
            cs_ref.starve_rescue_budget = 0u;
            cs_ref.starve_rescue_min_prio = 64;
            StartRescueLocked(c, 350'000ull);
        } else {
            cs_ref.starve_grace_until_ns = 0u;
        }
        ++cs_ref.active_cnt;
        ++cs_ref.active_prios[p];
        ++cs_ref.claim_gen;
        ++cs_ref.prio_served_gen[p];
        cs_ref.prio_starve_since_ns[p] = 0u;
        cs_ref.prio_starve_gen[p] = cs_ref.prio_served_gen[p];
        cs_ref.rr_expired_mask &= ~(1ull << p);
        if (p > cs_ref.max_active_prio) cs_ref.max_active_prio = p;
        cs_ref.active_alt_mask.store(mask & ~(1ull << c), std::memory_order_release);
        cs_ref.is_idle.store(0u, std::memory_order_seq_cst);
        SetCorePreemptLocked(c, ShouldPreemptCoreLocked(c));
        cs_ref.has_waiters.store((cs_ref.waiter_count > 0u || cs_ref.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        state.core_id = c;
        state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs_ref.preempt_req);
        state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs_ref.has_waiters);
        if (out_prio != nullptr) *out_prio = p;
    };

    CoreSched* cs = &core_sched_[target];
    pthread_mutex_lock(&cs->mtx);
    const bool has_alt_cores = (mask & ~(1ull << target)) != 0u;
    if (!is_blocked(*cs, nullptr) && (!has_alt_cores || (cs->waiter_count == 0u && cs->stack_depth == 0u))) {
        claim_locked(*cs, target);
        pthread_mutex_unlock(&cs->mtx);
        return target;
    }
    // Horizon OS idle-core migration: if ideal core is busy and core_mask permits other cores,
    // immediately claim an idle allowed core (or else wait on the core running the lowest-priority thread).
    if ((mask & ~(1ull << target)) != 0u) {
        int32_t best_active_prio = cs->max_active_prio;
        uint32_t best_core = target;
        pthread_mutex_unlock(&cs->mtx);
        for (uint32_t k = 1u; k < 6u; ++k) {
            const uint32_t alt = (target + k) % 6u;
            if ((mask & (1ull << alt)) == 0u) continue;
            CoreSched& ca = core_sched_[alt];
            if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
            if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                claim_locked(ca, alt);
                pthread_mutex_unlock(&ca.mtx);
                return alt;
            }
            if (ca.max_active_prio > best_active_prio && ca.max_active_prio > p && ca.best_waiter_prio > p) {
                best_active_prio = ca.max_active_prio;
                best_core = alt;
            }
            pthread_mutex_unlock(&ca.mtx);
        }
        target = best_core;
        cs = &core_sched_[target];
        pthread_mutex_lock(&cs->mtx);
    }
    uint64_t alt_mask = mask & ~(1ull << target);
    uint32_t init_ideal = target;
    uint64_t init_thread_mask = mask;
    CurrentThreadIdealAndMask(state, &init_ideal, &init_thread_mask);
    init_thread_mask &= 0x3Fu;
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
    CoreSched::WaiterNode wnode{};
    wnode.cv = my_cv;
    auto register_waiter_locked = [&]() {
        ++cs->waiter_count;
        ++cs->prio_waiters[p];
        wnode.prev = cs->prio_tail[p];
        wnode.next = nullptr;
        if (cs->prio_tail[p] != nullptr) cs->prio_tail[p]->next = &wnode;
        else cs->prio_head[p] = &wnode;
        cs->prio_tail[p] = &wnode;
        if (p < cs->best_waiter_prio) cs->best_waiter_prio = p;
        cs->is_idle.store(0u, std::memory_order_seq_cst);
        cs->has_waiters.store(1u, std::memory_order_release);
        if (alt_mask != 0u) {
            uint64_t nm = cs->multi_wait_mask.load(std::memory_order_relaxed);
            for (uint32_t a = 0u; a < 6u; ++a) {
                if ((alt_mask & (1ull << a)) != 0u) {
                    ++cs->multi_wait_cnt[a];
                    nm |= (1ull << a);
                }
            }
            cs->multi_wait_mask.store(nm, std::memory_order_seq_cst);
        }
        if (ShouldPreemptCoreLocked(target)) {
            SetCorePreemptLocked(target, true);
        }
    };
    auto unregister_waiter_locked = [&]() {
        --cs->waiter_count;
        --cs->prio_waiters[p];
        if (cs->prio_waiters[p] == 0u) {
            cs->rr_expired_mask &= ~(1ull << p);
        }
        if (wnode.prev != nullptr) wnode.prev->next = wnode.next;
        else cs->prio_head[p] = wnode.next;
        if (wnode.next != nullptr) wnode.next->prev = wnode.prev;
        else cs->prio_tail[p] = wnode.prev;
        wnode.prev = nullptr;
        wnode.next = nullptr;
        if (alt_mask != 0u) {
            uint64_t nm = cs->multi_wait_mask.load(std::memory_order_relaxed);
            for (uint32_t a = 0u; a < 6u; ++a) {
                if ((alt_mask & (1ull << a)) != 0u && cs->multi_wait_cnt[a] > 0u) {
                    if (--cs->multi_wait_cnt[a] == 0u) {
                        nm &= ~(1ull << a);
                    }
                }
            }
            cs->multi_wait_mask.store(nm, std::memory_order_release);
        }
        if (cs->waiter_count == 0) {
            cs->best_waiter_prio = 64;
        } else if (cs->prio_waiters[cs->best_waiter_prio] == 0) {
            int32_t best = 64;
            for (int32_t i = 0; i < 64; ++i) {
                if (cs->prio_waiters[i] != 0) { best = i; break; }
            }
            cs->best_waiter_prio = best;
        }
        SetCorePreemptLocked(target, ShouldPreemptCoreLocked(target));
        cs->has_waiters.store((cs->waiter_count > 0u || cs->stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        if (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u) {
            cs->is_idle.store(1u, std::memory_order_seq_cst);
        }
    };
    if (is_blocked(*cs, nullptr)) {
        register_waiter_locked();
        while (is_blocked(*cs, &wnode) && !stop_requested_.load(std::memory_order_acquire)) {
            if (alt_mask != 0u) {
                bool any_alt_idle = false;
                for (uint32_t a = 0u; a < 6u; ++a) {
                    if ((alt_mask & (1ull << a)) != 0u &&
                        core_sched_[a].is_idle.load(std::memory_order_seq_cst) != 0u) {
                        any_alt_idle = true;
                        break;
                    }
                }
                if (any_alt_idle) {
                    unregister_waiter_locked();
                    const bool wake_same = (cs->active_cnt < CoreSched::kMaxActive &&
                                            (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u));
                    const bool became_idle = (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u);
                    if (wake_same) {
                        WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                    }
                    pthread_mutex_unlock(&cs->mtx);
                    if (became_idle) {
                        NotifyMultiWaitersCoreIdle(target);
                    }
                    for (uint32_t k = 1u; k < 6u; ++k) {
                        const uint32_t alt = (target + k) % 6u;
                        if ((alt_mask & (1ull << alt)) == 0u) continue;
                        CoreSched& ca = core_sched_[alt];
                        if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
                        if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                            claim_locked(ca, alt);
                            pthread_mutex_unlock(&ca.mtx);
                            return alt;
                        }
                        pthread_mutex_unlock(&ca.mtx);
                    }
                    pthread_mutex_lock(&cs->mtx);
                    if (!is_blocked(*cs, nullptr)) {
                        claim_locked(*cs, target);
                        pthread_mutex_unlock(&cs->mtx);
                        return target;
                    }
                    register_waiter_locked();
                    continue;
                }
            }
            const uint64_t wait_start = platform::NowNs();
            MARIACHII_COND_WAIT(my_cv, &cs->mtx, "LockCore");
            ipc_.RecordSchedulerWait(target, platform::NowNs() - wait_start);
            {
                uint32_t cur_ideal = target;
                uint64_t cur_mask = init_thread_mask;
                CurrentThreadIdealAndMask(state, &cur_ideal, &cur_mask);
                cur_mask &= 0x3Fu;
                if (cur_mask != 0u && cur_mask != init_thread_mask) {
                    init_thread_mask = cur_mask;
                    unregister_waiter_locked();
                    const bool wake_same = (cs->active_cnt < CoreSched::kMaxActive &&
                                            (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u));
                    const bool became_idle = (cs->active_cnt == 0u && cs->waiter_count == 0u && cs->stack_depth == 0u);
                    if (wake_same) {
                        WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                    }
                    pthread_mutex_unlock(&cs->mtx);
                    if (became_idle) {
                        NotifyMultiWaitersCoreIdle(target);
                    }
                    mask = cur_mask;
                    if ((mask & (1ull << target)) == 0u) {
                        target = ((mask & (1ull << (cur_ideal % 6u))) != 0u)
                                     ? (cur_ideal % 6u)
                                     : static_cast<uint32_t>(__builtin_ctzll(mask));
                    }
                    alt_mask = mask & ~(1ull << target);
                    const int32_t eff_m = CurrentThreadPriority(state);
                    p = (eff_m < 0) ? 0 : ((eff_m > 63) ? 63 : eff_m);
                    for (uint32_t k = 0u; k < 6u; ++k) {
                        const uint32_t cand = (target + k) % 6u;
                        if ((mask & (1ull << cand)) == 0u) continue;
                        CoreSched& ca = core_sched_[cand];
                        if (pthread_mutex_trylock(&ca.mtx) != 0) continue;
                        if (ca.active_cnt == 0u && ca.waiter_count == 0u && ca.stack_depth == 0u) {
                            claim_locked(ca, cand);
                            pthread_mutex_unlock(&ca.mtx);
                            return cand;
                        }
                        pthread_mutex_unlock(&ca.mtx);
                    }
                    cs = &core_sched_[target];
                    pthread_mutex_lock(&cs->mtx);
                    if (!is_blocked(*cs, nullptr)) {
                        claim_locked(*cs, target);
                        pthread_mutex_unlock(&cs->mtx);
                        return target;
                    }
                    register_waiter_locked();
                    continue;
                }
            }
            const int32_t eff = CurrentThreadPriority(state);
            const int32_t np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
            if (np != p) {
                const int32_t old_best = cs->best_waiter_prio;
                const bool was_head = (cs->prio_head[p] == &wnode);
                unregister_waiter_locked();
                p = np;
                if (!is_blocked(*cs, nullptr)) {
                    claim_locked(*cs, target);
                    pthread_mutex_unlock(&cs->mtx);
                    return target;
                }
                register_waiter_locked();
                if ((cs->best_waiter_prio > old_best || was_head) && cs->active_cnt < CoreSched::kMaxActive &&
                    (cs->waiter_count > 0u || cs->stack_depth > 0u || cs->handoff_waiters > 0u)) {
                    WakeCoreWaitersLocked(*cs, /*wake_all=*/false);
                }
            }
        }
        unregister_waiter_locked();
    }
    claim_locked(*cs, target);
    pthread_mutex_unlock(&cs->mtx);
    return target;
}

void Microkernel::SyncActivePriority(uint32_t core_id, int32_t& prio, const cpu::CpuState& state) {
    const int32_t eff0 = CurrentThreadPriority(state);
    const int32_t np = (eff0 < 0) ? 0 : ((eff0 > 63) ? 63 : eff0);
    if (np == prio) return;
    CoreSched& cs = core_sched_[core_id & 7u];
    const int32_t old_p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    if (cs.active_prios[old_p] > 0u) --cs.active_prios[old_p];
    ++cs.active_prios[np];
    int32_t mp = -1;
    for (int32_t i = 63; i >= 0; --i) {
        if (cs.active_prios[i] != 0u) { mp = i; break; }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    pthread_mutex_unlock(&cs.mtx);
    prio = np;
}

void Microkernel::RequestRescueCheck(uint32_t c, uint64_t when) {
    if (c >= 6u) return;
    pthread_mutex_lock(&rescue_mtx_);
    if (!rescue_due_[c] || when < rescue_due_[c]) rescue_due_[c] = when;
    if (when < ticker_sleep_until_) pthread_cond_signal(&rescue_cv_);
    pthread_mutex_unlock(&rescue_mtx_);
}

void Microkernel::StartRescueLocked(uint32_t c, uint64_t fallback_ns) {
    CoreSched& cs = core_sched_[c & 7u];
    const uint32_t slice_us = HOT_PARAM(rescue_slice_us);
    cs.starve_grace_until_ns = platform::NowNs() + (slice_us ? 1000ull * slice_us : fallback_ns);
    if (slice_us) RequestRescueCheck(c, cs.starve_grace_until_ns);
}

void Microkernel::ArmSleepHintLocked(uint32_t c) {
    auto& cs = core_sched_[c];
    uint64_t due = 0;
    for (auto* h = cs.sleepers; h; h = h->next) {
        if (h->due_ns && h->priority < cs.max_active_prio && (!due || h->due_ns < due))
            due = h->due_ns;
    }
    // A previous timer is harmless. The ticker always rechecks the list
    // and current priority before it can request a host scheduling point.
    if (due && (!cs.armed_sleep_ns || due < cs.armed_sleep_ns)) {
        cs.armed_sleep_ns = due;
        RequestRescueCheck(c, due);
    }
}

void Microkernel::WaitUntilSchedulerTick(uint64_t tick_ns) {
    // Only the ticker sleeps here. A guest core can request an earlier wake while
    // holding its lock, so release the timer lock before touching any core.
    const uint64_t slice_ns = HOT_PARAM(host_slice_us) * 1000ull;
    uint64_t host_due = slice_ns ? 0 : tick_ns;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        pthread_mutex_lock(&rescue_mtx_);
        const uint64_t now = platform::NowNs();
        if (now >= tick_ns || stop_requested_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&rescue_mtx_);
            return;
        }
        // A FIFO peer woken by I/O can be ready on the host but unable to
        // register with the guest scheduler until the running JIT yields.
        // Only request a host scheduling point. Guest preemption still uses
        // the existing priority and time-slice policy.
        if (now >= host_due) {
            for (uint32_t c = 0; c < 6; ++c) {
                auto& cs = core_sched_[c];
                const uint64_t started = cs.batch_started_ns.load(std::memory_order_relaxed);
                if (started && now > started && now - started >= slice_ns)
                    cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
            }
            host_due = now + std::max<uint64_t>(100'000ull, slice_ns);
        }
        uint64_t next = std::min(host_due, tick_ns);
        uint32_t due_mask = 0u;
        for (uint32_t c = 0; c < 6; ++c) {
            const uint64_t due = rescue_due_[c];
            if (!due) continue;
            if (due <= now) {
                due_mask |= 1u << c;
                rescue_due_[c] = 0;
            } else if (due < next) {
                next = due;
            }
        }
        if (!due_mask) {
            timespec ts{};
            clock_gettime(CLOCK_REALTIME, &ts);
            const uint64_t ns = static_cast<uint64_t>(ts.tv_nsec) + (next - now);
            ts.tv_sec += static_cast<time_t>(ns / 1'000'000'000ull);
            ts.tv_nsec = static_cast<long>(ns % 1'000'000'000ull);
            ticker_sleep_until_ = next;
            MARIACHII_COND_TIMEDWAIT(&rescue_cv_, &rescue_mtx_, &ts, "WaitUntilSchedulerTick");
            ticker_sleep_until_ = 0;
        }
        pthread_mutex_unlock(&rescue_mtx_);
        while (due_mask) {
            const uint32_t c = static_cast<uint32_t>(__builtin_ctz(due_mask));
            due_mask &= due_mask - 1u;
            CoreSched& cs = core_sched_[c];
            if (pthread_mutex_trylock(&cs.mtx) != 0) {
                RequestRescueCheck(c, platform::NowNs() + 30'000ull);
                continue;
            }
            // A rescued owner might have blocked or yielded well before its
            // deadline. Re-evaluate the live owner and queues under the lock.
            const uint64_t until = cs.starve_grace_until_ns;
            if (until && until <= platform::NowNs()) {
                cs.starve_grace_until_ns = 0;
                if (!stop_requested_.load(std::memory_order_acquire) && ShouldPreemptCoreLocked(c))
                    SetCorePreemptLocked(c, true);
            } else if (until) {
                RequestRescueCheck(c, until);
            }
            if (cs.armed_sleep_ns) {
                cs.armed_sleep_ns = 0;
                const uint64_t check_ns = platform::NowNs();
                bool yield = false;
                for (auto* h = cs.sleepers; h; h = h->next) {
                    if (h->due_ns && h->due_ns <= check_ns && h->priority < cs.max_active_prio) {
                        h->due_ns = 0;
                        yield = true;
                    }
                }
                if (yield) cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
                ArmSleepHintLocked(c);
            }
            pthread_mutex_unlock(&cs.mtx);
        }
    }
}

void Microkernel::PulseTimeSliceQuantum() {
    const uint64_t now_ns = platform::NowNs();
    for (uint32_t c = 0u; c < 6u; ++c) {
        CoreSched& cs = core_sched_[c];
        // A host thread made runnable by a timer or I/O completion may not
        // have reached LockCore yet. Give FIFO peers a turn if one guest
        // batch has already run for an entire display interval.
        const uint64_t started = cs.batch_started_ns.load(std::memory_order_relaxed);
        if (started && now_ns > started && now_ns - started >= 16'666'667ull) {
            cs.preempt_req.fetch_or(kHostWake, std::memory_order_release);
        }
        if (cs.has_waiters.load(std::memory_order_acquire) == 0u) continue;
        if (pthread_mutex_trylock(&cs.mtx) != 0) continue;
        SanitizeStarveRescueLocked(cs);
        if (cs.starve_grace_until_ns != 0u && now_ns >= cs.starve_grace_until_ns) {
            cs.starve_grace_until_ns = 0u;
            SetCorePreemptLocked(c, ShouldPreemptCoreLocked(c));
        }
        if (cs.active_cnt > 0u && (cs.waiter_count > 0u || cs.stack_depth > 0u)) {
            const int32_t top_stack_p = (cs.stack_depth > 0u) ? cs.stack[cs.stack_depth - 1u].prio : -1;
            int32_t oldest_starved_p = 64;
            uint64_t oldest_since_ns = UINT64_MAX;
            for (int32_t pr = 0; pr < 64; ++pr) {
                const bool waiting_below =
                    (cs.max_active_prio >= 0 && pr > cs.max_active_prio) &&
                    (cs.prio_waiters[pr] > 0u || pr == top_stack_p);
                if (waiting_below) {
                    if (cs.prio_served_gen[pr] != cs.prio_starve_gen[pr] || cs.prio_starve_since_ns[pr] == 0u) {
                        cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                        cs.prio_starve_since_ns[pr] = now_ns;
                    } else if (now_ns - cs.prio_starve_since_ns[pr] >= 16'000'000ull &&
                               cs.prio_starve_since_ns[pr] < oldest_since_ns) {
                        oldest_since_ns = cs.prio_starve_since_ns[pr];
                        oldest_starved_p = pr;
                    }
                } else {
                    cs.prio_starve_since_ns[pr] = 0u;
                    cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                }
            }
            if (oldest_starved_p < 64 && cs.starve_rescue_budget == 0u) {
                cs.starve_rescue_budget = 1u;
                cs.starve_rescue_min_prio = oldest_starved_p;
                cs.prio_starve_since_ns[oldest_starved_p] = now_ns;
                cs.starve_grace_until_ns = 0u;
                SetCorePreemptLocked(c, true);
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            }
            if (BestRunnablePrioLocked(cs) <= cs.max_active_prio) {
                if (cs.claim_gen == cs.last_quantum_gen) {
                    SetCorePreemptLocked(c, true);
                } else {
                    cs.last_quantum_gen = cs.claim_gen;
                }
            } else {
                cs.last_quantum_gen = cs.claim_gen;
            }
            // Per-priority round-robin fairness independent of higher-priority LIFO preemption:
            // if a priority level has an active or stacked owner while equal-priority peers wait
            // and zero peers at that priority were served since the prior tick, arm its RR bit.
            uint64_t stacked_prio_mask = 0u;
            for (uint32_t si = 0u; si < cs.stack_depth && si < 64u; ++si) {
                const int32_t sp = cs.stack[si].prio;
                if (sp >= 0 && sp < 64) stacked_prio_mask |= (1ull << sp);
            }
            bool arm_rr_preempt = false;
            for (int32_t pr = 0; pr < 64; ++pr) {
                const bool has_owner = (cs.active_prios[pr] > 0u) || ((stacked_prio_mask & (1ull << pr)) != 0u);
                if (cs.prio_waiters[pr] > 0u && has_owner) {
                    if (cs.prio_served_gen[pr] == cs.prio_last_quantum_gen[pr]) {
                        cs.rr_expired_mask |= (1ull << pr);
                        if (cs.active_prios[pr] > 0u) arm_rr_preempt = true;
                    } else {
                        cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
                    }
                } else {
                    cs.rr_expired_mask &= ~(1ull << pr);
                    cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
                }
            }
            if (arm_rr_preempt) {
                SetCorePreemptLocked(c, true);
            }
        } else {
            cs.last_quantum_gen = cs.claim_gen;
            cs.rr_expired_mask = 0u;
            for (int32_t pr = 0; pr < 64; ++pr) {
                cs.prio_last_quantum_gen[pr] = cs.prio_served_gen[pr];
            }
            if (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u) {
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            } else {
                for (int32_t pr = 0; pr < 64; ++pr) {
                    cs.prio_starve_since_ns[pr] = 0u;
                    cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
                }
            }
        }
        pthread_mutex_unlock(&cs.mtx);
    }
}

void Microkernel::YieldPreempted(uint32_t core_id, int32_t& prio, cpu::CpuState& state) {
    CoreSched& cs = core_sched_[core_id & 7u];
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    state.excl_valid = 0; // ARM64 exception/context switch clears local exclusive monitor
    pthread_mutex_lock(&cs.mtx);
    SanitizeStarveRescueLocked(cs);
    if (cs.starve_rescue_budget > 0u && p < cs.starve_rescue_min_prio) {
        pthread_mutex_unlock(&cs.mtx);
        YieldSlice(core_id, prio, state, /*force_starve=*/true);
        return;
    }
    if (cs.active_cnt < CoreSched::kMaxActive || cs.best_waiter_prio >= p || cs.stack_depth >= 64u) {
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        pthread_mutex_unlock(&cs.mtx);
        return;
    }
    const uint64_t saved_alt_mask = cs.active_alt_mask.load(std::memory_order_relaxed);
    cs.active_alt_mask.store(0u, std::memory_order_release);
    cs.starve_grace_until_ns = 0u;
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
    cs.stack[cs.stack_depth++] = {&state, p, my_cv};
    cs.has_waiters.store(1u, std::memory_order_release);
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    int32_t mp = -1;
    for (int32_t i = 63; i >= 0; --i) {
        if (cs.active_prios[i] != 0u) { mp = i; break; }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, false);
    WakeCoreWaitersLocked(cs, /*wake_all=*/false);
    auto stack_blocked = [&]() -> bool {
        SanitizeStarveRescueLocked(cs);
        if (cs.active_cnt >= CoreSched::kMaxActive || cs.stack_depth == 0 ||
            cs.stack[cs.stack_depth - 1].state != &state) {
            return true;
        }
        if (cs.starve_rescue_budget > 0u) {
            return p < cs.starve_rescue_min_prio;
        }
        return cs.best_waiter_prio < p;
    };
    while (stack_blocked() && !stop_requested_.load(std::memory_order_acquire)) {
        const int32_t eff_now = CurrentThreadPriority(state);
        const int32_t np_now = (eff_now < 0) ? 0 : ((eff_now > 63) ? 63 : eff_now);
        if (np_now != p) {
            // Priority changed while preempted (e.g. transitive mutex PI or SetThreadPriority):
            // unwind this stale-priority stack entry and re-enter LockCore at np_now so a boosted
            // mutex owner can never deadlock underneath lower-priority stacked entries.
            for (uint32_t si = 0u; si < cs.stack_depth; ++si) {
                if (cs.stack[si].state == &state) {
                    for (uint32_t sj = si + 1u; sj < cs.stack_depth; ++sj) {
                        cs.stack[sj - 1u] = cs.stack[sj];
                    }
                    --cs.stack_depth;
                    break;
                }
            }
            SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
            cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u,
                                 std::memory_order_release);
            if (cs.active_cnt < CoreSched::kMaxActive &&
                (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u)) {
                WakeCoreWaitersLocked(cs, /*wake_all=*/false);
            }
            pthread_mutex_unlock(&cs.mtx);
            (void)LockCore(core_id, 1ull << (core_id % 6u), np_now, state, &prio);
            return;
        }
        const uint64_t wait_start = platform::NowNs();
        MARIACHII_COND_WAIT(my_cv, &cs.mtx, "YieldPreempted");
        ipc_.RecordSchedulerWait(core_id, platform::NowNs() - wait_start);
    }
    if (cs.stack_depth > 0 && cs.stack[cs.stack_depth - 1].state == &state) {
        --cs.stack_depth;
    }
    const int32_t eff_exit = CurrentThreadPriority(state);
    p = (eff_exit < 0) ? 0 : ((eff_exit > 63) ? 63 : eff_exit);
    if (!stop_requested_.load(std::memory_order_acquire) &&
        (cs.rr_expired_mask & (1ull << p)) != 0u && cs.prio_waiters[p] > 0u) {
        SetCorePreemptLocked(core_id, false);
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
        pthread_mutex_unlock(&cs.mtx);
        (void)LockCore(core_id, 1ull << (core_id % 6u), p, state, &prio);
        return;
    }
    if (cs.starve_rescue_budget > 0u && p >= cs.starve_rescue_min_prio) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        StartRescueLocked(core_id, 2'000'000ull);
    } else {
        cs.starve_grace_until_ns = 0u;
    }
    ++cs.active_cnt;
    ++cs.active_prios[p];
    ++cs.claim_gen;
    ++cs.prio_served_gen[p];
    cs.prio_starve_since_ns[p] = 0u;
    cs.prio_starve_gen[p] = cs.prio_served_gen[p];
    if (p > cs.max_active_prio) cs.max_active_prio = p;
    cs.active_alt_mask.store(saved_alt_mask, std::memory_order_release);
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    if (cs.handoff_waiters > 0u) {
        pthread_cond_broadcast(&cs.cv);
    }
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.preempt_req);
    state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.has_waiters);
    prio = p;
    pthread_mutex_unlock(&cs.mtx);
}

bool Microkernel::YieldSlice(uint32_t core_id, int32_t& prio, cpu::CpuState& state, bool force_starve) {
    CoreSched& cs = core_sched_[core_id & 7u];
    int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    SanitizeStarveRescueLocked(cs);
    if (cs.waiter_count == 0u && cs.stack_depth == 0u) {
        SetCorePreemptLocked(core_id, false);
        cs.has_waiters.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&cs.mtx);
        return false;
    }
    const bool rescue_defer = (cs.starve_rescue_budget > 0u && p < cs.starve_rescue_min_prio);
    const bool rr_expired = ((cs.rr_expired_mask & (1ull << p)) != 0u && cs.prio_waiters[p] > 0u);
    if (!rescue_defer && !rr_expired && cs.best_waiter_prio < p) {
        pthread_mutex_unlock(&cs.mtx);
        YieldPreempted(core_id, prio, state);
        return true;
    }
    if (!rescue_defer && BestRunnablePrioLocked(cs) > p && !force_starve) {
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        pthread_mutex_unlock(&cs.mtx);
        return false;
    }
    if (!rescue_defer && force_starve && cs.starve_rescue_budget == 0u) {
        const int32_t starved_p = FindLowestStarvedPrioLocked(cs, p);
        const uint64_t now_ns = platform::NowNs();
        const bool only_lower_waiting = (BestRunnablePrioLocked(cs) > p);
        const bool lower_starved = (starved_p < 64 && cs.prio_starve_since_ns[starved_p] != 0u &&
                                    now_ns >= cs.prio_starve_since_ns[starved_p] + 4'000'000ull);
        if (starved_p < 64 && (only_lower_waiting || lower_starved)) {
            cs.starve_rescue_budget = 1u;
            cs.starve_rescue_min_prio = starved_p;
            cs.prio_starve_since_ns[starved_p] = now_ns;
        }
    }
    state.excl_valid = 0;
    cs.active_alt_mask.store(0u, std::memory_order_release);
    cs.starve_grace_until_ns = 0u;
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    int32_t mp = -1;
    for (int32_t i = 63; i >= 0; --i) {
        if (cs.active_prios[i] != 0u) { mp = i; break; }
    }
    cs.max_active_prio = mp;
    SetCorePreemptLocked(core_id, false);
    const int32_t eff0 = CurrentThreadPriority(state);
    p = (eff0 < 0) ? 0 : ((eff0 > 63) ? 63 : eff0);
    pthread_cond_t* const my_cv = ThreadSchedCv(state);
    CoreSched::WaiterNode wnode{};
    wnode.cv = my_cv;
    auto is_blocked = [&](CoreSched::WaiterNode* self) -> bool {
        SanitizeStarveRescueLocked(cs);
        if (cs.active_cnt >= CoreSched::kMaxActive) return true;
        if (cs.starve_rescue_budget > 0u) {
            if (p < cs.starve_rescue_min_prio) return true;
            if (cs.stack_depth > 0u &&
                cs.stack[cs.stack_depth - 1u].prio >= cs.starve_rescue_min_prio) {
                return true;
            }
            for (int32_t i = cs.starve_rescue_min_prio; i < p; ++i) {
                if (cs.prio_waiters[i] != 0u) return true;
            }
            if (cs.prio_head[p] != nullptr && cs.prio_head[p] != self) return true;
            return false;
        }
        if (p > cs.best_waiter_prio) return true;
        if (cs.stack_depth > 0 && p >= cs.stack[cs.stack_depth - 1].prio) return true;
        if (cs.prio_head[p] != nullptr && cs.prio_head[p] != self) return true;
        return false;
    };
    auto reg_w = [&]() {
        ++cs.waiter_count;
        ++cs.prio_waiters[p];
        wnode.prev = cs.prio_tail[p];
        wnode.next = nullptr;
        if (cs.prio_tail[p] != nullptr) cs.prio_tail[p]->next = &wnode;
        else cs.prio_head[p] = &wnode;
        cs.prio_tail[p] = &wnode;
        if (p < cs.best_waiter_prio) cs.best_waiter_prio = p;
        cs.is_idle.store(0u, std::memory_order_seq_cst);
        cs.has_waiters.store(1u, std::memory_order_release);
        if (ShouldPreemptCoreLocked(core_id)) {
            SetCorePreemptLocked(core_id, true);
        }
    };
    auto unreg_w = [&]() {
        --cs.waiter_count;
        --cs.prio_waiters[p];
        if (cs.prio_waiters[p] == 0u) {
            cs.rr_expired_mask &= ~(1ull << p);
        }
        if (wnode.prev != nullptr) wnode.prev->next = wnode.next;
        else cs.prio_head[p] = wnode.next;
        if (wnode.next != nullptr) wnode.next->prev = wnode.prev;
        else cs.prio_tail[p] = wnode.prev;
        wnode.prev = nullptr;
        wnode.next = nullptr;
        if (cs.waiter_count == 0) {
            cs.best_waiter_prio = 64;
        } else if (cs.prio_waiters[cs.best_waiter_prio] == 0) {
            int32_t best = 64;
            for (int32_t i = 0; i < 64; ++i) {
                if (cs.prio_waiters[i] != 0) { best = i; break; }
            }
            cs.best_waiter_prio = best;
        }
        SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
        cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    };
    // Queue directly at the FIFO tail of prio_head[p] so woken equal-priority or rescue
    // waiters always run in strict Horizon round-robin order without self-reacquire ping-pong.
    if (is_blocked(nullptr)) {
        reg_w();
        bool is_reg = true;
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
        while (is_blocked(&wnode) && !stop_requested_.load(std::memory_order_acquire)) {
            const uint64_t wait_start = platform::NowNs();
            MARIACHII_COND_WAIT(my_cv, &cs.mtx, "YieldSlice");
            ipc_.RecordSchedulerWait(core_id, platform::NowNs() - wait_start);
            const int32_t eff = CurrentThreadPriority(state);
            const int32_t np = (eff < 0) ? 0 : ((eff > 63) ? 63 : eff);
            if (np != p) {
                const int32_t old_best = cs.best_waiter_prio;
                const bool was_head = (cs.prio_head[p] == &wnode);
                unreg_w();
                is_reg = false;
                p = np;
                if (!is_blocked(nullptr)) break;
                reg_w();
                is_reg = true;
                if ((cs.best_waiter_prio > old_best || was_head) && cs.active_cnt < CoreSched::kMaxActive &&
                    (cs.waiter_count > 0u || cs.stack_depth > 0u || cs.handoff_waiters > 0u)) {
                    WakeCoreWaitersLocked(cs, /*wake_all=*/false);
                }
            }
        }
        if (is_reg) {
            unreg_w();
        }
    }
    if (cs.starve_rescue_budget > 0u && p >= cs.starve_rescue_min_prio) {
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        StartRescueLocked(core_id, 350'000ull);
    } else {
        cs.starve_grace_until_ns = 0u;
    }
    ++cs.active_cnt;
    ++cs.active_prios[p];
    ++cs.claim_gen;
    ++cs.prio_served_gen[p];
    cs.prio_starve_since_ns[p] = 0u;
    cs.prio_starve_gen[p] = cs.prio_served_gen[p];
    cs.rr_expired_mask &= ~(1ull << p);
    if (p > cs.max_active_prio) cs.max_active_prio = p;
    {
        uint32_t dummy_ideal = core_id % 6u;
        uint64_t cmask = 1ull << dummy_ideal;
        CurrentThreadIdealAndMask(state, &dummy_ideal, &cmask);
        cs.active_alt_mask.store((cmask & 0x3Fu) & ~(1ull << (core_id % 6u)), std::memory_order_release);
    }
    cs.is_idle.store(0u, std::memory_order_seq_cst);
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    state.core_id = core_id & 7u;
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.preempt_req);
    state.waiters_ptr = reinterpret_cast<const volatile uint32_t*>(&cs.has_waiters);
    prio = p;
    pthread_mutex_unlock(&cs.mtx);
    return true;
}

void Microkernel::UnlockCore(uint32_t core_id, int32_t prio) {
    CoreSched& cs = core_sched_[core_id & 7u];
    const int32_t p = (prio < 0) ? 0 : ((prio > 63) ? 63 : prio);
    pthread_mutex_lock(&cs.mtx);
    if (cs.active_cnt > 0u) --cs.active_cnt;
    if (cs.active_prios[p] > 0u) --cs.active_prios[p];
    cs.active_alt_mask.store(0u, std::memory_order_release);
    cs.starve_grace_until_ns = 0u;
    SanitizeStarveRescueLocked(cs);
    if (p == cs.max_active_prio && cs.active_prios[p] == 0u) {
        int32_t mp = -1;
        for (int32_t i = p - 1; i >= 0; --i) {
            if (cs.active_prios[i] != 0u) { mp = i; break; }
        }
        cs.max_active_prio = mp;
    }
    SetCorePreemptLocked(core_id, ShouldPreemptCoreLocked(core_id));
    cs.has_waiters.store((cs.waiter_count > 0u || cs.stack_depth > 0u) ? 1u : 0u, std::memory_order_release);
    const bool became_idle = (cs.active_cnt == 0u && cs.waiter_count == 0u && cs.stack_depth == 0u);
    if (became_idle) {
        for (int32_t pr = 0; pr < 64; ++pr) {
            cs.prio_starve_since_ns[pr] = 0u;
            cs.prio_starve_gen[pr] = cs.prio_served_gen[pr];
        }
        cs.starve_rescue_budget = 0u;
        cs.starve_rescue_min_prio = 64;
        cs.is_idle.store(1u, std::memory_order_seq_cst);
    }
    if (cs.waiter_count > 0 || cs.stack_depth > 0 || cs.handoff_waiters > 0) {
        WakeCoreWaitersLocked(cs, /*wake_all=*/false);
    }
    pthread_mutex_unlock(&cs.mtx);
    if (became_idle) {
        NotifyMultiWaitersCoreIdle(core_id);
    }
}

int Microkernel::DecodeThreadHandle(uint32_t h) const {
    if (!IsThreadHandle(h)) return -1;
    const uint32_t slot = h & 0xFFu;
    const uint8_t gen = static_cast<uint8_t>((h >> 8) & 0xFFu);
    if (slot >= kMaxGuestThreads) return -1;
    const auto& t = guest_threads_[slot];
    if (!t.used || t.gen != gen) return -1;
    return static_cast<int>(slot);
}

bool Microkernel::ThreadHandleSignaled(uint32_t h) const {
    const int slot = DecodeThreadHandle(h);
    if (slot < 0) return false;
    const auto& t = guest_threads_[slot];
    if (!t.started) return false;
    return __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE);
}

void Microkernel::FreeThreadSlotLocked(uint32_t i) {
    auto& t = guest_threads_[i];
    if (t.started && !t.joined) {
        JoinThread(t.handle); // returns at once: callers only free slots whose thread has finished
    }
    t.used = false;
    t.started = false;
    t.joined = false;
    t.closed = false;
    __atomic_store_n(&t.open_handle, 0u, __ATOMIC_RELEASE);
    t.last_break_reason = 0;
    t.last_break_res = 0;
    t.hit_break = false;
    t.hit_exit_svc = false;
    __atomic_store_n(&t.inherited_prio, 64, __ATOMIC_RELEASE);
    __atomic_store_n(&t.waiting_mutex_owner, 0u, __ATOMIC_RELEASE);
}

bool Microkernel::FastSvcCallback(cpu::CpuState* state, uint32_t svc_num, void* user) {
    auto* self = static_cast<Microkernel*>(user);
    if (__builtin_expect(self->stop_requested_.load(std::memory_order_acquire), 0)) {
        return false;
    }
    const uint32_t c = state->core_id & 7u;
    if (__builtin_expect(self->CorePreemptRequested(c), 0)) {
        return false;
    }
    if (__builtin_expect(self->HasCoreWaiters(c), 0)) {
        if (svc_num == kSvcSleepThread || svc_num == kSvcSynchronizePreemptionState) {
            return false;
        }
        if ((++self->core_stats_[c].fast_svc_waiters & 255u) == 0u) {
            return false;
        }
    } else {
        self->core_stats_[c].fast_svc_waiters = 0u;
    }
    state->svc_num = svc_num;
    if (svc_num == kSvcSynchronizePreemptionState) {
        self->core_stats_[c].svc_total.fetch_add(1, std::memory_order_relaxed);
        self->WriteTlsInterruptFlag(*state, 0u);
        state->excl_valid = 0;
        return true;
    }
    if (self->TryHandleFastSvc(*state, c)) {
        state->excl_valid = 0;
        return true;
    }
    return false;
}

bool Microkernel::TryHandleFastSvc(cpu::CpuState& state, uint32_t cur_core) {
    auto& cs_stat = core_stats_[cur_core & 7u];
    switch (state.svc_num) {
    case kSvcSleepThread: {
        const int64_t ns = static_cast<int64_t>(state.x[0]);
        if (ns <= 0 && !HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            cs_stat.sleep_yield.fetch_add(1, std::memory_order_relaxed);
            _mm_pause();
            state.x[0] = kResultSuccess;
            return true;
        }
        return false;
    }
    case kSvcGetCurrentProcessorNumber:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = cur_core;
        return true;
    case kSvcGetSystemTick: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint64_t hz = jit_ ? jit_->GuestCounterHz() : cpu::A64Jit::kSwitch2CounterHz;
        state.x[0] = jit_ ? jit_->CurrentGuestTick()
                          : static_cast<uint64_t>((static_cast<unsigned __int128>(platform::NowNs()) * hz) / 1'000'000'000ull);
        return true;
    }
    case kSvcClearEvent:
    case kSvcResetSignal: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
        }
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcGetThreadId: {
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        state.x[0] = kResultSuccess;
        if (h == 0xFFFF8000u || h == 0xFFFF8001u || h == 0x00028001u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                state.x[1] = 0x30000ull | (static_cast<uint64_t>(guest_threads_[slot].gen) << 8) | slot;
            } else {
                state.x[1] = 1ull;
            }
        } else {
            state.x[1] = static_cast<uint64_t>(h);
        }
        return true;
    }
    case kSvcArbitrateLock: {
        const auto* word = reinterpret_cast<const std::atomic<uint32_t>*>(fastmem_base_ + state.x[1]);
        // The owner may already have handed off the lock after userspace
        // marked it contended. The caller rechecks the owner on return.
        if (word->load(std::memory_order_acquire) ==
            (static_cast<uint32_t>(state.x[0]) | 0x40000000u)) return false;
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcArbitrateUnlock:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        ReleaseGuestMutex(state.x[0], &state);
        state.x[0] = kResultSuccess;
        return true;
    case kSvcSignalProcessWideKey:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        SignalProcessWideKeyImpl(state.x[0], static_cast<int32_t>(state.x[1]));
        state.x[0] = kResultSuccess;
        return true;
    case kSvcWaitForAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t arb_type = static_cast<uint32_t>(state.x[1]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        const bool can_spin = (timeout_ns != 0 && !HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core));
        if (arb_type == kArbWaitIfEqual64) {
            if ((addr & 7ull) != 0) return false;
            const int64_t val64 = static_cast<int64_t>(state.x[2]);
            auto* dword = reinterpret_cast<std::atomic<int64_t>*>(fastmem_base_ + addr);
            const uint32_t spins = can_spin ? 24u : 1u;
            for (uint32_t sp = 0u; sp < spins; ++sp) {
                if (dword->load(std::memory_order_acquire) != val64) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    cs_stat.wait_addr.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultInvalidState;
                    return true;
                }
                if (sp + 1u < spins) _mm_pause();
            }
            return false;
        }
        const int32_t value = static_cast<int32_t>(state.x[2]);
        auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
        const uint32_t spins = can_spin ? 24u : 1u;
        for (uint32_t sp = 0u; sp < spins; ++sp) {
            const int32_t cur = word->load(std::memory_order_acquire);
            if ((arb_type == kArbWaitIfEqual && cur != value) ||
                (arb_type == kArbWaitIfLessThan && cur >= value) ||
                (arb_type == kArbDecrementAndWaitIfLessThan && cur >= value)) {
                cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                cs_stat.wait_addr.fetch_add(1, std::memory_order_relaxed);
                state.x[0] = kResultInvalidState;
                return true;
            }
            if (sp + 1u < spins) _mm_pause();
        }
        return false;
    }
    case kSvcSignalToAddress:
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = SvcSignalToAddress(state.x[0], static_cast<uint32_t>(state.x[1]),
                                        static_cast<int32_t>(state.x[2]), static_cast<int32_t>(state.x[3]), cur_core);
        return true;
    case kSvcSignalEvent: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            pthread_mutex_lock(&event_mtx_);
            event_signaled_[h - 0x50000u].store(true, std::memory_order_release);
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            ipc_.OnSyncptRequestEvent(h);
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcCancelSynchronization: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        size_t target_slot = kMaxGuestThreads + 1u;
        if (h == 0xFFFF8000u) {
            target_slot =
                (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                 state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                    ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                    : kMaxGuestThreads;
        } else if (h == 0x00028001u) {
            target_slot = kMaxGuestThreads;
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) target_slot = static_cast<size_t>(slot);
        }
        if (target_slot <= kMaxGuestThreads) {
            pthread_mutex_lock(&event_mtx_);
            sync_cancelled_[target_slot] = true;
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultSuccess;
            return true;
        }
        return false;
    }
    case kSvcWaitSynchronization: {
        const uint64_t handles_va = state.x[1];
        const uint32_t count = static_cast<uint32_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        if (count == 0u || handles_va == 0ull) {
            if (timeout_ns == 0) {
                cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                state.x[0] = kResultTimedOut;
                state.x[1] = 0;
                return true;
            }
            return false;
        }
        if (count > 64u || handles_va < 0x100000ull || handles_va + count * 4ull > memory::kFastmemSize) {
            return false;
        }
        const auto* handles = reinterpret_cast<const uint32_t*>(fastmem_base_ + handles_va);
        bool all_known = true;
        for (uint32_t i = 0u; i < count; ++i) {
            const uint32_t hi = handles[i];
            if (hi >= 0x50000u && hi < 0x50000u + kMaxEvents) {
                if (event_signaled_[hi - 0x50000u].load(std::memory_order_acquire)) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            } else if (IsThreadHandle(hi)) {
                if (DecodeThreadHandle(hi) < 0) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultInvalidHandle;
                    state.x[1] = 0;
                    return true;
                }
                if (ThreadHandleSignaled(hi)) {
                    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            } else {
                all_known = false;
            }
        }
        if (all_known && timeout_ns == 0) {
            cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
            state.x[0] = kResultTimedOut;
            state.x[1] = 0;
            return true;
        }
        return false;
    }
    case kSvcGetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        int32_t prio = main_thread_prio_;
        if (h == 0xFFFF8000u) {
            prio = CurrentThreadPriority(state);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) prio = __atomic_load_n(&guest_threads_[slot].priority, __ATOMIC_ACQUIRE);
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(static_cast<uint32_t>(prio));
        return true;
    }
    case kSvcGetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[2]);
        uint32_t ideal_u = 0;
        uint64_t mask = 0x1u;
        if (h == 0xFFFF8000u) {
            CurrentThreadIdealAndMask(state, &ideal_u, &mask);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                ideal_u = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
                mask = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE);
            } else {
                ideal_u = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
                mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            }
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(ideal_u);
        state.x[2] = mask;
        return true;
    }
    case kSvcGetInfo: {
        const uint32_t info_type = static_cast<uint32_t>(state.x[1]);
        const uint64_t sub_id = state.x[3];
        uint64_t val = 0;
        switch (info_type) {
        case 0: val = allowed_core_mask_; break;
        case 1: val = 0x0000FFFFFFFFFFFFull; break;
        case 2: val = kAliasBaseVa; break;
        case 3: val = kAliasRegionSize; break;
        case 4: val = kHeapBaseVa; break;
        case 5: val = kHeapRegionSize; break;
        case 6: val = guest_total_mem_; break;
        case 7: {
            const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
            val = (used < guest_total_mem_) ? used : guest_total_mem_;
            break;
        }
        case 8: case 9: case 10: case 17: case 28: case 31: case 32: val = 0; break;
        case 11: val = 0x9e3779b97f4a7c15ull ^ (sub_id * 0x100000001b3ull) ^ state.pc; break;
        case 12: val = 0x08000000ull; break;
        case 13: val = 0x3800000000ull; break;
        case 14: val = kStackRegionVa; break;
        case 15: val = kStackRegionSize; break;
        case 16: val = system_resource_size_; break;
        case 18: val = program_id_; break;
        case 20: val = kUserExceptionCtxVa; break;
        case 21: val = (guest_total_mem_ > system_resource_size_) ? (guest_total_mem_ - system_resource_size_) : 0ull; break;
        case 22: {
            const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
            val = (used < guest_total_mem_) ? used : guest_total_mem_;
            break;
        }
        case 23: case 26: val = 1; break;
        case 24: val = 96; break;
        case 29: val = kAliasBaseVa + kAliasRegionSize / 2; break;
        case 30: val = kAliasRegionSize / 2; break;
        case 33: val = 0x1000ull; break;
        default: val = 0; break;
        }
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        state.x[0] = kResultSuccess;
        state.x[1] = val;
        return true;
    }
    default:
        return false;
    }
}

uint16_t Microkernel::ReadTlsDisableCount(const cpu::CpuState& state) const {
    if (fastmem_base_ == nullptr || state.tpidrro_el0 < 0x1000ull ||
        state.tpidrro_el0 + 0x104ull > memory::kFastmemSize) {
        return 0u;
    }
    uint16_t v = 0;
    std::memcpy(&v, fastmem_base_ + state.tpidrro_el0 + 0x100ull, sizeof(v));
    return v;
}

void Microkernel::WriteTlsInterruptFlag(const cpu::CpuState& state, uint16_t val) {
    if (fastmem_base_ == nullptr || state.tpidrro_el0 < 0x1000ull ||
        state.tpidrro_el0 + 0x104ull > memory::kFastmemSize) {
        return;
    }
    std::memcpy(fastmem_base_ + state.tpidrro_el0 + 0x102ull, &val, sizeof(val));
}

bool Microkernel::TryHandleYieldSvc(cpu::CpuState& state, uint32_t& cur_core, int32_t& cur_prio,
                                    bool force_starve, bool* out_yielded) {
    if (out_yielded != nullptr) *out_yielded = false;
    if (state.svc_num == kSvcSynchronizePreemptionState) {
        auto& cs_stat = core_stats_[cur_core & 7u];
        cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
        WriteTlsInterruptFlag(state, 0u);
        if (!HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
            return true;
        }
        uint32_t ideal = cur_core % 6u;
        uint64_t cmask = 1ull << ideal;
        CurrentThreadIdealAndMask(state, &ideal, &cmask);
        const bool evicted = ((cmask & (1ull << (cur_core % 6u))) == 0u);
        const uint64_t alt_mask = (cmask & 0x3Fu) & ~(1ull << (cur_core % 6u));
        if (evicted || (alt_mask != 0u && AnyCoreIdleInMask(alt_mask))) {
            state.excl_valid = 0;
            UnlockCore(cur_core, cur_prio);
            cur_prio = CurrentThreadPriority(state);
            cur_core = LockCore(evicted ? ideal : ((cur_core + 1u) % 6u), cmask, cur_prio, state, &cur_prio);
            if (out_yielded != nullptr) *out_yielded = true;
            return true;
        }
        const bool yielded = YieldSlice(cur_core, cur_prio, state, /*force_starve=*/false);
        if (out_yielded != nullptr) *out_yielded = yielded;
        return true;
    }
    if (state.svc_num != kSvcSleepThread) return false;
    const int64_t ns = static_cast<int64_t>(state.x[0]);
    if (ns > 0) return false;
    auto& cs_stat = core_stats_[cur_core & 7u];
    cs_stat.svc_total.fetch_add(1, std::memory_order_relaxed);
    cs_stat.sleep_yield.fetch_add(1, std::memory_order_relaxed);
    state.x[0] = kResultSuccess;
    if (!HasCoreWaiters(cur_core) && !CorePreemptRequested(cur_core)) {
        _mm_pause();
        return true;
    }
    uint32_t ideal = cur_core % 6u;
    uint64_t cmask = 1ull << ideal;
    CurrentThreadIdealAndMask(state, &ideal, &cmask);
    const uint64_t alt_mask = (cmask & 0x3Fu) & ~(1ull << (cur_core % 6u));
    if (alt_mask != 0u && AnyCoreIdleInMask(alt_mask)) {
        state.excl_valid = 0;
        UnlockCore(cur_core, cur_prio);
        cur_prio = CurrentThreadPriority(state);
        cur_core = LockCore((cur_core + 1u) % 6u, cmask, cur_prio, state, &cur_prio);
        if (out_yielded != nullptr) *out_yielded = true;
        return true;
    }
    const bool yielded = YieldSlice(cur_core, cur_prio, state, /*force_starve=*/(ns <= -2 || force_starve));
    if (out_yielded != nullptr) *out_yielded = yielded;
    return true;
}

cpu::HaltReason Microkernel::RunGuestBatch(cpu::CpuState& state) {
    auto& cs = core_sched_[state.core_id & 7u];
    if (cs.ready_priorities.load(std::memory_order_relaxed)) {
        const auto ready = cs.ready_priorities.exchange(0, std::memory_order_acquire);
        if (ready && cs.running_priority.load(std::memory_order_relaxed) > __builtin_ctzll(ready))
            sched_yield();
    }
    cpu_trace::Span task(cpu_trace::Work::Guest, state.core_id);
    static_assert(CoreSched::kMaxActive == 1);
    const uint64_t start = platform::NowNs();
    const auto core = state.core_id & 7u;
    auto& flag = core_sched_[core].preempt_req;
    core_sched_[core].batch_started_ns.store(start, std::memory_order_relaxed);
    cpu::HaltReason halt;
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    if (__builtin_expect(guest_trace::enabled.load(std::memory_order_acquire), 0)) {
        auto& sampler = guest_trace::Instance();
        do {
            sampler.Enter(core, flag);
            halt = jit_->RunUntilHalt(state);
        } while (sampler.Leave(core, flag, {platform::NowNs(), state.pc, state.x[30], state.tpidrro_el0,
                                             core, static_cast<uint32_t>(halt)}));
    } else
#endif
    {
        halt = jit_->RunUntilHalt(state);
    }
    core_sched_[core].batch_started_ns.store(0, std::memory_order_relaxed);
    ipc_.RecordGuestJit(core, platform::NowNs() - start, state.tpidrro_el0);
    // The entry thread has a separate dispatch loop. Consume the FIFO wake
    // here so every dispatcher acknowledges it, even during the first frame.
    if (halt == cpu::HaltReason::SliceDone && (flag.load(std::memory_order_relaxed) & kHostWake)) {
        flag.fetch_and(~kHostWake, std::memory_order_acq_rel);
        task.Finish();
        sched_yield();
    }
    return halt;
}

cpu::HaltReason Microkernel::RunGuestThread(cpu::CpuState& state) {
    struct MainThreadRegGuard {
        Microkernel* k = nullptr;
        bool registered = false;
        ~MainThreadRegGuard() {
            if (registered && k != nullptr) {
                pthread_mutex_lock(&k->thread_mtx_);
                k->main_host_thread_valid_ = false;
                pthread_mutex_unlock(&k->thread_mtx_);
            }
        }
    } main_reg_guard{this, false};
    {
        pthread_mutex_lock(&thread_mtx_);
        bool is_managed = false;
        for (uint32_t i = 0u; i < kMaxGuestThreads; ++i) {
            if (guest_threads_[i].used && &guest_threads_[i].handle.state == &state) {
                is_managed = true;
                break;
            }
        }
        if (!is_managed) {
            main_host_thread_ = pthread_self();
            main_host_thread_valid_ = true;
            main_reg_guard.registered = true;
        }
        pthread_mutex_unlock(&thread_mtx_);
    }
    auto guest_policy = [] {
        return HOT_PARAM(aff_guest_mask) | (uint64_t{HOT_PARAM(aff_guest_assist_cpu)} << 32);
    };
    uint64_t applied_guest_aff_policy = guest_policy();
    for (;;) {
        if (stop_requested_.load(std::memory_order_acquire)) {
            return cpu::HaltReason::Return;
        }
        uint32_t ideal = state.core_id % 6u;
        uint64_t cmask = 1ull << ideal;
        CurrentThreadIdealAndMask(state, &ideal, &cmask);
        const uint64_t cur_aff_policy = guest_policy();
        if (cur_aff_policy != applied_guest_aff_policy) {
            applied_guest_aff_policy = cur_aff_policy;
            scePthreadSetaffinity(pthread_self(), HostAffinityMaskForCoreMask(cmask, ideal));
        }
        const uint32_t last_c = state.core_id % 6u;
        const uint32_t pref = ((cmask & (1ull << last_c)) != 0u) ? last_c : ideal;
        int32_t prio = CurrentThreadPriority(state);
        uint32_t c = LockCore(pref, cmask, prio, state, &prio);
        uint32_t consec_slices = 0;
        uint32_t consec_yields = 0;
        uint32_t pinned_slices = 0;
        uint32_t fast_svcs_with_waiters = 0;
        auto defer_for_user_critical_section = [&]() -> bool {
            if (ReadTlsDisableCount(state) != 0u && pinned_slices < 64u) {
                ++pinned_slices;
                WriteTlsInterruptFlag(state, 1u);
                return true;
            }
            pinned_slices = 0;
            return false;
        };
        cpu::HaltReason reason = RunGuestBatch(state);
        for (;;) {
            if (stop_requested_.load(std::memory_order_acquire)) {
                UnlockCore(c, prio);
                return cpu::HaltReason::Return;
            }
            bool yielded = false;
            if (reason == cpu::HaltReason::Svc &&
                TryHandleYieldSvc(state, c, prio, consec_yields >= 8u, &yielded)) {
                SyncActivePriority(c, prio, state);
                if (yielded) {
                    consec_slices = 0;
                    consec_yields = 0;
                } else if (HasCoreWaiters(c)) {
                    ++consec_yields;
                } else {
                    consec_yields = 0;
                }
                pinned_slices = 0;
                fast_svcs_with_waiters = 0;
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::Svc && TryHandleFastSvc(state, c)) {
                consec_slices = 0;
                if (!HasCoreWaiters(c)) {
                    consec_yields = 0;
                }
                SyncActivePriority(c, prio, state);
                if (CorePreemptRequested(c)) {
                    if (!defer_for_user_critical_section()) {
                        fast_svcs_with_waiters = 0;
                        CurrentThreadIdealAndMask(state, &ideal, &cmask);
                        const bool evicted = ((cmask & (1ull << c)) == 0u);
                        if (evicted || (cmask & ~(1ull << c)) != 0u) {
                            state.excl_valid = 0;
                            UnlockCore(c, prio);
                            prio = CurrentThreadPriority(state);
                            c = LockCore(evicted ? ideal : ((c + 1u) % 6u), cmask, prio, state, &prio);
                        } else {
                            YieldSlice(c, prio, state, false);
                        }
                    }
                } else if (HasCoreWaiters(c)) {
                    if (++fast_svcs_with_waiters >= 512u) {
                        if (!defer_for_user_critical_section()) {
                            fast_svcs_with_waiters = 0;
                            YieldSlice(c, prio, state, false);
                        }
                    }
                } else {
                    fast_svcs_with_waiters = 0;
                    pinned_slices = 0;
                }
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::UncompiledBranch) {
                consec_slices = 0;
                SyncActivePriority(c, prio, state);
                CurrentThreadIdealAndMask(state, &ideal, &cmask);
                const bool evicted = ((cmask & (1ull << c)) == 0u);
                if ((evicted || CorePreemptRequested(c)) && !defer_for_user_critical_section()) {
                    if (evicted || (cmask & ~(1ull << c)) != 0u) {
                        state.excl_valid = 0;
                        UnlockCore(c, prio);
                        prio = CurrentThreadPriority(state);
                        c = LockCore(evicted ? ideal : ((c + 1u) % 6u), cmask, prio, state, &prio);
                    } else {
                        YieldSlice(c, prio, state, false);
                    }
                }
                reason = RunGuestBatch(state);
                continue;
            }
            if (reason == cpu::HaltReason::SliceDone) {
                ++consec_slices;
                SyncActivePriority(c, prio, state);
                CurrentThreadIdealAndMask(state, &ideal, &cmask);
                const bool evicted = ((cmask & (1ull << c)) == 0u);
                const bool has_waiters = HasCoreWaiters(c);
                bool is_spin_hint = false;
                if (has_waiters && fastmem_base_ != nullptr && state.pc >= 0x1004ull &&
                    state.pc <= memory::kFastmemSize && (state.pc & 3ull) == 0u) {
                    uint32_t prev_insn = 0;
                    std::memcpy(&prev_insn, fastmem_base_ + state.pc - 4ull, sizeof(prev_insn));
                    is_spin_hint = (prev_insn == 0xD503203Fu || prev_insn == 0xD503205Fu || prev_insn == 0xD503207Fu);
                }
                if (defer_for_user_critical_section()) {
                    reason = RunGuestBatch(state);
                    continue;
                }
                if (evicted || (CorePreemptRequested(c) && (cmask & ~(1ull << c)) != 0u)) {
                    consec_slices = 0;
                    state.excl_valid = 0;
                    UnlockCore(c, prio);
                    prio = CurrentThreadPriority(state);
                    c = LockCore(evicted ? ideal : ((c + 1u) % 6u), cmask, prio, state, &prio);
                } else if (has_waiters || CorePreemptRequested(c)) {
                    if (YieldSlice(c, prio, state, is_spin_hint || consec_slices >= 4u)) {
                        consec_slices = 0;
                    }
                }
                reason = RunGuestBatch(state);
                continue;
            }
            break;
        }
        state.excl_valid = 0;
        UnlockCore(c, prio);
        if (reason == cpu::HaltReason::Svc) {
            if (!HandleSvc(state)) {
                return cpu::HaltReason::Return;
            }
            continue;
        }
        return reason;
    }
}

void Microkernel::RegisterMemoryRegion(uint64_t base, uint64_t size, uint32_t type, uint32_t perm) {
    if (size == 0) return;
    pthread_mutex_lock(&mem_mtx_);
    if (!InsertMemoryRegionLocked(base, size, type, perm)) {
        static std::atomic<bool> s_logged_regions_full{false};
        if (!s_logged_regions_full.exchange(true, std::memory_order_relaxed)) {
            platform::Log("kernel: RegisterMemoryRegion FAIL | table full (%zu) type=%u perm=%u base=0x%llx sz=0x%llx",
                          kMaxMemRegions, type, perm,
                          static_cast<unsigned long long>(base), static_cast<unsigned long long>(size));
        }
    }
    pthread_mutex_unlock(&mem_mtx_);
}

bool Microkernel::HandleSvc(cpu::CpuState& state) {
    cpu_trace::Span task(cpu_trace::Work::Service, state.svc_num);
    const uint64_t n = core_stats_[state.core_id & 7u].svc_total.fetch_add(1, std::memory_order_relaxed);
    if (state.core_id != 0 && n < 256) {
        platform::Log("kernel[core %u]: SVC 0x%02x at pc=0x%llx | x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx",
                      state.core_id, state.svc_num, static_cast<unsigned long long>(state.pc),
                      static_cast<unsigned long long>(state.x[0]), static_cast<unsigned long long>(state.x[1]),
                      static_cast<unsigned long long>(state.x[2]), static_cast<unsigned long long>(state.x[3]));
    }
    switch (state.svc_num) {
    case kSvcSetHeapSize: {
        const uint64_t req_bytes = state.x[1];
        const size_t req_units = static_cast<size_t>((req_bytes + memory::kUnitSize - 1) / memory::kUnitSize);
        const bool ok = (guest_mem_ != nullptr) && (req_bytes <= kHeapRegionSize);
        if (ok) {
            guest_mem_->SetLazyFastmemRange(kHeapBaseVa, req_bytes, kHeapFirstUnit);
            heap_mapped_units_ = req_units;
            platform::Log("kernel: SetHeapSize(%.1f MiB) -> 0x%llx (lazy touch-on-demand)",
                          static_cast<double>(req_bytes) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(kHeapBaseVa));
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        state.x[1] = ok ? kHeapBaseVa : 0;
        return true;
    }

    case kSvcSetMemoryPermission: {
        const uint64_t addr = state.x[0], size = state.x[1];
        const uint32_t perm = static_cast<uint32_t>(state.x[2]);
        if (((addr | size) & 0xfffull) || addr + size <= addr || (perm != 0 && perm != 1 && perm != 3)) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        // QueryMemory metadata only. Keep the host fastmem mapping intact.
        pthread_mutex_lock(&mem_mtx_);
        UpdateSpanLocked(mem_perm_spans_, addr, size, UINT32_MAX, perm + 1u);
        has_mem_meta_spans_.store(
            (!mem_perm_spans_.empty() || !mem_attr_spans_.empty() || !mem_svc80_spans_.empty()) ? 1u : 0u,
            std::memory_order_release);
        pthread_mutex_unlock(&mem_mtx_);
        ipc_.NotifyCpuMemMetaChanged();
        if (perm == 0u) {
            static std::atomic<uint32_t> s_perm0_logs{0};
            if (s_perm0_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: SetMemoryPermission(Perm_None) va=0x%llx sz=0x%llx",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(size));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }
    case kSvcSetMemoryAttribute: {
        // x0 = addr, x1 = size, x2 = mask, x3 = value
        const uint64_t addr = state.x[0];
        const uint64_t sz = state.x[1];
        const uint32_t mask = static_cast<uint32_t>(state.x[2]);
        const uint32_t val = static_cast<uint32_t>(state.x[3]);
        if (sz > 0 && addr + sz > addr && ((addr | sz) & 0xFFFull) == 0ull && mask != 0u) {
            pthread_mutex_lock(&mem_mtx_);
            UpdateSpanLocked(mem_attr_spans_, addr, sz, mask, val);
            has_mem_meta_spans_.store(
                (!mem_perm_spans_.empty() || !mem_attr_spans_.empty() || !mem_svc80_spans_.empty()) ? 1u : 0u,
                std::memory_order_release);
            pthread_mutex_unlock(&mem_mtx_);
            ipc_.NotifyCpuMemMetaChanged();
            static std::atomic<uint32_t> s_attr_logs{0};
            if (s_attr_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: SetMemoryAttribute va=0x%llx sz=0x%llx mask=0x%x val=0x%x",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(sz), mask, val);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcMapMemory: {
        // x0 = dst_addr, x1 = src_addr, x2 = size
        const uint64_t dst = state.x[0];
        const uint64_t src = state.x[1];
        const size_t sz = static_cast<size_t>(state.x[2]);
        if (dst == 0 || sz == 0 || dst + sz < dst) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        // Check overlap and reserve the region slot atomically so concurrent ASLR probes cannot race.
        pthread_mutex_lock(&mem_mtx_);
        const bool overlap = HasOverlappingRegionLocked(dst, sz);
        const bool inserted = !overlap && InsertMemoryRegionLocked(dst, sz, 11, 3); // Stack/Alias RW
        pthread_mutex_unlock(&mem_mtx_);
        if (overlap || !inserted) {
            if (!overlap) {
                static std::atomic<bool> s_logged_map_full{false};
                if (!s_logged_map_full.exchange(true, std::memory_order_relaxed)) {
                    platform::Log("kernel: MapMemory FAIL | mem_regions_ full (%zu)", kMaxMemRegions);
                }
            }
            state.x[0] = kResultInvalidState;
            return true;
        }
        constexpr uint64_t kU = memory::kUnitSize;
        bool can_alias = false;
        if ((dst & (kU - 1)) == 0 && (src & (kU - 1)) == 0 && (sz & (kU - 1)) == 0) {
            pthread_mutex_lock(&mem_mtx_);
            can_alias = CanAliasRangeLocked(src, sz);
            pthread_mutex_unlock(&mem_mtx_);
        }
        bool ok = false;
        if (can_alias) {
            ok = AliasHeapRangeToFastmem(dst, src, sz);
            if (ok) {
                pthread_mutex_lock(&mem_mtx_);
                if (hw_alias_count_ < kMaxHwAliases) {
                    hw_aliases_[hw_alias_count_++] = {dst, src, sz};
                }
                if (recorder_ != nullptr) {
                    recorder_->AddHwAliasRange(dst, src, sz);
                }
                pthread_mutex_unlock(&mem_mtx_);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst, sz);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), src, sz);
            }
        } else {
            ok = EnsureFastmemRangeMapped(dst, sz);
            if (ok && src != 0) {
                std::memcpy(fastmem_base_ + dst, fastmem_base_ + src, sz);
                cpu::MarkGuestDirtyPages(ActiveDirtyPages(), dst, sz);
            }
        }
        if (ok) {
            static uint32_t s_big_map_logs = 0;
            if (sz >= 1024u * 1024u && s_big_map_logs < 16u) {
                ++s_big_map_logs;
                platform::Log("kernel: MapMemory dst=0x%llx src=0x%llx sz=%.1f MiB (%s)",
                              static_cast<unsigned long long>(dst), static_cast<unsigned long long>(src),
                              static_cast<double>(sz) / (1024.0 * 1024.0), can_alias ? "hw-alias" : "copy");
            }
        } else {
            pthread_mutex_lock(&mem_mtx_);
            (void)RemoveMemoryRegionRangeLocked(dst, sz, 11);
            pthread_mutex_unlock(&mem_mtx_);
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcUnmapMemory: {
        const uint64_t dst = state.x[0];
        const uint64_t src = state.x[1];
        const size_t sz = static_cast<size_t>(state.x[2]);
        if (dst == 0 || sz == 0 || dst + sz < dst) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        pthread_mutex_lock(&mem_mtx_);
        const bool valid_region = IsRangeCoveredByTypeLocked(dst, sz, 11);
        pthread_mutex_unlock(&mem_mtx_);
        if (!valid_region) {
            static uint32_t s_bad_unmap_logs = 0;
            if (s_bad_unmap_logs < 8u) {
                ++s_bad_unmap_logs;
                platform::Log("kernel: UnmapMemory reject uncovered range dst=0x%llx src=0x%llx sz=0x%zx",
                              static_cast<unsigned long long>(dst), static_cast<unsigned long long>(src), sz);
            }
            state.x[0] = kResultInvalidState;
            return true;
        }
        const bool aliased = IsHeapAliasedVa(dst);
        if (!aliased && src != 0 && sz <= 0x10000000ull) {
            std::memcpy(fastmem_base_ + src, fastmem_base_ + dst, sz);
            cpu::MarkGuestDirtyPages(ActiveDirtyPages(), src, sz);
        }
        const bool should_release = aliased || (src != 0 && sz <= 0x10000000ull);
        if (should_release) {
            const uint64_t kU = memory::kUnitSize;
            const uint64_t start_u = (dst + kU - 1) & ~(kU - 1);
            const uint64_t end_u = (dst + sz) & ~(kU - 1);
            if (end_u > start_u) {
                ipc_.OnCpuMemoryUnmap(start_u, end_u - start_u);
            }
        }
        // Keep the region removal and fastmem release under the same mem_mtx_ acquisition so no concurrent
        // svcMapMemory can reuse dst while its old PTEs/pins are still being torn down.
        pthread_mutex_lock(&mem_mtx_);
        const bool removed = RemoveMemoryRegionRangeLocked(dst, sz, 11);
        if (removed) {
            RemoveHwAliasSubrangeLocked(dst, sz);
            if (should_release) {
                ReleaseFastmemRangeLocked(dst, sz);
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        state.x[0] = removed ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcExitProcess:
        platform::Log("kernel: guest called svcExitProcess on core %u", state.core_id);
        guest_exited_process_.store(true, std::memory_order_release);
        RequestStop();
        return false;

    case kSvcQueryMemory: {
        // x0 = MemoryInfo* out_va, x2 = query_addr
        struct HorizonMemoryInfo {
            uint64_t base_addr;
            uint64_t size;
            uint32_t type;
            uint32_t attr;
            uint32_t perm;
            uint32_t ipc_ref;
            uint32_t device_ref;
            uint32_t pad;
        };
        const uint64_t out_va = state.x[0];
        const uint64_t addr = state.x[2];
        HorizonMemoryInfo info{};
        bool found = false;
        if (addr >= kHeapBaseVa && addr < kHeapBaseVa + heap_mapped_units_ * memory::kUnitSize) {
            info.base_addr = kHeapBaseVa;
            info.size = heap_mapped_units_ * memory::kUnitSize;
            info.type = 5; // Heap
            info.perm = 3; // RW
            pthread_mutex_lock(&mem_mtx_);
            ApplyMemoryAttributeQueryLocked(addr, &info.base_addr, &info.size, &info.attr, &info.perm);
            pthread_mutex_unlock(&mem_mtx_);
            found = true;
        } else {
            pthread_mutex_lock(&mem_mtx_);
            if (!mem_regions_.empty()) {
                if (mem_regions_disjoint_) {
                    size_t lo = 0;
                    size_t hi = mem_regions_.size();
                    while (lo < hi) {
                        const size_t mid = lo + (hi - lo) / 2;
                        if (mem_regions_[mid].base <= addr) lo = mid + 1;
                        else hi = mid;
                    }
                    if (lo > 0 && addr < mem_regions_[lo - 1].base + mem_regions_[lo - 1].size) {
                        const auto& r = mem_regions_[lo - 1];
                        info.base_addr = r.base;
                        info.size = r.size;
                        info.type = r.type;
                        info.perm = r.perm;
                    } else {
                        const uint64_t prev_end = (lo > 0) ? (mem_regions_[lo - 1].base + mem_regions_[lo - 1].size) : 0;
                        info.base_addr = prev_end;
                        info.size = (lo < mem_regions_.size())
                                        ? (mem_regions_[lo].base - prev_end)
                                        : ((0x8000000000ull > prev_end) ? (0x8000000000ull - prev_end) : 0x10000);
                        info.type = 0; // Free / Unmapped
                        info.perm = 0;
                    }
                    found = true;
                } else {
                    uint64_t prev_end = 0;
                    for (const auto& r : mem_regions_) {
                        if (addr < r.base) {
                            info.base_addr = prev_end;
                            info.size = r.base - prev_end;
                            info.type = 0; // Free / Unmapped
                            info.perm = 0;
                            found = true;
                            break;
                        }
                        if (addr >= r.base && addr < r.base + r.size) {
                            info.base_addr = r.base;
                            info.size = r.size;
                            info.type = r.type;
                            info.perm = r.perm;
                            found = true;
                            break;
                        }
                        if (r.base + r.size > prev_end) prev_end = r.base + r.size;
                    }
                    if (!found) {
                        info.base_addr = prev_end;
                        info.size = (0x8000000000ull > prev_end) ? (0x8000000000ull - prev_end) : 0x10000;
                        info.type = 0; // Free / Unmapped
                        info.perm = 0;
                        found = true;
                    }
                }
            }
            if (found && info.type != 0u) {
                ApplyMemoryAttributeQueryLocked(addr, &info.base_addr, &info.size, &info.attr, &info.perm);
            }
            pthread_mutex_unlock(&mem_mtx_);
        }
        if (!found) {
            info.base_addr = addr & ~0xFFFull;
            info.size = 0x10000;
            info.type = 3; // CodeStatic
            info.perm = 5; // RX
        }
        std::memcpy(fastmem_base_ + out_va, &info, sizeof(info));
        state.x[0] = kResultSuccess;
        state.x[1] = 0; // page_info
        return true;
    }

    case kSvcCreateThread: {
        // x1 = entry, x2 = arg, x3 = stack_top, x4 = prio, x5 = core_id
        pthread_mutex_lock(&thread_mtx_);
        if (!tls_pool_mapped_ && guest_mem_ != nullptr) {
            bool ok = true;
            for (size_t u = 0; u < kThreadTlsUnits; ++u) {
                if (!guest_mem_->EnsureWarm(thread_tls_first_unit_ + u) ||
                    !guest_mem_->MapFastmemUnit(kThreadTlsBaseVa + u * memory::kUnitSize, thread_tls_first_unit_ + u)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                std::memset(fastmem_base_ + kThreadTlsBaseVa, 0, memory::kUnitSize * kThreadTlsUnits);
                tls_pool_mapped_ = true;
            }
        }
        // Reap slots whose handle was closed while the thread was still running and that have exited since.
        for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
            auto& t = guest_threads_[i];
            if (t.used && t.closed && t.started && __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) {
                FreeThreadSlotLocked(i);
            }
        }
        uint32_t handle = 0;
        for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
            if (!guest_threads_[i].used) {
                guest_threads_[i].used = true;
                guest_threads_[i].started = false;
                guest_threads_[i].joined = false;
                guest_threads_[i].closed = false;
                guest_threads_[i].last_break_reason = 0;
                guest_threads_[i].last_break_res = 0;
                guest_threads_[i].hit_break = false;
                guest_threads_[i].hit_exit_svc = false;
                guest_threads_[i].handle.exit_reason = cpu::HaltReason::None;
                guest_threads_[i].core_mask = 0x3Fu;
                guest_threads_[i].handle.finished = false; // else a reused slot reads as exited until SpawnThread
                // A reused slot must look like a fresh thread: clean TLS and no stale cancel flag.
                if (tls_pool_mapped_) std::memset(fastmem_base_ + kThreadTlsBaseVa + i * 0x1000ull, 0, 0x1000);
                pthread_mutex_lock(&event_mtx_);
                sync_cancelled_[i] = false;
                pthread_mutex_unlock(&event_mtx_);
                guest_threads_[i].entry_pc = state.x[1];
                guest_threads_[i].arg0 = state.x[2];
                guest_threads_[i].sp = state.x[3];
                guest_threads_[i].tls_va = tls_pool_mapped_ ? (kThreadTlsBaseVa + i * 0x1000ull) : 0ull;
                guest_threads_[i].priority = static_cast<int32_t>(state.x[4]);
                __atomic_store_n(&guest_threads_[i].inherited_prio, 64, __ATOMIC_RELEASE);
                __atomic_store_n(&guest_threads_[i].waiting_mutex_owner, 0u, __ATOMIC_RELEASE);
                const int32_t cid = static_cast<int32_t>(state.x[5]);
                // Horizon OS (KThread::Initialize / svcCreateThread): IdealCoreUseProcessValue (-2)
                // maps to the process default core (core 0) with a single-core affinity mask (1 << core_id);
                // only explicit svcSetThreadCoreMask widens core_mask.
                const uint32_t init_core = (cid >= 0 && cid < 6) ? static_cast<uint32_t>(cid) : 0u;
                __atomic_store_n(&guest_threads_[i].core_id, init_core, __ATOMIC_RELEASE);
                __atomic_store_n(&guest_threads_[i].core_mask, 1ull << init_core, __ATOMIC_RELEASE);
                guest_threads_[i].gen = static_cast<uint8_t>((guest_threads_[i].gen + 1u) & 0xFFu);
                handle = 0x30000u | (static_cast<uint32_t>(guest_threads_[i].gen) << 8) | i;
                __atomic_store_n(&guest_threads_[i].open_handle, handle, __ATOMIC_RELEASE);
                if (tls_pool_mapped_) {
                    // Horizon NX2 ThreadLocalRegion::current_thread_handle (+0x110)
                    std::memcpy(fastmem_base_ + guest_threads_[i].tls_va + 0x110, &handle, sizeof(handle));
                }
                platform::Log("kernel: CreateThread(h=0x%x entry=0x%llx arg=0x%llx sp=0x%llx prio=%d cid=%d->core=%u mask=0x%llx)",
                              handle, static_cast<unsigned long long>(guest_threads_[i].entry_pc),
                              static_cast<unsigned long long>(guest_threads_[i].arg0),
                              static_cast<unsigned long long>(guest_threads_[i].sp),
                              guest_threads_[i].priority, cid, guest_threads_[i].core_id,
                              static_cast<unsigned long long>(guest_threads_[i].core_mask));
                break;
            }
        }
        pthread_mutex_unlock(&thread_mtx_);
        if (handle == 0) {
            static std::atomic<bool> logged_full{false};
            if (!logged_full.exchange(true, std::memory_order_relaxed)) {
                platform::Log("kernel: CreateThread FAIL | all %zu thread slots in use", kMaxGuestThreads);
            }
        }
        state.x[0] = handle != 0 ? kResultSuccess : kResultInvalidState;
        state.x[1] = handle;
        return true;
    }

    case kSvcStartThread: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int slot = DecodeThreadHandle(h);
        if (slot < 0) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        auto& t = guest_threads_[slot];
        if (!t.used || t.started) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        t.started = true;
        const bool ok = SpawnThread(t.handle, t.core_id, t.entry_pc, t.sp, t.arg0, 0, t.tls_va);
        if (!ok) t.started = false; // no host thread: keep the slot closable/reusable
        // Defense-in-depth on non-timesharing SCHED_FIFO: if the new child targets the
        // caller's own virtual core, yield once while the virtual core is unlocked so the
        // child enters GuestThreadEntry before a synchronous HLE burst can starve it.
        if (ok && (t.core_mask & (1ull << (state.core_id % 6u))) != 0u) {
            sched_yield();
        }
        state.x[0] = ok ? kResultSuccess : kResultInvalidState;
        return true;
    }

    case kSvcMapSharedMemory: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const uint64_t addr = state.x[1];
        const size_t size = static_cast<size_t>(state.x[2]);
        if (h == IpcHle::kHidShmemHandle && (addr & (memory::kUnitSize - 1)) == 0) {
            const uint64_t rc = ipc_.MapSharedMemory(h, addr, size);
            if (rc == kResultSuccess) {
                RegisterMemoryRegion(addr, size, 6, 3); // SharedMemory RW
            }
            state.x[0] = rc;
            return true;
        }
        if (h >= 0x20000u && h < 0x20100u && addr != 0 && size != 0) {
            const bool ok = EnsureFastmemRangeMapped(addr, size);
            if (ok) {
                ipc_.PopulateSharedMemory(h, addr, size);
                RegisterMemoryRegion(addr, size, 6, 3); // SharedMemory RW
            }
            state.x[0] = ok ? kResultSuccess : kResultInvalidState;
            return true;
        }
        state.x[0] = ipc_.MapSharedMemory(h, addr, size);
        return true;
    }

    case 0x80u: { // Switch 2 SetMemoryAttribute (GpuAccessible) — PS5 unified memory is natively GPU-accessible
        const uint64_t addr = state.x[0];
        const uint64_t sz = state.x[1];
        const uint32_t mask = static_cast<uint32_t>(state.x[2]);
        const uint32_t val = static_cast<uint32_t>(state.x[3]);
        if (sz > 0 && addr + sz > addr && ((addr | sz) & 0xFFFull) == 0ull) {
            const uint32_t eff_mask = (mask != 0u) ? mask : UINT32_MAX;
            const uint32_t eff_val = (mask != 0u) ? val : 1u;
            pthread_mutex_lock(&mem_mtx_);
            UpdateSpanLocked(mem_svc80_spans_, addr, sz, eff_mask, eff_val);
            has_mem_meta_spans_.store(1u, std::memory_order_release);
            pthread_mutex_unlock(&mem_mtx_);
            ipc_.NotifyCpuMemMetaChanged();
            static std::atomic<uint32_t> s_svc80_logs{0};
            if (s_svc80_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: Svc0x80 va=0x%llx sz=0x%llx x2=0x%x x3=0x%x",
                              static_cast<unsigned long long>(addr), static_cast<unsigned long long>(sz), mask, val);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcUnmapSharedMemory: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const uint64_t addr = state.x[1];
        const size_t size = static_cast<size_t>(state.x[2]);
        if (h >= 0x20000u && h < 0x20100u && addr != 0 && size != 0 && addr + size >= addr) {
            pthread_mutex_lock(&mem_mtx_);
            (void)RemoveMemoryRegionRangeLocked(addr, size, 6);
            pthread_mutex_unlock(&mem_mtx_);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitSynchronization: {
        // x1 = handles_va, x2 = count, x3 = timeout_ns
        const uint64_t handles_va = state.x[1];
        const uint32_t count = static_cast<uint32_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        const size_t cur_slot =
            (state.tpidrro_el0 >= kThreadTlsBaseVa &&
             state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                : kMaxGuestThreads;

        // Horizon nn::os::WaitAny calls WaitSynchronization(count=0) for user-space MultiWait
        // and wakes it via svcCancelSynchronization(thread_handle) -> ResultCancelled (0xEC01)!
        if (count == 0 || handles_va == 0) {
            // Horizon KSynchronizationObject::Wait checks timeout==0 before consuming wait_cancelled.
            if (timeout_ns == 0) {
                state.x[0] = kResultTimedOut;
                state.x[1] = 0;
                return true;
            }
            pthread_mutex_lock(&event_mtx_);
            if (sync_cancelled_[cur_slot]) {
                sync_cancelled_[cur_slot] = false;
                pthread_mutex_unlock(&event_mtx_);
                state.x[0] = kResultCancelled;
                state.x[1] = 0;
                return true;
            }
            const int64_t deadline = (timeout_ns > 0)
                                         ? static_cast<int64_t>(platform::NowNs()) + timeout_ns
                                         : INT64_MAX;
            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (sync_cancelled_[cur_slot]) {
                    sync_cancelled_[cur_slot] = false;
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultCancelled;
                    state.x[1] = 0;
                    return true;
                }
                if (timeout_ns < 0) {
                    MARIACHII_COND_WAIT(&event_cv_, &event_mtx_, "WaitSync_Zero");
                    continue;
                }
                const int64_t now_ns = static_cast<int64_t>(platform::NowNs());
                if (timeout_ns > 0 && now_ns >= deadline) {
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultTimedOut;
                    state.x[1] = 0;
                    return true;
                }
                const int64_t rem_ns = deadline - now_ns;
                constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
                constexpr int64_t kSpinWindowNs = 220'000ll;
                const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
                if (can_spin && rem_ns <= kSpinWindowNs) {
                    pthread_mutex_unlock(&event_mtx_);
                    while (!stop_requested_.load(std::memory_order_acquire) &&
                           CanSpinOnCore(state.core_id) &&
                           static_cast<int64_t>(platform::NowNs()) < deadline) {
                        _mm_pause();
                    }
                    pthread_mutex_lock(&event_mtx_);
                    continue;
                }
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                int64_t wait_ns = rem_ns;
                if (can_spin && wait_ns > kSpinWindowNs) {
                    wait_ns -= 180'000ll;
                }
                if (wait_ns > 500'000'000ll) wait_ns = 500'000'000ll;
                ts.tv_sec += wait_ns / 1'000'000'000ll;
                ts.tv_nsec += wait_ns % 1'000'000'000ll;
                if (ts.tv_nsec >= 1'000'000'000l) {
                    ts.tv_sec += 1;
                    ts.tv_nsec -= 1'000'000'000l;
                }
                MARIACHII_COND_TIMEDWAIT(&event_cv_, &event_mtx_, &ts, "WaitSync_ZeroTimed");
            }
            pthread_mutex_unlock(&event_mtx_);
            return false;
        }
        const auto* handles = reinterpret_cast<const uint32_t*>(fastmem_base_ + handles_va);
        const uint32_t first_h = handles[0];
        if (state.tpidrro_el0 == kThreadTlsBaseVa + 0x1000ull) {
            static uint32_t s_t1_ws_logs = 0u;
            if (s_t1_ws_logs < 8u) {
                ++s_t1_ws_logs;
                platform::Log("kernel[t1]: WaitSync(h0=0x%x, count=%u, timeout=%lld) lr=0x%llx",
                              first_h, count, static_cast<long long>(timeout_ns),
                              static_cast<unsigned long long>(state.x[30]));
            }
        }
        // Thread handles are waited on like events (signaled when the thread exits), honouring the
        // timeout and the other handles in the list. This used to be a blocking join on handles[0].
        bool has_event = false;
        for (uint32_t i = 0; i < count; ++i) {
            if (IsThreadHandle(handles[i])) {
                if (DecodeThreadHandle(handles[i]) < 0) {
                    state.x[0] = kResultInvalidHandle;
                    state.x[1] = 0;
                    return true;
                }
                has_event = true;
                if (ThreadHandleSignaled(handles[i])) {
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            }
            if (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents) {
                has_event = true;
                if (event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire)) {
                    state.x[0] = kResultSuccess;
                    state.x[1] = i;
                    return true;
                }
            }
        }
        if (has_event) {
            if (timeout_ns == 0) {
                state.x[0] = kResultTimedOut;
                state.x[1] = 0;
                return true;
            }
            pthread_mutex_lock(&event_mtx_);
            if (sync_cancelled_[cur_slot]) {
                sync_cancelled_[cur_slot] = false;
                pthread_mutex_unlock(&event_mtx_);
                state.x[0] = kResultCancelled;
                state.x[1] = 0;
                return true;
            }
            const int64_t deadline = (timeout_ns > 0)
                                         ? static_cast<int64_t>(platform::NowNs()) + timeout_ns
                                         : INT64_MAX;
            while (!stop_requested_.load(std::memory_order_acquire)) {
                if (sync_cancelled_[cur_slot]) {
                    sync_cancelled_[cur_slot] = false;
                    pthread_mutex_unlock(&event_mtx_);
                    state.x[0] = kResultCancelled;
                    state.x[1] = 0;
                    return true;
                }
                for (uint32_t i = 0; i < count; ++i) {
                    if (IsThreadHandle(handles[i])) {
                        if (DecodeThreadHandle(handles[i]) < 0) {
                            pthread_mutex_unlock(&event_mtx_);
                            state.x[0] = kResultInvalidHandle;
                            state.x[1] = 0;
                            return true;
                        }
                        if (ThreadHandleSignaled(handles[i])) {
                            pthread_mutex_unlock(&event_mtx_);
                            state.x[0] = kResultSuccess;
                            state.x[1] = i;
                            return true;
                        }
                    }
                    if (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents &&
                        event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire)) {
                        pthread_mutex_unlock(&event_mtx_);
                        state.x[0] = kResultSuccess;
                        state.x[1] = i;
                        return true;
                    }
                }
                if (timeout_ns < 0) {
                    MARIACHII_COND_WAIT(&event_cv_, &event_mtx_, "WaitSync_Event");
                } else {
                    const int64_t now_ns = static_cast<int64_t>(platform::NowNs());
                    if (now_ns >= deadline) {
                        pthread_mutex_unlock(&event_mtx_);
                        state.x[0] = kResultTimedOut;
                        state.x[1] = 0;
                        return true;
                    }
                    const int64_t rem_ns = deadline - now_ns;
                    constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
                    constexpr int64_t kSpinWindowNs = 220'000ll;
                    const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
                    if (can_spin && rem_ns <= kSpinWindowNs) {
                        pthread_mutex_unlock(&event_mtx_);
                        while (!stop_requested_.load(std::memory_order_acquire)) {
                            for (uint32_t i = 0; i < count; ++i) {
                                if ((IsThreadHandle(handles[i]) && ThreadHandleSignaled(handles[i])) ||
                                    (handles[i] >= 0x50000u && handles[i] < 0x50000u + kMaxEvents &&
                                     event_signaled_[handles[i] - 0x50000u].load(std::memory_order_acquire))) {
                                    state.x[0] = kResultSuccess;
                                    state.x[1] = i;
                                    return true;
                                }
                            }
                            if (!CanSpinOnCore(state.core_id)) break;
                            if (static_cast<int64_t>(platform::NowNs()) >= deadline) break;
                            _mm_pause();
                        }
                        pthread_mutex_lock(&event_mtx_);
                        continue;
                    }
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    int64_t wait_ns = rem_ns;
                    if (can_spin && wait_ns > kSpinWindowNs) {
                        wait_ns -= 180'000ll;
                    }
                    if (wait_ns > 500'000'000ll) wait_ns = 500'000'000ll;
                    ts.tv_sec += wait_ns / 1'000'000'000ll;
                    ts.tv_nsec += wait_ns % 1'000'000'000ll;
                    if (ts.tv_nsec >= 1'000'000'000l) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1'000'000'000l;
                    }
                    MARIACHII_COND_TIMEDWAIT(&event_cv_, &event_mtx_, &ts, "WaitSync_EventTimed");
                }
            }
            pthread_mutex_unlock(&event_mtx_);
            return false;
        }
        static std::atomic<uint32_t> s_untracked_wait_logs{0};
        if (s_untracked_wait_logs.fetch_add(1u, std::memory_order_relaxed) < 8u) {
            platform::Log("kernel[core %u]: WaitSync UNTRACKED h0=0x%x count=%u timeout=%lld lr=0x%llx",
                          state.core_id, first_h, count, static_cast<long long>(timeout_ns),
                          static_cast<unsigned long long>(state.x[30]));
        }
        if (first_h == 0u) {
            state.x[0] = 0xE401ull; // Kernel::ResultInvalidHandle
            state.x[1] = 0;
            return true;
        }
        state.x[0] = kResultSuccess;
        state.x[1] = 0;
        return true;
    }

    case kSvcGetInfo: {
        // x1 = info_type, x2 = handle, x3 = sub_id
        const uint32_t info_type = static_cast<uint32_t>(state.x[1]);
        const uint64_t sub_id = state.x[3];
        uint64_t val = 0;
        switch (info_type) {
        case 0: val = allowed_core_mask_; break;                     // CoreMask
        case 1: val = 0x0000FFFFFFFFFFFFull; break;                  // PriorityMask
        case 2: val = kAliasBaseVa; break;                           // AliasRegionAddress
        case 3: val = kAliasRegionSize; break;                       // AliasRegionSize (8 GiB)
        case 4: val = kHeapBaseVa; break;                            // HeapRegionAddress
        case 5: val = kHeapRegionSize; break;                        // HeapRegionSize (8 GiB)
        case 6: val = guest_total_mem_; break;                        // TotalMemorySize (default 9809 MiB)
        case 7: { // UsedMemorySize
            const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
            val = (used < guest_total_mem_) ? used : guest_total_mem_;
            break;
        }
        case 8: val = 0; break;                                      // DebuggerAttached
        case 9: val = 0; break;                                      // ResourceLimit
        case 10: val = 0; break;                                     // IdleTickCount
        case 11: val = 0x9e3779b97f4a7c15ull ^ (sub_id * 0x100000001b3ull) ^ state.pc; break; // RandomEntropy
        case 12: val = 0x08000000ull; break;                         // AslrRegionAddress
        case 13: val = 0x3800000000ull; break;                       // AslrRegionSize (224 GiB, inside 256 GiB fastmem)
        case 14: val = kStackRegionVa; break;                         // StackRegionAddress
        case 15: val = kStackRegionSize; break;                       // StackRegionSize (512 MiB)
        case 16: val = system_resource_size_; break;                  // SystemResourceSizeTotal
        case 17: val = 0; break;                                     // SystemResourceSizeUsed
        case 18: val = program_id_; break;                            // ProgramId (main.npdm)
        case 20: val = kUserExceptionCtxVa; break;                    // UserExceptionContextAddress
        case 21: val = (guest_total_mem_ > system_resource_size_) ? (guest_total_mem_ - system_resource_size_) : 0ull; break; // TotalNonSystemMemorySize
        case 22: { // UsedNonSystemMemorySize
            const uint64_t used = (heap_mapped_units_ + lazy_phys_mapped_units_) * memory::kUnitSize;
            val = (used < guest_total_mem_) ? used : guest_total_mem_;
            break;
        }
        case 23: val = 1; break;                                     // IsApplication
        case 24: val = 96; break;                                    // FreeThreadCount
        case 26: val = 1; break;                                     // IsSvcPermitted
        case 28: val = 0; break;                                     // AliasRegionExtraSize
        case 29: val = kAliasBaseVa + kAliasRegionSize / 2; break;   // Nx2RegionAddress (VAMM)
        case 30: val = kAliasRegionSize / 2; break;                  // Nx2RegionSize (32 GiB)
        case 31: val = 0; break;                                     // Nx2RemoteMemorySize
        case 32: val = 0; break;                                     // Nx2RemoteMemoryUsed
        case 33: val = 0x1000ull; break;                             // Nx2VammSize (4 KiB granule)
        default: val = 0; break;
        }
        if (info_type == 6 || info_type == 7 || info_type == 16 || info_type == 17 ||
            info_type == 21 || info_type == 22 || (info_type >= 29 && info_type <= 33)) {
            static uint32_t s_gi_logs = 0;
            if (s_gi_logs < 32u) {
                ++s_gi_logs;
                platform::Log("kernel: GetInfo(type=%u sub=%llu) -> 0x%llx (%.1f MiB)",
                              info_type, static_cast<unsigned long long>(sub_id),
                              static_cast<unsigned long long>(val),
                              static_cast<double>(val) / (1024.0 * 1024.0));
            }
        }
        state.x[0] = kResultSuccess;
        state.x[1] = val;
        return true;
    }

    case kSvcGetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        int32_t prio = main_thread_prio_;
        if (h == 0xFFFF8000u) {
            prio = CurrentThreadPriority(state);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) prio = guest_threads_[slot].priority;
        }
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(static_cast<uint32_t>(prio));
        return true;
    }

    case kSvcSetThreadPriority: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int32_t prio = static_cast<int32_t>(state.x[1]);
        if (h == 0xFFFF8000u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                if (guest_threads_[slot].used) guest_threads_[slot].priority = prio;
            } else {
                main_thread_prio_ = prio;
            }
            scePthreadSetprio(pthread_self(), HorizonToPs5Prio(prio));
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                __atomic_store_n(&guest_threads_[slot].priority, prio, __ATOMIC_RELEASE);
                if (guest_threads_[slot].started) {
                    scePthreadSetprio(guest_threads_[slot].handle.host_thread, HorizonToPs5Prio(prio));
                }
                WakeCoresInMask(__atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE));
            } else {
                main_thread_prio_ = prio;
                scePthreadSetprio(pthread_self(), HorizonToPs5Prio(prio));
                WakeCoresInMask(__atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[2]);
        uint32_t ideal_u = 0;
        uint64_t mask = 0x1u;
        if (h == 0xFFFF8000u) {
            CurrentThreadIdealAndMask(state, &ideal_u, &mask);
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                ideal_u = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
                mask = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE);
            } else {
                ideal_u = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
                mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            }
        }
        state.x[0] = kResultSuccess;
        state.x[1] = static_cast<uint64_t>(ideal_u);
        state.x[2] = mask;
        return true;
    }

    case kSvcSetThreadCoreMask: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        const int32_t ideal = static_cast<int32_t>(state.x[1]);
        const uint64_t mask = state.x[2];
        int slot = -1;
        if (h == 0xFFFF8000u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                if (guest_threads_[idx].used) slot = static_cast<int>(idx);
            }
        } else {
            slot = DecodeThreadHandle(h);
        }
        auto apply_core_mask = [&](uint32_t cur_ideal, uint64_t cur_mask, uint32_t* out_ideal, uint64_t* out_mask) {
            uint32_t ni = cur_ideal % 6u;
            uint64_t nm = cur_mask & 0x3Fu;
            if (ideal == -2) {
                // Horizon IdealCoreUseProcessValue: pin to process default core (core 0)
                ni = 0u;
                nm = 1ull << 0u;
            } else {
                if (ideal >= 0 && ideal < 6) {
                    ni = static_cast<uint32_t>(ideal);
                }
                if ((mask & 0x3Fu) != 0u) {
                    nm = mask & 0x3Fu;
                    if ((nm & (1ull << ni)) == 0u) {
                        ni = static_cast<uint32_t>(__builtin_ctzll(nm));
                    }
                } else if (ideal >= 0 && ideal < 6) {
                    nm = 1ull << ni;
                }
            }
            if (nm == 0u) nm = 1ull << ni;
            *out_ideal = ni;
            *out_mask = nm;
        };
        uint64_t wake_mask = 0u;
        uint64_t evicted_mask = 0u;
        if (slot >= 0) {
            const uint32_t old_i = __atomic_load_n(&guest_threads_[slot].core_id, __ATOMIC_ACQUIRE);
            const uint64_t old_m = __atomic_load_n(&guest_threads_[slot].core_mask, __ATOMIC_ACQUIRE) & 0x3Fu;
            uint32_t ni = 0;
            uint64_t nm = 1u;
            apply_core_mask(old_i, old_m, &ni, &nm);
            __atomic_store_n(&guest_threads_[slot].core_id, ni, __ATOMIC_RELEASE);
            __atomic_store_n(&guest_threads_[slot].core_mask, nm, __ATOMIC_RELEASE);
            if (nm != old_m || ni != old_i) {
                wake_mask = old_m | nm;
                evicted_mask = old_m & ~nm;
            }
            static std::atomic<uint32_t> s_cm_logs{0};
            if (s_cm_logs.fetch_add(1, std::memory_order_relaxed) < 64u) {
                platform::Log("kernel: SetThreadCoreMask(slot=%d ideal=%d in_mask=0x%llx -> core=%u mask=0x%llx prio=%d)",
                              slot, ideal, static_cast<unsigned long long>(mask), ni,
                              static_cast<unsigned long long>(nm), guest_threads_[slot].priority);
            }
            const uint64_t hm = HostAffinityMaskForCoreMask(nm, ni);
            if (h == 0xFFFF8000u) {
                scePthreadSetaffinity(pthread_self(), hm);
            } else if (guest_threads_[slot].started) {
                scePthreadSetaffinity(guest_threads_[slot].handle.host_thread, hm);
            }
        } else {
            const uint32_t old_i = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE));
            const uint64_t old_m = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE) & 0x3Fu;
            uint32_t ni = 0;
            uint64_t nm = 1u;
            apply_core_mask(old_i, old_m, &ni, &nm);
            __atomic_store_n(&main_thread_ideal_core_, static_cast<int32_t>(ni), __ATOMIC_RELEASE);
            __atomic_store_n(&main_thread_core_mask_, nm, __ATOMIC_RELEASE);
            if (nm != old_m || ni != old_i) {
                wake_mask = old_m | nm;
                evicted_mask = old_m & ~nm;
            }
            scePthreadSetaffinity(pthread_self(), HostAffinityMaskForCoreMask(nm, ni));
        }
        if (evicted_mask != 0u) {
            for (uint32_t c = 0u; c < 6u; ++c) {
                if ((evicted_mask & (1ull << c)) == 0u) continue;
                CoreSched& cs = core_sched_[c];
                pthread_mutex_lock(&cs.mtx);
                if (cs.active_cnt > 0u) {
                    SetCorePreemptLocked(c, true);
                }
                pthread_mutex_unlock(&cs.mtx);
            }
        }
        if (wake_mask != 0u) {
            WakeCoresInMask(wake_mask);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetCurrentProcessorNumber:
        state.x[0] = state.core_id;
        return true;

    case kSvcSignalEvent: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            pthread_mutex_lock(&event_mtx_);
            event_signaled_[h - 0x50000u].store(true, std::memory_order_release);
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
            ipc_.OnSyncptRequestEvent(h);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcClearEvent:
    case kSvcResetSignal: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (h >= 0x50000u && h < 0x50000u + kMaxEvents) {
            event_signaled_[h - 0x50000u].store(false, std::memory_order_release);
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcCancelSynchronization: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        size_t target_slot = kMaxGuestThreads + 1u;
        if (h == 0xFFFF8000u) {
            target_slot =
                (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                 state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull)
                    ? static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12)
                    : kMaxGuestThreads;
        } else if (h == 0x00028001u) {
            target_slot = kMaxGuestThreads;
        } else {
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) target_slot = static_cast<size_t>(slot);
        }
        if (target_slot <= kMaxGuestThreads) {
            pthread_mutex_lock(&event_mtx_);
            sync_cancelled_[target_slot] = true;
            pthread_cond_broadcast(&event_cv_);
            pthread_mutex_unlock(&event_mtx_);
        } else {
            static std::atomic<uint32_t> s_bad_cancel{0};
            if (s_bad_cancel.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                platform::Log("kernel: CancelSynchronization UNMATCHED handle=0x%x lr=0x%llx",
                              h, static_cast<unsigned long long>(state.x[30]));
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcSetThreadActivity:
        state.x[0] = kResultSuccess;
        return true;

    case kSvcCreateTransferMemory: {
        const uint64_t addr = state.x[1];
        const uint64_t size = state.x[2];
        pthread_mutex_lock(&mem_mtx_);
        const uint32_t h = next_tmem_handle_++;
        for (size_t i = 0; i < kMaxTransferMems; ++i) {
            if (tmem_entries_[i].handle == 0) {
                tmem_entries_[i] = {h, addr, size};
                break;
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        state.x[0] = kResultSuccess;
        state.x[1] = h;
        return true;
    }

    case kSvcArbitrateLock: {
        // x0 = wait_thread_handle, x1 = address, x2 = tag
        state.x[0] = AcquireGuestMutex(state.x[1], static_cast<uint32_t>(state.x[2]), state,
                                       static_cast<uint32_t>(state.x[0]));
        return true;
    }

    case kSvcArbitrateUnlock: {
        ReleaseGuestMutex(state.x[0], &state);
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitProcessWideKeyAtomic: {
        // x0 = mutex_addr, x1 = cv_addr, x2 = tag, x3 = timeout_ns
        const uint64_t mutex_addr = state.x[0];
        const uint64_t cv_addr = state.x[1];
        const uint32_t tag = static_cast<uint32_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        auto* cv_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + cv_addr);
        bool timed_out = false;
        CvBucket& cb = CvBucketFor(cv_addr);
        pthread_mutex_lock(&cb.mtx);
        const int32_t cur_prio = CurrentThreadPriority(state);
        CvWaiter node{cv_addr, cur_prio, false, nullptr, nullptr};
        if (timeout_ns != 0) {
            node.prev = cb.tail;
            if (cb.tail != nullptr) cb.tail->next = &node;
            else cb.head = &node;
            cb.tail = &node;
            // Horizon kernel sets *cv_addr = 1 (has_waiters) BEFORE releasing *mtx so userspace SignalCV calls SVC!
            cv_word->store(1u, std::memory_order_release);
        }
        // Strict lock hierarchy: cv_bucket -> mtx_bucket (never reversed), zero global lock contention!
        ReleaseGuestMutex(mutex_addr, &state);
        if (timeout_ns == 0) {
            timed_out = true;
        } else {
            const uint64_t deadline = (timeout_ns > 0) ? (platform::NowNs() + static_cast<uint64_t>(timeout_ns)) : UINT64_MAX;
            while (!node.signaled && !stop_requested_.load(std::memory_order_acquire)) {
                if (timeout_ns < 0) {
                    MARIACHII_COND_WAIT(&cb.cv, &cb.mtx, "WaitProcessWideKey");
                    continue;
                }
                const uint64_t now_ns = platform::NowNs();
                if (now_ns >= deadline) {
                    timed_out = true;
                    break;
                }
                const uint64_t rem_ns = deadline - now_ns;
                constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
                constexpr uint64_t kSpinWindowNs = 220'000ull;
                const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(state.core_id));
                if (can_spin && rem_ns <= kSpinWindowNs) {
                    pthread_mutex_unlock(&cb.mtx);
                    while (!__atomic_load_n(&node.signaled, __ATOMIC_ACQUIRE) &&
                           !stop_requested_.load(std::memory_order_acquire) &&
                           CanSpinOnCore(state.core_id) &&
                           platform::NowNs() < deadline) {
                        _mm_pause();
                    }
                    pthread_mutex_lock(&cb.mtx);
                    continue;
                }
                struct timespec ts {};
                clock_gettime(CLOCK_REALTIME, &ts);
                uint64_t wait_ns = rem_ns;
                if (can_spin && wait_ns > kSpinWindowNs) {
                    wait_ns -= 180'000ull;
                }
                if (wait_ns > 500'000'000ull) wait_ns = 500'000'000ull;
                ts.tv_sec += static_cast<time_t>(wait_ns / 1'000'000'000ull);
                ts.tv_nsec += static_cast<long>(wait_ns % 1'000'000'000ull);
                if (ts.tv_nsec >= 1000000000) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000; }
                MARIACHII_COND_TIMEDWAIT(&cb.cv, &cb.mtx, &ts, "WaitProcessWideKeyTimed");
            }
            if (node.prev != nullptr) node.prev->next = node.next;
            else cb.head = node.next;
            if (node.next != nullptr) node.next->prev = node.prev;
            else cb.tail = node.prev;
            bool any_left = false;
            for (CvWaiter* w = cb.head; w != nullptr; w = w->next) {
                if (w->cv_addr == cv_addr && !w->signaled) {
                    any_left = true;
                    break;
                }
            }
            if (!any_left) cv_word->store(0u, std::memory_order_release);
        }
        pthread_mutex_unlock(&cb.mtx);
        // Horizon ABI: svcWaitProcessWideKeyAtomic only re-acquires the mutex on ResultSuccess.
        // On ResultTimedOut, userspace (nn::os::TimedWaitConditionVariable) re-acquires it itself.
        if (!timed_out && !stop_requested_.load(std::memory_order_acquire)) {
            (void)AcquireGuestMutex(mutex_addr, tag, state);
        }
        state.x[0] = timed_out ? kResultTimedOut : kResultSuccess;
        return true;
    }

    case kSvcSignalProcessWideKey: {
        SignalProcessWideKeyImpl(state.x[0], static_cast<int32_t>(state.x[1]));
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetSystemTick: {
        const uint64_t hz = jit_ ? jit_->GuestCounterHz() : cpu::A64Jit::kSwitch2CounterHz;
        state.x[0] = jit_ ? jit_->CurrentGuestTick()
                          : static_cast<uint64_t>((static_cast<unsigned __int128>(platform::NowNs()) * hz) / 1'000'000'000ull);
        return true;
    }

    case kSvcSendSyncRequestWithUserBuffer: {
        // x0 = buf_va, x1 = buf_size, x2 = session_handle
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[2]), state.x[0]);
        return true;
    }

    case kSvcGetThreadId: {
        const uint32_t h = static_cast<uint32_t>(state.x[1]);
        state.x[0] = kResultSuccess;
        if (h == 0xFFFF8000u || h == 0xFFFF8001u || h == 0x00028001u) {
            if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
                state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
                const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
                state.x[1] = 0x30000ull | (static_cast<uint64_t>(guest_threads_[slot].gen) << 8) | slot;
            } else {
                state.x[1] = 1ull;
            }
        } else {
            state.x[1] = static_cast<uint64_t>(h);
        }
        return true;
    }

    case kSvcBreak: {
        auto can_read_break_va = [&](uint64_t gva, size_t len) -> bool {
            if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize ||
                len > memory::kFastmemSize - gva) {
                return false;
            }
#ifndef MARIACHII_HOST_BUILD
            uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
            const uintptr_t end_req = cur + len;
            while (cur < end_req) {
                void* seg_start = nullptr;
                void* seg_end = nullptr;
                uint32_t prot = 0;
                if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                    return false;
                }
                if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
                const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                if (se <= cur) return false;
                cur = se;
            }
            return true;
#else
            return (gva >= loader::MultiNsoLoader::kBaseVa && gva < loader::MultiNsoLoader::kCodeRegionEndVa) ||
                   (gva >= kStackRegionVa && gva < kStackRegionVa + kStackRegionSize);
#endif
        };
        const uint32_t reason = static_cast<uint32_t>(state.x[0]);
        uint32_t res_word = 0;
        if (state.x[2] == 4 && can_read_break_va(state.x[1], 4)) {
            std::memcpy(&res_word, fastmem_base_ + state.x[1], 4);
        }
        platform::Log("kernel: svcBreak(reason=0x%x, info1=0x%llx, info2=0x%llx, res=0x%08x mod=%u desc=%u) core=%u pc=0x%llx lr=0x%llx sp=0x%llx x19=0x%llx tls=0x%llx",
                      reason, static_cast<unsigned long long>(state.x[1]),
                      static_cast<unsigned long long>(state.x[2]),
                      res_word, res_word & 0x1FFu, (res_word >> 9) & 0x1FFFu,
                      state.core_id, static_cast<unsigned long long>(state.pc),
                      static_cast<unsigned long long>(state.x[30]),
                      static_cast<unsigned long long>(state.sp),
                      static_cast<unsigned long long>(state.x[19]),
                      static_cast<unsigned long long>(state.tpidrro_el0));
        if (state.x[19] >= 0x08000000ull && state.x[19] < 0x3000000000ull &&
            can_read_break_va(state.x[19], 88)) {
            uint32_t mw[8]{};
            std::memcpy(mw, fastmem_base_ + state.x[19], sizeof(mw));
            uint32_t m56[8]{};
            std::memcpy(m56, fastmem_base_ + state.x[19] + 56, sizeof(m56));
            platform::Log("kernel:   [x19+0..31]: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          mw[0], mw[1], mw[2], mw[3], mw[4], mw[5], mw[6], mw[7]);
            platform::Log("kernel:   [x19+56..87]: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          m56[0], m56[1], m56[2], m56[3], m56[4], m56[5], m56[6], m56[7]);
        }
        // Scan readable guest stack around sp for diagnostic/abort ASCII or UTF-16LE strings.
        size_t scan_len = 0;
        if (fastmem_base_ != nullptr && state.sp >= kStackRegionVa && state.sp < kStackRegionVa + kStackRegionSize) {
            for (size_t chunk = 0; chunk < 0x800u; chunk += 0x100u) {
                if (!can_read_break_va(state.sp + chunk, 0x100u)) break;
                scan_len = chunk + 0x100u;
            }
        }
        if (scan_len >= 32u) {
            const uint8_t* sp_ptr = fastmem_base_ + state.sp;
            int printed = 0;
            char buf[192];
            for (size_t off = 0; off + 16 < scan_len && printed < 6; ) {
                size_t len = 0;
                while (off + len < scan_len && len + 1 < sizeof(buf) &&
                       sp_ptr[off + len] >= 0x20u && sp_ptr[off + len] <= 0x7Eu) {
                    buf[len] = static_cast<char>(sp_ptr[off + len]);
                    ++len;
                }
                if (len >= 16u) {
                    buf[len] = '\0';
                    platform::Log("kernel:   sp+0x%zx: \"%s\"", off, buf);
                    ++printed;
                    off += len;
                    continue;
                }
                ++off;
            }
            for (size_t off = 0; off + 32 < scan_len && printed < 10; ) {
                size_t len = 0;
                while (off + len * 2u + 1u < scan_len && len + 1 < sizeof(buf) &&
                       sp_ptr[off + len * 2u] >= 0x20u && sp_ptr[off + len * 2u] <= 0x7Eu &&
                       sp_ptr[off + len * 2u + 1u] == 0u) {
                    buf[len] = static_cast<char>(sp_ptr[off + len * 2u]);
                    ++len;
                }
                if (len >= 16u) {
                    buf[len] = '\0';
                    platform::Log("kernel:   sp+0x%zx (u16): \"%s\"", off, buf);
                    ++printed;
                    off += len * 2u;
                    continue;
                }
                off += 2u;
            }
        }
        uint64_t fp = state.x[29];
        for (int f = 0; f < 20 && fp >= kStackRegionVa && fp < kStackRegionVa + kStackRegionSize && (fp & 7ull) == 0 &&
                        can_read_break_va(fp, 16); ++f) {
            uint64_t next_fp = 0, ret_lr = 0;
            std::memcpy(&next_fp, fastmem_base_ + fp, 8);
            std::memcpy(&ret_lr, fastmem_base_ + fp + 8, 8);
            ret_lr &= 0x0000FFFFFFFFFFFFull;
            platform::Log("kernel:   bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp),
                          static_cast<unsigned long long>(ret_lr));
            if ((f == 3 || f == 4) && ret_lr >= loader::MultiNsoLoader::kBaseVa + 0x40ull &&
                ret_lr < loader::MultiNsoLoader::kCodeRegionEndVa &&
                can_read_break_va(ret_lr - 64ull, 64)) {
                const auto* w = reinterpret_cast<const uint32_t*>(fastmem_base_ + ret_lr);
                platform::Log("kernel:   bt%d-64: %08x %08x %08x %08x | %08x %08x %08x %08x", f,
                              w[-16], w[-15], w[-14], w[-13], w[-12], w[-11], w[-10], w[-9]);
                platform::Log("kernel:   bt%d-32: %08x %08x %08x %08x | %08x %08x %08x %08x", f,
                              w[-8], w[-7], w[-6], w[-5], w[-4], w[-3], w[-2], w[-1]);
            }
            if (next_fp <= fp) break;
            fp = next_fp;
        }
        if ((reason & 0x80000000u) != 0) {
            state.x[0] = kResultSuccess;
            return true; // NotificationOnlyFlag -> continue execution
        }
        if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
            state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
            const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
            pthread_mutex_lock(&thread_mtx_);
            if (guest_threads_[slot].used) {
                guest_threads_[slot].last_break_reason = reason;
                guest_threads_[slot].last_break_res = res_word;
                guest_threads_[slot].hit_break = true;
            }
            pthread_mutex_unlock(&thread_mtx_);
        } else {
            GuestThreadHandle tmp{};
            tmp.state = state;
            tmp.core_id = state.core_id;
            tmp.exit_reason = cpu::HaltReason::Return;
            RecordExitedThread(0xFFFFu, 0x28001u, tmp, reason, res_word, true, false);
        }
        return false;
    }

    case kSvcMapPhysicalMemory: {
        // x0 = addr, x1 = size. Horizon KPageTableBase::MapPhysicalMemory is gap-filling over
        // already-mapped pages and returns Kernel::ResultLimitReached (0x10801) when the process
        // physical memory budget is reached.
        constexpr uint64_t kResultLimitReached = (132ull << 9) | 1ull; // 0x10801
        const uint64_t addr = state.x[0];
        const size_t sz = static_cast<size_t>(state.x[1]);
        constexpr uint64_t kU = memory::kUnitSize;
        if (addr == 0 || sz == 0 || addr + sz <= addr || addr + sz > memory::kFastmemSize ||
            ((addr | sz) & 0xFFFull) != 0ull) {
            state.x[0] = kResultInvalidState;
            return true;
        }
        std::vector<std::pair<uint64_t, uint64_t>> gaps;
        uint64_t needed_bytes = 0;
        const uint64_t req_end = addr + sz;
        pthread_mutex_lock(&mem_mtx_);
        uint64_t cur = addr;
        for (const auto& r : mem_regions_) {
            const uint64_t re = r.base + r.size;
            if (re <= cur) continue;
            if (r.base >= req_end) break;
            if (r.base > cur) {
                gaps.push_back({cur, r.base});
                needed_bytes += (r.base - cur);
            }
            if (re > cur) cur = re;
            if (cur >= req_end) break;
        }
        if (cur < req_end) {
            gaps.push_back({cur, req_end});
            needed_bytes += (req_end - cur);
        }
        const uint64_t used_bytes = (heap_mapped_units_ + lazy_phys_mapped_units_) * kU;
        const bool over_budget =
            (needed_bytes > 0 && guest_total_mem_ > 0 && used_bytes + needed_bytes > guest_total_mem_);
        if (needed_bytes == 0) {
            pthread_mutex_unlock(&mem_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        if (over_budget) {
            pthread_mutex_unlock(&mem_mtx_);
            static uint32_t s_limit_logs = 0;
            if (s_limit_logs < 8u) {
                ++s_limit_logs;
                platform::Log("kernel: MapPhysicalMemory limit reached (used=%.1f + need=%.1f > total=%.1f MiB) va=0x%llx",
                              static_cast<double>(used_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(needed_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(guest_total_mem_) / (1024.0 * 1024.0),
                              static_cast<unsigned long long>(addr));
            }
            state.x[0] = kResultLimitReached;
            return true;
        }
        auto map_eager_sub_locked = [&](uint64_t g0, uint64_t g1) -> bool {
            const size_t len = static_cast<size_t>(g1 - g0);
            if (len == 0) return true;
            const size_t phys_cap = (kHeapFirstUnit > phys_first_unit_) ? (kHeapFirstUnit - phys_first_unit_) : 0u;
            if (len > phys_cap * kU || !EnsureFastmemRangeMappedLocked(g0, len, /*zero_if_already=*/true)) return false;
            return InsertMemoryRegionLocked(g0, len, 5, 3);
        };
        uint64_t res = kResultSuccess;
        for (const auto& [g0, g1] : gaps) {
            const uint64_t m0 = (g0 + kU - 1) & ~(kU - 1);
            const uint64_t m1 = g1 & ~(kU - 1);
            // Reserve lazy touch-on-demand slots for >= 1 MiB slabs; small scattered mappings
            // (< 1 MiB) map eagerly so they never exhaust the lazy range table.
            if (guest_mem_ != nullptr && m1 > m0 && (m1 - m0) >= (1024ull * 1024ull)) {
                if (m0 > g0 && !map_eager_sub_locked(g0, m0)) {
                    res = kResultLimitReached;
                    break;
                }
                bool slots_full = false;
                bool limit_hit = false;
                const size_t mid_sz = static_cast<size_t>(m1 - m0);
                if (!MapLazyPhysicalRangeLocked(m0, mid_sz, &slots_full, &limit_hit)) {
                    if (limit_hit) {
                        res = kResultLimitReached;
                        break;
                    }
                    if (!(mid_sz <= 64ull * 1024 * 1024 && map_eager_sub_locked(m0, m1))) {
                        res = slots_full ? kResultLimitReached : kResultInvalidState;
                        break;
                    }
                }
                if (g1 > m1 && !map_eager_sub_locked(m1, g1)) {
                    res = kResultLimitReached;
                    break;
                }
            } else {
                if (!map_eager_sub_locked(g0, g1)) {
                    res = kResultLimitReached;
                    break;
                }
            }
        }
        pthread_mutex_unlock(&mem_mtx_);
        if (res != kResultSuccess) {
            static uint32_t s_err_logs = 0;
            if (s_err_logs < 8u) {
                ++s_err_logs;
                platform::Log("kernel: MapPhysicalMemory FAIL res=0x%llx va=0x%llx sz=0x%zx",
                              static_cast<unsigned long long>(res),
                              static_cast<unsigned long long>(addr), sz);
            }
        }
        state.x[0] = res;
        return true;
    }

    case kSvcUnmapPhysicalMemory: {
        // x0 = addr, x1 = size. Give the backing units back so a later MapPhysicalMemory reuses them
        // (zeroed) instead of growing phys_next_unit_ forever.
        const uint64_t addr = state.x[0];
        const size_t sz = static_cast<size_t>(state.x[1]);
        if (addr != 0 && sz > 0 && addr + sz > addr && addr + sz <= memory::kFastmemSize) {
            const uint64_t kU = memory::kUnitSize;
            const uint64_t start_u = (addr + kU - 1) & ~(kU - 1);
            const uint64_t end_u = (addr + sz) & ~(kU - 1);
            if (end_u > start_u) {
                ipc_.OnCpuMemoryUnmap(start_u, end_u - start_u);
            }
            pthread_mutex_lock(&mem_mtx_);
            const size_t before_u = lazy_phys_mapped_units_;
            const bool removed_reg = RemoveMemoryRegionsOfTypeInRangeLocked(addr, sz, 5);
            const bool unmapped_lazy = UnmapLazyPhysicalRangeLocked(addr, sz);
            if (removed_reg) {
                ReleaseFastmemRangeLocked(addr, sz);
            }
            const size_t after_u = lazy_phys_mapped_units_;
            pthread_mutex_unlock(&mem_mtx_);
            static uint32_t s_unmap_logs = 0;
            if (s_unmap_logs < 24u) {
                ++s_unmap_logs;
                platform::Log("kernel: UnmapPhysicalMemory(va=0x%llx sz=0x%zx) lazy=%u units=%zu->%zu",
                              static_cast<unsigned long long>(addr), sz, unmapped_lazy ? 1u : 0u,
                              before_u, after_u);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcGetThreadContext3: {
        const uint64_t out_va = state.x[0];
        if (out_va != 0) std::memset(fastmem_base_ + out_va, 0, 0x320);
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcExitThread:
        if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
            state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
            const size_t slot = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
            pthread_mutex_lock(&thread_mtx_);
            if (guest_threads_[slot].used) {
                guest_threads_[slot].hit_exit_svc = true;
            }
            pthread_mutex_unlock(&thread_mtx_);
        }
        return false;

    case kSvcSleepThread: {
        const int64_t ns = static_cast<int64_t>(state.x[0]);
        if (ns <= 0) {
            core_stats_[state.core_id & 7u].sleep_yield.fetch_add(1, std::memory_order_relaxed);
            _mm_pause();
            if (HasCoreWaiters(state.core_id)) {
                sched_yield();
            }
        } else {
            // UnlockCore has released the logical CPU, but an awakened host
            // thread may not yet have had a turn to enter LockCore.
            const uint64_t target_ns = platform::NowNs() + static_cast<uint64_t>(ns);
            // A FIFO peer can start while the sleeper is in usleep or
            // yielding its host timeslice. Arrange at most one safe point
            // if that lower-priority peer is still running past the deadline.
            const uint32_t grace = HOT_PARAM(sleeper_grace_us);
            CoreSched::SleepHint hint{};
            CoreSched* owner = nullptr;
            if (grace && state.core_id < 6 && static_cast<uint64_t>(ns) <= sched::SleepSpinBudget::kTailNs) {
                owner = &core_sched_[state.core_id];
                hint.due_ns = target_ns + 1000ull * grace;
                hint.priority = CurrentThreadPriority(state);
                pthread_mutex_lock(&owner->mtx);
                hint.next = owner->sleepers;
                owner->sleepers = &hint;
                ArmSleepHintLocked(state.core_id);
                pthread_mutex_unlock(&owner->mtx);
            }
            bool host_parked = false;
            while (!stop_requested_.load(std::memory_order_acquire)) {
                const uint64_t now = platform::NowNs();
                if (now >= target_ns) break;
                const uint64_t rem_ns = target_ns - now;
                const bool idle = CanSpinOnCore(state.core_id);
                if (idle && sleep_spin_[state.core_id].TryReserve(
                                now, target_ns, HOT_PARAM(proportional_sleep_budget) != 0)) {
                    if (!host_parked) sched_yield();
                    while (CanSpinOnCore(state.core_id) && !stop_requested_.load(std::memory_order_acquire)
                           && platform::NowNs() < target_ns)
                        _mm_pause();
                    continue;
                }
                const bool margin = idle && rem_ns > sched::SleepSpinBudget::kTailNs;
                const auto wait_us = margin ? (rem_ns - 180'000ull) / 1000ull : (rem_ns + 999ull) / 1000ull;
                usleep(static_cast<useconds_t>(std::min(20'000ull, wait_us)));
                host_parked = true;
            }
            if (owner) {
                pthread_mutex_lock(&owner->mtx);
                auto** link = &owner->sleepers;
                while (*link != &hint) link = &(*link)->next;
                *link = hint.next;
                pthread_mutex_unlock(&owner->mtx);
            }
        }
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcCloseHandle: {
        const uint32_t h = static_cast<uint32_t>(state.x[0]);
        if (IsThreadHandle(h)) {
            pthread_mutex_lock(&thread_mtx_);
            const int slot = DecodeThreadHandle(h);
            if (slot >= 0) {
                auto& t = guest_threads_[slot];
                t.closed = true;
                __atomic_store_n(&t.open_handle, 0u, __ATOMIC_RELEASE);
                if (!t.started || __atomic_load_n(&t.handle.finished, __ATOMIC_ACQUIRE)) {
                    FreeThreadSlotLocked(static_cast<uint32_t>(slot));
                }
            }
            pthread_mutex_unlock(&thread_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        if ((h & 0xFFFF0000u) == 0x40000u) {
            pthread_mutex_lock(&mem_mtx_);
            for (size_t i = 0; i < kMaxTransferMems; ++i) {
                if (tmem_entries_[i].handle == h) {
                    tmem_entries_[i] = {};
                    break;
                }
            }
            pthread_mutex_unlock(&mem_mtx_);
            state.x[0] = kResultSuccess;
            return true;
        }
        state.x[0] = ipc_.CloseHandle(h);
        return true;
    }

    case kSvcConnectToNamedPort: {
        uint32_t out_handle = 0;
        const uint64_t rc = ipc_.ConnectToNamedPort(&out_handle, state.x[1]);
        state.x[0] = rc;
        state.x[1] = out_handle;
        return true;
    }

    case kSvcSendSyncRequest:
        state.x[0] = ipc_.SendSyncRequest(static_cast<uint32_t>(state.x[0]), state.tpidrro_el0);
        return true;

    case kSvcOutputDebugString: {
        const uint64_t ptr = state.x[0];
        const size_t len = static_cast<size_t>(state.x[1]);
        char buf[256];
        const size_t n = len < sizeof(buf) - 1 ? len : sizeof(buf) - 1;
        std::memcpy(buf, fastmem_base_ + ptr, n);
        buf[n] = '\0';
        platform::Log("guest_dbg[core %u]: %s", state.core_id, buf);
        state.x[0] = kResultSuccess;
        return true;
    }

    case kSvcWaitForAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t arb_type = static_cast<uint32_t>(state.x[1]);
        const int64_t value = static_cast<int64_t>(state.x[2]);
        const int64_t timeout_ns = static_cast<int64_t>(state.x[3]);
        state.x[0] = SvcWaitForAddress(addr, arb_type, value, timeout_ns, CurrentThreadPriority(state), state);
        return true;
    }

    case kSvcSignalToAddress: {
        const uint64_t addr = state.x[0];
        const uint32_t sig_type = static_cast<uint32_t>(state.x[1]);
        const int32_t value = static_cast<int32_t>(state.x[2]);
        const int32_t count = static_cast<int32_t>(state.x[3]);
        state.x[0] = SvcSignalToAddress(addr, sig_type, value, count, state.core_id);
        return true;
    }

    case kSvcSynchronizePreemptionState:
        WriteTlsInterruptFlag(state, 0u);
        return true;

    default:
        platform::Log("kernel: unhandled SVC 0x%x on core %u at pc=0x%llx",
                      state.svc_num, state.core_id, static_cast<unsigned long long>(state.pc));
        state.x[0] = kResultInvalidState;
        return false;
    }
}

int32_t Microkernel::CurrentThreadPriority(const cpu::CpuState& state) const {
    int32_t base = main_thread_prio_;
    int32_t inh = __atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_ACQUIRE);
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used) {
            base = __atomic_load_n(&guest_threads_[idx].priority, __ATOMIC_ACQUIRE);
            inh = __atomic_load_n(&guest_threads_[idx].inherited_prio, __ATOMIC_ACQUIRE);
        }
    }
    return (inh < base) ? inh : base;
}

void Microkernel::CurrentThreadIdealAndMask(const cpu::CpuState& state, uint32_t* out_ideal, uint64_t* out_mask) const {
    if (state.tpidrro_el0 >= kThreadTlsBaseVa &&
        state.tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((state.tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used) {
            if (out_ideal) *out_ideal = __atomic_load_n(&guest_threads_[idx].core_id, __ATOMIC_ACQUIRE) % 6u;
            if (out_mask) *out_mask = __atomic_load_n(&guest_threads_[idx].core_mask, __ATOMIC_ACQUIRE);
            return;
        }
    }
    if (out_ideal) *out_ideal = static_cast<uint32_t>(__atomic_load_n(&main_thread_ideal_core_, __ATOMIC_ACQUIRE)) % 6u;
    if (out_mask) *out_mask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
}

// Both queues are intrusive and the nodes live on the sleeping thread's stack.
// The bucket lock protects membership, including the timeout and shutdown paths.
template <class Bucket, class Node>
static void DetachWaiter(Bucket& b, Node& node) {
    if (node.prev) node.prev->next = node.next;
    else b.head = node.next;
    if (node.next) node.next->prev = node.prev;
    else b.tail = node.prev;
    b.waiter_count.fetch_sub(1u, std::memory_order_release);
}

bool Microkernel::PollQueuedGrant(pthread_mutex_t& lock, uint32_t core, bool& polling,
                                  const std::atomic<bool>& granted) {
    const uint32_t steps = HOT_PARAM(handoff_spin_steps);
    if (steps == 0 || !CanSpinOnCore(core)) return false;
    // Already queued, with no guest core held. A grant detaches this node before
    // publication. On a miss resume the condition wait with the same predicate.
    polling = true;
    pthread_mutex_unlock(&lock);
    for (uint32_t i = 0; i < steps; ++i) {
        if (granted.load(std::memory_order_acquire)) return true;
        if ((i & 63u) == 63u && !CanSpinOnCore(core)) break;
        _mm_pause();
    }
    pthread_mutex_lock(&lock);
    polling = false;
    return false;
}

uint64_t Microkernel::SvcWaitForAddress(uint64_t addr, uint32_t arb_type, int64_t value,
                                        int64_t timeout_ns, int32_t priority, const cpu::CpuState& state) {
    const uint32_t core_id = state.core_id;
    core_stats_[core_id & 7u].wait_addr.fetch_add(1, std::memory_order_relaxed);
    if (arb_type == kArbWaitIfEqual64 && (addr & 7ull) != 0) {
        return 0xCC01u;
    }
    const int32_t value32 = static_cast<int32_t>(value);
    auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
    auto* dword = reinterpret_cast<std::atomic<int64_t>*>(fastmem_base_ + addr);
    ArbBucket& b = BucketFor(addr);
    auto check_and_prep = [&]() -> bool {
        if (arb_type == kArbWaitIfEqual64) {
            return dword->load(std::memory_order_acquire) == value;
        }
        int32_t cur = word->load(std::memory_order_acquire);
        if (arb_type == kArbWaitIfEqual) {
            return cur == value32;
        }
        if (arb_type == kArbWaitIfLessThan) {
            return cur < value32;
        }
        if (arb_type == kArbDecrementAndWaitIfLessThan) {
            while (cur < value32) {
                if (word->compare_exchange_weak(cur, cur - 1, std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
                    return true;
                }
            }
            return false;
        }
        return false;
    };

    // Brief adaptive spin after UnlockCore when bucket has no queued waiters: avoids ~20 us kernel
    // umtx sleep/wake round-trips on rapid multi-core job-queue handoffs without blocking any guest core.
    if (timeout_ns != 0 &&
        (arb_type == kArbWaitIfEqual || arb_type == kArbWaitIfEqual64 || arb_type == kArbWaitIfLessThan) &&
        b.waiter_count.load(std::memory_order_relaxed) == 0u) {
        const uint32_t spins = HOT_PARAM(arb_spin_steps);
        for (uint32_t spin = 0; spin < spins; ++spin) {
            if (arb_type == kArbWaitIfEqual64) {
                if (dword->load(std::memory_order_acquire) != value) return kResultInvalidState;
            } else {
                const int32_t cur = word->load(std::memory_order_acquire);
                if ((arb_type == kArbWaitIfEqual && cur != value32) ||
                    (arb_type == kArbWaitIfLessThan && cur >= value32)) {
                    return kResultInvalidState;
                }
            }
            if (b.waiter_count.load(std::memory_order_relaxed) != 0u) break;
            _mm_pause();
        }
    }

    pthread_mutex_lock(&b.mtx);
    // Dekker ordering: publish waiter_count BEFORE checking *word so lockless kSigSignal fast-empty cannot miss us.
    b.waiter_count.fetch_add(1u, std::memory_order_seq_cst);
    if (!check_and_prep()) {
        b.waiter_count.fetch_sub(1u, std::memory_order_release);
        pthread_mutex_unlock(&b.mtx);
        return kResultInvalidState;
    }

    if (timeout_ns == 0) {
        b.waiter_count.fetch_sub(1u, std::memory_order_release);
        pthread_mutex_unlock(&b.mtx);
        return kResultTimedOut;
    }

    auto* const wake_cv = PrivateWaitCv(state, PrivateCvKind::Addr);
    auto* const cv = wake_cv ? wake_cv : &b.cv;
    ArbBucket::Waiter node{addr, priority, false, b.tail, nullptr, wake_cv};
    node.core = static_cast<uint8_t>(core_id);
    if (b.tail != nullptr) b.tail->next = &node;
    else b.head = &node;
    b.tail = &node;

    if (timeout_ns < 0 && PollQueuedGrant(b.mtx, core_id, node.polling, node.woken)) {
        node.stamp.Finish(static_cast<uint8_t>(priority));
        return kResultSuccess;
    }
    bool timed_out = false;
    const uint64_t deadline = (timeout_ns > 0) ? (platform::NowNs() + static_cast<uint64_t>(timeout_ns)) : UINT64_MAX;
    while (!stop_requested_.load(std::memory_order_acquire)) {
        if (node.woken) {
            break;
        }
        if (timeout_ns < 0) {
            MARIACHII_COND_WAIT(cv, &b.mtx, "SvcWaitForAddress");
            continue;
        }
        const uint64_t now_ns = platform::NowNs();
        if (now_ns >= deadline) {
            timed_out = true;
            break;
        }
        const uint64_t rem_ns = deadline - now_ns;
        constexpr int64_t kShortTimeoutCapNs = 50'000'000ll;
        constexpr uint64_t kSpinWindowNs = 220'000ull;
        const bool can_spin = (timeout_ns <= kShortTimeoutCapNs && CanSpinOnCore(core_id));
        if (can_spin && rem_ns <= kSpinWindowNs) {
            pthread_mutex_unlock(&b.mtx);
            while (!node.woken.load(std::memory_order_acquire) &&
                   !stop_requested_.load(std::memory_order_acquire) &&
                   CanSpinOnCore(core_id) &&
                   platform::NowNs() < deadline) {
                _mm_pause();
            }
            pthread_mutex_lock(&b.mtx);
            continue;
        }
        struct timespec ts {};
        clock_gettime(CLOCK_REALTIME, &ts);
        uint64_t wait_ns = rem_ns;
        if (can_spin && wait_ns > kSpinWindowNs) {
            wait_ns -= 180'000ull;
        }
        if (wait_ns > 500'000'000ull) wait_ns = 500'000'000ull;
        ts.tv_sec += static_cast<time_t>(wait_ns / 1'000'000'000ull);
        ts.tv_nsec += static_cast<long>(wait_ns % 1'000'000'000ull);
        if (ts.tv_nsec >= 1000000000) { ts.tv_sec += 1; ts.tv_nsec -= 1000000000; }
        MARIACHII_COND_TIMEDWAIT(cv, &b.mtx, &ts, "SvcWaitForAddressTimed");
    }
    if (!node.woken) DetachWaiter(b, node);
    pthread_mutex_unlock(&b.mtx);
    node.stamp.Finish(static_cast<uint8_t>(priority));
    return timed_out ? kResultTimedOut : kResultSuccess;
}

uint64_t Microkernel::SvcSignalToAddress(uint64_t addr, uint32_t sig_type, int32_t value,
                                         int32_t count, uint32_t core_id) {
    core_stats_[core_id & 7u].signal_addr.fetch_add(1, std::memory_order_relaxed);
    auto* word = reinterpret_cast<std::atomic<int32_t>*>(fastmem_base_ + addr);
    ArbBucket& b = BucketFor(addr);

    if (sig_type == kSigSignal) {
        std::atomic_thread_fence(std::memory_order_seq_cst);
        if (b.waiter_count.load(std::memory_order_relaxed) == 0u) {
            core_stats_[core_id & 7u].signal_fast_empty.fetch_add(1, std::memory_order_relaxed);
            return kResultSuccess;
        }
    }

    pthread_mutex_lock(&b.mtx);
    int32_t waiting = 0;
    for (ArbBucket::Waiter* w = b.head; w != nullptr; w = w->next) {
        if (w->addr == addr) {
            ++waiting;
        }
    }

    if (sig_type == kSigSignalAndIncrementIfEqual) {
        int32_t expected = value;
        if (!word->compare_exchange_strong(expected, value + 1, std::memory_order_acq_rel)) {
            pthread_mutex_unlock(&b.mtx);
            return kResultInvalidState;
        }
    } else if (sig_type == kSigSignalAndModifyByWaitingCountIfEqual) {
        int32_t expected = value;
        int32_t new_value = value;
        if (count <= 0) {
            new_value = (waiting > 0) ? (value - 2) : (value + 1);
        } else {
            if (waiting == 0) new_value = value + 1;
            else if (waiting <= count) new_value = value - 1;
            else new_value = value;
        }
        if (new_value != value) {
            if (!word->compare_exchange_strong(expected, new_value, std::memory_order_acq_rel)) {
                pthread_mutex_unlock(&b.mtx);
                return kResultInvalidState;
            }
        } else if (word->load(std::memory_order_acquire) != value) {
            pthread_mutex_unlock(&b.mtx);
            return kResultInvalidState;
        }
    }

    if (waiting == 0) {
        pthread_mutex_unlock(&b.mtx);
        core_stats_[core_id & 7u].signal_fast_empty.fetch_add(1, std::memory_order_relaxed);
        return kResultSuccess;
    }

    bool shared = false;
    uint32_t notify = 0;
    auto wake = [&](ArbBucket::Waiter& w) {
        DetachWaiter(b, w);
        w.stamp.Start();
        if (!w.polling) {
            notify |= WakeTarget(w.core, w.priority);
            if (w.wake_cv) pthread_cond_signal(w.wake_cv);
            else shared = true;
        }
        w.woken.store(true, std::memory_order_release); // final access
    };
    if (count <= 0 || count >= waiting) {
        for (auto* w = b.head; w;) {
            auto* next = w->next;
            if (w->addr == addr) wake(*w);
            w = next;
        }
    } else {
        // Partial signals choose the highest priority, then FIFO on ties.
        for (int32_t woke = 0; woke < count; ++woke) {
            ArbBucket::Waiter* best = nullptr;
            for (auto* w = b.head; w; w = w->next) {
                if (w->addr == addr && (!best || w->priority < best->priority))
                    best = w;
            }
            if (!best) break;
            wake(*best);
        }
    }
    if (shared) pthread_cond_broadcast(&b.cv);
    pthread_mutex_unlock(&b.mtx);
    NotifyReadyHosts(notify);
    return kResultSuccess;
}

KernelStats Microkernel::GetStats() const {
    KernelStats out{};
    for (const auto& s : core_stats_) {
        out.svc_total += s.svc_total.load(std::memory_order_relaxed);
        out.svc_wait_addr += s.wait_addr.load(std::memory_order_relaxed);
        out.svc_signal_addr += s.signal_addr.load(std::memory_order_relaxed);
        out.svc_signal_fast_empty += s.signal_fast_empty.load(std::memory_order_relaxed);
        out.svc_sleep_yield += s.sleep_yield.load(std::memory_order_relaxed);
    }
    return out;
}

void Microkernel::ResetStats() {
    for (auto& s : core_stats_) {
        s.svc_total.store(0, std::memory_order_relaxed);
        s.wait_addr.store(0, std::memory_order_relaxed);
        s.signal_addr.store(0, std::memory_order_relaxed);
        s.signal_fast_empty.store(0, std::memory_order_relaxed);
        s.sleep_yield.store(0, std::memory_order_relaxed);
        s.jit_ns.store(0, std::memory_order_relaxed);
        s.fsvc_ns.store(0, std::memory_order_relaxed);
        s.ssvc_ns.store(0, std::memory_order_relaxed);
        s.lock_ns.store(0, std::memory_order_relaxed);
        s.jit_exits.store(0, std::memory_order_relaxed);
    }
}

void Microkernel::LogCoreProfile(uint64_t pres_delta) {
    if (pres_delta == 0u) return;
    const double inv = 1.0 / (static_cast<double>(pres_delta) * 1e6);
    const double inv_f = 1.0 / static_cast<double>(pres_delta);
    char buf[512];
    int pos = std::snprintf(buf, sizeof(buf), "PROF_GUEST_CORES(%lluf):", static_cast<unsigned long long>(pres_delta));
    double sum_ex_fsvc = 0.0, sum_ex_ssvc = 0.0, sum_ex_slice = 0.0;
    double core_c1_j = 0.0;
    for (uint32_t c = 0; c < 6u && pos < static_cast<int>(sizeof(buf)) - 80; ++c) {
        auto& s = core_stats_[c];
        const double jms = static_cast<double>(s.jit_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double fms = static_cast<double>(s.fsvc_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double sms = static_cast<double>(s.ssvc_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double lms = static_cast<double>(s.lock_ns.exchange(0, std::memory_order_relaxed)) * inv;
        const double ex = static_cast<double>(s.jit_exits.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_fsvc += static_cast<double>(s.ex_fsvc.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_ssvc += static_cast<double>(s.ex_ssvc.exchange(0, std::memory_order_relaxed)) * inv_f;
        sum_ex_slice += static_cast<double>(s.ex_slice.exchange(0, std::memory_order_relaxed)) * inv_f;
        if (c == 1u) core_c1_j = jms;
        pos += std::snprintf(buf + pos, sizeof(buf) - static_cast<size_t>(pos),
                             " c%u[j=%.1f f=%.1f s=%.1f l=%.1f x=%.0f]", c, jms, fms, sms, lms, ex);
    }
    const double mj = static_cast<double>(main_jit_ns_.exchange(0, std::memory_order_relaxed)) * inv;
    const double ml = static_cast<double>(main_lock_ns_.exchange(0, std::memory_order_relaxed)) * inv;
    platform::Log("%s main[j=%.1f l=%.1f] ex[f=%.0f s=%.0f sl=%.0f]", buf, mj, ml, sum_ex_fsvc, sum_ex_ssvc, sum_ex_slice);
    static uint32_t s_heavy_logs = 0;
    struct ThrSnap {
        int slot; uint32_t core; uint64_t mask; int32_t prio;
        double j; double l; double x; double sw; double sm; double si;
    };
    ThrSnap top[20]{};
    uint32_t ntop = 0;
    for (uint32_t i = 0; i < kMaxGuestThreads; ++i) {
        auto& t = guest_threads_[i];
        const uint64_t jn = __atomic_exchange_n(&t.prof_jit_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t ln = __atomic_exchange_n(&t.prof_lock_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t ex = __atomic_exchange_n(&t.prof_exits, 0ull, __ATOMIC_RELAXED);
        const uint64_t swn = __atomic_exchange_n(&t.prof_svc_wait_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t smn = __atomic_exchange_n(&t.prof_svc_mtx_ns, 0ull, __ATOMIC_RELAXED);
        const uint64_t sin = __atomic_exchange_n(&t.prof_svc_ipc_ns, 0ull, __ATOMIC_RELAXED);
        if (!t.used || (jn == 0 && ln == 0)) continue;
        const double tj = static_cast<double>(jn) * inv;
        const double tl = static_cast<double>(ln) * inv;
        if (tj < 0.3 && tl < 0.4) continue;
        const uint32_t tc = __atomic_load_n(&t.core_id, __ATOMIC_RELAXED);
        const uint64_t tm = __atomic_load_n(&t.core_mask, __ATOMIC_RELAXED);
        ThrSnap ts{static_cast<int>(i), tc, tm, t.priority, tj, tl, static_cast<double>(ex) * inv_f,
                   static_cast<double>(swn) * inv, static_cast<double>(smn) * inv, static_cast<double>(sin) * inv};
        if (ntop < 20u) {
            top[ntop++] = ts;
        } else {
            uint32_t mn = 0;
            for (uint32_t k = 1; k < 20u; ++k) {
                if (top[k].j + top[k].l < top[mn].j + top[mn].l) mn = k;
            }
            if (ts.j + ts.l > top[mn].j + top[mn].l) top[mn] = ts;
        }
    }
    for (uint32_t a = 0; a < ntop; ++a) {
        for (uint32_t b = a + 1u; b < ntop; ++b) {
            if (top[b].j + top[b].l > top[a].j + top[a].l) {
                const ThrSnap tmp = top[a]; top[a] = top[b]; top[b] = tmp;
            }
        }
    }
    struct SvcSnap { uint32_t id; double cnt; double ms; };
    SvcSnap stop[8]{};
    uint32_t nstop = 0;
    for (uint32_t s = 0; s < 128u; ++s) {
        const uint64_t sc = svc_prof_cnt_[s].exchange(0, std::memory_order_relaxed);
        const uint64_t sn = svc_prof_ns_[s].exchange(0, std::memory_order_relaxed);
        if (sc == 0) continue;
        SvcSnap ss{s, static_cast<double>(sc) * inv_f, static_cast<double>(sn) * inv};
        if (nstop < 8u) {
            stop[nstop++] = ss;
        } else {
            uint32_t mn = 0;
            for (uint32_t k = 1; k < 8u; ++k) {
                if (stop[k].cnt < stop[mn].cnt) mn = k;
            }
            if (ss.cnt > stop[mn].cnt) stop[mn] = ss;
        }
    }
    if (core_c1_j >= 10.2 && core_c1_j < 40.0 && s_heavy_logs < 6u) {
        ++s_heavy_logs;
        for (uint32_t base = 0; base < ntop; base += 8u) {
            char tbuf[768];
            int tp = std::snprintf(tbuf, sizeof(tbuf), "PROF_THREADS[%u]:", base / 8u);
            for (uint32_t k = base; k < ntop && k < base + 8u && tp < static_cast<int>(sizeof(tbuf)) - 96; ++k) {
                tp += std::snprintf(tbuf + tp, sizeof(tbuf) - static_cast<size_t>(tp),
                                    " t%d(c%u/p%d j=%.1f l=%.1f w=%.1f m=%.1f i=%.1f x=%.0f)",
                                    top[k].slot, top[k].core, top[k].prio, top[k].j, top[k].l,
                                    top[k].sw, top[k].sm, top[k].si, top[k].x);
            }
            platform::Log("%s", tbuf);
        }
        char sbuf[512];
        int sp = std::snprintf(sbuf, sizeof(sbuf), "PROF_SVCS:");
        for (uint32_t k = 0; k < nstop && sp < static_cast<int>(sizeof(sbuf)) - 48; ++k) {
            sp += std::snprintf(sbuf + sp, sizeof(sbuf) - static_cast<size_t>(sp),
                                " 0x%02x(n=%.0f/%.1fms)", stop[k].id, stop[k].cnt, stop[k].ms);
        }
        platform::Log("%s", sbuf);
    }
}

void Microkernel::RecordExitedThread(uint32_t slot, uint32_t handle_tag,
                                     const GuestThreadHandle& h,
                                     uint32_t break_reason, uint32_t break_res,
                                     bool hit_break, bool hit_exit_svc) {
    ExitedThreadRecord rec{};
    rec.slot = slot;
    rec.handle_tag = handle_tag;
    rec.exit_reason = static_cast<uint32_t>(h.exit_reason);
    rec.svc_num = h.state.svc_num;
    rec.pc = h.state.pc;
    rec.lr = h.state.x[30];
    rec.sp = h.state.sp;
    rec.break_reason = break_reason;
    rec.break_res = break_res;
    rec.hit_break = hit_break ? 1u : 0u;
    rec.hit_exit_svc = hit_exit_svc ? 1u : 0u;
    rec.ts_ms = platform::NowNs() / 1'000'000ull;
#ifndef MARIACHII_PUBLIC_BUILD
    auto can_read_guest = [&](uint64_t gva, size_t len) -> bool {
        if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize || len > memory::kFastmemSize - gva) {
            return false;
        }
#ifndef MARIACHII_HOST_BUILD
        uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
        const uintptr_t end_req = cur + len;
        while (cur < end_req) {
            void* seg_start = nullptr;
            void* seg_end = nullptr;
            uint32_t prot = 0;
            if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                return false;
            }
            if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
            const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
            if (se <= cur) return false;
            cur = se;
        }
        return true;
#else
        return false;
#endif
    };
    if (h.exit_reason == cpu::HaltReason::InvalidInsn) {
        if (can_read_guest(h.state.pc, 4u)) {
            std::memcpy(&rec.bad_insn, fastmem_base_ + h.state.pc, 4u);
        }
        const uint64_t x0 = h.state.x[0];
        if (x0 >= 0x100000ull && can_read_guest(x0, sizeof(rec.x0_ascii))) {
            size_t len = 0u;
            for (; len + 1u < sizeof(rec.x0_ascii); ++len) {
                const uint8_t ch = fastmem_base_[x0 + len];
                if (ch == 0u) break;
                if (ch < 0x20u || ch > 0x7Eu) {
                    len = 0u;
                    break;
                }
                rec.x0_ascii[len] = static_cast<char>(ch);
            }
            rec.x0_ascii[len] = '\0';
        }
    }
#endif

    pthread_mutex_lock(&exited_log_mtx_);
    exited_threads_[exited_thread_write_idx_ % kMaxExitedThreadLogs] = rec;
    exited_thread_write_idx_ = (exited_thread_write_idx_ + 1u) % kMaxExitedThreadLogs;
    if (exited_thread_count_ < kMaxExitedThreadLogs) ++exited_thread_count_;
    pthread_mutex_unlock(&exited_log_mtx_);
}

void Microkernel::DumpStallState(const cpu::CpuState* main_st, bool force) {
    uint64_t state_sig = 0x9e3779b97f4a7c15ull;
    auto mix = [&](uint64_t v) {
        state_sig ^= v + 0x9e3779b97f4a7c15ull + (state_sig << 6) + (state_sig >> 2);
    };
    if (main_st != nullptr) {
        mix(main_st->pc);
        mix(main_st->x[30]);
        mix(main_st->svc_num);
    }
    for (size_t i = 0; i < kMaxGuestThreads; ++i) {
        if (!guest_threads_[i].used || !guest_threads_[i].started) continue;
        const auto& s = guest_threads_[i].handle.state;
        mix((static_cast<uint64_t>(i) << 32) | (guest_threads_[i].handle.finished ? 1u : 0u));
        mix(s.pc);
        mix(s.svc_num);
    }
    ExitedThreadRecord exited_snap[kMaxExitedThreadLogs]{};
    uint32_t exited_cnt = 0;
    pthread_mutex_lock(&exited_log_mtx_);
    exited_cnt = exited_thread_count_;
    const uint32_t start_idx =
        (exited_cnt < kMaxExitedThreadLogs) ? 0u : exited_thread_write_idx_;
    for (uint32_t k = 0; k < exited_cnt; ++k) {
        exited_snap[k] = exited_threads_[(start_idx + k) % kMaxExitedThreadLogs];
    }
    mix(exited_cnt);
    const uint64_t now_ns = platform::NowNs();
    const uint32_t suppressed = last_stall_dump_suppressed_;
    if (!force && last_stall_dump_ns_ != 0u && state_sig == last_stall_dump_sig_ &&
        (now_ns - last_stall_dump_ns_) < 5'000'000'000ull) {
        ++last_stall_dump_suppressed_;
        pthread_mutex_unlock(&exited_log_mtx_);
        return;
    }
    last_stall_dump_sig_ = state_sig;
    last_stall_dump_ns_ = now_ns;
    last_stall_dump_suppressed_ = 0u;
    pthread_mutex_unlock(&exited_log_mtx_);
    if (suppressed > 0u) {
        platform::Log("stall: (suppressed %u identical stall dumps)", suppressed);
    }
    auto can_read_guest = [&](uint64_t gva, size_t len) -> bool {
        if (!fastmem_base_ || len == 0 || gva == 0 || gva >= memory::kFastmemSize || len > memory::kFastmemSize - gva) {
            return false;
        }
#ifndef MARIACHII_HOST_BUILD
        uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
        const uintptr_t end_req = cur + len;
        while (cur < end_req) {
            void* seg_start = nullptr;
            void* seg_end = nullptr;
            uint32_t prot = 0;
            if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
                return false;
            }
            if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) return false;
            const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
            if (se <= cur) return false;
            cur = se;
        }
        return true;
#else
        return false;
#endif
    };
    if (main_st != nullptr) {
        platform::Log("stall: cores c0=%u/%u/%u/%d c1=%u/%u/%u/%d c2=%u/%u/%u/%d c3=%u/%u/%u/%d c4=%u/%u/%u/%d c5=%u/%u/%u/%d",
                      core_sched_[0].active_cnt, core_sched_[0].waiter_count, core_sched_[0].stack_depth, core_sched_[0].best_waiter_prio,
                      core_sched_[1].active_cnt, core_sched_[1].waiter_count, core_sched_[1].stack_depth, core_sched_[1].best_waiter_prio,
                      core_sched_[2].active_cnt, core_sched_[2].waiter_count, core_sched_[2].stack_depth, core_sched_[2].best_waiter_prio,
                      core_sched_[3].active_cnt, core_sched_[3].waiter_count, core_sched_[3].stack_depth, core_sched_[3].best_waiter_prio,
                      core_sched_[4].active_cnt, core_sched_[4].waiter_count, core_sched_[4].stack_depth, core_sched_[4].best_waiter_prio,
                      core_sched_[5].active_cnt, core_sched_[5].waiter_count, core_sched_[5].stack_depth, core_sched_[5].best_waiter_prio);
        for (uint32_t ci = 0u; ci < 6u; ++ci) {
            if (core_sched_[ci].waiter_count > 0u || core_sched_[ci].stack_depth > 0u) {
                platform::Log("stall:   c%u max_act=%d rescue=%u/%d rr=0x%llx claim=%llu",
                              ci, core_sched_[ci].max_active_prio,
                              core_sched_[ci].starve_rescue_budget, core_sched_[ci].starve_rescue_min_prio,
                              static_cast<unsigned long long>(core_sched_[ci].rr_expired_mask),
                              static_cast<unsigned long long>(core_sched_[ci].claim_gen));
            }
        }
        platform::Log("stall: main pc=0x%llx lr=0x%llx sp=0x%llx svc=0x%x x0=0x%llx x1=0x%llx x2=0x%llx",
                      static_cast<unsigned long long>(main_st->pc),
                      static_cast<unsigned long long>(main_st->x[30]),
                      static_cast<unsigned long long>(main_st->sp),
                      main_st->svc_num,
                      static_cast<unsigned long long>(main_st->x[0]),
                      static_cast<unsigned long long>(main_st->x[1]),
                      static_cast<unsigned long long>(main_st->x[2]));
        if (main_st->pc >= 0x08020000ull && main_st->pc < 0x10000000ull && (main_st->pc & 3ull) == 0 &&
            can_read_guest(main_st->pc - 16, 32)) {
            const auto* w = reinterpret_cast<const uint32_t*>(fastmem_base_ + main_st->pc);
            platform::Log("stall:   main insns-16: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-4], w[-3], w[-2], w[-1], w[0], w[1], w[2], w[3]);
        }
        if (main_st->x[30] >= 0x08020000ull && main_st->x[30] < 0x10000000ull && (main_st->x[30] & 3ull) == 0 &&
            can_read_guest(main_st->x[30] - 32, 64)) {
            const auto* w = reinterpret_cast<const uint32_t*>(fastmem_base_ + main_st->x[30]);
            platform::Log("stall:   main lr-32:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-8], w[-7], w[-6], w[-5], w[-4], w[-3], w[-2], w[-1]);
            platform::Log("stall:   main lr+0:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
            platform::Log("stall:   main x19=0x%llx x20=0x%llx x21=0x%llx x22=0x%llx",
                          static_cast<unsigned long long>(main_st->x[19]), static_cast<unsigned long long>(main_st->x[20]),
                          static_cast<unsigned long long>(main_st->x[21]), static_cast<unsigned long long>(main_st->x[22]));
            for (int k = 0; k < 4; ++k) {
                if ((w[k] & 0xFC000000u) == 0x94000000u) {
                    const int64_t imm26 = static_cast<int64_t>(static_cast<int32_t>(w[k] << 6) >> 6) * 4;
                    const uint64_t tgt = static_cast<uint64_t>(static_cast<int64_t>(main_st->x[30] + static_cast<uint64_t>(k) * 4ull) + imm26);
                    if (tgt >= 0x08020000ull && tgt < 0x10000000ull && can_read_guest(tgt, 64)) {
                        const auto* tw = reinterpret_cast<const uint32_t*>(fastmem_base_ + tgt);
                        platform::Log("stall:   main bl_tgt=0x%llx: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                      static_cast<unsigned long long>(tgt),
                                      tw[0], tw[1], tw[2], tw[3], tw[4], tw[5], tw[6], tw[7]);
                        platform::Log("stall:   main bl_tgt+32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                                      tw[8], tw[9], tw[10], tw[11], tw[12], tw[13], tw[14], tw[15]);
                    }
                    break;
                }
            }
        }
        if (main_st->svc_num == 0x18 && main_st->x[1] >= 0x100000ull &&
            main_st->x[1] < 0x4000000000ull && (main_st->x[1] & 3ull) == 0 &&
            can_read_guest(main_st->x[1], 4)) {
            uint32_t h0 = 0;
            std::memcpy(&h0, fastmem_base_ + main_st->x[1], 4);
            platform::Log("stall:   main WaitSync h0=0x%x", h0);
        }
        if (main_st->svc_num == 0x34 && main_st->x[0] >= 0x10000000ull &&
            main_st->x[0] < 0x4000000000ull && (main_st->x[0] & 3ull) == 0 &&
            can_read_guest(main_st->x[0], 4)) {
            uint32_t cur_val = 0;
            std::memcpy(&cur_val, fastmem_base_ + main_st->x[0], 4);
            platform::Log("stall:   main *x0=0x%x (want!=0x%llx)", cur_val,
                          static_cast<unsigned long long>(main_st->x[2]));
        }
        uint64_t fp = main_st->x[29];
        for (int f = 0; f < 8 && fp >= 0x10000000ull && fp < memory::kFastmemSize - 16ull && (fp & 7ull) == 0 &&
                        can_read_guest(fp, 16); ++f) {
            uint64_t nfp = 0, nlr = 0;
            std::memcpy(&nfp, fastmem_base_ + fp, 8);
            std::memcpy(&nlr, fastmem_base_ + fp + 8, 8);
            platform::Log("stall:   main bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp), static_cast<unsigned long long>(nlr));
            if (nfp <= fp) break;
            fp = nfp;
        }
    }
    uint64_t seen_bt_sig[16]{};
    size_t seen_bt_cnt = 0;
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t seen_pc[8]{};
    size_t seen_pc_cnt = 0;
#endif
    for (size_t i = 0; i < kMaxGuestThreads; ++i) {
        if (!guest_threads_[i].used || !guest_threads_[i].started) continue;
        const auto& s = guest_threads_[i].handle.state;
        const bool is_fin = guest_threads_[i].handle.finished;
        if (is_fin) continue;
        const bool is_cv = (s.svc_num == 0x1c);
        const bool is_ws = (s.svc_num == 0x18);
        const bool is_mtx = (s.svc_num == 0x1a || s.svc_num == 0x1b);
        const bool is_wa_hi = (s.svc_num == 0x34 && i >= 0x45u && i <= 0x68u);
        const bool is_spin = (!is_cv && !is_ws && !is_mtx && s.svc_num != 0x34 && s.svc_num != 0x0b);
        if (is_cv || is_spin || is_ws || is_mtx || is_wa_hi) {
            const uint32_t s_svc = s.svc_num;
            const uint64_t s_pc = s.pc;
            const uint64_t s_lr = s.x[30];
            const uint64_t s_x0 = s.x[0];
            const uint64_t s_x1 = s.x[1];
            const uint64_t s_fp = s.x[29];
            uint32_t extra = 0;
            if (s_svc == 0x18 && s_x1 >= 0x100000ull && s_x1 < 0x4000000000ull &&
                can_read_guest(s_x1, 4)) {
                std::memcpy(&extra, fastmem_base_ + s_x1, 4);
            } else if (s_svc == 0x34 && s_x0 >= 0x100000ull && s_x0 < 0x4000000000ull &&
                       can_read_guest(s_x0, 4)) {
                std::memcpy(&extra, fastmem_base_ + s_x0, 4);
            } else if (s_svc == 0x1a && s_x1 >= 0x100000ull && s_x1 < 0x4000000000ull &&
                       can_read_guest(s_x1, 4)) {
                std::memcpy(&extra, fastmem_base_ + s_x1, 4);
            }
            const char* kind = is_spin ? "SPIN"
                                       : (is_cv ? "CV" : (is_ws ? "WS" : (is_mtx ? "MTX" : "WA")));
            platform::Log("stall: thr 0x%zx %s c=%u p=%d svc=0x%x pc=0x%llx lr=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx val=0x%x",
                          0x30000u + i, kind,
                          s.core_id, guest_threads_[i].priority,
                          s_svc,
                          static_cast<unsigned long long>(s_pc),
                          static_cast<unsigned long long>(s_lr),
                          static_cast<unsigned long long>(s_x0),
                          static_cast<unsigned long long>(s_x1),
                          static_cast<unsigned long long>(s.x[2]),
                          static_cast<unsigned long long>(s.x[3]), extra);
            if (s_svc == 0x34 && s_x0 >= 0x100000ull && s_x0 < 0x4000000000ull &&
                can_read_guest(s_x0, 4) &&
                ((s_x1 == kArbWaitIfEqual && extra != static_cast<uint32_t>(s.x[2])) ||
                 s_lr == 0xd10181cull)) {
                ArbBucket& ab = BucketFor(s_x0);
                const uint32_t wcnt = ab.waiter_count.load(std::memory_order_acquire);
                const int tr = pthread_mutex_trylock(&ab.mtx);
                int in_b = -1, match = -1, woken = -1;
                if (tr == 0) {
                    in_b = 0; match = 0; woken = 0;
                    for (ArbBucket::Waiter* w = ab.head; w != nullptr; w = w->next) {
                        ++in_b;
                        if (w->addr == s_x0) {
                            ++match;
                            if (w->woken) ++woken;
                        }
                    }
                    pthread_mutex_unlock(&ab.mtx);
                }
                platform::Log("stall:   ARB_DIAG thr=0x%zx addr=0x%llx mem=0x%x exp=0x%llx wcnt=%u tr=%d in_b=%d match=%d woken=%d",
                              0x30000u + i, static_cast<unsigned long long>(s_x0), extra,
                              static_cast<unsigned long long>(s.x[2]), wcnt, tr, in_b, match, woken);
                if (s_lr >= 0x08020040ull && s_lr < 0x10000000ull && (s_lr & 3ull) == 0 &&
                    can_read_guest(s_lr - 32, 64)) {
                    const auto* lw = reinterpret_cast<const uint32_t*>(fastmem_base_ + s_lr);
                    platform::Log("stall:   lr-32: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  lw[-8], lw[-7], lw[-6], lw[-5], lw[-4], lw[-3], lw[-2], lw[-1]);
                    platform::Log("stall:   lr+0:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  lw[0], lw[1], lw[2], lw[3], lw[4], lw[5], lw[6], lw[7]);
                }
            } else if ((s_svc == 0x1b || s_svc == 0x1a) &&
                       ((s_svc == 0x1b ? s_x0 : s_x1) >= 0x100000ull &&
                        (s_svc == 0x1b ? s_x0 : s_x1) < 0x4000000000ull)) {
                const uint64_t maddr = (s_svc == 0x1b) ? s_x0 : s_x1;
                const bool readable = can_read_guest(maddr, 4);
                MtxBucket& mb = MtxBucketFor(maddr);
                const uint32_t wcnt = mb.waiter_count.load(std::memory_order_acquire);
                const int tr = pthread_mutex_trylock(&mb.mtx);
                int in_b = -1, match = -1;
                if (tr == 0) {
                    in_b = 0; match = 0;
                    for (MtxWaiter* w = mb.head; w != nullptr; w = w->next) {
                        ++in_b;
                        if (w->addr == maddr) ++match;
                    }
                    pthread_mutex_unlock(&mb.mtx);
                }
                if (s_svc == 0x1b || !readable || tr != 0 || extra == 0u) {
                    platform::Log("stall:   MTX_DIAG thr=0x%zx svc=0x%x addr=0x%llx read=%d mem=0x%x wcnt=%u tr=%d in_b=%d match=%d",
                                  0x30000u + i, s_svc, static_cast<unsigned long long>(maddr),
                                  readable ? 1 : 0, extra, wcnt, tr, in_b, match);
                }
                if (s_svc == 0x1a && readable) {
                    const uint32_t owner = extra & 0x3fffffffu;
                    if (owner != 0u && owner != 0x28001u && owner != 1u) {
                        const bool locked_tm = (pthread_mutex_trylock(&thread_mtx_) == 0);
                        const int oslot = DecodeThreadHandle(owner);
                        const bool ofin = (oslot >= 0) &&
                                          __atomic_load_n(&guest_threads_[oslot].handle.finished, __ATOMIC_ACQUIRE);
                        const bool oclosed = (oslot >= 0) && guest_threads_[oslot].closed;
                        if (locked_tm) pthread_mutex_unlock(&thread_mtx_);
                        if (oslot < 0 || ofin || oclosed) {
                            platform::Log("stall:   MTX_DEAD_OWNER thr=0x%zx addr=0x%llx owner=0x%x slot=%d fin=%d closed=%d mem=0x%x",
                                          0x30000u + i, static_cast<unsigned long long>(maddr),
                                          owner, oslot, ofin ? 1 : 0, oclosed ? 1 : 0, extra);
                        }
                    }
                }
            }
            {
                uint64_t bt0_lr = 0;
                if (s_fp >= 0x10000000ull && s_fp < memory::kFastmemSize - 16ull &&
                    (s_fp & 7ull) == 0 && can_read_guest(s_fp, 16)) {
                    std::memcpy(&bt0_lr, fastmem_base_ + s_fp + 8, 8);
                }
                const uint64_t sig = (static_cast<uint64_t>(s_svc) << 48) ^ s_lr ^
                                     (bt0_lr * 0x9e3779b97f4a7c15ull);
                bool already = false;
                for (size_t k = 0; k < seen_bt_cnt; ++k) {
                    if (seen_bt_sig[k] == sig) { already = true; break; }
                }
                if (!already && seen_bt_cnt < 16u && s_fp >= 0x10000000ull &&
                    s_fp < memory::kFastmemSize - 16ull && (s_fp & 7ull) == 0) {
                    seen_bt_sig[seen_bt_cnt++] = sig;
                    uint64_t fp = s_fp;
                    for (int f = 0; f < 6 && fp >= 0x10000000ull && fp < memory::kFastmemSize - 16ull &&
                                    (fp & 7ull) == 0 && can_read_guest(fp, 16); ++f) {
                        uint64_t nfp = 0, nlr = 0;
                        std::memcpy(&nfp, fastmem_base_ + fp, 8);
                        std::memcpy(&nlr, fastmem_base_ + fp + 8, 8);
                        platform::Log("stall:   thr 0x%zx bt[%d] fp=0x%llx lr=0x%llx",
                                      0x30000u + i, f, static_cast<unsigned long long>(fp),
                                      static_cast<unsigned long long>(nlr));
                        if (nfp <= fp) break;
                        fp = nfp;
                    }
                }
            }
#ifndef MARIACHII_PUBLIC_BUILD
            if (is_spin && s_pc >= 0x08020000ull && s_pc < 0x10000000ull && (s_pc & 3ull) == 0 &&
                can_read_guest(s_pc, 64)) {
                bool pc_seen = false;
                for (size_t k = 0; k < seen_pc_cnt; ++k) {
                    if (seen_pc[k] == s_pc) { pc_seen = true; break; }
                }
                if (!pc_seen && seen_pc_cnt < 8u) {
                    seen_pc[seen_pc_cnt++] = s_pc;
                    const auto* w = reinterpret_cast<const uint32_t*>(fastmem_base_ + s_pc);
                    platform::Log("stall:   insns@pc+0:  %08x %08x %08x %08x %08x %08x %08x %08x",
                                  w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                    platform::Log("stall:   insns@pc+32: %08x %08x %08x %08x %08x %08x %08x %08x",
                                  w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
                }
            }
#endif
        }
    }
    int cv_cnt = 0;
    for (size_t bi = 0; bi < kSyncBuckets; ++bi) {
        pthread_mutex_lock(&cv_buckets_[bi].mtx);
        for (CvWaiter* w = cv_buckets_[bi].head; w != nullptr; w = w->next) {
            ++cv_cnt;
        }
        pthread_mutex_unlock(&cv_buckets_[bi].mtx);
    }
    const auto ks = GetStats();
    platform::Log("stall: active_cv_waiters=%d svc_total=%llu wait_addr=%llu exited_log=%u",
                  cv_cnt, static_cast<unsigned long long>(ks.svc_total),
                  static_cast<unsigned long long>(ks.svc_wait_addr), exited_cnt);
    for (uint32_t k = 0; k < exited_cnt; ++k) {
        const auto& r = exited_snap[k];
#ifndef MARIACHII_PUBLIC_BUILD
        platform::Log("stall: exited[%u] slot=0x%x tag=0x%x reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u insn=0x%08x x0=\"%s\" ts_ms=%llu",
                      k, r.slot, r.handle_tag, r.exit_reason, r.svc_num,
                      static_cast<unsigned long long>(r.pc),
                      static_cast<unsigned long long>(r.lr),
                      static_cast<unsigned long long>(r.sp),
                      static_cast<unsigned>(r.hit_break), r.break_reason, r.break_res,
                      static_cast<unsigned>(r.hit_exit_svc),
                      r.bad_insn, r.x0_ascii,
                      static_cast<unsigned long long>(r.ts_ms));
#else
        platform::Log("stall: exited[%u] slot=0x%x tag=0x%x reason=%u svc=0x%x pc=0x%llx lr=0x%llx sp=0x%llx brk=%u/0x%x/0x%08x exit_svc=%u ts_ms=%llu",
                      k, r.slot, r.handle_tag, r.exit_reason, r.svc_num,
                      static_cast<unsigned long long>(r.pc),
                      static_cast<unsigned long long>(r.lr),
                      static_cast<unsigned long long>(r.sp),
                      static_cast<unsigned>(r.hit_break), r.break_reason, r.break_res,
                      static_cast<unsigned>(r.hit_exit_svc),
                      static_cast<unsigned long long>(r.ts_ms));
#endif
    }
}

void Microkernel::SignalProcessWideKeyImpl(uint64_t cv_addr, int32_t count) {
    auto* cv_word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + cv_addr);
    CvBucket& cb = CvBucketFor(cv_addr);
    pthread_mutex_lock(&cb.mtx);
    int32_t woken = 0;
    while (count <= 0 || woken < count) {
        CvWaiter* best = nullptr;
        int32_t best_prio = INT32_MAX;
        for (CvWaiter* w = cb.head; w != nullptr; w = w->next) {
            if (w->cv_addr == cv_addr && !w->signaled && w->priority < best_prio) {
                best_prio = w->priority;
                best = w;
            }
        }
        if (best == nullptr) break;
        __atomic_store_n(&best->signaled, true, __ATOMIC_RELEASE);
        ++woken;
    }
    bool any_left = false;
    for (CvWaiter* w = cb.head; w != nullptr; w = w->next) {
        if (w->cv_addr == cv_addr && !w->signaled) {
            any_left = true;
            break;
        }
    }
    if (!any_left) cv_word->store(0u, std::memory_order_release);
    if (woken > 0) pthread_cond_broadcast(&cb.cv);
    pthread_mutex_unlock(&cb.mtx);
}

void Microkernel::BoostMutexOwner(uint32_t owner_h, int32_t waiter_prio) {
    const int32_t wp = (waiter_prio < 0) ? 0 : ((waiter_prio > 63) ? 63 : waiter_prio);
    uint32_t cur_h = owner_h & 0x3FFFFFFFu;
    for (uint32_t depth = 0u; depth < 8u && cur_h != 0u; ++depth) {
        const int oslot = DecodeThreadHandle(cur_h);
        int32_t* inh_ptr = nullptr;
        int32_t base_prio = 64;
        uint64_t omask = 0;
        uint32_t next_h = 0u;
        if (oslot >= 0) {
            inh_ptr = &guest_threads_[oslot].inherited_prio;
            base_prio = __atomic_load_n(&guest_threads_[oslot].priority, __ATOMIC_ACQUIRE);
            omask = __atomic_load_n(&guest_threads_[oslot].core_mask, __ATOMIC_ACQUIRE);
            next_h = __atomic_load_n(&guest_threads_[oslot].waiting_mutex_owner, __ATOMIC_ACQUIRE);
        } else if (cur_h == 0x28001u || cur_h == 1u) {
            inh_ptr = &main_thread_inherited_prio_;
            base_prio = main_thread_prio_;
            omask = __atomic_load_n(&main_thread_core_mask_, __ATOMIC_ACQUIRE);
            next_h = __atomic_load_n(&main_waiting_mutex_owner_, __ATOMIC_ACQUIRE);
        } else {
            break;
        }
        if (wp < base_prio) {
            int32_t cur = __atomic_load_n(inh_ptr, __ATOMIC_ACQUIRE);
            bool boosted = false;
            while (wp < cur) {
                if (__atomic_compare_exchange_n(inh_ptr, &cur, wp, false, __ATOMIC_ACQ_REL, __ATOMIC_ACQUIRE)) {
                    boosted = true;
                    break;
                }
            }
            if (boosted) {
                WakeCoresInMask(omask);
            }
        }
        next_h &= 0x3FFFFFFFu;
        if (next_h == 0u || next_h == cur_h) break;
        cur_h = next_h;
    }
}

void Microkernel::ClearInheritedPriority(const cpu::CpuState* caller_state) {
    if (caller_state == nullptr) return;
    if (caller_state->tpidrro_el0 >= kThreadTlsBaseVa &&
        caller_state->tpidrro_el0 < kThreadTlsBaseVa + kMaxGuestThreads * 0x1000ull) {
        const size_t idx = static_cast<size_t>((caller_state->tpidrro_el0 - kThreadTlsBaseVa) >> 12);
        if (guest_threads_[idx].used &&
            __atomic_load_n(&guest_threads_[idx].inherited_prio, __ATOMIC_RELAXED) != 64) {
            __atomic_store_n(&guest_threads_[idx].inherited_prio, 64, __ATOMIC_RELEASE);
        }
    } else if (__atomic_load_n(&main_thread_inherited_prio_, __ATOMIC_RELAXED) != 64) {
        __atomic_store_n(&main_thread_inherited_prio_, 64, __ATOMIC_RELEASE);
    }
}

// A blocked guest has already left LockCore. Each wait class uses its own private
// condvar (never shared with CoreSched's cs.mtx or across Mutex/Addr buckets) so
// FreeBSD libthr umtx never binds one pthread_cond_t to distinct mutexes concurrently.
// Pin the route at enqueue so live configuration changes cannot strand a waiter.
// Non-guest/main callers (tpidrro_el0 < kThreadTlsBaseVa) return nullptr and wait on
// the bucket's own mutex-bound condvar (main_mutex_cv_/main_addr_cv_ are never shared
// across unrelated callers with tpidrro_el0 == 0).
pthread_cond_t* Microkernel::PrivateWaitCv(const cpu::CpuState& state, PrivateCvKind kind) {
    if (HOT_PARAM(arb_direct_wake) && state.tpidrro_el0 >= kThreadTlsBaseVa) {
        const uint64_t slot = (state.tpidrro_el0 - kThreadTlsBaseVa) >> 12;
        if (slot < kMaxGuestThreads && &guest_threads_[slot].handle.state == &state) {
            return (kind == PrivateCvKind::Mutex) ? &guest_threads_[slot].mutex_cv
                                                  : &guest_threads_[slot].addr_cv;
        }
    }
    return nullptr;
}

uint64_t Microkernel::AcquireGuestMutex(uint64_t addr, uint32_t tag, const cpu::CpuState& state,
                                        uint32_t expected_owner) {
    auto* word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + addr);
    // A condition-variable wake reacquires the mutex. ArbitrateLock only
    // waits on the exact owner userspace observed, including the wait bit.
    const bool reacquire = expected_owner == UINT32_MAX;
    const uint32_t self = tag & 0x3fffffffu;
    MtxBucket& mb = MtxBucketFor(addr);
    if (reacquire && mb.waiter_count.load(std::memory_order_acquire) == 0u) {
        uint32_t free = 0;
        if (word->compare_exchange_strong(free, tag, std::memory_order_acq_rel)) return kResultSuccess;
    }
    pthread_mutex_lock(&mb.mtx);
    uint32_t cur = word->load(std::memory_order_acquire);
    for (;;) {
        if (!reacquire && ((expected_owner & 0x3fffffffu) == 0u ||
                           cur != (expected_owner | 0x40000000u))) {
            pthread_mutex_unlock(&mb.mtx);
            return kResultSuccess;
        }
        // Match Horizon KConditionVariable::WaitForAddress: if the observed owner handle
        // is invalid or closed, return ResultInvalidHandle instead of waiting forever.
        if (!reacquire) {
            const uint32_t owner_h = expected_owner & 0x3fffffffu;
            const bool is_main_h = (owner_h == 0x28001u || owner_h == 1u);
            const bool is_pseudo_h = (expected_owner == 0xFFFF8000u || expected_owner == 0xFFFF8001u);
            if (!is_main_h && !is_pseudo_h && owner_h != self) {
                const bool owner_valid = IsThreadHandle(owner_h) &&
                                         ((owner_h & 0xFFu) < kMaxGuestThreads) &&
                                         __atomic_load_n(&guest_threads_[owner_h & 0xFFu].open_handle, __ATOMIC_ACQUIRE) == owner_h;
                if (!owner_valid) {
                    pthread_mutex_unlock(&mb.mtx);
                    return kResultInvalidHandle;
                }
            }
        }
        if ((cur & 0x3fffffffu) == 0u) {
            // Preserve kHasWaiters (0x40000000u) whenever any waiter for addr exists
            // in mb.head so reacquiring over *word == 0 or 0x40000000u cannot strand waiters.
            bool has_waiters = false;
            int32_t inherited = 64;
            for (auto* w = mb.head; w != nullptr; w = w->next) {
                if (w->addr != addr) continue;
                has_waiters = true;
                inherited = std::min(inherited, CurrentThreadPriority(*w->state));
            }
            const uint32_t desired = tag | (has_waiters ? 0x40000000u : 0u);
            if (!word->compare_exchange_strong(cur, desired, std::memory_order_acq_rel)) continue;
            if (has_waiters) {
                const uint32_t owner_tag = tag & 0x3fffffffu;
                for (auto* w = mb.head; w != nullptr; w = w->next) {
                    if (w->addr != addr) continue;
                    if (w->waiting_owner) __atomic_store_n(w->waiting_owner, owner_tag, __ATOMIC_RELEASE);
                }
                if (inherited < 64) BoostMutexOwner(owner_tag, inherited);
            }
            pthread_mutex_unlock(&mb.mtx);
            return kResultSuccess;
        }
        if ((cur & 0x40000000u) != 0u ||
            word->compare_exchange_strong(cur, cur | 0x40000000u, std::memory_order_acq_rel)) break;
    }

    const uint32_t owner = cur & 0x3fffffffu;
    uint32_t* waiting_owner = nullptr;
    const int slot = DecodeThreadHandle(self);
    if (slot >= 0) waiting_owner = &guest_threads_[slot].waiting_mutex_owner;
    else if (self == 0x28001u || self == 1u) waiting_owner = &main_waiting_mutex_owner_;
    if (waiting_owner) __atomic_store_n(waiting_owner, owner, __ATOMIC_RELEASE);
    MtxWaiter node{addr, mb.tail, nullptr, &state, PrivateWaitCv(state, PrivateCvKind::Mutex),
                   waiting_owner, tag};
    if (mb.tail) mb.tail->next = &node;
    else mb.head = &node;
    mb.tail = &node;
    mb.waiter_count.fetch_add(1u, std::memory_order_release);
    const int32_t priority = CurrentThreadPriority(state);
    if (owner != self) BoostMutexOwner(owner, priority);
    if (PollQueuedGrant(mb.mtx, state.core_id, node.polling, node.granted)) {
        node.stamp.Finish(static_cast<uint8_t>(priority));
        return kResultSuccess;
    }
    while (!node.granted && !stop_requested_.load(std::memory_order_acquire)) {
        MARIACHII_COND_WAIT(node.wake_cv ? node.wake_cv : &mb.cv, &mb.mtx, "AcquireGuestMutex");
    }
    if (!node.granted) {
        if (waiting_owner) __atomic_store_n(waiting_owner, 0u, __ATOMIC_RELEASE);
        DetachWaiter(mb, node);
    }
    pthread_mutex_unlock(&mb.mtx);
    node.stamp.Finish(static_cast<uint8_t>(priority));
    return kResultSuccess;
}

void Microkernel::ReleaseGuestMutex(uint64_t addr, const cpu::CpuState* caller_state) {
    auto* word = reinterpret_cast<std::atomic<uint32_t>*>(fastmem_base_ + addr);
    MtxBucket& mb = MtxBucketFor(addr);
    pthread_mutex_lock(&mb.mtx);
    // Choose by effective guest priority, FIFO on ties.
    MtxWaiter* next = nullptr;
    int32_t best = 65;
    for (auto* w = mb.head; w; w = w->next) {
        if (w->addr != addr) continue;
        const int32_t priority = CurrentThreadPriority(*w->state);
        if (!next || priority < best) {
            next = w;
            best = priority;
        }
    }
    ClearInheritedPriority(caller_state);
    uint32_t notify = 0;
    if (!next) {
        word->store(0u, std::memory_order_seq_cst);
    } else {
        const uint32_t owner = next->tag & 0x3fffffffu;
        DetachWaiter(mb, *next);
        if (next->waiting_owner) __atomic_store_n(next->waiting_owner, 0u, __ATOMIC_RELEASE);
        int32_t inherited = 64;
        bool more = false;
        for (auto* w = mb.head; w; w = w->next) {
            if (w->addr != addr) continue;
            more = true;
            if (w->waiting_owner) __atomic_store_n(w->waiting_owner, owner, __ATOMIC_RELEASE);
            inherited = std::min(inherited, CurrentThreadPriority(*w->state));
        }
        if (inherited < 64) BoostMutexOwner(owner, inherited);
        // Publish the successor directly. A transient zero lets a newcomer
        // bypass the sleeping owner and breaks priority inheritance.
        word->store(next->tag | (more ? 0x40000000u : 0u), std::memory_order_seq_cst);
        next->stamp.Start();
        if (!next->polling) {
            notify = WakeTarget(next->state->core_id, best);
            if (next->wake_cv) pthread_cond_signal(next->wake_cv);
            else pthread_cond_broadcast(&mb.cv);
        }
        next->granted.store(true, std::memory_order_release); // final access
    }
    pthread_mutex_unlock(&mb.mtx);
    NotifyReadyHosts(notify);
}

} // namespace mariachii::kernel
