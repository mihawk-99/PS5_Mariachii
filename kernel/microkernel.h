// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/a64_jit.h"
#include "cpu/cpu_state.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "gpu/ssbo_read_watch.h"
#include "kernel/ipc_hle.h"
#include "loader/multi_nso_loader.h"
#include "memory/guest_memory.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>
#include <vector>

namespace mariachii::kernel {

// Horizon SVCs implemented for Switch / Switch 2 titles
constexpr uint32_t kSvcSetHeapSize = 0x01;
constexpr uint32_t kSvcSetMemoryPermission = 0x02;
constexpr uint32_t kSvcSetMemoryAttribute = 0x03;
constexpr uint32_t kSvcMapMemory = 0x04;
constexpr uint32_t kSvcUnmapMemory = 0x05;
constexpr uint32_t kSvcQueryMemory = 0x06;
constexpr uint32_t kSvcExitProcess = 0x07;
constexpr uint32_t kSvcCreateThread = 0x08;
constexpr uint32_t kSvcStartThread = 0x09;
constexpr uint32_t kSvcExitThread = 0x0a;
constexpr uint32_t kSvcSleepThread = 0x0b;
constexpr uint32_t kSvcGetThreadPriority = 0x0c;
constexpr uint32_t kSvcSetThreadPriority = 0x0d;
constexpr uint32_t kSvcGetThreadCoreMask = 0x0e;
constexpr uint32_t kSvcSetThreadCoreMask = 0x0f;
constexpr uint32_t kSvcGetCurrentProcessorNumber = 0x10;
constexpr uint32_t kSvcSignalEvent = 0x11;
constexpr uint32_t kSvcClearEvent = 0x12;
constexpr uint32_t kSvcMapSharedMemory = 0x13;
constexpr uint32_t kSvcUnmapSharedMemory = 0x14;
constexpr uint32_t kSvcCreateTransferMemory = 0x15;
constexpr uint32_t kSvcCloseHandle = 0x16;
constexpr uint32_t kSvcResetSignal = 0x17;
constexpr uint32_t kSvcWaitSynchronization = 0x18;
constexpr uint32_t kSvcCancelSynchronization = 0x19;
constexpr uint32_t kSvcArbitrateLock = 0x1a;
constexpr uint32_t kSvcArbitrateUnlock = 0x1b;
constexpr uint32_t kSvcWaitProcessWideKeyAtomic = 0x1c;
constexpr uint32_t kSvcSignalProcessWideKey = 0x1d;
constexpr uint32_t kSvcGetSystemTick = 0x1e;
constexpr uint32_t kSvcConnectToNamedPort = 0x1f;
constexpr uint32_t kSvcSendSyncRequest = 0x21;
constexpr uint32_t kSvcSendSyncRequestWithUserBuffer = 0x22;
constexpr uint32_t kSvcGetThreadId = 0x25;
constexpr uint32_t kSvcBreak = 0x26;
constexpr uint32_t kSvcOutputDebugString = 0x27;
constexpr uint32_t kSvcGetInfo = 0x29;
constexpr uint32_t kSvcMapPhysicalMemory = 0x2c;
constexpr uint32_t kSvcUnmapPhysicalMemory = 0x2d;
constexpr uint32_t kSvcSetThreadActivity = 0x32;
constexpr uint32_t kSvcGetThreadContext3 = 0x33;
constexpr uint32_t kSvcWaitForAddress = 0x34;
constexpr uint32_t kSvcSignalToAddress = 0x35;
constexpr uint32_t kSvcSynchronizePreemptionState = 0x36;

// WaitForAddress ArbitrationType
constexpr uint32_t kArbWaitIfLessThan = 0;
constexpr uint32_t kArbDecrementAndWaitIfLessThan = 1;
constexpr uint32_t kArbWaitIfEqual = 2;
constexpr uint32_t kArbWaitIfEqual64 = 3;

// SignalToAddress SignalType
constexpr uint32_t kSigSignal = 0;
constexpr uint32_t kSigSignalAndIncrementIfEqual = 1;
constexpr uint32_t kSigSignalAndModifyByWaitingCountIfEqual = 2;

struct KernelStats {
    uint64_t svc_total = 0;
    uint64_t svc_wait_addr = 0;
    uint64_t svc_signal_addr = 0;
    uint64_t svc_signal_fast_empty = 0;
    uint64_t svc_sleep_yield = 0;
};

struct GuestThreadHandle {
    pthread_t host_thread{};
    void* host_stack_base = nullptr;
    size_t host_stack_map_bytes = 0;
    cpu::CpuState state{};
    uint32_t core_id = 0;
    bool finished = false;
    cpu::HaltReason exit_reason = cpu::HaltReason::None;
};

// Lock-free microkernel for PS5 Zen 2:
// - Zero global kernel lock on hot SVCs (WaitForAddress 0x34 / SignalToAddress 0x35 / SleepThread 0x0b)
// - 4-core guest threads pinned to CCX 0 (logical CPUs 0..3 sharing one 4 MiB L3)
class Microkernel {
public:
    static constexpr size_t kArbBuckets = 4096; // power of 2

    Microkernel();
    ~Microkernel();

    struct GuestMemoryRegion {
        uint64_t base = 0;
        uint64_t size = 0;
        uint32_t type = 0; // Horizon MemoryType: 0=Free, 3=CodeStatic, 4=CodeMutable, 5=Heap, 11=Stack, 12=Tls
        uint32_t perm = 0; // 1=R, 3=RW, 5=RX
    };

    bool Init(cpu::A64Jit* jit, uint8_t* fastmem_base, platform::VideoOut* video_out = nullptr,
              gpu::Stage1FrontEnd* stage1 = nullptr, gpu::ParallelRecorder* recorder = nullptr,
              memory::GuestMemory* guest_mem = nullptr);
    void RequestStop();
    bool StopRequested() const { return stop_requested_.load(std::memory_order_acquire); }
    void Shutdown();
    void RegisterMemoryRegion(uint64_t base, uint64_t size, uint32_t type, uint32_t perm);
    bool LookupTransferMemory(uint32_t handle, uint64_t* out_va, uint64_t* out_size);
    uint64_t MapManualLoadModule(uint64_t nro_addr, uint64_t nro_size, uint64_t bss_addr,
                                 uint64_t bss_size, uint64_t* out_load_addr);
    uint64_t UnmapManualLoadModule(uint64_t load_addr);
    IpcHle& Ipc() { return ipc_; }
    // Application identity from main.npdm (uses synthetic homebrew ID when main.npdm is absent).
    void SetProgramId(uint64_t program_id) { program_id_ = program_id; ipc_.SetProgramId(program_id); }
    uint64_t ProgramId() const { return program_id_; }
    void SetMainThreadPriority(int32_t prio) { main_thread_prio_ = prio; }
    // Cores reported to the title. A title built for fewer cores sizes its per-core tables for those only.
    void SetAllowedCores(uint64_t mask) {
        if ((mask & 0x3Fu) != 0u) allowed_core_mask_ = mask & 0x3Fu;
    }
    // TotalMemorySize reported to the guest (GetInfo 6; GetInfo 21 = this minus 128 MiB system part).
    static constexpr uint64_t kDefaultGuestTotalMem = 9809ull * 1024 * 1024; // Switch 2 app pool
    static constexpr uint64_t HeapBaseVa() { return kHeapBaseVa; }
    static constexpr uint64_t kStackRegionVa = loader::MultiNsoLoader::kStackRegionVa;
    static constexpr uint64_t kStackRegionSize = loader::MultiNsoLoader::kStackRegionSize;
    static constexpr uint64_t kUserExceptionCtxVa = loader::MultiNsoLoader::kUserExceptionCtxVa;
    static constexpr uint64_t kThreadTlsBaseVa = loader::MultiNsoLoader::kThreadTlsBaseVa;
    static constexpr size_t kMaxGuestThreads = loader::MultiNsoLoader::kMaxGuestThreads;
    static constexpr size_t kThreadTlsUnits = loader::MultiNsoLoader::kThreadTlsUnits;
    static constexpr size_t kDefaultThreadTlsFirstUnit = 40940;
    static constexpr size_t kDefaultPhysFirstUnit = 40960;
    static constexpr size_t kHeapFirstUnit = 229376;             // 14 GiB mapped pool + 10.0 GiB lazy heap
    // Advances thread TLS and physical backing unit cursors past large loaded NSO chains.
    // Must be called after Init() and before any CreateThread or guest memory map SVC.
    bool ConfigureBackingLayout(size_t next_free_unit);
    size_t ThreadTlsFirstUnit() const { return thread_tls_first_unit_; }
    size_t PhysFirstUnit() const { return phys_first_unit_; }
    size_t HeapFirstUnit() const { return kHeapFirstUnit; }
    bool ConfigureHeapOverride(uint64_t bytes);
    bool GuestExitedProcess() const { return guest_exited_process_.load(std::memory_order_acquire); }
    void SetGuestTotalMemory(uint64_t bytes) { guest_total_mem_ = bytes; }
    uint64_t GuestTotalMemory() const { return guest_total_mem_; }
    void SetSystemResourceSize(uint64_t bytes) {
        system_resource_size_ = (bytes > 0x8000000ull) ? bytes : 0x8000000ull;
    }

    // Spawns a guest A64 thread pinned to CCX 0 core `core_id` (0..3).
    bool SpawnThread(GuestThreadHandle& handle, uint32_t core_id, uint64_t entry_pc,
                     uint64_t sp, uint64_t arg0 = 0, uint64_t arg1 = 0, uint64_t tls_va = 0);
    void JoinThread(GuestThreadHandle& handle);

    // Executes a guest thread loop synchronously on the current host thread.
    cpu::HaltReason RunGuestThread(cpu::CpuState& state);
    cpu::HaltReason RunGuestBatch(cpu::CpuState& state);
    bool HandleSvc(cpu::CpuState& state);
    // Handles non-blocking SVCs and uncontended fast paths without releasing CoreSched.
    bool TryHandleFastSvc(cpu::CpuState& state, uint32_t cur_core);
    // Horizon-exact priority-preemptible per-core execution lock with idle-core migration
    // across core_mask: preserves 1-thread-at-a-time and cooperative equal-priority ordering
    // per guest core while letting threads with multi-core core_mask run on any idle allowed
    // core (instead of serializing behind an unrelated thread on ideal_core) and letting
    // strictly higher-priority workers preempt lower-priority threads in < 5 us.
    uint32_t LockCore(uint32_t core_id, uint64_t core_mask, int32_t prio, cpu::CpuState& state,
                      int32_t* out_prio = nullptr);
    void SyncActivePriority(uint32_t core_id, int32_t& prio, const cpu::CpuState& state);
    void PulseTimeSliceQuantum();
    void WaitUntilSchedulerTick(uint64_t tick_ns);
    void YieldPreempted(uint32_t core_id, int32_t& prio, cpu::CpuState& state);
    bool YieldSlice(uint32_t core_id, int32_t& prio, cpu::CpuState& state, bool force_starve);
    void UnlockCore(uint32_t core_id, int32_t prio = 44);
    bool TryHandleYieldSvc(cpu::CpuState& state, uint32_t& cur_core, int32_t& cur_prio,
                           bool force_starve = false, bool* out_yielded = nullptr);
    bool CorePreemptRequested(uint32_t core_id) const {
        return (core_sched_[core_id & 7u].preempt_req.load(std::memory_order_acquire) & ~kHostWake) != 0u;
    }
    bool HasCoreWaiters(uint32_t core_id) const {
        return core_sched_[core_id & 7u].has_waiters.load(std::memory_order_acquire) != 0u;
    }
    bool HasRunnableWaiters(uint32_t core_id) const {
        const uint32_t c = core_id % 6u;
        uint64_t masks[6]{};
        for (uint32_t i = 0u; i < 6u; ++i) {
            masks[i] = core_sched_[i].multi_wait_mask.load(std::memory_order_acquire);
        }
        return sched::HasRunnableWaitersForCore(
            c, core_sched_[c].has_waiters.load(std::memory_order_acquire) != 0u, masks);
    }
    // True only when no other guest thread is running on or queued for `core_id` (direct or
    // multi-core waiter whose core_mask includes `core_id`). Prevents timed-wait spin-finishes
    // from starving runnable peer threads while preserving sub-microsecond 60 FPS pacing when idle.
    bool CanSpinOnCore(uint32_t core_id) const {
        if (core_id >= 6u) return false;
        sched::CoreSpinSnapshot snap{};
        const CoreSched& cs = core_sched_[core_id];
        snap.is_idle = cs.is_idle.load(std::memory_order_acquire) != 0u;
        snap.has_direct_waiters = cs.has_waiters.load(std::memory_order_acquire) != 0u;
        snap.preempt_requested = cs.preempt_req.load(std::memory_order_acquire) != 0u;
        for (uint32_t i = 0u; i < 6u; ++i) {
            snap.multi_wait_masks[i] = core_sched_[i].multi_wait_mask.load(std::memory_order_acquire);
        }
        return sched::CanSpinOnCoreState(static_cast<int>(core_id), snap);
    }
    bool CanSpinOnCore(int core_id) const {
        return core_id >= 0 && CanSpinOnCore(static_cast<uint32_t>(core_id));
    }
    uint16_t ReadTlsDisableCount(const cpu::CpuState& state) const;
    void WriteTlsInterruptFlag(const cpu::CpuState& state, uint16_t val);
    int32_t CurrentThreadPriority(const cpu::CpuState& state) const;
    void CurrentThreadIdealAndMask(const cpu::CpuState& state, uint32_t* out_ideal, uint64_t* out_mask) const;
    uint32_t ReapplyLiveGuestAffinities();

    KernelStats GetStats() const;
    void ResetStats();
    void RecordMainJit(uint32_t cur_core, uint64_t jit_ns, uint64_t lock_ns = 0) {
        auto& s = core_stats_[cur_core & 7u];
        if (jit_ns != 0) {
            s.jit_ns.fetch_add(jit_ns, std::memory_order_relaxed);
            s.jit_exits.fetch_add(1, std::memory_order_relaxed);
            main_jit_ns_.fetch_add(jit_ns, std::memory_order_relaxed);
        }
        if (lock_ns != 0) {
            s.lock_ns.fetch_add(lock_ns, std::memory_order_relaxed);
            main_lock_ns_.fetch_add(lock_ns, std::memory_order_relaxed);
        }
    }
    void LogCoreProfile(uint64_t pres_delta);
    void DumpStallState(const cpu::CpuState* main_st, bool force = false);
#ifndef MARIACHII_PUBLIC_BUILD
    // Dev-build Layer 1C invariant telemetry (0 overhead & 0 symbols in MARIACHII_PUBLIC_BUILD=1).
    static uint64_t DevCondBindingViolations();
#endif

private:
    struct alignas(64) ArbBucket {
        struct Waiter {
            uint64_t addr = 0;
            int32_t priority = 44;
            std::atomic<bool> woken{false};
            Waiter* prev = nullptr;
            Waiter* next = nullptr;
            pthread_cond_t* wake_cv = nullptr;
            bool polling = false;
            uint8_t core = 0;
            [[no_unique_address]] cpu_trace::WakeStamp stamp{};
        };
        Waiter* head = nullptr;
        Waiter* tail = nullptr;
        std::atomic<uint32_t> waiter_count{0};
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
    };

    struct ThreadStartCtx {
        Microkernel* kernel;
        GuestThreadHandle* handle;
    };

    static bool FastSvcCallback(cpu::CpuState* state, uint32_t svc_num, void* user);
    static void* GuestThreadEntry(void* arg);
    uint64_t SvcWaitForAddress(uint64_t addr, uint32_t arb_type, int64_t value, int64_t timeout_ns,
                               int32_t priority, const cpu::CpuState& state);
    uint64_t SvcSignalToAddress(uint64_t addr, uint32_t sig_type, int32_t value, int32_t count,
                                uint32_t core_id = 0);

    ArbBucket& BucketFor(uint64_t addr) {
        const size_t h = ((addr >> 2) * 0x9e3779b97f4a7c15ull) >> 52;
        return buckets_[h & (kArbBuckets - 1)];
    }

    cpu::A64Jit* jit_ = nullptr;
    uint8_t* fastmem_base_ = nullptr;
    uint8_t* dirty_pages_ = nullptr;
    uint8_t* dirty_tables_[4]{};
    alignas(64) std::atomic<uint8_t*> active_dirty_table_{nullptr};
    std::atomic<uint32_t> active_dirty_idx_{0};
    inline uint8_t* ActiveDirtyPages() const {
        uint8_t* p = active_dirty_table_.load(std::memory_order_acquire);
        return (p != nullptr) ? p : dirty_pages_;
    }
    gpu::ParallelRecorder* recorder_ = nullptr;
    memory::GuestMemory* guest_mem_ = nullptr;
    ArbBucket* buckets_ = nullptr;
    IpcHle ipc_{};
    struct HwAliasRange {
        uint64_t dst = 0;
        uint64_t src = 0;
        uint64_t size = 0;
    };
    static constexpr size_t kMaxHwAliases = 256;
    HwAliasRange hw_aliases_[kMaxHwAliases]{};
    size_t hw_alias_count_ = 0;

    // Guest heap & guest-created threads (SVC 0x01 / 0x08 / 0x09 / 0x18 / 0x2c)
    static constexpr uint64_t kAliasBaseVa = 0x100000000ull;
    static constexpr uint64_t kAliasRegionSize = 0x1000000000ull; // 64 GiB (upper 32 GiB = NX2 VAMM)
    static constexpr uint64_t kHeapBaseVa = 0x1200000000ull;      // 72 GiB (non-overlapping, inside 256 GiB fastmem)
    static constexpr uint64_t kHeapRegionSize = 0x280000000ull;   // 10 GiB (fits Switch 2 9809 MiB titles)
    static_assert(loader::MultiNsoLoader::kCodeRegionEndVa <= kAliasBaseVa);
    static_assert(kAliasBaseVa + kAliasRegionSize <= kHeapBaseVa);
    static_assert(kHeapBaseVa + kHeapRegionSize <= kStackRegionVa);
    static_assert(kStackRegionVa + kStackRegionSize <= memory::kFastmemSize);
    static_assert(kDefaultPhysFirstUnit >= kDefaultThreadTlsFirstUnit + kThreadTlsUnits);
    static_assert(kDefaultPhysFirstUnit < kHeapFirstUnit);
    static_assert(kHeapFirstUnit + (kHeapRegionSize / memory::kUnitSize) <= memory::kTotalUnits);
    size_t thread_tls_first_unit_ = kDefaultThreadTlsFirstUnit;
    size_t phys_first_unit_ = kDefaultPhysFirstUnit;
    size_t heap_mapped_units_ = 0;
    size_t lazy_phys_mapped_units_ = 0;
    size_t phys_next_unit_ = kDefaultPhysFirstUnit;
    bool tls_pool_mapped_ = false;
    uint32_t next_tmem_handle_ = 0x40000u;
    struct TransferMemEntry {
        uint32_t handle = 0;
        uint64_t va = 0;
        uint64_t size = 0;
    };
    static constexpr size_t kMaxTransferMems = 256;
    TransferMemEntry tmem_entries_[kMaxTransferMems]{};
    int32_t main_thread_prio_ = 44;
    int32_t main_thread_inherited_prio_ = 64;
    uint32_t main_waiting_mutex_owner_ = 0;
    pthread_cond_t main_sched_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t main_mutex_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t main_addr_cv_ = PTHREAD_COND_INITIALIZER;
    uint64_t program_id_ = 0x0100000000010000ull;
    uint64_t guest_total_mem_ = kDefaultGuestTotalMem;
    uint64_t system_resource_size_ = 0x8000000ull;
    int32_t main_thread_ideal_core_ = 0;
    uint64_t main_thread_core_mask_ = 0x1u;
    pthread_t main_host_thread_{};
    bool main_host_thread_valid_ = false;
    uint64_t allowed_core_mask_ = 0x3Fu;

    struct CvWaiter {
        uint64_t cv_addr = 0;
        int32_t priority = 44;
        bool signaled = false;
        CvWaiter* prev = nullptr;
        CvWaiter* next = nullptr;
    };
    struct MtxWaiter {
        uint64_t addr = 0;
        MtxWaiter* prev = nullptr;
        MtxWaiter* next = nullptr;
        const cpu::CpuState* state = nullptr;
        pthread_cond_t* wake_cv = nullptr;
        uint32_t* waiting_owner = nullptr;
        uint32_t tag = 0;
        std::atomic<bool> granted{false};
        bool polling = false;
        [[no_unique_address]] cpu_trace::WakeStamp stamp{};
    };
    static constexpr size_t kSyncBuckets = 1024;
    struct alignas(64) MtxBucket {
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
        MtxWaiter* head = nullptr;
        MtxWaiter* tail = nullptr;
        std::atomic<uint32_t> waiter_count{0};
    };
    struct alignas(64) CvBucket {
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
        CvWaiter* head = nullptr;
        CvWaiter* tail = nullptr;
    };
    MtxBucket mtx_buckets_[kSyncBuckets]{};
    CvBucket cv_buckets_[kSyncBuckets]{};
    MtxBucket& MtxBucketFor(uint64_t addr) {
        const size_t h = ((addr >> 2) * 0x9e3779b97f4a7c15ull) >> 54;
        return mtx_buckets_[h & (kSyncBuckets - 1)];
    }
    CvBucket& CvBucketFor(uint64_t addr) {
        const size_t h = ((addr >> 2) * 0x9e3779b97f4a7c15ull) >> 54;
        return cv_buckets_[h & (kSyncBuckets - 1)];
    }
    void BoostMutexOwner(uint32_t owner_h, int32_t waiter_prio);
    void ClearInheritedPriority(const cpu::CpuState* caller_state);
    void NotifyMultiWaitersCoreIdle(uint32_t idle_core);
    void WakeCoresInMask(uint64_t core_mask);
    bool AnyCoreIdleInMask(uint64_t mask) const;
    bool ShouldPreemptCoreLocked(uint32_t c) const;
    enum class PrivateCvKind { Mutex, Addr };
    pthread_cond_t* PrivateWaitCv(const cpu::CpuState& state, PrivateCvKind kind);
    bool PollQueuedGrant(pthread_mutex_t& lock, uint32_t core, bool& polling,
                         const std::atomic<bool>& granted);
    uint64_t AcquireGuestMutex(uint64_t addr, uint32_t tag, const cpu::CpuState& state,
                               uint32_t expected_owner = UINT32_MAX);
    void ReleaseGuestMutex(uint64_t addr, const cpu::CpuState* caller_state = nullptr);
    void SignalProcessWideKeyImpl(uint64_t cv_addr, int32_t count);
    struct alignas(64) CoreSched {
        struct PreemptFrame {
            const cpu::CpuState* state = nullptr;
            int32_t prio = 64;
            pthread_cond_t* cv = nullptr;
        };
        struct WaiterNode {
            WaiterNode* prev = nullptr;
            WaiterNode* next = nullptr;
            pthread_cond_t* cv = nullptr;
        };
        pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
        pthread_cond_t cv = PTHREAD_COND_INITIALIZER;
        static constexpr uint32_t kMaxActive = 1u; // exact 1-thread-at-a-time per guest core (Horizon cooperative semantics)
        uint32_t active_cnt = 0;
        int32_t max_active_prio = -1;
        uint32_t active_prios[64]{};
        int32_t best_waiter_prio = 64;
        uint32_t waiter_count = 0;
        uint32_t prio_waiters[64]{};
        WaiterNode* prio_head[64]{};
        WaiterNode* prio_tail[64]{};
        PreemptFrame stack[64]{};
        uint32_t stack_depth = 0;
        uint32_t handoff_waiters = 0;
        uint64_t claim_gen = 0;
        uint64_t last_quantum_gen = UINT64_MAX;
        uint64_t prio_served_gen[64]{};
        uint64_t prio_last_quantum_gen[64]{};
        uint64_t prio_starve_gen[64]{};
        uint64_t prio_starve_since_ns[64]{};
        uint64_t rr_expired_mask = 0;
        std::atomic<uint64_t> active_alt_mask{0};
        uint64_t starve_grace_until_ns = 0;
        uint32_t starve_rescue_budget = 0;
        int32_t starve_rescue_min_prio = 64;
        uint32_t multi_wait_cnt[6]{};
        // Stack-owned hints, linked and consumed only under mtx. They never
        // confer guest eligibility or move a thread between run queues.
        struct SleepHint {
            uint64_t due_ns;
            int32_t priority;
            SleepHint* next;
        };
        SleepHint* sleepers = nullptr;
        uint64_t armed_sleep_ns = 0;
        alignas(64) std::atomic<uint32_t> preempt_req{0};
        std::atomic<uint32_t> has_waiters{0};
        std::atomic<uint32_t> is_idle{1};
        std::atomic<int32_t> running_priority{-1};
        std::atomic<uint64_t> multi_wait_mask{0};
        std::atomic<uint64_t> batch_started_ns{0};
        std::atomic<uint64_t> ready_priorities{0};
    };
    CoreSched core_sched_[8]{};
    // The existing display ticker services short priority-rescue deadlines between ticks.
    pthread_mutex_t rescue_mtx_{};
    pthread_cond_t rescue_cv_{};
    uint64_t rescue_due_[6]{};
    uint64_t ticker_sleep_until_ = 0;
    void RequestRescueCheck(uint32_t c, uint64_t when);
    void StartRescueLocked(uint32_t c, uint64_t fallback_ns);
    static constexpr uint32_t kHostWake = 1u << 29;
    uint32_t WakeTarget(uint32_t core, int32_t priority);
    void ArmSleepHintLocked(uint32_t c);
    void NotifyReadyHosts(uint32_t mask);
    sched::SleepSpinBudget sleep_spin_[6]{};
    int32_t BestRunnablePrioLocked(const CoreSched& cs) const;
    int32_t FindLowestStarvedPrioLocked(const CoreSched& cs, int32_t min_strict_below) const;
    void SanitizeStarveRescueLocked(CoreSched& cs) const;
    pthread_cond_t* ThreadSchedCv(const cpu::CpuState& state);
    void WakeCoreWaitersLocked(CoreSched& cs, bool wake_all);
    struct ManagedThread {
        bool used = false;
        bool started = false;
        bool joined = false;
        bool closed = false; // guest closed the handle; slot is freed once the host thread has finished
        uint8_t gen = 0;     // handle generation counter (0x30000 | (gen << 8) | slot) to prevent ABA (F19)
        // Lock-free mirror of active open handle (0x30000 | (gen << 8) | slot when used && !closed, else 0).
        uint32_t open_handle = 0;
        GuestThreadHandle handle{};
        pthread_cond_t sched_cv = PTHREAD_COND_INITIALIZER;
        pthread_cond_t mutex_cv = PTHREAD_COND_INITIALIZER;
        pthread_cond_t addr_cv = PTHREAD_COND_INITIALIZER;
        uint64_t entry_pc = 0;
        uint64_t arg0 = 0;
        uint64_t sp = 0;
        uint64_t tls_va = 0;
        uint32_t core_id = 0;
        int32_t priority = 44;
        int32_t inherited_prio = 64;
        uint32_t waiting_mutex_owner = 0;
        uint64_t core_mask = 0x1u;
        uint64_t prof_jit_ns = 0;
        uint64_t prof_lock_ns = 0;
        uint64_t prof_exits = 0;
        uint64_t prof_svc_wait_ns = 0;
        uint64_t prof_svc_mtx_ns = 0;
        uint64_t prof_svc_ipc_ns = 0;
        uint32_t last_break_reason = 0;
        uint32_t last_break_res = 0;
        bool hit_break = false;
        bool hit_exit_svc = false;
    };
    struct ExitedThreadRecord {
        uint32_t slot = 0;
        uint32_t handle_tag = 0;
        uint32_t exit_reason = 0; // cpu::HaltReason
        uint32_t svc_num = 0;
        uint64_t pc = 0;
        uint64_t lr = 0;
        uint64_t sp = 0;
        uint32_t break_reason = 0;
        uint32_t break_res = 0;
        uint8_t hit_break = 0;
        uint8_t hit_exit_svc = 0;
        uint16_t pad = 0;
        uint64_t ts_ms = 0;
#ifndef MARIACHII_PUBLIC_BUILD
        uint32_t bad_insn = 0;
        char x0_ascii[48]{};
#endif
    };
    static constexpr size_t kMaxExitedThreadLogs = 32;
    pthread_mutex_t exited_log_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    ExitedThreadRecord exited_threads_[kMaxExitedThreadLogs]{};
    uint32_t exited_thread_write_idx_ = 0;
    uint32_t exited_thread_count_ = 0;
    uint64_t last_stall_dump_sig_ = 0;
    uint64_t last_stall_dump_ns_ = 0;
    uint32_t last_stall_dump_suppressed_ = 0;
    void RecordExitedThread(uint32_t slot, uint32_t handle_tag, const GuestThreadHandle& h,
                            uint32_t break_reason, uint32_t break_res,
                            bool hit_break, bool hit_exit_svc);
    ManagedThread guest_threads_[kMaxGuestThreads]{};
    static bool IsThreadHandle(uint32_t h) { return (h & 0xFFFF0000u) == 0x30000u; }
    int DecodeThreadHandle(uint32_t h) const;
    // A thread handle is signaled only once its guest thread has started and exited (F19).
    bool ThreadHandleSignaled(uint32_t h) const;
    // Joins the finished host thread (if any) and returns slot `i` to the pool. Needs thread_mtx_.
    void FreeThreadSlotLocked(uint32_t i);
    pthread_mutex_t thread_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t mem_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    static constexpr size_t kTrackedTableSize = 524288; // power of 2, O(1) open-addressing hash set (tracks up to 16+ GiB)
    static constexpr uint32_t kTrackedAliasBit = 0x80000000u;
    uint64_t* tracked_unit_vas_ = nullptr;
    uint32_t* tracked_unit_ids_ = nullptr; // backing unit of tracked_unit_vas_[i] (bit 31 = hardware alias pin)
    size_t tracked_unit_count_ = 0;
    struct LazyPhysRange {
        uint64_t va = 0;
        uint64_t size = 0;
        size_t first_unit = 0;
    };
    struct LazyPhysSpan {
        size_t first_unit = 0;
        size_t count = 0;
    };
    struct RoModuleMapping {
        uint64_t load_addr = 0;
        uint64_t nro_addr = 0;
        uint64_t nro_size = 0;
        uint64_t bss_addr = 0;
        uint64_t bss_size = 0;
        uint64_t text_size = 0;
        uint64_t ro_size = 0;
        uint64_t rw_size = 0;
    };
    std::vector<RoModuleMapping> ro_modules_;
    uint64_t ro_next_va_ = 0x20000000ull; // inside ASLR low region [0x20000000..0x3F000000), fallback [0x60000000..0xF0000000)
    std::vector<LazyPhysRange> lazy_phys_ranges_;
    std::vector<LazyPhysSpan> lazy_phys_free_;
    // Units [phys_first_unit_, kHeapFirstUnit) back MapMemory / MapPhysicalMemory / MapSharedMemory.
    // Unmap returns them here; EnsureFastmemRangeMapped takes from this list before bumping phys_next_unit_.
    static constexpr size_t kPhysUnitCount = kHeapFirstUnit - kDefaultPhysFirstUnit;
    uint32_t* phys_free_units_ = nullptr;
    size_t phys_free_count_ = 0;
    bool EnsureFastmemRangeMappedLocked(uint64_t va, size_t size, bool zero_if_already = false);
    bool EnsureFastmemRangeMapped(uint64_t va, size_t size, bool zero_if_already = false);
    bool MapLazyPhysicalRangeLocked(uint64_t va, size_t size, bool* out_slots_full = nullptr,
                                    bool* out_limit_reached = nullptr);
    bool MapLazyPhysicalRange(uint64_t va, size_t size, bool* out_slots_full = nullptr,
                              bool* out_limit_reached = nullptr);
    bool UnmapLazyPhysicalRangeLocked(uint64_t va, size_t size);
    bool FindLazyAliasSourceLocked(uint64_t src, size_t size, size_t* out_first_unit) const;
    bool FindAliasSourceUnitLocked(uint64_t unit_va, size_t* out_unit_id) const;
    bool CanAliasRangeLocked(uint64_t src, size_t size) const;
    bool AliasHeapRangeToFastmem(uint64_t dst, uint64_t src, size_t size);
    bool IsHeapAliasedVa(uint64_t va);
    void ReleaseFastmemRangeLocked(uint64_t va, size_t size);
    void ReleaseFastmemRange(uint64_t va, size_t size);
    bool HasOverlappingRegionLocked(uint64_t va, uint64_t size) const;
    bool IsRangeCoveredByTypeLocked(uint64_t va, uint64_t size, uint32_t expected_type) const;
    bool RemoveMemoryRegionRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type);
    bool RemoveMemoryRegionsOfTypeInRangeLocked(uint64_t va, uint64_t size, uint32_t expected_type);
    bool InsertMemoryRegionLocked(uint64_t base, uint64_t size, uint32_t type, uint32_t perm);
    void RemoveHwAliasSubrangeLocked(uint64_t dst, uint64_t size);
    static constexpr size_t kMaxEvents = 4096;
    std::atomic<bool> event_signaled_[kMaxEvents]{};
    bool sync_cancelled_[kMaxGuestThreads + 1]{};
    pthread_mutex_t event_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t event_cv_ = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> stop_requested_{false};
    std::atomic<bool> guest_exited_process_{false};
    struct GuestMemoryAttrSpan {
        uint64_t base = 0;
        uint64_t size = 0;
        uint32_t attr = 0;
    };
    static void UpdateSpanLocked(std::vector<GuestMemoryAttrSpan>& spans, uint64_t addr, uint64_t size,
                                 uint32_t mask, uint32_t val);
    static void QuerySpanLocked(const std::vector<GuestMemoryAttrSpan>& spans, uint64_t query_addr,
                                uint64_t* io_base, uint64_t* io_size, uint32_t* out_attr);
    void ApplyMemoryAttributeQueryLocked(uint64_t query_addr, uint64_t* io_base, uint64_t* io_size,
                                         uint32_t* out_attr, uint32_t* io_perm) const;
    static constexpr size_t kMaxMemRegions = 262144;
    std::vector<GuestMemoryRegion> mem_regions_;
    std::vector<GuestMemoryAttrSpan> mem_attr_spans_;
    std::vector<GuestMemoryAttrSpan> mem_perm_spans_; // permission + 1, zero means default
    std::vector<GuestMemoryAttrSpan> mem_svc80_spans_; // Switch 2 SVC 0x80 attributes
    std::atomic<uint32_t> has_mem_meta_spans_{0u};
    bool mem_regions_disjoint_ = true;
    void QueryCpuMemoryMeta(uint64_t cpu_va, uint8_t* out_perm, uint32_t* out_attr, uint32_t* out_svc80) const;

    struct alignas(64) PerCoreStats {
        std::atomic<uint64_t> svc_total{0};
        std::atomic<uint64_t> wait_addr{0};
        std::atomic<uint64_t> signal_addr{0};
        std::atomic<uint64_t> signal_fast_empty{0};
        std::atomic<uint64_t> sleep_yield{0};
        std::atomic<uint64_t> jit_ns{0};
        std::atomic<uint64_t> fsvc_ns{0};
        std::atomic<uint64_t> ssvc_ns{0};
        std::atomic<uint64_t> lock_ns{0};
        std::atomic<uint64_t> jit_exits{0};
        std::atomic<uint64_t> ex_fsvc{0};
        std::atomic<uint64_t> ex_ssvc{0};
        std::atomic<uint64_t> ex_slice{0};
        uint32_t fast_svc_waiters = 0;
    };
    void SetCorePreemptLocked(uint32_t c, bool val);
    PerCoreStats core_stats_[8]{};
    std::atomic<uint64_t> main_jit_ns_{0};
    std::atomic<uint64_t> main_lock_ns_{0};
    std::atomic<uint64_t> svc_prof_cnt_[128]{};
    std::atomic<uint64_t> svc_prof_ns_[128]{};
#ifndef MARIACHII_PUBLIC_BUILD
    // Dev-build single-mutex condvar binding checker (POSIX / FreeBSD libthr umtx guard).
    // Compiled out completely when MARIACHII_PUBLIC_BUILD=1.
    struct ScopedCondMutexBinding {
        void* slot = nullptr;
        bool active = false;
        ScopedCondMutexBinding(void* s, bool a) : slot(s), active(a) {}
        ~ScopedCondMutexBinding();
        ScopedCondMutexBinding(const ScopedCondMutexBinding&) = delete;
        ScopedCondMutexBinding& operator=(const ScopedCondMutexBinding&) = delete;
    };
    ScopedCondMutexBinding AssertCondMutexBinding(pthread_cond_t* cv, pthread_mutex_t* mtx,
                                                  const char* site);
    void ClearCondMutexBinding(pthread_cond_t* cv);
    int CondWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx, const char* site);
    int CondTimedWaitChecked(pthread_cond_t* cv, pthread_mutex_t* mtx,
                             const struct timespec* ts, const char* site);
#endif
    std::unique_ptr<gpu::SsboReadWatcher> ssbo_read_watcher_;
    gpu::ParallelRecorder* bound_recorder_ = nullptr;
    bool initialized_ = false;
};

} // namespace mariachii::kernel
