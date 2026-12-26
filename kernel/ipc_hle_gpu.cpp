// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "kernel/ipc_hle.h"
#include "cpu/a64_jit.h"
#include "kernel/cpu_trace.h"
#include "kernel/deadline_sched.h"
#include "memory/scene_residency.h"
#include "kernel/microkernel.h"
#include "kernel/sync_trace.h"
#include "gpu/mframe.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_regs.h"
#include "kernel/frame_timeline.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/memory_account.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "shader/lichii_sass_bridge.h"
#ifndef MARIACHII_HOST_BUILD
#include "ui/perf_overlay.h"
#endif

#include <ps5platform/memory.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

extern "C" {
int sceKernelUsleep(uint32_t microseconds);
int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
int scePthreadSetprio(pthread_t thread, int prio);
}

namespace mariachii::kernel {

extern std::atomic<uint32_t> g_ipc_session_gen;

void IpcHle::PublishFrameSemaphores(uint32_t slot, bool dma, bool snapshot_ready, uint64_t seq) {
    auto& sems = recording_frame_.sems;
    if (dma) slot_has_dma_rb_[slot] = true;
    const uint32_t smode = ActiveSyncMode();
    const bool has_any_ssbo = recorder_->HasPendingSsboReadbacks(slot);
    const bool has_cpu_ssbo = recorder_->HasCpuVisibleSsboReadbacks(slot);
    const bool trace_on = sync_trace::Active();

    uint32_t cpu_rb_first_cs = UINT32_MAX, cpu_rb_last_cs = 0u;
    const bool has_cpu_cs = (recorder_ != nullptr &&
                             recorder_->FrameCpuReadSsboComputeBound(slot, &cpu_rb_first_cs, &cpu_rb_last_cs));
    (void)cpu_rb_last_cs;

    if (!sems.empty()) {
        if (has_cpu_cs) {
            for (auto& s : sems) {
                if (s.point == gpu::ReleasePoint::Completion &&
                    s.after_compute > cpu_rb_first_cs &&
                    (s.producer_mask & gpu::kProdGpuSsboWrite) != 0u) {
                    s.producer_mask |= gpu::kProdCpuReadSsbo;
                    if (s.syncpt_id < kGpuSyncptEnd) {
                        recording_frame_.sp_prod_mask[s.syncpt_id] |= gpu::kProdCpuReadSsbo;
                    }
                }
            }
        }
        const uint32_t total_passes = static_cast<uint32_t>(recording_frame_.passes.size());
        const uint32_t total_computes = static_cast<uint32_t>(recording_frame_.computes.size());
        const uint32_t total_work = total_passes + total_computes;
        const bool has_gpu_work = total_work > 0u;
        const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
        bool has_ts_report = false;
        if (has_gpu_work) {
            for (const auto& s : sems) {
                const bool is_shim = (s.gpu_va >= shim_base &&
                                      s.gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull);
                if (!is_shim && s.long_report && s.payload == 0u && s.gpu_va >= 0x100000ull) {
                    has_ts_report = true;
                    break;
                }
            }
        }
        uint64_t slot_ts_start = 0ull;
        uint64_t slot_ts_end = 0ull;
        uint32_t slot_ts_work = 0u;
        const uint64_t raw_game_busy_ns =
            (has_ts_report && recorder_ != nullptr) ? recorder_->LastKnownGameGpuBusyNs() : 0ull;
        pthread_mutex_lock(&gpu_mtx_);
        const bool prior_nonempty = !slot_pending_sems_[slot].empty();
        if (!prior_nonempty) {
            slot_rb_sp_mask_[slot] = 0u;
            slot_total_passes_[slot] = total_passes;
            slot_total_computes_[slot] = total_computes;
            slot_ts_start_ns_[slot] = 0ull;
            slot_ts_end_ns_[slot] = 0ull;
            slot_ts_total_work_[slot] = 0u;
        } else {
            if (total_passes > slot_total_passes_[slot]) slot_total_passes_[slot] = total_passes;
            if (total_computes > slot_total_computes_[slot]) slot_total_computes_[slot] = total_computes;
        }
        if (has_ts_report) {
            if (slot_ts_end_ns_[slot] == 0ull) {
                // Single-write coherent GPU timestamps: scale pure game GPU busy time (excluding
                // simulated Fat/Slim ballast) with Boost /4 headroom so host RADV emulation latency
                // and cold shader compiles never trigger guest DRS resolution halving, while keeping
                // strict intra-frame and inter-frame monotonicity across all immediate and deferred
                // timestamp reports in the slot without retroactive overwrites.
                uint64_t span = raw_game_busy_ns / 4ull;
                const uint64_t min_span = std::max<uint64_t>(static_cast<uint64_t>(total_work) * 1000ull, 10'000ull);
                constexpr uint64_t kMaxSpanNs = 4'000'000ull;
                if (span < min_span) span = min_span;
                if (span > kMaxSpanNs) span = kMaxSpanNs;
                const uint64_t now_ns = GuestNowNs();
                const uint64_t t_end = std::max<uint64_t>(now_ns, last_gpu_ts_end_ns_ + span + 1000ull);
                const uint64_t t_start = t_end - span;
                last_gpu_ts_end_ns_ = t_end;
                slot_ts_start_ns_[slot] = t_start;
                slot_ts_end_ns_[slot] = t_end;
                slot_ts_total_work_[slot] = total_work;
            }
            slot_ts_start = slot_ts_start_ns_[slot];
            slot_ts_end = slot_ts_end_ns_[slot];
            slot_ts_work = slot_ts_total_work_[slot];
        }
        pthread_mutex_unlock(&gpu_mtx_);
        std::vector<PendingGpuSem> deferred;
        uint32_t deferred_sp_mask = 0u;
        gpu::CrossPageSemaphoreOrder order;
        gpu::CrossPageSemaphoreOrder shadow_order;
        uint32_t published = 0;
        uint32_t blocked = 0;
        for (const auto& s : sems) {
            if (s.gpu_va < 0x100000ull) continue; // null/unmapped report is a no-op
            const uint64_t mapped = TranslateGpuVa(s.gpu_va);
            const uint64_t cpu_va = (mapped >= 0x8000000ull && mapped < 0x4000000000ull) ? mapped : 0ull;
            uint64_t mirror_va = 0ull;
            if (cpu_va != 0ull) {
                if (IsSemRegionSecondPage(cpu_va)) {
                    const uint64_t mva = cpu_va - 0x1000ull;
                    if (!IsSemDirectWord(mva)) mirror_va = mva;
                } else if (IsSemRegionFirstPage(cpu_va)) {
                    mirror_va = cpu_va + 0x1000ull;
                }
            }
            gpu::SemClassifyInput in{};
            in.cpu_va = cpu_va;
            in.mirror_va = mirror_va;
            in.point = s.point;
            in.long_report = s.long_report;
            in.producer_mask = s.producer_mask;
            in.syncpt_id = s.syncpt_id;
            in.slot_has_dma_rb = dma;
            in.slot_has_any_ssbo_rb = has_any_ssbo;
            in.slot_has_cpu_ssbo_rb = has_cpu_ssbo;
            in.snapshot_ready = snapshot_ready;
            in.prior_pending_nonempty = prior_nonempty;
            in.sync_mode = smode;

            gpu::SemClassifyResult res{};
            bool hot_ok = false;
            bool hot_handled = false;
#ifndef MARIACHII_PUBLIC_BUILD
            if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::SyncPolicy)) {
                MARIACHII_HOT_CALL_GUARDED(
                    hot::HotSlot::SyncPolicy, hot::HotSyncOps, hot::HotReaderId::RenderThread,
                    classify_sem, hot_ok, hot_handled,
                    &in, &order, smode == 0u ? &shadow_order : nullptr, &res);
            }
#endif
            if (!(hot_ok && hot_handled)) {
                res = gpu::ClassifySemaphore(in, order, smode == 0u ? &shadow_order : nullptr);
            }
            if (trace_on) {
                sync_trace::Record(
                    sync_trace::Kind::SemClassified, seq, s.gpu_va, submit_seq_counter_, slot,
                    static_cast<uint32_t>(s.channel_id),
                    sync_trace::PackSpScope(s.syncpt_id,
                                            static_cast<uint8_t>((res.defer ? 1u : 0u) |
                                                                 (res.shadow_would_defer ? 2u : 0u) |
                                                                 (static_cast<uint8_t>(s.point) << 2)),
                                            s.producer_mask, static_cast<uint8_t>(res.verdict)),
                    s.payload, static_cast<uint32_t>(res.shadow_verdict),
                    static_cast<uint32_t>(cpu_va & 0xFFFFFFFFu), static_cast<uint32_t>(cpu_va >> 32));
            }
            if (res.defer) {
                deferred.push_back(s);
                blocked += (s.point == gpu::ReleasePoint::InputsConsumed) ? 1u : 0u;
                if (s.syncpt_id < kGpuSyncptEnd) {
                    deferred_sp_mask |= (1u << s.syncpt_id);
                }
            } else {
                uint64_t sem_ts = 0ull;
                const bool is_shim = (s.gpu_va >= shim_base &&
                                      s.gpu_va < shim_base + static_cast<uint64_t>(kMaxSyncpoints) * 0x1000ull);
                if (!is_shim && has_gpu_work && s.long_report && s.payload == 0u &&
                    slot_ts_end > slot_ts_start && slot_ts_work > 0u) {
                    double frac = static_cast<double>(s.after_pass + s.after_compute) /
                                  static_cast<double>(slot_ts_work);
                    if (frac < 0.0) frac = 0.0;
                    if (frac > 1.0) frac = 1.0;
                    sem_ts = slot_ts_start +
                             static_cast<uint64_t>(static_cast<double>(slot_ts_end - slot_ts_start) * frac);
                }
                WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report, sem_ts);
                ++published;
                if (trace_on) {
                    sync_trace::Record(
                        sync_trace::Kind::SemPublished, seq, s.gpu_va, submit_seq_counter_, slot,
                        static_cast<uint32_t>(s.channel_id),
                        sync_trace::PackSpScope(s.syncpt_id, 1u, s.producer_mask, static_cast<uint8_t>(res.verdict)),
                        s.payload, 0u, 0u, 0u);
                }
            }
        }
        if (!deferred.empty()) {
            pthread_mutex_lock(&gpu_mtx_);
            auto& pending = slot_pending_sems_[slot];
            pending.insert(pending.end(), deferred.begin(), deferred.end());
            slot_rb_sp_mask_[slot] |= deferred_sp_mask;
            pthread_mutex_unlock(&gpu_mtx_);
        }
        if (snapshot_ready) {
            timeline::Set(seq, timeline::SnapshotSemaphores, published);
            timeline::Set(seq, timeline::OrderedSemaphores, blocked);
        }
        sems.clear();
    }

    // Per-channel syncpoint advancement at Snapshot for channels with zero DMA/CPU-visible readbacks.
    if (snapshot_ready && smode >= 1u && !dma) {
        auto& frame = recording_frame_;
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (frame.gpu_syncpts[sp] == 0u) continue;
            const uint8_t pmask = frame.sp_prod_mask[sp];
            const bool sp_has_dma = (pmask & gpu::kProdDmaReadback) != 0u;
            const bool sp_has_cpu_ssbo = (pmask & gpu::kProdCpuReadSsbo) != 0u;
            const bool sp_deferred_sem = (slot_rb_sp_mask_[slot] & (1u << sp)) != 0u;
            const bool safe_now =
                !sp_has_dma && !sp_deferred_sem &&
                (smode >= 2u || !sp_has_cpu_ssbo);
            if (safe_now) {
                AdvanceCompletedGpuSyncpt(sp, frame.gpu_syncpts[sp]);
                frame.gpu_syncpts[sp] = 0u;
            }
        }
    }
}

bool IpcHle::Stage1HasPendingReadback() const {
    if (stage1_ == nullptr) return false;
    if (!stage1_->Computes().empty() || !stage1_->OccQueries().empty()) return true;
    for (const auto& cp : stage1_->GpuCopies()) {
        if ((cp.kind == gpu::GpuCopyKind::DmaBufferCopy && cp.copy_bytes >= 4u && cp.copy_bytes <= 2097152u) ||
            (cp.kind == gpu::GpuCopyKind::Fermi2DBlit && cp.dst_linear != 0u) ||
            cp.kind == gpu::GpuCopyKind::DmaImageToBuffer) {
            return true;
        }
    }
    for (const auto& p : stage1_->Passes()) {
        if (p.rt_linear_mask != 0u) return true;
        if (p.draw_count > 0u && p.HasAnyColorRt() && p.rt_depth <= 1u && !p.rt_is_volume &&
            p.rt_base_layer == 0u && p.width > 0u && p.height > 0u &&
            static_cast<uint64_t>(p.width) * static_cast<uint64_t>(p.height) <= 4096ull) {
            return true;
        }
    }
    return false;
}

void IpcHle::NotifyFenceWatch(uint32_t slot, uint64_t gen) {
    if (slot >= 2u || gen == 0ull || !fence_watch_started_) return;
    pthread_mutex_lock(&fence_watch_mtx_);
    fence_watch_gen_[slot] = gen;
    fence_watch_armed_[slot] = true;
    pthread_cond_signal(&fence_watch_cv_);
    pthread_mutex_unlock(&fence_watch_mtx_);
}

void* IpcHle::FenceWatchThreadEntry(void* arg) {
    scePthreadSetaffinity(pthread_self(), sched::kBackgroundCpuMask);
    scePthreadSetprio(pthread_self(), sched::kPrioFlipObserver);
    static_cast<IpcHle*>(arg)->FenceWatchLoop();
    return nullptr;
}

void IpcHle::FenceWatchLoop() {
    for (;;) {
        pthread_mutex_lock(&fence_watch_mtx_);
        while (!fence_watch_stop_ && !fence_watch_armed_[0] && !fence_watch_armed_[1]) {
            pthread_cond_wait(&fence_watch_cv_, &fence_watch_mtx_);
        }
        if (fence_watch_stop_) {
            pthread_mutex_unlock(&fence_watch_mtx_);
            break;
        }
        uint32_t s = 0u;
        if (fence_watch_armed_[0] && fence_watch_armed_[1]) {
            s = (fence_watch_gen_[0] <= fence_watch_gen_[1]) ? 0u : 1u;
        } else {
            s = fence_watch_armed_[0] ? 0u : 1u;
        }
        const uint64_t gen = fence_watch_gen_[s];
        pthread_mutex_unlock(&fence_watch_mtx_);

        if (recorder_ == nullptr || gen == 0ull) {
            pthread_mutex_lock(&fence_watch_mtx_);
            if (fence_watch_gen_[s] == gen) fence_watch_armed_[s] = false;
            pthread_mutex_unlock(&fence_watch_mtx_);
            continue;
        }

        auto is_stop_or_stale = [&]() -> bool {
            if (recorder_->SlotFenceGen(s) != gen) return true;
            pthread_mutex_lock(&fence_watch_mtx_);
            const bool st = fence_watch_stop_ || !fence_watch_armed_[s] || fence_watch_gen_[s] != gen;
            pthread_mutex_unlock(&fence_watch_mtx_);
            return st;
        };

        // Only wake the owner. It rechecks the event and drains all CPU-visible
        // effects itself. The observer never writes or reuses a guest slot.
        using FwRes = gpu::ParallelRecorder::SlotFenceWaitResult;
        bool cpu_rb_signaled = false;
        bool readiness_signaled = false;
        bool fence_signaled = false;
        while (!is_stop_or_stale()) {
            if (!cpu_rb_signaled && !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                MidRbOccSatisfied(s, /*has_dma=*/false)) {
                pthread_mutex_lock(&gpu_mtx_);
                if (recorder_->SlotFenceGen(s) == gen) {
                    cpu_rb_signaled = true;
                    slot_ready_pending_.store(true, std::memory_order_release);
                    if (sync_trace::Active()) {
                        sync_trace::Record(sync_trace::Kind::FenceObserved, slot_timing_seq_[s],
                                           0, 0, s, 0, sync_trace::PackSpScope(0, 3, 0, 0), 0, 0, 0, 0);
                    }
                    pthread_cond_signal(&gpu_cv_);
                }
                pthread_mutex_unlock(&gpu_mtx_);
            }
            if (!readiness_signaled && recorder_->GuestWritesReady(s, gen)) {
                pthread_mutex_lock(&gpu_mtx_);
                if (recorder_->SlotFenceGen(s) == gen) {
                    readiness_signaled = true;
                    slot_ready_pending_.store(true, std::memory_order_release);
                    if (sync_trace::Active()) {
                        sync_trace::Record(sync_trace::Kind::FenceObserved, slot_timing_seq_[s],
                                           0, 0, s, 0, sync_trace::PackSpScope(0, 2, 0, 0), 0, 0, 0, 0);
                    }
                    pthread_cond_signal(&gpu_cv_);
                }
                pthread_mutex_unlock(&gpu_mtx_);
            }
            const FwRes wr = recorder_->WaitSlotFenceHandle(s, gen, 0ull);
            if (wr == FwRes::Signaled) {
                fence_signaled = true;
                break;
            }
            if (wr == FwRes::StaleOrCompleted) {
                if (recorder_->SlotFenceGen(s) == gen) {
                    fence_signaled = true;
                }
                break;
            }
#ifdef MARIACHII_HOST_BUILD
            usleep(100);
#else
            sceKernelUsleep(100);
#endif
        }
        if (fence_signaled) {
            pthread_mutex_lock(&gpu_mtx_);
            if (!readiness_signaled && recorder_->SlotFenceGen(s) == gen)
                slot_ready_pending_.store(true, std::memory_order_release);
            pthread_cond_signal(&gpu_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
        }
        pthread_mutex_lock(&fence_watch_mtx_);
        if (fence_watch_gen_[s] == gen) {
            fence_watch_armed_[s] = false;
        }
        pthread_mutex_unlock(&fence_watch_mtx_);
    }
}

void IpcHle::GpuThreadLoop() {
    pending_rb_sem_since_ns_ = 0;
    uint64_t unsub_sp_since_ns = 0;
    for (;;) {
        GpuWorkItem item{};
        pthread_mutex_lock(&gpu_mtx_);
        ServiceRenderer();
        if (gpu_stop_) {
            gpu_busy_ = false;
            pthread_cond_broadcast(&gpu_done_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
            break;
        }
        if (gpu_queue_.empty()) {
            cpu_trace::Span wait(cpu_trace::Work::WaitInput);
            while (gpu_queue_.empty() && !gpu_stop_) {
#ifndef MARIACHII_HOST_BUILD
                if (keyboard_redraw_ && frame_phase_ == FramePhase::Idle && !preparing_prefix_) {
                    keyboard_redraw_ = false;
                    if (keyboard_.Visible() || keyboard_standalone_) {
                        const bool entering = !keyboard_standalone_;
                        keyboard_standalone_ = keyboard_.Visible();
                        gpu_busy_ = true;
                        pthread_mutex_unlock(&gpu_mtx_);
                        recorder_->PresentIdleKeyboard(entering, vsync_ticks_.load(std::memory_order_acquire));
                        pthread_mutex_lock(&gpu_mtx_);
                        if (gpu_stop_ || !gpu_queue_.empty()) break;
                    }
                }
#endif
                auto any_gpu_sp_pending = [&]() -> bool {
                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                        if (frame_max_gpu_syncpt_[sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                            return true;
                        }
                    }
                    return false;
                };
                const uint32_t sp_mem_mask = syncpt_mem_armed_mask_.load(std::memory_order_acquire);
                const bool sp_mem_armed = (sp_mem_mask != 0u);
                const bool sp_poll_only = !sp_mem_armed && active_syncpt1_waiters_ == 0u &&
                                          syncpt1_poll_req_.load(std::memory_order_acquire);
                if (active_syncpt1_waiters_ > 0u || sp_mem_armed || sp_poll_only) {
                    const bool has_parked = (stage1_ != nullptr && stage1_->HasParkedChannels());
                    if (!has_parked) {
                        std::memset(parked_min_gpu_syncpt_, 0, sizeof(parked_min_gpu_syncpt_));
                    }
                    const bool stage1_rb = Stage1HasPendingReadback();
                    // First, drain any Vulkan slot whose GPU fence is ALREADY signaled (0 ms, non-blocking).
                    // Double-buffered engines frequently poll/wait on Frame N-1 while Frame N is in flight;
                    // advancing the already-completed slot avoids serializing the entire pipeline.
                    if (recorder_ != nullptr) {
                        bool any_ready_slot = false;
                        uint32_t ready_mask = 0u;
                        uint32_t early_rb_mask = 0u;
                        const bool can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            bool slot_has = slot_has_dma_rb_[s] || recorder_->HasPendingCopyReadbacks(s) ||
                                            !slot_pending_sems_[s].empty() ||
                                            recorder_->HasPendingOccQueries(s) ||
                                            recorder_->HasPendingSsboReadbacks(s);
                            for (uint32_t sp = kGpuSyncptBase; !slot_has && sp < kGpuSyncptEnd; ++sp) {
                                if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    slot_has = true;
                                }
                            }
                            if (slot_has && recorder_->PollSlotReadbacks(s)) {
                                ready_mask |= (1u << s);
                                any_ready_slot = true;
                            } else if (can_drain_ssbo && slot_has &&
                                       !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                                       !slot_has_dma_rb_[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                                       recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                                       MidRbOccSatisfied(s, slot_has_dma_rb_[s])) {
                                early_rb_mask |= (1u << s);
                                any_ready_slot = true;
                            }
                        }
                        if (any_ready_slot) {
                            uint32_t prev_sp[kGpuSyncptEnd]{};
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                prev_sp[sp] = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                            }
                            // Prefix planning has a dedicated translation lane and
                            // never dispatches workers. Only this thread can seal.
                            const bool parallel = can_drain_ssbo && HOT_PARAM(readback_parallel);
                            pthread_mutex_unlock(&gpu_mtx_);
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if ((ready_mask & (1u << s)) != 0u) {
                                    DrainSlotReadbacks(s, false, 0.0,
                                                       /*drain_ssbos=*/can_drain_ssbo,
                                                       /*concurrent_guest=*/true,
                                                       /*priority_only=*/false,
                                                       /*allow_parallel=*/parallel);
                                } else if ((early_rb_mask & (1u << s)) != 0u) {
                                    recorder_->ClearCpuRbEventArmed(s);
                                    slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                                    DrainSlotReadbacks(s, false, 0.0,
                                                       /*drain_ssbos=*/true,
                                                       /*concurrent_guest=*/true,
                                                       /*priority_only=*/true,
                                                       /*allow_parallel=*/false);
                                }
                            }
                            pthread_mutex_lock(&gpu_mtx_);
                            bool polled_advanced = false;
                            uint32_t advanced_mask = 0u;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (__atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED) > prev_sp[sp]) {
                                    polled_advanced = true;
                                    advanced_mask |= (1u << sp);
                                }
                            }
                            if (advanced_mask != 0u) {
                                syncpt_mem_armed_mask_.fetch_and(~advanced_mask, std::memory_order_release);
                            }
                            if (gpu_stop_ || !gpu_queue_.empty()) break;
                            if (polled_advanced && active_syncpt1_waiters_ == 0u &&
                                syncpt_mem_armed_mask_.load(std::memory_order_acquire) == 0u) {
                                syncpt1_poll_req_.store(false, std::memory_order_release);
                                continue;
                            }
                        }
                    }
                    if (sp_poll_only) {
                        // Non-blocking QueryCounter poll: never stall on an in-flight Vulkan frame.
                        // If both slots are idle and there is no pending Stage 1 readback, we can
                        // advance unsubmitted CPU-only syncpoints immediately with 0 ms GPU stall.
                        bool any_slot_busy = false;
                        for (uint32_t s = 0u; s < 2u && !any_slot_busy; ++s) {
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    any_slot_busy = true;
                                    break;
                                }
                            }
                        }
                        if (!any_slot_busy && !stage1_rb && frame_phase_ == FramePhase::Idle &&
                            !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                            slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty()) {
                            uint32_t safe_targets[kGpuSyncptEnd]{};
                            bool any_unsub = false;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                uint32_t target_sp = frame_max_gpu_syncpt_[sp];
                                if (has_parked && parked_min_gpu_syncpt_[sp] != 0u && target_sp >= parked_min_gpu_syncpt_[sp]) {
                                    target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                                }
                                if (target_sp > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                    safe_targets[sp] = target_sp;
                                    any_unsub = true;
                                }
                            }
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                            if (any_unsub) {
                                pthread_mutex_unlock(&gpu_mtx_);
                                if (stage1_ != nullptr) {
                                    stage1_->FlushDeferredCbufsNow();
                                    stage1_->SnapshotUnsnapshottedVbRanges();
                                }
                                FlushPendingSemaphores();
                                for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                    if (safe_targets[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                }
                                pthread_mutex_lock(&gpu_mtx_);
                                continue;
                            }
                        } else if (!stage1_rb || !any_gpu_sp_pending()) {
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                        }
                    } else {
                        // Blocking syncpoint wait (active_syncpt1_waiters_ > 0 or syncpt_mem_armed_mask_ != 0).
                        // Only wait on slots that actually advance a requested syncpoint!
                        constexpr uint32_t kAllGpuSpMask =
                            ((1u << kGpuSyncptEnd) - 1u) & ~((1u << kGpuSyncptBase) - 1u);
                        uint32_t needed_mask = sp_mem_mask;
                        if (active_syncpt1_waiters_ > 0u) {
                            uint32_t slot_wait_cnt = 0u;
                            for (uint32_t i = 0u; i < 32u; ++i) {
                                if (syncpt1_waiters_[i].active && IsGpuSyncpt(syncpt1_waiters_[i].sp_id)) {
                                    needed_mask |= (1u << syncpt1_waiters_[i].sp_id);
                                    ++slot_wait_cnt;
                                }
                            }
                            if (active_syncpt1_waiters_ > slot_wait_cnt) {
                                needed_mask |= kAllGpuSpMask; // nvhost-ctrl blocking wait
                            }
                        }
                        int oldest_slot = -1;
                        uint32_t oldest_val = 0xFFFFFFFFu;
                        for (uint32_t s = 0u; s < 2u; ++s) {
                            uint32_t smax = 0u;
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if ((needed_mask & (1u << sp)) == 0u) continue;
                                const uint32_t cur = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                                if (slot_gpu_syncpt_[s][sp] > cur && slot_gpu_syncpt_[s][sp] > smax) {
                                    smax = slot_gpu_syncpt_[s][sp];
                                }
                            }
                            if (smax > 0u && smax < oldest_val) {
                                oldest_val = smax;
                                oldest_slot = static_cast<int>(s);
                            }
                        }
                        if (oldest_slot >= 0 && recorder_ != nullptr) {
                            // Never block gpu_thread (Stage 1 parser!) inside vkWaitForFences while
                            // an in-flight Vulkan frame is still running on GPU: PollSlotFence above
                            // already drains completed slots in 0 ms, and a short timedwait on gpu_cv_
                            // wakes gpu_thread in ~2 us the instant Guest CPU submits more GPFIFO work!
                            struct timespec ts {};
                            clock_gettime(CLOCK_REALTIME, &ts);
                            ts.tv_nsec += fence_watch_started_ ? 1'000'000l : 300'000l;
                            if (ts.tv_nsec >= 1'000'000'000l) {
                                ts.tv_sec += 1;
                                ts.tv_nsec -= 1'000'000'000l;
                            }
                            pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                            continue;
                        }
                        // Check if ANY Vulkan slot still has an in-flight GPU fence before advancing
                        // unsubmitted syncpoints; if so, yield briefly on gpu_cv_ instead of calling
                        // blocking WaitAllInFlight() on the parser thread.
                        bool any_slot_inflight = false;
                        if (recorder_ != nullptr) {
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if (!recorder_->PollSlotFence(s)) {
                                    any_slot_inflight = true;
                                }
                            }
                        }
                        if (any_slot_inflight) {
                            struct timespec ts {};
                            clock_gettime(CLOCK_REALTIME, &ts);
                            ts.tv_nsec += fence_watch_started_ ? 1'000'000l : 300'000l;
                            if (ts.tv_nsec >= 1'000'000'000l) {
                                ts.tv_sec += 1;
                                ts.tv_nsec -= 1'000'000'000l;
                            }
                            pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                            continue;
                        }
                        uint32_t safe_targets[kGpuSyncptEnd]{};
                        bool any_advance = false;
                        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                            if ((needed_mask & (1u << sp)) == 0u) continue;
                            const uint32_t max_sp = (slot_gpu_syncpt_[0][sp] > slot_gpu_syncpt_[1][sp])
                                                        ? slot_gpu_syncpt_[0][sp]
                                                        : slot_gpu_syncpt_[1][sp];
                            uint32_t target_sp = (frame_max_gpu_syncpt_[sp] > max_sp) ? frame_max_gpu_syncpt_[sp] : max_sp;
                            if (has_parked && parked_min_gpu_syncpt_[sp] != 0u && target_sp >= parked_min_gpu_syncpt_[sp]) {
                                target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                            }
                            const uint32_t completed_sp = __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED);
                            const uint32_t safe_t = stage1_rb ? max_sp : target_sp;
                            if (safe_t > completed_sp) {
                                safe_targets[sp] = safe_t;
                                any_advance = true;
                            }
                        }
                        if (!stage1_rb || any_advance || !any_gpu_sp_pending()) {
                            syncpt_mem_armed_mask_.fetch_and(~sp_mem_mask, std::memory_order_release);
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                        }
                        if (any_advance) {
                            const bool can_drain_ssbo = (frame_phase_ == FramePhase::Idle);
                            const bool can_flush_psem =
                                !stage1_rb && can_drain_ssbo &&
                                !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty();
                            pthread_mutex_unlock(&gpu_mtx_);
                            const uint64_t tsp0 = platform::NowNs();
                            if (recorder_ != nullptr) {
                                DrainSlotReadbacks(0u, false, 0.0, /*drain_ssbos=*/can_drain_ssbo,
                                                   /*concurrent_guest=*/true, /*priority_only=*/false,
                                                   /*allow_parallel=*/false);
                                DrainSlotReadbacks(1u, false, 0.0, /*drain_ssbos=*/can_drain_ssbo,
                                                   /*concurrent_guest=*/true, /*priority_only=*/false,
                                                   /*allow_parallel=*/false);
                            }
                            if (stage1_ != nullptr) {
                                stage1_->FlushDeferredCbufsNow();
                                stage1_->SnapshotUnsnapshottedVbRanges();
                            }
                            if (can_flush_psem && !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                !HasSlotPendingSems(0u) && !HasSlotPendingSems(1u)) {
                                FlushPendingSemaphores();
                            }
                            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                if (safe_targets[sp] > 0u) {
                                    AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                }
                            }
                            acc_sp_wait_ms_ += static_cast<double>(platform::NowNs() - tsp0) / 1e6;
                            pthread_mutex_lock(&gpu_mtx_);
                            continue;
                        }
                    }
                }
                if (!pending_sems_.empty() && frame_phase_ == FramePhase::Idle &&
                    !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                    slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty() &&
                    (stage1_ == nullptr ||
                     (stage1_->Draws().empty() && stage1_->Computes().empty() && stage1_->GpuCopies().empty()))) {
                    pending_rb_sem_since_ns_ = 0;
                    pthread_mutex_unlock(&gpu_mtx_);
                    FlushPendingSemaphores();
                    pthread_mutex_lock(&gpu_mtx_);
                    continue;
                }
                if (stage1_ != nullptr && stage1_->HasParkedChannels()) {
                    // An empty queue between submits is not a GPU dependency cycle.
                    // Allow external pacing fences first. Bound a circular guest CPU
                    // wait at one frame so a synchronous drain can still complete.
                    using Mode = gpu::Stage1FrontEnd::ResumeMode;
                    const uint64_t now_pk = platform::NowNs();
                    if (parked_since_ns_ == 0u) parked_since_ns_ = now_pk;
                    const uint64_t age = now_pk - parked_since_ns_;
                    const bool drain_req = gpu_drain_waiters_.load(std::memory_order_acquire) != 0u;
                    const Mode mode = (drain_req || age >= 16'666'667ull) ? Mode::Watchdog :
                                      age >= 8'000'000ull ? Mode::External : Mode::Ready;
                    pthread_mutex_unlock(&gpu_mtx_);
                    parse_timing_.forced += mode != Mode::Ready;
                    const uint64_t resume_start = platform::NowNs();
                    stage1_->ResumeParkedChannels(mode);
                    parse_timing_.ns += platform::NowNs() - resume_start;
                    pthread_mutex_lock(&gpu_mtx_);
                    if (!stage1_->HasParkedChannels()) parked_since_ns_ = 0u;
                    if (!gpu_queue_.empty()) break;
                    if (stage1_->HasParkedChannels()) {
                        struct timespec ts {};
                        clock_gettime(CLOCK_REALTIME, &ts);
                        ts.tv_nsec += drain_req ? 250'000l : 1'000'000l;
                        if (ts.tv_nsec >= 1'000'000'000l) {
                            ts.tv_sec += 1;
                            ts.tv_nsec -= 1'000'000'000l;
                        }
                        pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                        continue;
                    }
                    continue; // parked work ran: its fences may be due
                }
                parked_since_ns_ = 0u;
                gpu_busy_ = false;
                pthread_cond_broadcast(&gpu_done_cv_);
                const uint64_t tgw0 = platform::NowNs();
                const bool has_slot_rb =
                    !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty() ||
                    slot_has_dma_rb_[0] || slot_has_dma_rb_[1] ||
                    (recorder_ != nullptr &&
                     (recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u) ||
                      recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u)));
                auto any_slot_sp_pending = [&]() -> bool {
                    for (uint32_t s = 0u; s < 2u; ++s) {
                        if (recorder_ != nullptr && recorder_->HasPendingOccQueries(s)) return true;
                        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                            if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                return true;
                            }
                        }
                    }
                    return false;
                };
                const bool has_slot_sp = any_slot_sp_pending();
                const bool has_unsub_sem = !pending_sems_.empty();
                const bool has_unsub_sp = any_gpu_sp_pending();
                const bool has_syncpt_rb_wait =
                    (active_syncpt1_waiters_ > 0u || syncpt_mem_armed_mask_.load(std::memory_order_acquire) != 0u) &&
                    has_unsub_sp;
                const bool has_stage1_work =
                    stage1_ != nullptr &&
                    (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                     !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
                const bool stage1_rb = (has_unsub_sem || has_syncpt_rb_wait || has_unsub_sp) && Stage1HasPendingReadback();
                const bool need_offscreen_flush = stage1_rb || (has_unsub_sem && has_stage1_work);
                if (!need_offscreen_flush) {
                    pending_rb_sem_since_ns_ = 0;
                } else if (pending_rb_sem_since_ns_ == 0) {
                    pending_rb_sem_since_ns_ = tgw0;
                }
                if (!has_unsub_sp) {
                    unsub_sp_since_ns = 0;
                } else if (unsub_sp_since_ns == 0) {
                    unsub_sp_since_ns = tgw0;
                }
                if (has_slot_rb || has_slot_sp || has_unsub_sem || has_unsub_sp || need_offscreen_flush) {
                    struct timespec ts {};
                    clock_gettime(CLOCK_REALTIME, &ts);
                    ts.tv_nsec += has_slot_rb ? (fence_watch_started_ ? 1'000'000l : 500'000l)
                                              : ((has_slot_sp && fence_watch_started_) ? 1'000'000l : 3'000'000l);
                    if (ts.tv_nsec >= 1'000'000'000l) {
                        ts.tv_sec += 1;
                        ts.tv_nsec -= 1'000'000'000l;
                    }
                    pthread_cond_timedwait(&gpu_cv_, &gpu_mtx_, &ts);
                    const uint64_t tgw1 = platform::NowNs();
                    acc_guest_wait_ms_ += static_cast<double>(tgw1 - tgw0) / 1e6;
                    if (gpu_queue_.empty()) {
                        const bool cur_slot_rb =
                            !slot_pending_sems_[0].empty() || !slot_pending_sems_[1].empty() ||
                            slot_has_dma_rb_[0] || slot_has_dma_rb_[1] ||
                            (recorder_ != nullptr &&
                             (recorder_->HasPendingSsboReadbacks(0u) || recorder_->HasPendingSsboReadbacks(1u) ||
                              recorder_->HasPendingCopyReadbacks(0u) || recorder_->HasPendingCopyReadbacks(1u)));
                        const bool cur_slot_sp = any_slot_sp_pending();
                        const bool cur_unsub_sp = any_gpu_sp_pending();
                        const bool cur_syncpt_rb_wait =
                            (active_syncpt1_waiters_ > 0u || syncpt_mem_armed_mask_.load(std::memory_order_acquire) != 0u) &&
                            cur_unsub_sp;
                        const bool cur_has_stage1_work =
                            stage1_ != nullptr &&
                            (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                             !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
                        const bool cur_stage1_rb =
                            (!pending_sems_.empty() || cur_syncpt_rb_wait || cur_unsub_sp) && Stage1HasPendingReadback();
                        const bool cur_need_flush = cur_stage1_rb || (!pending_sems_.empty() && cur_has_stage1_work);
                        const uint64_t rb_idle_ns =
                            (cur_need_flush && pending_rb_sem_since_ns_ != 0) ? (tgw1 - pending_rb_sem_since_ns_) : 0ull;
                        const uint64_t flush_wait_ns = cur_syncpt_rb_wait ? 8'000'000ull : 45'000'000ull;
                        const bool do_offscreen_flush =
                            cur_need_flush && recorder_ != nullptr && stage1_ != nullptr &&
                            rb_idle_ns >= flush_wait_ns;
                        if (do_offscreen_flush) {
                            syncpt_mem_armed_mask_.store(0u, std::memory_order_release);
                            syncpt1_poll_req_.store(false, std::memory_order_release);
                            pending_rb_sem_since_ns_ = 0;
                            unsub_sp_since_ns = 0;
                            gpu_busy_ = true;
                            pending_prefix_ = {};
                            while (preparing_prefix_) pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                            uint32_t flush_didx = next_parse_dirty_idx_;
                            if (dirty_pages_ptr_ != nullptr && dirty_idx_ptr_ != nullptr && dirty_ring_[0] != nullptr) {
                                // Do NOT rotate dirty_ring_ on offscreen flushes: rotating early shifts
                                // double-buffered Frame F-1 CPU zero-resets into dp_scrub_ before Present!
                                flush_didx = dirty_idx_ptr_->load(std::memory_order_relaxed) & 3u;
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            GpuWorkItem flush_item{};
                            flush_item.is_present = true;
                            flush_item.is_offscreen_flush = true;
                            flush_item.dirty_table_idx = flush_didx;
                            SealFrame(std::move(flush_item));
                            pthread_mutex_lock(&gpu_mtx_);
                            if (render_started_ && !gpu_stop_) {
                                frame_phase_ = FramePhase::Sealed;
                                pthread_cond_signal(&render_cv_);
                                ServiceRenderer();
                            } else {
                                pthread_mutex_unlock(&gpu_mtx_);
                                RenderSealedFrame();
                                CompletePresent();
                                pthread_mutex_lock(&gpu_mtx_);
                            }
                            continue;
                        }
                        if (cur_slot_rb || cur_slot_sp || (!pending_sems_.empty() && !cur_need_flush)) {
                            const bool render_idle = (frame_phase_ == FramePhase::Idle);
                            bool slot_has[2]{};
                            bool slot_dma[2]{slot_has_dma_rb_[0], slot_has_dma_rb_[1]};
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                const bool has_sems = !slot_pending_sems_[s].empty();
                                slot_has[s] = slot_dma[s] || has_sems ||
                                              (recorder_ != nullptr &&
                                               (recorder_->HasPendingCopyReadbacks(s) ||
                                                recorder_->HasPendingOccQueries(s) ||
                                                recorder_->HasPendingSsboReadbacks(s)));
                                for (uint32_t sp = kGpuSyncptBase; !slot_has[s] && sp < kGpuSyncptEnd; ++sp) {
                                    if (slot_gpu_syncpt_[s][sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                        slot_has[s] = true;
                                    }
                                }
                            }
                            pthread_mutex_unlock(&gpu_mtx_);
                            for (uint32_t s = 0u; s < 2u; ++s) {
                                if (slot_has[s]) {
                                    // Never block gpu_thread on vkWaitForFences during idle timeout:
                                    // polling lets incoming FirstGpfifo submissions start parsing immediately
                                    // instead of stalling 6-10 ms waiting on the prior frame's GPU fence!
                                    if (recorder_ == nullptr || recorder_->PollSlotReadbacks(s)) {
                                        DrainSlotReadbacks(s, false, 0.0,
                                                           /*drain_ssbos=*/render_idle,
                                                           /*concurrent_guest=*/true,
                                                           /*priority_only=*/false,
                                                           /*allow_parallel=*/false);
                                    } else if (render_idle &&
                                               !slot_cpu_rb_woken_[s].load(std::memory_order_acquire) &&
                                               !slot_dma[s] && !recorder_->HasExplicitCopyReadbacks(s) &&
                                               recorder_->HasMidFrameCpuRb(s) && recorder_->CpuRbEventReady(s) &&
                                               MidRbOccSatisfied(s, slot_dma[s])) {
                                        recorder_->ClearCpuRbEventArmed(s);
                                        slot_cpu_rb_woken_[s].store(true, std::memory_order_release);
                                        DrainSlotReadbacks(s, false, 0.0,
                                                           /*drain_ssbos=*/true,
                                                           /*concurrent_guest=*/true,
                                                           /*priority_only=*/true,
                                                           /*allow_parallel=*/false);
                                    }
                                }
                            }
                            if (render_idle && !cur_need_flush && !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                                !HasSlotPendingSems(0u) && !HasSlotPendingSems(1u)) {
                                FlushPendingSemaphores();
                            }
                            pthread_mutex_lock(&gpu_mtx_);
                        }
                        // If the guest stopped presenting (e.g., scene transition nvnSyncWait polling
                        // the RO syncpt counter) and both Vulkan slots are already idle/drained for >= 45 ms,
                        // advance any safe unsubmitted CPU-only GPU syncpoints so nvnSyncWait never deadlocks.
                        if (gpu_queue_.empty() && !cur_stage1_rb && frame_phase_ == FramePhase::Idle &&
                            any_gpu_sp_pending() &&
                            unsub_sp_since_ns != 0 && (tgw1 - unsub_sp_since_ns) >= 45'000'000ull &&
                            !any_slot_sp_pending() &&
                            !slot_has_dma_rb_[0] && !slot_has_dma_rb_[1] &&
                            slot_pending_sems_[0].empty() && slot_pending_sems_[1].empty()) {
                            bool any_slot_inflight = false;
                            if (recorder_ != nullptr) {
                                for (uint32_t s = 0u; s < 2u; ++s) {
                                    if (!recorder_->PollSlotFence(s)) any_slot_inflight = true;
                                }
                            }
                            if (!any_slot_inflight) {
                                const bool has_parked = (stage1_ != nullptr && stage1_->HasParkedChannels());
                                uint32_t safe_targets[kGpuSyncptEnd]{};
                                bool any_unsub = false;
                                for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                    uint32_t target_sp = frame_max_gpu_syncpt_[sp];
                                    if (has_parked && parked_min_gpu_syncpt_[sp] != 0u &&
                                        target_sp >= parked_min_gpu_syncpt_[sp]) {
                                        target_sp = parked_min_gpu_syncpt_[sp] - 1u;
                                    }
                                    if (target_sp > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                                        safe_targets[sp] = target_sp;
                                        any_unsub = true;
                                    }
                                }
                                unsub_sp_since_ns = 0;
                                if (any_unsub) {
                                    pthread_mutex_unlock(&gpu_mtx_);
                                    if (stage1_ != nullptr) {
                                        stage1_->FlushDeferredCbufsNow();
                                        stage1_->SnapshotUnsnapshottedVbRanges();
                                    }
                                    FlushPendingSemaphores();
                                    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                                        if (safe_targets[sp] > 0u) AdvanceCompletedGpuSyncpt(sp, safe_targets[sp]);
                                    }
                                    pthread_mutex_lock(&gpu_mtx_);
                                }
                            }
                        }
                    }
                } else {
                    if (gpu_stop_ || !gpu_queue_.empty()) break;
                    pthread_cond_wait(&gpu_cv_, &gpu_mtx_);
                    acc_guest_wait_ms_ += static_cast<double>(platform::NowNs() - tgw0) / 1e6;
                }
            }
            if (gpu_stop_) {
                gpu_busy_ = false;
                pthread_cond_broadcast(&gpu_done_cv_);
                pthread_mutex_unlock(&gpu_mtx_);
                break;
            }
        }
        // Preserve mid-load offscreen-flush and unsubmitted-syncpoint timers across non-present
        // queue items while pending semaphores/readbacks or unsubmitted syncpoints are still waiting.
        const bool next_is_present = gpu_queue_.front().is_present;
        if (next_is_present) {
            pending_rb_sem_since_ns_ = 0;
            unsub_sp_since_ns = 0;
        } else {
            const bool still_has_stage1_work =
                stage1_ != nullptr &&
                (!stage1_->Draws().empty() || !stage1_->Computes().empty() ||
                 !stage1_->GpuCopies().empty() || !stage1_->OccQueries().empty());
            const bool still_need_flush =
                (!pending_sems_.empty() && still_has_stage1_work) ||
                ((!pending_sems_.empty() ||
                  active_syncpt1_waiters_ > 0u ||
                  syncpt_mem_armed_mask_.load(std::memory_order_acquire) != 0u) &&
                 Stage1HasPendingReadback());
            if (!still_need_flush) {
                pending_rb_sem_since_ns_ = 0;
            } else if (pending_rb_sem_since_ns_ == 0) {
                pending_rb_sem_since_ns_ = platform::NowNs();
            }
            bool still_unsub_sp = false;
            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                if (frame_max_gpu_syncpt_[sp] > __atomic_load_n(&syncpoints_[sp], __ATOMIC_RELAXED)) {
                    still_unsub_sp = true;
                    break;
                }
            }
            if (!still_unsub_sp) {
                unsub_sp_since_ns = 0;
            } else if (unsub_sp_since_ns == 0) {
                unsub_sp_since_ns = platform::NowNs();
            }
        }
        gpu_busy_ = true;
        item = std::move(gpu_queue_.front());
        gpu_queue_.pop_front();
        pthread_mutex_unlock(&gpu_mtx_);

        if (!item.is_present) {
            ParseSubmission(item, /*can_retire=*/true);
            pthread_mutex_lock(&gpu_mtx_);
            if (gpu_free_pool_.size() < 24u) {
                gpu_free_pool_.push_back(std::move(item));
            }
            pthread_mutex_unlock(&gpu_mtx_);
            PollCompletedSlotSyncpt();
        } else {
            SealFrame(std::move(item));
            pthread_mutex_lock(&gpu_mtx_);
            if (render_started_ && !gpu_stop_) {
                frame_phase_ = FramePhase::Sealed;
                pthread_cond_signal(&render_cv_);
                pthread_mutex_unlock(&gpu_mtx_);
            } else {
                pending_prefix_ = {};
                while (preparing_prefix_) pthread_cond_wait(&gpu_done_cv_, &gpu_mtx_);
                pthread_mutex_unlock(&gpu_mtx_);
                RenderSealedFrame();
                CompletePresent();
            }
        }
    }
}

void IpcHle::SealFrame(GpuWorkItem&& request) {
    auto& frame = recording_frame_;
    frame.request = std::move(request);
    const bool is_flush = frame.request.is_offscreen_flush;
    const auto pres_num = frame.request.present_seq;
    if (!is_flush) {
        timeline::Set(pres_num, timeline::PresentStart, platform::NowNs());
        next_parse_dirty_idx_ = (frame.request.dirty_table_idx + 1u) & 3u;
    }
    parked_since_ns_ = 0;
    if (stage1_ == nullptr || recorder_ == nullptr) return;
    if (!is_flush) {
        const uint64_t shim_base = (as_va_end_ > 0x10000000ull) ? (as_va_end_ - 0x10000000ull) : 0xBFF0000000ull;
        stage1_->SignalExternalSemaphore(shim_base + static_cast<uint64_t>(kVi2ReleaseSyncpt) * 0x1000ull,
                                         static_cast<uint32_t>(pres_num));
        stage1_->SignalExternalSemaphore(shim_base + static_cast<uint64_t>(kOunceVi2ReleaseSyncpt) * 0x1000ull,
                                         static_cast<uint32_t>(pres_num));
    }
    PollCompletedSlotSyncpt();
    if (!is_flush) timeline::Set(pres_num, timeline::SealBegin, platform::NowNs());
    parse_timing_.forced += stage1_->HasParkedChannels();
    stage1_->EndFrame();
    frame.stats = stage1_->Stats();
    if (!is_flush) {
        timeline::Set(pres_num, timeline::ExternalResumes, frame.stats.external_resumes);
        timeline::Set(pres_num, timeline::WatchdogResumes, frame.stats.watchdog_resumes);
        timeline::Set(pres_num, timeline::SealResumes, frame.stats.seal_resumes);
    }
    frame.shader_count = stage1_->DiscoveredShaders().size();
    std::memcpy(frame.gpu_syncpts, frame_max_gpu_syncpt_, sizeof(frame.gpu_syncpts));
    static_assert(kGpuSyncptEnd <= gpu::Stage1FrontEnd::kTrackedSyncpoints);
    for (uint32_t sp = 0; sp < kGpuSyncptEnd; ++sp)
        frame.sp_prod_mask[sp] = frame_sp_prod_mask_[sp] | stage1_->ResumedProducerMask(sp);
    std::memset(frame_sp_prod_mask_, 0, sizeof(frame_sp_prod_mask_));
    frame.sems.clear();
    frame.sems.swap(pending_sems_);
    stage1_->ExchangeFrame(frame);
    if (dirty_ring_[0]) {
        stage1_->SetDirtyPageTable(dirty_ring_[next_parse_dirty_idx_], fastmem_base_,
                                   dirty_ring_[(next_parse_dirty_idx_ + 1u) & 3u],
                                   dirty_ring_[(next_parse_dirty_idx_ + 3u) & 3u]);
    }
    if (!is_flush) {
        timeline::Set(pres_num, timeline::SealEnd, platform::NowNs());
        PublishParseTiming(pres_num);
    }
}

void IpcHle::RenderSealedFrame() {
    if (!stage1_ || !recorder_) return;
    cpu_trace::Span preparing(cpu_trace::Work::Prepare);
    auto& frame = recording_frame_;
    const auto& item = frame.request;
    const bool is_flush = item.is_offscreen_flush;
    const auto pres_num = item.present_seq;
    const auto present_rt_va = item.present_rt_va;
    const auto present_shown_size = item.present_shown_size;
    const auto present_flags = item.present_flags;
    const auto pace_vsync_tick = item.pace_vsync_tick;
    const auto& st = frame.stats;
    const size_t shader_count = frame.shader_count;
    recorder_->SetCurrentDirtyTableIndex(item.dirty_table_idx, /*scrub_retired=*/!is_flush);
    const uint32_t shown_w = (present_shown_size != 0u) ? ((present_shown_size & 0xFFFFu) + 1u) : 0u;
    const uint32_t shown_h = (present_shown_size != 0u) ? ((present_shown_size >> 16) + 1u) : 0u;
    const bool flip_v = (present_flags & (1u << 18)) != 0u;
    if (!is_flush) {
        timeline::Set(pres_num, timeline::RenderDequeued, platform::NowNs());
        timeline::Set(pres_num, timeline::RenderCpuMask, renderer_mask_);
        recorder_->SetPresentSurface(present_rt_va, shown_w, shown_h, flip_v);
    }
    const size_t n_passes = frame.passes.size();
    const size_t n_draws = frame.draws.size();
    const size_t n_computes = frame.computes.size();
    const auto flushed = is_flush ? FlushedWork{} : flushed_work_.Take();
    timeline::Set(pres_num, timeline::Draws, n_draws + flushed.draws);
    timeline::Set(pres_num, timeline::FlushedDraws, flushed.draws);
    timeline::Set(pres_num, timeline::FlushedNs, flushed.elapsed_ns);
    // Track the game's active internal scene resolution (handling both RT-reallocation DRS and
    // viewport-scaling DRS) independently of the final upscaled/UI swapchain present size.
    uint32_t scene_res_w = 0, scene_res_h = 0;
    if (!is_flush) {
        auto pass_eff_res = [&](const gpu::PassBatch& pass, uint32_t& out_w, uint32_t& out_h) {
            out_w = pass.width;
            out_h = pass.height;
            if (pass.draw_count == 0u || frame.resources.empty()) return;
            const size_t d0 = pass.first_draw;
            const size_t d1 = std::min<size_t>(frame.resources.size(),
                                               std::min<size_t>(d0 + pass.draw_count, d0 + 16u));
            uint32_t max_vw = 0u, max_vh = 0u;
            for (size_t di = d0; di < d1; ++di) {
                const auto* st = frame.resources[di].state;
                if (!st || !st->has_viewport) continue;
                const uint32_t vw = static_cast<uint32_t>(std::lround(std::fabs(st->vp_w)));
                const uint32_t vh = static_cast<uint32_t>(std::lround(std::fabs(st->vp_h)));
                if (vw > max_vw) max_vw = vw;
                if (vh > max_vh) max_vh = vh;
            }
            if (max_vw >= 240u && max_vh >= 135u) {
                out_w = std::min(pass.width, max_vw);
                out_h = std::min(pass.height, max_vh);
            }
        };
        uint32_t ext_w = 0, ext_h = 0, ext_draws = 0;
        uint32_t any_ws_w = 0, any_ws_h = 0, any_ws_draws = 0;
        uint32_t all_w = 0, all_h = 0, all_draws = 0;
        for (const auto& pass : frame.passes) {
            if (!pass.rt_va || pass.draw_count == 0u) continue;
            uint32_t pw = pass.width, ph = pass.height;
            pass_eff_res(pass, pw, ph);
            if (pass.draw_count > all_draws) {
                all_w = pw;
                all_h = ph;
                all_draws = pass.draw_count;
            }
            const bool is_scene_candidate = (pass.rt_depth < 6u && pw != ph && ph >= 240u);
            if (is_scene_candidate) {
                if (pass.draw_count > any_ws_draws) {
                    any_ws_w = pw;
                    any_ws_h = ph;
                    any_ws_draws = pass.draw_count;
                }
                if (pass.rt_va != present_rt_va && pass.draw_count > ext_draws) {
                    ext_w = pw;
                    ext_h = ph;
                    ext_draws = pass.draw_count;
                }
            }
        }
        if (ext_draws >= 8u) {
            scene_res_w = ext_w;
            scene_res_h = ext_h;
        } else if (any_ws_draws > 0u) {
            scene_res_w = any_ws_w;
            scene_res_h = any_ws_h;
        } else if (all_draws > 0u) {
            scene_res_w = all_w;
            scene_res_h = all_h;
        } else {
            scene_res_w = shown_w;
            scene_res_h = shown_h;
        }
#ifdef MARIACHII_HOST_BUILD
        (void)scene_res_w;
        (void)scene_res_h;
#endif
#if !defined(MARIACHII_PUBLIC_BUILD)
        timeline::Set(pres_num, timeline::BusiestColorWidth, all_w);
        timeline::Set(pres_num, timeline::BusiestColorHeight, all_h);
        timeline::Set(pres_num, timeline::BusiestColorDraws, all_draws);
        timeline::Set(pres_num, timeline::PresentWidth, shown_w);
        timeline::Set(pres_num, timeline::PresentHeight, shown_h);
#endif
    }
    timeline::Set(pres_num, timeline::Passes, n_passes + flushed.passes);
    timeline::Set(pres_num, timeline::Macros, st.macro_calls + flushed.macros);
    timeline::Set(pres_num, timeline::Computes, n_computes + flushed.computes);
    timeline::Set(pres_num, timeline::Empty, !n_passes && !n_computes && frame.copies.empty());
    const double cur_gw_ms = acc_guest_wait_ms_;
    const double cur_spw_ms = acc_sp_wait_ms_;
    acc_guest_wait_ms_ = 0.0;
    acc_sp_wait_ms_ = 0.0;
    const uint32_t cur_pres_gen = g_ipc_session_gen.load(std::memory_order_acquire);
    static uint32_t s_pres_session_gen = 0;
    const bool new_pres_session = (s_pres_session_gen != cur_pres_gen);
    if (new_pres_session) s_pres_session_gen = cur_pres_gen;
    struct FrameStatsExtra {
        bool overlap_eligible = false;
        bool overlap_active = false;
        double overlap_ms = 0.0;
        uint32_t tex_uploads = 0;
        uint32_t tex_reuploads = 0;
        uint32_t pso_compiles = 0;
        double pso_compile_ms = 0.0;
    };
    auto finalize_frame_metrics = [&](uint64_t /*frame_now_ns*/, const FrameStatsExtra& extra) {
        static double s_win_gpu_cpu_sum = 0.0;
        static uint32_t s_win_cnt = 0;
        static double s_win_gap[5]{};
        static double s_win_gprof[5]{};
        static uint64_t s_prev_faults = 0;
        static uint64_t s_prev_fault_ns = 0;
        static uint64_t s_prev_swap_reads = 0;
        static uint64_t s_prev_swap_ns = 0;
        static uint64_t s_prev_jit_compiles = 0;
        static uint32_t s_prev_jit_reclaims = 0;
        static bool s_prev_init = false;
        if (new_pres_session) {
            s_win_gpu_cpu_sum = 0.0;
            s_win_cnt = 0;
            std::memset(s_win_gap, 0, sizeof(s_win_gap));
            std::memset(s_win_gprof, 0, sizeof(s_win_gprof));
            s_prev_faults = s_prev_fault_ns = s_prev_swap_reads = s_prev_swap_ns = s_prev_jit_compiles = 0;
            s_prev_jit_reclaims = 0;
            s_prev_init = false;
        }
        const bool is_log_boundary = (pres_num <= 10 || (pres_num % 30) == 0);
        double cur_fdt_ms = 16.67;
        double cur_p99_ms = 16.67;
        double win_max_dt = 0.0;
        uint32_t win_drops = 0;
        double avg_dt_ms = 0.0;
        double cur_qp_ms = last_pres_ms_;
        pthread_mutex_lock(&pres_stat_mtx_);
        cur_fdt_ms = pres_last_dt_ms_;
        cur_p99_ms = pres_cur_p99_ms_;
        cur_qp_ms = pres_last_qp_ms_;
        if (is_log_boundary) {
            win_max_dt = pres_win_max_dt_;
            win_drops = pres_win_drops_;
            if (pres_win_cnt_ > 0u && pres_prev_done_ns_ > pres_win_start_ns_ && pres_num > 10) {
                avg_dt_ms = static_cast<double>(pres_prev_done_ns_ - pres_win_start_ns_) /
                            (static_cast<double>(pres_win_cnt_) * 1e6);
            }
            pres_win_max_dt_ = 0.0;
            pres_win_drops_ = 0;
            pres_win_cnt_ = 0;
            pres_win_start_ns_ = pres_prev_done_ns_;
        }
        pthread_mutex_unlock(&pres_stat_mtx_);
        const double cur_gcpu_ms = (st.parse_ms + last_vb_ms_ + last_tex_ms_ + last_gpu_rec_ms_ + last_gpu_wait_ms_);
        s_win_gpu_cpu_sum += cur_gcpu_ms;
        ++s_win_cnt;
        s_win_gap[0] += cur_gw_ms;
        s_win_gap[1] += cur_spw_ms;
        s_win_gap[2] += last_acq_ms_;
        s_win_gap[3] += cur_qp_ms;
        s_win_gap[4] += last_slot_ms_;
        const double cur_gc_ms = static_cast<double>(last_guest_cpu_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_pw_ms = static_cast<double>(last_pres_wait_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_ps_ms = static_cast<double>(last_pres_snap_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_pc_ms = static_cast<double>(last_pres_pace_ns_.load(std::memory_order_relaxed)) / 1e6;
        const double cur_spg_ms = static_cast<double>(acc_guest_sp_wait_ns_.exchange(0, std::memory_order_relaxed)) / 1e6;
        s_win_gprof[0] += cur_gc_ms;
        s_win_gprof[1] += cur_pw_ms;
        s_win_gprof[2] += cur_ps_ms;
        s_win_gprof[3] += cur_pc_ms;
        s_win_gprof[4] += cur_spg_ms;
#ifndef MARIACHII_HOST_BUILD
        if ((pres_num % 15u) == 0u || cached_dm_free_mib_ == 0u) {
            uint64_t dm_free_b = 0;
            if (platform::MemoryAccount::QueryImageHeadroom(dm_free_b) ||
                platform::GetCachedDmStats(&dm_free_b)) {
                cached_dm_free_mib_ = static_cast<uint32_t>(dm_free_b / (1024ull * 1024ull));
            }
        }
        if (perf_overlay_ != nullptr) {
            ui::PerfFrameSample ps{};
            ps.frame_dt_ms = static_cast<float>(cur_fdt_ms);
            ps.cpu_total_ms = static_cast<float>(cur_gcpu_ms);
            ps.parse_ms = static_cast<float>(st.parse_ms);
            ps.vb_ms = static_cast<float>(last_vb_ms_);
            ps.tex_ms = static_cast<float>(last_tex_ms_);
            ps.rec_ms = static_cast<float>(last_gpu_rec_ms_);
            ps.gpu_busy_ms = static_cast<float>(last_gpu_busy_ms_);
            ps.draws = st.draws_built;
            ps.passes = st.passes_built;
            ps.tex_vram_mib = recorder_->TextureVramMiB();
            ps.dm_free_mib = cached_dm_free_mib_;
            ps.dm_packed_mib = (guest_mem_ != nullptr) ? guest_mem_->PackedMiB() : 0u;
            ps.shaders_compiling = recorder_->PendingShaderCompileCount();
            ps.shaders_compiled_frame = extra.pso_compiles;
            ps.shaders_cached = recorder_->CachedPipelineCount();
            ps.shader_compile_ms = static_cast<float>(extra.pso_compile_ms);
            ps.render_width = scene_res_w;
            ps.render_height = scene_res_h;
            perf_overlay_->PushFrameSample(ps);
        }
#endif
        if (dbg_state_) {
            gpu::DebugStatusSnapshot ds{};
            ds.present_num = pres_num;
            ds.passes = st.passes_built;
            ds.draws = st.draws_built;
            ds.macros = st.macro_calls;
            ds.clears = st.clears;
            ds.shaders = static_cast<uint32_t>(shader_count);
            ds.parse_ms = st.parse_ms;
            ds.vb_ms = last_vb_ms_;
            ds.tex_ms = last_tex_ms_;
            ds.rec_ms = last_gpu_rec_ms_;
            ds.wait_ms = last_gpu_wait_ms_;
            ds.gpu_ms = last_gpu_busy_ms_;
            ds.dt_ms = cur_fdt_ms;
            ds.p99_ms = cur_p99_ms;
            ds.vram_mib = recorder_->TextureVramMiB();
            ds.dm_free_mib = cached_dm_free_mib_;

            uint32_t d_faults = 0, d_swaps = 0, d_jit_comp = 0, d_jit_recl = 0;
            float d_fault_ms = 0.0f, d_swap_ms = 0.0f;
            if (guest_mem_ != nullptr) {
                const auto fstat = guest_mem_->GetFaultStats();
                const uint64_t cur_faults = fstat.backing_faults + fstat.rewarm_faults + fstat.unpack_faults;
                if (s_prev_init) {
                    if (cur_faults >= s_prev_faults) d_faults = static_cast<uint32_t>(cur_faults - s_prev_faults);
                    if (fstat.signal_ns >= s_prev_fault_ns) d_fault_ms = static_cast<float>(fstat.signal_ns - s_prev_fault_ns) / 1e6f;
                    if (fstat.swap_reads >= s_prev_swap_reads) d_swaps = static_cast<uint32_t>(fstat.swap_reads - s_prev_swap_reads);
                    if (fstat.swap_ns >= s_prev_swap_ns) d_swap_ms = static_cast<float>(fstat.swap_ns - s_prev_swap_ns) / 1e6f;
                }
                s_prev_faults = cur_faults;
                s_prev_fault_ns = fstat.signal_ns;
                s_prev_swap_reads = fstat.swap_reads;
                s_prev_swap_ns = fstat.swap_ns;
            }
            if (jit_stats_fn_ != nullptr) {
                uint64_t cur_jc = 0;
                uint32_t cur_jr = 0;
                jit_stats_fn_(jit_stats_ctx_, &cur_jc, &cur_jr);
                if (s_prev_init) {
                    if (cur_jc >= s_prev_jit_compiles) d_jit_comp = static_cast<uint32_t>(cur_jc - s_prev_jit_compiles);
                    if (cur_jr >= s_prev_jit_reclaims) d_jit_recl = cur_jr - s_prev_jit_reclaims;
                }
                s_prev_jit_compiles = cur_jc;
                s_prev_jit_reclaims = cur_jr;
            }
            s_prev_init = true;

            gpu::FrameStatsSample fs{};
            fs.present_num = pres_num;
            fs.dt_ms = static_cast<float>(cur_fdt_ms);
            fs.gc_ms = static_cast<float>(cur_gc_ms);
            fs.ps_ms = static_cast<float>(cur_ps_ms);
            fs.pw_ms = static_cast<float>(cur_pw_ms);
            fs.pc_ms = static_cast<float>(cur_pc_ms);
            fs.parse_ms = static_cast<float>(st.parse_ms);
            fs.vb_ms = static_cast<float>(last_vb_ms_);
            fs.tex_ms = static_cast<float>(last_tex_ms_);
            fs.rec_ms = static_cast<float>(last_gpu_rec_ms_);
            fs.wait_ms = static_cast<float>(last_gpu_wait_ms_);
            fs.gpu_ms = static_cast<float>(last_gpu_busy_ms_);
            fs.gw_ms = static_cast<float>(cur_gw_ms);
            fs.spw_ms = static_cast<float>(cur_spw_ms);
            fs.spg_ms = static_cast<float>(cur_spg_ms);
            fs.overlap_ms = static_cast<float>(extra.overlap_ms);
            fs.draws = st.draws_built;
            fs.passes = st.passes_built;
            fs.macros = st.macro_calls;
            fs.faults = d_faults;
            fs.fault_ms = d_fault_ms;
            fs.swap_reads = d_swaps;
            fs.swap_read_ms = d_swap_ms;
            fs.tex_uploads = extra.tex_uploads;
            fs.tex_reuploads = extra.tex_reuploads;
            fs.pso_compiles = extra.pso_compiles;
            fs.pso_compile_ms = static_cast<float>(extra.pso_compile_ms);
            fs.jit_compiles = d_jit_comp;
            fs.jit_reclaims = d_jit_recl;
            fs.overlap_eligible = extra.overlap_eligible;
            fs.overlap_active = extra.overlap_active;
            dbg_state_->PublishStatusAndFrameStats(ds, fs);
        }
        if (is_log_boundary) {
            const double avg_gcpu = (s_win_cnt > 0) ? (s_win_gpu_cpu_sum / s_win_cnt) : 0.0;
            platform::Log(
                "nx2:vi2: Present #%llu | passes=%u draws=%u macros=%u clears=%u shaders=%zu (parse=%.2f vb=%.2f tex=%.2f rec=%.2f wait=%.2f gpu=%.2f dt=%.2f ms p99=%.1f max=%.1f drop=%u/30 sw=%u | avg30=%.2f | gw=%.2f spw=%.2f acq=%.2f pres=%.2f slot=%.2f | gc=%.2f pw=%.2f ps=%.2f pc=%.2f spg=%.2f)",
                static_cast<unsigned long long>(pres_num), st.passes_built, st.draws_built,
                st.macro_calls, st.clears, shader_count,
                st.parse_ms, last_vb_ms_, last_tex_ms_, last_gpu_rec_ms_, last_gpu_wait_ms_,
                last_gpu_busy_ms_, avg_dt_ms, cur_p99_ms, win_max_dt, win_drops,
                last_swap_interval_.load(std::memory_order_relaxed), avg_gcpu,
                s_win_cnt > 0 ? s_win_gap[0] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gap[1] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gap[2] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gap[3] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gap[4] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[0] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gprof[1] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[2] / s_win_cnt : 0.0, s_win_cnt > 0 ? s_win_gprof[3] / s_win_cnt : 0.0,
                s_win_cnt > 0 ? s_win_gprof[4] / s_win_cnt : 0.0);
            for (double& g : s_win_gap) g = 0.0;
            for (double& g : s_win_gprof) g = 0.0;
            s_win_gpu_cpu_sum = 0.0;
            s_win_cnt = 0;
        }
    };
    // Loading-screen / map-change memory reclaim detector:
    // - Arms once >= 45 frames of active 3D gameplay (passes >= 8 && draws >= 256) have rendered.
    // - Preserves that armed state across intermediate pause/save menus (passes > 8 || draws > 48).
    // - Triggers when a low-draw non-video loading screen (passes <= 8 && draws <= 48 && computes <= 16)
    //   persists for 12 consecutive frames (~0.2 s), purging old-map host GPU caches/pools once and
    //   running GuestMemory's unthrottled in-RAM compression sweep until the new scene renders.
    static bool s_reset_static_vb_on_next_draw = false;
    if (!is_flush) {
        static uint32_t s_trans_session_gen = 0;
        static uint32_t s_scene_3d_frames = 0;
        static uint32_t s_steady_3d_streak = 0;
        static uint32_t s_loading_streak = 0;
        static uint32_t s_ui_load_streak = 0;
        static uint32_t s_non_loading_streak = 0;
        static uint32_t s_last_vdec_sp = 0;
        static uint32_t s_vdec_cooldown = 0;
        static bool s_transition_active = false;
        if (s_trans_session_gen != cur_pres_gen) {
            s_trans_session_gen = cur_pres_gen;
            s_scene_3d_frames = 0;
            s_steady_3d_streak = 0;
            s_loading_streak = 0;
            s_ui_load_streak = 0;
            s_non_loading_streak = 0;
            unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
            uint32_t vdec_sp_init = static_cast<uint32_t>(host1x_video_.VicFramesWritten());
            for (const auto& kv : vdec_sessions_) { if (kv.second) vdec_sp_init += kv.second->engine.CompletedSyncpt(); }
            s_last_vdec_sp = vdec_sp_init;
            s_vdec_cooldown = 0;
            s_reset_static_vb_on_next_draw = false;
            if (s_transition_active) {
                s_transition_active = false;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
            }
        }
        uint32_t cur_vdec_sp = static_cast<uint32_t>(host1x_video_.VicFramesWritten());
        for (const auto& kv : vdec_sessions_) { if (kv.second) cur_vdec_sp += kv.second->engine.CompletedSyncpt(); }
        if (cur_vdec_sp != s_last_vdec_sp) {
            s_last_vdec_sp = cur_vdec_sp;
            s_vdec_cooldown = 45u;
        } else if (s_vdec_cooldown > 0u) {
            --s_vdec_cooldown;
        }
        const uint64_t unmapped_b = unmapped_gpu_bytes_since_3d_.load(std::memory_order_relaxed);
        const bool min_load_frame =
            ((n_passes <= 8u && n_draws <= 48u) || (n_passes <= 4u && n_draws <= 160u)) &&
            n_computes <= 16u && s_vdec_cooldown == 0u;
        const bool ui_unmap_load_frame =
            (n_passes <= 10u && n_draws <= 256u && n_computes <= 24u && s_vdec_cooldown == 0u);
        if (n_passes >= 8u && n_draws >= 256u) {
            if (s_scene_3d_frames < 60u) ++s_scene_3d_frames;
            if (++s_steady_3d_streak >= 20u && unmapped_b != 0ull) {
                unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
            }
            s_loading_streak = 0u;
            s_ui_load_streak = 0u;
            s_non_loading_streak = 0u;
            if (s_transition_active) {
                s_transition_active = false;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
                platform::Log("nx2:vi2: scene-transition reclaim complete at Present #%llu (passes=%zu draws=%zu)",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws);
            }
        } else if (min_load_frame || ui_unmap_load_frame) {
            s_steady_3d_streak = 0u;
            if (min_load_frame) ++s_loading_streak;
            else s_loading_streak = 0u;
            ++s_ui_load_streak;
            s_non_loading_streak = 0u;
            const bool fire_min = (s_loading_streak >= 12u);
            const bool fire_ui_unmap = (s_ui_load_streak >= 8u && unmapped_b >= 32ull * 1024 * 1024);
            if (!s_transition_active && s_scene_3d_frames >= 45u && (fire_min || fire_ui_unmap)) {
                s_transition_active = true;
                scene_transitions_detected_.fetch_add(1u, std::memory_order_acq_rel);
                s_scene_3d_frames = 0u;
                unmapped_gpu_bytes_since_3d_.store(0ull, std::memory_order_relaxed);
                s_reset_static_vb_on_next_draw = true;
                platform::Log("nx2:vi2: scene-transition detected at Present #%llu (passes=%zu draws=%zu computes=%zu unmapped=%llu MiB); purging old-map memory",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws, n_computes,
                              static_cast<unsigned long long>(unmapped_b >> 20));
                recorder_->SetStaticVtxBankUsage(0, 0, 0);
                recorder_->PurgeForSceneTransition(
                    fastmem_base_,
                    [](uint64_t gva, void* u) -> uint64_t {
                        return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
                    },
                    this);
                if (guest_mem_ != nullptr) {
                    guest_mem_->BeginSceneTransitionReclaim();
                }
            }
        } else {
            s_steady_3d_streak = 0u;
            s_loading_streak = 0u;
            s_ui_load_streak = 0u;
            if (s_transition_active && ++s_non_loading_streak >= 12u) {
                s_transition_active = false;
                s_non_loading_streak = 0u;
                if (guest_mem_ != nullptr) guest_mem_->EndSceneTransitionReclaim();
                platform::Log("nx2:vi2: scene-transition reclaim complete at Present #%llu (passes=%zu draws=%zu)",
                              static_cast<unsigned long long>(pres_num), n_passes, n_draws);
            }
        }
        const bool steady = memory::SceneResidency::Steady(s_steady_3d_streak, s_vdec_cooldown,
                                                           s_transition_active);
        recorder_->SetSteadyRendering(steady);
        if (guest_mem_) guest_mem_->SetSteadyRendering(steady);
    }
    // A readback can flush the entire render before VI queues the buffer.
    // That guest display request still needs a blit of its exact surface.
    if (!frame.passes.empty() || !frame.computes.empty() || !frame.copies.empty() ||
        (!is_flush && recorder_->BlitsPresent() && recorder_->HasRenderedSurface(present_rt_va))) {
        auto& draws = frame.draws;
        auto& dresources = frame.resources;
        const uint64_t tvb0 = platform::NowNs();
        timeline::Set(pres_num, timeline::VertexBegin, tvb0);
        recorder_->BeginDirtyPageSnapshot();
        auto& vtx_ring = recorder_->VtxRing();
        const size_t kStaticBankSize = (vtx_ring.Capacity() >= 448ull * 1024 * 1024)
                                           ? (64ull * 1024 * 1024)
                                           : ((vtx_ring.Capacity() >= 336ull * 1024 * 1024)
                                                  ? (48ull * 1024 * 1024)
                                                  : (vtx_ring.Capacity() / 4u)); // 2-bank zero-WaitIdle static VB ring (Bank 0 + Bank 1)
        const size_t kStaticVtxLimit = kStaticBankSize * 2u;
        const size_t kDynVtxHalf = (vtx_ring.Capacity() - kStaticVtxLimit) / 2u;
        const size_t kStaticRotateMargin = (kStaticBankSize >= 64ull * 1024 * 1024)
                                               ? (12ull * 1024 * 1024)
                                               : (8ull * 1024 * 1024);
        static size_t s_bank_used[2] = {0, 0};
        static uint32_t s_active_bank = 0;
        static int32_t s_retiring_bank = -1;
        static uint32_t s_retire_ready_frame = 0;
        static gpu::GeometryResidency::Slot s_static_vb[gpu::GeometryResidency::kSlots]{};
        static uint32_t s_draw_session_gen = 0;
        const bool new_draw_session = (s_draw_session_gen != cur_pres_gen);
        const bool reset_static_vb_transition = s_reset_static_vb_on_next_draw;
        if (new_draw_session || reset_static_vb_transition) {
            s_draw_session_gen = cur_pres_gen;
            s_reset_static_vb_on_next_draw = false;
            s_bank_used[0] = 0;
            s_bank_used[1] = 0;
            s_active_bank = 0;
            s_retiring_bank = -1;
            s_retire_ready_frame = 0;
            std::memset(s_static_vb, 0, sizeof(s_static_vb));
        }
        const uint32_t cur_pres32 = is_flush ? static_cast<uint32_t>(gpu_present_done_) : static_cast<uint32_t>(pres_num);
        if (s_bank_used[0] == 0 && s_bank_used[1] == 0) {
            vtx_ring.Reset();
            uint8_t zero_vtx[256]{};
            uint64_t dummy_va = 0;
            vtx_ring.PushCopy(zero_vtx, sizeof(zero_vtx), 16, &dummy_va);
            s_bank_used[0] = vtx_ring.UsedBytes();
            s_bank_used[1] = 0;
            s_active_bank = 0;
            s_retiring_bank = -1;
        }
        // Complete deferred zero-WaitIdle bank reset once 3 frames have passed since its entries were invalidated
        if (s_retiring_bank >= 0 && cur_pres32 >= s_retire_ready_frame) {
            const uint32_t rb = static_cast<uint32_t>(s_retiring_bank);
            s_bank_used[rb] = (rb == 0u) ? 256u : 0u;
            s_active_bank = rb;
            s_retiring_bank = -1;
        }
        // If active bank is nearly full and no bank is currently retiring, arm the alternate bank for zero-WaitIdle rotation
        if (s_retiring_bank < 0 && s_bank_used[s_active_bank] > kStaticBankSize - kStaticRotateMargin) {
            const uint32_t next_b = s_active_bank ^ 1u;
            if (s_bank_used[next_b] == 0u || (next_b == 0u && s_bank_used[0] <= 256u)) {
                s_active_bank = next_b;
            } else {
                const uint64_t b_lo = static_cast<uint64_t>(next_b) * kStaticBankSize;
                const uint64_t b_hi = b_lo + kStaticBankSize;
                for (auto& e : s_static_vb) {
                    if (e.host_off != UINT64_MAX && e.host_off >= b_lo && e.host_off < b_hi) {
                        e.host_off = UINT64_MAX;
                        e.stable = 0;
                    }
                }
                s_retiring_bank = static_cast<int32_t>(next_b);
                s_retire_ready_frame = cur_pres32 + 3u;
            }
        }
        const uint32_t cur_fslot = is_flush ? (recorder_->CurrentSlot() & 1u) : static_cast<uint32_t>((pres_num - 1u) & 1u);
        const size_t vtx_slot_start = kStaticVtxLimit + static_cast<size_t>(cur_fslot) * kDynVtxHalf;
        vtx_ring.ResetRange(vtx_slot_start, vtx_slot_start + kDynVtxHalf);
        recorder_->SetStaticVtxBankUsage(kStaticBankSize, s_bank_used[0], s_bank_used[1]);
        recorder_->ClearPendingVtxCopies();
        const uint64_t vtx_base = vtx_ring.GpuBase();
        uint64_t dbg_static_hits = 0, dbg_dyn_copies = 0, dbg_dyn_bytes = 0;
        // Hoist per-pass RT/depth format resolution & 64-bit fmt_sig BEFORE pfor so 4 workers can
        // run read-only pipeline L1 lookups in parallel alongside IB/VB prep (eliminating 18 MiB serial sweep!).
        auto& frame_passes = frame.passes;
        uint64_t swap_rt_va = 0;
        for (size_t pi = frame_passes.size(); pi > 0; --pi) {
            if (frame_passes[pi - 1].rt_va != 0 && frame_passes[pi - 1].draw_count > 0) {
                swap_rt_va = frame_passes[pi - 1].rt_va;
                break;
            }
        }
        uint64_t srgb_vas[32]{};
        uint32_t srgb_va_cnt = 0;
        for (const auto& fp : frame_passes) {
            if (fp.rt_srgb_mask == 0) continue;
            const uint32_t rcnt = (fp.rt_count >= 1u && fp.rt_count <= 8u) ? fp.rt_count : 1u;
            for (uint32_t r = 0; r < rcnt; ++r) {
                if ((fp.rt_srgb_mask & (1u << r)) == 0) continue;
                const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                if (rva == 0 || rva == swap_rt_va) continue;
                bool dup = false;
                for (uint32_t k = 0; k < srgb_va_cnt; ++k) {
                    if (srgb_vas[k] == rva) { dup = true; break; }
                }
                if (!dup && srgb_va_cnt < 32u) srgb_vas[srgb_va_cnt++] = rva;
            }
        }
        if (srgb_va_cnt > 0u) {
            for (auto& fp : frame_passes) {
                const uint32_t rcnt = (fp.rt_count >= 1u && fp.rt_count <= 8u) ? fp.rt_count : 1u;
                for (uint32_t r = 0; r < rcnt; ++r) {
                    if ((fp.rt_srgb_mask & (1u << r)) != 0) continue;
                    const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
                    for (uint32_t k = 0; k < srgb_va_cnt; ++k) {
                        if (srgb_vas[k] == rva) {
                            fp.rt_unorm8_mask |= static_cast<uint8_t>(1u << r);
                            break;
                        }
                    }
                }
            }
        }
        if (!preflight_) preflight_ = std::make_unique<VertexPreflight>();
        auto& plan = *preflight_;
        auto& s_pfmt = plan.formats;
        const size_t previous_passes = plan.pass_count;
        const size_t npass_c = frame_passes.size() < 512u ? frame_passes.size() : 512u;
        for (size_t pi = 0; pi < npass_c; ++pi) {
            const auto& fp = frame_passes[pi];
            const auto pc = VertexPreflight::DescribePass(fp, *recorder_, swap_rt_va);
            plan.matching[pi] = pi < previous_passes && VertexPreflight::SamePipelineFormats(pc, s_pfmt[pi]);
            s_pfmt[pi] = pc;
        }
        plan.pass_count = npass_c;
        plan.swap_va = swap_rt_va;
        auto& s_pipe_l1 = plan.pipelines;
        auto& s_pipe_l1_rr = plan.replace_way;
        static std::atomic<uint32_t> s_static_vb_last_frame[gpu::GeometryResidency::kSlots]{};
        if (new_draw_session || reset_static_vb_transition) {
            if (new_draw_session) {
                std::memset(s_pipe_l1, 0, sizeof(s_pipe_l1));
                std::memset(s_pipe_l1_rr, 0, sizeof(s_pipe_l1_rr));
            }
            for (auto& lf : s_static_vb_last_frame) lf.store(0u, std::memory_order_relaxed);
        }
        const bool rec_dyn13 = recorder_->HasVk13DynState();
        const bool rec_dyn_vi = recorder_->HasDynVertexInput();
        const uint32_t rec_eds3_mask = recorder_->Eds3DynMask();

        // A promotion is optional. Reuse existing static hits and let new spans use the
        // dynamic bank if the next sparse chunk cannot fit. Avoid retrying per draw.
        uint64_t largest_dm = 0;
        bool defer_promotion = vtx_ring.IsSparse() && platform::GetCachedDmStats(nullptr, &largest_dm) &&
                               largest_dm < gpu::DeviceBumpBuffer::kSparseChunkBytes;
        auto try_static_vb = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off,
                                 const gpu::GeometryResidency::Samples* pre_samples = nullptr) -> bool {
            if (dbg_state_ && dbg_state_->flag_vtx_static.load(std::memory_order_relaxed) == 0u) return false;
            if (sz < 64u || sz > 33554432ull) return false;
            const bool page_dirty = pre_samples ? false : recorder_->IsDirtyPageRange(cpu_va, sz);
            const uint32_t slot0 = gpu::GeometryResidency::Hash(cpu_va);
            if (page_dirty) {
                for (uint32_t w = 0; w < 2u; ++w) {
                    const uint32_t idx = (slot0 + w) & 16383u;
                    auto& e = s_static_vb[idx];
                    if (e.cpu_va == cpu_va) {
                        e.host_off = UINT64_MAX;
                        e.stable = 0;
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        break;
                    }
                }
                return false;
            }
            const uint8_t* ptr = fastmem_base_ + cpu_va;
            uint64_t h0 = 0, h1 = 0, h2 = 0, h3 = 0, hm = 0, h4 = 0, h5 = 0;
            if (pre_samples != nullptr) {
                h0 = pre_samples->h0; h1 = pre_samples->h1; h2 = pre_samples->h2; h3 = pre_samples->h3;
                hm = pre_samples->hm; h4 = pre_samples->h4; h5 = pre_samples->h5;
            } else {
                std::memcpy(&h0, ptr, 8);
                std::memcpy(&h1, ptr + 8, 8);
                std::memcpy(&h4, ptr + ((sz >> 2) & ~7ull), 8);
                std::memcpy(&hm, ptr + ((sz >> 1) & ~7ull), 8);
                std::memcpy(&h5, ptr + (((sz * 3ull) >> 2) & ~7ull), 8);
                std::memcpy(&h2, ptr + sz - 16, 8);
                std::memcpy(&h3, ptr + sz - 8, 8);
            }
            // 2-way probe prevents hash collisions from evicting active static VBs
            for (uint32_t w = 0; w < 2u; ++w) {
                const uint32_t idx = (slot0 + w) & 16383u;
                auto& e = s_static_vb[idx];
                if (e.cpu_va == cpu_va) {
                    const uint32_t lf_s = s_static_vb_last_frame[idx].load(std::memory_order_relaxed);
                    const uint32_t eff_lf_s = lf_s > e.last_frame ? lf_s : e.last_frame;
                    const bool dormant = cur_pres32 - eff_lf_s > 1u || !recorder_->HasDirtyPageTracking();
                    if (!page_dirty && !dormant && e.host_off != UINT64_MAX && e.sz > sz && e.sz <= 33554432ull &&
                        cpu_va + e.sz < 0x4000000000ull && !recorder_->IsDirtyPageRange(cpu_va, e.sz) &&
                        gpu::GeometryResidency::SamplesMatch(e, ptr)) {
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        *out_off = e.host_off;
                        return true;
                    }
                    if (!page_dirty && e.sz == sz &&
                        e.h0 == h0 && e.h1 == h1 && e.h2 == h2 && e.h3 == h3 &&
                        e.hm == hm && e.h4 == h4 && e.h5 == h5 &&
                        (!dormant || e.host_off == UINT64_MAX ||
                         std::memcmp(vtx_ring.MappedBase() + e.host_off, ptr, static_cast<size_t>(sz)) == 0)) {
                        e.last_frame = cur_pres32;
                        s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                        if (e.host_off != UINT64_MAX) {
                            *out_off = e.host_off;
                            return true;
                        }
                        if (!defer_promotion && ++e.stable >= 12u && sz >= 64u &&
                            s_bank_used[s_active_bank] + sz + 16u <= kStaticBankSize) {
                            const size_t bank_base = static_cast<size_t>(s_active_bank) * kStaticBankSize;
                            const size_t align_rel = (s_bank_used[s_active_bank] + 15u) & ~15ull;
                            const size_t abs_off = bank_base + align_rel;
                            if (!vtx_ring.EnsureRangeCommitted(abs_off, static_cast<size_t>(sz))) {
                                defer_promotion = true;
                                return false;
                            }
                            recorder_->QueuePendingVtxCopy(vtx_ring.MappedBase() + abs_off, ptr, static_cast<size_t>(sz));
                            e.host_off = abs_off;
                            s_bank_used[s_active_bank] = align_rel + static_cast<size_t>(sz);
                            recorder_->SetStaticVtxBankUsage(kStaticBankSize, s_bank_used[0], s_bank_used[1]);
                            *out_off = abs_off;
                            return true;
                        }
                        return false;
                    }
                    // Contents, dirty page, or size changed at this VA: dynamic VB — invalidate stale static cache entry!
                    e = {cpu_va, sz, UINT64_MAX, h0, h1, h2, h3, hm, h4, h5, 0, cur_pres32};
                    s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                    return false;
                }
            }
            for (uint32_t w = 0; w < 2u; ++w) {
                const uint32_t idx = (slot0 + w) & 16383u;
                auto& e = s_static_vb[idx];
                const uint32_t lf = s_static_vb_last_frame[idx].load(std::memory_order_relaxed);
                const uint32_t eff_lf = lf > e.last_frame ? lf : e.last_frame;
                if (e.host_off == UINT64_MAX || e.cpu_va == 0 || (eff_lf + 120u < cur_pres32)) {
                    e = {cpu_va, sz, UINT64_MAX, h0, h1, h2, h3, hm, h4, h5, 0, cur_pres32};
                    s_static_vb_last_frame[idx].store(cur_pres32, std::memory_order_relaxed);
                    break;
                }
            }
            return false;
        };
        if (!geometry_) geometry_ = std::make_unique<gpu::GeometryPlan>();
        auto& geometry = *geometry_;
        using CachedDrawVb = gpu::GeometryPlan::CachedDrawVb;
        static uint64_t s_hinted_pid_bits[512]{};
        if (new_draw_session) {
            std::memset(plan.indices, 0, sizeof(plan.indices));
            std::fill_n(plan.index_plan.slots, gpu::IndexPlan::kSlots, gpu::IndexPlan::Slot{});
            std::memset(s_hinted_pid_bits, 0, sizeof(s_hinted_pid_bits));
        }
        if (geometry.records.size() < draws.size()) geometry.records.resize(draws.size());
        const auto pso_stats_frame_start = shader::GetGlobalPsoCompileStats();
        std::atomic<uint32_t> cold_pipe_cnt{0u};
        const bool usable = !new_draw_session && !reset_static_vb_transition &&
            plan.source == draws.data() && plan.resources == dresources.data() &&
            plan.planned <= draws.size() && plan.planned <= dresources.size();
        const auto epoch = gpu_tlb_epoch_.load(std::memory_order_acquire);
        const bool translated = usable && plan.map_epoch == epoch &&
                                plan.map_count == gpu_map_count_.load(std::memory_order_acquire);
        VertexPreflight::Context vb_ctx{
            this, fastmem_base_, {draws.data(), dresources.data(), static_cast<uint32_t>(dresources.size())},
            draws.data(), geometry.records.data(), &plan, &cold_pipe_cnt, rec_dyn13, rec_dyn_vi, rec_eds3_mask,
            usable ? plan.planned : 0u, translated, pres_num, epoch, static_cast<uint32_t>(draws.size())};
        // Publish any non-blocking background Stage-A shaders that completed during the previous frame
        // BEFORE PrepareVertices runs (~20 ns atomic no-op when none finished).
        (void)recorder_->DrainCompletedAsyncPipelines(
            nullptr, gpu::ParallelRecorder::AsyncDrainMode::PollOnly);
        const uint64_t t_pfor0 = platform::NowNs();
        if (translated && plan.index_plan.count)
            recorder_->RunParallelFor(plan.index_plan.count, ValidateIndices, &vb_ctx);
        const uint64_t t_indices = platform::NowNs();
        recorder_->RunParallelFor(static_cast<uint32_t>(draws.size()), PrepareVertices<false>, &vb_ctx);
        const uint64_t t_pfor1 = platform::NowNs();
        uint32_t reused_pipelines = 0, reused_geometry = 0;
        uint64_t scanned_indices = 0, reused_indices = 0;
        for (const auto& c : vb_ctx.counts) {
            reused_pipelines += c.pipelines;
            reused_geometry += c.geometry;
            scanned_indices += c.scanned;
            reused_indices += c.reused;
        }
        timeline::Set(pres_num, timeline::PrefixDraws, plan.planned);
        timeline::Set(pres_num, timeline::PrefixNs, plan.elapsed_ns);
        timeline::Set(pres_num, timeline::PrefixPipelines, reused_pipelines);
        timeline::Set(pres_num, timeline::PrefixGeometry, reused_geometry);
        timeline::Set(pres_num, timeline::PrefixConstants, translated ? plan.constants.count : 0u);
        timeline::Set(pres_num, timeline::IndexRanges, translated ? plan.index_plan.count : 0u);
        timeline::Set(pres_num, timeline::IndexCheckNs, t_indices - t_pfor0);
        timeline::Set(pres_num, timeline::IndexScannedBytes, scanned_indices);
        timeline::Set(pres_num, timeline::IndexReusedBytes, reused_indices);
        timeline::Set(pres_num, timeline::VertexCheckNs, t_pfor1 - t_pfor0);
        auto translate_cb = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
        };
        auto translate_ts_cb = [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<const IpcHle*>(u)->TranslateGpuVaLockFree(gva);
        };
        uint64_t pipe_ns_acc = 0;
        size_t missing_pipeline_draws = 0;
        // Prepare independent pipelines concurrently, then publish and resolve all pending
        // draws before vertex slicing. An uncompiled pipeline is not a missing draw.
        if (cold_pipe_cnt.load(std::memory_order_relaxed) > 0u) {
            const auto cold_begin = platform::NowNs();
            auto resolve_cold = [&](bool queue) {
                size_t pending = 0;
                for (size_t di = 0; di < draws.size(); ++di) {
                    auto& d = draws[di];
                    if (d.pipeline_id != 0 || d.vs_gpu_va == 0) continue;
                    auto* dr = (di < dresources.size()) ? &dresources[di] : nullptr;
                    const bool have_pc = (d.pass_index < npass_c);
                    const bool is_depth_only = have_pc ? s_pfmt[d.pass_index].is_depth_only : false;
                    const bool is_mesh_d = (dr != nullptr && dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0);
                    if (is_mesh_d && d.fs_gpu_va == 0 && !is_depth_only) continue;
                    const uint64_t gs_va = (dr != nullptr && !dr->is_mesh_draw) ? dr->gs_gpu_va : 0ull;
                    const uint64_t fmt_sig = have_pc ? s_pfmt[d.pass_index].fmt_sig : 0ull;
                    const bool is_swap = have_pc ? s_pfmt[d.pass_index].is_swap : false;
                    // Stage A (SASS->SPIR-V + reflection) joins cleanly before rendering, so all
                    // graphics/swapchain/mesh passes can safely run across the 6 Stage-A workers.
                    const bool allow_async = queue && have_pc;
                    const uint32_t rt_cnt = have_pc ? s_pfmt[d.pass_index].rt_cnt : 1u;
                    const VkFormat* att_fmts = (have_pc && rt_cnt > 0u) ? s_pfmt[d.pass_index].att : nullptr;
                    const VkFormat fmt_ovr = (att_fmts != nullptr) ? att_fmts[0] : VK_FORMAT_UNDEFINED;
                    const VkFormat dfmt = have_pc ? s_pfmt[d.pass_index].dfmt : VK_FORMAT_D32_SFLOAT_S8_UINT;
                    const auto* st_ptr = dr ? &dr->State() : nullptr;
                    d.pipeline_id = recorder_->ResolveSwitch2Pipeline(
                        fastmem_base_, d.vs_gpu_va, d.fs_gpu_va,
                        translate_cb, this,
                        st_ptr ? st_ptr->vtx_attrib_regs : nullptr,
                        st_ptr ? st_ptr->vb_stride : nullptr,
                        d.topology, d.draw_flags, is_swap, dr, rt_cnt, fmt_ovr,
                        att_fmts, dfmt, allow_async, translate_ts_cb);
                    if (!d.pipeline_id) {
                        ++pending;
                        continue;
                    }
                    const auto* cp_v = d.pipeline_id ? recorder_->FindPipelineById(d.pipeline_id) : nullptr;
                    if (dr != nullptr && d.pipeline_id != 0 && (!dr->is_mesh_draw || (dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0))) {
                        const auto& st = dr->State();
                        const bool is_mesh = dr->is_mesh_draw && dr->mesh != nullptr && dr->mesh->mesh_gpu_va != 0;
                        const uint64_t vs_key = is_mesh ? (dr->mesh->mesh_gpu_va | 1ull) : d.vs_gpu_va;
                        const uint64_t gs_key = is_mesh ? dr->mesh->task_gpu_va : gs_va;
                        const bool dyn_topo = rec_dyn13 && !is_mesh && gs_key == 0;
                        const bool dyn_vi_eff = rec_dyn_vi && !is_mesh;
                        const bool eds3_blend = (rec_eds3_mask & gpu::VkContext::kEds3Blend) != 0u;
                        const bool eds3_cmask = (rec_eds3_mask & gpu::VkContext::kEds3ColorWriteMask) != 0u;
                        const bool eds3_dclamp = (rec_eds3_mask & gpu::VkContext::kEds3DepthClamp) != 0u;
                        const bool eds3_a2c = (rec_eds3_mask & gpu::VkContext::kEds3AlphaToCoverage) != 0u;
                        const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u);
                        const uint32_t k_flags = (d.draw_flags & (rec_dyn13 ? 0x80000400u : 0xFFFFFFFEu)) |
                                                 dr->f2i_nan_indefinite;
                        const uint32_t k_stencil = rec_dyn13 ? (st.stencil_state & stencil_static_mask) : st.stencil_state;
                        const uint32_t k_cmask = eds3_cmask ? 0u : st.color_mask_packed;
                        auto topo_class_key = [](uint32_t t) -> uint32_t {
                            if (t == 0u) return 0xFu;
                            if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
                            if (t == 14u) return 0xDu;
                            return 0u;
                        };
                        const uint32_t k_topo = dyn_topo ? topo_class_key(d.topology) : d.topology;
                        uint32_t ps_bits = 0u;
                        if (d.topology == 0u) std::memcpy(&ps_bits, &st.point_size, 4);
                        const uint32_t hle_bank = (dr->hle_bv_off != UINT32_MAX || dr->hle_bi_off != UINT32_MAX) ? dr->hle_cb_bank : 0u;
                        const uint16_t k_inst = dyn_vi_eff ? 0u : st.vb_instanced_mask;
                        const uint64_t vi_key = dyn_vi_eff ? (st.vi_gen ? st.vi_type_key : gpu::tegra::PackVtxAttribTypeKey(st.vtx_attrib_regs)) : 0ull;
                        const uint32_t extra_h = k_cmask ^ k_stencil ^ (eds3_blend ? 0u : st.rt_blend[0]) ^
                                                 static_cast<uint32_t>(gs_key >> 8) ^
                                                 static_cast<uint32_t>(fmt_sig ^ (fmt_sig >> 32)) ^
                                                 static_cast<uint32_t>(vi_key ^ (vi_key >> 32)) ^
                                                 ps_bits ^
                                                 (dr->hle_bi_off != UINT32_MAX ? (dr->hle_bi_off * 31u + hle_bank + 1u) : 0u) ^
                                                 (static_cast<uint32_t>(k_inst) << 11) ^
                                                 (is_mesh ? (dr->mesh->mesh_regs[0] ^ dr->mesh->mesh_regs[1] ^ 0x5Au) : 0u);
                        const uint32_t l1_slot = static_cast<uint32_t>(
                            ((vs_key >> 8) ^ (d.fs_gpu_va >> 8) ^ k_flags ^ k_topo ^ extra_h) & 2047u);
                        uint32_t way = (s_pipe_l1[l1_slot][0].pid == 0) ? 0u
                                       : ((s_pipe_l1[l1_slot][1].pid == 0) ? 1u
                                                                           : (s_pipe_l1_rr[l1_slot]++ & 1u));
                        auto& pe = s_pipe_l1[l1_slot][way];
                        pe.vs_va = vs_key;
                        pe.gs_va = gs_key;
                        pe.fs_va = d.fs_gpu_va;
                        pe.fmt_sig = fmt_sig;
                        pe.vi_key = vi_key;
                        pe.draw_flags = k_flags;
                        pe.topo = k_topo;
                        pe.vbm = dyn_vi_eff ? 0u : dr->vb_valid_mask;
                        pe.cmask = k_cmask;
                        pe.stencil = k_stencil;
                        pe.point_size_bits = ps_bits;
                        pe.hle_cb_bank = hle_bank;
                        pe.hle_bv_off = dr->hle_bv_off;
                        pe.hle_bi_off = dr->hle_bi_off;
                        pe.inst_mask = k_inst;
                        pe.rt_cnt = static_cast<uint8_t>(rt_cnt);
                        std::memcpy(pe.rt_blend, st.rt_blend, sizeof(pe.rt_blend));
                        if (is_mesh) {
                            pe.vstr[0] = dr->mesh->mesh_regs[0];
                            pe.vstr[1] = dr->mesh->mesh_regs[1];
                            pe.vstr[2] = dr->mesh->mesh_regs[2];
                        } else if (!dyn_vi_eff) {
                            std::memcpy(pe.vattr, st.vtx_attrib_regs, sizeof(pe.vattr));
                            std::memcpy(pe.vstr, st.vb_stride, sizeof(pe.vstr));
                        }
                        pe.uses_vertex_id = (cp_v == nullptr || cp_v->uses_vertex_id);
                        pe.pid = d.pipeline_id;
                    }
                    if (d.pipeline_id > 0u && d.pipeline_id < 32768u &&
                        ((s_hinted_pid_bits[d.pipeline_id >> 6] >> (d.pipeline_id & 63u)) & 1ull) == 0ull) {
                        if (cp_v != nullptr) {
                            s_hinted_pid_bits[d.pipeline_id >> 6] |= (1ull << (d.pipeline_id & 63u));
                            const uint64_t hk_vs = (dr && dr->is_mesh_draw && dr->mesh) ? (dr->mesh->mesh_gpu_va | 1ull) : d.vs_gpu_va;
                            const uint64_t hk_gs = (dr && dr->is_mesh_draw && dr->mesh) ? dr->mesh->task_gpu_va : gs_va;
                            stage1_->EnqueueShaderCbufHints(hk_vs, d.fs_gpu_va,
                                                            cp_v->cbuf_need_mask, cp_v->cbuf_need_sizes, hk_gs);
                        }
                    }
                    auto& cdv = geometry.records[di];
                    const bool has_non_inst_vb_snap =
                        (dr != nullptr && dr->vb_snap != nullptr &&
                         (dr->vb_snap->vb_mask & static_cast<uint16_t>(~dr->State().vb_instanced_mask)) != 0u);
                    if (dr != nullptr && cp_v != nullptr && !cp_v->uses_vertex_id && cdv.cand_vb_bias > 0 &&
                        !has_non_inst_vb_snap && static_cast<uint64_t>(cdv.cand_vb_bias) < cdv.mv) {
                        const auto& st_b = dr->State();
                        cdv.vb_vertex_bias = cdv.cand_vb_bias;
                        const uint64_t elem_cnt = cdv.mv - static_cast<uint64_t>(cdv.cand_vb_bias);
                        uint32_t vm_b = cdv.vb_mask & static_cast<uint16_t>(~st_b.vb_instanced_mask);
                        while (vm_b != 0) {
                            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm_b));
                            vm_b &= vm_b - 1u;
                            const uint64_t vgva = dr->vb_gpu_va[s] + static_cast<uint64_t>(cdv.cand_vb_bias) * st_b.vb_stride[s];
                            uint64_t vb_contig = 0;
                            const uint64_t cpu_va = TranslateGpuVaSpan(vgva, &vb_contig);
                            if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                                uint64_t vbytes = (st_b.vb_stride[s] == 0u)
                                                      ? static_cast<uint64_t>(gpu::tegra::ZeroStrideStreamBytes(
                                                            st_b.vtx_attrib_regs, s, gpu::kMaxVtxAttribs))
                                                      : (static_cast<uint64_t>(st_b.vb_stride[s]) * elem_cnt);
                                if (vbytes == 0) vbytes = st_b.vb_stride[s] * 64ull;
                                if (vbytes > 33554432ull) vbytes = 33554432ull;
                                bool is_split = false;
                                if (vb_contig < vbytes) {
                                    uint64_t next_span = 0;
                                    const uint64_t next_m = TranslateGpuVaSpan(vgva + vb_contig, &next_span);
                                    if (next_m < 0x100000ull || next_span == 0) {
                                        vbytes = vb_contig;
                                    } else {
                                        is_split = true;
                                    }
                                }
                                cdv.vb_cpu[s] = cpu_va;
                                cdv.vb_bytes[s] = static_cast<uint32_t>(vbytes);
                                cdv.vb_sub_off[s] = 0u;
                                if (is_split) cdv.vb_split_mask |= static_cast<uint16_t>(1u << s);
                                else cdv.vb_split_mask &= static_cast<uint16_t>(~(1u << s));
                            }
                        }
                    }
                }
                return pending;
            };
            const size_t pending = resolve_cold(true);
            if (pending) {
                const auto start = platform::NowNs();
                using Drain = gpu::ParallelRecorder::AsyncDrainMode;
                const bool required = HOT_PARAM(pso_zero_omission) != 0;
                const size_t published = recorder_->DrainCompletedAsyncPipelines(
                    nullptr, required ? Drain::WaitAll : Drain::WaitSync);
                const size_t missing = (required || published) ? resolve_cold(false) : pending;
                missing_pipeline_draws = missing;
                if (published) {
                    static uint32_t reports = 0;
                    if (reports++ < 32u || (reports % 300u) == 0)
                        platform::Log("gpu_rec: cold pipelines frame=%llu draws=%zu published=%zu unresolved=%zu wait=%.2f ms",
                                      static_cast<unsigned long long>(pres_num), pending, published, missing,
                                      (platform::NowNs() - start) / 1e6);
                }
            }
            recorder_->BeginPendingPipelineBuilds();
            pipe_ns_acc = platform::NowNs() - cold_begin;
        }
        auto alloc_dyn_vtx = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off) -> bool {
            void* dcpu = nullptr;
            uint64_t hva = 0;
            if (!vtx_ring.Allocate(static_cast<size_t>(sz), 16, &dcpu, &hva)) {
                static uint32_t s_vtx_ovf = 0;
                if (++s_vtx_ovf <= 8u) {
                    platform::Log("vtx_ring: DYN OVERFLOW f%llu need=%llu used=%zu/%zu",
                                  static_cast<unsigned long long>(pres_num),
                                  static_cast<unsigned long long>(sz),
                                  vtx_ring.UsedBytes(), vtx_ring.Capacity());
                }
                return false;
            }
            recorder_->QueuePendingVtxCopy(static_cast<uint8_t*>(dcpu), fastmem_base_ + cpu_va, static_cast<size_t>(sz));
            *out_off = hva - vtx_base;
            ++dbg_dyn_copies;
            dbg_dyn_bytes += sz;
            return true;
        };
        // A contiguous GPU range can have unrelated CPU backing on either side of a page.
        auto visit_mapped = [&](uint64_t gva, uint64_t sz, auto visit) {
            uint64_t done = 0;
            while (done < sz) {
                uint64_t span = 0;
                const uint64_t scpu = TranslateGpuVaSpan(gva + done, &span);
                if (scpu < 0x100000ull || scpu >= 0x4000000000ull || span == 0) break;
                const auto take = std::min<uint64_t>({sz - done, span, 0x4000000000ull - scpu});
                visit(done, fastmem_base_ + scpu, take);
                done += take;
            }
            return done;
        };
        auto alloc_dyn_vtx_gva = [&](uint64_t gva, uint64_t sz, uint64_t* out_off) -> bool {
            void* dcpu = nullptr;
            uint64_t hva = 0;
            if (!vtx_ring.Allocate(static_cast<size_t>(sz), 16, &dcpu, &hva)) {
                return false;
            }
            auto* dst = static_cast<uint8_t*>(dcpu);
            const auto done = visit_mapped(gva, sz, [&](uint64_t offset, const uint8_t* src, uint64_t count) {
                recorder_->QueuePendingVtxCopy(dst + offset, src, count);
            });
            if (done < sz) recorder_->QueuePendingVtxZero(dst + done, sz - done);
            *out_off = hva - vtx_base;
            ++dbg_dyn_copies;
            dbg_dyn_bytes += sz;
            return true;
        };
        auto upload_dedup_gva = [&](uint64_t gva, uint64_t sz, uint64_t* out_off) -> bool {
            const uint64_t key = gva | (1ull << 63);
            const uint32_t slot = geometry.Hash(gva);
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t i = (slot + p) & geometry.kMask;
                if (geometry.table[i].epoch == geometry.epoch && geometry.table[i].cpu_va == key) {
                    if (geometry.table[i].copied && geometry.table[i].sz >= sz) {
                        *out_off = geometry.table[i].host_off;
                        return true;
                    }
                    uint64_t doff = 0;
                    if (!alloc_dyn_vtx_gva(gva, sz, &doff)) return false;
                    geometry.table[i] = {key, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                    *out_off = doff;
                    return true;
                }
                if (geometry.table[i].epoch != geometry.epoch) {
                    uint64_t doff = 0;
                    if (!alloc_dyn_vtx_gva(gva, sz, &doff)) return false;
                    geometry.table[i] = {key, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                    *out_off = doff;
                    return true;
                }
            }
            return alloc_dyn_vtx_gva(gva, sz, out_off);
        };
        const uint64_t t_res0 = platform::NowNs();
        uint32_t capture_seq_idx = 0u;
        uint32_t capture_seq_total = 1u;
        bool capture_seq_triggered_delta = false;
        const bool has_stage1_capture = !frame.stage1_capture.Empty();
        const uint32_t capture_request =
            (!is_flush && dbg_state_)
                ? dbg_state_->SelectMframe(pres_num, frame.passes, has_stage1_capture,
                                           &capture_seq_idx, &capture_seq_total,
                                           &capture_seq_triggered_delta)
                : 0;
        const bool do_capture = (capture_request != 0u);
        const bool is_mseq_capture = do_capture && (capture_seq_total > 1u);
        const bool static_vb_enabled =
            !dbg_state_ || dbg_state_->flag_vtx_static.load(std::memory_order_relaxed) != 0u;
        auto& residency = plan.residency;
        residency.Begin({static_vb_enabled ? &geometry : nullptr, s_static_vb, s_static_vb_last_frame,
                         fastmem_base_, vtx_ring.MappedBase(), cur_pres32, recorder_->HasDirtyPageTracking()},
                        recorder_->ReadbackRevision());
        const bool split = !do_capture && draws.size() >= 256u &&
                           draws.size() == dresources.size() && ScheduleGeometry();
        // Publish shader requirements before the compute lane can extend the pipeline cache.
        for (size_t di = 0; di < draws.size(); ++di) {
            const uint32_t pid = draws[di].pipeline_id;
            if (pid == 0) continue;
            if (pid < 32768u && ((s_hinted_pid_bits[pid >> 6] >> (pid & 63u)) & 1ull) == 0ull) {
                if (const auto* cp_h = recorder_->FindPipelineById(pid)) {
                    s_hinted_pid_bits[pid >> 6] |= (1ull << (pid & 63u));
                    const auto* dr_h = (di < dresources.size()) ? &dresources[di] : nullptr;
                    const uint64_t hk_vs = (dr_h && dr_h->is_mesh_draw && dr_h->mesh) ? (dr_h->mesh->mesh_gpu_va | 1ull) : draws[di].vs_gpu_va;
                    const uint64_t hk_gs = (dr_h && dr_h->is_mesh_draw && dr_h->mesh) ? dr_h->mesh->task_gpu_va : (dr_h ? dr_h->gs_gpu_va : 0ull);
                    stage1_->EnqueueShaderCbufHints(hk_vs, draws[di].fs_gpu_va,
                                                    cp_h->cbuf_need_mask, cp_h->cbuf_need_sizes, hk_gs);
                }
            }
        }
        // Only the renderer publishes ring offsets or queues transfers.
        // The helper may read committed ranges under a readback generation.
        struct VbAssignCtx {
            const gpu::DrawPacket* draws;
            gpu::DrawResources* dres;
            size_t dres_size;
            const CachedDrawVb* cdvs;
            const gpu::GeometryPlan::VbDedupSlot* table;
        } va_ctx{};
        auto vb_assign_range = [](uint32_t begin, uint32_t end, void* u) {
            const auto* c = static_cast<const VbAssignCtx*>(u);
            for (uint32_t di = begin; di < end; ++di) {
                if (c->draws[di].pipeline_id == 0 || di >= c->dres_size) continue;
                const auto& cdv = c->cdvs[di];
                if (cdv.needs_serial != 0u) continue;
                auto& dr = c->dres[di];
                dr.vb_vertex_bias = cdv.vb_vertex_bias;
                const auto& dst_va = dr.State();
                const bool can_exact_lim =
                    dr.indexed && dr.indirect_gpu_va == 0 && cdv.ib_has_minmax != 0u && cdv.mv > 0ull;
                if (!dr.has_vb_limits && can_exact_lim) {
                    std::memset(dr.vb_limit_bytes, 0, sizeof(dr.vb_limit_bytes));
                    dr.has_vb_limits = true;
                }
                uint32_t vm = cdv.vb_mask;
                while (vm != 0) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    if (can_exact_lim && dr.has_vb_limits && dr.vb_limit_bytes[s] == 0u &&
                        (dst_va.vb_instanced_mask & (1u << s)) == 0u &&
                        dst_va.vb_stride[s] > 0u) {
                        const uint64_t exact_b = cdv.mv * static_cast<uint64_t>(dst_va.vb_stride[s]);
                        dr.vb_limit_bytes[s] = static_cast<uint32_t>(exact_b > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_b);
                    }
                    const auto& ds = c->table[cdv.vb_dedup_slot[s]];
                    const auto& root = (ds.parent_slot != gpu::GeometryPlan::kNoParent) ? c->table[ds.parent_slot] : ds;
                    const uint64_t poff = (ds.parent_slot != gpu::GeometryPlan::kNoParent) ? ds.parent_off : 0ull;
                    if (root.copied) {
                        dr.host_vb_off[s] = root.host_off + poff + cdv.vb_sub_off[s];
                    } else {
                        dr.host_vb_off[s] = UINT64_MAX - 1ull;
                    }
                }
                if (cdv.ib_dedup_slot != UINT16_MAX) {
                    const auto& ids = c->table[cdv.ib_dedup_slot];
                    const auto& iroot = (ids.parent_slot != gpu::GeometryPlan::kNoParent) ? c->table[ids.parent_slot] : ids;
                    const uint64_t ipoff = (ids.parent_slot != gpu::GeometryPlan::kNoParent) ? ids.parent_off : 0ull;
                    if (iroot.copied) {
                        dr.host_ib_off = iroot.host_off + ipoff;
                    }
                }
            }
        };
        bool geometry_published = false;
        auto publish_geometry = [&] {
            if (geometry_published) return;
            if (split) JoinGeometry(pres_num);
            else geometry.Build(draws);
            const bool residency_probed = static_vb_enabled && geometry.roots.size() >= 64u;
            if (residency_probed) {
                const auto done = residency.Accept(recorder_->ReadbackRevision());
                const auto n = static_cast<uint32_t>(geometry.roots.size());
                if (done < n) {
                    struct Remaining {
                        gpu::GeometryResidency& lookup;
                        const gpu::ParallelRecorder& recorder;
                        uint32_t first;
                    } rest{residency, *recorder_, done};
                    recorder_->RunParallelFor(n - done, [](uint32_t begin, uint32_t end, uint32_t, void* u) {
                        auto& r = *static_cast<Remaining*>(u);
                        r.lookup.Probe(r.first + begin, r.first + end, [&](uint64_t cpu, uint64_t bytes) {
                            return r.recorder.IsDirtyPageRange(cpu, bytes);
                        });
                    }, &rest);
                }
                dbg_static_hits += residency.Publish();
                timeline::Set(pres_num, timeline::GeometryRoots, n);
                timeline::Set(pres_num, timeline::GeometryProbed, done);
                timeline::Set(pres_num, timeline::GeometryResident, dbg_static_hits);
            }
            auto upload_dedup = [&](uint64_t cpu_va, uint64_t sz, uint64_t* out_off) -> bool {
                const uint32_t slot = geometry.Hash(cpu_va);
                for (uint32_t p = 0; p < 16u; ++p) {
                    const uint32_t i = (slot + p) & geometry.kMask;
                    if (geometry.table[i].epoch == geometry.epoch && geometry.table[i].cpu_va == cpu_va) {
                        if (geometry.table[i].parent_slot != gpu::GeometryPlan::kNoParent) {
                            auto& root = geometry.table[geometry.table[i].parent_slot];
                            const uint64_t poff = geometry.table[i].parent_off;
                            if (poff + sz <= root.sz) {
                                if (!root.copied) {
                                    uint64_t roff = 0;
                                    if (try_static_vb(root.cpu_va, root.sz, &roff)) {
                                        root.host_off = roff;
                                        root.copied = 1u;
                                        root.static_hit = 1u;
                                        ++dbg_static_hits;
                                    } else {
                                        if (!alloc_dyn_vtx(root.cpu_va, root.sz, &roff)) return false;
                                        root.host_off = roff;
                                        root.copied = 1u;
                                    }
                                }
                                *out_off = root.host_off + poff;
                                return true;
                            }
                        }
                        if (!geometry.table[i].copied || geometry.table[i].sz < sz) {
                            const uint64_t copy_sz = geometry.table[i].sz > sz ? geometry.table[i].sz : sz;
                            uint64_t soff = 0;
                            if (try_static_vb(cpu_va, copy_sz, &soff)) {
                                geometry.table[i].host_off = soff;
                                geometry.table[i].sz = static_cast<uint32_t>(copy_sz);
                                geometry.table[i].copied = 1u;
                                ++dbg_static_hits;
                            } else {
                                uint64_t doff = 0;
                                if (!alloc_dyn_vtx(cpu_va, copy_sz, &doff)) return false;
                                geometry.table[i].host_off = doff;
                                geometry.table[i].sz = static_cast<uint32_t>(copy_sz);
                                geometry.table[i].copied = 1u;
                            }
                        }
                        *out_off = geometry.table[i].host_off;
                        return true;
                    }
                    if (geometry.table[i].epoch != geometry.epoch) {
                        uint64_t soff = 0;
                        if (try_static_vb(cpu_va, sz, &soff)) {
                            geometry.table[i] = {cpu_va, soff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 1u};
                            *out_off = soff;
                            ++dbg_static_hits;
                            return true;
                        }
                        uint64_t doff = 0;
                        if (!alloc_dyn_vtx(cpu_va, sz, &doff)) return false;
                        geometry.table[i] = {cpu_va, doff, static_cast<uint32_t>(sz), 0u, geometry.epoch, gpu::GeometryPlan::kNoParent, 1u, 0u};
                        *out_off = doff;
                        return true;
                    }
                }
                uint64_t soff = 0;
                if (try_static_vb(cpu_va, sz, &soff)) {
                    *out_off = soff;
                    ++dbg_static_hits;
                    return true;
                }
                return alloc_dyn_vtx(cpu_va, sz, out_off);
            };

            // Pre-upload every unique root VB/IB span once so per-draw host_vb_off/host_ib_off writeback
            // is O(1) read-only array indexing parallelized across all 4 CCX-1 workers!
            for (size_t ri = 0; ri < geometry.roots.size(); ++ri) {
                const uint32_t rsl = geometry.roots[ri];
                auto& root = geometry.table[rsl];
                if (!root.copied && root.sz > 0u) {
                    uint64_t roff = 0;
                    const uint8_t ms = residency_probed ? residency.miss_state[ri] : gpu::GeometryResidency::kMissNone;
                    if (ms != gpu::GeometryResidency::kMissSkipStatic &&
                        try_static_vb(root.cpu_va, root.sz, &roff,
                                      (ms == gpu::GeometryResidency::kMissCleanSampled) ? &residency.miss_samples[ri] : nullptr)) {
                        root.host_off = roff;
                        root.copied = true;
                        root.static_hit = true;
                        ++dbg_static_hits;
                    } else if (alloc_dyn_vtx(root.cpu_va, root.sz, &roff)) {
                        root.host_off = roff;
                        root.copied = true;
                    }
                }
            }
            if (!draws.empty()) {
                va_ctx = {draws.data(), dresources.data(), dresources.size(), geometry.records.data(), geometry.table};
                if (draws.size() >= 64u && split) {
                    recorder_->SetPendingVbAssign(vb_assign_range, &va_ctx);
                } else {
                    vb_assign_range(0u, static_cast<uint32_t>(draws.size()), &va_ctx);
                }
            }
            for (uint32_t di : geometry.serial) {
                auto& d = draws[di];
                if (d.pipeline_id == 0) continue;
                auto* dr = (di < dresources.size()) ? &dresources[di] : nullptr;
                if (dr != nullptr) {
                    const auto& cdv = geometry.records[di];
                    dr->vb_vertex_bias = cdv.vb_vertex_bias;
                    const auto& dst = dr->State();
                    const bool can_exact_lim =
                        dr->indexed && dr->indirect_gpu_va == 0 && cdv.ib_has_minmax != 0u && cdv.mv > 0ull;
                    if (!dr->has_vb_limits && can_exact_lim) {
                        std::memset(dr->vb_limit_bytes, 0, sizeof(dr->vb_limit_bytes));
                        dr->has_vb_limits = true;
                    }
                    uint32_t vm = cdv.vb_mask;
                    while (vm != 0) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                        vm &= vm - 1u;
                        uint64_t req_sz = cdv.vb_bytes[s];
                        if (req_sz == 0) {
                            bool found = false;
                            const uint32_t sl = geometry.Hash(cdv.vb_cpu[s]);
                            for (uint32_t p = 0; p < 16u; ++p) {
                                const uint32_t idx = (sl + p) & geometry.kMask;
                                if (geometry.table[idx].epoch != geometry.epoch) break;
                                if (geometry.table[idx].cpu_va == cdv.vb_cpu[s] && geometry.table[idx].sz > 0) {
                                    req_sz = geometry.table[idx].sz;
                                    found = true;
                                    break;
                                }
                            }
                            if (!found) {
                                req_sz = (dst.vb_stride[s] == 0u)
                                             ? static_cast<uint64_t>(gpu::tegra::ZeroStrideStreamBytes(
                                                   dst.vtx_attrib_regs, s, gpu::kMaxVtxAttribs))
                                             : (static_cast<uint64_t>(dst.vb_stride[s]) * 1024ull);
                            }
                        }
                        uint64_t hoff = 0;
                        const bool is_split = (cdv.vb_split_mask & (1u << s)) != 0u;
                        if (req_sz > 0) {
                            const uint64_t bias_b =
                                ((dst.vb_instanced_mask & (1u << s)) == 0u && cdv.vb_vertex_bias > 0)
                                    ? (static_cast<uint64_t>(cdv.vb_vertex_bias) * dst.vb_stride[s])
                                    : 0ull;
                            if (can_exact_lim && dr->has_vb_limits && dr->vb_limit_bytes[s] == 0u &&
                                (dst.vb_instanced_mask & (1u << s)) == 0u &&
                                dst.vb_stride[s] > 0u) {
                                const uint64_t exact_b = cdv.mv * static_cast<uint64_t>(dst.vb_stride[s]);
                                dr->vb_limit_bytes[s] = static_cast<uint32_t>(exact_b > 0xFFFFFFFFull ? 0xFFFFFFFFull : exact_b);
                            }
                            bool handled_presnap = false;
                            if (dr->vb_snap != nullptr && (dr->vb_snap->vb_mask & (1u << s)) != 0u) {
                                const uint64_t poff = dr->vb_snap->vb_off[s];
                                const uint64_t plen = dr->vb_snap->vb_len[s];
                                const auto& pbuf = frame.arenas.vb_presnap_data;
                                if (plen > 0ull && poff <= pbuf.size() && plen <= pbuf.size() - poff) {
                                    // Dedup identical (poff, plen) slices shared across draws and defer copy to
                                    // the 4 Stage 2 workers via QueuePendingVtxCopy (frame.arenas stays alive
                                    // throughout RenderFrameParallel).
                                    const uint64_t pkey = (poff << 24) ^ plen ^ (1ull << 62);
                                    const uint32_t pslot = geometry.Hash(pkey);
                                    bool dup_hit = false;
                                    for (uint32_t pr = 0; pr < 8u; ++pr) {
                                        const uint32_t ti = (pslot + pr) & geometry.kMask;
                                        auto& te = geometry.table[ti];
                                        if (te.epoch == geometry.epoch && te.cpu_va == pkey && te.copied && te.sz >= plen) {
                                            dr->host_vb_off[s] = te.host_off;
                                            dup_hit = true;
                                            break;
                                        }
                                        if (te.epoch != geometry.epoch) {
                                            void* dst_p = nullptr;
                                            uint64_t hva = 0;
                                            if (vtx_ring.Allocate(static_cast<size_t>(plen), 16, &dst_p, &hva)) {
                                                recorder_->QueuePendingVtxCopy(
                                                    static_cast<uint8_t*>(dst_p), pbuf.data() + poff, static_cast<size_t>(plen));
                                                const uint64_t hoff_p = hva - vtx_base;
                                                te = {pkey, hoff_p, static_cast<uint32_t>(plen), 0u, geometry.epoch,
                                                      gpu::GeometryPlan::kNoParent, 1u, 0u};
                                                dr->host_vb_off[s] = hoff_p;
                                                ++dbg_dyn_copies;
                                                dbg_dyn_bytes += plen;
                                            } else {
                                                dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                            }
                                            dup_hit = true;
                                            break;
                                        }
                                    }
                                    if (!dup_hit) {
                                        void* dst_p = nullptr;
                                        uint64_t hva = 0;
                                        if (vtx_ring.Allocate(static_cast<size_t>(plen), 16, &dst_p, &hva)) {
                                            recorder_->QueuePendingVtxCopy(
                                                static_cast<uint8_t*>(dst_p), pbuf.data() + poff, static_cast<size_t>(plen));
                                            dr->host_vb_off[s] = hva - vtx_base;
                                            ++dbg_dyn_copies;
                                            dbg_dyn_bytes += plen;
                                        } else {
                                            dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                        }
                                    }
                                    handled_presnap = true;
                                }
                            }
                            if (!handled_presnap) {
                                const bool ok = is_split ? upload_dedup_gva(dr->vb_gpu_va[s] + bias_b, req_sz, &hoff)
                                                         : upload_dedup(cdv.vb_cpu[s], req_sz, &hoff);
                                if (ok) {
                                    dr->host_vb_off[s] = hoff + cdv.vb_sub_off[s];
                                } else {
                                    dr->host_vb_off[s] = UINT64_MAX - 1ull;
                                }
                            }
                        }
                    }
                    if (dr->vb_snap != nullptr &&
                        (dr->vb_snap->vb_mask & static_cast<uint16_t>(~dst.vb_instanced_mask)) != 0u) {
                        dr->vb_vertex_bias = 0;
                    }
                    bool handled_ib_presnap = false;
                    if (dr->vb_snap != nullptr && dr->vb_snap->ib_snap != 0u) {
                        const uint64_t ioff = dr->vb_snap->ib_off;
                        const uint64_t ilen = dr->vb_snap->ib_len;
                        const uint32_t isz = (dr->ib_format == 2u) ? 4u : ((dr->ib_format == 0u) ? 1u : 2u);
                        const uint64_t ib_skip = static_cast<uint64_t>(dr->ib_first) * isz;
                        const uint64_t need_ib = static_cast<uint64_t>(d.vertex_count) * isz;
                        const auto& pbuf = frame.arenas.vb_presnap_data;
                        if (ilen > ib_skip && (ilen - ib_skip) >= need_ib &&
                            ioff <= pbuf.size() && ilen <= pbuf.size() - ioff) {
                            const uint8_t* src_ib = pbuf.data() + ioff + ib_skip;
                            const size_t rem_ib = static_cast<size_t>(ilen - ib_skip);
                            if (dr->ib_format == 0u && d.vertex_count > 0u && d.vertex_count <= rem_ib) {
                                void* dst_p = nullptr;
                                uint64_t hva = 0;
                                if (vtx_ring.Allocate(static_cast<size_t>(d.vertex_count) * 2u, 16, &dst_p, &hva)) {
                                    auto* idx16 = static_cast<uint16_t*>(dst_p);
                                    for (uint32_t k = 0; k < d.vertex_count; ++k) idx16[k] = src_ib[k];
                                    dr->host_ib_off = hva - vtx_base;
                                    dr->ib_format = gpu::kIbWidenedFromU8;
                                    handled_ib_presnap = true;
                                }
                            } else {
                                void* dst_p = nullptr;
                                uint64_t hva = 0;
                                if (vtx_ring.Allocate(rem_ib, 16, &dst_p, &hva)) {
                                    recorder_->QueuePendingVtxCopy(
                                        static_cast<uint8_t*>(dst_p), src_ib, rem_ib);
                                    dr->host_ib_off = hva - vtx_base;
                                    handled_ib_presnap = true;
                                }
                            }
                        }
                    }
                    if (handled_ib_presnap) {
                        // Pre-snapshotted IB already uploaded directly to vtx_ring.
                    } else if (cdv.ib_bytes > 0) {
                        uint64_t hoff = 0;
                        const bool uploaded = cdv.ib_in_span
                            ? upload_dedup(cdv.ib_cpu_off, cdv.ib_bytes, &hoff)
                            : upload_dedup_gva(cdv.ib_gva, cdv.ib_bytes, &hoff);
                        if (uploaded) {
                            dr->host_ib_off = hoff;
                        }
                    } else if (cdv.ib_u8_widen && d.vertex_count <= 524288u) {
                        const uint64_t cpu_va = cdv.ib_cpu_off;
                        if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                            void* dst = nullptr;
                            uint64_t hva = 0;
                            if (vtx_ring.Allocate(static_cast<size_t>(d.vertex_count) * 2u, 16, &dst, &hva)) {
                                auto* idx16 = static_cast<uint16_t*>(dst);
                                if (cdv.ib_in_span) {
                                    std::copy_n(fastmem_base_ + cpu_va, d.vertex_count, idx16);
                                } else {
                                    const auto done = visit_mapped(cdv.ib_gva, d.vertex_count,
                                        [&](uint64_t offset, const uint8_t* src, uint64_t count) {
                                            std::copy_n(src, count, idx16 + offset);
                                        });
                                    std::fill(idx16 + done, idx16 + d.vertex_count, 0);
                                }
                                dr->host_ib_off = hva - vtx_base;
                                dr->ib_format = gpu::kIbWidenedFromU8;
                            }
                        }
                    }
                }
            }
            geometry_published = true;
            timeline::Set(pres_num, timeline::GeometryPublished, platform::NowNs());
        };
        // Capture reads the materialized ring slices before resolver mutation.
        if (!split) publish_geometry();
        const uint64_t ttex0 = platform::NowNs();
        timeline::Set(pres_num, timeline::ResolveBegin, ttex0);
        last_vb_ms_ = static_cast<double>(ttex0 - tvb0) / 1e6;
        bool prof_this_frame = false;
        if (!is_flush && dbg_state_ && dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 1u) {
            prof_this_frame = true;
            dbg_state_->flag_profile_once.store(2u, std::memory_order_release);
        }
        auto& dma_invals_copy = frame.invalidations;
        std::vector<std::pair<uint64_t, uint64_t>> vdec_invals;
        for (auto& kv : vdec_sessions_) { if (kv.second) kv.second->engine.DrainTextureInvalidations(vdec_invals); }
        std::vector<std::pair<uint64_t, uint64_t>> host1x_cpu_invals;
        pthread_mutex_lock(&remap_inval_mtx_);
        if (!pending_host1x_cpu_invals_.empty()) {
            host1x_cpu_invals.swap(pending_host1x_cpu_invals_);
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
        if (!host1x_cpu_invals.empty()) {
            const size_t n_maps = gpu_map_count_.load(std::memory_order_acquire);
            for (const auto& cr : host1x_cpu_invals) {
                const uint64_t c0 = cr.first;
                const uint64_t c1 = c0 + cr.second;
                if (c1 <= c0) continue;
                for (size_t mi = 0; mi < n_maps; ++mi) {
                    const auto& m = gpu_maps_[mi];
                    if (m.size == 0ull || m.cpu_va == 0ull) continue;
                    const uint64_t m0 = m.cpu_va;
                    const uint64_t m1 = m0 + m.size;
                    const uint64_t ov0 = (c0 > m0) ? c0 : m0;
                    const uint64_t ov1 = (c1 < m1) ? c1 : m1;
                    if (ov1 > ov0) {
                        vdec_invals.push_back({m.gpu_va + (ov0 - m0), ov1 - ov0});
                    }
                }
            }
        }
        if (!vdec_invals.empty()) {
            recorder_->InvalidateTextureRanges(vdec_invals.data(), vdec_invals.size(), /*unlink_stale_rts=*/true);
        }
        const size_t dma_count = dma_invals_copy.size();
        std::vector<std::pair<uint64_t, uint64_t>> sparse_map_notifies;
        pthread_mutex_lock(&remap_inval_mtx_);
        if (!pending_remap_tex_invals_.empty()) {
            dma_invals_copy.insert(dma_invals_copy.end(),
                                   pending_remap_tex_invals_.begin(),
                                   pending_remap_tex_invals_.end());
            pending_remap_tex_invals_.clear();
        }
        if (!pending_sparse_map_notifies_.empty()) {
            sparse_map_notifies.swap(pending_sparse_map_notifies_);
        }
        pthread_mutex_unlock(&remap_inval_mtx_);
        if (dma_count) recorder_->InvalidateTextureRanges(dma_invals_copy.data(), dma_count);
        if (!frame.cpu_tex_uploads.empty()) {
            recorder_->InvalidateTextureRanges(frame.cpu_tex_uploads.data(), frame.cpu_tex_uploads.size(),
                                               /*unlink_stale_rts=*/true, /*evict_ssbos=*/false);
        }
        // A changed backing ends the old image's lifetime. Unlink it before
        // taking history so replay sees the same owners as the live resolver.
        if (dma_invals_copy.size() > dma_count) {
            recorder_->InvalidateTextureRanges(dma_invals_copy.data() + dma_count,
                dma_invals_copy.size() - dma_count, /*unlink_stale_rts=*/true, /*evict_ssbos=*/true);
        }
        if (!frame.native_order_writes.empty()) {
            recorder_->MarkNativeOrderRanges(frame.native_order_writes.data(), frame.native_order_writes.size());
        }
        if (!sparse_map_notifies.empty()) {
            recorder_->NotifySparseTextureMaps(sparse_map_notifies.data(), sparse_map_notifies.size());
        }
        recorder_->SetGpuTlbEpoch(gpu_tlb_epoch_.load(std::memory_order_acquire));
        struct Capture {
            gpu::CaptureReads reads;
            gpu::MframeCaptureInput input;
            gpu::MframeStream stream;
            std::vector<gpu::MframeProbe> probes;
            bool ok = false;
            std::vector<gpu::GmmuTable::MapEntry> maps;
            gpu::DrawFrameArenas arenas;
            std::vector<gpu::DrawResources> resources;
            std::vector<gpu::ComputeDispatchPacket> computes;
            std::vector<gpu::PassBatch> passes;
        };
        std::unique_ptr<Capture> capture;
        if (do_capture) {
            capture = std::make_unique<Capture>();
            capture->input.request = capture_request;
#ifndef MARIACHII_HOST_BUILD
            if (capture_request != 0u) {
                capture->input.send_chunk = gpu::DebugControlState::SendCaptureChunk;
                capture->input.chunk_user = dbg_state_;
            }
#endif
            const size_t mc = gpu_map_count_.load(std::memory_order_acquire);
            auto& gmaps = capture->maps;
            gmaps.resize(mc);
            for (size_t i = 0; i < mc; ++i) {
                gmaps[i] = {gpu_maps_[i].gpu_va, gpu_maps_[i].cpu_va, gpu_maps_[i].size,
                            gpu_maps_[i].handle, gpu_maps_[i].mem_offset};
            }
            auto& ubo_ring = recorder_->UboRing();
            const size_t ubo_slice_cap = recorder_->UboSliceSize();
            const uint32_t cap_slot = recorder_->CurrentUboSlot();
            const size_t ubo_slot_start = static_cast<size_t>(cap_slot) * ubo_slice_cap;
            const size_t ubo_used = ubo_ring.UsedBytesSlot(cap_slot);
            const size_t ubo_slice = (ubo_used > ubo_slot_start && ubo_used <= ubo_slot_start + ubo_slice_cap)
                                         ? (ubo_used - ubo_slot_start)
                                         : 0u;
            auto& min = capture->input;
            min.reads = &capture->reads;
            frame.arenas.CloneCbufsInto(capture->arenas, frame.resources, capture->resources);
            capture->computes = frame.computes;
            capture->passes = frame.passes;
            // The upload hash is a cache. Collisions, promotion and larger reuploads
            // can retire a key while an earlier draw still points at its original bytes.
            // Preserve the union of the actual buffer ranges, including those old offsets.
            std::vector<std::pair<uint64_t, uint64_t>> vertex_ranges;
            auto track_vertex = [&](uint64_t offset, uint64_t bytes) {
                if (offset < kStaticVtxLimit && bytes && bytes <= kStaticVtxLimit - offset)
                    vertex_ranges.emplace_back(offset, offset + bytes);
            };
            for (const auto& slice : geometry.table)
                if (slice.epoch == geometry.epoch && slice.copied) track_vertex(slice.host_off, slice.sz);
            for (size_t i = 0; i < draws.size() && i < capture->resources.size(); ++i) {
                if (!draws[i].pipeline_id) continue;
                const auto& res = capture->resources[i];
                const auto& cdv = geometry.records[i];
                if (res.indexed && !res.ib_in_ssbo) track_vertex(res.host_ib_off, cdv.ib_bytes);
                for (unsigned j = 0; j < gpu::kMaxVbStreams; ++j) {
                    if ((cdv.vb_mask & ~res.vb_in_ssbo_mask & (1u << j)) && res.host_vb_off[j] >= cdv.vb_sub_off[j])
                        track_vertex(res.host_vb_off[j] - cdv.vb_sub_off[j], cdv.vb_bytes[j]);
                }
            }
            if (vtx_ring.UsedBytes() > vtx_slot_start)
                vertex_ranges.emplace_back(vtx_slot_start, vtx_ring.UsedBytes());
            std::sort(vertex_ranges.begin(), vertex_ranges.end());
            for (size_t i = 0; i < vertex_ranges.size();) {
                auto [start, end] = vertex_ranges[i++];
                while (i < vertex_ranges.size() && vertex_ranges[i].first <= end)
                    end = std::max(end, vertex_ranges[i++].second);
                min.vertex_slices.push_back({start, static_cast<uint32_t>(end - start), vtx_ring.MappedBase() + start});
            }
            min.inline_data = &frame.inline_data;
            min.occ = {&frame.spans, &frame.queries};
            min.read_guest = [](const uint8_t* ptr, size_t n, uint8_t* dst, void* u) {
                auto* mem = static_cast<IpcHle*>(u)->guest_mem_;
                return mem ? mem->ReadFastmemNoUnpack(ptr, n, dst, n, nullptr, nullptr) : ptr;
            };
            min.frame_num = pres_num;
            min.present_rt_va = present_rt_va;
            min.shown_w = shown_w;
            min.shown_h = shown_h;
            min.flip_v = flip_v;
            min.fastmem_base = fastmem_base_;
            min.passes = &capture->passes;
            min.draws = &frame.draws;
            min.draw_res = &capture->resources;
            min.computes = &capture->computes;
            min.gpu_copies = &frame.copies;
            min.gmmu_maps = gmaps.data();
            min.gmmu_count = gmaps.size();
            min.orig_ubo_base = ubo_ring.GpuBase();
            min.ubo_mapped = ubo_ring.MappedBase();
            min.ubo_slot_start = ubo_slot_start;
            min.ubo_slice_bytes = ubo_slice;
            min.translate_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                return static_cast<IpcHle*>(u)->TranslateGpuVaSpan(gva, out_c);
            };
            min.translate_user = this;
            min.extended = true;
            min.is_delta_frame = is_mseq_capture && (capture_seq_idx > 0u);
            min.extra_pages = !frame.stage1_capture.read_pages.empty() ? &frame.stage1_capture.read_pages : nullptr;
            if (is_mseq_capture) {
                if (capture_seq_idx == 0u) {
                    mseq_capture_.Clear();
                    mseq_capture_.request = capture_request;
                    mseq_capture_.total_frames = capture_seq_total;
                    gpu::MseqHeader mhdr{};
                    mhdr.version = 1u;
                    mhdr.frame_count = capture_seq_total;
                    mhdr.flags = gpu::kMseqFlagDeltaPages |
                                 (capture_seq_triggered_delta ? gpu::kMseqFlagTriggerPassDelta : 0u);
#ifndef MARIACHII_HOST_BUILD
                    mseq_capture_.ok = gpu::DebugControlState::SendCaptureChunk(
                        dbg_state_, capture_request, reinterpret_cast<const uint8_t*>(&mhdr), sizeof(mhdr));
#else
                    std::vector<uint8_t> hb(sizeof(mhdr));
                    std::memcpy(hb.data(), &mhdr, sizeof(mhdr));
                    mseq_capture_.host_chunks.push_back(std::move(hb));
#endif
                }
                min.delta_page_hashes = &mseq_capture_.sent_page_hashes;
            }
            // History is immutable here. No uploads or layout changes for this present yet.
            recorder_->WaitAllInFlight();
            const bool begin_ok = (!is_mseq_capture || mseq_capture_.ok) && capture->stream.Begin(min);
            if (!min.is_delta_frame) {
                capture->ok = begin_ok &&
                    recorder_->CaptureImageHistory(gpu::MframeStream::SaveHistory, &capture->stream);
            } else {
                capture->ok = begin_ok;
            }
            if (!capture->ok) platform::Log("mframe: prior image capture failed");
        }
        // Occlusion queries on presented frames are asynchronous multi-frame queries drained via
        // occ_readback_buf_ on prev_slot; holding all GPU semaphores back on !frame.queries.empty()
        // forces synchronous GPU stalls (spw = full GPU time) on every 3D frame.
        // CPU-visible GPU->CPU DmaBufferCopy readbacks are detected precisely inside ResolveDrawTextures
        // via HasGwDmaReadback() so CPU->GPU staging uploads and GPU->GPU copies do not falsely stall.
        bool frame_has_dma_rb = is_flush;
        if (!frame_has_dma_rb) {
            for (const auto& cp : frame.copies) {
                if ((cp.kind == gpu::GpuCopyKind::Fermi2DBlit && cp.dst_linear != 0u) ||
                    cp.kind == gpu::GpuCopyKind::DmaImageToBuffer) {
                    frame_has_dma_rb = true;
                    break;
                }
            }
        }
        // Pitch-linear color RTs (p.rt_linear_mask != 0) are classified precisely inside
        // ResolveDrawTextures via QueryMapMeta + SsboReadWatcher (HasGwDmaReadback(cur_slot)):
        // GPU-only and unwatched/async compact linear RTs no longer poison every channel with
        // whole-slot DeferDma, while CPU-read or >64 KiB linear RTs stay strictly synchronous.
        const uint32_t next_fslot = is_flush ? cur_fslot : static_cast<uint32_t>(pres_num & 1u);
        const uint32_t cur_ubo_slot = recorder_->CurrentUboSlot();
        const uint32_t next_ubo_slot = is_flush ? cur_ubo_slot
                                                : ((cur_ubo_slot + 1u) % gpu::ParallelRecorder::kUboSlots);
        const bool can_overlap_base = !is_flush && !capture && render_started_ && n_draws > 256 &&
            !stage1_->HasParkedChannels() && recorder_->UboRing().IsCoherent() &&
            next_fslot == (recorder_->CurrentSlot() ^ 1u) &&
            std::none_of(frame.copies.begin(), frame.copies.end(), [](const auto& copy) {
                return (copy.kind == gpu::GpuCopyKind::InlineBufferWrite && copy.copy_bytes > 65536u) ||
                       (copy.kind == gpu::GpuCopyKind::DmaBufferCopy && copy.copy_bytes > 32u * 1024u * 1024u);
            });
        auto prepare_parser = [&](bool for_overlap) {
            uint64_t bloom[gpu::ParallelRecorder::kGwBloomWords]{};
            bool all = false;
            uint64_t lo = 0, hi = 0;
            static std::vector<std::pair<uint64_t, uint64_t>> ranges;
            recorder_->CopyGpuWrittenFilter(bloom, &all, &lo, &hi, ranges, for_overlap);
            stage1_->SetGpuWrittenFilter(bloom, all, lo, hi, ranges.data(), ranges.size());
            stage1_->BeginFrame(next_ubo_slot);
        };
        bool early_recording_opened = false;
        struct SnapDoneCtx {
            IpcHle* self;
            bool prof;
            bool has_dma_rb;
            bool is_flush;
            Capture* capture;
            uint64_t seq;
            decltype(publish_geometry)* publish;
            decltype(prepare_parser)* prep_parser;
            bool* early_recording;
            const gpu::TicTscPoolSnapshots* tic_tsc_snaps = nullptr;
            uint64_t snap_fence_wait_ns = 0;
            uint64_t Observe(uint64_t cpu) const {
                if (capture) capture->reads.Observe(cpu);
                return cpu;
            }
        } snap_done_ctx{this, prof_this_frame, frame_has_dma_rb, is_flush, capture.get(), pres_num,
                        &publish_geometry, &prepare_parser, &early_recording_opened,
                        &frame.tic_tsc_snaps, 0ull};
        recorder_->SetCaptureReads(capture ? &capture->reads : nullptr);
        static_assert(sizeof(gpu::PoolSnapDesc) == sizeof(gpu::TicTscPoolSnapDesc),
                      "PoolSnapDesc and TicTscPoolSnapDesc layout must match");
        static_assert(offsetof(gpu::PoolSnapDesc, pool_va) == offsetof(gpu::TicTscPoolSnapDesc, pool_va) &&
                      offsetof(gpu::PoolSnapDesc, offset) == offsetof(gpu::TicTscPoolSnapDesc, offset) &&
                      offsetof(gpu::PoolSnapDesc, entry_count) == offsetof(gpu::TicTscPoolSnapDesc, entry_count));
        gpu::TicTscSnapView tic_tsc_view{};
        if (!frame.tic_tsc_snaps.Empty()) {
            const auto& sn = frame.tic_tsc_snaps;
            tic_tsc_view.tic_bytes = sn.tic_bytes.data();
            tic_tsc_view.tic_bytes_size = sn.tic_bytes.size();
            tic_tsc_view.tic_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tic_snaps.data());
            tic_tsc_view.tic_snaps_count = sn.tic_snaps.size();
            tic_tsc_view.draw_tic_snap = sn.draw_tic_snap.data();
            tic_tsc_view.draw_tic_snap_count = sn.draw_tic_snap.size();
            tic_tsc_view.comp_tic_snap = sn.comp_tic_snap.data();
            tic_tsc_view.comp_tic_snap_count = sn.comp_tic_snap.size();
            tic_tsc_view.tsc_bytes = sn.tsc_bytes.data();
            tic_tsc_view.tsc_bytes_size = sn.tsc_bytes.size();
            tic_tsc_view.tsc_snaps = reinterpret_cast<const gpu::TicTscPoolSnapDesc*>(sn.tsc_snaps.data());
            tic_tsc_view.tsc_snaps_count = sn.tsc_snaps.size();
            tic_tsc_view.draw_tsc_snap = sn.draw_tsc_snap.data();
            tic_tsc_view.draw_tsc_snap_count = sn.draw_tsc_snap.size();
            tic_tsc_view.comp_tsc_snap = sn.comp_tsc_snap.data();
            tic_tsc_view.comp_tsc_snap_count = sn.comp_tsc_snap.size();
        }
        gpu::ScopedTicTscSnapView tic_tsc_guard(!frame.tic_tsc_snaps.Empty() ? &tic_tsc_view : nullptr);
        recorder_->ResolveDrawTextures(
            fastmem_base_, frame.passes, frame.draws, frame.resources,
            [](uint64_t gva, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaMapped(gva));
            },
            &snap_done_ctx, &frame.computes,
            [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaSpan(gva, out_c));
            },
            [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
                const auto* ctx = static_cast<SnapDoneCtx*>(u);
                return ctx->Observe(ctx->self->TranslateGpuVaSpanTS(gva, out_c, wid));
            },
            [](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                // Drain Frame F-1 (other_slot) before waking Guest CPU ONLY if it has explicit guest-RAM
                // readbacks (DMA/occ/capture/pending_sems) OR its GPU fence is already signaled (0 ms wait!).
                // For passive GPU-written SSBO shadow-diff writebacks whose GPU fence is still busy, wake
                // Guest CPU immediately and let ResolveDrawTextures drain them atomically post-wake after
                // CompleteSlotFence(prev_slot) and strictly before CommitStagedSsboDeltas!
                const uint32_t prev_slot = self->recorder_->CurrentSlot() ^ 1u;
                const uint32_t smode = self->ActiveSyncMode();
                // PresentClientBuffer only pauses the presenting thread; guest worker threads on cores
                // 1..5 remain live and may mutate guest RAM concurrently, so DrainSlotReadbacks must
                // always use atomic CAS (concurrent_guest=true) to avoid non-atomic clobbering.
                const bool prev_needs_sync_drain =
                    self->slot_has_dma_rb_[prev_slot] ||
                    self->HasSlotPendingSems(prev_slot) ||
                    self->recorder_->HasCpuVisibleSsboReadbacks(prev_slot) ||
                    self->recorder_->HasPrevFrameSsboReadbacks(prev_slot) ||
                    self->recorder_->HasExplicitCopyReadbacks(prev_slot) ||
                    self->recorder_->HasPendingOccQueries(prev_slot);
                if (ctx->capture && ctx->capture->ok) {
                    const uint64_t tf0 = platform::NowNs();
                    self->recorder_->CompleteSlotFence(prev_slot);
                    const uint64_t tf_ns = platform::NowNs() - tf0;
                    ctx->snap_fence_wait_ns += tf_ns;
                    const double f_ms = static_cast<double>(tf_ns) / 1e6;
                    self->recorder_->CommitStagedSsboDeltas();
                    auto& input = ctx->capture->input;
                    gpu::MframeTicTscSnapshots mframe_snaps{};
                    if (ctx->tic_tsc_snaps != nullptr && !ctx->tic_tsc_snaps->Empty()) {
                        const auto& sn = *ctx->tic_tsc_snaps;
                        mframe_snaps.tic_bytes = sn.tic_bytes;
                        mframe_snaps.tic_snaps.reserve(sn.tic_snaps.size());
                        for (const auto& d : sn.tic_snaps) {
                            mframe_snaps.tic_snaps.push_back({d.pool_va, d.offset, d.entry_count});
                        }
                        mframe_snaps.draw_tic_snap = sn.draw_tic_snap;
                        mframe_snaps.comp_tic_snap = sn.comp_tic_snap;
                        mframe_snaps.tsc_bytes = sn.tsc_bytes;
                        mframe_snaps.tsc_snaps.reserve(sn.tsc_snaps.size());
                        for (const auto& d : sn.tsc_snaps) {
                            mframe_snaps.tsc_snaps.push_back({d.pool_va, d.offset, d.entry_count});
                        }
                        mframe_snaps.draw_tsc_snap = sn.draw_tsc_snap;
                        mframe_snaps.comp_tsc_snap = sn.comp_tsc_snap;
                        input.tic_tsc_snaps = &mframe_snaps;
                    } else {
                        input.tic_tsc_snaps = nullptr;
                    }
                    self->recorder_->CollectCaptureInputs(input);
                    self->recorder_->CollectBindings(self->recording_frame_.draws, self->recording_frame_.computes,
                                                     input.bindings, &self->recording_frame_.passes);
                    ctx->capture->ok = ctx->capture->stream.SaveCore(input);
                    input.tic_tsc_snaps = nullptr;
                    if (!ctx->capture->ok) platform::Log("mframe: snapshot failed");
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, f_ms, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true, /*priority_only=*/false);
                } else if (prev_needs_sync_drain) {
                    const bool mid_rb_eligible =
                        !self->slot_has_dma_rb_[prev_slot] &&
                        !self->recorder_->HasExplicitCopyReadbacks(prev_slot) &&
                        self->recorder_->HasMidFrameCpuRb(prev_slot) &&
                        self->MidRbOccSatisfied(prev_slot, self->slot_has_dma_rb_[prev_slot]);
                    const bool mid_rb_ready =
                        mid_rb_eligible && self->recorder_->CpuRbEventReady(prev_slot);
                    const bool gw_rb_ready = mid_rb_ready || self->recorder_->PollSlotReadbacks(prev_slot);
                    double f_ms = 0.0;
                    if (!gw_rb_ready) {
                        const uint64_t tf0 = platform::NowNs();
                        if (mid_rb_eligible) {
                            (void)self->recorder_->WaitMidFrameCpuRbOrFence(prev_slot);
                        } else {
                            self->recorder_->CompleteSlotFence(prev_slot);
                        }
                        const uint64_t tf_ns = platform::NowNs() - tf0;
                        ctx->snap_fence_wait_ns += tf_ns;
                        f_ms = static_cast<double>(tf_ns) / 1e6;
                    }
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, f_ms, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true, /*priority_only=*/true);
                } else if (self->recorder_->PollSlotReadbacks(prev_slot)) {
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, 0.0,
                                             /*drain_ssbos=*/(smode >= 1u),
                                             /*concurrent_guest=*/true, /*priority_only=*/true);
                }
                const uint32_t cur_slot = prev_slot ^ 1u;
                const bool cur_has_dma_rb = ctx->has_dma_rb || self->recorder_->HasGwDmaReadback(cur_slot);
                self->PublishFrameSemaphores(cur_slot, cur_has_dma_rb, true, ctx->seq);
                if (!ctx->is_flush) {
                    pthread_mutex_lock(&self->gpu_mtx_);
                    if (self->gpu_present_snapped_ < self->gpu_present_done_ + 1u) {
                        self->gpu_present_snapped_ = self->gpu_present_done_ + 1u;
                        timeline::Set(ctx->seq, timeline::Snapshot, platform::NowNs());
                        pthread_cond_broadcast(&self->gpu_done_cv_);
                    }
                    pthread_mutex_unlock(&self->gpu_mtx_);
                }
            },
            &frame.copies,
            &dma_invals_copy, split ? +[](void* u) {
                (*static_cast<SnapDoneCtx*>(u)->publish)();
            } : nullptr, split && translated && plan.map_epoch == gpu_tlb_epoch_.load(std::memory_order_acquire) &&
                                 plan.map_count == gpu_map_count_.load(std::memory_order_acquire)
                             ? &plan.constants : nullptr,
            [](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                const uint32_t prev_slot = self->recorder_->CurrentSlot() ^ 1u;
                const bool still_pending =
                    self->recorder_->HasPendingSsboReadbacks(prev_slot) ||
                    self->recorder_->HasPendingCopyReadbacks(prev_slot) ||
                    self->recorder_->HasPendingOccQueries(prev_slot) ||
                    self->slot_has_dma_rb_[prev_slot] ||
                    self->HasSlotPendingSems(prev_slot) ||
                    self->slot_timing_seq_[prev_slot] != 0u;
                if (still_pending) {
                    self->DrainSlotReadbacks(prev_slot, ctx->prof, 0.0, /*drain_ssbos=*/true,
                                             /*concurrent_guest=*/true);
                }
            },
            can_overlap_base ? +[](void* u) {
                auto* ctx = static_cast<SnapDoneCtx*>(u);
                auto* self = ctx->self;
                (*ctx->prep_parser)(true);
                pthread_mutex_lock(&self->gpu_mtx_);
                self->parallel_parse_ns_ = self->parallel_parse_end_ns_ = 0;
                timeline::Set(ctx->seq, timeline::ParseWindow, platform::NowNs());
                self->frame_phase_ = FramePhase::Recording;
                pthread_cond_broadcast(&self->gpu_cv_);
                pthread_mutex_unlock(&self->gpu_mtx_);
                ++self->overlap_windows_;
                *ctx->early_recording = true;
            } : nullptr);
        // An uninitialized recorder can return without consuming the job.
        if (!geometry_published) publish_geometry();
        // If ResolveDrawTextures newly promoted a layered 3D volume target, re-resolve pipelines for
        // passes whose depth attachment format changed (e.g. D32S8 -> UNDEFINED on Frame 1).
        for (size_t pi = 0; pi < frame.passes.size() && pi < npass_c; ++pi) {
            const auto& fp = frame.passes[pi];
            if (fp.rt_depth < 2u || fp.draw_count == 0u) continue;
            const VkFormat new_dfmt = recorder_->ResolvePassDepthFormat(fp);
            if (new_dfmt == s_pfmt[pi].dfmt) continue;
            s_pfmt[pi].dfmt = new_dfmt;
            const bool is_depth_only = s_pfmt[pi].is_depth_only;
            const bool is_swap = s_pfmt[pi].is_swap;
            const uint32_t rt_cnt = s_pfmt[pi].rt_cnt;
            const VkFormat* att_fmts = (rt_cnt > 0u) ? s_pfmt[pi].att : nullptr;
            const VkFormat fmt_ovr = (att_fmts != nullptr) ? att_fmts[0] : VK_FORMAT_UNDEFINED;
            const size_t d_end = std::min<size_t>(fp.first_draw + fp.draw_count, frame.draws.size());
            for (size_t di = fp.first_draw; di < d_end; ++di) {
                auto& d = frame.draws[di];
                auto* dr = (di < frame.resources.size()) ? &frame.resources[di] : nullptr;
                if (d.vs_gpu_va == 0 && !(dr && dr->is_mesh_draw && dr->mesh && dr->mesh->mesh_gpu_va)) continue;
                if (dr && dr->is_mesh_draw && d.fs_gpu_va == 0 && !is_depth_only) continue;
                const auto* st_ptr = dr ? &dr->State() : nullptr;
                d.pipeline_id = recorder_->ResolveSwitch2Pipeline(
                    fastmem_base_, d.vs_gpu_va, d.fs_gpu_va,
                    translate_ts_cb, this,
                    st_ptr ? st_ptr->vtx_attrib_regs : nullptr,
                    st_ptr ? st_ptr->vb_stride : nullptr,
                    d.topology, d.draw_flags, is_swap, dr, rt_cnt, fmt_ovr,
                    att_fmts, new_dfmt, false, translate_ts_cb);
            }
        }
        if (prof_this_frame) {
            platform::Log("PROF_LIVE f%llu parse=%.2f preflight=%.2f pfor=%.2f split=%u dyn=%zuM copies=%llu hits=%llu merges=%u",
                          static_cast<unsigned long long>(pres_num), st.parse_ms, (t_res0 - tvb0) / 1e6,
                          (t_pfor1 - t_pfor0) / 1e6, split ? 1u : 0u,
                          (vtx_ring.UsedBytes() - vtx_slot_start) >> 20,
                          static_cast<unsigned long long>(dbg_dyn_copies),
                          static_cast<unsigned long long>(dbg_static_hits), geometry.merged);
        }
        recorder_->SetCaptureReads(nullptr);
        const uint64_t trec0 = platform::NowNs();
        timeline::Set(pres_num, timeline::ResolveEnd, trec0);
        const uint64_t resolve_fence_wait_ns = snap_done_ctx.snap_fence_wait_ns + recorder_->LastResolveFenceWaitNs();
        const uint64_t pure_tex_ns = (trec0 > ttex0 + resolve_fence_wait_ns)
                                         ? (trec0 - ttex0 - resolve_fence_wait_ns)
                                         : 0ull;
        last_tex_ms_ = static_cast<double>(pure_tex_ns) / 1e6;
        if (!frame.sems.empty()) {
            const uint32_t cur_slot = recorder_->CurrentSlot() & 1u;
            PublishFrameSemaphores(cur_slot, frame_has_dma_rb || recorder_->HasGwDmaReadback(cur_slot), false, pres_num);
        }
        if (!is_flush) {
            pthread_mutex_lock(&gpu_mtx_);
            if (gpu_present_snapped_ < gpu_present_done_ + 1u) {
                gpu_present_snapped_ = gpu_present_done_ + 1u;
                timeline::Set(pres_num, timeline::Snapshot, platform::NowNs());
                pthread_cond_broadcast(&gpu_done_cv_);
            }
            pthread_mutex_unlock(&gpu_mtx_);
        }
        uint32_t submitted_syncpts[kGpuSyncptEnd]{};
        std::memcpy(submitted_syncpts, frame.gpu_syncpts, sizeof(submitted_syncpts));
        // No remaining uniform allocation or SSBO promotion may race the next parser.
        // Open the parallel Stage 1 parse window BEFORE FinalizePendingPipelines() so cold
        // ACO shader compilation never freezes gpu_thread inside ServiceRenderer()!
        const bool overlap = early_recording_opened ||
            (can_overlap_base &&
             (gpu::ParallelRecorder::kUboSlots >= 3u || recorder_->PollSlotFence(next_fslot)));
        if (overlap && !early_recording_opened) {
            prepare_parser(true);
            pthread_mutex_lock(&gpu_mtx_);
            parallel_parse_ns_ = parallel_parse_end_ns_ = 0;
            timeline::Set(pres_num, timeline::ParseWindow, platform::NowNs());
            frame_phase_ = FramePhase::Recording;
            pthread_cond_broadcast(&gpu_cv_);
            pthread_mutex_unlock(&gpu_mtx_);
            ++overlap_windows_;
        }
        // Stage B of Two-Stage Cold PSO Split: drain any finished background ACO jobs and
        // compile newly reflected pipelines via LPT-sorted 4-worker RADV ACO (or defer non-critical
        // cold 3D material shaders to background ACO workers during steady gameplay) strictly AFTER
        // Guest CPU wake (and overlapping Stage 1 parsing of Frame N+1 when overlap==true).
        recorder_->FinalizePendingPipelines(static_cast<uint32_t>(n_draws));
        const gpu::OccQueryFrame occ_frame{&frame.spans, &frame.queries};
        if (!is_flush) recorder_->SetNextPresentPaceTick(pace_vsync_tick, pres_num);
        if (capture && capture->ok) recorder_->SetFrameProbes(&capture->probes);
        if (!is_flush) {
            timeline::Set(pres_num, timeline::RecordBegin, platform::NowNs());
            const auto rt = recorder_->LastResolveTiming();
            timeline::Set(pres_num, timeline::ConstantJoinNs, rt.constants);
            timeline::Set(pres_num, timeline::ComputeResolveNs, rt.compute);
            timeline::Set(pres_num, timeline::GeometryAndBindingsNs, rt.parallel);
            timeline::Set(pres_num, timeline::SerialBindingsNs, rt.serial);
            timeline::Set(pres_num, timeline::SerialDraws, rt.serial_draws);
            timeline::Set(pres_num, timeline::ViewPatchDraws, rt.view_draws);
            timeline::Set(pres_num, timeline::ViewRequests, rt.view_requests);
            timeline::Set(pres_num, timeline::ViewFallbacks, rt.view_fallbacks);
            timeline::Set(pres_num, timeline::StorageRelocateNs, rt.relocation);
            timeline::Set(pres_num, timeline::StorageRelocations, rt.moved);
            const auto storage = recorder_->LastStorageTiming();
            timeline::Set(pres_num, timeline::StorageRebuilds, storage.rebuilds);
            timeline::Set(pres_num, timeline::StorageRebuildNs, storage.rebuild_ns);
            timeline::Set(pres_num, timeline::StorageInserts, storage.inserts);
            timeline::Set(pres_num, timeline::StorageShiftBytes, storage.shifted_bytes);
            timeline::Set(pres_num, timeline::StorageInsertNs, storage.insert_ns);
            timeline::Set(pres_num, timeline::StorageActiveNs, storage.active_ns);
            timeline::Set(pres_num, timeline::StorageHashNs, storage.hash_ns);
            timeline::Set(pres_num, timeline::StorageGrowths, storage.growths);
            timeline::Set(pres_num, timeline::StorageGrowNs, storage.grows_ns);
            timeline::Set(pres_num, timeline::StorageProbes, storage.probes);
            timeline::Set(pres_num, timeline::StorageProbeSpans, storage.probe_spans);
            timeline::Set(pres_num, timeline::StorageAllocs, storage.allocated);
            timeline::Set(pres_num, timeline::StorageOwners, storage.persistent);
            timeline::Set(pres_num, timeline::StorageActive, storage.active);
            timeline::Set(pres_num, timeline::StoragePreSyncNs, storage.presync_ns);
            timeline::Set(pres_num, timeline::StorageAliasNs, storage.copy_ns);
            timeline::Set(pres_num, timeline::StorageVersionsNs, storage.versions_ns);
            timeline::Set(pres_num, timeline::StorageVersionWrites, storage.version_writes);
            timeline::Set(pres_num, timeline::StorageUntrackedWrites, storage.untracked_writes);
            timeline::Set(pres_num, timeline::SnapshotCommitNs, rt.snapshot);
            timeline::Set(pres_num, timeline::ColdPipelineNs, pipe_ns_acc);
            timeline::Set(pres_num, timeline::MissingPipelineDraws, missing_pipeline_draws + flushed.missing);
        }
        preparing.Finish();
        cpu_trace::Span recording(cpu_trace::Work::Record);
        const auto t = recorder_->RenderFrameParallel(
            frame.passes, frame.draws, 4, nullptr, /*present_wsi=*/!is_flush, &frame.resources,
            &frame.computes, &frame.copies, &frame.inline_data, &occ_frame);
        const uint64_t t_pres_done = platform::NowNs();
        recording.Finish();
        if (is_flush) {
            const auto stats = recorder_->GetTexUploadStats();
            flushed_work_.Record(t.submit_serial, t.ok);
            flushed_work_.draws += n_draws;
            flushed_work_.passes += n_passes;
            flushed_work_.macros += st.macro_calls;
            flushed_work_.computes += n_computes;
            flushed_work_.uploads += stats.uploads;
            flushed_work_.evictions += stats.evictions;
            flushed_work_.reuploads += stats.reuploads;
            flushed_work_.failures += stats.image_failures;
            flushed_work_.unsupported += stats.unsupported;
            flushed_work_.missing += missing_pipeline_draws;
            flushed_work_.elapsed_ns += t_pres_done - tvb0;
            // RenderFrameParallel waited synchronously on cur_fslot's fence when present_wsi==false;
            // drain GPU->CPU readbacks now so guest RAM has real Vulkan results before signaling sems!
            for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
                if (submitted_syncpts[sp] > slot_gpu_syncpt_[cur_fslot][sp]) {
                    slot_gpu_syncpt_[cur_fslot][sp] = submitted_syncpts[sp];
                }
            }
            DrainSlotReadbacks(cur_fslot, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
            if (!frame.sems.empty()) {
                for (const auto& s : frame.sems) {
                    WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
                }
                frame.sems.clear();
            }
            recorder_->BeginFrameSlot(cur_fslot, cur_ubo_slot);
            prepare_parser(false);
            static uint32_t s_flush_logs = 0;
            if (++s_flush_logs <= 16u) {
                platform::Log("gpu: offscreen readback flush #%u passes=%zu draws=%zu comps=%zu copies=%zu sp=[%u,%u,%u] (%.2f ms)",
                              s_flush_logs, n_passes, n_draws, n_computes, frame.copies.size(),
                              submitted_syncpts[1], submitted_syncpts[2], submitted_syncpts[3],
                              static_cast<double>(t_pres_done - tvb0) / 1e6);
            }
            return;
        }
        timeline::Set(pres_num, timeline::SubmitSerial, t.submit_serial);
        timeline::Set(pres_num, timeline::BlitSourceSerial, t.blit_source_serial);
        // Only credit a blit-only VI request if the exact surface was written
        // by an intervening successful submission. Repeats stay empty.
        if (flushed.Produced(t.blit_source_serial, t.submit_serial, t.ok))
            timeline::Set(pres_num, timeline::Empty, 0);
        if (capture) {
            recorder_->SetFrameProbes(nullptr);
            // The diagnostic readback fenced this submission. Texture history shares its
            // transfer buffer, so send the exact pre-overlay framebuffer first.
            const bool ok = capture->ok && t.ok &&
                capture->stream.SaveOutput(recorder_->ReadbackRgbaPtr(), recorder_->ReadbackFormat(), capture->probes) &&
                recorder_->CaptureTextures(capture->stream, is_mseq_capture ? &mseq_capture_.captured_tex_keys : nullptr) &&
                capture->stream.SaveStage1(frame.stage1_capture) && capture->stream.Finish();
            if (!ok) platform::Log("mframe: canceled or incomplete capture");
            if (!is_mseq_capture) {
                dbg_state_->DeliverMframe(capture_request, ok, capture->stream.TakeChunks());
            } else {
                mseq_capture_.ok &= ok;
                mseq_capture_.frames_hash = gpu::MseqMixFrameHash(
                    mseq_capture_.frames_hash, pres_num,
                    static_cast<uint32_t>(capture->passes.size()),
                    static_cast<uint32_t>(frame.draws.size()));
                ++mseq_capture_.captured_frames;
#ifdef MARIACHII_HOST_BUILD
                auto fchunks = capture->stream.TakeChunks();
                for (auto& c : fchunks) mseq_capture_.host_chunks.push_back(std::move(c));
#endif
                if (!mseq_capture_.ok || mseq_capture_.captured_frames >= mseq_capture_.total_frames) {
                    if (mseq_capture_.ok) {
                        gpu::MseqFooter mftr{};
                        mftr.magic_end = gpu::kMseqFooterMagic;
                        mftr.frame_count = mseq_capture_.total_frames;
                        mftr.frames_hash = mseq_capture_.frames_hash;
#ifndef MARIACHII_HOST_BUILD
                        mseq_capture_.ok = gpu::DebugControlState::SendCaptureChunk(
                            dbg_state_, capture_request, reinterpret_cast<const uint8_t*>(&mftr), sizeof(mftr));
#else
                        std::vector<uint8_t> fb(sizeof(mftr));
                        std::memcpy(fb.data(), &mftr, sizeof(mftr));
                        mseq_capture_.host_chunks.push_back(std::move(fb));
#endif
                    }
                    platform::Log("mseq: finished %u/%u frames ok=%d",
                                  mseq_capture_.captured_frames, mseq_capture_.total_frames,
                                  mseq_capture_.ok ? 1 : 0);
                    dbg_state_->DeliverMframe(capture_request, mseq_capture_.ok,
                                              std::move(mseq_capture_.host_chunks));
                    mseq_capture_.Clear();
                }
            }
        }
        uint64_t overlap_ns = 0;
        if (overlap) {
            pthread_mutex_lock(&gpu_mtx_);
            frame_phase_ = FramePhase::Retiring;
            while (parse_busy_) pthread_cond_wait(&render_cv_, &gpu_mtx_);
            const uint64_t tail = parallel_parse_end_ns_ > t_pres_done ? parallel_parse_end_ns_ - t_pres_done : 0;
            if (parallel_parse_ns_ > tail) {
                overlap_ns = parallel_parse_ns_ - tail;
                overlap_ns_ += overlap_ns;
                ++overlap_frames_;
            }
            pthread_mutex_unlock(&gpu_mtx_);
            recorder_->TrimIdleUboChunks();
        }
        timeline::Set(pres_num, timeline::RecordEnd, t_pres_done);
        timeline::Set(pres_num, timeline::OverlapNs, overlap_ns);
        const auto upload_counts = recorder_->GetTexUploadStats();
        timeline::Set(pres_num, timeline::Uploads, upload_counts.uploads + flushed.uploads);
        timeline::Set(pres_num, timeline::Evictions, upload_counts.evictions + flushed.evictions);
        timeline::Set(pres_num, timeline::Reuploads, upload_counts.reuploads + flushed.reuploads);
        timeline::Set(pres_num, timeline::ImageFailures, upload_counts.image_failures + flushed.failures);
        timeline::Set(pres_num, timeline::UnsupportedTextures, upload_counts.unsupported + flushed.unsupported);
        const uint64_t shader_compile_ns = recorder_->CollectCompileTime();
        timeline::Set(pres_num, timeline::ShaderCompileNs, shader_compile_ns);
        if (pres_num % 300 == 0 || prof_this_frame) {
            platform::Log("gpu_thread: overlap eligible=%u active=%u total=%.3f ms",
                          overlap_windows_, overlap_frames_, static_cast<double>(overlap_ns_) / 1e6);
            overlap_ns_ = overlap_frames_ = overlap_windows_ = 0;
        }
        last_gpu_rec_ms_ = t.cpu_record_ms;
        last_gpu_wait_ms_ = t.cpu_submit_wait_ms + static_cast<double>(resolve_fence_wait_ns) / 1e6;
        last_gpu_busy_ms_ = t.gpu_busy_ms;
        last_acq_ms_ = t.acquire_ms;
        last_pres_ms_ = t.present_ms;
        if (!is_flush && n_draws >= 256u) {
            recorder_->NoteFrameCpuProdMs(st.parse_ms + last_vb_ms_ + last_tex_ms_ + last_gpu_rec_ms_,
                                          last_gpu_busy_ms_);
        } else if (!is_flush && n_draws < 128u) {
            recorder_->NoteFrameCpuProdMs(0.0, 0.0);
        }
        const uint32_t submitted_slot = static_cast<uint32_t>((pres_num - 1u) & 1u);
        slot_timing_seq_[submitted_slot] = pres_num;
        const uint32_t smode_sub = ActiveSyncMode();
        const bool sub_has_any_ssbo = (smode_sub == 0u) && recorder_->HasPendingSsboReadbacks(submitted_slot);
        size_t sub_pending_sems = 0u;
        pthread_mutex_lock(&gpu_mtx_);
        sub_pending_sems = slot_pending_sems_[submitted_slot].size();
        for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
            if (submitted_syncpts[sp] > slot_gpu_syncpt_[submitted_slot][sp]) {
                slot_gpu_syncpt_[submitted_slot][sp] = submitted_syncpts[sp];
                const uint8_t pm = frame.sp_prod_mask[sp];
                if (slot_has_dma_rb_[submitted_slot] ||
                    (pm & gpu::kProdDmaReadback) != 0u ||
                    (smode_sub == 0u && (pm & gpu::kProdOccQuery) != 0u) ||
                    (smode_sub == 1u && (pm & gpu::kProdCpuReadSsbo) != 0u) ||
                    (sub_has_any_ssbo && (pm & (gpu::kProdGpuSsboWrite | gpu::kProdCpuReadSsbo)) != 0u)) {
                    slot_rb_sp_mask_[submitted_slot] |= (1u << sp);
                }
            }
        }
        pthread_mutex_unlock(&gpu_mtx_);
        if (t.ok && recorder_->IsSlotFenceSubmitted(submitted_slot)) {
            slot_cpu_rb_woken_[submitted_slot].store(false, std::memory_order_release);
            NotifyFenceWatch(submitted_slot, recorder_->SlotFenceGen(submitted_slot));
        }
        timeline::Set(pres_num, timeline::SlotSemaphores, sub_pending_sems);
        timeline::Set(pres_num, timeline::SlotReadbacks, recorder_->HasPendingSsboReadbacks(submitted_slot));
        timeline::Set(pres_num, timeline::SlotQueries, recorder_->HasPendingOccQueries(submitted_slot));
        timeline::Set(pres_num, timeline::SlotDma, slot_has_dma_rb_[submitted_slot]);
        const uint64_t tsl0 = platform::NowNs();
        recorder_->BeginFrameSlot(next_fslot, next_ubo_slot);
        const double fence_ms = prof_this_frame ? (static_cast<double>(platform::NowNs() - tsl0) / 1e6) : 0.0;
        DrainSlotReadbacks(next_fslot, prof_this_frame, fence_ms, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
        last_slot_ms_ = static_cast<double>(platform::NowNs() - tsl0) / 1e6;
#ifndef MARIACHII_PUBLIC_BUILD
        {
            bool aff_changed = false;
            if (hot::GlobalHotConfig().CommitAtFrameBoundary(pres_num, &aff_changed)) {
                const auto& hc = hot::GlobalHotConfig().Active();
                if (dbg_state_ != nullptr) {
                    dbg_state_->flag_sync_mode.store(hc.sync_mode, std::memory_order_release);
                    dbg_state_->flag_vtx_static.store(hc.vtx_static, std::memory_order_release);
                    dbg_state_->flag_hle_dp_skip.store(hc.hle_dp_skip, std::memory_order_release);
                    dbg_state_->flag_async_present.store(hc.async_present, std::memory_order_release);
                }
            }
            hot::GlobalHotLoader().CommitPendingAtFrameBoundary(pres_num);
            if (aff_changed || hot::GlobalHotConfig().ConsumeAffinityDirty()) {
                if (kern_ != nullptr) {
                    (void)kern_->ReapplyLiveGuestAffinities();
                }
                hot::GlobalHotConfig().RecordAffinityApplied();
            }
            if (dbg_state_ != nullptr) {
                const uint32_t jit_scope = dbg_state_->req_jit_invalidate.exchange(0u, std::memory_order_acq_rel);
                if (jit_scope != 0u) {
                    if (jit_ != nullptr) {
                        const size_t freed = jit_->InvalidateCache(jit_scope);
                        hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, jit_->JitEpoch(), freed);
                    } else {
                        hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, 0ull, 0ull);
                    }
                }
                const uint64_t sh_va = dbg_state_->req_shader_invalidate_va.exchange(0ull, std::memory_order_acq_rel);
                if (sh_va != 0ull) {
                    uint32_t evicted = 0u;
                    if (recorder_ != nullptr) {
                        evicted = recorder_->InvalidateShaderByVa(sh_va);
                    }
                    if (preflight_ != nullptr) {
                        std::memset(preflight_->pipelines, 0, sizeof(preflight_->pipelines));
                    }
                    hot::GlobalHotConfig().RecordShaderInvalidate(sh_va, evicted);
                }
            }
        }
#endif
        FrameStatsExtra fextra{};
        fextra.overlap_eligible = overlap;
        fextra.overlap_active = (overlap_ns > 0ull);
        fextra.overlap_ms = static_cast<double>(overlap_ns) / 1e6;
        fextra.tex_uploads = upload_counts.uploads;
        fextra.tex_reuploads = upload_counts.reuploads;
        {
            const auto pso_stats_frame_end = shader::GetGlobalPsoCompileStats();
            const uint64_t compiled_now =
                (pso_stats_frame_end.gfx_monolithic_n - pso_stats_frame_start.gfx_monolithic_n) +
                (pso_stats_frame_end.gpl_link_n - pso_stats_frame_start.gpl_link_n) +
                (pso_stats_frame_end.cs_aco_n - pso_stats_frame_start.cs_aco_n) +
                (pso_stats_frame_end.mesh_aco_n - pso_stats_frame_start.mesh_aco_n);
            fextra.pso_compiles = static_cast<uint32_t>(compiled_now);
        }
        fextra.pso_compile_ms = static_cast<double>(pipe_ns_acc + shader_compile_ns) / 1e6;
        finalize_frame_metrics(t_pres_done, fextra);
        if (!overlap) prepare_parser(false);
        return;
    } else {
        for (uint32_t s = 0u; s < 2u; ++s) {
            if (slot_has_dma_rb_[s] || HasSlotPendingSems(s)) {
                if (recorder_ != nullptr) recorder_->CompleteSlotFence(s);
                DrainSlotReadbacks(s, false, 0.0, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
            }
        }
        if (!frame.sems.empty()) {
            for (const auto& s : frame.sems) {
                WriteGpuSemaphoreImmediate(s.gpu_va, s.payload, s.long_report);
            }
            frame.sems.clear();
        }
        if (!is_flush) {
            pthread_mutex_lock(&gpu_mtx_);
            if (gpu_present_snapped_ < gpu_present_done_ + 1u) {
                gpu_present_snapped_ = gpu_present_done_ + 1u;
                timeline::Set(pres_num, timeline::Snapshot, platform::NowNs());
                pthread_cond_broadcast(&gpu_done_cv_);
            }
            pthread_mutex_unlock(&gpu_mtx_);
            WaitForVsyncTickCb(pace_vsync_tick, this);
            const uint64_t t_emp = platform::NowNs();
            PresentDoneCb(pres_num, t_emp, 0.0, this);
            finalize_frame_metrics(t_emp, FrameStatsExtra{});
        }
    }
    const uint32_t next_fslot = is_flush ? (recorder_->CurrentSlot() & 1u) : static_cast<uint32_t>(pres_num & 1u);
    const uint32_t empty_cur_ubo = recorder_->CurrentUboSlot();
    const uint32_t empty_next_ubo = is_flush ? empty_cur_ubo
                                             : ((empty_cur_ubo + 1u) % gpu::ParallelRecorder::kUboSlots);
    recorder_->BeginFrameSlot(next_fslot, empty_next_ubo);
#ifndef MARIACHII_PUBLIC_BUILD
    {
        bool aff_changed = false;
        if (hot::GlobalHotConfig().CommitAtFrameBoundary(pres_num, &aff_changed)) {
            const auto& hc = hot::GlobalHotConfig().Active();
            if (dbg_state_ != nullptr) {
                dbg_state_->flag_sync_mode.store(hc.sync_mode, std::memory_order_release);
                dbg_state_->flag_vtx_static.store(hc.vtx_static, std::memory_order_release);
                dbg_state_->flag_hle_dp_skip.store(hc.hle_dp_skip, std::memory_order_release);
                dbg_state_->flag_async_present.store(hc.async_present, std::memory_order_release);
            }
        }
        hot::GlobalHotLoader().CommitPendingAtFrameBoundary(pres_num);
        if (aff_changed || hot::GlobalHotConfig().ConsumeAffinityDirty()) {
            if (kern_ != nullptr) {
                (void)kern_->ReapplyLiveGuestAffinities();
            }
            hot::GlobalHotConfig().RecordAffinityApplied();
        }
        if (dbg_state_ != nullptr) {
            const uint32_t jit_scope = dbg_state_->req_jit_invalidate.exchange(0u, std::memory_order_acq_rel);
            if (jit_scope != 0u) {
                if (jit_ != nullptr) {
                    const size_t freed = jit_->InvalidateCache(jit_scope);
                    hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, jit_->JitEpoch(), freed);
                } else {
                    hot::GlobalHotConfig().RecordJitInvalidate(jit_scope, 0ull, 0ull);
                }
            }
            const uint64_t sh_va = dbg_state_->req_shader_invalidate_va.exchange(0ull, std::memory_order_acq_rel);
            if (sh_va != 0ull) {
                uint32_t evicted = 0u;
                if (recorder_ != nullptr) {
                    evicted = recorder_->InvalidateShaderByVa(sh_va);
                }
                if (preflight_ != nullptr) {
                    std::memset(preflight_->pipelines, 0, sizeof(preflight_->pipelines));
                }
                hot::GlobalHotConfig().RecordShaderInvalidate(sh_va, evicted);
            }
        }
    }
#endif
    for (const auto& q : frame.queries) {
        WriteGpuSemaphoreImmediate(q.guest_va, (q.span_count > 0u) ? 1u : 0u, q.long_report);
    }
    recorder_->DrainCompletedSsboReadbacksForSlot(
        recorder_->CurrentSlot() & 1u, fastmem_base_,
        [](uint64_t gva, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaMapped(gva);
        },
        this,
        [](uint64_t gva, uint64_t* out_c, uint32_t wid, void* u) -> uint64_t {
            return static_cast<IpcHle*>(u)->TranslateGpuVaSpanTS(gva, out_c, wid);
        },
        false, 0.0, GuestNowNs(), /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t sp = kGpuSyncptBase; sp < kGpuSyncptEnd; ++sp) {
        if (frame.gpu_syncpts[sp] > 0u) {
            AdvanceCompletedGpuSyncpt(sp, frame.gpu_syncpts[sp]);
        }
    }
    {
        uint64_t gwb[gpu::ParallelRecorder::kGwBloomWords]{};
        bool gwb_all = false;
        uint64_t gwb_min = 0, gwb_max = 0;
        static std::vector<std::pair<uint64_t, uint64_t>> s_gwr;
        recorder_->CopyGpuWrittenFilter(gwb, &gwb_all, &gwb_min, &gwb_max, s_gwr);
        stage1_->SetGpuWrittenFilter(gwb, gwb_all, gwb_min, gwb_max, s_gwr.data(), s_gwr.size());
    }
    stage1_->BeginFrame(empty_next_ubo);
}

} // namespace mariachii::kernel
