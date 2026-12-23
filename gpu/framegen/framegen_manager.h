// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/framegen/adaptive_scheduler.h"
#include "gpu/framegen/lsfg4_engine.h"
#include "gpu/framegen/mihawkgen_engine.h"
#include "gpu/vk_context.h"
#include "ui/config.h"

#include <atomic>
#include <cstdint>
#include <memory>
#include <pthread.h>
#include <string>

namespace mariachii::ui {
class PerfOverlay;
}

namespace mariachii::gpu {

// Coordinates Adaptive Frame Generation (MihawkGen built-in neural network OR user-provided
// LSFG 4 runtime DLL) on top of ParallelRecorder's WSI presentation path.
//
// Invariants:
// - When mode == FrameGenMode::Off, allocates zero GPU images/pipelines and stays 100% passthrough.
// - Never breaks native 60 FPS pacing when Off; smoothly adapts target FPS to connected display
//   (e.g., capping 120 FPS target to 60 Hz on a 60 Hz display while still lifting 30/45 FPS -> 60 FPS).
// - Follow-up adaptive slots execute asynchronously on a dedicated pacing worker so Stage 1/2
//   recording of the next Switch 2 frame overlaps without stalling.
class FrameGenManager {
public:
    static constexpr uint32_t kHistoryCount = 6u;
    static constexpr uint32_t kSynthSlots = 2u; // 0 = slot0 (PresentThread / fused), 1 = follow-up worker
    static constexpr uint32_t kFusedSlots = 2u; // Matches ParallelRecorder::kFramesInFlight
    static constexpr uint32_t kMaxSwapSemaphores = VkContext::kMaxSwapchainImages;

    FrameGenManager() = default;
    ~FrameGenManager() { Shutdown(); }

    FrameGenManager(const FrameGenManager&) = delete;
    FrameGenManager& operator=(const FrameGenManager&) = delete;

    struct InitParams {
        VkContext* ctx = nullptr;
        ui::FrameGenMode mode = ui::FrameGenMode::MihawkGen;
        uint32_t target_fps = 120u;
        bool vsync_enabled = true;
        uint32_t width = 1920u;
        uint32_t height = 1080u;
        std::string data_root = "/data/mariachii";
        std::string mihawkgen_weights_override; // optional (tests)
        std::string lsfg4_dll_override;         // optional (tests)
        float lsfg4_flow_scale = 0.375f;
    };

    // State handed from gpu_thread (TryRecordFusedSlot0) -> PresentThreadLoop (PresentFusedSlot0)
    // when Slot 0 capture + FrameGen + WSI blit are fused directly into primary_cb_ (1 vkQueueSubmit).
    struct FusedSlot0Plan {
        bool active = false;
        uint32_t swap_idx = UINT32_MAX;
        uint32_t hist_slot = UINT32_MAX;
        uint32_t prev_hist_slot = UINT32_MAX;
        VkSemaphore acq_sem = VK_NULL_HANDLE;  // primary_cb_ submit waits on this
        VkSemaphore pres_sem = VK_NULL_HANDLE; // primary_cb_ submit signals this; QueuePresent waits on this
        AdaptiveFrameGenScheduler::SchedulePlan plan{};
        bool can_interp = false;
        uint64_t fused_seq = 0u;
        ui::PerfOverlay* overlay = nullptr;
        uint32_t overlay_slot = 0u;
        uint32_t wsi_w = 1920u;
        uint32_t wsi_h = 1080u;
    };

    bool Init(const InitParams& params, std::string* out_error = nullptr);
    void Shutdown();

    bool IsEnabled() const { return active_mode_ != ui::FrameGenMode::Off && initialized_; }
    ui::FrameGenMode ActiveMode() const { return active_mode_; }
    ui::FrameGenMode RequestedMode() const { return requested_mode_; }
    const std::string& StatusMessage() const { return status_msg_; }
    uint32_t TargetFps() const { return scheduler_.GetConfig().target_fps; }
    uint32_t EffectiveTargetMilliHz() const { return scheduler_.EffectiveTargetMilliHz(); }
    bool WantsHighRefreshOutput() const { return IsEnabled() && scheduler_.WantsHighRefreshOutput(); }

    // Reports the latest measured emulated-frame GPU busy time (ms) so adaptive FrameGen stays
    // strictly inside PS5 GPU headroom and never saturates the single RADV/AGC submission queue.
    void ReportGameGpuBusyMs(double gpu_ms) {
        if (gpu_ms < 0.0) gpu_ms = 0.0;
        if (gpu_ms > 200.0) gpu_ms = 200.0;
        last_game_gpu_us_.store(static_cast<uint32_t>(gpu_ms * 1000.0), std::memory_order_relaxed);
    }

    double LastFrameGenGpuMs() const {
        return static_cast<double>(last_fg_gpu_us_.load(std::memory_order_relaxed)) * 0.001;
    }

    AdaptiveFrameGenScheduler::Telemetry GetTelemetry() const {
        pthread_mutex_lock(&sched_mtx_);
        const auto tel = scheduler_.GetTelemetry();
        pthread_mutex_unlock(&sched_mtx_);
        return tel;
    }

    // Waits for any in-flight asynchronous follow-up adaptive slots from the previous real frame
    // to finish submission & GPU completion before reusing history / overlay buffers.
    void WaitPendingFollowups();

    // Resets temporal history (call on swapchain discontinuity, resize, or title transition).
    void ResetHistory();

    // Attempts to fuse real-frame capture + LSFG 4 analysis + Slot 0 synthesis/blit + PerfOverlay
    // directly into `primary_cb_` using a non-blocking AcquireNextImageKHR(timeout=0), eliminating
    // the separate Slot-0 vkQueueSubmit on PS5_Mesa. Returns true if fused (caller waits on
    // `out_plan.acq_sem`, signals `out_plan.pres_sem`, and calls PresentFusedSlot0 on
    // PresentThreadLoop — or AbortFusedSlot0 if primary_cb_ submit fails). Returns false to fall
    // back cleanly to RecordCaptureRealFrame() + PresentCapturedFrame().
    bool TryRecordFusedSlot0(VkCommandBuffer primary_cb, VkImage src_rt, VkImageLayout src_layout,
                             uint32_t src_w, uint32_t src_h, bool flip_v, uint32_t frame_slot,
                             ui::PerfOverlay* overlay, uint32_t overlay_slot,
                             uint32_t wsi_w, uint32_t wsi_h, FusedSlot0Plan& out_plan);

    // Presents a previously fused Slot 0 via QueuePresentKHR (ZERO extra vkQueueSubmit!) and
    // schedules follow-up slots 1..N-1 on WorkerLoop if no newer real frame has already fused.
    bool PresentFusedSlot0(const FusedSlot0Plan& plan, uint64_t pres_seq,
                           uint64_t& out_done_ns, double& out_pres_ms);

    // Releases the swapchain image and clears bookkeeping if primary_cb_ fails before PresentFusedSlot0.
    void AbortFusedSlot0(const FusedSlot0Plan& plan);

    // Decoupled FrameGen capture (runs on gpu_thread inside primary_cb_ with ZERO WSI acquire or
    // present stalls): copies `src_rt` -> `history[out_hist_slot]` and returns the Vulkan binary
    // semaphore (`out_ready_sem`) that `QueueSubmit(primary_cb_)` must signal so PresentThreadLoop
    // can run FrameGen & WSI presentation asynchronously at the exact paced VSync tick.
    bool RecordCaptureRealFrame(VkCommandBuffer primary_cb, VkImage src_rt, VkImageLayout src_layout,
                                uint32_t src_w, uint32_t src_h, bool flip_v,
                                uint32_t& out_hist_slot, VkSemaphore& out_ready_sem);

    // Decoupled FrameGen real-time presentation (runs on PresentThreadLoop right after
    // `present_pace_fn_` wakes at the exact 60 Hz display tick):
    //  1. Cancels stale follow-up slots from the prior real frame (guarantees monotonic order).
    //  2. Acquires a free WSI swapchain image (zero images held in present_queue_).
    //  3. Measures the true paced real-frame cadence via AdaptiveFrameGenScheduler::OnRealFrame.
    //  4. Runs LSFG 4 analysis (if active) + Slot 0 synthesis/blit + PerfOverlay, waits on
    //     `ready_sem` + acquire semaphore, submits, presents Slot 0, and dispatches Slots 1..N-1.
    bool PresentCapturedFrame(uint32_t hist_slot, VkSemaphore ready_sem, uint64_t pres_seq,
                              ui::PerfOverlay* overlay, uint32_t overlay_slot,
                              uint32_t wsi_w, uint32_t wsi_h,
                              uint64_t& out_done_ns, double& out_pres_ms);

    // Cancels any unsubmitted future follow-up slots immediately so incoming real frames never stall.
    void CancelPendingFollowups(bool wait_gpu_fence);

    // Direct offscreen synthesis helper for headless Vulkan validation tests (no swapchain needed).
    // Expects `prev_srv` and `curr_srv` in SHADER_READ_ONLY_OPTIMAL and `out_uav` in GENERAL.
    bool RecordOffscreenSynthesize(VkCommandBuffer cmd, uint32_t slot_idx,
                                   VkImageView prev_srv, VkImageView curr_srv,
                                   float t, VkImageView out_uav, bool analyze_lsfg4 = true);

#ifndef MARIACHII_PUBLIC_BUILD
    // Dev-build Layer 1C swapchain acquire/release balance telemetry (0 symbols in public builds).
    int32_t DevOutstandingSwapAcquires() const {
        return dev_outstanding_swap_acquires_.load(std::memory_order_acquire);
    }
    uint32_t DevAcquiredSwapMask() const {
        return dev_acquired_mask_.load(std::memory_order_acquire);
    }
    uint32_t DevSwapInvariantViolations() const {
        return dev_swap_invariant_violations_.load(std::memory_order_relaxed);
    }
#endif

private:
    struct Image {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory memory = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
    };

    bool CreateImage(Image& img, uint32_t w, uint32_t h, VkImageUsageFlags usage);
    void DestroyImage(Image& img);
    bool IsFenceSignaled(VkFence fence) const;
    void HarvestSlot0Query(uint32_t qslot);
    void HarvestFollowupQuery();
#if defined(MARIACHII_LINUX_TITLE) && !defined(MARIACHII_PUBLIC_BUILD)
    void LogDiag(uint64_t now_ns);
#endif
    uint32_t ComputeEffectiveMaxGenerated(double source_dt_ms) const;
    void DrainReadySemaphore(VkSemaphore ready_sem);
    void ReleaseAcquiredSwapchainImage(uint32_t swap_idx, VkSemaphore acq_sem, VkSemaphore pres_sem);
#ifndef MARIACHII_PUBLIC_BUILD
    void DevNoteSwapchainAcquire(uint32_t swap_idx, const char* site);
    void DevNoteSwapchainRelease(uint32_t swap_idx, const char* site, bool explicit_release);
    void DevCheckSwapchainBalanceOnShutdown();
#endif
    uint32_t PickFreeHistorySlot() const;
    void EnsureWorkerStarted();
    void StopWorker();
    static void* WorkerEntry(void* arg);
    void WorkerLoop();
    void ExecuteFollowupBatch();

    VkContext* ctx_ = nullptr;
    ui::FrameGenMode requested_mode_ = ui::FrameGenMode::Off;
    ui::FrameGenMode active_mode_ = ui::FrameGenMode::Off;
    std::string status_msg_;

    uint32_t width_ = 0;
    uint32_t height_ = 0;
    bool initialized_ = false;
    bool has_presented_prev_ = false;
    uint32_t capture_cursor_ = 0u;
    uint32_t presented_prev_idx_ = 0u;
    uint32_t lsfg4_analyzed_streak_ = 0u;

    AdaptiveFrameGenScheduler scheduler_{};
    std::unique_ptr<MihawkGenEngine> mihawkgen_;
    std::unique_ptr<Lsfg4Engine> lsfg4_;

    Image history_[kHistoryCount]{};
    VkSemaphore history_ready_sems_[kHistoryCount]{};
    Image gen_out_[kSynthSlots]{};

    // Dedicated Slot-0 command submission & WSI present sync objects (owned by PresentThreadLoop)
    VkCommandPool slot0_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer slot0_cb_ = VK_NULL_HANDLE;
    VkFence slot0_fence_ = VK_NULL_HANDLE;
    VkSemaphore slot0_acq_sem_ = VK_NULL_HANDLE;
    VkSemaphore slot0_pres_sems_[kMaxSwapSemaphores]{};
    bool slot0_fence_submitted_ = false;

    // Dedicated fused Slot-0 sync objects (owned by gpu_thread / PresentThreadLoop)
    VkSemaphore fused_acq_sems_[kFusedSlots]{};
    VkSemaphore fused_pres_sems_[kMaxSwapSemaphores]{};
    std::atomic<uint32_t> fused_pending_presents_{0u};
    std::atomic<uint32_t> decoupled_pending_presents_{0u};
    std::atomic<uint32_t> queued_slots_{0u}; // bit per history slot captured but not presented yet
    std::atomic<uint64_t> fused_gen_seq_{0u};

    // Lightweight 8-query GPU timestamp pool:
    //   [0..1] fused primary_cb_[0], [2..3] fused primary_cb_[1],
    //   [4..5] decoupled slot0_cb_,  [6..7] follow-up followup_cb_.
    // Each pair has strict 1-to-1 ownership with its command buffer fence.
    static constexpr uint32_t kSlot0QueryCount = 3u;
    VkQueryPool fg_query_pool_ = VK_NULL_HANDLE;
    bool slot0_query_pending_[kSlot0QueryCount]{};
    bool slot0_query_had_synth_[kSlot0QueryCount]{};
    bool followup_query_pending_ = false;
    double ema_slot0_gpu_ms_ = 0.0;
    double ema_synth_gpu_ms_ = 0.0;
    std::atomic<uint32_t> last_game_gpu_us_{0u};
    std::atomic<uint32_t> last_fg_gpu_us_{0u};
    std::atomic<uint32_t> consecutive_gpu_busy_drops_{0u};

    // Dedicated follow-up command submission & WSI present sync objects (owned by WorkerLoop)
    VkCommandPool followup_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer followup_cb_ = VK_NULL_HANDLE;
    VkFence followup_fence_ = VK_NULL_HANDLE;
    VkSemaphore followup_acq_sem_ = VK_NULL_HANDLE;
    VkSemaphore followup_pres_sems_[kMaxSwapSemaphores]{};
    bool followup_fence_submitted_ = false;
    std::atomic<uint32_t> followup_prev_idx_{UINT32_MAX};
    std::atomic<uint32_t> followup_curr_idx_{UINT32_MAX};

    // Pending follow-up batch handed from PresentCapturedFrame / PresentFusedSlot0 -> WorkerLoop
    struct FollowupBatch {
        AdaptiveFrameGenScheduler::SchedulePlan plan{};
        uint32_t prev_idx = 0u;
        uint32_t curr_idx = 0u;
        uint32_t fg_slot = 1u;
    };
    FollowupBatch pending_batch_{};
    uint64_t batch_anchor_ns_ = 0u;
    ui::PerfOverlay* pending_overlay_ = nullptr;
    uint32_t pending_overlay_slot_ = 0u;
    uint32_t pending_wsi_w_ = 1920u;
    uint32_t pending_wsi_h_ = 1080u;

    mutable pthread_mutex_t sched_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_t worker_thread_{};
    pthread_mutex_t mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t work_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t done_cv_ = PTHREAD_COND_INITIALIZER;
    std::atomic<bool> cancel_batch_{false};
    bool worker_running_ = false;
    bool worker_stop_ = false;
    bool has_work_ = false;
#ifndef MARIACHII_PUBLIC_BUILD
    std::atomic<int32_t> dev_outstanding_swap_acquires_{0};
    std::atomic<uint32_t> dev_acquired_mask_{0u};
    std::atomic<uint32_t> dev_swap_invariant_violations_{0u};
#endif
};

} // namespace mariachii::gpu
