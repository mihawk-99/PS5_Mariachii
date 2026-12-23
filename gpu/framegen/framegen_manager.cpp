// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/framegen/framegen_manager.h"

#include "kernel/frame_timeline.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "ui/perf_overlay.h"

#include <algorithm>
#if !defined(MARIACHII_PUBLIC_BUILD) && defined(MARIACHII_HOST_BUILD)
#include <cstdio>
#endif
#include <cstring>
#include <immintrin.h>

#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetaffinity(pthread_t, uint64_t);
extern "C" int scePthreadSetprio(pthread_t, int);
extern "C" int sceKernelUsleep(uint32_t);
#else
#include <unistd.h>
#endif

namespace mariachii::gpu {
namespace {

void SleepUs(uint32_t us) {
#ifndef MARIACHII_HOST_BUILD
    sceKernelUsleep(us);
#else
    ::usleep(us);
#endif
}

// A paced title records frame N+1 while frame N still waits for its vblank. Its generated frames stay
// valid until N+1 is presented, not until it is recorded: with 6 history images and 2 frames in flight
// nothing overwrites their sources, and MihawkGen follow-ups own synthesis slot 1. LSFG 4 keeps one
// shared analysis state, so it still stops at the next recorded frame.
#ifdef MARIACHII_LINUX_TITLE
constexpr bool kFollowupsUntilNextPresent = true;
#else
constexpr bool kFollowupsUntilNextPresent = false;
#endif

#if defined(MARIACHII_LINUX_TITLE) && !defined(MARIACHII_PUBLIC_BUILD)
// Why generated frames were or were not shown, logged once a second.
struct FgDiag {
    std::atomic<uint32_t> real{0}, budget0{0}, planned{0}, shown{0}, cancel{0}, busy{0}, acquire{0};
} g_diag;
#define FG_COUNT(field, n) g_diag.field.fetch_add(n, std::memory_order_relaxed)
#define FG_DIAG(eff, plan) \
    do { FG_COUNT(real, 1u); if ((eff) == 0u) FG_COUNT(budget0, 1u); FG_COUNT(planned, (plan).generated_count); LogDiag(now_ns); } while (0)
#else
#define FG_COUNT(field, n) (void)0
#define FG_DIAG(eff, plan) (void)0
#endif

void BarrierImage(VkContext* ctx, VkCommandBuffer cb, VkImage img,
                  VkImageLayout old_l, VkImageLayout new_l,
                  VkAccessFlags src_acc, VkAccessFlags dst_acc,
                  VkPipelineStageFlags src_st, VkPipelineStageFlags dst_st) {
    VkImageMemoryBarrier b{};
    b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b.srcAccessMask = src_acc;
    b.dstAccessMask = dst_acc;
    b.oldLayout = old_l;
    b.newLayout = new_l;
    b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b.image = img;
    b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    ctx->CmdPipelineBarrier(cb, src_st, dst_st, 0u, 0u, nullptr, 0u, nullptr, 1u, &b);
}

void BlitFull(VkContext* ctx, VkCommandBuffer cb,
              VkImage src, uint32_t sw, uint32_t sh, bool flip_v,
              VkImage dst, uint32_t dw, uint32_t dh) {
    VkImageBlit ib{};
    ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    ib.srcOffsets[0] = {0, flip_v ? static_cast<int32_t>(sh) : 0, 0};
    ib.srcOffsets[1] = {static_cast<int32_t>(sw), flip_v ? 0 : static_cast<int32_t>(sh), 1};
    ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
    ib.dstOffsets[0] = {0, 0, 0};
    ib.dstOffsets[1] = {static_cast<int32_t>(dw), static_cast<int32_t>(dh), 1};
    ctx->CmdBlitImage(cb, src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                      dst, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ib, VK_FILTER_LINEAR);
}

} // namespace

#ifdef MARIACHII_PUBLIC_BUILD
#define MARIACHII_FG_NOTE_ACQUIRE(idx, site) ((void)0)
#define MARIACHII_FG_NOTE_RELEASE(idx, site, explicit_rel) ((void)0)
#define MARIACHII_FG_CHECK_SHUTDOWN() ((void)0)
#else
#define MARIACHII_FG_NOTE_ACQUIRE(idx, site) DevNoteSwapchainAcquire((idx), (site))
#define MARIACHII_FG_NOTE_RELEASE(idx, site, explicit_rel) \
    DevNoteSwapchainRelease((idx), (site), (explicit_rel))
#define MARIACHII_FG_CHECK_SHUTDOWN() DevCheckSwapchainBalanceOnShutdown()

void FrameGenManager::DevNoteSwapchainAcquire(uint32_t swap_idx, const char* site) {
    const int32_t after_cnt =
        dev_outstanding_swap_acquires_.fetch_add(1, std::memory_order_acq_rel) + 1;
    if (swap_idx < 32u) {
        const uint32_t bit = 1u << swap_idx;
        const uint32_t prev_mask = dev_acquired_mask_.fetch_or(bit, std::memory_order_acq_rel);
        if ((prev_mask & bit) != 0u) {
            const uint32_t v =
                dev_swap_invariant_violations_.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (v <= 32u || (v & 1023u) == 0u) {
                platform::Log(
                    "INVARIANT [framegen]: double AcquireNextImageKHR for swap_idx=%u at %s "
                    "(outstanding=%d mask=0x%x violations=%u)",
                    swap_idx, site ? site : "?", after_cnt, prev_mask | bit, v);
            }
#ifdef MARIACHII_HOST_BUILD
            std::fprintf(stderr,
                         "INVARIANT [framegen]: double AcquireNextImageKHR for swap_idx=%u at %s "
                         "(outstanding=%d mask=0x%x violations=%u)\n",
                         swap_idx, site ? site : "?", after_cnt, prev_mask | bit, v);
            std::fflush(stderr);
            __builtin_trap();
#endif
        }
    }
}

void FrameGenManager::DevNoteSwapchainRelease(uint32_t swap_idx, const char* site,
                                              bool explicit_release) {
    bool unacquired = false;
    uint32_t prev_mask = 0u;
    if (swap_idx < 32u) {
        const uint32_t bit = 1u << swap_idx;
        prev_mask = dev_acquired_mask_.fetch_and(~bit, std::memory_order_acq_rel);
        unacquired = ((prev_mask & bit) == 0u);
    }
    const int32_t after_cnt =
        dev_outstanding_swap_acquires_.fetch_sub(1, std::memory_order_acq_rel) - 1;
    if (unacquired || after_cnt < 0) {
        const uint32_t v =
            dev_swap_invariant_violations_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        const char* op = explicit_release ? "ReleaseAcquiredSwapchainImage" : "QueuePresentKHR";
        if (v <= 32u || (v & 1023u) == 0u) {
            platform::Log(
                "INVARIANT [framegen]: %s on unacquired/underflow swap_idx=%u at %s "
                "(unacquired=%d outstanding=%d prev_mask=0x%x violations=%u)",
                op, swap_idx, site ? site : "?", unacquired ? 1 : 0, after_cnt, prev_mask, v);
        }
#ifdef MARIACHII_HOST_BUILD
        std::fprintf(stderr,
                     "INVARIANT [framegen]: %s on unacquired/underflow swap_idx=%u at %s "
                     "(unacquired=%d outstanding=%d prev_mask=0x%x violations=%u)\n",
                     op, swap_idx, site ? site : "?", unacquired ? 1 : 0, after_cnt, prev_mask, v);
        std::fflush(stderr);
        __builtin_trap();
#endif
    }
}

void FrameGenManager::DevCheckSwapchainBalanceOnShutdown() {
    const int32_t leaked = dev_outstanding_swap_acquires_.exchange(0, std::memory_order_acq_rel);
    const uint32_t leaked_mask = dev_acquired_mask_.exchange(0u, std::memory_order_acq_rel);
    if (leaked != 0 || leaked_mask != 0u) {
        const uint32_t v =
            dev_swap_invariant_violations_.fetch_add(1u, std::memory_order_relaxed) + 1u;
        platform::Log(
            "INVARIANT [framegen]: Shutdown() exited with unbalanced swapchain acquires! "
            "outstanding=%d mask=0x%x violations=%u",
            leaked, leaked_mask, v);
#ifdef MARIACHII_HOST_BUILD
        std::fprintf(stderr,
                     "INVARIANT [framegen]: Shutdown() exited with unbalanced swapchain acquires! "
                     "outstanding=%d mask=0x%x violations=%u\n",
                     leaked, leaked_mask, v);
        std::fflush(stderr);
        __builtin_trap();
#endif
    }
}
#endif // MARIACHII_PUBLIC_BUILD

bool FrameGenManager::CreateImage(Image& img, uint32_t w, uint32_t h, VkImageUsageFlags usage) {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &img.image) != VK_SUCCESS) return false;

    VkMemoryRequirements mr{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img.image, &mr);
    const uint32_t mt = ctx_->FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        DestroyImage(img);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        ctx_->BindImageMemory(ctx_->device, img.image, img.memory, 0) != VK_SUCCESS) {
        DestroyImage(img);
        return false;
    }
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &img.view) != VK_SUCCESS) {
        DestroyImage(img);
        return false;
    }
    img.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    return true;
}

void FrameGenManager::DestroyImage(Image& img) {
    if (!ctx_ || !ctx_->device) {
        img = {};
        return;
    }
    if (img.view) ctx_->DestroyImageView(ctx_->device, img.view, nullptr);
    if (img.image) ctx_->DestroyImage(ctx_->device, img.image, nullptr);
    if (img.memory) ctx_->FreeMemory(ctx_->device, img.memory, nullptr);
    img = {};
}

bool FrameGenManager::Init(const InitParams& params, std::string* out_error) {
    Shutdown();
    requested_mode_ = params.mode;
    ctx_ = params.ctx;
    width_ = params.width ? params.width : 1920u;
    height_ = params.height ? params.height : 1080u;

    // Zero-overhead passthrough when Frame Generation is disabled.
    if (params.mode == ui::FrameGenMode::Off || !ctx_ || !ctx_->device) {
        active_mode_ = ui::FrameGenMode::Off;
        status_msg_ = "Off";
        AdaptiveFrameGenScheduler::Config scfg{};
        scfg.enabled = false;
        scfg.target_fps = params.target_fps;
        scfg.display_refresh_mhz = ctx_ ? ctx_->display_max_refresh_mhz : 60000u;
        scheduler_.Configure(scfg);
        initialized_ = true;
        return true;
    }

    // Configure adaptive scheduler against the connected display's real maximum refresh rate.
    AdaptiveFrameGenScheduler::Config scfg{};
    scfg.enabled = true;
    scfg.target_fps = params.target_fps;
    scfg.display_refresh_mhz = (ctx_->display_max_refresh_mhz > 0u)
                                   ? ctx_->display_max_refresh_mhz
                                   : ctx_->swapchain_refresh_mhz;
    scfg.cap_to_display = params.vsync_enabled;
    // Cap at 3 generated frames per real pair (up to 4 total presents, e.g. 30 -> 120 FPS)
    // so queued flips never exhaust a 5-image FIFO swapchain.
    scfg.max_generated_per_pair = 3u;
    scfg.lock_integer_ratio = kFollowupsUntilNextPresent && params.mode == ui::FrameGenMode::MihawkGen;
    scheduler_.Configure(scfg);

    // Initialize requested backend.
    std::string backend_err;
    if (params.mode == ui::FrameGenMode::Lsfg4) {
        lsfg4_ = std::make_unique<Lsfg4Engine>();
        bool ok = false;
        if (!params.lsfg4_dll_override.empty()) {
            ok = lsfg4_->InitFromDll(ctx_, width_, height_, params.lsfg4_dll_override,
                                     params.lsfg4_flow_scale, &backend_err);
        } else {
            const Lsfg4Inspection insp = InspectLsfg4Directory(params.data_root);
            if (insp.IsReady()) {
                ok = lsfg4_->InitFromDll(ctx_, width_, height_, insp.resolved_path,
                                         params.lsfg4_flow_scale, &backend_err);
            } else {
                backend_err = insp.detail;
            }
        }
        if (ok) {
            active_mode_ = ui::FrameGenMode::Lsfg4;
            status_msg_ = "LSFG 4";
        } else {
            lsfg4_.reset();
            platform::Log("framegen: LSFG 4 unavailable (%s); staying passthrough (copy Lossless.dll to %s)",
                          backend_err.c_str(), DefaultLsfg4DllPath(params.data_root).c_str());
            active_mode_ = ui::FrameGenMode::Off;
            status_msg_ = backend_err;
            if (out_error) *out_error = backend_err;
            initialized_ = false;
            return false;
        }
    } else if (params.mode == ui::FrameGenMode::MihawkGen) {
        mihawkgen_ = std::make_unique<MihawkGenEngine>();
        const char* ov = params.mihawkgen_weights_override.empty()
                             ? nullptr
                             : params.mihawkgen_weights_override.c_str();
        if (mihawkgen_->InitWithDefaultWeights(ctx_, width_, height_, kSynthSlots, ov, &backend_err)) {
            active_mode_ = ui::FrameGenMode::MihawkGen;
            status_msg_ = "MihawkGen";
        } else {
            mihawkgen_.reset();
            platform::Log("framegen: MihawkGen init failed (%s)", backend_err.c_str());
            active_mode_ = ui::FrameGenMode::Off;
            status_msg_ = backend_err;
            if (out_error) *out_error = backend_err;
            initialized_ = false;
            return false;
        }
    }

    // Allocate history ring images + ready semaphores, plus 2 synthesis output images
    // (slot 0 for PresentThreadLoop, slot 1 for follow-up worker).
    const VkImageUsageFlags hist_usage =
        VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    const VkImageUsageFlags gen_usage =
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
    VkDevice d = ctx_->device;
    VkSemaphoreCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    for (uint32_t i = 0; i < kHistoryCount; ++i) {
        if (!CreateImage(history_[i], width_, height_, hist_usage) ||
            ctx_->CreateSemaphore(d, &sci, nullptr, &history_ready_sems_[i]) != VK_SUCCESS) {
            if (out_error) *out_error = "framegen: failed to allocate history images/semaphores";
            Shutdown();
            return false;
        }
    }
    for (uint32_t i = 0; i < kSynthSlots; ++i) {
        if (!CreateImage(gen_out_[i], width_, height_, gen_usage)) {
            if (out_error) *out_error = "framegen: failed to allocate synthesis output images";
            Shutdown();
            return false;
        }
    }

    // Allocate dedicated Slot-0 (PresentThreadLoop) AND follow-up (WorkerLoop) pools, CBs, fences, sems.
    VkCommandPoolCreateInfo cp_ci{};
    cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cp_ci.queueFamilyIndex = ctx_->graphics_queue_family;
    VkFenceCreateInfo fci{};
    fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    fci.flags = VK_FENCE_CREATE_SIGNALED_BIT;

    auto init_channel = [&](VkCommandPool& pool, VkCommandBuffer& cb, VkFence& fence,
                            VkSemaphore& acq_sem, VkSemaphore (&pres_sems)[kMaxSwapSemaphores]) -> bool {
        if (ctx_->CreateCommandPool(d, &cp_ci, nullptr, &pool) != VK_SUCCESS) return false;
        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.commandPool = pool;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1u;
        if (ctx_->AllocateCommandBuffers(d, &cb_ai, &cb) != VK_SUCCESS) return false;
        if (ctx_->CreateFence(d, &fci, nullptr, &fence) != VK_SUCCESS) return false;
        if (ctx_->CreateSemaphore(d, &sci, nullptr, &acq_sem) != VK_SUCCESS) return false;
        for (uint32_t i = 0; i < kMaxSwapSemaphores; ++i) {
            if (ctx_->CreateSemaphore(d, &sci, nullptr, &pres_sems[i]) != VK_SUCCESS) return false;
        }
        return true;
    };
    if (!init_channel(slot0_pool_, slot0_cb_, slot0_fence_, slot0_acq_sem_, slot0_pres_sems_) ||
        !init_channel(followup_pool_, followup_cb_, followup_fence_, followup_acq_sem_, followup_pres_sems_)) {
        if (out_error) *out_error = "framegen: failed to initialize presentation sync channels";
        Shutdown();
        return false;
    }

    // Allocate fused Slot-0 acquire/present semaphores (used when Slot 0 fuses into primary_cb_).
    for (uint32_t i = 0; i < kFusedSlots; ++i) {
        if (ctx_->CreateSemaphore(d, &sci, nullptr, &fused_acq_sems_[i]) != VK_SUCCESS) {
            if (out_error) *out_error = "framegen: failed to allocate fused acquire semaphores";
            Shutdown();
            return false;
        }
    }
    for (uint32_t i = 0; i < kMaxSwapSemaphores; ++i) {
        if (ctx_->CreateSemaphore(d, &sci, nullptr, &fused_pres_sems_[i]) != VK_SUCCESS) {
            if (out_error) *out_error = "framegen: failed to allocate fused present semaphores";
            Shutdown();
            return false;
        }
    }

    // Lightweight 8-query GPU timestamp pool (optional; falls back to default cost estimates).
    if (ctx_->CreateQueryPool && ctx_->DestroyQueryPool && ctx_->CmdResetQueryPool &&
        ctx_->CmdWriteTimestamp && ctx_->GetQueryPoolResults && ctx_->timestamp_period_ns > 0.0f) {
        VkQueryPoolCreateInfo qpci{};
        qpci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 8u;
        if (ctx_->CreateQueryPool(d, &qpci, nullptr, &fg_query_pool_) != VK_SUCCESS) {
            fg_query_pool_ = VK_NULL_HANDLE;
        }
    }

    // Configure PS5 120 Hz flip rate if active target > 60 Hz and connected display supports 120 Hz.
    if (ctx_->has_swapchain) {
        ctx_->SetHighRefreshOutput(scheduler_.WantsHighRefreshOutput());
    }

    initialized_ = true;
    platform::Log("framegen: Adaptive %s enabled | target=%u FPS | effective=%.2f Hz | display_max=%.2f Hz",
                  status_msg_.c_str(), params.target_fps,
                  static_cast<double>(scheduler_.EffectiveTargetMilliHz()) * 0.001,
                  static_cast<double>(scfg.display_refresh_mhz) * 0.001);
    return true;
}

void FrameGenManager::Shutdown() {
    StopWorker();
    if (ctx_ && ctx_->device) {
        if (slot0_fence_submitted_ && slot0_fence_) {
            ctx_->WaitFence(slot0_fence_);
            slot0_fence_submitted_ = false;
        }
        if (followup_fence_submitted_ && followup_fence_) {
            ctx_->WaitFence(followup_fence_);
            followup_fence_submitted_ = false;
        }
        followup_prev_idx_.store(UINT32_MAX, std::memory_order_release);
        followup_curr_idx_.store(UINT32_MAX, std::memory_order_release);
        if (ctx_->has_swapchain) {
            ctx_->SetHighRefreshOutput(false); // Always restore 60 Hz flip rate when leaving gameplay
        }
        VkDevice d = ctx_->device;
        if (fg_query_pool_ && ctx_->DestroyQueryPool) {
            ctx_->DestroyQueryPool(d, fg_query_pool_, nullptr);
            fg_query_pool_ = VK_NULL_HANDLE;
        }
        for (auto& s : fused_acq_sems_) {
            if (s) ctx_->DestroySemaphore(d, s, nullptr);
            s = VK_NULL_HANDLE;
        }
        for (auto& s : fused_pres_sems_) {
            if (s) ctx_->DestroySemaphore(d, s, nullptr);
            s = VK_NULL_HANDLE;
        }
        auto destroy_channel = [&](VkCommandPool& pool, VkCommandBuffer& cb, VkFence& fence,
                                   VkSemaphore& acq_sem, VkSemaphore (&pres_sems)[kMaxSwapSemaphores]) {
            for (auto& s : pres_sems) {
                if (s) ctx_->DestroySemaphore(d, s, nullptr);
                s = VK_NULL_HANDLE;
            }
            if (acq_sem) {
                ctx_->DestroySemaphore(d, acq_sem, nullptr);
                acq_sem = VK_NULL_HANDLE;
            }
            if (fence) {
                ctx_->DestroyFence(d, fence, nullptr);
                fence = VK_NULL_HANDLE;
            }
            if (pool) {
                ctx_->DestroyCommandPool(d, pool, nullptr);
                pool = VK_NULL_HANDLE;
                cb = VK_NULL_HANDLE;
            }
        };
        destroy_channel(slot0_pool_, slot0_cb_, slot0_fence_, slot0_acq_sem_, slot0_pres_sems_);
        destroy_channel(followup_pool_, followup_cb_, followup_fence_, followup_acq_sem_, followup_pres_sems_);
        for (auto& s : history_ready_sems_) {
            if (s) ctx_->DestroySemaphore(d, s, nullptr);
            s = VK_NULL_HANDLE;
        }
        for (auto& im : history_) DestroyImage(im);
        for (auto& im : gen_out_) DestroyImage(im);
    }
    if (mihawkgen_) mihawkgen_->Shutdown();
    if (lsfg4_) lsfg4_->Shutdown();
    mihawkgen_.reset();
    lsfg4_.reset();
    active_mode_ = ui::FrameGenMode::Off;
    requested_mode_ = ui::FrameGenMode::Off;
    has_presented_prev_ = false;
    capture_cursor_ = 0u;
    presented_prev_idx_ = 0u;
    lsfg4_analyzed_streak_ = 0u;
    for (uint32_t i = 0; i < kSlot0QueryCount; ++i) {
        slot0_query_pending_[i] = false;
        slot0_query_had_synth_[i] = false;
    }
    followup_query_pending_ = false;
    ema_slot0_gpu_ms_ = 0.0;
    ema_synth_gpu_ms_ = 0.0;
    last_game_gpu_us_.store(0u, std::memory_order_relaxed);
    last_fg_gpu_us_.store(0u, std::memory_order_relaxed);
    consecutive_gpu_busy_drops_.store(0u, std::memory_order_relaxed);
    fused_pending_presents_.store(0u, std::memory_order_relaxed);
    decoupled_pending_presents_.store(0u, std::memory_order_relaxed);
    queued_slots_.store(0u, std::memory_order_relaxed);
    fused_gen_seq_.store(0u, std::memory_order_relaxed);
    MARIACHII_FG_CHECK_SHUTDOWN();
    initialized_ = false;
    ctx_ = nullptr;
}

void FrameGenManager::ResetHistory() {
    WaitPendingFollowups();
    if (slot0_fence_submitted_ && slot0_fence_ && ctx_) {
        ctx_->WaitFence(slot0_fence_);
        slot0_fence_submitted_ = false;
    }
    pthread_mutex_lock(&mtx_);
    fused_gen_seq_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_mutex_unlock(&mtx_);
    pthread_mutex_lock(&sched_mtx_);
    scheduler_.Reset();
    ema_slot0_gpu_ms_ = 0.0;
    ema_synth_gpu_ms_ = 0.0;
    pthread_mutex_unlock(&sched_mtx_);
    has_presented_prev_ = false;
    lsfg4_analyzed_streak_ = 0u;
    for (uint32_t i = 0; i < kSlot0QueryCount; ++i) {
        slot0_query_pending_[i] = false;
        slot0_query_had_synth_[i] = false;
    }
    followup_query_pending_ = false;
    consecutive_gpu_busy_drops_.store(0u, std::memory_order_relaxed);
    last_fg_gpu_us_.store(0u, std::memory_order_relaxed);
    if (lsfg4_) lsfg4_->ResetHistory();
}

bool FrameGenManager::IsFenceSignaled(VkFence fence) const {
    if (!ctx_ || !ctx_->device || fence == VK_NULL_HANDLE) return true;
    if (ctx_->GetFenceStatus) {
        return ctx_->GetFenceStatus(ctx_->device, fence) == VK_SUCCESS;
    }
    if (ctx_->WaitForFences) {
        return ctx_->WaitForFences(ctx_->device, 1u, &fence, VK_TRUE, 0ull) == VK_SUCCESS;
    }
    return true;
}

void FrameGenManager::HarvestSlot0Query(uint32_t qslot) {
    qslot %= kSlot0QueryCount;
    if (!slot0_query_pending_[qslot] || !ctx_ || !fg_query_pool_ || !ctx_->GetQueryPoolResults) {
        slot0_query_pending_[qslot] = false;
        return;
    }
    uint64_t ts[2]{};
    const VkResult rc = ctx_->GetQueryPoolResults(
        ctx_->device, fg_query_pool_, qslot * 2u, 2u, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);
    slot0_query_pending_[qslot] = false;
    if (rc != VK_SUCCESS || ts[1] <= ts[0]) return;
    const double ms =
        static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns) * 1e-6;
    if (ms < 0.01 || ms > 50.0) return;

    const bool had_synth = slot0_query_had_synth_[qslot];
    pthread_mutex_lock(&sched_mtx_);
    ema_slot0_gpu_ms_ = (ema_slot0_gpu_ms_ > 0.0) ? (ema_slot0_gpu_ms_ * 0.8 + ms * 0.2) : ms;
    if (had_synth && active_mode_ == ui::FrameGenMode::MihawkGen) {
        ema_synth_gpu_ms_ = (ema_synth_gpu_ms_ > 0.0) ? (ema_synth_gpu_ms_ * 0.8 + ms * 0.2) : ms;
    }
    const double report_ms = ema_slot0_gpu_ms_;
    pthread_mutex_unlock(&sched_mtx_);
    last_fg_gpu_us_.store(static_cast<uint32_t>(report_ms * 1000.0), std::memory_order_relaxed);
}

void FrameGenManager::HarvestFollowupQuery() {
    if (!followup_query_pending_ || !ctx_ || !fg_query_pool_ || !ctx_->GetQueryPoolResults) {
        followup_query_pending_ = false;
        return;
    }
    uint64_t ts[2]{};
    const VkResult rc = ctx_->GetQueryPoolResults(
        ctx_->device, fg_query_pool_, 6u, 2u, sizeof(ts), ts, sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT);
    followup_query_pending_ = false;
    if (rc != VK_SUCCESS || ts[1] <= ts[0]) return;
    const double ms =
        static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns) * 1e-6;
    if (ms < 0.01 || ms > 50.0) return;

    pthread_mutex_lock(&sched_mtx_);
    ema_synth_gpu_ms_ = (ema_synth_gpu_ms_ > 0.0) ? (ema_synth_gpu_ms_ * 0.8 + ms * 0.2) : ms;
    const double report_ms = (ema_slot0_gpu_ms_ > 0.0) ? ema_slot0_gpu_ms_ : ema_synth_gpu_ms_;
    pthread_mutex_unlock(&sched_mtx_);
    last_fg_gpu_us_.store(static_cast<uint32_t>(report_ms * 1000.0), std::memory_order_relaxed);
}

#if defined(MARIACHII_LINUX_TITLE) && !defined(MARIACHII_PUBLIC_BUILD)
void FrameGenManager::LogDiag(uint64_t now_ns) {
    static uint64_t last = 0;
    if (now_ns - last < 1'000'000'000ull) return;
    last = now_ns;
    platform::Log("fg_diag: real=%u budget0=%u planned=%u shown=%u | drop cancel=%u busy=%u acquire=%u | game=%.2f synth=%.2f slot0=%.2f ms src=%.2f ms",
                  g_diag.real.exchange(0u), g_diag.budget0.exchange(0u), g_diag.planned.exchange(0u),
                  g_diag.shown.exchange(0u), g_diag.cancel.exchange(0u), g_diag.busy.exchange(0u),
                  g_diag.acquire.exchange(0u), last_game_gpu_us_.load(std::memory_order_relaxed) * 0.001,
                  ema_synth_gpu_ms_, ema_slot0_gpu_ms_, scheduler_.SmoothedSourceDtMs());
}
#endif

uint32_t FrameGenManager::ComputeEffectiveMaxGenerated(double source_dt_ms) const {
    const uint32_t cfg_max = scheduler_.GetConfig().max_generated_per_pair;
    if (cfg_max == 0u) return 0u;

    const double game_gpu_ms =
        static_cast<double>(last_game_gpu_us_.load(std::memory_order_relaxed)) * 0.001;
    const uint32_t drops = consecutive_gpu_busy_drops_.load(std::memory_order_relaxed);
    const double frame_ms = (source_dt_ms >= 8.0 && source_dt_ms <= 100.0) ? source_dt_ms : 16.6667;

    // Hard safety ceilings: never starve the single RADV/AGC graphics queue on heavy GPU titles
    // or escalate into a 30 FPS -> 3x generated-frame positive-feedback spiral.
    if (game_gpu_ms >= 22.0) return 0u;
    if (game_gpu_ms >= 14.5 && frame_ms < 24.0) return 0u;
    if (drops >= 3u && game_gpu_ms >= 7.0) return 0u;

    uint32_t cap = cfg_max;
    if (game_gpu_ms >= 9.0) {
        cap = std::min(cap, 1u);
    } else if (game_gpu_ms >= 6.5) {
        cap = std::min(cap, 2u);
    }
    if (drops >= 1u) {
        cap = std::min(cap, 1u);
    }

    const double default_synth = (active_mode_ == ui::FrameGenMode::Lsfg4) ? 1.0 : 2.5;
    const double synth_ms = (ema_synth_gpu_ms_ > 0.05) ? ema_synth_gpu_ms_ : default_synth;
    double analyze_ms = 0.0;
    if (active_mode_ == ui::FrameGenMode::Lsfg4) {
        const double est =
            (ema_slot0_gpu_ms_ > 0.1) ? std::max(0.5, ema_slot0_gpu_ms_ - synth_ms) : 2.2;
        analyze_ms = std::clamp(est, 0.5, 10.0);
    }

    const double headroom_ms = frame_ms * 0.82 - game_gpu_ms - analyze_ms;
    if (headroom_ms < synth_ms) return 0u;
    const uint32_t fit = static_cast<uint32_t>(headroom_ms / synth_ms);
    return std::min(cap, fit);
}

void FrameGenManager::EnsureWorkerStarted() {
    if (worker_running_) return;
    pthread_mutex_lock(&mtx_);
    if (!worker_running_) {
        worker_stop_ = false;
        has_work_ = false;
        if (pthread_create(&worker_thread_, nullptr, WorkerEntry, this) == 0) {
            worker_running_ = true;
        }
    }
    pthread_mutex_unlock(&mtx_);
}

void FrameGenManager::StopWorker() {
    if (!worker_running_) return;
    cancel_batch_.store(true, std::memory_order_release);
    pthread_mutex_lock(&mtx_);
    worker_stop_ = true;
    pthread_cond_broadcast(&work_cv_);
    pthread_mutex_unlock(&mtx_);
    pthread_join(worker_thread_, nullptr);
    pthread_mutex_lock(&mtx_);
    worker_running_ = false;
    has_work_ = false;
    pthread_cond_broadcast(&done_cv_);
    pthread_mutex_unlock(&mtx_);
}

void FrameGenManager::CancelPendingFollowups(bool wait_gpu_fence) {
    cancel_batch_.store(true, std::memory_order_release);
    if (worker_running_) {
        pthread_mutex_lock(&mtx_);
        while (has_work_) {
            pthread_cond_wait(&done_cv_, &mtx_);
        }
        pthread_mutex_unlock(&mtx_);
    }
    if (wait_gpu_fence && followup_fence_submitted_ && followup_fence_ && ctx_) {
        ctx_->WaitFence(followup_fence_);
        HarvestFollowupQuery();
        followup_fence_submitted_ = false;
        followup_prev_idx_.store(UINT32_MAX, std::memory_order_release);
        followup_curr_idx_.store(UINT32_MAX, std::memory_order_release);
    }
}

void FrameGenManager::WaitPendingFollowups() {
    CancelPendingFollowups(true);
}

void* FrameGenManager::WorkerEntry(void* arg) {
    static_cast<FrameGenManager*>(arg)->WorkerLoop();
    return nullptr;
}

void FrameGenManager::WorkerLoop() {
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), 1ull << 5);
    (void)scePthreadSetprio(pthread_self(), 356);
#endif
    for (;;) {
        pthread_mutex_lock(&mtx_);
        while (!worker_stop_ && !has_work_) {
            pthread_cond_wait(&work_cv_, &mtx_);
        }
        if (worker_stop_ && !has_work_) {
            pthread_mutex_unlock(&mtx_);
            break;
        }
        pthread_mutex_unlock(&mtx_);

        ExecuteFollowupBatch();

        pthread_mutex_lock(&mtx_);
        has_work_ = false;
        if (!followup_fence_submitted_) {
            followup_prev_idx_.store(UINT32_MAX, std::memory_order_release);
            followup_curr_idx_.store(UINT32_MAX, std::memory_order_release);
        }
        pthread_cond_broadcast(&done_cv_);
        pthread_mutex_unlock(&mtx_);
    }
}

void FrameGenManager::DrainReadySemaphore(VkSemaphore ready_sem) {
    if (!ctx_ || ready_sem == VK_NULL_HANDLE) return;
    VkPipelineStageFlags stage = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = 1u;
    si.pWaitSemaphores = &ready_sem;
    si.pWaitDstStageMask = &stage;
    ctx_->LockQueue();
    (void)ctx_->QueueSubmit(ctx_->graphics_queue, 1u, &si, VK_NULL_HANDLE);
    ctx_->UnlockQueue();
}

void FrameGenManager::ReleaseAcquiredSwapchainImage(uint32_t swap_idx, VkSemaphore acq_sem,
                                                    VkSemaphore pres_sem) {
    if (!ctx_ || !ctx_->has_swapchain || swap_idx >= ctx_->swapchain_image_count) return;
    MARIACHII_FG_NOTE_RELEASE(swap_idx, "ReleaseAcquiredSwapchainImage", true);
    VkPipelineStageFlags wait_stage =
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    if (ctx_->ReleaseSwapchainImagesEXT != nullptr) {
        ctx_->LockQueue();
        VkResult drain_res = VK_SUCCESS;
        if (acq_sem != VK_NULL_HANDLE) {
            VkSubmitInfo drain_si{};
            drain_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            drain_si.waitSemaphoreCount = 1u;
            drain_si.pWaitSemaphores = &acq_sem;
            drain_si.pWaitDstStageMask = &wait_stage;
            drain_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1u, &drain_si, VK_NULL_HANDLE);
            ctx_->WaitDevice();
        }
        if (drain_res == VK_SUCCESS) {
            VkReleaseSwapchainImagesInfoEXT rel{};
            rel.sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_EXT;
            rel.swapchain = ctx_->swapchain;
            rel.imageIndexCount = 1u;
            rel.pImageIndices = &swap_idx;
            (void)ctx_->ReleaseSwapchainImagesEXT(ctx_->device, &rel);
        }
        ctx_->UnlockQueue();
        return;
    }

    VkSubmitInfo rel_si{};
    rel_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    rel_si.waitSemaphoreCount = (acq_sem != VK_NULL_HANDLE) ? 1u : 0u;
    rel_si.pWaitSemaphores = (acq_sem != VK_NULL_HANDLE) ? &acq_sem : nullptr;
    rel_si.pWaitDstStageMask = (acq_sem != VK_NULL_HANDLE) ? &wait_stage : nullptr;
    rel_si.signalSemaphoreCount = (pres_sem != VK_NULL_HANDLE) ? 1u : 0u;
    rel_si.pSignalSemaphores = (pres_sem != VK_NULL_HANDLE) ? &pres_sem : nullptr;
    ctx_->LockQueue();
    if (ctx_->QueueSubmit(ctx_->graphics_queue, 1u, &rel_si, VK_NULL_HANDLE) == VK_SUCCESS) {
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = (pres_sem != VK_NULL_HANDLE) ? 1u : 0u;
        pi.pWaitSemaphores = (pres_sem != VK_NULL_HANDLE) ? &pres_sem : nullptr;
        pi.swapchainCount = 1u;
        pi.pSwapchains = &ctx_->swapchain;
        pi.pImageIndices = &swap_idx;
        (void)ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
    }
    ctx_->UnlockQueue();
}

uint32_t FrameGenManager::PickFreeHistorySlot() const {
    const uint32_t fu_prev = followup_prev_idx_.load(std::memory_order_acquire);
    const uint32_t fu_curr = followup_curr_idx_.load(std::memory_order_acquire);
    const uint32_t prev_disp = has_presented_prev_ ? presented_prev_idx_ : UINT32_MAX;
    // A slot still queued for present owns a signaled ready semaphore. Capturing into it signals that
    // semaphore twice, and the second present then waits forever. Give up a follow-up's source first.
    const uint32_t queued = queued_slots_.load(std::memory_order_acquire);
    uint32_t fallback = capture_cursor_ % kHistoryCount;
    bool have_fallback = false;
    for (uint32_t attempt = 0u; attempt < kHistoryCount; ++attempt) {
        const uint32_t cand = (capture_cursor_ + attempt) % kHistoryCount;
        if ((queued & (1u << cand)) != 0u) continue;
        if (cand != fu_prev && cand != fu_curr && cand != prev_disp) {
            return cand;
        }
        if (!have_fallback) {
            fallback = cand;
            have_fallback = true;
        }
    }
    return fallback;
}

bool FrameGenManager::TryRecordFusedSlot0(VkCommandBuffer primary_cb, VkImage src_rt,
                                          VkImageLayout src_layout, uint32_t src_w, uint32_t src_h,
                                          bool flip_v, uint32_t frame_slot,
                                          ui::PerfOverlay* overlay, uint32_t overlay_slot,
                                          uint32_t wsi_w, uint32_t wsi_h, FusedSlot0Plan& out_plan) {
    out_plan = {};
    if (!IsEnabled() || !ctx_ || !ctx_->has_swapchain || !primary_cb || !src_rt) return false;
    // Stay on the decoupled path while any earlier decoupled frame is still queued on
    // PresentThreadLoop so history indices and Slot-0 presentation order stay strictly FIFO.
    if (decoupled_pending_presents_.load(std::memory_order_acquire) != 0u) return false;
    if (slot0_fence_submitted_) {
        if (!IsFenceSignaled(slot0_fence_)) return false;
        HarvestSlot0Query(2u);
        slot0_fence_submitted_ = false;
    }

    const uint32_t fslot = frame_slot % kFusedSlots;
    if (!fused_acq_sems_[fslot]) return false;

    // Advance fused_gen_seq_ under mtx_ BEFORE canceling follow-ups so a concurrently executing
    // PresentFusedSlot0 from an older real frame cannot wake WorkerLoop after Cancel returns.
    pthread_mutex_lock(&mtx_);
    const uint64_t my_seq = fused_gen_seq_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
    pthread_mutex_unlock(&mtx_);
    const bool keep_followups = kFollowupsUntilNextPresent && active_mode_ == ui::FrameGenMode::MihawkGen;
    if (!keep_followups) CancelPendingFollowups(false);

    // Non-blocking check on follow-up GPU work across ALL modes (both LSFG 4 and MihawkGen):
    // never stall gpu_thread on followup_fence_, and never overwrite history slots or synthesize
    // while a previous follow-up command buffer is still executing on the GPU.
    bool followup_busy = false;
    // With kept follow-ups the worker owns the fence while its batch may still run.
    if (!keep_followups && followup_fence_submitted_) {
        if (IsFenceSignaled(followup_fence_)) {
            HarvestFollowupQuery();
            followup_fence_submitted_ = false;
            followup_prev_idx_.store(UINT32_MAX, std::memory_order_release);
            followup_curr_idx_.store(UINT32_MAX, std::memory_order_release);
            consecutive_gpu_busy_drops_.store(0u, std::memory_order_relaxed);
        } else {
            followup_busy = true;
            consecutive_gpu_busy_drops_.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    const uint32_t curr_idx = PickFreeHistorySlot();
    if (!history_[curr_idx].image) return false;

    // Non-blocking WSI acquire (timeout=0): if all swapchain images are currently busy, return
    // false immediately so ParallelRecorder falls back cleanly to RecordCaptureRealFrame without
    // stalling gpu_thread or leaking an image.
    uint32_t swap_idx = 0u;
    ctx_->LockQueue(); // the follow-up worker may acquire or present now
    const VkResult acq = ctx_->AcquireNextImageKHR(
        ctx_->device, ctx_->swapchain, 0ull, fused_acq_sems_[fslot], VK_NULL_HANDLE, &swap_idx);
    ctx_->UnlockQueue();
    if ((acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) || swap_idx >= ctx_->swapchain_image_count) {
        return false;
    }
    MARIACHII_FG_NOTE_ACQUIRE(swap_idx, "TryRecordFusedSlot0");

    // Caller has already waited primary fence_[frame_slot], so query pair [fslot*2 .. +1] is safe.
    HarvestSlot0Query(fslot);
    capture_cursor_ = (curr_idx + 1u) % kHistoryCount;

    const uint32_t prev_idx = has_presented_prev_ ? presented_prev_idx_ : curr_idx;
    Image& cur_h = history_[curr_idx];
    Image& prev_h = history_[prev_idx];
    Image& out_im = gen_out_[0];
    VkImage wsi_img = ctx_->swapchain_images[swap_idx];
    VkImageView wsi_view = ctx_->swapchain_views[swap_idx];

    // 1. Capture finished Switch 2 render target -> history_[curr_idx] inside primary_cb_.
    BarrierImage(ctx_, primary_cb, src_rt, src_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    BarrierImage(ctx_, primary_cb, cur_h.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BlitFull(ctx_, primary_cb, src_rt, src_w, src_h, flip_v, cur_h.image, width_, height_);

    BarrierImage(ctx_, primary_cb, src_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    BarrierImage(ctx_, primary_cb, cur_h.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);

    // 2. GPU-headroom-aware adaptive schedule.
    const uint64_t now_ns = platform::NowNs();
    pthread_mutex_lock(&sched_mtx_);
    const uint32_t eff_max_gen =
        followup_busy ? 0u : ComputeEffectiveMaxGenerated(scheduler_.SmoothedSourceDtMs());
    const auto plan = scheduler_.OnRealFrame(now_ns, eff_max_gen);
    FG_DIAG(eff_max_gen, plan);
    const auto tel = scheduler_.GetTelemetry();
    pthread_mutex_unlock(&sched_mtx_);

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (overlay) {
        overlay->SetFrameGenStatus(active_mode_, tel.source_fps, tel.output_fps, TargetFps());
    }
#else
    (void)tel;
#endif

    // 3. LSFG 4 optical flow analysis (skipped when busy or GPU headroom caps max_gen == 0).
    const bool run_lsfg4_analyze =
        (active_mode_ == ui::FrameGenMode::Lsfg4) && lsfg4_ && lsfg4_->IsReady() &&
        !followup_busy && (eff_max_gen > 0u);
    if (active_mode_ == ui::FrameGenMode::Lsfg4) {
        if (run_lsfg4_analyze) {
            ++lsfg4_analyzed_streak_;
        } else {
            lsfg4_analyzed_streak_ = 0u;
        }
    }
    const bool can_interp =
        has_presented_prev_ && (prev_idx != curr_idx) && !followup_busy &&
        (active_mode_ != ui::FrameGenMode::Lsfg4 || lsfg4_analyzed_streak_ >= 2u);
    const bool emit_gen0 = can_interp && plan.slot_count > 0u &&
                           plan.slots[0].kind == AdaptiveFrameGenScheduler::SlotKind::Generated;
    const bool emit_prev0 = can_interp && plan.slot_count > 0u &&
                            plan.slots[0].kind == AdaptiveFrameGenScheduler::SlotKind::PassthroughPrev;

    const bool measure_fg = (fg_query_pool_ != VK_NULL_HANDLE) && (run_lsfg4_analyze || emit_gen0);
    const uint32_t qbase = fslot * 2u;
    if (measure_fg) {
        ctx_->CmdResetQueryPool(primary_cb, fg_query_pool_, qbase, 2u);
        ctx_->CmdWriteTimestamp(primary_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, qbase);
    }

    if (run_lsfg4_analyze) {
        lsfg4_->RecordAnalyzeFrame(primary_cb, cur_h.view);
    }

    VkImage blit_src = cur_h.image;
    if (emit_gen0) {
        BarrierImage(ctx_, primary_cb, out_im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        out_im.layout = VK_IMAGE_LAYOUT_GENERAL;
        if (active_mode_ == ui::FrameGenMode::MihawkGen && mihawkgen_) {
            mihawkgen_->RecordGenerate(primary_cb, 0u, prev_h.view, cur_h.view,
                                       plan.slots[0].t, out_im.view);
        } else if (active_mode_ == ui::FrameGenMode::Lsfg4 && lsfg4_) {
            lsfg4_->RecordSynthesize(primary_cb, plan.slots[0].t, out_im.view);
        }
        BarrierImage(ctx_, primary_cb, out_im.image, VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        out_im.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blit_src = out_im.image;
    } else {
        blit_src = emit_prev0 ? prev_h.image : cur_h.image;
        BarrierImage(ctx_, primary_cb, blit_src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
    }

    if (measure_fg) {
        ctx_->CmdWriteTimestamp(primary_cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, qbase + 1u);
        slot0_query_pending_[fslot] = true;
        slot0_query_had_synth_[fslot] = emit_gen0;
    }

    // 4. Blit Slot 0 + PerfOverlay directly to WSI swapchain image inside primary_cb_.
    BarrierImage(ctx_, primary_cb, wsi_img, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BlitFull(ctx_, primary_cb, blit_src, width_, height_, false, wsi_img, wsi_w, wsi_h);

    if (blit_src == cur_h.image || blit_src == prev_h.image) {
        BarrierImage(ctx_, primary_cb, blit_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (overlay && overlay->IsVisible() && wsi_view != VK_NULL_HANDLE) {
        BarrierImage(ctx_, primary_cb, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        overlay->Render(primary_cb, wsi_view, wsi_w, wsi_h, overlay_slot);
        BarrierImage(ctx_, primary_cb, wsi_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0u,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else
#endif
    {
        (void)wsi_view;
        (void)overlay;
        (void)overlay_slot;
        BarrierImage(ctx_, primary_cb, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_TRANSFER_WRITE_BIT, 0u,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    presented_prev_idx_ = curr_idx;
    has_presented_prev_ = true;
    fused_pending_presents_.fetch_add(1u, std::memory_order_acq_rel);

    out_plan.active = true;
    out_plan.swap_idx = swap_idx;
    out_plan.hist_slot = curr_idx;
    out_plan.prev_hist_slot = prev_idx;
    out_plan.acq_sem = fused_acq_sems_[fslot];
    out_plan.pres_sem = fused_pres_sems_[swap_idx % kMaxSwapSemaphores];
    out_plan.plan = plan;
    out_plan.can_interp = can_interp;
    out_plan.fused_seq = my_seq;
    out_plan.overlay = overlay;
    out_plan.overlay_slot = overlay_slot;
    out_plan.wsi_w = wsi_w;
    out_plan.wsi_h = wsi_h;
    return true;
}

bool FrameGenManager::PresentFusedSlot0(const FusedSlot0Plan& plan, uint64_t pres_seq,
                                        uint64_t& out_done_ns, double& out_pres_ms) {
    out_done_ns = platform::NowNs();
    out_pres_ms = 0.0;
    if (!plan.active) return false;
    uint32_t cur_pending = fused_pending_presents_.load(std::memory_order_acquire);
    while (cur_pending > 0u &&
           !fused_pending_presents_.compare_exchange_weak(cur_pending, cur_pending - 1u,
                                                          std::memory_order_acq_rel)) {
    }
    if (!ctx_ || !ctx_->has_swapchain || plan.swap_idx >= ctx_->swapchain_image_count) {
        timeline::Set(pres_seq, timeline::PresentOk, false);
        return false;
    }

    const bool keep_followups = kFollowupsUntilNextPresent && active_mode_ == ui::FrameGenMode::MihawkGen;
    if (keep_followups) CancelPendingFollowups(false);
    const uint64_t t_qp0 = platform::NowNs();
    VkPresentInfoKHR pi{};
    pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = (plan.pres_sem != VK_NULL_HANDLE) ? 1u : 0u;
    pi.pWaitSemaphores = (plan.pres_sem != VK_NULL_HANDLE) ? &plan.pres_sem : nullptr;
    pi.swapchainCount = 1u;
    pi.pSwapchains = &ctx_->swapchain;
    pi.pImageIndices = &plan.swap_idx;

    ctx_->LockQueue();
    platform::ExpectFlip(pres_seq, plan.swap_idx);
    MARIACHII_FG_NOTE_RELEASE(plan.swap_idx, "PresentFusedSlot0:QueuePresent", false);
    const VkResult pres_rc = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
    const bool queued = (pres_rc == VK_SUCCESS || pres_rc == VK_SUBOPTIMAL_KHR);
    if (!queued) platform::CancelFlip(pres_seq, plan.swap_idx);
    ctx_->UnlockQueue();
    timeline::Set(pres_seq, timeline::PresentOk, queued);

    const uint64_t t_qp1 = platform::NowNs();
    out_done_ns = t_qp1;
    out_pres_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;

    if (queued && plan.can_interp && plan.plan.slot_count > 1u) {
        EnsureWorkerStarted();
        bool dispatched = false;
        if (worker_running_) {
            pthread_mutex_lock(&mtx_);
            // Only schedule follow-ups if no newer real frame has already fused or captured.
            if ((keep_followups || fused_gen_seq_.load(std::memory_order_acquire) == plan.fused_seq) && !has_work_) {
                pending_batch_ = FollowupBatch{plan.plan, plan.prev_hist_slot, plan.hist_slot, 1u};
                followup_prev_idx_.store(plan.prev_hist_slot, std::memory_order_release);
                followup_curr_idx_.store(plan.hist_slot, std::memory_order_release);
                batch_anchor_ns_ = t_qp1;
                pending_overlay_ = plan.overlay;
                pending_overlay_slot_ = 3u; // Dedicated UiRenderer::kOverlaySlots[3]
                pending_wsi_w_ = plan.wsi_w;
                pending_wsi_h_ = plan.wsi_h;
                cancel_batch_.store(false, std::memory_order_release);
                has_work_ = true;
                pthread_cond_signal(&work_cv_);
                dispatched = true;
            }
            pthread_mutex_unlock(&mtx_);
        }
        if (!dispatched) {
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(plan.plan.slot_count - 1u);
            pthread_mutex_unlock(&sched_mtx_);
        }
    }
    return queued;
}

void FrameGenManager::AbortFusedSlot0(const FusedSlot0Plan& plan) {
    if (!plan.active) return;
    uint32_t cur_pending = fused_pending_presents_.load(std::memory_order_acquire);
    while (cur_pending > 0u &&
           !fused_pending_presents_.compare_exchange_weak(cur_pending, cur_pending - 1u,
                                                          std::memory_order_acq_rel)) {
    }
    ReleaseAcquiredSwapchainImage(plan.swap_idx, plan.acq_sem, plan.pres_sem);
}

bool FrameGenManager::RecordCaptureRealFrame(VkCommandBuffer primary_cb, VkImage src_rt,
                                             VkImageLayout src_layout, uint32_t src_w, uint32_t src_h,
                                             bool flip_v, uint32_t& out_hist_slot,
                                             VkSemaphore& out_ready_sem) {
    out_hist_slot = UINT32_MAX;
    out_ready_sem = VK_NULL_HANDLE;
    if (!IsEnabled() || !ctx_ || !primary_cb || !src_rt) return false;

    // Invalidate any queued fused follow-ups from an earlier real frame now that a newer frame
    // has been captured, and select a history slot not pinned by any in-flight follow-up batch.
    pthread_mutex_lock(&mtx_);
    fused_gen_seq_.fetch_add(1u, std::memory_order_acq_rel);
    const uint32_t idx = PickFreeHistorySlot();
    Image& cur_h = history_[idx];
    if (!cur_h.image || !history_ready_sems_[idx]) {
        pthread_mutex_unlock(&mtx_);
        return false;
    }
    capture_cursor_ = (idx + 1u) % kHistoryCount;
    pthread_mutex_unlock(&mtx_);

    // Copy finished Switch 2 render target -> history[idx] (full overwrite via UNDEFINED ->
    // TRANSFER_DST -> SHADER_READ_ONLY so no CPU layout tracking is shared across threads).
    BarrierImage(ctx_, primary_cb, src_rt, src_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT);
    BarrierImage(ctx_, primary_cb, cur_h.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BlitFull(ctx_, primary_cb, src_rt, src_w, src_h, flip_v, cur_h.image, width_, height_);

    BarrierImage(ctx_, primary_cb, src_rt, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_READ_BIT,
                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
    BarrierImage(ctx_, primary_cb, cur_h.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT);

    decoupled_pending_presents_.fetch_add(1u, std::memory_order_acq_rel);
    queued_slots_.fetch_or(1u << idx, std::memory_order_acq_rel);
    out_hist_slot = idx;
    out_ready_sem = history_ready_sems_[idx];
    return true;
}

bool FrameGenManager::PresentCapturedFrame(uint32_t hist_slot, VkSemaphore ready_sem, uint64_t pres_seq,
                                           ui::PerfOverlay* overlay, uint32_t overlay_slot,
                                           uint32_t wsi_w, uint32_t wsi_h,
                                           uint64_t& out_done_ns, double& out_pres_ms) {
    struct DecoupledGuard {
        std::atomic<uint32_t>& counter;
        std::atomic<uint32_t>& queued;
        uint32_t slot;
        ~DecoupledGuard() {
            if (slot >= kHistoryCount) return;
            queued.fetch_and(~(1u << slot), std::memory_order_acq_rel);
            uint32_t cur = counter.load(std::memory_order_acquire);
            while (cur > 0u &&
                   !counter.compare_exchange_weak(cur, cur - 1u, std::memory_order_acq_rel)) {
            }
        }
    } dec_guard{decoupled_pending_presents_, queued_slots_, hist_slot};

    out_done_ns = platform::NowNs();
    out_pres_ms = 0.0;
    if (!IsEnabled() || !ctx_ || !ctx_->has_swapchain || hist_slot >= kHistoryCount) {
        DrainReadySemaphore(ready_sem);
        return false;
    }

    // Cancel stale unsubmitted follow-up slots immediately without blocking on followup_fence_.
    // If follow-up GPU synthesis (LSFG 4 or MihawkGen) is still in flight, stay non-blocking and
    // fall back to clean passthrough for this frame rather than stalling PresentThreadLoop.
    CancelPendingFollowups(false);
    bool followup_busy = false;
    if (followup_fence_submitted_) {
        if (IsFenceSignaled(followup_fence_)) {
            HarvestFollowupQuery();
            followup_fence_submitted_ = false;
            followup_prev_idx_.store(UINT32_MAX, std::memory_order_release);
            followup_curr_idx_.store(UINT32_MAX, std::memory_order_release);
            consecutive_gpu_busy_drops_.store(0u, std::memory_order_relaxed);
        } else {
            followup_busy = true;
            consecutive_gpu_busy_drops_.fetch_add(1u, std::memory_order_relaxed);
        }
    }

    const uint32_t curr_idx = hist_slot;
    const uint32_t prev_idx = has_presented_prev_ ? presented_prev_idx_ : curr_idx;

    if (slot0_fence_submitted_) {
        ctx_->WaitFence(slot0_fence_);
        HarvestSlot0Query(2u);
        slot0_fence_submitted_ = false;
    }

    uint32_t swap_idx = 0u;
    const VkResult acq = ctx_->AcquireNextImageKHR(
        ctx_->device, ctx_->swapchain, 50'000'000ull, slot0_acq_sem_, VK_NULL_HANDLE, &swap_idx);
    if ((acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) || swap_idx >= ctx_->swapchain_image_count) {
        DrainReadySemaphore(ready_sem);
        presented_prev_idx_ = curr_idx;
        has_presented_prev_ = true;
        lsfg4_analyzed_streak_ = 0u;
        return false;
    }
    MARIACHII_FG_NOTE_ACQUIRE(swap_idx, "PresentCapturedFrame");

    const uint64_t now_ns = platform::NowNs();
    pthread_mutex_lock(&sched_mtx_);
    const uint32_t eff_max_gen =
        followup_busy ? 0u : ComputeEffectiveMaxGenerated(scheduler_.SmoothedSourceDtMs());
    const auto plan = scheduler_.OnRealFrame(now_ns, eff_max_gen);
    FG_DIAG(eff_max_gen, plan);
    const auto tel = scheduler_.GetTelemetry();
    pthread_mutex_unlock(&sched_mtx_);

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (overlay) {
        overlay->SetFrameGenStatus(active_mode_, tel.source_fps, tel.output_fps, TargetFps());
    }
#else
    (void)tel;
#endif

    VkImage wsi_img = ctx_->swapchain_images[swap_idx];
    VkImageView wsi_view = ctx_->swapchain_views[swap_idx];
    VkSemaphore pres_sem = slot0_pres_sems_[swap_idx % kMaxSwapSemaphores];
    Image& cur_h = history_[curr_idx];
    Image& prev_h = history_[prev_idx];
    Image& out_im = gen_out_[0]; // Slot 0 exclusively owned by PresentThreadLoop

    ctx_->ResetCommandPool(ctx_->device, slot0_pool_, 0u);
    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    if (ctx_->BeginCommandBuffer(slot0_cb_, &bi) != VK_SUCCESS) {
        ReleaseAcquiredSwapchainImage(swap_idx, slot0_acq_sem_, pres_sem);
        DrainReadySemaphore(ready_sem);
        lsfg4_analyzed_streak_ = 0u;
        return false;
    }

    // Ensure primary_cb_'s blit into history_[curr_idx] is visible to compute & transfer reads.
    VkMemoryBarrier qmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
    ctx_->CmdPipelineBarrier(slot0_cb_,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 1u, &qmb, 0u, nullptr, 0u, nullptr);

    const bool run_lsfg4_analyze =
        (active_mode_ == ui::FrameGenMode::Lsfg4) && lsfg4_ && lsfg4_->IsReady() &&
        !followup_busy && (eff_max_gen > 0u);
    if (active_mode_ == ui::FrameGenMode::Lsfg4) {
        if (run_lsfg4_analyze) {
            ++lsfg4_analyzed_streak_;
        } else {
            lsfg4_analyzed_streak_ = 0u;
        }
    }
    const bool can_interp =
        has_presented_prev_ && (prev_idx != curr_idx) && !followup_busy &&
        (active_mode_ != ui::FrameGenMode::Lsfg4 || lsfg4_analyzed_streak_ >= 2u);
    const bool emit_gen0 = can_interp && plan.slot_count > 0u &&
                           plan.slots[0].kind == AdaptiveFrameGenScheduler::SlotKind::Generated;
    const bool emit_prev0 = can_interp && plan.slot_count > 0u &&
                            plan.slots[0].kind == AdaptiveFrameGenScheduler::SlotKind::PassthroughPrev;

    const bool measure_fg = (fg_query_pool_ != VK_NULL_HANDLE) && (run_lsfg4_analyze || emit_gen0);
    if (measure_fg) {
        ctx_->CmdResetQueryPool(slot0_cb_, fg_query_pool_, 4u, 2u);
        ctx_->CmdWriteTimestamp(slot0_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, 4u);
    }

    if (run_lsfg4_analyze) {
        lsfg4_->RecordAnalyzeFrame(slot0_cb_, cur_h.view);
    }

    VkImage blit_src = cur_h.image;
    if (emit_gen0) {
        BarrierImage(ctx_, slot0_cb_, out_im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                     VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        out_im.layout = VK_IMAGE_LAYOUT_GENERAL;
        if (active_mode_ == ui::FrameGenMode::MihawkGen && mihawkgen_) {
            mihawkgen_->RecordGenerate(slot0_cb_, 0u, prev_h.view, cur_h.view,
                                       plan.slots[0].t, out_im.view);
        } else if (active_mode_ == ui::FrameGenMode::Lsfg4 && lsfg4_) {
            lsfg4_->RecordSynthesize(slot0_cb_, plan.slots[0].t, out_im.view);
        }
        BarrierImage(ctx_, slot0_cb_, out_im.image, VK_IMAGE_LAYOUT_GENERAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        out_im.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        blit_src = out_im.image;
    } else {
        blit_src = emit_prev0 ? prev_h.image : cur_h.image;
        BarrierImage(ctx_, slot0_cb_, blit_src, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_ACCESS_TRANSFER_READ_BIT,
                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT);
    }

    if (measure_fg) {
        ctx_->CmdWriteTimestamp(slot0_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, 5u);
        slot0_query_pending_[2] = true;
        slot0_query_had_synth_[2] = emit_gen0;
    }

    BarrierImage(ctx_, slot0_cb_, wsi_img, VK_IMAGE_LAYOUT_UNDEFINED,
                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                 0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                 VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    BlitFull(ctx_, slot0_cb_, blit_src, width_, height_, false, wsi_img, wsi_w, wsi_h);

    if (blit_src == cur_h.image || blit_src == prev_h.image) {
        BarrierImage(ctx_, slot0_cb_, blit_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                     VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                     VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
    }

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (overlay && overlay->IsVisible() && wsi_view != VK_NULL_HANDLE) {
        BarrierImage(ctx_, slot0_cb_, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
        overlay->Render(slot0_cb_, wsi_view, wsi_w, wsi_h, overlay_slot);
        BarrierImage(ctx_, slot0_cb_, wsi_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0u,
                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    } else
#endif
    {
        (void)wsi_view;
        (void)overlay;
        (void)overlay_slot;
        BarrierImage(ctx_, slot0_cb_, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                     VK_ACCESS_TRANSFER_WRITE_BIT, 0u,
                     VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
    }

    if (ctx_->EndCommandBuffer(slot0_cb_) != VK_SUCCESS) {
        slot0_query_pending_[2] = false;
        slot0_query_had_synth_[2] = false;
        ReleaseAcquiredSwapchainImage(swap_idx, slot0_acq_sem_, pres_sem);
        DrainReadySemaphore(ready_sem);
        lsfg4_analyzed_streak_ = 0u;
        return false;
    }

    ctx_->ResetFence(slot0_fence_);
    VkSemaphore wait_sems[2] = {slot0_acq_sem_, ready_sem};
    VkPipelineStageFlags wait_stages[2] = {
        VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
    };
    const uint32_t wait_count = (ready_sem != VK_NULL_HANDLE) ? 2u : 1u;
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = wait_count;
    si.pWaitSemaphores = wait_sems;
    si.pWaitDstStageMask = wait_stages;
    si.commandBufferCount = 1u;
    si.pCommandBuffers = &slot0_cb_;
    si.signalSemaphoreCount = 1u;
    si.pSignalSemaphores = &pres_sem;

    const uint64_t t_qp0 = platform::NowNs();
    bool queued = false;
    ctx_->LockQueue();
    const bool sub_ok = (ctx_->QueueSubmit(ctx_->graphics_queue, 1u, &si, slot0_fence_) == VK_SUCCESS);
    if (sub_ok) {
        slot0_fence_submitted_ = true;
        VkPresentInfoKHR pi{};
        pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
        pi.waitSemaphoreCount = 1u;
        pi.pWaitSemaphores = &pres_sem;
        pi.swapchainCount = 1u;
        pi.pSwapchains = &ctx_->swapchain;
        pi.pImageIndices = &swap_idx;
        platform::ExpectFlip(pres_seq, swap_idx);
        MARIACHII_FG_NOTE_RELEASE(swap_idx, "PresentCapturedFrame:QueuePresent", false);
        const VkResult pres_rc = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
        queued = (pres_rc == VK_SUCCESS || pres_rc == VK_SUBOPTIMAL_KHR);
        if (!queued) platform::CancelFlip(pres_seq, swap_idx);
    }
    ctx_->UnlockQueue();
    if (!sub_ok) {
        slot0_query_pending_[2] = false;
        slot0_query_had_synth_[2] = false;
        lsfg4_analyzed_streak_ = 0u;
        ReleaseAcquiredSwapchainImage(swap_idx, slot0_acq_sem_, pres_sem);
        DrainReadySemaphore(ready_sem);
        timeline::Set(pres_seq, timeline::PresentOk, false);
        return false;
    }
    timeline::Set(pres_seq, timeline::PresentOk, queued);

    const uint64_t t_qp1 = platform::NowNs();
    out_done_ns = t_qp1;
    out_pres_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;

    presented_prev_idx_ = curr_idx;
    has_presented_prev_ = true;

    if (queued && can_interp && plan.slot_count > 1u) {
        EnsureWorkerStarted();
        if (worker_running_) {
            pthread_mutex_lock(&mtx_);
            pending_batch_ = FollowupBatch{plan, prev_idx, curr_idx, 1u};
            followup_prev_idx_.store(prev_idx, std::memory_order_release);
            followup_curr_idx_.store(curr_idx, std::memory_order_release);
            batch_anchor_ns_ = t_qp1;
            pending_overlay_ = overlay;
            pending_overlay_slot_ = 3u; // Dedicated UiRenderer::kOverlaySlots[3]
            pending_wsi_w_ = wsi_w;
            pending_wsi_h_ = wsi_h;
            cancel_batch_.store(false, std::memory_order_release);
            has_work_ = true;
            pthread_cond_signal(&work_cv_);
            pthread_mutex_unlock(&mtx_);
        }
    }
    return queued;
}

void FrameGenManager::ExecuteFollowupBatch() {
    const FollowupBatch batch = pending_batch_;
    if (!ctx_ || !ctx_->has_swapchain || batch.plan.slot_count <= 1u) return;

    Image& prev_h = history_[batch.prev_idx];
    Image& cur_h = history_[batch.curr_idx];
    Image& out_im = gen_out_[batch.fg_slot % kSynthSlots];
    constexpr uint64_t kGpuLeadNs = 2'000'000ull; // submit ~2.0 ms ahead of target 119.88 Hz VBlank
    const uint64_t period_ns =
        batch.plan.target_period_ns ? batch.plan.target_period_ns : 8'341'675ull;

    for (uint32_t k = 1u; k < batch.plan.slot_count; ++k) {
        if (worker_stop_ || cancel_batch_.load(std::memory_order_acquire)) {
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(batch.plan.slot_count - k);
            FG_COUNT(cancel, batch.plan.slot_count - k);
            pthread_mutex_unlock(&sched_mtx_);
            break;
        }
        const auto& slot = batch.plan.slots[k];

        // Pace follow-up present FORWARD from slot 0's real present timestamp, sleeping in short
        // 250 us interruptible slices so a new real frame cancels stale slots almost instantly.
        const uint64_t target_k = batch_anchor_ns_ + static_cast<uint64_t>(k) * period_ns;
        const uint64_t wake_ns = (target_k > kGpuLeadNs) ? (target_k - kGpuLeadNs) : target_k;
        while (!worker_stop_ && !cancel_batch_.load(std::memory_order_acquire)) {
            const uint64_t now = platform::NowNs();
            if (now >= wake_ns) break;
            const uint64_t rem_us = (wake_ns - now) / 1000ull;
            if (rem_us > 300ull) {
                SleepUs(static_cast<uint32_t>(std::min<uint64_t>(rem_us - 100ull, 250ull)));
            } else {
                _mm_pause();
            }
        }
        if (worker_stop_ || cancel_batch_.load(std::memory_order_acquire)) {
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(batch.plan.slot_count - k);
            FG_COUNT(cancel, batch.plan.slot_count - k);
            pthread_mutex_unlock(&sched_mtx_);
            break;
        }

        // Non-blocking fence check: if the previous follow-up is still executing on the GPU, drop
        // this optional slot immediately instead of stalling WorkerLoop / stacking queue pressure.
        if (followup_fence_submitted_) {
            if (!IsFenceSignaled(followup_fence_)) {
                consecutive_gpu_busy_drops_.fetch_add(1u, std::memory_order_relaxed);
                pthread_mutex_lock(&sched_mtx_);
                scheduler_.NotifyDroppedSlots(1u);
                FG_COUNT(busy, 1u);
                pthread_mutex_unlock(&sched_mtx_);
                continue;
            }
            HarvestFollowupQuery();
            followup_fence_submitted_ = false;
            consecutive_gpu_busy_drops_.store(0u, std::memory_order_relaxed);
        }

        // Interruptible non-blocking WSI acquire (up to ~2 ms in 250 us slices) so CancelPendingFollowups
        // never blocks on a 50 ms VideoOut vblank wait when a new real frame arrives.
        uint32_t swap_idx = 0u;
        VkResult acq = VK_NOT_READY;
        bool canceled_during_acq = false;
        const uint64_t acq_deadline = platform::NowNs() + 2'000'000ull;
        for (;;) {
            if (worker_stop_ || cancel_batch_.load(std::memory_order_acquire)) {
                canceled_during_acq = true;
                break;
            }
            ctx_->LockQueue();
            acq = ctx_->AcquireNextImageKHR(
                ctx_->device, ctx_->swapchain, 0ull, followup_acq_sem_, VK_NULL_HANDLE, &swap_idx);
            ctx_->UnlockQueue();
            if (acq == VK_SUCCESS || acq == VK_SUBOPTIMAL_KHR) break;
            if (acq != VK_NOT_READY && acq != VK_TIMEOUT) break;
            if (platform::NowNs() >= acq_deadline) break;
            SleepUs(250u);
        }
        if (canceled_during_acq) {
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(batch.plan.slot_count - k);
            FG_COUNT(cancel, batch.plan.slot_count - k);
            pthread_mutex_unlock(&sched_mtx_);
            break;
        }
        if ((acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) || swap_idx >= ctx_->swapchain_image_count) {
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(1u);
            FG_COUNT(acquire, 1u);
            pthread_mutex_unlock(&sched_mtx_);
            continue;
        }
        MARIACHII_FG_NOTE_ACQUIRE(swap_idx, "ExecuteFollowupBatch");

        VkImage wsi_img = ctx_->swapchain_images[swap_idx];
        VkImageView wsi_view = ctx_->swapchain_views[swap_idx];
        VkSemaphore pres_sem = followup_pres_sems_[swap_idx % kMaxSwapSemaphores];

        ctx_->ResetCommandPool(ctx_->device, followup_pool_, 0u);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (ctx_->BeginCommandBuffer(followup_cb_, &bi) != VK_SUCCESS) {
            ReleaseAcquiredSwapchainImage(swap_idx, followup_acq_sem_, pres_sem);
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(1u);
            pthread_mutex_unlock(&sched_mtx_);
            continue;
        }

        // Ensure writes from primary_cb_ (history + LSFG 4 analysis) are visible to this CB.
        VkMemoryBarrier qmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT};
        ctx_->CmdPipelineBarrier(followup_cb_,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0u, 1u, &qmb, 0u, nullptr, 0u, nullptr);

        const bool is_gen = (slot.kind == AdaptiveFrameGenScheduler::SlotKind::Generated);
        const bool measure_fu = is_gen && (fg_query_pool_ != VK_NULL_HANDLE);
        if (measure_fu) {
            ctx_->CmdResetQueryPool(followup_cb_, fg_query_pool_, 6u, 2u);
            ctx_->CmdWriteTimestamp(followup_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, 6u);
        }

        VkImage blit_src = cur_h.image;
        if (is_gen) {
            BarrierImage(ctx_, followup_cb_, out_im.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                         VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
            out_im.layout = VK_IMAGE_LAYOUT_GENERAL;
            if (active_mode_ == ui::FrameGenMode::MihawkGen && mihawkgen_) {
                mihawkgen_->RecordGenerate(followup_cb_, batch.fg_slot, prev_h.view, cur_h.view,
                                           slot.t, out_im.view);
            } else if (active_mode_ == ui::FrameGenMode::Lsfg4 && lsfg4_) {
                lsfg4_->RecordSynthesize(followup_cb_, slot.t, out_im.view);
            }
            BarrierImage(ctx_, followup_cb_, out_im.image, VK_IMAGE_LAYOUT_GENERAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            out_im.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            blit_src = out_im.image;
        } else {
            Image& src_h = (slot.kind == AdaptiveFrameGenScheduler::SlotKind::PassthroughPrev) ? prev_h : cur_h;
            BarrierImage(ctx_, followup_cb_, src_h.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
            blit_src = src_h.image;
        }

        if (measure_fu) {
            ctx_->CmdWriteTimestamp(followup_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, fg_query_pool_, 7u);
            followup_query_pending_ = true;
        }

        BarrierImage(ctx_, followup_cb_, wsi_img, VK_IMAGE_LAYOUT_UNDEFINED,
                     VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                     0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                     VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
        BlitFull(ctx_, followup_cb_, blit_src, width_, height_, false, wsi_img, pending_wsi_w_, pending_wsi_h_);

        if (blit_src == cur_h.image || blit_src == prev_h.image) {
            BarrierImage(ctx_, followup_cb_, blit_src, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                         VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT);
        }

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
        if (pending_overlay_ && pending_overlay_->IsVisible() && wsi_view != VK_NULL_HANDLE) {
            BarrierImage(ctx_, followup_cb_, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
            pending_overlay_->Render(followup_cb_, wsi_view, pending_wsi_w_, pending_wsi_h_,
                                     pending_overlay_slot_);
            BarrierImage(ctx_, followup_cb_, wsi_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, 0u,
                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        } else
#endif
        {
            (void)wsi_view;
            BarrierImage(ctx_, followup_cb_, wsi_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                         VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                         VK_ACCESS_TRANSFER_WRITE_BIT, 0u,
                         VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT);
        }

        if (ctx_->EndCommandBuffer(followup_cb_) != VK_SUCCESS) {
            followup_query_pending_ = false;
            ReleaseAcquiredSwapchainImage(swap_idx, followup_acq_sem_, pres_sem);
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(1u);
            pthread_mutex_unlock(&sched_mtx_);
            continue;
        }

        ctx_->ResetFence(followup_fence_);
        VkPipelineStageFlags wait_st = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.waitSemaphoreCount = 1u;
        si.pWaitSemaphores = &followup_acq_sem_;
        si.pWaitDstStageMask = &wait_st;
        si.commandBufferCount = 1u;
        si.pCommandBuffers = &followup_cb_;
        si.signalSemaphoreCount = 1u;
        si.pSignalSemaphores = &pres_sem;

        ctx_->LockQueue();
        const bool sub_ok = (ctx_->QueueSubmit(ctx_->graphics_queue, 1u, &si, followup_fence_) == VK_SUCCESS);
        if (sub_ok) {
            followup_fence_submitted_ = true;
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1u;
            pi.pWaitSemaphores = &pres_sem;
            pi.swapchainCount = 1u;
            pi.pSwapchains = &ctx_->swapchain;
            pi.pImageIndices = &swap_idx;
            MARIACHII_FG_NOTE_RELEASE(swap_idx, "ExecuteFollowupBatch:QueuePresent", false);
            (void)ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
            FG_COUNT(shown, 1u);
        }
        ctx_->UnlockQueue();
        if (!sub_ok) {
            followup_query_pending_ = false;
            ReleaseAcquiredSwapchainImage(swap_idx, followup_acq_sem_, pres_sem);
            pthread_mutex_lock(&sched_mtx_);
            scheduler_.NotifyDroppedSlots(1u);
            pthread_mutex_unlock(&sched_mtx_);
        }
    }
}

bool FrameGenManager::RecordOffscreenSynthesize(VkCommandBuffer cmd, uint32_t slot_idx,
                                                VkImageView prev_srv, VkImageView curr_srv,
                                                float t, VkImageView out_uav, bool analyze_lsfg4) {
    if (!IsEnabled() || !cmd || !prev_srv || !curr_srv || !out_uav) return false;
    if (active_mode_ == ui::FrameGenMode::MihawkGen && mihawkgen_ && mihawkgen_->IsReady()) {
        mihawkgen_->RecordGenerate(cmd, slot_idx % kSynthSlots, prev_srv, curr_srv, t, out_uav);
        return true;
    }
    if (active_mode_ == ui::FrameGenMode::Lsfg4 && lsfg4_ && lsfg4_->IsReady()) {
        if (analyze_lsfg4) {
            lsfg4_->RecordAnalyzeFrame(cmd, prev_srv);
            lsfg4_->RecordAnalyzeFrame(cmd, curr_srv);
        }
        lsfg4_->RecordSynthesize(cmd, t, out_uav);
        return true;
    }
    return false;
}

} // namespace mariachii::gpu
