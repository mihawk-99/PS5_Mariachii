// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "platform/ps5/flip_observer.h"
#include "kernel/frame_timeline.h"
#include "kernel/cpu_trace.h"
#include "gpu/mframe.h"
#include "gpu/attachment.hpp"
#ifdef MARIACHII_HOST_BUILD
#include "gpu/mesh_budget.h"
#endif
#include "gpu/framegen/framegen_manager.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
#include "ui/perf_overlay.h"
#include <ps5platform/kernel.h>
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <immintrin.h>

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
extern "C" int sceKernelUsleep(uint32_t microseconds);
#else
#include <unistd.h>
#endif

namespace mariachii::gpu {

#if !defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
void ParallelRecorder::RetireNativeBurst() {
    if (native_burst_) {
        std::lock_guard<std::mutex> guard(native_burst_->lock);
        native_burst_->pixels = nullptr;
    }
    native_burst_.reset();
    native_buf_.reset();
    native_id_ = 0;
    native_written_ = 0;
}

bool ParallelRecorder::RecordNativeBurst(uint32_t request, VkImage image, bool valid) {
    constexpr uint64_t bytes = uint64_t{kRtWidth} * kRtHeight * 4u;
    if (native_id_ != request) {
        if (native_buf_ && native_written_ < (native_id_ & 31u)) {
            // A timed-out client can abandon a partially submitted sequence.
            for (uint32_t i = 0; i < kFramesInFlight; ++i) CompleteSlotFence(i);
        }
        RetireNativeBurst();
        if (!request) return false;
        native_id_ = request;
        const uint32_t count = request & 31u;
        uint64_t free = 0, largest = 0;
        if (!valid || !count || count > 16 || !platform::GetCachedDmStats(&free, &largest) ||
            free < bytes * count + (384ull << 20) || largest < bytes * count) {
            dbg_state_->PublishNativeBurst(request, nullptr);
            return false;
        }
        auto buf = std::make_unique<DeviceBumpBuffer>();
        if (!buf->Init(ctx_, bytes * count, VK_BUFFER_USAGE_TRANSFER_DST_BIT) ||
            !buf->MappedBase() || !buf->IsCoherent()) {
            dbg_state_->PublishNativeBurst(request, nullptr);
            return false;
        }
        native_buf_ = std::move(buf);
        native_burst_ = std::make_shared<DebugControlState::NativeBurst>();
        native_burst_->width = kRtWidth;
        native_burst_->height = kRtHeight;
        native_burst_->count = count;
        native_burst_->bgra = rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB;
    }
    if (!native_burst_ || native_written_ >= native_burst_->count) return false;
    if (!valid) {
        dbg_state_->PublishNativeBurst(request, nullptr);
        return false;
    }

    // Copy the final image before diagnostic overlays. Do not change normal
    // presentation, readback events or guest synchronization between frames.
    VkImageMemoryBarrier barrier{};
    barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    barrier.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    barrier.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    barrier.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    barrier.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
    barrier.image = image;
    barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &barrier);
    VkBufferImageCopy copy{};
    copy.bufferOffset = native_written_ * bytes;
    copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    copy.imageExtent = {kRtWidth, kRtHeight, 1};
    ctx_->CmdCopyImageToBuffer(primary_cb_, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               native_buf_->Handle(), 1, &copy);
    barrier.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
    barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    std::swap(barrier.oldLayout, barrier.newLayout);
    VkMemoryBarrier host{};
    host.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    host.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    host.dstAccessMask = VK_ACCESS_HOST_READ_BIT;
    const bool last = native_written_ + 1 == native_burst_->count;
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                             0, last ? 1u : 0u, last ? &host : nullptr, 0, nullptr, 1, &barrier);
    return true;
}

void ParallelRecorder::FinishNativeBurst(bool ok, uint64_t frame_seq) {
    if (!ok) {
        dbg_state_->PublishNativeBurst(native_id_, nullptr);
        return;
    }
    native_burst_->ids[native_written_++] = frame_seq;
    if (native_written_ == native_burst_->count) {
        // This queue fence covers every copy. Leave ordinary slot retirement intact.
        ctx_->WaitFence(fence_);
        native_burst_->pixels = native_buf_->MappedBase();
        dbg_state_->PublishNativeBurst(native_id_, native_burst_);
    }
}
#endif

static inline void FrameSpinOrBackoff(uint32_t& spins, uint32_t spin_limit = 16384u) noexcept {
    if (spins < spin_limit) {
        _mm_pause();
        ++spins;
    } else if (spins < spin_limit * 8u) {
        sched_yield();
        ++spins;
    } else {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
        usleep(50);
#else
        sceKernelUsleep(50);
#endif
    }
}

FrameTimings ParallelRecorder::RenderFrameSingleThread(const std::vector<PassBatch>& passes,
                                                       const std::vector<DrawPacket>& draws) {
    FrameTimings out{};
    const uint64_t t0 = platform::NowNs();
    deferred_prev_fence_wait_ns_ = 0ull;

    ctx_->BeginOneShot(primary_pool_, primary_cb_);

    ctx_->CmdResetQueryPool(primary_cb_, query_pool_, 0, 2);
    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);

    if (!rt_initialized_layout_) {
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        bar.image = rt_image_;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
        rt_initialized_layout_ = true;
    }

    draw_desc_off_.clear();
    draw_desc_bytes_ = 0;
    ind_draw_off_.clear();
    for (const auto& pass : passes) {
        VkRenderingAttachmentInfo att{};
        att.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        att.imageView = rt_view_;
        att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        att.loadOp = pass.clear_on_load ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        att.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        std::memcpy(att.clearValue.color.float32, pass.clear_color, sizeof(pass.clear_color));

        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {pass.width, pass.height}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &att;

        ctx_->CmdBeginRendering(primary_cb_, &ri);
        RecordPassDraws(primary_cb_, pass, draws.data() + pass.first_draw, nullptr, pass.draw_count, false);
        ctx_->CmdEndRendering(primary_cb_);
    }

    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    const VkResult primary_end_res = ctx_->EndCommandBuffer(primary_cb_);
    if (primary_end_res != VK_SUCCESS) {
        platform::Log("gpu_rec: primary CB end failed (%d); recovering VRAM", static_cast<int>(primary_end_res));
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        tex_cache_.ReapAllRetired();
        return out;
    }

    ubo_ring_.FlushWritten();
    vtx_ring_.FlushWritten();
    desc_buf_.FlushWritten();
    ssbo_pool_.FlushAll();
    if (ind_clamp_cursor_ > 0u) ind_clamp_buf_.FlushAll();

    const uint64_t t1 = platform::NowNs();

    ctx_->ResetFence(fence_);
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &primary_cb_;
    ctx_->LockQueue();
    const VkResult qsub_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
    ctx_->UnlockQueue();
    const bool ok = qsub_res == VK_SUCCESS;
    if (ok) ctx_->WaitFence(fence_);
    const uint64_t t2 = platform::NowNs();

    if (ok) {
        uint64_t ts[2]{0, 0};
        if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                      VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
            const uint64_t busy_ns = (ts[1] > ts[0])
                ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                : 0ull;
            out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
            last_gpu_busy_ms_ = out.gpu_busy_ms;
            last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
            slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
            last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
            slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
        }
    }

    out.cpu_record_ms = static_cast<double>(t1 - t0) / 1e6;
    out.cpu_submit_wait_ms = static_cast<double>(t2 - t1) / 1e6;
    out.draws_recorded = static_cast<uint32_t>(draws.size());
    out.passes_recorded = static_cast<uint32_t>(passes.size());
    out.ok = ok;
    return out;
}

void ParallelRecorder::FlushDeferredPrevDrain() {
    const uint32_t prev_s = deferred_prev_drain_slot_;
    if (prev_s == UINT32_MAX) return;
    void (*cb)(void*) = deferred_prev_drain_cb_;
    void* cb_user = deferred_prev_drain_user_;
    const bool apply_patch_shadows = defer_patch_shadow_commit_;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    if (!PollSlotFence(prev_s)) {
        const uint64_t tw0 = platform::NowNs();
        CompleteSlotFence(prev_s);
        deferred_prev_fence_wait_ns_ += platform::NowNs() - tw0;
    }
    if (cb != nullptr) {
        cb(cb_user);
    }
    ReclaimCompletedSlotMemory(prev_s);
    if (HasStagedSsboDeltas()) {
        CommitStagedSsboDeltas();
    }
    if (apply_patch_shadows && !pending_cpu_ssbo_patches_.empty()) {
        for (const auto& p : pending_cpu_ssbo_patches_) {
            if (p.entry_idx < ssbo_entries_.size()) {
                auto& se = ssbo_entries_[p.entry_idx];
                if (se.UsesLargeShadow()) {
                    if (se.large_shadow) {
                        if (auto* pg = se.large_shadow->FindPage(p.word_idx >> kSsboHashBlockShift)) {
                            const uint32_t lw = p.word_idx & (kLargeSsboPageWords - 1u);
                            if (lw < pg->word_count) {
                                pg->gpu_words[lw] = p.value;
                                pg->block_hash.valid = false;
                                pg->shadow_flags[lw] &= static_cast<uint8_t>(
                                    ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
                            }
                        }
                    }
                    continue;
                }
                if (p.word_idx < se.gpu_words.size()) {
                    se.gpu_words[p.word_idx] = p.value;
                    se.InvalidateBlockHash(p.word_idx);
                }
                if (p.word_idx < se.shadow_flags.size()) {
                    se.shadow_flags[p.word_idx] &= static_cast<uint8_t>(
                        ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
                }
            }
        }
        pending_cpu_ssbo_patches_.clear();
    }
}

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
// Called only by the GPU producer while the renderer is idle. Borrow the
// uncomposited image, never a swapchain image or a synthetic game submission.
void ParallelRecorder::PresentIdleKeyboard(bool entering, uint64_t tick) {
    if (!initialized_ || !ctx_->has_swapchain || !perf_overlay_) return;
    if (entering) {
        FlushPendingPresents();
        if (framegen_ && framegen_->IsEnabled()) framegen_->CancelPendingFollowups(true);
        // Standalone UI reuses the two overlay slots. Drain them once on handoff.
        WaitIdle();
    }
    ui::GameBackdrop backdrop;
    const auto& last = keyboard_surface_;
    if (last.slot >= 0) {
        const auto& rt = rt_pool_[last.slot];
        if (rt.image && rt.image == last.image && rt.rt_va == last.va &&
            rt.last_render_frame == last.rendered && rt.layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            last.w <= rt.width && last.h <= rt.height) {
            backdrop = {rt.image, rt.layout, last.w, last.h, last.flip};
        }
    }
#ifndef MARIACHII_PUBLIC_BUILD
    const auto request = dbg_state_ ? dbg_state_->screenshot_request.load(std::memory_order_acquire) : 0;
    std::vector<uint8_t> ppm;
    if (perf_overlay_->PresentKeyboard(backdrop, request ? &ppm : nullptr, request & 3u) && !ppm.empty())
        dbg_state_->DeliverScreenshot(request, tick, std::move(ppm));
#else
    (void)tick;
    perf_overlay_->PresentKeyboard(backdrop, nullptr, 2);
#endif
}
#endif

FrameTimings ParallelRecorder::RenderFrameParallel(const std::vector<PassBatch>& passes,
                                                   const std::vector<DrawPacket>& draws,
                                                   uint32_t worker_count,
                                                   platform::VideoOut* present_out,
                                                   bool present_wsi,
                                                   const std::vector<DrawResources>* draw_res,
                                                   const std::vector<ComputeDispatchPacket>* computes,
                                                   const std::vector<GpuCopyPacket>* gpu_copies,
                                                   const std::vector<uint8_t>* inline_copy_data,
                                                   const OccQueryFrame* occ_queries) {
    FrameTimings out{};
    frame_hot_cfg_ = hot::GlobalHotConfig().ActiveSnapshot();
    FinalizePendingPipelines(static_cast<uint32_t>(draws.size()));
    const uint32_t cfg_workers = std::clamp(frame_hot_cfg_.stage2_workers, 1u, kMaxWorkers);
    if (worker_count == 0u || worker_count > cfg_workers) worker_count = cfg_workers;
#ifndef MARIACHII_PUBLIC_BUILD
    {
        bool hot_ok = false;
        uint32_t ov_w = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                   hot::HotReaderId::RenderThread, pick_worker_count,
                                   hot_ok, ov_w, static_cast<uint32_t>(draws.size()), kMaxWorkers);
        if (hot_ok && ov_w >= 1u) {
            worker_count = (ov_w <= kMaxWorkers) ? ov_w : kMaxWorkers;
        }
    }
#endif
    if (worker_count == 0u) worker_count = 1u;
    if (worker_count > kMaxWorkers) worker_count = kMaxWorkers;
    const uint32_t num_passes = static_cast<uint32_t>(passes.size());
    auto flush_pending_upload = [&]() {
        if (!has_pending_upload_cb_) return;
        {
            std::lock_guard<std::mutex> flk(fence_wait_mtx_[cur_slot_]);
            const uint64_t prev_g = fence_submit_gen_[cur_slot_].load(std::memory_order_relaxed);
            fence_submit_gen_[cur_slot_].store(prev_g + ((prev_g & 1ull) ? 2ull : 1ull), std::memory_order_release);
            ctx_->ResetFence(fence_);
        }
        VkSubmitInfo usi{};
        usi.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        usi.commandBufferCount = 1;
        usi.pCommandBuffers = &upload_cb_;
        ctx_->LockQueue();
        const VkResult uqr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &usi, fence_);
        ctx_->UnlockQueue();
        if (uqr != VK_SUCCESS) VkContext::StopOnGpuError("submit pending upload", uqr);
        __atomic_store_n(&fence_submitted_[cur_slot_], true, __ATOMIC_RELEASE);
        ctx_->WaitFence(fence_);
        __atomic_store_n(&fence_submitted_[cur_slot_], false, __ATOMIC_RELEASE);
        has_pending_upload_cb_ = false;
    };
    if (num_passes > kMaxPassesPerFrame) {
        platform::Log("gpu_rec: num_passes=%u exceeds kMaxPassesPerFrame=%u", num_passes, kMaxPassesPerFrame);
        FlushDeferredPrevDrain();
        flush_pending_upload();
        return out;
    }
    if (!PrepareMipFeedback(passes, draws)) {
        platform::Log("gpu_rec: mip attachment allocation failed");
        FlushDeferredPrevDrain();
        flush_pending_upload();
        return out;
    }

    static uint32_t s_frame_session_gen = 0;
    static int s_cap_flag = -1;
    static int s_dump_flag = -1;
    static uint64_t s_dump_frames[8]{};
    static uint32_t s_dump_frame_cnt = 0;
    struct BurstRange { uint64_t start; uint64_t end; };
    static BurstRange s_bursts[8]{};
    static uint32_t s_burst_cnt = 0;
    static uint64_t s_last_shot_ns = 0;
    static uint32_t s_shot_seq = 0;
    static bool s_bruneton_done = false;
    const bool new_rec_session = (s_frame_session_gen != session_gen_);
    if (new_rec_session) {
        s_frame_session_gen = session_gen_;
        s_cap_flag = -1;
        s_dump_flag = -1;
        s_dump_frame_cnt = 0;
        s_burst_cnt = 0;
        s_last_shot_ns = 0;
        s_shot_seq = 0;
        s_bruneton_done = false;
    }
#ifndef MARIACHII_PUBLIC_BUILD
    // A release can share its data directory with an earlier development build.
    if (s_cap_flag < 0) {
        FILE* cf = std::fopen("/data/mariachii/capture.flag", "r");
        s_cap_flag = cf ? 1 : 0;
        if (cf) std::fclose(cf);
        FILE* bf = std::fopen("/data/mariachii/burst.flag", "r");
        if (bf) {
            unsigned long long bs = 0, bc = 0;
            while (s_burst_cnt < 8u && std::fscanf(bf, "%llu %llu", &bs, &bc) == 2) {
                if (bc > 0) s_bursts[s_burst_cnt++] = {static_cast<uint64_t>(bs), static_cast<uint64_t>(bs + bc)};
            }
            std::fclose(bf);
        }
        FILE* df = std::fopen("/data/mariachii/pass_dump.flag", "r");
        s_dump_flag = df ? 1 : 0;
        if (df) {
            unsigned long long fnum = 0;
            while (s_dump_frame_cnt < 8u && std::fscanf(df, "%llu", &fnum) == 1) {
                s_dump_frames[s_dump_frame_cnt++] = static_cast<uint64_t>(fnum);
            }
            if (s_dump_frame_cnt == 0u) {
                s_dump_frames[s_dump_frame_cnt++] = 450ull;
            }
            std::fclose(df);
        }
    }
#endif
    bool match_dump_frame = false;
    if (s_dump_flag == 1) {
        for (uint32_t di = 0; di < s_dump_frame_cnt; ++di) {
            if (wsi_frames_presented_ == s_dump_frames[di]) {
                match_dump_frame = true;
                break;
            }
        }
    }
    bool match_burst = false;
    for (uint32_t bi = 0; bi < s_burst_cnt; ++bi) {
        if (wsi_frames_presented_ >= s_bursts[bi].start && wsi_frames_presented_ < s_bursts[bi].end) {
            match_burst = true;
            break;
        }
    }
    bool is_bruneton_frame = false;
    if (s_dump_flag == 1) {
        if (!s_bruneton_done) {
            for (const auto& pb : passes) {
                const uint64_t r0 = (pb.rt_vas[0] != 0) ? pb.rt_vas[0] : pb.rt_va;
                if (r0 == 0x137a207000ull) {
                    is_bruneton_frame = true;
                    s_bruneton_done = true;
                    break;
                }
            }
        }
    }
    const bool allow_diag = present_wsi || !ctx_->has_swapchain;
    const uint32_t shot_request =
        (allow_diag && dbg_state_) ? dbg_state_->screenshot_request.load(std::memory_order_acquire) : 0u;
    const uint32_t live_shot_scale = shot_request & 3u;
    const bool live_pass_dump =
        allow_diag && dbg_state_ && (dbg_state_->req_pass_dump.load(std::memory_order_acquire) != 0u);
    const int32_t live_pass_draws =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_draws_idx.load(std::memory_order_acquire) : -1;
    const uint64_t live_cs_info_va =
        (allow_diag && dbg_state_) ? dbg_state_->req_cs_info_va.load(std::memory_order_acquire) : 0ull;
    const uint64_t live_pass_image_va =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_image_va.load(std::memory_order_acquire) : 0ull;
    const int32_t live_pass_image_nth =
        (allow_diag && dbg_state_) ? dbg_state_->req_pass_image_nth.load(std::memory_order_acquire) : -1;
    const uint32_t image_flags = live_pass_image_va && live_pass_image_va != UINT64_MAX
        ? dbg_state_->req_pass_image_flags.load(std::memory_order_relaxed) : 0u;
    const bool image_center = (image_flags & 1u) != 0;
    const bool image_compute = (image_flags & 2u) != 0;
    int32_t pass_image_seen = 0;
    // A restored comparison needs the final image, sparse probes and full
    // targets from the same render. Keep each transfer in its own range.
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    const bool compare_targets =
        (live_pass_image_va == UINT64_MAX) && (frame_probes_ != nullptr || readback_buf_.Capacity() > (16ull << 20));
#else
    constexpr bool compare_targets = false;
#endif
    constexpr size_t kTargetStart = 16ull << 20;
    size_t all_img_cursor = compare_targets ? kTargetStart : 0;
    if (live_pass_image_va == UINT64_MAX) all_pass_images_.clear();
    uint32_t pass_image_hdr[4]{}; // "MRT1", w, h, vkfmt once the copy is recorded
    const bool do_gpu_prof =
        allow_diag && dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    struct GpuProfSpan {
        uint8_t kind = 0; // 0=CS, 1=MESH_EMUL, 2=GFX_PASS
        uint16_t idx = 0;
        uint16_t q0 = 0;
        uint16_t q1 = 0;
        uint32_t draws = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        uint64_t code_va = 0;
        uint32_t g0 = 0;
        uint32_t g1 = 0;
        uint32_t g2 = 0;
    };
    std::vector<GpuProfSpan> gpu_prof_spans;
    uint32_t gpu_prof_next_q = 2u;
    if (do_gpu_prof) gpu_prof_spans.reserve(kGpuProfileQueries / 2u);
    const bool do_full_scan =
        allow_diag &&
        ((match_dump_frame || is_bruneton_frame || live_pass_dump || force_pass_dump_ || frame_probes_) &&
         ctx_->CmdCopyImageToBuffer != nullptr);
    bool pass_dump_delivered = false;
    bool do_file_shot = allow_diag && (match_dump_frame || is_bruneton_frame || match_burst);
    if (allow_diag && !do_file_shot && s_cap_flag == 1 && s_shot_seq < 200u) {
        const uint64_t now_cap = platform::NowNs();
        if (s_last_shot_ns == 0 || (now_cap - s_last_shot_ns) >= 1'000'000'000ull) {
            do_file_shot = true;
            s_last_shot_ns = now_cap;
        }
    }
    const bool do_shot = allow_diag && (do_file_shot || (live_shot_scale != 0u) || live_pass_dump || force_pass_dump_ ||
                         force_readback_ || frame_probes_ || live_pass_image_va != 0);
    const bool use_wsi = present_wsi && ctx_->has_swapchain;
    const bool blit_wsi_early = (use_wsi && ctx_->swapchain_can_transfer_dst && ctx_->CmdBlitImage != nullptr);
    uint32_t swap_idx = 0;
    if (use_wsi && !blit_wsi_early) {
        const uint64_t t_acq0 = platform::NowNs();
        if (ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                      img_avail_sem_, VK_NULL_HANDLE, &swap_idx) != VK_SUCCESS ||
            swap_idx >= ctx_->swapchain_image_count) {
            flush_pending_upload();
            return out;
        }
        out.acquire_ms = static_cast<double>(platform::NowNs() - t_acq0) / 1e6;
    }

    // Snapshot image layouts before recording so unsubmitted early returns never leave stale layouts (F17)
    VkImageLayout saved_rt_layouts[kMaxRtSlots];
    bool saved_rt_ever[kMaxRtSlots];
    const uint32_t saved_rt_cnt = rt_pool_active_;
    for (uint32_t s = 0; s < saved_rt_cnt; ++s) {
        saved_rt_layouts[s] = rt_pool_[s].layout;
        saved_rt_ever[s] = rt_pool_[s].ever_rendered;
    }
    VkImageLayout saved_vol_layouts[kMaxVolSlots];
    const uint32_t saved_vol_cnt = vol_pool_active_;
    for (uint32_t s = 0; s < saved_vol_cnt; ++s) {
        saved_vol_layouts[s] = vol_pool_[s].layout;
    }
    VkImageLayout saved_depth_layouts[kMaxDepthSlots];
    bool saved_depth_init[kMaxDepthSlots];
    const uint32_t saved_depth_cnt = depth_pool_active_;
    for (uint32_t s = 0; s < saved_depth_cnt; ++s) {
        saved_depth_layouts[s] = depth_pool_[s].layout;
        saved_depth_init[s] = depth_pool_[s].layout_init;
    }
    auto restore_unsubmitted_layouts = [&]() {
        for (uint32_t s = 0; s < saved_rt_cnt && s < rt_pool_active_; ++s) {
            rt_pool_[s].layout = saved_rt_layouts[s];
            rt_pool_[s].ever_rendered = saved_rt_ever[s];
        }
        for (uint32_t s = saved_rt_cnt; s < rt_pool_active_; ++s) {
            rt_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
            rt_pool_[s].ever_rendered = false;
        }
        for (uint32_t s = 0; s < saved_vol_cnt && s < vol_pool_active_; ++s) {
            vol_pool_[s].layout = saved_vol_layouts[s];
        }
        for (uint32_t s = saved_vol_cnt; s < vol_pool_active_; ++s) {
            vol_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
        }
        for (uint32_t s = 0; s < saved_depth_cnt && s < depth_pool_active_; ++s) {
            depth_pool_[s].layout = saved_depth_layouts[s];
            depth_pool_[s].layout_init = saved_depth_init[s];
        }
        for (uint32_t s = saved_depth_cnt; s < depth_pool_active_; ++s) {
            depth_pool_[s].layout = VK_IMAGE_LAYOUT_UNDEFINED;
            depth_pool_[s].layout_init = false;
        }
    };

    const uint64_t t0 = platform::NowNs();
    deferred_prev_fence_wait_ns_ = 0ull;

    // Pre-allocate mesh_arena_ slices for all emulated Switch 2 Task/Mesh draws BEFORE waking CCX-1 workers
    struct MeshDrawAlloc {
        uint64_t out_off = UINT64_MAX;
        uint64_t out_sz = 0;
        uint64_t payload_off = UINT64_MAX;
        uint64_t payload_sz = 0;
        uint64_t offsets_off = UINT64_MAX;
        uint64_t offsets_sz = 0;
        uint64_t args_off = UINT64_MAX;
        uint32_t groups = 0;
        bool is_indirect = false;
    };
    // mesh_arena_ is 100% GPU-local (written by mesh/task CS, read by VS within the same pass on the single queue),
    // so all passes reuse the same capacity. Mixed passes share the space between
    // per-draw mesh outputs, payloads and the shared task output arena.
    const size_t mesh_limit = (mesh_arena_.Capacity() > 0u) ? mesh_arena_.Capacity() : kMeshArenaBytes;
    const size_t counter_stride = MeshCounterStride();
    const size_t counter_slot_bytes = MeshCounterSlotBytes();
    const size_t counter_slot_base = cur_slot_ * counter_slot_bytes;
    const size_t ind_fb_slot_off = counter_slot_base + kMeshCountersPerSlot * counter_stride;
    if (mesh_counter_.MappedBase() != nullptr && wsi_frames_presented_ >= 2ull) {
        mesh_counter_.InvalidateCpuRange(counter_slot_base, kMeshCountersPerSlot * counter_stride);
        const auto* cnts = reinterpret_cast<const uint32_t*>(mesh_counter_.MappedBase() + counter_slot_base);
        uint32_t peak_w = 0u, peak_p = 0u;
        for (uint32_t cp_i = 0u; cp_i < kMeshCountersPerSlot; ++cp_i) {
            const uint32_t words = cnts[cp_i * (counter_stride / sizeof(uint32_t))];
            if (words > peak_w) {
                peak_w = words;
                peak_p = cp_i;
            }
        }
        const size_t cur_task_bytes = static_cast<size_t>(peak_w) * 4u;
        if (cur_task_bytes > task_arena_peak_bytes_) {
            task_arena_peak_bytes_ = cur_task_bytes;
        }
        if (cur_task_bytes > task_arena_window_peak_bytes_) {
            task_arena_window_peak_bytes_ = cur_task_bytes;
        }
        if (++task_arena_window_frames_ >= 300u) {
            task_arena_peak_bytes_ = task_arena_window_peak_bytes_;
            task_arena_window_peak_bytes_ = cur_task_bytes;
            task_arena_window_frames_ = 0u;
        }
        static uint32_t s_max_task_words = 0u;
        if (peak_w > s_max_task_words + 1048576u) { // log every +4 MiB new high-water mark
            s_max_task_words = peak_w;
            platform::Log("gpu_rec: task_arena peak=%.2f MiB (p=%u, words=%u, arena=%.0f MiB)",
                          static_cast<double>(peak_w) * 4.0 / (1024.0 * 1024.0), peak_p, peak_w,
                          static_cast<double>(mesh_limit) / (1024.0 * 1024.0));
        }
    }
    bool any_mesh_frame = false;
    bool any_task_frame = false;
    uint32_t mesh_drop_cnt = 0;
    std::vector<MeshDrawAlloc> mesh_allocs;
    mesh_args_off_.clear();
    struct MeshPlanItem {
        uint32_t di = 0;
        decltype(pipe_cache_.FindById(0u)) cp = nullptr;
        uint32_t groups = 0;
        bool is_task = false;
        bool is_indirect = false;
        size_t per_g = 0;
        size_t overhead = 0;
    };
    struct IndHist {
        uint64_t last_frame = 0;
        uint32_t peak = 0;
        uint16_t low_streak = 0;
        uint16_t zero_streak = 0;
    };
    const uint64_t mesh_plan_frame = gpu_submit_seq_ + 1ull;
    std::vector<MeshPlanItem> pass_mesh_plan;
    pass_mesh_plan.reserve(64);
    static std::unordered_map<uint64_t, IndHist> s_last_ind_t;
    static std::unordered_map<uint64_t, IndHist> s_last_ind_g;
    if (new_rec_session) {
        s_last_ind_t.clear();
        s_last_ind_g.clear();
        for (uint32_t f = 0; f < kFramesInFlight; ++f) mesh_ind_fb_keys_[f].clear();
    }
    // Consume true unclamped GPU-written indirect group counts (out_words[3] from mesh_ind_prep.comp)
    // from the fence-completed cur_slot_ so CPU zero-resets before compute runs never starve s_last_ind_*.
    if (mesh_counter_.MappedBase() != nullptr && !mesh_ind_fb_keys_[cur_slot_].empty()) {
        const size_t n_fb = std::min(mesh_ind_fb_keys_[cur_slot_].size(), kMeshIndFeedbackMax);
        mesh_counter_.InvalidateCpuRange(ind_fb_slot_off, n_fb * sizeof(uint32_t));
        const auto* fb_words = reinterpret_cast<const uint32_t*>(mesh_counter_.MappedBase() + ind_fb_slot_off);
        std::unordered_map<uint64_t, uint32_t> fb_max_t, fb_max_g;
        for (size_t fi = 0; fi < n_fb; ++fi) {
            const auto& k = mesh_ind_fb_keys_[cur_slot_][fi];
            const uint32_t c = fb_words[fi];
            auto& dst = k.is_task ? fb_max_t[k.indirect_gpu_va] : fb_max_g[k.indirect_gpu_va];
            if (c > dst) dst = c;
        }
        auto apply_fb = [](std::unordered_map<uint64_t, IndHist>& hist,
                           const std::unordered_map<uint64_t, uint32_t>& fb_map) {
            for (const auto& kv : fb_map) {
                const uint32_t c = kv.second;
                if (c > 0u && c <= 32768u) {
                    auto& h = hist[kv.first];
                    h.zero_streak = 0u;
                    if (c >= h.peak) {
                        h.peak = c;
                        h.low_streak = 0u;
                    } else if (++h.low_streak >= 32u) {
                        h.peak = (h.peak * 15u + c) >> 4;
                        h.low_streak = 16u;
                    }
                } else if (c == 0u) {
                    if (auto it = hist.find(kv.first); it != hist.end() && it->second.peak > 0u) {
                        auto& h = it->second;
                        if (++h.zero_streak >= 64u) {
                            h.peak = (h.peak * 7u) >> 3;
                            h.zero_streak = 48u;
                        }
                    }
                }
            }
        };
        apply_fb(s_last_ind_t, fb_max_t);
        apply_fb(s_last_ind_g, fb_max_g);
    }
    mesh_ind_fb_keys_[cur_slot_].clear();
    size_t max_bump_used = 0u;
    for (uint32_t p = 0; p < num_passes; ++p) {
        if (!passes[p].has_mesh_draws) continue;
        any_mesh_frame = true;
        if (mesh_args_off_.empty()) mesh_args_off_.assign(draws.size(), UINT64_MAX);
        if (mesh_allocs.empty()) mesh_allocs.resize(draws.size());
        pass_mesh_plan.clear();
        size_t fixed_bytes = 0u;
        size_t ind_bytes = 0u;
        bool pass_has_task = false;
        const uint32_t d0 = passes[p].first_draw;
        const uint32_t d1 = d0 + passes[p].draw_count;
        // Pass 1: estimate per-draw group budgets. The previous count is not an upper bound.
        for (uint32_t di = d0; di < d1 && di < draws.size(); ++di) {
            const auto& d = draws[di];
            if (d.pipeline_id == 0) continue;
            const auto* cp = pipe_cache_.FindById(d.pipeline_id);
            if (!cp || !cp->is_mesh_emul || cp->pipeline == VK_NULL_HANDLE ||
                cp->mesh_cs_pipeline == VK_NULL_HANDLE) continue;
            const bool is_ind_mesh = (draw_res != nullptr && di < draw_res->size() &&
                                      (*draw_res)[di].indirect_gpu_va != 0 &&
                                      (*draw_res)[di].host_indirect_off != UINT64_MAX);
            uint32_t groups = d.vertex_count <= 65535u ? d.vertex_count : 65535u;
            if (!is_ind_mesh && groups == 0u) continue;
            if (cp->mesh_has_task) {
                pass_has_task = true;
                const bool use_ind_task = is_ind_mesh && mesh_ind_prep_pipe_ != VK_NULL_HANDLE &&
                                          ctx_->CmdDispatchIndirect != nullptr && ctx_->CmdFillBuffer != nullptr;
                const size_t per_g = static_cast<size_t>(cp->mesh_payload_stride) * 4u + 4u;
                if (use_ind_task) {
                    uint32_t hint_g = 2048u;
                    const auto& dr_i = (*draw_res)[di];
                    const uint8_t* src_b = dr_i.indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                    const size_t src_cap = dr_i.indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                    if (src_b != nullptr && dr_i.host_indirect_off + 4u <= src_cap) {
                        uint32_t prev_c = 0u;
                        std::memcpy(&prev_c, src_b + dr_i.host_indirect_off, 4u);
                        if (prev_c > 0u && prev_c <= 32768u) {
                            auto& h = s_last_ind_t[dr_i.indirect_gpu_va];
                            if (h.last_frame != mesh_plan_frame) {
                                h.last_frame = mesh_plan_frame;
                                h.zero_streak = 0u;
                                if (prev_c >= h.peak) {
                                    h.peak = prev_c;
                                    h.low_streak = 0u;
                                } else if (++h.low_streak >= 32u) {
                                    h.peak = (h.peak * 15u + prev_c) >> 4;
                                    h.low_streak = 16u;
                                }
                            }
                            hint_g = h.peak + (h.peak >> 1) + 256u;
                            if (hint_g < 1024u) hint_g = 1024u;
                            if (hint_g > 16384u) hint_g = 16384u;
                        } else if (auto it = s_last_ind_t.find(dr_i.indirect_gpu_va);
                                   it != s_last_ind_t.end() && it->second.peak > 0u) {
                            const auto& h = it->second;
                            hint_g = h.peak + (h.peak >> 1) + 256u;
                            if (hint_g < 1024u) hint_g = 1024u;
                            if (hint_g > 16384u) hint_g = 16384u;
                        } else {
                            hint_g = 2048u;
                        }
                    }
                    groups = hint_g;
                    fixed_bytes += 768u;
                    ind_bytes += static_cast<size_t>(groups) * per_g;
                    pass_mesh_plan.push_back({di, cp, groups, true, true, per_g, 768u});
                } else {
                    if (groups == 0u) groups = 256u;
                    const size_t pay_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_payload_stride * 4u, 256u);
                    const size_t off_sz = AlignUp(static_cast<size_t>(groups) * 4u, 256u);
                    fixed_bytes += pay_sz + off_sz + 256u;
                    pass_mesh_plan.push_back({di, cp, groups, true, false, per_g, 256u});
                }
            } else if (is_ind_mesh && mesh_ind_prep_pipe_ != VK_NULL_HANDLE) {
                const size_t blk_bytes = static_cast<size_t>(cp->mesh_block_words) * 4u;
                uint32_t hint_g = 1024u;
                const auto& dr_i = (*draw_res)[di];
                const uint8_t* src_b = dr_i.indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                const size_t src_cap = dr_i.indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                if (src_b != nullptr && dr_i.host_indirect_off + 4u <= src_cap) {
                    uint32_t prev_c = 0u;
                    std::memcpy(&prev_c, src_b + dr_i.host_indirect_off, 4u);
                    if (prev_c > 0u && prev_c <= 32768u) {
                        auto& h = s_last_ind_g[dr_i.indirect_gpu_va];
                        if (h.last_frame != mesh_plan_frame) {
                            h.last_frame = mesh_plan_frame;
                            h.zero_streak = 0u;
                            if (prev_c >= h.peak) {
                                h.peak = prev_c;
                                h.low_streak = 0u;
                            } else if (++h.low_streak >= 32u) {
                                h.peak = (h.peak * 15u + prev_c) >> 4;
                                h.low_streak = 16u;
                            }
                        }
                        hint_g = h.peak + (h.peak >> 2) + 128u;
                        if (hint_g > 16384u) hint_g = 16384u;
                    } else if (auto it = s_last_ind_g.find(dr_i.indirect_gpu_va);
                               it != s_last_ind_g.end() && it->second.peak > 0u) {
                        const auto& h = it->second;
                        hint_g = h.peak + (h.peak >> 2) + 128u;
                        if (hint_g > 16384u) hint_g = 16384u;
                    } else {
                        hint_g = 2048u;
                    }
                }
                fixed_bytes += 512u;
                ind_bytes += static_cast<size_t>(hint_g) * blk_bytes;
                pass_mesh_plan.push_back({di, cp, hint_g, false, true, blk_bytes, 512u});
            } else {
                const size_t out_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_block_words * 4u, 256u);
                fixed_bytes += out_sz;
                pass_mesh_plan.push_back({di, cp, groups, false, false, static_cast<size_t>(cp->mesh_block_words) * 4u, 0u});
            }
        }
        // Pass 2: reserve task output first. Each indirect list already budgets
        // alignment padding and argument bytes in fixed_bytes.
        const size_t min_task_arena = pass_has_task
            ? std::min<size_t>(48ull * 1024 * 1024,
                               AlignUp(std::max<size_t>(16ull * 1024 * 1024,
                                                        task_arena_peak_bytes_ * 2u + 8ull * 1024 * 1024),
                                       4ull * 1024 * 1024))
            : 0u;
        const size_t bump_limit = (mesh_limit > min_task_arena) ? (mesh_limit - min_task_arena) : 0u;
#ifdef MARIACHII_HOST_BUILD
        // Mixed passes already commit the arena. Respect the task reservation.
        if (replay_mesh_reserve && ind_bytes && fixed_bytes + ind_bytes < bump_limit) {
            const size_t available = pass_has_task
                ? bump_limit
                : std::min(bump_limit, std::max(max_bump_used, mesh_arena_.CommittedBytes()));
            ExpandMeshLists(pass_mesh_plan, fixed_bytes, ind_bytes, available);
        }
#endif
        size_t mesh_bump = 0u;
        double ind_scale = 1.0;
        if (ind_bytes > 0u && fixed_bytes + ind_bytes > bump_limit) {
            const size_t ind_avail = (bump_limit > fixed_bytes) ? (bump_limit - fixed_bytes) : 0u;
            ind_scale = static_cast<double>(ind_avail) / static_cast<double>(ind_bytes);
            static uint32_t s_scale_log = 0;
            if (s_scale_log < 8u) {
                ++s_scale_log;
                platform::Log("gpu_rec: MESH_ARENA_SCALE p=%u ind_scale=%.3f need=%.1f MiB avail=%.1f MiB",
                              p, ind_scale, static_cast<double>(fixed_bytes + ind_bytes) / (1024.0 * 1024.0),
                              static_cast<double>(bump_limit) / (1024.0 * 1024.0));
            }
        }
        for (const auto& item : pass_mesh_plan) {
            auto& ma = mesh_allocs[item.di];
            const auto* cp = item.cp;
            uint32_t groups = item.groups;
            if (item.is_indirect && ind_scale < 1.0) {
                groups = static_cast<uint32_t>(static_cast<double>(groups) * ind_scale);
                if (groups == 0u) groups = 1u;
            }
            if (item.is_task) {
                if (item.is_indirect) {
                    const size_t avail = (bump_limit > mesh_bump + 768u) ? (bump_limit - mesh_bump - 768u) : 0u;
                    const uint32_t max_g = (item.per_g > 0u) ? static_cast<uint32_t>(avail / item.per_g) : 0u;
                    if (groups > max_g) groups = max_g;
                    if (groups == 0u) {
                        ++mesh_drop_cnt;
                        continue;
                    }
                    ma.is_indirect = true;
                }
                ma.groups = groups;
                const size_t pay_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_payload_stride * 4u, 256u);
                const size_t off_sz = AlignUp(static_cast<size_t>(groups) * 4u, 256u);
                const size_t arg_sz = 256u;
                if (mesh_bump + pay_sz + off_sz + arg_sz <= bump_limit) {
                    ma.payload_off = mesh_bump; ma.payload_sz = pay_sz; mesh_bump += pay_sz;
                    ma.offsets_off = mesh_bump; ma.offsets_sz = off_sz; mesh_bump += off_sz;
                    ma.args_off = mesh_bump; mesh_bump += arg_sz;
                    mesh_args_off_[item.di] = ma.args_off;
                    any_task_frame = true;
                } else {
                    ++mesh_drop_cnt;
                }
            } else if (item.is_indirect) {
                const size_t blk_bytes = item.per_g;
                const size_t avail = (bump_limit > mesh_bump + 256u) ? (bump_limit - mesh_bump - 256u) : 0u;
                const uint32_t max_g = (blk_bytes > 0u) ? static_cast<uint32_t>(avail / blk_bytes) : 0u;
                const uint32_t cap_g = (groups < max_g) ? groups : max_g;
                const size_t out_sz = AlignUp(static_cast<size_t>(cap_g) * blk_bytes, 256u);
                if (cap_g > 0u && out_sz > 0u && mesh_bump + out_sz + 256u <= bump_limit) {
                    ma.groups = cap_g;
                    ma.is_indirect = true;
                    ma.out_off = mesh_bump;
                    ma.out_sz = out_sz;
                    mesh_bump += out_sz;
                    ma.args_off = mesh_bump;
                    mesh_bump += 256u;
                    mesh_args_off_[item.di] = ma.args_off;
                } else {
                    ++mesh_drop_cnt;
                }
            } else {
                ma.groups = groups;
                const size_t out_sz = AlignUp(static_cast<size_t>(groups) * cp->mesh_block_words * 4u, 256u);
                if (out_sz > 0u && mesh_bump + out_sz <= bump_limit) {
                    ma.out_off = mesh_bump;
                    ma.out_sz = out_sz;
                    mesh_args_off_[item.di] = ma.out_off;
                    mesh_bump += out_sz;
                } else if (out_sz > 0u) {
                    ++mesh_drop_cnt;
                }
            }
        }
        if (pass_has_task) {
            const size_t pass_task_off = AlignUp(mesh_bump, 256u);
            const size_t rem_limit = (mesh_limit > pass_task_off) ? (mesh_limit - pass_task_off) : 0u;
            const size_t target_task_sz = AlignUp(
                std::max<size_t>(16ull * 1024 * 1024,
                                 task_arena_peak_bytes_ * 2u + 8ull * 1024 * 1024),
                4ull * 1024 * 1024);
            const size_t pass_task_sz = (target_task_sz < rem_limit) ? target_task_sz : rem_limit;
            for (const auto& item : pass_mesh_plan) {
                if (item.is_task && mesh_args_off_[item.di] != UINT64_MAX) {
                    mesh_allocs[item.di].out_off = pass_task_off;
                    mesh_allocs[item.di].out_sz = pass_task_sz;
                }
            }
            const size_t task_end = pass_task_off + pass_task_sz;
            if (task_end > max_bump_used) max_bump_used = task_end;
        }
        if (mesh_bump > max_bump_used) max_bump_used = mesh_bump;
    }
    if (any_mesh_frame && max_bump_used > 0u) {
        if (!EnsureMeshArena() || !mesh_arena_.EnsureRangeCommitted(0u, max_bump_used)) {
            any_mesh_frame = false;
            any_task_frame = false;
            std::fill(mesh_args_off_.begin(), mesh_args_off_.end(), UINT64_MAX);
            for (auto& ma : mesh_allocs) ma.out_off = UINT64_MAX;
        }
    }
    if (mesh_drop_cnt > 0u) {
        static uint32_t s_mdrop_log = 0;
        if (s_mdrop_log < 8u) {
            ++s_mdrop_log;
            platform::Log("gpu_rec: MESH_ARENA_FULL dropped=%u bump=%zu/%zu",
                          mesh_drop_cnt, max_bump_used, mesh_limit);
        }
    }

    // Tight-pack draw descriptor sets inside this frame's half of desc_buf_ using each pipeline's
    // actual descriptor set size (cacheline-aligned so parallel CCX-1 workers never false-share).
    {
        const size_t desc_half_cap_plan = desc_buf_.Capacity() / kFramesInFlight;
        draw_desc_off_.assign(draws.size(), UINT32_MAX);
        size_t desc_plan_cursor = 0u;
        uint32_t prev_dp_id = 0u;
        const shader::CompiledPipeline* prev_dp_cp = nullptr;
        for (size_t di = 0; di < draws.size(); ++di) {
            const auto& d = draws[di];
            size_t need = desc_set_size_;
            if (d.pipeline_id > 0u) {
                const shader::CompiledPipeline* cp = (d.pipeline_id == prev_dp_id)
                                                         ? prev_dp_cp
                                                         : pipe_cache_.FindById(d.pipeline_id);
                prev_dp_id = d.pipeline_id;
                prev_dp_cp = cp;
                if (cp != nullptr) {
                    if (cp->ptr_list_fill.valid || cp->is_compute || cp->pipeline == VK_NULL_HANDLE) continue;
                    need = cp->desc_set_size;
                }
            } else if (d.vs_gpu_va != 0u || d.fs_gpu_va != 0u) {
                continue;
            }
            if (need == 0u) need = desc_align_;
            const size_t step = AlignUp(need, desc_align_);
            if (desc_plan_cursor + step <= desc_half_cap_plan && desc_plan_cursor <= UINT32_MAX) {
                draw_desc_off_[di] = static_cast<uint32_t>(desc_plan_cursor);
                desc_plan_cursor += step;
            } else {
                // Suppress both compute and graphics stages if a mesh-emul draw cannot fit.
                if (di < mesh_args_off_.size()) mesh_args_off_[di] = UINT64_MAX;
                if (di < mesh_allocs.size()) mesh_allocs[di].out_off = UINT64_MAX;
            }
        }
        draw_desc_bytes_ = desc_plan_cursor;
        if (draw_desc_bytes_ > 0u) {
            const size_t plan_slot_off = static_cast<size_t>(cur_slot_) * desc_half_cap_plan;
            if (!desc_buf_.EnsureRangeCommitted(plan_slot_off, draw_desc_bytes_)) {
                std::fill(draw_desc_off_.begin(), draw_desc_off_.end(), UINT32_MAX);
                draw_desc_bytes_ = 0u;
                std::fill(mesh_args_off_.begin(), mesh_args_off_.end(), UINT64_MAX);
                for (auto& ma : mesh_allocs) ma.out_off = UINT64_MAX;
            }
        }
    }

    // Plan GPU-side indirect draw argument clamping slots per pass so parallel Secondary-CB workers
    // bind clamped scratch offsets directly without splitting passes or modifying guest SSBOs.
    ind_clamp_cursor_ = 0u;
    ind_draw_off_.assign(draws.size(), UINT32_MAX);
    pass_ind_job_first_.assign(num_passes, 0u);
    pass_ind_job_count_.assign(num_passes, 0u);
    if (ind_clamp_pipe_ != VK_NULL_HANDLE && ind_clamp_buf_.MappedBase() != nullptr &&
        ctx_->CmdPushConstants != nullptr) {
        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
        auto* st_w = reinterpret_cast<uint32_t*>(ind_clamp_buf_.MappedBase() + ind_slot_base);
        st_w[0] = 0u;
        st_w[1] = 0u;
        if (draw_res != nullptr) {
            auto* jobs_cpu = reinterpret_cast<IndClampJob*>(
                ind_clamp_buf_.MappedBase() + ind_slot_base + kIndClampJobsBase);
            uint32_t prev_ic_pid = 0u;
            const shader::CompiledPipeline* prev_ic_cp = nullptr;
            for (uint32_t p = 0; p < num_passes; ++p) {
                pass_ind_job_first_[p] = ind_clamp_cursor_;
                const uint32_t d0 = passes[p].first_draw;
                const uint32_t d1 = d0 + passes[p].draw_count;
                for (uint32_t di = d0; di < d1 && di < draws.size() && di < draw_res->size(); ++di) {
                    const auto& dr = (*draw_res)[di];
                    if (!dr.indirect_gpu_va || dr.host_indirect_off == UINT64_MAX ||
                        dr.indirect_count_gpu_va != 0ull) continue;
                    const size_t cmd_sz = dr.indexed ? sizeof(VkDrawIndexedIndirectCommand) : sizeof(VkDrawIndirectCommand);
                    const size_t src_cap = dr.indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                    const uint64_t src_base = dr.indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase();
                    if (src_base == 0ull || dr.host_indirect_off > src_cap - cmd_sz) continue;
                    if (di < mesh_args_off_.size() && mesh_args_off_[di] != UINT64_MAX) continue;
                    const auto& d = draws[di];
                    if (d.pipeline_id > 0u) {
                        const auto* cp = (d.pipeline_id == prev_ic_pid)
                                             ? prev_ic_cp
                                             : pipe_cache_.FindById(d.pipeline_id);
                        prev_ic_pid = d.pipeline_id;
                        prev_ic_cp = cp;
                        if (cp && (cp->is_mesh_emul || cp->is_compute || cp->ptr_list_fill.valid)) continue;
                    }
                    uint32_t cap_or_tag = 0xfffffffeu; // non-indexed DrawArraysIndirect tag
                    if (dr.indexed) {
                        const size_t ib_bytes = dr.ib_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                        if (dr.host_ib_off >= ib_bytes) continue;
                        size_t avail_bytes = ib_bytes - dr.host_ib_off;
                        if (dr.ib_limit_bytes > 0u && static_cast<size_t>(dr.ib_limit_bytes) < avail_bytes) {
                            avail_bytes = static_cast<size_t>(dr.ib_limit_bytes);
                        }
                        const uint64_t idx64 = avail_bytes / (dr.ib_format == 2u ? 4u : 2u);
                        cap_or_tag = (idx64 >= 0xfffffffdu) ? 0xfffffffdu : static_cast<uint32_t>(idx64);
                    }
                    if (ind_clamp_cursor_ >= kMaxIndClampCmds) break;
                    const uint64_t src_va = src_base + dr.host_indirect_off;
                    const uint32_t cmd_idx = ind_clamp_cursor_++;
                    jobs_cpu[cmd_idx] = {src_va, cmd_idx * 8u, cap_or_tag};
                    ind_draw_off_[di] = static_cast<uint32_t>(kIndClampOutBase + cmd_idx * 32u);
                    ++pass_ind_job_count_[p];
                }
            }
        }
    }

    // Split large passes (> 48 draws) into parallel Secondary-CB chunks, and split mixed depth-write /
    // depth-sample passes cleanly at rw<->ro boundaries so RADV HTILE barriers execute between them!
    pass_chunk_count_ = 0;
    for (uint32_t p = 0; p < num_passes; ++p) {
        pass_chunk_first_[p] = static_cast<uint16_t>(pass_chunk_count_);
        const uint32_t dc = passes[p].draw_count;
        // Load operations and clear rectangles run in the primary. Empty
        // secondaries would inherit attachments that layered clears can omit.
        if (!dc) {
            pass_chunk_len_[p] = 0;
            continue;
        }
        const uint32_t rem_passes = num_passes - p - 1u;
        const uint32_t max_for_p = (kMaxSecChunksPerFrame > pass_chunk_count_ + rem_passes)
                                       ? (kMaxSecChunksPerFrame - pass_chunk_count_ - rem_passes)
                                       : 1u;
        bool has_depth_fb_split = false;
        const bool may_depth_sample = (p >= pass_has_depth_sample_.size() || pass_has_depth_sample_[p] != 0u);
        if (passes[p].zeta_va != 0 && dc > 1u && max_for_p >= 2u && may_depth_sample) {
            bool saw_wr_z = false;
            const uint64_t p_zva = passes[p].zeta_va;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = (d0 + dc <= draws.size()) ? (d0 + dc) : static_cast<uint32_t>(draws.size());
            for (uint32_t di = d0; di < d1; ++di) {
                const auto& drw = draws[di];
                const bool wr_z = ((drw.draw_flags & 2u) != 0u) && ((drw.draw_flags & 4u) != 0u);
                if (wr_z) {
                    saw_wr_z = true;
                } else if (saw_wr_z) {
                    uint32_t bc = 0u;
                    const DrawBoundSlot* db = MutableDrawBoundsFor(di, &bc);
                    if (db != nullptr) {
                        for (uint32_t bi = 0u; bi < bc; ++bi) {
                            const auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a));
                            if (ct >= &depth_pool_[0].tex && ct <= &depth_pool_[kMaxDepthSlots - 2u].tex_array &&
                                ct->gpu_va == p_zva) {
                                has_depth_fb_split = true;
                                break;
                            }
                        }
                    }
                    if (has_depth_fb_split) break;
                }
            }
        }
        if (has_depth_fb_split) {
            const uint64_t p_zva = passes[p].zeta_va;
            const uint32_t d0 = passes[p].first_draw;
            const uint32_t d1 = (d0 + dc <= draws.size()) ? (d0 + dc) : static_cast<uint32_t>(draws.size());
            uint8_t cur_ro = 0u;
            uint32_t run_start = d0;
            uint16_t made = 0;
            auto emit_run = [&](uint32_t rstart, uint32_t rcnt, uint8_t ro_flag) {
                if (rcnt == 0u) return;
                uint32_t kChunkDraws = frame_hot_cfg_.stage2_chunk_draws;
#ifndef MARIACHII_PUBLIC_BUILD
                {
                    bool hot_ok = false;
                    uint32_t ov = 0u;
                    MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                               hot::HotReaderId::RenderThread, pick_chunk_draws,
                                               hot_ok, ov, rcnt, worker_count);
                    if (hot_ok && ov >= 16u && ov <= 512u) kChunkDraws = ov;
                }
#endif
                if (kChunkDraws < 16u) kChunkDraws = 16u;
                if (kChunkDraws > 512u) kChunkDraws = 512u;
                uint32_t off = 0u;
                while (off < rcnt) {
                    const uint32_t avail = (max_for_p > made) ? (max_for_p - made) : 1u;
                    const uint32_t rem = rcnt - off;
                    const uint32_t take = (avail <= 1u || rem <= kChunkDraws) ? rem : kChunkDraws;
                    pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), rstart + off, take, ro_flag};
                    off += take;
                    ++made;
                }
            };
            for (uint32_t di = d0; di < d1; ++di) {
                const auto& drw = draws[di];
                const bool wr_z = ((drw.draw_flags & 2u) != 0u) && ((drw.draw_flags & 4u) != 0u);
                bool samp_z = false;
                if (!wr_z) {
                    uint32_t bc = 0u;
                    const DrawBoundSlot* db = MutableDrawBoundsFor(di, &bc);
                    if (db != nullptr) {
                        for (uint32_t bi = 0u; bi < bc; ++bi) {
                            const auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a));
                            if (ct >= &depth_pool_[0].tex && ct <= &depth_pool_[kMaxDepthSlots - 2u].tex_array &&
                                ct->gpu_va == p_zva) {
                                samp_z = true;
                                break;
                            }
                        }
                    }
                }
                const uint8_t want_ro = wr_z ? 0u : (samp_z ? 1u : cur_ro);
                if (want_ro != cur_ro && di > run_start && made + 1u < max_for_p) {
                    emit_run(run_start, di - run_start, cur_ro);
                    run_start = di;
                    cur_ro = want_ro;
                } else if (di == run_start) {
                    cur_ro = want_ro;
                }
            }
            emit_run(run_start, d1 - run_start, cur_ro);
            pass_chunk_len_[p] = made;
        } else {
            uint32_t kChunkDraws = frame_hot_cfg_.stage2_chunk_draws;
#ifndef MARIACHII_PUBLIC_BUILD
            {
                bool hot_ok = false;
                uint32_t ov = 0u;
                MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::Stage2Sched, hot::HotStage2Ops,
                                           hot::HotReaderId::RenderThread, pick_chunk_draws,
                                           hot_ok, ov, dc, worker_count);
                if (hot_ok && ov >= 16u && ov <= 512u) kChunkDraws = ov;
            }
#endif
            if (kChunkDraws < 16u) kChunkDraws = 16u;
            if (kChunkDraws > 512u) kChunkDraws = 512u;
            if (dc <= kChunkDraws || max_for_p <= 1u) {
                pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), passes[p].first_draw, dc, 0u};
                pass_chunk_len_[p] = 1u;
            } else {
                uint32_t n_chunks = (dc + kChunkDraws - 1u) / kChunkDraws;
                if (n_chunks > max_for_p) n_chunks = max_for_p;
                const uint32_t per_c = (dc + n_chunks - 1u) / n_chunks;
                uint32_t off = 0;
                uint16_t made = 0;
                while (off < dc) {
                    const uint32_t cnt = (dc - off < per_c) ? (dc - off) : per_c;
                    pass_chunks_[pass_chunk_count_++] = {static_cast<uint16_t>(p), passes[p].first_draw + off, cnt, 0u};
                    off += cnt;
                    ++made;
                }
                pass_chunk_len_[p] = made;
            }
        }
        // Split Stage-2 secondary CB chunks at first self-sampling draw so mid-pass RT/depth
        // snapshots copy rendered draws [first_draw, first_self_sample_draw) before decals sample them.
        if (p < pass_first_self_sample_draw_.size() &&
            (passes[p].self_sample_rt || passes[p].self_sample_rt_mask != 0u || passes[p].self_sample_depth) &&
            pass_chunk_len_[p] < max_for_p) {
            const uint32_t split_d = pass_first_self_sample_draw_[p];
            if (split_d > passes[p].first_draw && split_d < passes[p].first_draw + dc) {
                const uint32_t start = pass_chunk_first_[p];
                for (uint32_t ci = start; ci < pass_chunk_count_; ++ci) {
                    auto& chunk = pass_chunks_[ci];
                    const uint32_t end = chunk.first_draw + chunk.draw_count;
                    if (split_d <= chunk.first_draw || split_d >= end) continue;
                    for (uint32_t j = pass_chunk_count_; j > ci; --j) pass_chunks_[j] = pass_chunks_[j - 1];
                    chunk.draw_count = split_d - chunk.first_draw;
                    pass_chunks_[ci + 1].first_draw = split_d;
                    pass_chunks_[ci + 1].draw_count = end - split_d;
                    ++pass_chunk_count_;
                    ++pass_chunk_len_[p];
                    break;
                }
            }
        }
#ifdef MARIACHII_HOST_BUILD
        // Split only the recording ranges. Keep the draw list and pass identities intact.
        if (compare_targets && replay_depth.pass == p) {
            const uint32_t start = pass_chunk_first_[p];
            for (uint32_t k = 0; k < replay_depth.count && pass_chunk_len_[p] < max_for_p; ++k) {
                const uint32_t cut = passes[p].first_draw + replay_depth.first + k * replay_depth.step;
                for (uint32_t ci = start; ci < pass_chunk_count_; ++ci) {
                    auto& chunk = pass_chunks_[ci];
                    const uint32_t end = chunk.first_draw + chunk.draw_count;
                    if (cut <= chunk.first_draw || cut >= end) continue;
                    for (uint32_t j = pass_chunk_count_; j > ci; --j) pass_chunks_[j] = pass_chunks_[j - 1];
                    chunk.draw_count = cut - chunk.first_draw;
                    pass_chunks_[ci + 1].first_draw = cut;
                    pass_chunks_[ci + 1].draw_count = end - cut;
                    ++pass_chunk_count_;
                    ++pass_chunk_len_[p];
                    break;
                }
            }
        }
#endif
    }
    for (uint32_t ci = 0; ci < pass_chunk_count_; ++ci) {
        pass_chunk_ready_[ci].store(0u, std::memory_order_relaxed);
        chunk_occ_first_[ci] = 0u;
        chunk_occ_cnt_[ci] = 0u;
        chunk_submitted_[ci] = 0u;
    }
    chunk_occ_spans_.clear();
    total_occ_qslots_ = 0u;
    slot_occ_qslots_[cur_slot_] = 0u;
    pending_occ_queries_[cur_slot_].clear();
    if (occ_queries != nullptr && occ_queries->queries != nullptr && !occ_queries->queries->empty() &&
        occ_query_pool_ != VK_NULL_HANDLE && ctx_->CmdResetQueryPool != nullptr &&
        ctx_->CmdBeginQuery != nullptr && ctx_->CmdEndQuery != nullptr) {
        const auto& qs = *occ_queries->queries;
        const size_t n_spans = (occ_queries->spans != nullptr) ? occ_queries->spans->size() : 0u;
        static std::vector<uint32_t> s_sp_qfirst;
        static std::vector<uint32_t> s_sp_qend;
        static std::vector<uint8_t> s_sp_ovf;
        s_sp_qfirst.assign(n_spans, UINT32_MAX);
        s_sp_qend.assign(n_spans, 0u);
        s_sp_ovf.assign(n_spans, 0u);
        if (n_spans > 0u) {
            const auto& spans = *occ_queries->spans;
            size_t si = 0u;
            for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
                chunk_occ_first_[ci] = static_cast<uint32_t>(chunk_occ_spans_.size());
                const auto& ch = pass_chunks_[ci];
                const auto& pb = passes[ch.pass_idx];
                if (pb.width == 0u || pb.height == 0u || ch.draw_count == 0u) continue;
                const uint32_t c0 = ch.first_draw;
                const uint32_t c1 = c0 + ch.draw_count;
                while (si < n_spans && spans[si].first_draw + spans[si].draw_count <= c0) ++si;
                for (size_t sj = si; sj < n_spans; ++sj) {
                    const uint32_t s0 = spans[sj].first_draw;
                    const uint32_t s1 = s0 + spans[sj].draw_count;
                    if (s0 >= c1) break;
                    const uint32_t ov0 = (s0 > c0) ? s0 : c0;
                    const uint32_t ov1 = (s1 < c1) ? s1 : c1;
                    if (ov1 > ov0) {
                        if (total_occ_qslots_ < kMaxOccQueries) {
                            const uint32_t qslot = total_occ_qslots_++;
                            if (s_sp_qfirst[sj] == UINT32_MAX) s_sp_qfirst[sj] = qslot;
                            s_sp_qend[sj] = qslot + 1u;
                            chunk_occ_spans_.push_back({ov0, ov1, qslot});
                            ++chunk_occ_cnt_[ci];
                        } else {
                            s_sp_ovf[sj] = 1u;
                        }
                    }
                    if (s1 <= c1) si = sj + 1u;
                }
            }
        }
        pending_occ_queries_[cur_slot_].reserve(qs.size());
        for (const auto& q : qs) {
            uint32_t qlo = UINT32_MAX, qhi = 0u;
            bool ovf = false;
            const uint32_t sp_end = (q.first_span + q.span_count <= n_spans)
                                        ? (q.first_span + q.span_count)
                                        : static_cast<uint32_t>(n_spans);
            for (uint32_t k = q.first_span; k < sp_end; ++k) {
                if (s_sp_ovf[k] != 0u) ovf = true;
                if (s_sp_qfirst[k] != UINT32_MAX) {
                    if (s_sp_qfirst[k] < qlo) qlo = s_sp_qfirst[k];
                    if (s_sp_qend[k] > qhi) qhi = s_sp_qend[k];
                } else if (occ_queries->spans != nullptr && (*occ_queries->spans)[k].draw_count > 0u) {
                    ovf = true;
                }
            }
            PendingOccQuery pq{};
            pq.guest_va = q.guest_va;
            pq.first_slot = (qlo < qhi) ? qlo : 0u;
            pq.slot_count = (qlo < qhi) ? (qhi - qlo) : 0u;
            pq.span_count = q.span_count;
            pq.long_report = q.long_report;
            pq.overflow = ovf;
            pending_occ_queries_[cur_slot_].push_back(pq);
        }
        slot_occ_qslots_[cur_slot_] = total_occ_qslots_;
        for (uint32_t qs_i = 0u; qs_i < total_occ_qslots_; ++qs_i) {
            occ_qslot_state_[qs_i].store(0u, std::memory_order_relaxed);
            occ_qslot_valid_[cur_slot_][qs_i] = 0u;
        }
        if (total_occ_qslots_ > 0u && occ_readback_buf_.MappedBase() != nullptr) {
            std::memset(occ_readback_buf_.MappedBase() + static_cast<size_t>(cur_slot_) * kOccReadbackSlotBytes,
                        0, static_cast<size_t>(total_occ_qslots_) * 16u);
        }
    }

    if (++worker_desc_epoch_ == 0u) {
        for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
            for (auto& e : workers_[wi].desc_set_cache) e = {};
        }
        worker_desc_epoch_ = 1u;
    }
    // Dispatch parallel pass-chunk recording to background workers 1..(worker_count-1) while render_thread records primary_cb_
    // and steals unclaimed secondary chunks on workers_[0] whenever it would otherwise spin waiting!
    // Respects stage2_workers=1 (rec_bg_workers=0: single-threaded recording on Worker 0, zero background wakes).
    const uint32_t rec_active = worker_count;
    const uint32_t rec_bg_workers = (rec_active > 1u) ? (rec_active - 1u) : 0u;
    cur_passes_ = &passes;
    cur_draws_ = &draws;
    cur_draw_res_ = draw_res;
    job_kind_.store(static_cast<uint32_t>(WorkerJobKind::RecordPasses), std::memory_order_relaxed);
    next_pass_.store(0, std::memory_order_relaxed);
    active_workers_.store(rec_active, std::memory_order_relaxed);
    completed_workers_.Reset();
    if (rec_bg_workers > 0u) {
        WakeWorkers();
    }
    bool w0_pool_ok = false;
    uint32_t w0_local_cb = 0u;
    if (pass_chunk_count_ > 0u && workers_[0].pools[cur_slot_] != VK_NULL_HANDLE) {
        const VkResult w0_res = ctx_->ResetCommandPool(ctx_->device, workers_[0].pools[cur_slot_], 0);
        if (w0_res != VK_SUCCESS && w0_res != VK_ERROR_OUT_OF_HOST_MEMORY && w0_res != VK_ERROR_OUT_OF_DEVICE_MEMORY) {
            VkContext::StopOnGpuError("reset worker0 command pool", w0_res);
        }
        w0_pool_ok = (w0_res == VK_SUCCESS);
    }
    const DrawResources* const w0_res_base =
        (draw_res != nullptr && draw_res->size() == draws.size()) ? draw_res->data() : nullptr;

    const uint64_t frame_seq = next_present_seq_;
    const uint64_t primary_begin_ns = platform::NowNs();
    timeline::Set(frame_seq, timeline::PrimaryBegin, primary_begin_ns);
    // While workers record secondary CBs in parallel, prepare primary CB prologue
    ctx_->BeginOneShot(primary_pool_, primary_cb_);

    ctx_->CmdResetQueryPool(primary_cb_, query_pool_, 0, do_gpu_prof ? kGpuProfileQueryCap : 2u);
#ifndef MARIACHII_PUBLIC_BUILD
    const uint32_t sim_gpu_scale_pct = frame_hot_cfg_.sim_gpu_scale_pct;
    if (sim_gpu_scale_pct > 100u) {
        ctx_->CmdResetQueryPool(primary_cb_, query_pool_, kSimGpuTsCut, 5u);
    }
    uint32_t sim_pre_copies_emitted = 0u;
    uint32_t sim_total_copies_planned = 0u;
#endif
    bool mid_cpu_rb_emitted = false;
    bool occ_copied_at_mid_rb = false;
    bool mid_rb_include_occ = false;
    uint32_t mid_cpu_rb_cut_cs = UINT32_MAX;
    uint32_t mid_cpu_rb_cut_pass = UINT32_MAX;
    bool want_mid_cpu_rb = false;
    {
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
        slot_mid_rb_max_cs_[cur_slot_] = UINT32_MAX;
        const bool sync_wait_early =
            (!use_wsi || do_shot || live_pass_draws >= 0 || live_cs_info_va != 0 || do_gpu_prof);
        const bool fg_may_decouple =
            (use_wsi && !sync_wait_early && blit_wsi_early &&
             wsi_frames_presented_ >= 1u && present_pace_fn_ != nullptr &&
             framegen_ != nullptr && framegen_->IsEnabled());
        const uint32_t cut_cs = slot_cpu_rb_last_cs_[cur_slot_];
        if (frame_hot_cfg_.readback_event != 0u && !sync_wait_early && !fg_may_decouple &&
            cpu_rb_event_[cur_slot_] != VK_NULL_HANDLE &&
            ctx_->ResetEvent != nullptr && ctx_->CmdSetEvent != nullptr &&
            HasCpuVisibleSsboReadbacks(cur_slot_) &&
            computes != nullptr && computes->size() >= 2u &&
            slot_cpu_rb_first_cs_[cur_slot_] != UINT32_MAX &&
            cut_cs != UINT32_MAX && cut_cs + 1u < computes->size() &&
            ((*computes)[cut_cs].before_pass_index < passes.size() || cut_cs + 1u < computes->size())) {
            bool all_covered = true;
            bool any_small_cpu_vis = false;
            for (const uint32_t idx : pending_ssbo_readback_[cur_slot_]) {
                if (idx >= ssbo_entries_.size()) continue;
                const auto& e = ssbo_entries_[idx];
                if (!e.gpu_written || e.host_va[0] == 0 || e.cpu_no_access) continue;
                bool is_cpu_vis = true;
                if (e.cached_vidx != UINT32_MAX) {
                    if (const auto* ve = mem_versions_.Entry(e.cached_vidx)) {
                        is_cpu_vis = (ve->vis_class != VisibilityClass::GpuOnly);
                    }
                }
                if (!is_cpu_vis) continue;
                if (e.UsesLargeShadow() || e.size > 65536u ||
                    e.last_gpu_write_cs_idx == UINT32_MAX || e.last_gpu_write_cs_idx > cut_cs) {
                    all_covered = false;
                    break;
                }
                any_small_cpu_vis = true;
            }
            if (all_covered && any_small_cpu_vis) {
                bool all_occ_before_cut = true;
                uint32_t max_occ_pass = 0u;
                if (total_occ_qslots_ > 0u) {
                    const uint32_t cut_pass = (*computes)[cut_cs].before_pass_index;
                    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
                        if (chunk_occ_cnt_[ci] > 0u) {
                            const uint32_t pidx = pass_chunks_[ci].pass_idx;
                            if (pidx >= cut_pass) {
                                all_occ_before_cut = false;
                                if (pidx > max_occ_pass) max_occ_pass = pidx;
                            }
                        }
                    }
                }
                if (all_occ_before_cut || frame_hot_cfg_.sync_mode >= 1u) {
                    std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
                    if (ctx_->ResetEvent(ctx_->device, cpu_rb_event_[cur_slot_]) == VK_SUCCESS) {
                        want_mid_cpu_rb = true;
                        mid_cpu_rb_cut_cs = cut_cs;
                        mid_rb_include_occ = all_occ_before_cut;
                    }
                } else if (max_occ_pass + 2u < passes.size()) {
                    std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
                    if (ctx_->ResetEvent(ctx_->device, cpu_rb_event_[cur_slot_]) == VK_SUCCESS) {
                        want_mid_cpu_rb = true;
                        mid_cpu_rb_cut_pass = max_occ_pass;
                        mid_rb_include_occ = true;
                    }
                }
            }
        }
        if (!want_mid_cpu_rb && frame_hot_cfg_.readback_event != 0u && !sync_wait_early && !fg_may_decouple &&
            cpu_rb_event_[cur_slot_] != VK_NULL_HANDLE &&
            ctx_->ResetEvent != nullptr && ctx_->CmdSetEvent != nullptr &&
            !HasCpuVisibleSsboReadbacks(cur_slot_) && total_occ_qslots_ > 0u && passes.size() >= 4u) {
            uint32_t max_occ_pass = 0u;
            bool any_occ_chunk = false;
            for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
                if (chunk_occ_cnt_[ci] > 0u) {
                    const uint32_t pidx = pass_chunks_[ci].pass_idx;
                    if (!any_occ_chunk || pidx > max_occ_pass) max_occ_pass = pidx;
                    any_occ_chunk = true;
                }
            }
            if (any_occ_chunk && max_occ_pass + 2u < passes.size()) {
                std::lock_guard<std::mutex> guard(fence_wait_mtx_[cur_slot_]);
                if (ctx_->ResetEvent(ctx_->device, cpu_rb_event_[cur_slot_]) == VK_SUCCESS) {
                    want_mid_cpu_rb = true;
                    mid_cpu_rb_cut_pass = max_occ_pass;
                    mid_rb_include_occ = true;
                }
            }
        }
    }
    if (total_occ_qslots_ > 0u && occ_query_pool_ != VK_NULL_HANDLE) {
        ctx_->CmdResetQueryPool(primary_cb_, occ_query_pool_, 0u, total_occ_qslots_);
    }
    ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, 0);
    {
        // Serialize Frame N's GPU reads/writes on shared ssbo_pool_ (indirect args, compacted IBs,
        // compute/GS SSBOs) before Frame N+1 begins transfer/compute/graphics writes to ssbo_pool_.
        VkMemoryBarrier fmb{};
        fmb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        fmb.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                            VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            (ctx_->has_transform_feedback
                                 ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                 : 0u);
        fmb.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                            VK_ACCESS_INDEX_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                            (ctx_->has_transform_feedback
                                 ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                 : 0u);
        ctx_->CmdPipelineBarrier(primary_cb_,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                     VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                 0, 1, &fmb, 0, nullptr, 0, nullptr);
    }
    if (!pending_cpu_ssbo_patches_.empty() && ctx_->CmdUpdateBuffer != nullptr) {
        size_t pi = 0;
        const size_t pc = pending_cpu_ssbo_patches_.size();
        static std::vector<uint32_t> s_patch_run;
        while (pi < pc) {
            const size_t base_off = pending_cpu_ssbo_patches_[pi].host_off;
            s_patch_run.clear();
            s_patch_run.push_back(pending_cpu_ssbo_patches_[pi].value);
            ++pi;
            while (pi < pc && s_patch_run.size() < 16384u &&
                   pending_cpu_ssbo_patches_[pi].host_off == base_off + s_patch_run.size() * 4u) {
                s_patch_run.push_back(pending_cpu_ssbo_patches_[pi].value);
                ++pi;
            }
            ctx_->CmdUpdateBuffer(primary_cb_, ssbo_pool_.Handle(), base_off,
                                  s_patch_run.size() * 4u, s_patch_run.data());
        }
        // Record exact pre-shader GPU SSBO state AFTER prev_slot readback drained and BEFORE this frame's
        // shaders execute so DrainCompletedSsboReadbacksForSlot diffs strictly against true GPU mutations.
        if (deferred_prev_drain_slot_ != UINT32_MAX) {
            defer_patch_shadow_commit_ = true;
        } else {
            for (const auto& p : pending_cpu_ssbo_patches_) {
                if (p.entry_idx < ssbo_entries_.size()) {
                    auto& se = ssbo_entries_[p.entry_idx];
                    if (se.UsesLargeShadow()) {
                        if (se.large_shadow) {
                            if (auto* pg = se.large_shadow->FindPage(p.word_idx >> kSsboHashBlockShift)) {
                                const uint32_t lw = p.word_idx & (kLargeSsboPageWords - 1u);
                                if (lw < pg->word_count) {
                                    pg->gpu_words[lw] = p.value;
                                    pg->block_hash.valid = false;
                                    pg->shadow_flags[lw] &= static_cast<uint8_t>(
                                        ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
                                }
                            }
                        }
                        continue;
                    }
                    if (p.word_idx < se.gpu_words.size()) {
                        se.gpu_words[p.word_idx] = p.value;
                        se.InvalidateBlockHash(p.word_idx);
                    }
                    if (p.word_idx < se.shadow_flags.size()) {
                        se.shadow_flags[p.word_idx] &= static_cast<uint8_t>(
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordGpuWrote));
                    }
                }
            }
            pending_cpu_ssbo_patches_.clear();
        }
        VkMemoryBarrier pmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_TRANSFER_WRITE_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                     VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                     VK_PIPELINE_STAGE_VERTEX_INPUT_BIT,
                                 0, 1, &pmb, 0, nullptr, 0, nullptr);
    }

    VkImage target_image = (use_wsi && !blit_wsi_early) ? ctx_->swapchain_images[swap_idx] : rt_image_;
    VkImageView target_view = (use_wsi && !blit_wsi_early) ? ctx_->swapchain_views[swap_idx] : rt_view_;

    if ((use_wsi && !blit_wsi_early) || (!use_wsi && !rt_initialized_layout_)) {
        VkImageMemoryBarrier bar{};
        bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        bar.image = target_image;
        bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &bar);
        if (!use_wsi) rt_initialized_layout_ = true;
    }

    if (!depth_initialized_layout_ && depth_image_ != VK_NULL_HANDLE) {
        VkImageMemoryBarrier dbar{};
        dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        dbar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        dbar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        dbar.image = depth_image_;
        dbar.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
        dbar.dstAccessMask = attachment_access(true, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &dbar);
        depth_initialized_layout_ = true;
    }

    const bool do_pixel_verify = do_shot;

    // Overlap primary CB recording with CCX-1 workers (each pass waits only on its own pass_chunk_ready_!)
    const uint64_t t_wjoin = (wsi_frames_presented_ == 2699u) ? platform::NowNs() : 0ull;

    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        depth_pool_[s].layer_used_mask = 0;
        depth_pool_[s].copied_base_depth = false;
    }
    if ((any_task_frame || any_mesh_frame) && ctx_->CmdFillBuffer != nullptr) {
        ctx_->CmdFillBuffer(primary_cb_, mesh_counter_.Handle(), counter_slot_base, counter_slot_bytes, 0u);
        VkMemoryBarrier fb{};
        fb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        fb.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        fb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 1, &fb, 0, nullptr, 0, nullptr);
    }
    auto find_depth_slot = [&](uint64_t zva, uint32_t w, uint32_t h,
                               VkFormat want_fmt = VK_FORMAT_UNDEFINED) -> int {
        if (zva == 0) return -1;
        uint32_t zw = w >= 16u ? w : kDefaultRtDimW;
        uint32_t zh = h >= 16u ? h : kDefaultRtDimH;
        if (zw > kMaxRtDimW) zw = kMaxRtDimW;
        if (zh > kMaxRtDimH) zh = kMaxRtDimH;
        int fallback = -1;
        int fmt_fallback = -1;
        for (uint32_t s = 0; s < depth_pool_active_; ++s) {
            if (depth_pool_[s].zeta_va == zva && depth_pool_[s].image != VK_NULL_HANDLE &&
                depth_pool_[s].view != VK_NULL_HANDLE) {
                const bool fmt_ok = (want_fmt == VK_FORMAT_UNDEFINED || depth_pool_[s].vk_fmt == want_fmt);
                if (depth_pool_[s].width == zw && depth_pool_[s].height == zh && fmt_ok) return static_cast<int>(s);
                if (fmt_ok && fmt_fallback < 0) fmt_fallback = static_cast<int>(s);
                if (fallback < 0) fallback = static_cast<int>(s);
            }
        }
        return (fmt_fallback >= 0) ? fmt_fallback : fallback;
    };

    const bool blit_wsi =
        ((use_wsi && ctx_->swapchain_can_transfer_dst) || force_readback_) && (ctx_->CmdBlitImage != nullptr);
    const bool allow_rt_pool = use_wsi || force_readback_ || ctx_->has_swapchain;
    const bool swap_in_rt_pool = blit_wsi || (ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst);
    // Per-frame 512-bucket chained hash index over rt_pool_[0..rt_pool_active_-1] (zero stale risk).
    int16_t rt_ht_head[512];
    int16_t rt_ht_next[kMaxRtSlots];
    std::memset(rt_ht_head, -1, sizeof(rt_ht_head));
    for (int32_t si = static_cast<int32_t>(rt_pool_active_) - 1; si >= 0; --si) {
        const uint64_t rva_i = rt_pool_[si].rt_va;
        if (rva_i != 0 && rt_pool_[si].image != VK_NULL_HANDLE && rt_pool_[si].view != VK_NULL_HANDLE) {
            const uint32_t b = static_cast<uint32_t>(((rva_i >> 12) ^ (rva_i >> 21)) & 511u);
            rt_ht_next[si] = rt_ht_head[b];
            rt_ht_head[b] = static_cast<int16_t>(si);
        } else {
            rt_ht_next[si] = -1;
        }
    }
    auto find_rt_slot = [&](uint64_t rva, uint32_t w, uint32_t h, VkFormat want_fmt = VK_FORMAT_UNDEFINED,
                            bool prefer_largest = false) -> int {
        if (!allow_rt_pool || (!swap_in_rt_pool && rva == swapchain_rt_va_)) return -1;
        if (rva == 0) return static_cast<int>(kMaxRtSlots - 1u);
        uint32_t nw = w == 0u ? kRtWidth : (w > kMaxRtDimW ? kMaxRtDimW : w);
        uint32_t nh = h == 0u ? kRtHeight : (h > kMaxRtDimH ? kMaxRtDimH : h);
        int size_fallback = -1;
        int fallback = -1;
        bool best_active = false;
        uint64_t best_render_frame = 0;
        uint64_t best_area = 0;
        const uint32_t b = static_cast<uint32_t>(((rva >> 12) ^ (rva >> 21)) & 511u);
        for (int16_t hs = rt_ht_head[b]; hs >= 0; hs = rt_ht_next[hs]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (rt_pool_[s].rt_va == rva) {
                const bool fmt_ok = RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt);
                if (!prefer_largest && rt_pool_[s].width == nw && rt_pool_[s].height == nh) {
                    if (fmt_ok) return static_cast<int>(s);
                    if (size_fallback < 0) size_fallback = static_cast<int>(s);
                }
                const bool is_active = rt_pool_[s].used_this_frame;
                const uint64_t rframe = rt_pool_[s].last_render_frame;
                const uint64_t area = static_cast<uint64_t>(rt_pool_[s].width) * rt_pool_[s].height;
                const bool better_largest =
                    (is_active != best_active)
                        ? is_active
                        : ((rframe != best_render_frame) ? (rframe > best_render_frame) : (area > best_area));
                if (fallback < 0 || (prefer_largest && better_largest)) {
                    fallback = static_cast<int>(s);
                    best_active = is_active;
                    best_render_frame = rframe;
                    best_area = area;
                }
            }
        }
        if (size_fallback >= 0) return size_fallback;
        return (fallback >= 0) ? fallback : static_cast<int>(kMaxRtSlots - 1u);
    };

    // Compact dirty-written slot lists turn O(passes * pool_active) layout scans into O(dirty) + batched barriers.
    uint16_t dirty_rt_list[kMaxRtSlots]{};
    uint32_t dirty_rt_cnt = 0u;
    // A history texture can be sampled before the first pass that populates it.
    // Recycled backing has no defined pixels. Use the same initial value as a
    // first attachment load, or the existing opaque default for compute.
    auto initialize_rt = [&](RtSlot& rt, bool opaque) {
        if (!ctx_->CmdClearColorImage) return;
        VkImageMemoryBarrier clear{};
        clear.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        clear.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        clear.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        clear.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        clear.image = rt.image;
        clear.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &clear);
        VkClearColorValue value{};
        if (opaque && !tegra::IsIntegerVkFormat(rt.vk_fmt)) value.float32[3] = 1.0f;
        ctx_->CmdClearColorImage(primary_cb_, rt.image, clear.newLayout, &value, 1, &clear.subresourceRange);
        rt.layout = clear.newLayout;
    };
    uint8_t in_dirty_rt[kMaxRtSlots]{};
    auto mark_dirty_rt = [&](uint32_t s) {
        if (s < kMaxRtSlots && !in_dirty_rt[s]) {
            in_dirty_rt[s] = 1u;
            dirty_rt_list[dirty_rt_cnt++] = static_cast<uint16_t>(s);
        }
    };
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        auto& rt = rt_pool_[s];
        if (rt.image && rt.first_use.NeedsInitialLoad(rt.layout)) {
            initialize_rt(rt, false);
        }
        if (rt_pool_[s].image != VK_NULL_HANDLE &&
            (rt_pool_[s].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
             rt_pool_[s].layout == VK_IMAGE_LAYOUT_GENERAL ||
             rt_pool_[s].layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)) {
            mark_dirty_rt(s);
        }
    }
    uint16_t dirty_vol_list[kMaxVolSlots]{};
    uint32_t dirty_vol_cnt = 0u;
    uint8_t in_dirty_vol[kMaxVolSlots]{};
    auto mark_dirty_vol = [&](uint32_t vs) {
        if (vs < kMaxVolSlots && !in_dirty_vol[vs]) {
            in_dirty_vol[vs] = 1u;
            dirty_vol_list[dirty_vol_cnt++] = static_cast<uint16_t>(vs);
        }
    };
    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].image != VK_NULL_HANDLE &&
            (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED ||
             vol_pool_[vs].layout == VK_IMAGE_LAYOUT_GENERAL ||
             vol_pool_[vs].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL)) {
            mark_dirty_vol(vs);
        }
    }
    uint16_t dirty_depth_list[kMaxDepthSlots]{};
    uint32_t dirty_depth_cnt = 0u;
    uint8_t in_dirty_depth[kMaxDepthSlots]{};
    auto mark_dirty_depth = [&](uint32_t ds) {
        if (ds < kMaxDepthSlots && !in_dirty_depth[ds]) {
            in_dirty_depth[ds] = 1u;
            dirty_depth_list[dirty_depth_cnt++] = static_cast<uint16_t>(ds);
        }
    };
    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].image != VK_NULL_HANDLE &&
            depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
            mark_dirty_depth(ds);
        }
    }

    // Helper: execute ordered Pillar 3 GPU-to-GPU Fermi2D blits & MaxwellDMA copies/clears on primary_cb_!
    pending_copy_readback_[cur_slot_].clear();
    copy_readback_cursor_ = 0u;
    size_t next_gpu_copy_idx = 0;
    uint32_t gpu_copies_exec_frame = 0;
    auto enqueue_image_readback = [&](VkImage img, VkImageLayout& cur_layout,
                                      VkImageSubresourceRange full_range, VkFormat vk_fmt,
                                      uint32_t layer, bool is_3d,
                                      int32_t sx0, int32_t sy0, uint32_t sw, uint32_t sh,
                                      uint64_t dst_gva, int32_t dst_pitch, int32_t dx0, int32_t dy0,
                                      bool already_transfer_src,
                                      uint8_t bl_bh = 0u, bool bl_maxwell_gob = false,
                                      bool gpu_rb_mark_only = false) -> bool {
        if (img == VK_NULL_HANDLE || cur_layout == VK_IMAGE_LAYOUT_UNDEFINED ||
            ctx_->CmdCopyImageToBuffer == nullptr || copy_readback_.Handle() == VK_NULL_HANDLE ||
            dst_gva < 0x100000ull || sw == 0u || sh == 0u) {
            return false;
        }
        const uint32_t bpp = VkFormatTexelBpp(vk_fmt);
        if (bpp == 0u) return false;
        const uint32_t rb_row = sw * bpp;
        const int32_t abs_pitch = (dst_pitch == INT32_MIN) ? static_cast<int32_t>(rb_row)
                                                           : (dst_pitch < 0 ? -dst_pitch : dst_pitch);
        const int32_t eff_abs_pitch = (static_cast<uint32_t>(abs_pitch) >= rb_row)
                                          ? abs_pitch
                                          : static_cast<int32_t>(rb_row);
        const int32_t eff_pitch = (dst_pitch < 0) ? -eff_abs_pitch : eff_abs_pitch;
        const int64_t start_off = static_cast<int64_t>(dy0) * static_cast<int64_t>(eff_pitch) +
                                  static_cast<int64_t>(dx0) * static_cast<int64_t>(bpp);
        uint64_t start_gva = dst_gva;
        if (start_off >= 0) {
            if (UINT64_MAX - start_gva < static_cast<uint64_t>(start_off)) return false;
            start_gva += static_cast<uint64_t>(start_off);
        } else {
            const uint64_t mag = static_cast<uint64_t>(-(start_off + 1)) + 1ull;
            if (start_gva < mag || start_gva - mag < 0x100000ull) return false;
            start_gva -= mag;
        }
        const uint32_t align_cursor = (copy_readback_cursor_ + 15u) & ~15u;
        const uint32_t rb_bytes = (rb_row * sh + 15u) & ~15u;
        if (align_cursor + rb_bytes > kCopyReadbackSlotBytes) return false;

        const VkImageLayout prev_layout = cur_layout;
        if (!already_transfer_src) {
            VkImageMemoryBarrier pre{};
            pre.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            pre.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre.oldLayout = prev_layout;
            pre.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            pre.image = img;
            pre.subresourceRange = full_range;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &pre);
        }

        VkBufferImageCopy bic{};
        bic.bufferOffset = static_cast<VkDeviceSize>(cur_slot_) * kCopyReadbackSlotBytes + align_cursor;
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, is_3d ? 0u : layer, 1u};
        bic.imageOffset = {sx0, sy0, is_3d ? static_cast<int32_t>(layer) : 0};
        bic.imageExtent = {sw, sh, 1u};
        ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   copy_readback_.Handle(), 1u, &bic);
        pending_copy_readback_[cur_slot_].push_back(
            {start_gva, eff_pitch, rb_row, sh, static_cast<uint32_t>(bic.bufferOffset),
             static_cast<uint16_t>(sw), static_cast<uint8_t>(bpp), bl_bh,
             static_cast<uint8_t>(bl_maxwell_gob ? 1u : 0u),
             static_cast<uint8_t>(gpu_rb_mark_only ? 1u : 0u)});
        copy_readback_cursor_ = align_cursor + rb_bytes;

        if (!already_transfer_src) {
            const VkImageLayout restore_layout =
                (prev_layout == VK_IMAGE_LAYOUT_GENERAL) ? VK_IMAGE_LAYOUT_GENERAL
                                                         : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            VkImageMemoryBarrier post{};
            post.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            post.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            post.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post.newLayout = restore_layout;
            post.image = img;
            post.subresourceRange = full_range;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &post);
            cur_layout = restore_layout;
        }
        return true;
    };
    auto find_copy_rt = [&](uint64_t va, uint32_t w, uint32_t h, VkFormat want_fmt,
                            uint64_t cpu_va_hint = 0ull, bool require_rendered = false) -> int {
        if (va < 0x100000ull) return -1;
        int best = -1;
        uint32_t best_score = 0;
        auto score_slot = [&](uint32_t s) {
            uint32_t sc = 1u;
            const uint32_t bpp = VkFormatTexelBpp(rt_pool_[s].vk_fmt);
            const uint32_t row_b = rt_pool_[s].width * bpp;
            const uint32_t gob_b = (row_b + 63u) & ~63u;
            const bool dim_exact = (w == 0 || h == 0) ||
                                   ((rt_pool_[s].width == w || (bpp > 0u && w >= row_b && w <= gob_b)) &&
                                    rt_pool_[s].height == h);
            if (dim_exact) sc += 4u;
            if (want_fmt != VK_FORMAT_UNDEFINED && RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt)) sc += 8u;
            if (rt_pool_[s].used_this_frame) sc += 2u;
            if (best < 0 || sc > best_score) {
                best = static_cast<int>(s);
                best_score = sc;
            }
        };
        for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].rt_va != va || rt_pool_[s].image == VK_NULL_HANDLE) continue;
            if (require_rendered && !rt_pool_[s].ever_rendered && rt_pool_[s].last_render_frame == 0ull) continue;
            score_slot(s);
        }
        if (best < 0 && cpu_va_hint >= 0x100000ull && cpu_va_hint < 0x4000000000ull) {
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_cpu_va != cpu_va_hint || rt_pool_[s].image == VK_NULL_HANDLE) continue;
                if (require_rendered && !rt_pool_[s].ever_rendered && rt_pool_[s].last_render_frame == 0ull) continue;
                score_slot(s);
            }
        }
        return best;
    };
    auto find_copy_vol_slice = [&](uint64_t va, uint32_t w, uint32_t h, uint32_t hint_layer,
                                   uint32_t* out_layer, uint64_t cpu_va_hint = 0ull) -> int {
        if (out_layer) *out_layer = 0u;
        if (va < 0x100000ull) return -1;
        int best = -1;
        uint32_t best_layer = 0u;
        uint32_t best_score = 0u;
        auto scan_vol = [&](bool match_cpu_va) {
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                const auto& vl = vol_pool_[vs];
                if (vl.image == VK_NULL_HANDLE || vl.layout == VK_IMAGE_LAYOUT_UNDEFINED || vl.gpu_va == 0ull) continue;
                const uint32_t max_slices = (vl.tex_type == 2u) ? (vl.depth > 0u ? vl.depth : 1u)
                                                                : (vl.array_layers > 0u ? vl.array_layers : 1u);
                const uint32_t bpp = VkFormatTexelBpp(vl.format);
                const uint32_t row_b = vl.width * bpp;
                const uint32_t gob_b = (row_b + 63u) & ~63u;
                const bool dim_ok = (w == 0u || h == 0u) ||
                                    ((vl.width == w || (bpp > 0u && w >= row_b && w <= gob_b)) &&
                                     vl.height == h);
                if (match_cpu_va) {
                    if (vl.cpu_va == cpu_va_hint) {
                        const uint32_t lyr = (hint_layer < max_slices) ? hint_layer : 0u;
                        const uint32_t sc = dim_ok ? 4u : 2u;
                        if (sc > best_score) {
                            best = static_cast<int>(vs);
                            best_layer = lyr;
                            best_score = sc;
                        }
                    }
                    continue;
                }
                if (vl.gpu_va == va) {
                    const uint32_t lyr = (hint_layer < max_slices) ? hint_layer : 0u;
                    const uint32_t sc = dim_ok ? 4u : 2u;
                    if (sc > best_score) {
                        best = static_cast<int>(vs);
                        best_layer = lyr;
                        best_score = sc;
                    }
                } else if (vl.layer_stride > 0ull && va > vl.gpu_va) {
                    const uint64_t rel = va - vl.gpu_va;
                    if ((rel % vl.layer_stride) == 0ull) {
                        const uint64_t lyr = rel / vl.layer_stride;
                        if (lyr < max_slices && dim_ok && 3u > best_score) {
                            best = static_cast<int>(vs);
                            best_layer = static_cast<uint32_t>(lyr);
                            best_score = 3u;
                        }
                    }
                }
            }
        };
        scan_vol(false);
        if (best < 0 && cpu_va_hint >= 0x100000ull && cpu_va_hint < 0x4000000000ull) {
            scan_vol(true);
        }
        if (best >= 0 && out_layer) *out_layer = best_layer;
        return best;
    };
    auto find_copy_ssbo = [&](uint64_t va, uint32_t bytes, size_t* out_off, uint32_t* out_cap,
                              int32_t* out_sei = nullptr) -> bool {
        if (va < 0x100000ull || ssbo_hash_.empty()) return false;
        const PersistentSsboEntry* best = nullptr;
        int32_t best_idx = -1;
        for (size_t i = 0; i < ssbo_entries_.size(); ++i) {
            const auto& e = ssbo_entries_[i];
            if (e.gpu_written && va >= e.guest_va && va + bytes <= e.guest_va + e.size) {
                if (best == nullptr || e.guest_va > best->guest_va) {
                    best = &e;
                    best_idx = static_cast<int32_t>(i);
                }
            }
        }
        if (best != nullptr) {
            *out_off = best->host_off[0] + static_cast<size_t>(va - best->guest_va);
            *out_cap = best->size;
            if (out_sei != nullptr) *out_sei = best_idx;
            return true;
        }
        return false;
    };
    size_t next_cb_splice_idx = 0u;
    auto emit_cb_splices_before = [&](uint32_t pass_limit, uint32_t compute_limit) {
        if (next_cb_splice_idx >= pending_cb_splices_.size() || ctx_->CmdCopyBuffer == nullptr) return;
        const size_t first_idx = next_cb_splice_idx;
        size_t end_idx = first_idx;
        while (end_idx < pending_cb_splices_.size()) {
            const auto& sp = pending_cb_splices_[end_idx];
            if (sp.before_pass_index > pass_limit) break;
            if (sp.before_pass_index == pass_limit && sp.before_compute_index > compute_limit) break;
            ++end_idx;
        }
        if (end_idx == first_idx) return;
        next_cb_splice_idx = end_idx;

        const size_t ubo_cap = ubo_ring_.Capacity();
        const size_t ssbo_cap = ssbo_pool_.Capacity();
        VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 1, &pre_mb, 0, nullptr, 0, nullptr);
        bool any_base = false;
        for (size_t si = first_idx; si < end_idx; ++si) {
            const auto& sp = pending_cb_splices_[si];
            if (sp.cb_size == 0u || sp.base_ubo_off + sp.cb_size > ubo_cap ||
                sp.splice_ubo_off + sp.cb_size > ubo_cap) {
                continue;
            }
            VkBufferCopy base_cp{sp.base_ubo_off, sp.splice_ubo_off, sp.cb_size};
            ctx_->CmdCopyBuffer(primary_cb_, ubo_ring_.Handle(), ubo_ring_.Handle(), 1, &base_cp);
            any_base = true;
        }
        if (!any_base) return;

        VkMemoryBarrier mid_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                               VK_ACCESS_TRANSFER_WRITE_BIT,
                               VK_ACCESS_TRANSFER_WRITE_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 1, &mid_mb, 0, nullptr, 0, nullptr);
        for (size_t si = first_idx; si < end_idx; ++si) {
            const auto& sp = pending_cb_splices_[si];
            if (sp.cb_size == 0u || sp.splice_ubo_off + sp.cb_size > ubo_cap) continue;
            for (uint32_t pi = 0u; pi < sp.piece_count; ++pi) {
                const auto& pc = pending_cb_splice_pieces_[sp.first_piece + pi];
                if (pc.entry_idx >= ssbo_entries_.size() || pc.copy_bytes == 0u) continue;
                const auto& se = ssbo_entries_[pc.entry_idx];
                if (se.host_va[0] == 0ull) continue;
                const uint64_t src_off = se.host_off[0] + pc.src_in_entry_off;
                if (src_off + pc.copy_bytes > ssbo_cap ||
                    static_cast<uint64_t>(pc.dst_rel_off) + pc.copy_bytes > sp.cb_size) {
                    continue;
                }
                VkBufferCopy ov_cp{src_off, sp.splice_ubo_off + pc.dst_rel_off, pc.copy_bytes};
                ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), ubo_ring_.Handle(), 1, &ov_cp);
            }
        }
        VkMemoryBarrier post_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_UNIFORM_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 1, &post_mb, 0, nullptr, 0, nullptr);
    };
    auto emit_gpu_copies_before = [&](uint32_t pass_limit, uint32_t compute_limit) {
        if (gpu_copies == nullptr || next_gpu_copy_idx >= gpu_copies->size()) return;
        while (next_gpu_copy_idx < gpu_copies->size()) {
            const auto& gp = (*gpu_copies)[next_gpu_copy_idx];
            if (gp.before_pass_index > pass_limit) break;
            if (gp.before_pass_index == pass_limit && gp.before_compute_index > compute_limit) break;
            const uint32_t cur_copy_idx = next_gpu_copy_idx++;
            const uint64_t src_cva = (cur_copy_idx < gpu_copy_src_cva_.size()) ? gpu_copy_src_cva_[cur_copy_idx] : 0ull;
            const uint64_t dst_cva = (cur_copy_idx < gpu_copy_dst_cva_.size()) ? gpu_copy_dst_cva_[cur_copy_idx] : 0ull;

            if (gp.kind == GpuCopyKind::InlineBufferWrite) {
                if (inline_copy_data != nullptr && gp.copy_bytes > 0u &&
                    gp.src_va + gp.copy_bytes <= inline_copy_data->size() &&
                    gp.dst_va >= 0x100000ull && !gpu_written_ranges_.empty()) {
                    const uint64_t wr_lo = gp.dst_va;
                    const uint64_t wr_hi = gp.dst_va + gp.copy_bytes;
                    bool did_write = false;
                    size_t lo = 0, hi = gpu_written_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (gpu_written_ranges_[mid].prefix_max_end <= wr_lo) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                        const auto& r = gpu_written_ranges_[idx];
                        if (r.gva >= wr_hi) break;
                        if (wr_lo >= r.end) continue;
                        if (r.hva < ssbo_pool_.GpuBase()) continue;
                        const uint64_t ov_lo = (wr_lo > r.gva) ? wr_lo : r.gva;
                        const uint64_t ov_hi = (wr_hi < r.end) ? wr_hi : r.end;
                        const size_t ov_len = static_cast<size_t>(ov_hi - ov_lo);
                        const size_t doff = static_cast<size_t>(r.hva - ssbo_pool_.GpuBase()) +
                                            static_cast<size_t>(ov_lo - r.gva);
                        const uint8_t* sp = inline_copy_data->data() + static_cast<size_t>(gp.src_va) +
                                            static_cast<size_t>(ov_lo - wr_lo);
                        if (!did_write) {
                            VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                                       VK_ACCESS_TRANSFER_WRITE_BIT,
                                                   VK_ACCESS_TRANSFER_WRITE_BIT};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                                     1, &pre_mb, 0, nullptr, 0, nullptr);
                            did_write = true;
                        }
                        if (ctx_->CmdUpdateBuffer != nullptr && (doff & 3u) == 0u &&
                            (ov_len & 3u) == 0u && ov_len <= 65536u) {
                            ctx_->CmdUpdateBuffer(primary_cb_, ssbo_pool_.Handle(), doff, ov_len, sp);
                        } else if (ctx_->CmdCopyBuffer != nullptr) {
                            uint64_t stage_va = 0;
                            if (ubo_ring_.PushCopySlot(cur_ubo_slot_, sp, ov_len, 4u, &stage_va)) {
                                VkBufferCopy reg{stage_va - ubo_ring_.GpuBase(), doff, ov_len};
                                ctx_->CmdCopyBuffer(primary_cb_, ubo_ring_.Handle(), ssbo_pool_.Handle(), 1, &reg);
                            }
                        }
                        static uint32_t s_inline_ssbo_logs = 0;
                        if (s_inline_ssbo_logs < 16u) {
                            ++s_inline_ssbo_logs;
                            uint32_t w0 = 0, w1 = 0;
                            if (ov_len >= 4u) std::memcpy(&w0, sp, 4u);
                            if (ov_len >= 8u) std::memcpy(&w1, sp + 4u, 4u);
                            platform::Log("gpu_copy: InlineBufferWrite gva=0x%llx..+%zu (ssbo=0x%llx sz=%llu) bp=%u bc=%u w0=0x%08x w1=0x%08x",
                                          static_cast<unsigned long long>(ov_lo), ov_len,
                                          static_cast<unsigned long long>(r.gva),
                                          static_cast<unsigned long long>(r.end - r.gva),
                                          gp.before_pass_index, gp.before_compute_index, w0, w1);
                        }
                    }
                    if (did_write) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                               VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                        ++gpu_copies_exec_frame;
                    }
                }
                continue;
            }

            if (gp.kind == GpuCopyKind::DmaBufferClear) {
                if (ctx_->CmdFillBuffer != nullptr && gp.copy_bytes >= 4u &&
                    gp.dst_va >= 0x100000ull && !gpu_written_ranges_.empty()) {
                    const uint64_t cl_lo = gp.dst_va;
                    const uint64_t cl_hi = gp.dst_va + (gp.copy_bytes & ~3u);
                    bool did_fill = false;
                    size_t lo = 0, hi = gpu_written_ranges_.size();
                    while (lo < hi) {
                        const size_t mid = (lo + hi) >> 1;
                        if (gpu_written_ranges_[mid].prefix_max_end <= cl_lo) lo = mid + 1u;
                        else hi = mid;
                    }
                    for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                        const auto& r = gpu_written_ranges_[idx];
                        if (r.gva >= cl_hi) break;
                        if (cl_lo >= r.end) continue;
                        if (r.hva < ssbo_pool_.GpuBase()) continue;
                        const uint64_t ov_lo = (cl_lo > r.gva) ? cl_lo : r.gva;
                        const uint64_t ov_hi = (cl_hi < r.end) ? cl_hi : r.end;
                        const uint32_t fill_sz = static_cast<uint32_t>((ov_hi - ov_lo) & ~3ull);
                        if (fill_sz < 4u) continue;
                        const size_t doff = static_cast<size_t>(r.hva - ssbo_pool_.GpuBase()) +
                                            static_cast<size_t>(ov_lo - r.gva);
                        if ((doff & 3u) != 0u) continue;
                        if (!did_fill) {
                            VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                                       VK_ACCESS_TRANSFER_WRITE_BIT,
                                                   VK_ACCESS_TRANSFER_WRITE_BIT};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                                     1, &pre_mb, 0, nullptr, 0, nullptr);
                            did_fill = true;
                        }
                        ctx_->CmdFillBuffer(primary_cb_, ssbo_pool_.Handle(), doff, fill_sz, gp.clear_value);
                    }
                    if (did_fill) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                               VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                        ++gpu_copies_exec_frame;
                    }
                }
                continue;
            }

            if (gp.kind == GpuCopyKind::DmaImageToBuffer) {
                uint32_t vol_layer = 0u;
                const int dma_src_rt = find_copy_rt(gp.src_va, gp.src_w, gp.src_h, VK_FORMAT_UNDEFINED, src_cva, true);
                const int dma_src_vs = (dma_src_rt < 0)
                                           ? find_copy_vol_slice(gp.src_va, gp.src_w, gp.src_h, gp.src_layer, &vol_layer, src_cva)
                                           : -1;
                auto run_dma_i2b = [&](VkImage img, VkImageLayout& lay, VkImageSubresourceRange rng,
                                       VkFormat fmt, uint32_t iw, uint32_t ih, uint32_t lyr, bool is_3d) {
                    const uint32_t sbpp = VkFormatTexelBpp(fmt);
                    if (sbpp == 0u || iw == 0u || ih == 0u) return;
                    int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
                    const uint32_t row_b = iw * sbpp;
                    const uint32_t pad_b = (row_b + 511u) & ~511u;
                    if (gp.bpp > 0u && gp.bpp < sbpp &&
                        (((static_cast<int64_t>(sx0) * gp.bpp) % sbpp) == 0 &&
                         ((static_cast<int64_t>(sx1) * gp.bpp) % sbpp) == 0) &&
                        ((gp.src_w * gp.bpp >= row_b && gp.src_w * gp.bpp <= pad_b &&
                          ((gp.src_w * gp.bpp) % sbpp) == 0u) ||
                         sx1 > static_cast<int32_t>(iw))) {
                        sx0 = static_cast<int32_t>((static_cast<int64_t>(sx0) * gp.bpp) / sbpp);
                        sx1 = static_cast<int32_t>((static_cast<int64_t>(sx1) * gp.bpp) / sbpp);
                    }
                    if (sx0 < 0) sx0 = 0;
                    if (sy0 < 0) sy0 = 0;
                    if (sx1 > static_cast<int32_t>(iw)) sx1 = static_cast<int32_t>(iw);
                    if (sy1 > static_cast<int32_t>(ih)) sy1 = static_cast<int32_t>(ih);
                    if (sx1 > sx0 && sy1 > sy0) {
                        if (enqueue_image_readback(img, lay, rng, fmt, lyr, is_3d,
                                                   sx0, sy0, static_cast<uint32_t>(sx1 - sx0),
                                                   static_cast<uint32_t>(sy1 - sy0),
                                                   gp.dst_va, gp.SignedDstPitch(), 0, 0, /*already_transfer_src=*/false)) {
                            ++gpu_copies_exec_frame;
                        }
                    }
                };
                if (dma_src_rt >= 0 && rt_pool_[dma_src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    auto& sr = rt_pool_[dma_src_rt];
                    sr.last_used_frame = gpu_submit_seq_ + 1ull;
                    run_dma_i2b(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                sr.vk_fmt, sr.width, sr.height, 0u, false);
                } else if (dma_src_vs >= 0) {
                    auto& sv = vol_pool_[dma_src_vs];
                    sv.last_used_frame = gpu_submit_seq_ + 1ull;
                    run_dma_i2b(sv.image, sv.layout, sv.FullRange(), sv.format,
                                sv.width, sv.height, vol_layer, sv.tex_type == 2u);
                }
                continue;
            }

            const VkFormat sfmt_hint = (gp.src_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.src_rt_fmt) : VK_FORMAT_UNDEFINED;
            const VkFormat dfmt_hint = (gp.dst_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.dst_rt_fmt) : VK_FORMAT_UNDEFINED;
            auto find_copy_vol = [&](uint64_t va, uint32_t w, uint32_t h, VkFormat fmt_hint,
                                     int* out_vs, uint32_t* out_lyr, uint32_t* out_mip) -> bool {
                if (va < 0x100000ull) return false;
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.image == VK_NULL_HANDLE) continue;
                    if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.layer_stride != 0 &&
                        vl.CubeCovers(va)) {
                        const uint64_t rel = va - vl.gpu_va;
                        const uint64_t lyr = rel / vl.layer_stride;
                        const uint64_t in_face = rel % vl.layer_stride;
                        if (lyr < vl.array_layers) {
                            uint32_t mip = UINT32_MAX;
                            if (in_face == 0 && (w == 0 || w == vl.width) && (h == 0 || h == vl.height)) {
                                mip = 0u;
                            } else if (in_face > 0 && vl.mip_levels > 1u) {
                                for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                                    if (in_face != vl.cube_offsets[m]) continue;
                                    const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                                    const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                                    if ((w == 0 || w == mw) && (h == 0 || h == mh)) {
                                        mip = m;
                                        break;
                                    }
                                }
                            }
                            if (mip < vl.mip_levels) {
                                *out_vs = static_cast<int>(vs);
                                *out_lyr = static_cast<uint32_t>(lyr);
                                *out_mip = mip;
                                return true;
                            }
                        }
                    } else if (vl.tex_type == 5u && vl.layer_stride != 0 && va >= vl.gpu_va) {
                        const uint64_t diff = va - vl.gpu_va;
                        const uint64_t lyr = diff / vl.layer_stride;
                        const uint64_t in_layer = diff % vl.layer_stride;
                        if (lyr < vl.array_layers) {
                            if (in_layer == 0ull && (w == 0 || w == vl.width) && (h == 0 || h == vl.height)) {
                                *out_vs = static_cast<int>(vs);
                                *out_lyr = static_cast<uint32_t>(lyr);
                                *out_mip = 0u;
                                return true;
                            }
                            if (in_layer > 0ull && vl.mip_levels > 1u && vl.CubeCovers(va)) {
                                for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                                    if (in_layer != vl.cube_offsets[m]) continue;
                                    const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                                    const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                                    if ((w == 0 || w == mw) && (h == 0 || h == mh)) {
                                        *out_vs = static_cast<int>(vs);
                                        *out_lyr = static_cast<uint32_t>(lyr);
                                        *out_mip = m;
                                        return true;
                                    }
                                }
                            }
                        }
                    } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u &&
                               va >= vl.gpu_va &&
                               (fmt_hint == VK_FORMAT_UNDEFINED || vl.format == fmt_hint)) {
                        const uint64_t rel = va - vl.gpu_va;
                        for (uint32_t m = 0u; m < vl.mip_levels && m < 8u; ++m) {
                            if (rel != vl.cube_offsets[m]) continue;
                            const uint32_t mw = (vl.width >> m) > 0u ? (vl.width >> m) : 1u;
                            const uint32_t mh = (vl.height >> m) > 0u ? (vl.height >> m) : 1u;
                            if ((w == 0 || w == mw) && (h == 0 || h == mh)) {
                                *out_vs = static_cast<int>(vs);
                                *out_lyr = 0u;
                                *out_mip = m;
                                return true;
                            }
                        }
                    } else if (vl.tex_type == 2u && vl.layer_stride != 0 && va >= vl.gpu_va &&
                               (w == 0 || (w >= vl.width && w <= vl.width + 63u)) &&
                               (h == 0 || (h >= vl.height && h <= vl.height + 7u))) {
                        const uint64_t dz = vl.layer_stride;
                        const uint32_t bd = vl.z_block_depth ? vl.z_block_depth : 16u;
                        const uint64_t slab = vl.z_slab_stride;
                        const uint64_t diff = va - vl.gpu_va;
                        const uint64_t blk_z = (slab > 0) ? (diff / slab) : 0ull;
                        const uint64_t rem = (slab > 0) ? (diff % slab) : diff;
                        if (blk_z < 8ull && (rem % dz) == 0ull && (rem / dz) < bd) {
                            const uint32_t z = static_cast<uint32_t>(blk_z * bd + (rem / dz));
                            if (z < vl.depth) {
                                *out_vs = static_cast<int>(vs);
                                *out_lyr = z;
                                *out_mip = 0u;
                                return true;
                            }
                        }
                    }
                }
                return false;
            };
            // Handle vol_pool_ <-> vol_pool_ GPU copies (cubemap/cube-array/2D-array/3D slice copies via Fermi2D or CopyEngine)
            int src_vs = -1, dst_vs = -1;
            uint32_t src_vlyr = 0, src_vmip = 0, dst_vlyr = 0, dst_vmip = 0;
            const bool has_src_vol = find_copy_vol(gp.src_va, gp.src_w, gp.src_h, sfmt_hint, &src_vs, &src_vlyr, &src_vmip);
            bool has_dst_vol = find_copy_vol(gp.dst_va, gp.dst_w, gp.dst_h, dfmt_hint, &dst_vs, &dst_vlyr, &dst_vmip);
            if (gp.dst_linear == 0u && has_src_vol && !has_dst_vol && gp.dst_va >= 0x100000ull) {
                const auto& sv = vol_pool_[src_vs];
                if ((sv.tex_type == 3u || sv.tex_type == 8u) && src_vlyr == 0u && src_vmip == 0u) {
                    const int nvs = FindOrAllocVolSlot(gp.dst_va, sv.width, sv.height, 1u, 3u, sv.format);
                    if (nvs >= 0) {
                        vol_pool_[nvs].layer_stride = sv.layer_stride;
                        dst_vs = nvs;
                        dst_vlyr = 0u;
                        dst_vmip = 0u;
                        has_dst_vol = true;
                    }
                } else if (sv.tex_type == 2u && src_vlyr == 0u && src_vmip == 0u) {
                    const int nvs = FindOrAllocVolSlot(gp.dst_va, sv.width, sv.height, sv.depth, 2u, sv.format,
                                                       0, 1u, sv.z_block_depth);
                    if (nvs >= 0) {
                        vol_pool_[nvs].layer_stride = sv.layer_stride;
                        vol_pool_[nvs].z_block_depth = sv.z_block_depth;
                        vol_pool_[nvs].z_slab_stride = sv.z_slab_stride;
                        dst_vs = nvs;
                        dst_vlyr = 0u;
                        dst_vmip = 0u;
                        has_dst_vol = true;
                    }
                }
            }
            if (gp.dst_linear == 0u && has_src_vol && has_dst_vol &&
                !(src_vs == dst_vs && src_vlyr == dst_vlyr && src_vmip == dst_vmip) &&
                vol_pool_[src_vs].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                auto& sv = vol_pool_[src_vs];
                auto& dv = vol_pool_[dst_vs];
                const uint64_t cur_vf = gpu_submit_seq_ + 1ull;
                sv.last_used_frame = cur_vf;
                dv.last_used_frame = cur_vf;
                const uint32_t sw = (sv.width >> src_vmip) > 0u ? (sv.width >> src_vmip) : 1u;
                const uint32_t sh = (sv.height >> src_vmip) > 0u ? (sv.height >> src_vmip) : 1u;
                const uint32_t dw = (dv.width >> dst_vmip) > 0u ? (dv.width >> dst_vmip) : 1u;
                const uint32_t dh = (dv.height >> dst_vmip) > 0u ? (dv.height >> dst_vmip) : 1u;
                const VkImageLayout src_copy_lay = (src_vs == dst_vs) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                const VkImageLayout dst_copy_lay = (src_vs == dst_vs) ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                VkImageMemoryBarrier pre[2]{};
                uint32_t pre_cnt = 0;
                pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                             VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | ((src_vs == dst_vs) ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u);
                pre[pre_cnt].oldLayout = sv.layout;
                pre[pre_cnt].newLayout = src_copy_lay;
                pre[pre_cnt].image = sv.image;
                pre[pre_cnt].subresourceRange = sv.FullRange();
                ++pre_cnt;
                if (src_vs != dst_vs) {
                    pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                 VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[pre_cnt].oldLayout = dv.layout;
                    pre[pre_cnt].newLayout = dst_copy_lay;
                    pre[pre_cnt].image = dv.image;
                    pre[pre_cnt].subresourceRange = dv.FullRange();
                    ++pre_cnt;
                }
                const bool dst_was_undef = (src_vs != dst_vs && dv.layout == VK_IMAGE_LAYOUT_UNDEFINED);
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, pre_cnt, pre);

                const bool src_3d = (sv.tex_type == 2u);
                const bool dst_3d = (dv.tex_type == 2u);
                const bool whole_vol_copy = (gp.kind == GpuCopyKind::DmaBufferCopy &&
                                             !src_3d && !dst_3d && src_vlyr == 0u && src_vmip == 0u &&
                                             dst_vlyr == 0u && dst_vmip == 0u &&
                                             sv.width == dv.width && sv.height == dv.height &&
                                             sv.array_layers == dv.array_layers && sv.format == dv.format &&
                                             sv.layer_stride > 0 &&
                                             gp.copy_bytes >= sv.layer_stride * sv.array_layers);
                if (dst_was_undef && !whole_vol_copy && ctx_->CmdClearColorImage != nullptr) {
                    VkClearColorValue zc{};
                    VkImageSubresourceRange cr = dv.FullRange();
                    ctx_->CmdClearColorImage(primary_cb_, dv.image, dst_copy_lay, &zc, 1, &cr);
                    VkImageMemoryBarrier cb_b{};
                    cb_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    cb_b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    cb_b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    cb_b.oldLayout = dst_copy_lay;
                    cb_b.newLayout = dst_copy_lay;
                    cb_b.image = dv.image;
                    cb_b.subresourceRange = cr;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &cb_b);
                }
                const bool can_copy = (sw == dw && sh == dh && sv.format == dv.format && ctx_->CmdCopyImage != nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
                if ((dv.tex_type == 3u || dv.tex_type == 8u) && dv.width == 256u && dst_vmip >= 2u) {
                    static uint32_t s_cube_copy_log = 0u;
                    if (s_cube_copy_log < 64u) {
                        ++s_cube_copy_log;
                        platform::Log("cube_wr: [COPY_VOL] dst_slot=%d va=0x%llx tt=%u w=%u lyr=%u mip=%u src_slot=%d src_va=0x%llx src_mip=%u whole=%u",
                                      dst_vs, static_cast<unsigned long long>(dv.gpu_va), dv.tex_type, dv.width,
                                      dst_vlyr, dst_vmip, src_vs, static_cast<unsigned long long>(sv.gpu_va),
                                      src_vmip, whole_vol_copy ? 1u : 0u);
                    }
                }
#endif
                if (whole_vol_copy && ctx_->CmdCopyImage != nullptr) {
                    const uint32_t mcnt = (sv.mip_levels < dv.mip_levels) ? sv.mip_levels : dv.mip_levels;
                    VkImageCopy ics[12]{};
                    uint32_t ic_n = 0;
                    for (uint32_t m = 0; m < mcnt && ic_n < 12u; ++m) {
                        const uint32_t mw = (sv.width >> m) > 0u ? (sv.width >> m) : 1u;
                        const uint32_t mh = (sv.height >> m) > 0u ? (sv.height >> m) : 1u;
                        ics[ic_n].srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, sv.array_layers};
                        ics[ic_n].dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, dv.array_layers};
                        ics[ic_n].extent = {mw, mh, 1u};
                        ++ic_n;
                    }
                    if (ic_n > 0u) {
                        ctx_->CmdCopyImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, ic_n, ics);
                    }
                } else if (can_copy) {
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_vmip, src_3d ? 0u : src_vlyr, 1u};
                    ic.srcOffset = {0, 0, src_3d ? static_cast<int32_t>(src_vlyr) : 0};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_vmip, dst_3d ? 0u : dst_vlyr, 1u};
                    ic.dstOffset = {0, 0, dst_3d ? static_cast<int32_t>(dst_vlyr) : 0};
                    ic.extent = {sw, sh, 1u};
                    ctx_->CmdCopyImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, 1, &ic);
                } else if (ctx_->CmdBlitImage != nullptr) {
                    VkImageBlit ib{};
                    ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, src_vmip, src_3d ? 0u : src_vlyr, 1u};
                    ib.srcOffsets[0] = {0, 0, src_3d ? static_cast<int32_t>(src_vlyr) : 0};
                    ib.srcOffsets[1] = {static_cast<int32_t>(sw), static_cast<int32_t>(sh), src_3d ? static_cast<int32_t>(src_vlyr + 1u) : 1};
                    ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_vmip, dst_3d ? 0u : dst_vlyr, 1u};
                    ib.dstOffsets[0] = {0, 0, dst_3d ? static_cast<int32_t>(dst_vlyr) : 0};
                    ib.dstOffsets[1] = {static_cast<int32_t>(dw), static_cast<int32_t>(dh), dst_3d ? static_cast<int32_t>(dst_vlyr + 1u) : 1};
                    ctx_->CmdBlitImage(primary_cb_, sv.image, src_copy_lay, dv.image, dst_copy_lay, 1, &ib,
                                       gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                }

                VkImageMemoryBarrier post[2]{};
                uint32_t post_cnt = 0;
                post[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | ((src_vs == dst_vs) ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u);
                post[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                post[post_cnt].oldLayout = src_copy_lay;
                post[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[post_cnt].image = sv.image;
                post[post_cnt].subresourceRange = sv.FullRange();
                ++post_cnt;
                if (src_vs != dst_vs) {
                    post[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    post[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    post[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                                   VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    post[post_cnt].oldLayout = dst_copy_lay;
                    post[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    post[post_cnt].image = dv.image;
                    post[post_cnt].subresourceRange = dv.FullRange();
                    ++post_cnt;
                }
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, post_cnt, post);
                sv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (whole_vol_copy && ctx_->CmdCopyImage != nullptr) {
                    const uint32_t mcnt = std::min({sv.mip_levels, dv.mip_levels, 8u});
                    for (uint32_t m = 0u; m < mcnt; ++m) {
                        dv.MarkAllLayersMipWritten(m);
                    }
                } else if (dst_vmip < 8u && dst_vmip < dv.mip_levels) {
                    dv.MarkLayerMipWritten(dst_vlyr, dst_vmip);
                }
                ++gpu_copies_exec_frame;
                continue;
            }
            // Depth-to-depth GPU copy (e.g. main 1920x1080 or DRS-scaled 953x536 depth snapshot)
            const uint64_t cur_df_sel = gpu_submit_seq_ + 1ull;
            int src_d = -1, dst_d = -1;
            int best_src_rank = -1;
            uint32_t best_src_diff = UINT32_MAX;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.src_va) continue;
                const bool active_cur = (dl.last_used_frame == cur_df_sel);
                const bool written = (dl.layout != VK_IMAGE_LAYOUT_UNDEFINED && dl.layer_used_mask != 0u);
                const int rank = (active_cur && written) ? 3 : (written ? 2 : (active_cur ? 1 : 0));
                const uint32_t dw = (gp.src_w > 0u) ? ((dl.width > gp.src_w) ? (dl.width - gp.src_w) : (gp.src_w - dl.width)) : 0u;
                const uint32_t dh = (gp.src_h > 0u) ? ((dl.height > gp.src_h) ? (dl.height - gp.src_h) : (gp.src_h - dl.height)) : 0u;
                const uint32_t diff = dw + dh;
                if (src_d < 0 || rank > best_src_rank || (rank == best_src_rank && diff < best_src_diff)) {
                    src_d = static_cast<int>(ds);
                    best_src_rank = rank;
                    best_src_diff = diff;
                }
            }
            int best_dst_rank = -1;
            uint32_t best_dst_diff = UINT32_MAX;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                const auto& dl = depth_pool_[ds];
                if (dl.image == VK_NULL_HANDLE || dl.zeta_va != gp.dst_va) continue;
                const bool active_cur = (dl.last_used_frame == cur_df_sel);
                const bool matches_src =
                    (src_d >= 0 && gp.kind == GpuCopyKind::DmaImageCopy &&
                     dl.width == depth_pool_[src_d].width && dl.height == depth_pool_[src_d].height);
                const int rank = (active_cur ? 2 : 0) + (matches_src ? 1 : 0);
                const uint32_t dw = (gp.dst_w > 0u) ? ((dl.width > gp.dst_w) ? (dl.width - gp.dst_w) : (gp.dst_w - dl.width)) : 0u;
                const uint32_t dh = (gp.dst_h > 0u) ? ((dl.height > gp.dst_h) ? (dl.height - gp.dst_h) : (gp.dst_h - dl.height)) : 0u;
                const uint32_t diff = dw + dh;
                if (dst_d < 0 || rank > best_dst_rank || (rank == best_dst_rank && diff < best_dst_diff)) {
                    dst_d = static_cast<int>(ds);
                    best_dst_rank = rank;
                    best_dst_diff = diff;
                }
            }
            if (src_d >= 0 && dst_d >= 0 && src_d != dst_d &&
                depth_pool_[src_d].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
                depth_pool_[src_d].layers >= 1u && depth_pool_[dst_d].layers >= 1u &&
                depth_pool_[src_d].vk_fmt == depth_pool_[dst_d].vk_fmt &&
                (ctx_->CmdCopyImage != nullptr || ctx_->CmdBlitImage != nullptr)) {
                auto& sd = depth_pool_[src_d];
                auto& dd = depth_pool_[dst_d];
                int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
                int32_t dx0 = gp.dx0, dy0 = gp.dy0, dx1 = gp.dx1, dy1 = gp.dy1;
                if (gp.kind != GpuCopyKind::Fermi2DBlit || sx1 <= sx0 || sy1 <= sy0 || dx1 <= dx0 || dy1 <= dy0) {
                    sx0 = 0; sy0 = 0; sx1 = static_cast<int32_t>(sd.width); sy1 = static_cast<int32_t>(sd.height);
                    dx0 = 0; dy0 = 0; dx1 = static_cast<int32_t>(dd.width); dy1 = static_cast<int32_t>(dd.height);
                }
                if (sx0 < 0) sx0 = 0;
                if (sy0 < 0) sy0 = 0;
                if (dx0 < 0) dx0 = 0;
                if (dy0 < 0) dy0 = 0;
                if (sx1 > static_cast<int32_t>(sd.width)) sx1 = static_cast<int32_t>(sd.width);
                if (sy1 > static_cast<int32_t>(sd.height)) sy1 = static_cast<int32_t>(sd.height);
                if (dx1 > static_cast<int32_t>(dd.width)) dx1 = static_cast<int32_t>(dd.width);
                if (dy1 > static_cast<int32_t>(dd.height)) dy1 = static_cast<int32_t>(dd.height);
                const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
                const bool exact_copy = (sw > 0 && sh > 0 && sw == dw && sh == dh && ctx_->CmdCopyImage != nullptr);
                const bool scaled_blit = (!exact_copy && sw > 0 && sh > 0 && dw > 0 && dh > 0 && ctx_->CmdBlitImage != nullptr);
                if (exact_copy || scaled_blit) {
                    const uint64_t cur_df = gpu_submit_seq_ + 1ull;
                    sd.last_used_frame = cur_df;
                    dd.last_used_frame = cur_df;
                    const VkImageAspectFlags dasp = (sd.vk_fmt == VK_FORMAT_D16_UNORM)
                                                        ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                        : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                    VkImageMemoryBarrier pre[2]{};
                    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    pre[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                           VK_ACCESS_SHADER_READ_BIT;
                    pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    pre[0].oldLayout = sd.layout;
                    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    pre[0].image = sd.image;
                    pre[0].subresourceRange = {dasp, 0, 1, 0, sd.layers};
                    pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    pre[1].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                           VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[1].oldLayout = dd.layout;
                    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    pre[1].image = dd.image;
                    pre[1].subresourceRange = {dasp, 0, 1, 0, dd.layers};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                    if (exact_copy) {
                        VkImageCopy ic{};
                        ic.srcSubresource = {dasp, 0, 0, 1};
                        ic.srcOffset = {sx0, sy0, 0};
                        ic.dstSubresource = {dasp, 0, 0, 1};
                        ic.dstOffset = {dx0, dy0, 0};
                        ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                        ctx_->CmdCopyImage(primary_cb_, sd.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           dd.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    } else {
                        VkImageBlit ib{};
                        ib.srcSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                        ib.srcOffsets[0] = {sx0, sy0, 0};
                        ib.srcOffsets[1] = {sx1, sy1, 1};
                        ib.dstSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
                        ib.dstOffsets[0] = {dx0, dy0, 0};
                        ib.dstOffsets[1] = {dx1, dy1, 1};
                        ctx_->CmdBlitImage(primary_cb_, sd.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           dd.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_NEAREST);
                    }
                    VkImageMemoryBarrier post[2]{};
                    post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    post[0].image = sd.image;
                    post[0].subresourceRange = {dasp, 0, 1, 0, sd.layers};
                    post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                            VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    post[1].image = dd.image;
                    post[1].subresourceRange = {dasp, 0, 1, 0, dd.layers};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                    sd.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    dd.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    dd.layout_init = true;
                    dd.layer_used_mask |= 1u;
                    dd.copied_base_depth = true;
                    ++gpu_copies_exec_frame;
                    continue;
                }
            }
            const int src_rt = find_copy_rt(gp.src_va, gp.src_w, gp.src_h, sfmt_hint, src_cva, true);
            const int dst_rt = find_copy_rt(gp.dst_va, gp.dst_w, gp.dst_h, dfmt_hint, dst_cva);
            static uint32_t s_gc_seen_logs = 0;
            if (do_full_scan && s_gc_seen_logs < 64u) {
                ++s_gc_seen_logs;
                platform::Log("gpu_scan: GPU_COPY_SEEN kind=%u p<%u c<%u src=0x%llx(%ux%u,rt=%d,lay=%d) -> dst=0x%llx(%ux%u,rt=%d) sz=%u",
                              static_cast<uint32_t>(gp.kind), gp.before_pass_index, gp.before_compute_index,
                              static_cast<unsigned long long>(gp.src_va), gp.src_w, gp.src_h, src_rt,
                              src_rt >= 0 ? static_cast<int>(rt_pool_[src_rt].layout) : -1,
                              static_cast<unsigned long long>(gp.dst_va), gp.dst_w, gp.dst_h, dst_rt, gp.copy_bytes);
            }
            if (src_rt >= 0 && dst_rt >= 0 && src_rt != dst_rt &&
                rt_pool_[src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                auto& sr = rt_pool_[src_rt];
                auto& dr = rt_pool_[dst_rt];
                dr.cpu_seeded_storage = false;
                dr.cpu_seed_dirty = false;
                int32_t sx0 = gp.sx0, sy0 = gp.sy0, sx1 = gp.sx1, sy1 = gp.sy1;
                int32_t dx0 = gp.dx0, dy0 = gp.dy0, dx1 = gp.dx1, dy1 = gp.dy1;
                if (gp.kind == GpuCopyKind::DmaBufferCopy) {
                    sx0 = 0; sy0 = 0; sx1 = static_cast<int32_t>(sr.width); sy1 = static_cast<int32_t>(sr.height);
                    dx0 = 0; dy0 = 0; dx1 = static_cast<int32_t>(dr.width); dy1 = static_cast<int32_t>(dr.height);
                } else if (gp.kind == GpuCopyKind::DmaImageCopy) {
                    const uint32_t sbpp = VkFormatTexelBpp(sr.vk_fmt);
                    const uint32_t dbpp = VkFormatTexelBpp(dr.vk_fmt);
                    if (gp.bpp == 1u && sbpp > 1u && gp.src_w == sr.width * sbpp) {
                        sx0 /= static_cast<int32_t>(sbpp);
                        sx1 /= static_cast<int32_t>(sbpp);
                    }
                    if (gp.bpp == 1u && dbpp > 1u && gp.dst_w == dr.width * dbpp) {
                        dx0 /= static_cast<int32_t>(dbpp);
                        dx1 /= static_cast<int32_t>(dbpp);
                    }
                }
                if (sx0 < 0) sx0 = 0;
                if (sy0 < 0) sy0 = 0;
                if (dx0 < 0) dx0 = 0;
                if (dy0 < 0) dy0 = 0;
                if (sx1 > static_cast<int32_t>(sr.width)) sx1 = static_cast<int32_t>(sr.width);
                if (sy1 > static_cast<int32_t>(sr.height)) sy1 = static_cast<int32_t>(sr.height);
                if (dx1 > static_cast<int32_t>(dr.width)) dx1 = static_cast<int32_t>(dr.width);
                if (dy1 > static_cast<int32_t>(dr.height)) dy1 = static_cast<int32_t>(dr.height);
                const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
                if (sw > 0 && sh > 0 && dw > 0 && dh > 0) {
                    VkImageMemoryBarrier pre[2]{};
                    pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                           VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                    pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    pre[0].oldLayout = sr.layout;
                    pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    pre[0].image = sr.image;
                    pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    pre[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    pre[1].oldLayout = dr.layout;
                    pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    pre[1].image = dr.image;
                    pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

                    const bool can_copy = (sw == dw && sh == dh && sr.vk_fmt == dr.vk_fmt && ctx_->CmdCopyImage != nullptr);
                    if (can_copy) {
                        VkImageCopy ic{};
                        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        ic.srcOffset = {sx0, sy0, 0};
                        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        ic.dstOffset = {dx0, dy0, 0};
                        ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                        ctx_->CmdCopyImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    } else if (ctx_->CmdBlitImage != nullptr) {
                        VkImageBlit ib{};
                        ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        ib.srcOffsets[0] = {sx0, sy0, 0};
                        ib.srcOffsets[1] = {sx1, sy1, 1};
                        ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                        ib.dstOffsets[0] = {dx0, dy0, 0};
                        ib.dstOffsets[1] = {dx1, dy1, 1};
                        ctx_->CmdBlitImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib,
                                           gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                    }
                    // A pitch-linear Fermi2D destination is guest buffer memory the CPU reads back (e.g. the 1x1
                    // auto-exposure result or baked animation tables), so the copied texels must also land in guest RAM.
                    bool dst_rb_from_dr = false;
                    if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && can_copy) {
                        (void)enqueue_image_readback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                     sr.vk_fmt, 0u, false, sx0, sy0,
                                                     static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                     gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/true);
                    } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && !can_copy &&
                               ctx_->CmdBlitImage != nullptr) {
                        VkImageMemoryBarrier to_src{};
                        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                        to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                        to_src.image = dr.image;
                        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                        dst_rb_from_dr = true;
                        (void)enqueue_image_readback(dr.image, dr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                     dr.vk_fmt, 0u, false, dx0, dy0,
                                                     static_cast<uint32_t>(dw), static_cast<uint32_t>(dh),
                                                     gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/true);
                    }

                    VkImageMemoryBarrier post[2]{};
                    post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    post[0].image = sr.image;
                    post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    post[1].srcAccessMask = dst_rb_from_dr
                                                ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                                : VK_ACCESS_TRANSFER_WRITE_BIT;
                    post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    post[1].oldLayout = dst_rb_from_dr
                                            ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                            : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    post[1].image = dr.image;
                    post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                    sr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    dr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    dr.used_this_frame = true;
                    dr.ever_rendered = true;
                    dr.last_render_frame = gpu_submit_seq_ + 1ull;
                    ++gpu_copies_exec_frame;
                    if (do_full_scan && gpu_copies_exec_frame <= 24u) {
                        platform::Log("gpu_scan: GPU_COPY kind=%u p<%u c<%u src=0x%llx(%ux%u,f%d) -> dst=0x%llx(%ux%u,f%d) rect=(%d,%d-%d,%d)->(%d,%d-%d,%d) %s",
                                      static_cast<uint32_t>(gp.kind), gp.before_pass_index, gp.before_compute_index,
                                      static_cast<unsigned long long>(gp.src_va), sr.width, sr.height, static_cast<int>(sr.vk_fmt),
                                      static_cast<unsigned long long>(gp.dst_va), dr.width, dr.height, static_cast<int>(dr.vk_fmt),
                                      sx0, sy0, sx1, sy1, dx0, dy0, dx1, dy1, can_copy ? "COPY" : "BLIT");
                    }
                    continue;
                }
            }
            // Fermi2D pitch-linear CPU readback when the destination buffer was never bound as an RT (dst_rt < 0)
            // OR aliases the same physical CPU VA as the source RT (dst_rt == src_rt, e.g. in-place decompression).
            if (src_rt >= 0 && (dst_rt < 0 || dst_rt == src_rt) && gp.kind == GpuCopyKind::Fermi2DBlit &&
                gp.dst_linear != 0u && rt_pool_[src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                auto& sr = rt_pool_[src_rt];
                const int32_t sx0 = std::max<int32_t>(0, gp.sx0);
                const int32_t sy0 = std::max<int32_t>(0, gp.sy0);
                const int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sr.width), gp.sx1);
                const int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sr.height), gp.sy1);
                const int32_t dx0 = std::max<int32_t>(0, gp.dx0);
                const int32_t dy0 = std::max<int32_t>(0, gp.dy0);
                const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                const int32_t dw = gp.dx1 - gp.dx0, dh = gp.dy1 - gp.dy0;
                const bool fmt_ok = (dfmt_hint == VK_FORMAT_UNDEFINED) ||
                                    RtVkFmtCompatible(sr.vk_fmt, sr.is_srgb, dfmt_hint);
                if (sw > 0 && sh > 0 && sw == dw && sh == dh && fmt_ok) {
                    sr.last_used_frame = gpu_submit_seq_ + 1ull;
                    if (enqueue_image_readback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                               sr.vk_fmt, 0u, false, sx0, sy0,
                                               static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                               gp.dst_va, gp.SignedDstPitch(), dx0, dy0, /*already_transfer_src=*/false)) {
                        ++gpu_copies_exec_frame;
                        continue;
                    }
                }
            }
            // Pitch-to-pitch / linear DmaBufferCopy reading back from a GPU-rendered RT (base or sub-offset) into guest memory,
            // including same-cpu_va alias copies (e.g. compressible VA -> 1:1 CPU alias).
            if (gp.kind == GpuCopyKind::DmaBufferCopy && gp.copy_bytes > 0u &&
                (dst_rt < 0 || dst_rt == src_rt)) {
                size_t tmp_soff = 0;
                uint32_t tmp_scap = 0;
                if (!find_copy_ssbo(gp.src_va, gp.copy_bytes, &tmp_soff, &tmp_scap)) {
                    int eff_src_rt = src_rt;
                    uint64_t rel_off = 0ull;
                    if (eff_src_rt < 0) {
                        for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                            const auto& cand = rt_pool_[s];
                            if (cand.image == VK_NULL_HANDLE || cand.layout == VK_IMAGE_LAYOUT_UNDEFINED) continue;
                            const uint32_t cbpp = VkFormatTexelBpp(cand.vk_fmt);
                            const uint64_t cbytes = static_cast<uint64_t>(cand.width) * cand.height * cbpp;
                            if (cbpp == 0u || cbytes == 0ull) continue;
                            if (cand.rt_va >= 0x100000ull && gp.src_va > cand.rt_va &&
                                gp.src_va - cand.rt_va < cbytes) {
                                eff_src_rt = static_cast<int>(s);
                                rel_off = gp.src_va - cand.rt_va;
                                break;
                            }
                            if (src_cva >= 0x100000ull && cand.rt_cpu_va >= 0x100000ull &&
                                src_cva > cand.rt_cpu_va && src_cva - cand.rt_cpu_va < cbytes) {
                                eff_src_rt = static_cast<int>(s);
                                rel_off = src_cva - cand.rt_cpu_va;
                                break;
                            }
                        }
                    }
                    if (eff_src_rt >= 0 && rt_pool_[eff_src_rt].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                        auto& sr = rt_pool_[eff_src_rt];
                        const uint32_t bpp = VkFormatTexelBpp(sr.vk_fmt);
                        const uint32_t row_bytes = sr.width * bpp;
                        if (bpp > 0u && row_bytes > 0u && sr.width > 0u && sr.height > 0u &&
                            (rel_off % bpp) == 0ull) {
                            const uint32_t sy0 = static_cast<uint32_t>(rel_off / row_bytes);
                            const uint32_t sx0 = static_cast<uint32_t>((rel_off % row_bytes) / bpp);
                            if (sy0 < sr.height && sx0 < sr.width) {
                                const uint32_t rem_w = sr.width - sx0;
                                const uint32_t rem_h = sr.height - sy0;
                                const uint32_t full_rows = (sx0 == 0u) ? (gp.copy_bytes / row_bytes) : 0u;
                                const uint32_t rows = (full_rows > 0u) ? std::min<uint32_t>(full_rows, rem_h) : 1u;
                                const uint32_t sw = (full_rows > 0u)
                                                        ? sr.width
                                                        : std::min<uint32_t>(rem_w, std::max<uint32_t>(1u, gp.copy_bytes / bpp));
                                const int32_t spitch = (gp.dst_pitch != 0u) ? gp.SignedDstPitch()
                                                                            : static_cast<int32_t>(sw * bpp);
                                sr.last_used_frame = gpu_submit_seq_ + 1ull;
                                if (enqueue_image_readback(sr.image, sr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                           sr.vk_fmt, 0u, false,
                                                           static_cast<int32_t>(sx0), static_cast<int32_t>(sy0),
                                                           sw, rows, gp.dst_va, spitch, 0, 0,
                                                           /*already_transfer_src=*/false)) {
                                    ++gpu_copies_exec_frame;
                                    continue;
                                }
                            }
                        }
                    }
                }
            }
            // Also support Fermi2D / DmaImageCopy from a vol_pool_ 2D-array/cubemap/3D volume (any slice!)
            // into rt_pool_ AND/OR directly into a pitch-linear CPU readback destination (even when dst_rt < 0)!
            if (src_rt < 0 &&
                (gp.kind == GpuCopyKind::Fermi2DBlit || gp.kind == GpuCopyKind::DmaImageCopy)) {
                uint32_t vol_layer = 0u;
                const int src_vs = find_copy_vol_slice(gp.src_va, gp.src_w, gp.src_h, gp.src_layer, &vol_layer, src_cva);
                if (src_vs >= 0) {
                    auto& sv = vol_pool_[src_vs];
                    sv.last_used_frame = gpu_submit_seq_ + 1ull;
                    const bool is_3d = (sv.tex_type == 2u);
                    if (dst_rt >= 0) {
                        auto& dr = rt_pool_[dst_rt];
                        int32_t sx0 = std::max<int32_t>(0, gp.sx0), sy0 = std::max<int32_t>(0, gp.sy0);
                        int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sv.width), gp.sx1);
                        int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sv.height), gp.sy1);
                        int32_t dx0 = std::max<int32_t>(0, gp.dx0), dy0 = std::max<int32_t>(0, gp.dy0);
                        int32_t dx1 = std::min<int32_t>(static_cast<int32_t>(dr.width), gp.dx1);
                        int32_t dy1 = std::min<int32_t>(static_cast<int32_t>(dr.height), gp.dy1);
                        if (sx1 <= sx0) { sx0 = 0; sx1 = static_cast<int32_t>(sv.width); }
                        if (sy1 <= sy0) { sy0 = 0; sy1 = static_cast<int32_t>(sv.height); }
                        if (dx1 <= dx0) { dx0 = 0; dx1 = static_cast<int32_t>(dr.width); }
                        if (dy1 <= dy0) { dy0 = 0; dy1 = static_cast<int32_t>(dr.height); }
                        const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                        const int32_t dw = dx1 - dx0, dh = dy1 - dy0;
                        if (sw > 0 && sh > 0 && dw > 0 && dh > 0) {
                            VkImageMemoryBarrier pre[2]{};
                            pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                   VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                            pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            pre[0].oldLayout = sv.layout;
                            pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            pre[0].image = sv.image;
                            pre[0].subresourceRange = sv.FullRange();
                            pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            pre[1].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                            pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            pre[1].oldLayout = dr.layout;
                            pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            pre[1].image = dr.image;
                            pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                            const bool can_copy = (sw == dw && sh == dh && sv.format == dr.vk_fmt && ctx_->CmdCopyImage != nullptr);
                            if (can_copy) {
                                VkImageCopy ic{};
                                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, is_3d ? 0u : vol_layer, 1};
                                ic.srcOffset = {sx0, sy0, is_3d ? static_cast<int32_t>(vol_layer) : 0};
                                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                                ic.dstOffset = {dx0, dy0, 0};
                                ic.extent = {static_cast<uint32_t>(sw), static_cast<uint32_t>(sh), 1u};
                                ctx_->CmdCopyImage(primary_cb_, sv.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                            } else if (ctx_->CmdBlitImage != nullptr) {
                                VkImageBlit ib{};
                                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, is_3d ? 0u : vol_layer, 1};
                                ib.srcOffsets[0] = {sx0, sy0, is_3d ? static_cast<int32_t>(vol_layer) : 0};
                                ib.srcOffsets[1] = {sx1, sy1, (is_3d ? static_cast<int32_t>(vol_layer) : 0) + 1};
                                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                                ib.dstOffsets[0] = {dx0, dy0, 0};
                                ib.dstOffsets[1] = {dx1, dy1, 1};
                                ctx_->CmdBlitImage(primary_cb_, sv.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   dr.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib,
                                                   gp.filter_linear ? VK_FILTER_LINEAR : VK_FILTER_NEAREST);
                            }
                            bool dst_rb_from_dr = false;
                            if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && can_copy) {
                                (void)enqueue_image_readback(sv.image, sv.layout, sv.FullRange(), sv.format,
                                                             vol_layer, is_3d, sx0, sy0,
                                                             static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                             gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                             /*already_transfer_src=*/true);
                            } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u && !can_copy &&
                                       ctx_->CmdBlitImage != nullptr) {
                                VkImageMemoryBarrier to_src{};
                                to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                to_src.image = dr.image;
                                to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                                dst_rb_from_dr = true;
                                (void)enqueue_image_readback(dr.image, dr.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                                             dr.vk_fmt, 0u, false, dx0, dy0,
                                                             static_cast<uint32_t>(dw), static_cast<uint32_t>(dh),
                                                             gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                             /*already_transfer_src=*/true);
                            }
                            VkImageMemoryBarrier post[2]{};
                            post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                            post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                            post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                            post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            post[0].image = sv.image;
                            post[0].subresourceRange = sv.FullRange();
                            post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            post[1].srcAccessMask = dst_rb_from_dr
                                                        ? (VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT)
                                                        : VK_ACCESS_TRANSFER_WRITE_BIT;
                            post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                            post[1].oldLayout = dst_rb_from_dr
                                                    ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL
                                                    : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            post[1].image = dr.image;
                            post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 2, post);
                            sv.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            dr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            dr.used_this_frame = true;
                            dr.ever_rendered = true;
                            dr.last_render_frame = gpu_submit_seq_ + 1ull;
                            ++gpu_copies_exec_frame;
                            continue;
                        }
                    } else if (gp.kind == GpuCopyKind::Fermi2DBlit && gp.dst_linear != 0u) {
                        const int32_t sx0 = std::max<int32_t>(0, gp.sx0);
                        const int32_t sy0 = std::max<int32_t>(0, gp.sy0);
                        const int32_t sx1 = std::min<int32_t>(static_cast<int32_t>(sv.width), gp.sx1);
                        const int32_t sy1 = std::min<int32_t>(static_cast<int32_t>(sv.height), gp.sy1);
                        const int32_t dx0 = std::max<int32_t>(0, gp.dx0);
                        const int32_t dy0 = std::max<int32_t>(0, gp.dy0);
                        const int32_t sw = sx1 - sx0, sh = sy1 - sy0;
                        const int32_t dw = gp.dx1 - gp.dx0, dh = gp.dy1 - gp.dy0;
                        const bool fmt_ok = (dfmt_hint == VK_FORMAT_UNDEFINED) ||
                                            RtVkFmtCompatible(sv.format, false, dfmt_hint);
                        if (sw > 0 && sh > 0 && sw == dw && sh == dh && fmt_ok) {
                            if (enqueue_image_readback(sv.image, sv.layout, sv.FullRange(), sv.format,
                                                       vol_layer, is_3d, sx0, sy0,
                                                       static_cast<uint32_t>(sw), static_cast<uint32_t>(sh),
                                                       gp.dst_va, gp.SignedDstPitch(), dx0, dy0,
                                                       /*already_transfer_src=*/false)) {
                                ++gpu_copies_exec_frame;
                                continue;
                            }
                        }
                    }
                }
            }

            if (gp.kind == GpuCopyKind::DmaBufferCopy && ctx_->CmdCopyBuffer != nullptr && gp.copy_bytes > 0u) {
                size_t soff = 0, doff = 0;
                uint32_t scap = 0, dcap = 0;
                const bool src_gpu = find_copy_ssbo(gp.src_va, gp.copy_bytes, &soff, &scap);
                if (src_gpu) {
                    FlushDeferredPrevDrain();
                    int32_t dst_sei = -1;
                    bool dst_gpu = find_copy_ssbo(gp.dst_va, gp.copy_bytes, &doff, &dcap, &dst_sei);
                    bool dst_newly_zeroed = false;
                    bool dst_was_promoted = false;
                    if (!dst_gpu) {
                        // Also check non-gpu_written SSBO entries and promote them, or allocate a new GPU-written slot!
                        for (size_t sei = 0; sei < ssbo_entries_.size(); ++sei) {
                            auto& se = ssbo_entries_[sei];
                            if (gp.dst_va >= se.guest_va && gp.dst_va + gp.copy_bytes <= se.guest_va + se.size &&
                                se.host_va[0] != 0) {
                                if (!se.gpu_written) {
                                    if (se.active_slot != 0u && se.host_va[1] != 0) {
                                        std::memcpy(ssbo_pool_.MappedBase() + se.host_off[0],
                                                    ssbo_pool_.MappedBase() + se.host_off[1], se.size);
                                        se.active_slot = 0u;
                                    }
                                    se.gpu_written = true;
                                    se.in_active_ro = false;
                                    se.block_hashes.clear();
                                    if (se.UsesLargeShadow()) {
                                        se.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + se.host_off[0]);
                                        if (se.large_shadow) {
                                            se.large_shadow->InitPageHashes(
                                                ssbo_pool_.MappedBase() + se.host_off[0], se.size);
                                        }
                                    }
                                    gpu_written_ssbo_indices_.push_back(static_cast<uint32_t>(sei));
                                    MarkGpuWrittenDirty();
                                    dst_was_promoted = true;
                                }
                                doff = se.host_off[0] + static_cast<size_t>(gp.dst_va - se.guest_va);
                                dcap = se.size;
                                dst_sei = static_cast<int32_t>(sei);
                                dst_gpu = true;
                                break;
                            }
                        }
                        if (!dst_gpu && gp.dst_va >= 0x100000ull && gp.copy_bytes <= 32u * 1024u * 1024u &&
                            (ssbo_entries_.size() - free_ssbo_entry_slots_.size()) * 2u < kSsboCacheBuckets) {
                            void* dcpu = nullptr;
                            uint64_t dhva = 0;
                            size_t doff_alloc = 0;
                            uint32_t dpsz = 0;
                            const uint32_t cf32 = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                            if (AllocSsboSlice(gp.copy_bytes, cf32, &dcpu, &dhva, &doff_alloc, &dpsz)) {
                                std::memset(dcpu, 0, gp.copy_bytes);
                                PersistentSsboEntry ne{};
                                ne.guest_va = gp.dst_va;
                                ne.host_va[0] = dhva;
                                ne.host_off[0] = doff_alloc;
                                ne.size = gp.copy_bytes;
                                ne.pool_sz = dpsz;
                                ne.last_used_frame = cf32;
                                ne.gpu_written = true;
                                MarkGpuWrittenDirty();
                                const uint32_t new_sei = AllocSsboEntrySlot(std::move(ne));
                                uint64_t hh = (gp.dst_va >> 4) * 0x9e3779b97f4a7c15ull;
                                hh ^= hh >> 33;
                                size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                                while (ssbo_hash_[sl] >= 0) sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                                ssbo_hash_[sl] = static_cast<int32_t>(new_sei);
                                gpu_written_ssbo_indices_.push_back(new_sei);
                                doff = ssbo_entries_[new_sei].host_off[0];
                                dcap = gp.copy_bytes;
                                dst_sei = static_cast<int32_t>(new_sei);
                                dst_gpu = true;
                                dst_newly_zeroed = true;
                            }
                        }
                    }
                    if (dst_gpu && dst_sei >= 0 && static_cast<size_t>(dst_sei) < ssbo_entries_.size()) {
                        VkMemoryBarrier pre_mb{
                            VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                            VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_mb, 0, nullptr, 0, nullptr);
                        VkBufferCopy bc{soff, doff, gp.copy_bytes};
                        ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), ssbo_pool_.Handle(), 1, &bc);
                        // Schedule GPU->CPU readback for DmaBufferCopy destinations (up to 2 MiB).
                        // Force unconditional DMA readback whenever the destination was freshly allocated,
                        // promoted from RO, dormant past PreSyncActiveGpuWrittenSsbos's 16-frame window,
                        // or touched by Guest CPU since the previous drain (so Copy Engine overwrites
                        // stale/recycled guest RAM even when GPU writes equal prior shadow values like 0),
                        // while preserving the GPU 128-bit block-hash skip fast path for clean active targets.
                        if (gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u) {
                            const uint32_t fsl = cur_slot_ & 1u;
                            const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                            auto& se = ssbo_entries_[static_cast<size_t>(dst_sei)];
                            if (se.gpu_written && se.host_va[0] != 0 && se.size >= 4u &&
                                gp.dst_va >= se.guest_va && gp.dst_va + gp.copy_bytes <= se.guest_va + se.size) {
                                // Force unconditional DMA readback when freshly allocated, promoted,
                                // dormant, not PreSync'd this frame, or on newly shadowed large-SSBO pages
                                // (preserving GPU 128-bit block-hash skip fast path for clean active targets).
                                const bool dst_force_all = dst_newly_zeroed || dst_was_promoted ||
                                                           (se.last_used_frame + 16u < cf) ||
                                                           (se.last_presync_frame != cf);
                                se.last_dma_copy_rb_frame = cf;
                                se.last_used_frame = cf;
                                const uint64_t rel_off = gp.dst_va - se.guest_va;
                                const uint32_t w0 = static_cast<uint32_t>(rel_off / 4ull);
                                const uint32_t w1 = static_cast<uint32_t>((rel_off + gp.copy_bytes) / 4ull);
                                if (se.UsesLargeShadow()) {
                                    se.EnsureLargeShadowRange(rel_off, gp.copy_bytes,
                                                              ssbo_pool_.MappedBase() + se.host_off[0], cf);
                                    if (se.large_shadow && w1 > w0) {
                                        const uint32_t p0 = w0 >> kSsboHashBlockShift;
                                        const uint32_t p1 = (w1 - 1u) >> kSsboHashBlockShift;
                                        for (uint32_t p = p0; p <= p1; ++p) {
                                            auto* pg = se.large_shadow->FindPage(p);
                                            if (!pg || pg->word_count == 0u) continue;
                                            const uint32_t pb = p << kSsboHashBlockShift;
                                            const uint32_t lw0 = (w0 > pb) ? (w0 - pb) : 0u;
                                            const uint32_t lw1 = std::min<uint32_t>(pg->word_count, w1 - pb);
                                            const bool pg_force_all = dst_force_all || (pg->created_frame == cf);
                                            bool dirty_pg = pg_force_all;
                                            for (uint32_t lw = lw0; lw < lw1; ++lw) {
                                                if (pg_force_all ||
                                                    (pg->shadow_flags[lw] &
                                                     (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                                    pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                        (pg->shadow_flags[lw] &
                                                         ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                        kSsboWordForceDmaReadback);
                                                    dirty_pg = true;
                                                }
                                            }
                                            if (dirty_pg) pg->block_hash.valid = false;
                                        }
                                    }
                                } else {
                                    if (se.shadow_words.empty()) {
                                        const uint32_t nw = se.size / 4u;
                                        se.shadow_words.resize(nw);
                                        std::memcpy(se.shadow_words.data(), ssbo_pool_.MappedBase() + se.host_off[0], nw * 4u);
                                        se.gpu_words = se.shadow_words;
                                        se.shadow_flags.assign(nw, 0u);
                                    } else if (se.gpu_words.size() != se.shadow_words.size()) {
                                        se.gpu_words = se.shadow_words;
                                    }
                                    if (w1 > w0 && w1 <= se.shadow_flags.size()) {
                                        for (uint32_t wi = w0; wi < w1; ++wi) {
                                            if (dst_force_all ||
                                                (se.shadow_flags[wi] &
                                                 (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                                se.shadow_flags[wi] = static_cast<uint8_t>(
                                                    (se.shadow_flags[wi] &
                                                     ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset)) |
                                                    kSsboWordForceDmaReadback);
                                                const uint32_t blk = wi >> kSsboHashBlockShift;
                                                if (blk < se.block_hashes.size()) se.block_hashes[blk].valid = false;
                                            }
                                        }
                                    }
                                }
                                se.last_gpu_write_frame = cf;
                                if (se.last_rb_enqueued_frame != cf) {
                                    se.prev_rb_enqueued_frame = se.last_rb_enqueued_frame;
                                    se.last_rb_enqueued_frame = cf;
                                }
                                auto& rb_vec = pending_ssbo_readback_[fsl];
                                const uint32_t d_idx = static_cast<uint32_t>(dst_sei);
                                if (std::find(rb_vec.begin(), rb_vec.end(), d_idx) == rb_vec.end()) {
                                    rb_vec.push_back(d_idx);
                                }
                            }
                        }
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                               VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                               VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT |
                                               VK_ACCESS_HOST_READ_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT | VK_PIPELINE_STAGE_HOST_BIT,
                                                 0, 1, &mb, 0, nullptr, 0, nullptr);
                        ++gpu_copies_exec_frame;
                    }
                } else if (!pending_cpu_dma_copies_.empty()) {
                    bool did_cpu_dma = false;
                    for (const auto& pc : pending_cpu_dma_copies_) {
                        if (pc.copy_idx != cur_copy_idx || pc.copy_bytes == 0u) continue;
                        if (!did_cpu_dma) {
                            VkMemoryBarrier pre_mb{
                                VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                    VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                VK_ACCESS_TRANSFER_WRITE_BIT};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &pre_mb, 0, nullptr, 0, nullptr);
                            did_cpu_dma = true;
                        }
                        VkBufferCopy bc{pc.src_vtx_off, pc.dst_ssbo_off, pc.copy_bytes};
                        ctx_->CmdCopyBuffer(primary_cb_, vtx_ring_.Handle(), ssbo_pool_.Handle(), 1, &bc);
                    }
                    if (did_cpu_dma) {
                        VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                               VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                               VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                               VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_UNIFORM_READ_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &mb, 0, nullptr, 0, nullptr);
                        ++gpu_copies_exec_frame;
                    }
                }
            }
        }
    };

    struct FullScanRec {
        bool is_compute = false;
        uint32_t index = 0;       // pass index or compute index
        uint32_t sub_idx = 0;     // RT index or binding index
        uint64_t surface_va = 0;
        uint64_t shader0_va = 0;  // vs or cs
        uint64_t shader1_va = 0;  // fs
        VkFormat fmt = VK_FORMAT_UNDEFINED;
        uint32_t w = 0, h = 0, d = 1;
        uint32_t buf_off = 0;
        uint32_t n_samples = 0;
        int32_t pool_slot = -1;
        uint64_t vk_img = 0;
    };
    std::vector<FullScanRec> full_scans;
    uint32_t scan_buf_cursor = static_cast<uint32_t>(static_cast<size_t>(kRtWidth) * kRtHeight * 4u + 65536u);
    const uint32_t scan_buf_limit = static_cast<uint32_t>(compare_targets ? kTargetStart : readback_buf_.Capacity());
    struct PassCropRec {
        uint32_t pass_idx;
        uint64_t surface_va;
        VkFormat fmt;
        uint32_t buf_off;
        uint32_t w;
        uint32_t h;
    };
    std::vector<PassCropRec> pass_crops;
    auto record_scan_image = [&](bool is_compute, uint32_t idx, uint32_t sub_idx,
                                 uint64_t surface_va, uint64_t sh0, uint64_t sh1,
                                 VkImage img, VkImageLayout cur_layout, VkFormat fmt,
                                 uint32_t w, uint32_t h, uint32_t d,
                                 uint32_t mip, uint32_t layer, uint32_t total_mips, uint32_t total_layers,
                                 bool is_3d, int32_t pool_slot = -1) {
        if (img == VK_NULL_HANDLE || w == 0 || h == 0) return;
        if (cur_layout == VK_IMAGE_LAYOUT_UNDEFINED) return;
        const uint32_t mw = (w >> mip) > 0u ? (w >> mip) : 1u;
        const uint32_t mh = (h >> mip) > 0u ? (h >> mip) : 1u;
        // Crop before transfer so even a large storage image fits the existing screenshot area.
        const uint32_t copy_w = image_center ? std::min(mw, 1024u) : mw;
        const uint32_t copy_h = image_center ? std::min(mh, 512u) : mh;
        const bool want_img =
            is_compute == image_compute && !is_3d && live_pass_image_va != 0 && surface_va == live_pass_image_va &&
            live_shot_scale == 0u && !do_file_shot &&
            static_cast<size_t>(copy_w) * copy_h * VkFormatTexelBpp(fmt) <= kPassImageBytes &&
            (live_pass_image_nth < 0 || pass_image_seen++ == live_pass_image_nth);
        const size_t img_bytes = static_cast<size_t>(mw) * mh * VkFormatTexelBpp(fmt);
        const bool all_img = !is_3d && live_pass_image_va == UINT64_MAX && live_shot_scale == 0u &&
                             !do_file_shot && all_img_cursor + img_bytes <= readback_buf_.Capacity();
        if (compare_targets && ((!is_3d && !all_img) || scan_buf_cursor + 256u > scan_buf_limit)) {
            // A missing target must never count as a repeatable comparison.
            all_pass_images_.push_back({});
            return;
        }
        if (!do_full_scan && !want_img && !all_img) return;
        if (do_full_scan && scan_buf_cursor + 256u > scan_buf_limit) return;
        const uint32_t md = is_3d ? ((d >> mip) > 0u ? (d >> mip) : 1u) : 1u;
        const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0, total_mips > 0 ? total_mips : 1u,
                                          0, is_3d ? VK_REMAINING_ARRAY_LAYERS : (total_layers > 0 ? total_layers : 1u)};
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_ACCESS_TRANSFER_READ_BIT,
                                cur_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b1);
        VkBufferImageCopy bics[16]{};
        const uint32_t base_off = scan_buf_cursor;
        if (do_full_scan) {
            for (uint32_t k = 0; k < 16u; ++k) {
                const uint32_t gx = k & 3u;
                const uint32_t gy = (k >> 2) & 3u;
                uint32_t px = ((gx * 2u + 1u) * mw) / 8u;
                static constexpr uint32_t kRowNum[4] = {1u, 6u, 16u, 26u}; // y = 1/32 (top sky!), 6/32, 16/32 (mid), 26/32 (road)
                uint32_t py = (kRowNum[gy] * mh) / 32u;
                uint32_t pz = is_3d ? (((gy * 2u + 1u) * md) / 8u) : 0u;
                if (is_3d && surface_va == 0x8114e0a000ull && md >= 241u) {
                    static constexpr uint32_t kFogZ[4] = {16u, 64u, 128u, 240u};
                    pz = kFogZ[gy];
                    py = ((gx * 2u + 1u) * mh) / 8u;
                }
                if (px >= mw) px = mw - 1u;
                if (py >= mh) py = mh - 1u;
                if (pz >= md) pz = md - 1u;
                bics[k].bufferOffset = base_off + k * 16u;
                bics[k].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, is_3d ? 0u : layer, 1u};
                bics[k].imageOffset = {static_cast<int32_t>(px), static_cast<int32_t>(py), static_cast<int32_t>(pz)};
                bics[k].imageExtent = {1u, 1u, 1u};
            }
            ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 16u, bics);
            scan_buf_cursor += 256u;
        }
        if (all_img) {
            VkBufferImageCopy whole{};
            whole.bufferOffset = all_img_cursor;
            whole.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
            whole.imageExtent = {mw, mh, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 1u, &whole);
            all_pass_images_.push_back({idx, sub_idx, mw, mh, fmt, is_compute, surface_va, all_img_cursor, img_bytes,
                                        VK_IMAGE_ASPECT_COLOR_BIT, layer, mip});
            all_img_cursor += (img_bytes + 15u) & ~static_cast<size_t>(15u);
            if (!compare_targets) pass_image_hdr[0] = 0x3154524Du;
        }
        if (want_img) {
            VkBufferImageCopy whole{};
            whole.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
            whole.imageOffset = {static_cast<int32_t>((mw - copy_w) / 2u), static_cast<int32_t>((mh - copy_h) / 2u), 0};
            whole.imageExtent = {copy_w, copy_h, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 1u, &whole);
            pass_image_hdr[0] = 0x3154524Du;
            pass_image_hdr[1] = copy_w;
            pass_image_hdr[2] = copy_h;
            pass_image_hdr[3] = static_cast<uint32_t>(fmt);
        }
        // Also capture 480x270 center crops of key 2560x1440 HDR/LDR passes on race frame dumps
        if (do_full_scan && !frame_probes_ && !is_compute && sub_idx == 0u && wsi_frames_presented_ >= 3000ull &&
            mw == 2560u && mh == 1440u && fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
            (surface_va == 0x8110901000ull || surface_va == 0x8111802000ull || surface_va == 0x811e4ff000ull) &&
            pass_crops.size() < 7u && scan_buf_cursor + 480u * 270u * 4u <= scan_buf_limit) {
            VkBufferImageCopy cc{};
            cc.bufferOffset = scan_buf_cursor;
            cc.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, layer, 1u};
            cc.imageOffset = {1040, 585, 0};
            cc.imageExtent = {480u, 270u, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 1u, &cc);
            pass_crops.push_back({idx, surface_va, fmt, scan_buf_cursor, 480u, 270u});
            scan_buf_cursor += 480u * 270u * 4u;
        }
        VkImageMemoryBarrier b2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_READ_BIT,
                                attachment_access(false, true, true) | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_layout,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, img, rng};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &b2);
        if (do_full_scan) {
            full_scans.push_back({is_compute, idx, sub_idx, surface_va, sh0, sh1, fmt, mw, mh, is_3d ? md : d, base_off, 16u,
                                  pool_slot, reinterpret_cast<uint64_t>(img)});
        }
    };

    // Helper: emit interleaved KeplerCompute dispatches scheduled before graphics pass `pass_limit`
    size_t next_compute_idx = 0;
    const size_t desc_half_cap_c = desc_buf_.Capacity() / kFramesInFlight;
    const size_t desc_slot_off_c = static_cast<size_t>(cur_slot_) * desc_half_cap_c;
    size_t dyn_desc_cursor = draw_desc_bytes_;
    const size_t p_ubo_dsz = ctx_->desc_buf_props.uniformBufferDescriptorSize;
    const size_t p_ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    const bool use_pbuf_cache = (p_ubo_dsz <= 32u && p_ssbo_dsz <= 32u);
    auto write_pbuf_ubo = [&](uint8_t* dst, uint64_t va, uint32_t sz) {
        if (use_pbuf_cache) {
            const size_t bs = static_cast<size_t>(((va >> 8) ^ (va >> 19) ^ sz) & (Worker::kBufCacheSize - 1u));
            auto& be = primary_buf_cache_[bs];
            if (be.type == 1u && be.va == va && be.range == sz) {
                if (p_ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                else std::memcpy(dst, be.bytes, p_ubo_dsz);
                return;
            }
            VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            gi.data.pUniformBuffer = &ai;
            ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ubo_dsz, be.bytes);
            be.va = va;
            be.range = sz;
            be.type = 1u;
            if (p_ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
            else std::memcpy(dst, be.bytes, p_ubo_dsz);
            return;
        }
        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        gi.data.pUniformBuffer = &ai;
        ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ubo_dsz, dst);
    };
    auto write_pbuf_ssbo = [&](uint8_t* dst, uint64_t va, uint64_t range) {
        const uint32_t sz = (range > 0ull && range <= 0xFFFFFFFFull) ? static_cast<uint32_t>(range) : 256u;
        if (use_pbuf_cache && range <= 0xFFFFFFFFull) {
            const size_t bs = static_cast<size_t>((((va >> 8) ^ (va >> 19) ^ sz) + 17u) & (Worker::kBufCacheSize - 1u));
            auto& be = primary_buf_cache_[bs];
            if (be.type == 2u && be.va == va && be.range == sz) {
                if (p_ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                else std::memcpy(dst, be.bytes, p_ssbo_dsz);
                return;
            }
            VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, sz, VK_FORMAT_UNDEFINED};
            VkDescriptorGetInfoEXT gi{};
            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi.data.pStorageBuffer = &ai;
            ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ssbo_dsz, be.bytes);
            be.va = va;
            be.range = sz;
            be.type = 2u;
            if (p_ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
            else std::memcpy(dst, be.bytes, p_ssbo_dsz);
            return;
        }
        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, va, range > 0ull ? range : 256ull, VK_FORMAT_UNDEFINED};
        VkDescriptorGetInfoEXT gi{};
        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        gi.data.pStorageBuffer = &ai;
        ctx_->GetDescriptorEXT(ctx_->device, &gi, p_ssbo_dsz, dst);
    };
    uint32_t cs_bars_emitted = 0u;
    uint32_t cs_bars_total = 0u;
    uint32_t cs_bars_tracked = 0u;
    auto emit_mid_cpu_rb = [&]() {
        if (!want_mid_cpu_rb || mid_cpu_rb_emitted) return;
        if (mid_cpu_rb_cut_cs != UINT32_MAX) {
            slot_mid_rb_max_cs_[cur_slot_] = mid_cpu_rb_cut_cs;
        } else if (next_compute_idx > 0u) {
            slot_mid_rb_max_cs_[cur_slot_] = static_cast<uint32_t>(next_compute_idx - 1u);
        } else {
            slot_mid_rb_max_cs_[cur_slot_] = UINT32_MAX;
        }
        VkPipelineStageFlags ev_stage =
            (mid_cpu_rb_cut_pass != UINT32_MAX) ? VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT
                                                : VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        if (HasCpuVisibleSsboReadbacks(cur_slot_)) {
            ev_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
        }
        bool occ_barrier_emitted = false;
        if (mid_rb_include_occ && total_occ_qslots_ > 0u && !occ_copied_at_mid_rb) {
            if (EmitOccQueryResultsCopy()) {
                // RADV resolves occlusion queries via a compute shader; include COMPUTE_SHADER_BIT
                // alongside TRANSFER_BIT so CmdSetEvent cannot fire before query results land.
                ev_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT;
                occ_barrier_emitted = true;
                occ_copied_at_mid_rb = true;
            }
        }
        if (!occ_barrier_emitted &&
            (mid_cpu_rb_cut_cs != UINT32_MAX || HasCpuVisibleSsboReadbacks(cur_slot_))) {
            const VkMemoryBarrier rb_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_HOST_READ_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb_mb, 0, nullptr, 0, nullptr);
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (sim_gpu_scale_pct > 100u) {
            const uint8_t cut_kind = (mid_cpu_rb_cut_cs != UINT32_MAX) ? 1u : 2u;
            const double cut_frac = (cut_kind == 1u) ? sim_ballast_cut_frac_cs_ : sim_ballast_cut_frac_pass_;
            sim_pre_copies_emitted = RecordSimGpuBallastFraction(
                primary_cb_, cur_slot_, sim_gpu_scale_pct, cut_frac,
                /*is_pre_cut=*/true, &sim_total_copies_planned, cut_kind);
            if (sim_pre_copies_emitted > 0u) {
                ev_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
            }
        }
#endif
        ctx_->CmdSetEvent(primary_cb_, cpu_rb_event_[cur_slot_], ev_stage);
        mid_cpu_rb_emitted = true;
    };
    auto emit_computes_before = [&](uint32_t pass_limit) {
        if (computes == nullptr || next_compute_idx >= computes->size()) return;
        bool desc_bound = false;
        bool gfx_to_cs_barrier_done = (pass_limit == 0u);
        struct CsBufRng { uint64_t lo, hi; };
        struct CsImgRef { const void* tex; int16_t rt, vol; };
        static constexpr uint32_t kMaxPendBufs = 128u;
        static constexpr uint32_t kMaxPendImgs = 64u;
        CsBufRng pend_w_buf[kMaxPendBufs]{};
        CsBufRng pend_r_buf[kMaxPendBufs]{};
        CsImgRef pend_w_img[kMaxPendImgs]{};
        CsImgRef pend_r_img[kMaxPendImgs]{};
        uint32_t n_w_buf = 0, n_r_buf = 0, n_w_img = 0, n_r_img = 0;
        bool pend_overflow = false;
        bool pend_any = false;
        bool pend_any_buf_wr = false;
        auto add_buf = [&](CsBufRng* arr, uint32_t& cnt, uint64_t lo, uint64_t hi) {
            for (uint32_t k = 0; k < cnt; ++k) {
                if (arr[k].lo == lo && arr[k].hi == hi) return;
            }
            if (cnt < kMaxPendBufs) arr[cnt++] = {lo, hi};
            else pend_overflow = true;
        };
        auto add_img = [&](CsImgRef* arr, uint32_t& cnt, const CsImgRef& ir) {
            for (uint32_t k = 0; k < cnt; ++k) {
                if (arr[k].tex == ir.tex && arr[k].rt == ir.rt && arr[k].vol == ir.vol) return;
            }
            if (cnt < kMaxPendImgs) arr[cnt++] = ir;
            else pend_overflow = true;
        };
        auto clear_pend = [&]() {
            n_w_buf = n_r_buf = n_w_img = n_r_img = 0;
            pend_overflow = false;
            pend_any = false;
            pend_any_buf_wr = false;
        };
        auto emit_cs_barrier = [&](VkPipelineStageFlags dst_stages, VkAccessFlags dst_acc) {
            VkMemoryBarrier mb{};
            mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
            mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
            mb.dstAccessMask = dst_acc;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stages,
                                     0, 1, &mb, 0, nullptr, 0, nullptr);
            clear_pend();
        };
        auto buf_overlaps = [](const CsBufRng* arr, uint32_t cnt, uint64_t lo, uint64_t hi) -> bool {
            for (uint32_t k = 0; k < cnt; ++k) {
                if (lo < arr[k].hi && arr[k].lo < hi) return true;
            }
            return false;
        };
        auto img_matches = [](const CsImgRef* arr, uint32_t cnt, const void* tex, int16_t rt, int16_t vol) -> bool {
            for (uint32_t k = 0; k < cnt; ++k) {
                if ((rt >= 0 && arr[k].rt == rt) || (vol >= 0 && arr[k].vol == vol) ||
                    (tex != nullptr && arr[k].tex == tex)) {
                    return true;
                }
            }
            return false;
        };
        while (next_compute_idx < computes->size() &&
               (*computes)[next_compute_idx].before_pass_index <= pass_limit) {
            if (want_mid_cpu_rb && !mid_cpu_rb_emitted &&
                static_cast<uint32_t>(next_compute_idx) > mid_cpu_rb_cut_cs) {
                emit_mid_cpu_rb();
            }
            const auto& c = (*computes)[next_compute_idx];
            if (pend_any &&
                ((gpu_copies != nullptr && next_gpu_copy_idx < gpu_copies->size() &&
                  ((*gpu_copies)[next_gpu_copy_idx].before_pass_index < c.before_pass_index ||
                   ((*gpu_copies)[next_gpu_copy_idx].before_pass_index == c.before_pass_index &&
                    (*gpu_copies)[next_gpu_copy_idx].before_compute_index <= static_cast<uint32_t>(next_compute_idx)))) ||
                 (next_cb_splice_idx < pending_cb_splices_.size() &&
                  (pending_cb_splices_[next_cb_splice_idx].before_pass_index < c.before_pass_index ||
                   (pending_cb_splices_[next_cb_splice_idx].before_pass_index == c.before_pass_index &&
                    pending_cb_splices_[next_cb_splice_idx].before_compute_index <= static_cast<uint32_t>(next_compute_idx)))))) {
                emit_cs_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                    VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
            }
            emit_gpu_copies_before(c.before_pass_index, static_cast<uint32_t>(next_compute_idx));
            emit_cb_splices_before(c.before_pass_index, static_cast<uint32_t>(next_compute_idx));
            FlushPendingBcCopies(primary_cb_, c.before_pass_index);
            const size_t ci = next_compute_idx++;
            if (c.hmma_chain_skip) continue;
            if (c.hmma_blit_src_rt >= 0 && c.hmma_blit_dst_rt >= 0 &&
                static_cast<uint32_t>(c.hmma_blit_src_rt) < rt_pool_active_ &&
                static_cast<uint32_t>(c.hmma_blit_dst_rt) < rt_pool_active_ &&
                rt_pool_[c.hmma_blit_src_rt].image != VK_NULL_HANDLE &&
                rt_pool_[c.hmma_blit_dst_rt].image != VK_NULL_HANDLE) {
                auto& sslot = rt_pool_[c.hmma_blit_src_rt];
                auto& dslot = rt_pool_[c.hmma_blit_dst_rt];
                const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                VkImageMemoryBarrier pre[2]{};
                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                pre[0].oldLayout = sslot.layout;
                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                pre[0].image = sslot.image;
                pre[0].subresourceRange = rrng;
                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                pre[1].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                pre[1].oldLayout = dslot.layout;
                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                pre[1].image = dslot.image;
                pre[1].subresourceRange = rrng;
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                         0, nullptr, 0, nullptr, 2, pre);
                VkImageBlit blit{};
                blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.srcOffsets[0] = {0, 0, 0};
                blit.srcOffsets[1] = {static_cast<int32_t>(sslot.width), static_cast<int32_t>(sslot.height), 1};
                blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                blit.dstOffsets[0] = {0, 0, 0};
                blit.dstOffsets[1] = {static_cast<int32_t>(dslot.width), static_cast<int32_t>(dslot.height), 1};
                ctx_->CmdBlitImage(primary_cb_, sslot.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dslot.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &blit, VK_FILTER_LINEAR);
                VkImageMemoryBarrier post[2]{};
                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[0].image = sslot.image;
                post[0].subresourceRange = rrng;
                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                post[1].image = dslot.image;
                post[1].subresourceRange = rrng;
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 2, post);
                sslot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dslot.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                dslot.used_this_frame = true;
                dslot.ever_rendered = true;
                clear_pend();
                continue;
            }
            if (c.pipeline_id == 0) continue;
            const auto* cp = pipe_cache_.FindById(c.pipeline_id);
            if (cp == nullptr || cp->pipeline == VK_NULL_HANDLE || cp->binding_offsets.size() < cp->bindings.size()) continue;
            if (!gfx_to_cs_barrier_done) {
                VkMemoryBarrier g2c{};
                g2c.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                g2c.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
                g2c.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &g2c, 0, nullptr, 0, nullptr);
                gfx_to_cs_barrier_done = true;
            }
            // Decompress/transition any depth buffers written by earlier graphics passes before compute samples them!
            if (dirty_depth_cnt > 0u) {
                VkImageMemoryBarrier dbars[16]{};
                uint32_t dbar_cnt = 0u;
                for (uint32_t di_d = 0u; di_d < dirty_depth_cnt; ++di_d) {
                    const uint32_t ds = dirty_depth_list[di_d];
                    in_dirty_depth[ds] = 0u;
                    if (depth_pool_[ds].image != VK_NULL_HANDLE &&
                        depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                        VkImageMemoryBarrier& dbar = dbars[dbar_cnt++];
                        dbar = {};
                        dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        dbar.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                        dbar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        const VkImageAspectFlags dasp_c = (depth_pool_[ds].vk_fmt == VK_FORMAT_D16_UNORM)
                                                              ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                              : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                        dbar.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                        dbar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        dbar.image = depth_pool_[ds].image;
                        dbar.subresourceRange = {dasp_c, 0, depth_pool_[ds].mip_levels, 0, depth_pool_[ds].layers};
                        depth_pool_[ds].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        if (dbar_cnt == 16u) {
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                     0, 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                            dbar_cnt = 0u;
                        }
                    }
                }
                if (dbar_cnt > 0u) {
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                }
                dirty_depth_cnt = 0u;
            }
            if (dbg_state_ && dbg_state_->IsShaderRejected(c.code_va, 0ull)) continue;
            const size_t c_need = (cp->desc_set_size > 0u) ? cp->desc_set_size : desc_align_;
            const size_t c_step = AlignUp(c_need, desc_align_);
            if (dyn_desc_cursor + c_step > desc_half_cap_c ||
                !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, c_step)) {
                desc_skip_computes_.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            const size_t d_off = dyn_desc_cursor;
            dyn_desc_cursor += c_step;

            // Transition any bound rt_pool_ or vol_pool_ images to GENERAL (storage) or SHADER_READ_ONLY (sampled).
            // If the same slot is bound as both SampledImage (e.g. OpImageQuerySizeLod) and StorageImage
            // in the same dispatch, keep it in GENERAL throughout so there is no layout ping-pong or mismatch.
            uint64_t cs_storage_vol_mask[6]{}; // up to 384 vol slots
            uint64_t cs_storage_rt_mask[kMaxRtSlots / 64u]{}; // up to kMaxRtSlots rt slots
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                if (cp->bindings[bi].type != 3u) continue;
                const int16_t vs = c.bound_vol_slot[bi];
                if (vs >= 0 && static_cast<uint32_t>(vs) < 384u) cs_storage_vol_mask[vs >> 6] |= (1ull << (vs & 63));
                const int16_t rs = c.bound_rt_slot[bi];
                if (rs >= 0 && static_cast<uint32_t>(rs) < kMaxRtSlots) cs_storage_rt_mask[rs >> 6] |= (1ull << (rs & 63));
                if (cp->bindings[bi].count > 1u) {
                    uint32_t extra = 0u;
                    if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                        for (uint32_t e = 0u; e < extra; ++e) {
                            const int16_t evs = elems[e].vol_slot;
                            if (evs >= 0 && static_cast<uint32_t>(evs) < 384u) cs_storage_vol_mask[evs >> 6] |= (1ull << (evs & 63));
                            const int16_t ers = elems[e].rt_slot;
                            if (ers >= 0 && static_cast<uint32_t>(ers) < kMaxRtSlots) cs_storage_rt_mask[ers >> 6] |= (1ull << (ers & 63));
                        }
                    }
                }
            }
            VkImageMemoryBarrier cs_img_bars[32]{};
            uint32_t cs_img_bar_cnt = 0u;
            VkPipelineStageFlags cs_img_src_stages = 0u;
            auto flush_cs_img_bars = [&]() {
                if (cs_img_bar_cnt == 0u) return;
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         cs_img_src_stages ? cs_img_src_stages : static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT),
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                         0, nullptr, 0, nullptr, cs_img_bar_cnt, cs_img_bars);
                cs_img_bar_cnt = 0u;
                cs_img_src_stages = 0u;
            };
            auto push_cs_img_bar = [&](VkImage img, VkImageLayout old_l, VkImageLayout new_l,
                                       const VkImageSubresourceRange& rng) {
                VkPipelineStageFlags src_st = 0u;
                VkAccessFlags src_acc = 0u;
                switch (old_l) {
                case VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL:
                    src_st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    src_acc = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL:
                    src_st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                    src_acc = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL:
                    src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    src_acc = VK_ACCESS_TRANSFER_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL:
                    src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                    src_acc = 0u;
                    break;
                case VK_IMAGE_LAYOUT_GENERAL:
                    src_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    src_acc = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                              VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    break;
                case VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL:
                    src_st = VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                    src_acc = 0u;
                    break;
                case VK_IMAGE_LAYOUT_UNDEFINED:
                    src_st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                    src_acc = 0u;
                    break;
                default:
                    src_st = VK_PIPELINE_STAGE_ALL_COMMANDS_BIT;
                    src_acc = VK_ACCESS_MEMORY_WRITE_BIT;
                    break;
                }
                VkImageMemoryBarrier& bar = cs_img_bars[cs_img_bar_cnt++];
                bar = {};
                bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                bar.srcAccessMask = src_acc;
                bar.dstAccessMask = (new_l == VK_IMAGE_LAYOUT_GENERAL)
                                        ? (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT)
                                        : VK_ACCESS_SHADER_READ_BIT;
                bar.oldLayout = old_l;
                bar.newLayout = new_l;
                bar.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                bar.image = img;
                bar.subresourceRange = rng;
                cs_img_src_stages |= src_st;
                if (cs_img_bar_cnt == 32u) flush_cs_img_bars();
            };
            auto transition_cs_slots = [&](bool b_is_storage, int16_t vs, int16_t rs) {
                const bool vs_is_storage = b_is_storage ||
                                           (vs >= 0 && static_cast<uint32_t>(vs) < 384u &&
                                            ((cs_storage_vol_mask[vs >> 6] >> (vs & 63)) & 1ull) != 0ull);
                const VkImageLayout want_v = vs_is_storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (vs >= 0 && static_cast<uint32_t>(vs) < vol_pool_active_ &&
                    vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].layout != want_v) {
                    const VkImageSubresourceRange vrng = vol_pool_[vs].FullRange();
                    if (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED && ctx_->CmdClearColorImage != nullptr) {
                        VkImageMemoryBarrier to_clr{};
                        to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_clr.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        to_clr.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                        to_clr.image = vol_pool_[vs].image;
                        to_clr.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                        VkClearColorValue cv{};
                        ctx_->CmdClearColorImage(primary_cb_, vol_pool_[vs].image,
                                                 VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        vol_pool_[vs].layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    push_cs_img_bar(vol_pool_[vs].image, vol_pool_[vs].layout, want_v, vrng);
                    vol_pool_[vs].layout = want_v;
                    if (want_v == VK_IMAGE_LAYOUT_GENERAL) mark_dirty_vol(static_cast<uint32_t>(vs));
                }
                if (rs < 0 || static_cast<uint32_t>(rs) >= rt_pool_active_ || rt_pool_[rs].image == VK_NULL_HANDLE) return;
                const bool rs_is_storage = b_is_storage ||
                                           (static_cast<uint32_t>(rs) < kMaxRtSlots &&
                                            ((cs_storage_rt_mask[rs >> 6] >> (rs & 63)) & 1ull) != 0ull);
                const VkImageLayout want = rs_is_storage ? VK_IMAGE_LAYOUT_GENERAL : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                if (rt_pool_[rs].layout != want) {
                    const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    if (rt_pool_[rs].layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        initialize_rt(rt_pool_[rs], true);
                    }
                    push_cs_img_bar(rt_pool_[rs].image, rt_pool_[rs].layout, want, rrng);
                    rt_pool_[rs].layout = want;
                    if (want == VK_IMAGE_LAYOUT_GENERAL) {
                        rt_pool_[rs].used_this_frame = true;
                        mark_dirty_rt(static_cast<uint32_t>(rs));
                    }
                }
            };
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const bool b_st = (cp->bindings[bi].type == 3u);
                transition_cs_slots(b_st, c.bound_vol_slot[bi], c.bound_rt_slot[bi]);
                if (cp->bindings[bi].count > 1u && (cp->bindings[bi].type == 2u || cp->bindings[bi].type == 3u)) {
                    uint32_t extra = 0u;
                    if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                        for (uint32_t e = 0u; e < extra; ++e) {
                            transition_cs_slots(b_st, elems[e].vol_slot, elems[e].rt_slot);
                        }
                    }
                }
            }
            flush_cs_img_bars();

            if (!desc_bound) {
                VkDescriptorBufferBindingInfoEXT dbbi{};
                dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                dbbi.address = desc_buf_.GpuBase() + desc_slot_off_c;
                dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                             VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                ctx_->CmdBindDescriptorBuffersEXT(primary_cb_, 1, &dbbi);
                desc_bound = true;
            }

            uint8_t* set_ptr = desc_buf_.MappedBase() + desc_slot_off_c + d_off;
            const uint64_t safe_va = DefaultUboVa();
            const size_t cis_dsz_c = ctx_->desc_buf_props.combinedImageSamplerDescriptorSize;
            const size_t sdsz_c = ctx_->desc_buf_props.storageImageDescriptorSize;
            for (size_t bi = 0; bi < cp->bindings.size(); ++bi) {
                const auto& b = cp->bindings[bi];
                uint8_t* dst = set_ptr + cp->binding_offsets[bi];
                if (b.type == 0u) {
                    const uint64_t cb_va = (b.cbuf_index < 8u && c.cbuf_gpu_va[b.cbuf_index] != 0)
                                               ? c.cbuf_gpu_va[b.cbuf_index] : safe_va;
                    const uint32_t cb_sz = (b.cbuf_index < 8u && c.cbuf_size[b.cbuf_index] > 0)
                                               ? c.cbuf_size[b.cbuf_index] : 256u;
                    write_pbuf_ubo(dst, cb_va, cb_sz);
                } else if (b.type == 1u) {
                    const uint64_t sb_va = (bi < kMaxShaderBindings && c.bound_ssbo_va[bi] != 0) ? c.bound_ssbo_va[bi] : safe_va;
                    const uint32_t sb_sz = (bi < kMaxShaderBindings && c.bound_ssbo_sz[bi] > 0) ? c.bound_ssbo_sz[bi] : 256u;
                    write_pbuf_ssbo(dst, sb_va, sb_sz);
                } else if (b.type == 2u) {
                    const auto* tex = (bi < kMaxShaderBindings && c.bound_tex[bi])
                                          ? static_cast<const CachedTexture*>(c.bound_tex[bi])
                                          : fallback_tex_;
                    if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                    const VkSampler samp = (bi < kMaxShaderBindings && c.bound_sampler[bi] != 0)
                                               ? reinterpret_cast<VkSampler>(c.bound_sampler[bi])
                                               : VK_NULL_HANDLE;
                    if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                        const int16_t vs_s = (bi < kMaxShaderBindings) ? c.bound_vol_slot[bi] : -1;
                        const int16_t rs_s = (bi < kMaxShaderBindings) ? c.bound_rt_slot[bi] : -1;
                        const bool use_general =
                            (vs_s >= 0 && static_cast<uint32_t>(vs_s) < 384u &&
                             ((cs_storage_vol_mask[vs_s >> 6] >> (vs_s & 63)) & 1ull) != 0ull) ||
                            (rs_s >= 0 && static_cast<uint32_t>(rs_s) < kMaxRtSlots &&
                             ((cs_storage_rt_mask[rs_s >> 6] >> (rs_s & 63)) & 1ull) != 0ull);
                        const bool want_arr = (b.tex_type == 3u);
                        if (use_general) {
                            VkDescriptorImageInfo dii{};
                            dii.sampler = (samp != VK_NULL_HANDLE) ? samp : tex_cache_.DefaultSampler();
                            dii.imageView = (want_arr && tex->view_2d_array != VK_NULL_HANDLE)
                                                ? tex->view_2d_array
                                                : tex->view;
                            dii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                            VkDescriptorGetInfoEXT gi{};
                            gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                            gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                            gi.data.pCombinedImageSampler = &dii;
                            ctx_->GetDescriptorEXT(ctx_->device, &gi, cis_dsz_c, dst);
                        } else {
                            tex_cache_.WriteDescriptor(*tex, dst, samp, want_arr);
                        }
                        if (b.count > 1u) {
                            uint32_t extra = 0u;
                            const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra);
                            for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                uint8_t* adst = dst + static_cast<size_t>(ai) * cis_dsz_c;
                                const CachedTexture* atex = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].tex != nullptr)
                                                                ? static_cast<const CachedTexture*>(elems[ai - 1u].tex)
                                                                : fallback_tex_;
                                if (atex == nullptr || atex->view == VK_NULL_HANDLE) atex = fallback_tex_;
                                const VkSampler asamp = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].sampler != 0ull)
                                                            ? reinterpret_cast<VkSampler>(elems[ai - 1u].sampler)
                                                            : VK_NULL_HANDLE;
                                const int16_t avs = (elems != nullptr && ai - 1u < extra) ? elems[ai - 1u].vol_slot : -1;
                                const int16_t ars = (elems != nullptr && ai - 1u < extra) ? elems[ai - 1u].rt_slot : -1;
                                const bool a_use_gen =
                                    (avs >= 0 && static_cast<uint32_t>(avs) < 384u &&
                                     ((cs_storage_vol_mask[avs >> 6] >> (avs & 63)) & 1ull) != 0ull) ||
                                    (ars >= 0 && static_cast<uint32_t>(ars) < kMaxRtSlots &&
                                     ((cs_storage_rt_mask[ars >> 6] >> (ars & 63)) & 1ull) != 0ull);
                                if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                    if (a_use_gen) {
                                        VkDescriptorImageInfo dii{};
                                        dii.sampler = (asamp != VK_NULL_HANDLE) ? asamp : tex_cache_.DefaultSampler();
                                        dii.imageView = (want_arr && atex->view_2d_array != VK_NULL_HANDLE)
                                                            ? atex->view_2d_array
                                                            : atex->view;
                                        dii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                                        VkDescriptorGetInfoEXT gi{};
                                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                        gi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                        gi.data.pCombinedImageSampler = &dii;
                                        ctx_->GetDescriptorEXT(ctx_->device, &gi, cis_dsz_c, adst);
                                    } else {
                                        tex_cache_.WriteDescriptor(*atex, adst, asamp, want_arr);
                                    }
                                } else {
                                    std::memcpy(adst, dst, cis_dsz_c);
                                }
                            }
                        }
                    }
                } else if (b.type == 4u || b.type == 5u) {
                    VkDescriptorAddressInfoEXT ai{};
                    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    const bool has_tb = (bi < kMaxShaderBindings && c.bound_ssbo_va[bi] != 0);
                    ai.address = has_tb ? c.bound_ssbo_va[bi] : safe_va;
                    ai.range = (has_tb && c.bound_ssbo_sz[bi] > 0) ? c.bound_ssbo_sz[bi] : 256u;
                    const VkFormat tb_fmt = has_tb ? static_cast<VkFormat>(c.bound_sampler[bi]) : VK_FORMAT_UNDEFINED;
                    ai.format = (tb_fmt != VK_FORMAT_UNDEFINED) ? tb_fmt : MapImgFormatToVk(b.img_format);
                    VkDescriptorGetInfoEXT gi{};
                    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi.type = (b.type == 4u) ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                             : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                    if (b.type == 4u) gi.data.pUniformTexelBuffer = &ai;
                    else gi.data.pStorageTexelBuffer = &ai;
                    const size_t dsz = (b.type == 4u) ? ctx_->desc_buf_props.uniformTexelBufferDescriptorSize
                                                      : ctx_->desc_buf_props.storageTexelBufferDescriptorSize;
                    ctx_->GetDescriptorEXT(ctx_->device, &gi, dsz, dst);
                } else if (b.type == 3u) {
                    const auto* tex = (bi < kMaxShaderBindings && c.bound_tex[bi])
                                          ? static_cast<const CachedTexture*>(c.bound_tex[bi])
                                          : fallback_tex_;
                    if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                    if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                        VkDescriptorImageInfo dii{};
                        dii.imageView = tex->view;
                        dii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                        gi.data.pStorageImage = &dii;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, sdsz_c, dst);
                        if (b.count > 1u) {
                            uint32_t extra = 0u;
                            const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra);
                            for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                uint8_t* adst = dst + static_cast<size_t>(ai) * sdsz_c;
                                const CachedTexture* atex = (elems != nullptr && ai - 1u < extra && elems[ai - 1u].tex != nullptr)
                                                                ? static_cast<const CachedTexture*>(elems[ai - 1u].tex)
                                                                : fallback_tex_;
                                if (atex == nullptr || atex->view == VK_NULL_HANDLE) atex = fallback_tex_;
                                if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                    VkDescriptorImageInfo adii{};
                                    adii.imageView = atex->view;
                                    adii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                                    VkDescriptorGetInfoEXT agi{};
                                    agi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                    agi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                                    agi.data.pStorageImage = &adii;
                                    ctx_->GetDescriptorEXT(ctx_->device, &agi, sdsz_c, adst);
                                } else {
                                    std::memcpy(adst, dst, sdsz_c);
                                }
                            }
                        }
                    }
                }
            }

            if (pend_any) {
                ++cs_bars_total;
                const bool tracked = ((c.barrier_flags & kCsBarrierTracked) != 0u);
                if (tracked) ++cs_bars_tracked;
                bool cur_any_wr = false;
                if (tracked && (c.barrier_flags & kCsBarrierBefore) != 0u &&
                    !pend_any_buf_wr && n_w_buf == 0u && n_w_img == 0u &&
                    (n_r_buf > 0u || n_r_img > 0u)) {
                    for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                        const auto& b = cp->bindings[bi];
                        if (((b.type == 1u || b.type == 5u) && (b.is_written || b.type == 5u)) ||
                            (b.type == 3u && (b.is_written || !b.is_read))) {
                            cur_any_wr = true;
                            break;
                        }
                    }
                }
                bool need_cs_bar =
                    pend_overflow ||
                    (c.indirect_gpu_va != 0 && (pend_any_buf_wr || n_w_buf > 0u || pend_overflow)) ||
                    (tracked && (c.barrier_flags & kCsBarrierBefore) != 0u &&
                     (pend_any_buf_wr || n_w_buf > 0u || n_w_img > 0u ||
                      (cur_any_wr && (n_r_buf > 0u || n_r_img > 0u))));
                if (!need_cs_bar && n_w_buf > 0u) {
                    for (uint32_t s = 0; s < 8u && !need_cs_bar; ++s) {
                        if ((c.cbuf_mask & (1u << s)) != 0u && c.cbuf_gpu_va[s] != 0) {
                            const uint64_t lo = c.cbuf_gpu_va[s];
                            const uint64_t hi = lo + (c.cbuf_size[s] ? c.cbuf_size[s] : 256u);
                            if (buf_overlaps(pend_w_buf, n_w_buf, lo, hi)) need_cs_bar = true;
                        }
                    }
                }
                for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings && !need_cs_bar; ++bi) {
                    const auto& b = cp->bindings[bi];
                    if (b.type == 1u || b.type == 4u || b.type == 5u) {
                        const uint64_t va = c.bound_ssbo_va[bi];
                        if (va == 0) continue;
                        const uint64_t hi = va + (c.bound_ssbo_sz[bi] ? c.bound_ssbo_sz[bi] : 256u);
                        const bool wr = b.is_written || b.type == 5u;
                        if (buf_overlaps(pend_w_buf, n_w_buf, va, hi) ||
                            (wr && buf_overlaps(pend_r_buf, n_r_buf, va, hi))) {
                            need_cs_bar = true;
                        }
                    } else if (b.type == 2u || b.type == 3u) {
                        const bool wr = (b.type == 3u) && (b.is_written || !b.is_read);
                        const void* tx = c.bound_tex[bi];
                        const int16_t rs = c.bound_rt_slot[bi];
                        const int16_t vs = c.bound_vol_slot[bi];
                        if (img_matches(pend_w_img, n_w_img, tx, rs, vs) ||
                            (wr && img_matches(pend_r_img, n_r_img, tx, rs, vs))) {
                            need_cs_bar = true;
                        }
                        if (!need_cs_bar && b.count > 1u) {
                            uint32_t extra = 0u;
                            if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                                for (uint32_t e = 0u; e < extra && !need_cs_bar; ++e) {
                                    if (img_matches(pend_w_img, n_w_img, elems[e].tex, elems[e].rt_slot, elems[e].vol_slot) ||
                                        (wr && img_matches(pend_r_img, n_r_img, elems[e].tex, elems[e].rt_slot, elems[e].vol_slot))) {
                                        need_cs_bar = true;
                                    }
                                }
                            }
                        }
                    }
                }
                if (need_cs_bar) {
                    ++cs_bars_emitted;
                    emit_cs_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                        VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
                }
            }

            uint64_t best_ioff = UINT64_MAX;
            VkBuffer ind_cs_buf = ssbo_pool_.Handle();
            VkDeviceSize ind_cs_off = 0;
            if (c.indirect_gpu_va != 0 && ctx_->CmdDispatchIndirect != nullptr && !gpu_written_ranges_.empty()) {
                const uint64_t ssbo_base = ssbo_pool_.GpuBase();
                uint64_t best_gva = 0;
                for (const auto& r : gpu_written_ranges_) {
                    if (c.indirect_gpu_va >= r.gva && c.indirect_gpu_va + 12ull <= r.end &&
                        r.hva >= ssbo_base && r.gva >= best_gva) {
                        best_gva = r.gva;
                        best_ioff = (r.hva - ssbo_base) + (c.indirect_gpu_va - r.gva);
                    }
                }
                if (best_ioff != UINT64_MAX) {
                    ind_cs_off = best_ioff;
                    if (ind_clamp_pipe_ != VK_NULL_HANDLE && ind_clamp_buf_.MappedBase() != nullptr &&
                        ctx_->CmdPushConstants != nullptr && ind_clamp_cursor_ < kMaxIndClampCmds &&
                        best_ioff + 12ull <= ssbo_pool_.Capacity()) {
                        const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
                        auto* jobs_cpu = reinterpret_cast<IndClampJob*>(
                            ind_clamp_buf_.MappedBase() + ind_slot_base + kIndClampJobsBase);
                        const uint32_t cmd_idx = ind_clamp_cursor_++;
                        jobs_cpu[cmd_idx] = {ssbo_base + best_ioff, cmd_idx * 8u, UINT32_MAX};
                        const uint64_t slot_va = ind_clamp_buf_.GpuBase() + ind_slot_base;
                        const IndClampPushConsts ipc{
                            slot_va + kIndClampJobsBase + static_cast<uint64_t>(cmd_idx) * sizeof(IndClampJob),
                            slot_va + kIndClampOutBase,
                            slot_va,
                            1u,
                            (ctx_->props.limits.maxComputeWorkGroupCount[0] < 65535u)
                                ? ctx_->props.limits.maxComputeWorkGroupCount[0] : 65535u,
                            (ctx_->props.limits.maxComputeWorkGroupCount[1] < 65535u)
                                ? ctx_->props.limits.maxComputeWorkGroupCount[1] : 65535u,
                            (ctx_->props.limits.maxComputeWorkGroupCount[2] < 65535u)
                                ? ctx_->props.limits.maxComputeWorkGroupCount[2] : 65535u,
                        };
                        VkMemoryBarrier pre_cmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 1, &pre_cmb, 0, nullptr, 0, nullptr);
                        ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ind_clamp_pipe_);
                        ctx_->CmdPushConstants(primary_cb_, ind_clamp_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                               0u, sizeof(ipc), &ipc);
                        ctx_->CmdDispatch(primary_cb_, 1u, 1u, 1u);
                        VkMemoryBarrier cmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                            VK_ACCESS_SHADER_WRITE_BIT,
                                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                                VK_ACCESS_SHADER_WRITE_BIT};
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 1, &cmb, 0, nullptr, 0, nullptr);
                        ind_cs_buf = ind_clamp_buf_.Handle();
                        ind_cs_off = ind_slot_base + kIndClampOutBase + static_cast<size_t>(cmd_idx) * 32u;
                    }
                }
            }

            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, cp->pipeline);
            if (cp->uses_rescaling && ctx_->CmdPushConstants != nullptr) {
                const uint32_t rc[6]{0, 0, 0, 0, 0, 0};
                ctx_->CmdPushConstants(primary_cb_, cp->layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rc), rc);
            }
            const uint32_t buf_idx = 0;
            const VkDeviceSize off_dev = d_off;
            ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                   cp->layout, 0, 1, &buf_idx, &off_dev);
            const bool prof_cs = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
            uint16_t cs_q0 = 0, cs_q1 = 0;
            if (prof_cs) {
                cs_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
                cs_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
                ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, cs_q0);
            }
#ifndef MARIACHII_PUBLIC_BUILD
            const auto probe_visibility = [&] {
                const VkMemoryBarrier visible{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                    VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &visible, 0, nullptr, 0, nullptr);
            };
            if (frame_hot_cfg_.probe_compute_sync & 1u) probe_visibility();
#endif
            bool did_ind_cs = false;
            if (best_ioff != UINT64_MAX) {
                ctx_->CmdDispatchIndirect(primary_cb_, ind_cs_buf, ind_cs_off);
                did_ind_cs = true;
            }
            if (!did_ind_cs) {
                ctx_->CmdDispatch(primary_cb_, c.grid[0], c.grid[1], c.grid[2]);
            }
#ifndef MARIACHII_PUBLIC_BUILD
            if (frame_hot_cfg_.probe_compute_sync & 2u) probe_visibility();
#endif
            if (prof_cs) {
                ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, cs_q1);
                gpu_prof_spans.push_back({0u, static_cast<uint16_t>(ci), cs_q0, cs_q1, 1u, 0u, 0u,
                                          c.code_va, c.grid[0], c.grid[1], c.grid[2]});
            }
            if (want_mid_cpu_rb && !mid_cpu_rb_emitted && static_cast<uint32_t>(ci) == mid_cpu_rb_cut_cs) {
                emit_mid_cpu_rb();
            }

            // Record exact read/write footprint for hazard-driven inter-dispatch barriers (single end-of-batch barrier below)
            pend_any = true;
            for (uint32_t s = 0; s < 8u; ++s) {
                if ((c.cbuf_mask & (1u << s)) != 0u && c.cbuf_gpu_va[s] != 0) {
                    add_buf(pend_r_buf, n_r_buf, c.cbuf_gpu_va[s],
                            c.cbuf_gpu_va[s] + (c.cbuf_size[s] ? c.cbuf_size[s] : 256u));
                }
            }
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const auto& b = cp->bindings[bi];
                if (b.type == 1u || b.type == 4u || b.type == 5u) {
                    const uint64_t va = c.bound_ssbo_va[bi];
                    if (va == 0) continue;
                    const uint64_t hi = va + (c.bound_ssbo_sz[bi] ? c.bound_ssbo_sz[bi] : 256u);
                    const bool wr = b.is_written || b.type == 5u;
                    if (wr) {
                        pend_any_buf_wr = true;
                        add_buf(pend_w_buf, n_w_buf, va, hi);
                    } else {
                        add_buf(pend_r_buf, n_r_buf, va, hi);
                    }
                } else if (b.type == 2u || b.type == 3u) {
                    const CsImgRef ir{c.bound_tex[bi], c.bound_rt_slot[bi], c.bound_vol_slot[bi]};
                    const bool img_wr = (b.type == 3u) && (b.is_written || !b.is_read);
                    if (img_wr) {
                        add_img(pend_w_img, n_w_img, ir);
                        const int32_t cs_rts = c.bound_rt_slot[bi];
                        if (cs_rts >= 0 && static_cast<uint32_t>(cs_rts) < rt_pool_active_) {
                            auto& cs_rt = rt_pool_[cs_rts];
                            if (cs_rt.linear_pitch > 0u) {
                                cs_rt.linear_dirty = true;
                            } else if (!present_wsi && cs_rt.rt_va >= 0x100000ull) {
                                const uint32_t cbpp = VkFormatTexelBpp(cs_rt.vk_fmt);
                                const uint32_t cbh = cs_rt.bl_bh_gobs > 0u ? cs_rt.bl_bh_gobs : 1u;
                                const size_t cbl = (cbpp > 0u) ? BlockLinearSize(cs_rt.width, cs_rt.height, cbpp, cbh) : 0u;
                                if (cbl > 0u && cbl <= 256u * 1024u) {
                                    cs_rt.bl_dirty = true;
                                }
                            }
                        }
                    } else {
                        add_img(pend_r_img, n_r_img, ir);
                    }
                    if (b.count > 1u) {
                        uint32_t extra = 0u;
                        if (const auto* elems = FindCsArrayElems(static_cast<uint32_t>(ci), static_cast<uint32_t>(bi), &extra)) {
                            for (uint32_t e = 0u; e < extra; ++e) {
                                if (elems[e].tex == nullptr && elems[e].rt_slot < 0 && elems[e].vol_slot < 0) continue;
                                const CsImgRef eir{elems[e].tex, elems[e].rt_slot, elems[e].vol_slot};
                                if (img_wr) {
                                    add_img(pend_w_img, n_w_img, eir);
                                    const int32_t ecs_rts = elems[e].rt_slot;
                                    if (ecs_rts >= 0 && static_cast<uint32_t>(ecs_rts) < rt_pool_active_) {
                                        auto& ecs_rt = rt_pool_[ecs_rts];
                                        if (ecs_rt.linear_pitch > 0u) {
                                            ecs_rt.linear_dirty = true;
                                        } else if (!present_wsi && ecs_rt.rt_va >= 0x100000ull) {
                                            const uint32_t cbpp = VkFormatTexelBpp(ecs_rt.vk_fmt);
                                            const uint32_t cbh = ecs_rt.bl_bh_gobs > 0u ? ecs_rt.bl_bh_gobs : 1u;
                                            const size_t cbl = (cbpp > 0u) ? BlockLinearSize(ecs_rt.width, ecs_rt.height, cbpp, cbh) : 0u;
                                            if (cbl > 0u && cbl <= 256u * 1024u) {
                                                ecs_rt.bl_dirty = true;
                                            }
                                        }
                                    }
                                } else {
                                    add_img(pend_r_img, n_r_img, eir);
                                }
                            }
                        }
                    }
                }
            }
            if (do_full_scan || live_pass_image_va == UINT64_MAX || image_compute) {
                for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                    const bool is_fog_cs = (c.code_va == 0x1475ff400ull);
                    if (cp->bindings[bi].type != 3u && !(is_fog_cs && cp->bindings[bi].type == 2u)) continue;
                    const int16_t vs = c.bound_vol_slot[bi];
                    if (vs >= 0 && static_cast<uint32_t>(vs) < vol_pool_active_) {
                        const auto& vl = vol_pool_[vs];
                        record_scan_image(true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                          vl.gpu_va, c.code_va, 0ull, vl.image, vl.layout, vl.format,
                                          vl.width, vl.height, (vl.tex_type == 2u) ? vl.depth : vl.array_layers,
                                          0u, 0u, vl.mip_levels, vl.array_layers, vl.tex_type == 2u);
                    }
                    const int16_t rs = c.bound_rt_slot[bi];
                    if (rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_) {
                        const auto& rt = rt_pool_[rs];
                        // A storage view can write integer payloads into a float
                        // allocation. Decode samples exactly as bound for this dispatch.
                        VkFormat format = rt.vk_fmt;
                        const auto* texture = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                        const auto view = texture ? texture->view : VK_NULL_HANDLE;
                        if (view != VK_NULL_HANDLE && view != rt.view) {
                            if (view == rt.view_r32_uint) format = VK_FORMAT_R32_UINT;
                            else if (view == rt.view_e5b9g9r9) format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
                            else if (view == rt.view_unorm) format = tegra::SrgbToUnormAlias(rt.vk_fmt);
                            if (format == VK_FORMAT_UNDEFINED) format = rt.vk_fmt;
                        }
                        record_scan_image(true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                          rt.rt_va, c.code_va, 0ull, rt.image, rt.layout, format,
                                          rt.width, rt.height, 1u, 0u, 0u, 1u, 1u, false, rs);
                    } else if (is_fog_cs && vs < 0 && c.bound_tex[bi] != nullptr && c.bound_tex[bi] != fallback_tex_) {
                        const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                        const uint32_t tf = static_cast<uint32_t>(t->view_key & 0x7Fu);
                        const uint32_t tct = static_cast<uint32_t>((t->view_key >> 7) & 7u);
                        const uint32_t td = static_cast<uint32_t>((t->view_key >> 28) & 0xFFFFu);
                        const uint32_t tt = static_cast<uint32_t>((t->view_key >> 11) & 0xFu);
                        VkFormat tfmt = VK_FORMAT_R8G8B8A8_UNORM;
                        if (tf == 0x1Bu && tct == 2u) tfmt = VK_FORMAT_R16_UNORM;
                        else if (tf == 0x1Bu) tfmt = VK_FORMAT_R16_SFLOAT;
                        else if (tf == 0x03u || tf == 0x26u || tf == 0x2Bu) tfmt = VK_FORMAT_R16G16B16A16_SFLOAT;
                        else if (tf == 0x0Fu) tfmt = VK_FORMAT_R32_SFLOAT;
                        if (t->image != VK_NULL_HANDLE && (tf == 0x1Bu || tf == 0x03u || tf == 0x26u || tf == 0x2Bu || tf == 0x08u)) {
                            record_scan_image(true, static_cast<uint32_t>(ci), static_cast<uint32_t>(bi),
                                              t->gpu_va, c.code_va, 0ull, t->image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                              tfmt, t->width, t->height, td > 0 ? td : 1u, 0u, 0u, 1u,
                                              (tt == 5u && td > 0) ? td : 1u, tt == 2u);
                        }
                    }
                }
            }
        }
        if (want_mid_cpu_rb && !mid_cpu_rb_emitted &&
            static_cast<uint32_t>(next_compute_idx) > mid_cpu_rb_cut_cs) {
            emit_mid_cpu_rb();
        }
        if (pend_any) {
            emit_cs_barrier(VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                VK_PIPELINE_STAGE_TRANSFER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                VK_ACCESS_UNIFORM_READ_BIT | VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT |
                                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        }
    };

    struct PassPixelProbe {
        uint32_t pass_idx = 0;
        uint32_t z_slice = 0;
        uint64_t rt_va = 0;
        uint32_t w = 0;
        uint32_t h = 0;
        uint32_t buf_off = 0;
        bool is_vol = false;
    };
    std::vector<PassPixelProbe> pass_probes;
    const size_t kProbeBufBase = static_cast<size_t>(kRtWidth) * kRtHeight * 4u + 4096u;
    const bool do_pass_probes = do_pixel_verify && ctx_->CmdCopyImageToBuffer != nullptr &&
                                (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 1200u ||
                                 wsi_frames_presented_ == 2550u);

    // Stitch all workers' Secondary CBs with per-RT-slot layout transitions & full MRT (RT0..RT7)!
    size_t next_ptr_fill_idx = 0u;
    for (uint32_t p = 0; p < num_passes; ++p) {
        emit_computes_before(p);
        emit_gpu_copies_before(p, UINT32_MAX);
        emit_cb_splices_before(p, UINT32_MAX);
        FlushPendingBcCopies(primary_cb_, p);
        if (next_ptr_fill_idx < ptr_list_fills_.size() && ctx_->CmdCopyBuffer != nullptr &&
            ptr_list_fills_[next_ptr_fill_idx].pass_index <= p) {
            VkMemoryBarrier pre_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                       VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_TRANSFER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                     1, &pre_mb, 0, nullptr, 0, nullptr);
            bool did_fill = false;
            while (next_ptr_fill_idx < ptr_list_fills_.size() &&
                   ptr_list_fills_[next_ptr_fill_idx].pass_index <= p) {
                const auto& batch = ptr_list_fills_[next_ptr_fill_idx++];
                if (batch.region_count > 0u) {
                    ctx_->CmdCopyBuffer(primary_cb_, vtx_ring_.Handle(), ssbo_pool_.Handle(),
                                        batch.region_count,
                                        ptr_list_copy_regions_.data() + batch.first_region);
                    did_fill = true;
                }
            }
            if (did_fill) {
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   VK_ACCESS_TRANSFER_WRITE_BIT,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                       VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0,
                                         1, &mb, 0, nullptr, 0, nullptr);
            }
        }
        const auto& pass = passes[p];
        const uint32_t att_cnt = (pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u;
        int slots[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        int vol_slots[8]{-1, -1, -1, -1, -1, -1, -1, -1};
        uint32_t vol_layers[8]{};
        uint32_t vol_mips[8]{};
        bool vol_is_layered[8]{};
        bool is_active_rt[kMaxRtSlots]{};
        bool is_active_vol[kMaxVolSlots]{};
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            if (rva == 0ull) {
                slots[r] = -2;
                continue;
            }
            const auto target = FindVolumeTarget(rva, pass, r);
            if (target.slot >= 0) {
                vol_slots[r] = target.slot;
                vol_layers[r] = target.layer;
                vol_mips[r] = target.mip;
                vol_is_layered[r] = target.layered;
                is_active_vol[target.slot] = true;
            } else {
                const VkFormat pass_rt_fmt = ResolvePassRtFormat(pass, r, rva == swapchain_rt_va_);
                slots[r] = find_rt_slot(rva, pass.width, pass.height, pass_rt_fmt, false);
                if (slots[r] >= 0 && static_cast<uint32_t>(slots[r]) < kMaxRtSlots) {
                    if (rt_pool_[slots[r]].image == VK_NULL_HANDLE) slots[r] = static_cast<int>(kMaxRtSlots - 1u);
                    is_active_rt[slots[r]] = true;
                }
            }
        }
        const int slot = slots[0];
        // Transition any compute/graphics-written (or newly allocated UNDEFINED) 3D/2D-Array/Cube volumes
        // (not active in this pass) to SHADER_READ_ONLY so no shader ever samples UNDEFINED garbage/Inf/NaN.
        if (dirty_vol_cnt > 0u) {
            uint32_t vkeep = 0u;
            for (uint32_t vi = 0u; vi < dirty_vol_cnt; ++vi) {
                const uint32_t vs = dirty_vol_list[vi];
                if (is_active_vol[vs]) {
                    dirty_vol_list[vkeep++] = static_cast<uint16_t>(vs);
                    continue;
                }
                in_dirty_vol[vs] = 0u;
                if (vol_pool_[vs].image != VK_NULL_HANDLE &&
                    vol_pool_[vs].layout == VK_IMAGE_LAYOUT_UNDEFINED &&
                    ctx_->CmdClearColorImage != nullptr) {
                    auto& vl = vol_pool_[vs];
                    const VkImageSubresourceRange vrng = vl.FullRange();
                    VkImageMemoryBarrier to_clr{};
                    to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                    to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_clr.image = vl.image;
                    to_clr.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                    VkClearColorValue cv{};
                    ctx_->CmdClearColorImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                    VkImageMemoryBarrier to_ro{};
                    to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                    to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_ro.image = vl.image;
                    to_ro.subresourceRange = vrng;
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_ro);
                    vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
                if (vol_pool_[vs].layout == VK_IMAGE_LAYOUT_GENERAL ||
                    vol_pool_[vs].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    auto& vl = vol_pool_[vs];
                    const VkImageLayout orig_lay = vl.layout;
                    const VkAccessFlags orig_src_acc = (orig_lay == VK_IMAGE_LAYOUT_GENERAL)
                                                           ? VK_ACCESS_SHADER_WRITE_BIT
                                                           : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    const VkPipelineStageFlags orig_stage = (orig_lay == VK_IMAGE_LAYOUT_GENERAL)
                                                                ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                                : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                    // Fill any unwritten cubemap tail mips per face (e.g. mip 2..7 when convolution or multi-frame
                    // updates only write upper mips on some faces) so high-roughness IBL samples never read cleared zeros
                    // and already-written faces are never clobbered.
                    if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.mip_levels > 1u &&
                        vl.AnyEverMipWritten() && ctx_->CmdBlitImage != nullptr) {
                        const VkFilter blit_filter = tegra::IsIntegerVkFormat(vl.format)
                                                         ? VK_FILTER_NEAREST
                                                         : VK_FILTER_LINEAR;
                        const uint32_t nl = (vl.array_layers < VolSlot::kMaxVolLayerMasks)
                                                ? vl.array_layers
                                                : VolSlot::kMaxVolLayerMasks;
                        for (uint32_t m = 1u; m < vl.mip_levels && m < 8u; ++m) {
                            const int32_t sw = static_cast<int32_t>((vl.width >> (m - 1u)) > 0u ? (vl.width >> (m - 1u)) : 1u);
                            const int32_t sh = static_cast<int32_t>((vl.height >> (m - 1u)) > 0u ? (vl.height >> (m - 1u)) : 1u);
                            const int32_t dw = static_cast<int32_t>((vl.width >> m) > 0u ? (vl.width >> m) : 1u);
                            const int32_t dh = static_cast<int32_t>((vl.height >> m) > 0u ? (vl.height >> m) : 1u);
                            uint32_t l = 0u;
                            while (l < nl) {
                                if (vl.IsEverLayerMipWritten(l, m) || !vl.IsEverLayerMipWritten(l, m - 1u)) {
                                    ++l;
                                    continue;
                                }
                                uint32_t l_end = l + 1u;
                                while (l_end < nl &&
                                       !vl.IsEverLayerMipWritten(l_end, m) &&
                                       vl.IsEverLayerMipWritten(l_end, m - 1u)) {
                                    ++l_end;
                                }
                                const uint32_t l_cnt = l_end - l;
                                VkImageMemoryBarrier pre[2]{};
                                pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre[0].srcAccessMask = orig_src_acc;
                                pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                pre[0].oldLayout = orig_lay;
                                pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[0].image = vl.image;
                                pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, l, l_cnt};
                                pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                pre[1].srcAccessMask = orig_src_acc;
                                pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                pre[1].oldLayout = orig_lay;
                                pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                pre[1].image = vl.image;
                                pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, l_cnt};
                                ctx_->CmdPipelineBarrier(primary_cb_, orig_stage,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);
                                VkImageBlit ib{};
                                ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, l, l_cnt};
                                ib.srcOffsets[1] = {sw, sh, 1};
                                ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, l, l_cnt};
                                ib.dstOffsets[1] = {dw, dh, 1};
                                ctx_->CmdBlitImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, blit_filter);
#ifndef MARIACHII_PUBLIC_BUILD
                                if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && m >= 2u) {
                                    static uint32_t s_cube_ablit_log = 0u;
                                    if (s_cube_ablit_log < 64u) {
                                        ++s_cube_ablit_log;
                                        platform::Log("cube_wr: [AUTO_BLIT] slot=%u va=0x%llx tt=%u w=%u l=%u..%u m=%u",
                                                      vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                                      vl.width, l, l + l_cnt, m);
                                    }
                                }
#endif
                                VkImageMemoryBarrier post[2]{};
                                post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                post[0].dstAccessMask = orig_src_acc;
                                post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                post[0].newLayout = orig_lay;
                                post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[0].image = vl.image;
                                post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, l, l_cnt};
                                post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                post[1].dstAccessMask = orig_src_acc;
                                post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                post[1].newLayout = orig_lay;
                                post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
                                post[1].image = vl.image;
                                post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, l_cnt};
                                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         orig_stage, 0, 0, nullptr, 0, nullptr, 2, post);
                                vl.MarkLayerRangeMipWritten(l, l_cnt, m);
                                l = l_end;
                            }
                        }
                    }
                    VkImageMemoryBarrier to_samp{};
                    to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_samp.srcAccessMask = orig_src_acc;
                    to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_samp.oldLayout = orig_lay;
                    to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_samp.image = vl.image;
                    to_samp.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(primary_cb_, orig_stage,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &to_samp);
                    vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                }
            }
            dirty_vol_cnt = vkeep;
        }
        // Transition any other RT slot from COLOR_ATTACHMENT, GENERAL, or TRANSFER_DST to SHADER_READ_ONLY (batched!)
        if (dirty_rt_cnt > 0u) {
            VkImageMemoryBarrier rt_bars[16]{};
            uint32_t rt_bar_cnt = 0u;
            VkPipelineStageFlags rt_src_st = 0u;
            uint32_t rkeep = 0u;
            for (uint32_t ri_d = 0u; ri_d < dirty_rt_cnt; ++ri_d) {
                const uint32_t s = dirty_rt_list[ri_d];
                if (is_active_rt[s]) {
                    dirty_rt_list[rkeep++] = static_cast<uint16_t>(s);
                    continue;
                }
                in_dirty_rt[s] = 0u;
                if (rt_pool_[s].image != VK_NULL_HANDLE &&
                    (rt_pool_[s].layout == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL ||
                     rt_pool_[s].layout == VK_IMAGE_LAYOUT_GENERAL ||
                     rt_pool_[s].layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)) {
                    VkImageMemoryBarrier& to_samp = rt_bars[rt_bar_cnt++];
                    to_samp = {};
                    to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    const VkImageLayout old_l = rt_pool_[s].layout;
                    to_samp.srcAccessMask = (old_l == VK_IMAGE_LAYOUT_GENERAL)
                                                ? VK_ACCESS_SHADER_WRITE_BIT
                                                : ((old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                       ? VK_ACCESS_TRANSFER_WRITE_BIT
                                                       : VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
                    to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    to_samp.oldLayout = old_l;
                    to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    to_samp.image = rt_pool_[s].image;
                    to_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                    rt_src_st |= (old_l == VK_IMAGE_LAYOUT_GENERAL)
                                     ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                     : ((old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                            ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                            : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT);
                    rt_pool_[s].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (rt_bar_cnt == 16u) {
                        ctx_->CmdPipelineBarrier(primary_cb_, rt_src_st,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 0, nullptr, 0, nullptr, rt_bar_cnt, rt_bars);
                        rt_bar_cnt = 0u;
                        rt_src_st = 0u;
                    }
                }
            }
            if (rt_bar_cnt > 0u) {
                ctx_->CmdPipelineBarrier(primary_cb_, rt_src_st,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, rt_bar_cnt, rt_bars);
            }
            dirty_rt_cnt = rkeep;
        }
        auto initialize_volume = [&](VolSlot& vl) {
            if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED && ctx_->CmdClearColorImage != nullptr) {
                const VkImageSubresourceRange vrng = vl.FullRange();
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = vl.image;
                to_clr.subresourceRange = vrng;
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_clr);
                VkClearColorValue cv{};
                ctx_->CmdClearColorImage(primary_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            }
        };
        const uint32_t self_split_draw =
            (p < pass_first_self_sample_draw_.size()) ? pass_first_self_sample_draw_[p] : UINT32_MAX;
        bool has_self_split_boundary = false;
        if (self_split_draw > pass.first_draw && self_split_draw < pass.first_draw + pass.draw_count &&
            pass_chunk_len_[p] >= 2u) {
            const uint32_t c0_chk = pass_chunk_first_[p];
            for (uint32_t ci = c0_chk + 1u; ci < c0_chk + pass_chunk_len_[p]; ++ci) {
                if (pass_chunks_[ci].first_draw == self_split_draw) {
                    has_self_split_boundary = true;
                    break;
                }
            }
        }
        const bool mid_pass_self_rt =
            has_self_split_boundary &&
            (pass.self_sample_rt || pass.self_sample_rt_mask != 0u) && ctx_->CmdCopyImage != nullptr;
        auto copy_self_sample_rts = [&](bool mid_pass) {
            const uint8_t eff_mask = static_cast<uint8_t>(pass.self_sample_rt_mask | (pass.self_sample_rt ? 1u : 0u));
            for (uint32_t rti = 0u; rti < att_cnt && rti < 8u; ++rti) {
                if ((eff_mask & (1u << rti)) == 0u) continue;
                const int src_s = slots[rti];
                const int vs = vol_slots[rti];
                if (vs < 0 && (src_s < 0 || static_cast<uint32_t>(src_s) >= kMaxRtSlots ||
                               rt_pool_[src_s].image == VK_NULL_HANDLE)) continue;
                const uint16_t raw_sc = (pass.self_scratch_slots[rti] != 0u)
                                            ? pass.self_scratch_slots[rti]
                                            : pass.self_scratch_slot;
                const uint32_t scratch = (raw_sc >= kMaxRtSlots - 11u && raw_sc <= kMaxRtSlots - 2u)
                                             ? raw_sc
                                             : (kMaxRtSlots - 2u);
                if (rt_pool_[scratch].image == VK_NULL_HANDLE) continue;
                auto& dst = rt_pool_[scratch];
                auto* vol = vs >= 0 ? &vol_pool_[vs] : nullptr;
                if (vol) initialize_volume(*vol);
                const auto image = vol ? vol->image : rt_pool_[src_s].image;
                auto& layout = vol ? vol->layout : rt_pool_[src_s].layout;
                const auto range = vol ? vol->FullRange()
                                       : VkImageSubresourceRange{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                const auto ic = feedback_slice(vol ? vol->width : rt_pool_[src_s].width,
                                               vol ? vol->height : rt_pool_[src_s].height,
                                               vol_mips[rti], vol_layers[rti], vol && vol->tex_type == 2u,
                                               dst.width, dst.height);
                VkImageMemoryBarrier cb_in[2]{};
                cb_in[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_in[0].srcAccessMask = layout == VK_IMAGE_LAYOUT_UNDEFINED
                    ? VkAccessFlags{0}
                    : (mid_pass
                           ? VkAccessFlags{VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT}
                           : VkAccessFlags{VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT});
                cb_in[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                cb_in[0].oldLayout = layout;
                cb_in[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                cb_in[0].image = image;
                cb_in[0].subresourceRange = range;
                cb_in[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_in[1].srcAccessMask = (dst.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                             ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u;
                cb_in[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_in[1].oldLayout = dst.layout;
                cb_in[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                cb_in[1].image = dst.image;
                cb_in[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         mid_pass ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                     VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                  : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, cb_in);
                ctx_->CmdCopyImage(primary_cb_, image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   dst.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                VkImageMemoryBarrier cb_out[2]{};
                cb_out[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_out[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                cb_out[0].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_READ_BIT;
                cb_out[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                cb_out[0].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                cb_out[0].image = image;
                cb_out[0].subresourceRange = range;
                cb_out[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                cb_out[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                cb_out[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                cb_out[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                cb_out[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                cb_out[1].image = dst.image;
                cb_out[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         mid_pass ? (VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT)
                                                  : (VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT),
                                         0, 0, nullptr, 0, nullptr, 2, cb_out);
                layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                if (vol) mark_dirty_vol(static_cast<uint32_t>(vs));
                else mark_dirty_rt(static_cast<uint32_t>(src_s));
                dst.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        };
        if (!mid_pass_self_rt && (pass.self_sample_rt || pass.self_sample_rt_mask != 0u) &&
            ctx_->CmdCopyImage != nullptr) {
            copy_self_sample_rts(false);
        }
        VkRenderingAttachmentInfo atts[8]{};
        uint32_t mip_feedback_mask = 0;
        uint32_t max_w = kMaxRtDimW;
        uint32_t max_h = kMaxRtDimH;
        bool any_color_bound = false;
        uint32_t ri_layer_count = 1u;
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const int vs = vol_slots[r];
            if (vs >= 0) {
                auto& vl = vol_pool_[vs];
                vl.last_used_frame = gpu_submit_seq_ + 1ull;
                initialize_volume(vl);
                const uint32_t scratch = mip_targets_[p][r];
                if (scratch) {
                    CopyFeedbackMip(vl, vol_mips[r], rt_pool_[kMaxRtSlots + scratch - 1], false);
                    mip_feedback_mask |= 1u << r;
                } else if (vl.layout != VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    VkImageMemoryBarrier to_att{};
                    to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    to_att.srcAccessMask = (vl.layout == VK_IMAGE_LAYOUT_GENERAL)
                                               ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT)
                                               : ((vl.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                      ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT)
                                                      : ((vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                             ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFER_WRITE_BIT) : 0u));
                    to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    to_att.oldLayout = vl.layout;
                    to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    to_att.image = vl.image;
                    to_att.subresourceRange = vl.FullRange();
                    ctx_->CmdPipelineBarrier(primary_cb_,
                                             (vl.layout == VK_IMAGE_LAYOUT_GENERAL)
                                                 ? VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT
                                                 : ((vl.layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                                        ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                           VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                           VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                        : ((vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                                               ? VK_PIPELINE_STAGE_TRANSFER_BIT
                                                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT)),
                                             VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                             0, nullptr, 0, nullptr, 1, &to_att);
                    vl.layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                    mark_dirty_vol(static_cast<uint32_t>(vs));
                }
                const uint32_t lyr = vol_layers[r];
                const uint32_t mip = vol_mips[r];
                const uint16_t lbit = static_cast<uint16_t>(1u << (lyr & 15u));
                const bool want_clr = (r == 0) ? pass.clear_on_load : ((pass.rt_clear_mask & (1u << r)) != 0);
                uint32_t written_layers = 1u;
                atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                if (scratch) {
                    atts[r].imageView = rt_pool_[kMaxRtSlots + scratch - 1].view;
                } else if (vol_is_layered[r] && vl.layered_view != VK_NULL_HANDLE) {
                    if (vl.tex_type == 8u && vl.array_layers == 12u && lyr == 6u &&
                        mip < 8u && vl.mip_views_hi[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views_hi[mip];
                    } else if ((vl.tex_type == 3u || vl.tex_type == 8u || vl.tex_type == 5u) &&
                               mip < 8u && vl.mip_views[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views[mip];
                    } else {
                        atts[r].imageView = vl.layered_view;
                    }
                    const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                    const uint32_t want_layers = (pass.rt_depth >= 2u && pass.rt_depth <= total_layers)
                                                     ? pass.rt_depth : total_layers;
                    written_layers = want_layers;
                    if (want_layers > ri_layer_count) ri_layer_count = want_layers;
                } else {
                    if ((vl.tex_type == 8u || vl.tex_type == 3u || vl.tex_type == 5u) && lyr < 24u && mip < 8u &&
                        vl.cube_face_mip_views[lyr][mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.cube_face_mip_views[lyr][mip];
                    } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && mip < 8u &&
                               vl.mip_views[mip] != VK_NULL_HANDLE) {
                        atts[r].imageView = vl.mip_views[mip];
                    } else if (vl.tex_type == 5u && (lyr >= 64u || mip > 0u)) {
                        const CachedTexture* sv = GetOrCreateVolSubSliceView(vl, lyr, mip, 1u, false);
                        atts[r].imageView = (sv != nullptr) ? sv->view : vl.layer_views[0];
                    } else {
                        atts[r].imageView = vl.layer_views[lyr];
                    }
                }
                atts[r].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                atts[r].loadOp = want_clr ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
                atts[r].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
                std::memcpy(atts[r].clearValue.color.float32,
                            ((pass.rt_clear_mask & (1u << r)) != 0u) ? pass.rt_clear_colors[r] : pass.clear_color,
                            sizeof(pass.clear_color));
                vl.layer_used_mask |= lbit;
                if (mip < 8u && mip < vl.mip_levels) {
#ifndef MARIACHII_PUBLIC_BUILD
                    if ((vl.tex_type == 3u || vl.tex_type == 8u) && vl.width == 256u && mip >= 2u) {
                        static uint32_t s_cube_rp_log = 0u;
                        if (s_cube_rp_log < 64u) {
                            ++s_cube_rp_log;
                            platform::Log("cube_wr: [BEGIN_RP] slot=%d va=0x%llx tt=%u w=%u lyr=%u cnt=%u mip=%u layered=%u pass=%u",
                                          vs, static_cast<unsigned long long>(vl.gpu_va), vl.tex_type,
                                          vl.width, lyr, written_layers, mip, vol_is_layered[r] ? 1u : 0u, pass.pass_index);
                        }
                    }
#endif
                    if (vol_is_layered[r]) {
                        vl.MarkLayerRangeMipWritten(lyr, written_layers, mip);
                    } else {
                        vl.MarkLayerMipWritten(lyr, mip);
                    }
                }
                const uint32_t mw = (vl.width >> mip) > 0u ? (vl.width >> mip) : 1u;
                const uint32_t mh = (vl.height >> mip) > 0u ? (vl.height >> mip) : 1u;
                if (mw < max_w) max_w = mw;
                if (mh < max_h) max_h = mh;
                any_color_bound = true;
                continue;
            }
            const int rs = slots[r];
            if (rs == -2) {
                atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
                atts[r].imageView = VK_NULL_HANDLE;
                atts[r].imageLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                atts[r].loadOp = VK_ATTACHMENT_LOAD_OP_DONT_CARE;
                atts[r].storeOp = VK_ATTACHMENT_STORE_OP_DONT_CARE;
                continue;
            }
            if (rs >= 0) {
                const VkImageLayout old_l = rt_pool_[rs].layout;
                VkImageMemoryBarrier to_att{};
                to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                VkPipelineStageFlags src_st = VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT;
                if (old_l == VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL) {
                    to_att.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                    src_st = VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
                } else if (old_l == VK_IMAGE_LAYOUT_GENERAL) {
                    to_att.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
                    src_st = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                } else if (old_l == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL) {
                    to_att.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_st = VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                } else if (old_l == VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL ||
                           old_l == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                    to_att.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_st = VK_PIPELINE_STAGE_TRANSFER_BIT;
                }
                to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                to_att.oldLayout = old_l;
                to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                to_att.image = rt_pool_[rs].image;
                to_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, src_st, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                         0, nullptr, 0, nullptr, 1, &to_att);
                rt_pool_[rs].layout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
                mark_dirty_rt(static_cast<uint32_t>(rs));
            }
            atts[r].sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
            if (rs >= 0) {
                atts[r].imageView = (rt_pool_[rs].is_srgb && ((pass.rt_srgb_mask & (1u << r)) == 0u) &&
                                     rt_pool_[rs].view_unorm != VK_NULL_HANDLE)
                                        ? rt_pool_[rs].view_unorm
                                        : rt_pool_[rs].view;
            } else {
                atts[r].imageView = target_view;
            }
            atts[r].imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            const bool never_rendered = (rs >= 0) && !rt_pool_[rs].ever_rendered;
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            const bool want_clr = (r == 0) ? pass.clear_on_load : ((pass.rt_clear_mask & (1u << r)) != 0);
            atts[r].loadOp = (want_clr || never_rendered) ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
            atts[r].storeOp = VK_ATTACHMENT_STORE_OP_STORE;
            if (want_clr) {
                std::memcpy(atts[r].clearValue.color.float32,
                            ((pass.rt_clear_mask & (1u << r)) != 0u) ? pass.rt_clear_colors[r] : pass.clear_color,
                            sizeof(pass.clear_color));
            } else {
                atts[r].clearValue.color.float32[0] = 0.0f;
                atts[r].clearValue.color.float32[1] = 0.0f;
                atts[r].clearValue.color.float32[2] = 0.0f;
                atts[r].clearValue.color.float32[3] = 0.0f;
            }
            if (rs >= 0) {
                if (s_dump_flag == 1 && (rva == 0x811e2a6000ull || rva == 0x811e04d000ull)) {
                    static uint32_t s_bk_logs = 0;
                    if (s_bk_logs < 8u) {
                        ++s_bk_logs;
                        uint64_t t0 = 0, t0_img = 0;
                        if (pass.draw_count > 0 && pass.first_draw < draws.size()) {
                            uint32_t bk_cnt = 0u;
                            const DrawBoundSlot* bk_db = DrawBoundsFor(pass.first_draw, &bk_cnt);
                            const auto* bk_cp = pipe_cache_.FindById(draws[pass.first_draw].pipeline_id);
                            if (bk_db && bk_cp) {
                                for (size_t bi = 0; bi < 8u && bi < bk_cnt && bi < bk_cp->bindings.size(); ++bi) {
                                    if (bk_cp->bindings[bi].type != 2u) continue;
                                    if (auto* ct = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bk_db[bi].a))) {
                                        if (ct->gpu_va != 0) { t0 = ct->gpu_va; t0_img = reinterpret_cast<uintptr_t>(ct->image); break; }
                                    }
                                }
                            }
                        }
                        platform::Log("gpu_dbg: BK960 f%llu p[%u] dst=slot%d(0x%llx fmt=%d rt0=0x%x) src=0x%llx(img=0x%llx)",
                                      static_cast<unsigned long long>(wsi_frames_presented_), p, rs,
                                      static_cast<unsigned long long>(rva), static_cast<int>(rt_pool_[rs].vk_fmt), pass.rt0_fmt,
                                      static_cast<unsigned long long>(t0), static_cast<unsigned long long>(t0_img));
                        for (uint32_t q = 0; q < rt_pool_active_; ++q) {
                            if (rt_pool_[q].rt_va == t0 && t0 != 0) {
                                platform::Log("gpu_dbg:   BK960_CAND slot=%u img=0x%llx %ux%u fmt=%d ever=%d rframe=%llu used=%d",
                                              q, static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(rt_pool_[q].image)),
                                              rt_pool_[q].width, rt_pool_[q].height, static_cast<int>(rt_pool_[q].vk_fmt),
                                              rt_pool_[q].ever_rendered ? 1 : 0,
                                              static_cast<unsigned long long>(rt_pool_[q].last_render_frame),
                                              rt_pool_[q].used_this_frame ? 1 : 0);
                            }
                        }
                    }
                }
                rt_pool_[rs].used_this_frame = true;
                rt_pool_[rs].ever_rendered = true;
                rt_pool_[rs].last_render_frame = gpu_submit_seq_ + 1ull;
                if (rt_pool_[rs].width < max_w) max_w = rt_pool_[rs].width;
                if (rt_pool_[rs].height < max_h) max_h = rt_pool_[rs].height;
                any_color_bound = true;
            } else {
                if (kRtWidth < max_w) max_w = kRtWidth;
                if (kRtHeight < max_h) max_h = kRtHeight;
                any_color_bound = true;
            }
        }
        if (!any_color_bound) {
            max_w = (pass.width > 0u && pass.width <= kMaxRtDimW) ? pass.width : kRtWidth;
            max_h = (pass.height > 0u && pass.height <= kMaxRtDimH) ? pass.height : kRtHeight;
        }

        bool pass_writes_depth = pass.clear_depth_on_load || !pass.HasAnyColorRt();
        bool any_draw_writes_depth = false;
        bool has_equal_depth_cmp = false;
        bool pass_tests_depth = false;
        bool pass_writes_stencil = pass.clear_stencil_on_load;
        bool pass_tests_stencil = false;
        for (uint32_t di = pass.first_draw; di < pass.first_draw + pass.draw_count && di < draws.size(); ++di) {
            if ((draws[di].draw_flags & 2u) != 0u) {
                pass_tests_depth = true;
                if ((draws[di].draw_flags & 4u) != 0u) {
                    pass_writes_depth = true;
                    any_draw_writes_depth = true;
                }
                if (((draws[di].draw_flags >> 4) & 7u) == 2u) has_equal_depth_cmp = true;
            }
            if (draw_res != nullptr && di < draw_res->size()) {
                const auto& st = (*draw_res)[di].State();
                if ((st.stencil_state & 1u) != 0u) {
                    pass_tests_stencil = true;
                    if (st.stencil_front_write_mask != 0u || st.stencil_back_write_mask != 0u) {
                        pass_writes_stencil = true;
                    }
                }
            }
        }
        bool suppress_bogus_dclr = false;
        const bool first_draw_ro_eq =
            (pass.draw_count > 0 && pass.first_draw < draws.size() &&
             (draws[pass.first_draw].draw_flags & 2u) != 0u &&
             (draws[pass.first_draw].draw_flags & 4u) == 0u &&
             (((draws[pass.first_draw].draw_flags >> 4) & 7u) == 2u));
        if (pass.clear_depth_on_load && (first_draw_ro_eq || (pass.draw_count > 0 && !any_draw_writes_depth && has_equal_depth_cmp))) {
            suppress_bogus_dclr = true;
            if (!any_draw_writes_depth) pass_writes_depth = !pass.HasAnyColorRt();
            static uint32_t s_dclr_logs = 0;
            if (s_dclr_logs < 8u) {
                ++s_dclr_logs;
                platform::Log("gpu_rec: suppressed bogus dclr on EQUAL-depth pass p=%u draws=%u any_dw=%d rt0=0x%llx zeta=0x%llx clr_z=%.2f",
                              p, pass.draw_count, any_draw_writes_depth ? 1 : 0,
                              static_cast<unsigned long long>(pass.rt_va),
                              static_cast<unsigned long long>(pass.zeta_va), pass.clear_depth);
            }
        }
        const uint32_t pzw = (pass.zeta_width >= 16u ? pass.zeta_width : pass.width) << pass.zeta_mip;
        const uint32_t pzh = (pass.zeta_height >= 16u ? pass.zeta_height : pass.height) << pass.zeta_mip;
        const VkFormat pass_dfmt = ResolvePassDepthFormat(pass);
        const int raw_dslot = find_depth_slot(pass.zeta_va, pzw, pzh, pass_dfmt);
        // If a pass has a D16_UNORM zeta bound (so pipelines expect VK_FORMAT_D16_UNORM), keep raw_dslot
        // attached in read-only layout when compatible rather than falling back to D32S8 depth_view_.
        const bool keep_d16_ro = (raw_dslot >= 0 && depth_pool_[raw_dslot].image != VK_NULL_HANDLE &&
                                  depth_pool_[raw_dslot].vk_fmt == VK_FORMAT_D16_UNORM &&
                                  depth_pool_[raw_dslot].width >= max_w && depth_pool_[raw_dslot].height >= max_h);
        const int dslot = ((pass_writes_depth || pass_tests_depth || pass_writes_stencil || pass_tests_stencil || keep_d16_ro) &&
                           raw_dslot >= 0 && depth_pool_[raw_dslot].image != VK_NULL_HANDLE)
                              ? raw_dslot : -1;
        const bool depth_ro_pass = (dslot >= 0 && !pass_writes_depth && !pass_writes_stencil);
        const VkImageLayout want_dlayout = depth_ro_pass
                                               ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                               : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        if (dirty_depth_cnt > 0u) {
            VkImageMemoryBarrier dbars[16]{};
            uint32_t dbar_cnt = 0u;
            uint32_t dkeep = 0u;
            for (uint32_t di_d = 0u; di_d < dirty_depth_cnt; ++di_d) {
                const uint32_t ds = dirty_depth_list[di_d];
                if (static_cast<int>(ds) == dslot) {
                    dirty_depth_list[dkeep++] = static_cast<uint16_t>(ds);
                    continue;
                }
                in_dirty_depth[ds] = 0u;
                if (depth_pool_[ds].image != VK_NULL_HANDLE &&
                    depth_pool_[ds].layout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    const VkImageAspectFlags dasp = (depth_pool_[ds].vk_fmt == VK_FORMAT_D16_UNORM)
                                                        ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                        : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                    VkImageMemoryBarrier& d_to_samp = dbars[dbar_cnt++];
                    d_to_samp = {};
                    d_to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    d_to_samp.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                    d_to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    d_to_samp.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    d_to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    d_to_samp.image = depth_pool_[ds].image;
                    d_to_samp.subresourceRange = {dasp, 0, depth_pool_[ds].mip_levels, 0, depth_pool_[ds].layers};
                    depth_pool_[ds].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    if (dbar_cnt == 16u) {
                        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                                 0, nullptr, 0, nullptr, dbar_cnt, dbars);
                        dbar_cnt = 0u;
                    }
                }
            }
            if (dbar_cnt > 0u) {
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                                         0, nullptr, 0, nullptr, dbar_cnt, dbars);
            }
            dirty_depth_cnt = dkeep;
        }
        if (dslot >= 0) {
            const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
            const VkImageLayout old_dl = depth_pool_[dslot].layout;
            if (old_dl != want_dlayout) {
                VkImageMemoryBarrier dbar{};
                dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                dbar.srcAccessMask = (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                                         ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                         : ((old_dl == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                                             old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                                                ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u);
                dbar.dstAccessMask = depth_ro_pass
                                         ? (VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_SHADER_READ_BIT)
                                         : attachment_access(true, true, true);
                dbar.oldLayout = old_dl;
                dbar.newLayout = want_dlayout;
                dbar.image = depth_pool_[dslot].image;
                dbar.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                const VkPipelineStageFlags src_st =
                    (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
                        ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                        : ((old_dl == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL ||
                            old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL)
                               ? (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                  VK_PIPELINE_STAGE_VERTEX_SHADER_BIT)
                               : VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT);
                VkPipelineStageFlags dst_st = VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                              VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT;
                if (depth_ro_pass) dst_st |= VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                ctx_->CmdPipelineBarrier(primary_cb_, src_st, dst_st, 0, 0, nullptr, 0, nullptr, 1, &dbar);
                depth_pool_[dslot].layout = want_dlayout;
                depth_pool_[dslot].layout_init = true;
                if (want_dlayout == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    mark_dirty_depth(static_cast<uint32_t>(dslot));
                }
            } else if (old_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL && depth_pool_[dslot].layout_init) {
                VkImageMemoryBarrier dbar{};
                dbar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                dbar.srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                dbar.dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                dbar.oldLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                dbar.newLayout = VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                dbar.image = depth_pool_[dslot].image;
                dbar.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &dbar);
            }
        }
        const bool mid_pass_self_depth =
            has_self_split_boundary && pass.self_sample_depth && dslot >= 0 && ctx_->CmdCopyImage != nullptr;
        auto copy_self_sample_depth = [&](bool mid_pass) {
            constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
            if (depth_pool_[kScratchDepthSlot].image != VK_NULL_HANDLE &&
                depth_pool_[kScratchDepthSlot].vk_fmt == depth_pool_[dslot].vk_fmt) {
                const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                    ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                    : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                const uint32_t src_lyr = (pass.zeta_layer < depth_pool_[dslot].layers) ? pass.zeta_layer : 0u;
                const VkImageLayout target_dl = mid_pass ? depth_pool_[dslot].layout : want_dlayout;
                VkImageMemoryBarrier db_in[2]{};
                db_in[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_in[0].srcAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
                db_in[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                db_in[0].oldLayout = depth_pool_[dslot].layout;
                db_in[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                db_in[0].image = depth_pool_[dslot].image;
                db_in[0].subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                db_in[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_in[1].srcAccessMask = (depth_pool_[kScratchDepthSlot].layout == VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL)
                                             ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT) : 0u;
                db_in[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db_in[1].oldLayout = depth_pool_[kScratchDepthSlot].layout;
                db_in[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                db_in[1].image = depth_pool_[kScratchDepthSlot].image;
                db_in[1].subresourceRange = {dasp, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         mid_pass ? (VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT |
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT)
                                                  : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, db_in);
                VkImageCopy dic{};
                dic.srcSubresource = {dasp, 0, src_lyr, 1};
                dic.dstSubresource = {dasp, 0, 0, 1};
                const uint32_t cw = depth_pool_[dslot].width < depth_pool_[kScratchDepthSlot].width
                                        ? depth_pool_[dslot].width : depth_pool_[kScratchDepthSlot].width;
                const uint32_t ch = depth_pool_[dslot].height < depth_pool_[kScratchDepthSlot].height
                                        ? depth_pool_[dslot].height : depth_pool_[kScratchDepthSlot].height;
                dic.extent = {cw > 0 ? cw : 1u, ch > 0 ? ch : 1u, 1u};
                ctx_->CmdCopyImage(primary_cb_, depth_pool_[dslot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   depth_pool_[kScratchDepthSlot].image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &dic);
                VkImageMemoryBarrier db_out[2]{};
                db_out[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_out[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                db_out[0].dstAccessMask = VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT;
                db_out[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                db_out[0].newLayout = target_dl;
                db_out[0].image = depth_pool_[dslot].image;
                db_out[0].subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                db_out[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                db_out[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                db_out[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                db_out[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                db_out[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                db_out[1].image = depth_pool_[kScratchDepthSlot].image;
                db_out[1].subresourceRange = {dasp, 0, 1, 0, 1};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 2, db_out);
                depth_pool_[dslot].layout = target_dl;
                if (target_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                    mark_dirty_depth(static_cast<uint32_t>(dslot));
                }
                depth_pool_[kScratchDepthSlot].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        };
        if (!mid_pass_self_depth && pass.self_sample_depth && dslot >= 0 && ctx_->CmdCopyImage != nullptr) {
            copy_self_sample_depth(false);
        }
        const bool is_persistent_darray =
            (dslot >= 0 && (depth_pool_[dslot].layers > 8u || depth_pool_[dslot].mip_levels > 1u ||
                            (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM &&
                             depth_pool_[dslot].layer_stride > 0ull &&
                             depth_pool_[dslot].layer_views[0] == VK_NULL_HANDLE)));
        const bool depth_has_stencil = (dslot < 0 || depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM);
        VkRenderingAttachmentInfo datt{};
        datt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        if (dslot >= 0) {
            const uint32_t layer_idx = (pass.zeta_layer < depth_pool_[dslot].layers) ? pass.zeta_layer : 0u;
            if (is_persistent_darray) {
                datt.imageView = GetDepthLayerMipView(depth_pool_[dslot], layer_idx, pass.zeta_mip);
            } else if (ri_layer_count > 1u && depth_pool_[dslot].layers >= ri_layer_count) {
                datt.imageView = (depth_pool_[dslot].att_view != VK_NULL_HANDLE)
                                     ? depth_pool_[dslot].att_view
                                     : depth_pool_[dslot].view;
            } else {
                datt.imageView = (depth_pool_[dslot].layer_views[layer_idx] != VK_NULL_HANDLE)
                                     ? depth_pool_[dslot].layer_views[layer_idx]
                                     : depth_pool_[dslot].att_view;
            }
            if (datt.imageView == VK_NULL_HANDLE) {
                datt.imageView = GetDepthLayerMipView(depth_pool_[dslot], layer_idx, pass.zeta_mip);
            }
            if (datt.imageView == VK_NULL_HANDLE) {
                datt.imageView = depth_view_;
            }
        } else {
            datt.imageView = depth_view_;
        }
        datt.imageLayout = (dslot >= 0) ? want_dlayout : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
        const uint32_t layer_idx = (dslot >= 0 && pass.zeta_layer < depth_pool_[dslot].layers)
                                       ? pass.zeta_layer : 0u;
        const uint8_t layer_bit = static_cast<uint8_t>(1u << (layer_idx & 7u));
        const bool depth_first_use = (dslot >= 0 && !is_persistent_darray)
                                         ? ((depth_pool_[dslot].layer_used_mask & layer_bit) == 0u)
                                         : false;
        const bool suppress_copied_empty_dclr =
            (dslot >= 0 && pass.draw_count == 0 && pass.clear_depth_on_load &&
             ((depth_pool_[dslot].copied_base_depth && layer_idx == 0u && pass.zeta_mip == 0u) ||
              pass.zeta_layer >= depth_pool_[dslot].layers));
        datt.loadOp = (dslot >= 0 && !depth_ro_pass && !suppress_bogus_dclr && !suppress_copied_empty_dclr &&
                       (pass.clear_depth_on_load || depth_first_use))
                          ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        datt.storeOp = (dslot >= 0 && !depth_ro_pass) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
        datt.clearValue.depthStencil = {pass.clear_depth, pass.clear_stencil};
        VkRenderingAttachmentInfo satt{};
        satt.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        satt.imageView = datt.imageView;
        satt.imageLayout = datt.imageLayout;
        satt.loadOp = (dslot >= 0 && !depth_ro_pass && (pass.clear_stencil_on_load || depth_first_use))
                          ? VK_ATTACHMENT_LOAD_OP_CLEAR : VK_ATTACHMENT_LOAD_OP_LOAD;
        satt.storeOp = (dslot >= 0 && !depth_ro_pass) ? VK_ATTACHMENT_STORE_OP_STORE : VK_ATTACHMENT_STORE_OP_NONE;
        satt.clearValue.depthStencil = {pass.clear_depth, pass.clear_stencil};
        if (dslot >= 0) {
            if (!is_persistent_darray) depth_pool_[dslot].layer_used_mask |= layer_bit;
            const uint32_t dmw = (depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u;
            const uint32_t dmh = (depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u;
            if (!pass.HasAnyColorRt()) {
                if (dmw > max_w) max_w = dmw;
                if (dmh > max_h) max_h = dmh;
            } else {
                if (dmw < max_w) max_w = dmw;
                if (dmh < max_h) max_h = dmh;
            }
        }

        // Dispatch Switch 2 Compute-Mesh Emulation (Task -> Dist -> Mesh) BEFORE vkCmdBeginRendering!
        if (pass.has_mesh_draws && any_mesh_frame && draw_res != nullptr && !mesh_allocs.empty()) {
            const bool prof_me = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
            uint16_t me_q0 = 0, me_q1 = 0;
            if (prof_me) {
                me_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
                me_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
                ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, me_q0);
            }
            const uint32_t d0 = pass.first_draw;
            const uint32_t d1 = d0 + pass.draw_count;
            bool mesh_desc_bound = false;
            bool dispatched_any = false;
            uint8_t* desc_cpu_m = desc_buf_.MappedBase() + desc_slot_off_c;
            const uint64_t safe_va_m = DefaultUboVa();
            const uint32_t buf_idx_m = 0u;

            auto write_ssbo_desc = [&](uint8_t* dst, uint64_t addr, uint64_t range) {
                write_pbuf_ssbo(dst, addr, range);
            };

            // Synchronize previous pass's vertex reads of mesh_arena_ before this pass reuses mesh_bump / task_arena.
            const size_t pass_counter_off = counter_slot_base + (p % kMeshCountersPerSlot) * counter_stride;
            {
                VkMemoryBarrier pre_rst{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_TRANSFER_READ_BIT,
                                        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                            VK_ACCESS_SHADER_WRITE_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                                             VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 1, &pre_rst, 0, nullptr, 0, nullptr);
            }

            struct BatchedMeshDraw {
                uint32_t di;
                const shader::CompiledPipeline* cp;
                VkDeviceSize off_dev;
                VkDeviceSize prep_off;
                VkDeviceSize dist_off;
                uint32_t prep_pc[2];
            };
            static std::vector<BatchedMeshDraw> s_batch_mesh;
            s_batch_mesh.clear();
            bool any_prep_pass = false;
            bool any_task_pass = false;
            bool zeroed_skipped_mesh = false;
            const size_t prep_step = AlignUp(
                static_cast<size_t>(mesh_ind_prep_desc_size_ > 0u ? mesh_ind_prep_desc_size_ : desc_align_),
                desc_align_);

            for (uint32_t di = d0; di < d1 && di < draws.size() && di < draw_res->size(); ++di) {
                const auto& d = draws[di];
                const auto& dr = (*draw_res)[di];
                uint32_t db_m_cnt = 0u;
                const DrawBoundSlot* db_m = DrawBoundsFor(di, &db_m_cnt);
                const auto& ma = mesh_allocs[di];
                if (d.pipeline_id == 0 || ma.out_off == UINT64_MAX || ma.groups == 0u) continue;
                auto skip_mesh_draw = [&](bool count_desc_skip) {
                    if (count_desc_skip) {
                        desc_skip_mesh_.fetch_add(1, std::memory_order_relaxed);
                    }
                    // Parallel workers may already have recorded CmdDrawIndirect referencing ma.args_off + 16;
                    // zero both dispatch and draw indirect args so stale mesh_arena_ contents never hang the GPU.
                    if (ma.args_off != UINT64_MAX && ctx_->CmdFillBuffer != nullptr) {
                        ctx_->CmdFillBuffer(primary_cb_, mesh_arena_.Handle(), ma.args_off, 32u, 0u);
                        zeroed_skipped_mesh = true;
                    }
                };
                const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                if (!cp || !cp->is_mesh_emul || cp->pipeline == VK_NULL_HANDLE ||
                    cp->mesh_cs_pipeline == VK_NULL_HANDLE) {
                    if (cp != nullptr && cp->is_mesh_emul &&
                        (cp->pipeline == VK_NULL_HANDLE || cp->mesh_cs_pipeline == VK_NULL_HANDLE)) {
                        shader::RecordAsyncDeferredDraw();
                    }
                    skip_mesh_draw(false);
                    continue;
                }
                const uint32_t d_off = (di < draw_desc_off_.size()) ? draw_desc_off_[di] : d.descriptor_offset;
                const size_t m_need = (cp->desc_set_size > 0u) ? cp->desc_set_size : desc_align_;
                if (d_off == UINT32_MAX || static_cast<size_t>(d_off) + m_need > desc_half_cap_c ||
                    (draw_desc_off_.empty() && !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + d_off, m_need))) {
                    skip_mesh_draw(true);
                    continue;
                }

                // Write all user descriptors + emulation SSBO descriptors into desc_buf_ at d_off
                uint8_t* set_ptr = desc_cpu_m + d_off;
                for (size_t bi = 0; bi < cp->bindings.size(); ++bi) {
                    const auto& b = cp->bindings[bi];
                    uint8_t* dst = set_ptr + cp->binding_offsets[bi];
                    const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                    if (b.type == 0u) {
                        uint64_t uva = safe_va_m;
                        uint32_t usz = 256u;
                        if (b.cbuf_index < 18u) {
                            const uint64_t cva = dr.CbufGpuVa(st_idx, b.cbuf_index);
                            if (cva != 0ull) {
                                uva = cva;
                                usz = dr.CbufSize(st_idx, b.cbuf_index);
                            }
                        }
                        write_pbuf_ubo(dst, uva, usz);
                    } else if (b.type == 1u) {
                        uint64_t sva = (db_m && bi < db_m_cnt && db_m[bi].a != 0) ? db_m[bi].a : safe_va_m;
                        uint32_t ssz = (db_m && bi < db_m_cnt && db_m[bi].b > 0) ? static_cast<uint32_t>(db_m[bi].b) : 256u;
#ifdef MARIACHII_HOST_BUILD
                        // Sample indirect work lists before dispatch. A stable count can hide
                        // different entries, especially when the mesh allocation is smaller.
                        if (compare_targets && dr.indirect_in_ssbo && dr.host_indirect_off != UINT64_MAX &&
                            db_m && bi < db_m_cnt &&
                            db_m[bi].a == ssbo_pool_.GpuBase() + dr.host_indirect_off) {
                            const bool detailed = replay_depth.Contains(p, di - pass.first_draw + 1u);
                            const size_t bytes = detailed ? ssz : sizeof(uint32_t);
                            if (ssz < 4u || db_m[bi].b != ssz || ssz > ssbo_pool_.Capacity() ||
                                dr.host_indirect_off > ssbo_pool_.Capacity() - ssz ||
                                all_img_cursor + bytes > readback_buf_.Capacity()) {
                                all_pass_images_.push_back({});
                            } else {
                                VkMemoryBarrier ready{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                      VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
                                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                    VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                                VkBufferCopy region{dr.host_indirect_off, all_img_cursor, bytes};
                                ctx_->CmdCopyBuffer(primary_cb_, ssbo_pool_.Handle(), readback_buf_.Handle(), 1, &region);
                                std::swap(ready.srcAccessMask, ready.dstAccessMask);
                                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                    VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 1, &ready, 0, nullptr, 0, nullptr);
                                all_pass_images_.push_back({p, static_cast<uint32_t>(bi), ma.groups, 1u, VK_FORMAT_UNDEFINED,
                                    false, dr.indirect_gpu_va, all_img_cursor, bytes, 0u, 0u, 0u, di - pass.first_draw + 1u});
                                all_img_cursor += (bytes + 15ull) & ~size_t{15};
                            }
                        }
#endif
                        write_ssbo_desc(dst, sva, ssz);
                    } else if (b.type == 2u) {
                        const auto* tex = (db_m && bi < db_m_cnt && db_m[bi].a != 0)
                                              ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db_m[bi].a))
                                              : fallback_tex_;
                        if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                        if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                            const bool want_arr = (b.tex_type == 3u);
                            const VkSampler samp = (db_m && bi < db_m_cnt && db_m[bi].b != 0)
                                                       ? reinterpret_cast<VkSampler>(db_m[bi].b)
                                                       : VK_NULL_HANDLE;
                            tex_cache_.WriteDescriptor(*tex, dst, samp, want_arr);
                            if (b.count > 1u) {
                                const size_t cdsz = ctx_->desc_buf_props.combinedImageSamplerDescriptorSize;
                                const uint32_t arr_base =
                                    (bi < cp->binding_array_base.size()) ? cp->binding_array_base[bi] : 0u;
                                for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                    uint8_t* adst = dst + static_cast<size_t>(ai) * cdsz;
                                    const CachedTexture* atex = fallback_tex_;
                                    VkSampler asamp = VK_NULL_HANDLE;
                                    if (arr_base != 0u && db_m != nullptr && arr_base + (ai - 1u) < db_m_cnt) {
                                        const DrawBoundSlot& aslot = db_m[arr_base + (ai - 1u)];
                                        if (aslot.a != 0ull) {
                                            atex = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(aslot.a));
                                        }
                                        if (aslot.b != 0ull) {
                                            asamp = reinterpret_cast<VkSampler>(aslot.b);
                                        }
                                    }
                                    if (atex == nullptr || atex->view == VK_NULL_HANDLE) atex = fallback_tex_;
                                    if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                        tex_cache_.WriteDescriptor(*atex, adst, asamp, want_arr);
                                    } else {
                                        std::memcpy(adst, dst, cdsz);
                                    }
                                }
                            }
                        }
                    } else if (b.type == 4u || b.type == 5u) {
                        VkDescriptorAddressInfoEXT ai{};
                        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                        const bool has_tb = (db_m && bi < db_m_cnt && db_m[bi].a != 0);
                        const uint32_t tb_sz = has_tb ? static_cast<uint32_t>(db_m[bi].b) : 0u;
                        const VkFormat tb_fmt = has_tb ? static_cast<VkFormat>(db_m[bi].b >> 32) : VK_FORMAT_UNDEFINED;
                        ai.address = has_tb ? db_m[bi].a : safe_va_m;
                        ai.range = tb_sz > 0u ? tb_sz : 256u;
                        ai.format = (tb_fmt != VK_FORMAT_UNDEFINED) ? tb_fmt : MapImgFormatToVk(b.img_format);
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = (b.type == 4u) ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                                 : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                        if (b.type == 4u) gi.data.pUniformTexelBuffer = &ai;
                        else gi.data.pStorageTexelBuffer = &ai;
                        const size_t dsz = (b.type == 4u) ? ctx_->desc_buf_props.uniformTexelBufferDescriptorSize
                                                          : ctx_->desc_buf_props.storageTexelBufferDescriptorSize;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, dsz, dst);
                    } else if (b.type == 3u && fallback_tex_ != nullptr) {
                        VkDescriptorImageInfo ii{VK_NULL_HANDLE, fallback_tex_->view, VK_IMAGE_LAYOUT_GENERAL};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                        gi.data.pStorageImage = &ii;
                        const size_t sdsz = ctx_->desc_buf_props.storageImageDescriptorSize;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, sdsz, dst);
                        if (b.count > 1u) {
                            for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                std::memcpy(dst + static_cast<size_t>(ai) * sdsz, dst, sdsz);
                            }
                        }
                    }
                }
                write_ssbo_desc(set_ptr + cp->mesh_aux_offsets[0], mesh_arena_.GpuBase() + ma.out_off, ma.out_sz);
                if (cp->mesh_has_task) {
                    write_ssbo_desc(set_ptr + cp->mesh_aux_offsets[1], mesh_arena_.GpuBase() + ma.payload_off, ma.payload_sz);
                    write_ssbo_desc(set_ptr + cp->mesh_aux_offsets[2], mesh_arena_.GpuBase() + ma.offsets_off, ma.offsets_sz);
                    write_ssbo_desc(set_ptr + cp->mesh_aux_offsets[3], mesh_arena_.GpuBase() + ma.args_off, 256u);
                }

                BatchedMeshDraw bm{};
                bm.di = di;
                bm.cp = cp;
                bm.off_dev = d_off;
                bm.prep_off = UINT64_MAX;
                bm.dist_off = UINT64_MAX;

                if (cp->mesh_has_task) {
                    const bool need_prep = ma.is_indirect && dr.host_indirect_off != UINT64_MAX;
                    const size_t dist_raw = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE)
                                                ? static_cast<size_t>(mesh_dist_atomic_desc_size_)
                                                : (cp->dist_desc_set_size > 0u ? cp->dist_desc_set_size : 256u);
                    const size_t dist_step = AlignUp(dist_raw, desc_align_);
                    const size_t need_desc = (need_prep ? prep_step : 0u) + dist_step;
                    if (dyn_desc_cursor + need_desc > desc_half_cap_c ||
                        !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, need_desc)) {
                        skip_mesh_draw(true);
                        continue;
                    }
                    if (need_prep) {
                        ctx_->CmdFillBuffer(primary_cb_, mesh_arena_.Handle(), ma.payload_off, ma.payload_sz, 0u);
                        const uint64_t in_va = (dr.indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase()) +
                                               dr.host_indirect_off;
                        uint8_t* pptr = desc_cpu_m + dyn_desc_cursor;
                        write_ssbo_desc(pptr + mesh_ind_prep_off_[0], in_va, 16u);
                        write_ssbo_desc(pptr + mesh_ind_prep_off_[1], mesh_arena_.GpuBase() + ma.args_off + 128u, 128u);
                        bm.prep_off = dyn_desc_cursor;
                        dyn_desc_cursor += prep_step;
                        bm.prep_pc[0] = ma.groups;
                        bm.prep_pc[1] = 1u;
                        any_prep_pass = true;
                    }
                    uint8_t* dptr = desc_cpu_m + dyn_desc_cursor;
                    const VkDeviceSize* doffs = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE)
                                                    ? mesh_dist_atomic_off_
                                                    : cp->dist_binding_offsets;
                    write_ssbo_desc(dptr + doffs[0], mesh_arena_.GpuBase() + ma.payload_off, ma.payload_sz);
                    write_ssbo_desc(dptr + doffs[1], mesh_arena_.GpuBase() + ma.offsets_off, ma.offsets_sz);
                    write_ssbo_desc(dptr + doffs[2], mesh_arena_.GpuBase() + ma.args_off, 256u);
                    write_ssbo_desc(dptr + doffs[3], mesh_counter_.GpuBase() + pass_counter_off, 4u);
                    bm.dist_off = dyn_desc_cursor;
                    dyn_desc_cursor += dist_step;
                    any_task_pass = true;
                } else if (ma.is_indirect) {
                    if (mesh_ind_prep_pipe_ == VK_NULL_HANDLE || dr.host_indirect_off == UINT64_MAX ||
                        ctx_->CmdDispatchIndirect == nullptr) {
                        skip_mesh_draw(false);
                        continue;
                    }
                    if (dyn_desc_cursor + prep_step > desc_half_cap_c ||
                        !desc_buf_.EnsureRangeCommitted(desc_slot_off_c + dyn_desc_cursor, prep_step)) {
                        skip_mesh_draw(true);
                        continue;
                    }
                    const uint64_t in_va = (dr.indirect_in_ssbo ? ssbo_pool_.GpuBase() : vtx_ring_.GpuBase()) +
                                           dr.host_indirect_off;
                    uint8_t* pptr = desc_cpu_m + dyn_desc_cursor;
                    write_ssbo_desc(pptr + mesh_ind_prep_off_[0], in_va, 16u);
                    write_ssbo_desc(pptr + mesh_ind_prep_off_[1], mesh_arena_.GpuBase() + ma.args_off, 256u);
                    bm.prep_off = dyn_desc_cursor;
                    dyn_desc_cursor += prep_step;
                    bm.prep_pc[0] = ma.groups;
                    bm.prep_pc[1] = cp->mesh_max_primitives * cp->mesh_prim_verts;
                    any_prep_pass = true;
                }
                s_batch_mesh.push_back(bm);
            }

            if (!s_batch_mesh.empty()) {
                if (!mesh_desc_bound) {
                    VkDescriptorBufferBindingInfoEXT dbbi{};
                    dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
                    dbbi.address = desc_buf_.GpuBase() + desc_slot_off_c;
                    dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
                    ctx_->CmdBindDescriptorBuffersEXT(primary_cb_, 1, &dbbi);
                    mesh_desc_bound = true;
                }
                auto push_mesh_pc = [&](const shader::CompiledPipeline* cp) {
                    if (ctx_->CmdPushConstants == nullptr) return;
                    const VkShaderStageFlags mstages = VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT;
                    if (cp->uses_rescaling) {
                        struct { uint32_t w[6]; float down; } rc{{0, 0, 0, 0, 0, 0}, 1.0f};
                        ctx_->CmdPushConstants(primary_cb_, cp->layout, mstages, 0, sizeof(rc), &rc);
                    }
                    if (cp->uses_render_area) {
                        const float ra[4] = {
                            static_cast<float>(pass.width > 0 ? pass.width : kRtWidth),
                            static_cast<float>(pass.height > 0 ? pass.height : kRtHeight),
                            0.0f, 0.0f,
                        };
                        ctx_->CmdPushConstants(primary_cb_, cp->layout, mstages, 0, sizeof(ra), ra);
                    }
                };

                // Phase 0: Reset pass counter + run all indirect-prep dispatches -> 1 barrier
                if (any_task_pass && ctx_->CmdFillBuffer != nullptr) {
                    ctx_->CmdFillBuffer(primary_cb_, mesh_counter_.Handle(), pass_counter_off, 4u, 0u);
                }
                if (any_prep_pass) {
                    ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_ind_prep_pipe_);
                    for (const auto& bm : s_batch_mesh) {
                        if (bm.prep_off == UINT64_MAX) continue;
                        ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                               mesh_ind_prep_layout_, 0, 1, &buf_idx_m, &bm.prep_off);
                        if (ctx_->CmdPushConstants != nullptr) {
                            ctx_->CmdPushConstants(primary_cb_, mesh_ind_prep_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                                   0, sizeof(bm.prep_pc), bm.prep_pc);
                        }
                        ctx_->CmdDispatch(primary_cb_, 1u, 1u, 1u);
                    }
                }
                if (any_prep_pass || any_task_pass) {
                    VkMemoryBarrier mb0{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                            VK_ACCESS_INDIRECT_COMMAND_READ_BIT |
                                            VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(primary_cb_,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0, 1, &mb0, 0, nullptr, 0, nullptr);
                }
                if (any_prep_pass && ctx_->CmdCopyBuffer != nullptr && mesh_counter_.Handle() != VK_NULL_HANDLE) {
                    for (const auto& bm : s_batch_mesh) {
                        if (bm.prep_off == UINT64_MAX) continue;
                        if (mesh_ind_fb_keys_[cur_slot_].size() >= kMeshIndFeedbackMax) break;
                        const auto& ma = mesh_allocs[bm.di];
                        const uint64_t ind_va = (draw_res != nullptr && bm.di < draw_res->size())
                                                    ? (*draw_res)[bm.di].indirect_gpu_va
                                                    : 0ull;
                        if (ind_va == 0ull) continue;
                        const size_t fb_idx = mesh_ind_fb_keys_[cur_slot_].size();
                        mesh_ind_fb_keys_[cur_slot_].push_back({ind_va, bm.cp->mesh_has_task});
                        VkBufferCopy cr{};
                        cr.srcOffset = ma.args_off + (bm.cp->mesh_has_task ? 128u : 0u) + 12u; // out_words[3] = cnt
                        cr.dstOffset = ind_fb_slot_off + fb_idx * sizeof(uint32_t);
                        cr.size = sizeof(uint32_t);
                        ctx_->CmdCopyBuffer(primary_cb_, mesh_arena_.Handle(), mesh_counter_.Handle(), 1u, &cr);
                    }
                }

                // Phase 1: All task_cs dispatches in parallel -> 1 barrier
                if (any_task_pass) {
                    VkPipeline cur_tpipe = VK_NULL_HANDLE;
                    for (const auto& bm : s_batch_mesh) {
                        if (!bm.cp->mesh_has_task) continue;
                        const auto& ma = mesh_allocs[bm.di];
                        if (bm.cp->task_cs_pipeline != cur_tpipe) {
                            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->task_cs_pipeline);
                            cur_tpipe = bm.cp->task_cs_pipeline;
                        }
                        ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                               bm.cp->layout, 0, 1, &buf_idx_m, &bm.off_dev);
                        push_mesh_pc(bm.cp);
                        if (bm.prep_off != UINT64_MAX) {
                            ctx_->CmdDispatchIndirect(primary_cb_, mesh_arena_.Handle(), ma.args_off + 128u);
                        } else {
                            ctx_->CmdDispatch(primary_cb_, ma.groups, 1u, 1u);
                        }
                    }
                    VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb1, 0, nullptr, 0, nullptr);

                    // Phase 2: All atomic distribution dispatches in parallel -> 1 barrier
                    const bool use_atomic_dist = (mesh_dist_atomic_pipe_ != VK_NULL_HANDLE);
                    if (use_atomic_dist) {
                        ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, mesh_dist_atomic_pipe_);
                    }
                    for (const auto& bm : s_batch_mesh) {
                        if (!bm.cp->mesh_has_task) continue;
                        const auto& ma = mesh_allocs[bm.di];
                        const uint32_t dist_consts[6] = {
                            ma.groups,
                            bm.cp->mesh_payload_stride,
                            static_cast<uint32_t>(ma.out_sz / 4u),
                            bm.cp->mesh_block_words,
                            bm.cp->mesh_max_primitives * bm.cp->mesh_prim_verts,
                            65535u,
                        };
                        const VkPipelineLayout dlay = use_atomic_dist ? mesh_dist_atomic_layout_ : bm.cp->dist_layout;
                        if (!use_atomic_dist) {
                            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->dist_cs_pipeline);
                        }
                        ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                               dlay, 0, 1, &buf_idx_m, &bm.dist_off);
                        if (ctx_->CmdPushConstants != nullptr) {
                            ctx_->CmdPushConstants(primary_cb_, dlay, VK_SHADER_STAGE_COMPUTE_BIT, 0,
                                                   sizeof(dist_consts), dist_consts);
                        }
                        ctx_->CmdDispatch(primary_cb_, 1u, 1u, 1u);
                        if (!use_atomic_dist) {
                            VkMemoryBarrier mbs{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                                VK_ACCESS_SHADER_WRITE_BIT,
                                                VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
                            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mbs, 0, nullptr, 0, nullptr);
                        }
                    }
                    VkMemoryBarrier mb2{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                             0, 1, &mb2, 0, nullptr, 0, nullptr);
                }

                // Phase 3: All mesh_cs dispatches in parallel -> 1 barrier (below)
                VkPipeline cur_mpipe = VK_NULL_HANDLE;
                for (const auto& bm : s_batch_mesh) {
                    const auto& ma = mesh_allocs[bm.di];
                    if (bm.cp->mesh_cs_pipeline != cur_mpipe) {
                        ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, bm.cp->mesh_cs_pipeline);
                        cur_mpipe = bm.cp->mesh_cs_pipeline;
                    }
                    ctx_->CmdSetDescriptorBufferOffsetsEXT(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE,
                                                           bm.cp->layout, 0, 1, &buf_idx_m, &bm.off_dev);
                    push_mesh_pc(bm.cp);
                    if (bm.cp->mesh_has_task) {
                        if (ctx_->CmdDispatchIndirect != nullptr) {
                            ctx_->CmdDispatchIndirect(primary_cb_, mesh_arena_.Handle(), ma.args_off);
                        }
                    } else if (bm.prep_off != UINT64_MAX) {
                        ctx_->CmdDispatchIndirect(primary_cb_, mesh_arena_.Handle(), ma.args_off);
                    } else {
                        ctx_->CmdDispatch(primary_cb_, ma.groups, 1u, 1u);
                    }
                }
                dispatched_any = true;
            }
            if (dispatched_any || zeroed_skipped_mesh) {
                VkAccessFlags src_acc = 0;
                VkPipelineStageFlags src_stg = 0;
                if (dispatched_any) {
                    src_acc |= VK_ACCESS_SHADER_WRITE_BIT;
                    src_stg |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                }
                if (zeroed_skipped_mesh) {
                    src_acc |= VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_stg |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                }
                VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                   src_acc,
                                   VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_INDIRECT_COMMAND_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_, src_stg,
                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                                         0, 1, &mb, 0, nullptr, 0, nullptr);
            }
            if (prof_me) {
                ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, me_q1);
                uint64_t mva0 = 0;
                if (d0 < draws.size()) mva0 = draws[d0].vs_gpu_va;
                gpu_prof_spans.push_back({1u, static_cast<uint16_t>(p), me_q0, me_q1, pass.draw_count,
                                          pass.width, pass.height, mva0, 0u, 0u, 0u});
            }
        }

        // Validate GPU-produced index ranges before the pass reads its indirect arguments.
        if (p < pass_ind_job_count_.size() && pass_ind_job_count_[p] > 0u &&
            ind_clamp_pipe_ != VK_NULL_HANDLE && ctx_->CmdPushConstants != nullptr) {
            // Invalidate RDNA2 Compute L0/L1 caches against prior compute culling / DMA transfer writes
            // into ssbo_pool_ (whose earlier barriers targeted DRAW_INDIRECT_BIT rather than COMPUTE_SHADER_BIT).
            VkMemoryBarrier pre_imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT |
                                         VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &pre_imb, 0, nullptr, 0, nullptr);
            const size_t ind_slot_base = static_cast<size_t>(cur_slot_) * kIndClampSlotBytes;
            const uint64_t slot_va = ind_clamp_buf_.GpuBase() + ind_slot_base;
            const uint32_t job_cnt = pass_ind_job_count_[p];
            const IndClampPushConsts ipc{
                slot_va + kIndClampJobsBase + static_cast<uint64_t>(pass_ind_job_first_[p]) * sizeof(IndClampJob),
                slot_va + kIndClampOutBase,
                slot_va,
                job_cnt,
                (ctx_->props.limits.maxComputeWorkGroupCount[0] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[0] : 65535u,
                (ctx_->props.limits.maxComputeWorkGroupCount[1] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[1] : 65535u,
                (ctx_->props.limits.maxComputeWorkGroupCount[2] < 65535u)
                    ? ctx_->props.limits.maxComputeWorkGroupCount[2] : 65535u,
            };
            ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ind_clamp_pipe_);
            ctx_->CmdPushConstants(primary_cb_, ind_clamp_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                   0u, sizeof(ipc), &ipc);
            ctx_->CmdDispatch(primary_cb_, (job_cnt + 63u) / 64u, 1u, 1u);
            VkMemoryBarrier imb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT,
                                VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 1, &imb, 0, nullptr, 0, nullptr);
        }

        const bool depth_only =
            (dslot >= 0) &&
            (!pass.HasAnyColorRt() ||
             (pass.draw_count == 0 && pass.clear_depth_on_load &&
              (max_w < ((depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u) ||
               max_h < ((depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u))));
        if (depth_only) {
            max_w = (depth_pool_[dslot].width >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].width >> pass.zeta_mip) : 1u;
            max_h = (depth_pool_[dslot].height >> pass.zeta_mip) > 0u ? (depth_pool_[dslot].height >> pass.zeta_mip) : 1u;
        }
        const bool full_clear = (pass.draw_count == 0) && (pass.clear_on_load || pass.clear_depth_on_load || pass.rt_clear_mask != 0);
        const uint32_t ra_w = (!full_clear && pass.width > 0 && pass.width <= max_w) ? pass.width : max_w;
        const uint32_t ra_h = (!full_clear && pass.height > 0 && pass.height <= max_h) ? pass.height : max_h;
        VkRenderingInfo ri{};
        ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.flags = VK_RENDERING_CONTENTS_SECONDARY_COMMAND_BUFFERS_BIT;
        ri.renderArea = {{0, 0}, {ra_w, ra_h}};
        ri.layerCount = ri_layer_count;
        ri.colorAttachmentCount = depth_only ? 0u : att_cnt;
        ri.pColorAttachments = depth_only ? nullptr : atts;
        const bool depth_bound = pass_dfmt != VK_FORMAT_UNDEFINED &&
                                 (ri_layer_count == 1u || (dslot >= 0 && depth_pool_[dslot].layers >= ri_layer_count));
        ri.pDepthAttachment = depth_bound ? &datt : nullptr;
        ri.pStencilAttachment = (ri.pDepthAttachment != nullptr && depth_has_stencil) ? &satt : nullptr;

        if (is_bruneton_frame && p >= 33u && p <= 56u) {
            const uint64_t vs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].vs_gpu_va : 0ull;
            const uint64_t fs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            const uint32_t pid0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].pipeline_id : 0u;
            const uint32_t flg0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].draw_flags : 0u;
            const DrawResources* dr0 = (pass.draw_count > 0 && draw_res && pass.first_draw < draw_res->size()) ? &(*draw_res)[pass.first_draw] : nullptr;
            const DrawRenderState* st0 = dr0 ? &dr0->State() : nullptr;
            platform::Log("gpu_dbg: F118 p[%u] rt=0x%llx %ux%u rcnt=%u draws=%u vs=0x%llx fs=0x%llx pid=%u flg=0x%x bl=0x%x vs0=%d/%d lyr0=%u/%u s0=%d ds=%d vp=(%.0f,%.0f,%.0f,%.0f,%d)",
                          p, static_cast<unsigned long long>((pass.rt_vas[0] != 0) ? pass.rt_vas[0] : pass.rt_va),
                          pass.width, pass.height, att_cnt, pass.draw_count,
                          static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0),
                          pid0, flg0, st0 ? st0->rt_blend[0] : 0u,
                          vol_slots[0], att_cnt > 1u ? vol_slots[1] : -1,
                          vol_layers[0], att_cnt > 1u ? vol_layers[1] : 0u, slots[0], dslot,
                          st0 ? st0->vp_x : 0.0f, st0 ? st0->vp_y : 0.0f, st0 ? st0->vp_w : 0.0f, st0 ? st0->vp_h : 0.0f,
                          (st0 && st0->has_viewport) ? 1 : 0);
            if (dr0 && pid0 != 0 && (p == 35u || p == 36u || p == 37u || p == 53u)) {
                const auto* cp0 = pipe_cache_.FindById(pid0);
                if (cp0) {
                    const auto& d0 = draws[pass.first_draw];
                    platform::Log("gpu_dbg:   F118 p[%u] verts=%u inst=%u topo=%u vbm=0x%x vstrides=(%u,%u)",
                                  p, d0.vertex_count, d0.instance_count, d0.topology,
                                  dr0->vb_valid_mask, st0->vb_stride[0], st0->vb_stride[1]);
                    for (size_t bi = 0; bi < cp0->bindings.size() && bi < 12u; ++bi) {
                        if (cp0->bindings[bi].type == 0u && (p == 35u || p == 36u || p == 37u || p == 53u)) {
                            const uint32_t st_i = shader::StageMaskToCbufStage(cp0->bindings[bi].stage_mask);
                            const uint32_t cb_i = cp0->bindings[bi].cbuf_index;
                            const uint64_t uva = (cb_i < 18u) ? dr0->CbufGpuVa(st_i, cb_i) : 0ull;
                            if (uva >= ubo_ring_.GpuBase() && uva + 32u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                const float* fp = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva - ubo_ring_.GpuBase()));
                                const uint32_t sz_b = dr0->CbufSize(st_i, cb_i);
                                platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u gva=0x%llx (sz=%u): [0..7]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                              p, st_i, cb_i, static_cast<unsigned long long>(dr0->GuestCbufVa(st_i, cb_i)), sz_b,
                                              fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7]);
                                if (sz_b >= 64u && uva + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                    platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u [8..15]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                                  p, st_i, cb_i, fp[8], fp[9], fp[10], fp[11], fp[12], fp[13], fp[14], fp[15]);
                                }
                                if (sz_b >= 160u && uva + 160u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                    platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u [16..23]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f) [24..35]=(%.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f | %.4f,%.4f,%.4f,%.4f)",
                                                  p, st_i, cb_i, fp[16], fp[17], fp[18], fp[19], fp[20], fp[21], fp[22], fp[23],
                                                  fp[24], fp[25], fp[26], fp[27], fp[28], fp[29], fp[30], fp[31],
                                                  fp[32], fp[33], fp[34], fp[35]);
                                }
                            } else {
                                platform::Log("gpu_dbg:   F118 p[%u] UBO st=%u cb=%u MISSING uva=0x%llx gva=0x%llx vmask=0x%x",
                                              p, st_i, cb_i, static_cast<unsigned long long>(uva),
                                              static_cast<unsigned long long>(cb_i < 18u ? dr0->GuestCbufVa(st_i, cb_i) : 0ull),
                                              dr0->CbufValidMask(st_i));
                            }
                            continue;
                        }
                        if (cp0->bindings[bi].type != 2u) continue;
                        uint32_t f118_cnt = 0u;
                        const DrawBoundSlot* f118_db = DrawBoundsFor(pass.first_draw, &f118_cnt);
                        const auto* t = (f118_db && bi < f118_cnt)
                                            ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(f118_db[bi].a))
                                            : nullptr;
                        platform::Log("gpu_dbg:   F118 p[%u] b[%zu] st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,view=0x%llx,fb=%d)",
                                      p, bi, cp0->bindings[bi].stage_mask, cp0->bindings[bi].cbuf_index, cp0->bindings[bi].cbuf_offset,
                                      t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                      t ? t->width : 0u, t ? t->height : 0u,
                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->view)) : 0ull,
                                      (t == nullptr || t == fallback_tex_ || t->view == VK_NULL_HANDLE) ? 1 : 0);
                    }
                }
            }
        }
        if (do_pass_probes && (p == 70u || p == 72u || p == 73u || p == 78u || p == 89u || p == 93u || p == 29u || p == 49u)) {
            const uint32_t dw0 = (dslot >= 0) ? depth_pool_[dslot].width : 0u;
            const uint32_t dh0 = (dslot >= 0) ? depth_pool_[dslot].height : 0u;
            const uint32_t flg0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].draw_flags : 0u;
            platform::Log("gpu_dbg: RA f%llu p[%u] att=%u ra=%ux%u pass=%ux%u max=%ux%u s0=%d(%ux%u) s1=%d(%ux%u) ds=%d(%ux%u,ro=%d,lo=%d) flg0=0x%x",
                          static_cast<unsigned long long>(wsi_frames_presented_ + 1ull), p, att_cnt,
                          ra_w, ra_h, pass.width, pass.height, max_w, max_h,
                          slots[0], (slots[0] >= 0 ? rt_pool_[slots[0]].width : 0u), (slots[0] >= 0 ? rt_pool_[slots[0]].height : 0u),
                          (att_cnt > 1u ? slots[1] : -1), (att_cnt > 1u && slots[1] >= 0 ? rt_pool_[slots[1]].width : 0u),
                          (att_cnt > 1u && slots[1] >= 0 ? rt_pool_[slots[1]].height : 0u),
                          dslot, dw0, dh0, depth_ro_pass ? 1 : 0, static_cast<int>(datt.loadOp), flg0);
        }
        const bool prof_rp = do_gpu_prof && (gpu_prof_next_q + 2u <= kGpuProfileQueryCap);
        uint16_t rp_q0 = 0, rp_q1 = 0;
        if (prof_rp) {
            rp_q0 = static_cast<uint16_t>(gpu_prof_next_q++);
            rp_q1 = static_cast<uint16_t>(gpu_prof_next_q++);
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, query_pool_, rp_q0);
        }
        bool ran_inline_clear = false;
        if (pass.clear_rect_count > 0u && ctx_->CmdClearAttachments != nullptr) {
            VkRenderingInfo ri_clr = ri;
            ri_clr.flags = 0; // Inline primary-CB rendering scope for vkCmdClearAttachments
            ctx_->CmdBeginRendering(primary_cb_, &ri_clr);
            for (uint8_t cri = 0u; cri < pass.clear_rect_count && cri < 8u; ++cri) {
                const auto& cr = pass.clear_rects[cri];
                const uint32_t x0 = cr.x0 < ra_w ? cr.x0 : ra_w;
                const uint32_t y0 = cr.y0 < ra_h ? cr.y0 : ra_h;
                const uint32_t x1 = cr.x1 < ra_w ? cr.x1 : ra_w;
                const uint32_t y1 = cr.y1 < ra_h ? cr.y1 : ra_h;
                if (x1 <= x0 || y1 <= y0) continue;
                VkClearAttachment catts[2]{};
                uint32_t catt_cnt = 0u;
                if ((cr.aspect_mask & 1u) != 0u && !depth_only && cr.rt_index < att_cnt &&
                    atts[cr.rt_index].imageView != VK_NULL_HANDLE) {
                    catts[catt_cnt].aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
                    catts[catt_cnt].colorAttachment = cr.rt_index;
                    std::memcpy(catts[catt_cnt].clearValue.color.float32, cr.color, sizeof(cr.color));
                    ++catt_cnt;
                }
                VkImageAspectFlags dz_asp = 0u;
                if ((cr.aspect_mask & 2u) != 0u && ri_clr.pDepthAttachment != nullptr) dz_asp |= VK_IMAGE_ASPECT_DEPTH_BIT;
                if ((cr.aspect_mask & 4u) != 0u && ri_clr.pStencilAttachment != nullptr) dz_asp |= VK_IMAGE_ASPECT_STENCIL_BIT;
                if (dz_asp != 0u) {
                    catts[catt_cnt].aspectMask = dz_asp;
                    catts[catt_cnt].clearValue.depthStencil = {cr.depth, cr.stencil};
                    ++catt_cnt;
                }
                if (catt_cnt > 0u) {
                    VkClearRect crect{};
                    crect.rect = {{static_cast<int32_t>(x0), static_cast<int32_t>(y0)}, {x1 - x0, y1 - y0}};
                    crect.baseArrayLayer = (cr.base_layer < ri_clr.layerCount) ? cr.base_layer : 0u;
                    crect.layerCount = 1u;
                    ctx_->CmdClearAttachments(primary_cb_, catt_cnt, catts, 1u, &crect);
                }
            }
            ctx_->CmdEndRendering(primary_cb_);
            ran_inline_clear = true;
            for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
            if (pass_chunk_len_[p] > 0u) {
                VkMemoryBarrier clr_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                       VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
                                       VK_ACCESS_COLOR_ATTACHMENT_READ_BIT |
                                           VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT |
                                           VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                             VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT |
                                             VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
                                         0, 1, &clr_mb, 0, nullptr, 0, nullptr);
            }
        }
#ifdef MARIACHII_HOST_BUILD
        // Check the actual pool subresources before another pass can overwrite them.
        // Depth and stencil planes have different transfer footprints.
        auto capture_depth = [&](uint32_t after_draws) {
            if (compare_targets && dslot >= 0 && ri.pDepthAttachment && datt.imageView != depth_view_) {
                const auto& ds = depth_pool_[dslot];
                const uint32_t mip = is_persistent_darray ? pass.zeta_mip : 0u;
                const uint32_t base = ri.layerCount > 1 ? 0u : layer_idx;
                if (!ds.image || ds.layout == VK_IMAGE_LAYOUT_UNDEFINED || mip >= ds.mip_levels ||
                    base + ri.layerCount > ds.layers || (is_persistent_darray && ri.layerCount > 1)) {
                    all_pass_images_.push_back({});
                } else {
                    const uint32_t w = std::max(1u, ds.width >> mip);
                    const uint32_t h = std::max(1u, ds.height >> mip);
                    const VkImageAspectFlags planes = depth_has_stencil
                        ? VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT : VK_IMAGE_ASPECT_DEPTH_BIT;
                    VkImageMemoryBarrier barrier{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_MEMORY_WRITE_BIT | VK_ACCESS_MEMORY_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                        ds.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED,
                        ds.image, {planes, mip, 1u, base, ri.layerCount}};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &barrier);
                    auto copy_plane = [&](uint32_t layer, VkImageAspectFlags aspect, size_t bpp) {
                        const size_t bytes = static_cast<size_t>(w) * h * bpp;
                        if (all_img_cursor + bytes > readback_buf_.Capacity()) {
                            all_pass_images_.push_back({});
                            return;
                        }
                        VkBufferImageCopy copy{};
                        copy.bufferOffset = all_img_cursor;
                        copy.imageSubresource = {aspect, mip, layer, 1u};
                        copy.imageExtent = {w, h, 1u};
                        ctx_->CmdCopyImageToBuffer(primary_cb_, ds.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   readback_buf_.Handle(), 1u, &copy);
                        all_pass_images_.push_back({p, 0u, w, h, ds.vk_fmt, false, pass.zeta_va, all_img_cursor,
                                                    bytes, aspect, layer, mip, after_draws});
                        all_img_cursor += (bytes + 15u) & ~size_t{15};
                    };
                    for (uint32_t l = base; l < base + ri.layerCount; ++l) {
                        copy_plane(l, VK_IMAGE_ASPECT_DEPTH_BIT, depth_has_stencil ? 4u : 2u);
                        if (!after_draws && ri.pStencilAttachment) copy_plane(l, VK_IMAGE_ASPECT_STENCIL_BIT, 1u);
                    }
                    std::swap(barrier.oldLayout, barrier.newLayout);
                    std::swap(barrier.srcAccessMask, barrier.dstAccessMask);
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &barrier);
                }
            }
        };
#endif
        if (!ran_inline_clear || pass_chunk_len_[p] > 0u) {
        ctx_->CmdBeginRendering(primary_cb_, &ri);
        if (pass_chunk_len_[p] > 0u) {
            const uint32_t c0 = pass_chunk_first_[p];
            const uint32_t cl = pass_chunk_len_[p];
            uint8_t cur_chunk_ro = depth_ro_pass ? 1u : 0u;
            VkCommandBuffer valid_cbs[64];
            uint32_t valid_cnt = 0;
            auto flush_valid_cbs = [&]() {
                if (valid_cnt > 0u) {
                    ctx_->CmdExecuteCommands(primary_cb_, valid_cnt, valid_cbs);
                    valid_cnt = 0u;
                }
            };
            for (uint32_t ci = c0; ci < c0 + cl; ++ci) {
                uint8_t ready_state = 0u;
                while ((ready_state = pass_chunk_ready_[ci].load(std::memory_order_acquire)) == 0u) {
                    if (rec_bg_workers == 0u || (w0_pool_ok && w0_local_cb < kMaxSecCbsPerWorker)) {
                        const uint32_t claim = next_pass_.fetch_add(1u, std::memory_order_relaxed);
                        if (claim < pass_chunk_count_) {
                            RecordSecondaryChunk(workers_[0], claim, w0_local_cb, cur_slot_, w0_pool_ok,
                                                 passes, draws, w0_res_base);
                            continue;
                        }
                    }
                    cpu_trace::Span wait(cpu_trace::Work::WaitWorker, 5);
                    uint32_t chunk_spins = 0u;
                    do {
                        FrameSpinOrBackoff(chunk_spins, 16384u);
                    } while (pass_chunk_ready_[ci].load(std::memory_order_acquire) == 0u);
                }
                const bool need_mid_self_copy =
                    (mid_pass_self_rt || mid_pass_self_depth) && ci > c0 &&
                    pass_chunks_[ci].first_draw == self_split_draw;
                if (need_mid_self_copy) {
                    flush_valid_cbs();
                    ctx_->CmdEndRendering(primary_cb_);
                    if (mid_pass_self_rt) copy_self_sample_rts(true);
                    if (mid_pass_self_depth) copy_self_sample_depth(true);
                    for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    if (dslot >= 0) {
                        datt.imageLayout = depth_pool_[dslot].layout;
                        satt.imageLayout = depth_pool_[dslot].layout;
                    }
                    ctx_->CmdBeginRendering(primary_cb_, &ri);
                }
                const uint8_t chunk_ro = depth_ro_pass ? 1u : pass_chunks_[ci].depth_ro;
                if (dslot >= 0 && chunk_ro != cur_chunk_ro) {
                    flush_valid_cbs();
                    ctx_->CmdEndRendering(primary_cb_);
                    const VkImageAspectFlags dasp = (depth_pool_[dslot].vk_fmt == VK_FORMAT_D16_UNORM)
                                                        ? VK_IMAGE_ASPECT_DEPTH_BIT
                                                        : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
                    const VkImageLayout old_dl = depth_pool_[dslot].layout;
                    const VkImageLayout new_dl = (chunk_ro != 0u)
                                                     ? VK_IMAGE_LAYOUT_DEPTH_STENCIL_READ_ONLY_OPTIMAL
                                                     : VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
                    VkImageMemoryBarrier dsplit{};
                    dsplit.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    dsplit.srcAccessMask = (chunk_ro != 0u)
                                               ? static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT)
                                               : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                    dsplit.dstAccessMask = (chunk_ro != 0u)
                                               ? static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT)
                                               : static_cast<VkAccessFlags>(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT);
                    dsplit.oldLayout = old_dl;
                    dsplit.newLayout = new_dl;
                    dsplit.image = depth_pool_[dslot].image;
                    dsplit.subresourceRange = {dasp, 0, depth_pool_[dslot].mip_levels, 0, depth_pool_[dslot].layers};
                    ctx_->CmdPipelineBarrier(
                        primary_cb_,
                        (chunk_ro != 0u) ? VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT
                                         : (VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT),
                        (chunk_ro != 0u) ? (VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT)
                                         : VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT,
                        0, 0, nullptr, 0, nullptr, 1, &dsplit);
                    depth_pool_[dslot].layout = new_dl;
                    if (new_dl == VK_IMAGE_LAYOUT_DEPTH_STENCIL_ATTACHMENT_OPTIMAL) {
                        mark_dirty_depth(static_cast<uint32_t>(dslot));
                    }
                    for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    datt.imageLayout = new_dl;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    datt.storeOp = (chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
                    satt.imageLayout = new_dl;
                    satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    satt.storeOp = (chunk_ro != 0u) ? VK_ATTACHMENT_STORE_OP_NONE : VK_ATTACHMENT_STORE_OP_STORE;
                    ctx_->CmdBeginRendering(primary_cb_, &ri);
                    cur_chunk_ro = chunk_ro;
                }
                if (ready_state == 2u) {
                    flush_valid_cbs();
                    ctx_->CmdEndRendering(primary_cb_);
                    for (uint32_t ai = 0u; ai < att_cnt; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    datt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    VkRenderingInfo ri_inl = ri;
                    ri_inl.flags = 0;
                    ctx_->CmdBeginRendering(primary_cb_, &ri_inl);
                    if (pass.width >= 1u && pass.height >= 1u && pass_chunks_[ci].draw_count > 0u) {
                        const uint32_t ocnt = chunk_occ_cnt_[ci];
                        const ChunkOccSubSpan* osp = (ocnt > 0u) ? (chunk_occ_spans_.data() + chunk_occ_first_[ci]) : nullptr;
                        const DrawResources* res_base =
                            (draw_res != nullptr && draw_res->size() == draws.size()) ? draw_res->data() : nullptr;
                        RecordPassDraws(primary_cb_, pass, draws.data() + pass_chunks_[ci].first_draw,
                                        res_base ? (res_base + pass_chunks_[ci].first_draw) : nullptr,
                                        pass_chunks_[ci].draw_count, false, nullptr,
                                        pass_chunks_[ci].first_draw, osp, ocnt);
                        chunk_submitted_[ci] = 1u;
                    }
                    ctx_->CmdEndRendering(primary_cb_);
                    ctx_->CmdBeginRendering(primary_cb_, &ri);
                } else if (pass_sec_cbs_[ci] != VK_NULL_HANDLE) {
                    if (valid_cnt >= 64u) flush_valid_cbs();
                    valid_cbs[valid_cnt++] = pass_sec_cbs_[ci];
                    chunk_submitted_[ci] = 1u;
                }
#ifdef MARIACHII_HOST_BUILD
                const auto& ch = pass_chunks_[ci];
                const uint32_t done = ch.first_draw - pass.first_draw + ch.draw_count;
                const bool record_color = replay_depth.color && !depth_only && slots[0] >= 0 &&
                                          atts[0].storeOp == VK_ATTACHMENT_STORE_OP_STORE;
                const bool record_depth = !replay_depth.color && dslot >= 0 && ri.pDepthAttachment &&
                                          datt.imageView != depth_view_ && datt.storeOp == VK_ATTACHMENT_STORE_OP_STORE;
                if (compare_targets && replay_depth.Contains(p, done) && (record_color || record_depth)) {
                    flush_valid_cbs();
                    ctx_->CmdEndRendering(primary_cb_);
                    if (record_color) {
                        const auto& rt = rt_pool_[slots[0]];
                        const size_t before = all_pass_images_.size();
                        record_scan_image(false, p, 0, pass.rt_vas[0] ? pass.rt_vas[0] : pass.rt_va, 0, 0,
                                          rt.image, rt.layout, rt.vk_fmt, rt.width, rt.height,
                                          1u, 0u, 0u, 1u, 1u, false, slots[0]);
                        if (all_pass_images_.size() == before + 1u && all_pass_images_.back().bytes)
                            all_pass_images_.back().after_draws = done;
                    } else {
                        capture_depth(done);
                    }
                    VkMemoryBarrier reload{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_MEMORY_WRITE_BIT, VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT};
                    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             0, 1, &reload, 0, nullptr, 0, nullptr);
                    for (uint32_t ai = 0; ai < ri.colorAttachmentCount; ++ai) atts[ai].loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    datt.loadOp = satt.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
                    ctx_->CmdBeginRendering(primary_cb_, &ri);
                }
#endif
            }
            flush_valid_cbs();
        }
        ctx_->CmdEndRendering(primary_cb_);
        }
        while (mip_feedback_mask) {
            const uint32_t r = static_cast<uint32_t>(__builtin_ctz(mip_feedback_mask));
            mip_feedback_mask &= mip_feedback_mask - 1u;
            CopyFeedbackMip(vol_pool_[vol_slots[r]], vol_mips[r],
                            rt_pool_[kMaxRtSlots + mip_targets_[p][r] - 1], true);
        }
        if (pass.rt_linear_mask != 0u && !depth_only) {
            for (uint32_t r = 0u; r < att_cnt && r < 8u; ++r) {
                if (((pass.rt_linear_mask >> r) & 1u) == 0u || slots[r] < 0) continue;
                auto& lrt = rt_pool_[slots[r]];
                const uint32_t bpp = VkFormatTexelBpp(lrt.vk_fmt);
                const uint32_t row_b = lrt.width * bpp;
                const uint32_t eff_p = (pass.rt_linear_pitch >= row_b &&
                                        (r == 0u || pass.rt_fmts[r] == pass.rt_fmts[0]))
                                           ? static_cast<uint32_t>(pass.rt_linear_pitch)
                                           : row_b;
                if (eff_p > 0u) {
                    lrt.linear_pitch = eff_p;
                    lrt.linear_dirty = true;
                }
            }
        }
        // Track compact/offscreen block-linear color RTs for direct CPU UMA readback (e.g. baked LUTs and probes
        // read via nvnTextureReadTexels / mapped pool pointers after an offscreen sync flush or frame fence).
        // Require pass.draw_count > 0 so clear-only scratch RTs (and aliased GPU-written SSBOs) are never clobbered.
        if (!depth_only && pass.draw_count > 0u && pass.rt_depth <= 1u && !pass.rt_is_volume &&
            pass.rt_base_layer == 0u) {
            const uint32_t raw_bh = (pass.rt_tile_info & 0x08u)
                                        ? (1u << std::min<uint32_t>(pass.rt_tile_info & 0x07u, 4u))
                                        : 16u;
            const bool is_mw_gob = ((pass.rt_tile_info & 0x10u) != 0u);
            const uint64_t cur_f = gpu_submit_seq_ + 1ull;
            auto overlaps_gw_ssbo = [&](uint64_t lo_va, uint64_t hi_va) -> bool {
                if (lo_va < 0x100000ull || hi_va <= lo_va || gpu_written_ranges_.empty()) return false;
                size_t lo = 0u, hi = gpu_written_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (gpu_written_ranges_[mid].prefix_max_end <= lo_va) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t idx = lo; idx < gpu_written_ranges_.size(); ++idx) {
                    const auto& r = gpu_written_ranges_[idx];
                    if (r.gva >= hi_va) break;
                    if (lo_va < r.end) return true;
                }
                return false;
            };
            for (uint32_t r = 0u; r < att_cnt && r < 8u; ++r) {
                if (((pass.rt_linear_mask >> r) & 1u) != 0u || slots[r] < 0 || vol_slots[r] >= 0) continue;
                auto& brt = rt_pool_[slots[r]];
                if (brt.rt_va < 0x100000ull || brt.width == 0u || brt.height == 0u) continue;
                const uint32_t bpp = VkFormatTexelBpp(brt.vk_fmt);
                if (bpp == 0u) continue;
                uint32_t eff_bh = raw_bh;
                while (eff_bh > 1u && brt.height <= (eff_bh >> 1) * 8u) eff_bh >>= 1;
                const uint64_t lin_bytes = static_cast<uint64_t>(brt.width) * brt.height * bpp;
                const size_t bl_bytes = BlockLinearSize(brt.width, brt.height, bpp, eff_bh);
                const bool eligible = !present_wsi
                                          ? (bl_bytes > 0u && bl_bytes <= 256u * 1024u)
                                          : (lin_bytes <= 16ull * 1024u && bl_bytes > 0u && bl_bytes <= 32u * 1024u &&
                                             brt.last_sampled_frame != cur_f);
                if (eligible &&
                    !overlaps_gw_ssbo(brt.rt_va, brt.rt_va + bl_bytes) &&
                    !overlaps_gw_ssbo(brt.rt_cpu_va, brt.rt_cpu_va + bl_bytes)) {
                    brt.bl_dirty = true;
                    brt.bl_bh_gobs = static_cast<uint8_t>(eff_bh);
                    brt.bl_maxwell_gob = is_mw_gob;
                }
            }
        }
        if (prof_rp) {
            ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, rp_q1);
            uint64_t fs0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            gpu_prof_spans.push_back({2u, static_cast<uint16_t>(p), rp_q0, rp_q1, pass.draw_count,
                                      ra_w, ra_h, fs0, depth_only ? 1u : 0u, att_cnt, pass.has_mesh_draws ? 1u : 0u});
        }

        {
            bool pass_wrote_ssbo = false;
            bool pass_wrote_xfb = false;
            const uint32_t d0 = pass.first_draw;
            const uint32_t d1 = (d0 + pass.draw_count <= draws.size()) ? (d0 + pass.draw_count)
                                                                       : static_cast<uint32_t>(draws.size());
            uint32_t last_chk_pid = 0;
            for (uint32_t di = d0; di < d1; ++di) {
                if (draw_res != nullptr && di < draw_res->size()) {
                    if ((*draw_res)[di].xfb != nullptr) {
                        pass_wrote_xfb = true;
                        pass_wrote_ssbo = true;
                        break;
                    }
                    if ((*draw_res)[di].gs_gpu_va != 0) {
                        pass_wrote_ssbo = true;
                        break;
                    }
                }
                const uint32_t pid = draws[di].pipeline_id;
                if (pid != 0 && pid != last_chk_pid) {
                    last_chk_pid = pid;
                    if (const auto* cp = pipe_cache_.FindById(pid); cp != nullptr && cp->has_ssbo_write) {
                        pass_wrote_ssbo = true;
                        break;
                    }
                }
            }
            if (pass_wrote_ssbo) {
                const bool use_xfb_bar = pass_wrote_xfb && ctx_->has_transform_feedback;
                VkMemoryBarrier gmb{};
                gmb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
                gmb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT |
                                    (use_xfb_bar
                                         ? static_cast<VkAccessFlags>(VK_ACCESS_TRANSFORM_FEEDBACK_WRITE_BIT_EXT)
                                         : 0u);
                gmb.dstAccessMask = VK_ACCESS_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_INDEX_READ_BIT |
                                    VK_ACCESS_VERTEX_ATTRIBUTE_READ_BIT | VK_ACCESS_SHADER_READ_BIT |
                                    VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_UNIFORM_READ_BIT;
                const VkPipelineStageFlags tess_stages =
                    ctx_->has_tessellation_shader
                        ? (VK_PIPELINE_STAGE_TESSELLATION_CONTROL_SHADER_BIT |
                           VK_PIPELINE_STAGE_TESSELLATION_EVALUATION_SHADER_BIT)
                        : 0u;
                ctx_->CmdPipelineBarrier(
                    primary_cb_,
                    VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | tess_stages |
                        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                        (use_xfb_bar
                             ? static_cast<VkPipelineStageFlags>(VK_PIPELINE_STAGE_TRANSFORM_FEEDBACK_BIT_EXT)
                             : 0u),
                    VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_VERTEX_INPUT_BIT |
                        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | tess_stages |
                        VK_PIPELINE_STAGE_GEOMETRY_SHADER_BIT |
                        VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    0, 1, &gmb, 0, nullptr, 0, nullptr);
            }
        }

        if ((do_full_scan || live_pass_image_va != 0) && !depth_only) {
            const uint64_t sh0 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].vs_gpu_va : 0ull;
            const uint64_t sh1 = (pass.draw_count > 0 && pass.first_draw < draws.size()) ? draws[pass.first_draw].fs_gpu_va : 0ull;
            for (uint32_t r = 0; r < att_cnt; ++r) {
                const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
                const int vs = vol_slots[r];
                if (vs >= 0) {
                    const auto& vl = vol_pool_[vs];
                    if (do_full_scan && vol_is_layered[r] && vl.tex_type == 3u && vl.array_layers == 6u) {
                        for (uint32_t fl = 0u; fl < 6u; ++fl) {
                            record_scan_image(false, p, fl, rva, sh0, sh1, vl.image, vl.layout, vl.format,
                                              vl.width, vl.height, vl.array_layers,
                                              vol_mips[r], fl, vl.mip_levels, vl.array_layers, false);
                        }
                    } else {
                        record_scan_image(false, p, r, rva, sh0, sh1, vl.image, vl.layout, vl.format,
                                          vl.width, vl.height, (vl.tex_type == 2u) ? vl.depth : vl.array_layers,
                                          vol_mips[r], vol_layers[r], vl.mip_levels, vl.array_layers, vl.tex_type == 2u);
                    }
                } else if (slots[r] >= 0) {
                    const auto& rt = rt_pool_[slots[r]];
                    record_scan_image(false, p, r, rva, sh0, sh1, rt.image, rt.layout, rt.vk_fmt,
                                      rt.width, rt.height, 1u, 0u, 0u, 1u, 1u, false, slots[r]);
                }
            }
        }

#ifdef MARIACHII_HOST_BUILD
        capture_depth(0);
#endif
        // pass_image on a depth target: its depth plane as R32F (D16 targets are skipped).
        if (!image_compute && live_pass_image_va != 0 && dslot >= 0 && pass.zeta_va == live_pass_image_va && live_shot_scale == 0u &&
            !do_file_shot && depth_pool_[dslot].image != VK_NULL_HANDLE && depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM &&
            depth_pool_[dslot].layout != VK_IMAGE_LAYOUT_UNDEFINED &&
            static_cast<size_t>(depth_pool_[dslot].width) * depth_pool_[dslot].height <= static_cast<size_t>(kRtWidth) * kRtHeight &&
            (live_pass_image_nth < 0 || pass_image_seen++ == live_pass_image_nth)) {
            auto& ds = depth_pool_[dslot];
            const VkImageSubresourceRange drng{VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, ds.mip_levels, 0, ds.layers};
            VkImageMemoryBarrier db{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                    VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                    VK_ACCESS_TRANSFER_READ_BIT, ds.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                    VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, ds.image, drng};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &db);
            VkBufferImageCopy whole{};
            whole.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, pass.zeta_layer < ds.layers ? pass.zeta_layer : 0u, 1u};
            whole.imageExtent = {ds.width, ds.height, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, ds.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, readback_buf_.Handle(), 1u,
                                       &whole);
            db.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            db.dstAccessMask = preserve_attachment(VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT);
            db.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            db.newLayout = ds.layout;
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0,
                                     nullptr, 0, nullptr, 1, &db);
            pass_image_hdr[0] = 0x3154524Du;
            pass_image_hdr[1] = ds.width;
            pass_image_hdr[2] = ds.height;
            pass_image_hdr[3] = static_cast<uint32_t>(VK_FORMAT_R32_SFLOAT);
        }

        if (do_pass_probes && dslot >= 0 && depth_pool_[dslot].image != VK_NULL_HANDLE &&
            pass_probes.size() < 24u &&
            ((wsi_frames_presented_ == 2550u && (p == 70u || p == 72u || p == 73u)) ||
             (wsi_frames_presented_ == 1200u && (p == 29u || p == 49u)))) {
            const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
            const uint32_t dw = depth_pool_[dslot].width;
            const uint32_t dh = depth_pool_[dslot].height;
            const VkImageLayout cur_dl = depth_pool_[dslot].layout;
            VkImageMemoryBarrier db1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                     VK_ACCESS_TRANSFER_READ_BIT,
                                     cur_dl, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_pool_[dslot].image,
                                     {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, depth_pool_[dslot].layers}};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &db1);
            VkBufferImageCopy bic[2]{};
            bic[0].bufferOffset = poff;
            bic[0].imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            bic[0].imageOffset = {static_cast<int32_t>(dw / 4u), static_cast<int32_t>(dh / 5u), 0};
            bic[0].imageExtent = {1u, 1u, 1u};
            bic[1].bufferOffset = poff + 16u;
            bic[1].imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, 1};
            bic[1].imageOffset = {static_cast<int32_t>((dw * 3u) / 4u), static_cast<int32_t>((dh * 7u) / 10u), 0};
            bic[1].imageExtent = {1u, 1u, 1u};
            ctx_->CmdCopyImageToBuffer(primary_cb_, depth_pool_[dslot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 2, bic);
            VkImageMemoryBarrier db2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                     VK_ACCESS_TRANSFER_READ_BIT,
                                     VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                     VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, cur_dl,
                                     VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, depth_pool_[dslot].image,
                                     {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, depth_pool_[dslot].layers}};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &db2);
            pass_probes.push_back({p, 999u, depth_pool_[dslot].zeta_va, dw, dh, poff, false});
        }

        if (do_pass_probes && !depth_only && slot >= 0 && rt_pool_[slot].image != VK_NULL_HANDLE &&
            pass_probes.size() < 24u) {
            const bool want_p = (wsi_frames_presented_ == 2550u)
                                    ? (pass.rt_va == 0x137a561000ull || pass.rt_va == 0x137a5e2000ull ||
                                       pass.rt_va == 0x1378f65000ull || p == 78u || p == 89u ||
                                       p == 93u || p == 114u || p == 116u)
                                    : ((wsi_frames_presented_ == 700u)
                                           ? (pass.rt_va == 0x8110901000ull || pass.rt_va == 0x8111802000ull ||
                                              pass.rt_va == 0x811e4ff000ull)
                                           : (p == 32u || p == 73u || p == 78u || p == 79u));
            if (want_p && rt_pool_[slot].width >= 16u && rt_pool_[slot].height >= 16u) {
                const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                const uint32_t pw = rt_pool_[slot].width;
                const uint32_t ph = rt_pool_[slot].height;
                VkImageMemoryBarrier pb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                         VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rt_pool_[slot].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &pb1);
                VkBufferImageCopy bic[2]{};
                bic[0].bufferOffset = poff;
                bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic[0].imageOffset = {static_cast<int32_t>(pw / 4u), static_cast<int32_t>(ph / 5u), 0};
                bic[0].imageExtent = {1u, 1u, 1u};
                bic[1].bufferOffset = poff + 16u;
                bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                bic[1].imageOffset = {static_cast<int32_t>((pw * 3u) / 4u), static_cast<int32_t>((ph * 7u) / 10u), 0};
                bic[1].imageExtent = {1u, 1u, 1u};
                ctx_->CmdCopyImageToBuffer(primary_cb_, rt_pool_[slot].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                           readback_buf_.Handle(), 2, bic);
                VkImageMemoryBarrier pb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rt_pool_[slot].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0, 0, nullptr, 0, nullptr, 1, &pb2);
                pass_probes.push_back({p, rt_pool_[slot].is_srgb ? 998u : 0u, pass.rt_va, pw, ph, poff, false});
            }
        }
        if (want_mid_cpu_rb && !mid_cpu_rb_emitted && p == mid_cpu_rb_cut_pass) {
            emit_mid_cpu_rb();
        }
    }
    emit_computes_before(UINT32_MAX);
    emit_gpu_copies_before(UINT32_MAX, UINT32_MAX);
    FlushPendingBcCopies(primary_cb_, UINT32_MAX);
    // Read back pitch-linear RTs/StorageImages and compact/offscreen block-linear RTs written this frame.
    uint32_t bl_rb_budget = present_wsi ? (128u * 1024u) : (2u * 1024u * 1024u);
    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
        auto& lrt = rt_pool_[s];
        if (lrt.linear_dirty) {
            lrt.linear_dirty = false;
            lrt.bl_dirty = false;
            if (lrt.linear_pitch != 0u && lrt.image != VK_NULL_HANDLE &&
                lrt.layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                (void)enqueue_image_readback(lrt.image, lrt.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                             lrt.vk_fmt, 0u, false, 0, 0, lrt.width, lrt.height,
                                             lrt.rt_va, static_cast<int32_t>(lrt.linear_pitch), 0, 0,
                                             /*already_transfer_src=*/false, 0u, false, /*gpu_rb_mark_only=*/true);
            }
            continue;
        }
        if (lrt.bl_dirty) {
            lrt.bl_dirty = false;
            if (lrt.image == VK_NULL_HANDLE || lrt.layout == VK_IMAGE_LAYOUT_UNDEFINED ||
                lrt.rt_va < 0x100000ull || lrt.rt_va == present_rt_va_ || lrt.rt_va == swapchain_rt_va_) {
                continue;
            }
            const uint32_t bpp = VkFormatTexelBpp(lrt.vk_fmt);
            const uint32_t lin_bytes = lrt.width * lrt.height * bpp;
            if (bpp == 0u || lin_bytes == 0u || lin_bytes > bl_rb_budget) continue;
            const uint8_t eff_bh = (lrt.bl_bh_gobs > 0u) ? lrt.bl_bh_gobs : 1u;
            if (enqueue_image_readback(lrt.image, lrt.layout, {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1},
                                       lrt.vk_fmt, 0u, false, 0, 0, lrt.width, lrt.height,
                                       lrt.rt_va, static_cast<int32_t>(lrt.width * bpp), 0, 0,
                                       /*already_transfer_src=*/false, eff_bh, lrt.bl_maxwell_gob,
                                       /*gpu_rb_mark_only=*/true)) {
                bl_rb_budget -= lin_bytes;
            }
        }
    }
    if (!pending_copy_readback_[cur_slot_].empty()) {
        VkMemoryBarrier rb_mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                              VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &rb_mb, 0, nullptr, 0, nullptr);
    }
    if ((do_pass_probes && (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 2550u)) || do_full_scan) {
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if ((vol_pool_[vs].gpu_va == 0x138051c000ull || vol_pool_[vs].gpu_va == 0x138055d000ull ||
                 vol_pool_[vs].gpu_va == 0x137a207000ull) &&
                vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].tex_type == 2u && vol_pool_[vs].depth >= 16u &&
                pass_probes.size() + 3u < 24u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                         VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const bool is_atmo = (vol_pool_[vs].gpu_va == 0x137a207000ull);
                const uint32_t zlist[3] = {is_atmo ? 0u : 4u, is_atmo ? 8u : 16u, is_atmo ? 15u : 28u};
                const int32_t x0 = is_atmo ? 64 : 8, y0 = is_atmo ? 16 : 8;
                const int32_t x1 = is_atmo ? 192 : 24, y1 = is_atmo ? 24 : 24;
                for (uint32_t zi = 0; zi < 3u; ++zi) {
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[0].imageOffset = {x0, y0, static_cast<int32_t>(zlist[zi])};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[1].imageOffset = {x1, y1, static_cast<int32_t>(zlist[zi])};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, zlist[zi], vol_pool_[vs].gpu_va, vol_pool_[vs].width, vol_pool_[vs].height, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
    }
    if (do_pass_probes && (wsi_frames_presented_ == 700u || wsi_frames_presented_ == 2550u)) {
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if ((vol_pool_[vs].gpu_va == 0x811844e000ull || vol_pool_[vs].gpu_va == 0x137a054000ull ||
                 vol_pool_[vs].gpu_va == 0x1379596000ull || vol_pool_[vs].gpu_va == 0x1379717000ull ||
                 vol_pool_[vs].gpu_va == 0x137a15d000ull) &&
                vol_pool_[vs].image != VK_NULL_HANDLE && pass_probes.size() + 4u < 40u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                         VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         vol_pool_[vs].FullRange()};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const bool is_ibl_out = (vol_pool_[vs].gpu_va == 0x137a054000ull);
                const uint32_t llist[4] = {0u, 2u, 6u, 8u};
                const uint32_t nl = is_ibl_out ? 4u : ((vol_pool_[vs].array_layers >= 2u) ? 2u : 1u);
                for (uint32_t li = 0; li < nl; ++li) {
                    const uint32_t lyr = is_ibl_out ? llist[li] : li;
                    if (lyr >= vol_pool_[vs].array_layers) continue;
                    const uint32_t mip = (is_ibl_out && (li == 1u || li == 3u) && vol_pool_[vs].mip_levels > 5u) ? 5u : 0u;
                    const uint32_t mw = (vol_pool_[vs].width >> mip) > 0u ? (vol_pool_[vs].width >> mip) : 1u;
                    const uint32_t mh = (vol_pool_[vs].height >> mip) > 0u ? (vol_pool_[vs].height >> mip) : 1u;
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1};
                    bic[0].imageOffset = {static_cast<int32_t>(mw / 4u),
                                          static_cast<int32_t>(mh / 5u), 0};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1};
                    bic[1].imageOffset = {static_cast<int32_t>((mw * 3u) / 4u),
                                          static_cast<int32_t>((mh * 7u) / 10u), 0};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, lyr + mip * 100u, vol_pool_[vs].gpu_va, mw, mh, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         vol_pool_[vs].FullRange()};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
        }
        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
            if (vol_pool_[vs].gpu_va == 0x8114e0a000ull && vol_pool_[vs].image != VK_NULL_HANDLE &&
                vol_pool_[vs].tex_type == 2u && vol_pool_[vs].depth >= 241u) {
                const VkImageLayout old_l = vol_pool_[vs].layout;
                VkImageMemoryBarrier vb1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT, VK_ACCESS_TRANSFER_READ_BIT,
                                         old_l, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb1);
                const uint32_t zlist[4] = {16u, 64u, 128u, 240u};
                for (uint32_t zi = 0; zi < 4u; ++zi) {
                    const uint32_t poff = static_cast<uint32_t>(kProbeBufBase + pass_probes.size() * 64u);
                    VkBufferImageCopy bic[2]{};
                    bic[0].bufferOffset = poff;
                    bic[0].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[0].imageOffset = {22, 10, static_cast<int32_t>(zlist[zi])};
                    bic[0].imageExtent = {1u, 1u, 1u};
                    bic[1].bufferOffset = poff + 16u;
                    bic[1].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
                    bic[1].imageOffset = {66, 34, static_cast<int32_t>(zlist[zi])};
                    bic[1].imageExtent = {1u, 1u, 1u};
                    ctx_->CmdCopyImageToBuffer(primary_cb_, vol_pool_[vs].image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                               readback_buf_.Handle(), 2, bic);
                    pass_probes.push_back({vs, zlist[zi], vol_pool_[vs].gpu_va, vol_pool_[vs].width, vol_pool_[vs].height, poff, true});
                }
                VkImageMemoryBarrier vb2{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_TRANSFER_READ_BIT, VK_ACCESS_SHADER_READ_BIT,
                                         VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                         VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vol_pool_[vs].image,
                                         {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1}};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, 0, 0, nullptr, 0, nullptr, 1, &vb2);
                vol_pool_[vs].layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                break;
            }
        }
    }

    const bool sync_wait =
        (!use_wsi || do_pixel_verify || live_pass_draws >= 0 || live_cs_info_va != 0 || do_gpu_prof);
    const int early_swap_slot =
        (blit_wsi && swapchain_rt_va_ != 0)
            ? find_rt_slot(swapchain_rt_va_, kRtWidth, kRtHeight, VK_FORMAT_UNDEFINED, true)
            : -1;
    const bool fg_decoupled =
        (use_wsi && !sync_wait && !do_pixel_verify && blit_wsi && blit_wsi_early &&
         wsi_frames_presented_ >= 1u && present_pace_fn_ != nullptr &&
         framegen_ != nullptr && framegen_->IsEnabled() &&
         early_swap_slot >= 0 && rt_pool_[early_swap_slot].image != VK_NULL_HANDLE &&
         rt_pool_[early_swap_slot].layout != VK_IMAGE_LAYOUT_UNDEFINED);

    // Ensure all background recording workers have completed before closing primary_cb_ and flushing descriptor buffers
    cpu_trace::Span join_trace(cpu_trace::Work::WaitWorker, 0);
    if (rec_bg_workers > 0u) {
        const uint32_t sm = frame_hot_cfg_.stage2_spin_mode;
        const uint32_t wait_spin = (sm == 1u) ? 0u : ((sm == 2u) ? 24576u : 8192u);
        uint32_t sp = 0u;
        while (completed_workers_.Count() < rec_bg_workers && sp < wait_spin) {
            _mm_pause();
            ++sp;
        }
        if (completed_workers_.Count() < rec_bg_workers) {
            completed_workers_.Wait(rec_bg_workers);
        }
    }
    join_trace.Finish();

    if (!occ_copied_at_mid_rb) {
        (void)EmitOccQueryResultsCopy();
    }

    ssbo_hash_meta_[cur_slot_].clear();
    ssbo_hash_job_count_[cur_slot_] = 0u;
    if (ssbo_hash_pipe_ != VK_NULL_HANDLE && ssbo_hash_buf_.MappedBase() != nullptr &&
        ssbo_hash_buf_.GpuBase() != 0ull && !pending_ssbo_readback_[cur_slot_].empty()) {
        const auto& rb_list = pending_ssbo_readback_[cur_slot_];
        uint64_t total_rb_words = 0u;
        for (const uint32_t idx : rb_list) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& se = ssbo_entries_[idx];
            if (!se.gpu_written || se.host_va[0] == 0) continue;
            if (se.UsesLargeShadow()) {
                if (se.large_shadow) {
                    total_rb_words += se.large_shadow->pages.size() * static_cast<size_t>(kLargeSsboPageWords);
                }
                continue;
            }
            if (se.shadow_words.empty()) continue;
            total_rb_words += se.shadow_words.size();
        }
        if (force_ssbo_block_hash_ || total_rb_words >= kSsboHashMinWords) {
            const size_t slot_byte_off = static_cast<size_t>(cur_slot_) * kSsboHashSlotBytes;
            auto* jobs = reinterpret_cast<SsboHashJob*>(ssbo_hash_buf_.MappedBase() + slot_byte_off + kSsboHashJobsBase);
            auto& meta = ssbo_hash_meta_[cur_slot_];
            meta.reserve(rb_list.size());
            uint32_t job_cursor = 0u;
            const uint64_t pool_va = ssbo_pool_.GpuBase();
            for (const uint32_t idx : rb_list) {
                if (idx >= ssbo_entries_.size()) {
                    meta.push_back({idx, 0u, 0u, 0u, 0u});
                    continue;
                }
                const auto& se = ssbo_entries_[idx];
                if (!se.gpu_written || se.host_va[0] == 0) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, 0u});
                    continue;
                }
                if (se.UsesLargeShadow()) {
                    const uint32_t npages = se.large_shadow ? static_cast<uint32_t>(se.large_shadow->pages.size()) : 0u;
                    if (npages == 0u || job_cursor + npages > kMaxSsboHashBlocks) {
                        meta.push_back({idx, se.host_off[0], 0u, 0u, UINT32_MAX});
                        continue;
                    }
                    const uint32_t first_job = job_cursor;
                    const uint64_t base_va = pool_va + se.host_off[0];
                    for (uint32_t pi = 0u; pi < npages; ++pi) {
                        const auto* pg = se.large_shadow->pages[pi].get();
                        const uint32_t woff = pg ? (pg->page_idx << kSsboHashBlockShift) : 0u;
                        const uint32_t wcnt = pg ? pg->word_count : 0u;
                        jobs[job_cursor++] = {base_va + static_cast<uint64_t>(woff) * 4ull, wcnt, 0u};
                    }
                    meta.push_back({idx, se.host_off[0], first_job, npages, UINT32_MAX});
                    continue;
                }
                const uint32_t nw = static_cast<uint32_t>(se.shadow_words.size());
                if (nw == 0u) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, 0u});
                    continue;
                }
                if (!force_ssbo_block_hash_ && nw <= frame_hot_cfg_.readback_hash_min_kib * 256u) {
                    meta.push_back({idx, se.host_off[0], UINT32_MAX, 0u, nw});
                    continue;
                }
                const uint32_t nb = (nw + kSsboHashBlockWords - 1u) >> kSsboHashBlockShift;
                if (job_cursor + nb > kMaxSsboHashBlocks) {
                    meta.push_back({idx, se.host_off[0], 0u, 0u, nw});
                    continue;
                }
                const uint32_t first_job = job_cursor;
                const uint64_t base_va = pool_va + se.host_off[0];
                for (uint32_t b = 0u; b < nb; ++b) {
                    const uint32_t woff = b << kSsboHashBlockShift;
                    const uint32_t wcnt = (nw - woff < kSsboHashBlockWords) ? (nw - woff) : kSsboHashBlockWords;
                    jobs[job_cursor++] = {base_va + static_cast<uint64_t>(woff) * 4ull, wcnt, 0u};
                }
                meta.push_back({idx, se.host_off[0], first_job, nb, nw});
            }
            if (job_cursor > 0u) {
                VkMemoryBarrier pre_hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                        VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                        VK_ACCESS_SHADER_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT |
                                             VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &pre_hmb, 0, nullptr, 0, nullptr);
                ctx_->CmdBindPipeline(primary_cb_, VK_PIPELINE_BIND_POINT_COMPUTE, ssbo_hash_pipe_);
                SsboHashPushConsts hpc{};
                hpc.jobs_va = ssbo_hash_buf_.GpuBase() + slot_byte_off + kSsboHashJobsBase;
                hpc.out_va = ssbo_hash_buf_.GpuBase() + slot_byte_off + kSsboHashOutBase;
                hpc.job_count = job_cursor;
                hpc.pad0 = 0u;
                ctx_->CmdPushConstants(primary_cb_, ssbo_hash_layout_, VK_SHADER_STAGE_COMPUTE_BIT,
                                       0u, sizeof(SsboHashPushConsts), &hpc);
                ctx_->CmdDispatch(primary_cb_, job_cursor, 1u, 1u);
                VkMemoryBarrier post_hmb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                         VK_ACCESS_SHADER_WRITE_BIT,
                                         VK_ACCESS_HOST_READ_BIT};
                ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &post_hmb, 0, nullptr, 0, nullptr);
                ssbo_hash_job_count_[cur_slot_] = job_cursor;
            } else {
                meta.clear();
            }
        }
    }

#ifndef MARIACHII_PUBLIC_BUILD
    if (sim_total_copies_planned > 0u) {
        const uint32_t sim_post_copies = (sim_total_copies_planned > sim_pre_copies_emitted)
                                             ? (sim_total_copies_planned - sim_pre_copies_emitted)
                                             : 0u;
        RecordSimGpuBallastRemainder(primary_cb_, cur_slot_, sim_gpu_scale_pct,
                                     sim_total_copies_planned, sim_post_copies);
    } else {
        RecordSimGpuBallast(primary_cb_, cur_slot_, sim_gpu_scale_pct);
    }
#endif

    // One terminal checkpoint covers all guest passes, compute, DMA copies,
    // queries and the hash dispatch. Only host presentation follows this point.
    // The slot fence continues to own the entire submission and its storage.
    if (frame_hot_cfg_.readback_event && !sync_wait && !fg_decoupled &&
        guest_writes_event_[cur_slot_] != VK_NULL_HANDLE &&
        (HasPendingSsboReadbacks(cur_slot_) || HasPendingOccQueries(cur_slot_) ||
         HasPendingCopyReadbacks(cur_slot_)) &&
        ctx_->ResetEvent(ctx_->device, guest_writes_event_[cur_slot_]) == VK_SUCCESS) {
        const VkMemoryBarrier host_barrier{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                           VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                                           VK_ACCESS_HOST_READ_BIT};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                 VK_PIPELINE_STAGE_HOST_BIT, 0, 1, &host_barrier, 0, nullptr, 0, nullptr);
        ctx_->CmdSetEvent(primary_cb_, guest_writes_event_[cur_slot_], VK_PIPELINE_STAGE_ALL_COMMANDS_BIT);
        guest_writes_armed_[cur_slot_] = true;
    }

    // Defer WSI swapchain acquire until all 128 render passes are recorded so RecordPasses overlaps BEFORE VSync!
    // When Adaptive FrameGen is decoupled, skip WSI acquire entirely on gpu_thread so present_queue_
    // never holds swapchain images and never stalls guest frame pacing.
    if (use_wsi && blit_wsi_early && !fg_decoupled) {
        cpu_trace::Span acquire(cpu_trace::Work::Acquire);
        if (framegen_ != nullptr && framegen_->IsEnabled()) {
            FlushPendingPresents();
            framegen_->CancelPendingFollowups(true);
        }
        const uint64_t t_acq0 = platform::NowNs();
        if (ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                      img_avail_sem_, VK_NULL_HANDLE, &swap_idx) != VK_SUCCESS ||
            swap_idx >= ctx_->swapchain_image_count) {
            completed_workers_.Wait(rec_bg_workers);
            ctx_->EndCommandBuffer(primary_cb_);
            pending_copy_readback_[cur_slot_].clear();
            restore_unsubmitted_layouts();
            flush_pending_upload();
            return out;
        }
        const uint64_t acquire_ns = platform::NowNs() - t_acq0;
        timeline::Set(frame_seq, timeline::AcquireNs, acquire_ns);
        out.acquire_ms = static_cast<double>(acquire_ns) / 1e6;
        target_image = ctx_->swapchain_images[swap_idx];
        target_view = ctx_->swapchain_views[swap_idx];
    }

    bool blitted_to_wsi = false;
    bool fg_fused = false;
    bool wrote_game_end_ts = false;
    FrameGenManager::FusedSlot0Plan fg_fused_plan{};
    uint32_t fg_capture_slot = UINT32_MAX;
    VkSemaphore fg_ready_sem = VK_NULL_HANDLE;
    const uint32_t fg_dst_w = ctx_->swapchain_extent.width ? ctx_->swapchain_extent.width : kRtWidth;
    const uint32_t fg_dst_h = ctx_->swapchain_extent.height ? ctx_->swapchain_extent.height : kRtHeight;
    if (blit_wsi && swapchain_rt_va_ != 0) {
        const int swap_slot = early_swap_slot;
        if (swap_slot >= 0 && rt_pool_[swap_slot].image != VK_NULL_HANDLE &&
            rt_pool_[swap_slot].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
            auto& sr = rt_pool_[swap_slot];
            uint32_t fg_src_w = sr.width;
            uint32_t fg_src_h = sr.height;
            const bool fg_crop_sub =
                (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                 present_crop_w_ <= sr.width && present_crop_h_ <= sr.height &&
                 (present_crop_w_ < sr.width || present_crop_h_ < sr.height));
            const bool fg_drawn_sub =
                (swapchain_drawn_w_ >= 16u && swapchain_drawn_h_ >= 16u &&
                 swapchain_drawn_w_ <= sr.width && swapchain_drawn_h_ <= sr.height &&
                 swapchain_drawn_w_ * 2u >= sr.width && swapchain_drawn_h_ * 2u >= sr.height &&
                 (swapchain_drawn_w_ < sr.width || swapchain_drawn_h_ < sr.height));
            if (fg_crop_sub) { fg_src_w = present_crop_w_; fg_src_h = present_crop_h_; }
            else if (fg_drawn_sub) { fg_src_w = swapchain_drawn_w_; fg_src_h = swapchain_drawn_h_; }
            else if (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                     present_crop_w_ <= sr.width && present_crop_h_ <= sr.height) {
                fg_src_w = present_crop_w_; fg_src_h = present_crop_h_;
            }
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
            if (use_wsi) keyboard_surface_ = {swap_slot, sr.image, sr.rt_va, sr.last_render_frame,
                                              fg_src_w, fg_src_h, present_flip_v_};
#endif
            if (fg_decoupled) {
                // Record pure game-end GPU timestamp BEFORE FrameGen compute/blit so
                // last_gpu_busy_ms_ (fed to FrameGenManager::ReportGameGpuBusyMs) never
                // double-counts FrameGen GPU cost.
                ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
                wrote_game_end_ts = true;
            }
            if (fg_decoupled &&
                framegen_->TryRecordFusedSlot0(primary_cb_, sr.image, sr.layout,
                                               fg_src_w, fg_src_h, present_flip_v_, cur_slot_,
                                               perf_overlay_, cur_slot_, fg_dst_w, fg_dst_h,
                                               fg_fused_plan)) {
                fg_fused = true;
                sr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                blitted_to_wsi = true;
            } else if (fg_decoupled &&
                       framegen_->RecordCaptureRealFrame(primary_cb_, sr.image, sr.layout,
                                                         fg_src_w, fg_src_h, present_flip_v_,
                                                         fg_capture_slot, fg_ready_sem)) {
                sr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                blitted_to_wsi = true;
            } else if (!fg_decoupled && target_image != VK_NULL_HANDLE) {
            VkImageMemoryBarrier pre[2]{};
            pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[0].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT |
                                   VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre[0].oldLayout = sr.layout;
            pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            pre[0].image = sr.image;
            pre[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[1].srcAccessMask = 0u;
            pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[1].image = target_image;
            pre[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx_->CmdPipelineBarrier(primary_cb_,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2, pre);

            uint32_t src_w = sr.width;
            uint32_t src_h = sr.height;
            const bool crop_is_subrect =
                (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                 present_crop_w_ <= sr.width && present_crop_h_ <= sr.height &&
                 (present_crop_w_ < sr.width || present_crop_h_ < sr.height));
            const bool drawn_is_subrect =
                (swapchain_drawn_w_ >= 16u && swapchain_drawn_h_ >= 16u &&
                 swapchain_drawn_w_ <= sr.width && swapchain_drawn_h_ <= sr.height &&
                 swapchain_drawn_w_ * 2u >= sr.width && swapchain_drawn_h_ * 2u >= sr.height &&
                 (swapchain_drawn_w_ < sr.width || swapchain_drawn_h_ < sr.height));
            if (crop_is_subrect) {
                src_w = present_crop_w_;
                src_h = present_crop_h_;
            } else if (drawn_is_subrect) {
                src_w = swapchain_drawn_w_;
                src_h = swapchain_drawn_h_;
            } else if (present_crop_w_ >= 16u && present_crop_h_ >= 16u &&
                       present_crop_w_ <= sr.width && present_crop_h_ <= sr.height) {
                src_w = present_crop_w_;
                src_h = present_crop_h_;
            }
            const uint64_t playout = ((static_cast<uint64_t>(sr.width) << 48) |
                                      (static_cast<uint64_t>(sr.height) << 32) |
                                      (static_cast<uint64_t>(src_w) << 16) |
                                      static_cast<uint64_t>(src_h)) ^
                                     (present_flip_v_ ? (1ull << 63) : 0ull);
            if (playout != last_logged_present_layout_) {
                last_logged_present_layout_ = playout;
                platform::Log("gpu_rec: present blit sr=%ux%u shown=%ux%u drawn=%ux%u -> crop=%ux%u flip=%d to %ux%u",
                              sr.width, sr.height, present_crop_w_, present_crop_h_,
                              swapchain_drawn_w_, swapchain_drawn_h_, src_w, src_h,
                              present_flip_v_ ? 1 : 0, kRtWidth, kRtHeight);
            }

            VkImageBlit ib{};
            ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ib.srcOffsets[0] = {0, present_flip_v_ ? static_cast<int32_t>(src_h) : 0, 0};
            ib.srcOffsets[1] = {static_cast<int32_t>(src_w), present_flip_v_ ? 0 : static_cast<int32_t>(src_h), 1};
            ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            ib.dstOffsets[0] = {0, 0, 0};
            ib.dstOffsets[1] = {static_cast<int32_t>(ctx_->swapchain_extent.width ? ctx_->swapchain_extent.width : kRtWidth),
                                static_cast<int32_t>(ctx_->swapchain_extent.height ? ctx_->swapchain_extent.height : kRtHeight), 1};
            ctx_->CmdBlitImage(primary_cb_, sr.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               target_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_LINEAR);
            if (sr.ever_rendered && sr.rt_va == present_rt_va_ && present_rt_va_)
                out.blit_source_serial = sr.last_render_frame;

            VkImageMemoryBarrier post[2]{};
            post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[0].image = sr.image;
            post[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            post[1].dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            post[1].newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            post[1].image = target_image;
            post[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 2, post);
            sr.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            blitted_to_wsi = true;
            }
        }
    }
    if (use_wsi && blit_wsi && !blitted_to_wsi && !fg_decoupled) {
        // Fallback transition if no swapchain RT was rendered this frame so target_image is valid for present
        VkImageMemoryBarrier fb_bar{};
        fb_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        fb_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        fb_bar.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        fb_bar.image = target_image;
        fb_bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        fb_bar.dstAccessMask = attachment_access(false, true, true);
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &fb_bar);
    }

#if !defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    const uint32_t native_request = dbg_state_ ? dbg_state_->native_request.load(std::memory_order_acquire) : 0u;
    const bool native_copy = present_wsi && (native_request || native_id_) &&
        RecordNativeBurst(native_request, target_image, use_wsi && blitted_to_wsi && !fg_decoupled &&
                          !sync_wait && !fg_fused && fg_dst_w == kRtWidth && fg_dst_h == kRtHeight);
#endif
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (!fg_decoupled && !frame_probes_ && perf_overlay_ && perf_overlay_->IsVisible() &&
        target_view != VK_NULL_HANDLE) {
        perf_overlay_->Render(primary_cb_, target_view, kRtWidth, kRtHeight, cur_slot_);
    }
#endif

    if (do_pixel_verify) {
        VkImageMemoryBarrier to_src{};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.image = target_image;
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_src);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kRtWidth, kRtHeight, 1};
        if (pass_image_hdr[0] == 0u) { // a recorded pass_image owns the start of the readback buffer this frame
            ctx_->CmdCopyImageToBuffer(primary_cb_, target_image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       readback_buf_.Handle(), 1, &copy);
        }

        // The host compares the guest image before drawing console-only diagnostics.
        const bool to_present = use_wsi && !frame_probes_;
        VkImageMemoryBarrier to_next{};
        to_next.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_next.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_next.dstAccessMask = to_present ? 0u : static_cast<VkAccessFlags>(VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
        to_next.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_next.newLayout = to_present ? VK_IMAGE_LAYOUT_PRESENT_SRC_KHR : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_next.image = target_image;
        to_next.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 to_present ? VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT : VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_next);
    }

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    if (frame_probes_ && perf_overlay_ && perf_overlay_->IsVisible() && target_view != VK_NULL_HANDLE) {
        perf_overlay_->Render(primary_cb_, target_view, kRtWidth, kRtHeight, cur_slot_);
    }
#endif
    if (use_wsi && !fg_decoupled && (!do_pixel_verify || frame_probes_)) {
        VkImageMemoryBarrier to_present{};
        to_present.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_present.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
        to_present.dstAccessMask = 0;
        to_present.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_present.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_present.image = target_image;
        to_present.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_present);
    } else if (present_out && present_out->IsReady() && ctx_->CmdCopyImageToBuffer) {
        VkImageMemoryBarrier to_src{};
        to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.image = rt_image_;
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_src);

        VkBufferImageCopy copy{};
        copy.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        copy.imageExtent = {kRtWidth, kRtHeight, 1};
        ctx_->CmdCopyImageToBuffer(primary_cb_, rt_image_, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   readback_buf_.Handle(), 1, &copy);

        VkImageMemoryBarrier to_att{};
        to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_att.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_att.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_att.image = rt_image_;
        to_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, 0,
                                 0, nullptr, 0, nullptr, 1, &to_att);
    }

    auto release_acquired_wsi_image = [&]() {
        if (!use_wsi) return;
        if (fg_fused) {
            next_present_pace_tick_ = 0;
            next_present_seq_ = 0;
            framegen_->AbortFusedSlot0(fg_fused_plan);
            return;
        }
        if (fg_decoupled) return;
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        VkPipelineStageFlags wait_stage =
            VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
        if (ctx_->ReleaseSwapchainImagesEXT != nullptr) {
            VkSubmitInfo drain_si{};
            drain_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            drain_si.waitSemaphoreCount = 1;
            drain_si.pWaitSemaphores = &img_avail_sem_;
            drain_si.pWaitDstStageMask = &wait_stage;
            ctx_->LockQueue();
            const VkResult drain_res = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &drain_si, VK_NULL_HANDLE);
            ctx_->WaitDevice();
            if (drain_res == VK_SUCCESS) {
                VkReleaseSwapchainImagesInfoEXT rel{};
                rel.sType = VK_STRUCTURE_TYPE_RELEASE_SWAPCHAIN_IMAGES_INFO_EXT;
                rel.swapchain = ctx_->swapchain;
                rel.imageIndexCount = 1;
                rel.pImageIndices = &swap_idx;
                (void)ctx_->ReleaseSwapchainImagesEXT(ctx_->device, &rel);
            }
            ctx_->UnlockQueue();
            return;
        }
        VkSemaphore pres_sem = render_done_sems_[swap_idx % kMaxSwapImages];
        VkSubmitInfo rel_si{};
        rel_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        rel_si.waitSemaphoreCount = 1;
        rel_si.pWaitSemaphores = &img_avail_sem_;
        rel_si.pWaitDstStageMask = &wait_stage;
        rel_si.signalSemaphoreCount = 1;
        rel_si.pSignalSemaphores = &pres_sem;
        ctx_->LockQueue();
        if (ctx_->QueueSubmit(ctx_->graphics_queue, 1, &rel_si, VK_NULL_HANDLE) == VK_SUCCESS) {
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &pres_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &ctx_->swapchain;
            pi.pImageIndices = &swap_idx;
            (void)ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
        }
        ctx_->UnlockQueue();
    };

    if (!wrote_game_end_ts) {
        ctx_->CmdWriteTimestamp(primary_cb_, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, query_pool_, 1);
    }
    const VkResult primary_end_res = ctx_->EndCommandBuffer(primary_cb_);
    const uint64_t primary_end_ns = platform::NowNs();
    timeline::Set(frame_seq, timeline::PrimaryEnd, primary_end_ns);
    timeline::Worker(frame_seq, 0, primary_begin_ns, primary_end_ns);
    if (primary_end_res != VK_SUCCESS) {
        ssbo_hash_meta_[cur_slot_].clear();
        ssbo_hash_job_count_[cur_slot_] = 0u;
        platform::Log("gpu_rec: primary CB end failed (%d); recovering VRAM", static_cast<int>(primary_end_res));
        FlushPendingPresents();
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        FlushDeferredPrevDrain();
        tex_cache_.ReapAllRetired();
        restore_unsubmitted_layouts();
        flush_pending_upload();
        release_acquired_wsi_image();
        return out;
    }

    // Complete deferred Frame F-1 GPU fence + readback drain + staged SSBO delta commit
    // NOW that Stage 2 secondary+primary CB recording overlapped with Frame F-1's GPU tail,
    // strictly before flushing ssbo_pool_ and submitting cur_slot_.
    FlushDeferredPrevDrain();

    ubo_ring_.FlushWritten();
    vtx_ring_.FlushWritten();
    desc_buf_.FlushWritten();
    ssbo_pool_.FlushAll();
    if (ind_clamp_cursor_ > 0u) ind_clamp_buf_.FlushAll();
    if (total_occ_qslots_ > 0u) {
        occ_readback_buf_.FlushCpuRange(
            static_cast<size_t>(cur_slot_) * kOccReadbackSlotBytes,
            static_cast<size_t>(total_occ_qslots_) * 16u);
    }
    if (ssbo_hash_job_count_[cur_slot_] > 0u) {
        ssbo_hash_buf_.FlushCpuRange(
            static_cast<size_t>(cur_slot_) * kSsboHashSlotBytes + kSsboHashJobsBase,
            static_cast<size_t>(ssbo_hash_job_count_[cur_slot_]) * sizeof(SsboHashJob));
    }

    const uint64_t t1 = platform::NowNs();
    (void)t_wjoin;

    if (mid_cpu_rb_emitted) {
        slot_occ_ready_at_mid_rb_[cur_slot_].store(
            occ_copied_at_mid_rb || total_occ_qslots_ == 0u, std::memory_order_release);
        cpu_rb_event_armed_[cur_slot_].store(true, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(true, std::memory_order_release);
    }

    {
        std::lock_guard<std::mutex> flk(fence_wait_mtx_[cur_slot_]);
        const uint64_t prev_g = fence_submit_gen_[cur_slot_].load(std::memory_order_relaxed);
        fence_submit_gen_[cur_slot_].store(prev_g + ((prev_g & 1ull) ? 2ull : 1ull), std::memory_order_release);
        ctx_->ResetFence(fence_);
    }
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore pres_sem = fg_decoupled ? fg_ready_sem : render_done_sems_[swap_idx % kMaxSwapImages];
    VkCommandBuffer submit_cbs[2] = {upload_cb_, primary_cb_};
    VkSubmitInfo si{};
    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    if (has_pending_upload_cb_) {
        si.commandBufferCount = 2;
        si.pCommandBuffers = submit_cbs;
        has_pending_upload_cb_ = false;
    } else {
        si.commandBufferCount = 1;
        si.pCommandBuffers = &primary_cb_;
    }
    if (fg_fused) {
        si.waitSemaphoreCount = (fg_fused_plan.acq_sem != VK_NULL_HANDLE) ? 1u : 0u;
        si.pWaitSemaphores = &fg_fused_plan.acq_sem;
        si.pWaitDstStageMask = &wait_stage;
        si.signalSemaphoreCount = (fg_fused_plan.pres_sem != VK_NULL_HANDLE) ? 1u : 0u;
        si.pSignalSemaphores = &fg_fused_plan.pres_sem;
    } else if (fg_decoupled) {
        si.signalSemaphoreCount = (fg_ready_sem != VK_NULL_HANDLE) ? 1u : 0u;
        si.pSignalSemaphores = &fg_ready_sem;
    } else if (use_wsi) {
        si.waitSemaphoreCount = 1;
        si.pWaitSemaphores = &img_avail_sem_;
        si.pWaitDstStageMask = &wait_stage;
        si.signalSemaphoreCount = 1;
        si.pSignalSemaphores = &pres_sem;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    if (dbg_state_ != nullptr) {
        const uint32_t tr_seq = dbg_state_->exp[7].load(std::memory_order_relaxed);
        const uint64_t next_seq = gpu_submit_seq_ + 1ull;
        if (tr_seq != 0u && next_seq >= tr_seq && next_seq <= static_cast<uint64_t>(tr_seq) + 12ull) {
            const size_t n_comp = computes ? computes->size() : 0u;
            platform::Log("gpu_sub_trace: seq=%llu frame=%llu passes=%u draws=%zu comps=%zu mid_rb=%u occ=%u ind_c=%u upl=%u",
                          static_cast<unsigned long long>(next_seq), static_cast<unsigned long long>(frame_seq),
                          num_passes, draws.size(), n_comp, mid_cpu_rb_emitted ? 1u : 0u,
                          total_occ_qslots_, ind_clamp_cursor_, si.commandBufferCount > 1u ? 1u : 0u);
            for (uint32_t tp = 0u; tp < num_passes && tp < 96u; ++tp) {
                const auto& pk = passes[tp];
                uint64_t vs0 = 0ull, fs0 = 0ull;
                uint32_t ind_n = 0u, mesh_n = 0u;
                for (uint32_t di = pk.first_draw; di < pk.first_draw + pk.draw_count && di < draws.size(); ++di) {
                    if (vs0 == 0ull) vs0 = draws[di].vs_gpu_va;
                    if (fs0 == 0ull) fs0 = draws[di].fs_gpu_va;
                    if (draw_res != nullptr && di < draw_res->size()) {
                        if ((*draw_res)[di].indirect_gpu_va != 0ull) ++ind_n;
                        if ((*draw_res)[di].is_mesh_draw) ++mesh_n;
                    }
                }
                platform::Log("gpu_sub_trace:  P[%u] %ux%u d=%u dOnly=%u ind=%u mesh=%u vs=0x%llx fs=0x%llx",
                              tp, pk.width, pk.height, pk.draw_count, pk.rt_count == 0u ? 1u : 0u,
                              ind_n, mesh_n, static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0));
            }
            if (computes) {
                for (size_t ci = 0u; ci < n_comp && ci < 96u; ++ci) {
                    const auto& c = (*computes)[ci];
                    platform::Log("gpu_sub_trace:  CS[%zu] va=0x%llx grid=(%u,%u,%u) ind=%u",
                                  ci, static_cast<unsigned long long>(c.code_va),
                                  c.grid[0], c.grid[1], c.grid[2], c.indirect_gpu_va != 0ull ? 1u : 0u);
                }
            }
        }
    }
#endif
    timeline::Set(frame_seq, timeline::SubmitBegin, platform::NowNs());
    cpu_trace::Span submission(cpu_trace::Work::Submit);
    ctx_->LockQueue();
    bool ok = (ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_) == VK_SUCCESS);
    ctx_->UnlockQueue();
    timeline::Set(frame_seq, timeline::SubmitEnd, platform::NowNs());
    submission.Finish();
    timeline::Set(frame_seq, timeline::SubmitOk, ok);
    if (ok) out.submit_serial = gpu_submit_seq_ + 1;
    fence_seq_[cur_slot_] = ok ? frame_seq : 0;
    fence_submit_serial_[cur_slot_] = ok ? gpu_submit_seq_ + 1 : 0;
    // Presentation may fail independently. A successful submit always owns its fence.
    __atomic_store_n(&fence_submitted_[cur_slot_], ok, __ATOMIC_RELEASE);
    if (ok) {
        fence_submit_gen_[cur_slot_].fetch_add(1ull, std::memory_order_release);
    } else if (mid_cpu_rb_emitted) {
        slot_occ_ready_at_mid_rb_[cur_slot_].store(false, std::memory_order_release);
        cpu_rb_event_armed_[cur_slot_].store(false, std::memory_order_release);
        slot_has_mid_frame_cpu_rb_[cur_slot_].store(false, std::memory_order_release);
    }
    if (!ok && use_wsi) {
        FlushPendingPresents();
        restore_unsubmitted_layouts();
        release_acquired_wsi_image();
    }
    uint64_t pace_wait_ns = 0;
    if (ok && use_wsi) {
        const uint64_t pace_tick = next_present_pace_tick_;
        const uint64_t pres_seq = next_present_seq_;
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        const bool async_pres =
            (!sync_wait && wsi_frames_presented_ >= 1u && present_pace_fn_ != nullptr);
        constexpr uint32_t kFgOverlaySlot = 2u; // Dedicated UiRenderer::kOverlaySlots[2]
        if (fg_fused) {
            if (EnqueueAsyncPresentFused(fg_fused_plan, pace_tick, pres_seq)) {
                out.present_ms = 0.0;
                ++wsi_frames_presented_;
                ++gpu_submit_seq_;
                platform::StallWatchdog::OnFramePresented();
            } else {
                uint64_t t_qp1 = 0;
                double pres_ms = 0.0;
                ok = framegen_->PresentFusedSlot0(fg_fused_plan, pres_seq, t_qp1, pres_ms);
                out.present_ms = pres_ms;
                if (ok) {
                    if (present_done_fn_ != nullptr) {
                        present_done_fn_(pres_seq, t_qp1, pres_ms, present_done_user_);
                    }
                    ++wsi_frames_presented_;
                    ++gpu_submit_seq_;
                    platform::StallWatchdog::OnFramePresented();
                }
            }
        } else if (fg_decoupled) {
            if (!blitted_to_wsi || fg_capture_slot == UINT32_MAX || fg_ready_sem == VK_NULL_HANDLE) {
                platform::Log("gpu_rec: fg_decoupled skipped present (capture failed, blitted=%d slot=%u)",
                              blitted_to_wsi ? 1 : 0, fg_capture_slot);
            } else if (EnqueueAsyncPresent(UINT32_MAX, fg_ready_sem, pace_tick, pres_seq,
                                    fg_capture_slot, kFgOverlaySlot, fg_dst_w, fg_dst_h)) {
                out.present_ms = 0.0;
                ++wsi_frames_presented_;
                ++gpu_submit_seq_;
                platform::StallWatchdog::OnFramePresented();
            } else {
                uint64_t t_qp1 = 0;
                double pres_ms = 0.0;
                ok = framegen_->PresentCapturedFrame(fg_capture_slot, fg_ready_sem, pres_seq,
                                                     perf_overlay_, kFgOverlaySlot,
                                                     fg_dst_w, fg_dst_h, t_qp1, pres_ms);
                out.present_ms = pres_ms;
                if (ok) {
                    if (present_done_fn_ != nullptr) {
                        present_done_fn_(pres_seq, t_qp1, pres_ms, present_done_user_);
                    }
                    ++wsi_frames_presented_;
                    ++gpu_submit_seq_;
                    platform::StallWatchdog::OnFramePresented();
                }
            }
        } else if (async_pres && EnqueueAsyncPresent(swap_idx, pres_sem, pace_tick, pres_seq)) {
            out.present_ms = 0.0;
            ++wsi_frames_presented_;
            ++gpu_submit_seq_;
            platform::StallWatchdog::OnFramePresented();
        } else {
            FlushPendingPresents();
            if (present_pace_fn_ != nullptr && pace_tick != 0) {
                const uint64_t t_pw0 = platform::NowNs();
                present_pace_fn_(pace_tick, present_pace_user_);
                pace_wait_ns = platform::NowNs() - t_pw0;
            }
            if (framegen_ != nullptr && framegen_->IsEnabled()) {
                framegen_->CancelPendingFollowups(false);
            }
            const uint64_t t_qp0 = platform::NowNs();
            VkPresentInfoKHR pi{};
            pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
            pi.waitSemaphoreCount = 1;
            pi.pWaitSemaphores = &pres_sem;
            pi.swapchainCount = 1;
            pi.pSwapchains = &ctx_->swapchain;
            pi.pImageIndices = &swap_idx;
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
            // The first QueuePresent spawns the driver flip thread, which
            // inherits our affinity. Preserve the actual caller (renderer
            // or synchronous fallback) even if the first present fails.
            uint64_t caller_mask = 0;
            if (wsi_frames_presented_ == 0) {
                if (scePthreadGetaffinity(pthread_self(), &caller_mask) != 0 || !caller_mask) {
                    caller_mask = 0;
                    platform::Log("gpu_rec: first present could not read caller affinity");
                } else {
                    scePthreadSetaffinity(pthread_self(), 1ull << 5);
                }
                scePthreadSetprio(pthread_self(), 350);
            }
#endif
            ctx_->LockQueue();
            platform::ExpectFlip(pres_seq, swap_idx);
            const VkResult queued = ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi);
            ctx_->UnlockQueue();
            ok = queued == VK_SUCCESS || queued == VK_SUBOPTIMAL_KHR;
            if (!ok) platform::CancelFlip(pres_seq, swap_idx);
            timeline::Set(frame_seq, timeline::PresentOk, ok);
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
            if (wsi_frames_presented_ == 0) {
                if (caller_mask) scePthreadSetaffinity(pthread_self(), caller_mask);
                scePthreadSetprio(pthread_self(), 384);
                uint64_t actual_mask = 0;
                scePthreadGetaffinity(pthread_self(), &actual_mask);
                platform::Log("gpu_rec: first present affinity before=%llx after=%llx",
                              static_cast<unsigned long long>(caller_mask),
                              static_cast<unsigned long long>(actual_mask));
            }
#endif
            const uint64_t t_qp1 = platform::NowNs();
            out.present_ms = static_cast<double>(t_qp1 - t_qp0) / 1e6;
            if (ok) {
                if (present_done_fn_ != nullptr) {
                    present_done_fn_(pres_seq, t_qp1, out.present_ms, present_done_user_);
                }
                ++wsi_frames_presented_;
                ++gpu_submit_seq_;
                platform::StallWatchdog::OnFramePresented();
            }
        }
    } else if (ok) {
        next_present_pace_tick_ = 0;
        next_present_seq_ = 0;
        ++gpu_submit_seq_;
        if (present_wsi || !ctx_->has_swapchain) {
            ++wsi_frames_presented_;
            platform::StallWatchdog::OnFramePresented();
        }
    }
#if !defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_PUBLIC_BUILD)
    if (native_copy) FinishNativeBurst(ok, frame_seq);
#endif
    if (sync_wait && fence_submitted_[cur_slot_]) {
        CompleteSlotFence(cur_slot_);
        if (ind_clamp_buf_.MappedBase() != nullptr) {
            const auto* st_w = reinterpret_cast<const uint32_t*>(
                ind_clamp_buf_.MappedBase() + static_cast<size_t>(cur_slot_) * kIndClampSlotBytes);
            last_ind_clamped_count_ = st_w[0] + st_w[1];
        }
    }
    const uint64_t t2 = platform::NowNs();

    if (ok && do_pixel_verify) {
        if (live_pass_image_va != 0 && dbg_state_) {
            std::vector<uint8_t> blob;
            if (pass_image_hdr[0] != 0u) {
                const size_t nbytes = static_cast<size_t>(pass_image_hdr[1]) * pass_image_hdr[2] *
                                      VkFormatTexelBpp(static_cast<VkFormat>(pass_image_hdr[3]));
                blob.resize(sizeof(pass_image_hdr) + nbytes);
                std::memcpy(blob.data(), pass_image_hdr, sizeof(pass_image_hdr));
                std::memcpy(blob.data() + sizeof(pass_image_hdr), readback_buf_.MappedBase(), nbytes);
            }
            dbg_state_->DeliverPassImage(std::move(blob));
        }
        if (frame_probes_) {
            frame_probes_->clear();
            frame_probes_->reserve(full_scans.size());
            for (const auto& sc : full_scans) {
                MframeProbe probe{sc.surface_va, sc.index, sc.sub_idx, static_cast<uint32_t>(sc.fmt),
                                  sc.w, sc.h, static_cast<uint32_t>(sc.is_compute)};
                const uint32_t bytes = std::min<uint32_t>(VkFormatTexelBpp(sc.fmt), 16u);
                for (uint32_t i = 0; i < 16; ++i) {
                    std::memcpy(probe.samples[i], readback_buf_.MappedBase() + sc.buf_off + i * 16, bytes);
                }
                frame_probes_->push_back(probe);
            }
        }
        if (do_full_scan && (!frame_probes_ || force_pass_dump_) && !full_scans.empty()) {
            auto f16_to_f32_s = [](uint16_t h) -> float {
                const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits = 0;
                if (exp == 0u) {
                    if (mant == 0u) bits = sign;
                    else {
                        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                        return sign ? -v : v;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto uf11_to_f32 = [](uint32_t v, bool* is_nan, bool* is_inf) -> float {
                const uint32_t exp = (v >> 6) & 0x1Fu;
                const uint32_t mant = v & 0x3Fu;
                if (exp == 31u) {
                    if (mant != 0u) *is_nan = true;
                    else *is_inf = true;
                    return mant != 0u ? (0.0f / 0.0f) : (1.0f / 0.0f);
                }
                if (exp == 0u) return static_cast<float>(mant) * (1.0f / 1048576.0f);
                const uint32_t bits = ((exp + 112u) << 23) | (mant << 17);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto uf10_to_f32 = [](uint32_t v, bool* is_nan, bool* is_inf) -> float {
                const uint32_t exp = (v >> 5) & 0x1Fu;
                const uint32_t mant = v & 0x1Fu;
                if (exp == 31u) {
                    if (mant != 0u) *is_nan = true;
                    else *is_inf = true;
                    return mant != 0u ? (0.0f / 0.0f) : (1.0f / 0.0f);
                }
                if (exp == 0u) return static_cast<float>(mant) * (1.0f / 524288.0f);
                const uint32_t bits = ((exp + 112u) << 23) | (mant << 18);
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            auto decode_px = [&](VkFormat fmt, const uint8_t* p, float out[4], bool* nan_hit, bool* inf_hit) {
                out[0] = out[1] = out[2] = out[3] = 0.0f;
                *nan_hit = false; *inf_hit = false;
                auto chk_f32 = [&](float v) {
                    uint32_t u = 0; std::memcpy(&u, &v, 4);
                    if ((u & 0x7F800000u) == 0x7F800000u) {
                        if ((u & 0x007FFFFFu) != 0u) *nan_hit = true;
                        else *inf_hit = true;
                    }
                };
                switch (fmt) {
                case VK_FORMAT_R32_UINT: {
                    uint32_t w = 0;
                    std::memcpy(&w, p, sizeof(w));
                    out[0] = static_cast<float>(w);
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: {
                    uint32_t w = 0;
                    std::memcpy(&w, p, sizeof(w));
                    const float scale = std::ldexp(1.0f, static_cast<int>(w >> 27) - 24);
                    for (int i = 0; i < 3; ++i) out[i] = static_cast<float>((w >> (9 * i)) & 511u) * scale;
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_B10G11R11_UFLOAT_PACK32: {
                    uint32_t w = 0; std::memcpy(&w, p, 4);
                    out[0] = uf11_to_f32(w & 0x7FFu, nan_hit, inf_hit);
                    out[1] = uf11_to_f32((w >> 11) & 0x7FFu, nan_hit, inf_hit);
                    out[2] = uf10_to_f32((w >> 22) & 0x3FFu, nan_hit, inf_hit);
                    out[3] = 1.0f;
                    break;
                }
                case VK_FORMAT_R16G16B16A16_SFLOAT: {
                    uint16_t h[4]{}; std::memcpy(h, p, 8);
                    for (int c = 0; c < 4; ++c) { out[c] = f16_to_f32_s(h[c]); chk_f32(out[c]); }
                    break;
                }
                case VK_FORMAT_R16G16_SFLOAT: {
                    uint16_t h[2]{}; std::memcpy(h, p, 4);
                    out[0] = f16_to_f32_s(h[0]); chk_f32(out[0]);
                    out[1] = f16_to_f32_s(h[1]); chk_f32(out[1]);
                    break;
                }
                case VK_FORMAT_R16_SFLOAT: {
                    uint16_t h = 0; std::memcpy(&h, p, 2);
                    out[0] = f16_to_f32_s(h); chk_f32(out[0]);
                    break;
                }
                case VK_FORMAT_R16_UNORM: {
                    uint16_t u16 = 0; std::memcpy(&u16, p, 2);
                    out[0] = static_cast<float>(u16) / 65535.0f;
                    break;
                }
                case VK_FORMAT_R32G32B32A32_SFLOAT: {
                    std::memcpy(out, p, 16);
                    for (int c = 0; c < 4; ++c) chk_f32(out[c]);
                    break;
                }
                case VK_FORMAT_R32G32_SFLOAT: {
                    std::memcpy(out, p, 8);
                    chk_f32(out[0]); chk_f32(out[1]);
                    break;
                }
                case VK_FORMAT_R32_SFLOAT: {
                    std::memcpy(out, p, 4);
                    chk_f32(out[0]);
                    break;
                }
                case VK_FORMAT_R8G8B8A8_UNORM:
                case VK_FORMAT_R8G8B8A8_SRGB:
                case VK_FORMAT_B8G8R8A8_UNORM:
                case VK_FORMAT_B8G8R8A8_SRGB:
                    out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f;
                    out[2] = p[2] / 255.0f; out[3] = p[3] / 255.0f;
                    break;
                case VK_FORMAT_R8_UNORM:
                    out[0] = p[0] / 255.0f;
                    break;
                case VK_FORMAT_A2B10G10R10_UNORM_PACK32: {
                    uint32_t w = 0; std::memcpy(&w, p, 4);
                    out[0] = (w & 0x3FFu) / 1023.0f;
                    out[1] = ((w >> 10) & 0x3FFu) / 1023.0f;
                    out[2] = ((w >> 20) & 0x3FFu) / 1023.0f;
                    out[3] = ((w >> 30) & 3u) / 3.0f;
                    break;
                }
                default:
                    out[0] = p[0] / 255.0f; out[1] = p[1] / 255.0f;
                    out[2] = p[2] / 255.0f; out[3] = p[3] / 255.0f;
                    break;
                }
            };
            const uint8_t* rb = readback_buf_.MappedBase();
#ifndef MARIACHII_PUBLIC_BUILD
            for (const auto& cr : pass_crops) {
                char cpath[128];
                std::snprintf(cpath, sizeof(cpath), "/data/mariachii/crop_f%llu_p%u.ppm",
                              static_cast<unsigned long long>(wsi_frames_presented_), cr.pass_idx);
                FILE* cf = std::fopen(cpath, "wb");
                if (cf) {
                    std::fprintf(cf, "P6\n%u %u\n255\n", cr.w, cr.h);
                    std::vector<uint8_t> row(cr.w * 3u);
                    const uint8_t* base = rb + cr.buf_off;
                    for (uint32_t y = 0; y < cr.h; ++y) {
                        for (uint32_t x = 0; x < cr.w; ++x) {
                            float px[4]{};
                            bool n = false, inf = false;
                            decode_px(cr.fmt, base + (y * cr.w + x) * 4u, px, &n, &inf);
                            for (int c = 0; c < 3; ++c) {
                                float v = (n || inf) ? 1.0f : px[c];
                                if (v < 0.0f) v = 0.0f;
                                if (cr.surface_va == 0x8110901000ull) v = v / (1.0f + v); // Reinhard for HDR
                                v = std::sqrt(v > 1.0f ? 1.0f : v);
                                row[x * 3u + c] = static_cast<uint8_t>(v * 255.0f + 0.5f);
                            }
                        }
                        std::fwrite(row.data(), 1, row.size(), cf);
                    }
                    std::fclose(cf);
                    platform::Log("gpu_scan: saved %s (va=0x%llx)", cpath, static_cast<unsigned long long>(cr.surface_va));
                }
            }
#endif
            uint32_t nan_producers = 0, inf_producers = 0, detail_logged = 0;
            platform::Log("gpu_scan: === FULL FRAME SCAN f%llu (%zu records, %u passes, %zu computes, %zu gpu_copies, %u copies_exec) ===",
                          static_cast<unsigned long long>(wsi_frames_presented_), full_scans.size(),
                          num_passes, computes ? computes->size() : 0u,
                          gpu_copies ? gpu_copies->size() : 0u, gpu_copies_exec_frame);
            for (uint32_t rs = 0; rs < rt_pool_active_; ++rs) {
                const auto& sl = rt_pool_[rs];
                if (sl.rt_va == 0x8110901000ull || sl.rt_va == 0x8111802000ull || sl.rt_va == 0x811e4ff000ull ||
                    sl.rt_va == 0x811e04d000ull || sl.rt_va == 0x811d7dc000ull || sl.rt_va == 0x811e2a6000ull ||
                    sl.rt_va == 0x81109f2000ull || sl.rt_va == 0x810fa00000ull) {
                    platform::Log("gpu_scan:   RT_POOL[%u] va=0x%llx %ux%u fmt=%d img=0x%llx view=0x%llx lay=%d used=%d last=%llu",
                                  rs, static_cast<unsigned long long>(sl.rt_va), sl.width, sl.height,
                                  static_cast<int>(sl.vk_fmt),
                                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sl.image)),
                                  static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(sl.view)),
                                  static_cast<int>(sl.layout), sl.used_this_frame ? 1 : 0,
                                  static_cast<unsigned long long>(sl.last_used_frame));
                }
            }
            // Log compute SSBO writers and any CBUF <-> GPU-written SSBO address overlaps
            if (computes) {
                uint32_t wr_logged = 0;
                for (size_t ci = 0; ci < computes->size() && wr_logged < 200u; ++ci) {
                    const auto& c = (*computes)[ci];
                    const auto* cp = pipe_cache_.FindById(c.pipeline_id);
                    if (!cp) continue;
                    const bool key_cs = (c.code_va == 0x14748fb00ull || c.code_va == 0x147453000ull || c.code_va == 0x14748d100ull);
                    for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                        const auto& b = cp->bindings[bi];
                        if ((b.type == 1u && (b.is_written || key_cs) && c.bound_ssbo_va[bi] != 0) ||
                            (key_cs && b.type == 2u && c.bound_tex[bi] != nullptr)) {
                            uint64_t ssbo_gva = 0;
                            uint64_t ssbo_off = 0;
                            if (b.type == 1u) {
                                const uint64_t bva = c.bound_ssbo_va[bi];
                                for (const auto& se : ssbo_entries_) {
                                    if (se.host_va[0] != 0ull && bva >= se.host_va[0] && bva < se.host_va[0] + se.size) {
                                        ssbo_gva = se.guest_va;
                                        ssbo_off = bva - se.host_va[0];
                                        break;
                                    }
                                    if (se.host_va[1] != 0ull && bva >= se.host_va[1] && bva < se.host_va[1] + se.size) {
                                        ssbo_gva = se.guest_va;
                                        ssbo_off = bva - se.host_va[1];
                                        break;
                                    }
                                }
                            }
                            const auto* t = (b.type == 2u) ? static_cast<const CachedTexture*>(c.bound_tex[bi]) : nullptr;
                            uint64_t t0_gva = t ? t->gpu_va : 0ull;
                            if (t0_gva == 0) {
                                for (size_t tj = 0; tj < cp->bindings.size() && tj < 48u; ++tj) {
                                    if (cp->bindings[tj].type == 2u && c.bound_tex[tj]) {
                                        t0_gva = static_cast<const CachedTexture*>(c.bound_tex[tj])->gpu_va;
                                        break;
                                    }
                                }
                            }
                            platform::Log("gpu_scan:   CS_WR[%zu] cs=0x%llx grid=%ux%ux%u before_p=%u bi=%zu t=%u wr=%d gva=0x%llx+0x%llx hva=0x%llx sz=%u tex0=0x%llx",
                                          ci, static_cast<unsigned long long>(c.code_va),
                                          c.grid[0], c.grid[1], c.grid[2], c.before_pass_index, bi, b.type,
                                          b.is_written ? 1 : 0, static_cast<unsigned long long>(ssbo_gva),
                                          static_cast<unsigned long long>(ssbo_off),
                                          static_cast<unsigned long long>(c.bound_ssbo_va[bi]),
                                          c.bound_ssbo_sz[bi], static_cast<unsigned long long>(t0_gva));
                            ++wr_logged;
                        }
                    }
                }
            }
            // Dump post-GPU contents of SSBO1 (SH light probes) and key CS_WR[4] (0x14748fb00) inputs/UBO
            if (computes) {
                for (size_t ci = 0; ci < computes->size(); ++ci) {
                    const auto& c = (*computes)[ci];
                    if (c.code_va != 0x14748fb00ull) continue;
                    for (uint32_t sl = 0; sl < 8u; ++sl) {
                        if (c.cbuf_gpu_va[sl] == 0 && c.guest_cbuf_va[sl] == 0) continue;
                        const uint8_t* ptr = nullptr;
                        if (c.cbuf_gpu_va[sl] >= ubo_ring_.GpuBase() &&
                            c.cbuf_gpu_va[sl] + 32u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                            ptr = ubo_ring_.MappedBase() + (c.cbuf_gpu_va[sl] - ubo_ring_.GpuBase());
                        } else if (c.cbuf_gpu_va[sl] >= ssbo_pool_.GpuBase() &&
                                   c.cbuf_gpu_va[sl] + 32u <= ssbo_pool_.GpuBase() + ssbo_pool_.Capacity()) {
                            ptr = ssbo_pool_.MappedBase() + (c.cbuf_gpu_va[sl] - ssbo_pool_.GpuBase());
                        }
                        if (ptr) {
                            const uint32_t* up = reinterpret_cast<const uint32_t*>(ptr);
                            const float* fp = reinterpret_cast<const float*>(up);
                            uint32_t c_unz = 0;
                            const uint32_t c_nw = (c.cbuf_size[sl] / 4u < 16384u) ? (c.cbuf_size[sl] / 4u) : 16384u;
                            for (uint32_t k = 0; k < c_nw; ++k) if (up[k] != 0u) ++c_unz;
                            platform::Log("gpu_scan:   SH_CS[%zu] cb%u(gva=0x%llx,sz=%u,unz=%u/%u) u[0..7]=%08x %08x %08x %08x | %08x %08x %08x %08x f=(%.2f,%.2f,%.2f,%.2f)",
                                          ci, sl, static_cast<unsigned long long>(c.guest_cbuf_va[sl]), c.cbuf_size[sl],
                                          c_unz, c_nw,
                                          up[0], up[1], up[2], up[3], up[4], up[5], up[6], up[7],
                                          fp[0], fp[1], fp[2], fp[3]);
                            if (sl == 3u && c_nw >= 32u) {
                                platform::Log("gpu_scan:   SH_CS[%zu] cb3 u[16..27]=%08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              ci, up[16], up[17], up[18], up[19], up[20], up[21], up[22], up[23],
                                              up[24], up[25], up[26], up[27]);
                            }
                            if (sl == 0u && c_nw >= 32u) {
                                platform::Log("gpu_scan:   SH_CS[%zu] cb0 u[16..31]=%08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              ci, up[16], up[17], up[18], up[19], up[20], up[21], up[22], up[23],
                                              up[24], up[25], up[26], up[27], up[28], up[29], up[30], up[31]);
                            }
                        }
                    }
                    break;
                }
            }
            for (const auto& se : ssbo_entries_) {
                if (se.size == 131072u || se.guest_va == 0x12f2210000ull || se.guest_va == 0x13723ce000ull ||
                    se.guest_va == 0x12f2272000ull || se.guest_va == 0x12f2264000ull ||
                    se.guest_va == 0x137b8c0e80ull || se.guest_va == 0x137b8c0ec0ull ||
                    se.guest_va == 0x137b8dcf00ull || se.guest_va == 0x13809ba240ull ||
                    se.guest_va == 0x12f0ef0000ull || se.guest_va == 0x12f0ef5000ull) {
                    const uint32_t s = se.gpu_written ? 0u : ((se.host_va[se.active_slot] != 0) ? se.active_slot : 0u);
                    if (se.host_va[s] != 0 && se.host_off[s] + se.size <= ssbo_pool_.Capacity()) {
                        const float* fp = reinterpret_cast<const float*>(ssbo_pool_.MappedBase() + se.host_off[s]);
                        const uint32_t* up = reinterpret_cast<const uint32_t*>(fp);
                        const uint32_t nf = se.size / 4u;
                        uint32_t nz = 0, unz = 0;
                        float mn = 1e30f, mx = -1e30f;
                        for (uint32_t k = 0; k < nf; ++k) {
                            if (up[k] != 0u) ++unz;
                            const float v = fp[k];
                            if (v != 0.0f && std::isfinite(v) && std::fabs(v) < 1e6f) {
                                ++nz;
                                if (v < mn) mn = v;
                                if (v > mx) mx = v;
                            }
                        }
                        platform::Log("gpu_scan:   SSBO_DUMP gva=0x%llx hva=0x%llx sz=%u wr=%d nz=%u unz=%u/%u min=%.4f max=%.4f f[0..7]=(%.3f,%.3f,%.3f,%.3f | %.3f,%.3f,%.3f,%.3f)",
                                      static_cast<unsigned long long>(se.guest_va),
                                      static_cast<unsigned long long>(se.host_va[s]), se.size,
                                      se.gpu_written ? 1 : 0, nz, unz, nf,
                                      nz ? mn : 0.0f, nz ? mx : 0.0f,
                                      fp[0], fp[1], fp[2], fp[3], fp[4], fp[5], fp[6], fp[7]);
                    }
                }
            }
            if (draw_res) {
                struct OvlKey { uint64_t cb_gva; uint32_t st; uint32_t sl; };
                std::vector<OvlKey> seen_ovl;
                for (uint32_t p = 0; p < num_passes && seen_ovl.size() < 48u; ++p) {
                    const auto& pb = passes[p];
                    for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size() && seen_ovl.size() < 48u; ++dd) {
                        const uint32_t di = pb.first_draw + dd;
                        const auto& dr = (*draw_res)[di];
                        const uint32_t st_end_ovl = dr.tess ? 5u : 3u;
                        for (uint32_t st = 0; st < st_end_ovl; ++st) {
                            uint32_t m = dr.GuestCbufMask(st);
                            while (m != 0) {
                                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                                m &= m - 1u;
                                const uint64_t cg = dr.GuestCbufVa(st, sl);
                                const uint32_t raw_sz = dr.CbufSize(st, sl);
                                const uint64_t csz = raw_sz ? raw_sz : 256u;
                                if (cg < 0x100000ull) continue;
                                for (const auto& se : ssbo_entries_) {
                                    if (!se.gpu_written) continue;
                                    if (cg < se.guest_va + se.size && cg + csz > se.guest_va) {
                                        bool dup = false;
                                        for (const auto& ok : seen_ovl) {
                                            if (ok.cb_gva == cg && ok.st == st && ok.sl == sl) { dup = true; break; }
                                        }
                                        if (!dup) {
                                            seen_ovl.push_back({cg, st, sl});
                                            platform::Log("gpu_scan:   CB_SSBO_OVL p[%u] d[%u] fs=0x%llx st=%u cb=%u cb_gva=0x%llx(sz=%llu) <-> ssbo=0x%llx(sz=%u)",
                                                          p, dd, static_cast<unsigned long long>(draws[di].fs_gpu_va),
                                                          st, sl, static_cast<unsigned long long>(cg),
                                                          static_cast<unsigned long long>(csz),
                                                          static_cast<unsigned long long>(se.guest_va), se.size);
                                        }
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (const auto& sc : full_scans) {
                uint32_t nan_c = 0, inf_c = 0, neg_c = 0;
                float min_v = 1e30f, max_v = -1e30f;
                float sample0[4]{}, sample1[4]{}, sample2[4]{}, sample3[4]{};
                for (uint32_t k = 0; k < sc.n_samples; ++k) {
                    float px[4]{};
                    bool is_n = false, is_i = false;
                    decode_px(sc.fmt, rb + sc.buf_off + k * 16u, px, &is_n, &is_i);
                    if (is_n) ++nan_c;
                    if (is_i) ++inf_c;
                    if (!is_n && !is_i) {
                        for (int c = 0; c < 3; ++c) {
                            if (px[c] < -0.001f) ++neg_c;
                            if (px[c] < min_v) min_v = px[c];
                            if (px[c] > max_v) max_v = px[c];
                        }
                    }
                    if (k == 0u) std::memcpy(sample0, px, 16);
                    if (k == 5u) std::memcpy(sample1, px, 16);
                    if (k == 10u) std::memcpy(sample2, px, 16);
                    if (k == 15u) std::memcpy(sample3, px, 16);
                }
                if (nan_c > 0) ++nan_producers;
                if (inf_c > 0) ++inf_producers;
                const bool is_interesting_va =
                    (!sc.is_compute && (sc.sub_idx == 0u || (sc.index >= 40u && sc.index < num_passes))) ||
                    (sc.is_compute && sc.shader0_va == 0x1475ff400ull) ||
                    (sc.surface_va == 0x8110901000ull || sc.surface_va == 0x8114e0a000ull ||
                     sc.surface_va == 0x8105c4a200ull || sc.surface_va == 0x8111802000ull ||
                     sc.surface_va == 0x811e4ff000ull || sc.surface_va == 0x811e04d000ull);
                if (nan_c > 0 || inf_c > 0 || max_v > 100.0f || is_interesting_va) {
                    platform::Log("gpu_scan: %s[%u:%u] slot=%d img=0x%llx va=0x%llx fmt=%d %ux%ux%u sh=(0x%llx,0x%llx) nan=%u inf=%u neg=%u min=%.3f max=%.3f top=(%.3f,%.3f,%.3f) r1=(%.3f,%.3f,%.3f) mid=(%.3f,%.3f,%.3f,%.3f) bot=(%.3f,%.3f,%.3f,%.3f)",
                                  sc.is_compute ? "CS" : "PASS", sc.index, sc.sub_idx, sc.pool_slot,
                                  static_cast<unsigned long long>(sc.vk_img),
                                  static_cast<unsigned long long>(sc.surface_va), static_cast<int>(sc.fmt),
                                  sc.w, sc.h, sc.d,
                                  static_cast<unsigned long long>(sc.shader0_va),
                                  static_cast<unsigned long long>(sc.shader1_va),
                                  nan_c, inf_c, neg_c, min_v < 1e29f ? min_v : 0.0f, max_v > -1e29f ? max_v : 0.0f,
                                  sample0[0], sample0[1], sample0[2],
                                  sample1[0], sample1[1], sample1[2],
                                  sample2[0], sample2[1], sample2[2], sample2[3],
                                  sample3[0], sample3[1], sample3[2], sample3[3]);
                    // Dump bound inputs for NaN/Inf/fog producers, G-buffer/lighting passes, and post-process passes
                    const bool is_post_pass = (!sc.is_compute && sc.sub_idx == 0u && sc.index + 8u >= num_passes);
                    const bool is_gbuf_or_light = (!sc.is_compute && sc.sub_idx == 0u && sc.index < num_passes &&
                                                   (passes[sc.index].rt_count >= 3u ||
                                                    passes[sc.index].draw_count >= 100u ||
                                                    sc.surface_va == 0x8171190000ull ||
                                                    sc.surface_va == 0x8110901000ull ||
                                                    sc.surface_va == 0x81171f6000ull ||
                                                    sc.surface_va == 0x81176c1000ull ||
                                                    sc.surface_va == 0x811844e000ull ||
                                                    sc.surface_va == 0x8111802000ull ||
                                                    sc.surface_va == 0x811e4ff000ull ||
                                                    sc.surface_va == 0x811d7dc000ull ||
                                                    sc.surface_va == 0x811e04d000ull ||
                                                    sc.surface_va == 0x811e2a6000ull ||
                                                    sc.surface_va == 0x81109f2000ull ||
                                                    sc.surface_va == 0x810fa00000ull ||
                                                    sc.surface_va == 0x137a561000ull ||
                                                    sc.surface_va == 0x810f6cd000ull ||
                                                    sc.surface_va == 0x8112d17000ull));
                    bool env_dump_pass = false;
#if !defined(__PROSPERO__)
                    if (const char* ep = std::getenv("MARIACHII_PASS_DUMP_PASS"); ep && ep[0] != '\0') {
                        const uint32_t want = static_cast<uint32_t>(std::strtoul(ep, nullptr, 0));
                        if (!sc.is_compute && sc.index == want) env_dump_pass = true;
                    }
#endif
                    if ((env_dump_pass || nan_c > 0 || inf_c > 0 || sc.surface_va == 0x8114e0a000ull ||
                         sc.surface_va == 0x8105c4a200ull || is_post_pass || is_gbuf_or_light) &&
                        (env_dump_pass || detail_logged < 96u)) {
                        ++detail_logged;
                        if (sc.is_compute && computes && sc.index < computes->size()) {
                            const auto& c = (*computes)[sc.index];
                            const auto* cp = pipe_cache_.FindById(c.pipeline_id);
                            if (cp) {
                                platform::Log("gpu_scan:   CS[%u] grid=%ux%ux%u blk=%ux%ux%u before_pass=%u nb=%zu",
                                              sc.index, c.grid[0], c.grid[1], c.grid[2],
                                              c.block[0], c.block[1], c.block[2], c.before_pass_index, cp->bindings.size());
                                for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                    const auto& b = cp->bindings[bi];
                                    const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                                    platform::Log("gpu_scan:     b[%zu] t=%u cb=%u off=0x%x imgf=%u tex=0x%llx(%ux%u,vk=0x%llx,fb=%d,rt=%d,vol=%d) ssbo=0x%llx(%u)",
                                                  bi, b.type, b.cbuf_index, b.cbuf_offset, b.img_format,
                                                  t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                  t ? t->width : 0u, t ? t->height : 0u,
                                                  t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                  (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                  static_cast<int>(c.bound_rt_slot[bi]),
                                                  static_cast<int>(c.bound_vol_slot[bi]),
                                                  static_cast<unsigned long long>(c.bound_ssbo_va[bi]),
                                                  c.bound_ssbo_sz[bi]);
                                }
                                if (c.code_va == 0x1475ff400ull && sc.sub_idx == 9u) {
                                    for (uint32_t sl : {3u, 4u}) {
                                        if (c.cbuf_gpu_va[sl] >= ubo_ring_.GpuBase() &&
                                            c.cbuf_gpu_va[sl] + 128u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                            const float* fp = reinterpret_cast<const float*>(
                                                ubo_ring_.MappedBase() + (c.cbuf_gpu_va[sl] - ubo_ring_.GpuBase()));
                                            const uint32_t* up = reinterpret_cast<const uint32_t*>(fp);
                                            for (uint32_t fi = 0; fi < 32u && (fi * 4u + 16u) <= c.cbuf_size[sl]; fi += 4u) {
                                                platform::Log("gpu_scan:     CS[%u] cb%u[+0x%02x]=(%.4f, %.4f, %.4f, %.4f) hex=(%08x,%08x,%08x,%08x)",
                                                              sc.index, sl, fi * 4u, fp[fi], fp[fi + 1], fp[fi + 2], fp[fi + 3],
                                                              up[fi], up[fi + 1], up[fi + 2], up[fi + 3]);
                                            }
                                        }
                                    }
                                }
                            }
                        } else if (!sc.is_compute && sc.index < num_passes) {
                            const auto& pb = passes[sc.index];
                            platform::Log("gpu_scan:   PASS[%u] draws=%u clr=%d(%.2f,%.2f,%.2f,%.2f) dclr=%d sclr=%d(%u) self=%d rt_cnt=%u rt_d=%u rt_vol=%d rt_fmt0=0x%02x zeta=0x%llx",
                                          sc.index, pb.draw_count, pb.clear_on_load ? 1 : 0,
                                          pb.clear_color[0], pb.clear_color[1], pb.clear_color[2], pb.clear_color[3],
                                          pb.clear_depth_on_load ? 1 : 0, pb.clear_stencil_on_load ? 1 : 0,
                                          pb.clear_stencil,
                                          (pb.self_sample_rt || pb.self_sample_rt_mask != 0u) ? 1 : 0,
                                          pb.rt_count, pb.rt_depth, pb.rt_is_volume ? 1 : 0, pb.rt_fmts[0],
                                          static_cast<unsigned long long>(pb.zeta_va));
                            const uint32_t max_d = pb.draw_count < 4u ? pb.draw_count : 4u;
                            for (uint32_t dd = 0; dd < max_d && (pb.first_draw + dd) < draws.size(); ++dd) {
                                const uint32_t di = pb.first_draw + dd;
                                const auto& d = draws[di];
                                const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                const DrawResources* dr = (draw_res && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                                const DrawRenderState* dst = dr ? &dr->State() : nullptr;
                                platform::Log("gpu_scan:     draw[%u] vs=0x%llx fs=0x%llx flg=0x%x blend0=0x%x cmask=0x%x st=0x%x sref=%u/%u scmp=%02x/%02x swr=%02x/%02x verts=%u nb=%zu vp=(%.0f,%.0f,%.0f,%.0f,%d) sc=(%d,%d,%u,%u,%d)",
                                              dd, static_cast<unsigned long long>(d.vs_gpu_va),
                                              static_cast<unsigned long long>(d.fs_gpu_va),
                                              d.draw_flags, dst ? dst->rt_blend[0] : 0u, dst ? dst->color_mask_packed : 0u,
                                              dst ? dst->stencil_state : 0u,
                                              dst ? dst->stencil_front_ref : 0u, dst ? dst->stencil_back_ref : 0u,
                                              dst ? dst->stencil_front_cmp_mask : 0u, dst ? dst->stencil_back_cmp_mask : 0u,
                                              dst ? dst->stencil_front_write_mask : 0u, dst ? dst->stencil_back_write_mask : 0u,
                                              d.vertex_count, cp ? cp->bindings.size() : 0u,
                                              dst ? dst->vp_x : 0.0f, dst ? dst->vp_y : 0.0f,
                                              dst ? dst->vp_w : 0.0f, dst ? dst->vp_h : 0.0f,
                                              (dst && dst->has_viewport) ? 1 : 0,
                                              dst ? dst->sc_x : 0, dst ? dst->sc_y : 0,
                                              dst ? dst->sc_w : 0u, dst ? dst->sc_h : 0u,
                                              (dst && dst->has_scissor) ? 1 : 0);
                                if (cp && dr && (dd == 0u || d.fs_gpu_va == 0x14a521900ull || sc.surface_va == 0x811e4ff000ull || sc.surface_va == 0x811d7dc000ull)) {
                                    for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                        const auto& b = cp->bindings[bi];
                                        if (b.type == 0u) {
                                            if ((dd == 0u && (d.fs_gpu_va == 0x14741a200ull || d.fs_gpu_va == 0x14739d400ull ||
                                                              d.fs_gpu_va == 0x1473a7c00ull || d.fs_gpu_va == 0x147431900ull ||
                                                              d.fs_gpu_va == 0x147465300ull)) ||
                                                (d.fs_gpu_va == 0x14a521900ull)) {
                                                const uint32_t st_idx = shader::StageMaskToCbufStage(b.stage_mask);
                                                const uint64_t uva = (b.cbuf_index < 18u) ? dr->CbufGpuVa(st_idx, b.cbuf_index) : 0ull;
                                                const uint64_t gva = (b.cbuf_index < 18u) ? dr->GuestCbufVa(st_idx, b.cbuf_index) : 0ull;
                                                const uint32_t usz = (b.cbuf_index < 18u) ? dr->CbufSize(st_idx, b.cbuf_index) : 0u;
                                                if (uva >= ubo_ring_.GpuBase() && uva + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                                    const float* fp = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva - ubo_ring_.GpuBase()));
                                                    platform::Log("gpu_scan:       b[%zu] UBO_HDR st=%u cb=%u gva=0x%llx sz=%u",
                                                                  bi, st_idx, b.cbuf_index, static_cast<unsigned long long>(gva), usz);
                                                    const bool dump_c9 = (d.fs_gpu_va == 0x14a521900ull && st_idx == 1u && b.cbuf_index == 9u);
                                                    const uint32_t nfloats = (usz / 4u < 48u) ? (usz / 4u) : 48u;
                                                    if (d.fs_gpu_va != 0x14a521900ull || (st_idx == 1u && (b.cbuf_index == 9u || b.cbuf_index == 13u))) {
                                                        for (uint32_t fi = 0; fi + 3u < nfloats; fi += 4u) {
                                                            platform::Log("gpu_scan:       b[%zu] UBO st=%u cb=%u[+0x%02x]=(%.4f, %.4f, %.4f, %.4f)",
                                                                          bi, st_idx, b.cbuf_index, fi * 4u, fp[fi], fp[fi + 1], fp[fi + 2], fp[fi + 3]);
                                                        }
                                                    }
                                                    if (dump_c9) {
                                                        const uint32_t offs[] = {0x1a0u, 0x260u, 0x270u, 0x280u, 0x2a0u, 0x2b0u, 0x430u, 0x440u, 0x450u, 0x460u, 0x470u, 0x3e80u, 0x3e90u, 0x3ea0u, 0x3eb0u, 0x3ec0u, 0x3ed0u, 0x3ee0u, 0x3ef0u, 0x3f10u, 0xa530u, 0xa570u, 0xa590u};
                                                        for (uint32_t ob : offs) {
                                                            if (ob + 16u <= usz) {
                                                                const float* p4 = fp + (ob / 4u);
                                                                platform::Log("gpu_scan:       b[%zu] UBO st=1 cb=9[+0x%x]=(%.4f, %.4f, %.4f, %.4f)",
                                                                              bi, ob, p4[0], p4[1], p4[2], p4[3]);
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                            continue;
                                        }
                                        uint32_t dbs_cnt = 0u;
                                        const DrawBoundSlot* db_s = DrawBoundsFor(di, &dbs_cnt);
                                        const bool ok_bi = (db_s != nullptr && bi < dbs_cnt);
                                        const auto* t = (ok_bi && b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db_s[bi].a)) : nullptr;
                                        const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                                        platform::Log("gpu_scan:       b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,img=0x%llx,view=0x%llx,vk=0x%llx,fb=%d) samp=0x%llx ssbo=0x%llx(%u)",
                                                      bi, b.type, b.stage_mask, b.cbuf_index, b.cbuf_offset,
                                                      t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                      t ? t->width : 0u, t ? t->height : 0u,
                                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->image)) : 0ull,
                                                      t ? static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(t->view)) : 0ull,
                                                      t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                      (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                      (ok_bi && b.type == 2u) ? static_cast<unsigned long long>(db_s[bi].b) : 0ull,
                                                      (ok_bi && is_buf) ? static_cast<unsigned long long>(db_s[bi].a) : 0ull,
                                                      (ok_bi && is_buf) ? static_cast<uint32_t>(db_s[bi].b) : 0u);
                                    }
                                }
                            }
                            if ((pb.draw_count >= 200u && sc.surface_va == 0x8110901000ull) ||
                                (nan_c > 0u && pb.draw_count >= 10u && sc.sub_idx == 0u)) {
                                struct FsStat {
                                    uint64_t fs, vs, t0_va, t0_vk;
                                    uint32_t cnt, verts, pid, fb_cnt, t0_w, t0_h, nb, first_di;
                                };
                                std::vector<FsStat> fstats;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& d = draws[di];
                                    const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                    const DrawResources* dr = (draw_res && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                                    size_t fi = fstats.size();
                                    for (size_t k = 0; k < fstats.size(); ++k) {
                                        if (fstats[k].fs == d.fs_gpu_va) { fi = k; break; }
                                    }
                                    if (fi == fstats.size()) {
                                        FsStat s{};
                                        s.fs = d.fs_gpu_va; s.vs = d.vs_gpu_va; s.pid = d.pipeline_id;
                                        s.nb = cp ? static_cast<uint32_t>(cp->bindings.size()) : 0u;
                                        s.first_di = di;
                                        if (cp && dr) {
                                            uint32_t fs_cnt = 0u;
                                            const DrawBoundSlot* fs_db = DrawBoundsFor(di, &fs_cnt);
                                            for (size_t bi = 0; fs_db && bi < cp->bindings.size() && bi < 48u && bi < fs_cnt; ++bi) {
                                                if (cp->bindings[bi].type != 2u) continue;
                                                const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(fs_db[bi].a));
                                                if (!t || t == fallback_tex_ || t->view == VK_NULL_HANDLE) ++s.fb_cnt;
                                                else if (s.t0_va == 0 && cp->bindings[bi].stage_mask == 2u) {
                                                    s.t0_va = t->gpu_va; s.t0_vk = t->view_key;
                                                    s.t0_w = t->width; s.t0_h = t->height;
                                                }
                                            }
                                        }
                                        fstats.push_back(s);
                                    }
                                    ++fstats[fi].cnt;
                                    fstats[fi].verts += d.vertex_count;
                                }
                                std::sort(fstats.begin(), fstats.end(), [](const FsStat& a, const FsStat& b) {
                                    return a.verts > b.verts;
                                });
                                platform::Log("gpu_scan:   PASS[%u] UNIQUE_FS count=%zu (total draws=%u) [top by verts]", sc.index, fstats.size(), pb.draw_count);
                                uint32_t p93_pid0 = 0, p93_mesh = 0, p93_blend = 0;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    if (draws[di].pipeline_id == 0) ++p93_pid0;
                                    if ((draws[di].draw_flags & 8u) != 0) ++p93_blend;
                                    if (draw_res && di < draw_res->size() && (*draw_res)[di].is_mesh_draw) ++p93_mesh;
                                }
                                platform::Log("gpu_scan:   PASS[%u] STATS pid0=%u mesh=%u blend=%u", sc.index, p93_pid0, p93_mesh, p93_blend);
                                // Log near-camera foreground draws (cb6 world translation diagnostic)
                                uint32_t near_logged = 0;
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size() && near_logged < 45u; ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& nd = draws[di];
                                    const DrawResources* ndr = (draw_res && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                                    if (!ndr || nd.vertex_count < 36u) continue;
                                    const uint64_t uva6 = ndr->CbufGpuVa(0u, 6u);
                                    if (uva6 >= ubo_ring_.GpuBase() && uva6 + 64u <= ubo_ring_.GpuBase() + ubo_ring_.Capacity()) {
                                        const float* m = reinterpret_cast<const float*>(ubo_ring_.MappedBase() + (uva6 - ubo_ring_.GpuBase()));
                                        // Row-major 3x4 (m[3], m[7], m[11]) or col-major (m[12], m[13], m[14])
                                        float wx = m[3], wy = m[7], wz = m[11];
                                        if (std::fabs(m[12] + 4408.0f) < 60.0f && std::fabs(m[13] - 355.0f) < 30.0f) {
                                            wx = m[12]; wy = m[13]; wz = m[14];
                                        }
                                        const float dx = wx + 4408.0f, dy = wy - 355.0f, dz = wz - 1583.0f;
                                        if (dx * dx + dy * dy + dz * dz < 900.0f) {
                                            const auto* ncp = pipe_cache_.FindById(nd.pipeline_id);
                                            uint64_t nt0 = 0, nt0vk = 0, nt1 = 0, nt1vk = 0;
                                            if (ncp) {
                                                uint32_t nr_cnt = 0u;
                                                const DrawBoundSlot* nr_db = DrawBoundsFor(di, &nr_cnt);
                                                for (size_t bi = 0; nr_db && bi < ncp->bindings.size() && bi < 48u && bi < nr_cnt; ++bi) {
                                                    if (ncp->bindings[bi].type == 2u && ncp->bindings[bi].stage_mask == 2u) {
                                                        if (const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(nr_db[bi].a))) {
                                                            if (nt0 == 0) { nt0 = t->gpu_va; nt0vk = t->view_key; }
                                                            else if (nt1 == 0) { nt1 = t->gpu_va; nt1vk = t->view_key; break; }
                                                        }
                                                    }
                                                }
                                            }
                                            platform::Log("gpu_scan:     NEAR d[%u] xyz=(%.1f,%.1f,%.1f) vs=0x%llx fs=0x%llx v=%u flg=0x%x vbm=0x%x t0=0x%llx(vk=0x%llx) t1=0x%llx(vk=0x%llx)",
                                                          dd, wx, wy, wz,
                                                          static_cast<unsigned long long>(nd.vs_gpu_va),
                                                          static_cast<unsigned long long>(nd.fs_gpu_va),
                                                          nd.vertex_count, nd.draw_flags, ndr->vb_valid_mask,
                                                          static_cast<unsigned long long>(nt0), static_cast<unsigned long long>(nt0vk),
                                                          static_cast<unsigned long long>(nt1), static_cast<unsigned long long>(nt1vk));
                                            ++near_logged;
                                        }
                                    }
                                }
                                for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size(); ++dd) {
                                    const uint32_t di = pb.first_draw + dd;
                                    const auto& bd = draws[di];
                                    const DrawResources* bdr = (draw_res && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                                    const DrawRenderState* bst = bdr ? &bdr->State() : nullptr;
                                    if ((bd.draw_flags & 8u) != 0u || (bst && bst->color_mask_packed != 0xFFFFFFFFu && bst->color_mask_packed != 0u)) {
                                        const auto* bcp = pipe_cache_.FindById(bd.pipeline_id);
                                        uint64_t bt0 = 0, bt0vk = 0;
                                        if (bcp && bdr) {
                                            uint32_t bl_cnt = 0u;
                                            const DrawBoundSlot* bl_db = DrawBoundsFor(di, &bl_cnt);
                                            for (size_t bi = 0; bl_db && bi < bcp->bindings.size() && bi < 48u && bi < bl_cnt; ++bi) {
                                                if (bcp->bindings[bi].type == 2u && bcp->bindings[bi].stage_mask == 2u) {
                                                    if (const auto* t = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bl_db[bi].a))) {
                                                        bt0 = t->gpu_va; bt0vk = t->view_key; break;
                                                    }
                                                }
                                            }
                                        }
                                        platform::Log("gpu_scan:     BLEND/MASK d[%u] fs=0x%llx vs=0x%llx verts=%u flg=0x%x bl=0x%x cm=0x%x t0=0x%llx(vk=0x%llx)",
                                                      dd, static_cast<unsigned long long>(bd.fs_gpu_va),
                                                      static_cast<unsigned long long>(bd.vs_gpu_va),
                                                      bd.vertex_count, bd.draw_flags,
                                                      bst ? bst->rt_blend[0] : 0u, bst ? bst->color_mask_packed : 0u,
                                                      static_cast<unsigned long long>(bt0), static_cast<unsigned long long>(bt0vk));
                                    }
                                }
                                uint32_t dumped_148 = 0, dumped_147 = 0;
                                for (size_t k = 0; k < fstats.size(); ++k) {
                                    const auto& s = fstats[k];
                                    const auto& d_fs = draws[s.first_di];
                                    const DrawResources* dr_fs = (draw_res && s.first_di < draw_res->size()) ? &(*draw_res)[s.first_di] : nullptr;
                                    // Also surface any unusual FS (non-sRGB t0, unusual swizzle, non-1 vb_mask, or fallback tex)
                                    const bool t0_nonsrgb = (s.t0_vk != 0 && ((s.t0_vk >> 10) & 1ull) == 0ull);
                                    const bool unusual_swiz = (s.t0_vk != 0 && (((s.t0_vk >> 16) & 0xFFFull) != 0xb1aull && ((s.t0_vk >> 16) & 0xFFFull) != 0xf1aull && ((s.t0_vk >> 16) & 0xFFFull) != 0xe1aull));
                                    const bool unusual_vb = (dr_fs && dr_fs->vb_valid_mask != 1u);
                                    if (k >= 60u && s.fb_cnt == 0u && !t0_nonsrgb && !unusual_swiz && !unusual_vb) continue;
                                    platform::Log("gpu_scan:     FS[%zu] fs=0x%llx vs=0x%llx draws=%u verts=%u pid=%u nb=%u fb=%u flg=0x%x bl=0x%x vbm=0x%x t0=0x%llx(%ux%u,vk=0x%llx)",
                                                  k, static_cast<unsigned long long>(s.fs), static_cast<unsigned long long>(s.vs),
                                                  s.cnt, s.verts, s.pid, s.nb, s.fb_cnt,
                                                  d_fs.draw_flags, dr_fs ? dr_fs->State().rt_blend[0] : 0u,
                                                  dr_fs ? dr_fs->vb_valid_mask : 0u,
                                                  static_cast<unsigned long long>(s.t0_va), s.t0_w, s.t0_h,
                                                  static_cast<unsigned long long>(s.t0_vk));
                                    const bool want_148 = (s.fs >= 0x148000000ull && s.fs < 0x149000000ull && dumped_148 < 2u);
                                    const bool want_147 = (s.fs >= 0x147000000ull && s.fs < 0x148000000ull && dumped_147 < 2u);
                                    if (want_148 || want_147) {
                                        if (want_148) ++dumped_148;
                                        if (want_147) ++dumped_147;
                                        const auto& d = draws[s.first_di];
                                        const auto* cp = pipe_cache_.FindById(d.pipeline_id);
                                        const DrawResources* dr = (draw_res && s.first_di < draw_res->size()) ? &(*draw_res)[s.first_di] : nullptr;
                                        if (cp && dr) {
                                            const auto& dst = dr->State();
                                            platform::Log("gpu_scan:       COURSE_DRAW flg=0x%x blend0=0x%x cmask=0x%x st=0x%x vb_mask=0x%x strides=(%u,%u,%u,%u,%u,%u,%u,%u)",
                                                          d.draw_flags, dst.rt_blend[0], dst.color_mask_packed, dst.stencil_state, dr->vb_valid_mask,
                                                          dst.vb_stride[0], dst.vb_stride[1], dst.vb_stride[2], dst.vb_stride[3],
                                                          dst.vb_stride[4], dst.vb_stride[5], dst.vb_stride[6], dst.vb_stride[7]);
                                            platform::Log("gpu_scan:       COURSE_VATTR %08x %08x %08x %08x %08x %08x %08x %08x | %08x %08x %08x %08x %08x %08x %08x %08x",
                                                          dst.vtx_attrib_regs[0], dst.vtx_attrib_regs[1], dst.vtx_attrib_regs[2], dst.vtx_attrib_regs[3],
                                                          dst.vtx_attrib_regs[4], dst.vtx_attrib_regs[5], dst.vtx_attrib_regs[6], dst.vtx_attrib_regs[7],
                                                          dst.vtx_attrib_regs[8], dst.vtx_attrib_regs[9], dst.vtx_attrib_regs[10], dst.vtx_attrib_regs[11],
                                                          dst.vtx_attrib_regs[12], dst.vtx_attrib_regs[13], dst.vtx_attrib_regs[14], dst.vtx_attrib_regs[15]);
                                            for (size_t bi = 0; bi < cp->bindings.size() && bi < 48u; ++bi) {
                                                const auto& b = cp->bindings[bi];
                                                if (b.type == 0u) continue;
                                                uint32_t dbc_cnt = 0u;
                                                const DrawBoundSlot* db_c = DrawBoundsFor(s.first_di, &dbc_cnt);
                                                const bool ok_bi = (db_c != nullptr && bi < dbc_cnt);
                                                const auto* t = (ok_bi && b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db_c[bi].a)) : nullptr;
                                                const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                                                platform::Log("gpu_scan:       b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,vk=0x%llx,fb=%d) samp=%d ssbo=0x%llx(%u)",
                                                              bi, b.type, b.stage_mask, b.cbuf_index, b.cbuf_offset,
                                                              t ? static_cast<unsigned long long>(t->gpu_va) : 0ull,
                                                              t ? t->width : 0u, t ? t->height : 0u,
                                                              t ? static_cast<unsigned long long>(t->view_key) : 0ull,
                                                              (t == nullptr || t == fallback_tex_) ? 1 : 0,
                                                              (ok_bi && b.type == 2u && db_c[bi].b != 0) ? 1 : 0,
                                                              (ok_bi && is_buf) ? static_cast<unsigned long long>(db_c[bi].a) : 0ull,
                                                              (ok_bi && is_buf) ? static_cast<uint32_t>(db_c[bi].b) : 0u);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            for (uint32_t pi = 0; pi < num_passes; ++pi) {
                const auto& pb = passes[pi];
                if (!pb.HasAnyColorRt() && pb.zeta_va != 0) {
                    uint64_t vs0 = 0, fs0 = 0;
                    uint32_t pid0 = 0, flg0 = 0, pid0_cnt = 0;
                    if (pb.draw_count > 0 && pb.first_draw < draws.size()) {
                        vs0 = draws[pb.first_draw].vs_gpu_va;
                        fs0 = draws[pb.first_draw].fs_gpu_va;
                        pid0 = draws[pb.first_draw].pipeline_id;
                        flg0 = draws[pb.first_draw].draw_flags;
                        for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size(); ++dd) {
                            if (draws[pb.first_draw + dd].pipeline_id == 0) ++pid0_cnt;
                        }
                    }
                    platform::Log("gpu_scan:   DEPTH_ONLY PASS[%u] zeta=0x%llx %ux%u layer=%u/%u draws=%u dclr=%d(%.2f) sclr=%d vs0=0x%llx fs0=0x%llx pid0=%u flg0=0x%x pid0_cnt=%u",
                                  pi, static_cast<unsigned long long>(pb.zeta_va), pb.zeta_width, pb.zeta_height,
                                  pb.zeta_layer, pb.zeta_layers, pb.draw_count,
                                  pb.clear_depth_on_load ? 1 : 0, pb.clear_depth, pb.clear_stencil_on_load ? 1 : 0,
                                  static_cast<unsigned long long>(vs0), static_cast<unsigned long long>(fs0),
                                  pid0, flg0, pid0_cnt);
                }
            }
            uint32_t mip_copies = 0;
            for (uint32_t p = 0; p < num_passes; ++p)
                for (uint8_t id : mip_targets_[p]) mip_copies += id != 0;
            platform::Log("gpu_scan: === SUMMARY nan_producers=%u inf_producers=%u mip_feedback=%u ===",
                          nan_producers, inf_producers, mip_copies);
            if (live_pass_dump && dbg_state_) {
                dbg_state_->DeliverPassDumpDone();
                pass_dump_delivered = true;
            }
        }
        if (!pass_probes.empty()) {
            auto f16_to_f32 = [](uint16_t h) -> float {
                const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
                const uint32_t exp = (h >> 10) & 0x1Fu;
                const uint32_t mant = h & 0x3FFu;
                uint32_t bits = 0;
                if (exp == 0u) {
                    if (mant == 0u) bits = sign;
                    else {
                        float v = static_cast<float>(mant) * (1.0f / 16777216.0f);
                        return sign ? -v : v;
                    }
                } else if (exp == 31u) {
                    bits = sign | 0x7F800000u | (mant << 13);
                } else {
                    bits = sign | ((exp + 112u) << 23) | (mant << 13);
                }
                float f = 0.0f;
                std::memcpy(&f, &bits, 4);
                return f;
            };
            const uint8_t* rb = readback_buf_.MappedBase();
            for (const auto& pr : pass_probes) {
                if (pr.z_slice == 999u) {
                    float d0 = 0.0f, d1 = 0.0f;
                    std::memcpy(&d0, rb + pr.buf_off, 4);
                    std::memcpy(&d1, rb + pr.buf_off + 16u, 4);
                    platform::Log("gpu_dbg: PROBE f%llu DEPTH[%u] zeta=0x%llx %ux%u IN=%.6f OUT=%.6f",
                                  static_cast<unsigned long long>(wsi_frames_presented_), pr.pass_idx,
                                  static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h, d0, d1);
                    continue;
                }
                if (pr.z_slice == 998u) {
                    const uint8_t* p0 = rb + pr.buf_off;
                    const uint8_t* p1 = rb + pr.buf_off + 16u;
                    platform::Log("gpu_dbg: PROBE f%llu PASS[%u] srgb rt=0x%llx %ux%u IN=(%.3f,%.3f,%.3f,%.3f) OUT=(%.3f,%.3f,%.3f,%.3f)",
                                  static_cast<unsigned long long>(wsi_frames_presented_), pr.pass_idx,
                                  static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h,
                                  p0[0] / 255.0f, p0[1] / 255.0f, p0[2] / 255.0f, p0[3] / 255.0f,
                                  p1[0] / 255.0f, p1[1] / 255.0f, p1[2] / 255.0f, p1[3] / 255.0f);
                    continue;
                }
                uint16_t p0[4]{}, p1[4]{};
                std::memcpy(p0, rb + pr.buf_off, 8);
                std::memcpy(p1, rb + pr.buf_off + 16u, 8);
                platform::Log("gpu_dbg: PROBE f%llu %s[%u] z=%u rt=0x%llx %ux%u IN=(%.3f,%.3f,%.3f,%.3f) OUT=(%.3f,%.3f,%.3f,%.3f)",
                              static_cast<unsigned long long>(wsi_frames_presented_),
                              pr.is_vol ? "VOL" : "PASS", pr.pass_idx, pr.z_slice,
                              static_cast<unsigned long long>(pr.rt_va), pr.w, pr.h,
                              f16_to_f32(p0[0]), f16_to_f32(p0[1]), f16_to_f32(p0[2]), f16_to_f32(p0[3]),
                              f16_to_f32(p1[0]), f16_to_f32(p1[1]), f16_to_f32(p1[2]), f16_to_f32(p1[3]));
            }
        }
        const auto* px = reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase());
        uint32_t non_black = 0;
        uint32_t first_nb_x = 0, first_nb_y = 0, first_nb_val = 0;
        for (uint32_t y = 0; y < kRtHeight; ++y) {
            for (uint32_t x = 0; x < kRtWidth; ++x) {
                const uint32_t v = px[static_cast<size_t>(y) * kRtWidth + x];
                if ((v & 0x00FFFFFFu) != 0) {
                    if (non_black == 0) {
                        first_nb_x = x;
                        first_nb_y = y;
                        first_nb_val = v;
                    }
                    ++non_black;
                }
            }
        }
        const uint32_t center = px[static_cast<size_t>(kRtHeight / 2) * kRtWidth + (kRtWidth / 2)];
        platform::Log("gpu_dbg: PIXEL_VERIFY frame=%llu rt_image %ux%u non_black=%u/%u center=0x%08x first_nb=(%u,%u)=0x%08x",
                      static_cast<unsigned long long>(wsi_frames_presented_), kRtWidth, kRtHeight,
                      non_black, kRtWidth * kRtHeight, center,
                      first_nb_x, first_nb_y, first_nb_val);
        if (live_shot_scale != 0u && dbg_state_) {
            const uint32_t sc = (live_shot_scale >= 1u && live_shot_scale <= 3u) ? live_shot_scale : 2u;
            const uint32_t sw = kRtWidth / sc;
            const uint32_t sh = kRtHeight / sc;
            char hdr[48];
            const int hn = std::snprintf(hdr, sizeof(hdr), "P6\n%u %u\n255\n", sw, sh);
            std::vector<uint8_t> ppm;
            if (hn > 0) {
                ppm.resize(static_cast<size_t>(hn) + static_cast<size_t>(sw) * sh * 3u);
                std::memcpy(ppm.data(), hdr, static_cast<size_t>(hn));
                uint8_t* dst = ppm.data() + hn;
                const bool is_bgra = (rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB);
                for (uint32_t y = 0; y < sh; ++y) {
                    const uint32_t* srow = px + static_cast<size_t>(y * sc) * kRtWidth;
                    for (uint32_t x = 0; x < sw; ++x) {
                        const uint32_t v = srow[x * sc];
                        const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
                        const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
                        const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
                        *dst++ = is_bgra ? c2 : c0;
                        *dst++ = c1;
                        *dst++ = is_bgra ? c0 : c2;
                    }
                }
            }
            dbg_state_->DeliverScreenshot(shot_request, wsi_frames_presented_, std::move(ppm));
        }
#ifndef MARIACHII_PUBLIC_BUILD
        if (do_file_shot) {
            ++s_shot_seq;
            char path[128];
            std::snprintf(path, sizeof(path), "/data/mariachii/shot_%04u_f%llu.ppm",
                          s_shot_seq, static_cast<unsigned long long>(wsi_frames_presented_));
            if (FILE* f = std::fopen(path, "wb")) {
                const uint32_t sw = kRtWidth / 3u;  // 640x360 crisp 1-FPS capture
                const uint32_t sh = kRtHeight / 3u;
                std::fprintf(f, "P6\n%u %u\n255\n", sw, sh);
                const bool is_bgra = (rt_format_ == VK_FORMAT_B8G8R8A8_UNORM || rt_format_ == VK_FORMAT_B8G8R8A8_SRGB);
                std::vector<uint8_t> row(sw * 3u);
                for (uint32_t y = 0; y < sh; ++y) {
                    for (uint32_t x = 0; x < sw; ++x) {
                        const uint32_t v = px[static_cast<size_t>(y * 3u) * kRtWidth + (x * 3u)];
                        const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
                        const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
                        const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
                        row[x * 3u + 0u] = is_bgra ? c2 : c0;
                        row[x * 3u + 1u] = c1;
                        row[x * 3u + 2u] = is_bgra ? c0 : c2;
                    }
                    std::fwrite(row.data(), 1, row.size(), f);
                }
                std::fclose(f);
                platform::Log("gpu_dbg: saved %s (%ux%u)", path, sw, sh);
            }
        }
#endif
    }
    if (live_pass_dump && dbg_state_ && !pass_dump_delivered) {
        platform::Log("gpu_scan: === nothing to scan this frame (ok=%d passes=%u scans=%zu) ===",
                      ok ? 1 : 0, num_passes, full_scans.size());
        dbg_state_->DeliverPassDumpDone();
    }
    if (live_cs_info_va != 0 && dbg_state_) {
        std::string txt;
        char line[256];
        auto hex_words = [&](const uint8_t* p, uint32_t bytes) {
            for (uint32_t w = 0; w + 4u <= bytes && w < 256u; w += 4u) {
                uint32_t v;
                std::memcpy(&v, p + w, 4);
                std::snprintf(line, sizeof(line), " %08x", v);
                txt.append(line);
            }
            txt.append("\n");
        };
        for (size_t ci = 0; computes && ci < computes->size(); ++ci) {
            const auto& c = (*computes)[ci];
            const auto* cp = (c.code_va == live_cs_info_va) ? pipe_cache_.FindById(c.pipeline_id) : nullptr;
            if (cp == nullptr) continue;
            std::snprintf(line, sizeof(line), "CS[%zu] cs=0x%llx grid=%ux%ux%u block=%ux%ux%u before_p=%u nb=%zu\n", ci,
                          static_cast<unsigned long long>(c.code_va), c.grid[0], c.grid[1], c.grid[2],
                          c.block[0], c.block[1], c.block[2], c.before_pass_index, cp->bindings.size());
            txt.append(line);
            for (size_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                const auto& b = cp->bindings[bi];
                if (b.type == 1u) {
                    // The binding may alias the middle of a larger entry (table pointers into one pool).
                    const PersistentSsboEntry* hit = nullptr;
                    uint64_t rel = 0;
                    for (const auto& se : ssbo_entries_) {
                        for (uint32_t h = 0; h < 2u && hit == nullptr; ++h) {
                            if (se.host_va[h] != 0 && c.bound_ssbo_va[bi] >= se.host_va[h] &&
                                c.bound_ssbo_va[bi] < se.host_va[h] + se.size) {
                                hit = &se;
                                rel = c.bound_ssbo_va[bi] - se.host_va[h];
                            }
                        }
                        if (hit != nullptr) break;
                    }
                    std::snprintf(line, sizeof(line), "  b[%zu] ssbo wr=%d cb=%u off=0x%x ind=0x%x gva=0x%llx size=%u:", bi,
                                  b.is_written ? 1 : 0, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
                                  static_cast<unsigned long long>(hit ? hit->guest_va + rel : 0ull), c.bound_ssbo_sz[bi]);
                    txt.append(line);
                    if (hit != nullptr) hex_words(ssbo_pool_.MappedBase() + hit->host_off[0] + rel, static_cast<uint32_t>(hit->size - rel));
                    else txt.append(" (unknown entry)\n");
                } else if (c.bound_tex[bi] != nullptr) {
                    const auto* t = static_cast<const CachedTexture*>(c.bound_tex[bi]);
                    std::snprintf(line, sizeof(line), "  b[%zu] tex type=%u gva=0x%llx %ux%u rt=%d vol=%d\n", bi, b.type,
                                  static_cast<unsigned long long>(t->gpu_va), t->width, t->height,
                                  c.bound_rt_slot[bi], c.bound_vol_slot[bi]);
                    txt.append(line);
                }
            }
            for (uint32_t k = 0; k < 8u; ++k) {
                const uint64_t va = c.cbuf_gpu_va[k];
                if ((c.cbuf_mask & (1u << k)) == 0u || va < ubo_ring_.GpuBase() ||
                    va - ubo_ring_.GpuBase() + c.cbuf_size[k] > ubo_ring_.Capacity()) continue;
                std::snprintf(line, sizeof(line), "  cb[%u] size=%u:", k, c.cbuf_size[k]);
                txt.append(line);
                hex_words(ubo_ring_.MappedBase() + (va - ubo_ring_.GpuBase()), c.cbuf_size[k]);
            }
            break;
        }
        if (txt.empty()) txt = "no dispatch with that shader this frame\n";
        dbg_state_->DeliverPassDraws(std::move(txt));
    }
    if (live_pass_draws >= 0 && dbg_state_) {
        std::string txt;
        char line[384];
        const uint32_t pi = static_cast<uint32_t>(live_pass_draws);
        if (pi >= num_passes) {
            std::snprintf(line, sizeof(line), "pass %u out of range (num_passes=%u)\n", pi, num_passes);
            txt.append(line);
        } else {
            const auto& pb = passes[pi];
            std::snprintf(line, sizeof(line),
                          "PASS[%u] f%llu rt0=0x%llx(%ux%u,cnt=%u) zeta=0x%llx draws=%u first=%u clr=%d dclr=%d\n",
                          pi, static_cast<unsigned long long>(wsi_frames_presented_),
                          static_cast<unsigned long long>(pb.rt_vas[0] ? pb.rt_vas[0] : pb.rt_va),
                          pb.width, pb.height, pb.rt_count,
                          static_cast<unsigned long long>(pb.zeta_va), pb.draw_count, pb.first_draw,
                          pb.clear_on_load ? 1 : 0, pb.clear_depth_on_load ? 1 : 0);
            txt.append(line);
            struct Grp {
                uint64_t vs, fs;
                uint32_t pid, cnt, ind_cnt, ind_nz_cnt, vb0_null, ib_null, ind_null;
                uint32_t flg, blend0, vbm, hle_bv, hle_bi, first_vcnt;
                uint64_t first_vb0, first_ib, first_ind;
                uint32_t ind_w[5];
                bool ind_in_ssbo, ib_in_ssbo;
            };
            std::vector<Grp> grps;
            for (uint32_t dd = 0; dd < pb.draw_count && (pb.first_draw + dd) < draws.size(); ++dd) {
                const uint32_t di = pb.first_draw + dd;
                const auto& d = draws[di];
                const DrawResources* dr = (draw_res && di < draw_res->size()) ? &(*draw_res)[di] : nullptr;
                const bool is_ind = (dr && dr->indirect_gpu_va != 0);
                size_t gi = grps.size();
                for (size_t k = 0; k < grps.size(); ++k) {
                    if (grps[k].vs == d.vs_gpu_va && grps[k].fs == d.fs_gpu_va &&
                        grps[k].pid == d.pipeline_id && (grps[k].ind_cnt > 0) == is_ind) {
                        gi = k;
                        break;
                    }
                }
                if (gi == grps.size()) {
                    Grp g{};
                    g.vs = d.vs_gpu_va; g.fs = d.fs_gpu_va; g.pid = d.pipeline_id;
                    g.flg = d.draw_flags; g.first_vcnt = d.vertex_count;
                    g.blend0 = dr ? dr->State().rt_blend[0] : 0u;
                    g.vbm = dr ? dr->vb_valid_mask : 0u;
                    g.hle_bv = dr ? dr->hle_bv_off : UINT32_MAX;
                    g.hle_bi = dr ? dr->hle_bi_off : UINT32_MAX;
                    g.first_vb0 = dr ? dr->host_vb_off[0] : UINT64_MAX;
                    g.first_ib = dr ? dr->host_ib_off : UINT64_MAX;
                    g.first_ind = dr ? dr->host_indirect_off : UINT64_MAX;
                    g.ind_in_ssbo = dr ? dr->indirect_in_ssbo : false;
                    g.ib_in_ssbo = dr ? dr->ib_in_ssbo : false;
                    grps.push_back(g);
                }
                auto& g = grps[gi];
                ++g.cnt;
                if (dr) {
                    if (dr->vb_valid_mask != 0 && dr->host_vb_off[0] == UINT64_MAX) ++g.vb0_null;
                    if (dr->indexed && dr->host_ib_off == UINT64_MAX) ++g.ib_null;
                    if (is_ind) {
                        ++g.ind_cnt;
                        if (dr->host_indirect_off == UINT64_MAX) {
                            ++g.ind_null;
                        } else {
                            uint32_t iw[5]{};
                            const uint8_t* base = dr->indirect_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                            const size_t cap = dr->indirect_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                            if (base && dr->host_indirect_off + 20u <= cap) {
                                std::memcpy(iw, base + dr->host_indirect_off, 20u);
                                const bool ind_nz = dr->is_mesh_draw ? (iw[0] > 0u) : (iw[0] > 0u && iw[1] > 0u);
                                if (ind_nz) {
                                    ++g.ind_nz_cnt;
                                    if (g.ind_w[0] == 0u) std::memcpy(g.ind_w, iw, sizeof(iw));
                                }
                            }
                        }
                    }
                }
            }
            std::sort(grps.begin(), grps.end(), [](const Grp& a, const Grp& b) { return a.cnt > b.cnt; });
            for (size_t k = 0; k < grps.size() && k < 40u; ++k) {
                const auto& g = grps[k];
                std::snprintf(
                    line, sizeof(line),
                    "  [%zu] vs=0x%llx fs=0x%llx pid=%u cnt=%u ind=%u(nz=%u,null=%u,ssbo=%d) vb0_null=%u ib_null=%u(ssbo=%d) flg=0x%x df=%u bl=0x%x vbm=0x%x hle=(0x%x,0x%x) iw=[%u,%u,%u,%d,%u]\n",
                    k, static_cast<unsigned long long>(g.vs), static_cast<unsigned long long>(g.fs),
                    g.pid, g.cnt, g.ind_cnt, g.ind_nz_cnt, g.ind_null, g.ind_in_ssbo ? 1 : 0,
                    g.vb0_null, g.ib_null, g.ib_in_ssbo ? 1 : 0, g.flg, (g.flg >> 4) & 7u, g.blend0, g.vbm,
                    g.hle_bv, g.hle_bi, g.ind_w[0], g.ind_w[1], g.ind_w[2],
                    static_cast<int32_t>(g.ind_w[3]), g.ind_w[4]);
                txt.append(line);
            }
            // Uniform buffers of the pass's first draw (snapshots in ubo_ring_), up to 512 bytes each.
            const DrawResources* dr0 = (draw_res && pb.draw_count > 0 && pb.first_draw < draw_res->size())
                                           ? &(*draw_res)[pb.first_draw] : nullptr;
            const uint32_t dr0_st_end = (dr0 != nullptr && dr0->tess != nullptr) ? 5u : 3u;
            for (uint32_t st = 0; dr0 != nullptr && st < dr0_st_end; ++st) {
                for (uint32_t cb = 0; cb < 18u; ++cb) {
                    const uint64_t va = dr0->CbufGpuVa(st, cb);
                    const uint32_t sz = dr0->CbufSize(st, cb);
                    if (va == 0ull || va < ubo_ring_.GpuBase() ||
                        va - ubo_ring_.GpuBase() + sz > ubo_ring_.Capacity()) continue;
                    std::snprintf(line, sizeof(line), "  cb[%u][%u] size=%u:", st, cb, sz);
                    txt.append(line);
                    const uint8_t* cp = ubo_ring_.MappedBase() + (va - ubo_ring_.GpuBase());
                    for (uint32_t w = 0; w + 4u <= sz && w < 512u; w += 4u) {
                        uint32_t v;
                        std::memcpy(&v, cp + w, 4);
                        std::snprintf(line, sizeof(line), " %08x", v);
                        txt.append(line);
                    }
                    txt.append("\n");
                }
            }
        }
        dbg_state_->DeliverPassDraws(std::move(txt));
    }

    if (ok && !use_wsi && present_out && present_out->IsReady()) {
        present_out->PresentLinearRgba(
            reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase()), kRtWidth, kRtHeight);
    }

    if (ok && sync_wait) {
        if (do_gpu_prof && gpu_prof_next_q >= 2u) {
            const uint32_t qcnt = std::min(gpu_prof_next_q, kGpuProfileQueryCap);
            std::vector<uint64_t> ts(qcnt);
            if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, qcnt,
                                          qcnt * sizeof(uint64_t), ts.data(), sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const double scale_ms = static_cast<double>(ctx_->timestamp_period_ns) / 1e6;
                const uint64_t busy_ns = (ts[1] > ts[0])
                    ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                    : 0ull;
                out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
                last_gpu_busy_ms_ = out.gpu_busy_ms;
                last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                if (framegen_ != nullptr) framegen_->ReportGameGpuBusyMs(last_gpu_busy_ms_);
#ifndef MARIACHII_PUBLIC_BUILD
                UpdateSimGpuBallastFromSlot(cur_slot_, ts[0]);
#endif
                struct RankedSpan { double ms; const GpuProfSpan* s; };
                std::vector<RankedSpan> ranked;
                ranked.reserve(gpu_prof_spans.size());
                double sum_cs = 0.0, sum_me = 0.0, sum_rp = 0.0;
                uint32_t n_cs = 0, n_me = 0, n_rp = 0;
                for (const auto& s : gpu_prof_spans) {
                    if (s.q0 >= qcnt || s.q1 >= qcnt) continue;
                    const double ms = (ts[s.q1] >= ts[s.q0]) ? (static_cast<double>(ts[s.q1] - ts[s.q0]) * scale_ms) : 0.0;
                    if (s.kind == 0u) { sum_cs += ms; ++n_cs; }
                    else if (s.kind == 1u) { sum_me += ms; ++n_me; }
                    else { sum_rp += ms; ++n_rp; }
                    ranked.push_back({ms, &s});
                }
                std::sort(ranked.begin(), ranked.end(),
                          [](const RankedSpan& a, const RankedSpan& b) { return a.ms > b.ms; });
                platform::Log("PROF_LIVE: total=%.2f ms | cs=%.2f ms (%u) | mesh_emul=%.2f ms (%u) | gfx_pass=%.2f ms (%u) | cs_bars=%u/%u(trk=%u) | spans=%zu/%u",
                              out.gpu_busy_ms, sum_cs, n_cs, sum_me, n_me, sum_rp, n_rp,
                              cs_bars_emitted, cs_bars_total, cs_bars_tracked,
                              ranked.size(), qcnt / 2u - 1u);
                const size_t show = ranked.size() < 40u ? ranked.size() : 40u;
                for (size_t ri = 0; ri < show; ++ri) {
                    const auto& s = *ranked[ri].s;
                    if (s.kind == 0u) {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | CS[%u] va=0x%llx grid=(%u,%u,%u)",
                                      ri, ranked[ri].ms, s.idx,
                                      static_cast<unsigned long long>(s.code_va), s.g0, s.g1, s.g2);
                    } else if (s.kind == 1u) {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | MESH[%u] draws=%u %ux%u va0=0x%llx",
                                      ri, ranked[ri].ms, s.idx, s.draws, s.w, s.h,
                                      static_cast<unsigned long long>(s.code_va));
                    } else {
                        platform::Log("PROF_LIVE:   #%02zu %6.2f ms | PASS[%u] draws=%u %ux%u att=%u dOnly=%u mesh=%u fs0=0x%llx",
                                      ri, ranked[ri].ms, s.idx, s.draws, s.w, s.h,
                                      s.g1, s.g0, s.g2, static_cast<unsigned long long>(s.code_va));
                    }
                }
            }
            dbg_state_->flag_profile_once.store(0u, std::memory_order_release);
        } else {
            uint64_t ts[2]{0, 0};
            if (ctx_->GetQueryPoolResults(ctx_->device, query_pool_, 0, 2, sizeof(ts), ts, sizeof(uint64_t),
                                          VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT) == VK_SUCCESS) {
                const uint64_t busy_ns = (ts[1] > ts[0])
                    ? static_cast<uint64_t>(static_cast<double>(ts[1] - ts[0]) * static_cast<double>(ctx_->timestamp_period_ns))
                    : 0ull;
                out.gpu_busy_ms = static_cast<double>(busy_ns) / 1e6;
                last_gpu_busy_ms_ = out.gpu_busy_ms;
                last_known_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                last_known_game_gpu_busy_ns_.store(busy_ns, std::memory_order_relaxed);
                slot_game_gpu_busy_ns_[cur_slot_ & 1u].store(busy_ns, std::memory_order_relaxed);
                if (framegen_ != nullptr) framegen_->ReportGameGpuBusyMs(last_gpu_busy_ms_);
#ifndef MARIACHII_PUBLIC_BUILD
                UpdateSimGpuBallastFromSlot(cur_slot_, ts[0]);
#endif
            }
        }
    } else if (ok) {
        if (do_gpu_prof && dbg_state_) {
            dbg_state_->flag_profile_once.store(0u, std::memory_order_release);
        }
        out.gpu_busy_ms = last_gpu_busy_ms_;
    }

    const uint64_t rec_raw_ns = (t1 > t0 + deferred_prev_fence_wait_ns_)
                                    ? (t1 - t0 - deferred_prev_fence_wait_ns_)
                                    : 0ull;
    const double rec_raw_ms = static_cast<double>(rec_raw_ns) / 1e6;
    out.cpu_record_ms = (use_wsi && blit_wsi_early && rec_raw_ms > out.acquire_ms)
                            ? (rec_raw_ms - out.acquire_ms)
                            : rec_raw_ms;
    const uint64_t sub_wait_ns = ((t2 - t1 > pace_wait_ns) ? (t2 - t1 - pace_wait_ns) : 0ull) +
                                 deferred_prev_fence_wait_ns_;
    out.cpu_submit_wait_ms = static_cast<double>(sub_wait_ns) / 1e6;
    out.draws_recorded = static_cast<uint32_t>(draws.size());
    out.passes_recorded = num_passes;
    out.ok = ok;
    return out;
}

} // namespace mariachii::gpu
