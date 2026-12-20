#pragma once

#include "cpu/cpu_state.h"
#include "gpu/arena_allocator.h"
#include "gpu/pipeline_index.h"
#include "gpu/debug_server.h"
#include "gpu/capture_reads.h"
#include "gpu/draw_packet.h"
#include "gpu/image_registry.h"
#include "gpu/image_history.h"
#include "gpu/tegra_regs.h"
#include "gpu/texture_cache.h"
#include "gpu/ubo_ring.h"
#include "gpu/vk_context.h"
#include "platform/ps5/video_out.h"
#include "shader/pipeline_cache.h"

namespace mariachii::ui {
class PerfOverlay;
}

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <mutex>
#include <pthread.h>
#include <memory>
#include <unordered_map>
#include <vector>
#ifdef __AVX2__
#include <immintrin.h>
#endif

namespace mariachii::gpu {

struct FrameTimings {
    double cpu_record_ms = 0.0;
    double cpu_submit_wait_ms = 0.0;
    double gpu_busy_ms = 0.0;
    double acquire_ms = 0.0;
    double present_ms = 0.0;
    uint32_t draws_recorded = 0;
    uint32_t passes_recorded = 0;
    bool ok = false;
};

// Stage 2 GPU Backend Prototype:
// - VK_EXT_descriptor_buffer (zero vkUpdateDescriptorSets)
// - VK_KHR_dynamic_rendering
// - 4 persistent worker pthreads pinned to CCX 1 (CPUs 4..7), each with its own VkCommandPool
//   recording Secondary Command Buffers in parallel across render passes.
class ParallelRecorder {
public:
    static constexpr uint32_t kMaxWorkers = 4;
    static constexpr uint32_t kFramesInFlight = 2;
    static constexpr uint32_t kMaxPassesPerFrame = 1024;
    static constexpr uint32_t kMaxSecChunksPerFrame = 1152;
    static constexpr uint32_t kMaxSecCbsPerWorker = 192;
    static constexpr uint32_t kSecCbAllocBatch = 16;
    static constexpr uint32_t kRtWidth = 1920;
    static constexpr uint32_t kRtHeight = 1080;
    static constexpr uint32_t kDefaultRtDimW = 2560;
    static constexpr uint32_t kDefaultRtDimH = 1440;
    static constexpr uint32_t kMaxRtDimW = 16384;
    static constexpr uint32_t kMaxRtDimH = 16384;

    ParallelRecorder() = default;
    ~ParallelRecorder() { Shutdown(); }

    bool Init(VkContext* ctx, uint64_t program_id = 0);
#ifdef MARIACHII_HOST_BUILD
    size_t replay_staging_bytes = 0;
    bool replay_compare_targets = false;
    bool replay_mesh_reserve = false;
    struct DepthWindow {
        uint32_t pass = UINT32_MAX, first = 0, step = 0, count = 0;
        bool Contains(uint32_t p, uint32_t done) const {
            return p == pass && done >= first && step && (done - first) % step == 0 &&
                   (done - first) / step < count;
        }
    } replay_depth;
    void ResetReplayState(const uint8_t* fastmem, uint64_t (*translate)(uint64_t, void*), void* user);
#endif
    void Shutdown();

    DeviceBumpBuffer& UboRing() { return ubo_ring_; }
    DeviceBumpBuffer& VtxRing() { return vtx_ring_; }
    const DeviceBumpBuffer& VtxRing() const { return vtx_ring_; }
    size_t DescriptorStride() const { return desc_stride_; }
    uint32_t LastFrameClampedIndirectCount() const { return last_ind_clamped_count_; }
    void SetStaticVtxBankUsage(size_t bank_size, size_t used0, size_t used1) {
        static_vtx_bank_size_.store(bank_size, std::memory_order_relaxed);
        static_vtx_bank_used_[0].store(used0, std::memory_order_relaxed);
        static_vtx_bank_used_[1].store(used1, std::memory_order_relaxed);
    }

    // Records and executes one frame on a single primary CB (baseline comparison).
    FrameTimings RenderFrameSingleThread(const std::vector<PassBatch>& passes,
                                         const std::vector<DrawPacket>& draws);

    // Records and executes one frame across `worker_count` (1..4) CCX-1 workers
    // writing into parallel Secondary Command Buffers + shared VK_EXT_descriptor_buffer.
    // If `ctx_->has_swapchain` and `present_wsi` is true, renders ZERO-COPY directly into
    // VK_KHR_swapchain and calls vkQueuePresentKHR (zero CPU readback / zero CPU swizzle!).
    FrameTimings RenderFrameParallel(const std::vector<PassBatch>& passes,
                                     const std::vector<DrawPacket>& draws,
                                     uint32_t worker_count = kMaxWorkers,
                                     platform::VideoOut* present_out = nullptr,
                                     bool present_wsi = false,
                                     const std::vector<DrawResources>* draw_res = nullptr,
                                     const std::vector<ComputeDispatchPacket>* computes = nullptr,
                                     const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                                     const std::vector<uint8_t>* inline_copy_data = nullptr,
                                     const OccQueryFrame* occ_queries = nullptr);

    using TranslateSpanFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, void* user);
    using TranslateSpanWorkerFn = uint64_t (*)(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id, void* user);
    using VbAssignRangeFn = void (*)(uint32_t begin, uint32_t end, void* user);
    void SetPendingVbAssign(VbAssignRangeFn fn, void* user) {
        pending_vb_assign_fn_ = fn;
        pending_vb_assign_user_ = user;
    }

    void SetCaptureReads(CaptureReads* reads) { capture_reads_ = reads; }
    void CollectCaptureInputs(struct MframeCaptureInput& input);
    bool CaptureImageHistory(ImageHistorySink sink, void* user);
    bool TransferTextureHistory(VkImage image, const ImageHistory& descriptor, TextureHistoryTransfer transfer,
                                void* user, bool upload, const uint8_t* resident);
    bool CaptureTextures(class MframeStream& stream);
    bool RestoreTextures(const struct MframeData& frame);
    bool RestoreStorage(const struct MframeData& frame);
    void CollectBindings(const std::vector<DrawPacket>& draws, const std::vector<ComputeDispatchPacket>& computes,
                         std::vector<struct MframeBinding>& bindings) const;
    void SetFrameProbes(std::vector<struct MframeProbe>* probes) { frame_probes_ = probes; }
    bool RestoreImageHistory(const std::vector<ImageHistoryRecord>& records);
    static constexpr size_t kGwBloomWords = 512;

    void CopyGpuWrittenFilter(uint64_t out_bloom[kGwBloomWords], bool* out_all,
                              uint64_t* out_min_g, uint64_t* out_max_e,
                              std::vector<std::pair<uint64_t, uint64_t>>& out_ranges, bool next_frame = false) {
        RefreshGpuWrittenRanges();
        std::memcpy(out_bloom, gpu_written_bloom_, sizeof(gpu_written_bloom_));
        if (out_all) *out_all = gpu_written_bloom_all_;
        if (out_min_g) *out_min_g = gpu_written_min_g_;
        if (out_max_e) *out_max_e = gpu_written_max_e_;
        out_ranges.clear();
        out_ranges.reserve(gpu_written_ranges_.size());
        for (const auto& r : gpu_written_ranges_) {
            if (next_frame && r.end - r.gva < 4096u &&
                ssbo_entries_[r.entry_idx].last_used_frame + 16u < static_cast<uint32_t>(wsi_frames_presented_ + 2u)) continue;
            out_ranges.emplace_back(r.gva, r.end);
        }
    }

    uint64_t WsiFramesPresented() const { return wsi_frames_presented_; }
    void SetGpuTlbEpoch(uint64_t ep) { cur_tlb_epoch_ = ep; }
    void SetPresentSurface(uint64_t rt_va, uint32_t shown_w, uint32_t shown_h, bool flip_v) {
        present_rt_va_ = rt_va;
        present_crop_w_ = shown_w;
        present_crop_h_ = shown_h;
        present_flip_v_ = flip_v;
    }
    void SetPresentCrop(uint32_t shown_w, uint32_t shown_h, bool flip_v) {
        SetPresentSurface(0ull, shown_w, shown_h, flip_v);
    }
    void BeginFrameSlot(uint32_t slot);
    bool PollSlotFence(uint32_t slot);
    bool HasPendingOccQueries(uint32_t slot) const { return slot < kFramesInFlight && !pending_occ_queries_[slot].empty(); }
    bool HasPendingSsboReadbacks(uint32_t slot) const { return slot < kFramesInFlight && !pending_ssbo_readback_[slot].empty(); }
    void CompleteSlotFence(uint32_t slot);
    void WaitAllInFlight() {
        if (!initialized_ || ctx_ == nullptr || ctx_->device == VK_NULL_HANDLE) return;
        for (uint32_t f = 0; f < kFramesInFlight; ++f) {
            CompleteSlotFence(f);
        }
    }
    void DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                            const uint8_t* fastmem_base,
                                            uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                            void* user,
                                            TranslateSpanWorkerFn translate_span_ts = nullptr,
                                            bool prof_log = false,
                                            double fence_ms = 0.0,
                                            uint64_t guest_now_ns = 0ull,
                                            bool drain_ssbos = true,
                                            bool concurrent_guest = false);
    void DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                     uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                     void* user,
                                     TranslateSpanWorkerFn translate_span_ts = nullptr,
                                     bool prof_log = false,
                                     double fence_ms = 0.0,
                                     uint64_t guest_now_ns = 0ull);
    // Commits staged 4 KiB page deltas for single-buffered large RO SSBOs into ssbo_pool_.
    // Must be called after CompleteSlotFence(prev_slot) so in-flight GPU reads of Frame F-1 finish first.
    void CommitStagedSsboDeltas();
    uint64_t DefaultUboVa() const {
        return ubo_ring_.GpuBase() + (cur_slot_ & 1u) * (ubo_ring_.Capacity() / kFramesInFlight);
    }
    uint32_t CurrentSlot() const { return cur_slot_; }
    void WaitIdle() {
        FlushPendingPresents();
        if (initialized_ && ctx_ != nullptr && ctx_->device != VK_NULL_HANDLE) {
            ctx_->LockQueue();
            ctx_->WaitDevice();
            ctx_->UnlockQueue();
        }
    }
    void PurgeForSceneTransition(const uint8_t* fastmem_base,
                                 uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                 void* user);

    // Resolves or compiles a real Switch 2 (VS, FS) pair into a RADV ACO VkPipeline ID (0 on fallback/async pending).
    uint32_t ResolveSwitch2Pipeline(const uint8_t* fastmem_base,
                                    uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                    uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                    void* user,
                                    const uint32_t* vtx_attrib_regs = nullptr,
                                    const uint32_t* vb_stride = nullptr,
                                    uint32_t topology = 4u,
                                    uint32_t draw_flags = 0u,
                                    bool is_swapchain = false,
                                    const DrawResources* dr = nullptr,
                                    uint32_t color_att_count = 1u,
                                    VkFormat color_fmt_override = VK_FORMAT_UNDEFINED,
                                    const VkFormat* color_fmts = nullptr,
                                    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                    bool allow_async = false,
                                    uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr);

    struct AsyncPublishedPipe {
        uint32_t pipe_id = 0;
        uint64_t vs_key = 0;
        uint64_t gs_key = 0;
        uint64_t fs_va = 0;
    };
    enum class AsyncDrainMode : uint8_t { PollOnly = 0, WaitSync = 1, WaitAll = 2 };
    size_t DrainCompletedAsyncPipelines(std::vector<AsyncPublishedPipe>* out_published = nullptr,
                                        AsyncDrainMode mode = AsyncDrainMode::WaitSync);
    void FinalizePendingPipelines(uint32_t frame_draws = 0u);
    void DrainCompletedBgAco();
    void SetBgAsyncAcoEnabled(bool enabled);
    size_t BgAcoPendingCount() const;

    VkFormat ResolvePassRtFormat(const PassBatch& pass, uint32_t rt_idx, bool is_swapchain) const;
    VkFormat ResolvePassDepthFormat(const PassBatch& pass) const;

    const shader::CompiledPipeline* FindPipelineById(uint32_t pid) const {
        return pipe_cache_.FindById(pid);
    }

    using ParallelForFn = void (*)(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    void RunParallelFor(uint32_t count, ParallelForFn fn, void* user);
    void RunParallelExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user);
    // The caller may reserve vertex spans between these calls. Keep pipeline IDs,
    // the uniform ring and guest mappings stable until all readers have joined.
    void BeginConstantSnapshot(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources,
                               const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user);
    void FinishConstantSnapshot();

    void ClearPendingVtxCopies() { pending_vtx_copies_.clear(); }
    void QueuePendingVtxCopy(uint8_t* dst, const uint8_t* src, size_t sz) {
        constexpr size_t kChunk = 131072u; // split large dynamic VBs into 128 KiB parallel chunks
        size_t off = 0;
        while (off < sz) {
            const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
            pending_vtx_copies_.push_back({dst + off, src + off, static_cast<uint32_t>(take)});
            off += take;
        }
    }
    void QueuePendingVtxZero(uint8_t* dst, size_t sz) {
        constexpr size_t kChunk = 131072u;
        size_t off = 0;
        while (off < sz) {
            const size_t take = (sz - off < kChunk) ? (sz - off) : kChunk;
            pending_vtx_copies_.push_back({dst + off, nullptr, static_cast<uint32_t>(take)});
            off += take;
        }
    }

    struct ResolveTiming {
        uint64_t constants, compute, parallel, serial, relocation, snapshot, moved;
    };
    ResolveTiming LastResolveTiming() const { return resolve_timing_; }
    uint64_t CollectCompileTime() { return pipe_cache_.CollectCompileTime(); }
    uint32_t PendingShaderCompileCount() const {
        return async_outstanding_atomic_.load(std::memory_order_relaxed) +
               bg_aco_outstanding_atomic_.load(std::memory_order_relaxed);
    }
    uint32_t CachedPipelineCount() const {
        return static_cast<uint32_t>(pipe_cache_.EntryCount());
    }
    const TextureCache::FrameUploadStats GetTexUploadStats() const { return tex_cache_.GetFrameUploadStats(); }
    void SetPerfOverlay(ui::PerfOverlay* ov) { perf_overlay_ = ov; }
    void SetDebugState(DebugControlState* dbg) { dbg_state_ = dbg; }
    using PresentPaceFn = void (*)(uint64_t target_tick, void* user);
    using PresentDoneFn = void (*)(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user);
    void SetPresentPaceHook(PresentPaceFn fn, void* user) {
        present_pace_fn_ = fn;
        present_pace_user_ = user;
    }
    void SetPresentDoneHook(PresentDoneFn fn, void* user) {
        present_done_fn_ = fn;
        present_done_user_ = user;
    }
    void SetNextPresentPaceTick(uint64_t tick, uint64_t pres_seq = 0) {
        next_present_pace_tick_ = tick;
        next_present_seq_ = pres_seq;
    }
    void FlushPendingPresents();
    void SetForcePassDump(bool en) { force_pass_dump_ = en; }
    void SetForceReadback(bool en) { force_readback_ = en; }
    void SetForceSsboBlockHash(bool en) { force_ssbo_block_hash_ = en; }
    uint64_t LastRbHashSkippedBlocks() const { return last_rb_hash_skipped_blocks_; }
    uint64_t LastRbHashCheckedBlocks() const { return last_rb_hash_checked_blocks_; }
#ifdef MARIACHII_HOST_BUILD
    uint64_t TestEnsureGwSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false) {
        return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, true,
                                     translate_va, user, nullptr, translate_span, false, exact_size);
    }
    uint64_t TestEnsureRoSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                              uint64_t (*translate_va)(uint64_t, void*), void* user,
                              TranslateSpanFn translate_span = nullptr, bool exact_size = false) {
        return ResolvePersistentSsbo(fastmem_base, ssbo_gva, want_sz, false,
                                     translate_va, user, nullptr, translate_span, false, exact_size);
    }
    uint32_t TestCountGwSsbosCovering(uint64_t gva) const {
        uint32_t cnt = 0;
        for (const uint32_t idx : gpu_written_ssbo_indices_) {
            if (idx >= ssbo_entries_.size()) continue;
            const auto& e = ssbo_entries_[idx];
            if (e.gpu_written && e.host_va[0] != 0 && gva >= e.guest_va && gva < e.guest_va + e.size) {
                ++cnt;
            }
        }
        return cnt;
    }
    uint32_t TestReadSsboPoolU32(uint64_t hva) const {
        if (!ssbo_pool_.MappedBase() || hva < ssbo_pool_.GpuBase()) return 0u;
        const uint64_t off = hva - ssbo_pool_.GpuBase();
        if (off + 4u > ssbo_pool_.Capacity()) return 0u;
        uint32_t v = 0u;
        std::memcpy(&v, ssbo_pool_.MappedBase() + off, 4u);
        return v;
    }
#endif
    // The presented pass renders into a pool target in its own format and is blitted to the output (the WSI
    // image, or the readback image when headless); otherwise it draws straight into the output image.
    // Largest pass target `pass_image` can return; the host tools also want 2560x1440 16-bit float targets.
#ifdef MARIACHII_HOST_BUILD
    static constexpr size_t kPassImageBytes = 1ull << 30; // room for every pass target of a frame (pass_image all)
#else
    static constexpr size_t kPassImageBytes = static_cast<size_t>(kRtWidth) * kRtHeight * 4u;
#endif
    // pass_image with VA = UINT64_MAX: every 2D colour target and compute-written 2D image of the frame, in
    // order, inside the readback buffer.
    struct PassImageEntry {
        uint32_t pass = 0, rt = 0, width = 0, height = 0; // compute: dispatch index and binding
        VkFormat format = VK_FORMAT_UNDEFINED;
        bool compute = false;
        uint64_t va = 0, offset = 0, bytes = 0;
        VkImageAspectFlags aspect = VK_IMAGE_ASPECT_COLOR_BIT;
        uint32_t layer = 0, mip = 0;
#ifdef MARIACHII_HOST_BUILD
        uint32_t after_draws = 0;
#endif
    };
    const std::vector<PassImageEntry>& AllPassImages() const { return all_pass_images_; }
    const uint8_t* ReadbackBytes() const { return readback_buf_.MappedBase(); }
    bool BlitsPresent() const {
        return ctx_ != nullptr && ((ctx_->has_swapchain && ctx_->swapchain_can_transfer_dst) || force_readback_);
    }
    const uint32_t* ReadbackRgbaPtr() const {
        return reinterpret_cast<const uint32_t*>(readback_buf_.MappedBase());
    }
    VkFormat ReadbackFormat() const { return rt_format_; }
    void SetTextureDetail(uint32_t mode) { tex_cache_.SetTextureDetail(mode); }
    void SetTextureVramBudgetMiB(uint32_t mib) { tex_cache_.SetSoftVramBudgetMiB(mib); }
    uint32_t TextureVramMiB() const { return static_cast<uint32_t>(tex_cache_.VramBytes() / (1024ull * 1024ull)); }
    bool HasVk13DynState() const { return ctx_ != nullptr && ctx_->has_vk13_dyn_state; }
    bool HasDynVertexInput() const { return ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state; }
    uint32_t Eds3DynMask() const { return ctx_ != nullptr ? ctx_->Eds3DynMask() : 0u; }

    void NotifySparseTextureMaps(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        tex_cache_.NotifySparseRangesMapped(ranges, count);
    }

    void MarkNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        if (!ranges || count == 0u) return;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t lo = ranges[i].first;
            const uint64_t sz = ranges[i].second;
            if (sz == 0u || lo > UINT64_MAX - sz) continue;
            uint64_t hi = lo + sz;
            uint64_t nlo = lo;
            auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                       std::pair<uint64_t, uint64_t>{nlo, 0ull});
            if (it != native_order_ranges_.begin() && std::prev(it)->second >= nlo) --it;
            auto first = it;
            while (it != native_order_ranges_.end() && it->first <= hi) {
                if (it->first < nlo) nlo = it->first;
                if (it->second > hi) hi = it->second;
                ++it;
            }
            if (first != it) {
                first->first = nlo;
                first->second = hi;
                native_order_ranges_.erase(std::next(first), it);
            } else {
                if (native_order_ranges_.size() >= 4096u) native_order_ranges_.clear();
                native_order_ranges_.insert(first, {nlo, hi});
            }
        }
    }

    void ClearNativeOrderRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
        if (native_order_ranges_.empty() || !ranges || count == 0u) return;
        for (size_t i = 0; i < count; ++i) {
            const uint64_t lo = ranges[i].first;
            const uint64_t sz = ranges[i].second;
            if (sz == 0u || lo > UINT64_MAX - sz) continue;
            const uint64_t hi = lo + sz;
            auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                       std::pair<uint64_t, uint64_t>{lo, 0ull});
            if (it != native_order_ranges_.begin() && std::prev(it)->second > lo) --it;
            while (it != native_order_ranges_.end() && it->first < hi) {
                if (it->first < lo && it->second > hi) {
                    const uint64_t tail_hi = it->second;
                    it->second = lo;
                    native_order_ranges_.insert(std::next(it), {hi, tail_hi});
                    break;
                }
                if (it->first < lo) {
                    it->second = lo;
                    ++it;
                } else if (it->second > hi) {
                    it->first = hi;
                    break;
                } else {
                    it = native_order_ranges_.erase(it);
                }
            }
        }
    }

    bool IsNativeOrderRange(uint64_t gva, uint64_t size = 1u) const {
        if (native_order_ranges_.empty() || size == 0u || gva > UINT64_MAX - size) return false;
        const uint64_t hi = gva + size;
        auto it = std::lower_bound(native_order_ranges_.begin(), native_order_ranges_.end(),
                                   std::pair<uint64_t, uint64_t>{gva, 0ull});
        if (it != native_order_ranges_.begin() && std::prev(it)->second > gva) return true;
        return it != native_order_ranges_.end() && it->first < hi;
    }

    void InvalidateTextureRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count,
                                 bool unlink_stale_rts = false, bool evict_ssbos = false) {
        ClearNativeOrderRanges(ranges, count);
        bool any = (tex_cache_.InvalidateRanges(ranges, count) > 0u);
        if (ranges != nullptr && count > 0u) {
            const uint64_t cur_frame = wsi_frames_presented_ + 1ull;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                const uint64_t rva = rt_pool_[s].rt_va;
                if (rva == 0ull || rt_pool_[s].image == VK_NULL_HANDLE) continue;
                const bool unlink_this = unlink_stale_rts && rt_pool_[s].last_used_frame < cur_frame;
                const bool mark_seed = rt_pool_[s].cpu_seeded_storage;
                if (!unlink_this && !mark_seed) continue;
                const uint64_t bytes = (rt_pool_[s].cpu_seed_bytes > 0ull)
                                           ? rt_pool_[s].cpu_seed_bytes
                                           : rt_pool_[s].PayloadBytes();
                for (size_t i = 0; i < count; ++i) {
                    const auto [lo, size] = ranges[i];
                    if (size && (rva >= lo ? rva - lo < size : lo - rva < bytes)) {
                        if (unlink_this) {
                            rt_pool_[s].rt_va = 0ull;
                            rt_pool_[s].cpu_seeded_storage = false;
                            rt_pool_[s].cpu_seed_dirty = false;
                            rt_pool_[s].tex.gpu_va = 0ull;
                            rt_pool_[s].tex_unorm.gpu_va = 0ull;
                            rt_pool_[s].tex_e5b9g9r9.gpu_va = 0ull;
                            rt_pool_[s].tex_r32_uint.gpu_va = 0ull;
                            any = true;
                        } else if (mark_seed) {
                            rt_pool_[s].cpu_seed_dirty = true;
                        }
                        break;
                    }
                }
            }
            if (unlink_stale_rts) {
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    auto& vl = vol_pool_[vs];
                    if (vl.gpu_va == 0ull || vl.image == VK_NULL_HANDLE || vl.last_used_frame >= cur_frame) continue;
                    const uint64_t vva = vl.gpu_va;
                    uint64_t vbytes = 512ull;
                    if (vl.layer_stride > 0ull && vl.tex_type != 2u) {
                        const uint64_t nl = (vl.array_layers > 0u) ? static_cast<uint64_t>(vl.array_layers) : 1ull;
                        const uint64_t fb = (vl.face_bytes > 0ull && vl.face_bytes < vl.layer_stride)
                                                ? vl.face_bytes
                                                : vl.layer_stride;
                        vbytes = std::max<uint64_t>(512ull, (nl - 1ull) * vl.layer_stride + fb);
                    } else {
                        const uint32_t vd = (vl.tex_type == 2u && vl.depth > 0u) ? vl.depth : 1u;
                        const uint32_t vl_arr = (vl.tex_type == 2u) ? 1u : ((vl.array_layers > 0u) ? vl.array_layers : 1u);
                        const uint32_t vm = (vl.mip_levels > 0u) ? vl.mip_levels : 1u;
                        vbytes = std::max<uint64_t>(
                            512ull, ComputeBlockLinearSurfaceBytes(vl.width, vl.height, vd, vl_arr, vm,
                                                                   SurfaceFormatBpp(vl.format)));
                    }
                    for (size_t i = 0; i < count; ++i) {
                        const auto [lo, size] = ranges[i];
                        if (size && (vva >= lo ? vva - lo < size : lo - vva < vbytes)) {
                            vl.gpu_va = 0ull;
                            vl.tex.gpu_va = 0ull;
                            any = true;
                            break;
                        }
                    }
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    auto& dl = depth_pool_[ds];
                    if (dl.zeta_va == 0ull || dl.image == VK_NULL_HANDLE || dl.last_used_frame >= cur_frame) continue;
                    const uint64_t dva = dl.zeta_va;
                    const uint64_t dbytes = std::max<uint64_t>(
                        512ull, static_cast<uint64_t>(dl.width) * dl.height *
                                    (dl.layers > 0u ? dl.layers : 1u) *
                                    (dl.vk_fmt == VK_FORMAT_D16_UNORM ? 2ull : 4ull));
                    for (size_t i = 0; i < count; ++i) {
                        const auto [lo, size] = ranges[i];
                        if (size && (dva >= lo ? dva - lo < size : lo - dva < dbytes)) {
                            dl.zeta_va = 0ull;
                            dl.tex.gpu_va = 0ull;
                            dl.tex_array.gpu_va = 0ull;
                            any = true;
                            break;
                        }
                    }
                }
            }
            if (evict_ssbos) {
                if (EvictRemappedSsbos(ranges, count)) any = true;
            }
        }
        if (any) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
    }
    bool EvictRemappedSsbos(const std::pair<uint64_t, uint64_t>* ranges, size_t count);

    void SetDirtyPageTable(uint8_t* dirty_pages) { guest_dirty_pages_ = dirty_pages; }
    void SetDirtyPageRing(uint8_t* const tables[4]) {
        for (int i = 0; i < 4; ++i) dirty_ring_[i] = tables[i];
        use_dirty_ring_ = (tables[0] != nullptr && tables[1] != nullptr &&
                           tables[2] != nullptr && tables[3] != nullptr);
        guest_dirty_pages_ = tables[0];
    }
    void SetCurrentDirtyTableIndex(uint32_t idx) {
        cur_dirty_ring_idx_ = idx & 3u;
        dirty_snapshot_active_ = false;
    }
    void BeginDirtyPageSnapshot() {
        if (dirty_snapshot_active_) return;
        dirty_snapshot_active_ = true;
        SnapshotAndPromoteDirtyPages();
    }
    uint64_t ReadbackRevision() const { return readback_revision_.load(std::memory_order_acquire); }
    template<class Fn>
    bool TryReadGuestVersion(uint64_t revision, Fn fn) {
        std::unique_lock<std::mutex> lk(ssbo_drain_mtx_, std::try_to_lock);
        if (!lk || revision != ReadbackRevision()) return false;
        fn();
        return true;
    }
    inline bool HasDirtyPageTracking() const {
        return use_dirty_ring_ ? (dp_cur_ != nullptr && dp_prev_ != nullptr) : (guest_dirty_pages_ != nullptr);
    }
    static inline bool AnyNonZeroBytes(const uint8_t* p, uint32_t n) {
        uint32_t i = 0;
#ifdef __AVX2__
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            if (!_mm256_testz_si256(v, v)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8u);
            if (w != 0ull) return true;
        }
        for (; i < n; ++i) {
            if (__atomic_load_n(&p[i], __ATOMIC_RELAXED) != 0u) return true;
        }
        return false;
    }
    static inline bool AnyNonZeroBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
        uint32_t i = 0;
#ifdef __AVX2__
        for (; i + 32u <= n; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i vo = _mm256_or_si256(va, vb);
            if (!_mm256_testz_si256(vo, vo)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t wa = 0, wb = 0;
            std::memcpy(&wa, a + i, 8u);
            std::memcpy(&wb, b + i, 8u);
            if ((wa | wb) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if ((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) != 0u) return true;
        }
        return false;
    }
    // CPU-write-only dirty page scan (tests bits 0..1; ignores bit 2 = GPU SSBO readback).
    static inline bool AnyCpuDirtyBytes(const uint8_t* p, uint32_t n) {
        constexpr uint64_t kMask64 = 0x0303030303030303ull;
        uint32_t i = 0;
#ifdef __AVX2__
        const __m256i m256 = _mm256_set1_epi8(0x03);
        for (; i + 32u <= n; i += 32u) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p + i));
            if (!_mm256_testz_si256(v, m256)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8u);
            if ((w & kMask64) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if ((__atomic_load_n(&p[i], __ATOMIC_RELAXED) & 3u) != 0u) return true;
        }
        return false;
    }
    static inline bool AnyCpuDirtyBytesOr(const uint8_t* a, const uint8_t* b, uint32_t n) {
        constexpr uint64_t kMask64 = 0x0303030303030303ull;
        uint32_t i = 0;
#ifdef __AVX2__
        const __m256i m256 = _mm256_set1_epi8(0x03);
        for (; i + 32u <= n; i += 32u) {
            const __m256i va = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(a + i));
            const __m256i vb = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(b + i));
            const __m256i vo = _mm256_or_si256(va, vb);
            if (!_mm256_testz_si256(vo, m256)) return true;
        }
#endif
        for (; i + 8u <= n; i += 8u) {
            uint64_t wa = 0, wb = 0;
            std::memcpy(&wa, a + i, 8u);
            std::memcpy(&wb, b + i, 8u);
            if (((wa | wb) & kMask64) != 0ull) return true;
        }
        for (; i < n; ++i) {
            if (((__atomic_load_n(&a[i], __ATOMIC_RELAXED) | __atomic_load_n(&b[i], __ATOMIC_RELAXED)) & 3u) != 0u) return true;
        }
        return false;
    }
    inline bool IsCpuDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        const bool may_alias = !frame_hw_aliases_.empty() &&
                               cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_;
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(!may_alias && cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                if (use_dirty_ring_) return AnyCpuDirtyBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
                return AnyCpuDirtyBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
            }
        }
        constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
        uint64_t pg = cpu_va & ~kMask;
        const uint64_t end_pg = end_va & ~kMask;
        while (pg <= end_pg) {
            if (IsCpuDirtyPage(pg)) return true;
            pg += cpu::kDirtyPageSize;
        }
        return false;
    }
    inline bool IsDirtyPageRange(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        const bool may_alias = !frame_hw_aliases_.empty() &&
                               cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_;
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(!may_alias && cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                if (use_dirty_ring_) return AnyNonZeroBytesOr(dp_cur_ + idx0, dp_prev_ + idx0, static_cast<uint32_t>(cnt));
                return AnyNonZeroBytes(guest_dirty_pages_ + idx0, static_cast<uint32_t>(cnt));
            }
        }
        constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
        uint64_t pg = cpu_va & ~kMask;
        const uint64_t end_pg = end_va & ~kMask;
        while (pg <= end_pg) {
            if (IsDirtyPage(pg)) return true;
            pg += cpu::kDirtyPageSize;
        }
        return false;
    }
    inline bool IsDirtyPageRangeCurFrame(uint64_t cpu_va, uint64_t sz) const {
        if (!HasDirtyPageTracking() || sz == 0ull) return false;
        const uint64_t end_va = cpu_va + sz - 1ull;
        const bool may_alias = !frame_hw_aliases_.empty() &&
                               cpu_va < frame_hw_alias_max_ && end_va >= frame_hw_alias_min_;
        const uint64_t s0 = cpu_va >> cpu::kDirtyPageShift;
        const uint64_t s1 = end_va >> cpu::kDirtyPageShift;
        const uint64_t cnt = (s1 - s0) + 1ull;
        if (__builtin_expect(!may_alias && cnt <= cpu::kDirtyPageEntries, 1)) {
            const uint32_t idx0 = static_cast<uint32_t>(s0 & cpu::kDirtyPageMask);
            if (idx0 + cnt <= cpu::kDirtyPageEntries) {
                const uint8_t* tab = use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_;
                return AnyNonZeroBytes(tab + idx0, static_cast<uint32_t>(cnt));
            }
        }
        constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
        uint64_t pg = cpu_va & ~kMask;
        const uint64_t end_pg = end_va & ~kMask;
        while (pg <= end_pg) {
            if (IsDirtyPageCurFrame(pg)) return true;
            pg += cpu::kDirtyPageSize;
        }
        return false;
    }
    void AddHwAliasRange(uint64_t dst, uint64_t src, uint64_t size) {
        if (size == 0u || dst == src) return;
        std::lock_guard<std::mutex> lk(hw_alias_mtx_);
        hw_aliases_.push_back({dst, src, size});
    }
    void RemoveHwAliasRange(uint64_t dst, uint64_t size) {
        if (size == 0u) return;
        std::lock_guard<std::mutex> lk(hw_alias_mtx_);
        const uint64_t end = dst + size;
        size_t w = 0;
        for (size_t i = 0; i < hw_aliases_.size(); ++i) {
            const auto& r = hw_aliases_[i];
            if (r.dst < end && r.dst + r.size > dst) continue;
            hw_aliases_[w++] = r;
        }
        hw_aliases_.resize(w);
    }

    // Decodes Switch 2 TIC entries for all draws in a frame, uploading any new textures to RADV.
    using GuestSnapDoneFn = void (*)(void* user);
    void ResolveDrawTextures(const uint8_t* fastmem_base,
                             std::vector<PassBatch>& passes,
                             const std::vector<DrawPacket>& draws,
                             std::vector<DrawResources>& draw_res,
                             uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                             void* user,
                             std::vector<ComputeDispatchPacket>* computes = nullptr,
                             TranslateSpanFn translate_span = nullptr,
                             TranslateSpanWorkerFn translate_span_ts = nullptr,
                             GuestSnapDoneFn on_guest_snap_done = nullptr,
                             const std::vector<GpuCopyPacket>* gpu_copies = nullptr,
                             const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals = nullptr,
                             void (*publish_geometry)(void*) = nullptr,
                             struct ConstantPlan* constants = nullptr);

    // Compiles and resolves resources (UBOs, SSBOs, SampledImages, StorageImages) for KeplerCompute dispatches.
    void ResolveComputeDispatches(const uint8_t* fastmem_base,
                                  std::vector<ComputeDispatchPacket>& computes,
                                  uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                  void* user,
                                  bool* io_cb_open = nullptr,
                                  TranslateSpanFn translate_span = nullptr,
                                  bool defer_gw_sync = false,
                                  TranslateSpanWorkerFn translate_span_ts = nullptr);

private:
    struct Worker {
        ParallelRecorder* owner = nullptr;
        uint32_t id = 0;
        pthread_t thread{};
        bool running = false;
        VkCommandPool pools[kFramesInFlight]{};
        VkCommandBuffer sec_cbs[kFramesInFlight][kMaxSecCbsPerWorker]{};
        uint32_t sec_cb_allocated[kFramesInFlight]{};
        static constexpr size_t kCisCacheSize = 1024;
        struct CisCacheEntry {
            VkImageView view = VK_NULL_HANDLE;
            VkSampler sampler = VK_NULL_HANDLE;
            uint32_t epoch = 0;
            uint8_t bytes[96]{};
        };
        static constexpr size_t kBufCacheSize = 512;
        struct BufCacheEntry {
            uint64_t va = 0;
            uint32_t range = 0;
            uint32_t type = 0; // 1=UBO, 2=SSBO
            uint8_t bytes[32]{};
        };
        static constexpr size_t kDescSetCacheSize = 256;
        struct DescSetCacheEntry {
            uint64_t hash = 0;
            uint32_t pipe_id = 0;
            uint32_t src_draw_idx = 0;
            uint32_t desc_off = 0;
            uint32_t epoch = 0;
        };
        CisCacheEntry cis_cache[kCisCacheSize]{};
        BufCacheEntry buf_cache[kBufCacheSize]{};
        DescSetCacheEntry desc_set_cache[kDescSetCacheSize]{};
    };
    Worker::BufCacheEntry primary_buf_cache_[Worker::kBufCacheSize]{};

    enum class WorkerJobKind : uint32_t {
        RecordPasses = 0,
        CopyCbufsAndRefreshSsbos = 1,
        ResolveTextures = 2,
        CustomFor = 3,
        SnapshotConstants = 4,
        BgRefreshSsbos = 5,
    };
    void DispatchWorkers(WorkerJobKind kind, uint32_t worker_count = kMaxWorkers);
    void BeginWorkerJob(WorkerJobKind kind, uint32_t worker_count);
    void JoinWorkerJob(uint32_t worker_count);
    void PrepareDeferredConstants(const std::vector<DrawPacket>& draws, std::vector<DrawResources>& resources);
    void CopyDeferredConstants(uint32_t wid);
    void BeginBgSsboRefresh(const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user, uint32_t cur_frame,
                            const std::vector<DrawPacket>* chain_draws = nullptr,
                            std::vector<DrawResources>* chain_resources = nullptr,
                            struct ConstantPlan* chain_constants = nullptr);
    void JoinBgSsboRefresh();
    void RunWorkerBgRefreshSsbos(Worker& w);
    void CopyVertexTransfers();
    void RunWorkerCopyAndRefresh(Worker& w);
    void RunWorkerResolveTextures(Worker& w);

    bool CreateRenderTarget();
    bool EnsureRtSlotSize(uint32_t s, uint32_t w, uint32_t h,
                          VkFormat want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                          bool allow_pool_evict = true);
    bool EnsureDepthSlot(uint32_t s, uint32_t w, uint32_t h, uint32_t layers,
                         VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT);
    struct VolumeTarget {
        int slot = -1;
        uint32_t layer = 0, mip = 0;
        bool layered = false;
    };
    VolumeTarget FindVolumeTarget(uint64_t va, const PassBatch& pass, uint32_t attachment) const;
    int FindOrAllocVolSlot(uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                           uint32_t tex_type, VkFormat fmt = VK_FORMAT_R16G16B16A16_SFLOAT,
                           uint64_t stride = 0, uint32_t req_mips = 1u);
    int CreateVolSlot(uint32_t s, uint64_t gpu_va, uint32_t w, uint32_t h, uint32_t depth,
                      uint32_t tex_type, VkFormat fmt, uint32_t req_mips = 1u);
    int CreateDepthArraySlot(uint32_t s, uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers,
                             uint32_t mips, uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    void DestroyVolSlot(uint32_t s);
    void DestroyDepthSlot(uint32_t s);
    void DestroyRtSlotImmediate(uint32_t s);
    void RetireRtSlot(uint32_t s, uint64_t retire_frame);
    void RetireDepthSlot(uint32_t s, uint64_t cur_frame);
    void RetireVolSlot(uint32_t s, uint64_t cur_frame);
    void SyncRtArenaMemoryAccount() const;
    bool AllocRtMemory(uint64_t size, uint64_t align, uint32_t mem_type,
                       VkDeviceMemory* out_mem, int32_t* out_arena_id,
                       uint64_t* out_arena_off, uint64_t* out_arena_sz);
    void FreeRtMemory(VkDeviceMemory mem, int32_t arena_id, uint64_t arena_off, uint64_t arena_sz);
    void ReapQuiescentRtArenaImages(uint64_t cur_rt_frame);
    uint64_t ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva, uint32_t want_sz,
                                   bool is_written, uint64_t (*translate_va)(uint64_t, void*), void* user,
                                   uint32_t* out_sz, TranslateSpanFn translate_span = nullptr,
                                   bool defer_gw_sync = false, bool exact_size = false,
                                   bool is_xfb = false);
    bool EnsureMeshArena();
    bool CreateDepthTarget();
    bool EnsureDefaultDepthSize(uint32_t w, uint32_t h);
    bool CreatePipeline();
    struct ChunkOccSubSpan {
        uint32_t start_draw = 0;
        uint32_t end_draw = 0;
        uint32_t qslot = 0;
    };
    void RecordSecondaryChunk(Worker& w, uint32_t ci, uint32_t& local_cb, uint32_t fslot, bool pool_ok,
                              const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws,
                              const DrawResources* res_base);
    void RecordPassDraws(VkCommandBuffer cb, const PassBatch& pass,
                         const DrawPacket* draws, const DrawResources* draw_res,
                         uint32_t draw_count, bool is_secondary, Worker* worker = nullptr,
                         uint32_t global_first_draw = 0,
                         const ChunkOccSubSpan* occ_subspans = nullptr,
                         uint32_t occ_subspan_cnt = 0);
    void WorkerLoop(Worker& w);
    static void* WorkerEntry(void* arg);

    VkContext* ctx_ = nullptr;
    VkImage rt_image_ = VK_NULL_HANDLE;
    VkDeviceMemory rt_mem_ = VK_NULL_HANDLE;
    VkImageView rt_view_ = VK_NULL_HANDLE;
    bool rt_initialized_layout_ = false;
    VkImage depth_image_ = VK_NULL_HANDLE;
    VkDeviceMemory depth_mem_ = VK_NULL_HANDLE;
    VkImageView depth_view_ = VK_NULL_HANDLE;
    uint32_t depth_width_ = 0;
    uint32_t depth_height_ = 0;
    bool depth_initialized_layout_ = false;

    VkDescriptorSetLayout desc_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline pipeline_ = VK_NULL_HANDLE;
    size_t desc_set_size_ = 0;
    size_t desc_binding0_off_ = 0;
    size_t desc_stride_ = 64;
    size_t desc_align_ = 64;
    // Per-draw packed byte offset inside the current frame's half of desc_buf_ (UINT32_MAX if full).
    std::vector<uint32_t> draw_desc_off_;
    size_t draw_desc_bytes_ = 0;
    // Work skipped because the frame's half of desc_buf_ was full.
    // Counted by the recording threads, reported and reset in BeginFrameSlot.
    std::atomic<uint32_t> desc_skip_draws_{0};
    std::atomic<uint32_t> desc_skip_computes_{0};
    std::atomic<uint32_t> desc_skip_mesh_{0};
    uint32_t desc_skip_frames_ = 0;

    DeviceBumpBuffer ubo_ring_{};
    DeviceBumpBuffer vtx_ring_{};
    DeviceBumpBuffer desc_buf_{};
    DeviceBumpBuffer readback_buf_{};
    DeviceBumpBuffer ssbo_pool_{};
    DeviceBumpBuffer mesh_arena_{};
    size_t task_arena_peak_bytes_ = 0;
    size_t task_arena_window_peak_bytes_ = 0;
    uint32_t task_arena_window_frames_ = 0;
    DeviceBumpBuffer mesh_counter_{};
    static constexpr size_t kMeshCountersPerSlot = 256;
    size_t MeshCounterStride() const {
        // Each pass counter is a separate SSBO, including the four-byte atomic.
        const size_t alignment = ctx_->props.limits.minStorageBufferOffsetAlignment;
        return alignment > sizeof(uint32_t) ? alignment : sizeof(uint32_t);
    }
    std::atomic<size_t> static_vtx_bank_size_{0};
    std::atomic<size_t> static_vtx_bank_used_[2]{{0}, {0}};
    VkDescriptorSetLayout mesh_ind_prep_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_ind_prep_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_ind_prep_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_ind_prep_off_[2]{};
    VkDeviceSize mesh_ind_prep_desc_size_ = 64;
    VkDescriptorSetLayout mesh_dist_atomic_dlayout_ = VK_NULL_HANDLE;
    VkPipelineLayout mesh_dist_atomic_layout_ = VK_NULL_HANDLE;
    VkPipeline mesh_dist_atomic_pipe_ = VK_NULL_HANDLE;
    VkDeviceSize mesh_dist_atomic_off_[4]{};
    VkDeviceSize mesh_dist_atomic_desc_size_ = 128;

    static constexpr size_t kMeshArenaBytes = 160ull * 1024 * 1024;
    static constexpr size_t kIndClampSlotBytes = 2ull * 1024 * 1024;
    static constexpr size_t kIndClampJobsBase = 64u;
    static constexpr size_t kIndClampOutBase = 524288u;
    static constexpr uint32_t kMaxIndClampCmds = 32760u;
    struct IndClampJob {
        uint64_t src_va;
        uint32_t dst_word_off;
        uint32_t index_capacity;
    };
    struct IndClampPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint64_t state_va;
        uint32_t job_count;
        uint32_t limit_x, limit_y, limit_z;
    };
    static_assert(sizeof(IndClampJob) == 16 && sizeof(IndClampPushConsts) == 40);
    static_assert(kIndClampJobsBase + kMaxIndClampCmds * sizeof(IndClampJob) <= kIndClampOutBase);
    static_assert(kIndClampOutBase + kMaxIndClampCmds * 32u <= kIndClampSlotBytes);
    DeviceBumpBuffer ind_clamp_buf_{};
    VkPipelineLayout ind_clamp_layout_ = VK_NULL_HANDLE;
    VkPipeline ind_clamp_pipe_ = VK_NULL_HANDLE;
    std::vector<uint32_t> ind_draw_off_;
    std::vector<uint32_t> pass_ind_job_first_;
    std::vector<uint32_t> pass_ind_job_count_;
    uint32_t ind_clamp_cursor_ = 0;
    uint32_t ind_clamp_frames_ = 0;
    uint32_t last_ind_clamped_count_ = 0;

    static constexpr uint32_t kSsboHashBlockShift = 10u; // 1024 u32 words = 4 KiB
    static constexpr uint32_t kSsboHashBlockWords = 1u << kSsboHashBlockShift;
    static constexpr uint32_t kMaxSsboHashBlocks = 32768u; // up to 128 MiB of readback SSBOs per frame
    static constexpr uint32_t kSsboHashMinWords = 16384u;  // 64 KiB threshold for GPU hash dispatch
    static constexpr size_t kSsboHashJobsBase = 0u;
    static constexpr size_t kSsboHashOutBase = static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    static constexpr size_t kSsboHashSlotBytes = kSsboHashOutBase + static_cast<size_t>(kMaxSsboHashBlocks) * 16u;
    struct SsboHashJob {
        uint64_t src_va;
        uint32_t word_count;
        uint32_t pad;
    };
    struct SsboHashPushConsts {
        uint64_t jobs_va;
        uint64_t out_va;
        uint32_t job_count;
        uint32_t pad0;
    };
    struct SsboHashEntryMeta {
        uint32_t entry_idx;
        size_t host_off;
        uint32_t first_job;
        uint32_t block_count;
        uint32_t word_count;
    };
    struct SsboBlockDigest {
        uint32_t h[4]{};
        bool valid = false;
    };
    static_assert(sizeof(SsboHashJob) == 16 && sizeof(SsboHashPushConsts) == 24);
    DeviceBumpBuffer ssbo_hash_buf_{};
    VkPipelineLayout ssbo_hash_layout_ = VK_NULL_HANDLE;
    VkPipeline ssbo_hash_pipe_ = VK_NULL_HANDLE;
    std::vector<SsboHashEntryMeta> ssbo_hash_meta_[kFramesInFlight];
    uint32_t ssbo_hash_job_count_[kFramesInFlight]{};
    bool force_ssbo_block_hash_ = false;
    uint64_t last_rb_hash_skipped_blocks_ = 0;
    uint64_t last_rb_hash_checked_blocks_ = 0;

    static constexpr size_t kSsboCacheBuckets = 65536;
    static constexpr uint8_t kSsboWordGpuWrote = 1u << 0;
    static constexpr uint8_t kSsboWordCpuWrote = 1u << 1;
    static constexpr uint8_t kSsboWordCpuZeroReset = 1u << 2;
    static constexpr uint8_t kSsboWordForceDmaReadback = 1u << 3;
    static constexpr uint32_t kLargeSsboPageShift = 12u; // 4 KiB pages (matches kSsboHashBlockShift == 10 words)
    static constexpr uint32_t kLargeSsboPageBytes = 1u << kLargeSsboPageShift;
    static constexpr uint32_t kLargeSsboPageWords = kLargeSsboPageBytes / 4u;
    static constexpr uint32_t kMaxLargeShadowPages = 2048u; // up to 8 MiB tracked per >512 KiB GW SSBO
    struct LargeSsboPageShadow {
        uint32_t page_idx = 0;
        uint32_t word_count = 0;
        uint32_t shadow_words[kLargeSsboPageWords]{};
        uint32_t gpu_words[kLargeSsboPageWords]{};
        uint8_t shadow_flags[kLargeSsboPageWords]{};
        SsboBlockDigest block_hash{};
    };
    struct LargeSsboShadowTable {
        std::vector<std::unique_ptr<LargeSsboPageShadow>> pages; // sorted by page_idx

        LargeSsboPageShadow* FindPage(uint32_t page_idx) const {
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            return (it != pages.end() && (*it)->page_idx == page_idx) ? it->get() : nullptr;
        }
        bool HasRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size) const {
            if (pages.size() >= kMaxLargeShadowPages) return true;
            if (byte_len == 0u || byte_off >= entry_size) return true;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return true;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            auto it = std::lower_bound(
                pages.begin(), pages.end(), p0,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            for (uint32_t p = p0; p <= p1; ++p, ++it) {
                if (it == pages.end() || (*it)->page_idx != p) return false;
            }
            return true;
        }
        LargeSsboPageShadow* EnsurePage(uint32_t page_idx, uint32_t entry_words,
                                        const uint8_t* pool_entry_base, bool* out_created = nullptr) {
            if (out_created) *out_created = false;
            const uint32_t base_w = page_idx << (kLargeSsboPageShift - 2u);
            if (base_w >= entry_words) return nullptr;
            auto it = std::lower_bound(
                pages.begin(), pages.end(), page_idx,
                [](const std::unique_ptr<LargeSsboPageShadow>& p, uint32_t idx) { return p->page_idx < idx; });
            if (it != pages.end() && (*it)->page_idx == page_idx) {
                return it->get();
            }
            if (pages.size() >= kMaxLargeShadowPages) return nullptr;
            auto pg = std::make_unique<LargeSsboPageShadow>();
            pg->page_idx = page_idx;
            const uint32_t rem = entry_words - base_w;
            pg->word_count = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
            if (pool_entry_base != nullptr) {
                std::memcpy(pg->shadow_words, pool_entry_base + static_cast<size_t>(base_w) * 4u,
                            static_cast<size_t>(pg->word_count) * 4u);
                std::memcpy(pg->gpu_words, pg->shadow_words, static_cast<size_t>(pg->word_count) * 4u);
            }
            LargeSsboPageShadow* raw = pg.get();
            pages.insert(it, std::move(pg));
            if (out_created) *out_created = true;
            return raw;
        }
        void EnsureRange(uint64_t byte_off, uint32_t byte_len, uint32_t entry_size, const uint8_t* pool_entry_base) {
            if (byte_len == 0u || byte_off >= entry_size) return;
            const uint64_t end = std::min<uint64_t>(entry_size, byte_off + byte_len);
            if (end - byte_off > 2097152u) return;
            const uint32_t entry_words = entry_size / 4u;
            const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
            const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
            for (uint32_t p = p0; p <= p1; ++p) {
                if (!EnsurePage(p, entry_words, pool_entry_base)) break;
            }
        }
    };
    struct PersistentSsboEntry {
        uint64_t guest_va = 0;
        uint64_t host_va[kFramesInFlight]{};
        size_t host_off[kFramesInFlight]{};
        uint32_t size = 0;
        uint32_t pool_sz = 0;
        uint32_t last_upload_frame[kFramesInFlight]{};
        uint32_t last_checked_frame = 0;
        uint32_t last_used_frame = 0;
        uint16_t clean_streak = 0;
        uint8_t active_slot = 0;
        bool gpu_written = false;
        bool xfb_only = false;
        bool in_active_ro = false;
        bool in_gw_range = false;
        bool probed_compute_span = false;
        uint32_t last_presync_frame = 0;
        void TouchFromWorker(uint32_t frame) {
            if (__atomic_load_n(&last_used_frame, __ATOMIC_RELAXED) != frame)
                __atomic_store_n(&last_used_frame, frame, __ATOMIC_RELAXED);
        }
        uint32_t last_gpu_write_frame = 0;
        uint64_t cached_cpu_va = 0;
        uint64_t cached_contig = 0;
        uint64_t cached_tlb_epoch = 0;
        std::vector<uint32_t> shadow_words;
        std::vector<uint32_t> gpu_words;   // exact ssbo_pool_ state before in-flight GPU frame shaders execute
        std::vector<uint8_t> shadow_flags; // bit0=GPU wrote, bit1=CPU non-zero wrote, bit2=CPU zero reset
        std::vector<SsboBlockDigest> block_hashes; // 128-bit digest of gpu_words per 4 KiB block
        std::unique_ptr<LargeSsboShadowTable> large_shadow; // sparse 4 KiB shadows for >512 KiB GW SSBOs
        bool UsesLargeShadow() const { return gpu_written && size > 524288u; }
        LargeSsboPageShadow* EnsureLargeShadowPage(uint32_t page_idx, const uint8_t* pool_entry_base,
                                                   bool* out_created = nullptr) {
            if (!UsesLargeShadow()) return nullptr;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            return large_shadow->EnsurePage(page_idx, size / 4u, pool_entry_base, out_created);
        }
        void EnsureLargeShadowRange(uint64_t byte_off, uint32_t byte_len, const uint8_t* pool_entry_base) {
            if (!UsesLargeShadow()) return;
            if (!large_shadow) large_shadow = std::make_unique<LargeSsboShadowTable>();
            large_shadow->EnsureRange(byte_off, byte_len, size, pool_entry_base);
        }
        void InvalidateBlockHash(uint32_t word_idx) {
            if (UsesLargeShadow()) {
                if (large_shadow) {
                    if (auto* pg = large_shadow->FindPage(word_idx >> kSsboHashBlockShift)) {
                        pg->block_hash.valid = false;
                    }
                }
                return;
            }
            const uint32_t b = word_idx >> kSsboHashBlockShift;
            if (b < block_hashes.size()) block_hashes[b].valid = false;
        }
    };
    static void AbsorbSsboShadowInto(PersistentSsboEntry& dst, uint64_t rel_off,
                                     const PersistentSsboEntry& src, const uint8_t* dst_pool_base);
    void EvictContainedRoSsbos(uint64_t gw_gva, uint32_t gw_sz, uint64_t gw_hva,
                               uint32_t cur_frame, uint32_t exclude_idx);
    void EvictStaleXfbSsbos(uint32_t cur_frame, const uint64_t* new_va, const uint64_t* new_end, size_t new_cnt);
    std::vector<PersistentSsboEntry> ssbo_entries_;
    std::vector<uint32_t> ro_ssbo_indices_;
    std::vector<uint32_t> large_ro_ssbo_indices_;
    std::vector<uint32_t> gpu_written_ssbo_indices_;
    std::vector<int32_t> ssbo_hash_;
    FreeListAllocator ssbo_alloc_{};
    struct RetiredSsboSlice { uint64_t off = 0; uint64_t size = 0; uint32_t retire_frame = 0; };
    std::vector<RetiredSsboSlice> retired_ssbo_slices_;
    std::vector<uint32_t> free_ssbo_entry_slots_;
    struct SsboReloc { uint64_t old_hva = 0; uint32_t old_sz = 0; uint64_t new_hva = 0; uint32_t new_sz = 0; };
    std::vector<SsboReloc> ssbo_relocs_;
    void RebuildSsboHash();
    bool GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                            const uint8_t* fastmem_base,
                            uint64_t (*translate_va)(uint64_t, void*), void* user,
                            TranslateSpanFn translate_span = nullptr);
    void ReapRetiredSsboSlices(uint32_t cur_frame);
    uint32_t EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down = false,
                              uint32_t min_ro_age = 4u, bool allow_gw_evict = true);
    bool AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                        uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                        bool top_down = false);
    uint32_t AllocSsboEntrySlot(PersistentSsboEntry&& ne);
    std::vector<uint32_t> pending_ssbo_readback_[kFramesInFlight];
    std::mutex ssbo_drain_mtx_;
    std::atomic<uint64_t> readback_revision_{0};
    // Texels of GPU copies into pitch-linear guest surfaces, written back to guest RAM once the frame's fence completes.
    struct CopyReadback {
        uint64_t guest_va;
        uint32_t pitch, row_bytes, rows, buf_off;
    };
    static constexpr uint32_t kCopyReadbackSlotBytes = 8u * 1024u * 1024u;
    DeviceBumpBuffer copy_readback_{};
    std::vector<CopyReadback> pending_copy_readback_[kFramesInFlight];
    uint32_t copy_readback_cursor_ = 0;
    static constexpr uint32_t kMaxOccQueries = 4096u;
    static constexpr uint32_t kOccReadbackSlotBytes = kMaxOccQueries * 16u; // {u64 count, u64 avail}
    struct PendingOccQuery {
        uint64_t guest_va = 0;
        uint32_t first_slot = 0;
        uint32_t slot_count = 0;
        uint32_t span_count = 0;
        bool long_report = true;
        bool overflow = false;
    };
    VkQueryPool occ_query_pools_[kFramesInFlight]{};
    VkQueryPool occ_query_pool_ = VK_NULL_HANDLE;
    DeviceBumpBuffer occ_readback_buf_{};
    std::vector<PendingOccQuery> pending_occ_queries_[kFramesInFlight];
    std::vector<ChunkOccSubSpan> chunk_occ_spans_;
    uint32_t chunk_occ_first_[kMaxSecChunksPerFrame]{};
    uint16_t chunk_occ_cnt_[kMaxSecChunksPerFrame]{};
    uint8_t chunk_submitted_[kMaxSecChunksPerFrame]{};
    std::atomic<uint8_t> occ_qslot_state_[kMaxOccQueries]{};
    uint8_t occ_qslot_valid_[kFramesInFlight][kMaxOccQueries]{};
    uint32_t total_occ_qslots_ = 0;
    struct PendingCpuSsboPatch { size_t host_off; uint32_t value; uint32_t entry_idx; uint32_t word_idx; };
    std::vector<PendingCpuSsboPatch> pending_cpu_ssbo_patches_;
    struct PreSyncChunk { uint32_t gidx; uint32_t w_begin; uint32_t w_end; uint8_t is_large; uint8_t use_dp; };
    std::vector<PreSyncChunk> psync_chunks_;
    std::vector<PendingCpuSsboPatch> psync_patches_[kMaxWorkers];
    struct GpuSsboRange { uint64_t gva; uint64_t end; uint64_t hva; uint32_t entry_idx; uint64_t prefix_max_end; bool xfb_only; };
    std::vector<GpuSsboRange> gpu_written_ranges_;
    uint64_t gpu_written_min_g_ = 0;
    uint64_t gpu_written_max_e_ = 0;
    uint64_t gpu_written_bloom_[kGwBloomWords]{};
    bool gpu_written_bloom_all_ = false;
    uint32_t gpu_written_frame_ = 0;
    uint32_t gpu_written_valid_until_ = 0;
    bool gpu_written_dirty_ = true;
    std::atomic<bool> gw_small_reactivated_{false};
    // Complete sorted range index over ALL live gpu_written_ssbo_indices_ (rebuilt only on mutation).
    std::vector<GpuSsboRange> all_gw_ranges_;
    uint64_t all_gw_min_g_ = 0;
    uint64_t all_gw_max_e_ = 0;
    bool all_gw_ranges_dirty_ = true;
    void MarkGpuWrittenDirty() {
        gpu_written_dirty_ = true;
        all_gw_ranges_dirty_ = true;
        gpu_written_valid_until_ = 0u;
    }
    void RefreshAllGwRanges();
    void InsertGwRangeIncremental(uint32_t gidx);
    uint32_t prof_presync_cnt_ = 0;
    uint32_t prof_presync_kb_ = 0;
    uint32_t prof_presync_dirty_ = 0;
    void SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                             uint64_t (*translate_va)(uint64_t, void*), void* user,
                             TranslateSpanFn translate_span = nullptr);
    void PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                      uint64_t (*translate_va)(uint64_t, void*), void* user,
                                      TranslateSpanFn translate_span = nullptr,
                                      TranslateSpanWorkerFn translate_span_ts = nullptr);
    void RefreshGpuWrittenRanges();
    const GpuSsboRange* FindCoveringGpuWrittenRange(uint64_t gva, uint32_t min_bytes = 1u) const {
        const auto& gss = gpu_written_ranges_;
        if (gss.empty() || gva < gpu_written_min_g_ || gva >= gpu_written_max_e_) return nullptr;
        size_t lo = 0, hi = gss.size();
        while (lo < hi) {
            const size_t mid = (lo + hi) >> 1;
            if (gss[mid].prefix_max_end <= gva) lo = mid + 1u;
            else hi = mid;
        }
        const GpuSsboRange* best = nullptr;
        for (size_t idx = lo; idx < gss.size(); ++idx) {
            const auto& r = gss[idx];
            if (r.gva > gva) break;
            if (gva + min_bytes <= r.end) {
                if (best == nullptr || (r.end - gva) > (best->end - gva)) {
                    best = &r;
                }
            }
        }
        return best;
    }
    struct WorkerTicSlot { uint32_t tic_idx; uint32_t epoch_live; const CachedTexture* tex; };
    struct SharedTicSlot { std::atomic<uint32_t> state{0}; uint32_t tic_idx_live = 0; uint64_t pool_va = 0; const CachedTexture* tex = nullptr; };
    struct WorkerTscSlot { uint64_t pool_va; uint32_t tsc_idx; uint32_t epoch; uint64_t sampler; };
    struct WorkerSsboSlot { uint64_t gva; uint64_t hva; uint32_t hsz; uint32_t epoch; uint8_t wr; };
    struct WorkerBindSetSlot { uint64_t hash; uint32_t draw_idx; uint32_t epoch_flags; };
    static constexpr uint32_t kWorkerTicSlots = 2048u;
    static constexpr uint32_t kSharedTicSlots = 8192u;
    static constexpr uint32_t kWorkerBindSetSlots = 1024u;
    static constexpr uint32_t kWorkerSsboSlots = 2048u;
    std::vector<WorkerTicSlot> worker_tic_[kMaxWorkers];
    std::unique_ptr<SharedTicSlot[]> shared_tic_;
    std::vector<WorkerTscSlot> worker_tsc_[kMaxWorkers];
    std::vector<WorkerSsboSlot> worker_ssbo_[kMaxWorkers];
    WorkerBindSetSlot worker_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_ssbo_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    WorkerBindSetSlot worker_tex_bset_[kMaxWorkers][kWorkerBindSetSlots]{};
    VbAssignRangeFn pending_vb_assign_fn_ = nullptr;
    void* pending_vb_assign_user_ = nullptr;
    uint32_t worker_tex_epoch_ = 0;
    uint32_t worker_desc_epoch_ = 1u;
    uint64_t cur_tlb_epoch_ = 0;
    uint32_t desc_cache_epoch_ = 1;
    uint32_t ssbo_pool_epoch_ = 1;
    uint64_t oom_sweep_frame_ = 0;
    uint64_t rt_oom_hard_frame_ = 0;
    PresentPaceFn present_pace_fn_ = nullptr;
    void* present_pace_user_ = nullptr;
    PresentDoneFn present_done_fn_ = nullptr;
    void* present_done_user_ = nullptr;
    uint32_t session_gen_ = 0;
    uint64_t next_present_pace_tick_ = 0;
    uint64_t next_present_seq_ = 0;
    struct PendingPresent {
        uint32_t swap_idx = 0;
        VkSemaphore wait_sem = VK_NULL_HANDLE;
        uint64_t pace_tick = 0;
        uint64_t pres_seq = 0;
    };
    static constexpr size_t kMaxPendingPresents = 4;
    pthread_t present_thread_{};
    bool present_thread_running_ = false;
    bool present_stop_ = false;
    bool present_active_ = false;
    pthread_mutex_t present_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t present_work_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t present_space_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<PendingPresent> present_queue_;
    void EnsurePresentThreadStarted();
    void StopPresentThread();
    bool EnqueueAsyncPresent(uint32_t swap_idx, VkSemaphore wait_sem, uint64_t pace_tick, uint64_t pres_seq);
    static void* PresentThreadEntry(void* arg);
    void PresentThreadLoop();
    static constexpr uint32_t kMaxRtArenas = 8;
#ifdef MARIACHII_HOST_BUILD
    static constexpr uint64_t kRtArenaBytes = 64ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 320ull * 1024 * 1024;
#else
    static constexpr uint64_t kRtArenaBytes = 128ull * 1024 * 1024;
    static constexpr uint64_t kSoftRtArenaBytes = 576ull * 1024 * 1024;
#endif
    struct RtMemArena {
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint32_t mem_type = UINT32_MAX;
        FreeListAllocator alloc{};
        uint32_t large_count = 0;
        uint64_t empty_since_frame = 0;
    };
    RtMemArena rt_arenas_[kMaxRtArenas]{};
    uint32_t rt_arena_count_ = 0;
    void ResetSsboPoolSafe(const uint8_t* fastmem_base,
                           uint64_t (*translate_va)(uint64_t, void*), void* user);
    void PurgeSsboPoolForSceneTransition(const uint8_t* fastmem_base,
                                         uint64_t (*translate_va)(uint64_t, void*), void* user);
    ResolveTiming resolve_timing_{};
    uint64_t ssbo_copy_bytes_ = 0;
    uint64_t ssbo_skip_bytes_ = 0;

    static constexpr uint32_t kMaxSwizzledViews = 8u;
    struct SwizzledViewEntry {
        uint32_t key = 0;
        VkImageView view = VK_NULL_HANDLE;
        CachedTexture tex{};
    };
    struct SwizzledViewTable {
        SwizzledViewEntry entries[kMaxSwizzledViews]{};
        uint32_t count = 0;
    };
    void DestroySwizzledViewTable(SwizzledViewTable*& tbl);

    struct CubeFaceMipTable {
        CachedTexture tex[24][8]{};
    };

    static constexpr uint32_t kMaxVolSlots = 384;
    struct VolSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        // One-level cube views for a single cube, or upper six faces for two cubes.
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        CubeFaceMipTable* cube_face_mip_table = nullptr;
        CachedTexture tex{};
        CachedTexture cube_tex{};
        CachedTexture cube_array_tex{};
        CachedTexture mip_tex[8]{};
        CachedTexture mip_tex_hi[8]{};
        SwizzledViewTable* swiz_table = nullptr;
        uint64_t gpu_va = 0;
        uint64_t layer_stride = 0;
        uint64_t z_slab_stride = 0;
        uint32_t z_block_depth = 16;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 1;
        uint32_t array_layers = 1;
        uint32_t mip_levels = 1;
        uint32_t tex_type = 2; // 2=3D, 3=Cube, 5=2D-Array, 8=Cube-Array
        VkImageSubresourceRange FullRange() const {
            // A 2D-array-compatible 3D image has one array layer but many Z slices.
            return {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, VK_REMAINING_ARRAY_LAYERS};
        }
        uint32_t cube_offsets[8]{};
        uint64_t face_bytes = 0; // block-linear bytes of one cube face's mip chain (0 = unknown)
        // True if va lies in a face's mip data. Faces are layer_stride apart but only face_bytes long,
        // so unrelated small targets packed after the last mip must not alias this cube.
        bool CubeCovers(uint64_t va) const {
            if (layer_stride == 0 || va < gpu_va) return false;
            const uint64_t rel = va - gpu_va;
            return rel / layer_stride < array_layers && (face_bytes == 0 || rel % layer_stride < face_bytes);
        }
        VkFormat format = VK_FORMAT_R16G16B16A16_SFLOAT;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint16_t layer_used_mask = 0;
        uint8_t mip_written_mask = 0;
        // True only for large single-mip transient volumes (e.g. DRS screen arrays or 3D froxel
        // grids >= 384K texels) safe to retire when orphaned; never true for pre-baked persistent
        // LUTs, reflection cubemaps, or mipmapped contact-shadow/decal arrays.
        bool IsTransientLarge() const {
            if (image == VK_NULL_HANDLE || mip_levels > 1u || tex_type == 3u || tex_type == 8u) return false;
            const uint64_t slices = (tex_type == 2u) ? (depth > 0u ? depth : 1u)
                                                     : (array_layers > 0u ? array_layers : 1u);
            return static_cast<uint64_t>(width) * height * slices >= 393216ull;
        }
    };
    VolSlot vol_pool_[kMaxVolSlots]{};
    uint32_t vol_pool_active_ = 0;

    struct RetiredRtImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImageView view_srgb = VK_NULL_HANDLE;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        VkImageView extra_view1 = VK_NULL_HANDLE;
        VkImageView extra_view2 = VK_NULL_HANDLE;
        uint32_t width = 0;
        uint32_t height = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        bool is_srgb = false;
        bool has_storage = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredDepthImg {
        VkImageView att_view = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_array = VK_NULL_HANDLE;
        VkImageView layer_views[8]{};
        std::vector<VkImageView> layer_mip_views;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        SwizzledViewTable* swiz_table = nullptr;
    };
    struct RetiredVolImg {
        VkImageView view = VK_NULL_HANDLE;
        VkImageView cube_view = VK_NULL_HANDLE;
        VkImageView cube_array_view = VK_NULL_HANDLE;
        VkImageView layered_view = VK_NULL_HANDLE;
        VkImageView mip_views[8]{};
        VkImageView mip_views_hi[8]{};
        VkImageView layer_views[64]{};
        VkImageView cube_face_mip_views[24][8]{};
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        uint64_t retire_frame = 0;
        SwizzledViewTable* swiz_table = nullptr;
        CubeFaceMipTable* cube_face_mip_table = nullptr;
    };
    std::vector<RetiredRtImg> retired_rts_;
    std::vector<RetiredDepthImg> retired_depths_;
    std::vector<RetiredVolImg> retired_vols_;
    void DestroyRetiredRt(RetiredRtImg& rr);
    void DestroyRetiredDepth(RetiredDepthImg& rd);
    void DestroyRetiredVol(RetiredVolImg& rv);
    void ReapAllRetiredDepths();
    void ReapAllRetiredVols();

    static constexpr uint32_t kMaxSwapImages = 8;
    VkCommandPool primary_pools_[kFramesInFlight]{};
    VkCommandBuffer primary_cbs_[kFramesInFlight]{};
    VkCommandPool upload_pools_[kFramesInFlight]{};
    VkCommandBuffer upload_cbs_[kFramesInFlight]{};
    VkQueryPool query_pools_[kFramesInFlight]{};
    VkFence fences_[kFramesInFlight]{};
    bool fence_submitted_[kFramesInFlight]{};
    uint64_t fence_seq_[kFramesInFlight]{};
    VkSemaphore img_avail_sems_[kFramesInFlight]{};
    VkSemaphore render_done_sems_[kMaxSwapImages]{};
    uint32_t cur_slot_ = 0;
    double last_gpu_busy_ms_ = 0.0;
    VkCommandPool primary_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer primary_cb_ = VK_NULL_HANDLE;
    VkCommandPool upload_pool_ = VK_NULL_HANDLE;
    VkCommandBuffer upload_cb_ = VK_NULL_HANDLE;
    bool has_pending_upload_cb_ = false;
    VkQueryPool query_pool_ = VK_NULL_HANDLE;
    VkFence fence_ = VK_NULL_HANDLE;
    VkSemaphore img_avail_sem_ = VK_NULL_HANDLE;
    VkSemaphore render_done_sem_ = VK_NULL_HANDLE;
    VkFormat rt_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    uint64_t wsi_frames_presented_ = 0;
    shader::PipelineCache pipe_cache_{};
    TextureCache tex_cache_{};
    const CachedTexture* fallback_tex_ = nullptr;
    const CachedTexture* neutral_fog_tex_ = nullptr;
    const CachedTexture* neutral_chroma_tex_ = nullptr;
    static constexpr uint32_t kMaxRtSlots = 1024;
    struct RtSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageView view_unorm = VK_NULL_HANDLE;
        VkImageView view_srgb = VK_NULL_HANDLE;   // UNORM 8-bit target: its sRGB alias, for sRGB TICs
        VkImageView view_e5b9g9r9 = VK_NULL_HANDLE;
        VkImageView view_r32_uint = VK_NULL_HANDLE;
        CachedTexture tex{};
        CachedTexture tex_unorm{};
        CachedTexture tex_srgb{};
        CachedTexture tex_e5b9g9r9{};
        CachedTexture tex_r32_uint{};
        SwizzledViewTable* swiz_table = nullptr;
        uint64_t rt_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        VkFormat vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        bool is_srgb = false;
        bool used_this_frame = false;
        bool ever_rendered = false;
        bool linear_dirty = false;     // pitch-linear RT / StorageImage written this frame; needs GPU->CPU readback
        bool cpu_seeded_storage = false; // storage image seeded from CPU guest RAM (not GPU-written)
        bool cpu_seed_dirty = false;     // invalidated by DMA/remapping; needs re-upload before compute read
        uint32_t linear_pitch = 0;     // pitch in bytes when backed by a pitch-linear guest CPU surface
        uint64_t cpu_seed_frame = 0;
        uint64_t cpu_seed_bytes = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;

        uint64_t PayloadBytes() const {
            return uint64_t{width} * height * SurfaceFormatBpp(vk_fmt);
        }
        // Compact generated images and single-channel (R8) GPU-rendered atlases
        // (e.g. glyph/SDF/font sheets) often have no copy in guest RAM. Their
        // contents remain live across long gaps between producer and sampler.
        bool CompactGpuResult() const {
            constexpr uint64_t kMaxPayload = 256ull << 10;
            constexpr uint64_t kMaxR8AtlasPayload = 32ull << 20;
            if (!rt_va || !ever_rendered) return false;
            const uint64_t payload = PayloadBytes();
            return payload <= kMaxPayload ||
                   (vk_fmt == VK_FORMAT_R8_UNORM && payload <= kMaxR8AtlasPayload);
        }
        bool CanReclaim(uint64_t frame, uint64_t grace) const {
            return last_used_frame + grace < frame && !CompactGpuResult();
        }
    };
    RtSlot rt_pool_[kMaxRtSlots]{};
    uint32_t rt_pool_active_ = 0;
    uint16_t rt_live_slots_[kMaxRtSlots]{};
    uint32_t rt_live_count_ = 0;
    uint64_t rt_va_bloom_[64]{};
    uint64_t vol_va_bloom_[64]{};
    uint64_t depth_va_bloom_[64]{};
    uint64_t frame_mrt_promote_bloom_[64]{};
    std::vector<uint8_t> pass_self_sample_depth_;
    std::vector<uint8_t> pass_has_depth_sample_;
    std::vector<uint8_t> pass_self_sample_rt_;
    std::vector<uint16_t> pass_self_scratch_slots_;
    static inline void BloomInsert(uint64_t bloom[64], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 4095u);
        const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 20) & 4095u;
        bloom[h1 >> 6] |= (1ull << (h1 & 63u));
        bloom[h2 >> 6] |= (1ull << (h2 & 63u));
    }
    static inline bool BloomMayContain(const uint64_t bloom[64], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 12) ^ (va >> 24)) & 4095u);
        if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
        const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 20) & 4095u;
        return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
    }
    static inline void GwBloomInsert(uint64_t bloom[kGwBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 32767u);
        const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 32767u;
        bloom[h1 >> 6] |= (1ull << (h1 & 63u));
        bloom[h2 >> 6] |= (1ull << (h2 & 63u));
    }
    static inline bool GwBloomMayContain(const uint64_t bloom[kGwBloomWords], uint64_t va) {
        const uint32_t h1 = static_cast<uint32_t>(((va >> 16) ^ (va >> 28)) & 32767u);
        if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
        const uint32_t h2 = static_cast<uint32_t>(((va >> 12) * 2654435761ull) >> 17) & 32767u;
        return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
    }
    static constexpr uint32_t kMaxDepthSlots = kDepthPoolSlots;
    static_assert(kMaxDepthSlots <= UINT16_MAX && kMaxDepthSlots > kMaxPassesPerFrame + 2048u);
    struct DepthSlot {
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;       // DEPTH_BIT only: 2D (layers==1) or 2D_ARRAY (layers>1) for sampling
        VkImageView view_array = VK_NULL_HANDLE; // DEPTH_BIT only: always 2D_ARRAY for sampler2DArray/Shadow
        VkImageView att_view = VK_NULL_HANDLE;   // DEPTH_BIT | STENCIL_BIT layered attachment view
        VkImageView layer_views[8]{};            // DEPTH_BIT | STENCIL_BIT per-layer 2D attachment views
        std::vector<VkImageView> layer_mip_views; // [layer * mip_levels + mip] on-demand 2D attachment views
        CachedTexture tex{};
        CachedTexture tex_array{};
        SwizzledViewTable* swiz_table = nullptr;
        uint64_t zeta_va = 0;
        uint64_t layer_stride = 0;
        uint64_t last_used_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t layers = 1;
        uint32_t mip_levels = 1;
        uint32_t mip_offsets[8]{};
        VkFormat vk_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bool layout_init = false;
        uint8_t layer_used_mask = 0;
        bool copied_base_depth = false;
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
    };
    int EnsureGpuDepthArraySlot(uint64_t base_va, uint32_t w, uint32_t h, uint32_t layers, uint32_t mips,
                                uint64_t layer_stride, const uint32_t* mip_offs, VkCommandBuffer init_cb);
    VkImageView GetDepthLayerMipView(DepthSlot& dl, uint32_t layer, uint32_t mip);
    uint32_t AcquireDepthSlot();
    // Descriptor references point into this storage. Never move it after Init.
    std::unique_ptr<DepthSlot[]> depth_pool_ = std::make_unique<DepthSlot[]>(kMaxDepthSlots);
    uint32_t depth_pool_active_ = 0;
    // GPU-baked block-compressed texture reinterpretation cache (e.g. R16G16B16A16_UINT / R32G32_UINT /
    // R32G32B32A32_UINT render targets written on GPU and subsequently sampled as BC1..BC7).
    static constexpr uint32_t kMaxBcReinterpSlots = 64;
    struct BcReinterpSlot {
        uint64_t gpu_va = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t mip_levels = 1;
        uint32_t swizzle_norm = 0;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        VkImage image = VK_NULL_HANDLE;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VkImageView view = VK_NULL_HANDLE;
        VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
        uint64_t last_used_frame = 0;
        uint64_t mip_src_render_frame[12]{};
        int32_t arena_id = -1;
        uint64_t arena_off = 0;
        uint64_t arena_sz = 0;
        CachedTexture tex{};
    };
    BcReinterpSlot bc_reinterp_pool_[kMaxBcReinterpSlots]{};
    struct PendingBcCopy {
        uint16_t bc_slot = 0;
        uint16_t rt_slot = 0;
        uint8_t mip = 0;
        uint32_t copy_w = 0;
        uint32_t copy_h = 0;
        uint32_t before_pass_index = 0;
        bool flushed = false;
    };
    std::vector<PendingBcCopy> pending_bc_copies_;
    void DestroyBcReinterpSlot(uint32_t s);
    bool HasGpuBakedBcCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                uint32_t tic_fmt, uint32_t tex_type) const;
    const CachedTexture* TryResolveGpuBakedBcTexture(uint64_t tex_gva, uint32_t width, uint32_t height,
                                                     uint32_t tic_fmt, uint32_t comp_type, bool srgb,
                                                     uint32_t swizzle_bits, uint32_t tex_type,
                                                     uint32_t bh_gobs, uint32_t tws, uint32_t max_mip,
                                                     uint64_t cur_frame, uint32_t cur_pass_idx);
    void FlushPendingBcCopies(VkCommandBuffer cb, uint32_t pass_limit);
    ImageRegistry image_registry_{};
    void RebuildImageRegistry() {
        image_registry_.Clear();
        image_registry_.Reserve(rt_live_count_ + depth_pool_active_ + vol_pool_active_);
        for (uint32_t li = 0u; li < rt_live_count_; ++li) {
            const uint32_t s = rt_live_slots_[li];
            const auto& r = rt_pool_[s];
            if (r.rt_va != 0 && r.view != VK_NULL_HANDLE) {
                image_registry_.AddRt(static_cast<uint16_t>(s), r.rt_va, r.width, r.height,
                                      r.vk_fmt, r.is_srgb, r.last_used_frame,
                                      r.view_unorm != VK_NULL_HANDLE,
                                      r.view_e5b9g9r9 != VK_NULL_HANDLE,
                                      r.view_r32_uint != VK_NULL_HANDLE,
                                      tegra::RtVkFormatSupportsStorage(
                                          (r.is_srgb && r.view_unorm != VK_NULL_HANDLE)
                                              ? tegra::SrgbToUnormAlias(r.vk_fmt)
                                              : r.vk_fmt),
                                      r.view_srgb != VK_NULL_HANDLE);
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& d = depth_pool_[ds];
            if (d.zeta_va != 0 && d.view != VK_NULL_HANDLE) {
                image_registry_.AddDepth(static_cast<uint16_t>(ds), d.zeta_va, d.width, d.height,
                                         d.layers, d.mip_levels, d.layer_stride, d.mip_offsets,
                                         d.vk_fmt, d.last_used_frame, d.view_array != VK_NULL_HANDLE);
            }
        }
        for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
            const auto& v = vol_pool_[vs];
            if (v.gpu_va != 0 && v.image != VK_NULL_HANDLE) {
                uint8_t mmask = 0u;
                for (uint32_t m = 0u; m < 8u && m < v.mip_levels; ++m) {
                    if (v.mip_views[m] != VK_NULL_HANDLE) mmask |= static_cast<uint8_t>(1u << m);
                }
                image_registry_.AddVol(static_cast<uint16_t>(vs), v.gpu_va, v.width, v.height,
                                       v.depth, v.array_layers, v.mip_levels, v.tex_type,
                                       v.layer_stride, v.face_bytes, v.format, v.last_used_frame,
                                       v.cube_view != VK_NULL_HANDLE,
                                       v.cube_array_view != VK_NULL_HANDLE, mmask,
                                       (v.mip_levels > 1u && v.cube_offsets[1] != 0u) ? v.cube_offsets : nullptr);
            }
        }
        image_registry_.Finalize();
    }
    const CachedTexture* ResolveSingleCubeMip(const uint32_t* tic, uint64_t frame, int16_t* out_slot = nullptr,
                                              bool allow_create = true, bool* out_need_serial = nullptr);
    const CachedTexture* GetRtSwizzledView(RtSlot& r, SurfaceViewVariant variant, uint32_t swizzle_bits,
                                           uint32_t tic_fmt, bool allow_create, uint64_t override_gpu_va = 0ull,
                                           bool want_2d_array = false);
    const CachedTexture* GetDepthSwizzledView(DepthSlot& d, bool want_array, uint32_t swizzle_bits,
                                              uint32_t tic_fmt, uint32_t comp_type, bool allow_create,
                                              uint64_t override_gpu_va = 0ull);
    const CachedTexture* GetVolSwizzledView(VolSlot& v, SurfaceViewVariant variant, uint32_t sub_mip,
                                            bool mip_hi, uint32_t swizzle_bits, uint32_t tic_fmt,
                                            bool allow_create);
    const CachedTexture* ResolveRegistryMatchSwizzled(const SurfaceMatch& m, uint32_t swizzle_bits,
                                                      uint32_t tic_fmt, uint32_t comp_type,
                                                      uint64_t cur_frame, bool allow_create,
                                                      bool want_2d_array = false);
    inline const CachedTexture* ResolveRegistryMatch(const SurfaceMatch& m, uint64_t cur_frame) {
        if (!m.matched) return nullptr;
        if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) {
            auto& v = vol_pool_[m.slot];
            if (v.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&v.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&v.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::CubeArray && v.cube_array_view != VK_NULL_HANDLE) return &v.cube_array_tex;
            if (m.view == SurfaceViewVariant::Cube && v.cube_view != VK_NULL_HANDLE) return &v.cube_tex;
            if (m.view == SurfaceViewVariant::VolMip && m.sub_mip < 8u && v.mip_views[m.sub_mip] != VK_NULL_HANDLE) {
                return &v.mip_tex[m.sub_mip];
            }
            return &v.tex;
        }
        if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) {
            auto& r = rt_pool_[m.slot];
            if (r.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&r.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&r.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::R32Uint && r.view_r32_uint != VK_NULL_HANDLE) return &r.tex_r32_uint;
            if (m.view == SurfaceViewVariant::E5B9G9R9 && r.view_e5b9g9r9 != VK_NULL_HANDLE) return &r.tex_e5b9g9r9;
            if (m.view == SurfaceViewVariant::Unorm && r.view_unorm != VK_NULL_HANDLE) return &r.tex_unorm;
            if (m.view == SurfaceViewVariant::Srgb && r.view_srgb != VK_NULL_HANDLE) return &r.tex_srgb;
            return &r.tex;
        }
        if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) {
            auto& d = depth_pool_[m.slot];
            if (d.image == VK_NULL_HANDLE) return nullptr;
            if (__atomic_load_n(&d.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
                __atomic_store_n(&d.last_used_frame, cur_frame, __ATOMIC_RELAXED);
            }
            if (m.view == SurfaceViewVariant::DepthArray && d.view_array != VK_NULL_HANDLE) return &d.tex_array;
            return &d.tex;
        }
        return nullptr;
    }
    uint64_t swapchain_rt_va_ = 0;
    uint64_t present_rt_va_ = 0;
    uint32_t present_crop_w_ = 0;
    uint32_t present_crop_h_ = 0;
    bool present_flip_v_ = false;
    uint32_t swapchain_drawn_w_ = 0;
    uint32_t swapchain_drawn_h_ = 0;
    uint64_t last_logged_present_layout_ = 0;
    CachedTexture rt_tex_{};
    bool last_any_matched_rt_ = false;
    PipelineIndex sw2_pipes_;

    // Up to 6 Stage-A SASS->SPIR-V compilers plus submitter assist (throttled dynamically by DM headroom).
    static constexpr uint32_t kMaxAsyncCompileThreads = 6;
    struct AsyncCompileJob {
        uint32_t sw2_idx = 0;
        bool is_mesh = false;
        bool is_swapchain = false;
        bool sync_required = true;
        const uint8_t* fastmem_base = nullptr;
        uint64_t (*translate_va_ts)(uint64_t gpu_va, void* user) = nullptr;
        void* user = nullptr;
        uint64_t vs_gpu_va = 0;
        uint64_t gs_gpu_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t vs_cpu_va = 0;
        uint64_t gs_cpu_va = 0;
        uint64_t fs_cpu_va = 0;
        uint64_t task_gpu_va = 0;
        uint64_t mesh_gpu_va = 0;
        uint64_t task_cpu_va = 0;
        uint64_t mesh_cpu_va = 0;
        bool mesh_has_task = false;
        uint32_t mesh_regs[3]{};
        bool has_mesh_prim_hdr = false;
        uint8_t mesh_prim_hdr[256]{};
        const uint8_t* tic_pool_ptr = nullptr;
        uint64_t tic_pool_gpu_va = 0;
        bool has_vtx_attribs = false;
        uint32_t vtx_attrib_regs[kMaxVtxAttribs]{};
        bool has_vb_stride = false;
        uint32_t vb_stride[kMaxVbStreams]{};
        uint32_t topology = 4u;
        uint32_t draw_flags = 0u;
        float point_size = 1.0f;
        bool has_hle_draw_params = false;
        uint32_t hle_cb_bank = 0u;
        uint32_t hle_bv_off = UINT32_MAX;
        uint32_t hle_bi_off = UINT32_MAX;
        VkFormat target_fmt = VK_FORMAT_UNDEFINED;
        uint32_t att_cnt = 1u;
        VkFormat att_fmts[8]{};
        bool has_rt_blend = false;
        uint32_t rt_blend[8]{};
        uint16_t inst_mask = 0u;
        uint8_t tex_cb_slot = 2u;
        bool f2i_nan_indefinite = false;
        bool is_maxwell_sass = false;
        bool has_xfb = false;
        bool xfb_raster_discard = false;
        uint64_t xfb_layout_hash = 0;
        uint32_t xfb_stream[4]{};
        uint32_t xfb_varying_count[4]{};
        uint32_t xfb_stride[4]{};
        uint32_t xfb_layout[4][32]{};
        uint32_t cmask_packed = 0xFFFFFFFFu;
        uint32_t stencil_st = 0u;
        VkFormat eff_depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT;
        struct FreeDeleter { void operator()(uint8_t* p) const { std::free(p); } };
        std::unique_ptr<uint8_t, FreeDeleter> cbuf_blob;
        uint32_t cbuf_off[3][18]{};
        uint32_t cbuf_sz[3][18]{};
    };
    struct AsyncCompileResult {
        uint32_t sw2_idx = 0;
        bool ok = false;
        bool retry_transient = false;
        uint64_t log_vs_va = 0;
        uint64_t log_gs_va = 0;
        uint64_t fs_gpu_va = 0;
        uint64_t hint_vs_key = 0;
        uint64_t hint_gs_key = 0;
        shader::CompiledPipeline cp{};
        shader::PipelineCache::PendingAcoJob pending_aco{};
        bool has_pending_aco = false;
    };
    struct AsyncWorkerCtx {
        ParallelRecorder* owner = nullptr;
        uint32_t id = 0;
    };
    static void* AsyncCompileWorkerEntry(void* arg);
    void AsyncCompileWorkerLoop(uint32_t worker_id);
    void CompileQueuedPipeline(const AsyncCompileJob& job);
    AsyncWorkerCtx async_worker_ctx_[kMaxAsyncCompileThreads]{};
    pthread_t async_threads_[kMaxAsyncCompileThreads]{};
    bool async_thread_running_[kMaxAsyncCompileThreads]{};
    bool async_workers_running_ = false;
    std::atomic<bool> async_stop_{false};
    std::atomic<bool> async_has_completed_{false};
    uint32_t async_sync_outstanding_ = 0; // queued and compiling sync/critical Stage-A jobs, under async_mtx_
    uint32_t async_bg_outstanding_ = 0;   // queued and compiling non-blocking gameplay Stage-A jobs, under async_mtx_
    std::atomic<uint32_t> async_outstanding_atomic_{0};
    uint32_t async_active_compilers_ = 0; // active CompileQueuedPipeline count, under async_mtx_
    pthread_cond_t async_idle_ = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t async_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t async_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<AsyncCompileJob> async_jobs_;
    std::deque<AsyncCompileJob> async_bg_jobs_;
    std::vector<AsyncCompileResult> async_completed_;

    // Layer 3B: strictly-guarded non-blocking background ACO pool for cold 3D material shaders
    // during steady gameplay (never defers loading screens, compute, mesh, GS, XFB, shadow,
    // post-proc, swapchain/UI, SSBO-write, or already-cached GPL fast-link pairs).
    static constexpr uint32_t kMaxBgAcoThreads = 2;
    struct BgAcoCompleted {
        shader::PipelineCache::PendingAcoJob job{};
        shader::CompiledPipeline built{};
        bool ok = false;
        bool transient_oom = false;
    };
    static void* BgAcoWorkerEntry(void* arg);
    void BgAcoWorkerLoop(uint32_t worker_id);
    void EnsureBgAcoWorkersStarted();
    void StopBgAcoWorkers();
    AsyncWorkerCtx bg_aco_ctx_[kMaxBgAcoThreads]{};
    pthread_t bg_aco_threads_[kMaxBgAcoThreads]{};
    bool bg_aco_thread_running_[kMaxBgAcoThreads]{};
    bool bg_aco_workers_running_ = false;
    bool bg_aco_enabled_ = false;
    uint32_t steady_3d_frames_ = 0;
    std::atomic<bool> bg_aco_stop_{false};
    uint32_t bg_aco_outstanding_ = 0;
    std::atomic<uint32_t> bg_aco_outstanding_atomic_{0};
    uint32_t bg_aco_active_ = 0;
    mutable pthread_mutex_t bg_aco_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t bg_aco_cv_ = PTHREAD_COND_INITIALIZER;
    std::deque<shader::PipelineCache::PendingAcoJob> bg_aco_jobs_;
    std::vector<BgAcoCompleted> bg_aco_completed_;
    struct Sw2ComputePipeEntry {
        uint32_t shared_mem = 0;
        uint64_t cs_va = 0;
        uint64_t wg_key = 0;
        uint32_t pipe_id = 0; // 0 = failed
        std::vector<shader::UnboundSsboSlot> unbound_slots;
        std::vector<uint64_t> keep_ssbo_keys;
    };
    static constexpr size_t kSw2ComputePipeHashBuckets = 4096;
    std::vector<Sw2ComputePipeEntry> sw2_compute_pipes_;
    std::vector<int32_t> sw2_compute_pipe_hash_;

    Worker workers_[kMaxWorkers]{};

    // Per-frame parallel job state (lock-free work stealing over passes, cbufs, VBs, SSBOs, and textures)
    struct PendingVtxCopy {
        uint8_t* dst = nullptr;
        const uint8_t* src = nullptr;
        uint32_t sz = 0;
    };
    std::vector<PendingVtxCopy> pending_vtx_copies_;
    struct DeferredCbufCopy {
        uint64_t gva = 0;
        uint32_t sz = 0;
        uint8_t* dst = nullptr;
        uint64_t host_va = 0;
    };
    std::vector<DeferredCbufCopy> deferred_cbufs_;
    std::vector<uint32_t> ssbo_refresh_indices_;
    struct PtrListFillBatch {
        uint32_t pass_index = 0;
        uint32_t first_region = 0;
        uint32_t region_count = 0;
    };
    std::vector<PtrListFillBatch> ptr_list_fills_;
    std::vector<VkBufferCopy> ptr_list_copy_regions_;

    static constexpr uint32_t kMaxLargeSsbos = 32;
    uint32_t large_ssbo_indices_[kMaxLargeSsbos]{};
    uint32_t large_ssbo_count_ = 0;
    std::atomic<uint32_t> large_ssbo_changed_[kMaxLargeSsbos]{};
    std::atomic<uint32_t> large_copy_done_{0};
    struct HwAliasRange {
        uint64_t dst = 0;
        uint64_t src = 0;
        uint64_t size = 0;
    };
    uint8_t* guest_dirty_pages_ = nullptr;
    uint8_t* dirty_ring_[4]{};
    bool use_dirty_ring_ = false;
    bool dirty_snapshot_active_ = false;
    uint32_t cur_dirty_ring_idx_ = 0;
    const uint8_t* dp_cur_ = nullptr;
    const uint8_t* dp_prev_ = nullptr;
    uint8_t* dp_scrub_ = nullptr;
    std::mutex hw_alias_mtx_;
    std::vector<HwAliasRange> hw_aliases_;
    std::vector<HwAliasRange> frame_hw_aliases_;
    uint64_t frame_hw_alias_min_ = UINT64_MAX;
    uint64_t frame_hw_alias_max_ = 0;
    std::vector<uint32_t> worker_promoted_pages_[kMaxWorkers];
    void SnapshotAndPromoteDirtyPages() {
        {
            std::lock_guard<std::mutex> lk(hw_alias_mtx_);
            frame_hw_aliases_ = hw_aliases_;
            frame_hw_alias_min_ = UINT64_MAX;
            frame_hw_alias_max_ = 0;
            for (const auto& al : frame_hw_aliases_) {
                if (al.dst < frame_hw_alias_min_) frame_hw_alias_min_ = al.dst;
                if (al.src < frame_hw_alias_min_) frame_hw_alias_min_ = al.src;
                if (al.dst + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.dst + al.size;
                if (al.src + al.size > frame_hw_alias_max_) frame_hw_alias_max_ = al.src + al.size;
            }
        }
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            worker_promoted_pages_[w].clear();
        }
        if (use_dirty_ring_) {
            // Zero-CAS 4-table ring: read Frame F (cur) | Frame F-1 (prev), scrub Frame F-2 at Finish.
            dp_cur_ = dirty_ring_[cur_dirty_ring_idx_ & 3u];
            dp_prev_ = dirty_ring_[(cur_dirty_ring_idx_ + 3u) & 3u];
            dp_scrub_ = dirty_ring_[(cur_dirty_ring_idx_ + 2u) & 3u];
            return;
        }
        if (guest_dirty_pages_ == nullptr) return;
        dp_cur_ = guest_dirty_pages_;
        dp_prev_ = guest_dirty_pages_;
        dp_scrub_ = nullptr;
        constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
        RunParallelFor(
            kLines,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* self = static_cast<ParallelRecorder*>(u);
                uint8_t* dp = self->guest_dirty_pages_;
                auto& out = self->worker_promoted_pages_[wid & (kMaxWorkers - 1u)];
                for (uint32_t ln = begin; ln < end; ++ln) {
                    const uint64_t* w = reinterpret_cast<const uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                    if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) == 0ull) continue;
                    const uint32_t base = ln << 6;
                    for (uint32_t j = 0; j < 64u; ++j) {
                        const uint32_t slot = base + j;
                        auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&dp[slot]);
                        uint8_t cur = cell->load(std::memory_order_relaxed);
                        if (cur == 0u) continue;
                        if ((cur & 1u) != 0u) {
                            const uint8_t next = static_cast<uint8_t>((cur & ~1u) | 2u);
                            if (cell->compare_exchange_strong(cur, next, std::memory_order_acq_rel,
                                                              std::memory_order_relaxed)) {
                                out.push_back(slot);
                            }
                        } else if ((cur & 4u) != 0u) {
                            out.push_back(slot);
                        }
                    }
                }
            },
            this);
    }
    inline bool IsDirtySlotRaw(uint32_t slot) const {
        if (use_dirty_ring_) {
            return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                    __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) != 0u;
        }
        return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
    }
    inline bool IsDirtySlotCurOnly(uint32_t slot) const {
        if (use_dirty_ring_) {
            return __atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) != 0u;
        }
        return __atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) != 0u;
    }
    inline bool IsCpuDirtySlotRaw(uint32_t slot) const {
        if (use_dirty_ring_) {
            return ((__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) |
                     __atomic_load_n(&dp_prev_[slot], __ATOMIC_RELAXED)) & 3u) != 0u;
        }
        return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
    }
    inline bool IsCpuDirtySlotCurOnly(uint32_t slot) const {
        if (use_dirty_ring_) {
            return (__atomic_load_n(&dp_cur_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
        }
        return (__atomic_load_n(&guest_dirty_pages_[slot], __ATOMIC_RELAXED) & 3u) != 0u;
    }
    inline bool IsCpuDirtyPageCurFrame(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsCpuDirtySlotCurOnly(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotCurOnly(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotCurOnly(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsCpuDirtyPage(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsCpuDirtySlotRaw(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotRaw(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsCpuDirtySlotRaw(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPageCurFrame(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsDirtySlotCurOnly(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotCurOnly(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotCurOnly(pslot)) return true;
                }
            }
        }
        return false;
    }
    inline bool IsDirtyPage(uint64_t cpu_va) const {
        const uint32_t slot = static_cast<uint32_t>((cpu_va >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
        if (IsDirtySlotRaw(slot)) return true;
        if (__builtin_expect(!frame_hw_aliases_.empty() &&
                                 cpu_va >= frame_hw_alias_min_ && cpu_va < frame_hw_alias_max_,
                             0)) {
            for (const auto& al : frame_hw_aliases_) {
                if (cpu_va >= al.dst && cpu_va < al.dst + al.size) {
                    const uint64_t partner = al.src + (cpu_va - al.dst);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotRaw(pslot)) return true;
                } else if (cpu_va >= al.src && cpu_va < al.src + al.size) {
                    const uint64_t partner = al.dst + (cpu_va - al.src);
                    const uint32_t pslot =
                        static_cast<uint32_t>((partner >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                    if (IsDirtySlotRaw(pslot)) return true;
                }
            }
        }
        return false;
    }
    void FinishDirtyPageSnapshot() {
        dirty_snapshot_active_ = false;
        if (use_dirty_ring_) {
            // In 4-table ring mode, dp_scrub_ (Frame F-2) is idle during Frame F+1 and scrubbed
            // via ScrubRetiredDirtyRingTable() right after Guest CPU wakes.
            return;
        }
        if (guest_dirty_pages_ == nullptr) return;
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            for (const uint32_t slot : worker_promoted_pages_[w]) {
                auto* cell = reinterpret_cast<std::atomic<uint8_t>*>(&guest_dirty_pages_[slot]);
                uint8_t exp = cell->load(std::memory_order_relaxed);
                if (exp == 2u || exp == 4u || exp == 6u) {
                    (void)cell->compare_exchange_strong(exp, 0u, std::memory_order_acq_rel, std::memory_order_relaxed);
                }
            }
            worker_promoted_pages_[w].clear();
        }
    }
    void ScrubRetiredDirtyRingTable() {
        if (!use_dirty_ring_ || dp_scrub_ == nullptr) return;
        // Scrub table from 2 frames ago (guaranteed idle): non-zero-only skip touches only ~2 KiB!
        constexpr uint32_t kLines = static_cast<uint32_t>(cpu::kDirtyPageEntries >> 6);
        RunParallelFor(
            kLines,
            [](uint32_t begin, uint32_t end, uint32_t /*wid*/, void* u) {
                uint8_t* dp = static_cast<ParallelRecorder*>(u)->dp_scrub_;
                for (uint32_t ln = begin; ln < end; ++ln) {
                    uint64_t* w = reinterpret_cast<uint64_t*>(dp + (static_cast<size_t>(ln) << 6));
                    if ((w[0] | w[1] | w[2] | w[3] | w[4] | w[5] | w[6] | w[7]) != 0ull) {
                        w[0] = 0; w[1] = 0; w[2] = 0; w[3] = 0;
                        w[4] = 0; w[5] = 0; w[6] = 0; w[7] = 0;
                    }
                }
            },
            this);
        dp_scrub_ = nullptr;
    }
    static constexpr uint32_t kMaxDirtyPitchJobs = 16;
    TextureCache::ActiveDirtyPitchJob dirty_pitch_jobs_[kMaxDirtyPitchJobs]{};
    uint32_t dirty_pitch_count_ = 0;
    std::atomic<uint32_t> dirty_pitch_min_y_[kMaxDirtyPitchJobs]{};
    std::atomic<uint32_t> dirty_pitch_max_y_[kMaxDirtyPitchJobs]{};
    std::vector<uint8_t> tex_needs_serial_;
    std::vector<DrawBoundSlot> draw_bound_arena_;
    std::vector<uint32_t> draw_bound_off_;
    std::vector<uint16_t> draw_bound_cnt_;
    struct CsArrayElem {
        const void* tex = nullptr;
        uint64_t sampler = 0;
        int16_t rt_slot = -1;
        int16_t vol_slot = -1;
    };
    struct CsArraySpan {
        uint32_t ci = 0;
        uint16_t bi = 0;
        uint16_t extra_count = 0; // elements 1..count-1
        uint32_t offset = 0;
    };
    std::vector<CsArrayElem> cs_array_elems_;
    std::vector<CsArraySpan> cs_array_spans_;
    inline const CsArrayElem* FindCsArrayElems(uint32_t ci, uint32_t bi, uint32_t* out_extra = nullptr) const {
        if (__builtin_expect(cs_array_spans_.empty(), 1)) return nullptr;
        for (const auto& s : cs_array_spans_) {
            if (s.ci == ci && s.bi == bi) {
                if (out_extra) *out_extra = s.extra_count;
                return cs_array_elems_.data() + s.offset;
            }
        }
        return nullptr;
    }
    inline const DrawBoundSlot* DrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr) const {
        if (di >= draw_bound_off_.size()) {
            if (out_cnt) *out_cnt = 0u;
            return nullptr;
        }
        const uint32_t cnt = draw_bound_cnt_[di];
        if (out_cnt) *out_cnt = cnt;
        return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
    }
    inline DrawBoundSlot* MutableDrawBoundsFor(uint32_t di, uint32_t* out_cnt = nullptr) {
        if (di >= draw_bound_off_.size()) {
            if (out_cnt) *out_cnt = 0u;
            return nullptr;
        }
        const uint32_t cnt = draw_bound_cnt_[di];
        if (out_cnt) *out_cnt = cnt;
        return (cnt > 0u) ? (draw_bound_arena_.data() + draw_bound_off_[di]) : nullptr;
    }
    struct SharedDefCbSlot {
        std::atomic<uint32_t> state{0}; // (epoch << 2) | {0=empty, 1=copying, 2=ready}
        uint32_t sz = 0;
        uint64_t gva = 0;
        uint64_t host_va = 0;
    };
    static constexpr uint32_t kSharedDefCbSlots = 16384u;
    SharedDefCbSlot shared_def_cb_[kSharedDefCbSlots]{};
    uint32_t shared_def_cb_epoch_ = 0;
    struct ConstantPlan* job_constant_plan_ = nullptr;
    struct StagedSsboDelta {
        size_t host_off = 0;
        uint32_t size = 0;
        uint32_t data_off = 0;
    };
    struct WorkerSsboScratch {
        StagedSsboDelta* entries = nullptr;
        uint32_t entry_count = 0;
        uint32_t entry_cap = 0;
        uint8_t* bytes = nullptr;
        size_t byte_count = 0;
        size_t byte_cap = 0;
        uint32_t low_usage_frames = 0;
    };
    WorkerSsboScratch worker_ssbo_scratch_[kMaxWorkers]{};
    void StageSsboDelta(uint32_t wid, size_t host_off, const uint8_t* src, uint32_t sz) {
        if (wid >= kMaxWorkers || src == nullptr || sz == 0u) return;
        auto& sc = worker_ssbo_scratch_[wid];
        const size_t need_bytes = sc.byte_count + sz;
        if (need_bytes > sc.byte_cap) {
            size_t new_cap = (sc.byte_cap > 0u) ? (sc.byte_cap * 2u) : (2u * 1024u * 1024u);
            while (new_cap < need_bytes) new_cap *= 2u;
            auto* nb = static_cast<uint8_t*>(std::realloc(sc.bytes, new_cap));
            if (nb == nullptr) {
                uint8_t* pool_base = ssbo_pool_.MappedBase();
                if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                    std::memcpy(pool_base + host_off, src, sz);
                }
                return;
            }
            sc.bytes = nb;
            sc.byte_cap = new_cap;
        }
        if (sc.entry_count >= sc.entry_cap) {
            const uint32_t new_ecap = (sc.entry_cap > 0u) ? (sc.entry_cap * 2u) : 8192u;
            auto* ne = static_cast<StagedSsboDelta*>(std::realloc(sc.entries, static_cast<size_t>(new_ecap) * sizeof(StagedSsboDelta)));
            if (ne == nullptr) {
                uint8_t* pool_base = ssbo_pool_.MappedBase();
                if (pool_base != nullptr && host_off + sz <= ssbo_pool_.Capacity()) {
                    std::memcpy(pool_base + host_off, src, sz);
                }
                return;
            }
            sc.entries = ne;
            sc.entry_cap = new_ecap;
        }
        const uint32_t doff = static_cast<uint32_t>(sc.byte_count);
        std::memcpy(sc.bytes + doff, src, sz);
        sc.byte_count = need_bytes;
        sc.entries[sc.entry_count++] = {host_off, sz, doff};
    }
    void ClearStagedSsboDeltas() {
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            auto& sc = worker_ssbo_scratch_[w];
            if (sc.byte_cap > 4u * 1024u * 1024u) {
                if (sc.byte_count <= 2u * 1024u * 1024u) {
                    if (++sc.low_usage_frames >= 120u) {
                        std::free(sc.bytes);
                        sc.bytes = nullptr;
                        sc.byte_cap = 0;
                        sc.low_usage_frames = 0;
                    }
                } else {
                    sc.low_usage_frames = 0;
                }
            }
            sc.entry_count = 0;
            sc.byte_count = 0;
        }
    }
    void FreeStagedSsboDeltas() {
        for (uint32_t w = 0; w < kMaxWorkers; ++w) {
            std::free(worker_ssbo_scratch_[w].entries);
            std::free(worker_ssbo_scratch_[w].bytes);
            worker_ssbo_scratch_[w] = {};
        }
    }
    bool job_parallel_def_cb_ = false;
    bool constant_snapshot_active_ = false;
    bool bg_ssbo_refresh_active_ = false;
    bool bg_chain_constants_ = false;
    std::atomic<uint32_t> bg_ssbo_workers_done_{0};
    struct RbChunk {
        uint32_t entry_idx = 0;
        uint32_t rb_pos = 0;
        uint32_t word_off = 0;
        uint32_t word_cnt = 0;
        uint32_t hash_job_idx = UINT32_MAX;
    };
    std::vector<RbChunk> rb_chunks_;
    static constexpr uint32_t kMaxIndirectDraws = 16384u; // Stage1FrontEnd draw limit
    uint32_t indirect_draw_buf_[kMaxIndirectDraws]{};
    std::atomic<uint32_t> indirect_draw_count_{0};
    std::atomic<uint32_t> job_def_cb_cnt_{0};
    const uint8_t* job_fastmem_ = nullptr;
    TranslateSpanWorkerFn job_translate_span_ts_ = nullptr;
    void* job_translate_user_ = nullptr;
    uint32_t job_cur_frame_ = 0;
    std::vector<DrawResources>* cur_draw_res_mut_ = nullptr;
    std::atomic<uint32_t> next_vtx_cp_{0};
    std::atomic<uint32_t> next_def_cb_{0};
    std::atomic<uint32_t> next_ssbo_ref_{0};
    std::atomic<uint32_t> next_tex_draw_{0};
    std::atomic<uint64_t> job_ssbo_copy_bytes_{0};
    std::atomic<uint64_t> job_ssbo_skip_bytes_{0};
    bool job_prof_tex_ = false;
    uint64_t job_prof_w0_ns_[6]{}; // t0, after_vtx, after_dcb, after_ro, after_lrg, after_dp
    std::atomic<uint32_t> job_prof_ser_reasons_[8]{};
    std::atomic<uint32_t> job_kind_{0};
    ParallelForFn pfor_fn_ = nullptr;
    void* pfor_user_ = nullptr;
    uint32_t pfor_count_ = 0;

    const std::vector<PassBatch>* cur_passes_ = nullptr;
    const std::vector<DrawPacket>* cur_draws_ = nullptr;
    const std::vector<DrawResources>* cur_draw_res_ = nullptr;
    struct PassDrawChunk {
        uint16_t pass_idx = 0;
        uint32_t first_draw = 0;
        uint32_t draw_count = 0;
        uint8_t depth_ro = 0;
    };
    PassDrawChunk pass_chunks_[kMaxSecChunksPerFrame]{};
    uint32_t pass_chunk_count_ = 0;
    uint16_t pass_chunk_first_[kMaxPassesPerFrame]{};
    uint16_t pass_chunk_len_[kMaxPassesPerFrame]{};
    std::atomic<uint8_t> pass_chunk_ready_[kMaxSecChunksPerFrame]{};
    std::vector<uint64_t> mesh_args_off_; // byte offset inside mesh_arena_ for task+mesh DrawIndirect (UINT64_MAX if none)
    struct DrawXfbResolved {
        uint64_t host_off[4]{};
        uint32_t size[4]{};
        uint8_t mask = 0;
    };
    std::vector<DrawXfbResolved> draw_xfb_res_; // empty unless frame has XFB draws
    VkCommandBuffer pass_sec_cbs_[kMaxSecChunksPerFrame]{};
    std::vector<std::pair<uint64_t, uint64_t>> native_order_ranges_;
    std::atomic<uint32_t> next_pass_{0};
    std::atomic<uint32_t> active_workers_{0};
    std::atomic<uint64_t> job_epoch_{0};
    std::atomic<uint32_t> completed_workers_{0};
    std::atomic<uint32_t> workers_sleeping_{0};
    std::atomic<bool> stop_workers_{false};
    pthread_mutex_t worker_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    ui::PerfOverlay* perf_overlay_ = nullptr;
    DebugControlState* dbg_state_ = nullptr;
    std::vector<PassImageEntry> all_pass_images_;
    CaptureReads* capture_reads_ = nullptr;
    std::vector<struct MframeProbe>* frame_probes_ = nullptr;
    bool force_pass_dump_ = false;
    bool force_readback_ = false;
    pthread_cond_t worker_cv_ = PTHREAD_COND_INITIALIZER;
    void WakeWorkers();

    bool initialized_ = false;
};

} // namespace mariachii::gpu
