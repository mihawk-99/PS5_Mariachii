// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/attachment.hpp"
#include "gpu/attachment_plan.h"
#include "gpu/depth_reservation.h"
#include "gpu/tegra_swizzle.h"
#include "platform/memory_account.h"
#include "platform/ps5/log.h"
#include "platform/cache_flush.h"

#include <algorithm>
#include <cstring>
#include <pthread.h>
#include <unordered_map>
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
#include <immintrin.h>
#endif

namespace mariachii::gpu {

namespace {

// Tracks exact Direct Memory bytes owned by dedicated VolPool and non-arena DepthDedicated
// VkDeviceMemory allocations without altering ParallelRecorder's public layout.
struct DedicatedMemAccount {
    pthread_mutex_t mtx = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint64_t, uint64_t> vol_bytes;
    std::unordered_map<uint64_t, uint64_t> depth_bytes;
    uint64_t vol_total = 0;
    uint64_t depth_total = 0;

    DedicatedMemAccount() {
        pthread_mutexattr_t attr{};
        pthread_mutexattr_init(&attr);
        pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
        pthread_mutex_init(&mtx, &attr);
        pthread_mutexattr_destroy(&attr);
    }

    static uint64_t Key(VkDeviceMemory mem) {
        return reinterpret_cast<uint64_t>(mem);
    }

    void AddVol(VkDeviceMemory mem, uint64_t bytes) {
        if (mem == VK_NULL_HANDLE || bytes == 0ull) return;
        pthread_mutex_lock(&mtx);
        auto it = vol_bytes.find(Key(mem));
        if (it != vol_bytes.end()) {
            vol_total -= it->second;
            it->second = bytes;
        } else {
            vol_bytes.emplace(Key(mem), bytes);
        }
        vol_total += bytes;
        const uint64_t tot = vol_total;
        pthread_mutex_unlock(&mtx);
        platform::MemoryAccount::SetPoolBytes(platform::MemPool::VolPool, tot);
    }

    void RemoveVol(VkDeviceMemory mem) {
        if (mem == VK_NULL_HANDLE) return;
        pthread_mutex_lock(&mtx);
        auto it = vol_bytes.find(Key(mem));
        if (it != vol_bytes.end()) {
            vol_total = (vol_total >= it->second) ? (vol_total - it->second) : 0ull;
            vol_bytes.erase(it);
            const uint64_t tot = vol_total;
            pthread_mutex_unlock(&mtx);
            platform::MemoryAccount::SetPoolBytes(platform::MemPool::VolPool, tot);
            return;
        }
        pthread_mutex_unlock(&mtx);
    }

    void AddDepth(VkDeviceMemory mem, uint64_t bytes) {
        if (mem == VK_NULL_HANDLE || bytes == 0ull) return;
        pthread_mutex_lock(&mtx);
        auto it = depth_bytes.find(Key(mem));
        if (it != depth_bytes.end()) {
            depth_total -= it->second;
            it->second = bytes;
        } else {
            depth_bytes.emplace(Key(mem), bytes);
        }
        depth_total += bytes;
        const uint64_t tot = depth_total;
        pthread_mutex_unlock(&mtx);
        platform::MemoryAccount::SetPoolBytes(platform::MemPool::DepthDedicated, tot);
    }

    void RemoveDepth(VkDeviceMemory mem) {
        if (mem == VK_NULL_HANDLE) return;
        pthread_mutex_lock(&mtx);
        auto it = depth_bytes.find(Key(mem));
        if (it != depth_bytes.end()) {
            depth_total = (depth_total >= it->second) ? (depth_total - it->second) : 0ull;
            depth_bytes.erase(it);
            const uint64_t tot = depth_total;
            pthread_mutex_unlock(&mtx);
            platform::MemoryAccount::SetPoolBytes(platform::MemPool::DepthDedicated, tot);
            return;
        }
        pthread_mutex_unlock(&mtx);
    }
};

DedicatedMemAccount& GlobalDedicatedMemAccount() {
    static DedicatedMemAccount inst{};
    return inst;
}

// A diagnostic transaction borrows an idle frame slot. Submit
// once per batch, with every affected image back in its original layout before
// calling the sink. Disconnects therefore cannot strand a live image mid-copy.
class HistoryTransfer {
public:
    HistoryTransfer(VkContext& vk, VkCommandPool pool, VkCommandBuffer cb, VkFence fence,
                    DeviceBumpBuffer& buffer, ImageHistorySink sink, void* user,
                    TextureHistoryTransfer texture = nullptr, bool upload = false)
        : vk_(vk), pool_(pool), cb_(cb), fence_(fence), buffer_(buffer), sink_(sink), user_(user),
          texture_(texture), upload_(upload) {
        pending_.reserve(kMaxCopies);
    }

    bool Append(VkImage image, const ImageHistory& h, size_t bytes, const uint8_t* src = nullptr,
                bool fill = false) {
        if (!image || (!texture_ && !ValidateImageHistory(h, bytes))) return false;
        const size_t limit = std::min(buffer_.Capacity(), kStart + 4 * kImageHistoryChunkBytes);
        if (limit < kStart || bytes > limit - kStart) return false;
        if ((pending_.size() == kMaxCopies || cursor_ + bytes > limit) && !Flush()) return false;
        if (upload_) {
            auto* dst = buffer_.MappedBase() + cursor_;
            if (fill) std::memset(dst, h.format == VK_FORMAT_D16_UNORM ? 0xFF : 0, bytes);
            else if (src) std::memcpy(dst, src, bytes);
            else if (!texture_ || !texture_(user_, h, dst, bytes)) return false;
        }
        pending_.push_back({image, h, cursor_, bytes});
        cursor_ = AlignUp(cursor_ + bytes, 64u);
        return true;
    }

    bool Flush() {
        if (pending_.empty()) return true;
        const bool capture = !upload_;
        VkCommandBufferBeginInfo begin{};
        begin.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        begin.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        if (vk_.ResetCommandPool(vk_.device, pool_, 0) != VK_SUCCESS ||
            vk_.BeginCommandBuffer(cb_, &begin) != VK_SUCCESS) return false;
        for (size_t i = 0; i < pending_.size(); ++i) {
            const auto& c = pending_[i];
            const auto& h = c.header;
            const auto layout = static_cast<VkImageLayout>(h.layout);
            const auto xfer = capture ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            const VkAccessFlags access = capture ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT;
            constexpr VkAccessFlags all_access = VK_ACCESS_MEMORY_READ_BIT | VK_ACCESS_MEMORY_WRITE_BIT;
            VkImageAspectFlags aspects = h.aspect;
            if (h.format == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                aspects = VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT;
            }
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = c.image;
            barrier.subresourceRange = {aspects, 0, h.mips, 0, VK_REMAINING_ARRAY_LAYERS};
            if (i == 0 || pending_[i - 1].image != c.image) {
                // Only discard on the first upload. Subsequent batches may
                // continue the same mip, or copy stencil after writing depth.
                const uint32_t first_mip = TextureHistoryMinMip(h);
                const bool discard = !capture && h.mip == first_mip && !h.layer && !h.z && !h.row &&
                                     h.aspect != VK_IMAGE_ASPECT_STENCIL_BIT;
                barrier.oldLayout = discard ? VK_IMAGE_LAYOUT_UNDEFINED : layout;
                barrier.newLayout = xfer;
                barrier.srcAccessMask = discard ? 0u : all_access;
                barrier.dstAccessMask = access;
                vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                       0, 0, nullptr, 0, nullptr, 1, &barrier);
            }
            VkBufferImageCopy region{};
            region.bufferOffset = c.offset;
            region.imageSubresource = {h.aspect, h.mip, h.layer, 1};
            region.imageOffset = {0, static_cast<int32_t>(h.row), static_cast<int32_t>(h.z)};
            region.imageExtent = {std::max(1u, h.width >> h.mip), h.rows, 1};
            if (capture) vk_.CmdCopyImageToBuffer(cb_, c.image, xfer, buffer_.Handle(), 1, &region);
            else vk_.CmdCopyBufferToImage(cb_, buffer_.Handle(), c.image, xfer, 1, &region);
            if (i + 1 == pending_.size() || pending_[i + 1].image != c.image) {
                barrier.oldLayout = xfer;
                barrier.newLayout = layout;
                barrier.srcAccessMask = access;
                barrier.dstAccessMask = all_access;
                vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                       0, 0, nullptr, 0, nullptr, 1, &barrier);
            }
        }
        if (capture) {
            VkMemoryBarrier host{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                 VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_HOST_READ_BIT};
            vk_.CmdPipelineBarrier(cb_, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                                   0, 1, &host, 0, nullptr, 0, nullptr);
        } else {
            buffer_.ResetTo(cursor_);
            buffer_.FlushWritten();
            buffer_.Reset();
        }
        if (vk_.EndCommandBuffer(cb_) != VK_SUCCESS) return false;
#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
        // Release CPU cache lines before handing WB direct memory to RADV.
        for (size_t i = 0; i < cursor_; i += 64) mariachii::platform::FlushCacheLine(buffer_.MappedBase() + i);
        _mm_mfence();
#endif
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cb_;
        vk_.ResetFence(fence_);
        vk_.LockQueue();
        const VkResult result = vk_.QueueSubmit(vk_.graphics_queue, 1, &submit, fence_);
        vk_.UnlockQueue();
        if (result == VK_ERROR_DEVICE_LOST) VkContext::StopOnGpuError("history submit", result);
        if (result != VK_SUCCESS) return false;
        vk_.WaitFence(fence_);
        if (capture) {
            for (const auto& c : pending_) {
                auto* data = buffer_.MappedBase() + c.offset;
                if (texture_ ? !texture_(user_, c.header, data, c.bytes) : !sink_(user_, c.header, data, c.bytes)) return false;
            }
        }
        pending_.clear();
        cursor_ = kStart;
        return true;
    }

private:
    struct Copy {
        VkImage image;
        ImageHistory header;
        size_t offset, bytes;
    };
    static constexpr size_t kMaxCopies = 128;
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    // Keep the NRO runner's final framebuffer available for RGB assertions.
    static constexpr size_t kStart = ParallelRecorder::kRtWidth * ParallelRecorder::kRtHeight * 4u;
#else
    static constexpr size_t kStart = 0;
#endif
    VkContext& vk_;
    VkCommandPool pool_;
    VkCommandBuffer cb_;
    VkFence fence_;
    DeviceBumpBuffer& buffer_;
    ImageHistorySink sink_;
    void* user_;
    TextureHistoryTransfer texture_;
    bool upload_;
    std::vector<Copy> pending_;
    size_t cursor_ = kStart;
};

} // namespace

bool ParallelRecorder::TransferTextureHistory(VkImage image, const ImageHistory& descriptor,
                                              TextureHistoryTransfer transfer, void* user,
                                              bool upload, const uint8_t* resident) {
    if (!initialized_ || !image || !transfer || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || (!upload && !readback_buf_.IsCoherent())) return false;
    HistoryTransfer batch(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, nullptr, user, transfer, upload);
    // Use the original backing fill only where the image was initialized
    // with a known value. Shared mip tails carry actual captured bytes.
    return ForEachTextureHistoryChunk(descriptor, upload ? nullptr : resident,
                                      [&](const ImageHistory& chunk, size_t bytes) {
        return batch.Append(image, chunk, bytes, nullptr, upload && !HasTextureHistoryChunk(chunk, resident));
    }) && batch.Flush();
}

bool ParallelRecorder::CaptureImageHistory(ImageHistorySink sink, void* user) {
    if (!initialized_ || !sink || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || !readback_buf_.IsCoherent()) return false;
    HistoryTransfer transfer(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, sink, user);
    auto capture = [&](VkImage image, ImageHistory h) {
        // Scratch resources have no guest address. A never-transitioned
        // allocation has no defined prior contents to preserve.
        if (!h.gpu_va || h.layout == VK_IMAGE_LAYOUT_UNDEFINED) return true;
        h.frame = gpu_submit_seq_;
        const bool ok = ForEachImageHistoryChunk(h, [&](const ImageHistory& chunk, size_t bytes) {
            return transfer.Append(image, chunk, bytes);
        });
        if (!ok) platform::Log("gpu_rec: history capture failed kind=%u slot=%u fmt=%u", h.kind, h.slot, h.format);
        return ok;
    };
    for (uint32_t s = 1; s < rt_pool_active_; ++s) {
        const auto& sl = rt_pool_[s];
        ImageHistory h{};
        h.kind = ImageHistory::Color;
        h.slot = s;
        h.gpu_va = sl.rt_va;
        h.format = sl.vk_fmt;
        h.layout = sl.layout;
        h.width = sl.width;
        h.height = sl.height;
        h.last_used_frame = sl.last_used_frame;
        h.last_render_frame = sl.last_render_frame;
        if (sl.ever_rendered) h.flags |= ImageHistory::Rendered;
        if (!capture(sl.image, h)) return false;
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& dl = depth_pool_[s];
        ImageHistory h{};
        h.kind = ImageHistory::Depth;
        h.slot = s;
        h.gpu_va = dl.zeta_va;
        h.format = dl.vk_fmt;
        h.layout = dl.layout;
        h.width = dl.width;
        h.height = dl.height;
        h.layers = dl.layers;
        h.mips = dl.mip_levels;
        h.layer_stride = dl.layer_stride;
        h.layer_used_mask = dl.layer_used_mask;
        h.last_used_frame = dl.last_used_frame;
        if (dl.layout_init) h.flags |= ImageHistory::LayoutInit;
        if (dl.copied_base_depth) h.flags |= ImageHistory::CopiedBaseDepth;
        std::memcpy(h.mip_offsets, dl.mip_offsets, sizeof(h.mip_offsets));
        if (!capture(dl.image, h)) return false;
    }
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        const auto& vl = vol_pool_[s];
        ImageHistory h{};
        h.kind = ImageHistory::Volume;
        h.slot = s;
        h.gpu_va = vl.gpu_va;
        h.format = vl.format;
        h.layout = vl.layout;
        h.width = vl.width;
        h.height = vl.height;
        h.depth = vl.depth;
        h.layers = vl.array_layers;
        h.mips = vl.mip_levels;
        h.tex_type = vl.tex_type;
        h.layer_stride = vl.layer_stride;
        h.z_slab_stride = vl.z_slab_stride;
        h.z_block_depth = vl.z_block_depth;
        h.face_bytes = vl.face_bytes;
        h.layer_used_mask = vl.layer_used_mask;
        const uint32_t mip_cap = (vl.mip_levels < 8u) ? vl.mip_levels : 8u;
        const uint32_t mip_valid_mask = (mip_cap < 32u) ? ((1u << mip_cap) - 1u) : UINT32_MAX;
        uint32_t agg_mip_mask = vl.mip_written_mask;
        const uint32_t nl = (vl.array_layers < VolSlot::kMaxVolLayerMasks) ? vl.array_layers : VolSlot::kMaxVolLayerMasks;
        for (uint32_t l = 0u; l < nl; ++l) {
            agg_mip_mask |= vl.ever_layer_mip_written_mask[l];
        }
        h.mip_written_mask = static_cast<uint8_t>(agg_mip_mask & mip_valid_mask);
        h.last_used_frame = vl.last_used_frame;
        if ((vl.tex_type == 5u || vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u) {
            std::memcpy(h.mip_offsets, vl.cube_offsets, sizeof(h.mip_offsets));
        }
        if (!capture(vl.image, h)) return false;
    }
    return transfer.Flush();
}

bool ParallelRecorder::RestoreImageHistory(const std::vector<ImageHistoryRecord>& records) {
    if (records.empty()) return true;
    if (!initialized_ || wsi_frames_presented_ || fence_submitted_[0] || fence_submitted_[1] ||
        !readback_buf_.MappedBase() || !ValidateImageHistorySequence(records)) return false;
    // Use exact slot indices, including holes and multiple shapes at one VA.
    // Resolve rebuilds its bloom filters and view registry from these pools.
    auto allocate = [&](const ImageHistory& h) -> VkImage {
        const auto format = static_cast<VkFormat>(h.format);
        const auto layout = static_cast<VkImageLayout>(h.layout);
        const uint32_t s = h.slot;
        if (h.kind == ImageHistory::Color) {
            auto& sl = rt_pool_[s];
            if (sl.image) return VK_NULL_HANDLE;
            sl.rt_va = h.gpu_va;
            rt_pool_active_ = std::max(rt_pool_active_, s + 1);
            if (!EnsureRtSlotSize(s, h.width, h.height, format, false)) return VK_NULL_HANDLE;
            sl.layout = layout;
            sl.ever_rendered = (h.flags & ImageHistory::Rendered) != 0;
            sl.last_used_frame = h.last_used_frame;
            sl.last_render_frame = h.last_render_frame;
            sl.scheduled_render_frame = 0;
            return sl.image;
        }
        if (h.kind == ImageHistory::Depth) {
            auto& dl = depth_pool_[s];
            if (dl.image) return VK_NULL_HANDLE;
            dl.zeta_va = h.gpu_va;
            depth_pool_active_ = std::max(depth_pool_active_, s + 1);
            if (format == VK_FORMAT_D16_UNORM && h.layers >= 2u) {
                if (CreateDepthArraySlot(s, h.gpu_va, h.width, h.height, h.layers, h.mips,
                                         h.layer_stride, h.mip_offsets, VK_NULL_HANDLE) < 0) return VK_NULL_HANDLE;
            } else if (!EnsureDepthSlot(s, h.width, h.height, h.layers, format)) {
                return VK_NULL_HANDLE;
            }
            dl.layout = layout;
            dl.layout_init = (h.flags & ImageHistory::LayoutInit) != 0;
            dl.copied_base_depth = (h.flags & ImageHistory::CopiedBaseDepth) != 0;
            dl.layer_stride = h.layer_stride;
            dl.layer_used_mask = static_cast<uint8_t>(h.layer_used_mask);
            dl.last_used_frame = h.last_used_frame;
            std::memcpy(dl.mip_offsets, h.mip_offsets, sizeof(h.mip_offsets));
            return dl.image;
        }
        auto& vl = vol_pool_[s];
        if (vl.image || CreateVolSlot(s, h.gpu_va, h.width, h.height, h.depth, h.tex_type, format, h.mips) < 0 ||
            vl.array_layers != h.layers || vl.mip_levels != h.mips) return VK_NULL_HANDLE;
        vl.layout = layout;
        vl.layer_stride = h.layer_stride;
        vl.z_slab_stride = h.z_slab_stride;
        vl.z_block_depth = h.z_block_depth;
        vl.face_bytes = h.face_bytes;
        vl.layer_used_mask = static_cast<uint16_t>(h.layer_used_mask);
        vl.mip_written_mask = static_cast<uint8_t>(h.mip_written_mask);
        vl.ClearEverMipWritten();
        const uint32_t nl = (vl.array_layers < VolSlot::kMaxVolLayerMasks) ? vl.array_layers : VolSlot::kMaxVolLayerMasks;
        for (uint32_t l = 0u; l < nl; ++l) {
            vl.ever_layer_mip_written_mask[l] = vl.mip_written_mask;
        }
        vl.last_used_frame = h.last_used_frame;
        if ((vl.tex_type == 5u || vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u &&
            h.mip_offsets[1] != 0u) {
            std::memcpy(vl.cube_offsets, h.mip_offsets, sizeof(vl.cube_offsets));
        }
        return vl.image;
    };
    HistoryTransfer transfer(*ctx_, primary_pool_, primary_cb_, fence_, readback_buf_, nullptr, nullptr, nullptr, true);
    uint32_t kind = 0, slot = 0;
    VkImage image = VK_NULL_HANDLE;
    for (const auto& record : records) {
        const auto& h = record.header;
        if (kind != h.kind || slot != h.slot) {
            image = allocate(h);
            kind = h.kind;
            slot = h.slot;
        }
        if (!image || !transfer.Append(image, h, record.data.size(), record.data.data())) {
            platform::Log("gpu_rec: history restore failed kind=%u slot=%u fmt=%u", kind, slot, h.format);
            return false;
        }
    }
    if (!transfer.Flush()) return false;
    // Delay aging until the last allocation so the arena cannot reclaim a
    // frozen snapshot while a later image is still being restored.
    wsi_frames_presented_ = records.front().header.frame;
    gpu_submit_seq_ = wsi_frames_presented_;
    return true;
}

VkFormat ParallelRecorder::ResolvePassRtFormat(const PassBatch& pass, uint32_t rt_idx, bool is_swapchain) const {
    // Only a presented pass that draws straight into the output takes the output format.
    if (is_swapchain && !BlitsPresent()) {
        return rt_format_;
    }
    const uint32_t r = (rt_idx < 8u) ? rt_idx : 0u;
    const uint8_t raw = pass.rt_fmts[r];
    if (raw != 0u) {
        VkFormat vf = tegra::RenderTargetFormatToVk(raw);
        if ((pass.rt_unorm8_mask & (1u << r)) != 0u && tegra::IsVkFormatSrgb(vf)) {
            const VkFormat alias = tegra::SrgbToUnormAlias(vf);
            if (alias != VK_FORMAT_UNDEFINED) return alias;
        }
        return vf;
    }
    if (is_swapchain) return rt_format_;
    if ((pass.rt_srgb_mask & (1u << r)) != 0u) return VK_FORMAT_R8G8B8A8_SRGB;
    if ((pass.rt_unorm8_mask & (1u << r)) != 0u) return VK_FORMAT_R8G8B8A8_UNORM;
    return VK_FORMAT_R16G16B16A16_SFLOAT;
}

void ParallelRecorder::SyncRtArenaMemoryAccount() const {
    uint64_t used_b = 0;
    uint64_t free_b = 0;
    for (uint32_t a = 0; a < rt_arena_count_; ++a) {
        if (rt_arenas_[a].mem != VK_NULL_HANDLE) {
            used_b += rt_arenas_[a].alloc.UsedBytes();
            free_b += rt_arenas_[a].alloc.FreeBytes();
        }
    }
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::RtArenasUsed, used_b);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::RtArenasFree, free_b);
}

void ParallelRecorder::FreeRtMemory(VkDeviceMemory mem, int32_t arena_id,
                                    uint64_t arena_off, uint64_t arena_sz) {
    if (arena_id >= 0 && static_cast<uint32_t>(arena_id) < rt_arena_count_) {
        auto& ar = rt_arenas_[static_cast<uint32_t>(arena_id)];
        ar.alloc.Free(arena_off, arena_sz);
        if (arena_sz >= 64ull * 1024 * 1024 && ar.large_count > 0u) {
            --ar.large_count;
        }
        // Mark newly emptied overflow arenas (Arena[2..N-1]) with empty_since_frame so
        // ReapQuiescentRtArenaImages frees them after a 120-frame hysteresis window (or immediately
        // when DM is tight < 2 GiB), preventing rapid alloc/free thrashing on transient scenes.
        if (ctx_ && ctx_->device && arena_id >= 2 &&
            ar.mem != VK_NULL_HANDLE && ar.alloc.UsedBytes() == 0ull && ar.large_count == 0u) {
            const uint64_t cf = gpu_submit_seq_ + 1ull;
            if (ar.empty_since_frame == 0ull) ar.empty_since_frame = cf;
            uint64_t dm_free_bytes = 0;
            const bool urgent_dm = platform::GetCachedDmStats(&dm_free_bytes) && dm_free_bytes < (2048ull << 20);
            if (urgent_dm) {
                ctx_->FreeMemory(ctx_->device, ar.mem, nullptr);
                ar.mem = VK_NULL_HANDLE;
                ar.mem_type = UINT32_MAX;
                ar.alloc.Init(0);
                ar.empty_since_frame = 0ull;
                while (rt_arena_count_ > 2u && rt_arenas_[rt_arena_count_ - 1u].mem == VK_NULL_HANDLE) {
                    --rt_arena_count_;
                }
            }
        }
        SyncRtArenaMemoryAccount();
        return;
    }
    if (mem != VK_NULL_HANDLE && ctx_ && ctx_->device) {
        GlobalDedicatedMemAccount().RemoveDepth(mem);
        ctx_->FreeMemory(ctx_->device, mem, nullptr);
    }
}

void ParallelRecorder::DestroySwizzledViewTable(SwizzledViewTable*& tbl) {
    if (tbl == nullptr) return;
    if (ctx_ && ctx_->device) {
        const uint32_t sc = (tbl->count < kMaxSwizzledViews) ? tbl->count : kMaxSwizzledViews;
        for (uint32_t k = 0; k < sc; ++k) {
            if (tbl->entries[k].view) ctx_->DestroyImageView(ctx_->device, tbl->entries[k].view, nullptr);
        }
    }
    delete tbl;
    tbl = nullptr;
}

void ParallelRecorder::DestroyVolSubSliceTable(VolSubSliceTable*& tbl) {
    if (tbl == nullptr) return;
    if (ctx_ && ctx_->device) {
        for (auto& e : tbl->entries) {
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        }
    }
    delete tbl;
    tbl = nullptr;
}

const CachedTexture* ParallelRecorder::GetOrCreateVolSubSliceView(
    VolSlot& vl, uint32_t layer, uint32_t base_mip, uint32_t mip_count, bool as_2d_array) {
    if (!ctx_ || !ctx_->device || vl.image == VK_NULL_HANDLE) return nullptr;
    if (layer >= vl.array_layers || base_mip >= vl.mip_levels) return nullptr;
    const uint32_t max_m = vl.mip_levels - base_mip;
    const uint32_t use_mc = (mip_count == 0u || mip_count > max_m) ? max_m : mip_count;
    const uint32_t key = (layer & 0xFFFu) | ((base_mip & 0xFu) << 12) |
                         ((use_mc & 0xFu) << 16) | ((as_2d_array ? 1u : 0u) << 20);
    if (vl.sub_slice_table != nullptr) {
        for (const auto& e : vl.sub_slice_table->entries) {
            if (e.key == key) return &e.tex;
        }
    } else {
        vl.sub_slice_table = new VolSubSliceTable{};
    }
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = vl.image;
    ivci.viewType = as_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = vl.format;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, use_mc, layer, 1u};
    VkImageView v = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &v) != VK_SUCCESS || v == VK_NULL_HANDLE) {
        return nullptr;
    }
    SwizzledViewEntry entry{};
    entry.key = key;
    entry.view = v;
    entry.tex = {};
    entry.tex.gpu_va = vl.gpu_va + static_cast<uint64_t>(layer) * vl.layer_stride;
    entry.tex.width = (vl.width >> base_mip) > 0u ? (vl.width >> base_mip) : 1u;
    entry.tex.height = (vl.height >> base_mip) > 0u ? (vl.height >> base_mip) : 1u;
    entry.tex.image = vl.image;
    entry.tex.memory = vl.mem;
    entry.tex.view = v;
    vl.sub_slice_table->entries.push_back(entry);
    return &vl.sub_slice_table->entries.back().tex;
}

void ParallelRecorder::DestroyRetiredRt(RetiredRtImg& rr) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rr.swiz_table);
    if (rr.extra_view2) ctx_->DestroyImageView(ctx_->device, rr.extra_view2, nullptr);
    if (rr.extra_view1) ctx_->DestroyImageView(ctx_->device, rr.extra_view1, nullptr);
    if (rr.view_unorm) ctx_->DestroyImageView(ctx_->device, rr.view_unorm, nullptr);
    if (rr.view) ctx_->DestroyImageView(ctx_->device, rr.view, nullptr);
    if (rr.image) ctx_->DestroyImage(ctx_->device, rr.image, nullptr);
    FreeRtMemory(rr.mem, rr.arena_id, rr.arena_off, rr.arena_sz);
}

void ParallelRecorder::DestroyRetiredDepth(RetiredDepthImg& rd) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rd.swiz_table);
    for (uint32_t l = 0; l < 8u; ++l) {
        if (rd.layer_views[l]) ctx_->DestroyImageView(ctx_->device, rd.layer_views[l], nullptr);
    }
    for (VkImageView v : rd.layer_mip_views) {
        if (v) ctx_->DestroyImageView(ctx_->device, v, nullptr);
    }
    if (rd.att_view) ctx_->DestroyImageView(ctx_->device, rd.att_view, nullptr);
    if (rd.view_array && rd.view_array != rd.view) ctx_->DestroyImageView(ctx_->device, rd.view_array, nullptr);
    if (rd.view) ctx_->DestroyImageView(ctx_->device, rd.view, nullptr);
    if (rd.image) ctx_->DestroyImage(ctx_->device, rd.image, nullptr);
    FreeRtMemory(rd.mem, rd.arena_id, rd.arena_off, rd.arena_sz);
}

void ParallelRecorder::DestroyRetiredVol(RetiredVolImg& rv) {
    if (!ctx_ || !ctx_->device) return;
    DestroySwizzledViewTable(rv.swiz_table);
    DestroyVolSubSliceTable(rv.sub_slice_table);
    delete rv.cube_face_mip_table;
    rv.cube_face_mip_table = nullptr;
    for (uint32_t m = 0; m < 8u; ++m) {
        if (rv.mip_views[m]) ctx_->DestroyImageView(ctx_->device, rv.mip_views[m], nullptr);
        if (rv.mip_views_hi[m]) ctx_->DestroyImageView(ctx_->device, rv.mip_views_hi[m], nullptr);
    }
    for (uint32_t l = 0; l < 64u; ++l) {
        if (rv.layer_views[l]) ctx_->DestroyImageView(ctx_->device, rv.layer_views[l], nullptr);
    }
    for (uint32_t l = 0; l < 24u; ++l) {
        for (uint32_t m = 0; m < 8u; ++m) {
            if (rv.cube_face_mip_views[l][m]) {
                ctx_->DestroyImageView(ctx_->device, rv.cube_face_mip_views[l][m], nullptr);
            }
        }
    }
    if (rv.layered_view) ctx_->DestroyImageView(ctx_->device, rv.layered_view, nullptr);
    if (rv.cube_array_view) ctx_->DestroyImageView(ctx_->device, rv.cube_array_view, nullptr);
    if (rv.cube_view) ctx_->DestroyImageView(ctx_->device, rv.cube_view, nullptr);
    if (rv.view) ctx_->DestroyImageView(ctx_->device, rv.view, nullptr);
    if (rv.image) ctx_->DestroyImage(ctx_->device, rv.image, nullptr);
    if (rv.mem) {
        GlobalDedicatedMemAccount().RemoveVol(rv.mem);
        ctx_->FreeMemory(ctx_->device, rv.mem, nullptr);
    }
}

void ParallelRecorder::DestroyRtSlotImmediate(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kAllocatedRtSlots) return;
    auto& sl = rt_pool_[s];
    DestroySwizzledViewTable(sl.swiz_table);
    if (sl.view_r32_uint) ctx_->DestroyImageView(ctx_->device, sl.view_r32_uint, nullptr);
    if (sl.view_e5b9g9r9) ctx_->DestroyImageView(ctx_->device, sl.view_e5b9g9r9, nullptr);
    if (sl.view_unorm) ctx_->DestroyImageView(ctx_->device, sl.view_unorm, nullptr);
    if (sl.view) ctx_->DestroyImageView(ctx_->device, sl.view, nullptr);
    if (sl.image) ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
    FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
    sl = {};
}

void ParallelRecorder::RetireRtSlot(uint32_t s, uint64_t retire_frame) {
    if (s >= kAllocatedRtSlots) return;
    auto& sl = rt_pool_[s];
    if (sl.view || sl.image || sl.mem) {
        if (s >= 1u && s < kMaxRtSlots - 11u && sl.rt_va != 0ull) {
            if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
        }
        RetiredRtImg rr{};
        rr.view = sl.view;
        rr.view_unorm = sl.view_unorm;
        rr.image = sl.image;
        rr.mem = sl.mem;
        rr.retire_frame = retire_frame;
        rr.extra_view1 = sl.view_e5b9g9r9;
        rr.extra_view2 = sl.view_r32_uint;
        rr.width = sl.width;
        rr.height = sl.height;
        rr.vk_fmt = sl.vk_fmt;
        rr.is_srgb = sl.is_srgb;
        rr.has_storage = tegra::RtVkFormatSupportsStorage(
            (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE) ? tegra::SrgbToUnormAlias(sl.vk_fmt) : sl.vk_fmt);
        rr.arena_id = sl.arena_id;
        rr.arena_off = sl.arena_off;
        rr.arena_sz = sl.arena_sz;
        rr.swiz_table = sl.swiz_table;
        sl.swiz_table = nullptr;
        retired_rts_.push_back(rr);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(sl.swiz_table);
    }
    sl = {};
}

void ParallelRecorder::ReapQuiescentRtArenaImages(uint64_t cur_rt_frame) {
    if (!ctx_ || !ctx_->device) return;
    bool changed = false;
    if (!retired_rts_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_rts_.size(); ++i) {
            auto& rr = retired_rts_[i];
            if (rr.arena_id >= 0 && rr.retire_frame + 3ull <= cur_rt_frame) {
                DestroyRetiredRt(rr);
                changed = true;
            } else {
                retired_rts_[w++] = rr;
            }
        }
        retired_rts_.resize(w);
    }
    if (!retired_depths_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_depths_.size(); ++i) {
            auto& rd = retired_depths_[i];
            if (rd.arena_id >= 0 && rd.retire_frame + 3ull <= cur_rt_frame) {
                DestroyRetiredDepth(rd);
                changed = true;
            } else {
                if (w != i) retired_depths_[w] = std::move(rd);
                ++w;
            }
        }
        retired_depths_.resize(w);
    }
    if (changed) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
    // Release overflow arenas [2..N-1] that stayed completely empty across the hysteresis window.
    uint64_t dm_free_bytes = 0;
    const uint64_t hold_frames =
        (platform::GetCachedDmStats(&dm_free_bytes) && dm_free_bytes < (2048ull << 20)) ? 0ull : 120ull;
    bool freed_arena = false;
    for (uint32_t a = 2u; a < rt_arena_count_; ++a) {
        auto& ar = rt_arenas_[a];
        if (ar.mem != VK_NULL_HANDLE && ar.alloc.UsedBytes() == 0ull && ar.large_count == 0u) {
            if (ar.empty_since_frame == 0ull) ar.empty_since_frame = cur_rt_frame;
            if (cur_rt_frame >= ar.empty_since_frame + hold_frames) {
                ctx_->FreeMemory(ctx_->device, ar.mem, nullptr);
                ar.mem = VK_NULL_HANDLE;
                ar.mem_type = UINT32_MAX;
                ar.alloc.Init(0);
                ar.empty_since_frame = 0ull;
                freed_arena = true;
            }
        }
    }
    if (freed_arena) {
        while (rt_arena_count_ > 2u && rt_arenas_[rt_arena_count_ - 1u].mem == VK_NULL_HANDLE) {
            --rt_arena_count_;
        }
        SyncRtArenaMemoryAccount();
    }
}

bool ParallelRecorder::AllocRtMemory(uint64_t size, uint64_t align, uint32_t mem_type,
                                     VkDeviceMemory* out_mem, int32_t* out_arena_id,
                                     uint64_t* out_arena_off, uint64_t* out_arena_sz) {
    if (!ctx_ || !ctx_->device || size == 0) return false;
    const uint64_t eff_align = (align > 65536ull) ? align : 65536ull;
    const uint64_t eff_size = (size + 65535ull) & ~65535ull;
    if (eff_size > kRtArenaBytes) return false;
    const bool jumbo_rt = (eff_size >= 64ull * 1024 * 1024);
    const bool large_rt = (eff_size >= 32ull * 1024 * 1024);
    constexpr uint64_t kJumboTopReserve = AttachmentReserve::kSpan;
    auto lend_reserve = [&](uint32_t keep) {
        if (jumbo_rt) return false;
        AttachmentReserve reserve;
        for (uint32_t a = 0; a < AttachmentReserve::kCount && a < rt_arena_count_; ++a) {
            auto& ar = rt_arenas_[a];
            if (ar.mem && ar.mem_type == mem_type && !ar.large_count) reserve.pools[a] = &ar.alloc;
        }
        uint64_t off = 0;
        const int a = reserve.TryAllocate(eff_size, eff_align, keep, off);
        if (a < 0) return false;
        *out_mem = rt_arenas_[a].mem;
        *out_arena_id = a;
        *out_arena_off = off;
        *out_arena_sz = eff_size;
        SyncRtArenaMemoryAccount();
        return true;
    };
    // Keep the top of the boot arenas available for large atlases in the
    // normal path. Only actual demand under pressure may borrow these spans.
    auto small_ceil_for = [&](uint32_t a) -> uint64_t {
        const uint64_t arena_tot = (a < rt_arena_count_) ? rt_arenas_[a].alloc.TotalSize() : 0ull;
        if (a <= 1u && arena_tot >= 128ull * 1024 * 1024 && rt_arenas_[a].large_count == 0u) {
            return arena_tot - kJumboTopReserve;
        }
        return arena_tot;
    };
    auto try_existing = [&]() -> bool {
        auto try_arena_top = [&](uint32_t a) -> bool {
            if (a >= rt_arena_count_ || rt_arenas_[a].mem == VK_NULL_HANDLE || rt_arenas_[a].mem_type != mem_type) {
                return false;
            }
            uint64_t off = 0;
            if (rt_arenas_[a].alloc.AllocTop(eff_size, eff_align, &off)) {
                rt_arenas_[a].empty_since_frame = 0ull;
                if (jumbo_rt) ++rt_arenas_[a].large_count;
                *out_mem = rt_arenas_[a].mem;
                *out_arena_id = static_cast<int32_t>(a);
                *out_arena_off = off;
                *out_arena_sz = eff_size;
                SyncRtArenaMemoryAccount();
                return true;
            }
            return false;
        };
        auto try_arena_below = [&](uint32_t a, uint64_t ceil_a) -> bool {
            if (a >= rt_arena_count_ || rt_arenas_[a].mem == VK_NULL_HANDLE || rt_arenas_[a].mem_type != mem_type) {
                return false;
            }
            const uint64_t arena_tot = rt_arenas_[a].alloc.TotalSize();
            if (arena_tot == 0ull) return false;
            uint64_t off = 0;
            const bool ok = (ceil_a < arena_tot)
                                ? rt_arenas_[a].alloc.AllocBelow(eff_size, eff_align, ceil_a, &off)
                                : rt_arenas_[a].alloc.Alloc(eff_size, eff_align, &off);
            if (ok) {
                rt_arenas_[a].empty_since_frame = 0ull;
                *out_mem = rt_arenas_[a].mem;
                *out_arena_id = static_cast<int32_t>(a);
                *out_arena_off = off;
                *out_arena_sz = eff_size;
                SyncRtArenaMemoryAccount();
                return true;
            }
            return false;
        };
        // Fill permanent pools first so small long-lived images do not
        // pin the last allocation in an otherwise empty overflow arena.
        if (jumbo_rt) {
            if (try_arena_top(1u) || try_arena_top(0u)) return true;
        } else {
            if (large_rt) {
                for (uint32_t a = 0; a < 2u && a < rt_arena_count_; ++a) {
                    if (small_ceil_for(a) == rt_arenas_[a].alloc.TotalSize() && try_arena_top(a)) return true;
                }
            }
            for (uint32_t a = 0; a < 2u && a < rt_arena_count_; ++a) {
                if (try_arena_below(a, small_ceil_for(a))) return true;
            }
            if (eff_size <= (4ull << 20) && lend_reserve(1)) return true;
        }
        AttachmentPlacement choice;
        for (uint32_t a = 2; a < rt_arena_count_; ++a) {
            const auto& ar = rt_arenas_[a];
            if (ar.mem && ar.mem_type == mem_type)
                choice.Consider(static_cast<int>(a), ar.alloc, eff_size, eff_align, large_rt);
        }
        if (choice.arena < 0) return false;
        auto& ar = rt_arenas_[choice.arena];
        if (!ar.alloc.ReserveAt(choice.offset, eff_size)) return false;
        ar.empty_since_frame = 0;
        if (jumbo_rt) ++ar.large_count;
        *out_mem = ar.mem;
        *out_arena_id = choice.arena;
        *out_arena_off = choice.offset;
        *out_arena_sz = eff_size;
        SyncRtArenaMemoryAccount();
        return true;
    };

    if (try_existing()) return true;

    // Reclaim any GPU-quiescent (+3 frames, > kFramesInFlight=2) retired arena images with zero stalls.
    const uint64_t cf = gpu_submit_seq_ + 1ull;
    ReapQuiescentRtArenaImages(cf);
    if (try_existing()) return true;

    // Borrow the unused top 84 MiB of Arena[0] / Arena[2] (keeping 1 intact 84 MiB jumbo reserve
    // in Arena[1]) BEFORE spawning 64-128 MiB overflow arenas [3..N-1], avoiding +168 MiB of
    // stranded boot-arena headroom.
    if (lend_reserve(1)) return true;

    // Retire genuinely GPU-quiescent stale large transient RTs (>0.4s) and depths (>0.27s; or >4 frames
    // for competing >=64 MiB jumbo shadow atlases) back into RtMemoryArena while strictly protecting
    // <=256x256 baked LUT/GI/shadow RTs & D16 shadow arrays.
    auto retire_stale_arena_slots = [&](uint64_t rt_age, uint64_t dp_age, uint64_t jumbo_dp_age) -> bool {
        bool any = false;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            if (rt_pool_[rs].image != VK_NULL_HANDLE && rt_pool_[rs].arena_id >= 0 &&
                (rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u) &&
                rt_pool_[rs].CanReclaim(cf, rt_age)) {
                RetireRtSlot(rs, rt_pool_[rs].last_used_frame);
                any = true;
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image != VK_NULL_HANDLE && dl.arena_id >= 0) {
                const bool is_static_shadow =
                    (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                     (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                const uint64_t base_age = (dl.arena_sz >= 64ull * 1024 * 1024) ? jumbo_dp_age : dp_age;
                const uint64_t age = is_static_shadow ? std::max<uint64_t>(base_age, 90ull) : base_age;
                if (dl.last_used_frame + age < cf) {
                    RetireDepthSlot(ds, dl.last_used_frame);
                    any = true;
                }
            }
        }
        return any;
    };
    if (retire_stale_arena_slots(24ull, 16ull, jumbo_rt ? 3ull : 16ull)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }

    auto add_chunk = [&](uint64_t chunk_bytes) -> bool {
        if (chunk_bytes < eff_size) return false;
        uint32_t reuse_idx = UINT32_MAX;
        for (uint32_t a = 2u; a < rt_arena_count_; ++a) {
            if (rt_arenas_[a].mem == VK_NULL_HANDLE) {
                reuse_idx = a;
                break;
            }
        }
        if (reuse_idx == UINT32_MAX && rt_arena_count_ >= kMaxRtArenas) return false;
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.allocationSize = chunk_bytes;
        ai.memoryTypeIndex = mem_type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        const bool extra = rt_arena_count_ >= 2u && chunk_bytes > eff_size;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &mem, extra) != VK_SUCCESS || mem == VK_NULL_HANDLE) {
            return false;
        }
        const uint32_t idx = (reuse_idx != UINT32_MAX) ? reuse_idx : rt_arena_count_++;
        rt_arenas_[idx].mem = mem;
        rt_arenas_[idx].mem_type = mem_type;
        rt_arenas_[idx].alloc.Init(chunk_bytes);
        rt_arenas_[idx].large_count = 0;
        rt_arenas_[idx].empty_since_frame = 0ull;
        SyncRtArenaMemoryAccount();
        platform::Log("gpu_rec: RtMemoryArena[%u] reserved %.0f MiB (mt=%u)",
                      idx, static_cast<double>(chunk_bytes) / (1024.0 * 1024.0), mem_type);
        return true;
    };
    auto cur_rt_arena_bytes = [&]() -> uint64_t {
        uint64_t total = 0ull;
        for (uint32_t a = 0u; a < rt_arena_count_; ++a) {
            if (rt_arenas_[a].mem != VK_NULL_HANDLE) total += rt_arenas_[a].alloc.TotalSize();
        }
        return total;
    };

#if !defined(MARIACHII_HOST_BUILD) || defined(MARIACHII_LINUX_TITLE)
    // Pre-reserve 2x 128 MiB = 256 MiB contiguous Direct Memory at boot while DM is unfragmented
    // (matching FreeRtMemory's 2-arena permanent baseline). Overflow arenas [2..9] allocate on
    // demand in pressure-sized chunks up to kSoftRtArenaBytes (576 MiB)
    // before forcing stale-slot reuse, and return cleanly to Direct Memory once idle.
    if (rt_arena_count_ == 0) {
        (void)add_chunk(kRtArenaBytes);
        (void)add_chunk(kRtArenaBytes);
        if (try_existing()) return true;
    }
    if (rt_arena_count_ < kMaxRtArenas) {
        tex_cache_.ReapRetired();
        tex_cache_.ReleaseEmptySlabs(false, 16u);
    }
#endif
    uint64_t available = UINT64_MAX, largest = UINT64_MAX;
    (void)platform::GetCachedDmStats(&available, &largest);
    const uint64_t overflow_sz = AttachmentPlacement::Growth(eff_size, kRtArenaBytes, available, largest);
    auto grow = [&](uint64_t budget) {
        const uint64_t live = cur_rt_arena_bytes();
        if (live >= budget || eff_size > budget - live) return false;
        if (overflow_sz <= budget - live && add_chunk(overflow_sz)) return try_existing();
        // A smaller request can succeed even if the driver cannot assemble
        // a whole arena. Never round the image requirements down.
        return overflow_sz != eff_size && add_chunk(eff_size) && try_existing();
    };
    if (grow(kSoftRtArenaBytes)) return true;

    if (lend_reserve(0)) return true;

    // Zero-stall reclaim before crossing kSoftRtArenaBytes (576 MiB): retire GPU-quiescent
    // (>=3 frames, strictly past F-1 temporal history and kFramesInFlight=2) large transient RTs/depths.
    if (retire_stale_arena_slots(2ull, 2ull, 2ull)) {
        ReapQuiescentRtArenaImages(cf);
        if (try_existing()) return true;
    }
    // Extra slots allow smaller arenas, never a larger total backing budget.
    if (grow(16u * kRtArenaBytes)) return true;
    if (jumbo_rt) {
        // Evict any quiescent RTs/depths that previously spilled into Arena[0..1]'s top 84 MiB
        // jumbo reserve (including stale <=256x256 slots >0.4s old) so 4096x4096 shadow atlases never OOM.
        const uint64_t jumbo_floor = (kRtArenaBytes > kJumboTopReserve) ? (kRtArenaBytes - kJumboTopReserve) : 0ull;
        bool evicted_spill = false;
        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
            const auto& sl = rt_pool_[rs];
            if (sl.image != VK_NULL_HANDLE && sl.arena_id >= 0 && sl.arena_id <= 1 &&
                sl.arena_off + sl.arena_sz > jumbo_floor) {
                const uint64_t min_age = (sl.width > 256u || sl.height > 256u) ? 2ull : 24ull;
                if (sl.CanReclaim(cf, min_age)) {
                    RetireRtSlot(rs, sl.last_used_frame);
                    evicted_spill = true;
                }
            }
        }
        for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
            const auto& dl = depth_pool_[ds];
            if (dl.image != VK_NULL_HANDLE && dl.arena_id >= 0 && dl.arena_id <= 1 &&
                dl.arena_off + dl.arena_sz > jumbo_floor) {
                const bool is_static_shadow =
                    (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                     (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                const uint64_t min_age = is_static_shadow ? 45ull : 2ull;
                if (dl.last_used_frame + min_age < cf) {
                    RetireDepthSlot(ds, dl.last_used_frame);
                    evicted_spill = true;
                }
            }
        }
        if (evicted_spill) {
            ReapQuiescentRtArenaImages(cf);
            if (try_existing()) return true;
        }
    }
    if (lend_reserve(0)) return true;
    return false;
}

bool ParallelRecorder::EnsureRtSlotSize(uint32_t s, uint32_t w, uint32_t h, VkFormat want_fmt, bool allow_pool_evict) {
    if (s >= kAllocatedRtSlots) return false;
    if (w == 0u) w = kRtWidth;
    if (h == 0u) h = kRtHeight;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    const VkFormat slot_fmt = (s == 0 && !ctx_->has_swapchain)
                                  ? rt_format_
                                  : ((want_fmt != VK_FORMAT_UNDEFINED) ? want_fmt : VK_FORMAT_R16G16B16A16_SFLOAT);
    const bool want_srgb = tegra::IsVkFormatSrgb(slot_fmt);
    const bool want_e5 = (slot_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32);
    const bool want_r32 = (slot_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 ||
                           slot_fmt == VK_FORMAT_R8G8B8A8_UNORM ||
                           slot_fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                           slot_fmt == VK_FORMAT_B8G8R8A8_UNORM ||
                           slot_fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                           slot_fmt == VK_FORMAT_A2B10G10R10_UNORM_PACK32 ||
                           slot_fmt == VK_FORMAT_R16G16_SFLOAT ||
                           slot_fmt == VK_FORMAT_R16G16_UNORM ||
                           slot_fmt == VK_FORMAT_R32_SFLOAT);
    auto& sl = rt_pool_[s];
    if (sl.image != VK_NULL_HANDLE && sl.width == w && sl.height == h) {
        if (sl.vk_fmt == slot_fmt) return true;
        if (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE &&
            tegra::SrgbToUnormAlias(sl.vk_fmt) == slot_fmt) {
            return true;
        }
    }
    if (s >= 1u && s < kMaxRtSlots - 11u) {
        if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    }
    if (sl.image != VK_NULL_HANDLE || sl.mem != VK_NULL_HANDLE) {
        // Defer destruction by 4 frames instead of stalling the whole GPU via DeviceWaitIdle!
        RetiredRtImg rr{};
        rr.view = sl.view;
        rr.view_unorm = sl.view_unorm;
        rr.image = sl.image;
        rr.mem = sl.mem;
        rr.retire_frame = gpu_submit_seq_ + 1ull;
        rr.extra_view1 = sl.view_e5b9g9r9;
        rr.extra_view2 = sl.view_r32_uint;
        rr.width = sl.width;
        rr.height = sl.height;
        rr.vk_fmt = sl.vk_fmt;
        rr.is_srgb = sl.is_srgb;
        rr.has_storage = tegra::RtVkFormatSupportsStorage(
            (sl.is_srgb && sl.view_unorm != VK_NULL_HANDLE) ? tegra::SrgbToUnormAlias(sl.vk_fmt) : sl.vk_fmt);
        rr.arena_id = sl.arena_id;
        rr.arena_off = sl.arena_off;
        rr.arena_sz = sl.arena_sz;
        rr.swiz_table = sl.swiz_table;
        sl.swiz_table = nullptr;
        retired_rts_.push_back(rr);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(sl.swiz_table);
    }
    sl.view_r32_uint = VK_NULL_HANDLE;
    sl.view_e5b9g9r9 = VK_NULL_HANDLE;
    sl.view_unorm = VK_NULL_HANDLE;
    sl.view = VK_NULL_HANDLE;
    sl.image = VK_NULL_HANDLE;
    sl.mem = VK_NULL_HANDLE;
    sl.tex = {};
    sl.tex_unorm = {};
    sl.tex_e5b9g9r9 = {};
    sl.tex_r32_uint = {};
    sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    sl.ever_rendered = false;
    sl.width = 0;
    sl.height = 0;
    sl.vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
    sl.is_srgb = false;
    sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;

    // Fast path: recycle an identical GPU-quiescent RT image from retired_rts_ with zero Vulkan allocs
    // (eliminates Direct Memory fragmentation & vkAllocateMemory latency during dynamic-res shifts!).
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const VkFormat unorm_alias = want_srgb ? tegra::SrgbToUnormAlias(slot_fmt) : VK_FORMAT_UNDEFINED;
    const VkFormat img_base_fmt = (want_srgb && unorm_alias != VK_FORMAT_UNDEFINED) ? unorm_alias : slot_fmt;
    const bool want_storage = tegra::RtVkFormatSupportsStorage(img_base_fmt);
    for (size_t ri = 0; ri < retired_rts_.size(); ++ri) {
        auto& rr = retired_rts_[ri];
        if (rr.retire_frame + 3ull <= cur_rt_frame &&
            rr.image != VK_NULL_HANDLE && rr.mem != VK_NULL_HANDLE && rr.view != VK_NULL_HANDLE &&
            rr.width == w && rr.height == h && rr.vk_fmt == slot_fmt &&
            rr.is_srgb == want_srgb && rr.has_storage == want_storage &&
            (!want_srgb || rr.view_unorm != VK_NULL_HANDLE || tegra::SrgbToUnormAlias(slot_fmt) == VK_FORMAT_UNDEFINED) &&
            (!want_e5 || rr.extra_view1 != VK_NULL_HANDLE) &&
            (!want_r32 || rr.extra_view2 != VK_NULL_HANDLE)) {
            sl.image = rr.image;
            sl.mem = rr.mem;
            sl.view = rr.view;
            sl.view_unorm = rr.view_unorm;
            sl.view_e5b9g9r9 = rr.extra_view1;
            sl.view_r32_uint = rr.extra_view2;
            sl.arena_id = rr.arena_id;
            sl.arena_off = rr.arena_off;
            sl.arena_sz = rr.arena_sz;
            DestroySwizzledViewTable(rr.swiz_table);
            retired_rts_[ri] = retired_rts_.back();
            retired_rts_.pop_back();
            sl.width = w;
            sl.height = h;
            sl.vk_fmt = slot_fmt;
            sl.is_srgb = want_srgb;
            sl.tex = {};
            sl.tex.gpu_va = sl.rt_va; sl.tex.width = w; sl.tex.height = h;
            sl.tex.image = sl.image; sl.tex.memory = sl.mem; sl.tex.view = sl.view;
            if (sl.view_unorm != VK_NULL_HANDLE) {
                sl.tex_unorm = sl.tex;
                sl.tex_unorm.view = sl.view_unorm;
            }
            if (sl.view_e5b9g9r9 != VK_NULL_HANDLE) {
                sl.tex_e5b9g9r9 = sl.tex;
                sl.tex_e5b9g9r9.view = sl.view_e5b9g9r9;
            }
            if (sl.view_r32_uint != VK_NULL_HANDLE) {
                sl.tex_r32_uint = sl.tex;
                sl.tex_r32_uint.view = sl.view_r32_uint;
            }
            sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            sl.ever_rendered = false;
            return true;
        }
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    // Create sRGB RTs with a UNORM base format + MUTABLE_FORMAT_BIT so sl.view (sRGB) applies
    // hardware Linear->sRGB encoding on render AND CmdBlitImage to the UNORM WSI swapchain
    // preserves the sRGB-encoded bytes without double-linearizing!
    // Also set MUTABLE_FORMAT_BIT on B10G11R11 RTs so shaders sampling them via E5B9G9R9 TICs
    // (tic_fmt=0x20, e.g. neural upscaler input) can bind a zero-copy E5B9G9R9 view alias.
    ici.flags = (want_srgb || want_e5 || want_r32) ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : 0u;
    if (want_srgb && want_storage) {
        ici.flags |= static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_EXTENDED_USAGE_BIT);
    }
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = img_base_fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                (want_storage ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &sl.image) != VK_SUCCESS) {
        if ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
            ici.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &sl.image) != VK_SUCCESS) return false;
        } else {
            return false;
        }
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, sl.image, &req);
    const uint32_t mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    auto try_alloc_rt_mem = [&]() -> bool {
        if (AllocRtMemory(req.size, req.alignment, mem_type, &sl.mem, &sl.arena_id, &sl.arena_off, &sl.arena_sz)) {
            return true;
        }
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        return (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &sl.mem) == VK_SUCCESS);
    };
    if (!try_alloc_rt_mem()) {
        const uint64_t cf = gpu_submit_seq_ + 1ull;
        auto reap_all_retired_rts = [&]() {
            if (!retired_rts_.empty()) {
                for (auto& rr : retired_rts_) {
                    DestroyRetiredRt(rr);
                }
                retired_rts_.clear();
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
        };
        if (oom_sweep_frame_ != cf) {
            ctx_->LockQueue();
            ctx_->WaitDevice();
            ctx_->UnlockQueue();
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
            tex_cache_.ReapAllRetired();
            tex_cache_.ReleaseEmptySlabs(false);
        } else {
            // DeviceWaitIdle already ran earlier during this ResolveFrame(cf) before RecordFrame(cf).
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
        }
        if (!try_alloc_rt_mem()) {
            if (allow_pool_evict && oom_sweep_frame_ != cf) {
                tex_cache_.EvictStale(240u);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
            }
            if (!try_alloc_rt_mem() && allow_pool_evict && oom_sweep_frame_ != cf) {
                oom_sweep_frame_ = cf;
                const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                    if (rs == s || rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                    if (rt_pool_[rs].CanReclaim(cf, 16ull)) {
                        DestroyRtSlotImmediate(rs);
                    }
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    const auto& dl = depth_pool_[ds];
                    if (dl.image == VK_NULL_HANDLE) continue;
                    const bool is_static_shadow =
                        (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                         (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                    if (dl.last_used_frame + (is_static_shadow ? 90ull : 16ull) < cf) {
                        DestroyDepthSlot(ds);
                    }
                }
                while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge() &&
                        vol_pool_[vs].last_used_frame + 16ull < cf) {
                        DestroyVolSlot(vs);
                    }
                }
                while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --vol_pool_active_;
                }
                tex_cache_.EvictStale(90u, /*emergency_lru=*/true);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            if (!try_alloc_rt_mem() && rt_oom_hard_frame_ != cf) {
                rt_oom_hard_frame_ = cf;
                ctx_->LockQueue();
                ctx_->WaitDevice();
                ctx_->UnlockQueue();
                reap_all_retired_rts();
                ReapAllRetiredDepths();
                ReapAllRetiredVols();
                if (allow_pool_evict && !try_alloc_rt_mem()) {
                    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                        if (rs == s || rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                        if ((rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u) &&
                            rt_pool_[rs].CanReclaim(cf, 1ull)) {
                            DestroyRtSlotImmediate(rs);
                        }
                    }
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        const auto& dl = depth_pool_[ds];
                        if (dl.image == VK_NULL_HANDLE) continue;
                        const bool is_static_shadow =
                            (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                             (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                        if (dl.last_used_frame + (is_static_shadow ? 30ull : 1ull) < cf) {
                            DestroyDepthSlot(ds);
                        }
                    }
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                if (sl.mem == VK_NULL_HANDLE && !try_alloc_rt_mem()) {
                    tex_cache_.EvictStale(60u, /*emergency_lru=*/true);
                    tex_cache_.ReapAllRetired();
                    tex_cache_.ReleaseEmptySlabs(false);
                }
            }
            if (sl.mem == VK_NULL_HANDLE && !try_alloc_rt_mem()) {
                platform::Log("gpu_rec: EnsureRtSlotSize OOM slot=%u %ux%u fmt=%d req=%.1f MiB "
                              "arenas=%u[%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u] ret=%zu/%zu",
                              s, w, h, static_cast<int>(slot_fmt), static_cast<double>(req.size) / (1024.0 * 1024.0),
                              rt_arena_count_,
                              rt_arena_count_ > 0u ? static_cast<double>(rt_arenas_[0].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 0u ? rt_arenas_[0].large_count : 0u,
                              rt_arena_count_ > 1u ? static_cast<double>(rt_arenas_[1].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 1u ? rt_arenas_[1].large_count : 0u,
                              rt_arena_count_ > 2u ? static_cast<double>(rt_arenas_[2].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 2u ? rt_arenas_[2].large_count : 0u,
                              rt_arena_count_ > 3u ? static_cast<double>(rt_arenas_[3].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 3u ? rt_arenas_[3].large_count : 0u,
                              rt_arena_count_ > 4u ? static_cast<double>(rt_arenas_[4].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 4u ? rt_arenas_[4].large_count : 0u,
                              rt_arena_count_ > 5u ? static_cast<double>(rt_arenas_[5].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 5u ? rt_arenas_[5].large_count : 0u,
                              retired_rts_.size(), retired_depths_.size());
                ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
                sl.image = VK_NULL_HANDLE;
                sl.rt_va = 0;
                sl.rt_cpu_va = 0;
                return false;
            }
        }
    }
    if (ctx_->BindImageMemory(ctx_->device, sl.image, sl.mem, sl.arena_id >= 0 ? sl.arena_off : 0ull) != VK_SUCCESS) {
        FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
        ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.mem = VK_NULL_HANDLE;
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        sl.image = VK_NULL_HANDLE;
        sl.rt_va = 0;
        sl.rt_cpu_va = 0;
        return false;
    }
    VkImageViewUsageCreateInfo srgb_view_usage{};
    srgb_view_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    srgb_view_usage.usage = ici.usage & ~static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    if (want_srgb && (ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) != 0u) {
        ivci.pNext = &srgb_view_usage;
    }
    ivci.image = sl.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = slot_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &sl.view) != VK_SUCCESS) {
        FreeRtMemory(sl.mem, sl.arena_id, sl.arena_off, sl.arena_sz);
        ctx_->DestroyImage(ctx_->device, sl.image, nullptr);
        sl.mem = VK_NULL_HANDLE;
        sl.arena_id = -1; sl.arena_off = 0; sl.arena_sz = 0;
        sl.image = VK_NULL_HANDLE;
        sl.rt_va = 0;
        sl.rt_cpu_va = 0;
        return false;
    }
    if (want_srgb) {
        VkImageViewCreateInfo uvci = ivci;
        uvci.pNext = nullptr;
        uvci.format = tegra::SrgbToUnormAlias(slot_fmt);
        if (uvci.format != VK_FORMAT_UNDEFINED &&
            ctx_->CreateImageView(ctx_->device, &uvci, nullptr, &sl.view_unorm) == VK_SUCCESS) {
            sl.tex_unorm = {};
            sl.tex_unorm.gpu_va = sl.rt_va; sl.tex_unorm.width = w; sl.tex_unorm.height = h;
            sl.tex_unorm.image = sl.image; sl.tex_unorm.memory = sl.mem; sl.tex_unorm.view = sl.view_unorm;
        }
    }
    if (want_e5) {
        VkImageViewUsageCreateInfo e5_usage{};
        e5_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        e5_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
        VkImageViewCreateInfo e5ci = ivci;
        e5ci.pNext = &e5_usage;
        e5ci.format = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        if (ctx_->CreateImageView(ctx_->device, &e5ci, nullptr, &sl.view_e5b9g9r9) == VK_SUCCESS) {
            sl.tex_e5b9g9r9 = {};
            sl.tex_e5b9g9r9.gpu_va = sl.rt_va; sl.tex_e5b9g9r9.width = w; sl.tex_e5b9g9r9.height = h;
            sl.tex_e5b9g9r9.image = sl.image; sl.tex_e5b9g9r9.memory = sl.mem; sl.tex_e5b9g9r9.view = sl.view_e5b9g9r9;
        }
    }
    if (want_r32) {
        VkImageViewUsageCreateInfo r32_usage{};
        r32_usage.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
        r32_usage.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                          ((ici.usage & VK_IMAGE_USAGE_STORAGE_BIT) ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u);
        VkImageViewCreateInfo r32ci = ivci;
        r32ci.pNext = &r32_usage;
        r32ci.format = VK_FORMAT_R32_UINT;
        if (ctx_->CreateImageView(ctx_->device, &r32ci, nullptr, &sl.view_r32_uint) == VK_SUCCESS) {
            sl.tex_r32_uint = {};
            sl.tex_r32_uint.gpu_va = sl.rt_va; sl.tex_r32_uint.width = w; sl.tex_r32_uint.height = h;
            sl.tex_r32_uint.image = sl.image; sl.tex_r32_uint.memory = sl.mem; sl.tex_r32_uint.view = sl.view_r32_uint;
        }
    }
    sl.width = w;
    sl.height = h;
    sl.vk_fmt = slot_fmt;
    sl.is_srgb = want_srgb;
    sl.tex = {};
    sl.tex.gpu_va = sl.rt_va; sl.tex.width = w; sl.tex.height = h;
    sl.tex.image = sl.image; sl.tex.memory = sl.mem; sl.tex.view = sl.view;
    sl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    sl.ever_rendered = false;
    return true;
}

bool ParallelRecorder::PrepareMipFeedback(const std::vector<PassBatch>& passes,
                                          const std::vector<DrawPacket>& draws) {
    // A sampled view may span the entire mip chain even when the shader only
    // reads the adjacent level. A whole-image transition to COLOR_ATTACHMENT
    // would invalidate that descriptor. Render the new level out of place.
    std::memset(mip_targets_, 0, passes.size() * sizeof(mip_targets_[0]));
    struct Need { VkFormat fmt{}; uint32_t w{}, h{}; };
    Need needs[kMipTargets]{};
    const auto sampled = [&](const PassBatch& pass, VkImage image) {
        const size_t end = std::min(draws.size(), size_t(pass.first_draw) + pass.draw_count);
        for (size_t i = pass.first_draw; i < end; ++i) {
            const auto* pipe = pipe_cache_.FindById(draws[i].pipeline_id);
            if (!pipe) continue;
            uint32_t count = 0;
            const auto* bound = DrawBoundsFor(static_cast<uint32_t>(i), &count);
            if (!bound) continue;
            const auto aliases = [&](uint32_t index) {
                if (index >= count || !bound[index].a) return false;
                const auto* tex = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(bound[index].a));
                return tex->image == image;
            };
            for (uint32_t b = 0; b < pipe->bindings.size() && b < count; ++b) {
                const auto& binding = pipe->bindings[b];
                if (binding.type != 2u) continue;
                if (aliases(b)) return true;
                if (binding.count <= 1u || b >= pipe->binding_array_base.size()) continue;
                const uint32_t base = pipe->binding_array_base[b];
                if (!base) continue;
                for (uint32_t j = 1; j < binding.count; ++j)
                    if (aliases(base + j - 1u)) return true;
            }
        }
        return false;
    };
    uint64_t lo = UINT64_MAX, hi = 0;
    for (uint32_t v = 0; v < vol_pool_active_; ++v) {
        const auto& vl = vol_pool_[v];
        if (vl.mip_levels < 2 || !vl.image || (vl.tex_type != 1 && vl.tex_type != 7)) continue;
        lo = std::min(lo, vl.gpu_va);
        hi = std::max(hi, vl.gpu_va + vl.cube_offsets[std::min(7u, vl.mip_levels - 1)]);
    }
    for (size_t p = 0; lo <= hi && p < passes.size(); ++p) {
        const auto& pass = passes[p];
        if (!pass.draw_count) continue;
        const uint32_t colors = pass.rt_count && pass.rt_count <= 8 ? pass.rt_count : 1;
        uint32_t used = 0;
        for (uint32_t r = 0; r < colors; ++r) {
            const uint64_t va = !r && !pass.rt_vas[0] ? pass.rt_va : pass.rt_vas[r];
            if (va < lo || va > hi) continue;
            const auto target = FindVolumeTarget(va, pass, r);
            if (target.slot < 0 || target.layered) continue;
            const auto& vl = vol_pool_[target.slot];
            if ((vl.tex_type != 1 && vl.tex_type != 7) || vl.mip_levels < 2 || !sampled(pass, vl.image)) continue;
            uint32_t best = kMipTargets, rank = 4;
            for (uint32_t i = 0; i < kMipTargets; ++i) {
                if ((used >> i) & 1u) continue;
                const auto& slot = rt_pool_[kMaxRtSlots + i];
                const auto& need = needs[i];
                if (need.fmt && need.fmt != vl.format) continue;
                const uint32_t score = need.fmt ? 0u : slot.vk_fmt == vl.format ? 1u : !slot.image ? 2u : 3u;
                if (score < rank) { best = i; rank = score; }
            }
            if (best == kMipTargets) return false;
            used |= 1u << best;
            mip_targets_[p][r] = static_cast<uint8_t>(best + 1u);
            auto& need = needs[best];
            need.fmt = vl.format;
            need.w = std::max(need.w, std::max(1u, vl.width >> target.mip));
            need.h = std::max(need.h, std::max(1u, vl.height >> target.mip));
        }
    }
    const uint64_t frame = gpu_submit_seq_ + 1;
    for (uint32_t i = 0; i < kMipTargets; ++i) {
        const auto& need = needs[i];
        const uint32_t index = kMaxRtSlots + i;
        auto& slot = rt_pool_[index];
        if (!need.fmt) {
            if (slot.image && slot.last_used_frame + 60 < frame) RetireRtSlot(index, frame + 4);
            continue;
        }
        if (slot.vk_fmt != need.fmt || slot.width < need.w || slot.height < need.h) {
            if (slot.vk_fmt != need.fmt && slot.image) RetireRtSlot(index, frame + 4);
            if (!EnsureRtSlotSize(index, need.w, need.h, need.fmt, false)) return false;
        }
        slot.last_used_frame = frame;
    }
    return true;
}

void ParallelRecorder::CopyFeedbackMip(VolSlot& chain, uint32_t mip, RtSlot& temp, bool publish) {
    // Preserve LOAD, blend and partial render areas by seeding the entire level.
    // On return from rendering only this level is published to the parent image.
    const VkImageSubresourceRange single{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    constexpr VkAccessFlags writes = VK_ACCESS_MEMORY_WRITE_BIT;
    constexpr VkAccessFlags color = VK_ACCESS_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    const auto barrier = [&](bool copying, VkAccessFlags chain_access, VkAccessFlags temp_access,
                             VkPipelineStageFlags src_stages, VkPipelineStageFlags dst_stages) {
        const auto cl = copying ? (publish ? VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL)
                                : VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        const auto tl = copying ? (publish ? VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL : VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL)
                                : VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        const VkImageMemoryBarrier barriers[]{
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, writes, chain_access, chain.layout, cl,
             VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, chain.image, chain.FullRange()},
            {VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr, temp.layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0u : writes,
             temp_access, temp.layout, tl, VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, temp.image, single}};
        ctx_->CmdPipelineBarrier(primary_cb_, src_stages, dst_stages, 0, 0, nullptr, 0, nullptr, 2, barriers);
        chain.layout = cl;
        temp.layout = tl;
    };
    barrier(true, publish ? VK_ACCESS_TRANSFER_WRITE_BIT : VK_ACCESS_TRANSFER_READ_BIT,
            publish ? VK_ACCESS_TRANSFER_READ_BIT : VK_ACCESS_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);
    auto region = feedback_slice(chain.width, chain.height, mip, 0, false, temp.width, temp.height);
    if (publish) std::swap(region.srcSubresource, region.dstSubresource);
    ctx_->CmdCopyImage(primary_cb_, publish ? temp.image : chain.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                       publish ? chain.image : temp.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
    if (!publish) {
        barrier(false, VK_ACCESS_SHADER_READ_BIT, color,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT);
    } else {
        const VkImageMemoryBarrier sampled{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
            VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, chain.layout, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, chain.image, chain.FullRange()};
        ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
            VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            0, 0, nullptr, 0, nullptr, 1, &sampled);
        chain.layout = sampled.newLayout;
    }
}

bool ParallelRecorder::CreateRenderTarget() {
    if (!EnsureRtSlotSize(0, kRtWidth, kRtHeight)) return false;
    if (!EnsureRtSlotSize(kMaxRtSlots - 2u, kRtWidth, kRtHeight)) return false;
    if (!EnsureRtSlotSize(kMaxRtSlots - 1u, kRtWidth, kRtHeight)) return false;
    rt_pool_[0].rt_va = 0;
    rt_pool_active_ = 1u; // Keep slot 0 dedicated to fallback rt_image_/rt_view_; guest RTs start at slot 1
    rt_image_ = rt_pool_[0].image;
    rt_mem_ = rt_pool_[0].mem;
    rt_view_ = rt_pool_[0].view;
    rt_tex_ = rt_pool_[0].tex;
    return true;
}

VkFormat ParallelRecorder::ResolvePassDepthFormat(const PassBatch& pass) const {
    // Disabled Zeta means there is no depth attachment. An unrelated fallback
    // can be smaller than the active color mip and invalidate the render area.
    if (pass.zeta_va == 0 && pass.HasAnyColorRt()) return VK_FORMAT_UNDEFINED;
    const bool depth_only = (!pass.HasAnyColorRt() && pass.zeta_va != 0);
    if (!depth_only && pass.rt_depth >= 2u) {
        const uint32_t att_cnt = (pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u;
        uint32_t ri_layer_count = 1u;
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            const auto vt = FindVolumeTarget(rva, pass, r);
            if (vt.slot >= 0 && vt.layered && vol_pool_[vt.slot].layered_view != VK_NULL_HANDLE) {
                const auto& vl = vol_pool_[vt.slot];
                const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                const uint32_t want_layers = (pass.rt_depth >= 2u && pass.rt_depth <= total_layers)
                                                 ? pass.rt_depth : total_layers;
                if (want_layers > ri_layer_count) ri_layer_count = want_layers;
            }
        }
        if (ri_layer_count > 1u) {
            int dslot = -1;
            if (pass.zeta_va != 0) {
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].zeta_va == pass.zeta_va && depth_pool_[ds].image != VK_NULL_HANDLE) {
                        dslot = static_cast<int>(ds);
                        break;
                    }
                }
            }
            if (dslot < 0 || depth_pool_[dslot].layers < ri_layer_count) {
                return VK_FORMAT_UNDEFINED;
            }
        }
    }
    if (pass.zeta_va < 0x100000ull) return VK_FORMAT_D32_SFLOAT_S8_UINT;
    if (pass.zeta_fmt == 0x13u) return VK_FORMAT_D16_UNORM;
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& dl = depth_pool_[s];
        if (dl.vk_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT && dl.layer_stride > 0 &&
            pass.zeta_va >= dl.zeta_va &&
            pass.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
            return dl.vk_fmt;
        }
    }
    return VK_FORMAT_D32_SFLOAT_S8_UINT;
}

bool ParallelRecorder::EnsureDepthSlot(uint32_t s, uint32_t w, uint32_t h, uint32_t layers,
                                       VkFormat vk_fmt, DepthReservation* reservation) {
    if (s >= kMaxDepthSlots) return false;
    if (w < 16u) w = kDefaultRtDimW;
    if (h < 16u) h = kDefaultRtDimH;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    if (layers < 1u) layers = 1u;
    if (layers > 8u) layers = 8u;
    const VkFormat eff_fmt = (vk_fmt == VK_FORMAT_D16_UNORM) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE && dl.vk_fmt == eff_fmt &&
        dl.mip_levels == 1u && dl.width == w && dl.height == h && dl.layers == layers) return true;
    if (dl.image != VK_NULL_HANDLE || dl.mem != VK_NULL_HANDLE) {
        RetiredDepthImg rd{};
        rd.att_view = dl.att_view;
        rd.view = dl.view;
        rd.view_array = dl.view_array;
        for (uint32_t l = 0; l < 8u; ++l) {
            rd.layer_views[l] = dl.layer_views[l];
            dl.layer_views[l] = VK_NULL_HANDLE;
        }
        rd.layer_mip_views = std::move(dl.layer_mip_views);
        dl.layer_mip_views.clear();
        rd.image = dl.image;
        rd.mem = dl.mem;
        rd.retire_frame = gpu_submit_seq_ + 1ull;
        rd.width = dl.width;
        rd.height = dl.height;
        rd.layers = dl.layers;
        rd.mip_levels = dl.mip_levels;
        rd.vk_fmt = dl.vk_fmt;
        rd.arena_id = dl.arena_id;
        rd.arena_off = dl.arena_off;
        rd.arena_sz = dl.arena_sz;
        rd.swiz_table = dl.swiz_table;
        dl.swiz_table = nullptr;
        retired_depths_.push_back(std::move(rd));
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(dl.swiz_table);
    }
    dl.mip_levels = 1u;
    dl.vk_fmt = eff_fmt;
    dl.att_view = VK_NULL_HANDLE;
    dl.view_array = VK_NULL_HANDLE;
    dl.view = VK_NULL_HANDLE;
    dl.image = VK_NULL_HANDLE;
    dl.mem = VK_NULL_HANDLE;
    dl.tex = {};
    dl.tex_array = {};
    dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    dl.layout_init = false;
    dl.width = 0;
    dl.height = 0;
    dl.layers = 1;
    dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;

    // Fast path: recycle an identical GPU-quiescent D32S8 depth image from retired_depths_.
    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    for (size_t ri = 0; ri < retired_depths_.size(); ++ri) {
        auto& rd = retired_depths_[ri];
        if (rd.retire_frame + 3ull <= cur_rt_frame &&
            rd.image != VK_NULL_HANDLE && rd.mem != VK_NULL_HANDLE &&
            rd.view != VK_NULL_HANDLE && rd.att_view != VK_NULL_HANDLE &&
            rd.vk_fmt == eff_fmt && rd.mip_levels == 1u &&
            rd.width == w && rd.height == h && rd.layers == layers &&
            rd.layer_mip_views.empty()) {
            dl.image = rd.image;
            dl.mem = rd.mem;
            dl.view = rd.view;
            dl.view_array = rd.view_array;
            dl.att_view = rd.att_view;
            dl.arena_id = rd.arena_id;
            dl.arena_off = rd.arena_off;
            dl.arena_sz = rd.arena_sz;
            for (uint32_t l = 0; l < 8u; ++l) dl.layer_views[l] = rd.layer_views[l];
            DestroySwizzledViewTable(rd.swiz_table);
            if (ri + 1u < retired_depths_.size()) retired_depths_[ri] = std::move(retired_depths_.back());
            retired_depths_.pop_back();
            dl.width = w;
            dl.height = h;
            dl.layers = layers;
            dl.tex = {};
            dl.tex.gpu_va = dl.zeta_va; dl.tex.width = w; dl.tex.height = h;
            dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
            dl.tex_array = dl.tex;
            dl.tex_array.view = (dl.view_array != VK_NULL_HANDLE) ? dl.view_array : dl.view;
            dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
            dl.layout_init = false;
            return true;
        }
    }

    const bool prepared = reservation &&
        reservation->Take(dl.zeta_va, w, h, layers, eff_fmt, dl.image, dl.mem);
    if (!prepared) {
        const auto info = DepthReservation::Describe(w, h, layers, eff_fmt);
        if (ctx_->CreateImage(ctx_->device, &info, nullptr, &dl.image) != VK_SUCCESS) return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, dl.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        if (prepared) {
            ctx_->FreeMemory(ctx_->device, dl.mem, nullptr);
            dl.mem = VK_NULL_HANDLE;
        }
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.image = VK_NULL_HANDLE;
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    auto try_alloc_dp_mem = [&]() -> bool {
        if (AllocRtMemory(req.size, req.alignment, mt, &dl.mem, &dl.arena_id, &dl.arena_off, &dl.arena_sz)) {
            return true;
        }
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &dl.mem) == VK_SUCCESS) {
            GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
            return true;
        }
        return false;
    };
    if (prepared) {
        GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
    } else if (!try_alloc_dp_mem()) {
        const uint64_t cf = gpu_submit_seq_ + 1ull;
        auto reap_all_retired_rts = [&]() {
            if (!retired_rts_.empty()) {
                for (auto& rr : retired_rts_) {
                    DestroyRetiredRt(rr);
                }
                retired_rts_.clear();
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
        };
        if (oom_sweep_frame_ != cf) {
            ctx_->LockQueue();
            ctx_->WaitDevice();
            ctx_->UnlockQueue();
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
            tex_cache_.ReapAllRetired();
            tex_cache_.ReleaseEmptySlabs(false);
        } else {
            reap_all_retired_rts();
            ReapAllRetiredDepths();
            ReapAllRetiredVols();
        }
        if (!try_alloc_dp_mem()) {
            if (oom_sweep_frame_ != cf) {
                tex_cache_.EvictStale(240u);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
            }
            if (!try_alloc_dp_mem() && oom_sweep_frame_ != cf) {
                oom_sweep_frame_ = cf;
                auto evict_rt_slot_if_old = [&](uint32_t rs, uint64_t age) {
                    if (rt_pool_[rs].image == VK_NULL_HANDLE) return;
                    if (rt_pool_[rs].CanReclaim(cf, age)) {
                        DestroyRtSlotImmediate(rs);
                    }
                };
                const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                    evict_rt_slot_if_old(rs, 16ull);
                }
                for (uint32_t rs = kMaxRtSlots - 11u; rs + 2u < kMaxRtSlots; ++rs) {
                    evict_rt_slot_if_old(rs, 4ull);
                }
                for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                    if (ds == s || depth_pool_[ds].image == VK_NULL_HANDLE) continue;
                    const auto& edl = depth_pool_[ds];
                    const bool is_static_shadow =
                        (edl.mip_levels > 1u || !edl.layer_mip_views.empty() ||
                         (edl.vk_fmt == VK_FORMAT_D16_UNORM && (edl.layers > 1u || edl.layer_stride > 0ull)));
                    if (edl.last_used_frame + (is_static_shadow ? 90ull : 16ull) < cf) {
                        DestroyDepthSlot(ds);
                    }
                }
                while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge() &&
                        vol_pool_[vs].last_used_frame + 16ull < cf) {
                        DestroyVolSlot(vs);
                    }
                }
                while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --vol_pool_active_;
                }
                tex_cache_.EvictStale(90u, /*emergency_lru=*/true);
                tex_cache_.ReapAllRetired();
                tex_cache_.ReleaseEmptySlabs(false);
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            if (!try_alloc_dp_mem() && rt_oom_hard_frame_ != cf) {
                rt_oom_hard_frame_ = cf;
                ctx_->LockQueue();
                ctx_->WaitDevice();
                ctx_->UnlockQueue();
                reap_all_retired_rts();
                ReapAllRetiredDepths();
                ReapAllRetiredVols();
                if (!try_alloc_dp_mem()) {
                    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
                    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
                        if (rt_pool_[rs].image == VK_NULL_HANDLE) continue;
                        if ((rt_pool_[rs].width > 256u || rt_pool_[rs].height > 256u) &&
                            rt_pool_[rs].CanReclaim(cf, 1ull)) {
                            DestroyRtSlotImmediate(rs);
                        }
                    }
                    const bool need_jumbo = (req.size >= 64ull * 1024 * 1024);
                    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
                        if (ds == s || depth_pool_[ds].image == VK_NULL_HANDLE) continue;
                        const auto& edl = depth_pool_[ds];
                        const bool is_static_shadow =
                            (edl.mip_levels > 1u || !edl.layer_mip_views.empty() ||
                             (edl.vk_fmt == VK_FORMAT_D16_UNORM && (edl.layers > 1u || edl.layer_stride > 0ull)));
                        const uint64_t min_age = is_static_shadow ? 30ull : 1ull;
                        if (edl.last_used_frame + min_age < cf ||
                            (need_jumbo && edl.arena_sz >= 64ull * 1024 * 1024 && edl.last_used_frame < cf)) {
                            DestroyDepthSlot(ds);
                        }
                    }
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                if (dl.mem == VK_NULL_HANDLE && !try_alloc_dp_mem()) {
                    tex_cache_.EvictStale(60u, /*emergency_lru=*/true);
                    tex_cache_.ReapAllRetired();
                    tex_cache_.ReleaseEmptySlabs(false);
                }
            }
            if (dl.mem == VK_NULL_HANDLE && !try_alloc_dp_mem()) {
                platform::Log("gpu_rec: EnsureDepthSlot OOM slot=%u %ux%ux%u req=%.1f MiB "
                              "arenas=%u[%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u,%.0f/%u] ret=%zu/%zu",
                              s, w, h, layers, static_cast<double>(req.size) / (1024.0 * 1024.0),
                              rt_arena_count_,
                              rt_arena_count_ > 0u ? static_cast<double>(rt_arenas_[0].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 0u ? rt_arenas_[0].large_count : 0u,
                              rt_arena_count_ > 1u ? static_cast<double>(rt_arenas_[1].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 1u ? rt_arenas_[1].large_count : 0u,
                              rt_arena_count_ > 2u ? static_cast<double>(rt_arenas_[2].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 2u ? rt_arenas_[2].large_count : 0u,
                              rt_arena_count_ > 3u ? static_cast<double>(rt_arenas_[3].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 3u ? rt_arenas_[3].large_count : 0u,
                              rt_arena_count_ > 4u ? static_cast<double>(rt_arenas_[4].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 4u ? rt_arenas_[4].large_count : 0u,
                              rt_arena_count_ > 5u ? static_cast<double>(rt_arenas_[5].alloc.FreeBytes()) / (1024.0 * 1024.0) : 0.0,
                              rt_arena_count_ > 5u ? rt_arenas_[5].large_count : 0u,
                              retired_rts_.size(), retired_depths_.size());
                ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
                dl.image = VK_NULL_HANDLE;
                dl.zeta_va = 0;
                return false;
            }
        }
    }
    if (ctx_->BindImageMemory(ctx_->device, dl.image, dl.mem, dl.arena_id >= 0 ? dl.arena_off : 0ull) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        dl.image = VK_NULL_HANDLE;
        dl.zeta_va = 0;
        return false;
    }

    const VkImageAspectFlags att_asp = (eff_fmt == VK_FORMAT_D16_UNORM)
                                           ? VK_IMAGE_ASPECT_DEPTH_BIT
                                           : (VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = dl.image;
    ivci.viewType = (layers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = eff_fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &dl.view) != VK_SUCCESS) {
        FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.arena_id = -1; dl.arena_off = 0; dl.arena_sz = 0;
        dl.image = VK_NULL_HANDLE;
        return false;
    }

    VkImageViewCreateInfo arr_ci = ivci;
    arr_ci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    if (ctx_->CreateImageView(ctx_->device, &arr_ci, nullptr, &dl.view_array) != VK_SUCCESS) {
        dl.view_array = VK_NULL_HANDLE;
    }

    VkImageViewCreateInfo avci = ivci;
    avci.subresourceRange = {att_asp, 0, 1, 0, layers};
    if (ctx_->CreateImageView(ctx_->device, &avci, nullptr, &dl.att_view) != VK_SUCCESS) {
        return false;
    }

    for (uint32_t l = 0; l < layers; ++l) {
        VkImageViewCreateInfo lci{};
        lci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        lci.image = dl.image;
        lci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        lci.format = eff_fmt;
        lci.subresourceRange = {att_asp, 0, 1, l, 1};
        if (ctx_->CreateImageView(ctx_->device, &lci, nullptr, &dl.layer_views[l]) != VK_SUCCESS) return false;
    }
    dl.width = w;
    dl.height = h;
    dl.layers = layers;
    dl.tex = {};
    dl.tex.gpu_va = dl.zeta_va; dl.tex.width = w; dl.tex.height = h;
    dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
    dl.tex_array = dl.tex;
    dl.tex_array.view = (dl.view_array != VK_NULL_HANDLE) ? dl.view_array : dl.view;
    dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    dl.layout_init = false;
    return true;
}

uint32_t ParallelRecorder::AcquireDepthSlot() {
    constexpr uint32_t scratch = kMaxDepthSlots - 1u;
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        if (!depth_pool_[s].zeta_va && !depth_pool_[s].image) return s;
    }
    if (depth_pool_active_ < scratch) return depth_pool_active_++;

    // Reclaim only idle transient images. Keep depth arrays and all bindings
    // of this frame intact, including those referenced by earlier draws.
    uint32_t candidate = scratch;
    uint64_t oldest = gpu_submit_seq_ > kFramesInFlight ? gpu_submit_seq_ - kFramesInFlight : 0;
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        const auto& d = depth_pool_[s];
        if (d.layers == 1 && d.mip_levels == 1 && d.layer_mip_views.empty() && d.last_used_frame < oldest) {
            candidate = s;
            oldest = d.last_used_frame;
        }
    }
    if (candidate < scratch) RetireDepthSlot(candidate, oldest);
    else platform::Log("gpu_rec: no idle depth slot (active=%u)", depth_pool_active_);
    return candidate;
}

int ParallelRecorder::EnsureGpuDepthArraySlot(uint64_t base_va, uint32_t w, uint32_t h,
                                              uint32_t layers, uint32_t mips,
                                              uint64_t layer_stride, const uint32_t* mip_offs,
                                              VkCommandBuffer init_cb) {
    if (base_va < 0x100000ull || w < 16u || h < 16u || layers < 2u || layers > 256u || mips < 1u || mips > 8u) {
        return -1;
    }
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        if (depth_pool_[s].zeta_va == base_va && depth_pool_[s].width == w && depth_pool_[s].height == h &&
            depth_pool_[s].layers == layers && depth_pool_[s].mip_levels == mips &&
            depth_pool_[s].image != VK_NULL_HANDLE) {
            depth_pool_[s].last_used_frame = gpu_submit_seq_ + 1ull;
            return static_cast<int>(s);
        }
    }
    const uint32_t s = AcquireDepthSlot();
    if (s >= kMaxDepthSlots - 1u) return -1;
    return CreateDepthArraySlot(s, base_va, w, h, layers, mips, layer_stride, mip_offs, init_cb);
}

int ParallelRecorder::CreateDepthArraySlot(uint32_t s, uint64_t base_va, uint32_t w, uint32_t h,
                                           uint32_t layers, uint32_t mips, uint64_t layer_stride,
                                           const uint32_t* mip_offs, VkCommandBuffer init_cb) {
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        DestroyDepthSlot(s);
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_D16_UNORM;
    ici.extent = {w, h, 1u};
    ici.mipLevels = mips;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &dl.image) != VK_SUCCESS) return -1;

    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, dl.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.image = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &dl.mem) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.image = VK_NULL_HANDLE;
        return -1;
    }
    dl.arena_id = -1;
    GlobalDedicatedMemAccount().AddDepth(dl.mem, req.size);
    if (ctx_->BindImageMemory(ctx_->device, dl.image, dl.mem, 0) != VK_SUCCESS) {
        GlobalDedicatedMemAccount().RemoveDepth(dl.mem);
        ctx_->FreeMemory(ctx_->device, dl.mem, nullptr);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl.mem = VK_NULL_HANDLE;
        dl.image = VK_NULL_HANDLE;
        return -1;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = dl.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = VK_FORMAT_D16_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0u, mips, 0u, layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &dl.view) != VK_SUCCESS) {
        GlobalDedicatedMemAccount().RemoveDepth(dl.mem);
        ctx_->FreeMemory(ctx_->device, dl.mem, nullptr);
        ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
        dl = {};
        return -1;
    }
    dl.view_array = dl.view;
    dl.att_view = VK_NULL_HANDLE;
    dl.zeta_va = base_va;
    dl.layer_stride = layer_stride;
    dl.last_used_frame = gpu_submit_seq_ + 1ull;
    dl.width = w;
    dl.height = h;
    dl.layers = layers;
    dl.mip_levels = mips;
    dl.vk_fmt = VK_FORMAT_D16_UNORM;
    for (uint32_t m = 0; m < mips && m < 8u; ++m) dl.mip_offsets[m] = mip_offs ? mip_offs[m] : 0u;
    dl.layer_mip_views.assign(static_cast<size_t>(layers) * mips, VK_NULL_HANDLE);
    dl.tex = {};
    dl.tex.gpu_va = base_va; dl.tex.width = w; dl.tex.height = h;
    dl.tex.image = dl.image; dl.tex.memory = dl.mem; dl.tex.view = dl.view;
    dl.tex_array = dl.tex;

    // Initialize all layers & mips to 1.0f (unshadowed) so unrendered distant tiles read 1.0f cleanly!
    if (init_cb != VK_NULL_HANDLE && ctx_->CmdClearDepthStencilImage != nullptr) {
        VkImageSubresourceRange rng{VK_IMAGE_ASPECT_DEPTH_BIT, 0u, mips, 0u, layers};
        VkImageMemoryBarrier b0{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dl.image, rng};
        ctx_->CmdPipelineBarrier(init_cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b0);
        VkClearDepthStencilValue clr{1.0f, 0u};
        ctx_->CmdClearDepthStencilImage(init_cb, dl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &clr, 1, &rng);
        VkImageMemoryBarrier b1{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, dl.image, rng};
        ctx_->CmdPipelineBarrier(init_cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b1);
        dl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        dl.layout_init = true;
    } else {
        dl.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        dl.layout_init = false;
    }
    platform::Log("gpu_rec: alloc GPU D16 depth array slot=%u gpu=0x%llx %ux%ux%u mips=%u stride=0x%llx (%.1f MiB)",
                  s, static_cast<unsigned long long>(base_va), w, h, layers, mips,
                  static_cast<unsigned long long>(layer_stride),
                  static_cast<double>(req.size) / (1024.0 * 1024.0));
    return static_cast<int>(s);
}

VkImageView ParallelRecorder::GetDepthLayerMipView(DepthSlot& dl, uint32_t layer, uint32_t mip) {
    if (dl.image == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    if (layer >= dl.layers) layer = 0u;
    if (mip >= dl.mip_levels) mip = 0u;
    const size_t idx = static_cast<size_t>(layer) * dl.mip_levels + mip;
    if (idx >= dl.layer_mip_views.size()) {
        dl.layer_mip_views.resize(static_cast<size_t>(dl.layers) * dl.mip_levels, VK_NULL_HANDLE);
    }
    if (dl.layer_mip_views[idx] != VK_NULL_HANDLE) return dl.layer_mip_views[idx];
    VkImageViewCreateInfo lci{};
    lci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    lci.image = dl.image;
    lci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    lci.format = dl.vk_fmt;
    const VkImageAspectFlags lm_asp = (dl.vk_fmt == VK_FORMAT_D16_UNORM)
                                          ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT)
                                          : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT);
    lci.subresourceRange = {lm_asp, mip, 1u, layer, 1u};
    if (ctx_->CreateImageView(ctx_->device, &lci, nullptr, &dl.layer_mip_views[idx]) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }
    return dl.layer_mip_views[idx];
}

void ParallelRecorder::ReapAllRetiredDepths() {
    if (!ctx_ || !ctx_->device || retired_depths_.empty()) return;
    for (auto& rd : retired_depths_) {
        DestroyRetiredDepth(rd);
    }
    retired_depths_.clear();
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
}

void ParallelRecorder::ReapAllRetiredVols() {
    if (!ctx_ || !ctx_->device || retired_vols_.empty()) return;
    for (auto& rv : retired_vols_) {
        DestroyRetiredVol(rv);
    }
    retired_vols_.clear();
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
}

void ParallelRecorder::RetireDepthSlot(uint32_t s, uint64_t cur_frame) {
    if (s >= kMaxDepthSlots) return;
    auto& dl = depth_pool_[s];
    if (dl.image != VK_NULL_HANDLE || dl.mem != VK_NULL_HANDLE || dl.view != VK_NULL_HANDLE) {
        RetiredDepthImg rd{};
        rd.att_view = dl.att_view;
        rd.view = dl.view;
        rd.view_array = dl.view_array;
        for (uint32_t l = 0; l < 8u; ++l) {
            rd.layer_views[l] = dl.layer_views[l];
        }
        rd.layer_mip_views = std::move(dl.layer_mip_views);
        rd.image = dl.image;
        rd.mem = dl.mem;
        rd.retire_frame = cur_frame;
        rd.width = dl.width;
        rd.height = dl.height;
        rd.layers = dl.layers;
        rd.mip_levels = dl.mip_levels;
        rd.vk_fmt = dl.vk_fmt;
        rd.arena_id = dl.arena_id;
        rd.arena_off = dl.arena_off;
        rd.arena_sz = dl.arena_sz;
        rd.swiz_table = dl.swiz_table;
        dl.swiz_table = nullptr;
        retired_depths_.push_back(std::move(rd));
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(dl.swiz_table);
    }
    dl = {};
}

void ParallelRecorder::RetireVolSlot(uint32_t s, uint64_t cur_frame) {
    if (s >= kMaxVolSlots) return;
    auto& vs = vol_pool_[s];
    if (vs.image != VK_NULL_HANDLE || vs.mem != VK_NULL_HANDLE || vs.view != VK_NULL_HANDLE) {
        RetiredVolImg rv{};
        rv.view = vs.view;
        rv.cube_view = vs.cube_view;
        rv.cube_array_view = vs.cube_array_view;
        rv.layered_view = vs.layered_view;
        for (uint32_t m = 0; m < 8u; ++m) {
            rv.mip_views[m] = vs.mip_views[m];
            rv.mip_views_hi[m] = vs.mip_views_hi[m];
        }
        for (uint32_t l = 0; l < 64u; ++l) {
            rv.layer_views[l] = vs.layer_views[l];
        }
        for (uint32_t l = 0; l < 24u; ++l) {
            for (uint32_t m = 0; m < 8u; ++m) {
                rv.cube_face_mip_views[l][m] = vs.cube_face_mip_views[l][m];
            }
        }
        rv.image = vs.image;
        rv.mem = vs.mem;
        rv.retire_frame = cur_frame;
        rv.swiz_table = vs.swiz_table;
        vs.swiz_table = nullptr;
        rv.sub_slice_table = vs.sub_slice_table;
        vs.sub_slice_table = nullptr;
        rv.cube_face_mip_table = vs.cube_face_mip_table;
        vs.cube_face_mip_table = nullptr;
        retired_vols_.push_back(rv);
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    } else {
        DestroySwizzledViewTable(vs.swiz_table);
        DestroyVolSubSliceTable(vs.sub_slice_table);
        delete vs.cube_face_mip_table;
        vs.cube_face_mip_table = nullptr;
    }
    vs = {};
}

void ParallelRecorder::DestroyDepthSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxDepthSlots) return;
    auto& dl = depth_pool_[s];
    DestroySwizzledViewTable(dl.swiz_table);
    for (uint32_t l = 0; l < 8u; ++l) {
        if (dl.layer_views[l]) ctx_->DestroyImageView(ctx_->device, dl.layer_views[l], nullptr);
    }
    for (VkImageView v : dl.layer_mip_views) {
        if (v) ctx_->DestroyImageView(ctx_->device, v, nullptr);
    }
    dl.layer_mip_views.clear();
    if (dl.att_view) ctx_->DestroyImageView(ctx_->device, dl.att_view, nullptr);
    if (dl.view_array && dl.view_array != dl.view) {
        ctx_->DestroyImageView(ctx_->device, dl.view_array, nullptr);
    }
    if (dl.view) ctx_->DestroyImageView(ctx_->device, dl.view, nullptr);
    if (dl.image) ctx_->DestroyImage(ctx_->device, dl.image, nullptr);
    FreeRtMemory(dl.mem, dl.arena_id, dl.arena_off, dl.arena_sz);
    dl = {};
}

void ParallelRecorder::DestroyVolSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxVolSlots) return;
    auto& vs = vol_pool_[s];
    DestroySwizzledViewTable(vs.swiz_table);
    DestroyVolSubSliceTable(vs.sub_slice_table);
    delete vs.cube_face_mip_table;
    vs.cube_face_mip_table = nullptr;
    for (uint32_t m = 0; m < 8u; ++m) {
        if (vs.mip_views[m]) ctx_->DestroyImageView(ctx_->device, vs.mip_views[m], nullptr);
        if (vs.mip_views_hi[m]) ctx_->DestroyImageView(ctx_->device, vs.mip_views_hi[m], nullptr);
    }
    for (uint32_t l = 0; l < 64u; ++l) {
        if (vs.layer_views[l]) ctx_->DestroyImageView(ctx_->device, vs.layer_views[l], nullptr);
    }
    for (uint32_t l = 0; l < 24u; ++l) {
        for (uint32_t m = 0; m < 8u; ++m) {
            if (vs.cube_face_mip_views[l][m]) {
                ctx_->DestroyImageView(ctx_->device, vs.cube_face_mip_views[l][m], nullptr);
            }
        }
    }
    if (vs.layered_view) ctx_->DestroyImageView(ctx_->device, vs.layered_view, nullptr);
    if (vs.cube_array_view) ctx_->DestroyImageView(ctx_->device, vs.cube_array_view, nullptr);
    if (vs.cube_view) ctx_->DestroyImageView(ctx_->device, vs.cube_view, nullptr);
    if (vs.view) ctx_->DestroyImageView(ctx_->device, vs.view, nullptr);
    if (vs.image) ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
    if (vs.mem) {
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
    }
    vs = {};
}

// Preflight and primary recording must agree on the exact image view.
// A range overlap alone cannot suppress allocation of a 2D attachment.
ParallelRecorder::VolumeTarget ParallelRecorder::FindVolumeTarget(
    uint64_t rva, const PassBatch& pb, uint32_t attachment) const {
    if (!rva) return {};
    VolumeTarget target;
    const auto w = pb.width, h = pb.height;
    const auto att_cnt = pb.rt_count;
    const auto fmt = ResolvePassRtFormat(pb, attachment, rva == swapchain_rt_va_);
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        const auto& vl = vol_pool_[vs];
        if (vl.gpu_va == 0 || vl.image == VK_NULL_HANDLE || vl.format != fmt) continue;
        const bool dim_ok = (vl.width == w && vl.height == h) ||
                            (w >= vl.width && w <= vl.width + 63u && h >= vl.height && h <= vl.height + 7u);
        if (vl.tex_type == 2u && dim_ok) {
            if (vl.layer_stride != 0 && vl.layer_views[0] != VK_NULL_HANDLE && rva >= vl.gpu_va) {
                const uint64_t dz = vl.layer_stride;
                const uint32_t bd = vl.z_block_depth ? vl.z_block_depth : 16u;
                const uint64_t slab = vl.z_slab_stride;
                const uint64_t diff = rva - vl.gpu_va;
                const uint64_t blk_z = (slab > 0) ? (diff / slab) : 0ull;
                const uint64_t rem = (slab > 0) ? (diff % slab) : diff;
                if (blk_z < 8ull && (rem % dz) == 0ull && (rem / dz) < bd) {
                    const uint32_t z = static_cast<uint32_t>(blk_z * bd + (rem / dz));
                    if (z < vl.depth && z < 64u && vl.layer_views[z] != VK_NULL_HANDLE) {
                        target.slot = static_cast<int>(vs);
                        target.layer = z;
                        target.mip = 0u;
                        target.layered = false;
                        return target;
                    }
                }
            }
            if (vl.layered_view != VK_NULL_HANDLE && rva == vl.gpu_va) {
                target.slot = static_cast<int>(vs);
                target.mip = 0u;
                if (pb.rt_base_layer > 0u && pb.rt_base_layer < vl.depth && pb.rt_base_layer < 64u &&
                    vl.layer_views[pb.rt_base_layer] != VK_NULL_HANDLE) {
                    target.layer = pb.rt_base_layer;
                    target.layered = false;
                } else if (pb.rt_depth <= 1u && vl.layer_views[0] != VK_NULL_HANDLE) {
                    target.layer = 0u;
                    target.layered = false;
                } else {
                    target.layer = 0u;
                    target.layered = true;
                }
                return target;
            }
        }
        if (vl.tex_type == 5u && vl.array_layers >= 1u && vl.layer_views[0] != VK_NULL_HANDLE) {
            if (vl.width == w && vl.height == h) {
                if (rva == vl.gpu_va) {
                    target.slot = static_cast<int>(vs);
                    target.mip = 0u;
                    if (pb.rt_depth >= 2u && pb.rt_base_layer == 0u && att_cnt == 1u &&
                        vl.layered_view != VK_NULL_HANDLE) {
                        target.layer = 0u;
                        target.layered = true;
                    } else if (pb.rt_base_layer < vl.array_layers && pb.rt_base_layer < 128u &&
                               (pb.rt_base_layer < 64u ? vl.layer_views[pb.rt_base_layer] != VK_NULL_HANDLE
                                                       : vl.layer_views[0] != VK_NULL_HANDLE)) {
                        target.layer = pb.rt_base_layer;
                    } else {
                        target.layer = 0u;
                    }
                    return target;
                }
                if (vl.layer_stride != 0 && rva > vl.gpu_va) {
                    const uint64_t diff = rva - vl.gpu_va;
                    if ((diff % vl.layer_stride) == 0) {
                        const uint64_t lyr = diff / vl.layer_stride;
                        if (lyr < vl.array_layers && lyr < 128ull &&
                            (lyr < 64ull ? vl.layer_views[lyr] != VK_NULL_HANDLE
                                         : vl.layer_views[0] != VK_NULL_HANDLE)) {
                            target.slot = static_cast<int>(vs);
                            target.layer = static_cast<uint32_t>(lyr);
                            target.mip = 0u;
                            return target;
                        }
                    }
                }
            } else if (vl.mip_levels > 1u && vl.layer_stride != 0 && vl.CubeCovers(rva) &&
                       vl.cube_face_mip_views[0][0] != VK_NULL_HANDLE) {
                const uint64_t rel = rva - vl.gpu_va;
                const uint64_t lyr = rel / vl.layer_stride;
                const uint64_t in_layer = rel % vl.layer_stride;
                if (lyr < vl.array_layers && lyr < 128ull &&
                    (!pb.rt_layer_stride || pb.rt_layer_stride == vl.layer_stride)) {
                    const uint32_t bpp = VkFormatTexelBpp(fmt);
                    const uint32_t nm = std::min(vl.mip_levels, 8u);
                    for (uint32_t m = 1u; m < nm; ++m) {
                        if (in_layer != vl.cube_offsets[m]) continue;
                        const uint32_t mw = std::max(1u, vl.width >> m);
                        const uint32_t mh = std::max(1u, vl.height >> m);
                        const bool has_view = (lyr < 24ull)
                            ? (vl.cube_face_mip_views[lyr][m] != VK_NULL_HANDLE)
                            : (vl.layer_views[0] != VK_NULL_HANDLE);
                        if (GobPaddedDimScore(w, h, mw, mh, bpp) < 256u && has_view) {
                            target.slot = static_cast<int>(vs);
                            target.layer = static_cast<uint32_t>(lyr);
                            target.mip = m;
                            if (lyr == 0u && pb.rt_depth >= 2u && pb.rt_base_layer == 0u &&
                                att_cnt == 1u && vl.mip_views[m] != VK_NULL_HANDLE) {
                                target.layered = true;
                            }
                            return target;
                        }
                    }
                }
            }
        } else if ((vl.tex_type == 1u || vl.tex_type == 7u) && vl.mip_levels > 1u &&
                   vl.mip_views[0] != VK_NULL_HANDLE && rva >= vl.gpu_va) {
            const uint64_t rel = rva - vl.gpu_va;
            const uint32_t bpp = VkFormatTexelBpp(fmt);
            const uint32_t nm = std::min(vl.mip_levels, 8u);
            for (uint32_t m = 0u; m < nm; ++m) {
                if (rel != vl.cube_offsets[m]) continue;
                const uint32_t mw = std::max(1u, vl.width >> m);
                const uint32_t mh = std::max(1u, vl.height >> m);
                if (GobPaddedDimScore(w, h, mw, mh, bpp) < 256u &&
                    vl.mip_views[m] != VK_NULL_HANDLE) {
                    target.slot = static_cast<int>(vs);
                    target.layer = 0u;
                    target.mip = m;
                    return target;
                }
            }
        } else if ((vl.tex_type == 8u || vl.tex_type == 3u) &&
                   vl.cube_face_mip_views[0][0] != VK_NULL_HANDLE) {
            const auto cube_side = CubeSide(w, h, VkFormatTexelBpp(fmt));
            if (pb.rt_depth == 6u && pb.rt_base_layer == 0u && att_cnt == 1u &&
                cube_side != 0u && cube_side == vl.width && cube_side == vl.height &&
                (rva == vl.gpu_va ||
                 (vl.array_layers == 12u && vl.layer_stride != 0 && rva == vl.gpu_va + 6 * vl.layer_stride))) {
                target.slot = static_cast<int>(vs);
                target.layer = (rva == vl.gpu_va) ? 0u : 6u;
                target.mip = 0u;
                target.layered = true;
                return target;
            }
            if (vl.layer_stride != 0 && vl.CubeCovers(rva)) {
                const uint64_t rel = rva - vl.gpu_va;
                const uint64_t lyr = rel / vl.layer_stride;
                const uint64_t in_face = rel % vl.layer_stride;
                if (lyr < vl.array_layers && lyr < 24ull) {
                    const int mip = CubeMip(vl.width, cube_side, in_face, vl.layer_stride, pb.rt_layer_stride,
                                            vl.cube_offsets, std::min(vl.mip_levels, 8u));
                    if (mip >= 0 && vl.cube_face_mip_views[lyr][mip] != VK_NULL_HANDLE) {
                        target.slot = static_cast<int>(vs);
                        target.layer = static_cast<uint32_t>(lyr);
                        target.mip = static_cast<uint32_t>(mip);
                        return target;
                    }
                }
            }
        }
    }
    return {};
}

int ParallelRecorder::FindOrAllocVolSlot(uint64_t gpu_va, uint32_t w, uint32_t h,
                                         uint32_t depth, uint32_t tex_type, VkFormat fmt,
                                         uint64_t stride, uint32_t req_mips,
                                         uint32_t z_block_depth) {
    if (gpu_va < 0x100000ull || w == 0 || h == 0 || depth == 0) return -1;
    if (w > 4096u || h > 4096u || depth > 512u) return -1;
    const uint64_t cur_vf = gpu_submit_seq_ + 1ull;
    uint32_t free_slot = kMaxVolSlots;
    for (uint32_t s = 0; s < vol_pool_active_; ++s) {
        if (vol_pool_[s].image == VK_NULL_HANDLE) {
            if (free_slot == kMaxVolSlots) free_slot = s;
            continue;
        }
        auto& slot = vol_pool_[s];
        if (slot.gpu_va != gpu_va) continue;
        if (tex_type == 3u || tex_type == 8u || slot.tex_type == 3u || slot.tex_type == 8u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (stride && slot.layer_stride && slot.layer_stride != stride)) continue;
        } else if (tex_type == 5u && slot.tex_type == 2u) {
            if (slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt)) continue;
        } else if (tex_type == 5u || slot.tex_type == 5u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h || slot.depth != depth ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (req_mips > 1u && slot.mip_levels < req_mips) ||
                (stride && slot.layer_stride && slot.layer_stride != stride)) continue;
        } else if (tex_type == 1u || tex_type == 7u || slot.tex_type == 1u || slot.tex_type == 7u) {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt) ||
                (req_mips > 1u && slot.mip_levels < req_mips)) continue;
        } else {
            if (slot.tex_type != tex_type || slot.width != w || slot.height != h ||
                (fmt != VK_FORMAT_UNDEFINED && slot.format != fmt)) continue;
        }
        if (tex_type == 2u && z_block_depth >= 1u &&
            (slot.z_block_depth == 0u || slot.z_slab_stride == 0ull)) {
            slot.z_block_depth = (z_block_depth > 16u) ? 16u : z_block_depth;
        }
        slot.last_used_frame = cur_vf;
        return static_cast<int>(s);
    }
    uint32_t s = (free_slot < kMaxVolSlots) ? free_slot : vol_pool_active_;
    if (s >= kMaxVolSlots) {
        // Reclaim the oldest idle vol_pool_ slot (> 16 frames unused) instead of failing allocation.
        uint32_t oldest_slot = kMaxVolSlots;
        uint64_t oldest_frame = UINT64_MAX;
        for (uint32_t i = 0u; i < vol_pool_active_; ++i) {
            const auto& slot = vol_pool_[i];
            if (slot.image == VK_NULL_HANDLE) continue;
            if (slot.last_used_frame + 16ull < cur_vf && slot.last_used_frame < oldest_frame) {
                oldest_frame = slot.last_used_frame;
                oldest_slot = i;
            }
        }
        if (oldest_slot >= kMaxVolSlots) return -1;
        RetireVolSlot(oldest_slot, cur_vf);
        s = oldest_slot;
    }
    return CreateVolSlot(s, gpu_va, w, h, depth, tex_type, fmt, req_mips, z_block_depth);
}

int ParallelRecorder::CreateVolSlot(uint32_t s, uint64_t gpu_va, uint32_t w, uint32_t h,
                                   uint32_t depth, uint32_t tex_type, VkFormat fmt, uint32_t req_mips,
                                   uint32_t z_block_depth) {
    auto& vs = vol_pool_[s];
    const bool is_3d = (tex_type == 2u);
    const bool is_cube = (tex_type == 3u) && (w == h);
    const bool is_cube_arr = (tex_type == 8u) && (w == h);
    const bool is_2d_arr = (tex_type == 5u);
    const bool is_2d_mip = (tex_type == 1u || tex_type == 7u) && req_mips > 1u;
    const uint32_t arr_layers = is_cube_arr ? (depth * 6u) : (is_cube ? 6u : (is_2d_arr ? depth : 1u));
    const bool is_cube_compat = is_cube || is_cube_arr || (is_2d_arr && (arr_layers >= 6u) && ((arr_layers % 6u) == 0u) && (w == h));
    uint32_t mip_levels = 1u;
    if (is_2d_arr && req_mips > 1u && w <= 2048u && h <= 2048u) {
        uint32_t max_possible = 1u;
        uint32_t dim = w > h ? w : h;
        while (dim > 1u && max_possible < 8u) {
            dim >>= 1;
            ++max_possible;
        }
        mip_levels = (req_mips < max_possible) ? req_mips : max_possible;
    } else if ((is_cube || is_cube_arr || (is_2d_arr && w <= 512u && h <= 512u)) && w >= 16u && h >= 16u) {
        uint32_t dim = w > h ? w : h;
        while (dim > 1u && mip_levels < 8u) {
            dim >>= 1;
            ++mip_levels;
        }
    } else if (is_2d_mip) {
        uint32_t max_possible = 1u;
        uint32_t dim = w > h ? w : h;
        while (dim > 1u && max_possible < 8u) {
            dim >>= 1;
            ++max_possible;
        }
        mip_levels = (req_mips < max_possible) ? req_mips : max_possible;
    }
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.format = (fmt != VK_FORMAT_UNDEFINED) ? fmt : VK_FORMAT_R16G16B16A16_SFLOAT;
    const bool is_3d_rt_compat = is_3d && (depth <= 64u);
    bool is_4bpp_mutable = !is_3d && Is32BitMutableColorFormat(ici.format);
    ici.flags = (is_cube_compat ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u) |
                (is_3d_rt_compat ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_2D_ARRAY_COMPATIBLE_BIT) : 0u) |
                (is_4bpp_mutable ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT) : 0u);
    ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ici.extent = {w, h, is_3d ? depth : 1u};
    ici.mipLevels = mip_levels;
    ici.arrayLayers = arr_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    const bool allow_color_att = (is_3d_rt_compat || is_2d_arr || is_cube || is_cube_arr || is_2d_mip);
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT |
                (tegra::RtVkFormatSupportsStorage(ici.format) ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_STORAGE_BIT) : 0u) |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT |
                (allow_color_att ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT) : 0u);
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    VkResult cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    if (cir != VK_SUCCESS && is_4bpp_mutable) {
        ici.flags &= ~static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_MUTABLE_FORMAT_BIT);
        is_4bpp_mutable = false;
        cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    }
    if (cir != VK_SUCCESS && is_3d_rt_compat) {
        ici.usage &= ~VK_IMAGE_USAGE_STORAGE_BIT;
        cir = ctx_->CreateImage(ctx_->device, &ici, nullptr, &vs.image);
    }
    if (cir != VK_SUCCESS) {
        platform::Log("gpu_rec: vol CreateImage FAILED vr=%d gpu=0x%llx %ux%ux%u type=%u flags=0x%x usage=0x%x",
                      static_cast<int>(cir), static_cast<unsigned long long>(gpu_va),
                      w, h, depth, tex_type, ici.flags, ici.usage);
        return -1;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, vs.image, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs.image = VK_NULL_HANDLE;
        return -1;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &vs.mem) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs.image = VK_NULL_HANDLE;
        return -1;
    }
    GlobalDedicatedMemAccount().AddVol(vs.mem, req.size);
    if (ctx_->BindImageMemory(ctx_->device, vs.image, vs.mem, 0) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
        vs = {};
        return -1;
    }
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = vs.image;
    ivci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                          : ((is_2d_arr || is_cube || is_cube_arr) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D);
    ivci.format = ici.format;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, mip_levels, 0, arr_layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &vs.view) != VK_SUCCESS) {
        GlobalDedicatedMemAccount().RemoveVol(vs.mem);
        ctx_->FreeMemory(ctx_->device, vs.mem, nullptr);
        ctx_->DestroyImage(ctx_->device, vs.image, nullptr);
        vs = {};
        return -1;
    }
    vs.gpu_va = gpu_va;
    vs.cpu_va = 0;
    vs.layer_stride = 0;
    vs.z_block_depth = (is_3d && z_block_depth >= 1u)
                           ? (z_block_depth > 16u ? 16u : z_block_depth)
                           : 0u;
    vs.width = w;
    vs.height = h;
    vs.depth = depth;
    vs.array_layers = arr_layers;
    vs.mip_levels = mip_levels;
    vs.tex_type = tex_type;
    vs.format = ici.format;
    vs.is_4bpp_mutable = is_4bpp_mutable;
    vs.face_bytes = 0;
    if (is_cube || is_cube_arr || (is_2d_arr && mip_levels > 1u) || is_2d_mip) {
        TegraMipLevelInfo mi[16];
        ComputeTegraMipLayout(w, h, 1u, 1u, 1u, VkFormatTexelBpp(ici.format), 16u, 1u, 0u, mip_levels, false, mi, nullptr);
        for (uint32_t m = 0; m < mip_levels && m < 8u; ++m) vs.cube_offsets[m] = static_cast<uint32_t>(mi[m].src_offset);
        vs.face_bytes = mi[mip_levels - 1u].src_offset + mi[mip_levels - 1u].src_bytes;
    }
    vs.layout = VK_IMAGE_LAYOUT_UNDEFINED;
    vs.last_used_frame = gpu_submit_seq_ + 1ull;
    vs.layer_used_mask = 0;
    vs.mip_written_mask = 0;
    vs.ClearEverMipWritten();
    vs.tex = {};
    vs.tex.gpu_va = gpu_va; vs.tex.width = w; vs.tex.height = h;
    vs.tex.image = vs.image; vs.tex.memory = vs.mem; vs.tex.view = vs.view;
    if (allow_color_att && ((is_3d_rt_compat && depth >= 2u) ||
                            ((is_2d_arr || is_cube || is_cube_arr) && arr_layers >= 2u))) {
        VkImageViewCreateInfo layci{};
        layci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        layci.image = vs.image;
        layci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
        layci.format = ici.format;
        layci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, is_3d ? depth : arr_layers};
        ctx_->CreateImageView(ctx_->device, &layci, nullptr, &vs.layered_view);
    }
    if (allow_color_att && ((is_3d_rt_compat && depth >= 2u) || (is_2d_arr && arr_layers >= 1u))) {
        const uint32_t total_l = is_3d ? depth : arr_layers;
        const uint32_t nl = total_l < 64u ? total_l : 64u;
        for (uint32_t l = 0; l < nl; ++l) {
            VkImageViewCreateInfo lvci{};
            lvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            lvci.image = vs.image;
            lvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
            lvci.format = ici.format;
            lvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, l, 1u};
            ctx_->CreateImageView(ctx_->device, &lvci, nullptr, &vs.layer_views[l]);
        }
    }
    if (allow_color_att && (is_cube || is_cube_arr || (is_2d_arr && mip_levels > 1u))) {
        const uint32_t nl = arr_layers < 24u ? arr_layers : 24u;
        const uint32_t nm = mip_levels < 8u ? mip_levels : 8u;
        vs.cube_face_mip_table = new CubeFaceMipTable{};
        for (uint32_t l = 0; l < nl; ++l) {
            for (uint32_t m = 0; m < nm; ++m) {
                VkImageViewCreateInfo lvci{};
                lvci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                lvci.image = vs.image;
                lvci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                lvci.format = ici.format;
                lvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, l, 1u};
                if (ctx_->CreateImageView(ctx_->device, &lvci, nullptr, &vs.cube_face_mip_views[l][m]) == VK_SUCCESS) {
                    auto& ct = vs.cube_face_mip_table->tex[l][m];
                    ct = {};
                    ct.gpu_va = gpu_va;
                    ct.width = (w >> m) > 0u ? (w >> m) : 1u;
                    ct.height = (h >> m) > 0u ? (h >> m) : 1u;
                    ct.image = vs.image;
                    ct.memory = vs.mem;
                    ct.view = vs.cube_face_mip_views[l][m];
                }
            }
        }
    }
    if (is_cube_compat) {
        if (arr_layers == 6u) {
            VkImageViewCreateInfo cvci = ivci;
            cvci.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            if (ctx_->CreateImageView(ctx_->device, &cvci, nullptr, &vs.cube_view) == VK_SUCCESS) {
                vs.cube_tex = {};
                vs.cube_tex.gpu_va = gpu_va; vs.cube_tex.width = w; vs.cube_tex.height = h;
                vs.cube_tex.image = vs.image; vs.cube_tex.memory = vs.mem; vs.cube_tex.view = vs.cube_view;
            }
        }
        VkImageViewCreateInfo caci = ivci;
        caci.viewType = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        if (ctx_->CreateImageView(ctx_->device, &caci, nullptr, &vs.cube_array_view) == VK_SUCCESS) {
            vs.cube_array_tex = {};
            vs.cube_array_tex.gpu_va = gpu_va; vs.cube_array_tex.width = w; vs.cube_array_tex.height = h;
            vs.cube_array_tex.image = vs.image; vs.cube_array_tex.memory = vs.mem; vs.cube_array_tex.view = vs.cube_array_view;
        }
    }
    for (uint32_t m = 0; m < mip_levels && m < 8u; ++m) {
        const uint32_t mw = (w >> m) > 0u ? (w >> m) : 1u;
        const uint32_t mh = (h >> m) > 0u ? (h >> m) : 1u;
        VkImageViewCreateInfo mvci = ivci;
        const uint32_t base_cnt = (is_cube_arr && arr_layers == 12u) ? 6u : arr_layers;
        mvci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, 0, base_cnt};
        if (ctx_->CreateImageView(ctx_->device, &mvci, nullptr, &vs.mip_views[m]) == VK_SUCCESS) {
            vs.mip_tex[m] = {};
            vs.mip_tex[m].gpu_va = gpu_va; vs.mip_tex[m].width = mw; vs.mip_tex[m].height = mh;
            vs.mip_tex[m].image = vs.image; vs.mip_tex[m].memory = vs.mem; vs.mip_tex[m].view = vs.mip_views[m];
        }
        if (is_cube || (is_cube_arr && arr_layers == 12u)) {
            VkImageViewCreateInfo mvhi = ivci;
            if (is_cube) mvhi.viewType = VK_IMAGE_VIEW_TYPE_CUBE;
            mvhi.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m, 1u, is_cube ? 0u : 6u, 6u};
            if (ctx_->CreateImageView(ctx_->device, &mvhi, nullptr, &vs.mip_views_hi[m]) == VK_SUCCESS) {
                vs.mip_tex_hi[m] = {};
                vs.mip_tex_hi[m].gpu_va = is_cube ? gpu_va : gpu_va + 0x84000ull;
                vs.mip_tex_hi[m].width = mw;
                vs.mip_tex_hi[m].height = mh;
                if (is_cube) vs.mip_tex_hi[m].view_key = static_cast<uint64_t>(m | (m << 4)) << 44;
                vs.mip_tex_hi[m].image = vs.image; vs.mip_tex_hi[m].memory = vs.mem; vs.mip_tex_hi[m].view = vs.mip_views_hi[m];
            }
        }
    }
    if (s >= vol_pool_active_) vol_pool_active_ = s + 1u;
    platform::Log("gpu_rec: alloc compute volume slot=%u gpu=0x%llx %ux%ux%u(L=%u) mips=%u cube=%d mut4=%d type=%u vkfmt=%d",
                  s, static_cast<unsigned long long>(gpu_va), w, h, depth, arr_layers, mip_levels,
                  is_cube_compat ? 1 : 0, is_4bpp_mutable ? 1 : 0, tex_type, static_cast<int>(ici.format));
    return static_cast<int>(s);
}

const CachedTexture* ParallelRecorder::GetRtSwizzledView(RtSlot& r, SurfaceViewVariant variant,
                                                         uint32_t swizzle_bits, uint32_t tic_fmt,
                                                         bool allow_create, uint64_t override_gpu_va,
                                                         bool want_2d_array) {
    if (r.image == VK_NULL_HANDLE) return nullptr;
    VkFormat view_fmt = r.vk_fmt;
    const CachedTexture* base_tex = &r.tex;
    SurfaceViewVariant eff_var = SurfaceViewVariant::Default;
    if (variant == SurfaceViewVariant::R32Uint && r.view_r32_uint != VK_NULL_HANDLE) {
        view_fmt = VK_FORMAT_R32_UINT;
        base_tex = &r.tex_r32_uint;
        eff_var = SurfaceViewVariant::R32Uint;
    } else if (variant == SurfaceViewVariant::E5B9G9R9 && r.view_e5b9g9r9 != VK_NULL_HANDLE) {
        view_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        base_tex = &r.tex_e5b9g9r9;
        eff_var = SurfaceViewVariant::E5B9G9R9;
    } else if (variant == SurfaceViewVariant::Unorm && r.view_unorm != VK_NULL_HANDLE) {
        const VkFormat alias = tegra::SrgbToUnormAlias(r.vk_fmt);
        view_fmt = (alias != VK_FORMAT_UNDEFINED) ? alias : r.vk_fmt;
        base_tex = &r.tex_unorm;
        eff_var = SurfaceViewVariant::Unorm;
    }
    const uint32_t norm = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, view_fmt, false, tic_fmt);
    if (!want_2d_array && tegra::IsDefaultTicSwizzle(norm, view_fmt, false)) return base_tex;
    const uint32_t key = norm | (static_cast<uint32_t>(eff_var) << 12) | (want_2d_array ? (1u << 15) : 0u);
    SwizzledViewTable* tbl = __atomic_load_n(&r.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                if (allow_create && override_gpu_va != 0ull) tbl->entries[i].tex.gpu_va = override_gpu_va;
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&r.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = r.image;
    ivci.viewType = want_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = view_fmt;
    ivci.components = tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    if (override_gpu_va != 0ull) e.tex.gpu_va = override_gpu_va;
    e.tex.view = view;
    e.tex.view_2d_array = want_2d_array ? view : VK_NULL_HANDLE;
    e.tex.view_is_2d = !want_2d_array;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

const CachedTexture* ParallelRecorder::GetDepthSwizzledView(DepthSlot& d, bool want_array,
                                                            uint32_t swizzle_bits, uint32_t tic_fmt,
                                                            uint32_t comp_type, bool allow_create,
                                                            uint64_t override_gpu_va) {
    if (d.image == VK_NULL_HANDLE) return nullptr;
    const bool use_array = want_array && d.view_array != VK_NULL_HANDLE;
    const CachedTexture* base_tex = use_array ? &d.tex_array : &d.tex;
    // `comp_type` is the component type of the TIC's selected channel (TicSampledCompType(tic[0])):
    // depth is always UNORM(2)/FLOAT(5), while stencil is always UINT(4).
    const bool want_stencil = (d.vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT && comp_type == 4u);
    const uint32_t norm = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, d.vk_fmt, true, tic_fmt, want_stencil);
    if (!want_stencil && tegra::IsDefaultTicSwizzle(norm, d.vk_fmt, true)) return base_tex;
    const uint32_t key = norm | (use_array ? (1u << 12) : 0u) | (want_stencil ? (1u << 13) : 0u);
    SwizzledViewTable* tbl = __atomic_load_n(&d.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                if (allow_create && override_gpu_va != 0ull) tbl->entries[i].tex.gpu_va = override_gpu_va;
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&d.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = d.image;
    ivci.viewType = (use_array || d.layers > 1u || d.layer_stride > 0ull)
                        ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                        : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = d.vk_fmt;
    ivci.components = tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = {want_stencil ? static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_STENCIL_BIT)
                                          : static_cast<VkImageAspectFlags>(VK_IMAGE_ASPECT_DEPTH_BIT),
                             0u, d.mip_levels, 0u, d.layers};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    if (override_gpu_va != 0ull) e.tex.gpu_va = override_gpu_va;
    e.tex.view = view;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

static uint32_t VolAliasFormatTag(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R32_UINT: return 1u;
    case VK_FORMAT_R32_SINT: return 2u;
    case VK_FORMAT_R32_SFLOAT: return 3u;
    case VK_FORMAT_R8G8B8A8_UNORM: return 4u;
    case VK_FORMAT_R8G8B8A8_SNORM: return 5u;
    case VK_FORMAT_R8G8B8A8_USCALED: return 6u;
    case VK_FORMAT_R8G8B8A8_SSCALED: return 7u;
    case VK_FORMAT_R8G8B8A8_UINT: return 8u;
    case VK_FORMAT_R8G8B8A8_SINT: return 9u;
    case VK_FORMAT_R8G8B8A8_SRGB: return 10u;
    case VK_FORMAT_B8G8R8A8_UNORM: return 11u;
    case VK_FORMAT_B8G8R8A8_SNORM: return 12u;
    case VK_FORMAT_B8G8R8A8_USCALED: return 13u;
    case VK_FORMAT_B8G8R8A8_SSCALED: return 14u;
    case VK_FORMAT_B8G8R8A8_UINT: return 15u;
    case VK_FORMAT_B8G8R8A8_SINT: return 16u;
    case VK_FORMAT_B8G8R8A8_SRGB: return 17u;
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: return 18u;
    case VK_FORMAT_A8B8G8R8_SNORM_PACK32: return 19u;
    case VK_FORMAT_A8B8G8R8_USCALED_PACK32: return 20u;
    case VK_FORMAT_A8B8G8R8_SSCALED_PACK32: return 21u;
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: return 22u;
    case VK_FORMAT_A8B8G8R8_SINT_PACK32: return 23u;
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32: return 24u;
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: return 25u;
    case VK_FORMAT_A2R10G10B10_UINT_PACK32: return 26u;
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: return 27u;
    case VK_FORMAT_A2B10G10R10_SNORM_PACK32: return 28u;
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: return 29u;
    case VK_FORMAT_A2B10G10R10_SINT_PACK32: return 30u;
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: return 31u;
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32: return 32u;
    case VK_FORMAT_R16G16_UNORM: return 33u;
    case VK_FORMAT_R16G16_SNORM: return 34u;
    case VK_FORMAT_R16G16_UINT: return 35u;
    case VK_FORMAT_R16G16_SINT: return 36u;
    case VK_FORMAT_R16G16_SFLOAT: return 37u;
    default: return 0u;
    }
}

const CachedTexture* ParallelRecorder::GetVolSwizzledView(VolSlot& v, SurfaceViewVariant variant,
                                                          uint32_t sub_mip, bool mip_hi,
                                                          uint32_t swizzle_bits, uint32_t tic_fmt,
                                                          bool allow_create, VkFormat alias_fmt) {
    if (v.image == VK_NULL_HANDLE) return nullptr;
    const bool is_3d = (v.tex_type == 2u);
    const bool is_cube = (v.tex_type == 3u);
    const bool is_cube_arr = (v.tex_type == 8u);
    const bool is_2d_arr = (v.tex_type == 5u);
    const VkImageViewType def_type = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                                           : ((is_2d_arr || is_cube || is_cube_arr) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                                    : VK_IMAGE_VIEW_TYPE_2D);
    const CachedTexture* base_tex = &v.tex;
    VkImageViewType view_type = def_type;
    VkImageSubresourceRange sub_range{VK_IMAGE_ASPECT_COLOR_BIT, 0u, v.mip_levels, 0u, v.array_layers};
    SurfaceViewVariant eff_var = SurfaceViewVariant::Default;
    uint32_t eff_mip = 0u;
    bool eff_hi = false;
    if (mip_hi && sub_mip < 8u && v.mip_views_hi[sub_mip] != VK_NULL_HANDLE) {
        base_tex = &v.mip_tex_hi[sub_mip];
        view_type = is_cube ? VK_IMAGE_VIEW_TYPE_CUBE : def_type;
        sub_range = {VK_IMAGE_ASPECT_COLOR_BIT, sub_mip, 1u, is_cube ? 0u : 6u, 6u};
        eff_var = SurfaceViewVariant::VolMip;
        eff_mip = sub_mip;
        eff_hi = true;
    } else if (variant == SurfaceViewVariant::CubeArray && v.cube_array_view != VK_NULL_HANDLE) {
        base_tex = &v.cube_array_tex;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        eff_var = SurfaceViewVariant::CubeArray;
    } else if (variant == SurfaceViewVariant::Cube && v.cube_view != VK_NULL_HANDLE) {
        base_tex = &v.cube_tex;
        view_type = VK_IMAGE_VIEW_TYPE_CUBE;
        eff_var = SurfaceViewVariant::Cube;
    } else if (variant == SurfaceViewVariant::VolMip && sub_mip < 8u && v.mip_views[sub_mip] != VK_NULL_HANDLE) {
        base_tex = &v.mip_tex[sub_mip];
        const uint32_t base_cnt = (is_cube_arr && v.array_layers == 12u) ? 6u : v.array_layers;
        sub_range = {VK_IMAGE_ASPECT_COLOR_BIT, sub_mip, 1u, 0u, base_cnt};
        eff_var = SurfaceViewVariant::VolMip;
        eff_mip = sub_mip;
    }
    const bool use_alias = v.is_4bpp_mutable &&
                           alias_fmt != VK_FORMAT_UNDEFINED &&
                           alias_fmt != v.format &&
                           Is32BitMutableColorFormat(v.format) &&
                           Is32BitMutableColorFormat(alias_fmt);
    const VkFormat view_fmt = use_alias ? alias_fmt : v.format;
    const uint32_t norm = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, view_fmt, false, tic_fmt);
    if (!use_alias && tegra::IsDefaultTicSwizzle(norm, view_fmt, false)) return base_tex;
    const uint32_t fmt_tag = use_alias ? VolAliasFormatTag(view_fmt) : 0u;
    if (use_alias && fmt_tag == 0u) return base_tex;
    const uint32_t key = norm | (static_cast<uint32_t>(eff_var) << 12) |
                         ((eff_mip & 0xFu) << 15) | (eff_hi ? (1u << 19) : 0u) |
                         ((fmt_tag & 0x3Fu) << 20);
    SwizzledViewTable* tbl = __atomic_load_n(&v.swiz_table, __ATOMIC_ACQUIRE);
    if (tbl != nullptr) {
        const uint32_t cnt = __atomic_load_n(&tbl->count, __ATOMIC_ACQUIRE);
        const uint32_t lim = (cnt < kMaxSwizzledViews) ? cnt : kMaxSwizzledViews;
        for (uint32_t i = 0; i < lim; ++i) {
            if (tbl->entries[i].key == key && tbl->entries[i].view != VK_NULL_HANDLE) {
                return &tbl->entries[i].tex;
            }
        }
    }
    if (!allow_create) return nullptr;
    if (!ctx_ || !ctx_->device) return base_tex;
    if (tbl == nullptr) {
        tbl = new SwizzledViewTable{};
        __atomic_store_n(&v.swiz_table, tbl, __ATOMIC_RELEASE);
    }
    const uint32_t cnt = tbl->count;
    if (cnt >= kMaxSwizzledViews) return base_tex;
    VkImageViewUsageCreateInfo usage_ci{};
    usage_ci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_USAGE_CREATE_INFO;
    usage_ci.usage = VK_IMAGE_USAGE_SAMPLED_BIT;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.pNext = &usage_ci;
    ivci.image = v.image;
    ivci.viewType = view_type;
    ivci.format = view_fmt;
    ivci.components = tegra::MapTicSwizzle(norm);
    ivci.subresourceRange = sub_range;
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS || view == VK_NULL_HANDLE) {
        return base_tex;
    }
    auto& e = tbl->entries[cnt];
    e.key = key;
    e.view = view;
    e.tex = *base_tex;
    e.tex.view = view;
    __atomic_store_n(&tbl->count, cnt + 1u, __ATOMIC_RELEASE);
    return &e.tex;
}

const CachedTexture* ParallelRecorder::ResolveRegistryMatchSwizzled(const SurfaceMatch& m, uint32_t swizzle_bits,
                                                                    uint32_t tic_fmt, uint32_t comp_type,
                                                                    uint64_t cur_frame, bool allow_create,
                                                                    bool want_2d_array, uint32_t draw_pass,
                                                                    VkFormat want_vk_fmt) {
    if (!m.matched) return nullptr;
    if (m.kind == SurfaceKind::Vol && m.slot < vol_pool_active_) {
        auto& v = vol_pool_[m.slot];
        if (v.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&v.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&v.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        return GetVolSwizzledView(v, m.view, m.sub_mip, false, swizzle_bits, tic_fmt, allow_create, want_vk_fmt);
    }
    if (m.kind == SurfaceKind::Rt && m.slot < kMaxRtSlots) {
        auto& r = rt_pool_[m.slot];
        if (r.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&r.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&r.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        if (__atomic_load_n(&r.last_sampled_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&r.last_sampled_frame, cur_frame, __ATOMIC_RELAXED);
        }
        const auto* view = GetRtSwizzledView(r, m.view, swizzle_bits, tic_fmt, allow_create, 0ull, want_2d_array);
        if (view) r.first_use.Sample(draw_pass, r.layout);
        return view;
    }
    if (m.kind == SurfaceKind::Depth && m.slot < depth_pool_active_) {
        auto& d = depth_pool_[m.slot];
        if (d.image == VK_NULL_HANDLE) return nullptr;
        if (__atomic_load_n(&d.last_used_frame, __ATOMIC_RELAXED) != cur_frame) {
            __atomic_store_n(&d.last_used_frame, cur_frame, __ATOMIC_RELAXED);
        }
        return GetDepthSwizzledView(d, m.view == SurfaceViewVariant::DepthArray,
                                    swizzle_bits, tic_fmt, comp_type, allow_create);
    }
    return nullptr;
}

// A single-mip cube TIC still names the original image. Graphics may have
// rendered the whole parent or just six faces beginning at the mip offset.
const CachedTexture* ParallelRecorder::ResolveSingleCubeMip(const uint32_t* tic, uint64_t frame, int16_t* out_slot,
                                                            bool allow_create, bool* out_need_serial,
                                                            uint64_t cpu_va_hint) {
    const uint32_t mip = tic[7] & 15u;
    const uint32_t levels = (tic[3] >> 28) + 1u;
    if (mip >= levels || mip != ((tic[7] >> 4) & 15u)) return nullptr;
    const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
    SurfaceQuery q{};
    q.gpu_va = (static_cast<uint64_t>(tic[2] & 0xffffu) << 32) | tic[1];
    q.width = (tic[4] & 0xffffu) + 1u;
    q.height = (tic[5] & 0xffffu) + 1u;
    q.tex_type = 3u;
    q.depth = 1u;
    q.tic_fmt = tic[0] & 0x7fu;
    q.srgb = ((tic[4] >> 22) & 1u) != 0;
    q.want_vk_fmt = TicFormatToRtVk(q.tic_fmt, (tic[0] >> 7) & 7u, q.srgb);
    if (q.width != q.height || q.want_vk_fmt == VK_FORMAT_UNDEFINED) return nullptr;

    auto find = [&](uint32_t level, size_t stride, uint64_t cva_off) -> const CachedTexture* {
        SurfaceMatch sm = image_registry_.Find(q);
        if (!sm.matched && cpu_va_hint >= 0x100000ull && image_registry_.HasAnyCpuVa()) {
            sm = image_registry_.FindByCpuVa(cpu_va_hint + cva_off, q);
        }
        if (!sm.matched || sm.kind != SurfaceKind::Vol || sm.slot >= vol_pool_active_) return nullptr;
        auto& v = vol_pool_[sm.slot];
        if (v.tex_type != 3u || v.format != q.want_vk_fmt || v.width != q.width || v.height != q.height ||
            (stride && v.layer_stride != stride) || level >= 8u || !v.mip_views_hi[level]) return nullptr;
        __atomic_store_n(&v.last_used_frame, frame, __ATOMIC_RELAXED);
        if (out_slot) *out_slot = static_cast<int16_t>(sm.slot);
        const CachedTexture* res = GetVolSwizzledView(v, SurfaceViewVariant::VolMip, level, true,
                                                      swizzle_bits, q.tic_fmt, allow_create);
        if (res == nullptr && out_need_serial != nullptr) *out_need_serial = true;
        return res;
    };
    if (const auto* view = find(mip, 0, 0ull)) return view;
    if (out_need_serial != nullptr && *out_need_serial) return nullptr;
    if (!mip) return nullptr;
    TegraMipLevelInfo layout[16]{};
    size_t stride = 0;
    ComputeTegraMipLayout(q.width, q.height, 1u, 1u, 1u, SurfaceFormatBpp(q.want_vk_fmt),
                          1u << ((tic[3] >> 3) & 7u), 1u, (tic[3] >> 10) & 7u,
                          levels, false, layout, &stride);
    q.gpu_va += layout[mip].src_offset;
    q.width = layout[mip].width;
    q.height = layout[mip].height;
    return find(0, stride, layout[mip].src_offset);
}

bool ParallelRecorder::CreateDepthTarget() {
    for (uint32_t s = 0; s < kMaxDepthSlots; ++s) {
        depth_pool_[s] = {};
    }
    return EnsureDefaultDepthSize(kDefaultRtDimW, kDefaultRtDimH);
}

bool ParallelRecorder::EnsureDefaultDepthSize(uint32_t w, uint32_t h) {
    if (w < kDefaultRtDimW) w = kDefaultRtDimW;
    if (h < kDefaultRtDimH) h = kDefaultRtDimH;
    const uint32_t hw_max_dim = (ctx_ && ctx_->max_image_dim_2d >= 4096u) ? ctx_->max_image_dim_2d : 4096u;
    const uint32_t max_w = (kMaxRtDimW < hw_max_dim) ? kMaxRtDimW : hw_max_dim;
    const uint32_t max_h = (kMaxRtDimH < hw_max_dim) ? kMaxRtDimH : hw_max_dim;
    if (w > max_w) w = max_w;
    if (h > max_h) h = max_h;
    if (depth_image_ != VK_NULL_HANDLE && depth_width_ >= w && depth_height_ >= h) {
        return true;
    }
    if (w < depth_width_) w = depth_width_;
    if (h < depth_height_) h = depth_height_;
    if (depth_image_ != VK_NULL_HANDLE) {
        ctx_->LockQueue();
        ctx_->WaitDevice();
        ctx_->UnlockQueue();
        if (depth_view_) ctx_->DestroyImageView(ctx_->device, depth_view_, nullptr);
        if (depth_image_) ctx_->DestroyImage(ctx_->device, depth_image_, nullptr);
        if (depth_mem_) ctx_->FreeMemory(ctx_->device, depth_mem_, nullptr);
        depth_view_ = VK_NULL_HANDLE;
        depth_image_ = VK_NULL_HANDLE;
        depth_mem_ = VK_NULL_HANDLE;
        depth_width_ = 0;
        depth_height_ = 0;
        depth_initialized_layout_ = false;
    }
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT |
                VK_IMAGE_USAGE_TRANSFER_SRC_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &depth_image_) != VK_SUCCESS) {
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, depth_image_, &req);
    const uint32_t mem_type = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mem_type == UINT32_MAX) return false;
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = req.size;
    ai.memoryTypeIndex = mem_type;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &depth_mem_) != VK_SUCCESS) return false;
    if (ctx_->BindImageMemory(ctx_->device, depth_image_, depth_mem_, 0) != VK_SUCCESS) return false;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = depth_image_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_D32_SFLOAT_S8_UINT;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT | VK_IMAGE_ASPECT_STENCIL_BIT, 0, 1, 0, 1};
    depth_initialized_layout_ = false;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &depth_view_) != VK_SUCCESS) {
        return false;
    }
    depth_width_ = w;
    depth_height_ = h;
    return true;
}

void ParallelRecorder::PurgeForSceneTransition(const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                               void* user) {
    if (!initialized_ || !ctx_ || !ctx_->device) return;
    steady_3d_frames_ = 0u;
    DrainCompletedAsyncPipelines(nullptr, AsyncDrainMode::WaitAll);
    DrainCompletedBgAco();
    shader::ClearStageRamCache();
    FlushPendingPresents();
    CompleteSlotFence(0u);
    CompleteSlotFence(1u);
    PurgeSsboPoolForSceneTransition(fastmem_base, translate_va, user);

    uint32_t freed_rt = 0u;
    uint32_t freed_depth = 0u;
    uint32_t freed_vol = 0u;
    if (!retired_rts_.empty()) {
        for (auto& rr : retired_rts_) {
            DestroyRetiredRt(rr);
            ++freed_rt;
        }
        retired_rts_.clear();
    }
    freed_depth += static_cast<uint32_t>(retired_depths_.size());
    ReapAllRetiredDepths();
    freed_vol += static_cast<uint32_t>(retired_vols_.size());
    ReapAllRetiredVols();

    const uint64_t cur_rt_frame = gpu_submit_seq_ + 1ull;
    const uint32_t max_rt_evict = (rt_pool_active_ < kMaxRtSlots - 11u) ? rt_pool_active_ : (kMaxRtSlots - 11u);
    auto destroy_rt_slot = [&](uint32_t rs) {
        DestroyRtSlotImmediate(rs);
        ++freed_rt;
    };
    const bool have_gmmu = (translate_va != nullptr && user != nullptr);
    for (uint32_t rs = 1u; rs < max_rt_evict; ++rs) {
        auto& sl = rt_pool_[rs];
        if (sl.image == VK_NULL_HANDLE) continue;
        if (present_rt_va_ != 0ull && sl.rt_va == present_rt_va_) continue;
        const bool unmapped = (have_gmmu && sl.rt_va >= 0x100000ull &&
                               translate_va(sl.rt_va, user) == 0ull);
        // A loading screen does not invalidate mapped GPU-produced lookup maps,
        // but an unmapped GPU VA has no owner and must never shadow future allocations.
        if (!unmapped && ((sl.width <= 256u && sl.height <= 256u) || sl.CompactGpuResult())) continue;
        // Evict ALL quiescent old-map RTs not touched by the loading screen itself (cur - 2 frames,
        // safe because CompleteSlotFence(0/1) already drained all in-flight GPU work) so overflow
        // 128 MiB arenas release back to PS5 Direct Memory even when fire_ui_unmap triggers at 8 frames.
        if (sl.last_used_frame + 2ull < cur_rt_frame) {
            destroy_rt_slot(rs);
        }
    }
    // Also release quiescent on-demand self-sample scratch RTs ([kMaxRtSlots - 11 .. kMaxRtSlots - 3];
    // keep boot fallback slots kMaxRtSlots - 2 and kMaxRtSlots - 1) so mid-gameplay scratch RTs cannot
    // pin 128 MiB overflow rt_arenas_[3..N-1] across scene transitions.
    for (uint32_t rs = kMaxRtSlots - 11u; rs + 2u < kMaxRtSlots; ++rs) {
        auto& sl = rt_pool_[rs];
        if (sl.image != VK_NULL_HANDLE && sl.last_used_frame + 2ull < cur_rt_frame) {
            destroy_rt_slot(rs);
        }
    }
    while (rt_pool_active_ > 1u && rt_pool_[rt_pool_active_ - 1u].rt_va == 0 &&
           rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --rt_pool_active_;
    }

    for (uint32_t ds = 0u; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].image == VK_NULL_HANDLE) continue;
        if (depth_pool_[ds].last_used_frame + 2ull < cur_rt_frame) {
            DestroyDepthSlot(ds);
            ++freed_depth;
        }
    }
    constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
    if (kScratchDepthSlot >= depth_pool_active_ &&
        depth_pool_[kScratchDepthSlot].image != VK_NULL_HANDLE &&
        depth_pool_[kScratchDepthSlot].last_used_frame + 2ull < cur_rt_frame) {
        DestroyDepthSlot(kScratchDepthSlot);
        ++freed_depth;
    }
    while (depth_pool_active_ > 0u && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
           depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --depth_pool_active_;
    }

    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
        auto& vl = vol_pool_[vs];
        if (vl.image == VK_NULL_HANDLE) continue;
        const bool unmapped = (have_gmmu && vl.gpu_va >= 0x100000ull &&
                               translate_va(vl.gpu_va, user) == 0ull);
        // Evict unmapped volumes and large single-mip transient volumes (IsTransientLarge); preserve
        // mapped pre-baked persistent boot 3D atmosphere/GI LUTs and reflection cubemaps.
        if ((unmapped || vl.IsTransientLarge()) && vl.last_used_frame + 2ull < cur_rt_frame) {
            DestroyVolSlot(vs);
            ++freed_vol;
        }
    }
    while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
        --vol_pool_active_;
    }

    for (uint32_t s = 0u; s < kMaxBcReinterpSlots; ++s) {
        if (bc_reinterp_pool_[s].image != VK_NULL_HANDLE &&
            bc_reinterp_pool_[s].last_used_frame + 2ull < cur_rt_frame) {
            DestroyBcReinterpSlot(s);
        }
    }
    pending_bc_copies_.clear();

    const uint32_t freed_tex = tex_cache_.PurgeForSceneTransition();

    // All GPU fences (slot 0 and slot 1) are drained above: reclaim idle demand-sparse chunks
    // across staging, descriptor, mesh, UBO, and unused static VB regions so prior-map rings
    // release Direct Memory cleanly on area transitions.
    (void)tex_cache_.TrimIdleStaging(UINT64_MAX, 0ull);
    (void)desc_buf_.TrimIdleChunks(UINT64_MAX, 0ull, 0u);
    (void)mesh_arena_.TrimIdleChunks(UINT64_MAX, 0ull, 0u);
    {
        const size_t ubo_slice = UboSliceSize();
        auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
            const size_t sl = *static_cast<const size_t*>(u);
            for (uint32_t k = 1u; k < kUboSlots; ++k) {
                const size_t base = static_cast<size_t>(k) * sl;
                if (base >= off && base < off + sz) return false;
            }
            return true;
        };
        (void)ubo_ring_.TrimIdleChunks(UINT64_MAX, 0ull, 1u, can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
        struct VtxReclaimCtx {
            size_t bank_size;
            size_t used0;
            size_t used1;
        } vtx_ctx{
            static_vtx_bank_size_.load(std::memory_order_relaxed),
            static_vtx_bank_used_[0].load(std::memory_order_relaxed),
            static_vtx_bank_used_[1].load(std::memory_order_relaxed),
        };
        auto can_reclaim_vtx = [](size_t off, size_t sz, void* u) -> bool {
            const auto* vc = static_cast<const VtxReclaimCtx*>(u);
            if (vc->bank_size == 0u) return false;
            const size_t end = off + sz;
            if (off >= vc->bank_size * 2u) return true;
            if (off < vc->bank_size && vc->used0 > 0u && off < vc->used0) return false;
            if (end > vc->bank_size && vc->used1 > 0u &&
                off < vc->bank_size + vc->used1 && end > vc->bank_size) {
                return false;
            }
            return true;
        };
        (void)vtx_ring_.TrimIdleChunks(UINT64_MAX, 0ull, 1u, can_reclaim_vtx, &vtx_ctx);
    }

    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
    std::memset(vol_va_bloom_, 0, sizeof(vol_va_bloom_));
    std::memset(depth_va_bloom_, 0, sizeof(depth_va_bloom_));
    rt_live_count_ = 0;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].rt_va != 0) {
            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
            BloomInsert(rt_va_bloom_, rt_pool_[s].rt_va);
        }
    }
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].gpu_va != 0) {
            BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va);
            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va + 0x84000ull);
            }
        }
    }
    for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].zeta_va != 0) {
            BloomInsert(depth_va_bloom_, depth_pool_[ds].zeta_va);
        }
    }
    RebuildImageRegistry();
    if (++rt_struct_epoch_ == 0ull) rt_struct_epoch_ = 1ull;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;

    const auto budget = platform::MemoryAccount::QueryDmBudget(0ull);
    platform::Log("gpu_rec: scene-transition purge freed %u tex + %u rt + %u depth + %u vol + ssbo_pool "
                  "(dm_free=%llu MiB largest=%llu MiB arenas=%u)",
                  freed_tex, freed_rt, freed_depth, freed_vol,
                  static_cast<unsigned long long>(budget.free_bytes / (1024ull * 1024ull)),
                  static_cast<unsigned long long>(budget.largest_free_bytes / (1024ull * 1024ull)),
                  rt_arena_count_);
}

namespace {

inline bool BcTicFormatInfo(uint32_t tic_fmt, uint32_t comp_type, bool srgb,
                            VkFormat* out_vk_fmt, uint32_t* out_bpb) {
    const bool is_snorm = (comp_type == 1u);
    VkFormat fmt = VK_FORMAT_UNDEFINED;
    uint32_t bpb = 0u;
    switch (tic_fmt) {
    case 0x10u: fmt = VK_FORMAT_BC6H_SFLOAT_BLOCK; bpb = 16u; break;
    case 0x11u: fmt = VK_FORMAT_BC6H_UFLOAT_BLOCK; bpb = 16u; break;
    case 0x17u: fmt = srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK; bpb = 16u; break;
    case 0x24u: fmt = srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK; bpb = 8u; break;
    case 0x25u: fmt = srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK; bpb = 16u; break;
    case 0x26u: fmt = srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK; bpb = 16u; break;
    case 0x27u: fmt = is_snorm ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK; bpb = 8u; break;
    case 0x28u: fmt = is_snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK; bpb = 16u; break;
    default: return false;
    }
    if (out_vk_fmt) *out_vk_fmt = fmt;
    if (out_bpb) *out_bpb = bpb;
    return true;
}

} // namespace

void ParallelRecorder::DestroyBcReinterpSlot(uint32_t s) {
    if (!ctx_ || !ctx_->device || s >= kMaxBcReinterpSlots) return;
    auto& bc = bc_reinterp_pool_[s];
    if (bc.view) ctx_->DestroyImageView(ctx_->device, bc.view, nullptr);
    if (bc.image) ctx_->DestroyImage(ctx_->device, bc.image, nullptr);
    FreeRtMemory(bc.mem, bc.arena_id, bc.arena_off, bc.arena_sz);
    bc = {};
}

bool ParallelRecorder::HasGpuBakedBcCandidate(uint64_t tex_gva, uint32_t width, uint32_t height,
                                              uint32_t tic_fmt, uint32_t tex_type) const {
    if ((tex_type != 1u && tex_type != 7u) || width < 4u || height < 4u || width > 4096u || height > 4096u) {
        return false;
    }
    uint32_t bpb = 0u;
    if (!BcTicFormatInfo(tic_fmt, 2u, false, nullptr, &bpb)) return false;
    if (!BloomMayContain(rt_va_bloom_, tex_gva)) return false;
    const uint32_t bw0 = (width + 3u) >> 2;
    const uint32_t bh0 = (height + 3u) >> 2;
    for (uint32_t li = 0u; li < rt_live_count_; ++li) {
        const uint32_t rs = rt_live_slots_[li];
        const auto& sl = rt_pool_[rs];
        if (sl.image != VK_NULL_HANDLE && sl.ever_rendered && sl.rt_va == tex_gva &&
            sl.width == bw0 && sl.height == bh0 && SurfaceFormatBpp(sl.vk_fmt) == bpb) {
            return true;
        }
    }
    return false;
}

const CachedTexture* ParallelRecorder::TryResolveGpuBakedBcTexture(
    uint64_t tex_gva, uint32_t width, uint32_t height,
    uint32_t tic_fmt, uint32_t comp_type, bool srgb,
    uint32_t swizzle_bits, uint32_t tex_type,
    uint32_t bh_gobs, uint32_t tws, uint32_t max_mip,
    uint64_t cur_frame, uint32_t cur_pass_idx) {
    if (!ctx_ || !ctx_->device || (tex_type != 1u && tex_type != 7u) ||
        width < 4u || height < 4u || width > 4096u || height > 4096u) {
        return nullptr;
    }
    VkFormat bc_fmt = VK_FORMAT_UNDEFINED;
    uint32_t bpb = 0u;
    if (!BcTicFormatInfo(tic_fmt, comp_type, srgb, &bc_fmt, &bpb)) return nullptr;
    if (!BloomMayContain(rt_va_bloom_, tex_gva)) return nullptr;

    auto find_mip_rt = [&](uint64_t va, uint32_t bw, uint32_t bh) -> int {
        int best = -1;
        uint64_t best_rf = 0ull;
        for (uint32_t li = 0u; li < rt_live_count_; ++li) {
            const uint32_t rs = rt_live_slots_[li];
            const auto& sl = rt_pool_[rs];
            if (sl.image != VK_NULL_HANDLE && sl.ever_rendered && sl.rt_va == va &&
                sl.width == bw && sl.height == bh && SurfaceFormatBpp(sl.vk_fmt) == bpb) {
                if (best < 0 || sl.last_render_frame >= best_rf) {
                    best = static_cast<int>(rs);
                    best_rf = sl.last_render_frame;
                }
            }
        }
        return best;
    };

    const uint32_t bw0 = (width + 3u) >> 2;
    const uint32_t bh0 = (height + 3u) >> 2;
    const int mip0_rt = find_mip_rt(tex_gva, bw0, bh0);
    if (mip0_rt < 0) return nullptr;

    uint32_t max_possible = 1u;
    for (uint32_t dim = (width > height ? width : height); dim > 1u; dim >>= 1) ++max_possible;
    uint32_t num_mips = max_mip + 1u;
    if (num_mips > max_possible) num_mips = max_possible;
    if (num_mips > 12u) num_mips = 12u;

    TegraMipLevelInfo tmi[16]{};
    ComputeTegraMipLayout(width, height, 1u, 4u, 4u, bpb, bh_gobs, 1u, tws, num_mips, false, tmi, nullptr);

    const uint32_t norm_swiz = tegra::NormalizeTicSwizzleForFormat(swizzle_bits, bc_fmt, false, tic_fmt);

    int bc_idx = -1;
    int empty_idx = -1;
    int lru_idx = -1;
    uint64_t lru_frame = UINT64_MAX;
    for (uint32_t i = 0u; i < kMaxBcReinterpSlots; ++i) {
        const auto& bc = bc_reinterp_pool_[i];
        if (bc.image != VK_NULL_HANDLE && bc.gpu_va == tex_gva && bc.width == width &&
            bc.height == height && bc.mip_levels == num_mips && bc.vk_fmt == bc_fmt &&
            bc.swizzle_norm == norm_swiz) {
            bc_idx = static_cast<int>(i);
            break;
        }
        if (bc.image == VK_NULL_HANDLE && empty_idx < 0) {
            empty_idx = static_cast<int>(i);
        } else if (bc.image != VK_NULL_HANDLE && bc.last_used_frame + 3ull < cur_frame &&
                   bc.last_used_frame < lru_frame) {
            lru_frame = bc.last_used_frame;
            lru_idx = static_cast<int>(i);
        }
    }

    if (bc_idx < 0) {
        bc_idx = (empty_idx >= 0) ? empty_idx : lru_idx;
        if (bc_idx < 0) return nullptr;
        auto& bc = bc_reinterp_pool_[bc_idx];
        if (bc.image != VK_NULL_HANDLE) {
            RetiredRtImg rr{};
            rr.view = bc.view;
            rr.image = bc.image;
            rr.mem = bc.mem;
            rr.retire_frame = cur_frame;
            rr.width = bc.width;
            rr.height = bc.height;
            rr.vk_fmt = bc.vk_fmt;
            rr.arena_id = bc.arena_id;
            rr.arena_off = bc.arena_off;
            rr.arena_sz = bc.arena_sz;
            retired_rts_.push_back(rr);
            bc = {};
        }

        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = bc_fmt;
        ici.extent = {width, height, 1u};
        ici.mipLevels = num_mips;
        ici.arrayLayers = 1u;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
        ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &bc.image) != VK_SUCCESS ||
            bc.image == VK_NULL_HANDLE) {
            bc = {};
            return nullptr;
        }
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, bc.image, &req);
        const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (mt == UINT32_MAX || !AllocRtMemory(req.size, req.alignment, mt, &bc.mem, &bc.arena_id,
                                               &bc.arena_off, &bc.arena_sz) ||
            ctx_->BindImageMemory(ctx_->device, bc.image, bc.mem, bc.arena_off) != VK_SUCCESS) {
            DestroyBcReinterpSlot(static_cast<uint32_t>(bc_idx));
            return nullptr;
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = bc.image;
        ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = bc_fmt;
        ivci.components = tegra::MapTicSwizzle(norm_swiz);
        ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, num_mips, 0u, 1u};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &bc.view) != VK_SUCCESS ||
            bc.view == VK_NULL_HANDLE) {
            DestroyBcReinterpSlot(static_cast<uint32_t>(bc_idx));
            return nullptr;
        }
        bc.gpu_va = tex_gva;
        bc.width = width;
        bc.height = height;
        bc.mip_levels = num_mips;
        bc.swizzle_norm = norm_swiz;
        bc.vk_fmt = bc_fmt;
        bc.layout = VK_IMAGE_LAYOUT_UNDEFINED;
        bc.tex = {};
        bc.tex.gpu_va = tex_gva;
        bc.tex.width = width;
        bc.tex.height = height;
        bc.tex.image = bc.image;
        bc.tex.memory = bc.mem;
        bc.tex.view = bc.view;
        bc.tex.view_is_2d = true;
    }

    auto& bc = bc_reinterp_pool_[bc_idx];
    bc.last_used_frame = cur_frame;
    for (uint32_t m = 0u; m < num_mips; ++m) {
        const int rs = (m == 0u) ? mip0_rt : find_mip_rt(tex_gva + tmi[m].src_offset, tmi[m].blocks_w, tmi[m].blocks_h);
        if (rs < 0) continue;
        auto& sl = rt_pool_[rs];
        sl.last_used_frame = cur_frame;
        if (bc.layout == VK_IMAGE_LAYOUT_UNDEFINED || bc.mip_src_render_frame[m] != sl.last_render_frame) {
            const uint32_t bp = (sl.last_render_frame < cur_frame) ? 0u : cur_pass_idx;
            bool dup = false;
            for (auto& pc : pending_bc_copies_) {
                if (pc.bc_slot == static_cast<uint16_t>(bc_idx) && pc.mip == static_cast<uint8_t>(m)) {
                    pc.rt_slot = static_cast<uint16_t>(rs);
                    if (bp < pc.before_pass_index) pc.before_pass_index = bp;
                    dup = true;
                    break;
                }
            }
            if (!dup) {
                pending_bc_copies_.push_back({static_cast<uint16_t>(bc_idx), static_cast<uint16_t>(rs),
                                              static_cast<uint8_t>(m), tmi[m].blocks_w, tmi[m].blocks_h,
                                              bp, false});
            }
            bc.mip_src_render_frame[m] = sl.last_render_frame;
        }
    }
    return &bc.tex;
}

void ParallelRecorder::FlushPendingBcCopies(VkCommandBuffer cb, uint32_t pass_limit) {
    if (pending_bc_copies_.empty() || !ctx_ || !ctx_->CmdCopyImage || !ctx_->CmdPipelineBarrier) return;
    bool any_ready = false;
    for (const auto& pc : pending_bc_copies_) {
        if (!pc.flushed && pc.before_pass_index <= pass_limit) {
            any_ready = true;
            break;
        }
    }
    if (!any_ready) return;

    bool bc_in_dst[kMaxBcReinterpSlots]{};
    bool bc_touched[kMaxBcReinterpSlots]{};
    for (auto& pc : pending_bc_copies_) {
        if (pc.flushed || pc.before_pass_index > pass_limit) continue;
        pc.flushed = true;
        if (pc.bc_slot >= kMaxBcReinterpSlots || pc.rt_slot >= kMaxRtSlots) continue;
        auto& bc = bc_reinterp_pool_[pc.bc_slot];
        auto& sl = rt_pool_[pc.rt_slot];
        if (bc.image == VK_NULL_HANDLE || sl.image == VK_NULL_HANDLE ||
            sl.layout == VK_IMAGE_LAYOUT_UNDEFINED || pc.mip >= bc.mip_levels) {
            continue;
        }
        VkImageMemoryBarrier pre[2]{};
        uint32_t pre_cnt = 0u;
        pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        pre[pre_cnt].srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                     VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT;
        pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        pre[pre_cnt].oldLayout = sl.layout;
        pre[pre_cnt].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        pre[pre_cnt].image = sl.image;
        pre[pre_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ++pre_cnt;

        if (!bc_in_dst[pc.bc_slot]) {
            pre[pre_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[pre_cnt].srcAccessMask = (bc.layout == VK_IMAGE_LAYOUT_UNDEFINED)
                                             ? static_cast<VkAccessFlags>(0u)
                                             : static_cast<VkAccessFlags>(VK_ACCESS_SHADER_READ_BIT);
            pre[pre_cnt].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[pre_cnt].oldLayout = bc.layout;
            pre[pre_cnt].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[pre_cnt].image = bc.image;
            pre[pre_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, bc.mip_levels, 0u, 1u};
            ++pre_cnt;
            bc_in_dst[pc.bc_slot] = true;
            bc_touched[pc.bc_slot] = true;
        }
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, pre_cnt, pre);

        VkImageCopy ic{};
        ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
        ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, pc.mip, 0u, 1u};
        ic.extent = {pc.copy_w, pc.copy_h, 1u};
        ctx_->CmdCopyImage(cb, sl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                           bc.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);

        VkImageMemoryBarrier post_src{};
        post_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_src.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        post_src.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        post_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        post_src.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_src.image = sl.image;
        post_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                 0, 0, nullptr, 0, nullptr, 1u, &post_src);
        sl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    }

    VkImageMemoryBarrier post_bc[kMaxBcReinterpSlots]{};
    uint32_t post_cnt = 0u;
    for (uint32_t s = 0u; s < kMaxBcReinterpSlots; ++s) {
        if (!bc_touched[s]) continue;
        auto& bc = bc_reinterp_pool_[s];
        post_bc[post_cnt].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        post_bc[post_cnt].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        post_bc[post_cnt].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        post_bc[post_cnt].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        post_bc[post_cnt].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        post_bc[post_cnt].image = bc.image;
        post_bc[post_cnt].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, bc.mip_levels, 0u, 1u};
        bc.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        ++post_cnt;
    }
    if (post_cnt > 0u) {
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, post_cnt, post_bc);
    }
}

} // namespace mariachii::gpu
