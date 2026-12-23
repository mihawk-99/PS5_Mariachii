// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "cpu/cpu_state.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/texture_cache.h"
#include "gpu/vk_context.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace mariachii::replay {

inline int RunCpuDirtyTexSelfTest(bool sw_llvmpipe) {
    if (sw_llvmpipe) setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
    gpu::VkContext vk;
    if (!vk.Init(true)) {
        if (!sw_llvmpipe) {
            setenv("MARIACHII_VK_DEVICE", "llvmpipe", 1);
            if (!vk.Init(true)) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: VkContext::Init failed\n");
                return 1;
            }
        } else {
            std::fprintf(stderr, "cpu-dirty-tex FAIL: VkContext::Init failed\n");
            return 1;
        }
    }

    gpu::TextureCache tc;
    if (!tc.Init(&vk, 8u * 1024u * 1024u)) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: TextureCache::Init failed\n");
        vk.Shutdown();
        return 1;
    }

    VkCommandPool cp = VK_NULL_HANDLE;
    VkCommandBuffer cb = VK_NULL_HANDLE;
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = vk.graphics_queue_family;
    if (vk.CreateCommandPool(vk.device, &cpci, nullptr, &cp) != VK_SUCCESS) {
        tc.Shutdown();
        vk.Shutdown();
        return 1;
    }
    VkCommandBufferAllocateInfo cbai{};
    cbai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    cbai.commandPool = cp;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    vk.AllocateCommandBuffers(vk.device, &cbai, &cb);

    // Host-visible readback buffer to verify GPU image pixels directly.
    constexpr VkDeviceSize kRbSize = 256u * 1024u;
    VkBuffer rb_buf = VK_NULL_HANDLE;
    VkDeviceMemory rb_mem = VK_NULL_HANDLE;
    void* rb_map = nullptr;
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = kRbSize;
        bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        vk.CreateBuffer(vk.device, &bci, nullptr, &rb_buf);
        VkMemoryRequirements mr{};
        vk.GetBufferMemoryRequirements(vk.device, rb_buf, &mr);
        const uint32_t mt = vk.FindMemoryType(
            mr.memoryTypeBits,
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
        VkMemoryAllocateInfo mai{};
        mai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        mai.allocationSize = mr.size;
        mai.memoryTypeIndex = mt;
        vk.AllocateMemory(vk.device, &mai, nullptr, &rb_mem);
        vk.BindBufferMemory(vk.device, rb_buf, rb_mem, 0);
        vk.MapMemory(vk.device, rb_mem, 0, kRbSize, 0, &rb_map);
    }

    auto begin_cb = [&]() {
        vk.ResetCommandPool(vk.device, cp, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        vk.BeginCommandBuffer(cb, &bi);
    };
    auto submit_cb = [&]() {
        vk.EndCommandBuffer(cb);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        vk.QueueSubmit(vk.graphics_queue, 1, &si, VK_NULL_HANDLE);
        vk.DeviceWaitIdle(vk.device);
    };
    auto readback_image = [&](VkImage img, uint32_t w, uint32_t h, std::vector<uint8_t>& out,
                              uint32_t level = 0, uint32_t bpp = 1) {
        out.assign(size_t(w) * h * bpp, 0u);
        begin_cb();
        VkImageMemoryBarrier b1{};
        b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b1.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b1.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b1.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b1.image = img;
        b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, level, 1, 0, 1};
        vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &b1);
        VkBufferImageCopy bic{};
        bic.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, level, 0, 1};
        bic.imageExtent = {w, h, 1u};
        vk.CmdCopyImageToBuffer(cb, img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf, 1, &bic);
        VkImageMemoryBarrier b2{};
        b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b2.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b2.image = img;
        b2.subresourceRange = b1.subresourceRange;
        vk.CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                              0, 0, nullptr, 0, nullptr, 1, &b2);
        submit_cb();
        std::memcpy(out.data(), rb_map, out.size());
    };

    // Synthetic guest RAM backing [0x400000 .. 0x500000) with 4-table rotating dirty ring.
    constexpr uint64_t kBase = 0x400000ull;
    constexpr size_t kMemBytes = 0x100000u;
    std::vector<uint8_t> mem_buf(kBase + kMemBytes, 0u);
    uint8_t* fastmem = mem_buf.data();

    struct DirtyRingSim {
        std::vector<uint8_t> tables[4];
        uint32_t cur_idx = 0;
        DirtyRingSim() {
            for (int i = 0; i < 4; ++i) tables[i].assign(256u, 0u);
        }
        void Mark(uint64_t cpu_va, uint64_t sz) {
            const uint64_t end = cpu_va + sz - 1ull;
            constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
            for (uint64_t pg = cpu_va & ~kMask; pg <= (end & ~kMask); pg += cpu::kDirtyPageSize) {
                const uint32_t slot = static_cast<uint32_t>(pg >> cpu::kDirtyPageShift) & 255u;
                tables[cur_idx][slot] = 1u;
            }
        }
        void AdvanceFrame() {
            const uint32_t scrub = (cur_idx + 2u) & 3u;
            std::memset(tables[scrub].data(), 0, tables[scrub].size());
            cur_idx = (cur_idx + 1u) & 3u;
        }
        bool IsDirty(uint64_t cpu_va, uint64_t sz, bool cur_only) const {
            const uint64_t end = cpu_va + sz - 1ull;
            constexpr uint64_t kMask = static_cast<uint64_t>(cpu::kDirtyPageSize - 1u);
            const auto& cur = tables[cur_idx];
            const auto& prev = tables[(cur_idx + 3u) & 3u];
            for (uint64_t pg = cpu_va & ~kMask; pg <= (end & ~kMask); pg += cpu::kDirtyPageSize) {
                const uint32_t slot = static_cast<uint32_t>(pg >> cpu::kDirtyPageShift) & 255u;
                if (cur_only) {
                    if (cur[slot]) return true;
                } else {
                    if (cur[slot] | prev[slot]) return true;
                }
            }
            return false;
        }
    } dsim;

    auto translate_span = [](uint64_t gva, uint64_t* out_contig, void*) -> uint64_t {
        if (gva >= kBase && gva < kBase + kMemBytes) {
            if (out_contig) *out_contig = (kBase + kMemBytes) - gva;
            return gva;
        }
        if (out_contig) *out_contig = 0ull;
        return 0ull;
    };
    auto translate_va = [](uint64_t gva, void*) -> uint64_t {
        return (gva >= kBase && gva < kBase + kMemBytes) ? gva : 0ull;
    };
    auto dirty_cb = [](uint64_t cpu_va, uint64_t sz, bool cur_only, void* u) -> bool {
        return static_cast<const DirtyRingSim*>(u)->IsDirty(cpu_va, sz, cur_only);
    };

    int errs = 0;
    uint32_t frame = 10u;
    std::vector<uint8_t> px;

    // 1. Small pitch R8 texture (128x38, height < 4096) — matches menu label font textures.
    constexpr uint64_t kPitchVa = 0x400000ull;
    constexpr uint32_t kPitchW = 128u, kPitchH = 38u, kPitchStride = 128u;
    std::memset(fastmem + kPitchVa, 0x20, kPitchStride * kPitchH);
    dsim.Mark(kPitchVa, kPitchStride * kPitchH);

    // 2. Block-linear R8 texture (128x64, bh_gobs=2) — matches CPU-updated glyph/UI atlas.
    constexpr uint64_t kBlVa = 0x420000ull;
    constexpr uint32_t kBlW = 128u, kBlH = 64u, kBlBh = 2u;
    constexpr size_t kBlBytes = 128u * 64u;
    std::memset(fastmem + kBlVa, 0x11, kBlBytes);
    dsim.Mark(kBlVa, kBlBytes);

    tc.SetFrame(frame);
    tc.ResetStaging();
    begin_cb();
    // Populate the 3 reserved fallback slots just like ParallelRecorder::Init.
    uint8_t dummy_px[4 * 4 * 4]{};
    tc.UploadBlockLinearRgba8(cb, 0xFFFF0000ull, dummy_px, 4, 4, 1);
    tc.UploadBlockLinearRgba8(cb, 0xFFFF0001ull, dummy_px, 4, 4, 1);
    tc.UploadBlockLinearRgba8(cb, 0xFFFF0002ull, dummy_px, 4, 4, 1);
    const auto* t_pitch = tc.UploadFromTic(
        cb, kPitchVa, fastmem + kPitchVa, kPitchW, kPitchH, 0x1Du, false, false, 1u, kPitchStride,
        0u, nullptr, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, kMemBytes, true);
    const auto* t_bl = tc.UploadFromTic(
        cb, kBlVa, fastmem + kBlVa, kBlW, kBlH, 0x1Du, false, true, kBlBh, 0u,
        0u, nullptr, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, kMemBytes, true);
    submit_cb();

    if (!t_pitch || !t_pitch->track_cpu_dirty || !t_pitch->cpu_shadow_ptr || t_pitch->shadow_is_mmap) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: small pitch R8 did not enable malloc CPU shadow\n");
        ++errs;
    }
    if (!t_bl || t_bl->track_cpu_dirty || !t_bl->has_content_hash || t_bl->hash_bytes != kBlBytes) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: block-linear R8 did not enable content hash\n");
        ++errs;
    }
    const VkImage pitch_img0 = t_pitch ? t_pitch->image : VK_NULL_HANDLE;
    const VkImage bl_img0 = t_bl ? t_bl->image : VK_NULL_HANDLE;
    const uint64_t bl_vkey = t_bl ? t_bl->view_key : 0ull;

    // Frame +1: NO CPU writes! dp_prev_ still has Frame 10's creation bits.
    // Newly created textures MUST NOT be falsely marked cpu_dirty_pending on Frame +1.
    dsim.AdvanceFrame();
    ++frame;
    tc.SetFrame(frame);
    tc.MarkCpuDirtyEntries(1ull, translate_span, nullptr, dirty_cb, &dsim);
    if ((t_pitch && t_pitch->cpu_dirty_pending != 0u) || (t_bl && t_bl->cpu_dirty_pending != 0u)) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: newly created textures falsely flagged dirty on next frame\n");
        ++errs;
    }

    // Frame +2: CPU modifies rows 10..20 of pitch R8 AND modifies block-linear R8 while UNBOUND.
    dsim.AdvanceFrame();
    ++frame;
    std::memset(fastmem + kPitchVa + 10u * kPitchStride, 0xE5, 10u * kPitchStride);
    dsim.Mark(kPitchVa, kPitchStride * kPitchH);
    std::memset(fastmem + kBlVa, 0x9A, kBlBytes);
    dsim.Mark(kBlVa, kBlBytes);

    tc.SetFrame(frame);
    tc.MarkCpuDirtyEntries(1ull, translate_span, nullptr, dirty_cb, &dsim);
    if (!t_pitch || !t_pitch->cpu_dirty_pending || !t_bl || !t_bl->cpu_dirty_pending) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: MarkCpuDirtyEntries missed CPU writes\n");
        ++errs;
    }

    // CollectActiveDirtyPitchR8 should pick up the small pitch R8 and update it in-place.
    gpu::TextureCache::ActiveDirtyPitchJob jobs[8]{};
    const uint32_t nj = tc.CollectActiveDirtyPitchR8(jobs, 8u, fastmem, translate_va, nullptr, true);
    if (nj != 1u || jobs[0].height != kPitchH) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: CollectActiveDirtyPitchR8 returned %u jobs\n", nj);
        ++errs;
    } else {
        uint32_t y0 = UINT32_MAX, y1 = 0;
        gpu::TextureCache::CheckDirtyPitchR8Slice(jobs[0], 0u, jobs[0].height, &y0, &y1);
        if (y0 > 10u || y1 < 20u || y1 > kPitchH) {
            std::fprintf(stderr, "cpu-dirty-tex FAIL: dirty row range (%u..%u) misses [10..20)\n", y0, y1);
            ++errs;
        } else {
            tc.ResetStaging();
            begin_cb();
            auto get_cb = [](void* u) -> VkCommandBuffer { return *static_cast<VkCommandBuffer*>(u); };
            const bool up_ok = tc.FinishDirtyPitchR8(jobs[0].entry_idx, jobs[0].src, y0, y1, get_cb, &cb);
            submit_cb();
            if (!up_ok || t_pitch->cpu_dirty_pending != 0u || t_pitch->image != pitch_img0) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: pitch R8 in-place update failed\n");
                ++errs;
            } else {
                readback_image(t_pitch->image, kPitchW, kPitchH, px);
                if (px[0] != 0x20u || px[15u * kPitchW + 5u] != 0xE5u || px[25u * kPitchW + 5u] != 0x20u) {
                    std::fprintf(stderr, "cpu-dirty-tex FAIL: pitch R8 GPU pixels wrong (%02x, %02x, %02x)\n",
                                 px[0], px[15u * kPitchW + 5u], px[25u * kPitchW + 5u]);
                    ++errs;
                }
            }
        }
    }

    // Frame +3: Keep block-linear R8 UNBOUND with clean dirty ring; cpu_dirty_pending MUST persist!
    dsim.AdvanceFrame();
    ++frame;
    tc.SetFrame(frame);
    tc.MarkCpuDirtyEntries(1ull, translate_span, nullptr, dirty_cb, &dsim);
    if (!t_bl || t_bl->cpu_dirty_pending == 0u) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: cpu_dirty_pending lost across idle frame\n");
        ++errs;
    }

    // Frame +4: Bind block-linear R8; VerifyOrInvalidateCpuDirty must invalidate, then UploadFromTic re-uploads.
    dsim.AdvanceFrame();
    ++frame;
    tc.SetFrame(frame);
    tc.MarkCpuDirtyEntries(1ull, translate_span, nullptr, dirty_cb, &dsim);
    const auto* bl_found = tc.Find(kBlVa, kBlW, kBlH, bl_vkey);
    if (!bl_found || !bl_found->cpu_dirty_pending) {
        std::fprintf(stderr, "cpu-dirty-tex FAIL: block-linear entry missing or lost pending flag\n");
        ++errs;
    } else {
        const bool kept = tc.VerifyOrInvalidateCpuDirty(bl_found, fastmem, translate_span, translate_va, nullptr);
        if (kept || tc.Find(kBlVa, kBlW, kBlH, bl_vkey) != nullptr) {
            std::fprintf(stderr, "cpu-dirty-tex FAIL: VerifyOrInvalidateCpuDirty failed to invalidate modified texture\n");
            ++errs;
        } else {
            tc.ResetStaging();
            begin_cb();
            const auto* t_bl2 = tc.UploadFromTic(
                cb, kBlVa, fastmem + kBlVa, kBlW, kBlH, 0x1Du, false, true, kBlBh, 0u,
                0u, nullptr, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, kMemBytes, true);
            submit_cb();
            if (!t_bl2 || t_bl2->image == VK_NULL_HANDLE || t_bl2->image == bl_img0) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: block-linear re-upload failed\n");
                ++errs;
            } else {
                readback_image(t_bl2->image, kBlW, kBlH, px);
                if (px[0] != 0x9Au || px[kBlBytes - 1u] != 0x9Au) {
                    std::fprintf(stderr, "cpu-dirty-tex FAIL: block-linear GPU pixels wrong (%02x, %02x)\n",
                                 px[0], px[kBlBytes - 1u]);
                    ++errs;
                }
                const VkImage bl_img1 = t_bl2->image;

                // Frame +5 & +6: Dirty neighbor page (no texture byte change) -> zero invalidation!
                dsim.AdvanceFrame();
                ++frame;
                tc.SetFrame(frame);
                dsim.AdvanceFrame();
                ++frame;
                dsim.Mark(kBlVa, 16u); // dirty page without changing bytes
                tc.SetFrame(frame);
                tc.MarkCpuDirtyEntries(1ull, translate_span, nullptr, dirty_cb, &dsim);
                const auto* bl_same = tc.Find(kBlVa, kBlW, kBlH, bl_vkey);
                if (!bl_same || !bl_same->cpu_dirty_pending) {
                    std::fprintf(stderr, "cpu-dirty-tex FAIL: neighbor dirty page did not mark pending\n");
                    ++errs;
                } else {
                    const bool kept_same =
                        tc.VerifyOrInvalidateCpuDirty(bl_same, fastmem, translate_span, translate_va, nullptr);
                    if (!kept_same || bl_same->cpu_dirty_pending != 0u || bl_same->image != bl_img1) {
                        std::fprintf(stderr, "cpu-dirty-tex FAIL: false dirty neighbor caused re-upload\n");
                        ++errs;
                    }
                }
            }
        }
    }

    // The game moves the memory behind two textures while a CPU write to them is still unchecked. The
    // parallel check must follow the new mapping; the old address may no longer be mapped at all.
    {
        constexpr uint64_t kOldCpu = 0x430000ull, kNewCpu = 0x438000ull;
        constexpr uint32_t kMovW = 64u, kMovH = 32u;
        constexpr size_t kMovBytes = size_t(kMovW) * kMovH;
        constexpr uint64_t kMovGpu[2] = {0x10000000ull, 0x10002000ull};
        struct MapSim {
            uint64_t cpu = kOldCpu;
        } map;
        auto moved_span = [](uint64_t gva, uint64_t* out_contig, uint32_t, void* u) -> uint64_t {
            const uint64_t off = gva - kMovGpu[0];
            const bool mapped = gva >= kMovGpu[0] && off < 0x4000ull;
            if (out_contig) *out_contig = mapped ? 0x4000ull - off : 0ull;
            return mapped ? static_cast<const MapSim*>(u)->cpu + off : 0ull;
        };
        auto moved_span_serial = [](uint64_t gva, uint64_t* out_contig, void* u) -> uint64_t {
            const uint64_t off = gva - kMovGpu[0];
            const bool mapped = gva >= kMovGpu[0] && off < 0x4000ull;
            if (out_contig) *out_contig = mapped ? 0x4000ull - off : 0ull;
            return mapped ? static_cast<const MapSim*>(u)->cpu + off : 0ull;
        };
        auto run_all = [](uint32_t count, void (*body)(uint32_t, uint32_t, uint32_t, void*), void* body_u, void*) {
            body(0u, count, 0u, body_u);
        };
        std::memset(fastmem + kOldCpu, 0x31, 0x4000u);
        std::memset(fastmem + kNewCpu, 0x72, 0x4000u);
        for (int i = 0; i < 4; ++i) dsim.AdvanceFrame();
        frame += 4u;
        tc.SetFrame(frame);
        tc.ResetStaging();
        begin_cb();
        const gpu::CachedTexture* mov[2]{};
        uint64_t mov_key[2]{};
        for (int i = 0; i < 2; ++i) {
            mov[i] = tc.UploadFromTic(
                cb, kMovGpu[i], fastmem + kOldCpu + (kMovGpu[i] - kMovGpu[0]), kMovW, kMovH, 0x1Du, false, true, 2u, 0u,
                0u, nullptr, 1u, 1u, 1u, 0u, 0u, 0u, 0u, 0u, kMovBytes, true);
        }
        submit_cb();
        for (int i = 0; i < 2; ++i) {
            if (!mov[i] || !mov[i]->has_content_hash) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: moved texture %d has no content hash\n", i);
                ++errs;
                continue;
            }
            mov_key[i] = mov[i]->view_key;
        }
        // Frame +2 caches the old translation, then the memory moves under a pending check.
        dsim.AdvanceFrame();
        dsim.AdvanceFrame();
        frame += 2u;
        tc.SetFrame(frame);
        tc.MarkCpuDirtyEntries(1ull, moved_span_serial, &map, dirty_cb, &dsim, fastmem, nullptr,
                               moved_span, run_all, nullptr);
        for (int i = 0; i < 2; ++i) {
            if (const auto* e = tc.Find(kMovGpu[i], kMovW, kMovH, mov_key[i])) e->cpu_dirty_pending = 1u;
        }
        map.cpu = kNewCpu;
        dsim.AdvanceFrame();
        ++frame;
        tc.SetFrame(frame);
        tc.MarkCpuDirtyEntries(2ull, moved_span_serial, &map, dirty_cb, &dsim, fastmem, nullptr,
                               moved_span, run_all, nullptr);
        for (int i = 0; i < 2; ++i) {
            if (tc.Find(kMovGpu[i], kMovW, kMovH, mov_key[i]) != nullptr) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: texture %d was checked at its old address\n", i);
                ++errs;
            }
        }
    }

    // Compare views sharing a guest address with the corresponding levels
    // of an independent full-chain upload, including odd extents and tails.
    constexpr uint32_t w = 479, h = 261, levels = 7;
    static_assert((w >> 1) * (h >> 1) * 4 <= kRbSize);
    for (const uint32_t fmt : {0x1du, 0x08u, 0x21u}) {
        const uint32_t bpp = fmt == 0x1du ? 1u : 4u;
        const uint64_t va = 0x440000u;
        gpu::TegraMipLevelInfo mip[16]{};
        size_t stride = 0;
        gpu::ComputeTegraMipLayout(w, h, 1, 1, 1, bpp, 4, 1, 0, levels, false, mip, &stride);
        if (!stride || va + stride > mem_buf.size()) return 1;
        const uint8_t mask = fmt == 0x21u ? 0x77u : 0xffu; // Finite packed float components.
        for (size_t i = 0; i < stride; ++i) {
            fastmem[va + i] = uint8_t((i * 13u) ^ (i >> 9) ^ (i >> 15)) & mask;
        }
        auto upload = [&](uint32_t lo, uint32_t hi) {
            return tc.UploadFromTic(cb, va, fastmem + va, w, h, fmt,
                                    false, true, 4, 0, 0u, nullptr, 1, 1, 1, 2,
                                    levels - 1, lo, 0, hi, stride, bpp == 4);
        };
        tc.ResetStaging();
        begin_cb();
        const auto* full = upload(0, levels - 1);
        const auto* middle = upload(1, 4);
        const auto* tail = upload(levels - 1, levels - 1);
        submit_cb();
        if (!full || !full->image || !middle || !middle->image || !tail || !tail->image) {
            ++errs;
            continue;
        }
        for (const auto* view : {middle, tail}) {
            if (!tc.Ensure2dArrayView(view) || view->width != w || view->height != h ||
                view->guest_bytes != stride || !view->has_content_hash || view->content_hash != full->content_hash ||
                view->hash_bytes != full->hash_bytes || view->alloc_bytes >= full->alloc_bytes ||
                tc.Find(va, w, h, view->view_key) != view) {
                std::fprintf(stderr, "cpu-dirty-tex FAIL: mip view ownership, size or identity\n");
                ++errs;
            }
            const uint32_t first = view == middle ? 1u : levels - 1;
            const uint32_t count = view == middle ? 4u : 1u;
            for (uint32_t i = 0; i < count; ++i) {
                const auto& m = mip[first + i];
                std::vector<uint8_t> actual, reference, expected(size_t(m.width) * m.height * bpp);
                gpu::DeswizzleBlockLinearAligned(expected.data(), fastmem + va + m.src_offset,
                    m.blocks_w, m.blocks_h, bpp, m.bh_gobs, m.gobs_x, bpp == 4);
                readback_image(full->image, m.width, m.height, reference, first + i, bpp);
                readback_image(view->image, m.width, m.height, actual, i, bpp);
                if (actual != reference || actual != expected) {
                    std::fprintf(stderr, "cpu-dirty-tex FAIL: format 0x%x view mip %u\n", fmt, first + i);
                    ++errs;
                }
            }
        }
    }
    vk.DeviceWaitIdle(vk.device);
    if (rb_map) vk.UnmapMemory(vk.device, rb_mem);
    if (rb_buf) vk.DestroyBuffer(vk.device, rb_buf, nullptr);
    if (rb_mem) vk.FreeMemory(vk.device, rb_mem, nullptr);
    if (cp) vk.DestroyCommandPool(vk.device, cp, nullptr);
    tc.Shutdown();
    vk.Shutdown();

    if (errs == 0) {
        std::printf("cpu-dirty-tex PASS: small pitch R8, block-linear idle-frame invalidation, and false-dirty skip OK\n");
        return 0;
    }
    std::fprintf(stderr, "cpu-dirty-tex FAIL (%d errors)\n", errs);
    return 1;
}

} // namespace mariachii::replay
