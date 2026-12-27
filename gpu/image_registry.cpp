// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/image_registry.h"
#include "gpu/tegra_regs.h"

#include <algorithm>
#include <cstring>

namespace mariachii::gpu {

uint32_t SurfaceFormatBpp(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
        return 1u;
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT: case VK_FORMAT_R5G6B5_UNORM_PACK16: case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_D16_UNORM:
        return 2u;
    case VK_FORMAT_R16G16B16A16_UNORM: case VK_FORMAT_R16G16B16A16_SNORM: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_SFLOAT:
    case VK_FORMAT_R32G32_SFLOAT: case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_D32_SFLOAT_S8_UINT:
        return 8u;
    case VK_FORMAT_R32G32B32A32_SFLOAT: case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
        return 16u;
    default:
        return 4u;
    }
}

uint64_t ComputeBlockLinearSurfaceBytes(uint32_t width, uint32_t height, uint32_t depth,
                                        uint32_t array_layers, uint32_t mip_levels,
                                        uint32_t bpp, uint32_t bh_gobs, uint32_t bd_gobs,
                                        uint64_t layer_stride) {
    if (width == 0u || height == 0u || bpp == 0u) return 512ull;
    const uint32_t d = (depth > 0u) ? depth : 1u;
    const uint32_t layers = (array_layers > 0u) ? array_layers : 1u;
    const uint32_t mips = (mip_levels > 0u && mip_levels <= 16u) ? mip_levels : 1u;
    const uint32_t eff_bh = (bh_gobs > 0u) ? bh_gobs : 16u;
    const uint32_t eff_bd = (bd_gobs > 0u) ? bd_gobs : 1u;

    uint64_t one_layer = 0ull;
    for (uint32_t m = 0u; m < mips; ++m) {
        const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
        const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
        const uint32_t md = (d >> m) > 0u ? (d >> m) : 1u;
        uint32_t mbh = eff_bh;
        while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
        uint32_t mbd = eff_bd;
        while (mbd > 1u && md <= (mbd >> 1)) mbd >>= 1;
        const uint64_t gx = (static_cast<uint64_t>(mw) * bpp + 63ull) / 64ull;
        const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
        const uint64_t bz = (static_cast<uint64_t>(md) + mbd - 1ull) / mbd;
        one_layer += gx * by * bz * mbh * mbd * 512ull;
    }
    if (one_layer < 512ull) one_layer = 512ull;
    if (layers > 1u && layer_stride > 0ull) {
        const uint64_t strided = static_cast<uint64_t>(layers - 1u) * layer_stride +
                                 (one_layer > layer_stride ? one_layer : layer_stride);
        return strided;
    }
    return one_layer * layers;
}

uint32_t GobPaddedDimScore(uint32_t surf_w, uint32_t surf_h, uint32_t q_w, uint32_t q_h, uint32_t bpp) {
    if (surf_w == q_w && surf_h == q_h) return 0u;
    const uint32_t min_w = (surf_w < q_w) ? surf_w : q_w;
    const uint32_t max_w = (surf_w > q_w) ? surf_w : q_w;
    const uint32_t min_h = (surf_h < q_h) ? surf_h : q_h;
    const uint32_t max_h = (surf_h > q_h) ? surf_h : q_h;
    const uint32_t dw = max_w - min_w;
    const uint32_t dh = max_h - min_h;
    const uint32_t gob_w = (bpp > 0u && bpp <= 64u) ? (64u / bpp) : 16u;
    const uint32_t align1d = (bpp > 0u && bpp <= 256u) ? (256u / bpp) : 64u;
    // Check GOB width padding and GOB height padding independently: Maxwell3D RT width can be
    // 64-byte GOB-padded (e.g. 384 for 1-bpp R8_UINT) while height is viewport-clamped (333)
    // and the sampling TIC carries the block-aligned surface size (336x336).
    const uint32_t aw = (min_h == 1u && max_h == 1u) ? align1d : gob_w;
    const uint32_t pw = ((min_w + aw - 1u) / aw) * aw;
    const bool w_ok = (max_w <= pw);
    const bool h_ok = (dh == 0u) || (dh < 128u && (max_h & 7u) == 0u);
    if (w_ok && h_ok) {
        const uint32_t sc = 1u + dw + dh;
        return (sc < 255u) ? sc : 254u;
    }
    return 256u + dw + dh;
}

bool IsIntegerVkFormat(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT:
    case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16B16A16_UINT: case VK_FORMAT_R16G16B16A16_SINT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT:
    case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT:
    case VK_FORMAT_R32G32B32A32_UINT: case VK_FORMAT_R32G32B32A32_SINT:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
        return true;
    default:
        return false;
    }
}

bool Is32BitMutableColorFormat(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
    case VK_FORMAT_R8G8B8A8_UNORM: case VK_FORMAT_R8G8B8A8_SNORM:
    case VK_FORMAT_R8G8B8A8_USCALED: case VK_FORMAT_R8G8B8A8_SSCALED:
    case VK_FORMAT_R8G8B8A8_UINT: case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM: case VK_FORMAT_B8G8R8A8_SNORM:
    case VK_FORMAT_B8G8R8A8_USCALED: case VK_FORMAT_B8G8R8A8_SSCALED:
    case VK_FORMAT_B8G8R8A8_UINT: case VK_FORMAT_B8G8R8A8_SINT: case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_A8B8G8R8_UNORM_PACK32: case VK_FORMAT_A8B8G8R8_SNORM_PACK32:
    case VK_FORMAT_A8B8G8R8_USCALED_PACK32: case VK_FORMAT_A8B8G8R8_SSCALED_PACK32:
    case VK_FORMAT_A8B8G8R8_UINT_PACK32: case VK_FORMAT_A8B8G8R8_SINT_PACK32:
    case VK_FORMAT_A8B8G8R8_SRGB_PACK32:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32: case VK_FORMAT_A2R10G10B10_UINT_PACK32:
    case VK_FORMAT_A2B10G10R10_UNORM_PACK32: case VK_FORMAT_A2B10G10R10_SNORM_PACK32:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32: case VK_FORMAT_A2B10G10R10_SINT_PACK32:
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32: case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM:
    case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_SFLOAT:
        return true;
    default:
        return false;
    }
}

bool SurfaceFmtCompatible(VkFormat slot_fmt, bool slot_is_srgb, VkFormat want_fmt,
                          uint32_t tic_fmt, bool for_storage,
                          bool has_r32_uint, bool has_e5b9g9r9,
                          bool has_mutable_4bpp) {
    if (want_fmt == VK_FORMAT_R32_UINT && has_r32_uint && SurfaceFormatBpp(slot_fmt) == 4u) {
        return true;
    }
    if (has_mutable_4bpp && !for_storage && want_fmt != VK_FORMAT_UNDEFINED &&
        Is32BitMutableColorFormat(slot_fmt) && Is32BitMutableColorFormat(want_fmt)) {
        return true;
    }
    if (slot_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) {
        if (!for_storage && tic_fmt == 0x20u && has_e5b9g9r9) return true;
    }
    if (want_fmt == VK_FORMAT_UNDEFINED) return true;
    if (slot_fmt == want_fmt) return true;
    if (slot_is_srgb && tegra::SrgbToUnormAlias(slot_fmt) == want_fmt) return true;
    if (tegra::IsVkFormatSrgb(want_fmt) && tegra::SrgbToUnormAlias(want_fmt) == slot_fmt) return true;
    return false;
}

void ImageRegistry::Clear() {
    entries_.clear();
    std::memset(va_bloom_, 0, sizeof(va_bloom_));
    std::memset(cpu_va_bloom_, 0, sizeof(cpu_va_bloom_));
    min_va_ = 0;
    max_end_ = 0;
    has_cpu_va_ = false;
}

void ImageRegistry::AddRt(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
                          VkFormat vk_fmt, bool is_srgb, uint64_t last_used_frame,
                          bool has_unorm, bool has_e5b9g9r9, bool has_r32_uint, bool supports_storage,
                          uint64_t last_render_frame, uint64_t cpu_va) {
    if (gpu_va < 0x100000ull || width == 0u || height == 0u) return;
    Entry e{};
    e.gpu_va = gpu_va;
    e.cpu_va = cpu_va;
    const uint32_t bpp = SurfaceFormatBpp(vk_fmt);
    const uint64_t bytes = ComputeBlockLinearSurfaceBytes(width, height, 1u, 1u, 1u, bpp, 16u, 1u, 0ull);
    e.end_va = gpu_va + bytes;
    e.last_used_frame = last_used_frame;
    e.last_render_frame = (last_render_frame == UINT64_MAX) ? last_used_frame : last_render_frame;
    e.width = width;
    e.height = height;
    e.depth = 1u;
    e.array_layers = 1u;
    e.mip_levels = 1u;
    e.tex_type = 1u;
    e.vk_fmt = vk_fmt;
    e.slot = slot;
    e.kind = SurfaceKind::Rt;
    e.flags = (is_srgb ? kFlagIsSrgb : 0u) |
              (has_unorm ? kFlagHasUnorm : 0u) |
              (has_e5b9g9r9 ? kFlagHasE5B9G9R9 : 0u) |
              (has_r32_uint ? kFlagHasR32Uint : 0u) |
              (supports_storage ? kFlagSupportsStorage : 0u);
    entries_.push_back(e);
}

void ImageRegistry::AddDepth(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
                             uint32_t layers, uint32_t mip_levels, uint64_t layer_stride,
                             const uint32_t* mip_offsets, VkFormat vk_fmt, uint64_t last_used_frame,
                             bool has_array_view) {
    if (gpu_va < 0x100000ull || width == 0u || height == 0u) return;
    Entry e{};
    e.gpu_va = gpu_va;
    const uint32_t lyr = (layers > 0u) ? layers : 1u;
    const uint32_t mips = (mip_levels > 0u && mip_levels <= 8u) ? mip_levels : 1u;
    const uint32_t bpp = (vk_fmt == VK_FORMAT_D16_UNORM) ? 2u : 4u;
    const uint64_t bytes = ComputeBlockLinearSurfaceBytes(width, height, 1u, lyr, mips, bpp, 16u, 1u, layer_stride);
    e.end_va = gpu_va + bytes;
    e.layer_stride = layer_stride;
    e.last_used_frame = last_used_frame;
    e.width = width;
    e.height = height;
    e.depth = 1u;
    e.array_layers = lyr;
    e.mip_levels = mips;
    e.tex_type = (lyr > 1u) ? 5u : 1u;
    e.vk_fmt = vk_fmt;
    if (mip_offsets != nullptr) {
        for (uint32_t m = 0u; m < mips && m < 8u; ++m) e.mip_offsets[m] = mip_offsets[m];
    }
    e.slot = slot;
    e.kind = SurfaceKind::Depth;
    e.flags = has_array_view ? kFlagHasDepthArray : 0u;
    entries_.push_back(e);
}

void ImageRegistry::AddVol(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
                           uint32_t depth, uint32_t array_layers, uint32_t mip_levels,
                           uint32_t tex_type, uint64_t layer_stride, uint64_t face_bytes,
                           VkFormat vk_fmt, uint64_t last_used_frame,
                           bool has_cube_view, bool has_cube_array_view, uint8_t mip_view_mask,
                           const uint32_t* mip_offsets, uint64_t cpu_va, bool is_4bpp_mutable) {
    if (gpu_va < 0x100000ull || width == 0u || height == 0u) return;
    Entry e{};
    e.gpu_va = gpu_va;
    e.cpu_va = cpu_va;
    const uint32_t bpp = SurfaceFormatBpp(vk_fmt);
    const uint32_t d = (tex_type == 2u) ? ((depth > 0u) ? depth : 1u) : 1u;
    const uint32_t lyr = (array_layers > 0u) ? array_layers : 1u;
    const uint32_t mips = (mip_levels > 0u && mip_levels <= 16u) ? mip_levels : 1u;
    const uint32_t bd = (tex_type == 2u && d > 1u) ? ((d <= 8u) ? 8u : 16u) : 1u;
    uint64_t bytes = ComputeBlockLinearSurfaceBytes(width, height, d, lyr, mips, bpp, 16u, bd, layer_stride);
    if ((tex_type == 3u || tex_type == 8u) && layer_stride > 0ull) {
        const uint64_t fb = (face_bytes > 0ull) ? face_bytes : layer_stride;
        const uint64_t cb = static_cast<uint64_t>(lyr - 1u) * layer_stride + fb;
        if (cb > bytes) bytes = cb;
    }
    e.end_va = gpu_va + bytes;
    e.layer_stride = layer_stride;
    e.face_bytes = face_bytes;
    e.last_used_frame = last_used_frame;
    e.width = width;
    e.height = height;
    e.depth = (depth > 0u) ? depth : 1u;
    e.array_layers = lyr;
    e.mip_levels = mips;
    e.tex_type = tex_type;
    e.vk_fmt = vk_fmt;
    if (mips > 1u && tex_type != 2u) {
        const uint32_t nm = (mips < 8u) ? mips : 8u;
        if (mip_offsets != nullptr && mip_offsets[1] != 0u) {
            for (uint32_t m = 0u; m < nm; ++m) e.mip_offsets[m] = mip_offsets[m];
        } else {
            TegraMipLevelInfo mi[16]{};
            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp, 16u, 1u, 0u, nm, false, mi, nullptr);
            for (uint32_t m = 0u; m < nm; ++m) e.mip_offsets[m] = static_cast<uint32_t>(mi[m].src_offset);
        }
    }
    e.slot = slot;
    e.kind = SurfaceKind::Vol;
    e.flags = (has_cube_view ? kFlagHasCube : 0u) |
              (has_cube_array_view ? kFlagHasCubeArray : 0u) |
              (is_4bpp_mutable ? kFlagHasMutable4Bpp : 0u) |
              kFlagSupportsStorage;
    e.mip_view_mask = mip_view_mask;
    entries_.push_back(e);
}

void ImageRegistry::Finalize() {
    std::memset(va_bloom_, 0, sizeof(va_bloom_));
    std::memset(cpu_va_bloom_, 0, sizeof(cpu_va_bloom_));
    has_cpu_va_ = false;
    if (entries_.empty()) {
        min_va_ = 0;
        max_end_ = 0;
        return;
    }
    std::sort(entries_.begin(), entries_.end(), [](const Entry& a, const Entry& b) {
        if (a.gpu_va != b.gpu_va) return a.gpu_va < b.gpu_va;
        return static_cast<uint8_t>(a.kind) < static_cast<uint8_t>(b.kind);
    });
    min_va_ = entries_.front().gpu_va;
    uint64_t running_max = 0ull;
    for (auto& e : entries_) {
        if (e.end_va > running_max) running_max = e.end_va;
        e.prefix_max_end = running_max;
        BloomInsert(va_bloom_, e.gpu_va);
        if (e.cpu_va >= 0x100000ull) {
            BloomInsert(cpu_va_bloom_, e.cpu_va);
            has_cpu_va_ = true;
        }
        if (e.kind == SurfaceKind::Vol) {
            if (e.tex_type == 8u && e.array_layers == 12u) {
                BloomInsert(va_bloom_, e.gpu_va + 0x84000ull);
            }
            if (e.mip_levels > 1u && e.mip_view_mask != 0u) {
                for (uint32_t m = 1u; m < e.mip_levels && m < 8u; ++m) {
                    if (e.mip_offsets[m] != 0u && ((e.mip_view_mask >> m) & 1u) != 0u) {
                        BloomInsert(va_bloom_, e.gpu_va + e.mip_offsets[m]);
                    }
                }
            }
        }
    }
    max_end_ = running_max;
}

SurfaceMatch ImageRegistry::Find(const SurfaceQuery& q) const {
    SurfaceMatch out{};
    if (entries_.empty() || q.gpu_va < min_va_ || q.gpu_va >= max_end_) return out;
    if (!BloomMayContain(va_bloom_, q.gpu_va)) return out;

    // Binary search first entry with prefix_max_end > q.gpu_va (all earlier entries end <= q.gpu_va).
    size_t lo = 0u, hi = entries_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (entries_[mid].prefix_max_end <= q.gpu_va) lo = mid + 1u;
        else hi = mid;
    }

    int best_vol_primary = -1;
    bool best_vol_primary_fmt = false;
    uint64_t best_vol_primary_frame = 0ull;
    SurfaceViewVariant best_vol_primary_view = SurfaceViewVariant::Default;
    uint8_t best_vol_primary_mip = 0u;

    int best_rt = -1;
    uint32_t best_rt_score = UINT32_MAX;
    bool best_rt_fmt_ok = false;
    uint64_t best_rt_render_frame = 0ull;
    uint64_t best_rt_frame = 0ull;
    SurfaceViewVariant best_rt_view = SurfaceViewVariant::Default;

    int best_vol_fallback = -1;
    bool best_vol_fallback_fmt = false;
    uint64_t best_vol_fallback_frame = 0ull;
    SurfaceViewVariant best_vol_fallback_view = SurfaceViewVariant::Default;
    uint8_t best_vol_fallback_mip = 0u;

    int best_depth = -1;
    uint32_t best_depth_score = UINT32_MAX;
    uint64_t best_depth_frame = 0ull;
    SurfaceViewVariant best_depth_view = SurfaceViewVariant::Default;
    uint16_t best_depth_layer = 0u;

    for (size_t idx = lo; idx < entries_.size(); ++idx) {
        const auto& e = entries_[idx];
        if (e.gpu_va > q.gpu_va) break;
        if (e.end_va <= q.gpu_va) continue;

        if (e.kind == SurfaceKind::Vol) {
            if (q.for_storage || q.skip_vol) continue;
            if (e.gpu_va == q.gpu_va) {
                const bool q_is_2d = (q.tex_type == 1u || q.tex_type == 7u);
                const bool e_is_2d = (e.tex_type == 1u || e.tex_type == 7u);
                const bool e_is_cube = (e.tex_type == 3u || e.tex_type == 8u);
                // A padded render extent can cover several different cube
                // faces. A sampled cube descriptor gives the logical size.
                if (q.tex_type == 3u || q.tex_type == 8u) {
                    const auto flag = q.tex_type == 3u ? kFlagHasCube : kFlagHasCubeArray;
                    if (!(e.flags & flag) || (q.width && e.width != q.width) ||
                        (q.height && e.height != q.height)) continue;
                }
                if (e.tex_type == 2u && q.tex_type != 0u && q.tex_type != 2u) continue;
                if (e_is_cube && (q_is_2d || (q.tex_type == 5u && q.depth > e.array_layers))) continue;
                if (e.tex_type == 5u && ((q_is_2d && e.array_layers > 1u) || q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u ||
                                         (q.tex_type == 5u && q.depth > 1u && e.array_layers < q.depth))) continue;
                if (e_is_2d && (q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u)) continue;
                if (q.width > 0u && q.height > 0u &&
                    GobPaddedDimScore(e.width, e.height, q.width, q.height, SurfaceFormatBpp(e.vk_fmt)) >= 256u) {
                    continue;
                }
                SurfaceViewVariant vv = SurfaceViewVariant::Default;
                uint8_t vm = 0u;
                if (q.tex_type == 8u && (e.flags & kFlagHasCubeArray) != 0u) {
                    vv = SurfaceViewVariant::CubeArray;
                } else if (q.tex_type == 3u && (e.flags & kFlagHasCube) != 0u) {
                    vv = SurfaceViewVariant::Cube;
                } else if (e_is_2d && e.mip_levels > 1u && q.single_mip >= 0 &&
                           static_cast<uint32_t>(q.single_mip) < e.mip_levels &&
                           static_cast<uint32_t>(q.single_mip) < 8u &&
                           ((e.mip_view_mask >> q.single_mip) & 1u) != 0u) {
                    vv = SurfaceViewVariant::VolMip;
                    vm = static_cast<uint8_t>(q.single_mip);
                }
                // Never allow compressed TICs (non-zero tic_fmt whose TicFormatToRtVk is UNDEFINED)
                // to falsely alias an uncompressed 2D volume slot.
                if (e_is_2d && q.want_vk_fmt == VK_FORMAT_UNDEFINED && q.tic_fmt != 0u) {
                    continue;
                }
                const bool has_mut4 = (e.flags & kFlagHasMutable4Bpp) != 0u;
                const bool vfmt_ok = SurfaceFmtCompatible(e.vk_fmt, (e.flags & kFlagIsSrgb) != 0u,
                                                          q.want_vk_fmt, q.tic_fmt, false,
                                                          (e.flags & kFlagHasR32Uint) != 0u,
                                                          (e.flags & kFlagHasE5B9G9R9) != 0u,
                                                          has_mut4);
                if (e_is_2d && !vfmt_ok && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                    (IsIntegerVkFormat(e.vk_fmt) != IsIntegerVkFormat(q.want_vk_fmt) ||
                     SurfaceFormatBpp(e.vk_fmt) != SurfaceFormatBpp(q.want_vk_fmt))) {
                    continue;
                }
                if (vv == SurfaceViewVariant::Default && has_mut4 &&
                    q.want_vk_fmt != VK_FORMAT_UNDEFINED && q.want_vk_fmt != e.vk_fmt &&
                    Is32BitMutableColorFormat(e.vk_fmt) && Is32BitMutableColorFormat(q.want_vk_fmt)) {
                    vv = SurfaceViewVariant::FormatAlias;
                }
                if (!e_is_2d || (e.width == q.width && e.height == q.height)) {
                    const bool better = (best_vol_primary < 0) ||
                                        (vfmt_ok && !best_vol_primary_fmt) ||
                                        (vfmt_ok == best_vol_primary_fmt && e.last_used_frame > best_vol_primary_frame);
                    if (better) {
                        best_vol_primary = static_cast<int>(e.slot);
                        best_vol_primary_fmt = vfmt_ok;
                        best_vol_primary_frame = e.last_used_frame;
                        best_vol_primary_view = vv;
                        best_vol_primary_mip = vm;
                    }
                } else {
                    const bool better = (best_vol_fallback < 0) ||
                                        (vfmt_ok && !best_vol_fallback_fmt) ||
                                        (vfmt_ok == best_vol_fallback_fmt && e.last_used_frame > best_vol_fallback_frame);
                    if (better) {
                        best_vol_fallback = static_cast<int>(e.slot);
                        best_vol_fallback_fmt = vfmt_ok;
                        best_vol_fallback_frame = e.last_used_frame;
                        best_vol_fallback_view = vv;
                        best_vol_fallback_mip = vm;
                    }
                }
            } else if (e.mip_levels > 1u && e.mip_view_mask != 0u && e.tex_type != 2u &&
                       ((e.tex_type == 1u || e.tex_type == 7u) ? (q.tex_type == 1u || q.tex_type == 7u) : (q.tex_type == 5u))) {
                const uint64_t rel = q.gpu_va - e.gpu_va;
                const bool e_sub_is_2d = (e.tex_type == 1u || e.tex_type == 7u);
                if (e_sub_is_2d && q.want_vk_fmt == VK_FORMAT_UNDEFINED && q.tic_fmt != 0u) {
                    continue;
                }
                const bool has_mut4 = (e.flags & kFlagHasMutable4Bpp) != 0u;
                const bool vfmt_ok = SurfaceFmtCompatible(e.vk_fmt, (e.flags & kFlagIsSrgb) != 0u,
                                                          q.want_vk_fmt, q.tic_fmt, false,
                                                          (e.flags & kFlagHasR32Uint) != 0u,
                                                          (e.flags & kFlagHasE5B9G9R9) != 0u,
                                                          has_mut4);
                if (e_sub_is_2d && !vfmt_ok && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                    (IsIntegerVkFormat(e.vk_fmt) != IsIntegerVkFormat(q.want_vk_fmt) ||
                     SurfaceFormatBpp(e.vk_fmt) != SurfaceFormatBpp(q.want_vk_fmt))) {
                    continue;
                }
                for (uint32_t m = 1u; m < e.mip_levels && m < 8u; ++m) {
                    if (e.mip_offsets[m] == rel && ((e.mip_view_mask >> m) & 1u) != 0u) {
                        const uint32_t mw = (e.width >> m) > 0u ? (e.width >> m) : 1u;
                        const uint32_t mh = (e.height >> m) > 0u ? (e.height >> m) : 1u;
                        if (GobPaddedDimScore(mw, mh, q.width, q.height, SurfaceFormatBpp(e.vk_fmt)) < 256u) {
                            const bool better = (best_vol_fallback < 0) ||
                                                (vfmt_ok && !best_vol_fallback_fmt) ||
                                                (vfmt_ok == best_vol_fallback_fmt && e.last_used_frame > best_vol_fallback_frame);
                            if (better) {
                                best_vol_fallback = static_cast<int>(e.slot);
                                best_vol_fallback_fmt = vfmt_ok;
                                best_vol_fallback_frame = e.last_used_frame;
                                best_vol_fallback_view = SurfaceViewVariant::VolMip;
                                best_vol_fallback_mip = static_cast<uint8_t>(m);
                            }
                            break;
                        }
                    }
                }
            }
        } else if (e.kind == SurfaceKind::Rt) {
            if (e.gpu_va != q.gpu_va) continue;
            if (q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u) continue;
            if (q.for_storage && (e.flags & kFlagSupportsStorage) == 0u) continue;
            const bool is_srgb = (e.flags & kFlagIsSrgb) != 0u;
            const bool has_r32 = (e.flags & kFlagHasR32Uint) != 0u;
            const bool has_e5 = (e.flags & kFlagHasE5B9G9R9) != 0u;
            const bool fmt_ok = SurfaceFmtCompatible(e.vk_fmt, is_srgb, q.want_vk_fmt, q.tic_fmt,
                                                     q.for_storage, has_r32, has_e5);
            const uint32_t bpp = SurfaceFormatBpp(e.vk_fmt);
            uint32_t score = (q.width > 0u && q.height > 0u)
                                 ? GobPaddedDimScore(e.width, e.height, q.width, q.height, bpp)
                                 : 0u;
            if (score >= 256u && !q.for_storage && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                q.width > 0u && q.height > 0u && fmt_ok) {
                // Shader-based MSAA resolve TICs sample a logical-sized RT at its physical MSAA
                // footprint (2x1, 2x2, or 4x2). Require an explicit uncompressed RT format
                // (never block-compressed BC/ASTC where want_vk_fmt == VK_FORMAT_UNDEFINED) and
                // tight height padding (<= 16 px) so GPU-baked BC RTs never falsely match.
                constexpr uint8_t kMsaaShifts[3][2] = {{1u, 1u}, {1u, 0u}, {2u, 1u}};
                for (const auto& sh : kMsaaShifts) {
                    if ((q.width & ((1u << sh[0]) - 1u)) != 0u ||
                        (q.height & ((1u << sh[1]) - 1u)) != 0u) continue;
                    const uint32_t lw = q.width >> sh[0];
                    const uint32_t lh = q.height >> sh[1];
                    if (lw == 0u || lh == 0u) continue;
                    const uint32_t dh = (e.height > lh) ? (e.height - lh) : (lh - e.height);
                    if (dh > 16u) continue;
                    const uint32_t ms = GobPaddedDimScore(e.width, e.height, lw, lh, bpp);
                    if (ms < 128u) {
                        score = ms + 128u;
                        break;
                    }
                }
            }
            if (score >= 256u) continue;
            if (q.for_storage) {
                if (!fmt_ok) continue;
                if (score != 0u && (e.width < q.width || e.height < q.height)) continue;
            } else if (!fmt_ok && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                       (IsIntegerVkFormat(e.vk_fmt) != IsIntegerVkFormat(q.want_vk_fmt) ||
                        bpp != SurfaceFormatBpp(q.want_vk_fmt) ||
                        (q.tex_type == 5u && q.depth >= 2u))) {
                continue;
            }
            const bool better = (best_rt < 0) ||
                                (fmt_ok && !best_rt_fmt_ok) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame > best_rt_render_frame) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame == best_rt_render_frame && score < best_rt_score) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame == best_rt_render_frame && score == best_rt_score && e.last_used_frame > best_rt_frame);
            if (better) {
                best_rt = static_cast<int>(e.slot);
                best_rt_score = score;
                best_rt_fmt_ok = fmt_ok;
                best_rt_render_frame = e.last_render_frame;
                best_rt_frame = e.last_used_frame;
                if (q.want_vk_fmt == VK_FORMAT_R32_UINT && has_r32 && bpp == 4u) {
                    best_rt_view = SurfaceViewVariant::R32Uint;
                } else if (!q.for_storage && q.tic_fmt == 0x20u &&
                           e.vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && has_e5) {
                    best_rt_view = SurfaceViewVariant::E5B9G9R9;
                } else if (is_srgb && (q.for_storage || !q.srgb) && (e.flags & kFlagHasUnorm) != 0u) {
                    best_rt_view = SurfaceViewVariant::Unorm;
                } else {
                    best_rt_view = SurfaceViewVariant::Default;
                }
            }
        } else if (e.kind == SurfaceKind::Depth) {
            if (q.for_storage) continue;
            if (q.exclude_depth_va != 0ull && e.gpu_va == q.exclude_depth_va) continue;
            if (e.gpu_va != q.gpu_va) continue;
            const uint16_t sub_lyr = 0u;
            const uint32_t bpp = (e.vk_fmt == VK_FORMAT_D16_UNORM) ? 2u : 4u;
            const uint32_t score = GobPaddedDimScore(e.width, e.height, q.width, q.height, bpp);
            const bool cur_compat = (score < 256u);
            const bool best_compat = (best_depth >= 0 && best_depth_score < 256u);
            const bool better_depth =
                (best_depth < 0) ||
                (cur_compat && !best_compat) ||
                (cur_compat && best_compat && e.last_used_frame > best_depth_frame) ||
                (cur_compat && best_compat && e.last_used_frame == best_depth_frame && score < best_depth_score) ||
                (!cur_compat && !best_compat && (score < best_depth_score ||
                 (score == best_depth_score && e.last_used_frame > best_depth_frame)));
            if (better_depth) {
                best_depth = static_cast<int>(e.slot);
                best_depth_score = score;
                best_depth_frame = e.last_used_frame;
                best_depth_layer = sub_lyr;
                best_depth_view = (q.tex_type == 5u && (e.flags & kFlagHasDepthArray) != 0u)
                                      ? SurfaceViewVariant::DepthArray
                                      : SurfaceViewVariant::Default;
            }
        }
    }

    const bool want_depth_tic = tegra::IsDepthStencilTicFormat(q.tic_fmt);
    // Priority order matches Switch 2 surface hierarchy:
    // 1. Depth-stencil TIC format (0x29..0x3E) with live Depth -> 2. Primary Vol -> 3. Rt -> 4. Fallback Vol -> 5. Depth
    if (best_depth >= 0 && want_depth_tic && best_depth_frame >= best_rt_render_frame) {
        out.matched = true;
        out.kind = SurfaceKind::Depth;
        out.slot = static_cast<uint16_t>(best_depth);
        out.sub_layer = best_depth_layer;
        out.view = best_depth_view;
        return out;
    }
    // If a format-incompatible Vol aliases the exact VA of a format-compatible Rt, prefer the Rt.
    if (best_vol_primary >= 0 && (best_vol_primary_fmt || best_rt < 0 || !best_rt_fmt_ok)) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_primary);
        out.view = best_vol_primary_view;
        out.sub_mip = best_vol_primary_mip;
        return out;
    }
    // If a Depth slot was written/used on a newer frame than the RT was ever rendered
    // (including an unrendered placeholder RT with last_render_frame == 0), prefer Depth
    // so stale/empty RT allocations cannot shadow live depth copies aliased at the same VA.
    if (best_rt >= 0 && (best_depth < 0 || best_depth_frame <= best_rt_render_frame)) {
        out.matched = true;
        out.kind = SurfaceKind::Rt;
        out.slot = static_cast<uint16_t>(best_rt);
        out.view = best_rt_view;
        return out;
    }
    if (best_depth >= 0 && best_rt >= 0 && best_depth_frame > best_rt_render_frame) {
        out.matched = true;
        out.kind = SurfaceKind::Depth;
        out.slot = static_cast<uint16_t>(best_depth);
        out.sub_layer = best_depth_layer;
        out.view = best_depth_view;
        return out;
    }
    if (best_vol_primary >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_primary);
        out.view = best_vol_primary_view;
        out.sub_mip = best_vol_primary_mip;
        return out;
    }
    if (best_vol_fallback >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_fallback);
        out.view = best_vol_fallback_view;
        out.sub_mip = best_vol_fallback_mip;
        return out;
    }
    if (best_depth >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Depth;
        out.slot = static_cast<uint16_t>(best_depth);
        out.sub_layer = best_depth_layer;
        out.view = best_depth_view;
        return out;
    }
    return out;
}

SurfaceMatch ImageRegistry::FindByCpuVa(uint64_t cpu_va, const SurfaceQuery& q) const {
    SurfaceMatch out{};
    if (entries_.empty() || cpu_va < 0x100000ull || !BloomMayContain(cpu_va_bloom_, cpu_va)) return out;

    int best_vol_primary = -1;
    bool best_vol_primary_fmt = false;
    uint64_t best_vol_primary_frame = 0ull;
    SurfaceViewVariant best_vol_primary_view = SurfaceViewVariant::Default;
    uint8_t best_vol_primary_mip = 0u;

    int best_rt = -1;
    uint32_t best_rt_score = UINT32_MAX;
    bool best_rt_fmt_ok = false;
    uint64_t best_rt_render_frame = 0ull;
    uint64_t best_rt_frame = 0ull;
    SurfaceViewVariant best_rt_view = SurfaceViewVariant::Default;

    int best_vol_fallback = -1;
    bool best_vol_fallback_fmt = false;
    uint64_t best_vol_fallback_frame = 0ull;
    SurfaceViewVariant best_vol_fallback_view = SurfaceViewVariant::Default;
    uint8_t best_vol_fallback_mip = 0u;

    for (const auto& e : entries_) {
        if (e.cpu_va != cpu_va) continue;
        if (e.kind == SurfaceKind::Vol) {
            if (q.for_storage || q.skip_vol) continue;
            const bool q_is_2d = (q.tex_type == 1u || q.tex_type == 7u);
            const bool e_is_2d = (e.tex_type == 1u || e.tex_type == 7u);
            const bool e_is_cube = (e.tex_type == 3u || e.tex_type == 8u);
            if (q.tex_type == 3u || q.tex_type == 8u) {
                const auto flag = q.tex_type == 3u ? kFlagHasCube : kFlagHasCubeArray;
                if (!(e.flags & flag) || (q.width && e.width != q.width) ||
                    (q.height && e.height != q.height)) continue;
            }
            if (e.tex_type == 2u && q.tex_type != 0u && q.tex_type != 2u) continue;
            if (e_is_cube && (q_is_2d || (q.tex_type == 5u && q.depth > e.array_layers))) continue;
            if (e.tex_type == 5u && ((q_is_2d && e.array_layers > 1u) || q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u ||
                                     (q.tex_type == 5u && q.depth > 1u && e.array_layers < q.depth))) continue;
            if (e_is_2d && (q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u)) continue;
            if (q.width > 0u && q.height > 0u &&
                GobPaddedDimScore(e.width, e.height, q.width, q.height, SurfaceFormatBpp(e.vk_fmt)) >= 256u) {
                continue;
            }
            SurfaceViewVariant vv = SurfaceViewVariant::Default;
            uint8_t vm = 0u;
            if (q.tex_type == 8u && (e.flags & kFlagHasCubeArray) != 0u) {
                vv = SurfaceViewVariant::CubeArray;
            } else if (q.tex_type == 3u && (e.flags & kFlagHasCube) != 0u) {
                vv = SurfaceViewVariant::Cube;
            } else if (e_is_2d && e.mip_levels > 1u && q.single_mip >= 0 &&
                       static_cast<uint32_t>(q.single_mip) < e.mip_levels &&
                       static_cast<uint32_t>(q.single_mip) < 8u &&
                       ((e.mip_view_mask >> q.single_mip) & 1u) != 0u) {
                vv = SurfaceViewVariant::VolMip;
                vm = static_cast<uint8_t>(q.single_mip);
            }
            if (e_is_2d && q.want_vk_fmt == VK_FORMAT_UNDEFINED && q.tic_fmt != 0u) {
                continue;
            }
            const bool has_mut4 = (e.flags & kFlagHasMutable4Bpp) != 0u;
            const bool vfmt_ok = SurfaceFmtCompatible(e.vk_fmt, (e.flags & kFlagIsSrgb) != 0u,
                                                      q.want_vk_fmt, q.tic_fmt, false,
                                                      (e.flags & kFlagHasR32Uint) != 0u,
                                                      (e.flags & kFlagHasE5B9G9R9) != 0u,
                                                      has_mut4);
            if (e_is_2d && !vfmt_ok && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                (IsIntegerVkFormat(e.vk_fmt) != IsIntegerVkFormat(q.want_vk_fmt) ||
                 SurfaceFormatBpp(e.vk_fmt) != SurfaceFormatBpp(q.want_vk_fmt))) {
                continue;
            }
            if (vv == SurfaceViewVariant::Default && has_mut4 &&
                q.want_vk_fmt != VK_FORMAT_UNDEFINED && q.want_vk_fmt != e.vk_fmt &&
                Is32BitMutableColorFormat(e.vk_fmt) && Is32BitMutableColorFormat(q.want_vk_fmt)) {
                vv = SurfaceViewVariant::FormatAlias;
            }
            if (!e_is_2d || (e.width == q.width && e.height == q.height)) {
                const bool better = (best_vol_primary < 0) ||
                                    (vfmt_ok && !best_vol_primary_fmt) ||
                                    (vfmt_ok == best_vol_primary_fmt && e.last_used_frame > best_vol_primary_frame);
                if (better) {
                    best_vol_primary = static_cast<int>(e.slot);
                    best_vol_primary_fmt = vfmt_ok;
                    best_vol_primary_frame = e.last_used_frame;
                    best_vol_primary_view = vv;
                    best_vol_primary_mip = vm;
                }
            } else {
                const bool better = (best_vol_fallback < 0) ||
                                    (vfmt_ok && !best_vol_fallback_fmt) ||
                                    (vfmt_ok == best_vol_fallback_fmt && e.last_used_frame > best_vol_fallback_frame);
                if (better) {
                    best_vol_fallback = static_cast<int>(e.slot);
                    best_vol_fallback_fmt = vfmt_ok;
                    best_vol_fallback_frame = e.last_used_frame;
                    best_vol_fallback_view = vv;
                    best_vol_fallback_mip = vm;
                }
            }
        } else if (e.kind == SurfaceKind::Rt) {
            if (q.tex_type == 2u || q.tex_type == 3u || q.tex_type == 8u) continue;
            if (q.for_storage && (e.flags & kFlagSupportsStorage) == 0u) continue;
            const bool is_srgb = (e.flags & kFlagIsSrgb) != 0u;
            const bool has_r32 = (e.flags & kFlagHasR32Uint) != 0u;
            const bool has_e5 = (e.flags & kFlagHasE5B9G9R9) != 0u;
            const bool fmt_ok = SurfaceFmtCompatible(e.vk_fmt, is_srgb, q.want_vk_fmt, q.tic_fmt,
                                                     q.for_storage, has_r32, has_e5);
            const uint32_t bpp = SurfaceFormatBpp(e.vk_fmt);
            uint32_t score = (q.width > 0u && q.height > 0u)
                                 ? GobPaddedDimScore(e.width, e.height, q.width, q.height, bpp)
                                 : 0u;
            if (score >= 256u && !q.for_storage && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                q.width > 0u && q.height > 0u && fmt_ok) {
                // Shader-based MSAA resolve TICs sample a logical-sized RT at its physical MSAA
                // footprint (2x1, 2x2, or 4x2). Require an explicit uncompressed RT format
                // (never block-compressed BC/ASTC where want_vk_fmt == VK_FORMAT_UNDEFINED) and
                // tight height padding (<= 16 px) so GPU-baked BC RTs never falsely match.
                constexpr uint8_t kMsaaShifts[3][2] = {{1u, 1u}, {1u, 0u}, {2u, 1u}};
                for (const auto& sh : kMsaaShifts) {
                    if ((q.width & ((1u << sh[0]) - 1u)) != 0u ||
                        (q.height & ((1u << sh[1]) - 1u)) != 0u) continue;
                    const uint32_t lw = q.width >> sh[0];
                    const uint32_t lh = q.height >> sh[1];
                    if (lw == 0u || lh == 0u) continue;
                    const uint32_t dh = (e.height > lh) ? (e.height - lh) : (lh - e.height);
                    if (dh > 16u) continue;
                    const uint32_t ms = GobPaddedDimScore(e.width, e.height, lw, lh, bpp);
                    if (ms < 128u) {
                        score = ms + 128u;
                        break;
                    }
                }
            }
            if (score >= 256u) continue;
            if (q.for_storage) {
                if (!fmt_ok) continue;
                if (score != 0u && (e.width < q.width || e.height < q.height)) continue;
            } else if (!fmt_ok && q.want_vk_fmt != VK_FORMAT_UNDEFINED &&
                       (IsIntegerVkFormat(e.vk_fmt) != IsIntegerVkFormat(q.want_vk_fmt) ||
                        bpp != SurfaceFormatBpp(q.want_vk_fmt) ||
                        (q.tex_type == 5u && q.depth >= 2u))) {
                continue;
            }
            const bool better = (best_rt < 0) ||
                                (fmt_ok && !best_rt_fmt_ok) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame > best_rt_render_frame) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame == best_rt_render_frame && score < best_rt_score) ||
                                (fmt_ok == best_rt_fmt_ok && e.last_render_frame == best_rt_render_frame && score == best_rt_score && e.last_used_frame > best_rt_frame);
            if (better) {
                best_rt = static_cast<int>(e.slot);
                best_rt_score = score;
                best_rt_fmt_ok = fmt_ok;
                best_rt_render_frame = e.last_render_frame;
                best_rt_frame = e.last_used_frame;
                if (q.want_vk_fmt == VK_FORMAT_R32_UINT && has_r32 && bpp == 4u) {
                    best_rt_view = SurfaceViewVariant::R32Uint;
                } else if (!q.for_storage && q.tic_fmt == 0x20u &&
                           e.vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 && has_e5) {
                    best_rt_view = SurfaceViewVariant::E5B9G9R9;
                } else if (is_srgb && (q.for_storage || !q.srgb) && (e.flags & kFlagHasUnorm) != 0u) {
                    best_rt_view = SurfaceViewVariant::Unorm;
                } else {
                    best_rt_view = SurfaceViewVariant::Default;
                }
            }
        }
    }

    if (best_vol_primary >= 0 && (best_vol_primary_fmt || best_rt < 0 || !best_rt_fmt_ok)) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_primary);
        out.view = best_vol_primary_view;
        out.sub_mip = best_vol_primary_mip;
        return out;
    }
    if (best_rt >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Rt;
        out.slot = static_cast<uint16_t>(best_rt);
        out.view = best_rt_view;
        return out;
    }
    if (best_vol_primary >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_primary);
        out.view = best_vol_primary_view;
        out.sub_mip = best_vol_primary_mip;
        return out;
    }
    if (best_vol_fallback >= 0) {
        out.matched = true;
        out.kind = SurfaceKind::Vol;
        out.slot = static_cast<uint16_t>(best_vol_fallback);
        out.view = best_vol_fallback_view;
        out.sub_mip = best_vol_fallback_mip;
        return out;
    }
    return out;
}

void ImageRegistry::FindOverlapping(uint64_t va_start, uint64_t va_end,
                                    std::vector<const Entry*>& out) const {
    out.clear();
    if (entries_.empty() || va_end <= min_va_ || va_start >= max_end_) return;
    size_t lo = 0u, hi = entries_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (entries_[mid].prefix_max_end <= va_start) lo = mid + 1u;
        else hi = mid;
    }
    for (size_t idx = lo; idx < entries_.size(); ++idx) {
        const auto& e = entries_[idx];
        if (e.gpu_va >= va_end) break;
        if (e.end_va > va_start) out.push_back(&e);
    }
}

bool ImageRegistry::HasOverlappingRt(uint64_t va_start, uint64_t va_end,
                                     uint32_t want_w, uint32_t want_h,
                                     VkFormat want_fmt, uint32_t tic_fmt) const {
    if (entries_.empty() || va_end <= min_va_ || va_start >= max_end_) return false;
    size_t lo = 0u, hi = entries_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (entries_[mid].prefix_max_end <= va_start) lo = mid + 1u;
        else hi = mid;
    }
    for (size_t idx = lo; idx < entries_.size(); ++idx) {
        const auto& e = entries_[idx];
        if (e.gpu_va >= va_end) break;
        if (e.kind == SurfaceKind::Rt && e.end_va > va_start &&
            (want_w == 0u || e.width == want_w) && (want_h == 0u || e.height == want_h) &&
            (want_fmt == VK_FORMAT_UNDEFINED ||
             SurfaceFmtCompatible(e.vk_fmt, (e.flags & kFlagIsSrgb) != 0u, want_fmt, tic_fmt, false,
                                  (e.flags & kFlagHasR32Uint) != 0u, (e.flags & kFlagHasE5B9G9R9) != 0u))) {
            return true;
        }
    }
    return false;
}

} // namespace mariachii::gpu
