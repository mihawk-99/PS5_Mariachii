// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/tegra_swizzle.h"
#include "gpu/vk_context.h"

#include <bit>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// The live render targets can fill 4,096 slots. Keep eight filter bits per
// slot for scans over that set and use the smaller filters for the other pools.
inline constexpr size_t kRtBloomWords = 512;

template <size_t Words>
inline void BloomInsert(uint64_t (&bloom)[Words], uint64_t va) {
    static_assert(std::has_single_bit(Words));
    constexpr uint32_t mask = Words * 64u - 1u;
    const uint32_t h1 = static_cast<uint32_t>((va >> 12) ^ (va >> 24)) & mask;
    const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 20) & mask;
    bloom[h1 >> 6] |= (1ull << (h1 & 63u));
    bloom[h2 >> 6] |= (1ull << (h2 & 63u));
}

template <size_t Words>
inline bool BloomMayContain(const uint64_t (&bloom)[Words], uint64_t va) {
    static_assert(std::has_single_bit(Words));
    constexpr uint32_t mask = Words * 64u - 1u;
    const uint32_t h1 = static_cast<uint32_t>((va >> 12) ^ (va >> 24)) & mask;
    if (((bloom[h1 >> 6] >> (h1 & 63u)) & 1ull) == 0ull) return false;
    const uint32_t h2 = static_cast<uint32_t>(((va >> 8) * 2654435761ull) >> 20) & mask;
    return ((bloom[h2 >> 6] >> (h2 & 63u)) & 1ull) != 0ull;
}

enum class SurfaceKind : uint8_t {
    Rt = 0,
    Depth = 1,
    Vol = 2,
};

enum class SurfaceViewVariant : uint8_t {
    Default = 0,
    Unorm = 1,
    E5B9G9R9 = 2,
    R32Uint = 3,
    Cube = 4,
    CubeArray = 5,
    DepthArray = 6,
    VolMip = 7,
    FormatAlias = 8,
};

struct SurfaceQuery {
    uint64_t gpu_va = 0;
    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t depth = 1;
    uint32_t tex_type = 1; // Tegra TIC texture_type: 1=2D, 2=3D, 3=Cube, 5=2DArray, 7=2DNoMip, 8=CubeArray
    uint32_t tic_fmt = 0;
    VkFormat want_vk_fmt = VK_FORMAT_UNDEFINED;
    bool srgb = false;
    bool for_storage = false;
    bool skip_vol = false;
    int8_t single_mip = -1; // >= 0 when TIC selects a single mip level (min_lod == max_lod)
    uint64_t exclude_depth_va = 0;
};

struct SurfaceMatch {
    bool matched = false;
    SurfaceKind kind = SurfaceKind::Rt;
    uint16_t slot = 0;
    uint16_t sub_layer = 0;
    uint8_t sub_mip = 0;
    SurfaceViewVariant view = SurfaceViewVariant::Default;
};

// Returns texel byte size for common color and depth/stencil Vulkan formats.
uint32_t SurfaceFormatBpp(VkFormat fmt);

// Exact Tegra Block-Linear byte footprint of a 2D / 2D-Array / 3D / Cube surface.
uint64_t ComputeBlockLinearSurfaceBytes(uint32_t width, uint32_t height, uint32_t depth,
                                        uint32_t array_layers, uint32_t mip_levels,
                                        uint32_t bpp, uint32_t bh_gobs = 16u, uint32_t bd_gobs = 1u,
                                        uint64_t layer_stride = 0ull);

// Dimension proximity score with Tegra Block-Linear GOB padding awareness:
//   0        = exact (surf_w == q_w && surf_h == q_h)
//   1..191   = GOB-padded match (e.g. Maxwell3D RT/Depth rounded to 64 B x 8..128 rows)
//   256+     = non-GOB mismatch (256 + |dw| + |dh|)
uint32_t GobPaddedDimScore(uint32_t surf_w, uint32_t surf_h, uint32_t q_w, uint32_t q_h, uint32_t bpp);

// True if `fmt` belongs to the Vulkan 32-bit uncompressed color format compatibility class
// (excludes compressed BC/ASTC, depth/stencil, undefined, and non-4-bpp formats).
bool Is32BitMutableColorFormat(VkFormat fmt);

// Format compatibility check across sRGB/UNORM, B10G11R11 <-> R32_UINT, B10G11R11 <-> E5B9G9R9,
// and mutable 32-bit uncompressed color format aliases.
bool SurfaceFmtCompatible(VkFormat slot_fmt, bool slot_is_srgb, VkFormat want_fmt,
                          uint32_t tic_fmt, bool for_storage,
                          bool has_r32_uint, bool has_e5b9g9r9,
                          bool has_mutable_4bpp = false);

// Unified VA-interval index across active rt_pool_, depth_pool_, and vol_pool_ surfaces.
// Built once per frame after surface allocation; 100% lock-free read-only for all parallel workers.
class ImageRegistry {
public:
    static constexpr uint16_t kFlagIsSrgb = 1u << 0;
    static constexpr uint16_t kFlagHasUnorm = 1u << 1;
    static constexpr uint16_t kFlagHasE5B9G9R9 = 1u << 2;
    static constexpr uint16_t kFlagHasR32Uint = 1u << 3;
    static constexpr uint16_t kFlagHasCube = 1u << 4;
    static constexpr uint16_t kFlagHasCubeArray = 1u << 5;
    static constexpr uint16_t kFlagHasDepthArray = 1u << 6;
    static constexpr uint16_t kFlagSupportsStorage = 1u << 7;
    static constexpr uint16_t kFlagHasMutable4Bpp = 1u << 8;

    struct Entry {
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t end_va = 0;
        uint64_t prefix_max_end = 0;
        uint64_t layer_stride = 0;
        uint64_t face_bytes = 0;
        uint64_t last_used_frame = 0;
        uint64_t last_render_frame = 0;
        uint32_t width = 0;
        uint32_t height = 0;
        uint32_t depth = 1;
        uint32_t array_layers = 1;
        uint32_t mip_levels = 1;
        uint32_t tex_type = 1;
        VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
        uint32_t mip_offsets[8]{};
        uint16_t slot = 0;
        uint16_t flags = 0;
        SurfaceKind kind = SurfaceKind::Rt;
        uint8_t mip_view_mask = 0;
    };

    void Clear();
    void Reserve(size_t n) { entries_.reserve(n); }

    void AddRt(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
               VkFormat vk_fmt, bool is_srgb, uint64_t last_used_frame,
               bool has_unorm, bool has_e5b9g9r9, bool has_r32_uint, bool supports_storage,
               uint64_t last_render_frame = UINT64_MAX, uint64_t cpu_va = 0ull);

    void AddDepth(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
                  uint32_t layers, uint32_t mip_levels, uint64_t layer_stride,
                  const uint32_t* mip_offsets, VkFormat vk_fmt, uint64_t last_used_frame,
                  bool has_array_view);

    void AddVol(uint16_t slot, uint64_t gpu_va, uint32_t width, uint32_t height,
                uint32_t depth, uint32_t array_layers, uint32_t mip_levels,
                uint32_t tex_type, uint64_t layer_stride, uint64_t face_bytes,
                VkFormat vk_fmt, uint64_t last_used_frame,
                bool has_cube_view, bool has_cube_array_view, uint8_t mip_view_mask,
                const uint32_t* mip_offsets = nullptr, uint64_t cpu_va = 0ull,
                bool is_4bpp_mutable = false);

    void Finalize();

    // Fast lock-free lookup (bloom filter + O(log N) interval search) for shader TIC/image resolution.
    SurfaceMatch Find(const SurfaceQuery& q) const;

    // Fallback lookup matching dual-mapped GMMU aliases by translated CPU VA (bloom-guarded).
    SurfaceMatch FindByCpuVa(uint64_t cpu_va, const SurfaceQuery& q) const;
    bool HasAnyCpuVa() const { return has_cpu_va_; }

    // Pure O(log N) interval overlap search without bloom pre-filter (for DMA / invalidation / tests).
    void FindOverlapping(uint64_t va_start, uint64_t va_end, std::vector<const Entry*>& out) const;

    // Lock-free O(log N) check whether any format-compatible 2D RT of matching dimensions lies within [va_start, va_end).
    bool HasOverlappingRt(uint64_t va_start, uint64_t va_end, uint32_t want_w, uint32_t want_h,
                          VkFormat want_fmt = VK_FORMAT_UNDEFINED, uint32_t tic_fmt = 0u) const;

    // Check whether a vol_pool_ entry at the same GPU VA matches a compute TIC descriptor
    // without allowing transient 2D RTs to alias 3D/cube/array volumes (or format-mismatched aliases).
    static inline bool VolSlotMatchesComputeTic(uint32_t vol_tex_type, uint32_t vol_w, uint32_t vol_h,
                                                uint32_t vol_d, uint32_t req_tex_type, uint32_t req_w,
                                                uint32_t req_h, uint32_t req_d,
                                                VkFormat vol_fmt = VK_FORMAT_UNDEFINED,
                                                VkFormat want_fmt = VK_FORMAT_UNDEFINED,
                                                uint32_t tic_fmt = 0u, bool for_storage = false,
                                                bool vol_is_4bpp_mutable = false) {
        const bool req_is_2d = (req_tex_type == 1u || req_tex_type == 7u);
        const bool vol_is_2d = (vol_tex_type == 1u || vol_tex_type == 7u);
        const bool req_is_3d = (req_tex_type == 2u);
        const bool vol_is_3d = (vol_tex_type == 2u);
        if (req_is_2d != vol_is_2d || req_is_3d != vol_is_3d) return false;
        if (vol_fmt != VK_FORMAT_UNDEFINED && want_fmt != VK_FORMAT_UNDEFINED) {
            const bool vol_is_srgb = (vol_fmt == VK_FORMAT_R8G8B8A8_SRGB ||
                                      vol_fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                                      vol_fmt == VK_FORMAT_A8B8G8R8_SRGB_PACK32 ||
                                      vol_fmt == VK_FORMAT_R8_SRGB ||
                                      vol_fmt == VK_FORMAT_R8G8_SRGB);
            if (!SurfaceFmtCompatible(vol_fmt, vol_is_srgb, want_fmt, tic_fmt, for_storage, false, false,
                                      !for_storage && vol_is_4bpp_mutable)) {
                return false;
            }
        }
        if (req_is_2d) return vol_w == req_w && vol_h == req_h;
        if (req_is_3d) return vol_w == req_w && vol_h == req_h && vol_d == req_d;
        if (vol_w != req_w || vol_h != req_h) return false;
        if (req_tex_type == 5u && vol_tex_type == 5u && req_d > 0u && vol_d > 0u && vol_d != req_d) return false;
        return true;
    }

    size_t Size() const { return entries_.size(); }
    const std::vector<Entry>& Entries() const { return entries_; }

private:
    std::vector<Entry> entries_;
    uint64_t va_bloom_[64]{};
    uint64_t cpu_va_bloom_[kRtBloomWords]{};
    uint64_t min_va_ = 0;
    uint64_t max_end_ = 0;
    bool has_cpu_va_ = false;
};

} // namespace mariachii::gpu
