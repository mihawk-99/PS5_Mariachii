// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/texture_cache.h"
#include "memory/scene_residency.h"
#include "gpu/astc_gpu_shaders.h"
#include "gpu/astc_tiles.h"
#include "gpu/mframe.h"
#include "gpu/parallel_recorder.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/memory.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <span>
#include <sys/mman.h>

namespace Tegra::Texture::ASTC {
void Decompress(std::span<const uint8_t> data, uint32_t width, uint32_t height, uint32_t depth,
                uint32_t block_width, uint32_t block_height, std::span<uint8_t> output);
}

namespace mariachii::gpu {

namespace {

// Fast Waveren-style 4x4 RGBA8 -> BC3 (DXT5) block compressor:
// Cuts ASTC decompressed VRAM & GPU texture bandwidth by 4.0x while preserving full RGB + 8-bit alpha.
void EncodeRgba8ToBc3(const uint8_t* rgba, uint32_t width, uint32_t height, uint8_t* dst_bc3) {
    const uint32_t bw = (width + 3u) >> 2;
    const uint32_t bh = (height + 3u) >> 2;
    // Maps linear 0..7 (0=min .. 7=max) to BC3 alpha selector (0=a0(max), 1=a1(min), 2..7 = 6/7..1/7)
    static constexpr uint8_t kAlphaSel[8] = {1, 7, 6, 5, 4, 3, 2, 0};
    // Maps linear 0..3 (0=min .. 3=max) to BC1 color selector (0=c0(max), 1=c1(min), 2=2/3, 3=1/3)
    static constexpr uint8_t kColorSel[4] = {1, 3, 2, 0};

    uint8_t* out = dst_bc3;
    for (uint32_t by = 0; by < bh; ++by) {
        const uint32_t py0 = by << 2;
        for (uint32_t bx = 0; bx < bw; ++bx) {
            const uint32_t px0 = bx << 2;
            uint8_t blk[16][4];
            uint8_t min_r = 255, min_g = 255, min_b = 255, min_a = 255;
            uint8_t max_r = 0, max_g = 0, max_b = 0, max_a = 0;
            for (uint32_t y = 0; y < 4u; ++y) {
                const uint32_t sy = (py0 + y < height) ? (py0 + y) : (height - 1u);
                const uint8_t* row = rgba + static_cast<size_t>(sy) * width * 4u;
                for (uint32_t x = 0; x < 4u; ++x) {
                    const uint32_t sx = (px0 + x < width) ? (px0 + x) : (width - 1u);
                    const uint8_t* p = row + sx * 4u;
                    const uint32_t idx = y * 4u + x;
                    const uint8_t r = p[0], g = p[1], b = p[2], a = p[3];
                    blk[idx][0] = r; blk[idx][1] = g; blk[idx][2] = b; blk[idx][3] = a;
                    if (r < min_r) min_r = r;
                    if (r > max_r) max_r = r;
                    if (g < min_g) min_g = g;
                    if (g > max_g) max_g = g;
                    if (b < min_b) min_b = b;
                    if (b > max_b) max_b = b;
                    if (a < min_a) min_a = a;
                    if (a > max_a) max_a = a;
                }
            }

            // 1. Alpha block (8 bytes): a0 = max_a, a1 = min_a
            out[0] = max_a;
            out[1] = min_a;
            uint64_t a_bits = 0;
            if (max_a > min_a) {
                const uint32_t span = max_a - min_a;
                const uint32_t half = span >> 1;
                for (uint32_t i = 0; i < 16u; ++i) {
                    uint32_t q = (static_cast<uint32_t>(blk[i][3] - min_a) * 7u + half) / span;
                    if (q > 7u) q = 7u;
                    a_bits |= static_cast<uint64_t>(kAlphaSel[q]) << (i * 3u);
                }
            }
            for (uint32_t k = 0; k < 6u; ++k) {
                out[2u + k] = static_cast<uint8_t>((a_bits >> (k * 8u)) & 0xFFu);
            }

            // 2. Color block (8 bytes): Waveren 1/16th inset bounding box
            const uint8_t ir = static_cast<uint8_t>((max_r - min_r) >> 4);
            const uint8_t ig = static_cast<uint8_t>((max_g - min_g) >> 4);
            const uint8_t ib = static_cast<uint8_t>((max_b - min_b) >> 4);
            const uint8_t hi_r = static_cast<uint8_t>(max_r - ir);
            const uint8_t hi_g = static_cast<uint8_t>(max_g - ig);
            const uint8_t hi_b = static_cast<uint8_t>(max_b - ib);
            const uint8_t lo_r = static_cast<uint8_t>(min_r + ir);
            const uint8_t lo_g = static_cast<uint8_t>(min_g + ig);
            const uint8_t lo_b = static_cast<uint8_t>(min_b + ib);
            uint16_t c0 = static_cast<uint16_t>(((hi_r >> 3) << 11) | ((hi_g >> 2) << 5) | (hi_b >> 3));
            uint16_t c1 = static_cast<uint16_t>(((lo_r >> 3) << 11) | ((lo_g >> 2) << 5) | (lo_b >> 3));
            if (c0 < c1) { const uint16_t t = c0; c0 = c1; c1 = t; }
            out[8] = static_cast<uint8_t>(c0 & 0xFFu);
            out[9] = static_cast<uint8_t>(c0 >> 8);
            out[10] = static_cast<uint8_t>(c1 & 0xFFu);
            out[11] = static_cast<uint8_t>(c1 >> 8);
            uint32_t c_bits = 0;
            if (c0 > c1) {
                const int32_t r0 = ((c0 >> 11) & 31) * 255 / 31;
                const int32_t g0 = ((c0 >> 5) & 63) * 255 / 63;
                const int32_t b0 = (c0 & 31) * 255 / 31;
                const int32_t r1 = ((c1 >> 11) & 31) * 255 / 31;
                const int32_t g1 = ((c1 >> 5) & 63) * 255 / 63;
                const int32_t b1 = (c1 & 31) * 255 / 31;
                const int32_t dr = r0 - r1, dg = g0 - g1, db = b0 - b1;
                const int32_t denom = dr * dr + dg * dg + db * db;
                if (denom > 0) {
                    const int32_t half = denom >> 1;
                    for (uint32_t i = 0; i < 16u; ++i) {
                        const int32_t dot = (static_cast<int32_t>(blk[i][0]) - r1) * dr +
                                            (static_cast<int32_t>(blk[i][1]) - g1) * dg +
                                            (static_cast<int32_t>(blk[i][2]) - b1) * db;
                        int32_t q = (dot * 3 + half) / denom;
                        if (q < 0) q = 0;
                        if (q > 3) q = 3;
                        c_bits |= static_cast<uint32_t>(kColorSel[q]) << (i * 2u);
                    }
                }
            }
            out[12] = static_cast<uint8_t>(c_bits & 0xFFu);
            out[13] = static_cast<uint8_t>((c_bits >> 8) & 0xFFu);
            out[14] = static_cast<uint8_t>((c_bits >> 16) & 0xFFu);
            out[15] = static_cast<uint8_t>((c_bits >> 24) & 0xFFu);
            out += 16;
        }
    }
}

struct TicFormatInfo {
    VkFormat vk_fmt = VK_FORMAT_UNDEFINED;
    uint32_t block_w = 1;
    uint32_t block_h = 1;
    uint32_t bpb = 4;
    bool is_astc = false;
};

TicFormatInfo MapTicFormat(uint32_t fmt, uint32_t comp_type, bool srgb) {
    // Tegra ComponentType: 1=SNORM, 2=UNORM, 3=SINT, 4=UINT, 7=FLOAT
    const bool is_snorm = (comp_type == 1u);
    const bool is_sint = (comp_type == 3u);
    const bool is_uint = (comp_type == 4u);
    const bool is_float = (comp_type == 7u || comp_type == 0u);
    switch (fmt) {
    case 0x01u: // R32G32B32A32
        if (is_uint) return {VK_FORMAT_R32G32B32A32_UINT, 1, 1, 16, false};
        if (is_sint) return {VK_FORMAT_R32G32B32A32_SINT, 1, 1, 16, false};
        return {VK_FORMAT_R32G32B32A32_SFLOAT, 1, 1, 16, false};
    case 0x03u: // R16G16B16A16
        if (comp_type == 2u) return {VK_FORMAT_R16G16B16A16_UNORM, 1, 1, 8, false};
        if (is_snorm) return {VK_FORMAT_R16G16B16A16_SNORM, 1, 1, 8, false};
        if (is_uint) return {VK_FORMAT_R16G16B16A16_UINT, 1, 1, 8, false};
        if (is_sint) return {VK_FORMAT_R16G16B16A16_SINT, 1, 1, 8, false};
        return {VK_FORMAT_R16G16B16A16_SFLOAT, 1, 1, 8, false};
    case 0x04u: // R32G32
        if (is_uint) return {VK_FORMAT_R32G32_UINT, 1, 1, 8, false};
        if (is_sint) return {VK_FORMAT_R32G32_SINT, 1, 1, 8, false};
        return {VK_FORMAT_R32G32_SFLOAT, 1, 1, 8, false};
    case 0x07u: // X8B8G8R8
    case 0x08u: // A8B8G8R8
        if (is_snorm) return {VK_FORMAT_R8G8B8A8_SNORM, 1, 1, 4, false};
        if (is_uint) return {VK_FORMAT_R8G8B8A8_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R8G8B8A8_SINT, 1, 1, 4, false};
        return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 1, 1, 4, false};
    case 0x09u: // A2B10G10R10
        if (is_uint) return {VK_FORMAT_A2B10G10R10_UINT_PACK32, 1, 1, 4, false};
        return {VK_FORMAT_A2B10G10R10_UNORM_PACK32, 1, 1, 4, false};
    case 0x0Cu: // R16G16
        if (comp_type == 2u) return {VK_FORMAT_R16G16_UNORM, 1, 1, 4, false};
        if (is_snorm) return {VK_FORMAT_R16G16_SNORM, 1, 1, 4, false};
        if (is_uint) return {VK_FORMAT_R16G16_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R16G16_SINT, 1, 1, 4, false};
        return {VK_FORMAT_R16G16_SFLOAT, 1, 1, 4, false};
    case 0x0Fu: // R32
        if (is_uint) return {VK_FORMAT_R32_UINT, 1, 1, 4, false};
        if (is_sint) return {VK_FORMAT_R32_SINT, 1, 1, 4, false};
        return {VK_FORMAT_R32_SFLOAT, 1, 1, 4, false};
    case 0x10u: // BC6H_S16 (HDR signed cubemap/IBL!)
        return {VK_FORMAT_BC6H_SFLOAT_BLOCK, 4, 4, 16, false};
    case 0x11u: // BC6H_U16 (HDR unsigned cubemap/IBL!)
        return {VK_FORMAT_BC6H_UFLOAT_BLOCK, 4, 4, 16, false};
    case 0x12u: // A4B4G4R4
        return {VK_FORMAT_R4G4B4A4_UNORM_PACK16, 1, 1, 2, false};
    case 0x14u: // A1B5G5R5
        return {VK_FORMAT_A1R5G5B5_UNORM_PACK16, 1, 1, 2, false};
    case 0x15u: // B5G6R5
        return {VK_FORMAT_R5G6B5_UNORM_PACK16, 1, 1, 2, false};
    case 0x17u: // BC7U
        return {srgb ? VK_FORMAT_BC7_SRGB_BLOCK : VK_FORMAT_BC7_UNORM_BLOCK, 4, 4, 16, false};
    case 0x18u: // G8R8
        if (is_snorm) return {VK_FORMAT_R8G8_SNORM, 1, 1, 2, false};
        if (is_uint) return {VK_FORMAT_R8G8_UINT, 1, 1, 2, false};
        if (is_sint) return {VK_FORMAT_R8G8_SINT, 1, 1, 2, false};
        return {VK_FORMAT_R8G8_UNORM, 1, 1, 2, false};
    case 0x1Bu: // R16 (correct Tegra enum 0x1B!)
        if (is_float) return {VK_FORMAT_R16_SFLOAT, 1, 1, 2, false};
        if (is_snorm) return {VK_FORMAT_R16_SNORM, 1, 1, 2, false};
        if (is_uint) return {VK_FORMAT_R16_UINT, 1, 1, 2, false};
        if (is_sint) return {VK_FORMAT_R16_SINT, 1, 1, 2, false};
        return {VK_FORMAT_R16_UNORM, 1, 1, 2, false};
    case 0x1Du: // R8
        if (is_snorm) return {VK_FORMAT_R8_SNORM, 1, 1, 1, false};
        if (is_uint) return {VK_FORMAT_R8_UINT, 1, 1, 1, false};
        if (is_sint) return {VK_FORMAT_R8_SINT, 1, 1, 1, false};
        return {VK_FORMAT_R8_UNORM, 1, 1, 1, false};
    case 0x20u: // E5B9G9R9 (HDR sky/IBL radiance!)
        return {VK_FORMAT_E5B9G9R9_UFLOAT_PACK32, 1, 1, 4, false};
    case 0x21u: // BF10GF11RF11
        return {VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, 1, 4, false};
    case 0x24u: // DXT1 / BC1
        return {srgb ? VK_FORMAT_BC1_RGBA_SRGB_BLOCK : VK_FORMAT_BC1_RGBA_UNORM_BLOCK, 4, 4, 8, false};
    case 0x25u: // DXT23 / BC2
        return {srgb ? VK_FORMAT_BC2_SRGB_BLOCK : VK_FORMAT_BC2_UNORM_BLOCK, 4, 4, 16, false};
    case 0x26u: // DXT45 / BC3
        return {srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK, 4, 4, 16, false};
    case 0x27u: // DXN1 / BC4
        return {is_snorm ? VK_FORMAT_BC4_SNORM_BLOCK : VK_FORMAT_BC4_UNORM_BLOCK, 4, 4, 8, false};
    case 0x28u: // DXN2 / BC5
        return {is_snorm ? VK_FORMAT_BC5_SNORM_BLOCK : VK_FORMAT_BC5_UNORM_BLOCK, 4, 4, 16, false};
    case 0x40u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 4, 4, 16, true};
    case 0x41u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 5, 5, 16, true};
    case 0x42u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 6, 6, 16, true};
    case 0x44u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 8, 16, true};
    case 0x45u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 10, 16, true};
    case 0x46u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 12, 12, 16, true};
    case 0x50u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 5, 4, 16, true};
    case 0x51u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 6, 5, 16, true};
    case 0x52u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 6, 16, true};
    case 0x53u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 8, 16, true};
    case 0x54u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 12, 10, 16, true};
    case 0x55u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 8, 5, 16, true};
    case 0x56u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 5, 16, true};
    case 0x57u: return {srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM, 10, 6, 16, true};
    default:
        return {};
    }
}

} // namespace

bool ParallelRecorder::CaptureTextures(MframeStream& stream, std::unordered_set<uint64_t>* seen_tex_keys) {
    const auto& cache = tex_cache_;
    if (!initialized_ || fence_submitted_[0] || fence_submitted_[1] ||
        cache.entries_.size() != cache.views_.size()) return false;
    for (size_t i = TextureCache::kReservedTextures; i < cache.entries_.size(); ++i) {
        const auto& e = cache.entries_[i];
        if (!e.gpu_va || e.last_frame != cache.cur_frame_) continue;
        // Negative cache entries are represented by the resolved fallback
        // binding. A partially constructed positive entry is an error.
        if (!e.image && !e.view) continue;
        if (!e.image || !e.view) return false;
        const auto& v = cache.views_[i];
        if (seen_tex_keys != nullptr) {
            const uint64_t tkey =
                (e.gpu_va * 0x9e3779b97f4a7c15ull) ^ e.view_key ^
                (static_cast<uint64_t>(e.width) << 32) ^ (static_cast<uint64_t>(e.height) << 16) ^
                (static_cast<uint64_t>(v.format) << 4) ^ static_cast<uint64_t>(i);
            if (!seen_tex_keys->insert(tkey).second) continue;
        }
        MframeTexture desc{};
        auto& h = desc.image;
        h.kind = ImageHistory::Texture;
        h.slot = static_cast<uint32_t>(i);
        h.frame = h.last_used_frame = cache.cur_frame_;
        h.gpu_va = e.gpu_va;
        h.format = v.format;
        h.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        h.width = v.width;
        h.height = v.height;
        h.depth = v.depth;
        h.tex_type = v.type == VK_IMAGE_VIEW_TYPE_3D ? 2u : 0u;
        h.layers = v.layers;
        h.mips = v.mips;
        h.aspect = v.aspect;
        desc.width = e.width;
        desc.height = e.height;
        desc.block_height = e.block_height;
        desc.guest_bytes = e.guest_bytes;
        desc.view_key = e.view_key;
        desc.view_type = v.type;
        desc.base_mip = v.base_mip;
        desc.view_mips = v.view_mips;
        desc.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                           static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
        const uint8_t* resident = nullptr;
        if (e.sparse_idx >= 0) {
            if (static_cast<size_t>(e.sparse_idx) >= cache.sparse_arrays_.size()) return false;
            const auto& sa = cache.sparse_arrays_[e.sparse_idx];
            if (sa.image != e.image || sa.layer_bound.size() != h.layers || !h.mips || h.mips > 16) return false;
            resident = sa.layer_bound.data();
            if (sa.mip_base > 0u) {
                h.flags |= ((sa.mip_base & 0xFu) << 8);
            }
            const uint32_t always_backed = !sa.known_hole_fill ? sa.mip_base : (sa.single_tail ? sa.tail_lod : h.mips);
            if (always_backed > h.mips) return false;
            h.mip_written_mask = (always_backed < h.mips) ? ((1u << h.mips) - (1u << always_backed)) : 0u;
        }
        if (!stream.SaveTexture(desc, resident) ||
            !TransferTextureHistory(e.image, h, MframeStream::SaveStripe, &stream, false, resident)) {
            platform::Log("gpu_rec: texture capture failed slot=%u fmt=%u", h.slot, h.format);
            return false;
        }
    }
    return true;
}

namespace {
struct StreamHash64 {
    uint64_t h0 = 0x9e3779b97f4a7c15ull;
    uint64_t h1 = 0xbf58476d1ce4e5b9ull;
    uint64_t h2 = 0x94d049bb133111ebull;
    uint64_t h3 = 0xff51afd7ed558ccdull;
    uint64_t total = 0;
    uint8_t tail[32]{};
    uint32_t tail_len = 0;

    static inline uint64_t Mix(uint64_t a, uint64_t b) {
        a ^= b * 0xbf58476d1ce4e5b9ull;
        a = (a << 31) | (a >> 33);
        return a * 0x94d049bb133111ebull;
    }
    inline void Mix32(const uint8_t* ptr) {
        uint64_t w0, w1, w2, w3;
        std::memcpy(&w0, ptr, 8);
        std::memcpy(&w1, ptr + 8u, 8);
        std::memcpy(&w2, ptr + 16u, 8);
        std::memcpy(&w3, ptr + 24u, 8);
        h0 = Mix(h0, w0);
        h1 = Mix(h1, w1);
        h2 = Mix(h2, w2);
        h3 = Mix(h3, w3);
    }
    void Update(const uint8_t* p, size_t n) {
        if (!p || n == 0u) return;
        total += n;
        size_t i = 0;
        if (tail_len > 0u) {
            const size_t need = 32u - tail_len;
            const size_t take = (n < need) ? n : need;
            std::memcpy(tail + tail_len, p, take);
            tail_len += static_cast<uint32_t>(take);
            i += take;
            if (tail_len == 32u) {
                Mix32(tail);
                tail_len = 0u;
            }
        }
        while (i + 32u <= n) {
            Mix32(p + i);
            i += 32u;
        }
        if (i < n) {
            const size_t rem = n - i;
            std::memcpy(tail, p + i, rem);
            tail_len = static_cast<uint32_t>(rem);
        }
    }
    uint64_t Final() const {
        uint64_t r = Mix(Mix(h0, h1), Mix(h2, h3));
        size_t i = 0;
        while (i + 8u <= tail_len) {
            uint64_t w = 0;
            std::memcpy(&w, tail + i, 8);
            r = Mix(r, w);
            i += 8u;
        }
        if (i < tail_len) {
            const uint32_t rem = tail_len - static_cast<uint32_t>(i);
            uint64_t w = 0;
            std::memcpy(&w, tail + i, rem);
            r = Mix(r, w ^ (static_cast<uint64_t>(rem) << 56));
        }
        r = Mix(r, total);
        r ^= r >> 33;
        r *= 0xff51afd7ed558ccdull;
        r ^= r >> 33;
        return r;
    }
};
uint64_t HashPitchR8Stripe(const uint8_t* src, uint32_t width, size_t stride, uint32_t y, uint32_t h) {
    StreamHash64 sh{};
    if (stride == width) {
        sh.Update(src + static_cast<size_t>(y) * width, static_cast<size_t>(h) * width);
    } else {
        for (uint32_t r = 0; r < h; ++r) {
            sh.Update(src + static_cast<size_t>(y + r) * stride, width);
        }
    }
    return sh.Final();
}

bool BufferHasNonZero(const uint8_t* p, size_t len) {
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t w = 0;
        std::memcpy(&w, p + i, 8);
        if (w != 0ull) return true;
    }
    for (; i < len; ++i) {
        if (p[i] != 0u) return true;
    }
    return false;
}
} // namespace

void TextureCache::FreeCpuShadow(CachedTexture& e) {
    if (e.cpu_shadow_ptr != nullptr) {
        if (e.shadow_is_mmap) munmap(e.cpu_shadow_ptr, e.cpu_shadow_bytes);
        else std::free(e.cpu_shadow_ptr);
        e.cpu_shadow_ptr = nullptr;
        e.cpu_shadow_bytes = 0;
        e.shadow_is_mmap = false;
        e.shadow_is_stripe_hash = false;
    }
}

void TextureCache::ResetReplayTextures() {
    // The caller has drained both frame slots. Never reuse a texture from a
    // prior replay iteration, even if its key and generation still match.
    ReapAllRetired();
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.view_2d_array) ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
        if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        if (e.image) ctx_->DestroyImage(ctx_->device, e.image, nullptr);
        if (e.memory) ReturnImageMem(e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type);
        FreeCpuShadow(e);
    }
    ++view_destroy_epoch_;
    DestroySparseArrays();
    DestroySparseVolumes();
    ReleaseEmptySlabs(false);
    has_pending_sparse_ = false;
    dirty_pitch_slots_.clear();
    pending_free_slots_.clear();
    free_slots_.clear();
    entries_.resize(kReservedTextures);
    views_.resize(kReservedTextures);
    active_count_ = kReservedTextures;
    vram_bytes_ = 0;
    hash_slots_.assign(kHashBuckets, -1);
    for (size_t i = 0; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
        while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
        hash_slots_[slot] = static_cast<int32_t>(i);
        vram_bytes_ += e.alloc_bytes;
    }
    ++generation_;
    SyncMemoryAccount();
}

bool ParallelRecorder::RestoreTextures(const MframeData& frame, bool incremental) {
    auto& cache = tex_cache_;
    if (!initialized_ || fence_submitted_[0] || fence_submitted_[1] ||
        cache.entries_.size() < TextureCache::kReservedTextures ||
        frame.textures.size() > TextureCache::kMaxTextures - TextureCache::kReservedTextures) return false;
    if (!incremental) cache.ResetReplayTextures();
    cache.cur_frame_ = static_cast<uint32_t>(wsi_frames_presented_);
    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    uint32_t next_slot = TextureCache::kReservedTextures;
    for (const auto& texture : frame.textures) {
        const auto& desc = texture.descriptor;
        const auto& h = desc.image;
        const bool cube = desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE || desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE_ARRAY;
        if (incremental && h.gpu_va != 0ull && cache.Find(h.gpu_va, desc.width, desc.height, desc.view_key)) {
            if (h.slot >= next_slot) next_slot = h.slot + 1;
            continue;
        }
        if (!desc.width || !desc.height || desc.width > 16384 || desc.height > 16384 ||
            !h.gpu_va || h.gpu_va >= (1ull << 48) || h.slot < next_slot || h.slot >= TextureCache::kMaxTextures ||
            !ValidateTextureHistoryShape(h) ||
            !desc.view_mips || desc.base_mip >= h.mips || desc.view_mips > h.mips - desc.base_mip ||
            (!texture.resident.empty() && texture.resident.size() != h.layers) ||
            (cube && (h.width != h.height || h.layers % 6 != 0)) ||
            (desc.view_type == VK_IMAGE_VIEW_TYPE_CUBE && h.layers != 6) ||
            (desc.view_type == VK_IMAGE_VIEW_TYPE_2D && h.layers != 1) ||
            (h.tex_type == 2) != (desc.view_type == VK_IMAGE_VIEW_TYPE_3D) ||
            (!cube && desc.view_type != VK_IMAGE_VIEW_TYPE_2D && desc.view_type != VK_IMAGE_VIEW_TYPE_2D_ARRAY &&
             desc.view_type != VK_IMAGE_VIEW_TYPE_3D) ||
            cache.Find(h.gpu_va, desc.width, desc.height, desc.view_key)) return false;
        next_slot = h.slot + 1;
        const uint8_t* resident = texture.resident.empty() ? nullptr : texture.resident.data();

        const uint32_t min_res_mip = TextureHistoryMinMip(h);
        const bool restore_sparse =
            (min_res_mip > 0u) && ctx_->has_sparse_image_2d && ctx_->has_sparse_aliased &&
            ctx_->GetImageSparseMemoryRequirements != nullptr && ctx_->QueueBindSparse != nullptr;
        CachedTexture e{};
        e.gpu_va = h.gpu_va;
        e.view_key = desc.view_key;
        e.guest_bytes = desc.guest_bytes;
        e.width = desc.width;
        e.height = desc.height;
        e.block_height = desc.block_height;
        e.last_frame = cache.cur_frame_;
        if (restore_sparse && min_res_mip > desc.base_mip) {
            e.min_lod_clamp = static_cast<uint8_t>(min_res_mip - desc.base_mip);
        }
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        if (cube) ici.flags |= VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT;
        if (restore_sparse) {
            ici.flags |= VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                         VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
        }
        ici.imageType = h.tex_type == 2 ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
        ici.format = static_cast<VkFormat>(h.format);
        ici.extent = {h.width, h.height, h.depth};
        ici.mipLevels = h.mips;
        ici.arrayLayers = h.layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &e.image) != VK_SUCCESS) return false;
        auto fail = [&]() {
            platform::Log("gpu_rec: texture restore failed slot=%u fmt=%u", h.slot, h.format);
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
            ctx_->DestroyImage(ctx_->device, e.image, nullptr);
            if (e.memory) cache.ReturnImageMem(e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type);
            return false;
        };
        VkMemoryRequirements req{};
        ctx_->GetImageMemoryRequirements(ctx_->device, e.image, &req);
        if (restore_sparse) {
            uint32_t sreq_cnt = 0;
            ctx_->GetImageSparseMemoryRequirements(ctx_->device, e.image, &sreq_cnt, nullptr);
            std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
            if (sreq_cnt > 0u) {
                ctx_->GetImageSparseMemoryRequirements(ctx_->device, e.image, &sreq_cnt, sreqs.data());
            }
            VkSparseImageMemoryRequirements csreq{};
            bool found_c = false;
            for (const auto& sr : sreqs) {
                if ((sr.formatProperties.aspectMask & h.aspect) != 0) {
                    csreq = sr;
                    found_c = true;
                    break;
                }
            }
            if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
                csreq.formatProperties.imageGranularity.height == 0u) return fail();
            const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt == UINT32_MAX) return fail();
            const uint64_t tile_bytes = req.alignment ? req.alignment : 65536ull;
            const uint32_t tw = csreq.formatProperties.imageGranularity.width;
            const uint32_t th = csreq.formatProperties.imageGranularity.height;
            const uint32_t tail_lod = (csreq.imageMipTailFirstLod < h.mips) ? csreq.imageMipTailFirstLod : h.mips;
            const bool single_tail = (csreq.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;
            const bool has_tail = (tail_lod < h.mips && csreq.imageMipTailSize > 0);
            uint64_t per_layer_bytes = 0;
            for (uint32_t m = min_res_mip; m < tail_lod; ++m) {
                const uint32_t mw = std::max(1u, h.width >> m);
                const uint32_t mh = std::max(1u, h.height >> m);
                per_layer_bytes += static_cast<uint64_t>((mw + tw - 1u) / tw) * ((mh + th - 1u) / th) * tile_bytes;
            }
            if (has_tail && !single_tail) {
                per_layer_bytes += ((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes;
            }
            const uint64_t single_tail_bytes =
                (has_tail && single_tail) ? (((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes) : 0ull;
            const uint64_t total_sparse_bytes = per_layer_bytes * h.layers + single_tail_bytes;
            if (total_sparse_bytes == 0ull) return fail();
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, total_sparse_bytes, mt};
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &e.memory) != VK_SUCCESS) return fail();
            e.mem_offset = 0;
            e.slab_id = -1;
            e.alloc_bytes = total_sparse_bytes;
            e.mem_type = mt;
            std::vector<VkSparseImageMemoryBind> ibinds;
            std::vector<VkSparseMemoryBind> obinds;
            VkDeviceSize off = 0;
            for (uint32_t l = 0; l < h.layers; ++l) {
                for (uint32_t m = min_res_mip; m < tail_lod; ++m) {
                    const uint32_t mw = std::max(1u, h.width >> m);
                    const uint32_t mh = std::max(1u, h.height >> m);
                    VkSparseImageMemoryBind sb{};
                    sb.subresource = {h.aspect, m, l};
                    sb.offset = {0, 0, 0};
                    sb.extent = {mw, mh, 1u};
                    sb.memory = e.memory;
                    sb.memoryOffset = off;
                    ibinds.push_back(sb);
                    off += static_cast<uint64_t>((mw + tw - 1u) / tw) * ((mh + th - 1u) / th) * tile_bytes;
                }
                if (has_tail && !single_tail) {
                    VkSparseMemoryBind ob{};
                    ob.resourceOffset = csreq.imageMipTailOffset + static_cast<uint64_t>(l) * csreq.imageMipTailStride;
                    ob.size = csreq.imageMipTailSize;
                    ob.memory = e.memory;
                    ob.memoryOffset = off;
                    obinds.push_back(ob);
                    off += ((csreq.imageMipTailSize + tile_bytes - 1ull) / tile_bytes) * tile_bytes;
                }
            }
            if (has_tail && single_tail) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = csreq.imageMipTailOffset;
                ob.size = csreq.imageMipTailSize;
                ob.memory = e.memory;
                ob.memoryOffset = off;
                obinds.push_back(ob);
            }
            VkSparseImageMemoryBindInfo ibi{e.image, static_cast<uint32_t>(ibinds.size()), ibinds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{e.image, static_cast<uint32_t>(obinds.size()), obinds.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = ibinds.empty() ? 0u : 1u;
            bsi.pImageBinds = ibinds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = obinds.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = obinds.empty() ? nullptr : &obi;
            ctx_->ResetFence(fence_);
            ctx_->LockQueue();
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, fence_);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) return fail();
            ctx_->WaitFence(fence_);
        } else if (!cache.AllocImageMem(req, &e.memory, &e.mem_offset, &e.slab_id, &e.alloc_bytes, &e.mem_type) ||
                   ctx_->BindImageMemory(ctx_->device, e.image, e.memory, e.mem_offset) != VK_SUCCESS) {
            return fail();
        }
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = e.image;
        ivci.format = ici.format;
        ivci.viewType = static_cast<VkImageViewType>(desc.view_type);
        ivci.components = desc.components;
        ivci.subresourceRange = {h.aspect, desc.base_mip, desc.view_mips, 0, h.layers};
        if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &e.view) != VK_SUCCESS) return fail();
        struct Source {
            const std::vector<ImageHistoryRecord>& stripes;
            size_t index;
        } source{texture.stripes, 0};
        auto upload = [](void* user, const ImageHistory& expected, uint8_t* dst, size_t bytes) {
            auto& src = *static_cast<Source*>(user);
            if (src.index >= src.stripes.size()) return false;
            const auto& stripe = src.stripes[src.index++];
            if (stripe.data.size() != bytes || std::memcmp(&stripe.header, &expected, sizeof(expected))) return false;
            std::memcpy(dst, stripe.data.data(), bytes);
            return true;
        };
        if (!TransferTextureHistory(e.image, h, upload, &source, true, resident) ||
            source.index != source.stripes.size() || !cache.InsertEntry(e, &ici, &ivci)) return fail();
        cache.vram_bytes_ += e.alloc_bytes;
    }
    return true;
}

void TextureCache::SourceHints::Add(uint64_t cpu, uint64_t contig, uint32_t width, uint32_t height,
                                    uint32_t format, uint32_t component, bool srgb) {
    constexpr uint64_t kLimit = 1ull << 38;
    constexpr uint32_t kMinHint = 128u << 10;
    if (remaining < kMinHint || count == 8u || cpu < 0x100000ull || cpu >= kLimit ||
        contig < kMinHint || width > 65536u || height > 65536u) return;
    for (uint32_t i = 0; i < count; ++i)
        if (spans[i].cpu == cpu) return;
    const auto info = MapTicFormat(format, component, srgb);
    if (info.vk_fmt == VK_FORMAT_UNDEFINED) return;
    // Request only the first layer's dense footprint, excluding mip chains,
    // block-linear padding and all bytes beyond the contiguous mapping.
    const uint64_t cols = (width + info.block_w - 1u) / info.block_w;
    const uint64_t rows = (height + info.block_h - 1u) / info.block_h;
    const uint64_t bytes = std::min<uint64_t>({cols * rows * info.bpb, contig, kLimit - cpu,
                                               remaining, 1u << 20});
    if (bytes < kMinHint) return;
    spans[count++] = {cpu, static_cast<uint32_t>(bytes)};
    remaining -= static_cast<uint32_t>(bytes);
}

const CachedTexture* TextureCache::Find(uint64_t gpu_va, uint32_t width, uint32_t height, uint64_t view_key) const {
    if (hash_slots_.empty()) return nullptr;
    size_t slot = HashKey(gpu_va, width, height, view_key);
    for (size_t probe = 0; probe < kHashBuckets; ++probe) {
        const int32_t idx = hash_slots_[slot];
        if (idx < 0) return nullptr;
        const auto& e = entries_[static_cast<size_t>(idx)];
        if (e.gpu_va == gpu_va && e.width == width && e.height == height &&
            (view_key == 0 || e.view_key == view_key)) {
            if (__atomic_load_n(&e.last_frame, __ATOMIC_RELAXED) != cur_frame_)
                __atomic_store_n(&e.last_frame, cur_frame_, __ATOMIC_RELAXED);
            return &e;
        }
        slot = (slot + 1u) & (kHashBuckets - 1u);
    }
    return nullptr;
}

const CachedTexture* TextureCache::InsertEntry(const CachedTexture& tex, const VkImageCreateInfo* image,
                                               const VkImageViewCreateInfo* view) {
    int32_t idx = -1;
    if (!free_slots_.empty()) {
        idx = static_cast<int32_t>(free_slots_.back());
        free_slots_.pop_back();
        entries_[static_cast<size_t>(idx)] = tex;
    } else if (entries_.size() < kMaxTextures) {
        idx = static_cast<int32_t>(entries_.size());
        entries_.push_back(tex);
        views_.emplace_back();
    } else {
        return nullptr;
    }
    auto& v = views_[static_cast<size_t>(idx)];
    v = {};
    if (image && view) {
        entries_[static_cast<size_t>(idx)].view_is_2d = (view->viewType == VK_IMAGE_VIEW_TYPE_2D);
        const auto& range = view->subresourceRange;
        const auto& swizzle = view->components;
        v = {image->format,
             static_cast<uint16_t>(image->extent.width), static_cast<uint16_t>(image->extent.height),
             static_cast<uint16_t>(image->extent.depth), static_cast<uint16_t>(image->arrayLayers),
             static_cast<uint8_t>(range.aspectMask), static_cast<uint8_t>(view->viewType),
             static_cast<uint8_t>(image->mipLevels), static_cast<uint8_t>(range.baseMipLevel),
             static_cast<uint8_t>(range.levelCount), static_cast<uint8_t>(swizzle.r),
             static_cast<uint8_t>(swizzle.g), static_cast<uint8_t>(swizzle.b), static_cast<uint8_t>(swizzle.a)};
    }
    if (tex.track_cpu_dirty) {
        const uint32_t uidx = static_cast<uint32_t>(idx);
        bool already = false;
        for (uint32_t s : dirty_pitch_slots_) {
            if (s == uidx) { already = true; break; }
        }
        if (!already) dirty_pitch_slots_.push_back(uidx);
    }
    ++active_count_;
    size_t slot = HashKey(tex.gpu_va, tex.width, tex.height, tex.view_key);
    LearnReuse(entries_[static_cast<size_t>(idx)], slot);
    while (hash_slots_[slot] >= 0) {
        slot = (slot + 1u) & (kHashBuckets - 1u);
    }
    hash_slots_[slot] = idx;
    return &entries_[static_cast<size_t>(idx)];
}

// An eviction hint only. Never accept pixels or suppress an upload based on
// this tag. Reuse existing full-span hashes and leave partial spans unknown.
static uint32_t ReuseTag(const CachedTexture& e) {
    if (!e.has_content_hash || !e.hash_bytes || e.hash_bytes != e.guest_bytes) return 0;
    const uint64_t h = e.content_hash ^ (e.guest_bytes * 0x9e3779b97f4a7c15ull);
    const uint32_t tag = static_cast<uint32_t>(h ^ (h >> 32));
    return tag ? tag : 1u;
}

void TextureCache::RememberEviction(const CachedTexture& e) {
    ++frame_evictions_;
    evicted_views_[HashKey(e.gpu_va, e.width, e.height, e.view_key)] =
        {e.gpu_va, e.view_key, e.width, e.height, e.last_frame, ReuseTag(e)};
}

void TextureCache::LearnReuse(CachedTexture& e, size_t slot) {
    auto& prior = evicted_views_[slot];
    if (!e.image || !e.gpu_va || prior.va != e.gpu_va || prior.key != e.view_key ||
        prior.width != e.width || prior.height != e.height) return;
    ++frame_reuploads_;
    const uint32_t tag = ReuseTag(e);
    if (prior.tag && tag && tag != prior.tag) {
        ++frame_changed_;
        e.reuse_age = 0;
    } else {
        if (prior.tag && tag) ++frame_matching_;
        e.reuse_age = ReuseAge(cur_frame_, prior.last_use);
    }
    prior = {};
}

void TextureCache::SyncMemoryAccount() const {
    const uint64_t slab_free = (slab_total_bytes_ > slab_used_bytes_)
                                   ? (slab_total_bytes_ - slab_used_bytes_)
                                   : 0ull;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexSlabsUsed, slab_used_bytes_);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexSlabsFree, slab_free);
    platform::MemoryAccount::SetPoolBytes(
        platform::MemPool::TexDedicated,
        dedicated_vram_bytes_ + sparse_vram_bytes_ + astc_scratch_bytes_);
}

void TextureCache::ReleaseEmptySlabs(bool keep_one_per_class, uint32_t max_free) {
    if (!ctx_ || !ctx_->device || slabs_.empty() || max_free == 0u) return;
    uint32_t kept[kSlabClasses]{};
    uint32_t freed = 0u;
    for (auto& sl : slabs_) {
        if (freed >= max_free) break;
        if (sl.memory == VK_NULL_HANDLE || sl.used_blocks != 0u) continue;
        if (keep_one_per_class && sl.size_class < kSlabClasses && kept[sl.size_class] == 0u) {
            kept[sl.size_class] = 1u;
            continue;
        }
        ctx_->FreeMemory(ctx_->device, sl.memory, nullptr);
        if (slab_total_bytes_ >= sl.slab_bytes) slab_total_bytes_ -= sl.slab_bytes;
        else slab_total_bytes_ = 0;
        sl.memory = VK_NULL_HANDLE;
        sl.slab_bytes = 0;
        sl.total_blocks = 0;
        sl.used_blocks = 0;
        sl.free_mask[0] = 0;
        sl.free_mask[1] = 0;
        sl.draining = false;
        ++freed;
    }
    if (freed > 0u) {
        ++generation_;
        SyncMemoryAccount();
    }
}

uint32_t TextureCache::DefragSparseSlabs(DefragCmdBufFn get_cb, void* cb_user,
                                         uint32_t max_textures, uint64_t max_bytes,
                                         uint64_t min_free_bytes) {
    if (!ctx_ || !ctx_->device || !ctx_->CmdCopyImage || !get_cb ||
        slabs_.empty() || entries_.size() <= kReservedTextures ||
        entries_.size() != views_.size() || max_textures == 0u || max_bytes == 0u) {
        return 0u;
    }
    if (SlabFreeBytes() < min_free_bytes) return 0u;
    if (min_free_bytes > 0u && frame_uploads_ >= 8u) return 0u;

    const size_t nslabs = slabs_.size();
    std::vector<uint32_t> live_cnt(nslabs, 0u);
    std::vector<uint8_t> non_migratable(nslabs, 0u);
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        const auto& e = entries_[i];
        if (!e.gpu_va || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= nslabs) continue;
        const size_t si = static_cast<size_t>(e.slab_id);
        ++live_cnt[si];
        const auto& v = views_[i];
        const bool ok_type =
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D_ARRAY) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE_ARRAY) ||
            v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_3D);
        if (!e.image || !e.view || !e.memory || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0 || !ok_type ||
            v.format == VK_FORMAT_UNDEFINED || v.aspect != VK_IMAGE_ASPECT_COLOR_BIT ||
            v.width == 0u || v.height == 0u || v.depth == 0u || v.layers == 0u ||
            v.mips == 0u || v.mips > 16u || v.view_mips == 0u ||
            v.base_mip >= v.mips || v.base_mip + v.view_mips > v.mips) {
            non_migratable[si] = 1u;
        }
    }

    // Clear stale draining flags on slabs that contain non-migratable entries so they can be reused.
    for (size_t si = 0; si < nslabs; ++si) {
        if (slabs_[si].draining && non_migratable[si]) {
            slabs_[si].draining = false;
        }
    }

    // Compute available free blocks across non-draining slabs per (size_class, mem_type).
    auto count_other_free = [&](size_t skip_si, uint32_t cls, uint32_t mt) -> uint32_t {
        uint32_t free_blks = 0u;
        for (size_t si = 0; si < nslabs; ++si) {
            if (si == skip_si) continue;
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.size_class != cls || sl.mem_type != mt) continue;
            // Right-sized single-image slabs may be too small for a class peer.
            if (sl.block_bytes >= SlabBlockBytes(cls) && sl.total_blocks > sl.used_blocks)
                free_blks += (sl.total_blocks - sl.used_blocks);
        }
        return free_blks;
    };

    // Prioritize slabs already draining with remaining live entries, then the sparsest <= 50%-occupied
    // multi-block slab whose entire live set fits into existing free blocks of other same-class slabs.
    struct Cand {
        bool already_draining;
        uint32_t occ_permille;
        uint32_t live;
        size_t si;
    };
    std::vector<Cand> cands;
    for (size_t si = 0; si < nslabs; ++si) {
        const auto& sl = slabs_[si];
        if (sl.memory == VK_NULL_HANDLE || sl.total_blocks < 2u || live_cnt[si] == 0u || non_migratable[si]) {
            continue;
        }
        const bool eligible = sl.draining || (live_cnt[si] * 2u <= sl.total_blocks);
        if (!eligible) continue;
        if (count_other_free(si, sl.size_class, sl.mem_type) < live_cnt[si]) {
            if (sl.draining) slabs_[si].draining = false;
            continue;
        }
        const uint32_t occ = static_cast<uint32_t>((live_cnt[si] * 1000ull) / sl.total_blocks);
        cands.push_back({sl.draining, occ, live_cnt[si], si});
    }
    if (cands.empty()) return 0u;
    std::sort(cands.begin(), cands.end(), [](const Cand& a, const Cand& b) {
        if (a.already_draining != b.already_draining) return a.already_draining;
        if (a.occ_permille != b.occ_permille) return a.occ_permille < b.occ_permille;
        if (a.live != b.live) return a.live < b.live;
        return a.si > b.si;
    });

    auto alloc_in_other_slab = [&](size_t skip_si, uint32_t cls, uint32_t mt,
                                   const VkMemoryRequirements& ireq,
                                   VkDeviceMemory* out_mem, uint64_t* out_off,
                                   int32_t* out_sid, uint64_t* out_alloc) -> bool {
        size_t best_si = slabs_.size();
        uint32_t best_used = 0u;
        for (size_t si = 0; si < slabs_.size(); ++si) {
            if (si == skip_si) continue;
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.size_class != cls || sl.mem_type != mt ||
                sl.used_blocks >= sl.total_blocks || sl.block_bytes < ireq.size ||
                (ireq.alignment && sl.block_bytes % ireq.alignment != 0) || !(sl.free_mask[0] | sl.free_mask[1])) {
                continue;
            }
            if (best_si == slabs_.size() || sl.used_blocks > best_used ||
                (sl.used_blocks == best_used && si < best_si)) {
                best_si = si;
                best_used = sl.used_blocks;
            }
        }
        if (best_si == slabs_.size()) return false;
        auto& dst = slabs_[best_si];
        uint32_t blk = UINT32_MAX;
        if (dst.free_mask[0] != 0ull) {
            blk = static_cast<uint32_t>(__builtin_ctzll(dst.free_mask[0]));
            dst.free_mask[0] &= ~(1ull << blk);
        } else if (dst.free_mask[1] != 0ull) {
            const uint32_t b1 = static_cast<uint32_t>(__builtin_ctzll(dst.free_mask[1]));
            dst.free_mask[1] &= ~(1ull << b1);
            blk = 64u + b1;
        }
        if (blk >= dst.total_blocks) return false;
        ++dst.used_blocks;
        slab_used_bytes_ += dst.block_bytes;
        *out_mem = dst.memory;
        *out_off = static_cast<uint64_t>(blk) * dst.block_bytes;
        *out_sid = static_cast<int32_t>(best_si);
        *out_alloc = dst.block_bytes;
        return true;
    };

    uint32_t migrated = 0u;
    uint64_t copied_bytes = 0u;
    VkCommandBuffer cb = VK_NULL_HANDLE;

    for (const auto& cand : cands) {
        if (migrated >= max_textures || copied_bytes >= max_bytes) break;
        const size_t src_si = cand.si;
        const uint32_t src_cls = slabs_[src_si].size_class;
        const uint32_t src_mt = slabs_[src_si].mem_type;
        if (count_other_free(src_si, src_cls, src_mt) < live_cnt[src_si]) continue;
        slabs_[src_si].draining = true;

        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            if (migrated >= max_textures || copied_bytes >= max_bytes) break;
            auto& e = entries_[i];
            if (!e.gpu_va || e.slab_id != static_cast<int32_t>(src_si)) continue;
            const auto& v = views_[i];
            const bool is_3d = (v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_3D));
            const bool is_cube = (v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE) ||
                                  v.type == static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_CUBE_ARRAY));

            VkImageCreateInfo ici{};
            ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
            ici.flags = is_cube ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u;
            ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
            ici.format = v.format;
            ici.extent = {v.width, v.height, is_3d ? static_cast<uint32_t>(v.depth) : 1u};
            ici.mipLevels = v.mips;
            ici.arrayLayers = is_3d ? 1u : static_cast<uint32_t>(v.layers);
            ici.samples = VK_SAMPLE_COUNT_1_BIT;
            ici.tiling = VK_IMAGE_TILING_OPTIMAL;
            ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
            ici.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
            ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

            VkImage new_img = VK_NULL_HANDLE;
            if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &new_img) != VK_SUCCESS || !new_img) {
                continue;
            }
            VkMemoryRequirements ireq{};
            ctx_->GetImageMemoryRequirements(ctx_->device, new_img, &ireq);
            VkDeviceMemory new_mem = VK_NULL_HANDLE;
            uint64_t new_off = 0;
            int32_t new_sid = -1;
            uint64_t new_alloc = 0;
            if ((ireq.memoryTypeBits & (1u << src_mt)) == 0u ||
                !alloc_in_other_slab(src_si, src_cls, src_mt, ireq, &new_mem, &new_off, &new_sid, &new_alloc)) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                slabs_[src_si].draining = false;
                break;
            }
            if (ctx_->BindImageMemory(ctx_->device, new_img, new_mem, new_off) != VK_SUCCESS) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                continue;
            }
            VkImageViewCreateInfo ivci{};
            ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
            ivci.image = new_img;
            ivci.viewType = static_cast<VkImageViewType>(v.type);
            ivci.format = v.format;
            ivci.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                               static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
            ivci.subresourceRange = {v.aspect, v.base_mip, v.view_mips, 0u, ici.arrayLayers};
            VkImageView new_view = VK_NULL_HANDLE;
            if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &new_view) != VK_SUCCESS || !new_view) {
                ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                continue;
            }
            VkImageView new_view_arr = VK_NULL_HANDLE;
            if (e.view_2d_array != VK_NULL_HANDLE) {
                VkImageViewCreateInfo avci = ivci;
                avci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
                if (ctx_->CreateImageView(ctx_->device, &avci, nullptr, &new_view_arr) != VK_SUCCESS ||
                    !new_view_arr) {
                    ctx_->DestroyImageView(ctx_->device, new_view, nullptr);
                    ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                    ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                    continue;
                }
            }
            if (cb == VK_NULL_HANDLE) {
                cb = get_cb(cb_user);
                if (cb == VK_NULL_HANDLE) {
                    if (new_view_arr) ctx_->DestroyImageView(ctx_->device, new_view_arr, nullptr);
                    ctx_->DestroyImageView(ctx_->device, new_view, nullptr);
                    ctx_->DestroyImage(ctx_->device, new_img, nullptr);
                    ReturnImageMem(new_mem, new_off, new_sid, new_alloc, src_mt);
                    return migrated;
                }
            }

            VkImageMemoryBarrier pre[2]{};
            pre[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[0].srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                   VK_ACCESS_SHADER_WRITE_BIT;
            pre[0].dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            pre[0].oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            pre[0].newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            pre[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[0].image = e.image;
            pre[0].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            pre[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            pre[1].srcAccessMask = 0u;
            pre[1].dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            pre[1].oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            pre[1].newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            pre[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            pre[1].image = new_img;
            pre[1].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            ctx_->CmdPipelineBarrier(
                cb,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT |
                    VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 2u, pre);

            VkImageCopy regions[16]{};
            for (uint32_t m = 0u; m < v.mips; ++m) {
                const uint32_t mw = std::max(1u, static_cast<uint32_t>(v.width) >> m);
                const uint32_t mh = std::max(1u, static_cast<uint32_t>(v.height) >> m);
                const uint32_t md = is_3d ? std::max(1u, static_cast<uint32_t>(v.depth) >> m) : 1u;
                regions[m].srcSubresource = {v.aspect, m, 0u, ici.arrayLayers};
                regions[m].srcOffset = {0, 0, 0};
                regions[m].dstSubresource = {v.aspect, m, 0u, ici.arrayLayers};
                regions[m].dstOffset = {0, 0, 0};
                regions[m].extent = {mw, mh, md};
            }
            ctx_->CmdCopyImage(cb, e.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               new_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               v.mips, regions);

            VkImageMemoryBarrier post[2]{};
            post[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[0].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            post[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            post[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[0].image = new_img;
            post[0].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            post[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            post[1].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
            post[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            post[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
            post[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            post[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            post[1].image = e.image;
            post[1].subresourceRange = {v.aspect, 0u, v.mips, 0u, ici.arrayLayers};

            ctx_->CmdPipelineBarrier(
                cb,
                VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                0, 0, nullptr, 0, nullptr, 2u, post);

            // Retire old handles strictly at cur_frame_ because upload_cb_ reads old_img on cur_frame_.
            retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
            if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
            else vram_bytes_ = 0;
            vram_bytes_ += new_alloc;

            e.image = new_img;
            e.memory = new_mem;
            e.mem_offset = new_off;
            e.slab_id = new_sid;
            e.alloc_bytes = new_alloc;
            e.view = new_view;
            e.view_2d_array = new_view_arr;

            ++migrated;
            ++defrag_migrated_total_;
            copied_bytes += new_alloc;
            if (live_cnt[src_si] > 0u) --live_cnt[src_si];
        }
    }

    if (migrated > 0u) {
        ++generation_;
        SyncMemoryAccount();
    }
    return migrated;
}

bool TextureCache::AllocImageMem(const VkMemoryRequirements& ireq, VkDeviceMemory* out_mem,
                                 uint64_t* out_offset, int32_t* out_slab_id,
                                 uint64_t* out_alloc_bytes, uint32_t* out_mem_type) {
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) return false;
    const uint32_t cls = SlabClassForReq(ireq.size, ireq.alignment);

    auto try_take_from_slab = [&](bool allow_larger = false) -> bool {
        if (cls >= kSlabClasses) return false;
        // Fullest-box-first selection: pack into the fullest non-full slab so sparse slabs
        // drain monotonically to 0 and ReleaseEmptySlabs returns whole contiguous chunks.
        size_t best_si = slabs_.size();
        uint32_t best_used = 0u;
        for (size_t si = 0; si < slabs_.size(); ++si) {
            const auto& sl = slabs_[si];
            if (sl.memory == VK_NULL_HANDLE || sl.draining || sl.mem_type != mt || sl.used_blocks >= sl.total_blocks ||
                (!allow_larger && sl.size_class != cls) || sl.block_bytes < ireq.size ||
                (ireq.alignment && sl.block_bytes % ireq.alignment != 0) || !(sl.free_mask[0] | sl.free_mask[1])) {
                continue;
            }
            if (best_si == slabs_.size() || sl.block_bytes < slabs_[best_si].block_bytes ||
                (sl.block_bytes == slabs_[best_si].block_bytes && sl.used_blocks > best_used)) {
                best_si = si;
                best_used = sl.used_blocks;
            }
        }
        if (best_si == slabs_.size()) return false;
        auto& sl = slabs_[best_si];
        uint32_t blk = UINT32_MAX;
        if (sl.free_mask[0] != 0ull) {
            blk = static_cast<uint32_t>(__builtin_ctzll(sl.free_mask[0]));
            sl.free_mask[0] &= ~(1ull << blk);
        } else if (sl.free_mask[1] != 0ull) {
            const uint32_t b1 = static_cast<uint32_t>(__builtin_ctzll(sl.free_mask[1]));
            sl.free_mask[1] &= ~(1ull << b1);
            blk = 64u + b1;
        }
        if (blk < sl.total_blocks) {
            ++sl.used_blocks;
            slab_used_bytes_ += sl.block_bytes;
            SyncMemoryAccount();
            *out_mem = sl.memory;
            *out_offset = static_cast<uint64_t>(blk) * sl.block_bytes;
            *out_slab_id = static_cast<int32_t>(best_si);
            *out_alloc_bytes = sl.block_bytes;
            *out_mem_type = mt;
            return true;
        }
        return false;
    };

    auto reap_safe_retired = [&]() {
        if (retired_.empty()) return;
        size_t rw = 0;
        for (size_t ri = 0; ri < retired_.size(); ++ri) {
            const auto& r = retired_[ri];
            if (r.retire_frame + 4u <= cur_frame_) {
                if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
                if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
                if (r.view || r.view2) ++view_destroy_epoch_;
                if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
                if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
            } else {
                retired_[rw++] = r;
            }
        }
        if (rw != retired_.size()) {
            retired_.resize(rw);
            ++generation_;
        }
    };

    if (cls < kSlabClasses) {
        if (try_take_from_slab()) return true;
        uint64_t dm_largest = 0;
#ifndef MARIACHII_HOST_BUILD
        uint64_t free = 0, largest = 0;
        const bool have_dm = platform::MemoryAccount::QueryImageHeadroom(free, &largest);
        if (have_dm) dm_largest = largest;
        if (have_dm && free < (960ull << 20)) {
            const uint64_t start = platform::NowNs();
            auto finish = [&](bool denied) {
                platform::MemoryAccount::RecordImageReclaim(platform::NowNs() - start, denied);
            };
            // Repeat the scan only if the frame, retirement set or slab occupancy
            // changed. Always retry compatible blocks and check current physical DM.
            const bool scan = last_slab_reap_frame_ != cur_frame_ ||
                              last_slab_reap_generation_ != generation_ ||
                              last_slab_reap_used_ != slab_used_bytes_;
            if (scan) reap_safe_retired();
            if (try_take_from_slab(largest < SlabTotalBytes(cls) || free < (256ull << 20))) {
                finish(false);
                return true;
            }
            if (scan) {
                const auto old_total = slab_total_bytes_;
                ReleaseEmptySlabs(false, 16u);
                // A capped release can leave more empty slabs for the next retry.
                last_slab_reap_frame_ = old_total == slab_total_bytes_ ? cur_frame_ : UINT32_MAX;
                last_slab_reap_generation_ = generation_;
                last_slab_reap_used_ = slab_used_bytes_;
                if (platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
            }
            if (free < (256ull << 20) && ReleaseUnusedAstcWorkspace() &&
                platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
            if (free < (256ull << 20) && vram_bytes_ > (1152ull << 20) &&
                (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 90u)) {
                const bool hard_dm_low = free < (144ull << 20);
                EvictStale(hard_dm_low ? 300u : 600u, /*emergency_lru=*/hard_dm_low);
                reap_safe_retired();
                if (try_take_from_slab(true)) {
                    finish(false);
                    return true;
                }
                ReleaseEmptySlabs(false, 16u);
                if (platform::MemoryAccount::QueryImageHeadroom(free, &largest)) dm_largest = largest;
            }
            const bool denied = free < platform::MemoryAccount::GpuRequest::kCommandReserve;
            finish(denied);
            if (denied) {
                dm_reserve_hit_frame_ = cur_frame_;
                return false;
            }
        }
#endif
        // Allocate a fresh homogeneous slab for this size class (tightened <= 2 MiB / 1x exact-fit
        // below 10 GiB DM Free and capped to largest contiguous Direct Memory extent when fragmented).
        uint64_t slab_dm_free = UINT64_MAX;
#ifndef MARIACHII_HOST_BUILD
        if (have_dm) {
            slab_dm_free = free;
        } else {
            uint64_t cf = UINT64_MAX;
            if (platform::GetCachedDmStats(&cf)) slab_dm_free = cf;
        }
#endif
        uint64_t slab_sz = EffectiveSlabBytes(cls, slab_dm_free);
        uint64_t blk_sz = SlabBlockBytes(cls);
        uint32_t total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
        if (dm_largest >= blk_sz && dm_largest < slab_sz && total_blks > 1u) {
            const uint32_t fit_blks = static_cast<uint32_t>(dm_largest / blk_sz);
            if (fit_blks >= 1u && fit_blks < total_blks) {
                total_blks = fit_blks;
                slab_sz = blk_sz * total_blks;
            }
        }
        if (total_blks == 1u)
            slab_sz = blk_sz = ImageStride(cls, total_blks, ireq.size, ireq.alignment);
        VkMemoryAllocateInfo sai{};
        sai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        sai.allocationSize = slab_sz;
        sai.memoryTypeIndex = mt;
        VkDeviceMemory smem = VK_NULL_HANDLE;
        VkResult sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
        if (sr != VK_SUCCESS) {
            reap_safe_retired();
            if (try_take_from_slab(true)) return true;
            ReleaseEmptySlabs(false);
            sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
            if (sr != VK_SUCCESS && total_blks > 1u) {
                // Retry with an integral number of blocks, even for small or non-power-of-two bins.
                slab_sz = blk_sz * std::max<uint64_t>(1u, std::min<uint64_t>(total_blks / 2u, 1048576u / blk_sz));
                total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
                if (total_blks == 1u)
                    slab_sz = blk_sz = ImageStride(cls, total_blks, ireq.size, ireq.alignment);
                sai.allocationSize = slab_sz;
                sr = ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, total_blks > 1u);
            }
        }
        if (sr == VK_SUCCESS && smem != VK_NULL_HANDLE) {
            size_t si = slabs_.size();
            for (size_t k = 0; k < slabs_.size(); ++k) {
                if (slabs_[k].memory == VK_NULL_HANDLE) {
                    si = k;
                    break;
                }
            }
            if (si == slabs_.size()) slabs_.push_back({});
            auto& sl = slabs_[si];
            sl.memory = smem;
            sl.slab_bytes = slab_sz;
            sl.block_bytes = blk_sz;
            sl.mem_type = mt;
            sl.size_class = cls;
            sl.total_blocks = total_blks;
            sl.used_blocks = 1u; // reserve block 0 immediately
            sl.free_mask[0] = (total_blks >= 64u) ? ~1ull : (((1ull << total_blks) - 1ull) & ~1ull);
            sl.free_mask[1] = (total_blks > 64u)
                                  ? ((total_blks >= 128u) ? ~0ull : ((1ull << (total_blks - 64u)) - 1ull))
                                  : 0ull;
            sl.draining = false;
            slab_total_bytes_ += slab_sz;
            slab_used_bytes_ += blk_sz;
            SyncMemoryAccount();
            *out_mem = smem;
            *out_offset = 0ull;
            *out_slab_id = static_cast<int32_t>(si);
            *out_alloc_bytes = blk_sz;
            *out_mem_type = mt;
            return true;
        }
        // Slab allocation failed under tight Direct Memory: fall through to exact-size direct alloc
    }

    VkMemoryAllocateInfo iai{};
    iai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    iai.allocationSize = ireq.size;
    iai.memoryTypeIndex = mt;
#ifndef MARIACHII_HOST_BUILD
    {
        uint64_t cached_free = 0;
        if (platform::MemoryAccount::QueryImageHeadroom(cached_free) &&
            cached_free < 192ull * 1024 * 1024) {
            reap_safe_retired();
            ReleaseEmptySlabs(false);
            if (cls < kSlabClasses && try_take_from_slab(true)) return true;
            platform::MemoryAccount::QueryImageHeadroom(cached_free);
            if (ReleaseUnusedAstcWorkspace()) platform::MemoryAccount::QueryImageHeadroom(cached_free);
            if (cached_free < 160ull * 1024 * 1024 && vram_bytes_ > (1152ull << 20)) {
                const bool hard_dm_low = cached_free < (144ull << 20);
                EvictStale(hard_dm_low ? 180u : 300u, /*emergency_lru=*/hard_dm_low);
                reap_safe_retired();
                if (cls < kSlabClasses && try_take_from_slab(true)) return true;
                ReleaseEmptySlabs(false);
                platform::MemoryAccount::QueryImageHeadroom(cached_free);
            }
            if (cached_free < platform::MemoryAccount::GpuRequest::kCommandReserve) {
                dm_reserve_hit_frame_ = cur_frame_;
                return false;
            }
        }
    }
#endif
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) != VK_SUCCESS) {
        reap_safe_retired();
        ReleaseEmptySlabs(false);
        if (cls < kSlabClasses && try_take_from_slab()) return true;
        (void)ReleaseUnusedAstcWorkspace();
        if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) != VK_SUCCESS) {
            if (oom_wait_idle_frame_ != cur_frame_) {
                oom_wait_idle_frame_ = cur_frame_;
                if (retired_.empty()) {
                    EvictStale(45u, /*emergency_lru=*/true);
                }
                if (!retired_.empty()) {
                    ctx_->LockQueue();
                    ctx_->WaitDevice();
                    ctx_->UnlockQueue();
                    ReapAllRetired();
                    ReleaseEmptySlabs(false);
                    if (cls < kSlabClasses && try_take_from_slab()) return true;
                    if (ctx_->AllocateMemory(ctx_->device, &iai, nullptr, &mem) == VK_SUCCESS) {
                        dedicated_vram_bytes_ += ireq.size;
                        SyncMemoryAccount();
                        *out_mem = mem;
                        *out_offset = 0ull;
                        *out_slab_id = -1;
                        *out_alloc_bytes = ireq.size;
                        *out_mem_type = mt;
                        return true;
                    }
                }
            }
            return false;
        }
    }
    dedicated_vram_bytes_ += ireq.size;
    SyncMemoryAccount();
    *out_mem = mem;
    *out_offset = 0ull;
    *out_slab_id = -1;
    *out_alloc_bytes = ireq.size;
    *out_mem_type = mt;
    return true;
}

void TextureCache::ReturnImageMem(VkDeviceMemory mem, uint64_t mem_offset, int32_t slab_id,
                                  uint64_t alloc_bytes, uint32_t /*mem_type*/) {
    if (!mem) return;
    if (slab_id >= 0 && static_cast<size_t>(slab_id) < slabs_.size()) {
        auto& sl = slabs_[static_cast<size_t>(slab_id)];
        if (sl.memory == mem && sl.block_bytes > 0u) {
            const uint32_t blk = static_cast<uint32_t>(mem_offset / sl.block_bytes);
            if (blk < sl.total_blocks) {
                const uint64_t bit = 1ull << (blk & 63u);
                if ((sl.free_mask[blk >> 6] & bit) == 0ull) {
                    sl.free_mask[blk >> 6] |= bit;
                    if (sl.used_blocks > 0u) --sl.used_blocks;
                    if (slab_used_bytes_ >= sl.block_bytes) slab_used_bytes_ -= sl.block_bytes;
                    else slab_used_bytes_ = 0;
                    SyncMemoryAccount();
                }
            }
        }
        return;
    }
    if (dedicated_vram_bytes_ >= alloc_bytes) dedicated_vram_bytes_ -= alloc_bytes;
    else dedicated_vram_bytes_ = 0;
    ctx_->FreeMemory(ctx_->device, mem, nullptr);
    SyncMemoryAccount();
}

void TextureCache::ReapAllRetired() {
    if (!ctx_ || !ctx_->device) return;
    if (!retired_.empty()) {
        ++generation_;
        ++view_destroy_epoch_;
    }
    for (auto& r : retired_) {
        if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
        if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
        if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
        if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
    }
    retired_.clear();
    for (auto& rs : retired_staging_) {
        if (rs.buf) rs.buf->Shutdown();
    }
    retired_staging_.clear();
    ReleaseEmptySlabs(false);
}

void TextureCache::ReapRetired() {
    if (!ctx_ || !ctx_->device) return;
    bool dm_tight = false;
    bool dm_want_headroom = false;
#ifndef MARIACHII_HOST_BUILD
    uint64_t dm_free = 0, dm_largest = 0;
    if (platform::GetCachedDmStats(&dm_free, &dm_largest)) {
        const uint64_t now_ns = platform::NowNs();
        const uint64_t elapsed_sec =
            (init_ns_ != 0ull && now_ns > init_ns_) ? ((now_ns - init_ns_) / 1'000'000'000ull) : 0ull;
        const auto policy = HOT_PARAM(scene_residency);
        const bool gameplay_active = (cur_frame_ > adaptive_grace_until_frame_) &&
            (elapsed_sec >= 85ull || memory::SceneResidency::Early(steady_rendering_, dm_free, dm_largest, policy));
        const uint64_t dm_low_bytes = memory::SceneResidency::TextureLimits(
            steady_rendering_, gameplay_active, dm_largest, vram_bytes_, soft_vram_budget_bytes_,
            HOT_PARAM(dm_pressure_low_mib), HOT_PARAM(dm_pressure_high_mib), policy).low;
        dm_tight = (dm_free < 512ull * 1024 * 1024 || dm_largest < 32ull * 1024 * 1024);
        dm_want_headroom = gameplay_active ? (dm_free < dm_low_bytes) : (dm_free < 5632ull * 1024 * 1024);
    }
#endif
    if (!retired_staging_.empty()) {
        size_t w = 0;
        for (size_t i = 0; i < retired_staging_.size(); ++i) {
            if (retired_staging_[i].retire_frame + 4u <= cur_frame_) {
                if (retired_staging_[i].buf) retired_staging_[i].buf->Shutdown();
            } else {
                if (w != i) retired_staging_[w] = std::move(retired_staging_[i]);
                ++w;
            }
        }
        retired_staging_.resize(w);
    }
    if (!retired_.empty()) {
        // Returning slab-backed blocks flips 1 bit (zero syscalls), so drain them immediately
        // once GPU-quiescent so area transitions never stall with hundreds of MiB pinned in retired_.
        const uint32_t reap_pace = HOT_PARAM(tex_reap_pace);
        const uint32_t kMaxDirectReaps = (dm_tight || retired_.size() > 64u) ? reap_pace : std::min<uint32_t>(8u, reap_pace);
        const uint32_t kMaxSlabReaps = 2048u;
        const uint32_t safe_delay = dm_tight ? 3u : 4u;
        uint32_t direct_reaped = 0;
        uint32_t slab_reaped = 0;
        size_t write = 0;
        for (size_t i = 0; i < retired_.size(); ++i) {
            const auto& r = retired_[i];
            const bool is_slab = (r.slab_id >= 0);
            const bool can_reap = is_slab ? (slab_reaped < kMaxSlabReaps) : (direct_reaped < kMaxDirectReaps);
            if (can_reap && r.retire_frame + safe_delay <= cur_frame_) {
                if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
                if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
                if (r.view || r.view2) ++view_destroy_epoch_;
                if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
                if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
                if (is_slab) ++slab_reaped;
                else ++direct_reaped;
            } else {
                retired_[write++] = r;
            }
        }
        // Eviction/migration/invalidation already bumped generation_ when removing live entries,
        // and destroying VkImageView handles above already bumped view_destroy_epoch_ for cis_epoch.
        // Avoid flushing DrawBindingPlan caches again 4 frames later during deferred reaping.
        (void)slab_reaped;
        (void)direct_reaped;
        retired_.resize(write);
    }
    if ((dm_tight || dm_want_headroom) && SlabFreeBytes() >= 16ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/false, /*max_free=*/64u);
    } else if (SlabFreeBytes() >= 128ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/32u);
    } else if (SlabFreeBytes() >= 32ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/2u);
    } else if (SlabFreeBytes() >= 16ull * 1024 * 1024) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/true, /*max_free=*/1u);
    }
}

uint32_t TextureCache::InvalidateRanges(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ctx_ || !ctx_->device || !ranges || count == 0) return 0u;
    if (!sparse_arrays_.empty() || !sparse_volumes_.empty()) {
        NotifySparseRangesMapped(ranges, count);
    }
    if (entries_.size() <= kReservedTextures) return 0u;
    uint64_t min_r0 = UINT64_MAX;
    uint64_t max_r1 = 0ull;
    for (size_t r = 0; r < count; ++r) {
        const uint64_t r0 = ranges[r].first;
        const uint64_t r1 = r0 + ranges[r].second;
        if (r0 < min_r0) min_r0 = r0;
        if (r1 > max_r1) max_r1 = r1;
    }
    uint32_t inv = 0;
    for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
        auto& e = entries_[i];
        if (e.gpu_va == 0 || e.gpu_va >= max_r1 || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0) continue;
        const uint64_t span = (e.guest_bytes > 0) ? e.guest_bytes : (e.alloc_bytes > 0 ? e.alloc_bytes : 4096ull);
        const uint64_t e_end = e.gpu_va + span;
        if (e_end <= min_r0) continue;
        bool hit = false;
        for (size_t r = 0; r < count; ++r) {
            const uint64_t r0 = ranges[r].first;
            const uint64_t r1 = r0 + ranges[r].second;
            if (e.gpu_va < r1 && e_end > r0) {
                hit = true;
                break;
            }
        }
        if (hit) {
            if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
                if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                else vram_bytes_ = 0;
            }
            FreeCpuShadow(e);
            e = {};
            pending_free_slots_.push_back(static_cast<uint32_t>(i));
            if (active_count_ > 0) --active_count_;
            ++inv;
        }
    }
    if (inv > 0) {
        ++generation_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return inv;
}

void TextureCache::NotifySparseRangesMapped(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ranges || count == 0 || (sparse_arrays_.empty() && sparse_volumes_.empty())) return;
    uint64_t min_r0 = UINT64_MAX;
    uint64_t max_r1 = 0ull;
    for (size_t r = 0; r < count; ++r) {
        const uint64_t r0 = ranges[r].first;
        const uint64_t r1 = r0 + ranges[r].second;
        if (r0 < min_r0) min_r0 = r0;
        if (r1 > max_r1) max_r1 = r1;
    }
    for (auto& sa : sparse_arrays_) {
        if (sa.image == VK_NULL_HANDLE || sa.src_layer_stride == 0 || sa.eff_layers == 0) continue;
        const uint64_t sa_end = sa.gpu_va + static_cast<uint64_t>(sa.eff_layers) * sa.src_layer_stride;
        if (sa.gpu_va >= max_r1 || sa_end <= min_r0) continue;
        for (size_t r = 0; r < count; ++r) {
            const uint64_t r0 = ranges[r].first;
            const uint64_t r1 = r0 + ranges[r].second;
            if (sa.gpu_va < r1 && sa_end > r0) {
                const uint64_t lo = (r0 > sa.gpu_va) ? (r0 - sa.gpu_va) : 0ull;
                const uint64_t hi = ((r1 < sa_end ? r1 : sa_end) - sa.gpu_va);
                const uint32_t l0 = static_cast<uint32_t>(lo / sa.src_layer_stride);
                uint32_t l1 = static_cast<uint32_t>((hi > 0 ? (hi - 1ull) : 0ull) / sa.src_layer_stride);
                if (l1 >= sa.eff_layers) l1 = sa.eff_layers - 1u;
                for (uint32_t l = l0; l <= l1 && l < sa.layer_dirty.size(); ++l) {
                    sa.layer_dirty[l] = 1u;
                }
                sa.needs_refresh = true;
                has_pending_sparse_ = true;
            }
        }
    }
    for (auto& sv : sparse_volumes_) {
        if (sv.image == VK_NULL_HANDLE || sv.total_src_bytes == 0ull) continue;
        const uint64_t sv_end = sv.gpu_va + sv.total_src_bytes;
        if (sv.gpu_va >= max_r1 || sv_end <= min_r0) continue;
        for (size_t r = 0; r < count; ++r) {
            MarkSparseVolumeRangeDirty(sv, ranges[r].first, ranges[r].first + ranges[r].second);
        }
    }
}

void TextureCache::EvictIfNeeded() {
    const uint32_t hot_soft_mib = HOT_PARAM(tex_vram_soft_mib);
    const uint64_t eff_soft_budget =
        (hot_soft_mib != hot::kDefaultHotConfig.tex_vram_soft_mib)
            ? (static_cast<uint64_t>(hot_soft_mib) << 20)
            : soft_vram_budget_bytes_;
    const uint64_t eff_hard_budget = std::max<uint64_t>(
        eff_soft_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_hard_mib)) << 20);
    const uint64_t eff_cap_budget = std::max<uint64_t>(
        eff_hard_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_cap_mib)) << 20);
#ifndef MARIACHII_HOST_BUILD
    uint64_t retired_bytes = 0;
    for (const auto& r : retired_) retired_bytes += r.alloc_bytes;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::TexRetired, retired_bytes);
    const uint64_t total_vram = vram_bytes_ + retired_bytes;
    // Dynamic PS5 Direct Memory headroom guard: keep >= 768-896 MiB of physical DM free at all times
    // so GuestMemory, A64 JIT, RADV pipeline compiles, and jumbo depth slots never starve when guest
    // heap working sets grow across large multi-save sessions.
    if (ReusePressure() >= 4u && cold_slab_drain_age_ < 3600u) {
        cold_slab_drain_age_ = std::min<uint32_t>(3600u, cold_slab_drain_age_ * 2u);
    } else if ((cur_frame_ & 255u) == 0u && ReusePressure() == 0u && cold_slab_drain_age_ > 360u) {
        cold_slab_drain_age_ = std::max<uint32_t>(360u, cold_slab_drain_age_ - 120u);
    }
    if (total_vram > 384ull * 1024 * 1024 || SlabFreeBytes() > 64ull * 1024 * 1024) {
        const auto budget = platform::MemoryAccount::QueryDmBudget(cur_frame_);
        uint64_t dm_free = budget.free_bytes, dm_largest = budget.largest_free_bytes;
        if (budget.valid || platform::GetCachedDmStats(&dm_free, &dm_largest)) {
            if (dm_free < 144ull * 1024 * 1024) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (vram_bytes_ > 896ull * 1024 * 1024 &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 90u)) {
                    EvictStale(300u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                }
                return;
            } else if ((cur_frame_ & 15u) == 0u && dm_free < 320ull * 1024 * 1024) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (vram_bytes_ > 1280ull * 1024 * 1024 &&
                    (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 90u)) {
                    EvictStale(600u, /*emergency_lru=*/false);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                }
                return;
            } else if ((cur_frame_ & 31u) == 0u) {
                const uint64_t now_ns = platform::NowNs();
                const uint64_t elapsed_sec =
                    (init_ns_ != 0ull && now_ns > init_ns_) ? ((now_ns - init_ns_) / 1'000'000'000ull) : 0ull;
                const auto policy = HOT_PARAM(scene_residency);
                const bool gameplay_active = (cur_frame_ > adaptive_grace_until_frame_) &&
                    (elapsed_sec >= 85ull || memory::SceneResidency::Early(steady_rendering_, dm_free, dm_largest, policy));
                const auto [dm_low_bytes, dm_high_bytes] = memory::SceneResidency::TextureLimits(
                    steady_rendering_, gameplay_active, dm_largest, total_vram, eff_soft_budget,
                    HOT_PARAM(dm_pressure_low_mib), HOT_PARAM(dm_pressure_high_mib), policy);
                const bool soft_pressure = gameplay_wm_.Update(dm_free, gameplay_active, dm_low_bytes, dm_high_bytes);
                const uint64_t slab_free_bytes = SlabFreeBytes();
                if (soft_pressure) {
                    ReapRetired();
                    if (slab_free_bytes > 16ull * 1024 * 1024) {
                        ReleaseEmptySlabs(/*keep_one_per_class=*/false, /*max_free=*/48u);
                    }
                    const uint64_t trim_vram_floor =
                        gameplay_active
                            ? ((dm_free < (1536ull * 1024 * 1024))
                                   ? (768ull * 1024 * 1024)
                                   : ((dm_free < (2048ull * 1024 * 1024)) ? (1024ull * 1024 * 1024)
                                                                          : (1536ull * 1024 * 1024)))
                            : ((dm_free < (5632ull * 1024 * 1024)) ? (768ull * 1024 * 1024)
                                                                   : (1024ull * 1024 * 1024));
                    const bool reup_thrashing =
                        gameplay_active && dm_free >= (1280ull * 1024 * 1024) &&
                        (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
                    const uint32_t trim_cd = reup_thrashing
                                                 ? 120u
                                                 : ((vram_bytes_ > 1536ull * 1024 * 1024) ? 30u : 60u);
                    const bool relaxed_working_set =
                        (dm_free >= 4096ull * 1024 * 1024) ||
                        (vram_bytes_ < 1280ull * 1024 * 1024 && dm_free >= 3584ull * 1024 * 1024);
                    const uint32_t base_age = gameplay_wm_.EffectiveStaleAge(
                        dm_free, vram_bytes_, eff_soft_budget, adaptive_stale_.stale_age, gameplay_active, dm_low_bytes);
                    const bool steady = steady_rendering_ && (policy & 4u);
                    const bool allow_reuse = AllowReuse(gameplay_active, dm_free, dm_largest,
                                                        SlabFreeBytes(), total_vram, eff_soft_budget,
                                                        active_count_, steady);
                    const uint32_t cam_age = CameraReturnAge(base_age, allow_reuse, steady, dm_free,
                                                             dm_largest, total_vram, eff_soft_budget);
                    const uint32_t eff_stale_age = reup_thrashing ? std::max<uint32_t>(cam_age, 1200u) : cam_age;
                    if (vram_bytes_ > trim_vram_floor && cur_frame_ >= adaptive_stale_.backoff_until &&
                        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + trim_cd)) {
                        EvictStale(eff_stale_age, /*emergency_lru=*/false, allow_reuse);
                        ReapRetired();
                        ReleaseEmptySlabs(false, 48u);
                    }
                    const bool slab_fragmented = (SlabFreeBytes() > 160ull * 1024 * 1024);
                    const uint32_t eff_drain_age = relaxed_working_set
                                                       ? std::max<uint32_t>(cold_slab_drain_age_, 600u)
                                                       : std::min<uint32_t>(cold_slab_drain_age_, eff_stale_age);
                    if (!reup_thrashing &&
                        gameplay_wm_.AllowColdSlabDrain(dm_free, vram_bytes_, eff_soft_budget,
                                                        SlabFreeBytes(), gameplay_active, dm_low_bytes) &&
                        !slabs_.empty() &&
                        cur_frame_ >= adaptive_stale_.backoff_until &&
                        cur_frame_ >= last_cold_slab_drain_frame_ + 60u &&
                        cur_frame_ > 240u) {
                        struct ColdSlabInfo {
                            uint32_t max_frame = 0;
                            uint32_t live_cnt = 0;
                            uint32_t min_age = 300u;
                            bool sparse = false;
                            bool blocked = false;
                        };
                        std::vector<ColdSlabInfo> sinfo(slabs_.size());
                        for (size_t si = 0; si < slabs_.size(); ++si) {
                            const auto& sl = slabs_[si];
                            if (sl.memory == VK_NULL_HANDLE || sl.slab_bytes < 4ull * 1024 * 1024) {
                                sinfo[si].blocked = true;
                            } else {
                                const bool is_sparse = slab_fragmented && sl.total_blocks > 0u &&
                                                       sl.used_blocks * 2u <= sl.total_blocks;
                                sinfo[si].sparse = is_sparse;
                                sinfo[si].min_age = is_sparse ? std::min<uint32_t>(eff_drain_age, 360u)
                                                              : eff_drain_age;
                                if (cur_frame_ <= sinfo[si].min_age) sinfo[si].blocked = true;
                            }
                        }
                        for (const auto& r : retired_) {
                            if (r.slab_id >= 0 && static_cast<size_t>(r.slab_id) < sinfo.size() &&
                                r.retire_frame + 4u > cur_frame_) {
                                sinfo[static_cast<size_t>(r.slab_id)].blocked = true;
                            }
                        }
                        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                            const auto& e = entries_[i];
                            if (e.gpu_va == 0 || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= sinfo.size()) continue;
                            auto& inf = sinfo[static_cast<size_t>(e.slab_id)];
                            if (inf.blocked) continue;
                            if (e.last_frame + inf.min_age >= cur_frame_ ||
                                (allow_reuse && KeepReused(e, cur_frame_))) {
                                inf.blocked = true;
                            } else {
                                ++inf.live_cnt;
                                if (e.last_frame > inf.max_frame) inf.max_frame = e.last_frame;
                            }
                        }
                        struct DrainCand {
                            uint32_t occ_permille;
                            uint32_t max_frame;
                            size_t slab_id;
                        };
                        std::vector<DrainCand> cold_slabs;
                        for (size_t si = 0; si < sinfo.size(); ++si) {
                            if (!sinfo[si].blocked && sinfo[si].live_cnt > 0u) {
                                const auto& sl = slabs_[si];
                                const uint32_t occ = (sl.total_blocks > 0u)
                                                         ? static_cast<uint32_t>((sl.used_blocks * 1000ull) / sl.total_blocks)
                                                         : 1000u;
                                cold_slabs.push_back({occ, sinfo[si].max_frame, si});
                            }
                        }
                        if (!cold_slabs.empty()) {
                            std::sort(cold_slabs.begin(), cold_slabs.end(),
                                      [](const DrainCand& a, const DrainCand& b) {
                                          if (a.occ_permille != b.occ_permille) return a.occ_permille < b.occ_permille;
                                          return a.max_frame < b.max_frame;
                                      });
                            const size_t max_drain = (dm_free < 3072ull * 1024 * 1024 || slab_fragmented) ? 12u : 4u;
                            const size_t drain_n = std::min<size_t>(cold_slabs.size(), max_drain);
                            std::vector<uint8_t> target_slab(slabs_.size(), 0u);
                            for (size_t k = 0; k < drain_n; ++k) target_slab[cold_slabs[k].slab_id] = 1u;
                            uint32_t drained = 0;
                            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                                auto& e = entries_[i];
                                if (e.gpu_va != 0 && e.slab_id >= 0 &&
                                    static_cast<size_t>(e.slab_id) < target_slab.size() &&
                                    target_slab[static_cast<size_t>(e.slab_id)] != 0u) {
                                    if (e.image) {
                                        RememberEviction(e);
                                    }
                                    if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                                        const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
                                        retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                                            e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
                                        if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                                        else vram_bytes_ = 0;
                                    }
                                    FreeCpuShadow(e);
                                    e = {};
                                    pending_free_slots_.push_back(static_cast<uint32_t>(i));
                                    if (active_count_ > 0) --active_count_;
                                    ++drained;
                                }
                            }
                            if (drained > 0u) {
                                last_cold_slab_drain_frame_ = cur_frame_;
                                ++generation_;
                                hash_slots_.assign(kHashBuckets, -1);
                                for (size_t i = 0; i < entries_.size(); ++i) {
                                    const auto& e = entries_[i];
                                    if (e.gpu_va == 0) continue;
                                    uint32_t h = HashKey(e.gpu_va, e.width, e.height, e.view_key) & (kHashBuckets - 1);
                                    for (uint32_t p = 0; p < kHashBuckets; ++p) {
                                        if (hash_slots_[h] < 0) {
                                            hash_slots_[h] = static_cast<int32_t>(i);
                                            break;
                                        }
                                        h = (h + 1) & (kHashBuckets - 1);
                                    }
                                }
                                ReapRetired();
                                ReleaseEmptySlabs(false, 16u);
                            }
                        }
                    }
                } else {
                    // Steady gameplay with >= 1536 MiB DM free and VRAM within budget: avoid
                    // 300-frame eviction churn; only release empty slabs or gently prune >30s idle
                    // entries when slab slack > 192 MiB or VRAM exceeds soft budget.
                    if ((dm_largest < 32ull * 1024 * 1024 && slab_free_bytes > 64ull * 1024 * 1024) ||
                        slab_free_bytes > 192ull * 1024 * 1024) {
                        ReapRetired();
                        ReleaseEmptySlabs(/*keep_one_per_class=*/(vram_bytes_ >= 256ull * 1024 * 1024),
                                          /*max_free=*/16u);
                    }
                    if (gameplay_wm_.AllowColdSlabDrain(dm_free, vram_bytes_, eff_soft_budget,
                                                        SlabFreeBytes(), gameplay_active, dm_low_bytes) &&
                        cur_frame_ >= adaptive_stale_.backoff_until &&
                        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 120u)) {
                        const uint32_t eff_stale_age = gameplay_wm_.EffectiveStaleAge(
                            dm_free, vram_bytes_, eff_soft_budget, adaptive_stale_.stale_age, gameplay_active, dm_low_bytes);
                        EvictStale(eff_stale_age, /*emergency_lru=*/false);
                        ReapRetired();
                        ReleaseEmptySlabs(true, 16u);
                    }
                }
            }
        }
    }
    // Loading-screen / map-unload reclaim: aggressive 120-frame / 50%-stale sweep only when Direct
    // Memory is genuinely tight (< 768 MiB free); when gigabytes of DM are free, avoid mid-streaming
    // texture wipeouts by requiring 75% of VRAM untouched for >= 360 frames (6-12 s).
    if ((cur_frame_ & 31u) == 0u && vram_bytes_ > 384ull * 1024 * 1024 &&
        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 60u)) {
        const auto dm_b = platform::MemoryAccount::QueryDmBudget(cur_frame_);
        uint64_t dm_f = dm_b.free_bytes, dm_l = dm_b.largest_free_bytes;
        const bool dm_known = dm_b.valid || platform::GetCachedDmStats(&dm_f, &dm_l);
        const bool dm_tight = !dm_known || dm_f < (768ull * 1024 * 1024);
        const uint32_t stale_age = dm_tight ? 120u : 360u;
        const uint64_t need_stale = dm_tight
            ? std::max<uint64_t>(384ull * 1024 * 1024, vram_bytes_ / 2ull)
            : std::max<uint64_t>(512ull * 1024 * 1024, (vram_bytes_ * 3ull) / 4ull);
        if (dm_tight || vram_bytes_ > (eff_soft_budget * 3ull) / 4ull) {
            uint64_t stale_bytes = 0;
            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                const auto& e = entries_[i];
                if (e.gpu_va != 0 && e.last_frame + stale_age < cur_frame_) {
                    uint64_t eb = e.alloc_bytes;
                    if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
                        eb += sparse_arrays_[static_cast<size_t>(e.sparse_idx)].bound_bytes;
                    } else if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
                        eb += sparse_volumes_[static_cast<size_t>(e.sparse_vol_idx)].bound_bytes;
                    }
                    stale_bytes += eb;
                    if (stale_bytes >= need_stale) break;
                }
            }
            if (stale_bytes >= need_stale) {
                EvictStale(stale_age, /*emergency_lru=*/false);
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                return;
            }
        }
    }
#endif
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResidencyPolicy)) {
        uint64_t pol_dm_free = UINT64_MAX;
        (void)platform::GetCachedDmStats(&pol_dm_free);
        bool hot_ok = false;
        uint32_t evict_mib = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ResidencyPolicy, hot::HotResidencyOps,
                                   hot::HotReaderId::RenderThread, score_evict_budget,
                                   hot_ok, evict_mib, pol_dm_free,
                                   static_cast<uint32_t>(vram_bytes_ >> 20));
        if (hot_ok && evict_mib > 0u &&
            (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 30u)) {
            EvictStale(300u, /*emergency_lru=*/(pol_dm_free < 512ull * 1024 * 1024));
            ReapRetired();
            ReleaseEmptySlabs(false, 16u);
            return;
        }
    }
#endif
    if (vram_bytes_ > eff_cap_budget &&
        (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 15u)) {
        EvictStale(60u, /*emergency_lru=*/true);
    } else if (vram_bytes_ > eff_hard_budget &&
               (last_evict_frame_ == UINT32_MAX || cur_frame_ >= last_evict_frame_ + 15u)) {
        EvictStale(180u);
    } else if (vram_bytes_ > eff_soft_budget || active_count_ >= kMaxTextures - 256u) {
        EvictStale();
    }
}

void TextureCache::RankStale(bool protect_reused) {
    for (auto& slab : slabs_) {
        slab.cold_blocks = 0;
        slab.newest_cold = 0;
        slab.recently_reused = false;
    }
    for (auto& c : stale_candidates_) {
        const auto& e = entries_[c.index];
        const bool recent = protect_reused && KeepReused(e, cur_frame_);
        c.rank = recent ? 2048u : 0u;
        c.last_use = e.last_frame;
        c.group = 0;
        if (static_cast<size_t>(e.slab_id) >= slabs_.size()) continue;
        auto& slab = slabs_[e.slab_id];
        ++slab.cold_blocks;
        slab.newest_cold = std::max(slab.newest_cold, e.last_frame);
        slab.recently_reused |= recent;
    }
    for (auto& c : stale_candidates_) {
        const auto& e = entries_[c.index];
        if (static_cast<size_t>(e.slab_id) >= slabs_.size()) continue;
        const auto& slab = slabs_[e.slab_id];
        const uint32_t occupancy = slab.total_blocks ? slab.used_blocks * 1000u / slab.total_blocks : 1000u;
        if (slab.used_blocks && slab.cold_blocks == slab.used_blocks) {
            // Keep every fully cold slab together. Alternating equal occupancy
            // slabs can leave no block releasable when the target is reached.
            c.rank = (slab.recently_reused ? 2048u : 0u) + 1u + occupancy;
            c.last_use = slab.newest_cold;
            c.group = static_cast<uint32_t>(e.slab_id);
        } else {
            c.rank += 1024u + occupancy;
        }
    }
    std::sort(stale_candidates_.begin(), stale_candidates_.end(),
              [](const StaleCandidate& a, const StaleCandidate& b) {
                  if (a.rank != b.rank) return a.rank < b.rank;
                  if (a.last_use != b.last_use) return a.last_use < b.last_use;
                  if (a.group != b.group) return a.group < b.group;
                  return a.index < b.index;
              });
}

void TextureCache::EvictStale(uint32_t override_max_age, bool emergency_lru, bool allow_reuse) {
    if (!ctx_ || !ctx_->device || entries_.size() <= kReservedTextures) return;
    const bool near_slot_cap = (active_count_ >= kMaxTextures - 256u);
    const uint32_t hot_soft_mib = HOT_PARAM(tex_vram_soft_mib);
    const uint64_t eff_soft_budget =
        (hot_soft_mib != hot::kDefaultHotConfig.tex_vram_soft_mib)
            ? (static_cast<uint64_t>(hot_soft_mib) << 20)
            : soft_vram_budget_bytes_;
    const uint64_t eff_hard_budget = std::max<uint64_t>(
        eff_soft_budget, static_cast<uint64_t>(HOT_PARAM(tex_vram_hard_mib)) << 20);
    const uint64_t mid_budget = eff_soft_budget +
        ((eff_hard_budget > eff_soft_budget) ? ((eff_hard_budget - eff_soft_budget) / 2ull) : (96ull * 1024 * 1024));
    const uint64_t hi_budget = eff_hard_budget;
    const uint32_t evict_cooldown = (vram_bytes_ > mid_budget) ? 30u : 60u;
    if (override_max_age == UINT32_MAX && last_evict_frame_ != 0u &&
        cur_frame_ < last_evict_frame_ + evict_cooldown && !near_slot_cap) return;
    last_evict_frame_ = cur_frame_;
    uint32_t max_age = (override_max_age != UINT32_MAX)
                           ? override_max_age
                           : ((vram_bytes_ > hi_budget)
                                  ? 120u
                                  : ((vram_bytes_ > mid_budget)
                                         ? 240u
                                         : ((near_slot_cap || vram_bytes_ > eff_soft_budget) ? 360u : 900u)));
#ifndef MARIACHII_PUBLIC_BUILD
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::ResidencyPolicy)) {
        uint64_t pol_dm_free = UINT64_MAX;
        (void)platform::GetCachedDmStats(&pol_dm_free);
        bool hot_ok = false;
        uint32_t ov_age = 0u;
        MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::ResidencyPolicy, hot::HotResidencyOps,
                                   hot::HotReaderId::RenderThread, pick_stale_age,
                                   hot_ok, ov_age, pol_dm_free,
                                   static_cast<uint32_t>(vram_bytes_ >> 20), max_age);
        if (hot_ok && ov_age > 0u) {
            max_age = std::clamp(ov_age, 15u, 3600u);
        }
    }
#endif
    if (override_max_age != UINT32_MAX || vram_bytes_ > eff_soft_budget) {
        ReleaseEmptySlabs(/*keep_one_per_class=*/(override_max_age == UINT32_MAX), /*max_free=*/2u);
    }
    uint64_t ev_dm_free = UINT64_MAX;
    const bool have_ev_dm = platform::GetCachedDmStats(&ev_dm_free);
    const bool dm_under_1g = have_ev_dm && ev_dm_free < kTexCreditFreeFloorBytes;
    const bool thrash_gentle = !emergency_lru && have_ev_dm && ev_dm_free >= (1280ull * 1024 * 1024) &&
                               (adaptive_stale_.win_sum > 16u || ReusePressure() >= 2u);
    const uint64_t target_free = emergency_lru
                                     ? ((override_max_age <= 45u) ? (256ull * 1024 * 1024) : (128ull * 1024 * 1024))
                                     : (thrash_gentle
                                            ? (96ull * 1024 * 1024)
                                            : ((override_max_age <= 240u)
                                                   ? (768ull * 1024 * 1024)
                                                   : ((override_max_age != UINT32_MAX)
                                                          ? (384ull * 1024 * 1024)
                                                          : ((vram_bytes_ > hi_budget) ? (384ull * 1024 * 1024)
                                                                                       : (256ull * 1024 * 1024)))));
    // Credit free bytes already sitting in slabs (above a 64 MiB working cushion) and in-flight retired
    // textures so bursty budget checks do not double-evict live scene textures.
    uint64_t retired_in_flight = 0;
    for (const auto& r : retired_) retired_in_flight += r.alloc_bytes;
    const uint64_t slab_free_now = SlabFreeBytes();
    const uint64_t slab_credit = (!near_slot_cap && !dm_under_1g && slab_free_now > 64ull * 1024 * 1024)
                                     ? (slab_free_now - 64ull * 1024 * 1024)
                                     : 0ull;
    uint64_t freed_bytes = near_slot_cap ? 0ull : (retired_in_flight + slab_credit);
    uint32_t evicted = 0;
    auto can_evict_sparse_array = [&](const CachedTexture& e, uint32_t min_age) -> bool {
        if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
            const auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
            const uint32_t eff_age = sa.use_sparse_vk ? std::max<uint32_t>(min_age, 8u) : min_age;
            return e.last_frame + eff_age < cur_frame_;
        }
        if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
            const uint32_t eff_age = std::max<uint32_t>(min_age, 8u);
            return e.last_frame + eff_age < cur_frame_;
        }
        return false;
    };
    auto evict_entry = [&](size_t i) {
        auto& e = entries_[i];
        if (e.image && e.gpu_va) {
            RememberEviction(e);
        }
        if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
            auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
            if (sa.use_sparse_vk) {
                // Guaranteed GPU-quiescent (last_frame + 8 < cur_frame_); destroy view & image strictly
                // before freeing bound sparse VkDeviceMemory blocks.
                if (e.view != VK_NULL_HANDLE) {
                    ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
                    e.view = VK_NULL_HANDLE;
                    ++view_destroy_epoch_;
                }
                if (e.image != VK_NULL_HANDLE) {
                    ctx_->DestroyImage(ctx_->device, e.image, nullptr);
                    e.image = VK_NULL_HANDLE;
                }
                for (auto& m : sa.layer_mem) {
                    if (m != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, m, nullptr);
                        m = VK_NULL_HANDLE;
                    }
                }
                sa.layer_mem.clear();
                if (sa.tail_mem != VK_NULL_HANDLE) {
                    ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                    sa.tail_mem = VK_NULL_HANDLE;
                }
                if (sa.zero_mem != VK_NULL_HANDLE) {
                    ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                    sa.zero_mem = VK_NULL_HANDLE;
                }
                if (sa.bind_fence != VK_NULL_HANDLE) {
                    ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                    sa.bind_fence = VK_NULL_HANDLE;
                }
                freed_bytes += sa.bound_bytes;
                if (vram_bytes_ >= sa.bound_bytes) vram_bytes_ -= sa.bound_bytes;
                else vram_bytes_ = 0;
                if (sparse_vram_bytes_ >= sa.bound_bytes) sparse_vram_bytes_ -= sa.bound_bytes;
                else sparse_vram_bytes_ = 0;
                sa.bound_bytes = 0;
                SyncMemoryAccount();
            } else {
                if (sparse_vram_bytes_ >= e.alloc_bytes) sparse_vram_bytes_ -= e.alloc_bytes;
                else sparse_vram_bytes_ = 0;
            }
            sa.image = VK_NULL_HANDLE;
            sa.needs_refresh = false;
            sa.layer_dirty.clear();
            sa.layer_bound.clear();
            sa.last_scan_frame = UINT32_MAX;
        }
        if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
            DestroySparseVolumeSlot(e.sparse_vol_idx, e, &freed_bytes);
            SyncMemoryAccount();
        }
        if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
            const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
            retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
            freed_bytes += e.alloc_bytes;
            if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
            else vram_bytes_ = 0;
        }
        FreeCpuShadow(e);
        e = {};
        pending_free_slots_.push_back(static_cast<uint32_t>(i));
        if (active_count_ > 0) --active_count_;
        ++evicted;
    };
    const uint32_t sparse_max_age = (override_max_age <= 240u) ? std::max<uint32_t>(override_max_age, 120u) : 360u;
    if (near_slot_cap || freed_bytes < target_free) {
        stale_candidates_.clear();
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (allow_reuse && !emergency_lru && !near_slot_cap && KeepReused(e, cur_frame_)) continue;
            if (e.gpu_va != 0 &&
                ((e.sparse_idx < 0 && e.sparse_vol_idx < 0 && e.last_frame + max_age < cur_frame_) ||
                 can_evict_sparse_array(e, sparse_max_age))) {
                stale_candidates_.push_back({static_cast<uint32_t>(i), 0, 0, 0});
            }
        }
        if (stale_candidates_.size() > 1u)
            RankStale(!emergency_lru && !near_slot_cap && have_ev_dm && !dm_under_1g);
        for (const auto& c : stale_candidates_) {
            if (!near_slot_cap && freed_bytes >= target_free) break;
            evict_entry(c.index);
        }
    }
    // Hard VRAM ceiling guard: only drop below soft_vram_budget_bytes_ (down to 896 MiB) under an
    // explicit DM emergency (emergency_lru=true); proactive stale reclaim (EvictIfNeeded) must never
    // thrash active scene textures that are below soft_vram_budget_bytes_.
    const bool dm_emergency = emergency_lru;
    const uint64_t emerg_step_floor =
        (override_max_age <= 45u)
            ? (576ull * 1024 * 1024)
            : ((vram_bytes_ > 192ull * 1024 * 1024)
                   ? std::max<uint64_t>(896ull * 1024 * 1024, vram_bytes_ - 192ull * 1024 * 1024)
                   : (896ull * 1024 * 1024));
    const uint64_t floor_budget = dm_emergency ? emerg_step_floor : eff_soft_budget;
    const uint64_t soft_target = floor_budget + 64ull * 1024 * 1024;
    const uint32_t lru_min_age =
        (override_max_age <= 16u) ? 8u : ((override_max_age <= 45u) ? 24u : (dm_emergency ? 120u : 180u));
    const uint32_t dense_lru_age =
        (override_max_age <= 16u) ? 16u : ((override_max_age <= 45u) ? 45u : (dm_emergency ? 90u : 180u));
    if (vram_bytes_ > hi_budget || (dm_emergency && vram_bytes_ > soft_target && freed_bytes < target_free)) {
        std::vector<std::pair<uint32_t, uint32_t>> lru;
        lru.reserve(entries_.size());
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va != 0 &&
                ((e.sparse_idx < 0 && e.sparse_vol_idx < 0 && e.last_frame + lru_min_age < cur_frame_) ||
                 can_evict_sparse_array(e, dense_lru_age))) {
                lru.push_back({e.last_frame, static_cast<uint32_t>(i)});
            }
        }
        std::sort(lru.begin(), lru.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
        for (const auto& kv : lru) {
            if (vram_bytes_ <= soft_target && freed_bytes >= target_free) break;
            if (vram_bytes_ <= floor_budget) break;
            evict_entry(kv.second);
        }
    }
    if (dm_emergency) {
        ReapRetired();
        const uint64_t total_before_drain = slab_total_bytes_;
        ReleaseEmptySlabs(false, 16u);
        // Whole-slab emergency drain: when scattered LRU evictions leave >=95% occupied slabs with 1-2 holes
        // (returning 0 bytes to PS5 Direct Memory), drain up to 4 whole cold >=4 MiB slabs whose newest
        // resident texture is >16 frames old so complete 4-32 MiB superpage slabs release immediately.
        if (total_before_drain - slab_total_bytes_ < 64ull * 1024 * 1024 &&
            vram_bytes_ > 576ull * 1024 * 1024 && !slabs_.empty()) {
            struct SlabAgeInfo {
                uint32_t max_frame = 0;
                uint32_t live_cnt = 0;
                bool blocked = false;
            };
            std::vector<SlabAgeInfo> sinfo(slabs_.size());
            for (size_t si = 0; si < slabs_.size(); ++si) {
                if (slabs_[si].memory == VK_NULL_HANDLE || slabs_[si].slab_bytes < 4ull * 1024 * 1024) {
                    sinfo[si].blocked = true;
                }
            }
            for (const auto& r : retired_) {
                if (r.slab_id >= 0 && static_cast<size_t>(r.slab_id) < sinfo.size() &&
                    r.retire_frame + 3u > cur_frame_) {
                    sinfo[static_cast<size_t>(r.slab_id)].blocked = true;
                }
            }
            const uint32_t slab_min_age = 180u;
            for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                const auto& e = entries_[i];
                if (e.gpu_va == 0 || e.slab_id < 0 || static_cast<size_t>(e.slab_id) >= sinfo.size()) continue;
                auto& inf = sinfo[static_cast<size_t>(e.slab_id)];
                if (inf.blocked) continue;
                if (e.last_frame + slab_min_age >= cur_frame_) {
                    inf.blocked = true;
                } else {
                    ++inf.live_cnt;
                    if (e.last_frame > inf.max_frame) inf.max_frame = e.last_frame;
                }
            }
            std::vector<std::pair<uint32_t, size_t>> cold_slabs;
            for (size_t si = 0; si < sinfo.size(); ++si) {
                if (!sinfo[si].blocked && sinfo[si].live_cnt > 0u) {
                    cold_slabs.push_back({sinfo[si].max_frame, si});
                }
            }
            if (!cold_slabs.empty()) {
                std::sort(cold_slabs.begin(), cold_slabs.end(),
                          [](const auto& a, const auto& b) { return a.first < b.first; });
                const size_t drain_n = std::min<size_t>(cold_slabs.size(), 6u);
                std::vector<uint8_t> target_slab(slabs_.size(), 0u);
                for (size_t k = 0; k < drain_n; ++k) target_slab[cold_slabs[k].second] = 1u;
                for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
                    const auto& e = entries_[i];
                    if (e.gpu_va != 0 && e.slab_id >= 0 &&
                        static_cast<size_t>(e.slab_id) < target_slab.size() &&
                        target_slab[static_cast<size_t>(e.slab_id)] != 0u) {
                        evict_entry(i);
                    }
                }
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
            }
        }
    }
    if (evicted > 0) {
        ++generation_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
        platform::Log("tex_cache: LRU evicted %u stale textures (active=%zu vram=%zu MiB slabs=%zu/%zu MiB reup=%u/%u age=%u matching=%u changed=%u unknown=%u)",
                      evicted, active_count_, vram_bytes_ / (1024u * 1024u),
                      slab_used_bytes_ / (1024u * 1024u), slab_total_bytes_ / (1024u * 1024u),
                      frame_reuploads_, adaptive_stale_.win_sum, adaptive_stale_.stale_age,
                      frame_matching_, frame_changed_, ReusePressure() - frame_matching_);
    }
}

uint32_t TextureCache::PurgeForSceneTransition() {
    if (!ctx_ || !ctx_->device) return 0u;
    uint32_t evicted = 0u;
    uint64_t freed_bytes = 0ull;
    if (entries_.size() > kReservedTextures) {
        for (size_t i = kReservedTextures; i < entries_.size(); ++i) {
            auto& e = entries_[i];
            if (e.gpu_va == 0 || e.last_frame + 2u >= cur_frame_) continue;
            if (e.sparse_idx >= 0 && static_cast<size_t>(e.sparse_idx) < sparse_arrays_.size()) {
                auto& sa = sparse_arrays_[static_cast<size_t>(e.sparse_idx)];
                if (sa.use_sparse_vk) {
                    if (e.view != VK_NULL_HANDLE) {
                        ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
                        e.view = VK_NULL_HANDLE;
                        ++view_destroy_epoch_;
                    }
                    if (e.image != VK_NULL_HANDLE) {
                        ctx_->DestroyImage(ctx_->device, e.image, nullptr);
                        e.image = VK_NULL_HANDLE;
                    }
                    for (auto& m : sa.layer_mem) {
                        if (m != VK_NULL_HANDLE) {
                            ctx_->FreeMemory(ctx_->device, m, nullptr);
                            m = VK_NULL_HANDLE;
                        }
                    }
                    sa.layer_mem.clear();
                    if (sa.tail_mem != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                        sa.tail_mem = VK_NULL_HANDLE;
                    }
                    if (sa.zero_mem != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                        sa.zero_mem = VK_NULL_HANDLE;
                    }
                    if (sa.bind_fence != VK_NULL_HANDLE) {
                        ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                        sa.bind_fence = VK_NULL_HANDLE;
                    }
                    freed_bytes += sa.bound_bytes;
                    if (vram_bytes_ >= sa.bound_bytes) vram_bytes_ -= sa.bound_bytes;
                    else vram_bytes_ = 0;
                    if (sparse_vram_bytes_ >= sa.bound_bytes) sparse_vram_bytes_ -= sa.bound_bytes;
                    else sparse_vram_bytes_ = 0;
                    sa.bound_bytes = 0;
                } else {
                    if (sparse_vram_bytes_ >= e.alloc_bytes) sparse_vram_bytes_ -= e.alloc_bytes;
                    else sparse_vram_bytes_ = 0;
                }
                sa.image = VK_NULL_HANDLE;
                sa.needs_refresh = false;
                sa.layer_dirty.clear();
                sa.layer_bound.clear();
                sa.last_scan_frame = UINT32_MAX;
            }
            if (e.sparse_vol_idx >= 0 && static_cast<size_t>(e.sparse_vol_idx) < sparse_volumes_.size()) {
                DestroySparseVolumeSlot(e.sparse_vol_idx, e, &freed_bytes);
            }
            if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                const uint32_t ret_f = (e.last_frame <= cur_frame_) ? e.last_frame : cur_frame_;
                retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id,
                                    e.alloc_bytes, e.mem_type, ret_f, e.view_2d_array});
                freed_bytes += e.alloc_bytes;
                if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                else vram_bytes_ = 0;
            }
            FreeCpuShadow(e);
            e = {};
            pending_free_slots_.push_back(static_cast<uint32_t>(i));
            if (active_count_ > 0) --active_count_;
            ++evicted;
        }
    }
    if (evicted > 0u) {
        ++generation_;
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& e = entries_[i];
            if (e.gpu_va == 0) continue;
            size_t slot = HashKey(e.gpu_va, e.width, e.height, e.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    has_pending_sparse_ = false;
    for (const auto& sa : sparse_arrays_) {
        if (sa.image != VK_NULL_HANDLE && sa.needs_refresh) {
            has_pending_sparse_ = true;
            break;
        }
    }
    if (!has_pending_sparse_) {
        for (const auto& sv : sparse_volumes_) {
            if (sv.image != VK_NULL_HANDLE && sv.needs_refresh) {
                has_pending_sparse_ = true;
                break;
            }
        }
    }
    ReapAllRetired();
    ReleaseEmptySlabs(/*keep_one_per_class=*/false);
    // Reset cross-map eviction/reupload history so recycled GPU VAs on the next map are never
    // miscounted as thrashing reuploads that ratchet stale_age up to 780-840 frames!
    evicted_views_.assign(kHashBuckets, {});
    adaptive_stale_ = {};
    adaptive_stale_.backoff_until = cur_frame_ + 180u;
    cold_slab_drain_age_ = 360u;
    last_evict_frame_ = cur_frame_;
    transition_burst_until_frame_ = cur_frame_ + 120u;
    adaptive_grace_until_frame_ = cur_frame_ + 180u;
    SyncMemoryAccount();
    platform::Log("tex_cache: scene-transition purge evicted %u textures (%.1f MiB; active=%zu vram=%zu MiB slabs=%zu/%zu MiB)",
                  evicted, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                  active_count_, vram_bytes_ / (1024u * 1024u),
                  slab_used_bytes_ / (1024u * 1024u), slab_total_bytes_ / (1024u * 1024u));
    return evicted;
}

bool TextureCache::Init(VkContext* ctx, size_t staging_bytes) {
    ctx_ = ctx;
    entries_.clear();
    entries_.reserve(kMaxTextures);
    stale_candidates_.clear();
    stale_candidates_.reserve(256);
    views_.clear();
    views_.reserve(kMaxTextures);
    evicted_views_.assign(kHashBuckets, {});
    hash_slots_.assign(kHashBuckets, -1);
    free_slots_.clear();
    pending_free_slots_.clear();
    active_count_ = 0;
    cur_frame_ = 0;
    init_ns_ = platform::NowNs();
    gameplay_wm_ = {};
    steady_rendering_ = false;
    oom_wait_idle_frame_ = UINT32_MAX;
    dm_reserve_hit_frame_ = UINT32_MAX;
    last_slab_reap_frame_ = UINT32_MAX;
    vram_bytes_ = 0;
    if (!ctx_ || !ctx_->device) return false;

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (ctx_->CreateSampler(ctx_->device, &sci, nullptr, &sampler_) != VK_SUCCESS) {
        return false;
    }
    if (!EnsureScratchLinear(kBaseScratchBytes) || !EnsureScratchAstc(kBaseScratchBytes)) {
        return false;
    }
    if (!staging_.Init(ctx_, staging_bytes,
                       VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                       /*demand_sparse=*/true)) {
        return false;
    }
    staging_.SetQuietFull(true);
    if (InitGpuAstc()) {
        platform::Log("tex_cache: GPU compute ASTC decoder + BC3 encoder ready (%ux%u batched atlas, %uMiB DEVICE_LOCAL BC3, stride=%zu)",
                      kAstcAtlasW, kAstcAtlasH, kBc3ScratchBytes >> 20, astc_dset_stride_);
    } else {
        platform::Log("tex_cache: GPU compute ASTC init failed; falling back to CPU ASTC");
    }
    // Pre-warm the persistent 4 MiB pre-zeroed transfer buffer & one 64 MiB Class-8 (4 x 16 MiB)
    // slab at boot so large dense 2048x2048x3 clipmap arrays allocate in <1 us with zero mid-frame
    // vkAllocateMemory / GPU VM mapping hitches.
    constexpr size_t kPrewarmZeroBytes = 8ull * 1024 * 1024;
    if (!zero_buf_ready_ && zero_buf_.Init(ctx_, kPrewarmZeroBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
        void* zp = nullptr;
        uint64_t zva = 0;
        if (zero_buf_.Allocate(kPrewarmZeroBytes, 16, &zp, &zva) && zp != nullptr) {
            std::memset(zp, 0, kPrewarmZeroBytes);
            zero_buf_.FlushWritten();
            zero_buf_ready_ = true;
        } else {
            zero_buf_.Shutdown();
        }
    }
#ifndef MARIACHII_HOST_BUILD
    {
        VkImageCreateInfo probe_ici{};
        probe_ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        probe_ici.imageType = VK_IMAGE_TYPE_2D;
        probe_ici.format = VK_FORMAT_BC7_UNORM_BLOCK;
        probe_ici.extent = {64, 64, 1};
        probe_ici.mipLevels = 1;
        probe_ici.arrayLayers = 1;
        probe_ici.samples = VK_SAMPLE_COUNT_1_BIT;
        probe_ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        probe_ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        VkImage probe_img = VK_NULL_HANDLE;
        if (ctx_->CreateImage(ctx_->device, &probe_ici, nullptr, &probe_img) == VK_SUCCESS) {
            VkMemoryRequirements preq{};
            ctx_->GetImageMemoryRequirements(ctx_->device, probe_img, &preq);
            ctx_->DestroyImage(ctx_->device, probe_img, nullptr);
            const uint32_t mt = ctx_->FindMemoryType(preq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            if (mt != UINT32_MAX) {
                const uint32_t cls = kSlabClasses - 1u;
                const uint64_t slab_sz = SlabTotalBytes(cls);
                const uint64_t blk_sz = SlabBlockBytes(cls);
                const uint32_t total_blks = static_cast<uint32_t>(slab_sz / blk_sz);
                for (uint32_t pw = 0; pw < 1u; ++pw) {
                    VkMemoryAllocateInfo sai{};
                    sai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
                    sai.allocationSize = slab_sz;
                    sai.memoryTypeIndex = mt;
                    VkDeviceMemory smem = VK_NULL_HANDLE;
                    if (ctx_->AllocateMemory(ctx_->device, &sai, nullptr, &smem, true) == VK_SUCCESS && smem != VK_NULL_HANDLE) {
                        MemSlab sl{};
                        sl.memory = smem;
                        sl.slab_bytes = slab_sz;
                        sl.block_bytes = blk_sz;
                        sl.mem_type = mt;
                        sl.size_class = cls;
                        sl.total_blocks = total_blks;
                        sl.used_blocks = 0u;
                        sl.free_mask[0] = (total_blks >= 64u) ? ~0ull : ((1ull << total_blks) - 1ull);
                        sl.free_mask[1] = 0ull;
                        slabs_.push_back(sl);
                        slab_total_bytes_ += slab_sz;
                    }
                }
                SyncMemoryAccount();
            }
        }
    }
#endif
    return true;
}

bool TextureCache::InitGpuAstc() {
    if (!ctx_ || !ctx_->device || !ctx_->CreateComputePipelines || !ctx_->CmdDispatch ||
        !ctx_->CmdPushConstants || !ctx_->CmdBindDescriptorBuffersEXT ||
        !ctx_->CmdSetDescriptorBufferOffsetsEXT || !ctx_->GetDescriptorEXT ||
        !ctx_->GetDescriptorSetLayoutSizeEXT || !ctx_->GetDescriptorSetLayoutBindingOffsetEXT ||
        !ctx_->CmdCopyImage) {
        return false;
    }
    if (!astc_desc_buf_.Init(ctx_, 16ull * 1024 * 1024,
                             VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT,
                             /*demand_sparse=*/true)) {
        ShutdownGpuAstc();
        return false;
    }
    // ASTC decoder pipeline (b0=STORAGE_BUFFER, b1=STORAGE_IMAGE, 48B push constants)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 2; dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &astc_dsl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, astc_dsl_, &astc_dset_size_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, astc_dsl_, 0, &astc_off_b0_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, astc_dsl_, 1, &astc_off_b1_);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48u};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &astc_dsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &astc_pl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      sizeof(kAstcDecoderSpv), kAstcDecoderSpv};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = astc_pl_;
        const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &astc_pipe_);
        ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
        if (vr != VK_SUCCESS || astc_pipe_ == VK_NULL_HANDLE) {
            ShutdownGpuAstc(); return false;
        }
    }
    // 4. BC3 encoder pipeline (b0=STORAGE_IMAGE, b1=STORAGE_BUFFER, 44B push constants)
    {
        VkDescriptorSetLayoutBinding b[2]{};
        b[0].binding = 0; b[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        b[0].descriptorCount = 1; b[0].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        b[1].binding = 1; b[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        b[1].descriptorCount = 1; b[1].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        VkDescriptorSetLayoutCreateInfo dci{};
        dci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        dci.bindingCount = 2; dci.pBindings = b;
        if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dci, nullptr, &bc3_dsl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, bc3_dsl_, &bc3_dset_size_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bc3_dsl_, 0, &bc3_off_b0_);
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, bc3_dsl_, 1, &bc3_off_b1_);
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 44u};
        VkPipelineLayoutCreateInfo plci{};
        plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        plci.setLayoutCount = 1; plci.pSetLayouts = &bc3_dsl_;
        plci.pushConstantRangeCount = 1; plci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &bc3_pl_) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                      sizeof(kBcEncoderSpv), kBcEncoderSpv};
        VkShaderModule sm = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &sm) != VK_SUCCESS) {
            ShutdownGpuAstc(); return false;
        }
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = sm;
        cpci.stage.pName = "main";
        cpci.layout = bc3_pl_;
        const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, VK_NULL_HANDLE, 1, &cpci, nullptr, &bc3_pipe_);
        ctx_->DestroyShaderModule(ctx_->device, sm, nullptr);
        if (vr != VK_SUCCESS || bc3_pipe_ == VK_NULL_HANDLE) {
            ShutdownGpuAstc(); return false;
        }
    }
    const size_t raw_sz = static_cast<size_t>(astc_dset_size_ > bc3_dset_size_ ? astc_dset_size_ : bc3_dset_size_);
    const size_t align = ctx_->desc_buf_props.descriptorBufferOffsetAlignment > 64u
                             ? static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment)
                             : 64u;
    astc_dset_stride_ = (raw_sz + align - 1u) & ~(align - 1u);
    if (astc_dset_stride_ < 256u) astc_dset_stride_ = 256u;

    astc_desc_buf_.Reset();
    void* b_cpu = nullptr;
    uint64_t b_va = 0;
    if (!astc_desc_buf_.Allocate(astc_dset_stride_, astc_dset_stride_, &b_cpu, &b_va)) {
        ShutdownGpuAstc();
        return false;
    }
    bc3_static_desc_off_ = b_va - astc_desc_buf_.GpuBase();
    if (!AllocateAstcWorkspace()) {
        ShutdownGpuAstc();
        return false;
    }
    astc_jobs_.reserve(256);
    astc_pending_finalize_.reserve(64);
    astc_copy_scratch_.reserve(256);
    astc_barrier_scratch_.reserve(64);
    ResetAstcBatchState();
    astc_scratch_init_ = false;
    gpu_astc_ready_ = true;
    return true;
}

void TextureCache::ShutdownGpuAstc() {
    gpu_astc_ready_ = false;
    astc_scratch_init_ = false;
    ResetAstcBatchState();
    astc_desc_buf_.Shutdown();
    FreeAstcWorkspace();
    astc_workspace_claimed_ = false;
    if (ctx_ && ctx_->device) {
        if (astc_pipe_) { ctx_->DestroyPipeline(ctx_->device, astc_pipe_, nullptr); astc_pipe_ = VK_NULL_HANDLE; }
        if (astc_pl_) { ctx_->DestroyPipelineLayout(ctx_->device, astc_pl_, nullptr); astc_pl_ = VK_NULL_HANDLE; }
        if (astc_dsl_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, astc_dsl_, nullptr); astc_dsl_ = VK_NULL_HANDLE; }
        if (bc3_pipe_) { ctx_->DestroyPipeline(ctx_->device, bc3_pipe_, nullptr); bc3_pipe_ = VK_NULL_HANDLE; }
        if (bc3_pl_) { ctx_->DestroyPipelineLayout(ctx_->device, bc3_pl_, nullptr); bc3_pl_ = VK_NULL_HANDLE; }
        if (bc3_dsl_) { ctx_->DestroyDescriptorSetLayout(ctx_->device, bc3_dsl_, nullptr); bc3_dsl_ = VK_NULL_HANDLE; }
    }
}

// The resolver owns both the prewarmed workspace and the descriptor at offset zero.
// Only an entirely unused atlas may be lent back. Claim it before allocating an
// ASTC destination, so a queued upload or a sparse layer can never lose its source.
bool TextureCache::ReleaseUnusedAstcWorkspace() {
    if (!gpu_astc_ready_ || astc_workspace_claimed_ || !astc_scratch_mem_) return false;
    FreeAstcWorkspace();
    return true;
}

bool TextureCache::ClaimAstcWorkspace() {
    if (!gpu_astc_ready_) return false;
    if (!astc_scratch_mem_ && !AllocateAstcWorkspace()) return false;
    astc_workspace_claimed_ = true;
    return true;
}

void TextureCache::FreeAstcWorkspace() {
    astc_simg_desc_sz_ = 0;
    astc_scratch_init_ = false;
    if (ctx_ && ctx_->device) {
        if (bc3_scratch_buf_) { ctx_->DestroyBuffer(ctx_->device, bc3_scratch_buf_, nullptr); bc3_scratch_buf_ = VK_NULL_HANDLE; }
        if (bc3_scratch_mem_) { ctx_->FreeMemory(ctx_->device, bc3_scratch_mem_, nullptr); bc3_scratch_mem_ = VK_NULL_HANDLE; }
        bc3_scratch_va_ = 0;
        if (astc_scratch_view_) { ctx_->DestroyImageView(ctx_->device, astc_scratch_view_, nullptr); astc_scratch_view_ = VK_NULL_HANDLE; }
        if (astc_scratch_img_) { ctx_->DestroyImage(ctx_->device, astc_scratch_img_, nullptr); astc_scratch_img_ = VK_NULL_HANDLE; }
        if (astc_scratch_mem_) { ctx_->FreeMemory(ctx_->device, astc_scratch_mem_, nullptr); astc_scratch_mem_ = VK_NULL_HANDLE; }
    }
    astc_scratch_bytes_ = 0;
    SyncMemoryAccount();
}

bool TextureCache::AllocateAstcWorkspace() {
    // 4128x4128x1 R8G8B8A8_UNORM batched scratch atlas (stays permanently in GENERAL layout)
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {kAstcAtlasW, kAstcAtlasH, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &astc_scratch_img_) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, astc_scratch_img_, &req);
    const uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) { FreeAstcWorkspace(); return false; }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &astc_scratch_mem_) != VK_SUCCESS ||
        ctx_->BindImageMemory(ctx_->device, astc_scratch_img_, astc_scratch_mem_, 0) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    astc_scratch_bytes_ += static_cast<size_t>(req.size);
    SyncMemoryAccount();
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = astc_scratch_img_;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &astc_scratch_view_) != VK_SUCCESS) {
        FreeAstcWorkspace();
        return false;
    }
    // BC3 output scratch buffer.
    {
        VkBufferCreateInfo bci{};
        bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bci.size = kBc3ScratchBytes;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                    VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (ctx_->CreateBuffer(ctx_->device, &bci, nullptr, &bc3_scratch_buf_) != VK_SUCCESS) {
            FreeAstcWorkspace();
            return false;
        }
        VkMemoryRequirements breq{};
        ctx_->GetBufferMemoryRequirements(ctx_->device, bc3_scratch_buf_, &breq);
        const uint32_t bmt = ctx_->FindMemoryType(breq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        if (bmt == UINT32_MAX) { FreeAstcWorkspace(); return false; }
        VkMemoryAllocateFlagsInfo afi{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO, nullptr,
                                      VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT, 0};
        VkMemoryAllocateInfo bmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &afi, breq.size, bmt};
        if (ctx_->AllocateMemory(ctx_->device, &bmai, nullptr, &bc3_scratch_mem_) != VK_SUCCESS ||
            ctx_->BindBufferMemory(ctx_->device, bc3_scratch_buf_, bc3_scratch_mem_, 0) != VK_SUCCESS) {
            FreeAstcWorkspace();
            return false;
        }
        astc_scratch_bytes_ += static_cast<size_t>(breq.size);
        SyncMemoryAccount();
        VkBufferDeviceAddressInfo bdai{VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO, nullptr, bc3_scratch_buf_};
        bc3_scratch_va_ = ctx_->GetBufferDeviceAddress(ctx_->device, &bdai);
        if (bc3_scratch_va_ == 0) { FreeAstcWorkspace(); return false; }
    }
    // Pre-cache the constant scratch storage-image descriptor and the static BC3 descriptor at offset 0.
    const size_t simg_dsz = ctx_->desc_buf_props.storageImageDescriptorSize;
    const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    if (simg_dsz <= sizeof(astc_simg_desc_)) {
        VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorGetInfoEXT gi1{};
        gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        gi1.data.pStorageImage = &simg_ii;
        ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, astc_simg_desc_);
        astc_simg_desc_sz_ = simg_dsz;
    }
    auto* bp = astc_desc_buf_.MappedBase() + bc3_static_desc_off_;
    if (astc_simg_desc_sz_ == simg_dsz) {
        std::memcpy(bp + bc3_off_b0_, astc_simg_desc_, simg_dsz);
    } else {
        VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
        VkDescriptorGetInfoEXT gi1{};
        gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
        gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        gi1.data.pStorageImage = &simg_ii;
        ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, bp + bc3_off_b0_);
    }
    VkDescriptorAddressInfoEXT bc_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr,
                                     bc3_scratch_va_, kBc3ScratchBytes, VK_FORMAT_UNDEFINED};
    VkDescriptorGetInfoEXT gi2{};
    gi2.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    gi2.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    gi2.data.pStorageBuffer = &bc_ai;
    ctx_->GetDescriptorEXT(ctx_->device, &gi2, ssbo_dsz, bp + bc3_off_b1_);
    astc_desc_buf_.FlushCpuRange(bc3_static_desc_off_, astc_dset_stride_);
    return true;
}

void TextureCache::QueueAstcMipLayers(VkCommandBuffer cb, uint64_t src_va, size_t m_slice,
                                      uint32_t block_w, uint32_t block_h,
                                      uint32_t mw, uint32_t mh, uint32_t mbw, uint32_t mbh,
                                      VkImage dst_image, uint32_t dst_mip,
                                      uint32_t base_layer, uint32_t layer_count, bool as_bc3,
                                      VkOffset3D image_offset) {
    if (!gpu_astc_ready_ || layer_count == 0u) return;
    uint32_t tile_w = ((mbw * block_w) + 15u) & ~15u;
    uint32_t tile_h = ((mbh * block_h) + 15u) & ~15u;
    if (tile_w == 0u) tile_w = 16u;
    if (tile_h == 0u) tile_h = 16u;
    if (tile_w > kAstcAtlasW) tile_w = kAstcAtlasW;
    if (tile_h > kAstcAtlasH) tile_h = kAstcAtlasH;

    const uint32_t max_cols = (kAstcAtlasW / tile_w > 0u) ? (kAstcAtlasW / tile_w) : 1u;
    const uint32_t max_rows = (kAstcAtlasH / tile_h > 0u) ? (kAstcAtlasH / tile_h) : 1u;
    const uint32_t max_atlas_layers = max_cols * max_rows;
    const uint32_t bc_bx = (mw + 3u) >> 2;
    const uint32_t bc_by = (mh + 3u) >> 2;
    const size_t bc3_slice = static_cast<size_t>(bc_bx) * bc_by * 16u;
    const uint32_t max_bc3_layers =
        (as_bc3 && bc3_slice > 0u) ? static_cast<uint32_t>(kBc3ScratchBytes / bc3_slice) : UINT32_MAX;
    uint32_t max_chunk = (max_atlas_layers < max_bc3_layers) ? max_atlas_layers : max_bc3_layers;
    if (max_chunk == 0u) max_chunk = 1u;

    uint32_t off = 0u;
    while (off < layer_count) {
        const uint32_t rem = layer_count - off;
        const uint32_t chunk = (rem < max_chunk) ? rem : max_chunk;
        const uint32_t grid_cols = (chunk < max_cols) ? chunk : max_cols;
        const uint32_t grid_rows = (chunk + grid_cols - 1u) / grid_cols;
        const uint32_t need_w = grid_cols * tile_w;
        const uint32_t need_h = grid_rows * tile_h;
        const uint32_t bc3_bytes = as_bc3 ? static_cast<uint32_t>(bc3_slice * chunk) : 0u;

        if (astc_jobs_.size() >= 2048u) {
            FlushAstcBatch(cb);
        }
        uint32_t bc3_aligned = (bc3_cursor_ + 15u) & ~15u;
        if (as_bc3 && (bc3_aligned + bc3_bytes > kBc3ScratchBytes)) {
            FlushAstcBatch(cb);
            bc3_aligned = 0u;
        }
        uint32_t place_x = 0u;
        uint32_t place_y = 0u;
        if (atlas_x_ + need_w <= kAstcAtlasW &&
            atlas_y_ + (need_h > atlas_row_h_ ? need_h : atlas_row_h_) <= kAstcAtlasH) {
            place_x = atlas_x_;
            place_y = atlas_y_;
            atlas_x_ += need_w;
            if (need_h > atlas_row_h_) atlas_row_h_ = need_h;
        } else if (atlas_y_ + atlas_row_h_ + need_h <= kAstcAtlasH) {
            atlas_y_ += atlas_row_h_;
            place_x = 0u;
            place_y = atlas_y_;
            atlas_x_ = need_w;
            atlas_row_h_ = need_h;
        } else {
            FlushAstcBatch(cb);
            bc3_aligned = 0u;
            place_x = 0u;
            place_y = 0u;
            atlas_x_ = need_w;
            atlas_row_h_ = need_h;
        }
        if (as_bc3) {
            bc3_cursor_ = bc3_aligned + bc3_bytes;
        }

        AstcJob job{};
        job.src_va = src_va + static_cast<uint64_t>(off) * m_slice;
        job.src_bytes = static_cast<size_t>(chunk) * m_slice;
        job.block_w = block_w;
        job.block_h = block_h;
        job.mbw = mbw;
        job.mbh = mbh;
        job.image_offset = image_offset;
        job.dst_x = place_x;
        job.dst_y = place_y;
        job.tile_pitch_x = tile_w;
        job.tile_pitch_y = tile_h;
        job.grid_cols = grid_cols;
        job.layer_count = chunk;
        job.dst_image = dst_image;
        job.dst_mip = dst_mip;
        job.dst_base_layer = base_layer + off;
        job.mw = mw;
        job.mh = mh;
        job.as_bc3 = as_bc3;
        job.bc3_off = bc3_aligned;
        astc_jobs_.push_back(job);
        off += chunk;
    }
}

void TextureCache::FlushAstcBatch(VkCommandBuffer cb) {
    if (!gpu_astc_ready_ || (astc_jobs_.empty() && astc_pending_finalize_.empty())) return;
    if (!astc_jobs_.empty()) {
        VkDescriptorBufferBindingInfoEXT dbbi{};
        dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
        dbbi.address = astc_desc_buf_.GpuBase();
        dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                     VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
        ctx_->CmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
        if (!astc_scratch_init_) {
            VkImageMemoryBarrier s_init{};
            s_init.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            s_init.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            s_init.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            s_init.image = astc_scratch_img_;
            s_init.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
            s_init.dstAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &s_init);
            astc_scratch_init_ = true;
        }

        const uint32_t buf_idx = 0u;
        const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
        const size_t simg_dsz = ctx_->desc_buf_props.storageImageDescriptorSize;
        bool any_bc3 = false;
        bool any_raw = false;

        // Phase 1: Decode ALL queued ASTC mips/layers across textures in parallel (ZERO barriers between dispatches!)
        ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, astc_pipe_);
        for (const auto& j : astc_jobs_) {
            if (j.as_bc3) any_bc3 = true;
            else any_raw = true;

            void* d_cpu = nullptr;
            uint64_t d_va = 0;
            if (!astc_desc_buf_.Allocate(astc_dset_stride_, astc_dset_stride_, &d_cpu, &d_va)) {
                continue;
            }
            auto* dp = static_cast<uint8_t*>(d_cpu);
            VkDescriptorAddressInfoEXT ssbo_ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr,
                                               j.src_va, j.src_bytes, VK_FORMAT_UNDEFINED};
            VkDescriptorGetInfoEXT gi0{};
            gi0.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            gi0.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            gi0.data.pStorageBuffer = &ssbo_ai;
            ctx_->GetDescriptorEXT(ctx_->device, &gi0, ssbo_dsz, dp + astc_off_b0_);

            if (astc_simg_desc_sz_ == simg_dsz) {
                std::memcpy(dp + astc_off_b1_, astc_simg_desc_, simg_dsz);
            } else {
                VkDescriptorImageInfo simg_ii{VK_NULL_HANDLE, astc_scratch_view_, VK_IMAGE_LAYOUT_GENERAL};
                VkDescriptorGetInfoEXT gi1{};
                gi1.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                gi1.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                gi1.data.pStorageImage = &simg_ii;
                ctx_->GetDescriptorEXT(ctx_->device, &gi1, simg_dsz, dp + astc_off_b1_);
            }

            const VkDeviceSize d_off = d_va - astc_desc_buf_.GpuBase();
            ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, astc_pl_, 0, 1, &buf_idx, &d_off);
            const uint32_t pc_astc[12] = {
                j.block_w, j.block_h, j.mbw * j.mbh, j.mbw,
                j.dst_x, j.mbh, j.dst_y, 2u,
                j.tile_pitch_x, j.tile_pitch_y, j.grid_cols, 0u
            };
            ctx_->CmdPushConstants(cb, astc_pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_astc), pc_astc);
            ctx_->CmdDispatch(cb, (j.mbw + 7u) >> 3, (j.mbh + 7u) >> 3, j.layer_count);
        }

        // Single barrier after ALL ASTC decodes in the entire atlas!
        {
            VkPipelineStageFlags dst_stage = 0;
            VkAccessFlags dst_access = 0;
            if (any_bc3) {
                dst_stage |= VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                dst_access |= VK_ACCESS_SHADER_READ_BIT;
            }
            if (any_raw) {
                dst_stage |= VK_PIPELINE_STAGE_TRANSFER_BIT;
                dst_access |= VK_ACCESS_TRANSFER_READ_BIT;
            }
            VkMemoryBarrier mb0{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, dst_access};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, dst_stage,
                                     0, 1, &mb0, 0, nullptr, 0, nullptr);
        }

        // Phase 2: Encode ALL BC3 jobs in parallel using our ONE static BC3 descriptor (ZERO per-job descriptors!)
        if (any_bc3) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bc3_pipe_);
            ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_COMPUTE, bc3_pl_, 0, 1,
                                                   &buf_idx, &bc3_static_desc_off_);
            for (const auto& j : astc_jobs_) {
                if (!j.as_bc3) continue;
                const uint32_t bc_bx = (j.mw + 3u) >> 2;
                const uint32_t bc_by = (j.mh + 3u) >> 2;
                const uint32_t pc_bc3[11] = {
                    bc_bx, bc_by, j.mw, j.mh, 1u, j.bc3_off >> 3,
                    j.dst_x, j.dst_y, j.tile_pitch_x, j.tile_pitch_y, j.grid_cols
                };
                ctx_->CmdPushConstants(cb, bc3_pl_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_bc3), pc_bc3);
                ctx_->CmdDispatch(cb, (bc_bx + 7u) >> 3, (bc_by + 7u) >> 3, j.layer_count);
            }
            VkMemoryBarrier mb1{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                                VK_ACCESS_SHADER_WRITE_BIT, VK_ACCESS_TRANSFER_READ_BIT};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 1, &mb1, 0, nullptr, 0, nullptr);
        }

        // Copy disjoint tiles and mip levels of a BC3 image in one command.
        for (size_t i = 0; i < astc_jobs_.size();) {
            const auto& j = astc_jobs_[i];
            if (j.as_bc3) {
                VkBufferImageCopy regions[16];
                uint32_t count = 0;
                do {
                    const auto& tile = astc_jobs_[i++];
                    auto& region = regions[count++];
                    region.bufferOffset = tile.bc3_off;
                    region.bufferRowLength = region.bufferImageHeight = 0;
                    region.imageOffset = tile.image_offset;
                    region.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, tile.dst_mip,
                                               tile.dst_base_layer, tile.layer_count};
                    region.imageExtent = {tile.mw, tile.mh, 1u};
                } while (count < 16 && i < astc_jobs_.size() && astc_jobs_[i].as_bc3 &&
                         astc_jobs_[i].dst_image == j.dst_image);
                ctx_->CmdCopyBufferToImage(cb, bc3_scratch_buf_, j.dst_image,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, count, regions);
            } else {
                ++i;
                astc_copy_scratch_.clear();
                astc_copy_scratch_.reserve(j.layer_count);
                const uint32_t gcols = (j.grid_cols > 0u) ? j.grid_cols : 1u;
                for (uint32_t k = 0u; k < j.layer_count; ++k) {
                    const uint32_t col = k % gcols;
                    const uint32_t row = k / gcols;
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.srcOffset = {static_cast<int32_t>(j.dst_x + col * j.tile_pitch_x),
                                    static_cast<int32_t>(j.dst_y + row * j.tile_pitch_y), 0};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, j.dst_mip, j.dst_base_layer + k, 1u};
                    ic.dstOffset = j.image_offset;
                    ic.extent = {j.mw, j.mh, 1u};
                    astc_copy_scratch_.push_back(ic);
                }
                ctx_->CmdCopyImage(cb, astc_scratch_img_, VK_IMAGE_LAYOUT_GENERAL,
                                   j.dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   static_cast<uint32_t>(astc_copy_scratch_.size()), astc_copy_scratch_.data());
            }
        }
    }

    // Phase 4: Single combined barrier to allow scratch reuse by next batch/frame + finalize completed destination images!
    astc_barrier_scratch_.clear();
    for (const auto& f : astc_pending_finalize_) {
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b.image = f.image;
        b.subresourceRange = {f.aspect, f.base_mip, f.mip_count, f.base_layer, f.layer_count};
        astc_barrier_scratch_.push_back(b);
    }
    VkMemoryBarrier mb_reuse{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_SHADER_READ_BIT,
                             VK_ACCESS_SHADER_WRITE_BIT};
    const bool has_jobs = !astc_jobs_.empty();
    ctx_->CmdPipelineBarrier(cb,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0,
                             has_jobs ? 1u : 0u, has_jobs ? &mb_reuse : nullptr,
                             0, nullptr,
                             static_cast<uint32_t>(astc_barrier_scratch_.size()),
                             astc_barrier_scratch_.empty() ? nullptr : astc_barrier_scratch_.data());
    ResetAstcBatchState();
}

bool TextureCache::EnsureScratchLinear(size_t need_bytes) {
    if (need_bytes > kMaxScratchBytes) return false;
    if (scratch_linear_ != nullptr && need_bytes <= scratch_linear_cap_) return true;
    const size_t base = (need_bytes > kBaseScratchBytes)
                            ? ((need_bytes + (4ull << 20) - 1ull) & ~((4ull << 20) - 1ull))
                            : kBaseScratchBytes;
    const size_t target = (base > kMaxScratchBytes) ? kMaxScratchBytes : base;
    uint8_t* np = nullptr;
    bool use_malloc = false;
    void* mp = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp != MAP_FAILED && mp != nullptr) {
        np = static_cast<uint8_t*>(mp);
    } else {
        np = static_cast<uint8_t*>(std::malloc(target));
        if (!np) return false;
        use_malloc = true;
    }
    if (scratch_linear_ != nullptr) {
        if (scratch_linear_malloc_) std::free(scratch_linear_);
        else munmap(scratch_linear_, scratch_linear_cap_);
    }
    scratch_linear_ = np;
    scratch_linear_cap_ = target;
    scratch_linear_malloc_ = use_malloc;
    if (target > kBaseScratchBytes) last_big_scratch_frame_ = cur_frame_;
    return true;
}

bool TextureCache::EnsureScratchAstc(size_t need_bytes) {
    if (need_bytes > kMaxScratchBytes) return false;
    if (scratch_astc_ != nullptr && need_bytes <= scratch_astc_cap_) return true;
    const size_t base = (need_bytes > kBaseScratchBytes)
                            ? ((need_bytes + (4ull << 20) - 1ull) & ~((4ull << 20) - 1ull))
                            : kBaseScratchBytes;
    const size_t target = (base > kMaxScratchBytes) ? kMaxScratchBytes : base;
    uint8_t* np = nullptr;
    bool use_malloc = false;
    void* mp = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (mp != MAP_FAILED && mp != nullptr) {
        np = static_cast<uint8_t*>(mp);
    } else {
        np = static_cast<uint8_t*>(std::malloc(target));
        if (!np) return false;
        use_malloc = true;
    }
    if (scratch_astc_ != nullptr) {
        if (scratch_astc_malloc_) std::free(scratch_astc_);
        else munmap(scratch_astc_, scratch_astc_cap_);
    }
    scratch_astc_ = np;
    scratch_astc_cap_ = target;
    scratch_astc_malloc_ = use_malloc;
    if (target > kBaseScratchBytes) last_big_scratch_frame_ = cur_frame_;
    return true;
}

void TextureCache::ReleaseIdleCpuScratch() {
    auto shrink_or_recycle = [&](uint8_t*& ptr, size_t& cap, bool& is_malloc, bool force_shrink) {
        if (ptr == nullptr) return;
        const size_t target = force_shrink ? kBaseScratchBytes : cap;
        void* fresh = mmap(nullptr, target, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (fresh != MAP_FAILED && fresh != nullptr) {
            if (is_malloc) std::free(ptr);
            else munmap(ptr, cap);
            ptr = static_cast<uint8_t*>(fresh);
            cap = target;
            is_malloc = false;
        }
    };
    const bool has_big = (scratch_linear_cap_ > kBaseScratchBytes || scratch_astc_cap_ > kBaseScratchBytes ||
                          scratch_linear_malloc_ || scratch_astc_malloc_);
    if (has_big && cur_frame_ >= last_big_scratch_frame_ + 60u) {
        if (scratch_linear_cap_ > kBaseScratchBytes || scratch_linear_malloc_) {
            shrink_or_recycle(scratch_linear_, scratch_linear_cap_, scratch_linear_malloc_, true);
        }
        if (scratch_astc_cap_ > kBaseScratchBytes || scratch_astc_malloc_) {
            shrink_or_recycle(scratch_astc_, scratch_astc_cap_, scratch_astc_malloc_, true);
        }
        last_scratch_release_frame_ = cur_frame_;
        return;
    }
    if (cur_frame_ < last_scratch_release_frame_ + 600u) return;
    last_scratch_release_frame_ = cur_frame_;
    shrink_or_recycle(scratch_linear_, scratch_linear_cap_, scratch_linear_malloc_, true);
    shrink_or_recycle(scratch_astc_, scratch_astc_cap_, scratch_astc_malloc_, true);
}

void TextureCache::Shutdown() {
    ShutdownGpuAstc();
    if (zero_buf_ready_) {
        zero_buf_.Shutdown();
        zero_buf_ready_ = false;
    }
    staging_.Shutdown();
    if (ctx_ && ctx_->device) {
        for (auto& e : entries_) {
            FreeCpuShadow(e);
            if (e.view_2d_array) ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
            if (e.view) ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
            if (e.image) ctx_->DestroyImage(ctx_->device, e.image, nullptr);
            if (e.memory && e.slab_id < 0) ctx_->FreeMemory(ctx_->device, e.memory, nullptr);
        }
        for (auto& r : retired_) {
            if (r.view2) ctx_->DestroyImageView(ctx_->device, r.view2, nullptr);
            if (r.view) ctx_->DestroyImageView(ctx_->device, r.view, nullptr);
            if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
            if (r.memory && r.slab_id < 0) ctx_->FreeMemory(ctx_->device, r.memory, nullptr);
        }
        retired_.clear();
        DestroySparseArrays();
        DestroySparseVolumes();
        for (auto& rs : retired_staging_) {
            if (rs.buf) rs.buf->Shutdown();
        }
        retired_staging_.clear();
        for (auto& sl : slabs_) {
            if (sl.memory) ctx_->FreeMemory(ctx_->device, sl.memory, nullptr);
        }
        slabs_.clear();
        slab_total_bytes_ = 0;
        slab_used_bytes_ = 0;
        dedicated_vram_bytes_ = 0;
        SyncMemoryAccount();
        if (sampler_) {
            ctx_->DestroySampler(ctx_->device, sampler_, nullptr);
            sampler_ = VK_NULL_HANDLE;
        }
        for (auto& cs : samplers_) {
            if (cs.sampler) ctx_->DestroySampler(ctx_->device, cs.sampler, nullptr);
        }
        samplers_.clear();
        sampler_hash_.clear();
        custom_border_count_ = 0;
    }
    entries_.clear();
    views_.clear();
    hash_slots_.clear();
    free_slots_.clear();
    pending_free_slots_.clear();
    if (scratch_linear_ != nullptr) {
        if (scratch_linear_malloc_) std::free(scratch_linear_);
        else munmap(scratch_linear_, scratch_linear_cap_);
        scratch_linear_ = nullptr;
        scratch_linear_cap_ = 0;
        scratch_linear_malloc_ = false;
    }
    if (scratch_astc_ != nullptr) {
        if (scratch_astc_malloc_) std::free(scratch_astc_);
        else munmap(scratch_astc_, scratch_astc_cap_);
        scratch_astc_ = nullptr;
        scratch_astc_cap_ = 0;
        scratch_astc_malloc_ = false;
    }
    vram_bytes_ = 0;
}

bool TextureCache::BindUploadedImage(CachedTexture& tex, const VkImageViewCreateInfo& view) {
    if (ctx_->BindImageMemory(ctx_->device, tex.image, tex.memory, tex.mem_offset) != VK_SUCCESS ||
        ctx_->CreateImageView(ctx_->device, &view, nullptr, &tex.view) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
        ReturnImageMem(tex.memory, tex.mem_offset, tex.slab_id, tex.alloc_bytes, tex.mem_type);
        return false;
    }
    vram_bytes_ += tex.alloc_bytes;
    return true;
}

const CachedTexture* TextureCache::UploadBlockLinearRgba8(VkCommandBuffer cb, uint64_t gpu_va,
                                                          const uint8_t* swizzled_src,
                                                          uint32_t width, uint32_t height,
                                                          uint32_t block_height_gobs) {
    if (!ctx_ || !swizzled_src || width == 0 || height == 0) return nullptr;
    if (const auto* existing = Find(gpu_va, width, height)) return existing;
    if (entries_.size() >= kMaxTextures) return nullptr;

    const size_t linear_bytes = static_cast<size_t>(width) * height * 4;
    if (!EnsureScratchLinear(linear_bytes)) return nullptr;
    DeswizzleBlockLinear(scratch_linear_, swizzled_src, width, height, 4, block_height_gobs);
    staging_.Reset();
    if (!staging_.PushCopy(scratch_linear_, linear_bytes, 16, nullptr)) return nullptr;
    staging_.FlushWritten();

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = VK_FORMAT_R8G8B8A8_UNORM;
    ici.extent = {width, height, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT |
                VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return ImageFailure();

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
    if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
        ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
        return ImageFailure();
    }
    tex.last_frame = cur_frame_;

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = VK_FORMAT_R8G8B8A8_UNORM;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (!BindUploadedImage(tex, ivci)) return ImageFailure();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageExtent = {width, height, 1};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_samp{};
    b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_samp.image = tex.image;
    b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_samp);

    return InsertEntry(tex, &ici, &ivci);
}

const CachedTexture* TextureCache::UploadFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                 const uint8_t* src, uint32_t width, uint32_t height,
                                                 uint32_t tic_format, bool srgb, bool block_linear,
                                                 uint32_t block_height_gobs, uint32_t pitch_bytes,
                                                 uint32_t swizzle_bits, bool* out_staging_full,
                                                 uint32_t depth, uint32_t block_depth_gobs,
                                                 uint32_t tex_type, uint32_t comp_type,
                                                 uint32_t max_mip_level, uint32_t min_mip_level,
                                                 uint32_t tile_width_spacing, uint32_t res_max_mip_level,
                                                 size_t src_contig_bytes, bool maxwell_gob, TextureMapping mapping) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || (!src && (!mapping.translate || !mapping.fastmem)) ||
        width == 0 || height == 0 || width > 16384u || height > 16384u) return nullptr;
    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);
    if (const auto* existing = Find(gpu_va, width, height, view_key)) return existing;
    // A failed image has no Vulkan bytes for the history stream. Retain
    // the original layout, including discontiguous layers and mip tails.
    const auto source_extent = [&]() -> uint64_t {
        auto info = MapTicFormat(tic_format, comp_type, srgb);
        if (tic_format == 0x3au) info = {VK_FORMAT_D16_UNORM, 1, 1, 2, false};
        if (info.vk_fmt == VK_FORMAT_UNDEFINED) return 0;
        const bool volume = tex_type == 2u;
        const uint32_t layers = tex_type == 8u ? depth * 6u : tex_type == 3u ? 6u :
                                tex_type == 5u ? depth : 1u;
        const uint32_t slices = volume ? depth : 1u;
        const uint32_t max_slices = (ctx_->max_image_dim_3d > 2048u) ? ctx_->max_image_dim_3d : 2048u;
        if (!layers || !slices || layers > 2048 || slices > max_slices) return 0;
        if (!block_linear) {
            const uint32_t row = (width + info.block_w - 1u) / info.block_w * info.bpb;
            const uint32_t rows = (height + info.block_h - 1u) / info.block_h;
            return uint64_t{std::max(pitch_bytes, row)} * rows * slices * layers;
        }
        if (!block_height_gobs || !block_depth_gobs || tile_width_spacing > 7u) return 0;
        uint32_t count = 1;
        for (auto dim = std::max({width, height, slices}); dim > 1 && tex_type != 7u &&
             count <= max_mip_level && count < 16; dim >>= 1) ++count;
        TegraMipLevelInfo levels[16]{};
        size_t stride = 0;
        ComputeTegraMipLayout(width, height, slices, info.block_w, info.block_h, info.bpb,
                              block_height_gobs, volume ? block_depth_gobs : 1u, tile_width_spacing,
                              count, volume, levels, &stride);
        const auto& last = levels[count - 1];
        return (layers - 1u) * stride + last.src_offset + last.src_bytes;
    };
    const auto remember_missing = [&] {
        if (mapping.capture) mapping.capture->MissingTexture(gpu_va, source_extent());
    };
    const auto image_failure = [&] {
        remember_missing();
        return ImageFailure();
    };
    if (active_count_ >= kMaxTextures) {
        remember_missing();
        return nullptr;
    }

    // Only deterministic unsupported layouts are negative-cached. A failed
    // image creation, memory bind, or view must be retried after pressure falls.
    auto cache_fallback = [&](const char* why) -> const CachedTexture* {
        ++frame_unsupported_;
#ifdef MARIACHII_HOST_BUILD
        if (std::getenv("MARIACHII_TRACE_TEXTURES"))
            platform::Log("tex_cache: unsupported %s %ux%ux%u type=%u fmt=%u", why, width, height,
                          depth, tex_type, tic_format);
#else
        (void)why;
#endif
        if (active_count_ < kMaxTextures) {
            CachedTexture fb{};
            fb.gpu_va = gpu_va;
            fb.view_key = view_key;
            fb.guest_bytes = source_extent();
            fb.width = width;
            fb.height = height;
            fb.last_frame = cur_frame_;
            return InsertEntry(fb); // view == VK_NULL_HANDLE marks unsupported/negative-cached
        }
        return nullptr;
    };

    // Handle depth/shadow map TIC formats (Z16=0x3A, S8Z24=0x2B, Z24S8=0x29, X8Z24=0x2A, Z32=0x2F, Z32_X24S8=0x30).
    // For Z16 (0x3A, e.g. 512x512x6 static world shadow maps), untile real 16-bit depth from guest RAM into
    // VK_FORMAT_D16_UNORM whenever guest memory holds non-zero depth data; fall back to 1x1 1.0f D32_SFLOAT otherwise.
    if (tic_format == 0x29u || tic_format == 0x2Au || tic_format == 0x2Bu ||
        tic_format == 0x2Fu || tic_format == 0x30u || tic_format == 0x3Au) {
        const bool is_arr = (tex_type == 5u);
        const uint32_t layers = is_arr ? (depth >= 1u && depth <= 128u ? depth : 1u) : 1u;
        if (tic_format == 0x3Au && scratch_linear_ != nullptr && width <= 4096u && height <= 4096u) {
            const size_t z_slice_bytes = static_cast<size_t>(width) * height * 2u;
            const size_t z_total_bytes = z_slice_bytes * layers;
            if (z_total_bytes > 0u && EnsureScratchLinear(z_total_bytes) &&
                z_total_bytes + 4096u <= staging_.Capacity()) {
                bool z_ok = false;
                size_t z_layer_stride = z_slice_bytes;
                TegraMipLevelInfo zmips[16]{};
                if (block_linear) {
                    const uint32_t gm_cnt = (max_mip_level + 1u <= 16u) ? (max_mip_level + 1u) : 16u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, 2u, block_height_gobs, 1u,
                                          tile_width_spacing, gm_cnt, false, zmips, &z_layer_stride);
                    const size_t need_end = static_cast<size_t>(layers - 1u) * z_layer_stride + zmips[0].src_bytes;
                    if (src_contig_bytes == 0u || need_end <= src_contig_bytes) {
                        for (uint32_t l = 0; l < layers; ++l) {
                            DeswizzleBlockLinearAligned(
                                scratch_linear_ + static_cast<size_t>(l) * z_slice_bytes,
                                src + static_cast<size_t>(l) * z_layer_stride,
                                zmips[0].blocks_w, zmips[0].blocks_h, 2u, zmips[0].bh_gobs, zmips[0].gobs_x,
                                maxwell_gob);
                        }
                        z_ok = true;
                    }
                } else {
                    const size_t row_bytes = static_cast<size_t>(width) * 2u;
                    const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
                    const size_t need_end = static_cast<size_t>(layers) * height * stride;
                    if (src_contig_bytes == 0u || need_end <= src_contig_bytes) {
                        for (uint32_t l = 0; l < layers; ++l) {
                            uint8_t* dst_l = scratch_linear_ + static_cast<size_t>(l) * z_slice_bytes;
                            const uint8_t* src_l = src + static_cast<size_t>(l) * height * stride;
                            for (uint32_t y = 0; y < height; ++y) {
                                std::memcpy(dst_l + static_cast<size_t>(y) * row_bytes,
                                            src_l + static_cast<size_t>(y) * stride, row_bytes);
                            }
                        }
                        z_ok = true;
                    }
                }
                if (z_ok) {
                    const auto* z16 = reinterpret_cast<const uint16_t*>(scratch_linear_);
                    const size_t total_px = static_cast<size_t>(width) * height * layers;
                    uint16_t max_z = 0u;
                    for (size_t i = 0; i < total_px; ++i) {
                        if (z16[i] > max_z) { max_z = z16[i]; break; }
                    }
                    if (max_z > 0u) {
                        uint64_t stage_va = 0;
                        if (!staging_.PushCopy(scratch_linear_, z_total_bytes, 16, &stage_va)) {
                            if (out_staging_full) *out_staging_full = true;
                            return nullptr;
                        }
                        const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
                        staging_.FlushWritten();

                        CachedTexture tex{};
                        tex.gpu_va = gpu_va;
                        tex.view_key = view_key;
                        tex.width = width;
                        tex.height = height;
                        tex.block_height = block_height_gobs;
                        VkImageCreateInfo ici{};
                        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
                        ici.imageType = VK_IMAGE_TYPE_2D;
                        ici.format = VK_FORMAT_D16_UNORM;
                        ici.extent = {width, height, 1u};
                        ici.mipLevels = 1;
                        ici.arrayLayers = layers;
                        ici.samples = VK_SAMPLE_COUNT_1_BIT;
                        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
                        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
                        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();
                        VkMemoryRequirements ireq{};
                        ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
                        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
                            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
                            EvictStale(240u);
                            return image_failure();
                        }
                        tex.last_frame = cur_frame_;
                        VkImageViewCreateInfo ivci{};
                        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                        ivci.image = tex.image;
                        ivci.viewType = is_arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
                        ivci.format = VK_FORMAT_D16_UNORM;
                        ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        if (!BindUploadedImage(tex, ivci)) return image_failure();

                        VkImageMemoryBarrier b_dst{};
                        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        b_dst.image = tex.image;
                        b_dst.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = stage_off;
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers};
                        b2i.imageExtent = {width, height, 1u};
                        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
                        VkImageMemoryBarrier b_samp{};
                        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        b_samp.image = tex.image;
                        b_samp.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
                        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
                        return InsertEntry(tex, &ici, &ivci);
                    }
                }
            }
        }
        float ones[128];
        for (uint32_t i = 0; i < layers; ++i) ones[i] = 1.0f;
        uint64_t stage_va = 0;
        if (!staging_.PushCopy(ones, static_cast<size_t>(layers) * sizeof(float), 16, &stage_va)) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
        staging_.FlushWritten();

        CachedTexture tex{};
        tex.gpu_va = gpu_va;
        tex.view_key = view_key;
        tex.width = width;
        tex.height = height;
        tex.block_height = block_height_gobs;
        VkImageCreateInfo ici{};
        ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
        ici.imageType = VK_IMAGE_TYPE_2D;
        ici.format = VK_FORMAT_D32_SFLOAT;
        ici.extent = {1u, 1u, 1u};
        ici.mipLevels = 1;
        ici.arrayLayers = layers;
        ici.samples = VK_SAMPLE_COUNT_1_BIT;
        ici.tiling = VK_IMAGE_TILING_OPTIMAL;
        ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
        if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();
        VkMemoryRequirements ireq{};
        ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
            return image_failure();
        }
        tex.last_frame = cur_frame_;
        VkImageViewCreateInfo ivci{};
        ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        ivci.image = tex.image;
        ivci.viewType = is_arr ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
        ivci.format = VK_FORMAT_D32_SFLOAT;
        ivci.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        if (!BindUploadedImage(tex, ivci)) return image_failure();

        VkImageMemoryBarrier b_dst{};
        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_dst.image = tex.image;
        b_dst.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
        VkBufferImageCopy b2i{};
        b2i.bufferOffset = stage_off;
        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 0, layers};
        b2i.imageExtent = {1u, 1u, 1u};
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, 1, 0, layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
        return InsertEntry(tex, &ici, &ivci);
    }

    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED) {
        return cache_fallback("unk_fmt");
    }

    const uint32_t max_3d = (ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
    const bool is_3d = (tex_type == 2u && depth > 1u &&
                        width <= max_3d && height <= max_3d && depth <= max_3d && !fi.is_astc);
    const bool is_cube = (tex_type == 3u && width == height);
    const bool is_cube_array = (tex_type == 8u && width == height && depth >= 1u && depth <= 32u);
    const bool is_2d_array = (tex_type == 5u && depth >= 1u && depth <= 2048u);
    const uint32_t eff_depth = is_3d ? depth : 1u;
    const uint32_t eff_layers = is_cube_array ? (depth * 6u) : (is_cube ? 6u : (is_2d_array ? depth : 1u));
    const uint32_t bw = (width + fi.block_w - 1u) / fi.block_w;
    const uint32_t bh = (height + fi.block_h - 1u) / fi.block_h;
    const size_t slice_bytes = static_cast<size_t>(bw) * bh * fi.bpb;
    const size_t linear_bytes = slice_bytes * eff_depth * eff_layers;
    uint32_t max_dim_mips = 1u;
    {
        uint32_t md = std::max(std::max(width, height), eff_depth);
        while (md > 1u && max_dim_mips < 16u) {
            md >>= 1;
            ++max_dim_mips;
        }
    }
    TegraMipLevelInfo mips[16]{};
    size_t src_layer_stride = 0;
    size_t mip_dst_off[16]{};
    size_t mip_dst_slice[16]{};
    uint32_t mip_levels = 1u;
    size_t total_dst_bytes = linear_bytes;

    bool stream_volume = is_3d && block_linear && linear_bytes > kMaxScratchBytes;
    const uint32_t guest_3d_mips = (is_3d && block_linear) ? std::min(max_mip_level + 1u, max_dim_mips) : 1u;
    if (is_3d && block_linear) {
        ComputeTegraMipLayout(width, height, eff_depth, fi.block_w, fi.block_h, fi.bpb,
                              block_height_gobs, block_depth_gobs, tile_width_spacing, guest_3d_mips,
                              true, mips, &src_layer_stride);
        if (mips[0].src_bytes > kMaxScratchBytes) stream_volume = true;
    }
    const bool use_gpu_astc = fi.is_astc && !is_3d && ClaimAstcWorkspace();
    const bool stream_astc = use_gpu_astc && (width > AstcTiles::kExtent || height > AstcTiles::kExtent ||
                                              linear_bytes > kMaxScratchBytes);
    const bool stream_linear = !is_3d && !block_linear && !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u &&
                               linear_bytes > kMaxScratchBytes && linear_bytes <= (256ull << 20) &&
                               width <= ctx_->props.limits.maxImageDimension2D &&
                               height <= ctx_->props.limits.maxImageDimension2D;
    const bool stream_bl_2d = !is_3d && block_linear && !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u &&
                              linear_bytes > kMaxScratchBytes && linear_bytes <= (256ull << 20) &&
                              width <= ctx_->props.limits.maxImageDimension2D &&
                              height <= ctx_->props.limits.maxImageDimension2D &&
                              scratch_astc_ != nullptr;
    const bool streamed = stream_volume || stream_astc || stream_linear || stream_bl_2d;
    if (!linear_bytes || (!streamed && linear_bytes > kMaxScratchBytes)) {
        return cache_fallback("lin_32m");
    }

    // Exact Lichii/Tegra mipmap & per-layer layout math (supports full mip chains + Cube_Array + tile_width_spacing!)
    const uint32_t max_2d_mips = (max_dim_mips < 12u) ? max_dim_mips : 12u;
    const bool allow_mips = block_linear && !is_3d && (tex_type != 7u) && (max_mip_level > 0u) &&
                            (!fi.is_astc || use_gpu_astc);
    const uint32_t guest_mips_raw = (block_linear && !is_3d && tex_type != 7u)
                                        ? ((max_mip_level + 1u < max_2d_mips) ? (max_mip_level + 1u) : max_2d_mips)
                                        : 1u;

    if (stream_volume) {
        mip_levels = guest_3d_mips;
        total_dst_bytes = 0;
        for (uint32_t m = 0; m < mip_levels; ++m) {
            const auto& mip = mips[m];
            mip_dst_off[m] = (total_dst_bytes + 15u) & ~size_t{15};
            total_dst_bytes = mip_dst_off[m] + size_t(mip.blocks_w) * mip.blocks_h * mip.depth * fi.bpb;
        }
    } else if (is_3d && block_linear) {
        const size_t max_stage = (staging_.Capacity() / 2u < kMaxScratchBytes)
                                     ? (staging_.Capacity() / 2u) : kMaxScratchBytes;
        size_t dst_cursor = 0;
        mip_levels = 0;
        for (uint32_t m = 0; m < guest_3d_mips; ++m) {
            const size_t m_bytes = static_cast<size_t>(mips[m].blocks_w) * mips[m].blocks_h * mips[m].depth * fi.bpb;
            const size_t aligned_off = (dst_cursor + 15u) & ~size_t{15};
            const size_t src_end = mips[m].src_offset + mips[m].src_bytes;
            if (m > 0u && (aligned_off + m_bytes > max_stage || src_end > kMaxScratchBytes)) break;
            if (m > 0u && !mapping.translate && src_contig_bytes > 0u && src_end > src_contig_bytes) break;
            mip_dst_off[m] = aligned_off;
            mip_dst_slice[m] = m_bytes;
            dst_cursor = aligned_off + m_bytes;
            ++mip_levels;
        }
        if (mip_levels == 0u) {
            mip_levels = 1u;
            mip_dst_off[0] = 0;
            mip_dst_slice[0] = linear_bytes;
            total_dst_bytes = linear_bytes;
        } else {
            total_dst_bytes = dst_cursor;
        }
    } else if (block_linear && !is_3d) {
        ComputeTegraMipLayout(width, height, 1u, fi.block_w, fi.block_h, fi.bpb,
                              block_height_gobs, 1u, tile_width_spacing, guest_mips_raw,
                              false, mips, &src_layer_stride);
        const uint32_t want_mips = (allow_mips && !stream_bl_2d) ? guest_mips_raw : 1u;
        const size_t max_stage = (staging_.Capacity() / 2u < kMaxScratchBytes)
                                     ? (staging_.Capacity() / 2u) : kMaxScratchBytes;
        size_t dst_cursor = 0;
        mip_levels = 0;
        for (uint32_t m = 0; m < want_mips; ++m) {
            const size_t m_slice = static_cast<size_t>(mips[m].blocks_w) * mips[m].blocks_h * fi.bpb;
            const size_t m_all_layers = m_slice * eff_layers;
            const size_t aligned_off = (dst_cursor + 15u) & ~size_t{15};
            if (!stream_astc && m > 0u && aligned_off + m_all_layers > max_stage) break;
            if (src_contig_bytes > 0u) {
                const size_t need_end = static_cast<size_t>(eff_layers - 1u) * src_layer_stride +
                                        mips[m].src_offset + mips[m].src_bytes;
                if (!stream_astc && m > 0u && need_end > src_contig_bytes) break;
            }
            mip_dst_off[m] = aligned_off;
            mip_dst_slice[m] = m_slice;
            dst_cursor = aligned_off + m_all_layers;
            ++mip_levels;
        }
        if (mip_levels == 0u) {
            mip_levels = 1u;
            mip_dst_off[0] = 0;
            mip_dst_slice[0] = slice_bytes;
            total_dst_bytes = linear_bytes;
        } else {
            total_dst_bytes = dst_cursor;
        }
    } else {
        mips[0].width = width;
        mips[0].height = height;
        mips[0].depth = eff_depth;
        mips[0].blocks_w = bw;
        mips[0].blocks_h = bh;
        mips[0].bh_gobs = block_height_gobs;
        mips[0].bd_gobs = block_depth_gobs;
        mip_dst_off[0] = 0;
        mip_dst_slice[0] = slice_bytes;
    }

    // Rebase the first visible mip of a 2D view to level zero in its own image.
    // Keep the full guest layout for address translation, dirty checks and hashes.
    const uint32_t base_mip = (min_mip_level < mip_levels) ? min_mip_level : 0u;
    const uint32_t max_v_mip = (res_max_mip_level < mip_levels && res_max_mip_level >= base_mip)
                                   ? res_max_mip_level : (mip_levels - 1u);
    const bool subchain = base_mip && tex_type == 1u && depth == 1u && block_linear && !streamed &&
                          !fi.is_astc && fi.block_w == 1u && fi.block_h == 1u &&
                          res_max_mip_level == max_v_mip;
    const uint32_t first_upload_mip = subchain ? base_mip : 0u;
    const uint32_t upload_levels = subchain ? max_v_mip - first_upload_mip + 1u : mip_levels;
    if (subchain) {
        const size_t prefix = mip_dst_off[first_upload_mip];
        for (uint32_t m = first_upload_mip; m <= max_v_mip; ++m) mip_dst_off[m] -= prefix;
        total_dst_bytes = mip_dst_off[max_v_mip] + mip_dst_slice[max_v_mip];
    }
    if (stream_volume || stream_astc) {
        if (total_dst_bytes > staging_.Capacity()) return image_failure();
        const size_t offset = (staging_.UsedBytes() + 15u) & ~size_t{15};
        if (offset > staging_.Limit() || total_dst_bytes > staging_.Limit() - offset) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
    }
    if (!EnsureScratchLinear(streamed ? kBaseScratchBytes : total_dst_bytes)) {
        return cache_fallback("dst_32m");
    }
#ifndef MARIACHII_HOST_BUILD
    // Fast pre-untile guard: if this frame already exhausted physical Direct Memory (< 192 MiB reserve),
    // no retired texture is GPU-quiescent yet, and no existing slab has a free block large enough for
    // this texture, bail out before unpacking or CPU-deswizzling guest pages.
    if (oom_wait_idle_frame_ == cur_frame_ || dm_reserve_hit_frame_ == cur_frame_) {
        bool has_reapable_retired = false;
        for (const auto& r : retired_) {
            if (r.retire_frame + 4u <= cur_frame_) {
                has_reapable_retired = true;
                break;
            }
        }
        uint64_t cached_free = 0;
        if (!has_reapable_retired &&
            platform::MemoryAccount::QueryImageHeadroom(cached_free) &&
            cached_free < 192ull * 1024 * 1024) {
            bool has_slab_room = false;
            for (const auto& sl : slabs_) {
                if (sl.memory != VK_NULL_HANDLE && sl.used_blocks < sl.total_blocks &&
                    sl.block_bytes >= total_dst_bytes) {
                    has_slab_room = true;
                    break;
                }
            }
            if (!has_slab_room) {
                remember_missing();
                return nullptr;
            }
        }
    }
#endif
    const uint8_t* orig_guest_src = src;
    size_t uploaded_guest_src_bytes = 0u;
    if (!streamed && scratch_astc_ != nullptr && (!fi.is_astc || use_gpu_astc)) {
        size_t total_src_bytes = 0u;
        if (is_3d) {
            if (block_linear) {
                total_src_bytes = mips[mip_levels - 1u].src_offset + mips[mip_levels - 1u].src_bytes;
            } else {
                total_src_bytes = linear_bytes;
            }
        } else if (block_linear) {
            size_t max_mip_end = 0u;
            for (uint32_t m = 0; m < mip_levels; ++m) {
                const size_t me = mips[m].src_offset + mips[m].src_bytes;
                if (me > max_mip_end) max_mip_end = me;
            }
            total_src_bytes = static_cast<size_t>(eff_layers - 1u) * src_layer_stride + max_mip_end;
        } else {
            const size_t row_bytes = static_cast<size_t>(bw) * fi.bpb;
            const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
            total_src_bytes = static_cast<size_t>(eff_layers) * bh * stride;
        }
        uploaded_guest_src_bytes = total_src_bytes;
        if (!EnsureScratchAstc(total_src_bytes)) {
            return cache_fallback("src_32m");
        }
        if (total_src_bytes > 0u) {
            if (total_src_bytes >= 128ull * 1024u && src != nullptr) {
                platform::PrefetchGuestRange(src, total_src_bytes, /*priority=*/0u);
            }
            const bool use_gmmu_walk =
                (mapping.translate != nullptr && mapping.fastmem != nullptr) &&
                (src == nullptr || (src_contig_bytes > 0u && src_contig_bytes < total_src_bytes));
            if (use_gmmu_walk) {
                size_t done = 0u;
                while (done < total_src_bytes) {
                    uint64_t contig = 0ull;
                    const uint64_t cpu = mapping.translate(gpu_va + done, &contig, mapping.user);
                    const size_t rem = total_src_bytes - done;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                        const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                            mapping.fastmem + cpu, take, scratch_astc_ + done, take);
                        if (rp != scratch_astc_ + done) std::memcpy(scratch_astc_ + done, rp, take);
                        if (mapping.capture != nullptr) mapping.capture->Observe(cpu, static_cast<uint32_t>(take));
                        done += take;
                    } else {
                        size_t step = 0x1000u - static_cast<size_t>((gpu_va + done) & 0xFFFu);
                        if (step > rem) step = rem;
                        std::memset(scratch_astc_ + done, 0, step);
                        done += step;
                    }
                }
                src = scratch_astc_;
            } else if (src != nullptr) {
                src = platform::ReadGuestRangeNoUnpack(src, total_src_bytes, scratch_astc_,
                                                       scratch_astc_cap_, pfor_fn_, pfor_ctx_);
            } else {
                std::memset(scratch_astc_, 0, total_src_bytes);
                src = scratch_astc_;
            }
        }
    }
    uint8_t* linear_tmp = scratch_linear_;
    if (streamed) {
        // Read bounded windows directly into the frame's staging slot after
        // reserving the image. Never substitute a smaller base mip.
        if (block_linear) {
            const auto& last = mips[mip_levels - 1];
            uploaded_guest_src_bytes = size_t(eff_layers - 1) * src_layer_stride + last.src_offset + last.src_bytes;
        } else {
            src_layer_stride = size_t(bh) * std::max(pitch_bytes, bw * fi.bpb);
            uploaded_guest_src_bytes = eff_layers * src_layer_stride;
        }
        if (uploaded_guest_src_bytes >= 128ull * 1024u && orig_guest_src != nullptr) {
            platform::PrefetchGuestRange(orig_guest_src, uploaded_guest_src_bytes, /*priority=*/0u);
        }
    } else if (is_3d) {
        if (block_linear) {
            for (uint32_t m = 0; m < mip_levels; ++m) {
                const size_t blk_bytes = static_cast<size_t>(mips[m].bh_gobs) * mips[m].bd_gobs * 512u;
                const uint32_t total_blks = (blk_bytes > 0u) ? static_cast<uint32_t>(mips[m].src_bytes / blk_bytes) : 0u;
                if (total_blks > 0u) {
                    DeswizzleVolumeTiles(linear_tmp + mip_dst_off[m], src + mips[m].src_offset,
                                         mips[m], fi.bpb, 0u, total_blks, maxwell_gob);
                }
            }
        } else {
            std::memcpy(linear_tmp, src, linear_bytes);
        }
        bool all_zero = true;
        for (size_t i = 0; i < linear_bytes; ++i) {
            if (linear_tmp[i] != 0) { all_zero = false; break; }
        }
        if (all_zero && fi.vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32 &&
            width == 8u && height == 8u && eff_depth == 8u) {
            auto f32_to_f16 = [](float v) -> uint32_t {
                uint32_t bits = 0;
                std::memcpy(&bits, &v, 4);
                int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
                uint32_t mant = (bits >> 13) & 0x3FFu;
                if (exp <= 0) return 0u;
                if (exp >= 31) return 0x7C00u;
                return (static_cast<uint32_t>(exp) << 10) | mant;
            };
            auto* dst32 = reinterpret_cast<uint32_t*>(linear_tmp);
            for (uint32_t z = 0; z < eff_depth; ++z) {
                const uint32_t b10 = (f32_to_f16(static_cast<float>(z) / 7.0f) >> 5) & 0x3FFu;
                for (uint32_t y = 0; y < height; ++y) {
                    const uint32_t g11 = (f32_to_f16(static_cast<float>(y) / 7.0f) >> 4) & 0x7FFu;
                    for (uint32_t x = 0; x < width; ++x) {
                        const uint32_t r11 = (f32_to_f16(static_cast<float>(x) / 7.0f) >> 4) & 0x7FFu;
                        const size_t idx = (static_cast<size_t>(z) * height + y) * width + x;
                        dst32[idx] = r11 | (g11 << 11) | (b10 << 22);
                    }
                }
            }
        }
        if (all_zero && fi.vk_fmt == VK_FORMAT_R16G16B16A16_SFLOAT) {
            auto* dst16 = reinterpret_cast<uint16_t*>(linear_tmp);
            if (width == 32u && height == 32u && eff_depth == 32u) {
                auto f32_to_f16 = [](float v) -> uint16_t {
                    uint32_t bits = 0;
                    std::memcpy(&bits, &v, 4);
                    const uint32_t sign = (bits >> 16) & 0x8000u;
                    int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu) - 127 + 15;
                    uint32_t mant = (bits >> 13) & 0x3FFu;
                    if (exp <= 0) return static_cast<uint16_t>(sign);
                    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
                };
                for (uint32_t z = 0; z < eff_depth; ++z) {
                    const uint16_t hb = f32_to_f16(static_cast<float>(z) / 31.0f);
                    for (uint32_t y = 0; y < height; ++y) {
                        const uint16_t hg = f32_to_f16(static_cast<float>(y) / 31.0f);
                        for (uint32_t x = 0; x < width; ++x) {
                            const uint16_t hr = f32_to_f16(static_cast<float>(x) / 31.0f);
                            const size_t idx = (static_cast<size_t>(z) * height + y) * width + x;
                            dst16[idx * 4 + 0] = hr;
                            dst16[idx * 4 + 1] = hg;
                            dst16[idx * 4 + 2] = hb;
                            dst16[idx * 4 + 3] = 0x3C00u; // 1.0f
                        }
                    }
                }
            } else {
                // Volumetric froxel/atmosphere LUT: neutral {0, 0, 0, 1.0} (zero inscattering, full transmittance)
                const size_t total_px = static_cast<size_t>(width) * height * eff_depth;
                for (size_t i = 0; i < total_px; ++i) {
                    dst16[i * 4 + 3] = 0x3C00u;
                }
            }
        }
        static std::atomic<uint32_t> s_3d_tex_logs{0u};
        if (s_3d_tex_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
            platform::Log("tex_cache: 3D tex gpu=0x%llx %ux%ux%u fmt=0x%02x bl=%u bh=%u bd=%u seeded=%u",
                          static_cast<unsigned long long>(gpu_va), width, height, eff_depth,
                          tic_format, block_linear ? 1u : 0u, block_height_gobs, block_depth_gobs,
                          all_zero ? 1u : 0u);
        }
    } else if (block_linear) {
        struct DeswizzleWork {
            uint8_t* dst;
            const uint8_t* src;
            uint32_t bw, bh, bpb, bh_gobs, gobs_x;
            bool maxwell;
        };
        const auto run_tiles = [](uint32_t begin, uint32_t end, uint32_t, void* u) {
            const auto& w = *static_cast<const DeswizzleWork*>(u);
            DeswizzleBlockLinearAlignedTiles(w.dst, w.src, w.bw, w.bh, w.bpb, w.bh_gobs, w.gobs_x,
                                             begin, end, w.maxwell);
        };
        for (uint32_t m = first_upload_mip; m < first_upload_mip + upload_levels; ++m) {
            const uint32_t tile_cnt = BlockLinearTileCount(mips[m].blocks_w, mips[m].blocks_h, fi.bpb, mips[m].bh_gobs);
            const bool use_par = (pfor_fn_ != nullptr && mip_dst_slice[m] >= 128u * 1024u && tile_cnt >= 16u);
            for (uint32_t l = 0; l < eff_layers; ++l) {
                uint8_t* dst_p = linear_tmp + mip_dst_off[m] + static_cast<size_t>(l) * mip_dst_slice[m];
                const uint8_t* src_p = src + static_cast<size_t>(l) * src_layer_stride + mips[m].src_offset;
                if (use_par) {
                    DeswizzleWork w{dst_p, src_p, mips[m].blocks_w, mips[m].blocks_h, fi.bpb,
                                    mips[m].bh_gobs, mips[m].gobs_x, maxwell_gob};
                    pfor_fn_(tile_cnt, run_tiles, &w, pfor_ctx_);
                } else {
                    DeswizzleBlockLinearAligned(dst_p, src_p, mips[m].blocks_w, mips[m].blocks_h, fi.bpb,
                                                mips[m].bh_gobs, mips[m].gobs_x, maxwell_gob);
                }
            }
        }
    } else {
        const size_t row_bytes = static_cast<size_t>(bw) * fi.bpb;
        const size_t stride = (pitch_bytes >= row_bytes) ? pitch_bytes : row_bytes;
        for (uint32_t l = 0; l < eff_layers; ++l) {
            uint8_t* dst_l = linear_tmp + static_cast<size_t>(l) * slice_bytes;
            const uint8_t* src_l = src + static_cast<size_t>(l) * bh * stride;
            for (uint32_t y = 0; y < bh; ++y) {
                std::memcpy(dst_l + static_cast<size_t>(y) * row_bytes,
                            src_l + static_cast<size_t>(y) * stride, row_bytes);
            }
        }
    }

    // Neutral 1.0f seed for all-zero 1x1 float LUT/exposure textures (written by unexecuted compute shaders)
    if (!streamed && width == 1u && height == 1u && (tic_format == 0x01u || tic_format == 0x0Fu)) {
        bool all_zero = true;
        for (size_t i = 0; i < linear_bytes; ++i) {
            if (linear_tmp[i] != 0) { all_zero = false; break; }
        }
        if (all_zero) {
            const float one[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            std::memcpy(linear_tmp, one, linear_bytes <= 16 ? linear_bytes : 16);
            static uint32_t s_seed1x1_logs = 0;
            if (s_seed1x1_logs < 16u) {
                ++s_seed1x1_logs;
                platform::Log("tex_cache: seeded all-zero 1x1 float tex gpu=0x%llx fmt=0x%02x with 1.0f",
                              static_cast<unsigned long long>(gpu_va), tic_format);
            }
        }
    }

    const uint8_t* upload_ptr = linear_tmp;
    size_t upload_bytes = total_dst_bytes;
    VkFormat upload_vk_fmt = fi.vk_fmt;
    bool astc_as_bc3 = false;
    if (use_gpu_astc) {
        astc_as_bc3 = (width >= 64u && height >= 64u);
        size_t need_jobs = astc_jobs_.size();
        for (uint32_t m = 0; m < mip_levels; ++m) {
            if (stream_astc) {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                if (!tiles.Rows()) return cache_fallback("astc_block_height");
                need_jobs += size_t(eff_layers) * tiles.Count();
                continue;
            }
            uint32_t tw = ((mips[m].blocks_w * fi.block_w) + 15u) & ~15u;
            uint32_t th = ((mips[m].blocks_h * fi.block_h) + 15u) & ~15u;
            if (tw == 0u) tw = 16u;
            if (th == 0u) th = 16u;
            if (tw > kAstcAtlasW) tw = kAstcAtlasW;
            if (th > kAstcAtlasH) th = kAstcAtlasH;
            uint32_t mc = (kAstcAtlasW / tw > 0u) ? (kAstcAtlasW / tw) : 1u;
            uint32_t mr = (kAstcAtlasH / th > 0u) ? (kAstcAtlasH / th) : 1u;
            uint32_t max_ch = mc * mr;
            if (astc_as_bc3) {
                const size_t bcs = static_cast<size_t>((mips[m].width + 3u) >> 2) * ((mips[m].height + 3u) >> 2) * 16u;
                const uint32_t mbc = (bcs > 0u) ? static_cast<uint32_t>(kBc3ScratchBytes / bcs) : UINT32_MAX;
                if (mbc < max_ch) max_ch = mbc;
            }
            if (max_ch == 0u) max_ch = 1u;
            need_jobs += (eff_layers + max_ch - 1u) / max_ch;
        }
        if (astc_desc_buf_.UsedBytes() + (need_jobs + 4u) * astc_dset_stride_ > astc_desc_buf_.Limit()) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        upload_vk_fmt = astc_as_bc3 ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK)
                                    : (srgb ? VK_FORMAT_R8G8B8A8_SRGB : VK_FORMAT_R8G8B8A8_UNORM);
        upload_ptr = linear_tmp;
        upload_bytes = total_dst_bytes;
    } else if (fi.is_astc) {
        const size_t rgba_slice = static_cast<size_t>(width) * height * 4u;
        const size_t rgba_bytes = rgba_slice * eff_layers;
        if (!EnsureScratchAstc(rgba_bytes)) return cache_fallback("astc_32m");
        const uint64_t ta0 = platform::NowNs();
        for (uint32_t l = 0; l < eff_layers; ++l) {
            Tegra::Texture::ASTC::Decompress(
                std::span<const uint8_t>(linear_tmp + static_cast<size_t>(l) * slice_bytes, slice_bytes),
                width, height, 1u, fi.block_w, fi.block_h,
                std::span<uint8_t>(scratch_astc_ + static_cast<size_t>(l) * rgba_slice, rgba_slice));
        }
        const uint64_t ta1 = platform::NowNs();
        frame_astc_ns_ += (ta1 - ta0);
        // Re-compress ASTC textures >= 64x64 to native BC3 (4x less VRAM & 4x less GPU bandwidth!)
        if (width >= 64u && height >= 64u) {
            const size_t bc3_slice = static_cast<size_t>((width + 3u) >> 2) * ((height + 3u) >> 2) * 16u;
            const size_t bc3_bytes = bc3_slice * eff_layers;
            if (EnsureScratchLinear(bc3_bytes)) {
                for (uint32_t l = 0; l < eff_layers; ++l) {
                    EncodeRgba8ToBc3(scratch_astc_ + static_cast<size_t>(l) * rgba_slice,
                                     width, height, scratch_linear_ + static_cast<size_t>(l) * bc3_slice);
                }
                frame_bc3_ns_ += (platform::NowNs() - ta1);
                upload_ptr = scratch_linear_;
                upload_bytes = bc3_bytes;
                upload_vk_fmt = srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK;
                astc_as_bc3 = true;
            }
        }
        if (!astc_as_bc3) {
            upload_ptr = scratch_astc_;
            upload_bytes = rgba_bytes;
        }
    }

    uint64_t stage_va = 0;
    if (!streamed) {
        if (!staging_.PushCopy(upload_ptr, upload_bytes, 16, &stage_va)) {
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    const size_t pitch_row_bytes = static_cast<size_t>(bw) * fi.bpb;
    const size_t pitch_stride = (pitch_bytes >= pitch_row_bytes) ? pitch_bytes : pitch_row_bytes;
    tex.guest_bytes = (streamed || (is_3d && block_linear)) ? uploaded_guest_src_bytes :
                      (block_linear && !is_3d && src_layer_stride > 0)
                          ? (src_layer_stride * eff_layers)
                          : (!block_linear ? (static_cast<size_t>(eff_layers) * bh * pitch_stride) : linear_bytes);
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.created_frame = cur_frame_;
    const bool pitch_r8_contig = (src_contig_bytes == 0u || src_contig_bytes >= tex.guest_bytes);
    const bool want_pitch_r8_shadow =
        !streamed && !block_linear && tic_format == 0x1Du && !is_3d && eff_layers == 1u &&
        pitch_r8_contig && total_dst_bytes > 0u && total_dst_bytes <= kMaxScratchBytes;
    if (!want_pitch_r8_shadow && !streamed && orig_guest_src != nullptr) {
        const size_t hbytes = (uploaded_guest_src_bytes > 0u)
                                  ? uploaded_guest_src_bytes
                                  : static_cast<size_t>(tex.guest_bytes);
        // Track dynamic uncompressed textures up to 32 MiB (e.g. large 8192x2048 block-linear or
        // 2048x11264 pitch-linear R8 glyph atlases), keeping compressed/ASTC textures capped at 4 MiB.
        const size_t max_hash_bytes = (!fi.is_astc && fi.block_w == 1u && fi.block_h == 1u)
                                          ? kMaxScratchBytes
                                          : (4u * 1024u * 1024u);
        if (hbytes > 0u && hbytes <= max_hash_bytes) {
            if (src == scratch_astc_ || src_contig_bytes == 0u || src_contig_bytes >= hbytes) {
                StreamHash64 sh{};
                sh.Update(src, hbytes);
                tex.content_hash = sh.Final();
                tex.hash_bytes = hbytes;
                tex.last_dirty_check_frame = cur_frame_;
                tex.has_content_hash = true;
            } else if (mapping.fastmem != nullptr && mapping.translate != nullptr) {
                static const uint8_t kZeroPage[4096]{};
                StreamHash64 sh{};
                size_t hdone = 0u;
                bool any_mapped = false;
                while (hdone < hbytes) {
                    uint64_t hc = 0ull;
                    const uint64_t cur_gva = gpu_va + hdone;
                    const uint64_t hcpu = mapping.translate(cur_gva, &hc, mapping.user);
                    if (hcpu < 0x100000ull || hcpu >= 0x4000000000ull || hc == 0ull) {
                        const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
                        const size_t ztake = (hbytes - hdone < page_rem) ? (hbytes - hdone) : page_rem;
                        sh.Update(kZeroPage, ztake);
                        hdone += ztake;
                        continue;
                    }
                    any_mapped = true;
                    const size_t take = (hbytes - hdone < hc) ? (hbytes - hdone) : static_cast<size_t>(hc);
                    sh.Update(mapping.fastmem + hcpu, take);
                    hdone += take;
                }
                if (any_mapped) {
                    tex.content_hash = sh.Final();
                    tex.hash_bytes = hbytes;
                    tex.last_dirty_check_frame = cur_frame_;
                    tex.has_content_hash = true;
                }
            }
        }
    }

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = (is_cube || is_cube_array) ? static_cast<VkImageCreateFlags>(VK_IMAGE_CREATE_CUBE_COMPATIBLE_BIT) : 0u;
    ici.imageType = is_3d ? VK_IMAGE_TYPE_3D : VK_IMAGE_TYPE_2D;
    ici.format = upload_vk_fmt;
    ici.extent = {subchain ? mips[first_upload_mip].width : width,
                  subchain ? mips[first_upload_mip].height : height, eff_depth};
    ici.mipLevels = upload_levels;
    ici.arrayLayers = eff_layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &tex.image) != VK_SUCCESS) return image_failure();

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, tex.image, &ireq);
    if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
        // Reap all GPU-safe retired allocations and release empty slabs before evicting live textures!
        if (!retired_.empty()) {
            size_t rw = 0;
            for (size_t ri = 0; ri < retired_.size(); ++ri) {
                const auto& r = retired_[ri];
                if (r.retire_frame + 4u <= cur_frame_) {
                    if (r.view2) { ctx_->DestroyImageView(ctx_->device, r.view2, nullptr); ++view_destroy_epoch_; }
                    if (r.view) { ctx_->DestroyImageView(ctx_->device, r.view, nullptr); ++view_destroy_epoch_; }
                    if (r.image) ctx_->DestroyImage(ctx_->device, r.image, nullptr);
                    if (r.memory) ReturnImageMem(r.memory, r.mem_offset, r.slab_id, r.alloc_bytes, r.mem_type);
                } else {
                    retired_[rw++] = r;
                }
            }
            if (rw != retired_.size()) {
                retired_.resize(rw);
                ++generation_;
            }
        }
        ReleaseEmptySlabs(false);
        if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
            // A reserve rejection is not a driver OOM. Respect the paced eviction
            // policy instead of draining the device again on every frame.
            if (dm_reserve_hit_frame_ != cur_frame_ && oom_wait_idle_frame_ != cur_frame_) {
                oom_wait_idle_frame_ = cur_frame_;
                EvictStale(120u);
                if (!retired_.empty()) {
                    ctx_->LockQueue();
                    ctx_->WaitDevice();
                    ctx_->UnlockQueue();
                    ReapAllRetired();
                    ReleaseEmptySlabs(false);
                }
            }
            if (!AllocImageMem(ireq, &tex.memory, &tex.mem_offset, &tex.slab_id, &tex.alloc_bytes, &tex.mem_type)) {
                ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
                return image_failure();
            }
        }
    }
    tex.last_frame = cur_frame_;

    auto map_swiz = [](uint32_t s) -> VkComponentSwizzle {
        switch (s & 7u) {
        case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
        case 2u: return VK_COMPONENT_SWIZZLE_R;
        case 3u: return VK_COMPONENT_SWIZZLE_G;
        case 4u: return VK_COMPONENT_SWIZZLE_B;
        case 5u: return VK_COMPONENT_SWIZZLE_A;
        case 6u:
        case 7u: return VK_COMPONENT_SWIZZLE_ONE;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
        }
    };
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex.image;
    ivci.viewType = is_3d ? VK_IMAGE_VIEW_TYPE_3D
                          : (is_cube_array ? VK_IMAGE_VIEW_TYPE_CUBE_ARRAY
                                           : (is_cube ? VK_IMAGE_VIEW_TYPE_CUBE
                                                      : (is_2d_array ? VK_IMAGE_VIEW_TYPE_2D_ARRAY
                                                                     : VK_IMAGE_VIEW_TYPE_2D)));
    ivci.format = upload_vk_fmt;
    if (swizzle_bits != 0) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip - first_upload_mip, max_v_mip - base_mip + 1u, 0, eff_layers};
    if (!BindUploadedImage(tex, ivci)) return image_failure();

    if (want_pitch_r8_shadow) {
        const bool use_mmap = (total_dst_bytes >= 256u * 1024u);
        void* mp = use_mmap
                       ? mmap(nullptr, total_dst_bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0)
                       : std::malloc(total_dst_bytes);
        if (mp != nullptr && (!use_mmap || mp != MAP_FAILED)) {
            std::memcpy(mp, linear_tmp, total_dst_bytes);
            tex.track_cpu_dirty = true;
            tex.shadow_is_mmap = use_mmap;
            tex.pitch_bytes = (pitch_bytes >= width) ? pitch_bytes : width;
            tex.last_dirty_check_frame = cur_frame_;
            tex.cpu_shadow_ptr = static_cast<uint8_t*>(mp);
            tex.cpu_shadow_bytes = total_dst_bytes;
        }
    }

    if (stream_linear || stream_bl_2d) {
        constexpr uint32_t kStripe = 64u;
        const size_t row_bytes = stream_bl_2d ? (static_cast<size_t>(bw) * fi.bpb) : pitch_row_bytes;
        const size_t stride = pitch_stride;
        const uint32_t bl_bh = (stream_bl_2d && mips[0].bh_gobs > 0u) ? mips[0].bh_gobs : 1u;
        const uint32_t bl_gx = (stream_bl_2d && mips[0].gobs_x > 0u)
                                   ? mips[0].gobs_x
                                   : static_cast<uint32_t>((row_bytes + 63u) / 64u);
        const size_t bl_band_src = static_cast<size_t>(bl_gx) * bl_bh * 512u;
        uint32_t band_rows = stream_bl_2d ? (8u * bl_bh) : kStripe;
        if (!stream_bl_2d && static_cast<size_t>(band_rows) * row_bytes > kBaseScratchBytes) {
            band_rows = static_cast<uint32_t>(std::max<size_t>(1u, kBaseScratchBytes / std::max<size_t>(1u, row_bytes)));
        }
        if (!EnsureScratchLinear(static_cast<size_t>(band_rows) * row_bytes)) {
            return cache_fallback("band_32m");
        }
        const bool want_stripe_hash =
            (!stream_bl_2d && tic_format == 0x1Du && eff_layers == 1u && pitch_r8_contig && band_rows == kStripe);
        const uint32_t num_stripes = (height + kStripe - 1u) / kStripe;
        uint64_t* stripe_hashes = want_stripe_hash
            ? static_cast<uint64_t*>(std::malloc(static_cast<size_t>(num_stripes) * sizeof(uint64_t)))
            : nullptr;

        auto read_span = [&](uint64_t off, size_t len, uint8_t* out_p) {
            if (mapping.translate != nullptr && mapping.fastmem != nullptr) {
                size_t done = 0;
                while (done < len) {
                    uint64_t contig = 0;
                    const uint64_t gva = gpu_va + off + done;
                    const uint64_t cpu = mapping.translate(gva, &contig, mapping.user);
                    const size_t rem = len - done;
                    if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                        const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                        if (mapping.capture != nullptr) mapping.capture->Observe(cpu, static_cast<uint32_t>(take));
                        const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                            mapping.fastmem + cpu, take, out_p + done, take, pfor_fn_, pfor_ctx_);
                        if (rp != out_p + done) std::memcpy(out_p + done, rp, take);
                        done += take;
                    } else {
                        size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                        if (step > rem) step = rem;
                        std::memset(out_p + done, 0, step);
                        done += step;
                    }
                }
            } else if (orig_guest_src != nullptr) {
                if (src_contig_bytes > 0u && off >= src_contig_bytes) {
                    std::memset(out_p, 0, len);
                } else {
                    const size_t avail = (src_contig_bytes > 0u && off + len > src_contig_bytes)
                                             ? (src_contig_bytes - off) : len;
                    const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                        orig_guest_src + off, avail, out_p, avail, pfor_fn_, pfor_ctx_);
                    if (rp != out_p) std::memcpy(out_p, rp, avail);
                    if (avail < len) std::memset(out_p + avail, 0, len - avail);
                }
            } else {
                std::memset(out_p, 0, len);
            }
        };
        auto read_guest_band = [&](uint64_t base_off, uint32_t rows, uint8_t* dst_packed) {
            if (stream_bl_2d) {
                if (EnsureScratchAstc(bl_band_src) && static_cast<size_t>(rows) * row_bytes <= scratch_linear_cap_) {
                    read_span(base_off, bl_band_src, scratch_astc_);
                    DeswizzleBlockLinearAligned(dst_packed, scratch_astc_, bw, rows, fi.bpb, bl_bh, bl_gx, maxwell_gob);
                } else {
                    std::memset(dst_packed, 0, static_cast<size_t>(rows) * row_bytes);
                }
                return;
            }
            const size_t band_src_bytes = static_cast<size_t>(rows) * stride;
            if (stride == row_bytes) {
                read_span(base_off, band_src_bytes, dst_packed);
            } else {
                for (uint32_t r = 0; r < rows; ++r) {
                    read_span(base_off + static_cast<size_t>(r) * stride, row_bytes,
                              dst_packed + static_cast<size_t>(r) * row_bytes);
                }
            }
        };

        VkImageMemoryBarrier b_dst{};
        b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_dst.image = tex.image;
        b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
        b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_dst);
        if (ctx_->CmdClearColorImage != nullptr) {
            VkClearColorValue zc{};
            VkImageSubresourceRange zr{VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
            ctx_->CmdClearColorImage(cb, tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &zc, 1, &zr);
        }

        std::vector<VkBufferImageCopy> stage_copies;
        std::vector<VkBufferImageCopy> trans_copies;
        std::unique_ptr<DeviceBumpBuffer> trans_buf;
        size_t nz_bytes = 0;
        for (uint32_t l = 0; l < eff_layers; ++l) {
            for (uint32_t y = 0; y < height; y += band_rows) {
                const uint32_t rows = (y + band_rows <= height) ? band_rows : (height - y);
                const size_t band_bytes = static_cast<size_t>(rows) * row_bytes;
                const uint64_t band_off = stream_bl_2d
                    ? (static_cast<uint64_t>(l) * src_layer_stride +
                       static_cast<uint64_t>(y / band_rows) * bl_band_src)
                    : (static_cast<uint64_t>(l) * src_layer_stride +
                       static_cast<uint64_t>(y) * stride);
                read_guest_band(band_off, rows, scratch_linear_);
                if (stripe_hashes != nullptr) {
                    StreamHash64 sh{};
                    sh.Update(scratch_linear_, band_bytes);
                    stripe_hashes[y / kStripe] = sh.Final();
                }
                if (!BufferHasNonZero(scratch_linear_, band_bytes)) continue;
                nz_bytes += band_bytes;
                uint64_t bva = 0;
                if (!trans_buf && staging_.PushCopy(scratch_linear_, band_bytes, 16, &bva)) {
                    VkBufferImageCopy b2i{};
                    b2i.bufferOffset = bva - staging_.GpuBase();
                    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1u};
                    b2i.imageOffset = {0, static_cast<int32_t>(y), 0};
                    b2i.imageExtent = {width, rows, 1u};
                    stage_copies.push_back(b2i);
                } else {
                    if (!trans_buf) {
                        const size_t rem_layers_bytes = static_cast<size_t>(eff_layers - l) * slice_bytes -
                                                        static_cast<size_t>(y) * row_bytes;
                        const size_t cap = std::max(band_bytes, rem_layers_bytes) + 4096u;
                        trans_buf = std::make_unique<DeviceBumpBuffer>();
                        if (!trans_buf->Init(ctx_, cap, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
                            trans_buf.reset();
                            break;
                        }
                    }
                    if (trans_buf->PushCopy(scratch_linear_, band_bytes, 16, &bva)) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = bva - trans_buf->GpuBase();
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, l, 1u};
                        b2i.imageOffset = {0, static_cast<int32_t>(y), 0};
                        b2i.imageExtent = {width, rows, 1u};
                        trans_copies.push_back(b2i);
                    }
                }
            }
        }
        if (!stage_copies.empty() || !trans_copies.empty()) {
            VkImageMemoryBarrier b_w2w{};
            b_w2w.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_w2w.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_w2w.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_w2w.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_w2w.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_w2w.image = tex.image;
            b_w2w.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_w2w);
            if (!stage_copies.empty()) {
                staging_.FlushWritten();
                ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(stage_copies.size()), stage_copies.data());
            }
            if (!trans_copies.empty() && trans_buf) {
                trans_buf->FlushWritten();
                ctx_->CmdCopyBufferToImage(cb, trans_buf->Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(trans_copies.size()), trans_copies.data());
                retired_staging_.push_back({std::move(trans_buf), cur_frame_});
            }
        }
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, eff_layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
        if (stripe_hashes != nullptr) {
            tex.track_cpu_dirty = true;
            tex.shadow_is_mmap = false;
            tex.shadow_is_stripe_hash = true;
            tex.pitch_bytes = static_cast<uint32_t>(stride);
            tex.last_dirty_check_frame = cur_frame_;
            tex.cpu_shadow_ptr = reinterpret_cast<uint8_t*>(stripe_hashes);
            tex.cpu_shadow_bytes = static_cast<size_t>(num_stripes) * sizeof(uint64_t);
        }
        const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
        ++frame_uploads_;
        NoteFrameUpload(gpu_va, width, height, eff_layers, 1u, tic_format, 0u);
        platform::Log("tex_cache: streamed linear gpu=0x%llx %ux%ux%u fmt=0x%02x pitch=%zu total=%.1fMiB nz=%.1fMiB bands=%zu+%zu track=%u",
                      static_cast<unsigned long long>(gpu_va), width, height, eff_layers, tic_format, stride,
                      static_cast<double>(total_dst_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(nz_bytes) / (1024.0 * 1024.0),
                      stage_copies.size(), trans_copies.size(), tex.track_cpu_dirty ? 1u : 0u);
        return inserted;
    }

    if (streamed) {
        auto discard = [&]() {
            if (tex.view != VK_NULL_HANDLE) {
                ctx_->DestroyImageView(ctx_->device, tex.view, nullptr);
                ++view_destroy_epoch_;
            }
            ctx_->DestroyImage(ctx_->device, tex.image, nullptr);
            ReturnImageMem(tex.memory, tex.mem_offset, tex.slab_id, tex.alloc_bytes, tex.mem_type);
            vram_bytes_ -= tex.alloc_bytes;
        };
        void* mapped = nullptr;
        if (!staging_.Allocate(upload_bytes, 16, &mapped, &stage_va) || !mapped) {
            discard();
            if (out_staging_full) *out_staging_full = true;
            return nullptr;
        }
        const VolumeSource source{mapping, gpu_va, src, src_contig_bytes, pfor_fn_, pfor_ctx_};
        for (uint32_t m = 0; m < mip_levels; ++m) {
            auto* dst = static_cast<uint8_t*>(mapped) + mip_dst_off[m];
            bool ok = true;
            if (stream_volume) {
                ok = EnsureScratchLinear(kBaseScratchBytes) &&
                     source.Stage(dst, mips[m], fi.bpb, maxwell_gob, scratch_linear_, scratch_linear_cap_);
            } else {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                for (uint32_t l = 0; l < eff_layers && ok; ++l) {
                    ok = EnsureScratchLinear(kBaseScratchBytes) &&
                         tiles.Stage(source, l * src_layer_stride, pitch_stride, dst + l * mip_dst_slice[m],
                                     maxwell_gob, scratch_linear_, scratch_linear_cap_);
                }
            }
            if (!ok) {
                staging_.ResetRange(stage_va - staging_.GpuBase(), staging_.Limit());
                discard();
                return image_failure();
            }
        }
        staging_.FlushWritten();
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, upload_levels, 0, eff_layers};
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    if (use_gpu_astc) {
        for (uint32_t m = 0; m < mip_levels; ++m) {
            if (stream_astc) {
                const AstcTiles tiles{mips[m], fi.block_w, fi.block_h, !block_linear};
                for (uint32_t l = 0; l < eff_layers; ++l) {
                    const uint64_t va = stage_va + mip_dst_off[m] + l * mip_dst_slice[m];
                    tiles.Visit([&](const AstcTiles::Tile& t) {
                        QueueAstcMipLayers(cb, va + t.offset, size_t(t.cols) * t.rows * 16,
                                           fi.block_w, fi.block_h, t.width, t.height, t.cols, t.rows,
                                           tex.image, m, l, 1u, astc_as_bc3,
                                           {static_cast<int32_t>(t.x), static_cast<int32_t>(t.y), 0});
                        return true;
                    });
                }
                continue;
            }
            QueueAstcMipLayers(cb, stage_va + mip_dst_off[m], mip_dst_slice[m],
                               fi.block_w, fi.block_h,
                               mips[m].width, mips[m].height,
                               mips[m].blocks_w, mips[m].blocks_h,
                               tex.image, m, 0u, eff_layers, astc_as_bc3);
        }
        astc_pending_finalize_.push_back({tex.image, VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_levels, 0u, eff_layers});
    } else if (mip_levels > 1u && block_linear) {
        VkBufferImageCopy copies[16]{};
        for (uint32_t m = 0; m < upload_levels; ++m) {
            const auto& mip = mips[first_upload_mip + m];
            copies[m].bufferOffset = stage_off + mip_dst_off[first_upload_mip + m];
            copies[m].imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, eff_layers};
            copies[m].imageExtent = {mip.width, mip.height, mip.depth};
        }
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   upload_levels, copies);
    } else {
        VkBufferImageCopy b2i{};
        b2i.bufferOffset = stage_off;
        b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, eff_layers};
        b2i.imageExtent = {width, height, eff_depth};
        ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
    }

    if (!use_gpu_astc) {
        VkImageMemoryBarrier b_samp{};
        b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        b_samp.image = tex.image;
        b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, upload_levels, 0, eff_layers};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &b_samp);
    }

    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    if (!tex.track_cpu_dirty && uploaded_guest_src_bytes >= 48u * 1024u) {
        if (orig_guest_src != nullptr &&
            (src_contig_bytes == 0u || uploaded_guest_src_bytes <= src_contig_bytes)) {
            platform::HintGuestRangeCold(orig_guest_src, uploaded_guest_src_bytes);
        } else if (mapping.translate != nullptr && mapping.fastmem != nullptr) {
            size_t done = 0u;
            while (done < uploaded_guest_src_bytes) {
                uint64_t contig = 0ull;
                const uint64_t gva = gpu_va + done;
                const uint64_t cpu = mapping.translate(gva, &contig, mapping.user);
                const size_t rem = uploaded_guest_src_bytes - done;
                if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                    const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
                    if (take >= 48u * 1024u) {
                        platform::HintGuestRangeCold(mapping.fastmem + cpu, take);
                    }
                    done += take;
                } else {
                    size_t step = 0x1000u - static_cast<size_t>(gva & 0xFFFu);
                    if (step > rem) step = rem;
                    done += step;
                }
            }
        }
    }
    ++frame_uploads_;
    NoteFrameUpload(gpu_va, width, height, eff_layers, mip_levels, tic_format,
                    static_cast<uint8_t>((use_gpu_astc ? 1u : 0u) | (astc_as_bc3 ? 2u : 0u)));
    const uint64_t px = static_cast<uint64_t>(width) * height * eff_layers;
    if (px >= frame_max_pixels_) {
        frame_max_pixels_ = px;
        frame_max_w_ = width;
        frame_max_h_ = height;
        frame_max_fmt_ = tic_format;
    }
    static uint32_t s_up_log_seq = 0u;
    ++s_up_log_seq;
    if (s_up_log_seq <= 16u || (s_up_log_seq % 256u) == 0u) {
        platform::Log("tex_cache: uploaded #%u (active=%zu) gpu=0x%llx %ux%u tic_fmt=0x%02x bl=%u bh=%u bc3=%u vram=%zuMiB",
                      s_up_log_seq, entries_.size(), static_cast<unsigned long long>(gpu_va),
                      width, height, tic_format, block_linear ? 1u : 0u, block_height_gobs,
                      astc_as_bc3 ? 1u : 0u, vram_bytes_ / (1024u * 1024u));
    }
    return inserted;
}

void TextureCache::DestroySparseArrays() {
    if (!ctx_ || !ctx_->device) {
        sparse_arrays_.clear();
        return;
    }
    for (auto& sa : sparse_arrays_) {
        for (auto& m : sa.layer_mem) {
            if (m != VK_NULL_HANDLE) {
                ctx_->FreeMemory(ctx_->device, m, nullptr);
                m = VK_NULL_HANDLE;
            }
        }
        sa.layer_mem.clear();
        if (sa.tail_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
            sa.tail_mem = VK_NULL_HANDLE;
        }
        if (sa.zero_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
            sa.zero_mem = VK_NULL_HANDLE;
        }
        if (sa.bind_fence != VK_NULL_HANDLE) {
            ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
            sa.bind_fence = VK_NULL_HANDLE;
        }
    }
    sparse_arrays_.clear();
    sparse_vram_bytes_ = 0;
}

bool TextureCache::NeedsSparseRefresh(const CachedTexture* tex) const {
    if (!tex) return false;
    if (tex->sparse_idx >= 0 && static_cast<size_t>(tex->sparse_idx) < sparse_arrays_.size()) {
        const auto& sa = sparse_arrays_[static_cast<size_t>(tex->sparse_idx)];
        if (sa.needs_refresh) return true;
        for (uint8_t d : sa.layer_dirty) {
            if (d != 0u) return true;
        }
        if (sa.last_scan_frame == UINT32_MAX || sa.last_scan_frame + 4u <= cur_frame_) {
            // Only rescan if there are still unbound layers
            for (uint8_t b : sa.layer_bound) {
                if (b == 0u) return true;
            }
        }
        return false;
    }
    if (tex->sparse_vol_idx >= 0 && static_cast<size_t>(tex->sparse_vol_idx) < sparse_volumes_.size()) {
        const auto& sv = sparse_volumes_[static_cast<size_t>(tex->sparse_vol_idx)];
        if (sv.image == VK_NULL_HANDLE) return false;
        if (sv.needs_refresh || sv.tail_dirty != 0u) return true;
        for (uint8_t d : sv.tile_dirty) {
            if (d != 0u) return true;
        }
        if ((sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_) &&
            sv.bound_tile_count < sv.total_tiles) {
            return true;
        }
    }
    return false;
}

namespace {
bool ProbeGuestSparseMapped(uint64_t base_va, uint32_t bytes,
                            TextureCache::TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0u) return false;
    uint32_t off = 0u;
    while (off < bytes) {
        uint64_t contig = 0;
        const uint64_t cpu = translate_span(base_va + off, &contig, user);
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0u) {
            return true;
        }
        uint32_t step = 65536u - static_cast<uint32_t>((base_va + off) & 65535u);
        if (step == 0u) step = 65536u;
        if (off + step > bytes) break;
        off += step;
    }
    return false;
}

const uint8_t* ReadGuestSparseMip(uint64_t base_va, uint32_t bytes, uint8_t* dst,
                                  const uint8_t* fastmem_base,
                                  TextureCache::TranslateSpanFn translate_span, void* user,
                                  platform::GuestParallelForFn pfor = nullptr, void* pctx = nullptr,
                                  uint8_t fill_byte = 0u, bool hint_cold = false) {
    if (!translate_span || !fastmem_base || !dst || bytes == 0u) return nullptr;
    uint64_t first_contig = 0;
    const uint64_t first_cpu = translate_span(base_va, &first_contig, user);
    if (first_cpu >= 0x100000ull && first_cpu < 0x4000000000ull && first_contig >= bytes) {
        const uint8_t* rp = platform::ReadGuestRangeNoUnpack(fastmem_base + first_cpu, bytes, dst, bytes, pfor, pctx);
        if (hint_cold && bytes >= 64u * 1024u) {
            platform::HintGuestRangeCold(fastmem_base + first_cpu, bytes);
        }
        return rp ? rp : dst;
    }
    uint32_t off = 0u;
    while (off < bytes) {
        uint64_t contig = 0;
        const uint64_t cpu = (off == 0u) ? (contig = first_contig, first_cpu)
                                         : translate_span(base_va + off, &contig, user);
        const uint32_t rem = bytes - off;
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0u) {
            const uint32_t take = (contig < rem) ? static_cast<uint32_t>(contig) : rem;
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu, take, dst + off, take, (take >= 1024u * 1024u) ? pfor : nullptr, pctx);
            if (rp != dst + off) std::memcpy(dst + off, rp, take);
            if (hint_cold && take >= 64u * 1024u) {
                platform::HintGuestRangeCold(fastmem_base + cpu, take);
            }
            off += take;
        } else {
            uint32_t step = 4096u - static_cast<uint32_t>((base_va + off) & 4095u);
            if (step == 0u) step = 4096u;
            if (step > rem) step = rem;
            std::memset(dst + off, fill_byte, step);
            off += step;
        }
    }
    return dst;
}
} // namespace

void TextureCache::RefreshSparseArray(VkCommandBuffer cb, int32_t sidx, const uint8_t* fastmem_base,
                                      TranslateSpanFn translate_span, void* translate_user,
                                      bool* out_staging_full, bool required) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || !fastmem_base || !translate_span) return;
    if (sidx < 0 || static_cast<size_t>(sidx) >= sparse_arrays_.size()) return;
    auto& sa = sparse_arrays_[static_cast<size_t>(sidx)];
    if (sa.image == VK_NULL_HANDLE || scratch_linear_ == nullptr || scratch_astc_ == nullptr) return;

    // Fast path: skip scanning when nothing is pending and we checked recently
    if (!sa.needs_refresh && sa.last_scan_frame != UINT32_MAX && sa.last_scan_frame + 4u > cur_frame_) {
        bool any_dirty = false;
        for (uint8_t d : sa.layer_dirty) {
            if (d != 0u) { any_dirty = true; break; }
        }
        if (!any_dirty) return;
    }
    sa.last_scan_frame = cur_frame_;

    const VkImageAspectFlags aspect = sa.is_depth ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const uint64_t layer_px = static_cast<uint64_t>(sa.host_w) * sa.host_h;
    size_t per_layer_stage = 0;
    for (uint32_t m = 0; m < sa.host_mips; ++m) {
        per_layer_stage += (static_cast<size_t>(sa.mip_bw[m]) * sa.mip_bh[m] * sa.bpb + 15u) & ~size_t{15};
    }
    const size_t per_layer_adesc = sa.use_gpu_astc ? (static_cast<size_t>(sa.host_mips) * astc_dset_stride_) : 0u;

    // 0. Reclaim any previously bound sparse layers that the guest subsequently unmapped (nx2:gpu 216 mh=0 / 213)
    //    so terrain layer turnover returns unused physical tiles before the next allocation.
    if (sa.use_sparse_vk && sa.zero_mem != VK_NULL_HANDLE && !sa.layer_bound.empty()) {
        uint32_t unmap_layers[64]{};
        uint32_t unmap_cnt = 0u;
        for (uint32_t l = 0; l < sa.eff_layers && unmap_cnt < 64u; ++l) {
            if (l >= sa.layer_bound.size() || sa.layer_bound[l] == 0u) continue;
            if (l >= sa.layer_dirty.size() || sa.layer_dirty[l] == 0u) continue;
            const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
            bool mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[0], sa.mip_src_bytes[0],
                                                 translate_span, translate_user);
            if (!mapped && sa.host_mips > 1u) {
                mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[1], sa.mip_src_bytes[1],
                                                translate_span, translate_user);
            }
            if (!mapped) {
                unmap_layers[unmap_cnt++] = l;
            }
        }
        if (unmap_cnt > 0u) {
            std::vector<VkSparseImageMemoryBind> unbind_img;
            std::vector<VkSparseMemoryBind> unbind_opq;
            const uint32_t total_img_mips = sa.mip_base + sa.host_mips;
            const bool has_tail = (sa.tail_lod < total_img_mips && sa.mip_tail_size > 0);
            for (uint32_t ui = 0; ui < unmap_cnt; ++ui) {
                const uint32_t l = unmap_layers[ui];
                for (uint32_t m = 0; m < sa.host_mips; ++m) {
                    const uint32_t dst_mip = sa.mip_base + m;
                    if (dst_mip >= sa.tail_lod) break;
                    const uint32_t mw = sa.mip_w[m];
                    const uint32_t mh = sa.mip_h[m];
                    for (uint32_t y = 0; y < mh; y += sa.tile_h) {
                        const uint32_t eh = (y + sa.tile_h <= mh) ? sa.tile_h : (mh - y);
                        for (uint32_t x = 0; x < mw; x += sa.tile_w) {
                            const uint32_t ew = (x + sa.tile_w <= mw) ? sa.tile_w : (mw - x);
                            VkSparseImageMemoryBind sb{};
                            sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                            sb.offset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
                            sb.extent = {ew, eh, 1u};
                            sb.memory = sa.zero_mem;
                            sb.memoryOffset = 0;
                            unbind_img.push_back(sb);
                        }
                    }
                }
                if (has_tail && !sa.single_tail) {
                    VkSparseMemoryBind ob{};
                    ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                    ob.size = sa.mip_tail_size;
                    ob.memory = sa.zero_mem;
                    ob.memoryOffset = 0;
                    unbind_opq.push_back(ob);
                }
            }
            VkSparseImageMemoryBindInfo uibi{sa.image, static_cast<uint32_t>(unbind_img.size()), unbind_img.data()};
            VkSparseImageOpaqueMemoryBindInfo uobi{sa.image, static_cast<uint32_t>(unbind_opq.size()), unbind_opq.data()};
            VkBindSparseInfo ubsi{};
            ubsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            ubsi.imageBindCount = unbind_img.empty() ? 0u : 1u;
            ubsi.pImageBinds = unbind_img.empty() ? nullptr : &uibi;
            ubsi.imageOpaqueBindCount = unbind_opq.empty() ? 0u : 1u;
            ubsi.pImageOpaqueBinds = unbind_opq.empty() ? nullptr : &uobi;
            ctx_->LockQueue();
            if (ctx_->DeviceWaitIdle && sa.created_frame != cur_frame_) {
                ctx_->WaitDevice();
            }
            ctx_->ResetFence(sa.bind_fence);
            const VkResult ubr = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &ubsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (ubr == VK_SUCCESS) {
                ctx_->WaitFence(sa.bind_fence);
                for (uint32_t ui = 0; ui < unmap_cnt; ++ui) {
                    const uint32_t l = unmap_layers[ui];
                    if (l < sa.layer_mem.size() && sa.layer_mem[l] != VK_NULL_HANDLE) {
                        ctx_->FreeMemory(ctx_->device, sa.layer_mem[l], nullptr);
                        sa.layer_mem[l] = VK_NULL_HANDLE;
                    }
                    sa.layer_bound[l] = 0u;
                    sa.layer_dirty[l] = 0u;
                    if (sa.bound_bytes >= sa.layer_bytes) sa.bound_bytes -= sa.layer_bytes;
                    else sa.bound_bytes = 0;
                    if (vram_bytes_ >= sa.layer_bytes) vram_bytes_ -= sa.layer_bytes;
                    else vram_bytes_ = 0;
                    if (sparse_vram_bytes_ >= sa.layer_bytes) sparse_vram_bytes_ -= sa.layer_bytes;
                    else sparse_vram_bytes_ = 0;
                }
                SyncMemoryAccount();
            }
        }
    }

    // 1. Select paced layers within our global per-frame GPU upload budget (boosted 2.6x for 120 frames
    //    right after a loading-screen transition so incoming map virtual textures populate immediately!)
    const bool trans_burst = (cur_frame_ <= transition_burst_until_frame_);
    const uint32_t max_frame_layers = (required || trans_burst) ? 64u : 24u;
    const uint32_t max_frame_astc_mips = trans_burst ? 384u : 160u;
    const uint64_t max_frame_px = trans_burst ? 64'000'000ull : 24'000'000ull;
    uint32_t todo_layers[64]{};
    uint32_t todo_cnt = 0u;
    bool more_remaining = false;
    size_t plan_stage = staging_.UsedBytes();
    size_t plan_adesc = sa.use_gpu_astc ? (astc_desc_buf_.UsedBytes() + astc_jobs_.size() * astc_dset_stride_) : 0u;

    for (uint32_t l = 0; l < sa.eff_layers; ++l) {
        const bool already_bound = (l < sa.layer_bound.size() && sa.layer_bound[l] != 0u);
        const bool is_dirty = (l < sa.layer_dirty.size() && sa.layer_dirty[l] != 0u);
        if (already_bound && !is_dirty) continue;

        const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
        bool mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[0], sa.mip_src_bytes[0],
                                             translate_span, translate_user);
        if (!mapped && sa.host_mips > 1u) {
            mapped = ProbeGuestSparseMapped(layer_base + sa.mip_src_off[1], sa.mip_src_bytes[1],
                                            translate_span, translate_user);
        }
        if (!mapped) {
            if (l < sa.layer_dirty.size()) sa.layer_dirty[l] = 0u;
            continue;
        }
        // Global per-frame budget check with forward-progress guarantee (always >= 1 layer when frame budget unused)
        const bool first_this_frame = (frame_sparse_layers_ == 0u && todo_cnt == 0u);
        bool over_budget = (todo_cnt >= max_frame_layers);
        if (!over_budget && !first_this_frame && !required) {
            if (sa.use_gpu_astc) {
                over_budget = (frame_sparse_astc_mips_ + sa.host_mips > max_frame_astc_mips) ||
                              (frame_sparse_px_ + layer_px > max_frame_px);
            } else if (sa.is_depth) {
                over_budget = (frame_sparse_layers_ >= max_frame_layers);
            } else {
                over_budget = (frame_sparse_layers_ >= max_frame_layers) || (frame_sparse_px_ + layer_px > max_frame_px);
            }
        }
        if (over_budget) {
            more_remaining = true;
            break;
        }
        if (plan_stage + per_layer_stage + 4096u > staging_.Limit() ||
            (sa.use_gpu_astc && plan_adesc + per_layer_adesc > astc_desc_buf_.Limit())) {
            if (out_staging_full) *out_staging_full = true;
            more_remaining = true;
            break;
        }
        // The logical image budget was checked at creation. Physical sparse tiles
        // include edge padding. Charge that padding to residency on successful bind
        // instead of silently leaving the remaining mapped layers on the zero tile.
        todo_layers[todo_cnt++] = l;
        plan_stage += per_layer_stage;
        plan_adesc += per_layer_adesc;
        ++frame_sparse_layers_;
        frame_sparse_px_ += layer_px;
        if (sa.use_gpu_astc) frame_sparse_astc_mips_ += sa.host_mips;
    }

    // 2. Batch all physical sparse memory binds for todo_layers into ONE vkQueueBindSparse + WaitForFences!
    if (sa.use_sparse_vk && todo_cnt > 0u) {
        std::vector<VkSparseImageMemoryBind> img_binds;
        std::vector<VkSparseMemoryBind> opq_binds;
        uint32_t newly_bound_layers[64]{};
        VkDeviceMemory newly_alloc_mem[64]{};
        uint32_t newly_cnt = 0u;
        uint32_t valid_todo = 0u;
        for (uint32_t ti = 0; ti < todo_cnt; ++ti) {
            const uint32_t l = todo_layers[ti];
            if (l < sa.layer_bound.size() && sa.layer_bound[l] != 0u) {
                todo_layers[valid_todo++] = l;
                continue;
            }
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr,
                                     sa.layer_bytes, sa.mem_type};
            VkDeviceMemory lmem = VK_NULL_HANDLE;
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                    EvictStale(45u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &lmem) != VK_SUCCESS) {
                        more_remaining = true;
                        break;
                    }
                }
            }
            VkDeviceSize mem_off = 0;
            const uint32_t total_img_mips = sa.mip_base + sa.host_mips;
            for (uint32_t m = 0; m < sa.host_mips; ++m) {
                const uint32_t dst_mip = sa.mip_base + m;
                if (dst_mip >= sa.tail_lod) break;
                const uint32_t mw = sa.mip_w[m];
                const uint32_t mh = sa.mip_h[m];
                VkSparseImageMemoryBind sb{};
                sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                sb.offset = {0, 0, 0};
                sb.extent = {mw, mh, 1u};
                sb.memory = lmem;
                sb.memoryOffset = mem_off;
                img_binds.push_back(sb);
                const uint64_t tx = (mw + sa.tile_w - 1u) / sa.tile_w;
                const uint64_t ty = (mh + sa.tile_h - 1u) / sa.tile_h;
                mem_off += tx * ty * sa.tile_bytes;
            }
            if (sa.tail_lod < total_img_mips && !sa.single_tail && sa.mip_tail_size > 0) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                ob.size = sa.mip_tail_size;
                ob.memory = lmem;
                ob.memoryOffset = mem_off;
                opq_binds.push_back(ob);
            }
            newly_bound_layers[newly_cnt] = l;
            newly_alloc_mem[newly_cnt] = lmem;
            ++newly_cnt;
            todo_layers[valid_todo++] = l;
        }
        todo_cnt = valid_todo;
        if (newly_cnt > 0u) {
            VkSparseImageMemoryBindInfo ibi{sa.image, static_cast<uint32_t>(img_binds.size()), img_binds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{sa.image, static_cast<uint32_t>(opq_binds.size()), opq_binds.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = img_binds.empty() ? 0u : 1u;
            bsi.pImageBinds = img_binds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = opq_binds.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = opq_binds.empty() ? nullptr : &obi;
            // PS5 RADV implements vkQueueBindSparse via synchronous CPU page-table unmap+remap
            // (radv_ps5_buffer_virtual_bind -> radv_ps5_vrange_bind). Wait for the in-flight N-1
            // GPU frame before mutating a previously submitted sparse image's page tables; a
            // brand-new image created this frame cannot be referenced by any in-flight work.
            ctx_->LockQueue();
            if (ctx_->DeviceWaitIdle && sa.created_frame != cur_frame_) {
                ctx_->WaitDevice();
            }
            ctx_->ResetFence(sa.bind_fence);
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) {
                for (uint32_t ni = 0; ni < newly_cnt; ++ni) {
                    ctx_->FreeMemory(ctx_->device, newly_alloc_mem[ni], nullptr);
                }
                platform::Log("tex_cache: sparse BindSparse batch (%u layers) failed (%d) on 0x%llx",
                              newly_cnt, static_cast<int>(br), static_cast<unsigned long long>(sa.gpu_va));
                todo_cnt = 0u;
                more_remaining = true;
            } else {
                ctx_->WaitFence(sa.bind_fence);
                for (uint32_t ni = 0; ni < newly_cnt; ++ni) {
                    const uint32_t l = newly_bound_layers[ni];
                    sa.layer_mem[l] = newly_alloc_mem[ni];
                    sa.layer_bound[l] = 1u;
                    sa.bound_bytes += sa.layer_bytes;
                    vram_bytes_ += sa.layer_bytes;
                    sparse_vram_bytes_ += sa.layer_bytes;
                }
                SyncMemoryAccount();
            }
        }
    }

    uint32_t uploaded = 0u;
    bool staged_any = false;

    // Batch-allocate staging once for all todo_cnt layers so demand_sparse commits any needed
    // 4 MiB chunks in a single vkQueueBindSparse + WaitFence instead of 1 per mip!
    const size_t total_batch_stage = static_cast<size_t>(todo_cnt) * per_layer_stage;
    void* batch_cpu = nullptr;
    uint64_t batch_va = 0ull;
    const bool has_batch_stage = (total_batch_stage > 0u) &&
                                 staging_.Allocate(total_batch_stage, 16, &batch_cpu, &batch_va);
    size_t batch_cursor = 0u;

    struct SparseDeswizzleWork {
        uint8_t* dst;
        const uint8_t* src;
        uint32_t bw, bh, bpb, bh_gobs, gobs_x;
        bool maxwell;
    };
    const auto run_sparse_tiles = [](uint32_t begin, uint32_t end, uint32_t, void* u) {
        const auto& w = *static_cast<const SparseDeswizzleWork*>(u);
        DeswizzleBlockLinearAlignedTiles(w.dst, w.src, w.bw, w.bh, w.bpb, w.bh_gobs, w.gobs_x,
                                         begin, end, w.maxwell);
    };

    for (uint32_t ti = 0; ti < todo_cnt; ++ti) {
        const uint32_t l = todo_layers[ti];
        const uint64_t layer_base = sa.gpu_va + static_cast<uint64_t>(l) * sa.src_layer_stride;
        if (!sa.use_sparse_vk) {
            sa.layer_bound[l] = 1u;
        }

        // Transition layer `l` resident mips to TRANSFER_DST_OPTIMAL
        VkImageMemoryBarrier to_dst{};
        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        to_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
        to_dst.image = sa.image;
        to_dst.subresourceRange = {aspect, sa.mip_base, sa.host_mips, l, 1u};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_dst);

        bool layer_incomplete = false;
        for (uint32_t m = 0; m < sa.host_mips; ++m) {
            const uint32_t dst_mip = sa.mip_base + m;
            const uint32_t mw = sa.mip_w[m];
            const uint32_t mh = sa.mip_h[m];
            const uint32_t mbw = sa.mip_bw[m];
            const uint32_t mbh = sa.mip_bh[m];
            const size_t m_slice = static_cast<size_t>(mbw) * mbh * sa.bpb;
            const size_t m_aligned = (m_slice + 15u) & ~size_t{15};
            if (!EnsureScratchAstc(sa.mip_src_bytes[m])) continue;

            uint8_t* mip_dst = nullptr;
            uint64_t stage_va = 0ull;
            if (has_batch_stage && batch_cursor + m_aligned <= total_batch_stage) {
                mip_dst = static_cast<uint8_t*>(batch_cpu) + batch_cursor;
                stage_va = batch_va + batch_cursor;
                batch_cursor += m_aligned;
            } else {
                void* mcpu = nullptr;
                if (!staging_.Allocate(m_slice, 16, &mcpu, &stage_va)) {
                    if (out_staging_full) *out_staging_full = true;
                    more_remaining = true;
                    layer_incomplete = true;
                    break;
                }
                mip_dst = static_cast<uint8_t*>(mcpu);
            }

            const uint8_t* src_mip = ReadGuestSparseMip(
                layer_base + sa.mip_src_off[m], sa.mip_src_bytes[m],
                scratch_astc_, fastmem_base, translate_span, translate_user,
                pfor_fn_, pfor_ctx_, sa.is_depth ? 0xFFu : 0x00u, /*hint_cold=*/!sa.is_depth);
            if (!src_mip) src_mip = scratch_astc_;
            const uint32_t tile_cnt = BlockLinearTileCount(mbw, mbh, sa.bpb, sa.mip_bh_gobs[m]);
            if (pfor_fn_ != nullptr && m_slice >= 128u * 1024u && tile_cnt >= 16u) {
                SparseDeswizzleWork dw{mip_dst, src_mip, mbw, mbh, sa.bpb,
                                       sa.mip_bh_gobs[m], sa.mip_gobs_x[m], sa.maxwell_gob};
                pfor_fn_(tile_cnt, run_sparse_tiles, &dw, pfor_ctx_);
            } else {
                DeswizzleBlockLinearAligned(mip_dst, src_mip, mbw, mbh, sa.bpb,
                                            sa.mip_bh_gobs[m], sa.mip_gobs_x[m], sa.maxwell_gob);
            }
            if (sa.is_depth && m == 0u) {
                const auto* z16 = reinterpret_cast<const uint16_t*>(mip_dst);
                const size_t npx = static_cast<size_t>(mw) * mh;
                uint16_t mx = 0u;
                for (size_t i = 0; i < npx; ++i) {
                    if (z16[i] > mx) { mx = z16[i]; break; }
                }
                if (mx == 0u) {
                    std::memset(mip_dst, 0xFF, m_slice);
                }
            }

            staged_any = true;
            const VkDeviceSize stage_off = stage_va - staging_.GpuBase();

            if (sa.use_gpu_astc) {
                QueueAstcMipLayers(cb, stage_va, m_slice, sa.block_w, sa.block_h,
                                   mw, mh, mbw, mbh, sa.image, dst_mip, l, 1u, sa.astc_as_bc3);
            } else {
                VkBufferImageCopy b2i{};
                b2i.bufferOffset = stage_off;
                b2i.imageSubresource = {aspect, dst_mip, l, 1u};
                b2i.imageExtent = {mw, mh, 1u};
                ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), sa.image,
                                           VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);
            }
        }

        if (sa.use_gpu_astc) {
            astc_pending_finalize_.push_back({sa.image, aspect, sa.mip_base, sa.host_mips, l, 1u});
        } else {
            VkImageMemoryBarrier to_samp{};
            to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_samp.image = sa.image;
            to_samp.subresourceRange = {aspect, sa.mip_base, sa.host_mips, l, 1u};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &to_samp);
        }
        if (l < sa.layer_dirty.size()) {
            if (layer_incomplete) sa.layer_dirty[l] = 1u;
            else sa.layer_dirty[l] = 0u;
        }
        ++uploaded;
        ++frame_uploads_;
        NoteFrameUpload(sa.gpu_va, sa.host_w, sa.host_h, 1u, sa.host_mips, sa.tic_format,
                        static_cast<uint8_t>((sa.use_gpu_astc ? 1u : 0u) | (sa.astc_as_bc3 ? 2u : 0u) | 4u));
    }

    if (staged_any) {
        staging_.FlushWritten();
    }
    sa.needs_refresh = more_remaining;
    if (more_remaining) has_pending_sparse_ = true;
    if (uploaded > 0u) {
        uint32_t total_bound = 0u;
        for (uint8_t b : sa.layer_bound) total_bound += (b != 0u) ? 1u : 0u;
        platform::Log("tex_cache: sparse 0x%llx uploaded +%u layers (%u/%u bound, %llu MiB, more=%u)",
                      static_cast<unsigned long long>(sa.gpu_va), uploaded, total_bound, sa.eff_layers,
                      static_cast<unsigned long long>(sa.bound_bytes >> 20), more_remaining ? 1u : 0u);
    }
}

void TextureCache::RefreshPendingSparseArrays(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                              const uint8_t* fastmem_base,
                                              TranslateSpanFn translate_span, void* translate_user) {
    if (!get_cb || !fastmem_base || !translate_span ||
        (sparse_arrays_.empty() && sparse_volumes_.empty())) return;
    bool still_pending = false;
    bool staging_hit = false;
    for (size_t i = 0; i < sparse_arrays_.size(); ++i) {
        auto& sa = sparse_arrays_[i];
        if (sa.image == VK_NULL_HANDLE) continue;
        bool want = sa.needs_refresh;
        if (!want) {
            for (uint8_t d : sa.layer_dirty) {
                if (d != 0u) { want = true; break; }
            }
        }
        if (!want && sa.last_scan_frame != UINT32_MAX && sa.last_scan_frame + 4u <= cur_frame_) {
            for (uint8_t b : sa.layer_bound) {
                if (b == 0u) { want = true; break; }
            }
        }
        if (!want) continue;
        // Stop early if global per-frame budget is already consumed (resume smoothly next frame!)
        if (frame_sparse_layers_ > 0u &&
            ((sa.use_gpu_astc && (frame_sparse_astc_mips_ + sa.host_mips > 160u || frame_sparse_px_ >= 24'000'000ull)) ||
             (!sa.use_gpu_astc && !sa.is_depth && (frame_sparse_layers_ >= 24u || frame_sparse_px_ >= 24'000'000ull)) ||
             (sa.is_depth && frame_sparse_layers_ >= 24u))) {
            still_pending = true;
            continue;
        }
        VkCommandBuffer cb = get_cb(cb_user);
        bool staging_full = false;
        RefreshSparseArray(cb, static_cast<int32_t>(i), fastmem_base, translate_span, translate_user, &staging_full, false);
        if (sa.needs_refresh) still_pending = true;
        if (staging_full) {
            still_pending = true;
            staging_hit = true;
            break;
        }
    }
    for (size_t i = 0; i < sparse_volumes_.size() && !staging_hit; ++i) {
        auto& sv = sparse_volumes_[i];
        if (sv.image == VK_NULL_HANDLE) continue;
        bool want = sv.needs_refresh || sv.tail_dirty != 0u;
        if (!want) {
            for (uint8_t d : sv.tile_dirty) {
                if (d != 0u) { want = true; break; }
            }
        }
        if (!want && sv.bound_tile_count < sv.total_tiles &&
            (sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_)) {
            want = true;
        }
        if (!want) continue;
        VkCommandBuffer cb = get_cb(cb_user);
        bool staging_full = false;
        RefreshSparseVolume(cb, static_cast<int32_t>(i), fastmem_base, translate_span, translate_user,
                            &staging_full, false, nullptr);
        if (sv.needs_refresh || sv.tail_dirty != 0u) still_pending = true;
        if (staging_full) {
            still_pending = true;
            break;
        }
    }
    has_pending_sparse_ = still_pending;
}

const CachedTexture* TextureCache::UploadSparseArrayFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                            const uint8_t* fastmem_base,
                                                            TranslateSpanFn translate_span, void* translate_user,
                                                            uint32_t width, uint32_t height, uint32_t depth,
                                                            uint32_t tic_format, bool srgb, bool block_linear,
                                                            uint32_t block_height_gobs, uint32_t swizzle_bits,
                                                            uint32_t comp_type, uint32_t max_mip_level,
                                                            uint32_t min_mip_level, uint32_t tile_width_spacing,
                                                            uint32_t res_max_mip_level,
                                                            bool* out_staging_full,
                                                            bool maxwell_gob) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || !fastmem_base || !translate_span || !block_linear) return nullptr;
    if (width == 0 || height == 0 || depth < 2u || depth > 2048u) return nullptr;

    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              (5ull << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);
    // A sampled array cannot wait for next frame's background refresh budget.
    // Process bounded bind batches until mapped layers are ready or staging needs recycling.
    auto populate = [&](int32_t index) {
        size_t before;
        do {
            before = staging_.UsedBytes();
            RefreshSparseArray(cb, index, fastmem_base, translate_span, translate_user, out_staging_full, true);
        } while (sparse_arrays_[index].needs_refresh && staging_.UsedBytes() > before &&
                 (!out_staging_full || !*out_staging_full));
    };
    if (const auto* existing = Find(gpu_va, width, height, view_key)) {
        if (existing->sparse_idx >= 0) populate(existing->sparse_idx);
        return existing;
    }
    if (active_count_ >= kMaxTextures) return nullptr;

    const bool is_depth_z16 = (tic_format == 0x3Au);
    const TicFormatInfo fi = is_depth_z16 ? TicFormatInfo{VK_FORMAT_D16_UNORM, 1u, 1u, 2u, false}
                                          : MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED) return nullptr;
    const VkImageAspectFlags img_aspect = is_depth_z16 ? VK_IMAGE_ASPECT_DEPTH_BIT : VK_IMAGE_ASPECT_COLOR_BIT;
    const bool use_gpu_astc = fi.is_astc && ClaimAstcWorkspace();
    if (fi.is_astc && !use_gpu_astc) return nullptr;

    uint32_t max_dim_mips = 1u;
    {
        uint32_t md = (width > height) ? width : height;
        while (md > 1u && max_dim_mips < 15u) {
            md >>= 1;
            ++max_dim_mips;
        }
    }
    const uint32_t guest_mips = (max_mip_level + 1u < max_dim_mips) ? (max_mip_level + 1u) : max_dim_mips;
    TegraMipLevelInfo mips[16]{};
    size_t src_layer_stride = 0;
    ComputeTegraMipLayout(width, height, 1u, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs, 1u, tile_width_spacing, guest_mips,
                          false, mips, &src_layer_stride);

    const VkFormat host_vk_fmt = use_gpu_astc ? (srgb ? VK_FORMAT_BC3_SRGB_BLOCK : VK_FORMAT_BC3_UNORM_BLOCK) : fi.vk_fmt;
    const uint32_t host_bw = use_gpu_astc ? 4u : fi.block_w;
    const uint32_t host_bh = use_gpu_astc ? 4u : fi.block_h;
    const uint32_t host_bpb = use_gpu_astc ? 16u : fi.bpb;

    // Check the logical payload here. Sparse allocations also include tile padding.
    uint32_t level_offset = 0u;
    auto calc_host_layer_bytes = [&](uint32_t skip) -> uint64_t {
        uint64_t sum = 0;
        for (uint32_t gm = skip; gm < guest_mips; ++gm) {
            const uint32_t bx = (mips[gm].width + host_bw - 1u) / host_bw;
            const uint32_t by = (mips[gm].height + host_bh - 1u) / host_bh;
            sum += static_cast<uint64_t>(bx) * by * host_bpb;
        }
        return sum;
    };
    constexpr uint64_t max_dense_target = 256ull << 20;
    while (level_offset + 1u < guest_mips) {
        const uint32_t hw = mips[level_offset].width;
        const uint32_t hh = mips[level_offset].height;
        const uint64_t lb = calc_host_layer_bytes(level_offset);
        if (hw <= 4096u && hh <= 4096u && lb <= 64ull * 1024 * 1024 &&
            lb * depth <= max_dense_target && mips[level_offset].src_bytes <= kMaxScratchBytes) {
            break;
        }
        ++level_offset;
    }
    const uint32_t host_w = mips[level_offset].width;
    const uint32_t host_h = mips[level_offset].height;
    const uint32_t host_mips = guest_mips - level_offset;
    const uint64_t dense_est = calc_host_layer_bytes(level_offset) * depth;
    const bool use_sparse_vk = !is_depth_z16 && ctx_->has_sparse_image_2d && ctx_->has_sparse_aliased &&
                               ctx_->GetImageSparseMemoryRequirements != nullptr &&
                               ctx_->QueueBindSparse != nullptr &&
                               (dense_est > 64ull * 1024 * 1024);
    // Preserve true guest dimensions & mip indices on sparse arrays when level_offset > 0:
    // keep mips [0 .. level_offset-1] unbound (0 extra VRAM) and clamp sampler minLod to
    // level_offset so OpImageQueryLod and OpImageSampleExplicitLod stay in guest mip space.
    const bool true_extent_sparse = use_sparse_vk && level_offset > 0u &&
                                    width <= ctx_->max_image_dim_2d && height <= ctx_->max_image_dim_2d;
    const uint32_t img_w = true_extent_sparse ? width : host_w;
    const uint32_t img_h = true_extent_sparse ? height : host_h;
    const uint32_t img_mips = true_extent_sparse ? guest_mips : host_mips;
    const uint32_t mip_base = true_extent_sparse ? level_offset : 0u;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = use_sparse_vk
                    ? (VK_IMAGE_CREATE_SPARSE_BINDING_BIT | VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                       VK_IMAGE_CREATE_SPARSE_ALIASED_BIT)
                    : 0u;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = host_vk_fmt;
    ici.extent = {img_w, img_h, 1u};
    ici.mipLevels = img_mips;
    ici.arrayLayers = depth;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkImage img = VK_NULL_HANDLE;
    const VkResult cr = ctx_->CreateImage(ctx_->device, &ici, nullptr, &img);
    if (cr != VK_SUCCESS) {
        platform::Log("tex_cache: sparse CreateImage failed (%d) gpu=0x%llx %ux%ux%u host=%ux%u mips=%u fmt=%d sparse=%u",
                      static_cast<int>(cr), static_cast<unsigned long long>(gpu_va),
                      width, height, depth, host_w, host_h, host_mips, static_cast<int>(host_vk_fmt),
                      use_sparse_vk ? 1u : 0u);
        return ImageFailure();
    }

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img, &ireq);
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    SparseArrayState sa{};
    sa.gpu_va = gpu_va;
    sa.guest_w = width;
    sa.guest_h = height;
    sa.eff_layers = depth;
    sa.host_w = host_w;
    sa.host_h = host_h;
    sa.host_mips = host_mips;
    sa.level_offset = level_offset;
    sa.mip_base = mip_base;
    sa.tic_format = tic_format;
    sa.comp_type = comp_type;
    sa.block_w = fi.block_w;
    sa.block_h = fi.block_h;
    sa.bpb = fi.bpb;
    sa.is_astc = fi.is_astc;
    sa.is_depth = is_depth_z16;
    sa.srgb = srgb;
    sa.maxwell_gob = maxwell_gob;
    sa.use_gpu_astc = use_gpu_astc;
    sa.astc_as_bc3 = use_gpu_astc;
    sa.use_sparse_vk = use_sparse_vk;
    sa.created_frame = cur_frame_;
    sa.mem_type_bits = ireq.memoryTypeBits;
    sa.mem_type = mt;
    sa.src_layer_stride = src_layer_stride;
    sa.image = img;
    sa.layer_mem.assign(depth, VK_NULL_HANDLE);
    sa.layer_bound.assign(depth, 0u);
    sa.layer_dirty.assign(depth, 0u);
    for (uint32_t m = 0; m < host_mips && m < 16u; ++m) {
        const auto& gm = mips[level_offset + m];
        sa.mip_src_off[m] = static_cast<uint32_t>(gm.src_offset);
        sa.mip_src_bytes[m] = static_cast<uint32_t>(gm.src_bytes);
        sa.mip_w[m] = gm.width;
        sa.mip_h[m] = gm.height;
        sa.mip_bw[m] = gm.blocks_w;
        sa.mip_bh[m] = gm.blocks_h;
        sa.mip_bh_gobs[m] = gm.bh_gobs;
        sa.mip_gobs_x[m] = gm.gobs_x;
    }

    VkDeviceMemory dense_mem = VK_NULL_HANDLE;
    uint64_t dense_off = 0;
    int32_t dense_slab = -1;
    uint64_t dense_alloc = 0;
    uint32_t dense_mt = mt;
    if (use_sparse_vk) {
        uint32_t sreq_cnt = 0;
        ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, nullptr);
        std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
        if (sreq_cnt > 0u) {
            ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, sreqs.data());
        }
        VkSparseImageMemoryRequirements csreq{};
        bool found_c = false;
        for (const auto& sr : sreqs) {
            if ((sr.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0) {
                csreq = sr;
                found_c = true;
                break;
            }
        }
        if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
            csreq.formatProperties.imageGranularity.height == 0u) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        sa.tile_bytes = ireq.alignment ? ireq.alignment : 65536ull;
        sa.tile_w = csreq.formatProperties.imageGranularity.width;
        sa.tile_h = csreq.formatProperties.imageGranularity.height;
        sa.tail_lod = (csreq.imageMipTailFirstLod < img_mips) ? csreq.imageMipTailFirstLod : img_mips;
        sa.single_tail = (csreq.formatProperties.flags & VK_SPARSE_IMAGE_FORMAT_SINGLE_MIPTAIL_BIT) != 0;
        sa.mip_tail_offset = csreq.imageMipTailOffset;
        sa.mip_tail_size = csreq.imageMipTailSize;
        sa.mip_tail_stride = csreq.imageMipTailStride;
        uint64_t lb = 0;
        for (uint32_t m = 0; m < host_mips; ++m) {
            const uint32_t dst_mip = mip_base + m;
            if (dst_mip >= sa.tail_lod) break;
            const uint64_t tx = (sa.mip_w[m] + sa.tile_w - 1u) / sa.tile_w;
            const uint64_t ty = (sa.mip_h[m] + sa.tile_h - 1u) / sa.tile_h;
            lb += tx * ty * sa.tile_bytes;
        }
        const bool has_tail = (sa.tail_lod < img_mips && sa.mip_tail_size > 0);
        if (has_tail && !sa.single_tail) {
            lb += ((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes;
        }
        sa.layer_bytes = lb;

        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (ctx_->CreateFence(ctx_->device, &fci, nullptr, &sa.bind_fence) != VK_SUCCESS) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }

        const uint64_t zero_sz =
            (has_tail && !sa.single_tail && sa.mip_tail_size > sa.tile_bytes)
                ? (((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes)
                : sa.tile_bytes;
        VkMemoryAllocateInfo zmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, zero_sz, mt};
        if (ctx_->AllocateMemory(ctx_->device, &zmai, nullptr, &sa.zero_mem) != VK_SUCCESS) {
            ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        if ((ctx_->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
            void* zp = nullptr;
            if (ctx_->MapMemory(ctx_->device, sa.zero_mem, 0, zero_sz, 0, &zp) == VK_SUCCESS && zp) {
                std::memset(zp, 0, static_cast<size_t>(zero_sz));
                sa.known_hole_fill = (ctx_->mem_props.memoryTypes[mt].propertyFlags &
                                       VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) != 0;
                ctx_->UnmapMemory(ctx_->device, sa.zero_mem);
            }
        }
        sa.bound_bytes += zero_sz;

        std::vector<VkSparseImageMemoryBind> init_binds;
        std::vector<VkSparseMemoryBind> init_opq;
        for (uint32_t l = 0; l < depth; ++l) {
            for (uint32_t m = 0; m < host_mips; ++m) {
                const uint32_t dst_mip = mip_base + m;
                if (dst_mip >= sa.tail_lod) break;
                const uint32_t mw = sa.mip_w[m];
                const uint32_t mh = sa.mip_h[m];
                for (uint32_t y = 0; y < mh; y += sa.tile_h) {
                    const uint32_t eh = (y + sa.tile_h <= mh) ? sa.tile_h : (mh - y);
                    for (uint32_t x = 0; x < mw; x += sa.tile_w) {
                        const uint32_t ew = (x + sa.tile_w <= mw) ? sa.tile_w : (mw - x);
                        VkSparseImageMemoryBind sb{};
                        sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, dst_mip, l};
                        sb.offset = {static_cast<int32_t>(x), static_cast<int32_t>(y), 0};
                        sb.extent = {ew, eh, 1u};
                        sb.memory = sa.zero_mem;
                        sb.memoryOffset = 0;
                        init_binds.push_back(sb);
                    }
                }
            }
            if (has_tail && !sa.single_tail) {
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset + static_cast<uint64_t>(l) * sa.mip_tail_stride;
                ob.size = sa.mip_tail_size;
                ob.memory = sa.zero_mem;
                ob.memoryOffset = 0;
                init_opq.push_back(ob);
            }
        }
        if (has_tail && sa.single_tail) {
            const uint64_t tsz = ((sa.mip_tail_size + sa.tile_bytes - 1ull) / sa.tile_bytes) * sa.tile_bytes;
            VkMemoryAllocateInfo tmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, tsz, mt};
            if (ctx_->AllocateMemory(ctx_->device, &tmai, nullptr, &sa.tail_mem) == VK_SUCCESS) {
                if ((ctx_->mem_props.memoryTypes[mt].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0) {
                    void* tp = nullptr;
                    if (ctx_->MapMemory(ctx_->device, sa.tail_mem, 0, tsz, 0, &tp) == VK_SUCCESS && tp) {
                        std::memset(tp, 0, static_cast<size_t>(tsz));
                        ctx_->UnmapMemory(ctx_->device, sa.tail_mem);
                    }
                }
                sa.bound_bytes += tsz;
                VkSparseMemoryBind ob{};
                ob.resourceOffset = sa.mip_tail_offset;
                ob.size = sa.mip_tail_size;
                ob.memory = sa.tail_mem;
                ob.memoryOffset = 0;
                init_opq.push_back(ob);
            }
        }
        if (!init_binds.empty() || !init_opq.empty()) {
            VkSparseImageMemoryBindInfo ibi{img, static_cast<uint32_t>(init_binds.size()), init_binds.data()};
            VkSparseImageOpaqueMemoryBindInfo obi{img, static_cast<uint32_t>(init_opq.size()), init_opq.data()};
            VkBindSparseInfo bsi{};
            bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
            bsi.imageBindCount = init_binds.empty() ? 0u : 1u;
            bsi.pImageBinds = init_binds.empty() ? nullptr : &ibi;
            bsi.imageOpaqueBindCount = init_opq.empty() ? 0u : 1u;
            bsi.pImageOpaqueBinds = init_opq.empty() ? nullptr : &obi;
            ctx_->LockQueue();
            const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1, &bsi, sa.bind_fence);
            ctx_->UnlockQueue();
            if (br != VK_SUCCESS) {
                platform::Log("tex_cache: sparse initial zero-bind failed (%d) on 0x%llx",
                              static_cast<int>(br), static_cast<unsigned long long>(gpu_va));
                ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
                if (sa.tail_mem) ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
                ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
                ctx_->DestroyImage(ctx_->device, img, nullptr);
                return ImageFailure();
            }
            ctx_->WaitFence(sa.bind_fence);
        }
    } else {
        if (!AllocImageMem(ireq, &dense_mem, &dense_off, &dense_slab, &dense_alloc, &dense_mt)) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            EvictStale(240u);
            return ImageFailure();
        }
        if (ctx_->BindImageMemory(ctx_->device, img, dense_mem, dense_off) != VK_SUCCESS) {
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            ReturnImageMem(dense_mem, dense_off, dense_slab, dense_alloc, dense_mt);
            return ImageFailure();
        }
    }

    auto map_swiz = [](uint32_t s) -> VkComponentSwizzle {
        switch (s & 7u) {
        case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
        case 2u: return VK_COMPONENT_SWIZZLE_R;
        case 3u: return VK_COMPONENT_SWIZZLE_G;
        case 4u: return VK_COMPONENT_SWIZZLE_B;
        case 5u: return VK_COMPONENT_SWIZZLE_A;
        case 6u:
        case 7u: return VK_COMPONENT_SWIZZLE_ONE;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
        }
    };
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = host_vk_fmt;
    if (!is_depth_z16 && swizzle_bits != 0) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    const uint32_t base_mip = true_extent_sparse
                                  ? ((min_mip_level < img_mips) ? min_mip_level : 0u)
                                  : ((min_mip_level > level_offset && (min_mip_level - level_offset) < host_mips)
                                         ? (min_mip_level - level_offset) : 0u);
    const uint32_t max_v_mip = true_extent_sparse
                                   ? ((res_max_mip_level < img_mips && res_max_mip_level >= base_mip)
                                          ? res_max_mip_level : (img_mips - 1u))
                                   : ((res_max_mip_level >= level_offset && (res_max_mip_level - level_offset) < host_mips &&
                                       (res_max_mip_level - level_offset) >= base_mip)
                                          ? (res_max_mip_level - level_offset) : (host_mips - 1u));
    ivci.subresourceRange = {img_aspect, base_mip, max_v_mip - base_mip + 1u, 0, depth};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS) {
        // The initial sparse bind, if issued, has completed at this point.
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        if (sa.bind_fence) ctx_->DestroyFence(ctx_->device, sa.bind_fence, nullptr);
        if (sa.zero_mem) ctx_->FreeMemory(ctx_->device, sa.zero_mem, nullptr);
        if (sa.tail_mem) ctx_->FreeMemory(ctx_->device, sa.tail_mem, nullptr);
        if (dense_mem) ReturnImageMem(dense_mem, dense_off, dense_slab, dense_alloc, dense_mt);
        return ImageFailure();
    }
    vram_bytes_ += dense_alloc + sa.bound_bytes;
    sparse_vram_bytes_ += dense_alloc + sa.bound_bytes;

    if (is_depth_z16 && scratch_linear_ != nullptr) {
        const size_t ones_bytes = static_cast<size_t>(host_w) * host_h * 2u;
        uint64_t stage_va = 0;
        if (EnsureScratchLinear(ones_bytes)) {
            std::memset(scratch_linear_, 0xFF, ones_bytes);
            if (staging_.PushCopy(scratch_linear_, ones_bytes, 16, &stage_va)) {
                const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
                staging_.FlushWritten();
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = img;
                to_clr.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, host_mips, 0, depth};
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_clr);
                std::vector<VkBufferImageCopy> clr_b2i;
                clr_b2i.reserve(static_cast<size_t>(host_mips) * depth);
                for (uint32_t m = 0; m < host_mips; ++m) {
                    for (uint32_t l = 0; l < depth; ++l) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = stage_off;
                        b2i.imageSubresource = {VK_IMAGE_ASPECT_DEPTH_BIT, m, l, 1u};
                        b2i.imageExtent = {sa.mip_w[m], sa.mip_h[m], 1u};
                        clr_b2i.push_back(b2i);
                    }
                }
                ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(clr_b2i.size()), clr_b2i.data());
                sa.known_hole_fill = true; // D16 uses the all-ones (1.0) fill.
                VkImageMemoryBarrier to_rd{};
                to_rd.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_rd.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_rd.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_rd.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_rd.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_rd.image = img;
                to_rd.subresourceRange = {VK_IMAGE_ASPECT_DEPTH_BIT, 0, host_mips, 0, depth};
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_rd);
            } else {
                VkImageMemoryBarrier init_bar{};
                init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                init_bar.image = img;
                init_bar.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &init_bar);
            }
        }
    } else if (!use_sparse_vk && scratch_linear_ != nullptr) {
        // Zero-initialize all layers of a dense color array once on creation using a persistent
        // pre-zeroed 4 MiB VkBuffer (0 CPU memset, 0 WC staging copy!) so paced multi-frame layer
        // streaming always samples clean transparent black without a single-frame upload hitch.
        const size_t zero_bytes = sa.use_gpu_astc
                                      ? (static_cast<size_t>((host_w + 3u) >> 2) * ((host_h + 3u) >> 2) * 16u)
                                      : (static_cast<size_t>(sa.mip_bw[0]) * sa.mip_bh[0] * sa.bpb);
        bool did_zero = false;
        constexpr size_t kZeroBufBytes = 8ull * 1024 * 1024;
        if (zero_bytes > 0 && zero_bytes <= kZeroBufBytes) {
            if (!zero_buf_ready_) {
                if (zero_buf_.Init(ctx_, kZeroBufBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) {
                    void* zp = nullptr;
                    uint64_t zva = 0;
                    if (zero_buf_.Allocate(kZeroBufBytes, 16, &zp, &zva) && zp != nullptr) {
                        std::memset(zp, 0, kZeroBufBytes);
                        zero_buf_.FlushWritten();
                        zero_buf_ready_ = true;
                    } else {
                        zero_buf_.Shutdown();
                    }
                }
            }
            if (zero_buf_ready_ && zero_bytes <= zero_buf_.Capacity()) {
                VkImageMemoryBarrier to_clr{};
                to_clr.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_clr.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                to_clr.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_clr.image = img;
                to_clr.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                to_clr.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_clr);
                std::vector<VkBufferImageCopy> clr_b2i;
                clr_b2i.reserve(static_cast<size_t>(host_mips) * depth);
                for (uint32_t m = 0; m < host_mips; ++m) {
                    for (uint32_t l = 0; l < depth; ++l) {
                        VkBufferImageCopy b2i{};
                        b2i.bufferOffset = 0;
                        b2i.imageSubresource = {img_aspect, m, l, 1u};
                        b2i.imageExtent = {sa.mip_w[m], sa.mip_h[m], 1u};
                        clr_b2i.push_back(b2i);
                    }
                }
                ctx_->CmdCopyBufferToImage(cb, zero_buf_.Handle(), img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                           static_cast<uint32_t>(clr_b2i.size()), clr_b2i.data());
                VkImageMemoryBarrier to_rd{};
                to_rd.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_rd.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_rd.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_rd.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_rd.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_rd.image = img;
                to_rd.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
                ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_rd);
                did_zero = true;
                sa.known_hole_fill = true;
            }
        }
        if (!did_zero) {
            VkImageMemoryBarrier init_bar{};
            init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            init_bar.image = img;
            init_bar.subresourceRange = {img_aspect, 0, host_mips, 0, depth};
            init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &init_bar);
        }
    } else {
        VkImageMemoryBarrier init_bar{};
        init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
        init_bar.image = img;
        init_bar.subresourceRange = {img_aspect, 0, img_mips, 0, depth};
        init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &init_bar);
    }

    int32_t sidx = -1;
    for (size_t k = 0; k < sparse_arrays_.size(); ++k) {
        const auto& slot = sparse_arrays_[k];
        if (slot.image == VK_NULL_HANDLE && slot.layer_mem.empty() &&
            slot.tail_mem == VK_NULL_HANDLE && slot.zero_mem == VK_NULL_HANDLE &&
            slot.bind_fence == VK_NULL_HANDLE) {
            sidx = static_cast<int32_t>(k);
            sparse_arrays_[k] = std::move(sa);
            break;
        }
    }
    if (sidx < 0) {
        sidx = static_cast<int32_t>(sparse_arrays_.size());
        sparse_arrays_.push_back(std::move(sa));
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    tex.guest_bytes = static_cast<uint64_t>(src_layer_stride) * depth;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.alloc_bytes = dense_alloc;
    tex.mem_type = dense_mt;
    tex.last_frame = cur_frame_;
    tex.image = img;
    tex.memory = dense_mem;
    tex.mem_offset = dense_off;
    tex.slab_id = dense_slab;
    tex.view = view;
    tex.sparse_idx = sidx;
    tex.min_lod_clamp = (true_extent_sparse && mip_base > base_mip)
                            ? static_cast<uint8_t>(mip_base - base_mip)
                            : 0u;
    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    const uint64_t t_sp_ref0 = platform::NowNs();
    populate(sidx);
    const uint64_t t_sp_ref1 = platform::NowNs();
    platform::Log("tex_cache: created SPARSE_ARRAY gpu=0x%llx guest=%ux%ux%u host=%ux%ux%u (skip=%u mips=%u img=%ux%u/%u clamp=%u) fmt=0x%02x vk=%d sparse=%u layer=%lluKiB ref=%.1fms",
                  static_cast<unsigned long long>(gpu_va), width, height, depth, host_w, host_h, depth,
                  level_offset, host_mips, img_w, img_h, img_mips, static_cast<uint32_t>(tex.min_lod_clamp),
                  tic_format, static_cast<int>(host_vk_fmt),
                  use_sparse_vk ? 1u : 0u, static_cast<unsigned long long>(sparse_arrays_[sidx].layer_bytes >> 10),
                  static_cast<double>(t_sp_ref1 - t_sp_ref0) / 1e6);
    return inserted;
}

bool TextureCache::IsAstcTicFormat(uint32_t tic_format) {
    return (tic_format >= 0x40u && tic_format <= 0x46u) ||
           (tic_format >= 0x50u && tic_format <= 0x57u);
}

bool TextureCache::EstimateVolumeBytes(uint32_t width, uint32_t height, uint32_t depth,
                                       uint32_t tic_format, uint32_t comp_type, bool srgb,
                                       uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                       uint32_t tile_width_spacing, uint32_t max_mip_level,
                                       uint64_t* out_linear_bytes, uint64_t* out_src_bytes) {
    if (width == 0u || height == 0u || depth < 2u) return false;
    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED || fi.is_astc) return false;
    const uint32_t bw = (width + fi.block_w - 1u) / fi.block_w;
    const uint32_t bh = (height + fi.block_h - 1u) / fi.block_h;
    const uint64_t lin = static_cast<uint64_t>(bw) * bh * depth * fi.bpb;
    uint32_t max_dim_mips = 1u;
    for (uint32_t md = std::max({width, height, depth}); md > 1u && max_dim_mips < 16u; md >>= 1) {
        ++max_dim_mips;
    }
    const uint32_t num_mips = std::min(max_mip_level + 1u, max_dim_mips);
    TegraMipLevelInfo mips[16]{};
    size_t stride = 0u;
    ComputeTegraMipLayout(width, height, depth, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs > 0u ? block_height_gobs : 1u,
                          block_depth_gobs > 0u ? block_depth_gobs : 1u,
                          tile_width_spacing, num_mips, true, mips, &stride);
    const uint64_t src_bytes = mips[num_mips - 1u].src_offset + mips[num_mips - 1u].src_bytes;
    if (out_linear_bytes) *out_linear_bytes = lin;
    if (out_src_bytes) *out_src_bytes = src_bytes;
    return src_bytes > 0ull;
}

bool TextureCache::ProbeGuestRangeMapped(uint64_t base_va, uint64_t bytes,
                                         TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0ull) return false;
    uint64_t off = 0ull;
    while (off < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cur_va = base_va + off;
        const uint64_t cpu = translate_span(cur_va, &contig, user);
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
            return true;
        }
        uint64_t step = (contig > 0ull && cpu < 0x100000ull)
                            ? contig
                            : (65536ull - (cur_va & 65535ull));
        if (step == 0ull) step = 65536ull;
        if (step >= bytes - off) break;
        off += step;
    }
    return false;
}

bool TextureCache::ProbeGuestRangeHasHole(uint64_t base_va, uint64_t bytes, uint64_t first_contig,
                                          TranslateSpanFn translate_span, void* user) {
    if (!translate_span || bytes == 0ull) return false;
    if (first_contig >= bytes) return false;
    uint64_t off = first_contig;
    while (off < bytes) {
        uint64_t contig = 0ull;
        const uint64_t cpu = translate_span(base_va + off, &contig, user);
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            return true;
        }
        if (contig >= bytes - off) return false;
        off += contig;
    }
    return false;
}

namespace {
bool UntileVolumeSubBox(uint8_t* dst, const TegraMipLevelInfo& level,
                        uint64_t gpu_va, const TextureMapping& mapping,
                        uint32_t ox, uint32_t oy, uint32_t oz,
                        uint32_t ew, uint32_t eh, uint32_t ed,
                        uint32_t block_w, uint32_t block_h, uint32_t bpb, bool maxwell_gob,
                        uint8_t* scratch, size_t scratch_cap) {
    const uint32_t bx0 = ox / block_w;
    const uint32_t by0 = oy / block_h;
    const uint32_t bz0 = oz;
    const uint32_t sub_bw = (ew + block_w - 1u) / block_w;
    const uint32_t sub_bh = (eh + block_h - 1u) / block_h;
    const uint32_t sub_d = ed;
    if (sub_bw == 0u || sub_bh == 0u || sub_d == 0u) return true;

    const uint32_t x_byte0 = bx0 * bpb;
    const uint32_t x_byte1 = (bx0 + sub_bw) * bpb;
    const uint32_t gx0 = x_byte0 / 64u;
    const uint32_t gx1 = std::min(level.gobs_x, (x_byte1 + 63u) / 64u);
    const uint32_t rows_per_blk = level.bh_gobs * 8u;
    const uint32_t tiles_y = (level.blocks_h + rows_per_blk - 1u) / rows_per_blk;
    const uint32_t blk_y0 = by0 / rows_per_blk;
    const uint32_t blk_y1 = (by0 + sub_bh + rows_per_blk - 1u) / rows_per_blk;
    const uint32_t blk_z0 = bz0 / level.bd_gobs;
    const uint32_t blk_z1 = (bz0 + sub_d + level.bd_gobs - 1u) / level.bd_gobs;
    const size_t gob_block_bytes = static_cast<size_t>(level.bh_gobs) * level.bd_gobs * 512u;
    const uint32_t run_gobs = (gx1 > gx0) ? (gx1 - gx0) : 0u;
    const size_t run_bytes = static_cast<size_t>(run_gobs) * gob_block_bytes;
    if (run_bytes == 0u || run_bytes > scratch_cap || !dst || !scratch) return false;

    const VolumeSource source{mapping, gpu_va, nullptr, 0u, nullptr, nullptr};

    // Fast 1:1 path (exact match on PS5 RADV 64x64x16 BC6H / 128x64x16 BC1 with bh=2, bd=16):
    if ((x_byte0 & 63u) == 0u && (by0 % rows_per_blk) == 0u && (bz0 % level.bd_gobs) == 0u &&
        (blk_y1 - blk_y0) == 1u && (blk_z1 - blk_z0) == 1u) {
        const size_t run_off = level.src_offset +
                               (static_cast<size_t>(blk_z0) * tiles_y + blk_y0) * level.gobs_x * gob_block_bytes +
                               static_cast<size_t>(gx0) * gob_block_bytes;
        const uint8_t* raw = source.Read(run_off, run_bytes, scratch);
        if (!raw) return false;
        TegraMipLevelInfo sub_lvl{};
        sub_lvl.width = ew;
        sub_lvl.height = eh;
        sub_lvl.depth = ed;
        sub_lvl.blocks_w = sub_bw;
        sub_lvl.blocks_h = sub_bh;
        sub_lvl.bh_gobs = level.bh_gobs;
        sub_lvl.bd_gobs = level.bd_gobs;
        sub_lvl.gobs_x = run_gobs;
        DeswizzleVolumeTiles(dst, raw, sub_lvl, bpb, 0u, run_gobs, maxwell_gob);
        return true;
    }

    // General exact path for arbitrary Vulkan 3D tile granularity / Tegra bh,bd combinations:
    const uint32_t dst_pitch = sub_bw * bpb;
    const size_t dst_slice = static_cast<size_t>(dst_pitch) * sub_bh;
    auto intra_gob = [maxwell_gob](uint32_t x, uint32_t y) -> uint32_t {
        const uint32_t off = ((x & 32u) << 3) | ((y & 6u) << 5) | ((x & 16u) << 1) | ((y & 1u) << 4) | (x & 15u);
        if (maxwell_gob) return off;
        const uint32_t diff = ((off >> 5) ^ (off >> 6)) & 1u;
        return off ^ (diff << 5) ^ (diff << 6);
    };
    for (uint32_t bz = blk_z0; bz < blk_z1; ++bz) {
        const uint32_t z_blk_start = bz * level.bd_gobs;
        const uint32_t lz0 = (bz0 > z_blk_start) ? (bz0 - z_blk_start) : 0u;
        const uint32_t lz1 = std::min(level.bd_gobs, (bz0 + sub_d) - z_blk_start);
        for (uint32_t by = blk_y0; by < blk_y1; ++by) {
            const size_t run_off = level.src_offset +
                                   (static_cast<size_t>(bz) * tiles_y + by) * level.gobs_x * gob_block_bytes +
                                   static_cast<size_t>(gx0) * gob_block_bytes;
            const uint8_t* raw = source.Read(run_off, run_bytes, scratch);
            if (!raw) return false;
            for (uint32_t igx = 0u; igx < run_gobs; ++igx) {
                const uint32_t gob_x_byte0 = (gx0 + igx) * 64u;
                const uint32_t copy_x0 = std::max(gob_x_byte0, x_byte0);
                const uint32_t copy_x1 = std::min(gob_x_byte0 + 64u, x_byte1);
                if (copy_x0 >= copy_x1) continue;
                const uint8_t* tile_src = raw + static_cast<size_t>(igx) * gob_block_bytes;
                for (uint32_t lz = lz0; lz < lz1; ++lz) {
                    const uint32_t dst_z = (z_blk_start + lz) - bz0;
                    uint8_t* dst_z_ptr = dst + static_cast<size_t>(dst_z) * dst_slice;
                    for (uint32_t gy = 0u; gy < level.bh_gobs; ++gy) {
                        const uint32_t gob_y0 = by * rows_per_blk + gy * 8u;
                        const uint32_t copy_y0 = std::max(gob_y0, by0);
                        const uint32_t copy_y1 = std::min(gob_y0 + 8u, by0 + sub_bh);
                        if (copy_y0 >= copy_y1) continue;
                        const uint8_t* gob = tile_src + (static_cast<size_t>(lz) * level.bh_gobs + gy) * 512u;
                        for (uint32_t y = copy_y0; y < copy_y1; ++y) {
                            const uint32_t in_y = y - gob_y0;
                            uint8_t* dst_row = dst_z_ptr + static_cast<size_t>(y - by0) * dst_pitch;
                            uint32_t x = copy_x0;
                            while (x < copy_x1) {
                                const uint32_t in_x = x - gob_x_byte0;
                                const uint32_t chunk = std::min(16u - (in_x & 15u), copy_x1 - x);
                                std::memcpy(dst_row + (x - x_byte0), gob + intra_gob(in_x, in_y), chunk);
                                x += chunk;
                            }
                        }
                    }
                }
            }
        }
    }
    return true;
}

void ZeroDeviceMemoryOnce(VkContext* ctx, VkDeviceMemory mem, uint64_t bytes, uint32_t mem_type) {
    if (!ctx || !ctx->device || mem == VK_NULL_HANDLE || bytes == 0ull) return;
    const VkMemoryPropertyFlags flags = ctx->mem_props.memoryTypes[mem_type].propertyFlags;
    if ((flags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) != 0u) {
        void* p = nullptr;
        if (ctx->MapMemory(ctx->device, mem, 0, bytes, 0, &p) == VK_SUCCESS && p != nullptr) {
            std::memset(p, 0, static_cast<size_t>(bytes));
            if ((flags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) == 0u && ctx->FlushMappedMemoryRanges != nullptr) {
                VkMappedMemoryRange mr{VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE, nullptr, mem, 0, VK_WHOLE_SIZE};
                ctx->FlushMappedMemoryRanges(ctx->device, 1u, &mr);
            }
#ifndef MARIACHII_HOST_BUILD
            auto* b = static_cast<uint8_t*>(p);
            for (size_t off = 0u; off < bytes; off += 64u) _mm_clflushopt(b + off);
            _mm_mfence();
#endif
            ctx->UnmapMemory(ctx->device, mem);
        }
        return;
    }
    // Discrete GPU DEVICE_LOCAL memory: zero once via temporary TRANSFER_DST VkBuffer + vkCmdFillBuffer,
    // wait for completion, and destroy the temporary buffer before binding any sparse image.
    if (!ctx->CreateBuffer || !ctx->DestroyBuffer || !ctx->GetBufferMemoryRequirements ||
        !ctx->BindBufferMemory || !ctx->CreateCommandPool || !ctx->DestroyCommandPool ||
        !ctx->AllocateCommandBuffers || !ctx->BeginCommandBuffer || !ctx->EndCommandBuffer ||
        !ctx->CmdFillBuffer || !ctx->CreateFence || !ctx->DestroyFence || !ctx->QueueSubmit) {
        return;
    }
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = bytes;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VkBuffer zbuf = VK_NULL_HANDLE;
    if (ctx->CreateBuffer(ctx->device, &bci, nullptr, &zbuf) != VK_SUCCESS) return;
    VkMemoryRequirements breq{};
    ctx->GetBufferMemoryRequirements(ctx->device, zbuf, &breq);
    if (breq.size > bytes || (breq.memoryTypeBits & (1u << mem_type)) == 0u ||
        ctx->BindBufferMemory(ctx->device, zbuf, mem, 0) != VK_SUCCESS) {
        ctx->DestroyBuffer(ctx->device, zbuf, nullptr);
        return;
    }
    VkCommandPoolCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    cpci.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
    cpci.queueFamilyIndex = ctx->graphics_queue_family;
    VkCommandPool cpool = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (ctx->CreateCommandPool(ctx->device, &cpci, nullptr, &cpool) == VK_SUCCESS &&
        ctx->CreateFence(ctx->device, &fci, nullptr, &fence) == VK_SUCCESS) {
        VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                         cpool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, 1u};
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        if (ctx->AllocateCommandBuffers(ctx->device, &cbai, &cmd) == VK_SUCCESS) {
            VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                        VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
            if (ctx->BeginCommandBuffer(cmd, &bi) == VK_SUCCESS) {
                ctx->CmdFillBuffer(cmd, zbuf, 0, bytes, 0u);
                if (ctx->EndCommandBuffer(cmd) == VK_SUCCESS) {
                    VkSubmitInfo si{};
                    si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                    si.commandBufferCount = 1u;
                    si.pCommandBuffers = &cmd;
                    ctx->LockQueue();
                    const VkResult sr = ctx->QueueSubmit(ctx->graphics_queue, 1u, &si, fence);
                    ctx->UnlockQueue();
                    if (sr == VK_SUCCESS) {
                        ctx->WaitFence(fence);
                    }
                }
            }
        }
    }
    if (fence != VK_NULL_HANDLE) ctx->DestroyFence(ctx->device, fence, nullptr);
    if (cpool != VK_NULL_HANDLE) ctx->DestroyCommandPool(ctx->device, cpool, nullptr);
    ctx->DestroyBuffer(ctx->device, zbuf, nullptr);
}
} // namespace

VkDeviceMemory TextureCache::EnsureSparseVolZeroMem(uint32_t mem_type, uint64_t tile_bytes) {
    if (!ctx_ || !ctx_->device || mem_type == UINT32_MAX) return VK_NULL_HANDLE;
    const uint64_t need = (tile_bytes > 65536ull) ? tile_bytes : 65536ull;
    for (const auto& z : sparse_vol_zero_mems_) {
        if (z.memory != VK_NULL_HANDLE && z.mem_type == mem_type && z.bytes >= need) {
            return z.memory;
        }
    }
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, need, mem_type};
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &mem) != VK_SUCCESS || mem == VK_NULL_HANDLE) {
        return VK_NULL_HANDLE;
    }
    ZeroDeviceMemoryOnce(ctx_, mem, need, mem_type);
    sparse_vol_zero_mems_.push_back({mem, need, mem_type});
    vram_bytes_ += need;
    sparse_vram_bytes_ += need;
    SyncMemoryAccount();
    return mem;
}

void TextureCache::MarkSparseVolumeRangeDirty(SparseVolumeState& sv, uint64_t r0, uint64_t r1) {
    if (sv.image == VK_NULL_HANDLE || sv.total_src_bytes == 0ull || r1 <= r0) return;
    const uint64_t sv_end = sv.gpu_va + sv.total_src_bytes;
    if (r1 <= sv.gpu_va || r0 >= sv_end) return;
    bool marked_any = false;
    for (uint32_t m = 0u; m < sv.mip_levels; ++m) {
        const auto& lvl = sv.mips[m];
        const uint64_t mip_start = sv.gpu_va + lvl.src_offset;
        const uint64_t mip_end = mip_start + lvl.src_bytes;
        if (r1 <= mip_start || r0 >= mip_end) continue;
        if (m >= sv.tail_lod) {
            sv.tail_dirty = 1u;
            marked_any = true;
            continue;
        }
        const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
        const uint32_t rows_per_blk = lvl.bh_gobs * 8u;
        const uint32_t tiles_y = (lvl.blocks_h + rows_per_blk - 1u) / rows_per_blk;
        if (gob_block_bytes == 0u || lvl.gobs_x == 0u || tiles_y == 0u) continue;
        const uint64_t lo = (r0 > mip_start) ? (r0 - mip_start) : 0ull;
        const uint64_t hi = ((r1 < mip_end) ? r1 : mip_end) - mip_start;
        const uint64_t idx0 = lo / gob_block_bytes;
        const uint64_t idx1 = (hi > 0ull ? (hi - 1ull) : 0ull) / gob_block_bytes;
        const uint64_t slice_gobs = static_cast<uint64_t>(lvl.gobs_x) * tiles_y;
        const uint32_t bz0 = static_cast<uint32_t>(idx0 / slice_gobs);
        const uint32_t bz1 = static_cast<uint32_t>(idx1 / slice_gobs);
        uint32_t by0 = 0u, by1 = tiles_y - 1u;
        uint32_t gx0 = 0u, gx1 = lvl.gobs_x - 1u;
        if (bz0 == bz1) {
            const uint64_t rem0 = idx0 % slice_gobs;
            const uint64_t rem1 = idx1 % slice_gobs;
            by0 = static_cast<uint32_t>(rem0 / lvl.gobs_x);
            by1 = static_cast<uint32_t>(rem1 / lvl.gobs_x);
            if (by0 == by1) {
                gx0 = static_cast<uint32_t>(rem0 % lvl.gobs_x);
                gx1 = static_cast<uint32_t>(rem1 % lvl.gobs_x);
            }
        }
        const uint32_t tex_x0 = (gx0 * 64u / sv.bpb) * sv.block_w;
        const uint32_t tex_x1 = std::min(lvl.width, (((gx1 + 1u) * 64u + sv.bpb - 1u) / sv.bpb) * sv.block_w);
        const uint32_t tex_y0 = by0 * rows_per_blk * sv.block_h;
        const uint32_t tex_y1 = std::min(lvl.height, (by1 + 1u) * rows_per_blk * sv.block_h);
        const uint32_t tex_z0 = bz0 * lvl.bd_gobs;
        const uint32_t tex_z1 = std::min(lvl.depth, (bz1 + 1u) * lvl.bd_gobs);
        if (tex_x0 >= lvl.width || tex_y0 >= lvl.height || tex_z0 >= lvl.depth ||
            tex_x1 == 0u || tex_y1 == 0u || tex_z1 == 0u) {
            continue;
        }
        const uint32_t tx0 = tex_x0 / sv.tile_w;
        const uint32_t tx1 = std::min(sv.mip_tx[m] - 1u, (tex_x1 - 1u) / sv.tile_w);
        const uint32_t ty0 = tex_y0 / sv.tile_h;
        const uint32_t ty1 = std::min(sv.mip_ty[m] - 1u, (tex_y1 - 1u) / sv.tile_h);
        const uint32_t tz0 = tex_z0 / sv.tile_d;
        const uint32_t tz1 = std::min(sv.mip_tz[m] - 1u, (tex_z1 - 1u) / sv.tile_d);
        const uint32_t base = sv.mip_tile_base[m];
        for (uint32_t tz = tz0; tz <= tz1; ++tz) {
            for (uint32_t ty = ty0; ty <= ty1; ++ty) {
                for (uint32_t tx = tx0; tx <= tx1; ++tx) {
                    const uint32_t tidx = base + (tz * sv.mip_ty[m] + ty) * sv.mip_tx[m] + tx;
                    if (tidx < sv.tile_dirty.size()) {
                        sv.tile_dirty[tidx] = 1u;
                        marked_any = true;
                    }
                }
            }
        }
    }
    if (marked_any) {
        sv.needs_refresh = true;
        has_pending_sparse_ = true;
    }
}

void TextureCache::DestroySparseVolumeSlot(int32_t svidx, CachedTexture& e, uint64_t* out_freed) {
    if (!ctx_ || !ctx_->device || svidx < 0 || static_cast<size_t>(svidx) >= sparse_volumes_.size()) return;
    auto& sv = sparse_volumes_[static_cast<size_t>(svidx)];
    // Destroy views & image strictly before freeing sparse backing memory chunks.
    if (e.view_2d_array != VK_NULL_HANDLE) {
        ctx_->DestroyImageView(ctx_->device, e.view_2d_array, nullptr);
        e.view_2d_array = VK_NULL_HANDLE;
        ++view_destroy_epoch_;
    }
    if (e.view != VK_NULL_HANDLE) {
        ctx_->DestroyImageView(ctx_->device, e.view, nullptr);
        e.view = VK_NULL_HANDLE;
        ++view_destroy_epoch_;
    }
    if (e.image != VK_NULL_HANDLE) {
        ctx_->DestroyImage(ctx_->device, e.image, nullptr);
        e.image = VK_NULL_HANDLE;
    }
    for (auto& ch : sv.chunks) {
        if (ch.memory != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
            ch.memory = VK_NULL_HANDLE;
        }
    }
    sv.chunks.clear();
    if (sv.tail_mem != VK_NULL_HANDLE) {
        ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
        sv.tail_mem = VK_NULL_HANDLE;
    }
    if (sv.bind_fence != VK_NULL_HANDLE) {
        ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        sv.bind_fence = VK_NULL_HANDLE;
    }
    if (out_freed) *out_freed += sv.bound_bytes;
    if (vram_bytes_ >= sv.bound_bytes) vram_bytes_ -= sv.bound_bytes;
    else vram_bytes_ = 0;
    if (sparse_vram_bytes_ >= sv.bound_bytes) sparse_vram_bytes_ -= sv.bound_bytes;
    else sparse_vram_bytes_ = 0;
    sv = {};
    sv.last_scan_frame = UINT32_MAX;
    sv.needs_refresh = false;
}

void TextureCache::DestroySparseVolumes() {
    if (!ctx_ || !ctx_->device) {
        sparse_volumes_.clear();
        sparse_vol_zero_mems_.clear();
        return;
    }
    for (auto& sv : sparse_volumes_) {
        for (auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) {
                ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                ch.memory = VK_NULL_HANDLE;
            }
        }
        sv.chunks.clear();
        if (sv.tail_mem != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
            sv.tail_mem = VK_NULL_HANDLE;
        }
        if (sv.bind_fence != VK_NULL_HANDLE) {
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            sv.bind_fence = VK_NULL_HANDLE;
        }
        if (vram_bytes_ >= sv.bound_bytes) vram_bytes_ -= sv.bound_bytes;
        else vram_bytes_ = 0;
    }
    sparse_volumes_.clear();
    for (auto& z : sparse_vol_zero_mems_) {
        if (z.memory != VK_NULL_HANDLE) {
            ctx_->FreeMemory(ctx_->device, z.memory, nullptr);
            z.memory = VK_NULL_HANDLE;
        }
        if (vram_bytes_ >= z.bytes) vram_bytes_ -= z.bytes;
        else vram_bytes_ = 0;
    }
    sparse_vol_zero_mems_.clear();
    sparse_vram_bytes_ = 0;
}

TextureCache::SparseVolumeStats TextureCache::GetSparseVolumeStats(const CachedTexture* tex) const {
    SparseVolumeStats out{};
    auto accum = [&](const SparseVolumeState& sv) {
        if (sv.image == VK_NULL_HANDLE) return;
        ++out.volumes;
        out.total_tiles += sv.total_tiles;
        out.bound_tiles += sv.bound_tile_count;
        for (const auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) ++out.chunk_count;
        }
        out.bound_bytes += sv.bound_bytes;
        out.tile_w = sv.tile_w;
        out.tile_h = sv.tile_h;
        out.tile_d = sv.tile_d;
        out.tile_bytes = sv.tile_bytes;
    };
    if (tex != nullptr) {
        if (tex->sparse_vol_idx >= 0 && static_cast<size_t>(tex->sparse_vol_idx) < sparse_volumes_.size()) {
            accum(sparse_volumes_[static_cast<size_t>(tex->sparse_vol_idx)]);
        }
        return out;
    }
    for (const auto& sv : sparse_volumes_) accum(sv);
    return out;
}

void TextureCache::RefreshSparseVolume(VkCommandBuffer cb, int32_t svidx, const uint8_t* fastmem_base,
                                       TranslateSpanFn translate_span, void* translate_user,
                                       bool* out_staging_full, bool required, CaptureReads* capture) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || !fastmem_base || !translate_span) return;
    if (svidx < 0 || static_cast<size_t>(svidx) >= sparse_volumes_.size()) return;
    auto& sv = sparse_volumes_[static_cast<size_t>(svidx)];
    if (sv.image == VK_NULL_HANDLE || scratch_linear_ == nullptr || scratch_astc_ == nullptr) return;

    const bool periodic_scan = (sv.last_scan_frame == UINT32_MAX || sv.last_scan_frame + 4u <= cur_frame_);
    if (!sv.needs_refresh && sv.tail_dirty == 0u && !periodic_scan) {
        bool any_dirty = false;
        for (uint8_t d : sv.tile_dirty) {
            if (d != 0u) { any_dirty = true; break; }
        }
        if (!any_dirty) return;
    }
    sv.last_scan_frame = cur_frame_;

    auto probe_tile = [&](uint32_t m, uint32_t tx, uint32_t ty, uint32_t tz) -> bool {
        const auto& lvl = sv.mips[m];
        const uint32_t ox = tx * sv.tile_w;
        const uint32_t oy = ty * sv.tile_h;
        const uint32_t oz = tz * sv.tile_d;
        const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
        const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
        const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
        const uint32_t bx0 = ox / sv.block_w;
        const uint32_t by0 = oy / sv.block_h;
        const uint32_t sub_bw = (ew + sv.block_w - 1u) / sv.block_w;
        const uint32_t sub_bh = (eh + sv.block_h - 1u) / sv.block_h;
        const uint32_t gx0 = (bx0 * sv.bpb) / 64u;
        const uint32_t gx1 = std::min(lvl.gobs_x, ((bx0 + sub_bw) * sv.bpb + 63u) / 64u);
        if (gx1 <= gx0) return false;
        const uint32_t rows_per_blk = lvl.bh_gobs * 8u;
        const uint32_t tiles_y = (lvl.blocks_h + rows_per_blk - 1u) / rows_per_blk;
        const uint32_t blk_y0 = by0 / rows_per_blk;
        const uint32_t blk_y1 = (by0 + sub_bh + rows_per_blk - 1u) / rows_per_blk;
        const uint32_t blk_z0 = oz / lvl.bd_gobs;
        const uint32_t blk_z1 = (oz + ed + lvl.bd_gobs - 1u) / lvl.bd_gobs;
        const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
        const uint64_t run_bytes = static_cast<uint64_t>(gx1 - gx0) * gob_block_bytes;
        for (uint32_t bz = blk_z0; bz < blk_z1; ++bz) {
            for (uint32_t by = blk_y0; by < blk_y1; ++by) {
                const uint64_t span_va =
                    sv.gpu_va + lvl.src_offset +
                    (static_cast<uint64_t>(bz) * tiles_y + by) * lvl.gobs_x * gob_block_bytes +
                    static_cast<uint64_t>(gx0) * gob_block_bytes;
                if (ProbeGuestRangeMapped(span_va, run_bytes, translate_span, translate_user)) {
                    return true;
                }
            }
        }
        return false;
    };

    struct TileRef {
        uint32_t tidx;
        uint32_t mip;
        uint32_t tx, ty, tz;
        uint32_t ox, oy, oz;
        uint32_t ew, eh, ed;
        size_t linear_bytes;
    };

    // 0. Reclaim any previously bound 3D tiles whose guest pages were subsequently unmapped,
    //    rebinding them back to shared zero_mem and freeing any chunks that drain to 0 used tiles.
    std::vector<TileRef> unbind_tiles;
    std::vector<TileRef> todo_tiles;
    const uint32_t max_batch_tiles = required ? 256u : 64u;
    bool more_remaining = false;
    size_t plan_stage = staging_.UsedBytes();

    for (uint32_t m = 0u; m < sv.tail_lod && m < sv.mip_levels; ++m) {
        const auto& lvl = sv.mips[m];
        const uint32_t base = sv.mip_tile_base[m];
        for (uint32_t tz = 0u; tz < sv.mip_tz[m]; ++tz) {
            const uint32_t oz = tz * sv.tile_d;
            const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
            for (uint32_t ty = 0u; ty < sv.mip_ty[m]; ++ty) {
                const uint32_t oy = ty * sv.tile_h;
                const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
                for (uint32_t tx = 0u; tx < sv.mip_tx[m]; ++tx) {
                    const uint32_t tidx = base + (tz * sv.mip_ty[m] + ty) * sv.mip_tx[m] + tx;
                    const bool is_bound = (sv.tile_chunk[tidx] >= 0);
                    const bool is_dirty = (sv.tile_dirty[tidx] != 0u);
                    if (is_bound && !is_dirty) continue;
                    if (!is_bound && !is_dirty && !periodic_scan) continue;
                    const uint32_t ox = tx * sv.tile_w;
                    const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
                    const bool mapped = probe_tile(m, tx, ty, tz);
                    if (!mapped) {
                        if (is_bound) {
                            unbind_tiles.push_back({tidx, m, tx, ty, tz, ox, oy, oz, ew, eh, ed, 0u});
                        } else {
                            sv.tile_dirty[tidx] = 0u;
                        }
                        continue;
                    }
                    const size_t sub_bw = (ew + sv.block_w - 1u) / sv.block_w;
                    const size_t sub_bh = (eh + sv.block_h - 1u) / sv.block_h;
                    const size_t tbytes = sub_bw * sub_bh * ed * sv.bpb;
                    const size_t talign = (tbytes + 15u) & ~size_t{15};
                    if (todo_tiles.size() >= max_batch_tiles) {
                        more_remaining = true;
                        continue;
                    }
                    if (plan_stage + talign + 4096u > staging_.Limit()) {
                        if (out_staging_full) *out_staging_full = true;
                        more_remaining = true;
                        continue;
                    }
                    todo_tiles.push_back({tidx, m, tx, ty, tz, ox, oy, oz, ew, eh, ed, tbytes});
                    plan_stage += talign;
                }
            }
        }
    }

    // Execute unmap rebinds first so reclaimed chunk slots can be reused immediately in Step 2!
    if (!unbind_tiles.empty() && sv.zero_mem != VK_NULL_HANDLE) {
        std::vector<VkSparseImageMemoryBind> ubinds;
        ubinds.reserve(unbind_tiles.size());
        for (const auto& t : unbind_tiles) {
            VkSparseImageMemoryBind sb{};
            sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u};
            sb.offset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
            sb.extent = {t.ew, t.eh, t.ed};
            sb.memory = sv.zero_mem;
            sb.memoryOffset = 0u;
            ubinds.push_back(sb);
        }
        VkSparseImageMemoryBindInfo uibi{sv.image, static_cast<uint32_t>(ubinds.size()), ubinds.data()};
        VkBindSparseInfo ubsi{};
        ubsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        ubsi.imageBindCount = 1u;
        ubsi.pImageBinds = &uibi;
        ctx_->LockQueue();
        if (ctx_->DeviceWaitIdle && sv.created_frame != cur_frame_) {
            ctx_->WaitDevice();
        }
        ctx_->ResetFence(sv.bind_fence);
        const VkResult ubr = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &ubsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (ubr == VK_SUCCESS) {
            ctx_->WaitFence(sv.bind_fence);
            uint32_t freed_chunks = 0u;
            for (const auto& t : unbind_tiles) {
                const int32_t cidx = sv.tile_chunk[t.tidx];
                const uint8_t slot = sv.tile_slot[t.tidx];
                if (cidx >= 0 && static_cast<size_t>(cidx) < sv.chunks.size()) {
                    auto& ch = sv.chunks[static_cast<size_t>(cidx)];
                    ch.free_mask |= (1ull << slot);
                    if (ch.used_tiles > 0u) --ch.used_tiles;
                }
                sv.tile_chunk[t.tidx] = -1;
                sv.tile_slot[t.tidx] = 0u;
                sv.tile_dirty[t.tidx] = 0u;
                if (sv.bound_tile_count > 0u) --sv.bound_tile_count;
            }
            for (auto& ch : sv.chunks) {
                if (ch.memory != VK_NULL_HANDLE && ch.used_tiles == 0u) {
                    ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                    ch.memory = VK_NULL_HANDLE;
                    if (sv.bound_bytes >= ch.bytes) sv.bound_bytes -= ch.bytes;
                    else sv.bound_bytes = 0u;
                    if (vram_bytes_ >= ch.bytes) vram_bytes_ -= ch.bytes;
                    else vram_bytes_ = 0u;
                    if (sparse_vram_bytes_ >= ch.bytes) sparse_vram_bytes_ -= ch.bytes;
                    else sparse_vram_bytes_ = 0u;
                    ch.bytes = 0u;
                    ch.total_tiles = 0u;
                    ch.free_mask = 0ull;
                    ++freed_chunks;
                }
            }
            SyncMemoryAccount();
            platform::Log("tex_cache: sparse3D 0x%llx reclaimed -%zu tiles (%u chunks freed, %u/%u bound, %llu KiB)",
                          static_cast<unsigned long long>(sv.gpu_va), unbind_tiles.size(), freed_chunks,
                          sv.bound_tile_count, sv.total_tiles, static_cast<unsigned long long>(sv.bound_bytes >> 10));
        }
    }

    // Check if opaque mip tail needs upload within remaining staging budget.
    bool do_tail = false;
    size_t tail_stage_bytes = 0u;
    if (sv.tail_dirty != 0u && sv.tail_lod < sv.mip_levels) {
        for (uint32_t m = sv.tail_lod; m < sv.mip_levels; ++m) {
            const size_t mb = static_cast<size_t>(sv.mips[m].blocks_w) * sv.mips[m].blocks_h * sv.mips[m].depth * sv.bpb;
            tail_stage_bytes += (mb + 15u) & ~size_t{15};
        }
        if (plan_stage + tail_stage_bytes + 4096u <= staging_.Limit()) {
            do_tail = true;
            plan_stage += tail_stage_bytes;
        } else {
            if (out_staging_full) *out_staging_full = true;
            more_remaining = true;
        }
    } else if (sv.tail_dirty != 0u) {
        sv.tail_dirty = 0u;
    }

    // 2. Allocate backing tile slots from chunked 2 MiB pools & batch all new binds in ONE vkQueueBindSparse.
    struct PendingBind {
        uint32_t todo_idx;
        uint32_t tidx;
        int32_t chunk_idx;
        uint8_t slot;
    };
    std::vector<PendingBind> new_binds;
    std::vector<VkSparseImageMemoryBind> img_binds;
    std::vector<TileRef> ready_tiles;
    ready_tiles.reserve(todo_tiles.size());

    auto alloc_tile_slot = [&](int32_t* out_cidx, uint8_t* out_slot) -> bool {
        // Fullest-chunk-first packing so sparser chunks drain to 0 and free whole 2 MiB DM blocks.
        size_t best_ci = sv.chunks.size();
        uint32_t best_used = 0u;
        for (size_t ci = 0u; ci < sv.chunks.size(); ++ci) {
            const auto& ch = sv.chunks[ci];
            if (ch.memory == VK_NULL_HANDLE || ch.free_mask == 0ull) continue;
            if (best_ci == sv.chunks.size() || ch.used_tiles > best_used) {
                best_ci = ci;
                best_used = ch.used_tiles;
            }
        }
        if (best_ci == sv.chunks.size()) {
            const uint64_t chunk_bytes = static_cast<uint64_t>(sv.chunk_tiles) * sv.tile_bytes;
            VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, chunk_bytes, sv.mem_type};
            VkDeviceMemory cmem = VK_NULL_HANDLE;
            if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                ReapRetired();
                ReleaseEmptySlabs(false, 16u);
                if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                    EvictStale(45u, /*emergency_lru=*/true);
                    ReapRetired();
                    ReleaseEmptySlabs(false, 16u);
                    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &cmem) != VK_SUCCESS) {
                        return false;
                    }
                }
            }
            const uint64_t mask = (sv.chunk_tiles >= 64u) ? ~0ull : ((1ull << sv.chunk_tiles) - 1ull);
            SparseVolumeTileChunk nc{cmem, chunk_bytes, sv.chunk_tiles, 0u, mask};
            for (size_t ci = 0u; ci < sv.chunks.size(); ++ci) {
                if (sv.chunks[ci].memory == VK_NULL_HANDLE) {
                    sv.chunks[ci] = nc;
                    best_ci = ci;
                    break;
                }
            }
            if (best_ci == sv.chunks.size()) {
                best_ci = sv.chunks.size();
                sv.chunks.push_back(nc);
            }
            sv.bound_bytes += chunk_bytes;
            vram_bytes_ += chunk_bytes;
            sparse_vram_bytes_ += chunk_bytes;
        }
        auto& ch = sv.chunks[best_ci];
        const uint8_t slot = static_cast<uint8_t>(__builtin_ctzll(ch.free_mask));
        ch.free_mask &= ~(1ull << slot);
        ++ch.used_tiles;
        *out_cidx = static_cast<int32_t>(best_ci);
        *out_slot = slot;
        return true;
    };

    for (uint32_t i = 0u; i < todo_tiles.size(); ++i) {
        const auto& t = todo_tiles[i];
        if (sv.tile_chunk[t.tidx] >= 0) {
            ready_tiles.push_back(t);
            continue;
        }
        int32_t cidx = -1;
        uint8_t slot = 0u;
        if (!alloc_tile_slot(&cidx, &slot)) {
            more_remaining = true;
            break;
        }
        VkSparseImageMemoryBind sb{};
        sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u};
        sb.offset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
        sb.extent = {t.ew, t.eh, t.ed};
        sb.memory = sv.chunks[static_cast<size_t>(cidx)].memory;
        sb.memoryOffset = static_cast<VkDeviceSize>(slot) * sv.tile_bytes;
        img_binds.push_back(sb);
        new_binds.push_back({i, t.tidx, cidx, slot});
        ready_tiles.push_back(t);
    }

    if (!img_binds.empty()) {
        VkSparseImageMemoryBindInfo ibi{sv.image, static_cast<uint32_t>(img_binds.size()), img_binds.data()};
        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.imageBindCount = 1u;
        bsi.pImageBinds = &ibi;
        ctx_->LockQueue();
        if (ctx_->DeviceWaitIdle && sv.created_frame != cur_frame_) {
            ctx_->WaitDevice();
        }
        ctx_->ResetFence(sv.bind_fence);
        const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (br != VK_SUCCESS) {
            // Roll back all newly allocated slots and free any newly empty chunks.
            for (const auto& nb : new_binds) {
                auto& ch = sv.chunks[static_cast<size_t>(nb.chunk_idx)];
                ch.free_mask |= (1ull << nb.slot);
                if (ch.used_tiles > 0u) --ch.used_tiles;
            }
            for (auto& ch : sv.chunks) {
                if (ch.memory != VK_NULL_HANDLE && ch.used_tiles == 0u) {
                    ctx_->FreeMemory(ctx_->device, ch.memory, nullptr);
                    ch.memory = VK_NULL_HANDLE;
                    if (sv.bound_bytes >= ch.bytes) sv.bound_bytes -= ch.bytes;
                    else sv.bound_bytes = 0u;
                    if (vram_bytes_ >= ch.bytes) vram_bytes_ -= ch.bytes;
                    else vram_bytes_ = 0u;
                    if (sparse_vram_bytes_ >= ch.bytes) sparse_vram_bytes_ -= ch.bytes;
                    else sparse_vram_bytes_ = 0u;
                    ch.bytes = 0u;
                    ch.total_tiles = 0u;
                    ch.free_mask = 0ull;
                }
            }
            SyncMemoryAccount();
            platform::Log("tex_cache: sparse3D BindSparse (%zu tiles) failed (%d) on 0x%llx",
                          img_binds.size(), static_cast<int>(br), static_cast<unsigned long long>(sv.gpu_va));
            ready_tiles.clear();
            more_remaining = true;
        } else {
            ctx_->WaitFence(sv.bind_fence);
            for (const auto& nb : new_binds) {
                sv.tile_chunk[nb.tidx] = nb.chunk_idx;
                sv.tile_slot[nb.tidx] = nb.slot;
                ++sv.bound_tile_count;
            }
            SyncMemoryAccount();
        }
    }

    // 3. Stage and copy all ready 3D tiles + opaque mip tail in one batched vkCmdCopyBufferToImage.
    size_t total_stage = do_tail ? tail_stage_bytes : 0u;
    for (const auto& t : ready_tiles) total_stage += (t.linear_bytes + 15u) & ~size_t{15};

    uint32_t uploaded_tiles = 0u;
    if (total_stage > 0u) {
        void* batch_cpu = nullptr;
        uint64_t batch_va = 0ull;
        if (!staging_.Allocate(total_stage, 16, &batch_cpu, &batch_va) || batch_cpu == nullptr) {
            if (out_staging_full) *out_staging_full = true;
            sv.needs_refresh = true;
            has_pending_sparse_ = true;
            return;
        }
        const TextureMapping mapping{fastmem_base, translate_span, translate_user, capture};
        std::vector<VkBufferImageCopy> copies;
        copies.reserve(ready_tiles.size() + (do_tail ? (sv.mip_levels - sv.tail_lod) : 0u));
        size_t cursor = 0u;

        for (const auto& t : ready_tiles) {
            const auto& lvl = sv.mips[t.mip];
            const size_t gob_block_bytes = static_cast<size_t>(lvl.bh_gobs) * lvl.bd_gobs * 512u;
            const size_t max_run = static_cast<size_t>(lvl.gobs_x) * gob_block_bytes;
            if (!EnsureScratchAstc(max_run)) continue;
            uint8_t* dst_tile = static_cast<uint8_t*>(batch_cpu) + cursor;
            if (!UntileVolumeSubBox(dst_tile, lvl, sv.gpu_va, mapping,
                                    t.ox, t.oy, t.oz, t.ew, t.eh, t.ed,
                                    sv.block_w, sv.block_h, sv.bpb, sv.maxwell_gob,
                                    scratch_astc_, scratch_astc_cap_)) {
                std::memset(dst_tile, 0, t.linear_bytes);
            }
            VkBufferImageCopy b2i{};
            b2i.bufferOffset = (batch_va + cursor) - staging_.GpuBase();
            b2i.bufferRowLength = 0u;
            b2i.bufferImageHeight = 0u;
            b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, t.mip, 0u, 1u};
            b2i.imageOffset = {static_cast<int32_t>(t.ox), static_cast<int32_t>(t.oy), static_cast<int32_t>(t.oz)};
            b2i.imageExtent = {t.ew, t.eh, t.ed};
            copies.push_back(b2i);
            cursor += (t.linear_bytes + 15u) & ~size_t{15};
            sv.tile_dirty[t.tidx] = 0u;
            ++uploaded_tiles;
        }

        if (do_tail) {
            const VolumeSource vsrc{mapping, sv.gpu_va, nullptr, 0u, pfor_fn_, pfor_ctx_};
            for (uint32_t m = sv.tail_lod; m < sv.mip_levels; ++m) {
                const auto& lvl = sv.mips[m];
                const size_t mb = static_cast<size_t>(lvl.blocks_w) * lvl.blocks_h * lvl.depth * sv.bpb;
                uint8_t* dst_mip = static_cast<uint8_t*>(batch_cpu) + cursor;
                if (!EnsureScratchLinear(kBaseScratchBytes) ||
                    !vsrc.Stage(dst_mip, lvl, sv.bpb, sv.maxwell_gob, scratch_linear_, scratch_linear_cap_)) {
                    std::memset(dst_mip, 0, mb);
                }
                VkBufferImageCopy b2i{};
                b2i.bufferOffset = (batch_va + cursor) - staging_.GpuBase();
                b2i.bufferRowLength = 0u;
                b2i.bufferImageHeight = 0u;
                b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u, 1u};
                b2i.imageOffset = {0, 0, 0};
                b2i.imageExtent = {lvl.width, lvl.height, lvl.depth};
                copies.push_back(b2i);
                cursor += (mb + 15u) & ~size_t{15};
            }
            sv.tail_dirty = 0u;
        }

        if (!copies.empty()) {
            staging_.FlushWritten();
            VkImageMemoryBarrier to_dst{};
            to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_dst.image = sv.image;
            to_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, sv.mip_levels, 0u, 1u};
            ctx_->CmdPipelineBarrier(cb,
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1u, &to_dst);

            ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), sv.image,
                                       VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());

            VkImageMemoryBarrier to_samp{};
            to_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            to_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            to_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            to_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            to_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            to_samp.image = sv.image;
            to_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, sv.mip_levels, 0u, 1u};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1u, &to_samp);
            frame_uploads_ += (uploaded_tiles > 0u) ? uploaded_tiles : 1u;
        }
    }

    sv.needs_refresh = more_remaining || (sv.tail_dirty != 0u);
    if (sv.needs_refresh) has_pending_sparse_ = true;
    if (uploaded_tiles > 0u || do_tail) {
        uint32_t live_chunks = 0u;
        for (const auto& ch : sv.chunks) {
            if (ch.memory != VK_NULL_HANDLE) ++live_chunks;
        }
        platform::Log("tex_cache: sparse3D 0x%llx uploaded +%u tiles%s (%u/%u bound, %u chunks, %llu KiB, more=%u)",
                      static_cast<unsigned long long>(sv.gpu_va), uploaded_tiles,
                      do_tail ? "+tail" : "", sv.bound_tile_count, sv.total_tiles, live_chunks,
                      static_cast<unsigned long long>(sv.bound_bytes >> 10), sv.needs_refresh ? 1u : 0u);
    }
}

const CachedTexture* TextureCache::UploadSparse3DFromTic(VkCommandBuffer cb, uint64_t gpu_va,
                                                         const uint8_t* fastmem_base,
                                                         TranslateSpanFn translate_span, void* translate_user,
                                                         uint32_t width, uint32_t height, uint32_t depth,
                                                         uint32_t tic_format, bool srgb, bool block_linear,
                                                         uint32_t block_height_gobs, uint32_t block_depth_gobs,
                                                         uint32_t swizzle_bits, uint32_t comp_type,
                                                         uint32_t max_mip_level, uint32_t min_mip_level,
                                                         uint32_t tile_width_spacing, uint32_t res_max_mip_level,
                                                         bool* out_staging_full,
                                                         bool maxwell_gob,
                                                         CaptureReads* capture) {
    if (out_staging_full) *out_staging_full = false;
    if (!ctx_ || !ctx_->device || !fastmem_base || !translate_span || !block_linear) return nullptr;
    const uint32_t max_3d = (ctx_->max_image_dim_3d > 0u) ? ctx_->max_image_dim_3d : 2048u;
    if (width == 0u || height == 0u || depth < 2u ||
        width > max_3d || height > max_3d || depth > max_3d) {
        return nullptr;
    }

    const uint64_t view_key = (static_cast<uint64_t>(tic_format) & 0x7Full) |
                              ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                              ((srgb ? 1ull : 0ull) << 10) |
                              (2ull << 11) |
                              ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                              ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                              ((static_cast<uint64_t>(min_mip_level) & 0xFull) << 44) |
                              ((static_cast<uint64_t>(res_max_mip_level) & 0xFull) << 48) |
                              ((maxwell_gob ? 1ull : 0ull) << 52);

    auto populate = [&](int32_t index) {
        size_t before;
        do {
            before = staging_.UsedBytes();
            RefreshSparseVolume(cb, index, fastmem_base, translate_span, translate_user,
                                out_staging_full, true, capture);
        } while (sparse_volumes_[static_cast<size_t>(index)].needs_refresh &&
                 staging_.UsedBytes() > before &&
                 (!out_staging_full || !*out_staging_full));
    };

    if (const auto* existing = Find(gpu_va, width, height, view_key)) {
        if (existing->sparse_vol_idx >= 0) populate(existing->sparse_vol_idx);
        return existing;
    }
    if (active_count_ >= kMaxTextures) return nullptr;

    const TicFormatInfo fi = MapTicFormat(tic_format, comp_type, srgb);
    if (fi.vk_fmt == VK_FORMAT_UNDEFINED || fi.is_astc) return nullptr;

    // Fallback helper when the host GPU or format lacks native sparse 3D residency.
    auto dense_fallback = [&]() -> const CachedTexture* {
        uint64_t p0_contig = 0ull;
        const uint64_t p0_cpu = translate_span(gpu_va, &p0_contig, translate_user);
        const bool p0_ok = (p0_cpu >= 0x100000ull && p0_cpu < 0x4000000000ull && p0_contig > 0ull);
        return UploadFromTic(cb, gpu_va, p0_ok ? (fastmem_base + p0_cpu) : nullptr,
                             width, height, tic_format, srgb, block_linear,
                             block_height_gobs, 0u, swizzle_bits, out_staging_full,
                             depth, block_depth_gobs, 2u, comp_type,
                             max_mip_level, min_mip_level, tile_width_spacing, res_max_mip_level,
                             p0_ok ? static_cast<size_t>(p0_contig) : 0u, maxwell_gob,
                             {fastmem_base, translate_span, translate_user, capture});
    };

    bool supports_sparse_3d = false;
    if (ctx_->has_sparse_image_3d && ctx_->has_sparse_aliased &&
        ctx_->GetPhysicalDeviceSparseImageFormatProperties != nullptr &&
        ctx_->GetImageSparseMemoryRequirements != nullptr &&
        ctx_->QueueBindSparse != nullptr) {
        uint32_t sp_cnt = 0u;
        ctx_->GetPhysicalDeviceSparseImageFormatProperties(
            ctx_->physical_device, fi.vk_fmt, VK_IMAGE_TYPE_3D, VK_SAMPLE_COUNT_1_BIT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
            VK_IMAGE_TILING_OPTIMAL, &sp_cnt, nullptr);
        if (sp_cnt > 0u) {
            std::vector<VkSparseImageFormatProperties> sprops(sp_cnt);
            ctx_->GetPhysicalDeviceSparseImageFormatProperties(
                ctx_->physical_device, fi.vk_fmt, VK_IMAGE_TYPE_3D, VK_SAMPLE_COUNT_1_BIT,
                VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT,
                VK_IMAGE_TILING_OPTIMAL, &sp_cnt, sprops.data());
            for (const auto& sp : sprops) {
                if ((sp.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u &&
                    sp.imageGranularity.width > 0u &&
                    sp.imageGranularity.height > 0u &&
                    sp.imageGranularity.depth > 0u) {
                    supports_sparse_3d = true;
                    break;
                }
            }
        }
    }
    if (!supports_sparse_3d) {
        return dense_fallback();
    }

    uint32_t max_dim_mips = 1u;
    for (uint32_t md = std::max({width, height, depth}); md > 1u && max_dim_mips < 16u; md >>= 1) {
        ++max_dim_mips;
    }
    const uint32_t mip_levels = std::min(max_mip_level + 1u, max_dim_mips);
    TegraMipLevelInfo mips[16]{};
    size_t src_stride = 0u;
    ComputeTegraMipLayout(width, height, depth, fi.block_w, fi.block_h, fi.bpb,
                          block_height_gobs > 0u ? block_height_gobs : 1u,
                          block_depth_gobs > 0u ? block_depth_gobs : 1u,
                          tile_width_spacing, mip_levels, true, mips, &src_stride);
    const uint64_t total_src_bytes = mips[mip_levels - 1u].src_offset + mips[mip_levels - 1u].src_bytes;

    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.flags = VK_IMAGE_CREATE_SPARSE_BINDING_BIT |
                VK_IMAGE_CREATE_SPARSE_RESIDENCY_BIT |
                VK_IMAGE_CREATE_SPARSE_ALIASED_BIT;
    ici.imageType = VK_IMAGE_TYPE_3D;
    ici.format = fi.vk_fmt;
    ici.extent = {width, height, depth};
    ici.mipLevels = mip_levels;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT;

    VkImage img = VK_NULL_HANDLE;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &img) != VK_SUCCESS) {
        return dense_fallback();
    }

    VkMemoryRequirements ireq{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img, &ireq);
    const uint32_t mt = ctx_->FindMemoryType(ireq.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return dense_fallback();
    }

    uint32_t sreq_cnt = 0u;
    ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, nullptr);
    std::vector<VkSparseImageMemoryRequirements> sreqs(sreq_cnt);
    if (sreq_cnt > 0u) {
        ctx_->GetImageSparseMemoryRequirements(ctx_->device, img, &sreq_cnt, sreqs.data());
    }
    VkSparseImageMemoryRequirements csreq{};
    bool found_c = false;
    for (const auto& sr : sreqs) {
        if ((sr.formatProperties.aspectMask & VK_IMAGE_ASPECT_COLOR_BIT) != 0u) {
            csreq = sr;
            found_c = true;
            break;
        }
    }
    if (!found_c || csreq.formatProperties.imageGranularity.width == 0u ||
        csreq.formatProperties.imageGranularity.height == 0u ||
        csreq.formatProperties.imageGranularity.depth == 0u) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return dense_fallback();
    }

    SparseVolumeState sv{};
    sv.gpu_va = gpu_va;
    sv.total_src_bytes = total_src_bytes;
    sv.width = width;
    sv.height = height;
    sv.depth = depth;
    sv.mip_levels = mip_levels;
    sv.tail_lod = (csreq.imageMipTailFirstLod < mip_levels) ? csreq.imageMipTailFirstLod : mip_levels;
    sv.tic_format = tic_format;
    sv.comp_type = comp_type;
    sv.block_w = fi.block_w;
    sv.block_h = fi.block_h;
    sv.bpb = fi.bpb;
    sv.vk_fmt = fi.vk_fmt;
    sv.srgb = srgb;
    sv.maxwell_gob = maxwell_gob;
    sv.created_frame = cur_frame_;
    sv.tile_w = csreq.formatProperties.imageGranularity.width;
    sv.tile_h = csreq.formatProperties.imageGranularity.height;
    sv.tile_d = csreq.formatProperties.imageGranularity.depth;
    sv.tile_bytes = ireq.alignment ? ireq.alignment : 65536ull;
    // Chunked 2 MiB VkDeviceMemory pools (32 x 64 KiB tiles per chunk; clamped to [1, 64] for uint64_t free_mask).
    const uint64_t target_chunk = 2ull * 1024ull * 1024ull;
    sv.chunk_tiles = static_cast<uint32_t>(std::clamp<uint64_t>(target_chunk / sv.tile_bytes, 1ull, 64ull));
    sv.mip_tail_offset = csreq.imageMipTailOffset;
    sv.mip_tail_size = csreq.imageMipTailSize;
    sv.mem_type = mt;
    sv.image = img;
    for (uint32_t m = 0u; m < mip_levels; ++m) sv.mips[m] = mips[m];

    uint64_t total_tiles_64 = 0ull;
    for (uint32_t m = 0u; m < sv.tail_lod; ++m) {
        sv.mip_tile_base[m] = static_cast<uint32_t>(total_tiles_64);
        sv.mip_tx[m] = (sv.mips[m].width + sv.tile_w - 1u) / sv.tile_w;
        sv.mip_ty[m] = (sv.mips[m].height + sv.tile_h - 1u) / sv.tile_h;
        sv.mip_tz[m] = (sv.mips[m].depth + sv.tile_d - 1u) / sv.tile_d;
        total_tiles_64 += static_cast<uint64_t>(sv.mip_tx[m]) * sv.mip_ty[m] * sv.mip_tz[m];
    }
    if (total_tiles_64 > 262144ull) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }
    sv.total_tiles = static_cast<uint32_t>(total_tiles_64);
    sv.tile_chunk.assign(sv.total_tiles, -1);
    sv.tile_slot.assign(sv.total_tiles, 0u);
    sv.tile_dirty.assign(sv.total_tiles, 1u);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
    if (ctx_->CreateFence(ctx_->device, &fci, nullptr, &sv.bind_fence) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    sv.zero_mem = EnsureSparseVolZeroMem(mt, sv.tile_bytes);
    if (sv.zero_mem == VK_NULL_HANDLE) {
        ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        return ImageFailure();
    }

    std::vector<VkSparseImageMemoryBind> init_binds;
    init_binds.reserve(sv.total_tiles);
    for (uint32_t m = 0u; m < sv.tail_lod; ++m) {
        const auto& lvl = sv.mips[m];
        for (uint32_t tz = 0u; tz < sv.mip_tz[m]; ++tz) {
            const uint32_t oz = tz * sv.tile_d;
            const uint32_t ed = std::min(sv.tile_d, lvl.depth - oz);
            for (uint32_t ty = 0u; ty < sv.mip_ty[m]; ++ty) {
                const uint32_t oy = ty * sv.tile_h;
                const uint32_t eh = std::min(sv.tile_h, lvl.height - oy);
                for (uint32_t tx = 0u; tx < sv.mip_tx[m]; ++tx) {
                    const uint32_t ox = tx * sv.tile_w;
                    const uint32_t ew = std::min(sv.tile_w, lvl.width - ox);
                    VkSparseImageMemoryBind sb{};
                    sb.subresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0u};
                    sb.offset = {static_cast<int32_t>(ox), static_cast<int32_t>(oy), static_cast<int32_t>(oz)};
                    sb.extent = {ew, eh, ed};
                    sb.memory = sv.zero_mem;
                    sb.memoryOffset = 0u;
                    init_binds.push_back(sb);
                }
            }
        }
    }

    std::vector<VkSparseMemoryBind> init_opq;
    const bool has_tail = (sv.tail_lod < mip_levels && sv.mip_tail_size > 0ull);
    if (has_tail) {
        const uint64_t tsz = ((sv.mip_tail_size + sv.tile_bytes - 1ull) / sv.tile_bytes) * sv.tile_bytes;
        VkMemoryAllocateInfo tmai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, tsz, mt};
        if (ctx_->AllocateMemory(ctx_->device, &tmai, nullptr, &sv.tail_mem) != VK_SUCCESS) {
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        ZeroDeviceMemoryOnce(ctx_, sv.tail_mem, tsz, mt);
        sv.tail_mem_bytes = tsz;
        sv.bound_bytes += tsz;
        sv.tail_dirty = 1u;
        VkSparseMemoryBind ob{};
        ob.resourceOffset = sv.mip_tail_offset;
        ob.size = sv.mip_tail_size;
        ob.memory = sv.tail_mem;
        ob.memoryOffset = 0u;
        init_opq.push_back(ob);
    }

    if (!init_binds.empty() || !init_opq.empty()) {
        VkSparseImageMemoryBindInfo ibi{img, static_cast<uint32_t>(init_binds.size()), init_binds.data()};
        VkSparseImageOpaqueMemoryBindInfo obi{img, static_cast<uint32_t>(init_opq.size()), init_opq.data()};
        VkBindSparseInfo bsi{};
        bsi.sType = VK_STRUCTURE_TYPE_BIND_SPARSE_INFO;
        bsi.imageBindCount = init_binds.empty() ? 0u : 1u;
        bsi.pImageBinds = init_binds.empty() ? nullptr : &ibi;
        bsi.imageOpaqueBindCount = init_opq.empty() ? 0u : 1u;
        bsi.pImageOpaqueBinds = init_opq.empty() ? nullptr : &obi;
        ctx_->LockQueue();
        ctx_->ResetFence(sv.bind_fence);
        const VkResult br = ctx_->QueueBindSparse(ctx_->graphics_queue, 1u, &bsi, sv.bind_fence);
        ctx_->UnlockQueue();
        if (br != VK_SUCCESS) {
            platform::Log("tex_cache: sparse3D initial zero-bind failed (%d) on 0x%llx",
                          static_cast<int>(br), static_cast<unsigned long long>(gpu_va));
            if (sv.tail_mem != VK_NULL_HANDLE) ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
            ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
            ctx_->DestroyImage(ctx_->device, img, nullptr);
            return ImageFailure();
        }
        ctx_->WaitFence(sv.bind_fence);
    }

    auto map_swiz = [](uint32_t s) -> VkComponentSwizzle {
        switch (s & 7u) {
        case 0u: return VK_COMPONENT_SWIZZLE_ZERO;
        case 2u: return VK_COMPONENT_SWIZZLE_R;
        case 3u: return VK_COMPONENT_SWIZZLE_G;
        case 4u: return VK_COMPONENT_SWIZZLE_B;
        case 5u: return VK_COMPONENT_SWIZZLE_A;
        case 6u:
        case 7u: return VK_COMPONENT_SWIZZLE_ONE;
        default: return VK_COMPONENT_SWIZZLE_IDENTITY;
        }
    };
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_3D;
    ivci.format = fi.vk_fmt;
    if (swizzle_bits != 0u) {
        ivci.components.r = map_swiz(swizzle_bits);
        ivci.components.g = map_swiz(swizzle_bits >> 3);
        ivci.components.b = map_swiz(swizzle_bits >> 6);
        ivci.components.a = map_swiz(swizzle_bits >> 9);
    }
    const uint32_t base_mip = (min_mip_level < mip_levels) ? min_mip_level : 0u;
    const uint32_t max_v_mip = (res_max_mip_level < mip_levels && res_max_mip_level >= base_mip)
                                   ? res_max_mip_level : (mip_levels - 1u);
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, base_mip, max_v_mip - base_mip + 1u, 0u, 1u};
    VkImageView view = VK_NULL_HANDLE;
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &view) != VK_SUCCESS) {
        ctx_->DestroyImage(ctx_->device, img, nullptr);
        if (sv.bind_fence != VK_NULL_HANDLE) ctx_->DestroyFence(ctx_->device, sv.bind_fence, nullptr);
        if (sv.tail_mem != VK_NULL_HANDLE) ctx_->FreeMemory(ctx_->device, sv.tail_mem, nullptr);
        return ImageFailure();
    }

    vram_bytes_ += sv.bound_bytes;
    sparse_vram_bytes_ += sv.bound_bytes;
    SyncMemoryAccount();

    // Transition the newly created sparse 3D image to SHADER_READ_ONLY_OPTIMAL before populating tiles.
    VkImageMemoryBarrier init_bar{};
    init_bar.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    init_bar.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    init_bar.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    init_bar.image = img;
    init_bar.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, mip_levels, 0u, 1u};
    init_bar.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                 VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1u, &init_bar);

    int32_t svidx = -1;
    for (size_t k = 0u; k < sparse_volumes_.size(); ++k) {
        const auto& slot = sparse_volumes_[k];
        if (slot.image == VK_NULL_HANDLE && slot.chunks.empty() &&
            slot.tail_mem == VK_NULL_HANDLE && slot.bind_fence == VK_NULL_HANDLE) {
            svidx = static_cast<int32_t>(k);
            sparse_volumes_[k] = std::move(sv);
            break;
        }
    }
    if (svidx < 0) {
        svidx = static_cast<int32_t>(sparse_volumes_.size());
        sparse_volumes_.push_back(std::move(sv));
    }

    CachedTexture tex{};
    tex.gpu_va = gpu_va;
    tex.view_key = view_key;
    tex.guest_bytes = total_src_bytes;
    tex.width = width;
    tex.height = height;
    tex.block_height = block_height_gobs;
    tex.last_frame = cur_frame_;
    tex.image = img;
    tex.view = view;
    tex.sparse_vol_idx = svidx;
    const CachedTexture* inserted = InsertEntry(tex, &ici, &ivci);
    const uint64_t t0 = platform::NowNs();
    populate(svidx);
    const uint64_t t1 = platform::NowNs();
    const auto& final_sv = sparse_volumes_[static_cast<size_t>(svidx)];
    platform::Log("tex_cache: created SPARSE_3D gpu=0x%llx %ux%ux%u mips=%u(tail=%u) fmt=0x%02x vk=%d gran=%ux%ux%u tiles=%u/%u bound=%lluKiB ref=%.1fms",
                  static_cast<unsigned long long>(gpu_va), width, height, depth,
                  mip_levels, final_sv.tail_lod, tic_format, static_cast<int>(fi.vk_fmt),
                  final_sv.tile_w, final_sv.tile_h, final_sv.tile_d,
                  final_sv.bound_tile_count, final_sv.total_tiles,
                  static_cast<unsigned long long>(final_sv.bound_bytes >> 10),
                  static_cast<double>(t1 - t0) / 1e6);
    return inserted;
}

bool TextureCache::MarkCpuDirtyEntries(uint64_t tlb_epoch,
                                       uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                       void* trans_user,
                                       IsDirtyRangeFn is_dirty_range, void* dirty_user,
                                       const uint8_t* fastmem_base,
                                       uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                       TranslateSpanWorkerFn translate_span_ts,
                                       ParallelForFn parallel_for,
                                       void* parallel_user) {
    if (!is_dirty_range || (!translate_span && !translate_span_ts) || entries_.size() <= kReservedTextures) return false;
    last_cpu_dirty_scan_frame_ = cur_frame_;
    uint32_t verify_list[256]{};
    std::atomic<uint32_t> verify_cnt{0u};
    const uint32_t n_scan = static_cast<uint32_t>(entries_.size() - kReservedTextures);
    auto scan_entry = [&](size_t i, uint32_t wid, bool use_ts) {
        const auto& e = entries_[i];
        if (e.gpu_va == 0 || e.sparse_idx >= 0 || e.sparse_vol_idx >= 0 || e.view == VK_NULL_HANDLE) return;
        if (e.cpu_dirty_pending != 0u) {
            if (fastmem_base != nullptr && !e.track_cpu_dirty && e.has_content_hash &&
                e.last_frame + 4u >= cur_frame_) {
                const uint32_t vs = verify_cnt.fetch_add(1u, std::memory_order_relaxed);
                if (vs < 256u) verify_list[vs] = static_cast<uint32_t>(i);
            }
            return;
        }
        if ((!e.track_cpu_dirty && !e.has_content_hash) || e.created_frame == cur_frame_) return;
        // Skip truly cold off-screen textures (>= 60 frames = 1s unused) so TLB epoch bumps don't
        // scan thousands of unused entries, while keeping recently-seen 360-spin textures checked in O(1)
        // via dirty bitmap instead of triggering expensive serial content rehashes.
        if (e.last_frame + 60u < cur_frame_) return;
        const bool entry_cur_only =
            (e.created_frame + 1u == cur_frame_) || (e.last_dirty_check_frame + 1u == cur_frame_);
        const uint64_t span_bytes = e.has_content_hash ? static_cast<uint64_t>(e.hash_bytes) : e.guest_bytes;
        const uint64_t max_dirty_span = e.shadow_is_stripe_hash ? (256ull << 20) : kMaxScratchBytes;
        if (span_bytes == 0ull || span_bytes > max_dirty_span) return;
        uint64_t cpu = e.cached_cpu_va;
        uint64_t contig = e.cached_contig;
        if (tlb_epoch == 0ull || e.cached_tlb_epoch != tlb_epoch || cpu == 0ull) {
            contig = 0ull;
            cpu = use_ts ? translate_span_ts(e.gpu_va, &contig, wid, trans_user)
                         : translate_span(e.gpu_va, &contig, trans_user);
            e.cached_cpu_va = cpu;
            e.cached_contig = contig;
            e.cached_tlb_epoch = tlb_epoch;
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) return;
        bool dirty = false;
        if (contig >= span_bytes) {
            dirty = is_dirty_range(cpu, span_bytes, entry_cur_only, dirty_user);
        } else {
            uint64_t done = 0ull;
            uint64_t cur_cpu = cpu;
            uint64_t cur_contig = contig;
            while (done < span_bytes) {
                if (cur_cpu >= 0x100000ull && cur_cpu < 0x4000000000ull && cur_contig > 0ull) {
                    const uint64_t take = (span_bytes - done < cur_contig) ? (span_bytes - done) : cur_contig;
                    if (is_dirty_range(cur_cpu, take, entry_cur_only, dirty_user)) {
                        dirty = true;
                        break;
                    }
                    done += take;
                } else {
                    const uint64_t step = (span_bytes - done < 4096ull) ? (span_bytes - done) : 4096ull;
                    done += step;
                }
                if (done < span_bytes) {
                    cur_contig = 0ull;
                    cur_cpu = use_ts ? translate_span_ts(e.gpu_va + done, &cur_contig, wid, trans_user)
                                     : translate_span(e.gpu_va + done, &cur_contig, trans_user);
                }
            }
        }
        if (dirty) {
            e.cpu_dirty_pending = 1u;
            if (fastmem_base != nullptr && !e.track_cpu_dirty && e.has_content_hash &&
                e.last_frame + 4u >= cur_frame_) {
                const uint32_t vs = verify_cnt.fetch_add(1u, std::memory_order_relaxed);
                if (vs < 256u) verify_list[vs] = static_cast<uint32_t>(i);
            }
        } else {
            e.last_dirty_check_frame = cur_frame_;
        }
    };
    if (parallel_for != nullptr && translate_span_ts != nullptr && n_scan >= 32u) {
        struct ScanCtx {
            decltype(scan_entry)* fn;
        } sctx{&scan_entry};
        parallel_for(
            n_scan,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* fn = static_cast<ScanCtx*>(u)->fn;
                for (uint32_t off = begin; off < end; ++off) {
                    (*fn)(kReservedTextures + off, wid, true);
                }
            },
            &sctx, parallel_user);
    } else {
        for (uint32_t off = 0u; off < n_scan; ++off) {
            scan_entry(kReservedTextures + off, 0u, false);
        }
    }
    const uint32_t n_verify = std::min(verify_cnt.load(std::memory_order_relaxed), 256u);
    bool any_invalidated = false;
    if (parallel_for != nullptr && translate_span_ts != nullptr && fastmem_base != nullptr && n_verify >= 2u) {
        // Compute read-only StreamHash64 checks across all 4 workers with dynamic work-stealing,
        // then apply clean/invalidate state updates serially on render_thread.
        // Result codes: 0 = skipped, 1 = hash matched (clean), 2 = mismatched (invalidate), 3 = no hash.
        uint8_t verify_res[256]{};
        std::atomic<uint32_t> next_v{0u};
        struct VerifyCtx {
            const TextureCache* self;
            const uint32_t* list;
            uint32_t count;
            const uint8_t* fastmem;
            TranslateSpanWorkerFn tspan_ts;
            void* trans_user;
            uint8_t* res;
            std::atomic<uint32_t>* next_v;
            uint64_t tlb_epoch;
        } vctx{this, verify_list, n_verify, fastmem_base, translate_span_ts, trans_user, verify_res, &next_v,
               tlb_epoch};
        parallel_for(
            n_verify,
            [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                auto* c = static_cast<VerifyCtx*>(u);
                static const uint8_t kZeroPage[4096]{};
                for (;;) {
                    const uint32_t vi = c->next_v->fetch_add(1u, std::memory_order_relaxed);
                    if (vi >= c->count) break;
                    const auto& e = c->self->entries_[c->list[vi]];
                    if (e.gpu_va == 0 || e.cpu_dirty_pending == 0u) continue;
                    if (!e.has_content_hash || e.hash_bytes == 0u) {
                        c->res[vi] = 3u;
                        continue;
                    }
                    const size_t total = e.hash_bytes;
                    StreamHash64 sh{};
                    bool any_mapped = false;
                    // Entries that were already pending skipped the scan above, so their cached address can
                    // predate an unmap or remap. Reading it then faults or hashes someone else's memory.
                    if (c->tlb_epoch != 0ull && e.cached_tlb_epoch == c->tlb_epoch && e.cached_contig >= total &&
                        e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                        sh.Update(c->fastmem + e.cached_cpu_va, total);
                        any_mapped = true;
                    } else {
                        size_t done = 0u;
                        while (done < total) {
                            uint64_t contig = 0ull;
                            const uint64_t cur_gva = e.gpu_va + done;
                            const uint64_t cpu = c->tspan_ts(cur_gva, &contig, wid, c->trans_user);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                                const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
                                const size_t ztake = (total - done < page_rem) ? (total - done) : page_rem;
                                sh.Update(kZeroPage, ztake);
                                done += ztake;
                                continue;
                            }
                            any_mapped = true;
                            const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
                            sh.Update(c->fastmem + cpu, take);
                            done += take;
                        }
                    }
                    c->res[vi] = (!any_mapped || sh.Final() == e.content_hash) ? 1u : 2u;
                }
            },
            &vctx, parallel_user);
        for (uint32_t vi = 0u; vi < n_verify; ++vi) {
            const uint8_t rc = verify_res[vi];
            if (rc == 0u) continue;
            const uint32_t idx = verify_list[vi];
            if (idx < kReservedTextures || idx >= entries_.size()) continue;
            auto& e = entries_[idx];
            if (rc == 1u) {
                e.last_dirty_check_frame = cur_frame_;
                e.cpu_dirty_pending = 0u;
            } else if (rc == 3u) {
                e.cpu_dirty_pending = 0u;
            } else if (rc == 2u) {
                if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
                    retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes,
                                        e.mem_type, cur_frame_, e.view_2d_array});
                    if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
                    else vram_bytes_ = 0;
                }
                FreeCpuShadow(e);
                e = {};
                pending_free_slots_.push_back(idx);
                if (active_count_ > 0) --active_count_;
                ++generation_;
                any_invalidated = true;
            }
        }
    } else {
        for (uint32_t vi = 0u; vi < n_verify; ++vi) {
            const auto& e = entries_[verify_list[vi]];
            if (e.gpu_va != 0 && e.cpu_dirty_pending != 0u) {
                if (!VerifyOrInvalidateCpuDirty(&e, fastmem_base, translate_span, translate_va, trans_user,
                                                /*defer_rehash=*/true)) {
                    any_invalidated = true;
                }
            }
        }
    }
    if (any_invalidated) {
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& en = entries_[i];
            if (en.gpu_va == 0) continue;
            size_t slot = HashKey(en.gpu_va, en.width, en.height, en.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return any_invalidated;
}

bool TextureCache::VerifyOrInvalidateCpuDirty(const CachedTexture* tex, const uint8_t* fastmem_base,
                                              uint64_t (*translate_span)(uint64_t gpu_va, uint64_t* out_contig, void* user),
                                              uint64_t (*translate_va)(uint64_t gpu_va, void* user), void* user,
                                              bool defer_rehash) {
    if (!tex || !tex->cpu_dirty_pending) return true;
    if (!tex->has_content_hash || tex->hash_bytes == 0u || !fastmem_base || (!translate_span && !translate_va)) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    static const uint8_t kZeroPage[4096]{};
    const size_t total = tex->hash_bytes;
    StreamHash64 sh{};
    size_t done = 0u;
    bool any_mapped = false;
    while (done < total) {
        uint64_t contig = 0ull;
        uint64_t cpu = 0ull;
        const uint64_t cur_gva = tex->gpu_va + done;
        if (translate_span) {
            cpu = translate_span(cur_gva, &contig, user);
        } else {
            cpu = translate_va(cur_gva, user);
            contig = 0x1000u - static_cast<uint32_t>(cur_gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
            const size_t page_rem = 4096u - static_cast<size_t>(cur_gva & 0xFFFu);
            const size_t ztake = (total - done < page_rem) ? (total - done) : page_rem;
            sh.Update(kZeroPage, ztake);
            done += ztake;
            continue;
        }
        any_mapped = true;
        const size_t take = (total - done < contig) ? (total - done) : static_cast<size_t>(contig);
        sh.Update(fastmem_base + cpu, take);
        done += take;
    }
    if (!any_mapped || sh.Final() == tex->content_hash) {
        tex->last_dirty_check_frame = cur_frame_;
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    if (tex < entries_.data() || tex >= entries_.data() + entries_.size()) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    const size_t idx = static_cast<size_t>(tex - entries_.data());
    if (idx < kReservedTextures) {
        tex->cpu_dirty_pending = 0u;
        return true;
    }
    auto& e = entries_[idx];
    if (e.memory != VK_NULL_HANDLE || e.image != VK_NULL_HANDLE || e.view != VK_NULL_HANDLE) {
        retired_.push_back({e.view, e.image, e.memory, e.mem_offset, e.slab_id, e.alloc_bytes, e.mem_type, cur_frame_, e.view_2d_array});
        if (vram_bytes_ >= e.alloc_bytes) vram_bytes_ -= e.alloc_bytes;
        else vram_bytes_ = 0;
    }
    FreeCpuShadow(e);
    e = {};
    pending_free_slots_.push_back(static_cast<uint32_t>(idx));
    if (active_count_ > 0) --active_count_;
    ++generation_;
    if (!defer_rehash) {
        hash_slots_.assign(kHashBuckets, -1);
        for (size_t i = 0; i < entries_.size(); ++i) {
            const auto& en = entries_[i];
            if (en.gpu_va == 0) continue;
            size_t slot = HashKey(en.gpu_va, en.width, en.height, en.view_key);
            while (hash_slots_[slot] >= 0) slot = (slot + 1u) & (kHashBuckets - 1u);
            hash_slots_[slot] = static_cast<int32_t>(i);
        }
    }
    return false;
}

bool TextureCache::CheckDirtyPitchR8(const CachedTexture& tex, const uint8_t* src,
                                     uint32_t* out_y0, uint32_t* out_y1) const {
    if (!tex.track_cpu_dirty || (!tex.cpu_dirty_pending && tex.last_dirty_check_frame == cur_frame_) ||
        tex.image == VK_NULL_HANDLE || src == nullptr || tex.cpu_shadow_ptr == nullptr) {
        return false;
    }
    const size_t stride = (tex.pitch_bytes >= tex.width) ? tex.pitch_bytes : tex.width;
    const size_t row_bytes = tex.width;
    uint32_t min_y = UINT32_MAX;
    uint32_t max_y = 0;
    if (tex.shadow_is_stripe_hash) {
        constexpr uint32_t kStripe = 64u;
        const auto* hashes = reinterpret_cast<const uint64_t*>(tex.cpu_shadow_ptr);
        const uint32_t num_stripes = static_cast<uint32_t>(tex.cpu_shadow_bytes / sizeof(uint64_t));
        for (uint32_t s = 0; s < num_stripes; ++s) {
            const uint32_t y = s * kStripe;
            if (y >= tex.height) break;
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            if (HashPitchR8Stripe(src, tex.width, stride, y, h) != hashes[s]) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + h;
            }
        }
    } else if (stride == row_bytes) {
        constexpr uint32_t kStripe = 64u;
        for (uint32_t y = 0; y < tex.height; y += kStripe) {
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            const size_t off = static_cast<size_t>(y) * row_bytes;
            const size_t len = static_cast<size_t>(h) * row_bytes;
            if (std::memcmp(src + off, tex.cpu_shadow_ptr + off, len) != 0) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + h;
            }
        }
    } else {
        for (uint32_t y = 0; y < tex.height; ++y) {
            if (std::memcmp(src + static_cast<size_t>(y) * stride,
                            tex.cpu_shadow_ptr + static_cast<size_t>(y) * row_bytes, row_bytes) != 0) {
                if (min_y == UINT32_MAX) min_y = y;
                max_y = y + 1u;
            }
        }
    }
    if (min_y == UINT32_MAX) {
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return false;
    }
    if (out_y0) *out_y0 = min_y;
    if (out_y1) *out_y1 = max_y;
    return true;
}

bool TextureCache::UploadDirtyPitchR8(VkCommandBuffer cb, const CachedTexture& tex, const uint8_t* src,
                                      uint32_t y0, uint32_t y1, bool* out_staging_full) {
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || tex.image == VK_NULL_HANDLE ||
        src == nullptr || tex.cpu_shadow_ptr == nullptr || y0 >= y1 || y1 > tex.height) {
        return false;
    }
    const uint32_t rows = y1 - y0;
    const size_t row_bytes = tex.width;
    const size_t stride = (tex.pitch_bytes >= tex.width) ? tex.pitch_bytes : tex.width;
    if (tex.shadow_is_stripe_hash) {
        constexpr uint32_t kStripe = 64u;
        auto* hashes = reinterpret_cast<uint64_t*>(tex.cpu_shadow_ptr);
        const uint32_t num_stripes = static_cast<uint32_t>(tex.cpu_shadow_bytes / sizeof(uint64_t));
        const uint32_t s0 = y0 / kStripe;
        const uint32_t s1 = std::min(num_stripes, (y1 + kStripe - 1u) / kStripe);
        std::vector<VkBufferImageCopy> copies;
        bool full = false;
        for (uint32_t s = s0; s < s1; ++s) {
            const uint32_t y = s * kStripe;
            if (y >= tex.height) break;
            const uint32_t h = (y + kStripe <= tex.height) ? kStripe : (tex.height - y);
            const uint64_t nh = HashPitchR8Stripe(src, tex.width, stride, y, h);
            if (nh == hashes[s]) continue;
            const size_t stripe_bytes = static_cast<size_t>(h) * row_bytes;
            const uint8_t* upload_src = src + static_cast<size_t>(y) * stride;
            if (stride != row_bytes) {
                if (!EnsureScratchLinear(stripe_bytes)) continue;
                for (uint32_t r = 0; r < h; ++r) {
                    std::memcpy(scratch_linear_ + static_cast<size_t>(r) * row_bytes,
                                src + static_cast<size_t>(y + r) * stride, row_bytes);
                }
                upload_src = scratch_linear_;
            }
            uint64_t sva = 0;
            if (!staging_.PushCopy(upload_src, stripe_bytes, 16, &sva)) {
                full = true;
                break;
            }
            hashes[s] = nh;
            VkBufferImageCopy b2i{};
            b2i.bufferOffset = sva - staging_.GpuBase();
            b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
            b2i.imageOffset = {0, static_cast<int32_t>(y), 0};
            b2i.imageExtent = {tex.width, h, 1u};
            copies.push_back(b2i);
        }
        if (!copies.empty()) {
            staging_.FlushWritten();
            VkImageMemoryBarrier b_dst{};
            b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_dst.image = tex.image;
            b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            constexpr VkPipelineStageFlags kSampleStages =
                VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            ctx_->CmdPipelineBarrier(cb, kSampleStages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &b_dst);
            ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                       static_cast<uint32_t>(copies.size()), copies.data());
            VkImageMemoryBarrier b_samp{};
            b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
            b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
            b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            b_samp.image = tex.image;
            b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, kSampleStages,
                                     0, 0, nullptr, 0, nullptr, 1, &b_samp);
        }
        if (full) {
            if (out_staging_full) *out_staging_full = true;
            return false;
        }
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return !copies.empty();
    }
    const size_t copy_bytes = static_cast<size_t>(rows) * row_bytes;
    uint8_t* shadow_dst = tex.cpu_shadow_ptr + static_cast<size_t>(y0) * row_bytes;
    if (stride == row_bytes) {
        std::memcpy(shadow_dst, src + static_cast<size_t>(y0) * stride, copy_bytes);
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            std::memcpy(shadow_dst + static_cast<size_t>(r) * row_bytes,
                        src + static_cast<size_t>(y0 + r) * stride, row_bytes);
        }
    }
    uint64_t stage_va = 0;
    if (!staging_.PushCopy(shadow_dst, copy_bytes, 16, &stage_va)) {
        if (out_staging_full) *out_staging_full = true;
        return false;
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
    staging_.FlushWritten();

    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_dst.oldLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = tex.image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    constexpr VkPipelineStageFlags kSampleStages =
        VK_PIPELINE_STAGE_VERTEX_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
    ctx_->CmdPipelineBarrier(cb, kSampleStages, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.bufferOffset = stage_off;
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageOffset = {0, static_cast<int32_t>(y0), 0};
    b2i.imageExtent = {tex.width, rows, 1u};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), tex.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_samp{};
    b_samp.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_samp.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_samp.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b_samp.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_samp.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b_samp.image = tex.image;
    b_samp.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, kSampleStages,
                             0, 0, nullptr, 0, nullptr, 1, &b_samp);

    tex.last_dirty_check_frame = cur_frame_;
    tex.cpu_dirty_pending = 0u;
    return true;
}

bool TextureCache::UploadGuest2DToImage(VkCommandBuffer cb, VkImage dst_image, VkImageLayout* in_out_layout,
                                        VkImageLayout final_layout, VkPipelineStageFlags final_stage,
                                        VkAccessFlags final_access,
                                        uint64_t gpu_va, uint32_t width, uint32_t height, VkFormat vk_fmt,
                                        bool block_linear, uint32_t block_height_gobs, uint32_t pitch_bytes,
                                        uint32_t tile_width_spacing, bool maxwell_gob,
                                        const TextureMapping& mapping, bool* out_staging_full,
                                        uint64_t* out_src_bytes) {
    if (!ctx_ || !ctx_->device || cb == VK_NULL_HANDLE || dst_image == VK_NULL_HANDLE ||
        !in_out_layout || !scratch_linear_ || !scratch_astc_ ||
        mapping.fastmem == nullptr || mapping.translate == nullptr ||
        gpu_va < 0x100000ull || width == 0u || height == 0u) {
        return false;
    }
    uint32_t bpp = 0u;
    if (vk_fmt >= VK_FORMAT_R8_UNORM && vk_fmt <= VK_FORMAT_R8_SRGB) bpp = 1u;
    else if ((vk_fmt >= VK_FORMAT_R8G8_UNORM && vk_fmt <= VK_FORMAT_R8G8_SRGB) ||
             (vk_fmt >= VK_FORMAT_R16_UNORM && vk_fmt <= VK_FORMAT_R16_SFLOAT) ||
             vk_fmt == VK_FORMAT_R5G6B5_UNORM_PACK16 || vk_fmt == VK_FORMAT_A1R5G5B5_UNORM_PACK16) bpp = 2u;
    else if ((vk_fmt >= VK_FORMAT_R8G8B8A8_UNORM && vk_fmt <= VK_FORMAT_A2B10G10R10_SINT_PACK32) ||
             (vk_fmt >= VK_FORMAT_R16G16_UNORM && vk_fmt <= VK_FORMAT_R16G16_SFLOAT) ||
             (vk_fmt >= VK_FORMAT_R32_UINT && vk_fmt <= VK_FORMAT_R32_SFLOAT) ||
             vk_fmt == VK_FORMAT_B10G11R11_UFLOAT_PACK32) bpp = 4u;
    else if ((vk_fmt >= VK_FORMAT_R16G16B16A16_UNORM && vk_fmt <= VK_FORMAT_R16G16B16A16_SFLOAT) ||
             (vk_fmt >= VK_FORMAT_R32G32_UINT && vk_fmt <= VK_FORMAT_R32G32_SFLOAT)) bpp = 8u;
    else if (vk_fmt >= VK_FORMAT_R32G32B32A32_UINT && vk_fmt <= VK_FORMAT_R32G32B32A32_SFLOAT) bpp = 16u;
    if (bpp == 0u) return false;

    const size_t row_bytes = static_cast<size_t>(width) * bpp;
    const size_t linear_bytes = row_bytes * static_cast<size_t>(height);
    if (linear_bytes == 0u || !EnsureScratchLinear(linear_bytes) || linear_bytes > staging_.Capacity()) return false;

    TegraMipLevelInfo mip0{};
    size_t layer_stride = 0u;
    size_t total_src_bytes = 0u;
    size_t pitch_stride = row_bytes;
    if (block_linear) {
        const uint32_t bh = block_height_gobs > 0u ? block_height_gobs : 1u;
        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp, bh, 1u, tile_width_spacing, 1u, false, &mip0, &layer_stride);
        total_src_bytes = mip0.src_bytes;
    } else {
        pitch_stride = (pitch_bytes >= row_bytes) ? static_cast<size_t>(pitch_bytes) : row_bytes;
        total_src_bytes = pitch_stride * static_cast<size_t>(height);
    }
    if (total_src_bytes == 0u || !EnsureScratchAstc(total_src_bytes)) return false;
    if (out_src_bytes) *out_src_bytes = static_cast<uint64_t>(total_src_bytes);

    size_t done = 0u;
    bool any_mapped = false;
    while (done < total_src_bytes) {
        uint64_t contig = 0ull;
        const uint64_t cpu = mapping.translate(gpu_va + done, &contig, mapping.user);
        const size_t rem = total_src_bytes - done;
        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
            any_mapped = true;
            const size_t take = (contig < rem) ? static_cast<size_t>(contig) : rem;
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                mapping.fastmem + cpu, take, scratch_astc_ + done, take, pfor_fn_, pfor_ctx_);
            if (rp != scratch_astc_ + done) std::memcpy(scratch_astc_ + done, rp, take);
            if (mapping.capture != nullptr) mapping.capture->Observe(cpu, static_cast<uint32_t>(take));
            done += take;
        } else {
            size_t step = 0x1000u - static_cast<size_t>((gpu_va + done) & 0xFFFu);
            if (step > rem) step = rem;
            std::memset(scratch_astc_ + done, 0, step);
            done += step;
        }
    }
    if (!any_mapped) return false;

    const uint8_t* upload_ptr = scratch_linear_;
    if (block_linear) {
        DeswizzleBlockLinearAligned(scratch_linear_, scratch_astc_, mip0.blocks_w, mip0.blocks_h, bpp,
                                    mip0.bh_gobs, mip0.gobs_x, maxwell_gob);
    } else if (pitch_stride == row_bytes) {
        upload_ptr = scratch_astc_;
    } else {
        for (uint32_t y = 0u; y < height; ++y) {
            std::memcpy(scratch_linear_ + static_cast<size_t>(y) * row_bytes,
                        scratch_astc_ + static_cast<size_t>(y) * pitch_stride, row_bytes);
        }
    }

    uint64_t stage_va = 0ull;
    if (!staging_.PushCopy(upload_ptr, linear_bytes, 16, &stage_va)) {
        if (out_staging_full) *out_staging_full = true;
        return false;
    }
    const VkDeviceSize stage_off = stage_va - staging_.GpuBase();
    staging_.FlushWritten();

    const VkImageLayout prev_layout = *in_out_layout;
    VkImageMemoryBarrier b_dst{};
    b_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_dst.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_dst.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_dst.srcAccessMask = (prev_layout == VK_IMAGE_LAYOUT_UNDEFINED)
                              ? 0u
                              : (VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                                 VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                                 VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT);
    b_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_dst.oldLayout = prev_layout;
    b_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_dst.image = dst_image;
    b_dst.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb,
                             (prev_layout == VK_IMAGE_LAYOUT_UNDEFINED) ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT
                                                                        : VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &b_dst);

    VkBufferImageCopy b2i{};
    b2i.bufferOffset = stage_off;
    b2i.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    b2i.imageExtent = {width, height, 1u};
    ctx_->CmdCopyBufferToImage(cb, staging_.Handle(), dst_image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &b2i);

    VkImageMemoryBarrier b_fin{};
    b_fin.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b_fin.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_fin.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    b_fin.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b_fin.dstAccessMask = final_access;
    b_fin.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b_fin.newLayout = final_layout;
    b_fin.image = dst_image;
    b_fin.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, final_stage,
                             0, 0, nullptr, 0, nullptr, 1, &b_fin);

    *in_out_layout = final_layout;
    return true;
}

uint32_t TextureCache::CollectActiveDirtyPitchR8(ActiveDirtyPitchJob* out_jobs, uint32_t max_jobs,
                                                 const uint8_t* fastmem_base,
                                                 uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                 void* user, bool has_dirty_pages) {
    if (!out_jobs || max_jobs == 0u || !fastmem_base || !translate_va || dirty_pitch_slots_.empty()) return 0u;
    uint32_t cnt = 0u;
    size_t w = 0u;
    for (size_t i = 0; i < dirty_pitch_slots_.size(); ++i) {
        const uint32_t idx = dirty_pitch_slots_[i];
        if (idx >= entries_.size() || entries_[idx].gpu_va == 0 || !entries_[idx].track_cpu_dirty) {
            continue;
        }
        dirty_pitch_slots_[w++] = idx;
        const auto& tex = entries_[idx];
        if (tex.image == VK_NULL_HANDLE || tex.cpu_shadow_ptr == nullptr) continue;
        if (!tex.cpu_dirty_pending) {
            if (tex.last_frame + 4u < cur_frame_ || tex.last_dirty_check_frame == cur_frame_) continue;
            if (has_dirty_pages && tex.last_dirty_check_frame + 1u == cur_frame_) {
                tex.last_dirty_check_frame = cur_frame_;
                continue;
            }
        }
        const uint64_t fcpu = translate_va(tex.gpu_va, user);
        if (fcpu < 0x100000ull || fcpu >= 0x4000000000ull) continue;
        if (cnt < max_jobs) {
            out_jobs[cnt++] = {idx, fastmem_base + fcpu, tex.width, tex.height,
                               (tex.pitch_bytes >= tex.width) ? tex.pitch_bytes : tex.width,
                               tex.cpu_shadow_ptr, tex.shadow_is_stripe_hash};
        }
    }
    dirty_pitch_slots_.resize(w);
    return cnt;
}

void TextureCache::CheckDirtyPitchR8Slice(const ActiveDirtyPitchJob& job, uint32_t y_start, uint32_t y_end,
                                          uint32_t* out_min_y, uint32_t* out_max_y) {
    uint32_t min_y = UINT32_MAX;
    uint32_t max_y = 0u;
    if (y_start < y_end && y_end <= job.height && job.src && job.shadow) {
        const size_t row_bytes = job.width;
        const size_t stride = job.pitch_bytes;
        if (job.shadow_is_stripe_hash) {
            constexpr uint32_t kStripe = 64u;
            const auto* hashes = reinterpret_cast<const uint64_t*>(job.shadow);
            const uint32_t s0 = y_start / kStripe;
            const uint32_t s1 = (y_end + kStripe - 1u) / kStripe;
            for (uint32_t s = s0; s < s1; ++s) {
                const uint32_t y = s * kStripe;
                if (y >= job.height) break;
                const uint32_t h = (y + kStripe <= job.height) ? kStripe : (job.height - y);
                if (HashPitchR8Stripe(job.src, job.width, stride, y, h) != hashes[s]) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + h;
                }
            }
        } else if (stride == row_bytes) {
            constexpr uint32_t kStripe = 64u;
            for (uint32_t y = y_start; y < y_end; y += kStripe) {
                const uint32_t h = (y + kStripe <= y_end) ? kStripe : (y_end - y);
                const size_t off = static_cast<size_t>(y) * row_bytes;
                const size_t len = static_cast<size_t>(h) * row_bytes;
                if (std::memcmp(job.src + off, job.shadow + off, len) != 0) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + h;
                }
            }
        } else {
            for (uint32_t y = y_start; y < y_end; ++y) {
                if (std::memcmp(job.src + static_cast<size_t>(y) * stride,
                                job.shadow + static_cast<size_t>(y) * row_bytes, row_bytes) != 0) {
                    if (min_y == UINT32_MAX) min_y = y;
                    max_y = y + 1u;
                }
            }
        }
    }
    if (out_min_y) *out_min_y = min_y;
    if (out_max_y) *out_max_y = max_y;
}

bool TextureCache::FinishDirtyPitchR8(uint32_t entry_idx, const uint8_t* src, uint32_t min_y, uint32_t max_y,
                                      VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                      bool* out_staging_full) {
    if (entry_idx >= entries_.size()) return false;
    const auto& tex = entries_[entry_idx];
    if (min_y >= max_y || max_y > tex.height) {
        tex.last_dirty_check_frame = cur_frame_;
        tex.cpu_dirty_pending = 0u;
        return false;
    }
    VkCommandBuffer cb = get_cb ? get_cb(cb_user) : VK_NULL_HANDLE;
    if (cb == VK_NULL_HANDLE) return false;
    return UploadDirtyPitchR8(cb, tex, src, min_y, max_y, out_staging_full);
}

uint32_t TextureCache::RefreshAllDirtyPitchR8(VkCommandBuffer (*get_cb)(void* cb_user), void* cb_user,
                                              const uint8_t* fastmem_base,
                                              uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                              void* user, bool* out_staging_full) {
    if (!fastmem_base || !translate_va || dirty_pitch_slots_.empty()) return 0u;
    uint32_t uploaded = 0u;
    size_t w = 0u;
    for (size_t i = 0; i < dirty_pitch_slots_.size(); ++i) {
        const uint32_t idx = dirty_pitch_slots_[i];
        if (idx >= entries_.size() || entries_[idx].gpu_va == 0 || !entries_[idx].track_cpu_dirty) {
            continue;
        }
        dirty_pitch_slots_[w++] = idx;
        const auto& tex = entries_[idx];
        // Skip inactive menu fonts not bound in the last 4 frames (if one reappears later,
        // RunWorkerResolveTextures checks last_dirty_check_frame != cur_frame and updates it on that 1 frame).
        if (tex.last_frame + 4u < cur_frame_) continue;
        const uint64_t fcpu = translate_va(tex.gpu_va, user);
        if (fcpu < 0x100000ull || fcpu >= 0x4000000000ull) continue;
        uint32_t dy0 = 0, dy1 = 0;
        if (CheckDirtyPitchR8(tex, fastmem_base + fcpu, &dy0, &dy1)) {
            VkCommandBuffer cb = get_cb ? get_cb(cb_user) : VK_NULL_HANDLE;
            if (cb != VK_NULL_HANDLE) {
                bool st_full = false;
                if (UploadDirtyPitchR8(cb, tex, fastmem_base + fcpu, dy0, dy1, &st_full)) {
                    ++uploaded;
                } else if (st_full && out_staging_full) {
                    *out_staging_full = true;
                }
            }
        }
    }
    dirty_pitch_slots_.resize(w);
    return uploaded;
}

static void BuildTscSamplerKey(const uint32_t tsc[8], uint32_t min_lod_clamp,
                               uint64_t& out_lo, uint64_t& out_hi, uint32_t out_bc[4]) {
    // Mask every semantically active bit of Lichii's TSCEntry:
    // tsc[0]: wrap u/v/p (0..8), depth_cmp_en (9), depth_cmp_func (10..12), max_aniso (20..22)
    // tsc[1]: mag (0..1), min (4..5), mip (6..7), reduction (10..11), lod_bias (12..24)
    // tsc[2]: min_lod (0..11), max_lod (12..23)
    const uint32_t w0 = tsc[0] & 0x00701FFFu;
    const uint32_t w1 = tsc[1] & 0x01FFFCF3u;
    const uint32_t w2 = tsc[2] & 0x00FFFFFFu;
    out_lo = static_cast<uint64_t>(w0) | (static_cast<uint64_t>(w1) << 32);
    const uint32_t wu = tsc[0] & 7u;
    const uint32_t wv = (tsc[0] >> 3) & 7u;
    const uint32_t wp = (tsc[0] >> 6) & 7u;
    const bool uses_border = (wu == 3u || wu == 4u || wv == 3u || wv == 4u || wp == 3u || wp == 4u);
    const uint64_t clamp_bits = static_cast<uint64_t>(min_lod_clamp & 0xFu) << 33;
    out_hi = static_cast<uint64_t>(w2) | (uses_border ? (1ull << 32) : 0ull) | clamp_bits;
    if (uses_border) {
        out_bc[0] = tsc[4]; out_bc[1] = tsc[5]; out_bc[2] = tsc[6]; out_bc[3] = tsc[7];
    } else {
        out_bc[0] = out_bc[1] = out_bc[2] = out_bc[3] = 0u;
    }
}

static constexpr uint32_t kDefaultLinearClampTsc[8] = {
    0x00000092u, // wrap=ClampToEdge (2) on U/V/W
    0x000000EAu, // mag=Linear(2), min=Linear(2), mip=Linear(3)
    0x00FFF000u, // min_lod=0.0, max_lod=15.996
    0u, 0u, 0u, 0u, 0u
};

static size_t HashTscKey(uint64_t lo, uint64_t hi, const uint32_t bc[4], size_t mask) {
    uint64_t h = (lo * 0x9e3779b97f4a7c15ull) ^ (hi * 0xbf58476d1ce4e5b9ull) ^
                 ((static_cast<uint64_t>(bc[0]) | (static_cast<uint64_t>(bc[1]) << 32)) * 0x94d049bb133111ebull) ^
                 ((static_cast<uint64_t>(bc[2]) | (static_cast<uint64_t>(bc[3]) << 32)) * 0x517cc1b727220a95ull);
    h ^= h >> 33;
    return static_cast<size_t>(h) & mask;
}

VkSampler TextureCache::FindSampler(const uint32_t tsc[8], uint32_t min_lod_clamp) const {
    if (sampler_hash_.empty()) return VK_NULL_HANDLE;
    uint64_t klo = 0, khi = 0;
    uint32_t bc[4]{};
    BuildTscSamplerKey(tsc, min_lod_clamp, klo, khi, bc);
    size_t slot = HashTscKey(klo, khi, bc, kSamplerHashBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = sampler_hash_[slot];
        if (idx < 0) return VK_NULL_HANDLE;
        const auto& cs = samplers_[static_cast<size_t>(idx)];
        if (cs.key_lo == klo && cs.key_hi == khi &&
            cs.bc[0] == bc[0] && cs.bc[1] == bc[1] && cs.bc[2] == bc[2] && cs.bc[3] == bc[3]) {
            return cs.sampler;
        }
        slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    }
    return VK_NULL_HANDLE;
}

VkSampler TextureCache::FindClampedDefaultSampler(uint32_t min_lod_clamp) const {
    return (min_lod_clamp == 0u) ? sampler_ : FindSampler(kDefaultLinearClampTsc, min_lod_clamp);
}

VkSampler TextureCache::GetOrCreateClampedDefaultSampler(uint32_t min_lod_clamp) {
    return (min_lod_clamp == 0u) ? sampler_ : GetOrCreateSampler(kDefaultLinearClampTsc, min_lod_clamp);
}

VkSampler TextureCache::GetOrCreateSampler(const uint32_t tsc[8], uint32_t min_lod_clamp) {
    if (!ctx_ || !ctx_->device) return sampler_;
    if (sampler_hash_.empty()) sampler_hash_.assign(kSamplerHashBuckets, -1);
    uint64_t klo = 0, khi = 0;
    uint32_t bc[4]{};
    BuildTscSamplerKey(tsc, min_lod_clamp, klo, khi, bc);
    size_t slot = HashTscKey(klo, khi, bc, kSamplerHashBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = sampler_hash_[slot];
        if (idx < 0) break;
        const auto& cs = samplers_[static_cast<size_t>(idx)];
        if (cs.key_lo == klo && cs.key_hi == khi &&
            cs.bc[0] == bc[0] && cs.bc[1] == bc[1] && cs.bc[2] == bc[2] && cs.bc[3] == bc[3]) {
            return cs.sampler;
        }
        slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    }
    if (samplers_.size() >= 1024u) return sampler_;

    const uint32_t tsc0 = tsc[0];
    const uint32_t tsc1 = tsc[1];
    const bool mag_lin = ((tsc1 & 3u) != 1u);
    const bool min_lin = (((tsc1 >> 4) & 3u) != 1u);
    const uint32_t mip_raw = (tsc1 >> 6) & 3u; // 1=None, 2=Nearest, 3=Linear
    const bool mip_none = (mip_raw == 1u);
    const uint32_t red_raw = (tsc1 >> 10) & 3u; // 0=WeightedAvg, 1=Min, 2=Max
    const bool cmp_en = ((tsc0 & (1u << 9)) != 0);

    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = mag_lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.minFilter = min_lin ? VK_FILTER_LINEAR : VK_FILTER_NEAREST;
    sci.mipmapMode = (mip_raw == 3u) ? VK_SAMPLER_MIPMAP_MODE_LINEAR : VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = tegra::TscWrapMode(tsc0, min_lin);
    sci.addressModeV = tegra::TscWrapMode(tsc0 >> 3, min_lin);
    sci.addressModeW = tegra::TscWrapMode(tsc0 >> 6, min_lin);

    float lod_bias = tegra::TscLodBias(tsc);
    const float max_bias = ctx_->max_lod_bias;
    if (lod_bias > max_bias) lod_bias = max_bias;
    if (lod_bias < -max_bias) lod_bias = -max_bias;
    sci.mipLodBias = lod_bias;

    const float clamp_f = static_cast<float>(min_lod_clamp);
    if (mip_none) {
        sci.minLod = clamp_f;
        sci.maxLod = clamp_f + 0.25f;
    } else {
        sci.minLod = tegra::TscMinLod(tsc);
        if (sci.minLod < clamp_f) sci.minLod = clamp_f;
        sci.maxLod = tegra::TscMaxLod(tsc);
        if (sci.maxLod < sci.minLod) sci.maxLod = sci.minLod;
    }

    const uint32_t aniso_exp = (tsc0 >> 20) & 7u;
    if (ctx_->has_anisotropy && aniso_exp > 0u && !mip_none && !cmp_en && red_raw == 0u) {
        float aniso = static_cast<float>(1u << (aniso_exp <= 4u ? aniso_exp : 4u));
        if (mag_lin && min_lin && mip_raw == 3u) aniso = std::max(aniso, min_anisotropy_);
        if (aniso > ctx_->max_anisotropy) aniso = ctx_->max_anisotropy;
        sci.anisotropyEnable = (aniso > 1.0f) ? VK_TRUE : VK_FALSE;
        sci.maxAnisotropy = aniso;
    } else {
        sci.anisotropyEnable = VK_FALSE;
        sci.maxAnisotropy = 1.0f;
    }

    if (cmp_en) {
        sci.compareEnable = VK_TRUE;
        sci.compareOp = static_cast<VkCompareOp>((tsc0 >> 10) & 7u);
    }

    float bc_f[4]{};
    std::memcpy(bc_f, bc, sizeof(bc_f));
    const bool uses_border = (sci.addressModeU == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                              sci.addressModeV == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER ||
                              sci.addressModeW == VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER);
    VkSamplerCustomBorderColorCreateInfoEXT cbc_ci{};
    VkSamplerReductionModeCreateInfo red_ci{};
    const void* pnext = nullptr;
    if (uses_border && ctx_->has_custom_border_color && custom_border_count_ < 512u) {
        cbc_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_CUSTOM_BORDER_COLOR_CREATE_INFO_EXT;
        cbc_ci.pNext = pnext;
        std::memcpy(cbc_ci.customBorderColor.float32, bc_f, sizeof(bc_f));
        cbc_ci.format = VK_FORMAT_UNDEFINED;
        pnext = &cbc_ci;
        sci.borderColor = VK_BORDER_COLOR_FLOAT_CUSTOM_EXT;
    } else {
        sci.borderColor = uses_border ? tegra::PickStandardBorderColor(bc_f)
                                      : VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (ctx_->has_sampler_minmax && (red_raw == 1u || red_raw == 2u) && !cmp_en) {
        red_ci.sType = VK_STRUCTURE_TYPE_SAMPLER_REDUCTION_MODE_CREATE_INFO;
        red_ci.pNext = pnext;
        red_ci.reductionMode = (red_raw == 1u) ? VK_SAMPLER_REDUCTION_MODE_MIN : VK_SAMPLER_REDUCTION_MODE_MAX;
        pnext = &red_ci;
    }
    sci.pNext = pnext;

    VkSampler s = VK_NULL_HANDLE;
    if (ctx_->CreateSampler(ctx_->device, &sci, nullptr, &s) != VK_SUCCESS) {
        return sampler_;
    }
    if (sci.borderColor == VK_BORDER_COLOR_FLOAT_CUSTOM_EXT) ++custom_border_count_;
    const int32_t new_idx = static_cast<int32_t>(samplers_.size());
    samplers_.push_back({klo, khi, {bc[0], bc[1], bc[2], bc[3]}, s});
    while (sampler_hash_[slot] >= 0) slot = (slot + 1u) & (kSamplerHashBuckets - 1u);
    sampler_hash_[slot] = new_idx;
    return s;
}

bool TextureCache::Ensure2dArrayView(const CachedTexture* tex) {
    if (!ctx_ || !ctx_->device || !tex) return false;
    if (tex->view_2d_array != VK_NULL_HANDLE) return true;
    if (tex < entries_.data() || tex >= entries_.data() + entries_.size()) return false;
    const size_t idx = static_cast<size_t>(tex - entries_.data());
    if (idx >= views_.size() || tex->image == VK_NULL_HANDLE) return false;
    const auto& v = views_[idx];
    if (v.type != static_cast<uint8_t>(VK_IMAGE_VIEW_TYPE_2D)) return false;
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = tex->image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D_ARRAY;
    ivci.format = v.format;
    ivci.components = {static_cast<VkComponentSwizzle>(v.r), static_cast<VkComponentSwizzle>(v.g),
                       static_cast<VkComponentSwizzle>(v.b), static_cast<VkComponentSwizzle>(v.a)};
    ivci.subresourceRange = {v.aspect, v.base_mip, v.view_mips, 0u, v.layers};
    return ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &tex->view_2d_array) == VK_SUCCESS;
}

void TextureCache::WriteDescriptor(const CachedTexture& tex, void* dst_desc_ptr, VkSampler sampler,
                                   bool as_2d_array) const {
    VkDescriptorImageInfo dii{};
    dii.sampler = (sampler != VK_NULL_HANDLE) ? sampler : sampler_;
    dii.imageView = (as_2d_array && tex.view_2d_array != VK_NULL_HANDLE) ? tex.view_2d_array : tex.view;
    dii.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    VkDescriptorGetInfoEXT dgi{};
    dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
    dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    dgi.data.pCombinedImageSampler = &dii;
    ctx_->GetDescriptorEXT(ctx_->device, &dgi, ctx_->desc_buf_props.combinedImageSamplerDescriptorSize, dst_desc_ptr);
}

} // namespace mariachii::gpu
