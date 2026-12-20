#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include <cmath>
#include <cstdint>

namespace mariachii::gpu::tegra {

// Exact Maxwell3D / Blackwell3D register method indices (byte_offset / 4),
// matching Lichii's video_core/engines/maxwell_3d.h register map.
constexpr uint32_t kM3dClearStencil = 0x368;              // 0x0DA0
constexpr uint32_t kM3dPolygonOffsetPointEnable = 0x370;  // 0x0DC0
constexpr uint32_t kM3dPolygonOffsetLineEnable = 0x371;   // 0x0DC4
constexpr uint32_t kM3dPolygonOffsetFillEnable = 0x372;   // 0x0DC8
constexpr uint32_t kM3dStencilBackRef = 0x3D5;            // 0x0F54
constexpr uint32_t kM3dStencilBackMask = 0x3D6;           // 0x0F58 (write mask)
constexpr uint32_t kM3dStencilBackFuncMask = 0x3D7;       // 0x0F5C (compare mask)
constexpr uint32_t kM3dBlendPerTargetEnable = 0x4B9;      // 0x12E4
constexpr uint32_t kM3dStencilEnable = 0x4E0;             // 0x1380
constexpr uint32_t kM3dStencilFrontOp = 0x4E1;            // 0x1384..0x1390 (fail, zfail, zpass, func)
constexpr uint32_t kM3dStencilFrontRef = 0x4E5;           // 0x1394
constexpr uint32_t kM3dStencilFrontFuncMask = 0x4E6;      // 0x1398 (compare mask)
constexpr uint32_t kM3dStencilFrontMask = 0x4E7;          // 0x139C (write mask)
constexpr uint32_t kM3dZetaEnable = 0x54E;                // 0x1538
constexpr uint32_t kM3dAlphaToCoverage = 0x54F;           // 0x153C
constexpr uint32_t kM3dStencilTwoSideEnable = 0x565;      // 0x1594
constexpr uint32_t kM3dStencilBackOp = 0x566;             // 0x1598..0x15A4 (fail, zfail, zpass, func)
constexpr uint32_t kM3dDepthBiasClamp = 0x61F;            // 0x187C
constexpr uint32_t kM3dViewportClipControl = 0x64F;       // 0x193C
constexpr uint32_t kM3dShaderControl = 0x1690 / 4;       // bit 2, FP32 F2I NaN behavior
constexpr uint32_t kM3dBindlessTexCbSlot = 0x982;         // 0x2608

// Exact Tegra RenderTargetFormat (0xC0..0xFA) -> Vulkan VkFormat conversion
// matching Lichii's video_core/surface.cpp + renderer_vulkan/maxwell_to_vk.cpp.
inline bool IsSrgbRtFormat(uint8_t rt_fmt) {
    return rt_fmt == 0xD0u || rt_fmt == 0xD6u || rt_fmt == 0xE7u || rt_fmt == 0xFAu;
}

inline uint32_t RtFormatBpp(uint8_t rt_fmt) {
    if (rt_fmt >= 0xC0u && rt_fmt <= 0xC5u) return 16u;
    if (rt_fmt >= 0xC6u && rt_fmt <= 0xCEu) return 8u;
    if ((rt_fmt >= 0xCFu && rt_fmt <= 0xE7u) || rt_fmt == 0xF9u || rt_fmt == 0xFAu) return 4u;
    if ((rt_fmt >= 0xE8u && rt_fmt <= 0xF2u) || rt_fmt == 0xF8u) return 2u;
    if (rt_fmt >= 0xF3u && rt_fmt <= 0xF7u) return 1u;
    return 0u;
}

inline VkFormat RenderTargetFormatToVk(uint8_t rt_fmt) {
    switch (rt_fmt) {
    case 0xC0u: case 0xC3u: return VK_FORMAT_R32G32B32A32_SFLOAT;
    case 0xC1u: case 0xC4u: return VK_FORMAT_R32G32B32A32_SINT;
    case 0xC2u: case 0xC5u: return VK_FORMAT_R32G32B32A32_UINT;
    case 0xC6u: return VK_FORMAT_R16G16B16A16_UNORM;
    case 0xC7u: return VK_FORMAT_R16G16B16A16_SNORM;
    case 0xC8u: return VK_FORMAT_R16G16B16A16_SINT;
    case 0xC9u: return VK_FORMAT_R16G16B16A16_UINT;
    case 0xCAu: case 0xCEu: return VK_FORMAT_R16G16B16A16_SFLOAT;
    case 0xCBu: return VK_FORMAT_R32G32_SFLOAT;
    case 0xCCu: return VK_FORMAT_R32G32_SINT;
    case 0xCDu: return VK_FORMAT_R32G32_UINT;
    case 0xCFu: case 0xE6u: return VK_FORMAT_B8G8R8A8_UNORM;
    case 0xD0u: case 0xE7u: return VK_FORMAT_B8G8R8A8_SRGB;
    case 0xD1u: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
    case 0xD2u: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
    case 0xD5u: case 0xF9u: return VK_FORMAT_R8G8B8A8_UNORM;
    case 0xD6u: case 0xFAu: return VK_FORMAT_R8G8B8A8_SRGB;
    case 0xD7u: return VK_FORMAT_R8G8B8A8_SNORM;
    case 0xD8u: return VK_FORMAT_R8G8B8A8_SINT;
    case 0xD9u: return VK_FORMAT_R8G8B8A8_UINT;
    case 0xDAu: return VK_FORMAT_R16G16_UNORM;
    case 0xDBu: return VK_FORMAT_R16G16_SNORM;
    case 0xDCu: return VK_FORMAT_R16G16_SINT;
    case 0xDDu: return VK_FORMAT_R16G16_UINT;
    case 0xDEu: return VK_FORMAT_R16G16_SFLOAT;
    case 0xDFu: return VK_FORMAT_A2R10G10B10_UNORM_PACK32;
    case 0xE0u: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
    case 0xE3u: return VK_FORMAT_R32_SINT;
    case 0xE4u: return VK_FORMAT_R32_UINT;
    case 0xE5u: return VK_FORMAT_R32_SFLOAT;
    case 0xE8u: return VK_FORMAT_R5G6B5_UNORM_PACK16;
    case 0xE9u: case 0xF8u: return VK_FORMAT_A1R5G5B5_UNORM_PACK16;
    case 0xEAu: return VK_FORMAT_R8G8_UNORM;
    case 0xEBu: return VK_FORMAT_R8G8_SNORM;
    case 0xECu: return VK_FORMAT_R8G8_SINT;
    case 0xEDu: return VK_FORMAT_R8G8_UINT;
    case 0xEEu: return VK_FORMAT_R16_UNORM;
    case 0xEFu: return VK_FORMAT_R16_SNORM;
    case 0xF0u: return VK_FORMAT_R16_SINT;
    case 0xF1u: return VK_FORMAT_R16_UINT;
    case 0xF2u: return VK_FORMAT_R16_SFLOAT;
    case 0xF3u: return VK_FORMAT_R8_UNORM;
    case 0xF4u: return VK_FORMAT_R8_SNORM;
    case 0xF5u: return VK_FORMAT_R8_SINT;
    case 0xF6u: return VK_FORMAT_R8_UINT;
    default: return VK_FORMAT_R16G16B16A16_SFLOAT;
    }
}

inline bool IsVkFormatSrgb(VkFormat fmt) {
    return fmt == VK_FORMAT_R8G8B8A8_SRGB || fmt == VK_FORMAT_B8G8R8A8_SRGB;
}

inline VkFormat SrgbToUnormAlias(VkFormat fmt) {
    if (fmt == VK_FORMAT_R8G8B8A8_SRGB) return VK_FORMAT_R8G8B8A8_UNORM;
    if (fmt == VK_FORMAT_B8G8R8A8_SRGB) return VK_FORMAT_B8G8R8A8_UNORM;
    return VK_FORMAT_UNDEFINED;
}

inline VkFormat UnormToSrgbAlias(VkFormat fmt) {
    if (fmt == VK_FORMAT_R8G8B8A8_UNORM) return VK_FORMAT_R8G8B8A8_SRGB;
    if (fmt == VK_FORMAT_B8G8R8A8_UNORM) return VK_FORMAT_B8G8R8A8_SRGB;
    return VK_FORMAT_UNDEFINED;
}

inline bool RtVkFormatSupportsStorage(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R8G8B8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_SRGB:
    case VK_FORMAT_B8G8R8A8_UNORM:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
    case VK_FORMAT_A1R5G5B5_UNORM_PACK16:
    case VK_FORMAT_A2R10G10B10_UNORM_PACK32:
        return false;
    default:
        return true;
    }
}

inline bool IsIntegerVkFormat(VkFormat fmt) {
    switch (fmt) {
    case VK_FORMAT_R32G32B32A32_SINT: case VK_FORMAT_R32G32B32A32_UINT:
    case VK_FORMAT_R16G16B16A16_SINT: case VK_FORMAT_R16G16B16A16_UINT:
    case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_UINT:
    case VK_FORMAT_A2B10G10R10_UINT_PACK32:
    case VK_FORMAT_R8G8B8A8_SINT: case VK_FORMAT_R8G8B8A8_UINT:
    case VK_FORMAT_R16G16_SINT: case VK_FORMAT_R16G16_UINT:
    case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_UINT:
    case VK_FORMAT_R8G8_SINT: case VK_FORMAT_R8G8_UINT:
    case VK_FORMAT_R16_SINT: case VK_FORMAT_R16_UINT:
    case VK_FORMAT_R8_SINT: case VK_FORMAT_R8_UINT:
        return true;
    default:
        return false;
    }
}

// Tegra TIC word 0 bits 19..30: four 3-bit SwizzleSource fields (x, y, z, w).
// 0=Zero, 2=R, 3=G, 4=B, 5=A, 6=OneInt, 7=OneFloat.
// Extract the Tegra TIC component data type (1=SNORM, 2=UNORM, 3=SINT, 4=UINT, 5=FLOAT)
// of the channel actually selected by the TIC swizzle (x_source, else first color channel,
// else R). Crucial for mixed depth/stencil TIC formats (e.g. G24R8/S8Z24/X8Z24 where R=S8_UINT
// and G=Z24_UNORM, or Z24S8/Z32_X24S8 where R=depth and G=S8_UINT).
inline uint32_t TicSampledCompType(uint32_t tic0) {
    for (uint32_t ch = 0u; ch < 4u; ++ch) {
        const uint32_t src = (tic0 >> (19u + ch * 3u)) & 7u;
        if (src >= 2u && src <= 5u) {
            return (tic0 >> (7u + (src - 2u) * 3u)) & 7u;
        }
    }
    return (tic0 >> 7u) & 7u;
}

inline uint32_t NormalizeTicSwizzleForFormat(uint32_t swizzle_bits, VkFormat view_fmt,
                                             bool is_depth, uint32_t tic_fmt = 0u,
                                             bool is_stencil_aspect = false) {
    uint32_t s[4] = {
        swizzle_bits & 7u,
        (swizzle_bits >> 3) & 7u,
        (swizzle_bits >> 6) & 7u,
        (swizzle_bits >> 9) & 7u,
    };
    const bool swap_rb = (view_fmt == VK_FORMAT_B8G8R8A8_UNORM ||
                          view_fmt == VK_FORMAT_B8G8R8A8_SRGB ||
                          view_fmt == VK_FORMAT_A2R10G10B10_UNORM_PACK32 ||
                          view_fmt == VK_FORMAT_A1R5G5B5_UNORM_PACK16 ||
                          view_fmt == VK_FORMAT_R5G6B5_UNORM_PACK16);
    if (swap_rb) {
        for (uint32_t& c : s) {
            if (c == 2u) c = 4u;
            else if (c == 4u) c = 2u;
        }
    }
    if (is_depth && (s[0] == 3u || tic_fmt == 0x0Eu || tic_fmt == 0x28u || tic_fmt == 0x2Au || tic_fmt == 0x2Bu || is_stencil_aspect)) {
        // Depth/stencil views in Vulkan always expose the selected aspect in channel R,
        // while Tegra places the second component (Z24 in G24R8/X8Z24/S8Z24, or S8 in
        // Z24S8/Z32_X24S8) in channel G.
        for (uint32_t& c : s) {
            if (c == 3u) c = 2u;
        }
    }
    // Canonicalize OneInt (6) -> OneFloat (7) so equivalent swizzles share one view.
    for (uint32_t& c : s) {
        if (c == 6u) c = 7u;
    }
    return s[0] | (s[1] << 3) | (s[2] << 6) | (s[3] << 9);
}

inline bool IsDefaultTicSwizzle(uint32_t norm_swizzle, VkFormat view_fmt, bool is_depth) {
    const uint32_t x = norm_swizzle & 7u;
    const uint32_t y = (norm_swizzle >> 3) & 7u;
    const uint32_t z = (norm_swizzle >> 6) & 7u;
    const uint32_t w = (norm_swizzle >> 9) & 7u;
    if (x != 2u) return false;
    if (is_depth) {
        return (y == 0u || y == 3u) && (z == 0u || z == 4u) && (w == 5u || w == 7u);
    }
    switch (view_fmt) {
    case VK_FORMAT_R8_UNORM: case VK_FORMAT_R8_SNORM: case VK_FORMAT_R8_UINT: case VK_FORMAT_R8_SINT:
    case VK_FORMAT_R16_UNORM: case VK_FORMAT_R16_SNORM: case VK_FORMAT_R16_UINT: case VK_FORMAT_R16_SINT:
    case VK_FORMAT_R16_SFLOAT:
    case VK_FORMAT_R32_UINT: case VK_FORMAT_R32_SINT: case VK_FORMAT_R32_SFLOAT:
        return (y == 0u || y == 3u) && (z == 0u || z == 4u) && (w == 5u || w == 7u);
    case VK_FORMAT_R8G8_UNORM: case VK_FORMAT_R8G8_SNORM: case VK_FORMAT_R8G8_UINT: case VK_FORMAT_R8G8_SINT:
    case VK_FORMAT_R16G16_UNORM: case VK_FORMAT_R16G16_SNORM: case VK_FORMAT_R16G16_UINT: case VK_FORMAT_R16G16_SINT:
    case VK_FORMAT_R16G16_SFLOAT:
    case VK_FORMAT_R32G32_UINT: case VK_FORMAT_R32G32_SINT: case VK_FORMAT_R32G32_SFLOAT:
        return y == 3u && (z == 0u || z == 4u) && (w == 5u || w == 7u);
    case VK_FORMAT_B10G11R11_UFLOAT_PACK32:
    case VK_FORMAT_E5B9G9R9_UFLOAT_PACK32:
    case VK_FORMAT_R5G6B5_UNORM_PACK16:
        return y == 3u && z == 4u && (w == 5u || w == 7u);
    default:
        return y == 3u && z == 4u && w == 5u;
    }
}

inline VkComponentSwizzle MapTicSwizzleComponent(uint32_t s) {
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
}

inline VkComponentMapping MapTicSwizzle(uint32_t norm_swizzle) {
    VkComponentMapping cm{};
    cm.r = MapTicSwizzleComponent(norm_swizzle);
    cm.g = MapTicSwizzleComponent(norm_swizzle >> 3);
    cm.b = MapTicSwizzleComponent(norm_swizzle >> 6);
    cm.a = MapTicSwizzleComponent(norm_swizzle >> 9);
    return cm;
}

// Maxwell3D ComparisonOp (D3D 1..8 or GL 0x200..0x207) -> VkCompareOp (0..7)
inline uint32_t PackCompareOp(uint32_t op, uint32_t def = 3u) {
    if (op >= 0x200u && op <= 0x207u) return op - 0x200u;
    if (op >= 1u && op <= 8u) return op - 1u;
    return def;
}

// Maxwell3D StencilOp (D3D 1..8 or GL 0/0x1E00..) -> VkStencilOp (0..7)
inline uint32_t PackStencilOp(uint32_t op) {
    if (__builtin_expect(op == 0x1E00u || op == 1u, 1)) return VK_STENCIL_OP_KEEP;
    if (op - 0x1E00u <= 3u) {
        static constexpr uint8_t kGl[4] = {
            VK_STENCIL_OP_KEEP, VK_STENCIL_OP_REPLACE,
            VK_STENCIL_OP_INCREMENT_AND_CLAMP, VK_STENCIL_OP_DECREMENT_AND_CLAMP};
        return kGl[op - 0x1E00u];
    }
    if (op - 1u < 8u) return op - 1u;
    if (op == 0u) return VK_STENCIL_OP_ZERO;
    if (op == 0x8507u) return VK_STENCIL_OP_INCREMENT_AND_WRAP;
    if (op == 0x8508u) return VK_STENCIL_OP_DECREMENT_AND_WRAP;
    if (op == 0x150Au) return VK_STENCIL_OP_INVERT;
    return VK_STENCIL_OP_KEEP;
}

// Maxwell3D Blend::Factor (D3D 0x1..0x13 or GL 0x4000..0xC903) -> VkBlendFactor (0..18)
inline uint32_t PackBlendFactor(uint32_t f, uint32_t def) {
    switch (f) {
    case 0x01u: case 0x4000u: return VK_BLEND_FACTOR_ZERO;
    case 0x02u: case 0x4001u: return VK_BLEND_FACTOR_ONE;
    case 0x03u: case 0x4300u: return VK_BLEND_FACTOR_SRC_COLOR;
    case 0x04u: case 0x4301u: return VK_BLEND_FACTOR_ONE_MINUS_SRC_COLOR;
    case 0x09u: case 0x4306u: return VK_BLEND_FACTOR_DST_COLOR;
    case 0x0Au: case 0x4307u: return VK_BLEND_FACTOR_ONE_MINUS_DST_COLOR;
    case 0x05u: case 0x4302u: return VK_BLEND_FACTOR_SRC_ALPHA;
    case 0x06u: case 0x4303u: return VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
    case 0x07u: case 0x4304u: return VK_BLEND_FACTOR_DST_ALPHA;
    case 0x08u: case 0x4305u: return VK_BLEND_FACTOR_ONE_MINUS_DST_ALPHA;
    case 0x0Eu: case 0xC001u: return VK_BLEND_FACTOR_CONSTANT_COLOR;
    case 0x0Fu: case 0xC002u: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_COLOR;
    case 0x0Cu: case 0xC003u: return VK_BLEND_FACTOR_CONSTANT_ALPHA;
    case 0x0Du: case 0xC004u: return VK_BLEND_FACTOR_ONE_MINUS_CONSTANT_ALPHA;
    case 0x0Bu: case 0x4308u: return VK_BLEND_FACTOR_SRC_ALPHA_SATURATE;
    case 0x10u: case 0xC900u: return VK_BLEND_FACTOR_SRC1_COLOR;
    case 0x11u: case 0xC901u: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_COLOR;
    case 0x12u: case 0xC902u: return VK_BLEND_FACTOR_SRC1_ALPHA;
    case 0x13u: case 0xC903u: return VK_BLEND_FACTOR_ONE_MINUS_SRC1_ALPHA;
    default: return def;
    }
}

// Maxwell3D Blend::Equation (D3D 1..5 or GL 0x8006..0x800B) -> VkBlendOp (0..4)
inline uint32_t PackBlendOp(uint32_t op) {
    switch (op) {
    case 2u: case 0x800Au: return VK_BLEND_OP_SUBTRACT;
    case 3u: case 0x800Bu: return VK_BLEND_OP_REVERSE_SUBTRACT;
    case 4u: case 0x8007u: return VK_BLEND_OP_MIN;
    case 5u: case 0x8008u: return VK_BLEND_OP_MAX;
    default: return VK_BLEND_OP_ADD;
    }
}

// Compact 32-bit packed per-RT blend descriptor:
// bit 0: enable
// bits 1..5: srcColor (5b), 6..10: dstColor (5b), 11..13: colorOp (3b)
// bits 14..18: srcAlpha (5b), 19..23: dstAlpha (5b), 24..26: alphaOp (3b)
inline uint32_t PackRtBlend(bool enable, uint32_t sep_alpha,
                            uint32_t color_op, uint32_t color_src, uint32_t color_dst,
                            uint32_t alpha_op, uint32_t alpha_src, uint32_t alpha_dst) {
    if (!enable) return 0u;
    const uint32_t cop = PackBlendOp(color_op) & 7u;
    const uint32_t sc = PackBlendFactor(color_src, VK_BLEND_FACTOR_SRC_ALPHA) & 0x1Fu;
    const uint32_t dc = PackBlendFactor(color_dst, VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA) & 0x1Fu;
    // Maxwell3D / NVN initializes separate_alpha=1 at context creation and frequently updates
    // IBLEND(r) starting at color_op (+4) without touching separate_alpha (+0), or leaves
    // separate_alpha=0 while writing explicit alpha_op/src/dst. Match Lichii's
    // fixed_pipeline_state.cpp / vk_rasterizer.cpp by honoring explicit alpha factors directly.
    const bool use_alpha = (sep_alpha != 0u) || (alpha_op != 0u) || (alpha_src != 0u) || (alpha_dst != 0u);
    const uint32_t aop = use_alpha ? (PackBlendOp(alpha_op) & 7u) : cop;
    const uint32_t sa = use_alpha ? (PackBlendFactor(alpha_src, VK_BLEND_FACTOR_ONE) & 0x1Fu) : sc;
    const uint32_t da = use_alpha ? (PackBlendFactor(alpha_dst, VK_BLEND_FACTOR_ZERO) & 0x1Fu) : dc;
    return 1u | (sc << 1) | (dc << 6) | (cop << 11) | (sa << 14) | (da << 19) | (aop << 24);
}

inline void UnpackRtBlend(uint32_t packed, VkPipelineColorBlendAttachmentState& out) {
    out.blendEnable = (packed & 1u) ? VK_TRUE : VK_FALSE;
    if (out.blendEnable) {
        out.srcColorBlendFactor = static_cast<VkBlendFactor>((packed >> 1) & 0x1Fu);
        out.dstColorBlendFactor = static_cast<VkBlendFactor>((packed >> 6) & 0x1Fu);
        out.colorBlendOp = static_cast<VkBlendOp>((packed >> 11) & 7u);
        out.srcAlphaBlendFactor = static_cast<VkBlendFactor>((packed >> 14) & 0x1Fu);
        out.dstAlphaBlendFactor = static_cast<VkBlendFactor>((packed >> 19) & 0x1Fu);
        out.alphaBlendOp = static_cast<VkBlendOp>((packed >> 24) & 7u);
    } else {
        out.srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        out.dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        out.colorBlendOp = VK_BLEND_OP_ADD;
        out.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        out.dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        out.alphaBlendOp = VK_BLEND_OP_ADD;
    }
}

// Compact 32-bit packed stencil + extra rasterizer pipeline state:
// bit 0: stencil_enable
// bits 1..12:  front {fail:3, zfail:3, zpass:3, func:3}
// bits 13..24: back  {fail:3, zfail:3, zpass:3, func:3}
// bit 25: depth_clamp_enable
// bit 26: alpha_to_coverage_enable
inline uint32_t PackStencilAndExtraState(bool stencil_enable, bool two_sided,
                                         const uint32_t front_op[4], const uint32_t back_op[4],
                                         bool depth_clamp_enable, bool alpha_to_coverage) {
    uint32_t v = 0u;
    if (stencil_enable) {
        const uint32_t ff = PackStencilOp(front_op[0]) & 7u;
        const uint32_t fzf = PackStencilOp(front_op[1]) & 7u;
        const uint32_t fzp = PackStencilOp(front_op[2]) & 7u;
        const uint32_t ffn = PackCompareOp(front_op[3], VK_COMPARE_OP_ALWAYS) & 7u;
        const uint32_t front12 = ff | (fzf << 3) | (fzp << 6) | (ffn << 9);
        uint32_t back12 = front12;
        if (two_sided) {
            const uint32_t bf = PackStencilOp(back_op[0]) & 7u;
            const uint32_t bzf = PackStencilOp(back_op[1]) & 7u;
            const uint32_t bzp = PackStencilOp(back_op[2]) & 7u;
            const uint32_t bfn = PackCompareOp(back_op[3], VK_COMPARE_OP_ALWAYS) & 7u;
            back12 = bf | (bzf << 3) | (bzp << 6) | (bfn << 9);
        }
        v |= 1u | (front12 << 1) | (back12 << 13);
    }
    if (depth_clamp_enable) v |= (1u << 25);
    if (alpha_to_coverage) v |= (1u << 26);
    return v;
}

inline void UnpackStencilState(uint32_t packed, VkPipelineDepthStencilStateCreateInfo& ds) {
    ds.stencilTestEnable = (packed & 1u) ? VK_TRUE : VK_FALSE;
    if (ds.stencilTestEnable) {
        const uint32_t f = (packed >> 1) & 0xFFFu;
        const uint32_t b = (packed >> 13) & 0xFFFu;
        ds.front.failOp = static_cast<VkStencilOp>(f & 7u);
        ds.front.depthFailOp = static_cast<VkStencilOp>((f >> 3) & 7u);
        ds.front.passOp = static_cast<VkStencilOp>((f >> 6) & 7u);
        ds.front.compareOp = static_cast<VkCompareOp>((f >> 9) & 7u);
        ds.front.compareMask = 0xFFu;
        ds.front.writeMask = 0xFFu;
        ds.front.reference = 0u;
        ds.back.failOp = static_cast<VkStencilOp>(b & 7u);
        ds.back.depthFailOp = static_cast<VkStencilOp>((b >> 3) & 7u);
        ds.back.passOp = static_cast<VkStencilOp>((b >> 6) & 7u);
        ds.back.compareOp = static_cast<VkCompareOp>((b >> 9) & 7u);
        ds.back.compareMask = 0xFFu;
        ds.back.writeMask = 0xFFu;
        ds.back.reference = 0u;
    }
}

// Maxwell3D polygon offset class by primitive topology (0=point, 1=line, 2=polygon)
inline uint32_t PolygonOffsetClassForTopology(uint32_t topology) {
    switch (topology) {
    case 0u: return 0u; // Points
    case 1u: case 2u: case 3u: case 10u: case 11u: return 1u; // Lines
    default: return 2u; // Triangles / Quads / Polygons / Patches
    }
}

// Exact Lichii TSCEntry helpers (8 x u32 = 32 bytes)
inline float TscMinLod(const uint32_t tsc[8]) {
    return static_cast<float>(tsc[2] & 0xFFFu) / 256.0f;
}

inline float TscMaxLod(const uint32_t tsc[8]) {
    return static_cast<float>((tsc[2] >> 12) & 0xFFFu) / 256.0f;
}

inline float TscLodBias(const uint32_t tsc[8]) {
    const uint32_t raw = (tsc[1] >> 12) & 0x1FFFu;
    constexpr uint32_t kSignBit = 1u << 12;
    const int32_t s = static_cast<int32_t>((raw ^ kSignBit) - kSignBit);
    return static_cast<float>(s) / 256.0f;
}

inline VkSamplerAddressMode TscWrapMode(uint32_t wrap_raw, bool linear_filter) {
    switch (wrap_raw & 7u) {
    case 0u: return VK_SAMPLER_ADDRESS_MODE_REPEAT;
    case 1u: return VK_SAMPLER_ADDRESS_MODE_MIRRORED_REPEAT;
    case 2u: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case 3u: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    case 4u: return linear_filter ? VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER : VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    case 5u:
    case 6u:
    case 7u: return VK_SAMPLER_ADDRESS_MODE_MIRROR_CLAMP_TO_EDGE;
    default: return VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    }
}

inline VkBorderColor PickStandardBorderColor(const float c[4]) {
    const float sum_rgb = c[0] + c[1] + c[2];
    if (c[3] < 0.5f) {
        return VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    }
    if (sum_rgb > 1.5f) {
        return VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
    }
    return VK_BORDER_COLOR_FLOAT_OPAQUE_BLACK;
}

inline VkFormat DecodeMaxwellVertexFormat(uint32_t size, uint32_t type) {
    // type: 1=SNorm, 2=UNorm, 3=SInt, 4=UInt, 5=UScaled, 6=SScaled, 7=Float
    if (type == 7u) {
        switch (size) {
        case 0x01u: return VK_FORMAT_R32G32B32A32_SFLOAT;
        case 0x02u: return VK_FORMAT_R32G32B32_SFLOAT;
        case 0x03u: return VK_FORMAT_R16G16B16A16_SFLOAT;
        case 0x04u: return VK_FORMAT_R32G32_SFLOAT;
        case 0x05u: return VK_FORMAT_R16G16B16_SFLOAT;
        case 0x0Fu: return VK_FORMAT_R16G16_SFLOAT;
        case 0x12u: return VK_FORMAT_R32_SFLOAT;
        case 0x1Bu: return VK_FORMAT_R16_SFLOAT;
        case 0x31u: return VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 2u) {
        switch (size) {
        case 0x03u: return VK_FORMAT_R16G16B16A16_UNORM;
        case 0x05u: return VK_FORMAT_R16G16B16_UNORM;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_UNORM;
        case 0x0Fu: return VK_FORMAT_R16G16_UNORM;
        case 0x13u: return VK_FORMAT_R8G8B8_UNORM;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_UNORM;
        case 0x1Bu: return VK_FORMAT_R16_UNORM;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_UNORM;
        case 0x30u: return VK_FORMAT_A2B10G10R10_UNORM_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 1u) {
        switch (size) {
        case 0x03u: return VK_FORMAT_R16G16B16A16_SNORM;
        case 0x05u: return VK_FORMAT_R16G16B16_SNORM;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_SNORM;
        case 0x0Fu: return VK_FORMAT_R16G16_SNORM;
        case 0x13u: return VK_FORMAT_R8G8B8_SNORM;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_SNORM;
        case 0x1Bu: return VK_FORMAT_R16_SNORM;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_SNORM;
        case 0x30u: return VK_FORMAT_A2B10G10R10_SNORM_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 5u) {
        switch (size) {
        case 0x03u: return VK_FORMAT_R16G16B16A16_USCALED;
        case 0x05u: return VK_FORMAT_R16G16B16_USCALED;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_USCALED;
        case 0x0Fu: return VK_FORMAT_R16G16_USCALED;
        case 0x13u: return VK_FORMAT_R8G8B8_USCALED;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_USCALED;
        case 0x1Bu: return VK_FORMAT_R16_USCALED;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_USCALED;
        case 0x30u: return VK_FORMAT_A2B10G10R10_USCALED_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 6u) {
        switch (size) {
        case 0x03u: return VK_FORMAT_R16G16B16A16_SSCALED;
        case 0x05u: return VK_FORMAT_R16G16B16_SSCALED;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_SSCALED;
        case 0x0Fu: return VK_FORMAT_R16G16_SSCALED;
        case 0x13u: return VK_FORMAT_R8G8B8_SSCALED;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_SSCALED;
        case 0x1Bu: return VK_FORMAT_R16_SSCALED;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_SSCALED;
        case 0x30u: return VK_FORMAT_A2B10G10R10_SSCALED_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 4u) {
        switch (size) {
        case 0x01u: return VK_FORMAT_R32G32B32A32_UINT;
        case 0x02u: return VK_FORMAT_R32G32B32_UINT;
        case 0x03u: return VK_FORMAT_R16G16B16A16_UINT;
        case 0x04u: return VK_FORMAT_R32G32_UINT;
        case 0x05u: return VK_FORMAT_R16G16B16_UINT;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_UINT;
        case 0x0Fu: return VK_FORMAT_R16G16_UINT;
        case 0x12u: return VK_FORMAT_R32_UINT;
        case 0x13u: return VK_FORMAT_R8G8B8_UINT;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_UINT;
        case 0x1Bu: return VK_FORMAT_R16_UINT;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_UINT;
        case 0x30u: return VK_FORMAT_A2B10G10R10_UINT_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    if (type == 3u) {
        switch (size) {
        case 0x01u: return VK_FORMAT_R32G32B32A32_SINT;
        case 0x02u: return VK_FORMAT_R32G32B32_SINT;
        case 0x03u: return VK_FORMAT_R16G16B16A16_SINT;
        case 0x04u: return VK_FORMAT_R32G32_SINT;
        case 0x05u: return VK_FORMAT_R16G16B16_SINT;
        case 0x0Au:
        case 0x33u: return VK_FORMAT_R8G8B8A8_SINT;
        case 0x0Fu: return VK_FORMAT_R16G16_SINT;
        case 0x12u: return VK_FORMAT_R32_SINT;
        case 0x13u: return VK_FORMAT_R8G8B8_SINT;
        case 0x18u:
        case 0x32u: return VK_FORMAT_R8G8_SINT;
        case 0x1Bu: return VK_FORMAT_R16_SINT;
        case 0x1Du:
        case 0x34u: return VK_FORMAT_R8_SINT;
        case 0x30u: return VK_FORMAT_A2B10G10R10_SINT_PACK32;
        default: return VK_FORMAT_UNDEFINED;
        }
    }
    return VK_FORMAT_UNDEFINED;
}

inline VkPrimitiveTopology DecodeMaxwellTopology(uint32_t topo) {
    switch (topo) {
    case 0u: return VK_PRIMITIVE_TOPOLOGY_POINT_LIST;
    case 1u: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST;
    case 3u: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP;
    case 5u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP;
    case 6u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN;
    case 7u: // Quads (expanded to triangle list)
    case 8u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST; // QuadStrip (expanded to triangle list)
    case 9u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_FAN; // Polygon
    case 10u: return VK_PRIMITIVE_TOPOLOGY_LINE_LIST_WITH_ADJACENCY;
    case 11u: return VK_PRIMITIVE_TOPOLOGY_LINE_STRIP_WITH_ADJACENCY;
    case 12u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST_WITH_ADJACENCY;
    case 13u: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP_WITH_ADJACENCY;
    case 14u: return VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
    default: return VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    }
}

// Packs the SPIR-V-visible generic vertex attribute type class (Float/SInt/UInt/UScaled/SScaled)
// across all 32 Maxwell3D vertex attributes (0..15 directly in bits 0..47; 16..31 mixed in when active).
inline uint64_t PackVtxAttribTypeKey(const uint32_t* vtx_attrib_regs, uint32_t count = 32u) {
    if (vtx_attrib_regs == nullptr) return 0ull;
    uint64_t packed = 0ull;
    const uint32_t lo_n = count < 16u ? count : 16u;
    for (uint32_t a = 0; a < lo_n; ++a) {
        const uint32_t reg = vtx_attrib_regs[a];
        if (reg == 0u || (reg & 0x40u) != 0u) continue;
        const uint64_t cls = (0x04321000u >> (((reg >> 27) & 7u) * 4u)) & 7u;
        packed |= (cls << (a * 3u));
    }
    if (count > 16u) {
        uint64_t hi = 0ull;
        const uint32_t hi_n = count < 32u ? count : 32u;
        for (uint32_t a = 16u; a < hi_n; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0u || (reg & 0x40u) != 0u) continue;
            const uint64_t cls = (0x04321000u >> (((reg >> 27) & 7u) * 4u)) & 7u;
            hi |= (cls << ((a - 16u) * 3u));
        }
        if (hi != 0ull) {
            packed ^= (hi * 0x9e3779b97f4a7c15ull) ^ (hi >> 17);
        }
    }
    return packed;
}

// Minimum byte extent needed from a stride-0 vertex stream to cover every active non-constant attribute
// bound to `stream`, rounded up to 16 bytes (at least 16 bytes).
inline uint32_t ZeroStrideStreamBytes(const uint32_t* vtx_attrib_regs, uint32_t stream, uint32_t count = 32u) {
    uint32_t max_end = 16u;
    if (vtx_attrib_regs != nullptr) {
        for (uint32_t a = 0; a < count; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0u || (reg & 0x40u) != 0u) continue;
            if ((reg & 0x1Fu) == stream) {
                const uint32_t end = ((reg >> 7) & 0x3FFFu) + 16u;
                if (end > max_end) max_end = end;
            }
        }
    }
    return (max_end + 15u) & ~15u;
}

} // namespace mariachii::gpu::tegra
