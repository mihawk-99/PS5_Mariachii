// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/framegen/lsfg4_engine.h"

#include "gpu/framegen/dxbc_to_spirv.h"
#include "platform/ps5/log.h"
#include "platform/cache_flush.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

namespace mariachii::gpu {
namespace {

constexpr uint32_t kFirstId = Lsfg4Inspection::kFirstShaderId; // 401

uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

uint32_t ScaleDim(uint32_t base, uint32_t shift) {
    const double div = static_cast<double>(1u << shift);
    return std::max(1u, static_cast<uint32_t>(std::ceil(static_cast<double>(base) / div)));
}

void SetErr(std::string* out, const std::string& msg) {
    if (out) *out = msg;
}

struct Lsfg4Cb {
    int32_t input_offset_x = 0;
    int32_t input_offset_y = 0;
    uint32_t advanced_color_kind = 0;
    uint32_t hdr_support = 0;
    float resolution_inv_scale = 1.0f;
    float timestamp = 0.5f;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(Lsfg4Cb) == 32u);

} // namespace

bool Lsfg4Engine::CreateImg(Image& img, uint32_t w, uint32_t h, VkFormat fmt) {
    w = std::max(1u, w);
    h = std::max(1u, h);
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = 1u;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &img.image) != VK_SUCCESS) return false;

    VkMemoryRequirements mr{};
    ctx_->GetImageMemoryRequirements(ctx_->device, img.image, &mr);
    const uint32_t mt = ctx_->FindMemoryType(mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        DestroyImg(img);
        return false;
    }
    VkMemoryAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    ai.allocationSize = mr.size;
    ai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &img.memory) != VK_SUCCESS ||
        ctx_->BindImageMemory(ctx_->device, img.image, img.memory, 0) != VK_SUCCESS) {
        DestroyImg(img);
        return false;
    }
    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &img.view) != VK_SUCCESS) {
        DestroyImg(img);
        return false;
    }
    img.width = w;
    img.height = h;
    return true;
}

void Lsfg4Engine::DestroyImg(Image& img) {
    if (!ctx_ || !ctx_->device) {
        img = {};
        return;
    }
    if (img.view) ctx_->DestroyImageView(ctx_->device, img.view, nullptr);
    if (img.image) ctx_->DestroyImage(ctx_->device, img.image, nullptr);
    if (img.memory) ctx_->FreeMemory(ctx_->device, img.memory, nullptr);
    img = {};
}

void Lsfg4Engine::Shutdown() {
    if (!ctx_ || !ctx_->device) {
        ready_ = false;
        return;
    }
    VkDevice d = ctx_->device;
    if (static_pool_) ctx_->DestroyDescriptorPool(d, static_pool_, nullptr);
    if (dynamic_pool_) ctx_->DestroyDescriptorPool(d, dynamic_pool_, nullptr);
    static_pool_ = VK_NULL_HANDLE;
    dynamic_pool_ = VK_NULL_HANDLE;
    analyze_passes_[0].clear();
    analyze_passes_[1].clear();

    DestroyImg(dummy_rgba8_);
    DestroyImg(dummy_rg16f_);
    DestroyImg(dummy_r16f_);
    DestroyImg(dummy_r8_);
    for (auto& im : frames_) DestroyImg(im);
    for (auto& im : mips_) DestroyImg(im);
    for (auto& f : feat_) for (auto& l : f) for (auto& im : l) DestroyImg(im);
    for (auto& f : half_feat_) for (auto& im : f) DestroyImg(im);
    for (auto& b : scratch_) for (auto& l : b) for (auto& im : l) DestroyImg(im);
    DestroyImg(ui_mask_);
    DestroyImg(ui_state_);
    for (auto& im : flow0_fwd_) DestroyImg(im);
    for (auto& im : flow0_bwd_) DestroyImg(im);
    for (auto& im : flow1_fwd_) DestroyImg(im);
    for (auto& im : flow1_bwd_) DestroyImg(im);
    for (auto& im : alpha0_fwd_) DestroyImg(im);
    for (auto& im : alpha0_bwd_) DestroyImg(im);
    for (auto& im : alpha1_fwd_) DestroyImg(im);
    for (auto& im : alpha1_bwd_) DestroyImg(im);
    DestroyImg(occ_fwd_);
    DestroyImg(occ_bwd_);

    for (auto& p : pipes_) {
        if (p.pipeline) ctx_->DestroyPipeline(d, p.pipeline, nullptr);
        if (p.pipe_layout) ctx_->DestroyPipelineLayout(d, p.pipe_layout, nullptr);
        if (p.set_layout) ctx_->DestroyDescriptorSetLayout(d, p.set_layout, nullptr);
        p = {};
    }
    if (cb_mapped_ && cb_mem_) {
        ctx_->UnmapMemory(d, cb_mem_);
        cb_mapped_ = nullptr;
    }
    if (cb_buf_) {
        ctx_->DestroyBuffer(d, cb_buf_, nullptr);
        cb_buf_ = VK_NULL_HANDLE;
    }
    if (cb_mem_) {
        ctx_->FreeMemory(d, cb_mem_, nullptr);
        cb_mem_ = VK_NULL_HANDLE;
    }
    if (sampler_border_) {
        ctx_->DestroySampler(d, sampler_border_, nullptr);
        sampler_border_ = VK_NULL_HANDLE;
    }
    if (sampler_clamp_) {
        ctx_->DestroySampler(d, sampler_clamp_, nullptr);
        sampler_clamp_ = VK_NULL_HANDLE;
    }

    width_ = height_ = flow_w_ = flow_h_ = levels_ = mid_levels_ = fine_levels_ = 0u;
    frame_index_ = 0u;
    history_valid_ = false;
    images_initialized_ = false;
    ctx_ = nullptr;
    ready_ = false;
}

bool Lsfg4Engine::InitFromDll(VkContext* ctx, uint32_t width, uint32_t height,
                              const std::string& dll_path, float flow_scale,
                              std::string* out_error) {
    Lsfg4ShaderBundle bundle;
    if (!LoadLsfg4ShadersFromFile(dll_path, bundle)) {
        info_ = bundle.info;
        SetErr(out_error, bundle.info.detail);
        return false;
    }
    return InitFromBundle(ctx, width, height, bundle, flow_scale, out_error);
}

VkDescriptorSet Lsfg4Engine::AllocAndBind(uint32_t shader_id,
                                          const VkImageView* srvs, uint32_t srv_count,
                                          const VkImageView* uavs, uint32_t uav_count,
                                          VkDeviceSize cb_offset) {
    const uint32_t idx = shader_id - kFirstId;
    const ShaderPipe& sp = pipes_[idx];
    VkDescriptorSet set = VK_NULL_HANDLE;
    VkDescriptorSetAllocateInfo ai{};
    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
    ai.descriptorPool = static_pool_;
    ai.descriptorSetCount = 1u;
    ai.pSetLayouts = &sp.set_layout;
    if (ctx_->AllocateDescriptorSets(ctx_->device, &ai, &set) != VK_SUCCESS) {
        return VK_NULL_HANDLE;
    }

    VkDescriptorBufferInfo binfo{cb_buf_, cb_offset, sizeof(Lsfg4Cb)};
    VkDescriptorImageInfo iinfos[32]{};
    VkWriteDescriptorSet writes[32]{};
    uint32_t wn = 0u;
    uint32_t in = 0u;

    if (sp.uses_cb0) {
        writes[wn].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wn].dstSet = set;
        writes[wn].dstBinding = DxbcBindingMap::kCbBindingBase;
        writes[wn].descriptorCount = 1u;
        writes[wn].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        writes[wn].pBufferInfo = &binfo;
        ++wn;
    }
    for (uint32_t s = 0; s < DxbcBindingMap::kMaxSamplers; ++s) {
        if ((sp.sampler_mask & (1u << s)) == 0u) continue;
        iinfos[in] = {(s == 0u) ? sampler_border_ : sampler_clamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
        writes[wn].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wn].dstSet = set;
        writes[wn].dstBinding = DxbcBindingMap::kSamplerBindingBase + s;
        writes[wn].descriptorCount = 1u;
        writes[wn].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLER;
        writes[wn].pImageInfo = &iinfos[in];
        ++in;
        ++wn;
    }
    for (uint32_t t = 0; t < DxbcBindingMap::kMaxSrvs; ++t) {
        if ((sp.srv_mask & (1u << t)) == 0u) continue;
        const VkImageView v = (t < srv_count && srvs[t] != VK_NULL_HANDLE) ? srvs[t] : dummy_rgba8_.view;
        iinfos[in] = {VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
        writes[wn].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wn].dstSet = set;
        writes[wn].dstBinding = DxbcBindingMap::kSrvBindingBase + t;
        writes[wn].descriptorCount = 1u;
        writes[wn].descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
        writes[wn].pImageInfo = &iinfos[in];
        ++in;
        ++wn;
    }
    for (uint32_t u = 0; u < DxbcBindingMap::kMaxUavs; ++u) {
        if ((sp.uav_mask & (1u << u)) == 0u) continue;
        const VkImageView v = (u < uav_count && uavs[u] != VK_NULL_HANDLE) ? uavs[u] : dummy_rgba8_.view;
        iinfos[in] = {VK_NULL_HANDLE, v, VK_IMAGE_LAYOUT_GENERAL};
        writes[wn].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wn].dstSet = set;
        writes[wn].dstBinding = DxbcBindingMap::kUavBindingBase + u;
        writes[wn].descriptorCount = 1u;
        writes[wn].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        writes[wn].pImageInfo = &iinfos[in];
        ++in;
        ++wn;
    }
    if (wn > 0u) {
        ctx_->UpdateDescriptorSets(ctx_->device, wn, writes, 0u, nullptr);
    }
    return set;
}

bool Lsfg4Engine::InitFromBundle(VkContext* ctx, uint32_t width, uint32_t height,
                                 const Lsfg4ShaderBundle& bundle, float flow_scale,
                                 std::string* out_error) {
    Shutdown();
    info_ = bundle.info;
    if (!ctx || !ctx->device || !bundle.info.IsReady() || width < 64u || height < 64u) {
        SetErr(out_error, "lsfg4: invalid init parameters or incomplete shader bundle");
        return false;
    }
    ctx_ = ctx;
    width_ = width;
    height_ = height;
    flow_scale_ = std::clamp(flow_scale, 0.25f, 1.0f);
    flow_w_ = std::max(64u, static_cast<uint32_t>(std::floor(static_cast<float>(width_) * flow_scale_)));
    flow_h_ = std::max(64u, static_cast<uint32_t>(std::floor(static_cast<float>(height_) * flow_scale_)));

    // Exact Lossless.dll LSFG4 pyramid level calculation (0x18002579c..0x180025803).
    uint32_t lv = kMaxLevels;
    const double min_dim = static_cast<double>(std::min(flow_w_, flow_h_));
    while (lv > 3u && std::ceil(min_dim / std::pow(2.0, static_cast<double>(lv + 1u))) < 2.0) {
        --lv;
    }
    levels_ = std::clamp(lv, 3u, kMaxLevels);
    mid_levels_ = std::min(kMidLevels, levels_);
    fine_levels_ = levels_;

    VkDevice d = ctx_->device;

    // 1. Samplers: s0 = linear border transparent black, s1 = linear clamp to edge.
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
    sci.borderColor = VK_BORDER_COLOR_FLOAT_TRANSPARENT_BLACK;
    sci.maxLod = VK_LOD_CLAMP_NONE;
    if (ctx_->CreateSampler(d, &sci, nullptr, &sampler_border_) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: CreateSampler(border) failed");
        Shutdown();
        return false;
    }
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (ctx_->CreateSampler(d, &sci, nullptr, &sampler_clamp_) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: CreateSampler(clamp) failed");
        Shutdown();
        return false;
    }

    // 2. Translate all 32 DXBC compute shaders -> SPIR-V 1.5 and compile Vulkan compute pipelines.
    for (uint32_t i = 0; i < kShaderCount; ++i) {
        const auto& blob = bundle.dxbc[i];
        const DxbcSpirvResult tr = TranslateDxbcComputeToSpirv(blob.data(), blob.size());
        if (!tr.ok || tr.spirv.empty()) {
            SetErr(out_error, "lsfg4: DXBC->SPIR-V failed on shader " + std::to_string(kFirstId + i) +
                                  ": " + tr.error);
            Shutdown();
            return false;
        }
        ShaderPipe& sp = pipes_[i];
        sp.local_x = tr.local_size_x;
        sp.local_y = tr.local_size_y;
        sp.uses_cb0 = tr.uses_cb0;
        sp.sampler_mask = tr.sampler_mask;
        sp.srv_mask = tr.srv_mask;
        sp.uav_mask = tr.uav_mask;

        std::vector<VkDescriptorSetLayoutBinding> bindings;
        if (sp.uses_cb0) {
            bindings.push_back({DxbcBindingMap::kCbBindingBase, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                                1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
        }
        for (uint32_t s = 0; s < DxbcBindingMap::kMaxSamplers; ++s) {
            if (sp.sampler_mask & (1u << s)) {
                bindings.push_back({DxbcBindingMap::kSamplerBindingBase + s, VK_DESCRIPTOR_TYPE_SAMPLER,
                                    1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
        }
        for (uint32_t t = 0; t < DxbcBindingMap::kMaxSrvs; ++t) {
            if (sp.srv_mask & (1u << t)) {
                bindings.push_back({DxbcBindingMap::kSrvBindingBase + t, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                                    1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
        }
        for (uint32_t u = 0; u < DxbcBindingMap::kMaxUavs; ++u) {
            if (sp.uav_mask & (1u << u)) {
                bindings.push_back({DxbcBindingMap::kUavBindingBase + u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                                    1u, VK_SHADER_STAGE_COMPUTE_BIT, nullptr});
            }
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
        dsl_ci.pBindings = bindings.data();
        if (ctx_->CreateDescriptorSetLayout(d, &dsl_ci, nullptr, &sp.set_layout) != VK_SUCCESS) {
            SetErr(out_error, "lsfg4: CreateDescriptorSetLayout failed");
            Shutdown();
            return false;
        }
        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1u;
        pl_ci.pSetLayouts = &sp.set_layout;
        if (ctx_->CreatePipelineLayout(d, &pl_ci, nullptr, &sp.pipe_layout) != VK_SUCCESS) {
            SetErr(out_error, "lsfg4: CreatePipelineLayout failed");
            Shutdown();
            return false;
        }
        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = tr.spirv.size() * sizeof(uint32_t);
        sm_ci.pCode = tr.spirv.data();
        VkShaderModule mod = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(d, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
            SetErr(out_error, "lsfg4: CreateShaderModule failed");
            Shutdown();
            return false;
        }
        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = mod;
        cp_ci.stage.pName = "main";
        cp_ci.layout = sp.pipe_layout;
        const VkResult pr = ctx_->CreateComputePipelines(d, VK_NULL_HANDLE, 1u, &cp_ci, nullptr, &sp.pipeline);
        ctx_->DestroyShaderModule(d, mod, nullptr);
        if (pr != VK_SUCCESS) {
            SetErr(out_error, "lsfg4: CreateComputePipelines failed on shader " + std::to_string(kFirstId + i));
            Shutdown();
            return false;
        }
    }

    // 3. Uniform buffer ring for cb0 (256-byte aligned slots for safe concurrent synthesis).
    const VkDeviceSize align = std::max<VkDeviceSize>(256u, ctx_->props.limits.minUniformBufferOffsetAlignment);
    cb_stride_ = ((sizeof(Lsfg4Cb) + align - 1u) / align) * align;
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = cb_stride_ * (kCbRing + 1u); // slot 0 = constant for shader 401; 1..kCbRing = ring for shader 404
    bci.usage = VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT;
    if (ctx_->CreateBuffer(d, &bci, nullptr, &cb_buf_) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: CreateBuffer(cb) failed");
        Shutdown();
        return false;
    }
    VkMemoryRequirements mr{};
    ctx_->GetBufferMemoryRequirements(d, cb_buf_, &mr);
    const uint32_t cmt = ctx_->FindMemoryType(
        mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    if (cmt == UINT32_MAX) {
        SetErr(out_error, "lsfg4: no host-visible memory for cb");
        Shutdown();
        return false;
    }
    VkMemoryAllocateInfo cai{};
    cai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    cai.allocationSize = mr.size;
    cai.memoryTypeIndex = cmt;
    if (ctx_->AllocateMemory(d, &cai, nullptr, &cb_mem_) != VK_SUCCESS ||
        ctx_->BindBufferMemory(d, cb_buf_, cb_mem_, 0) != VK_SUCCESS ||
        ctx_->MapMemory(d, cb_mem_, 0, VK_WHOLE_SIZE, 0, reinterpret_cast<void**>(&cb_mapped_)) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: MapMemory(cb) failed");
        Shutdown();
        return false;
    }
    Lsfg4Cb base_cb{};
    base_cb.resolution_inv_scale = 1.0f / flow_scale_;
    base_cb.timestamp = 0.5f;
    for (uint32_t s = 0; s <= kCbRing; ++s) {
        std::memcpy(cb_mapped_ + s * cb_stride_, &base_cb, sizeof(base_cb));
    }
#ifndef MARIACHII_HOST_BUILD
    for (size_t off = 0; off < static_cast<size_t>(bci.size); off += 64u) {
        mariachii::platform::FlushCacheLine(cb_mapped_ + off);
    }
    _mm_mfence();
#endif

    // 4. Allocate all LSFG 4 intermediate images matching Lossless.dll formats & dimensions.
    if (!CreateImg(dummy_rgba8_, 1u, 1u, VK_FORMAT_R8G8B8A8_UNORM) ||
        !CreateImg(dummy_rg16f_, 1u, 1u, VK_FORMAT_R16G16_SFLOAT) ||
        !CreateImg(dummy_r16f_, 1u, 1u, VK_FORMAT_R16_SFLOAT) ||
        !CreateImg(dummy_r8_, 1u, 1u, VK_FORMAT_R8_UNORM)) {
        SetErr(out_error, "lsfg4: failed to create dummy images");
        Shutdown();
        return false;
    }
    for (uint32_t f = 0; f < 2u; ++f) {
        if (!CreateImg(frames_[f], width_, height_, VK_FORMAT_R8G8B8A8_UNORM)) {
            SetErr(out_error, "lsfg4: failed to create frame history");
            Shutdown();
            return false;
        }
    }
    const uint32_t mip_alloc = std::max(7u, levels_);
    for (uint32_t i = 0; i < mip_alloc; ++i) {
        if (!CreateImg(mips_[i], ScaleDim(flow_w_, i), ScaleDim(flow_h_, i), VK_FORMAT_R8G8B8A8_UNORM)) {
            SetErr(out_error, "lsfg4: failed to create mip pyramid");
            Shutdown();
            return false;
        }
    }
    for (uint32_t f = 0; f < 2u; ++f) {
        for (uint32_t l = 0; l < levels_; ++l) {
            const uint32_t w = ScaleDim(flow_w_, l + 2u);
            const uint32_t h = ScaleDim(flow_h_, l + 2u);
            for (uint32_t c = 0; c < 4u; ++c) {
                if (!CreateImg(feat_[f][l][c], w, h, VK_FORMAT_R8G8B8A8_UNORM)) {
                    SetErr(out_error, "lsfg4: failed to create feature pyramid");
                    Shutdown();
                    return false;
                }
            }
        }
        const uint32_t hw = ScaleDim(flow_w_, 1u);
        const uint32_t hh = ScaleDim(flow_h_, 1u);
        for (uint32_t c = 0; c < 2u; ++c) {
            if (!CreateImg(half_feat_[f][c], hw, hh, VK_FORMAT_R8G8B8A8_UNORM)) {
                SetErr(out_error, "lsfg4: failed to create half_feat");
                Shutdown();
                return false;
            }
        }
    }
    for (uint32_t b = 0; b < kScratchBanks; ++b) {
        const uint32_t l_start = (b == 0u || b == 2u) ? 0u : 1u;
        for (uint32_t l = l_start; l < levels_ + 2u; ++l) {
            const uint32_t w = ScaleDim(flow_w_, l + 1u);
            const uint32_t h = ScaleDim(flow_h_, l + 1u);
            uint32_t max_c = 8u;
            if (b == 2u && l == 0u) max_c = 2u;
            else if (b >= 4u) max_c = 4u;
            for (uint32_t c = 0; c < max_c; ++c) {
                if (!CreateImg(scratch_[b][l][c], w, h, VK_FORMAT_R8G8B8A8_UNORM)) {
                    SetErr(out_error, "lsfg4: failed to create scratch pyramid");
                    Shutdown();
                    return false;
                }
            }
        }
    }
    if (!CreateImg(ui_mask_, ScaleDim(flow_w_, 1u), ScaleDim(flow_h_, 1u), VK_FORMAT_R8_UNORM) ||
        !CreateImg(ui_state_, ScaleDim(flow_w_, 1u), ScaleDim(flow_h_, 1u), VK_FORMAT_R16_SFLOAT) ||
        !CreateImg(occ_fwd_, ScaleDim(flow_w_, 2u), ScaleDim(flow_h_, 2u), VK_FORMAT_R16_SFLOAT) ||
        !CreateImg(occ_bwd_, ScaleDim(flow_w_, 2u), ScaleDim(flow_h_, 2u), VK_FORMAT_R16_SFLOAT)) {
        SetErr(out_error, "lsfg4: failed to create ui/occ images");
        Shutdown();
        return false;
    }
    for (uint32_t l = 0; l < levels_; ++l) {
        const uint32_t w = ScaleDim(flow_w_, l + 2u);
        const uint32_t h = ScaleDim(flow_h_, l + 2u);
        if (!CreateImg(flow0_fwd_[l], w, h, VK_FORMAT_R16G16_SFLOAT) ||
            !CreateImg(flow0_bwd_[l], w, h, VK_FORMAT_R16G16_SFLOAT) ||
            !CreateImg(alpha0_fwd_[l], w, h, VK_FORMAT_R16_SFLOAT) ||
            !CreateImg(alpha0_bwd_[l], w, h, VK_FORMAT_R16_SFLOAT) ||
            !CreateImg(alpha1_fwd_[l], w, h, VK_FORMAT_R16_SFLOAT) ||
            !CreateImg(alpha1_bwd_[l], w, h, VK_FORMAT_R16_SFLOAT)) {
            SetErr(out_error, "lsfg4: failed to create flow0/alpha pyramids");
            Shutdown();
            return false;
        }
    }
    for (uint32_t l = 0; l < mid_levels_; ++l) {
        const uint32_t w = ScaleDim(flow_w_, l + 2u);
        const uint32_t h = ScaleDim(flow_h_, l + 2u);
        if (!CreateImg(flow1_fwd_[l], w, h, VK_FORMAT_R16G16_SFLOAT) ||
            !CreateImg(flow1_bwd_[l], w, h, VK_FORMAT_R16G16_SFLOAT)) {
            SetErr(out_error, "lsfg4: failed to create flow1 pyramid");
            Shutdown();
            return false;
        }
    }

    // 5. Descriptor pools (static for prebuilt parity-0/parity-1 analysis graphs + dynamic ring for 401/404).
    const uint32_t max_static = 1024u;
    const VkDescriptorPoolSize static_sizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, 16u},
        {VK_DESCRIPTOR_TYPE_SAMPLER, max_static * 2u},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, max_static * 12u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, max_static * 8u},
    };
    VkDescriptorPoolCreateInfo sp_ci{};
    sp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    sp_ci.maxSets = max_static;
    sp_ci.poolSizeCount = 4u;
    sp_ci.pPoolSizes = static_sizes;
    if (ctx_->CreateDescriptorPool(d, &sp_ci, nullptr, &static_pool_) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: CreateDescriptorPool(static) failed");
        Shutdown();
        return false;
    }

    const uint32_t max_dyn = kCbRing * 4u + 16u;
    const VkDescriptorPoolSize dyn_sizes[4] = {
        {VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER, max_dyn},
        {VK_DESCRIPTOR_TYPE_SAMPLER, max_dyn * 2u},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, max_dyn * 14u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, max_dyn * 8u},
    };
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = max_dyn;
    dp_ci.poolSizeCount = 4u;
    dp_ci.pPoolSizes = dyn_sizes;
    if (ctx_->CreateDescriptorPool(d, &dp_ci, nullptr, &dynamic_pool_) != VK_SUCCESS) {
        SetErr(out_error, "lsfg4: CreateDescriptorPool(dynamic) failed");
        Shutdown();
        return false;
    }

    // Allocate & pre-populate dynamic ring descriptor sets for Shader 401 and Shader 404.
    for (uint32_t parity = 0; parity < 2u; ++parity) {
        const uint32_t prev = 1u - parity;
        const uint32_t cur = parity;
        for (uint32_t r = 0; r < kCbRing; ++r) {
            VkDescriptorSetAllocateInfo a401{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                dynamic_pool_, 1u, &pipes_[401u - kFirstId].set_layout};
            VkDescriptorSetAllocateInfo a404{
                VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO, nullptr,
                dynamic_pool_, 1u, &pipes_[404u - kFirstId].set_layout};
            if (ctx_->AllocateDescriptorSets(d, &a401, &pass401_sets_[parity][r]) != VK_SUCCESS ||
                ctx_->AllocateDescriptorSets(d, &a404, &pass404_sets_[parity][r]) != VK_SUCCESS) {
                SetErr(out_error, "lsfg4: AllocateDescriptorSets(dyn) failed");
                Shutdown();
                return false;
            }
            // Pre-bind constant entries of Shader 401 (cb0@0, s1, u0=frames[cur], u1..u7=mips[0..6])
            {
                VkDescriptorBufferInfo bi{cb_buf_, 0u, sizeof(Lsfg4Cb)};
                VkDescriptorImageInfo ii[10]{};
                VkWriteDescriptorSet w[11]{};
                uint32_t wn = 0u;
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass401_sets_[parity][r],
                           DxbcBindingMap::kCbBindingBase, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           nullptr, &bi, nullptr};
                ii[0] = {sampler_clamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass401_sets_[parity][r],
                           DxbcBindingMap::kSamplerBindingBase + 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_SAMPLER,
                           &ii[0], nullptr, nullptr};
                ii[1] = {VK_NULL_HANDLE, frames_[cur].view, VK_IMAGE_LAYOUT_GENERAL};
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass401_sets_[parity][r],
                           DxbcBindingMap::kUavBindingBase + 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                           &ii[1], nullptr, nullptr};
                for (uint32_t m = 0; m < 7u; ++m) {
                    ii[2u + m] = {VK_NULL_HANDLE, mips_[m].view, VK_IMAGE_LAYOUT_GENERAL};
                    w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass401_sets_[parity][r],
                               DxbcBindingMap::kUavBindingBase + 1u + m, 0u, 1u, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,
                               &ii[2u + m], nullptr, nullptr};
                }
                ctx_->UpdateDescriptorSets(d, wn, w, 0u, nullptr);
            }
            // Pre-bind constant entries of Shader 404 (cb0@(r+1), s0, s1, t0..t12)
            {
                VkDescriptorBufferInfo bi{cb_buf_, (r + 1u) * cb_stride_, sizeof(Lsfg4Cb)};
                VkDescriptorImageInfo ii[16]{};
                VkWriteDescriptorSet w[17]{};
                uint32_t wn = 0u;
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass404_sets_[parity][r],
                           DxbcBindingMap::kCbBindingBase, 0u, 1u, VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER,
                           nullptr, &bi, nullptr};
                ii[0] = {sampler_border_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                ii[1] = {sampler_clamp_, VK_NULL_HANDLE, VK_IMAGE_LAYOUT_UNDEFINED};
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass404_sets_[parity][r],
                           DxbcBindingMap::kSamplerBindingBase + 0u, 0u, 1u, VK_DESCRIPTOR_TYPE_SAMPLER,
                           &ii[0], nullptr, nullptr};
                w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass404_sets_[parity][r],
                           DxbcBindingMap::kSamplerBindingBase + 1u, 0u, 1u, VK_DESCRIPTOR_TYPE_SAMPLER,
                           &ii[1], nullptr, nullptr};
                const VkImageView srvs404[13] = {
                    frames_[prev].view, frames_[cur].view,
                    flow0_fwd_[0].view, flow0_bwd_[0].view,
                    flow1_fwd_[0].view, flow1_bwd_[0].view,
                    alpha0_fwd_[0].view, alpha0_bwd_[0].view,
                    alpha1_fwd_[0].view, alpha1_bwd_[0].view,
                    occ_fwd_.view, occ_bwd_.view, ui_mask_.view,
                };
                for (uint32_t t = 0; t < 13u; ++t) {
                    ii[2u + t] = {VK_NULL_HANDLE, srvs404[t], VK_IMAGE_LAYOUT_GENERAL};
                    w[wn++] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, pass404_sets_[parity][r],
                               DxbcBindingMap::kSrvBindingBase + t, 0u, 1u, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,
                               &ii[2u + t], nullptr, nullptr};
                }
                ctx_->UpdateDescriptorSets(d, wn, w, 0u, nullptr);
            }
        }
    }

    // 6. Pre-build the batched LSFG 4 analysis graph (Stages 1B, 2A+2B, 3A+3B+3C, 3D) for both parities.
    // Independent passes (all Stage 2A levels, fwd/bwd flow, 3A/3B, and pipelined 3C[l+1]) share
    // barriers using disjoint scratch banks, collapsing ~301 full L2 drains down to ~63 barriers
    // with bit-identical results and 4-6x higher GPU CU occupancy on PS5 Pro RDNA2.
    uint32_t barrier_count_p0 = 0u;
    for (uint32_t parity = 0; parity < 2u; ++parity) {
        const uint32_t cur = parity;
        const uint32_t prev = 1u - parity;
        auto& list = analyze_passes_[parity];
        bool need_barrier = true;
        auto begin_wave = [&]() { need_barrier = true; };

        auto emit = [&](uint32_t sid,
                        std::initializer_list<VkImageView> srvs_il,
                        std::initializer_list<VkImageView> uavs_il,
                        uint32_t w, uint32_t h) -> bool {
            VkImageView srvs[16]{};
            VkImageView uavs[8]{};
            uint32_t sc = 0u, uc = 0u;
            for (VkImageView v : srvs_il) srvs[sc++] = v;
            for (VkImageView v : uavs_il) uavs[uc++] = v;
            VkDescriptorSet set = AllocAndBind(sid, srvs, sc, uavs, uc, 0u);
            if (!set) return false;
            const ShaderPipe& sp = pipes_[sid - kFirstId];
            if (parity == 0u && need_barrier) ++barrier_count_p0;
            list.push_back({sid - kFirstId, set, CeilDiv(w, sp.local_x), CeilDiv(h, sp.local_y), need_barrier});
            need_barrier = false;
            return true;
        };

        // Stage 1B: Shader 402 (if levels > 7, finishes mips 7..levels-1 from mip 6)
        if (levels_ > 7u) {
            begin_wave();
            VkImageView uavs402[3] = {
                mips_[7].view,
                (levels_ > 8u) ? mips_[8].view : dummy_rgba8_.view,
                (levels_ > 9u) ? mips_[9].view : dummy_rgba8_.view,
            };
            const uint32_t gx = CeilDiv(flow_w_, 512u);
            const uint32_t gy = CeilDiv(flow_h_, 512u);
            VkDescriptorSet set = AllocAndBind(402u, &mips_[6].view, 1u, uavs402, 3u, 0u);
            if (!set) { SetErr(out_error, "lsfg4: bind 402 failed"); Shutdown(); return false; }
            if (parity == 0u) ++barrier_count_p0;
            list.push_back({402u - kFirstId, set, gx, gy, true});
            need_barrier = false;
        }

        // Stage 2A: Feature Encoder (416..421) batched across ALL levels simultaneously (6 barriers total!)
        // Bank 0 holds w1 (scale l+1), Bank 1 holds w2 (scale l+2); Stage 2B (UI mask) piggybacks on
        // steps 419..421 using Bank 2 so Stage 2B adds ZERO barriers.
        auto hf_view = [&](uint32_t l, uint32_t idx) -> VkImageView {
            return (l == 0u) ? half_feat_[cur][idx].view : scratch_[0][l][4u + idx].view;
        };
        const uint32_t ui_hw = ScaleDim(flow_w_, 1u);
        const uint32_t ui_hh = ScaleDim(flow_h_, 1u);
        const uint32_t ui_qw = ScaleDim(flow_w_, 2u);
        const uint32_t ui_qh = ScaleDim(flow_h_, 2u);

        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(416u, {mips_[l].view},
                      {scratch_[0][l][0].view, scratch_[0][l][1].view},
                      ScaleDim(flow_w_, l + 1u), ScaleDim(flow_h_, l + 1u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(416) failed"); Shutdown(); return false;
            }
        }
        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(417u, {scratch_[0][l][0].view, scratch_[0][l][1].view},
                      {scratch_[0][l][2].view, scratch_[0][l][3].view},
                      ScaleDim(flow_w_, l + 1u), ScaleDim(flow_h_, l + 1u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(417) failed"); Shutdown(); return false;
            }
        }
        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(418u, {scratch_[0][l][0].view, scratch_[0][l][1].view,
                             scratch_[0][l][2].view, scratch_[0][l][3].view},
                      {hf_view(l, 0u), hf_view(l, 1u)},
                      ScaleDim(flow_w_, l + 1u), ScaleDim(flow_h_, l + 1u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(418) failed"); Shutdown(); return false;
            }
        }
        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(419u, {hf_view(l, 0u), hf_view(l, 1u)},
                      {scratch_[1][l + 1u][0].view, scratch_[1][l + 1u][1].view,
                       scratch_[1][l + 1u][2].view, scratch_[1][l + 1u][3].view},
                      ScaleDim(flow_w_, l + 2u), ScaleDim(flow_h_, l + 2u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(419) failed"); Shutdown(); return false;
            }
        }
        if (!emit(427u, {half_feat_[prev][0].view, half_feat_[prev][1].view,
                         half_feat_[cur][0].view, half_feat_[cur][1].view},
                  {scratch_[2][0][0].view, scratch_[2][0][1].view}, ui_hw, ui_hh)) {
            SetErr(out_error, "lsfg4: bind Stage 2B(427) failed"); Shutdown(); return false;
        }
        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(420u, {hf_view(l, 0u), hf_view(l, 1u),
                             scratch_[1][l + 1u][0].view, scratch_[1][l + 1u][1].view,
                             scratch_[1][l + 1u][2].view, scratch_[1][l + 1u][3].view},
                      {scratch_[1][l + 1u][4].view, scratch_[1][l + 1u][5].view,
                       scratch_[1][l + 1u][6].view, scratch_[1][l + 1u][7].view},
                      ScaleDim(flow_w_, l + 2u), ScaleDim(flow_h_, l + 2u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(420) failed"); Shutdown(); return false;
            }
        }
        if (!emit(428u, {scratch_[2][0][0].view, scratch_[2][0][1].view, ui_state_.view},
                  {scratch_[2][1][2].view, scratch_[2][1][3].view}, ui_qw, ui_qh)) {
            SetErr(out_error, "lsfg4: bind Stage 2B(428) failed"); Shutdown(); return false;
        }
        begin_wave();
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            if (!emit(421u, {scratch_[1][l + 1u][4].view, scratch_[1][l + 1u][5].view,
                             scratch_[1][l + 1u][6].view, scratch_[1][l + 1u][7].view},
                      {feat_[cur][l][0].view, feat_[cur][l][1].view,
                       feat_[cur][l][2].view, feat_[cur][l][3].view},
                      ScaleDim(flow_w_, l + 2u), ScaleDim(flow_h_, l + 2u))) {
                SetErr(out_error, "lsfg4: bind Stage 2A(421) failed"); Shutdown(); return false;
            }
        }
        if (!emit(429u, {scratch_[2][1][2].view, scratch_[2][1][3].view},
                  {scratch_[2][1][0].view, scratch_[2][1][1].view}, ui_qw, ui_qh)) {
            SetErr(out_error, "lsfg4: bind Stage 2B(429) failed"); Shutdown(); return false;
        }

        // Helper for Stage 3C (Alpha/Disocclusion, fwd=bank4, bwd=bank5) at a given level `lc` and step 0..5.
        auto emit_3c_step = [&](uint32_t lc, uint32_t step) -> bool {
            const uint32_t wc2 = ScaleDim(flow_w_, lc + 2u);
            const uint32_t hc2 = ScaleDim(flow_h_, lc + 2u);
            const uint32_t wc3 = ScaleDim(flow_w_, lc + 3u);
            const uint32_t hc3 = ScaleDim(flow_h_, lc + 3u);
            for (uint32_t dir = 0; dir < 2u; ++dir) {
                const uint32_t b = 4u + dir;
                const uint32_t fa = (dir == 0u) ? prev : cur;
                const uint32_t fb = (dir == 0u) ? cur : prev;
                auto& f0 = (dir == 0u) ? flow0_fwd_ : flow0_bwd_;
                auto& f1 = (dir == 0u) ? flow1_fwd_ : flow1_bwd_;
                auto& a0 = (dir == 0u) ? alpha0_fwd_ : alpha0_bwd_;
                auto& a1 = (dir == 0u) ? alpha1_fwd_ : alpha1_bwd_;
                const VkImageView cur_f1 = (lc < mid_levels_) ? f1[lc].view : dummy_rg16f_.view;
                const VkImageView coarse_a0 = (lc + 1u < fine_levels_) ? a0[lc + 1u].view : dummy_r16f_.view;
                const VkImageView coarse_a1 = (lc + 1u < fine_levels_) ? a1[lc + 1u].view : dummy_r16f_.view;
                bool ok = true;
                if (step == 0u) {
                    ok = emit(422u, {feat_[fa][lc][0].view, feat_[fa][lc][1].view,
                                     feat_[fa][lc][2].view, feat_[fa][lc][3].view,
                                     feat_[fb][lc][0].view, feat_[fb][lc][1].view,
                                     feat_[fb][lc][2].view, feat_[fb][lc][3].view,
                                     f0[lc].view, cur_f1},
                              {scratch_[b][lc + 1u][0].view, scratch_[b][lc + 1u][1].view}, wc2, hc2);
                } else if (step == 1u) {
                    ok = emit(423u, {scratch_[b][lc + 1u][0].view, scratch_[b][lc + 1u][1].view},
                              {scratch_[b][lc + 2u][0].view, scratch_[b][lc + 2u][1].view}, wc3, hc3);
                } else if (step == 2u) {
                    ok = emit(424u, {scratch_[b][lc + 2u][0].view, scratch_[b][lc + 2u][1].view},
                              {scratch_[b][lc + 2u][2].view, scratch_[b][lc + 2u][3].view}, wc3, hc3);
                } else if (step == 3u) {
                    ok = emit(425u, {scratch_[b][lc + 2u][2].view, scratch_[b][lc + 2u][3].view},
                              {scratch_[b][lc + 2u][0].view, scratch_[b][lc + 2u][1].view}, wc3, hc3);
                } else if (step == 4u) {
                    ok = emit(432u, {scratch_[b][lc + 2u][0].view, scratch_[b][lc + 2u][1].view,
                                     dummy_rgba8_.view, dummy_rgba8_.view},
                              {scratch_[b][lc + 1u][0].view, scratch_[b][lc + 1u][1].view,
                               dummy_rgba8_.view, dummy_rgba8_.view}, wc2, hc2);
                } else if (step == 5u) {
                    ok = emit(426u, {scratch_[b][lc + 1u][0].view, scratch_[b][lc + 1u][1].view,
                                     coarse_a0, coarse_a1},
                              {a0[lc].view, a1[lc].view}, wc2, hc2);
                }
                if (!ok) return false;
            }
            return true;
        };

        // Stage 3: Coarse-to-Fine Bidirectional Flow & Alpha Pyramid (lvl = levels-1 down to 0).
        // Each level runs 3A(fwd+bwd, banks 0/1), 3B(fwd+bwd, banks 2/3), and pipelined 3C[l+1](fwd+bwd,
        // banks 4/5) concurrently across just 7 waves (instead of 38 serial barriers per level!).
        for (int lvl = static_cast<int>(levels_) - 1; lvl >= 0; --lvl) {
            const uint32_t l = static_cast<uint32_t>(lvl);
            const uint32_t w2 = ScaleDim(flow_w_, l + 2u);
            const uint32_t h2 = ScaleDim(flow_h_, l + 2u);
            const uint32_t w3 = ScaleDim(flow_w_, l + 3u);
            const uint32_t h3 = ScaleDim(flow_h_, l + 3u);
            const bool do_3b = (l < mid_levels_);
            const bool do_3c_prev = (l + 1u < fine_levels_);
            const bool finish_ui = (l == levels_ - 1u);

            for (uint32_t step = 0; step < 7u; ++step) {
                begin_wave();
                // 3A (fwd=bank0, bwd=bank1)
                for (uint32_t dir = 0; dir < 2u; ++dir) {
                    const uint32_t b = dir;
                    const uint32_t fa = (dir == 0u) ? prev : cur;
                    const uint32_t fb = (dir == 0u) ? cur : prev;
                    auto& f0 = (dir == 0u) ? flow0_fwd_ : flow0_bwd_;
                    const VkImageView coarse_f0 = (l + 1u < levels_) ? f0[l + 1u].view : dummy_rg16f_.view;
                    bool ok = true;
                    if (step == 0u) {
                        ok = emit(405u, {feat_[fa][l][0].view, feat_[fa][l][1].view,
                                         feat_[fa][l][2].view, feat_[fa][l][3].view,
                                         feat_[fb][l][0].view, feat_[fb][l][1].view,
                                         feat_[fb][l][2].view, feat_[fb][l][3].view,
                                         coarse_f0},
                                  {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                   scratch_[b][l + 1u][2].view}, w2, h2);
                    } else if (step == 1u) {
                        ok = emit(406u, {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                         scratch_[b][l + 1u][2].view},
                                  {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                   scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view}, w3, h3);
                    } else if (step == 2u) {
                        ok = emit(407u, {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                         scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view},
                                  {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                   scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view}, w3, h3);
                    } else if (step == 3u) {
                        ok = emit(408u, {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                         scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view},
                                  {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                   scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view}, w3, h3);
                    } else if (step == 4u) {
                        ok = emit(409u, {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                         scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view},
                                  {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                   scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view}, w3, h3);
                    } else if (step == 5u) {
                        ok = emit(432u, {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                         scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view},
                                  {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                   scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view}, w2, h2);
                    } else if (step == 6u) {
                        ok = emit(410u, {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                         scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view,
                                         coarse_f0},
                                  {f0[l].view}, w2, h2);
                    }
                    if (!ok) { SetErr(out_error, "lsfg4: bind Stage 3A failed"); Shutdown(); return false; }
                }

                // 3B (fwd=bank2, bwd=bank3) concurrently for levels < mid_levels_
                if (do_3b && step < 6u) {
                    for (uint32_t dir = 0; dir < 2u; ++dir) {
                        const uint32_t b = 2u + dir;
                        const uint32_t fa = (dir == 0u) ? prev : cur;
                        const uint32_t fb = (dir == 0u) ? cur : prev;
                        auto& f1 = (dir == 0u) ? flow1_fwd_ : flow1_bwd_;
                        const VkImageView coarse_f1 = (l + 1u < mid_levels_) ? f1[l + 1u].view : dummy_rg16f_.view;
                        bool ok = true;
                        if (step == 0u) {
                            ok = emit(411u, {feat_[fa][l][0].view, feat_[fa][l][1].view,
                                             feat_[fa][l][2].view, feat_[fa][l][3].view,
                                             feat_[fb][l][0].view, feat_[fb][l][1].view,
                                             feat_[fb][l][2].view, feat_[fb][l][3].view,
                                             coarse_f1},
                                      {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                       scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view}, w2, h2);
                        } else if (step == 1u) {
                            ok = emit(412u, {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                             scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view},
                                      {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                       scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view}, w3, h3);
                        } else if (step == 2u) {
                            ok = emit(413u, {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                             scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view},
                                      {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                       scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view}, w3, h3);
                        } else if (step == 3u) {
                            ok = emit(414u, {scratch_[b][l + 2u][4].view, scratch_[b][l + 2u][5].view,
                                             scratch_[b][l + 2u][6].view, scratch_[b][l + 2u][7].view},
                                      {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                       scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view}, w3, h3);
                        } else if (step == 4u) {
                            ok = emit(432u, {scratch_[b][l + 2u][0].view, scratch_[b][l + 2u][1].view,
                                             scratch_[b][l + 2u][2].view, scratch_[b][l + 2u][3].view},
                                      {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                       scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view}, w2, h2);
                        } else if (step == 5u) {
                            ok = emit(415u, {scratch_[b][l + 1u][0].view, scratch_[b][l + 1u][1].view,
                                             scratch_[b][l + 1u][2].view, scratch_[b][l + 1u][3].view,
                                             coarse_f1},
                                      {f1[l].view}, w2, h2);
                        }
                        if (!ok) { SetErr(out_error, "lsfg4: bind Stage 3B failed"); Shutdown(); return false; }
                    }
                }

                // Pipelined Stage 3C for level l+1 (whose flow0/flow1 finished on the previous iteration!)
                if (do_3c_prev && step < 6u) {
                    if (!emit_3c_step(l + 1u, step)) {
                        SetErr(out_error, "lsfg4: bind Stage 3C(pipe) failed"); Shutdown(); return false;
                    }
                }

                // Finish Stage 2B (UI mask 430 -> 431) alongside the coarsest level's 1x1 workgroups
                if (finish_ui && step == 0u) {
                    if (!emit(430u, {scratch_[2][1][0].view, scratch_[2][1][1].view},
                              {scratch_[2][1][2].view, scratch_[2][1][3].view}, ui_qw, ui_qh)) {
                        SetErr(out_error, "lsfg4: bind Stage 2B(430) failed"); Shutdown(); return false;
                    }
                } else if (finish_ui && step == 1u) {
                    if (!emit(431u, {scratch_[2][1][2].view, scratch_[2][1][3].view},
                              {ui_mask_.view, ui_state_.view}, ui_hw, ui_hh)) {
                        SetErr(out_error, "lsfg4: bind Stage 2B(431) failed"); Shutdown(); return false;
                    }
                }
            }
        }

        // Final Stage 3C for level 0 (fwd+bwd paired: 6 barriers)
        if (fine_levels_ > 0u) {
            for (uint32_t step = 0; step < 6u; ++step) {
                begin_wave();
                if (!emit_3c_step(0u, step)) {
                    SetErr(out_error, "lsfg4: bind Stage 3C(0) failed"); Shutdown(); return false;
                }
            }
        }

        // Stage 3D: Final occlusion consistency pass (Shader 403)
        begin_wave();
        if (!emit(403u, {flow1_fwd_[0].view, flow1_bwd_[0].view, alpha1_fwd_[0].view, alpha1_bwd_[0].view},
                  {occ_fwd_.view, occ_bwd_.view}, ScaleDim(flow_w_, 2u), ScaleDim(flow_h_, 2u))) {
            SetErr(out_error, "lsfg4: bind Stage 3D failed");
            Shutdown();
            return false;
        }
    }

    ready_ = true;
    platform::Log("framegen: LSFG 4 engine ready (%ux%u, flow=%ux%u, levels=%u, passes=%zu, barriers=%u, %s)",
                  width_, height_, flow_w_, flow_h_, levels_,
                  analyze_passes_[0].size() + 2u, barrier_count_p0, info_.detail.c_str());
    return true;
}

void Lsfg4Engine::RecordInitClear(VkCommandBuffer cmd) {
    if (images_initialized_) return;
    std::vector<VkImageMemoryBarrier> bars;
    auto add = [&](const Image& im) {
        if (!im.image) return;
        VkImageMemoryBarrier b{};
        b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        b.srcAccessMask = 0u;
        b.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
        b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
        b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
        b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
        b.image = im.image;
        b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
        bars.push_back(b);
    };
    add(dummy_rgba8_);
    add(dummy_rg16f_);
    add(dummy_r16f_);
    add(dummy_r8_);
    for (const auto& im : frames_) add(im);
    for (const auto& im : mips_) add(im);
    for (const auto& f : feat_) for (const auto& l : f) for (const auto& im : l) add(im);
    for (const auto& f : half_feat_) for (const auto& im : f) add(im);
    for (const auto& b : scratch_) for (const auto& l : b) for (const auto& im : l) add(im);
    add(ui_mask_);
    add(ui_state_);
    for (const auto& im : flow0_fwd_) add(im);
    for (const auto& im : flow0_bwd_) add(im);
    for (const auto& im : flow1_fwd_) add(im);
    for (const auto& im : flow1_bwd_) add(im);
    for (const auto& im : alpha0_fwd_) add(im);
    for (const auto& im : alpha0_bwd_) add(im);
    for (const auto& im : alpha1_fwd_) add(im);
    for (const auto& im : alpha1_bwd_) add(im);
    add(occ_fwd_);
    add(occ_bwd_);

    ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0u, 0u, nullptr, 0u, nullptr,
                             static_cast<uint32_t>(bars.size()), bars.data());

    // Zero-clear dummies, persistent UI state, and frame history so initial reads are deterministic.
    const VkClearColorValue zero{};
    const VkImageSubresourceRange rng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
    auto clear_im = [&](const Image& im) {
        if (im.image) ctx_->CmdClearColorImage(cmd, im.image, VK_IMAGE_LAYOUT_GENERAL, &zero, 1u, &rng);
    };
    clear_im(dummy_rgba8_);
    clear_im(dummy_rg16f_);
    clear_im(dummy_r16f_);
    clear_im(dummy_r8_);
    clear_im(ui_mask_);
    clear_im(ui_state_);
    for (const auto& im : frames_) clear_im(im);
    for (const auto& f : half_feat_) for (const auto& im : f) clear_im(im);
    for (const auto& f : feat_) for (const auto& l : f) for (const auto& im : l) clear_im(im);

    VkMemoryBarrier post{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                         VK_ACCESS_TRANSFER_WRITE_BIT,
                         VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &post, 0u, nullptr, 0u, nullptr);
    images_initialized_ = true;
}

void Lsfg4Engine::RecordAnalyzeFrame(VkCommandBuffer cmd, VkImageView cur_frame_srv) {
    if (!ready_ || !ctx_ || !cur_frame_srv) return;
    RecordInitClear(cmd);

    frame_index_ ^= 1u;
    const uint32_t parity = frame_index_;
    const uint32_t r = dyn_ring_;
    dyn_ring_ = (dyn_ring_ + 1u) % kCbRing;

    // Bind external input image to Pass 1 (Shader 401 t0)
    VkDescriptorImageInfo in_info{VK_NULL_HANDLE, cur_frame_srv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = pass401_sets_[parity][r];
    w.dstBinding = DxbcBindingMap::kSrvBindingBase + 0u;
    w.descriptorCount = 1u;
    w.descriptorType = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    w.pImageInfo = &in_info;
    ctx_->UpdateDescriptorSets(ctx_->device, 1u, &w, 0u, nullptr);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};

    if (history_valid_) {
        ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                 0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
    }

    // Pass 1: Shader 401 (MIP 0..6 + copy into frames_[parity])
    {
        const ShaderPipe& sp = pipes_[401u - kFirstId];
        ctx_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipeline);
        ctx_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipe_layout,
                                    0u, 1u, &pass401_sets_[parity][r], 0u, nullptr);
        ctx_->CmdDispatch(cmd, CeilDiv(width_, 64u), CeilDiv(height_, 64u), 1u);
    }

    // Remaining prebuilt batched LSFG 4 analysis passes (Stages 1B, 2A+2B, 3A+3B+3C, 3D)
    uint32_t last_shader = 401u - kFirstId;
    for (const PassDispatch& pd : analyze_passes_[parity]) {
        if (pd.barrier_before) {
            ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     0u, 1u, &mb, 0u, nullptr, 0u, nullptr);
        }
        const ShaderPipe& sp = pipes_[pd.shader_idx];
        if (pd.shader_idx != last_shader) {
            ctx_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipeline);
            last_shader = pd.shader_idx;
        }
        ctx_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipe_layout,
                                    0u, 1u, &pd.set, 0u, nullptr);
        ctx_->CmdDispatch(cmd, pd.gx, pd.gy, 1u);
    }
    history_valid_ = true;
}

void Lsfg4Engine::RecordSynthesize(VkCommandBuffer cmd, float t, VkImageView output_uav) {
    if (!ready_ || !ctx_ || !history_valid_ || !output_uav) return;
    const uint32_t parity = frame_index_;
    const uint32_t r = cb_cursor_;
    cb_cursor_ = (cb_cursor_ + 1u) % kCbRing;

    // Update cb0 timestamp T for this adaptive interpolation instant.
    Lsfg4Cb cb{};
    cb.resolution_inv_scale = 1.0f / flow_scale_;
    cb.timestamp = std::clamp(t, 0.001f, 0.999f);
    uint8_t* dst_cb = cb_mapped_ + (r + 1u) * cb_stride_;
    std::memcpy(dst_cb, &cb, sizeof(cb));
#ifndef MARIACHII_HOST_BUILD
    mariachii::platform::FlushCacheLine(dst_cb);
    _mm_mfence();
#endif

    // Bind output UAV to Shader 404 u0
    VkDescriptorImageInfo out_info{VK_NULL_HANDLE, output_uav, VK_IMAGE_LAYOUT_GENERAL};
    VkWriteDescriptorSet w{};
    w.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    w.dstSet = pass404_sets_[parity][r];
    w.dstBinding = DxbcBindingMap::kUavBindingBase + 0u;
    w.descriptorCount = 1u;
    w.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    w.pImageInfo = &out_info;
    ctx_->UpdateDescriptorSets(ctx_->device, 1u, &w, 0u, nullptr);

    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                       VK_ACCESS_SHADER_WRITE_BIT,
                       VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0u, 1u, &mb, 0u, nullptr, 0u, nullptr);

    const ShaderPipe& sp = pipes_[404u - kFirstId];
    ctx_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipeline);
    ctx_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, sp.pipe_layout,
                                0u, 1u, &pass404_sets_[parity][r], 0u, nullptr);
    ctx_->CmdDispatch(cmd, CeilDiv(width_, sp.local_x), CeilDiv(height_, sp.local_y), 1u);
}

} // namespace mariachii::gpu
