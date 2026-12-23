// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-or-later

// MihawkGen neural adaptive frame generator (adapted from PS5_MihawkGen, GPL-3.0-or-later).
#include "gpu/framegen/mihawkgen_engine.h"

#include "platform/ps5/log.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>

#ifndef MARIACHII_HOST_BUILD
#include <immintrin.h>
#endif

#include "gpu/framegen/shaders/nn_conv.comp.h"
#include "gpu/framegen/shaders/nn_downsample.comp.h"
#include "gpu/framegen/shaders/nn_final.comp.h"
#include "gpu/framegen/shaders/nn_pool.comp.h"
#include "gpu/framegen/shaders/nn_prep.comp.h"
#include "gpu/framegen/shaders/nn_update.comp.h"
#include "platform/cache_flush.h"

namespace mariachii::gpu {
namespace {

constexpr uint32_t kWeightsMagic = 0x31574746u; // "FGW1"
constexpr uint32_t kDefaultWorkingHeight = 288u;
constexpr uint32_t kGroup = 8u;
constexpr uint32_t kMaxGroupsPerLayer = 16u;
constexpr VkFormat kFeatureFormat = VK_FORMAT_R16G16B16A16_SFLOAT;

uint32_t CeilDiv(uint32_t a, uint32_t b) {
    return (a + b - 1u) / b;
}

uint32_t WorkingHeight() {
    if (const char* e = std::getenv("FG_WORK_HEIGHT")) {
        const long v = std::atol(e);
        if (v >= 64 && v <= 2160) {
            return static_cast<uint32_t>((v + 8) / 16 * 16);
        }
    }
    return kDefaultWorkingHeight;
}

void SetErr(std::string* out, const char* msg) {
    if (out) *out = msg;
}

bool ReadBinaryFile(const char* path, std::vector<uint8_t>& out) {
    if (!path || !*path) return false;
    std::FILE* fp = std::fopen(path, "rb");
    if (!fp) return false;
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return false;
    }
    const long sz = std::ftell(fp);
    if (sz <= 0 || sz > 32 * 1024 * 1024) {
        std::fclose(fp);
        return false;
    }
    std::rewind(fp);
    out.resize(static_cast<size_t>(sz));
    const size_t got = std::fread(out.data(), 1u, out.size(), fp);
    std::fclose(fp);
    if (got != out.size()) {
        out.clear();
        return false;
    }
    return true;
}

} // namespace

bool MihawkGenEngine::LoadDefaultWeightsFile(std::vector<uint8_t>& out_bytes,
                                             const char* override_path,
                                             std::string* out_resolved_path) {
    const char* env_path = std::getenv("MARIACHII_MIHAWKGEN_WEIGHTS");
    const char* candidates[] = {
        override_path,
        env_path,
        "/app0/framegen/network.fgw",
        "/data/mariachii/framegen/network.fgw",
        "gpu/framegen/models/network.fgw",
        "../gpu/framegen/models/network.fgw",
    };
    for (const char* path : candidates) {
        if (path && *path && ReadBinaryFile(path, out_bytes)) {
            if (out_resolved_path) *out_resolved_path = path;
            return true;
        }
    }
    return false;
}

void MihawkGenEngine::DestroyImage(Image& img) {
    if (!ctx_ || !ctx_->device) {
        img = {};
        return;
    }
    if (img.view) ctx_->DestroyImageView(ctx_->device, img.view, nullptr);
    if (img.image) ctx_->DestroyImage(ctx_->device, img.image, nullptr);
    if (img.memory) ctx_->FreeMemory(ctx_->device, img.memory, nullptr);
    img = {};
}

bool MihawkGenEngine::CreateImage(Image& img, uint32_t w, uint32_t h, uint32_t layers, bool sampled) {
    VkImageCreateInfo ici{};
    ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = kFeatureFormat;
    ici.extent = {w, h, 1u};
    ici.mipLevels = 1u;
    ici.arrayLayers = layers;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT |
                (sampled ? static_cast<VkImageUsageFlags>(VK_IMAGE_USAGE_SAMPLED_BIT) : 0u);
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
    if (ctx_->AllocateMemory(ctx_->device, &ai, nullptr, &img.memory) != VK_SUCCESS) {
        DestroyImage(img);
        return false;
    }
    if (ctx_->BindImageMemory(ctx_->device, img.image, img.memory, 0) != VK_SUCCESS) {
        DestroyImage(img);
        return false;
    }

    VkImageViewCreateInfo ivci{};
    ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = img.image;
    ivci.viewType = (layers > 1u) ? VK_IMAGE_VIEW_TYPE_2D_ARRAY : VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = kFeatureFormat;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &img.view) != VK_SUCCESS) {
        DestroyImage(img);
        return false;
    }
    return true;
}

bool MihawkGenEngine::ParseWeights(const uint8_t* blob, size_t size,
                                   std::vector<float>& out_weights, std::string* out_error) {
    if (!blob || size < 8u) {
        SetErr(out_error, "mihawkgen: empty weight buffer");
        return false;
    }
    size_t at = 0;
    auto read_u32 = [&](uint32_t& v) -> bool {
        if (at + 4u > size) return false;
        std::memcpy(&v, blob + at, 4u);
        at += 4u;
        return true;
    };

    uint32_t magic = 0;
    uint32_t count = 0;
    if (!read_u32(magic) || magic != kWeightsMagic) {
        SetErr(out_error, "mihawkgen: invalid network.fgw magic");
        return false;
    }
    if (!read_u32(count) || count == 0u || count > kMaxBlocks) {
        SetErr(out_error, "mihawkgen: invalid block count");
        return false;
    }
    block_count_ = count;
    for (uint32_t b = 0; b < count; ++b) {
        Block& blk = blocks_[b];
        blk = {};
        if (!read_u32(blk.scale) || !read_u32(blk.width) || !read_u32(blk.convs) || !read_u32(blk.radius) ||
            blk.radius > 4u || blk.scale == 0u || blk.scale > 16u ||
            blk.width == 0u || blk.width > kMaxGroupsPerLayer * 4u ||
            blk.convs < 2u || blk.convs > 12u) {
            SetErr(out_error, "mihawkgen: block header out of range");
            return false;
        }
        if (b > 0u && (blocks_[b - 1u].scale % blk.scale != 0u || blk.scale >= blocks_[b - 1u].scale)) {
            SetErr(out_error, "mihawkgen: non-monotonic block scales");
            return false;
        }
    }

    out_weights.clear();
    for (uint32_t b = 0; b < count; ++b) {
        Block& blk = blocks_[b];
        for (uint32_t c = 0; c <= blk.convs; ++c) {
            Conv conv{};
            if (!read_u32(conv.cin) || !read_u32(conv.cout) || !read_u32(conv.leaky)) {
                SetErr(out_error, "mihawkgen: truncated conv header");
                return false;
            }
            const uint32_t want_in = (c == 0u)
                                         ? ((b == 0u ? 7u : 18u) + (2u * blk.radius + 1u) * (2u * blk.radius + 1u))
                                         : blk.width;
            const uint32_t want_out = (c == blk.convs) ? 5u : blk.width;
            if (conv.cin != want_in || conv.cout != want_out || conv.leaky != (c == blk.convs ? 0u : 1u)) {
                SetErr(out_error, "mihawkgen: unexpected conv dimensions");
                return false;
            }
            const uint32_t ig = CeilDiv(conv.cin, 4u);
            const uint32_t og = CeilDiv(conv.cout, 4u);
            if (ig > kMaxGroupsPerLayer || og > kMaxGroupsPerLayer) {
                SetErr(out_error, "mihawkgen: too many channels");
                return false;
            }
            const size_t weight_floats = static_cast<size_t>(og) * 9u * ig * 16u;
            const size_t bias_floats = static_cast<size_t>(og) * 4u;
            if (at + (weight_floats + bias_floats) * 4u > size) {
                SetErr(out_error, "mihawkgen: truncated weight data");
                return false;
            }
            conv.weight_base = static_cast<uint32_t>(out_weights.size() / 4u);
            out_weights.resize(out_weights.size() + weight_floats);
            std::memcpy(out_weights.data() + out_weights.size() - weight_floats, blob + at, weight_floats * 4u);
            at += weight_floats * 4u;

            conv.bias_base = static_cast<uint32_t>(out_weights.size() / 4u);
            out_weights.resize(out_weights.size() + bias_floats);
            std::memcpy(out_weights.data() + out_weights.size() - bias_floats, blob + at, bias_floats * 4u);
            at += bias_floats * 4u;

            blk.layers.push_back(conv);
        }
    }
    if (at != size) {
        SetErr(out_error, "mihawkgen: trailing bytes in network.fgw");
        return false;
    }
    return true;
}

void MihawkGenEngine::Shutdown() {
    if (!ctx_ || !ctx_->device) {
        ready_ = false;
        return;
    }
    VkDevice d = ctx_->device;
    if (pool_) ctx_->DestroyDescriptorPool(d, pool_, nullptr);
    pool_ = VK_NULL_HANDLE;
    for (uint32_t s = 0; s < kMaxSlots; ++s) {
        for (auto& img : slots_[s].work) DestroyImage(img);
        for (auto& row : slots_[s].pooled) {
            for (auto& img : row) DestroyImage(img);
        }
        for (auto& row : slots_[s].features) {
            for (auto& img : row) DestroyImage(img);
        }
        for (auto& img : slots_[s].flow) DestroyImage(img);
        for (auto& img : slots_[s].mask) DestroyImage(img);
        slots_[s].passes.clear();
        slots_[s].initialized = false;
        slots_[s].ring = 0;
    }
    for (VkPipeline p : conv_pipelines_) {
        if (p) ctx_->DestroyPipeline(d, p, nullptr);
    }
    conv_pipelines_.clear();
    for (VkPipeline& p : pipelines_) {
        if (p) ctx_->DestroyPipeline(d, p, nullptr);
        p = VK_NULL_HANDLE;
    }
    for (VkPipelineLayout& pl : pipeline_layouts_) {
        if (pl) ctx_->DestroyPipelineLayout(d, pl, nullptr);
        pl = VK_NULL_HANDLE;
    }
    for (VkDescriptorSetLayout& dsl : set_layouts_) {
        if (dsl) ctx_->DestroyDescriptorSetLayout(d, dsl, nullptr);
        dsl = VK_NULL_HANDLE;
    }
    if (sampler_) {
        ctx_->DestroySampler(d, sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    if (weights_buf_) {
        ctx_->DestroyBuffer(d, weights_buf_, nullptr);
        weights_buf_ = VK_NULL_HANDLE;
    }
    if (weights_mem_) {
        ctx_->FreeMemory(d, weights_mem_, nullptr);
        weights_mem_ = VK_NULL_HANDLE;
    }
    for (auto& b : blocks_) b = {};
    block_count_ = 0;
    width_ = height_ = work_w_ = work_h_ = slot_count_ = 0;
    ctx_ = nullptr;
    ready_ = false;
}

bool MihawkGenEngine::InitWithDefaultWeights(VkContext* ctx, uint32_t width, uint32_t height,
                                             uint32_t slots, const char* override_path,
                                             std::string* out_error) {
    std::vector<uint8_t> blob;
    std::string resolved;
    if (!LoadDefaultWeightsFile(blob, override_path, &resolved)) {
        SetErr(out_error, "mihawkgen: network.fgw not found");
        return false;
    }
    const bool ok = Init(ctx, width, height, slots, blob.data(), blob.size(), out_error);
    if (ok) {
        platform::Log("framegen: MihawkGen neural engine ready (%ux%u, work=%ux%u, passes=%u, weights=%s)",
                      width_, height_, work_w_, work_h_, PassCount(), resolved.c_str());
    }
    return ok;
}

bool MihawkGenEngine::Init(VkContext* ctx, uint32_t width, uint32_t height, uint32_t slots,
                           const void* weights_blob, size_t weights_size, std::string* out_error) {
    Shutdown();
    if (!ctx || !ctx->device || width < 64u || height < 64u || slots == 0u || slots > kMaxSlots) {
        SetErr(out_error, "mihawkgen: invalid create parameters");
        return false;
    }
    ctx_ = ctx;
    width_ = width;
    height_ = height;
    slot_count_ = slots;

    std::vector<float> weights;
    if (!ParseWeights(static_cast<const uint8_t*>(weights_blob), weights_size, weights, out_error)) {
        Shutdown();
        return false;
    }

    work_h_ = WorkingHeight();
    work_w_ = std::max(64u, static_cast<uint32_t>(std::lround(
                                static_cast<double>(work_h_) * static_cast<double>(width_) /
                                static_cast<double>(height_) / 16.0)) *
                                16u);
    for (uint32_t b = 0; b < block_count_; ++b) {
        Block& blk = blocks_[b];
        blk.w = work_w_ / blk.scale;
        blk.h = work_h_ / blk.scale;
        if (blk.w * blk.scale != work_w_ || blk.h * blk.scale != work_h_) {
            SetErr(out_error, "mihawkgen: working dimensions not divisible by block scale");
            Shutdown();
            return false;
        }
    }

    VkDevice d = ctx_->device;

    // 1. Upload neural weights buffer (host-visible + coherent, flushed on PS5 WB direct memory).
    VkBufferCreateInfo bci{};
    bci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    bci.size = weights.size() * sizeof(float);
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    if (ctx_->CreateBuffer(d, &bci, nullptr, &weights_buf_) != VK_SUCCESS) {
        SetErr(out_error, "mihawkgen: CreateBuffer(weights) failed");
        Shutdown();
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetBufferMemoryRequirements(d, weights_buf_, &req);
    uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits,
                                       VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                           VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                           VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) {
        mt = ctx_->FindMemoryType(req.memoryTypeBits,
                                  VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                      VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    }
    if (mt == UINT32_MAX) {
        SetErr(out_error, "mihawkgen: no host-visible memory type for weights");
        Shutdown();
        return false;
    }
    VkMemoryAllocateInfo wai{};
    wai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
    wai.allocationSize = req.size;
    wai.memoryTypeIndex = mt;
    if (ctx_->AllocateMemory(d, &wai, nullptr, &weights_mem_) != VK_SUCCESS ||
        ctx_->BindBufferMemory(d, weights_buf_, weights_mem_, 0) != VK_SUCCESS) {
        SetErr(out_error, "mihawkgen: Allocate/Bind weights memory failed");
        Shutdown();
        return false;
    }
    void* mapped = nullptr;
    if (ctx_->MapMemory(d, weights_mem_, 0, VK_WHOLE_SIZE, 0, &mapped) != VK_SUCCESS || !mapped) {
        SetErr(out_error, "mihawkgen: MapMemory(weights) failed");
        Shutdown();
        return false;
    }
    const size_t wbytes = weights.size() * sizeof(float);
    std::memcpy(mapped, weights.data(), wbytes);
#ifndef MARIACHII_HOST_BUILD
    const auto* flush_ptr = static_cast<const uint8_t*>(mapped);
    for (size_t off = 0; off < wbytes; off += 64u) {
        mariachii::platform::FlushCacheLine(flush_ptr + off);
    }
    _mm_mfence();
#endif
    ctx_->UnmapMemory(d, weights_mem_);

    // 2. Linear clamp sampler.
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.maxLod = 0.0f;
    if (ctx_->CreateSampler(d, &sci, nullptr, &sampler_) != VK_SUCCESS) {
        SetErr(out_error, "mihawkgen: CreateSampler failed");
        Shutdown();
        return false;
    }

    // 3. Descriptor set layouts & pipeline layouts (matching MihawkGen SPIR-V contracts).
    static constexpr const char* kShapes[kKindCount] = {
        "SI",     // kDownsample
        "SI",     // kPool
        "SSSSI",  // kPrep
        "IIB",    // kConv
        "ISSII",  // kUpdate
        "SSSSIS", // kFinal
    };
    static constexpr uint32_t kPushSizes[kKindCount] = {8u, 12u, 24u, 16u, 16u, 36u};

    for (uint32_t k = 0; k < kKindCount; ++k) {
        VkDescriptorSetLayoutBinding bindings[8]{};
        uint32_t cnt = 0;
        for (const char* c = kShapes[k]; *c; ++c, ++cnt) {
            bindings[cnt].binding = cnt;
            bindings[cnt].descriptorType =
                (*c == 'S') ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER
                            : (*c == 'I') ? VK_DESCRIPTOR_TYPE_STORAGE_IMAGE
                                          : VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            bindings[cnt].descriptorCount = 1u;
            bindings[cnt].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        VkDescriptorSetLayoutCreateInfo dsl_ci{};
        dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        dsl_ci.bindingCount = cnt;
        dsl_ci.pBindings = bindings;
        if (ctx_->CreateDescriptorSetLayout(d, &dsl_ci, nullptr, &set_layouts_[k]) != VK_SUCCESS) {
            SetErr(out_error, "mihawkgen: CreateDescriptorSetLayout failed");
            Shutdown();
            return false;
        }
        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0u, kPushSizes[k]};
        VkPipelineLayoutCreateInfo pl_ci{};
        pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1u;
        pl_ci.pSetLayouts = &set_layouts_[k];
        pl_ci.pushConstantRangeCount = 1u;
        pl_ci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(d, &pl_ci, nullptr, &pipeline_layouts_[k]) != VK_SUCCESS) {
            SetErr(out_error, "mihawkgen: CreatePipelineLayout failed");
            Shutdown();
            return false;
        }
    }

    // 4. Compute pipelines from embedded MihawkGen SPIR-V modules.
    struct SpvCode {
        const uint32_t* words;
        size_t bytes;
    };
    const SpvCode kCode[kKindCount] = {
        {fg_spv_nn_downsample, sizeof(fg_spv_nn_downsample)},
        {fg_spv_nn_pool, sizeof(fg_spv_nn_pool)},
        {fg_spv_nn_prep, sizeof(fg_spv_nn_prep)},
        {fg_spv_nn_conv, sizeof(fg_spv_nn_conv)},
        {fg_spv_nn_update, sizeof(fg_spv_nn_update)},
        {fg_spv_nn_final, sizeof(fg_spv_nn_final)},
    };

    auto make_pipeline = [&](PassKind kind, const VkSpecializationInfo* spec, VkPipeline* out) -> bool {
        VkShaderModuleCreateInfo sm_ci{};
        sm_ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        sm_ci.codeSize = kCode[kind].bytes;
        sm_ci.pCode = kCode[kind].words;
        VkShaderModule mod = VK_NULL_HANDLE;
        if (ctx_->CreateShaderModule(d, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;
        VkComputePipelineCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cp_ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cp_ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cp_ci.stage.module = mod;
        cp_ci.stage.pName = "main";
        cp_ci.stage.pSpecializationInfo = spec;
        cp_ci.layout = pipeline_layouts_[kind];
        const VkResult r = ctx_->CreateComputePipelines(d, VK_NULL_HANDLE, 1u, &cp_ci, nullptr, out);
        ctx_->DestroyShaderModule(d, mod, nullptr);
        return r == VK_SUCCESS;
    };

    const int32_t taps[2] = {
        static_cast<int32_t>(std::min(8u, std::max(1u, CeilDiv(CeilDiv(width_, work_w_), 2u)))),
        static_cast<int32_t>(std::min(8u, std::max(1u, CeilDiv(CeilDiv(height_, work_h_), 2u)))),
    };
    const VkSpecializationMapEntry tap_entries[2] = {{0u, 0u, 4u}, {1u, 4u, 4u}};
    const VkSpecializationInfo tap_spec{2u, tap_entries, sizeof(taps), taps};

    for (uint32_t k = 0; k < kKindCount; ++k) {
        if (k == kConv) continue;
        if (!make_pipeline(static_cast<PassKind>(k), (k == kDownsample) ? &tap_spec : nullptr, &pipelines_[k])) {
            SetErr(out_error, "mihawkgen: CreateComputePipelines failed");
            Shutdown();
            return false;
        }
    }

    struct ConvVariant {
        uint32_t ig, og, leaky, ogs, lds, lz;
        VkPipeline pipeline;
    };
    std::vector<ConvVariant> variants;
    auto get_conv_pipeline = [&](const Conv& c, uint32_t pixels) -> VkPipeline {
        const uint32_t ig = CeilDiv(c.cin, 4u);
        const uint32_t og = CeilDiv(c.cout, 4u);
        const uint32_t lds = (pixels < 4096u) ? 1u : 0u;
        const uint32_t lz = !lds ? 1u : ((og % 4u == 0u) ? 4u : ((og % 2u == 0u) ? 2u : 1u));
        const uint32_t ogs = og / lz;
        for (const auto& v : variants) {
            if (v.ig == ig && v.og == og && v.leaky == c.leaky &&
                v.ogs == ogs && v.lds == lds && v.lz == lz) {
                return v.pipeline;
            }
        }
        const uint32_t vals[6] = {ig, og, c.leaky, ogs, lds, lz};
        const VkSpecializationMapEntry entries[6] = {
            {0u, 0u, 4u}, {1u, 4u, 4u}, {2u, 8u, 4u}, {3u, 12u, 4u}, {4u, 16u, 4u}, {5u, 20u, 4u}};
        const VkSpecializationInfo spec{6u, entries, sizeof(vals), vals};
        VkPipeline p = VK_NULL_HANDLE;
        if (!make_pipeline(kConv, &spec, &p)) return VK_NULL_HANDLE;
        conv_pipelines_.push_back(p);
        variants.push_back({ig, og, c.leaky, ogs, lds, lz, p});
        return p;
    };

    // 5. Descriptor pool.
    uint32_t conv_count = 0;
    for (uint32_t b = 0; b < block_count_; ++b) conv_count += blocks_[b].convs + 1u;
    const uint32_t per_slot = 2u + block_count_ * 4u + conv_count + 1u;
    const uint32_t max_sets = (per_slot + (kDescriptorRing - 1u) * 3u + 8u) * slot_count_;
    const VkDescriptorPoolSize pool_sizes[3] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, max_sets * 6u},
        {VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, max_sets * 3u},
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_sets},
    };
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = max_sets;
    dp_ci.poolSizeCount = 3u;
    dp_ci.pPoolSizes = pool_sizes;
    if (ctx_->CreateDescriptorPool(d, &dp_ci, nullptr, &pool_) != VK_SUCCESS) {
        SetErr(out_error, "mihawkgen: CreateDescriptorPool failed");
        Shutdown();
        return false;
    }

    // 6. Per-slot intermediate images & prebuilt pass schedule.
    auto alloc_set = [&](PassKind kind, VkDescriptorSet* out) -> bool {
        VkDescriptorSetAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ai.descriptorPool = pool_;
        ai.descriptorSetCount = 1u;
        ai.pSetLayouts = &set_layouts_[kind];
        return ctx_->AllocateDescriptorSets(d, &ai, out) == VK_SUCCESS;
    };

    auto write_set = [&](VkDescriptorSet set, PassKind kind, std::initializer_list<VkImageView> views) {
        VkDescriptorImageInfo infos[8]{};
        VkDescriptorBufferInfo binfo{weights_buf_, 0u, VK_WHOLE_SIZE};
        VkWriteDescriptorSet writes[8]{};
        uint32_t i = 0;
        auto it = views.begin();
        for (const char* c = kShapes[kind]; *c; ++c, ++i) {
            writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
            writes[i].dstSet = set;
            writes[i].dstBinding = i;
            writes[i].descriptorCount = 1u;
            if (*c == 'B') {
                writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                writes[i].pBufferInfo = &binfo;
            } else {
                const VkImageView view = (it != views.end()) ? *it++ : VK_NULL_HANDLE;
                infos[i] = {(*c == 'S') ? sampler_ : VK_NULL_HANDLE, view, VK_IMAGE_LAYOUT_GENERAL};
                writes[i].descriptorType =
                    (*c == 'S') ? VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER : VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                writes[i].pImageInfo = &infos[i];
            }
        }
        ctx_->UpdateDescriptorSets(d, i, writes, 0u, nullptr);
    };

    for (uint32_t s = 0; s < slot_count_; ++s) {
        SlotState& st = slots_[s];
        for (auto& img : st.work) {
            if (!CreateImage(img, work_w_, work_h_, 1u, true)) {
                SetErr(out_error, "mihawkgen: CreateImage(work) failed");
                Shutdown();
                return false;
            }
        }
        for (uint32_t b = 0; b < block_count_; ++b) {
            const Block& blk = blocks_[b];
            uint32_t layers = 2u;
            for (const Conv& c : blk.layers) {
                layers = std::max({layers, CeilDiv(c.cin, 4u), CeilDiv(c.cout, 4u)});
            }
            for (auto& img : st.pooled[b]) {
                if (!CreateImage(img, blk.w, blk.h, 1u, true)) {
                    SetErr(out_error, "mihawkgen: CreateImage(pooled) failed");
                    Shutdown();
                    return false;
                }
            }
            for (auto& img : st.features[b]) {
                if (!CreateImage(img, blk.w, blk.h, layers, false)) {
                    SetErr(out_error, "mihawkgen: CreateImage(features) failed");
                    Shutdown();
                    return false;
                }
            }
            if (!CreateImage(st.flow[b], blk.w, blk.h, 1u, true) ||
                !CreateImage(st.mask[b], blk.w, blk.h, 1u, true)) {
                SetErr(out_error, "mihawkgen: CreateImage(flow/mask) failed");
                Shutdown();
                return false;
            }
        }

        auto add_pass = [&](PassKind kind, VkPipeline pipe, VkDescriptorSet set,
                            uint32_t w, uint32_t h, const void* push, uint32_t push_size,
                            int32_t which = -1, bool barrier_before = true) {
            Pass p{};
            p.which = which;
            p.kind = kind;
            p.pipeline = pipe;
            p.set = set;
            p.groups_x = CeilDiv(w, kGroup);
            p.groups_y = CeilDiv(h, kGroup);
            p.groups_z = 1u;
            std::memcpy(p.push, push, push_size);
            p.push_size = push_size;
            p.barrier_before = barrier_before;
            st.passes.push_back(p);
        };

        // Pass 1: Downsample both real frames to working size (288p).
        // Frame 0 synchronizes against any prior RecordGenerate on this slot; Frame 1 runs in parallel.
        for (uint32_t f = 0; f < 2u; ++f) {
            for (uint32_t r = 0; r < kDescriptorRing; ++r) {
                if (!alloc_set(kDownsample, &st.down_sets[r][f])) {
                    SetErr(out_error, "mihawkgen: AllocateDescriptorSets(down) failed");
                    Shutdown();
                    return false;
                }
                write_set(st.down_sets[r][f], kDownsample, {st.work[f].view, st.work[f].view});
            }
            const int32_t push[2] = {static_cast<int32_t>(work_w_), static_cast<int32_t>(work_h_)};
            add_pass(kDownsample, pipelines_[kDownsample], st.down_sets[0][f], work_w_, work_h_,
                     push, sizeof(push), static_cast<int32_t>(f), /*barrier_before=*/(f == 0u));
        }

        // Pass 2: Pool to each block's scale.
        // Frame 0 synchronizes prior scale writes for both frames; Frame 1 runs in parallel with Frame 0.
        for (uint32_t b = block_count_; b-- > 0u;) {
            const Block& blk = blocks_[b];
            if (blk.scale == 1u) continue;
            const bool finest = (b == block_count_ - 1u);
            const uint32_t ratio = finest ? blk.scale : (blk.scale / blocks_[b + 1u].scale);
            for (uint32_t f = 0; f < 2u; ++f) {
                VkDescriptorSet set = VK_NULL_HANDLE;
                if (!alloc_set(kPool, &set)) {
                    SetErr(out_error, "mihawkgen: AllocateDescriptorSets(pool) failed");
                    Shutdown();
                    return false;
                }
                write_set(set, kPool, {finest ? st.work[f].view : st.pooled[b + 1u][f].view, st.pooled[b][f].view});
                const int32_t push[3] = {
                    static_cast<int32_t>(blk.w), static_cast<int32_t>(blk.h), static_cast<int32_t>(ratio)};
                add_pass(kPool, pipelines_[kPool], set, blk.w, blk.h, push, sizeof(push),
                         -1, /*barrier_before=*/(f == 0u));
            }
        }

        // Pass 3..5: Coarse-to-fine neural flow & occlusion blocks.
        for (uint32_t b = 0; b < block_count_; ++b) {
            const Block& blk = blocks_[b];
            const VkImageView pooled_view[2] = {
                (blk.scale == 1u) ? st.work[0].view : st.pooled[b][0].view,
                (blk.scale == 1u) ? st.work[1].view : st.pooled[b][1].view,
            };
            const Block* prev = (b > 0u) ? &blocks_[b - 1u] : nullptr;
            const VkImageView prev_flow = (b > 0u) ? st.flow[b - 1u].view : pooled_view[0];
            const VkImageView prev_mask = (b > 0u) ? st.mask[b - 1u].view : pooled_view[0];

            VkDescriptorSet prep_set = VK_NULL_HANDLE;
            if (!alloc_set(kPrep, &prep_set)) {
                SetErr(out_error, "mihawkgen: AllocateDescriptorSets(prep) failed");
                Shutdown();
                return false;
            }
            write_set(prep_set, kPrep, {pooled_view[0], pooled_view[1], prev_flow, prev_mask, st.features[b][0].view});
            struct PrepPush {
                int32_t w, h, first;
                float t, ratio;
                int32_t radius;
            };
            const PrepPush pp{
                static_cast<int32_t>(blk.w), static_cast<int32_t>(blk.h), (b == 0u) ? 1 : 0,
                0.5f, prev ? (static_cast<float>(prev->scale) / static_cast<float>(blk.scale)) : 1.0f,
                static_cast<int32_t>(blk.radius)};
            add_pass(kPrep, pipelines_[kPrep], prep_set, blk.w, blk.h, &pp, sizeof(pp));

            uint32_t from = 0u;
            for (const Conv& c : blk.layers) {
                VkDescriptorSet cset = VK_NULL_HANDLE;
                if (!alloc_set(kConv, &cset)) {
                    SetErr(out_error, "mihawkgen: AllocateDescriptorSets(conv) failed");
                    Shutdown();
                    return false;
                }
                write_set(cset, kConv, {st.features[b][from].view, st.features[b][1u - from].view});
                VkPipeline cpipe = get_conv_pipeline(c, blk.w * blk.h);
                if (!cpipe) {
                    SetErr(out_error, "mihawkgen: CreateComputePipelines(conv) failed");
                    Shutdown();
                    return false;
                }
                const uint32_t push[4] = {blk.w, blk.h, c.weight_base, c.bias_base};
                add_pass(kConv, cpipe, cset, blk.w, blk.h, push, sizeof(push));
                from = 1u - from;
            }

            VkDescriptorSet upd_set = VK_NULL_HANDLE;
            if (!alloc_set(kUpdate, &upd_set)) {
                SetErr(out_error, "mihawkgen: AllocateDescriptorSets(update) failed");
                Shutdown();
                return false;
            }
            write_set(upd_set, kUpdate, {st.features[b][from].view, prev_flow, prev_mask, st.flow[b].view, st.mask[b].view});
            struct UpdatePush {
                int32_t w, h, first;
                float ratio;
            };
            const UpdatePush up{
                static_cast<int32_t>(blk.w), static_cast<int32_t>(blk.h), (b == 0u) ? 1 : 0,
                prev ? (static_cast<float>(prev->scale) / static_cast<float>(blk.scale)) : 1.0f};
            add_pass(kUpdate, pipelines_[kUpdate], upd_set, blk.w, blk.h, &up, sizeof(up));
        }

        // Pass 6: Full-resolution warp + blend + static-region-exact output pass.
        const Block& last = blocks_[block_count_ - 1u];
        for (uint32_t r = 0; r < kDescriptorRing; ++r) {
            if (!alloc_set(kFinal, &st.final_sets[r])) {
                SetErr(out_error, "mihawkgen: AllocateDescriptorSets(final) failed");
                Shutdown();
                return false;
            }
            write_set(st.final_sets[r], kFinal,
                      {st.work[0].view, st.work[1].view, st.flow[block_count_ - 1u].view,
                       st.mask[block_count_ - 1u].view, st.work[0].view, st.work[0].view});
        }
        struct FinalPush {
            int32_t w, h;
            float ww, wh, scale, t;
            int32_t crisp, sw, sh;
        };
        const FinalPush fp{
            static_cast<int32_t>(width_), static_cast<int32_t>(height_),
            static_cast<float>(work_w_), static_cast<float>(work_h_),
            static_cast<float>(last.scale), 0.5f, 0, 0, 0};
        add_pass(kFinal, pipelines_[kFinal], st.final_sets[0], width_, height_, &fp, sizeof(fp));
    }

    ready_ = true;
    return true;
}

void MihawkGenEngine::RecordGenerate(VkCommandBuffer cmd, uint32_t slot,
                                     VkImageView prev_color, VkImageView next_color,
                                     float t, VkImageView output_uav) {
    if (!ready_ || !ctx_ || slot >= slot_count_ || !prev_color || !next_color || !output_uav) {
        return;
    }
    const float clamped_t = std::clamp(t, 0.001f, 0.999f);
    SlotState& st = slots_[slot];

    if (!st.initialized) {
        std::vector<VkImageMemoryBarrier> bars;
        auto add_bar = [&](const Image& img, uint32_t layers) {
            VkImageMemoryBarrier b{};
            b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            b.srcAccessMask = 0u;
            b.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;
            b.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
            b.newLayout = VK_IMAGE_LAYOUT_GENERAL;
            b.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            b.image = img.image;
            b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, layers};
            bars.push_back(b);
        };
        for (const auto& img : st.work) add_bar(img, 1u);
        for (uint32_t b = 0; b < block_count_; ++b) {
            for (const auto& img : st.pooled[b]) add_bar(img, 1u);
            for (const auto& img : st.features[b]) add_bar(img, VK_REMAINING_ARRAY_LAYERS);
            add_bar(st.flow[b], 1u);
            add_bar(st.mask[b], 1u);
        }
        ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u,
                                 0u, nullptr, 0u, nullptr,
                                 static_cast<uint32_t>(bars.size()), bars.data());
        st.initialized = true;
    }

    const uint32_t ring = st.ring;
    st.ring = (ring + 1u) % kDescriptorRing;

    const VkImageView frames[2] = {prev_color, next_color};
    VkDescriptorImageInfo infos[5]{};
    VkWriteDescriptorSet writes[5]{};
    uint32_t wcnt = 0;
    auto bind_sampled = [&](VkDescriptorSet set, uint32_t binding, VkImageView view) {
        infos[wcnt] = {sampler_, view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[wcnt].dstSet = set;
        writes[wcnt].dstBinding = binding;
        writes[wcnt].descriptorCount = 1u;
        writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        writes[wcnt].pImageInfo = &infos[wcnt];
        ++wcnt;
    };
    for (uint32_t f = 0; f < 2u; ++f) {
        bind_sampled(st.down_sets[ring][f], 0u, frames[f]);
        bind_sampled(st.final_sets[ring], f, frames[f]);
    }
    infos[wcnt] = {VK_NULL_HANDLE, output_uav, VK_IMAGE_LAYOUT_GENERAL};
    writes[wcnt].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[wcnt].dstSet = st.final_sets[ring];
    writes[wcnt].dstBinding = 4u;
    writes[wcnt].descriptorCount = 1u;
    writes[wcnt].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[wcnt].pImageInfo = &infos[wcnt];
    ++wcnt;
    ctx_->UpdateDescriptorSets(ctx_->device, wcnt, writes, 0u, nullptr);

    VkMemoryBarrier mb{};
    mb.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

    for (const Pass& p : st.passes) {
        if (p.barrier_before) {
            ctx_->CmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                     VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0u,
                                     1u, &mb, 0u, nullptr, 0u, nullptr);
        }
        uint32_t push[16];
        std::memcpy(push, p.push, sizeof(push));
        if (p.kind == kPrep) {
            std::memcpy(&push[3], &clamped_t, sizeof(float));
        } else if (p.kind == kFinal) {
            std::memcpy(&push[5], &clamped_t, sizeof(float));
        }
        VkDescriptorSet set = p.set;
        if (p.kind == kDownsample) set = st.down_sets[ring][p.which];
        else if (p.kind == kFinal) set = st.final_sets[ring];
        ctx_->CmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
        ctx_->CmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                    pipeline_layouts_[p.kind], 0u, 1u, &set, 0u, nullptr);
        ctx_->CmdPushConstants(cmd, pipeline_layouts_[p.kind], VK_SHADER_STAGE_COMPUTE_BIT,
                               0u, p.push_size, push);
        ctx_->CmdDispatch(cmd, p.groups_x, p.groups_y, p.groups_z);
    }
}

} // namespace mariachii::gpu
