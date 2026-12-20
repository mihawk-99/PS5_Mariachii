#include "ui/ui_renderer.h"
#include "ui/assets.h"
#include "ui/avatars.h"
#include "ui/creator.h"
#include "ui/library.h"
#include "platform/ps5/log.h"
#include "ui/generated/font_atlas.h"
#include "ui/generated/mariachii_logo.h"
#include "ui/generated/ui_shaders_spv.h"

#include <zstd.h>

#include <algorithm>
#include <bitset>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <pthread.h>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wunused-function"
#pragma GCC diagnostic ignored "-Wunused-but-set-variable"
#pragma GCC diagnostic ignored "-Wsign-compare"
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#define STB_IMAGE_IMPLEMENTATION
#define STBI_NO_STDIO
#define STBI_NO_PSD
#define STBI_NO_GIF
#define STBI_NO_HDR
#define STBI_NO_PIC
#define STBI_NO_PNM
#define STBI_NO_LINEAR
#include <stb_image.h>
#pragma GCC diagnostic pop

#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif

namespace mariachii::ui {

namespace {

struct FontFace {
    const gen::BakedGlyph* glyphs;
    float size, ascent;
};

FontFace SelectFont(float px, bool bold) {
    if (!bold) return {gen::kFontMedGlyphs, gen::kFontMedPx, gen::kFontMedAscent};
    if (px < 52) return {gen::kFontBoldGlyphs, gen::kFontBoldPx, gen::kFontBoldAscent};
    return {gen::kFontDisplayGlyphs, gen::kFontDisplayPx, gen::kFontDisplayAscent};
}

// Consume one UTF-8 code point in both layout and painting, including at an ellipsis.
uint32_t NextGlyph(const char*& p) {
    const auto lead = static_cast<unsigned char>(*p++);
    if (lead < 128) return lead >= 32 && lead <= 126 ? lead - 32u : 0u;
    constexpr uint32_t fallback = '?' - 32;
    if (lead < 0xc2 || lead > 0xf4) return fallback;
    unsigned n = lead < 0xe0 ? 1 : lead < 0xf0 ? 2 : 3;
    uint32_t cp = lead & (0x3fu >> n);
    for (unsigned i = 0; i < n; ++i) {
        const auto next = static_cast<unsigned char>(*p);
        if ((next & 0xc0u) != 0x80u) return fallback;
        cp = (cp << 6u) | (next & 0x3fu);
        ++p;
    }
    if ((n == 2 && cp < 0x800) || n == 3) return fallback;
    if (cp == 0xa789 || cp == 0xff1a) return ':' - 32;
    if (cp >= 0xff01 && cp <= 0xff5e) return cp - 0xff01 + 1;
    const auto* end = std::end(gen::kFontCodepoints);
    const auto* match = std::lower_bound(std::begin(gen::kFontCodepoints) + 95, end, cp);
    if (match == end || *match != cp) return 0x10000u + cp;
    return static_cast<uint32_t>(match - gen::kFontCodepoints);
}

const TitleFont::Glyph* ExtraGlyph(const TitleFont& extra, uint32_t& index) {
    if (index < 0x10000) return nullptr;
    const auto it = extra.glyphs.find(index - 0x10000);
    if (it != extra.glyphs.end()) return &it->second;
    index = '?' - 32;
    return nullptr;
}

float Advance(const char*& p, const FontFace& font, const TitleFont& extra, float scale, float size) {
    auto index = NextGlyph(p);
    if (const auto* g = ExtraGlyph(extra, index)) return g->advance * size;
    return font.glyphs[index].advance * scale;
}

VkShaderModule MakeShader(gpu::VkContext* ctx, const uint32_t* code, size_t word_count) {
    VkShaderModuleCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    ci.codeSize = word_count * sizeof(uint32_t);
    ci.pCode = code;
    VkShaderModule mod = VK_NULL_HANDLE;
    if (ctx->CreateShaderModule(ctx->device, &ci, nullptr, &mod) != VK_SUCCESS) return VK_NULL_HANDLE;
    return mod;
}

} // namespace

bool UiRenderer::Init(gpu::VkContext* ctx) {
    if (initialized_) return true;
    if (!ctx || !ctx->device || !ctx->has_dynamic_rendering || !ctx->CreateDescriptorPool ||
        !ctx->AllocateDescriptorSets || !ctx->UpdateDescriptorSets || !ctx->CmdBindDescriptorSets) {
        platform::Log("ui_ren: FAIL missing VkContext / descriptor PFNs");
        return false;
    }
    ctx_ = ctx;

    // 1. Linear clamp sampler
    VkSamplerCreateInfo sci{};
    sci.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter = VK_FILTER_LINEAR;
    sci.minFilter = VK_FILTER_LINEAR;
    sci.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (ctx_->CreateSampler(ctx_->device, &sci, nullptr, &sampler_) != VK_SUCCESS) {
        Shutdown();
        return false;
    }

    // 2. Descriptor set layout (binding 0 = SSBO instances, binding 1 = combined image sampler)
    VkDescriptorSetLayoutBinding bindings[2]{};
    bindings[0].binding = 0;
    bindings[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    bindings[0].descriptorCount = 1;
    bindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
    bindings[1].binding = 1;
    bindings[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
    bindings[1].descriptorCount = 1;
    bindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.bindingCount = 2;
    dsl_ci.pBindings = bindings;
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dsl_ci, nullptr, &dsl_) != VK_SUCCESS) {
        Shutdown();
        return false;
    }

    // 3. Descriptor pool & sets
    const uint32_t total_sets = kFrameSlots * kMaxTextures;
    VkDescriptorPoolSize pool_sizes[2]{
        {VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total_sets},
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, total_sets},
    };
    VkDescriptorPoolCreateInfo dp_ci{};
    dp_ci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    dp_ci.maxSets = total_sets;
    dp_ci.poolSizeCount = 2;
    dp_ci.pPoolSizes = pool_sizes;
    if (ctx_->CreateDescriptorPool(ctx_->device, &dp_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        Shutdown();
        return false;
    }
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        std::vector<VkDescriptorSetLayout> layouts(kMaxTextures, dsl_);
        VkDescriptorSetAllocateInfo ds_ai{};
        ds_ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        ds_ai.descriptorPool = desc_pool_;
        ds_ai.descriptorSetCount = kMaxTextures;
        ds_ai.pSetLayouts = layouts.data();
        if (ctx_->AllocateDescriptorSets(ctx_->device, &ds_ai, desc_sets_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }

    // 4. Double-buffered instance SSBOs
    const size_t ibuf_bytes = static_cast<size_t>(kMaxInstances) * sizeof(UiInstance);
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        if (!inst_buf_[s].Init(ctx_, ibuf_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT)) {
            Shutdown();
            return false;
        }
    }

    // 5. Standalone command pools / buffers / fences / semaphores
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        VkCommandPoolCreateInfo cp_ci{};
        cp_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        cp_ci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        cp_ci.queueFamilyIndex = ctx_->graphics_queue_family;
        if (ctx_->CreateCommandPool(ctx_->device, &cp_ci, nullptr, &cmd_pools_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.commandPool = cmd_pools_[s];
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        if (ctx_->AllocateCommandBuffers(ctx_->device, &cb_ai, &cmd_bufs_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkFenceCreateInfo f_ci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, 0};
        if (ctx_->CreateFence(ctx_->device, &f_ci, nullptr, &fences_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkSemaphoreCreateInfo s_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        if (ctx_->CreateSemaphore(ctx_->device, &s_ci, nullptr, &img_avail_sems_[s]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }
    for (uint32_t i = 0; i < gpu::VkContext::kMaxSwapchainImages; ++i) {
        VkSemaphoreCreateInfo s_ci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        if (ctx_->CreateSemaphore(ctx_->device, &s_ci, nullptr, &render_done_sems_[i]) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }

    // 6. Pipelines (dynamic rendering onto swapchain_format)
    const VkFormat color_fmt = ctx_->swapchain_format;
    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_fmt;

    VkPipelineVertexInputStateCreateInfo vi{}; vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{}; ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{}; vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{}; rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{}; ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkDynamicState dyn_states[2] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO, nullptr, 0, 2, dyn_states};

    // 6a. Background pipeline
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_FRAGMENT_BIT, 0, 32};
        VkPipelineLayoutCreateInfo pl_ci{}; pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &pl_ci, nullptr, &bg_layout_) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkShaderModule vs = MakeShader(ctx_, gen::kUiBgVertSpv, sizeof(gen::kUiBgVertSpv) / 4);
        VkShaderModule fs = MakeShader(ctx_, gen::kUiBgFragSpv, sizeof(gen::kUiBgFragSpv) / 4);
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";

        VkPipelineColorBlendAttachmentState ba{};
        ba.colorWriteMask = 0xFu;
        VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &ba;

        VkGraphicsPipelineCreateInfo gp{}; gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rend_ci;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = bg_layout_;
        const VkResult r = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gp, nullptr, &bg_pipe_);
        if (vs) ctx_->DestroyShaderModule(ctx_->device, vs, nullptr);
        if (fs) ctx_->DestroyShaderModule(ctx_->device, fs, nullptr);
        if (r != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }

    // 6b. Instanced SDF Quad pipeline (alpha-blended)
    {
        VkPushConstantRange pcr{VK_SHADER_STAGE_VERTEX_BIT, 0, 16};
        VkPipelineLayoutCreateInfo pl_ci{}; pl_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl_ci.setLayoutCount = 1;
        pl_ci.pSetLayouts = &dsl_;
        pl_ci.pushConstantRangeCount = 1;
        pl_ci.pPushConstantRanges = &pcr;
        if (ctx_->CreatePipelineLayout(ctx_->device, &pl_ci, nullptr, &quad_layout_) != VK_SUCCESS) {
            Shutdown();
            return false;
        }
        VkShaderModule vs = MakeShader(ctx_, gen::kUiQuadVertSpv, sizeof(gen::kUiQuadVertSpv) / 4);
        VkShaderModule fs = MakeShader(ctx_, gen::kUiQuadFragSpv, sizeof(gen::kUiQuadFragSpv) / 4);
        VkPipelineShaderStageCreateInfo stages[2]{};
        stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
        stages[0].module = vs;
        stages[0].pName = "main";
        stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[1].module = fs;
        stages[1].pName = "main";

        VkPipelineColorBlendAttachmentState ba{};
        ba.blendEnable = VK_TRUE;
        ba.srcColorBlendFactor = VK_BLEND_FACTOR_SRC_ALPHA;
        ba.dstColorBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        ba.colorBlendOp = VK_BLEND_OP_ADD;
        ba.srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        ba.dstAlphaBlendFactor = VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA;
        ba.alphaBlendOp = VK_BLEND_OP_ADD;
        ba.colorWriteMask = 0xFu;
        VkPipelineColorBlendStateCreateInfo cb{}; cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
        cb.attachmentCount = 1;
        cb.pAttachments = &ba;

        VkGraphicsPipelineCreateInfo gp{}; gp.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gp.pNext = &rend_ci;
        gp.stageCount = 2;
        gp.pStages = stages;
        gp.pVertexInputState = &vi;
        gp.pInputAssemblyState = &ia;
        gp.pViewportState = &vp;
        gp.pRasterizationState = &rs;
        gp.pMultisampleState = &ms;
        gp.pColorBlendState = &cb;
        gp.pDynamicState = &dyn;
        gp.layout = quad_layout_;
        const VkResult r = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gp, nullptr, &quad_pipe_);
        if (vs) ctx_->DestroyShaderModule(ctx_->device, vs, nullptr);
        if (fs) ctx_->DestroyShaderModule(ctx_->device, fs, nullptr);
        if (r != VK_SUCCESS) {
            Shutdown();
            return false;
        }
    }

    // 7. Decompress & upload baked NotoSans font atlas (tex 0) and Mariachii logo (tex 1)
    {
        std::vector<uint8_t> raw(gen::kFontAtlasRawBytes);
        const size_t rc = ZSTD_decompress(raw.data(), raw.size(), gen::kFontAtlasZstd, sizeof(gen::kFontAtlasZstd));
        if (ZSTD_isError(rc) || rc != gen::kFontAtlasRawBytes ||
            !UploadTexture(kFontTexId, raw.data(), gen::kFontAtlasW, gen::kFontAtlasH, VK_FORMAT_R8_UNORM)) {
            platform::Log("ui_ren: FAIL uploading baked font atlas");
            Shutdown();
            return false;
        }
    }
    {
        std::vector<uint8_t> raw(gen::kMariachiiLogoRawBytes);
        const size_t rc = ZSTD_decompress(raw.data(), raw.size(), gen::kMariachiiLogoZstd, sizeof(gen::kMariachiiLogoZstd));
        logo_w_ = gen::kMariachiiLogoW;
        logo_h_ = gen::kMariachiiLogoH;
        if (ZSTD_isError(rc) || rc != gen::kMariachiiLogoRawBytes ||
            !UploadTexture(kLogoTexId, raw.data(), logo_w_, logo_h_, VK_FORMAT_R8G8B8A8_UNORM)) {
            platform::Log("ui_ren: FAIL uploading Mariachii logo");
            Shutdown();
            return false;
        }
    }

    queued_.reserve(1024);
    initialized_ = true;
    // The loader and optional full overlay share this mark after menu images are released.
    std::vector<uint8_t> mark;
    if (ReadAsset(kXMark, mark)) DecodeAndUpload(mark.data(), mark.size(), nullptr, 96, kXMarkTexId);
    platform::Log("ui_ren: init OK | RADV 1.4 SDF UI engine ready (font=%ux%u logo=%ux%u)",
                  gen::kFontAtlasW, gen::kFontAtlasH, logo_w_, logo_h_);
    return true;
}

void UiRenderer::WaitIdle() {
    if (!initialized_ || !ctx_) return;
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        if (fence_submitted_[s]) {
            ctx_->WaitFence(fences_[s]);
            fence_submitted_[s] = false;
        }
    }
}

void UiRenderer::Shutdown() {
    CloseStudio();
    if (!ctx_) return;
    if (ctx_->device && ctx_->DeviceWaitIdle) {
        ctx_->WaitDevice();
    }
    for (uint32_t i = 0; i < kMaxTextures; ++i) {
        if (textures_[i].view) ctx_->DestroyImageView(ctx_->device, textures_[i].view, nullptr);
        if (textures_[i].image) ctx_->DestroyImage(ctx_->device, textures_[i].image, nullptr);
        if (textures_[i].memory) ctx_->FreeMemory(ctx_->device, textures_[i].memory, nullptr);
        textures_[i] = {};
    }
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        inst_buf_[s].Shutdown();
        if (fences_[s]) ctx_->DestroyFence(ctx_->device, fences_[s], nullptr);
        if (img_avail_sems_[s]) ctx_->DestroySemaphore(ctx_->device, img_avail_sems_[s], nullptr);
        if (cmd_pools_[s]) ctx_->DestroyCommandPool(ctx_->device, cmd_pools_[s], nullptr);
        fences_[s] = VK_NULL_HANDLE;
        img_avail_sems_[s] = VK_NULL_HANDLE;
        cmd_pools_[s] = VK_NULL_HANDLE;
        cmd_bufs_[s] = VK_NULL_HANDLE;
        fence_submitted_[s] = false;
    }
    for (uint32_t i = 0; i < gpu::VkContext::kMaxSwapchainImages; ++i) {
        if (render_done_sems_[i]) ctx_->DestroySemaphore(ctx_->device, render_done_sems_[i], nullptr);
        render_done_sems_[i] = VK_NULL_HANDLE;
    }
    if (bg_pipe_) ctx_->DestroyPipeline(ctx_->device, bg_pipe_, nullptr);
    if (bg_layout_) ctx_->DestroyPipelineLayout(ctx_->device, bg_layout_, nullptr);
    if (quad_pipe_) ctx_->DestroyPipeline(ctx_->device, quad_pipe_, nullptr);
    if (quad_layout_) ctx_->DestroyPipelineLayout(ctx_->device, quad_layout_, nullptr);
    if (desc_pool_) ctx_->DestroyDescriptorPool(ctx_->device, desc_pool_, nullptr);
    if (dsl_) ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl_, nullptr);
    if (sampler_) ctx_->DestroySampler(ctx_->device, sampler_, nullptr);
    bg_pipe_ = VK_NULL_HANDLE;
    bg_layout_ = VK_NULL_HANDLE;
    quad_pipe_ = VK_NULL_HANDLE;
    quad_layout_ = VK_NULL_HANDLE;
    desc_pool_ = VK_NULL_HANDLE;
    dsl_ = VK_NULL_HANDLE;
    sampler_ = VK_NULL_HANDLE;
    tex_cache_.clear();
    title_font_ = {};
    first_cover_ = next_free_tex_ = kFirstDynamic;
    initialized_ = false;
    ctx_ = nullptr;
}

void UiRenderer::ClearCovers() {
    // Static menu assets precede the cover pool. The fixed artwork and blur
    // slots are outside it and can remain resident across a long library.
    for (uint32_t id = first_cover_; id < next_free_tex_; ++id) ReleaseImage(static_cast<int>(id));
    std::erase_if(tex_cache_, [&](const auto& kv) { return kv.second >= static_cast<int>(first_cover_); });
    next_free_tex_ = first_cover_;
}

void UiRenderer::ClearDynamicTextures(int32_t keep, int32_t wheel, int32_t background) {
    CloseStudio();
    if (!initialized_ || !ctx_) return;
    WaitIdle();
    if (ctx_->device && ctx_->DeviceWaitIdle) {
        ctx_->WaitDevice();
    }
    for (uint32_t i = kFirstDynamic; i < kMaxTextures; ++i) {
        const int32_t id = static_cast<int32_t>(i);
        if (id == keep || id == wheel || id == background) continue;
        if (textures_[i].view) ctx_->DestroyImageView(ctx_->device, textures_[i].view, nullptr);
        if (textures_[i].image) ctx_->DestroyImage(ctx_->device, textures_[i].image, nullptr);
        if (textures_[i].memory) ctx_->FreeMemory(ctx_->device, textures_[i].memory, nullptr);
        textures_[i] = {};
    }
    tex_cache_.clear();
    first_cover_ = next_free_tex_ = keep > kXMarkTexId ? static_cast<uint32_t>(keep + 1) : kFirstDynamic;
}

bool UiRenderer::CreateTexture(int32_t slot_id, uint32_t w, uint32_t h, VkFormat fmt, VkImageUsageFlags usage) {
    if (textures_[slot_id].image) WaitIdle();
    GpuTex& gt = textures_[slot_id];
    if (gt.view) ctx_->DestroyImageView(ctx_->device, gt.view, nullptr);
    if (gt.image) ctx_->DestroyImage(ctx_->device, gt.image, nullptr);
    if (gt.memory) ctx_->FreeMemory(ctx_->device, gt.memory, nullptr);
    gt = {};

    VkImageCreateInfo ici{}; ici.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    ici.imageType = VK_IMAGE_TYPE_2D;
    ici.format = fmt;
    ici.extent = {w, h, 1};
    ici.mipLevels = 1;
    ici.arrayLayers = 1;
    ici.samples = VK_SAMPLE_COUNT_1_BIT;
    ici.tiling = VK_IMAGE_TILING_OPTIMAL;
    ici.usage = usage | VK_IMAGE_USAGE_SAMPLED_BIT;
    ici.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    if (ctx_->CreateImage(ctx_->device, &ici, nullptr, &gt.image) != VK_SUCCESS) {
        ReleaseImage(slot_id);
        return false;
    }
    VkMemoryRequirements req{};
    ctx_->GetImageMemoryRequirements(ctx_->device, gt.image, &req);
    uint32_t mt = ctx_->FindMemoryType(req.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    if (mt == UINT32_MAX) mt = ctx_->FindMemoryType(req.memoryTypeBits, 0);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, nullptr, req.size, mt};
    if (ctx_->AllocateMemory(ctx_->device, &mai, nullptr, &gt.memory) != VK_SUCCESS ||
        ctx_->BindImageMemory(ctx_->device, gt.image, gt.memory, 0) != VK_SUCCESS) {
        ReleaseImage(slot_id);
        return false;
    }
    VkImageViewCreateInfo ivci{}; ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    ivci.image = gt.image;
    ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
    ivci.format = fmt;
    ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    if (ctx_->CreateImageView(ctx_->device, &ivci, nullptr, &gt.view) != VK_SUCCESS) {
        ReleaseImage(slot_id);
        return false;
    }
    gt.w = w;
    gt.h = h;
    return true;
}

bool UiRenderer::UploadTexture(int32_t slot_id, const uint8_t* pixels, uint32_t w, uint32_t h, VkFormat fmt) {
    if (!ctx_ || slot_id < 0 || static_cast<uint32_t>(slot_id) >= kMaxTextures || !pixels || w == 0 || h == 0) {
        return false;
    }
    const uint32_t bpp = (fmt == VK_FORMAT_R8_UNORM) ? 1u : 4u;
    const size_t bytes = static_cast<size_t>(w) * h * bpp;

    gpu::DeviceBumpBuffer staging;
    if (!staging.Init(ctx_, bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT)) return false;
    void* dst = nullptr;
    uint64_t gva = 0;
    if (!staging.Allocate(bytes, 16, &dst, &gva)) {
        staging.Shutdown();
        return false;
    }
    std::memcpy(dst, pixels, bytes);
    staging.FlushWritten();

    if (!CreateTexture(slot_id, w, h, fmt, VK_IMAGE_USAGE_TRANSFER_DST_BIT)) return false;
    auto& gt = textures_[slot_id];

    // One-shot upload on slot 0 cmd buffer
    WaitIdle();
    ctx_->ResetCommandPool(ctx_->device, cmd_pools_[0], 0);
    VkCommandBuffer cb = cmd_bufs_[0];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    ctx_->BeginCommandBuffer(cb, &bi);

    VkImageMemoryBarrier b1{}; b1.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b1.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b1.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    b1.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b1.image = gt.image;
    b1.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b1);

    VkBufferImageCopy reg{};
    reg.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
    reg.imageExtent = {w, h, 1};
    ctx_->CmdCopyBufferToImage(cb, staging.Handle(), gt.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &reg);

    VkImageMemoryBarrier b2{}; b2.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    b2.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
    b2.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    b2.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
    b2.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    b2.image = gt.image;
    b2.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &b2);

    ctx_->EndCommandBuffer(cb);
    ctx_->ResetFence(fences_[0]);
    VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
#ifndef MARIACHII_HOST_BUILD
    static bool s_kick_thread_pinned = false;
    if (!s_kick_thread_pinned) {
        // First vkQueueSubmit spawns radv_ps5_kick_body (sceAgcSuspendPoint); pin it onto CPU 12
        // (zero guest threads) at realtime priority 350 so guest CPU bursts never starve GPU kicks!
        scePthreadSetaffinity(pthread_self(), 1ull << 12);
        scePthreadSetprio(pthread_self(), 350);
    }
#endif
    const bool ok = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fences_[0]) == VK_SUCCESS;
    if (ok) ctx_->WaitFence(fences_[0]);
#ifndef MARIACHII_HOST_BUILD
    if (!s_kick_thread_pinned) {
        scePthreadSetaffinity(pthread_self(), 0x1FFFull);
        scePthreadSetprio(pthread_self(), 700);
        s_kick_thread_pinned = true;
    }
#endif
    staging.Shutdown();
    if (ok) {
        UpdateDescriptorForTex(slot_id);
    }
    return ok;
}

void UiRenderer::UpdateDescriptorForTex(int32_t tex_id) {
    if (!ctx_ || tex_id < 0 || static_cast<uint32_t>(tex_id) >= kMaxTextures) return;
    if (!textures_[tex_id].view) return;
    for (uint32_t s = 0; s < kFrameSlots; ++s) {
        VkDescriptorBufferInfo bi{inst_buf_[s].Handle(), 0, inst_buf_[s].Capacity()};
        VkDescriptorImageInfo ii{sampler_, textures_[tex_id].view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkWriteDescriptorSet w[2]{};
        w[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[0].dstSet = desc_sets_[s][tex_id];
        w[0].dstBinding = 0;
        w[0].descriptorCount = 1;
        w[0].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        w[0].pBufferInfo = &bi;
        w[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        w[1].dstSet = desc_sets_[s][tex_id];
        w[1].dstBinding = 1;
        w[1].descriptorCount = 1;
        w[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        w[1].pImageInfo = &ii;
        ctx_->UpdateDescriptorSets(ctx_->device, 2, w, 0, nullptr);
    }
}

int32_t UiRenderer::DecodeAndUpload(const uint8_t* bytes, size_t size, const char* cache_key,
                                    uint32_t max_dim, int32_t slot) {
    if (!initialized_ || !bytes || size == 0 || size > 16ull * 1024 * 1024) return -1;
    if (cache_key && cache_key[0]) {
        auto it = tex_cache_.find(cache_key);
        if (it != tex_cache_.end()) {
            const int32_t id = it->second;
            if (id >= 2 && static_cast<uint32_t>(id) < kMaxTextures && textures_[id].view != VK_NULL_HANDLE) {
                return id;
            }
            tex_cache_.erase(it);
        }
    }
    if (slot < 0 && next_free_tex_ >= static_cast<uint32_t>(kFriends)) {
        platform::Log("ui_ren: WARN cover texture slots full (%u/%u)", next_free_tex_, kMaxTextures);
        return -1;
    }

    int iw = 0, ih = 0, comp = 0;
    if (!stbi_info_from_memory(bytes, static_cast<int>(size), &iw, &ih, &comp) ||
        !ValidImageDimensions(iw, ih)) return -1;
    unsigned char* decoded = stbi_load_from_memory(bytes, static_cast<int>(size), &iw, &ih, &comp, 4);
    if (!decoded || !ValidImageDimensions(iw, ih)) {
        if (decoded) stbi_image_free(decoded);
        return -1;
    }

    uint32_t out_w = static_cast<uint32_t>(iw);
    uint32_t out_h = static_cast<uint32_t>(ih);
    std::vector<uint8_t> resized;
    const uint8_t* upload_ptr = decoded;

    // Downsample large user-supplied covers (> 512px) via crisp area-box filter to keep UI VRAM minimal.
    const uint32_t kMaxCoverDim = max_dim;
    if (out_w > kMaxCoverDim || out_h > kMaxCoverDim) {
        const float scale = static_cast<float>(kMaxCoverDim) / static_cast<float>(std::max(out_w, out_h));
        const uint32_t nw = std::max(1u, static_cast<uint32_t>(std::lround(out_w * scale)));
        const uint32_t nh = std::max(1u, static_cast<uint32_t>(std::lround(out_h * scale)));
        resized.resize(static_cast<size_t>(nw) * nh * 4u);
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t sy0 = (y * out_h) / nh;
            const uint32_t sy1 = std::max(sy0 + 1u, ((y + 1u) * out_h) / nh);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t sx0 = (x * out_w) / nw;
                const uint32_t sx1 = std::max(sx0 + 1u, ((x + 1u) * out_w) / nw);
                uint32_t r = 0, g = 0, b = 0, a = 0, cnt = 0;
                for (uint32_t sy = sy0; sy < sy1 && sy < out_h; ++sy) {
                    const uint8_t* row = decoded + static_cast<size_t>(sy) * out_w * 4u;
                    for (uint32_t sx = sx0; sx < sx1 && sx < out_w; ++sx) {
                        r += row[sx * 4u + 0u];
                        g += row[sx * 4u + 1u];
                        b += row[sx * 4u + 2u];
                        a += row[sx * 4u + 3u];
                        ++cnt;
                    }
                }
                if (cnt == 0) cnt = 1;
                uint8_t* dst = resized.data() + (static_cast<size_t>(y) * nw + x) * 4u;
                dst[0] = static_cast<uint8_t>(r / cnt);
                dst[1] = static_cast<uint8_t>(g / cnt);
                dst[2] = static_cast<uint8_t>(b / cnt);
                dst[3] = static_cast<uint8_t>(a / cnt);
            }
        }
        out_w = nw;
        out_h = nh;
        upload_ptr = resized.data();
    }

    const int32_t id = slot >= 0 ? slot : static_cast<int32_t>(next_free_tex_);
    const bool ok = UploadTexture(id, upload_ptr, out_w, out_h, VK_FORMAT_R8G8B8A8_UNORM);
    if (ok && (slot == kHero || max_dim == 512u)) SetEdgeColors(id, upload_ptr, out_w, out_h);
    stbi_image_free(decoded);
    if (!ok) return -1;
    if (slot < 0) ++next_free_tex_;
    if (cache_key && cache_key[0]) {
        tex_cache_[cache_key] = id;
    }
    return id;
}

int32_t UiRenderer::LoadImageFromMemory(const uint8_t* bytes, size_t size, const char* cache_key) {
    return DecodeAndUpload(bytes, size, cache_key);
}

int32_t UiRenderer::LoadImageTexture(const char* path) {
    if (!initialized_ || !path || !path[0]) return -1;
    auto it = tex_cache_.find(path);
    if (it != tex_cache_.end()) {
        const int32_t id = it->second;
        if (id >= 2 && static_cast<uint32_t>(id) < kMaxTextures && textures_[id].view != VK_NULL_HANDLE) {
            return id;
        }
        tex_cache_.erase(it);
    }
    FILE* fp = std::fopen(path, "rb");
    if (!fp) return -1;
    if (std::fseek(fp, 0, SEEK_END) != 0) { std::fclose(fp); return -1; }
    const long sz = std::ftell(fp);
    if (sz <= 0 || sz > 16L * 1024L * 1024L || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return -1;
    }
    std::vector<uint8_t> buf(static_cast<size_t>(sz));
    if (std::fread(buf.data(), 1, buf.size(), fp) != buf.size()) {
        std::fclose(fp);
        return -1;
    }
    std::fclose(fp);
    return DecodeAndUpload(buf.data(), buf.size(), path);
}

void UiRenderer::ReleaseImage(int32_t id) {
    if (!ctx_ || id < 2 || id >= static_cast<int32_t>(kMaxTextures)) return;
    auto& t = textures_[id];
    if (!t.image && !t.memory && !t.view) return;
    WaitIdle();
    if (t.view) ctx_->DestroyImageView(ctx_->device, t.view, nullptr);
    if (t.image) ctx_->DestroyImage(ctx_->device, t.image, nullptr);
    if (t.memory) ctx_->FreeMemory(ctx_->device, t.memory, nullptr);
    t = {};
}

int32_t UiRenderer::LoadAsset(const char* name) {
    const auto it = tex_cache_.find(name);
    if (it != tex_cache_.end()) return it->second;
    std::vector<uint8_t> bytes;
    if (!ReadAsset(name, bytes)) return -1;
    const auto id = DecodeAndUpload(bytes.data(), bytes.size(), name, 2048u);
    first_cover_ = next_free_tex_;
    return id;
}

void UiRenderer::SetEdgeColors(int32_t id, const uint8_t* upload_ptr, uint32_t out_w, uint32_t out_h) {
    // Two soft edge colors extend a square icon without stretching its lettering.
    auto sample_edge = [&](bool right) {
        uint32_t r = 0, g = 0, b = 0, a = 0;
        for (uint32_t row = 0; row < 32; ++row) {
            for (uint32_t col = 0; col < 8; ++col) {
                const auto y = (2 * row + 1) * out_h / 64;
                const auto u = (2 * col + 1) * out_w / 64;
                const auto x = right ? out_w - 1 - u : u;
                const auto* p = upload_ptr + (y * out_w + x) * 4;
                r += p[0] * p[3]; g += p[1] * p[3]; b += p[2] * p[3]; a += p[3];
            }
        }
        const float norm = 1.f / (std::max(1u, a) * 255.f);
        return Color{r * norm, g * norm, b * norm, a / (256.f * 255.f)};
    };
    textures_[id].left = sample_edge(false);
    textures_[id].right = sample_edge(true);
    // Vote in coarse hue buckets once, while the decoded pixels are still on the CPU.
    // Prefer a representative chromatic region over letterboxing or a white logo.
    struct Bin { float weight = 0, r = 0, g = 0, b = 0; };
    Bin hues[12]{};
    for (unsigned y = 0; y < 24; ++y) {
        for (unsigned x = 0; x < 40; ++x) {
            const auto* p = upload_ptr + 4 * (((2 * y + 1) * out_h / 48) * out_w + (2 * x + 1) * out_w / 80);
            const float r = p[0], g = p[1], b = p[2];
            const float hi = std::max({r, g, b}), delta = hi - std::min({r, g, b});
            if (p[3] < 150 || hi < 54 || delta < 25) continue;
            const float hue = hi == r ? (g - b) / delta : hi == g ? 2 + (b - r) / delta : 4 + (r - g) / delta;
            auto& bin = hues[static_cast<int>(hue * 2 + 12.5f) % 12];
            const float vote = std::sqrt(delta);
            bin.weight += vote;
            bin.r += r * vote;
            bin.g += g * vote;
            bin.b += b * vote;
        }
    }
    const auto& hit = *std::max_element(std::begin(hues), std::end(hues),
                                         [](const Bin& a, const Bin& b) { return a.weight < b.weight; });
    if (hit.weight > 0) {
        const float norm = 1.f / (255 * hit.weight);
        textures_[id].dominant = {hit.r * norm, hit.g * norm, hit.b * norm, 1};
    } else textures_[id].dominant = {0, 0, 0, 0};
}

bool UiRenderer::UploadEvent(int32_t slot, const UiBitmap& image) {
    if (!initialized_ || slot < kFriends || slot > kChristmas || !image.w || !image.h ||
        image.w > 1536 || image.h > 1536 || image.rgba.size() != size_t(image.w) * image.h * 4) return false;
    return UploadTexture(slot, image.rgba.data(), image.w, image.h, VK_FORMAT_R8G8B8A8_UNORM);
}

bool UiRenderer::UploadArtwork(int32_t id, const UiBitmap& image) {
    if (!initialized_ || id < kFirstArt || id >= kBackdrop) return false;
    if (!image.w || !image.h || image.w > 2048 || image.h > 2048 ||
        image.rgba.size() != size_t(image.w) * image.h * 4 ||
        !UploadTexture(id, image.rgba.data(), image.w, image.h, VK_FORMAT_R8G8B8A8_UNORM)) {
        ReleaseImage(id);
        return false;
    }
    if ((kHero - id) % 2 == 0) {
        SetEdgeColors(id, image.rgba.data(), image.w, image.h);
    } else {
        // Estimate the lettering's brightness without counting transparent padding.
        uint64_t luma = 0, weight = 0;
        for (size_t at = 0; at < image.rgba.size(); at += 16) {
            const auto* p = image.rgba.data() + at;
            luma += (54u * p[0] + 183u * p[1] + 19u * p[2]) * p[3];
            weight += p[3];
        }
        if (weight) textures_[id].logo_luma = luma / (weight * 256.f * 255.f);
    }
    return true;
}

bool UiRenderer::SetArtwork(int32_t id, const std::vector<uint8_t>& bytes) {
    if (id != kHero && id != kWheel) return false;
    if (bytes.empty() || DecodeAndUpload(bytes.data(), bytes.size(), nullptr, 2048u, id) != id) {
        ReleaseImage(id);
        return false;
    }
    return true;
}

float UiRenderer::Aspect(int32_t id) const {
    if (id < 0 || id >= static_cast<int32_t>(kMaxTextures) || !textures_[id].h) return 0;
    return static_cast<float>(textures_[id].w) / textures_[id].h;
}

bool UiRenderer::DrawStudio(const StudioView& view) {
    if (!initialized_) return false;
    draw_studio_ = studio_loaded_ = studio_.Prepare(*this, view);
    return draw_studio_;
}

void UiRenderer::CloseStudio() {
    if (studio_loaded_) studio_.Release(*this);
    draw_studio_ = studio_loaded_ = false;
}

void UiRenderer::BeginBuild() {
    draw_studio_ = false;
    blur_ = false;
    queued_.clear();
    draw_bg_ = false;
}

void UiRenderer::SetBackground(float time_sec, const float accent_a[3], const float accent_b[3], float intensity) {
    draw_bg_ = true;
    bg_push_[0] = accent_a[0];
    bg_push_[1] = accent_a[1];
    bg_push_[2] = accent_a[2];
    bg_push_[3] = time_sec;
    bg_push_[4] = accent_b[0];
    bg_push_[5] = accent_b[1];
    bg_push_[6] = accent_b[2];
    bg_push_[7] = intensity;
}

void UiRenderer::PushQuad(int32_t tex_id, const UiInstance& inst) {
    if (queued_.size() >= kMaxInstances) return;
    queued_.push_back({tex_id, inst});
}

void UiRenderer::DrawRect(float x, float y, float w, float h, float radius, Color fill, Color border, float border_px) {
    UiInstance q{};
    q.rect[0] = x; q.rect[1] = y; q.rect[2] = w; q.rect[3] = h;
    q.color0[0] = fill.r; q.color0[1] = fill.g; q.color0[2] = fill.b; q.color0[3] = fill.a;
    q.color1[0] = border.r; q.color1[1] = border.g; q.color1[2] = border.b; q.color1[3] = border.a;
    q.params[0] = radius;
    q.params[1] = border_px;
    q.params[2] = 0.0f;
    q.params[3] = 1.0f; // mode 1: solid + AA border
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawGradientRect(float x, float y, float w, float h, float radius, Color c0, Color c1,
                                  float dir, float stop) {
    UiInstance q{};
    q.rect[0] = x; q.rect[1] = y; q.rect[2] = w; q.rect[3] = h;
    q.color0[0] = c0.r; q.color0[1] = c0.g; q.color0[2] = c0.b; q.color0[3] = c0.a;
    q.color1[0] = c1.r; q.color1[1] = c1.g; q.color1[2] = c1.b; q.color1[3] = c1.a;
    q.params[0] = radius;
    q.params[1] = 1.f / std::clamp(stop, .001f, 1.f);
    q.params[2] = dir;
    q.params[3] = 0.0f; // mode 0: gradient rounded rect
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawShadow(float x, float y, float w, float h, float radius, Color color, float blur_px) {
    UiInstance q{};
    q.rect[0] = x; q.rect[1] = y; q.rect[2] = w; q.rect[3] = h;
    q.color0[0] = color.r; q.color0[1] = color.g; q.color0[2] = color.b; q.color0[3] = color.a;
    q.params[0] = radius;
    q.params[1] = 0.0f;
    q.params[2] = blur_px;
    q.params[3] = 2.0f; // mode 2: soft drop shadow
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawImage(int32_t tex_id, float x, float y, float w, float h, float radius, Color tint) {
    DrawRegion(tex_id, x, y, w, h, radius, 0.f, 0.f, 1.f, 1.f, tint);
}

void UiRenderer::DrawRegion(int32_t tex_id, float x, float y, float w, float h, float radius,
                            float u, float v, float u2, float v2, Color tint, float rotation) {
    if (tex_id < 0 || static_cast<uint32_t>(tex_id) >= kMaxTextures || !textures_[tex_id].view) return;
    UiInstance q{};
    q.rect[0] = x; q.rect[1] = y; q.rect[2] = w; q.rect[3] = h;
    q.uv[0] = u; q.uv[1] = v; q.uv[2] = u2; q.uv[3] = v2;
    q.color0[0] = tint.r; q.color0[1] = tint.g; q.color0[2] = tint.b; q.color0[3] = tint.a;
    q.params[0] = radius;
    q.params[1] = rotation;
    q.params[3] = 4.0f; // mode 4: rounded textured image
    PushQuad(tex_id, q);
}

Color UiRenderer::Dominant(int32_t id) const {
    return id >= 0 && id < kBackdrop && textures_[id].view ? textures_[id].dominant : Color{0, 0, 0, 0};
}

void UiRenderer::TransformFrom(size_t mark, float alpha, float dx, float dy, float scale, float cx, float cy) {
    alpha = std::clamp(alpha, 0.f, 1.f);
    if (!alpha) {
        if (mark < queued_.size()) queued_.resize(mark);
        return;
    }
    for (size_t i = mark; i < queued_.size(); ++i) {
        auto& q = queued_[i].inst;
        q.rect[0] = cx + (q.rect[0] - cx) * scale + dx;
        q.rect[1] = cy + (q.rect[1] - cy) * scale + dy;
        q.rect[2] *= scale;
        q.rect[3] *= scale;
        const int mode = static_cast<int>(q.params[3]);
        if (mode == 7 || mode == 8) q.params[0] *= alpha;
        else {
            q.color0[3] *= alpha;
            if (mode == 0 || mode == 1 || mode == 5 || mode == 11) q.color1[3] *= alpha;
            if (mode == 0 || mode == 1 || mode == 2 || mode == 4 || mode == 11) q.params[0] *= scale;
        }
    }
}

void UiRenderer::DrawPetal(float x, float y, float size, float angle, Color color, bool leaf) {
    UiInstance q{};
    q.rect[0] = x - size * .5f; q.rect[1] = y - size * .5f;
    q.rect[2] = q.rect[3] = size;
    std::memcpy(q.color0, &color, sizeof(color));
    q.params[0] = leaf ? 1.f : 0.f;
    q.params[1] = angle;
    q.params[3] = 10.f;
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawHills(float x, float y, float w, float h, Color far, Color near) {
    UiInstance q{};
    q.rect[0] = x; q.rect[1] = y; q.rect[2] = w; q.rect[3] = h;
    std::memcpy(q.color0, &far, sizeof(far));
    std::memcpy(q.color1, &near, sizeof(near));
    q.params[0] = 26.f;
    q.params[3] = 11.f;
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawPortrait(int texture, unsigned index, float cx, float cy, float size, float expression) {
    if (texture < 0 || texture >= kFirstArt || !textures_[texture].view) return;
    // Each portrait has its own eye positions. A zero radius marks an already closed pair.
    struct Eyes { float left, top, right, bottom, radius; };
    // Coordinates within one 256 px square. An eye at the corner is outside
    // the circular mask, so a wink animates only the open eye.
    constexpr auto at = [](float x, float y, float u, float v, float radius) {
        return Eyes{x / 256, y / 256, u / 256, v / 256, radius / 256};
    };
    static constexpr Eyes eyes[]{
        // Animals
        {.36f,.58f,.76f,.55f,.082f}, {.35f,.58f,.75f,.52f,.08f}, {.32f,.60f,.72f,.62f,.081f},
        {.20f,.44f,.80f,.36f,.09f}, {.34f,.58f,.75f,.52f,.075f}, {.32f,.47f,.73f,.54f,.075f},
        {.34f,.52f,.71f,.47f,.072f}, {.34f,.55f,.78f,.49f,.064f}, {0,0,0,0,0},
        {.31f,.49f,.76f,.55f,.069f}, {.32f,.45f,.72f,.42f,.072f}, {.35f,.52f,.79f,.49f,.088f},
        {.36f,.46f,.75f,.40f,.072f}, {.31f,.54f,.70f,.52f,.073f}, {.36f,.52f,.76f,.47f,.078f},
        {0,0,0,0,0}, {0,0,0,0,0}, {0,0,0,0,0}, {.39f,.55f,.75f,.49f,.063f},
        {.39f,.58f,.76f,.50f,.064f}, {.29f,.51f,.74f,.43f,.075f}, {.37f,.60f,.76f,.53f,.06f},
        {.31f,.57f,.77f,.49f,.087f}, {.32f,.51f,.72f,.54f,.096f},
        // Fiesta
        at(93,114,179,113,16), at(82,143,168,172,16), at(93,122,171,119,15), at(87,119,179,116,17),
        at(90,126,0,0,17), at(81,109,176,129,17), at(92,119,179,107,16), at(78,118,191,112,20),
        at(89,111,0,0,16), at(79,141,184,139,17), at(68,151,148,152,14), at(101,107,0,0,13),
        {}, at(114,148,0,0,18), {}, at(91,130,179,129,16),
        {}, at(82,154,170,158,14), at(96,107,177,121,15), at(86,119,170,116,15),
        at(106,111,157,104,10), at(93,110,168,109,14), {}, {},
        // Little Legends
        at(108,139,194,128,17), {}, at(90,120,193,102,19), at(0,0,188,125,16),
        at(98,142,196,121,17), at(100,148,174,131,12), at(0,0,192,115,15), {},
        at(94,113,199,102,18), at(108,146,188,133,16), {}, at(98,127,194,111,17),
        at(104,105,181,82,16), {}, at(106,127,190,112,16), {},
        at(0,0,198,105,15), at(108,144,194,123,15), {}, at(0,0,187,99,15),
        {}, {}, {}, at(112,153,207,138,17),
        // Snack Friends
        at(83,166,193,159,18), {}, at(94,145,193,131,18), at(97,163,203,149,19),
        at(81,141,0,0,18), at(85,112,190,111,18), at(86,162,194,156,18), at(74,150,189,144,18),
        {}, at(76,141,174,144,16), at(82,126,0,0,16), at(91,95,182,94,15),
        at(94,130,192,118,18), at(92,158,188,145,16), at(95,80,0,0,14), at(71,142,183,140,19),
        {}, at(73,144,0,0,17), at(81,151,186,150,17), {},
        at(78,143,194,126,19), at(87,130,0,0,17), at(90,142,182,136,16), at(64,147,163,147,16),
        // Space Buddies
        at(92,123,184,110,18), at(75,137,188,133,23), at(74,130,0,0,18), at(93,128,179,121,17),
        at(86,126,175,115,17), at(112,105,165,117,11), {}, at(90,125,188,109,16),
        {}, at(98,108,166,106,11), {}, at(97,110,183,91,16),
        at(53,156,0,0,15), {}, {}, {},
        at(91,121,0,0,18), at(97,129,184,119,17), {}, at(84,128,189,103,20),
        {}, at(107,108,173,108,13), at(71,134,184,130,22), at(94,127,0,0,14),
    };
    static_assert(std::size(eyes) == kAvatarCount);
    if (index >= std::size(eyes)) return;
    const auto& e = eyes[index];
    const auto cell = index % kAvatarsPerGroup;
    constexpr float du = 1.f / kAvatarColumns, dv = 1.f / kAvatarRows;
    const float u = (cell % kAvatarColumns) * du, v = (cell / kAvatarColumns) * dv;
    UiInstance q{};
    q.rect[0] = cx - size * .5f; q.rect[1] = cy - size * .5f; q.rect[2] = q.rect[3] = size;
    q.uv[0] = u + .0005f; q.uv[1] = v + .0005f; q.uv[2] = u + du - .0005f; q.uv[3] = v + dv - .0005f;
    q.color0[3] = 1;
    q.color1[0] = e.left; q.color1[1] = e.top; q.color1[2] = e.right; q.color1[3] = e.bottom;
    q.params[1] = e.radius;
    q.params[2] = expression;
    q.params[3] = 9;
    PushQuad(texture, q);
}

void UiRenderer::DrawIcon(UiIcon icon, float cx, float cy, float size, Color fg, Color bg, float extra) {
    UiInstance q{};
    q.rect[0] = cx - size * 0.5f;
    q.rect[1] = cy - size * 0.5f;
    q.rect[2] = size;
    q.rect[3] = size;
    q.color0[0] = fg.r; q.color0[1] = fg.g; q.color0[2] = fg.b; q.color0[3] = fg.a;
    q.color1[0] = bg.r; q.color1[1] = bg.g; q.color1[2] = bg.b; q.color1[3] = bg.a;
    q.params[0] = size * 0.5f;
    q.params[1] = static_cast<float>(static_cast<uint32_t>(icon));
    q.params[2] = extra;
    q.params[3] = 5.0f; // mode 5: vector SDF icon
    PushQuad(kFontTexId, q);
}

void UiRenderer::DrawLine(float x0, float y0, float x1, float y1, float thickness, Color color) {
    const float dx = x1 - x0;
    const float dy = y1 - y0;
    const float len = std::sqrt(dx * dx + dy * dy);
    if (len < 0.5f) return;
    if (std::fabs(dy) < 0.5f) {
        DrawRect(std::min(x0, x1), y0 - thickness * 0.5f, std::fabs(dx), thickness, thickness * 0.5f, color);
        return;
    }
    if (std::fabs(dx) < 0.5f) {
        DrawRect(x0 - thickness * 0.5f, std::min(y0, y1), thickness, std::fabs(dy), thickness * 0.5f, color);
        return;
    }
    // Smooth stepped dots for angled sparkline segments (keeps everything inside 1 draw call)
    const int steps = std::clamp(static_cast<int>(len / std::max(thickness * 0.65f, 1.5f)), 2, 16);
    for (int i = 0; i <= steps; ++i) {
        const float t = static_cast<float>(i) / static_cast<float>(steps);
        const float px = x0 + dx * t;
        const float py = y0 + dy * t;
        DrawRect(px - thickness * 0.5f, py - thickness * 0.5f, thickness, thickness, thickness * 0.5f, color);
    }
}

bool UiRenderer::HasTitleGlyph(uint32_t codepoint) const {
    return std::binary_search(std::begin(gen::kFontCodepoints), std::end(gen::kFontCodepoints), codepoint) ||
           title_font_.glyphs.contains(codepoint);
}

bool UiRenderer::HasGlyphs(const char* text) const {
    while (*text) {
        const auto glyph = NextGlyph(text);
        if (glyph >= 0x10000 && !title_font_.glyphs.contains(glyph - 0x10000)) return false;
    }
    return true;
}

void UiRenderer::PrepareTitles(const GameLibrary& lib, unsigned interface_language,
                               bool show_language_picker) {
    const auto& locale = kInterfaceLanguages[SafeInterface(interface_language)];
    const auto ui = loader::LanguageTag(locale.tag);
    TitleFont next;
    const auto cjk = [](unsigned n) { return n == 2 || (n >= 12 && n <= 14); };
    next.language = cjk(ui) ? ui : 0;
    std::bitset<65536> seen;
    auto collect = [&](const char* p) {
        while (*p && next.codes.size() < 4096) {
            auto glyph = NextGlyph(p);
            if (glyph < 0x10000) continue;
            const auto cp = glyph - 0x10000;
            if (cp < seen.size() && !seen[cp]) {
                seen[cp] = true;
                next.codes.push_back(cp);
            }
        }
    };
    collect(locale.native);
    for (const char* name : kGameLanguageNames) collect(name);
    EachLabel(interface_language, collect);
    if (show_language_picker)
        for (const auto& lang : kInterfaceLanguages) collect(lang.native);
    for (const auto& t : lib.Entries()) collect(t.title.c_str());
    for (const auto& t : lib.Entries()) {
        collect(t.publisher.c_str());
        collect(t.details.studio.c_str());
        collect(t.details.genre.c_str());
        collect(t.details.overview.c_str());
    }
    std::sort(next.codes.begin(), next.codes.end());
    if (next.codes == title_font_.codes && next.language == title_font_.language) return;
    std::vector<uint8_t> pixels;
    if (next.codes.empty()) {
        ReleaseImage(kTitleFontTexId);
    } else if (!next.Bake(pixels) ||
               !UploadTexture(kTitleFontTexId, pixels.data(), next.width, next.height, VK_FORMAT_R8_UNORM)) {
        platform::Log("ui_font: missing supplemental title font");
        next.glyphs.clear();
    } else {
        platform::Log("ui_font: extra glyphs=%zu requested=%zu atlas=%ux%u",
                      next.glyphs.size(), next.codes.size(), next.width, next.height);
    }
    title_font_ = std::move(next);
}

float UiRenderer::MeasureText(const char* text, float px_size, bool bold) const {
    if (!text || !text[0]) return 0.0f;
    const auto font = SelectFont(px_size, bold);
    const float scale = px_size / font.size;
    float w = 0.0f;
    for (const char* p = text; *p;) w += Advance(p, font, title_font_, scale, px_size);
    return w;
}

void UiRenderer::DrawText(float x, float y, const char* text, float px_size, Color color,
                          bool bold, TextAlign align, float max_w) {
    if (!text || !text[0]) return;
    const auto font = SelectFont(px_size, bold);
    const float scale = px_size / font.size;
    const float inv_w = 1.0f / static_cast<float>(gen::kFontAtlasW);
    const float inv_h = 1.0f / static_cast<float>(gen::kFontAtlasH);

    // Optional ellipsis truncation when max_w > 0
    std::string truncated;
    const char* s = text;
    if (max_w > 0.0f && MeasureText(text, px_size, bold) > max_w) {
        const float ell_w = MeasureText("...", px_size, bold);
        float cur = 0.0f;
        for (const char* p = text; *p;) {
            const char* begin = p;
            const float adv = Advance(p, font, title_font_, scale, px_size);
            if (cur + adv + ell_w > max_w) break;
            truncated.append(begin, p);
            cur += adv;
        }
        truncated += "...";
        s = truncated.c_str();
    }

    float pen_x = x;
    if (align != TextAlign::Left) {
        const float tw = MeasureText(s, px_size, bold);
        if (align == TextAlign::Center) pen_x -= tw * 0.5f;
        else if (align == TextAlign::Right) pen_x -= tw;
    }
    const float baseline = y + font.ascent * scale;

    for (const char* p = s; *p;) {
        auto index = NextGlyph(p);
        if (const auto* ext = ExtraGlyph(title_font_, index)) {
            if (ext->width > 0 && ext->height > 0) {
                UiInstance q{};
                q.rect[0] = pen_x + ext->x * px_size;
                q.rect[1] = baseline + ext->y * px_size;
                q.rect[2] = ext->width * px_size;
                q.rect[3] = ext->height * px_size;
                q.uv[0] = ext->u0; q.uv[1] = ext->v0; q.uv[2] = ext->u1; q.uv[3] = ext->v1;
                q.color0[0] = color.r; q.color0[1] = color.g; q.color0[2] = color.b; q.color0[3] = color.a;
                q.params[3] = 3.f;
                PushQuad(kTitleFontTexId, q);
            }
            pen_x += ext->advance * px_size;
            continue;
        }
        const auto& g = font.glyphs[index];
        if (g.x1 > g.x0 && g.y1 > g.y0) {
            UiInstance q{};
            q.rect[0] = pen_x + g.xoff * scale;
            q.rect[1] = baseline + g.yoff * scale;
            q.rect[2] = static_cast<float>(g.x1 - g.x0) * scale;
            q.rect[3] = static_cast<float>(g.y1 - g.y0) * scale;
            q.uv[0] = static_cast<float>(g.x0) * inv_w;
            q.uv[1] = static_cast<float>(g.y0) * inv_h;
            q.uv[2] = static_cast<float>(g.x1) * inv_w;
            q.uv[3] = static_cast<float>(g.y1) * inv_h;
            q.color0[0] = color.r; q.color0[1] = color.g; q.color0[2] = color.b; q.color0[3] = color.a;
            q.params[3] = 3.0f; // mode 3: font glyph
            PushQuad(kFontTexId, q);
        }
        pen_x += g.advance * scale;
    }
}

void UiRenderer::FlushInstancesToSlot(
    uint32_t slot, std::vector<std::pair<int32_t, std::pair<uint32_t, uint32_t>>>& runs) {
    runs.clear();
    if (queued_.empty()) return;
    auto& buf = inst_buf_[slot];
    buf.Reset();
    void* dst_raw = nullptr;
    uint64_t gva = 0;
    const size_t n = std::min<size_t>(queued_.size(), kMaxInstances);
    if (!buf.Allocate(n * sizeof(UiInstance), 16, &dst_raw, &gva)) return;
    auto* dst = static_cast<UiInstance*>(dst_raw);
    for (size_t i = 0; i < n; ++i) {
        dst[i] = queued_[i].inst;
        if (runs.empty() || runs.back().first != queued_[i].tex_id) {
            runs.push_back({queued_[i].tex_id, {static_cast<uint32_t>(i), 1u}});
        } else {
            ++runs.back().second.second;
        }
    }
    buf.FlushWritten();
}

void UiRenderer::RecordOverlayPass(VkCommandBuffer cb, VkImageView target_view,
                                   uint32_t target_w, uint32_t target_h, uint32_t frame_slot) {
    if (!initialized_ || !cb || !target_view || queued_.empty()) return;
    const uint32_t slot = frame_slot % kFrameSlots;
    std::vector<std::pair<int32_t, std::pair<uint32_t, uint32_t>>> runs;
    FlushInstancesToSlot(slot, runs);
    if (runs.empty()) return;

    VkRenderingAttachmentInfo ca{}; ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    ca.imageView = target_view;
    ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    ca.loadOp = VK_ATTACHMENT_LOAD_OP_LOAD;
    ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo ri{}; ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
    ri.renderArea = {{0, 0}, {target_w, target_h}};
    ri.layerCount = 1;
    ri.colorAttachmentCount = 1;
    ri.pColorAttachments = &ca;
    ctx_->CmdBeginRendering(cb, &ri);

    VkViewport vp{0.0f, 0.0f, static_cast<float>(target_w), static_cast<float>(target_h), 0.0f, 1.0f};
    VkRect2D sc{{0, 0}, {target_w, target_h}};
    ctx_->CmdSetViewport(cb, 0, 1, &vp);
    ctx_->CmdSetScissor(cb, 0, 1, &sc);
    ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, quad_pipe_);

    struct ScreenPush { float inv_w, inv_h; uint32_t base_inst, pad0; };
    for (const auto& run : runs) {
        const int32_t tid = run.first;
        const uint32_t first = run.second.first;
        const uint32_t count = run.second.second;
        if (tid < 0 || static_cast<uint32_t>(tid) >= kMaxTextures) continue;
        ctx_->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, quad_layout_, 0, 1,
                                    &desc_sets_[slot][tid], 0, nullptr);
        ScreenPush sp{1.0f / static_cast<float>(kVirtualW), 1.0f / static_cast<float>(kVirtualH), first, 0u};
        ctx_->CmdPushConstants(cb, quad_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(sp), &sp);
        ctx_->CmdDraw(cb, 6, count, 0, 0);
    }

    ctx_->CmdEndRendering(cb);
}

void UiRenderer::DrawGameLogo(int32_t id, float x, float y, float w, float h, bool dark) {
    if (id < kFirstArt || id >= kBackdrop || !textures_[id].view || w < 1 || h < 1) return;
    const float luma = textures_[id].logo_luma;
    const float contrast = std::clamp(((dark ? 1.f - luma : luma) - .42f) * 3.5f, 0.f, 1.f);
    const Color edge = dark ? Color::Hex(0xf5f9ff, .12f + .73f * contrast)
                            : Color::Hex(0x081c34, .23f + .75f * contrast);
    constexpr float pad = 14;
    UiInstance q{};
    q.rect[0] = x - pad; q.rect[1] = y - pad; q.rect[2] = w + pad * 2; q.rect[3] = h + pad * 2;
    q.uv[0] = -pad / w; q.uv[1] = -pad / h; q.uv[2] = 1 + pad / w; q.uv[3] = 1 + pad / h;
    std::memcpy(q.color0, &edge, sizeof(q.color0));
    q.params[1] = 1.f / w;
    q.params[2] = 1.f / h;
    q.params[0] = 1.f; // group opacity
    q.params[3] = 8.f;
    PushQuad(id, q);
}

void UiRenderer::DrawCoverBackground(int32_t id, float center_x) {
    const float aspect = Aspect(id);
    if (aspect <= 0) return;
    const float h = 735, w = h * aspect;
    const auto& tex = textures_[id];
    UiInstance q{};
    q.rect[2] = kVirtualW;
    q.rect[3] = 840;
    q.uv[0] = .5f - center_x / w;
    q.uv[1] = .5f - 342.f / h;
    q.uv[2] = q.uv[0] + q.rect[2] / w;
    q.uv[3] = q.uv[1] + q.rect[3] / h;
    std::memcpy(q.color0, &tex.left, sizeof(q.color0));
    std::memcpy(q.color1, &tex.right, sizeof(q.color1));
    q.params[0] = 1.f;
    q.params[3] = 7.f;
    PushQuad(id, q);
}

void UiRenderer::BlurBackdrop() {
    if (draw_studio_ || blur_ || queued_.empty() || queued_.size() + kBlurPasses > kMaxInstances) return;
    // Keep the full scene until the area filter has integrated the small type and fine edges.
    // Each in-flight frame owns all four targets. There is no readback or feedback loop.
    for (uint32_t pass = 0; pass < kBlurPasses; ++pass) {
        const uint32_t scale = pass == 0 ? 1 : 4;
        for (uint32_t slot = 0; slot < kFrameSlots; ++slot) {
            const int32_t id = kBackdrop + pass * kFrameSlots + slot;
            if (textures_[id].view) continue;
            if (!CreateTexture(id, kVirtualW / scale, kVirtualH / scale, ctx_->swapchain_format,
                               VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT)) return;
            UpdateDescriptorForTex(id);
        }
    }
    // Each full-screen quad samples the previous pass, with the final one behind the dialog.
    for (uint32_t pass = 0; pass < kBlurPasses; ++pass) {
        UiInstance q{};
        q.rect[2] = kVirtualW;
        q.rect[3] = kVirtualH;
        q.uv[2] = q.uv[3] = 1.f;
        q.params[1] = static_cast<float>(pass);
        q.params[3] = 6.f;
        PushQuad(kBackdrop + pass * kFrameSlots, q);
    }
    blur_ = true;
}

void UiRenderer::RecordMenu(VkCommandBuffer cb, VkImageView swap_view, uint32_t slot) {
    std::vector<std::pair<int32_t, std::pair<uint32_t, uint32_t>>> runs;
    FlushInstancesToSlot(slot, runs);
    if (draw_studio_) studio_.Record(*this, cb, slot, swap_view);
    auto paint = [&](VkImageView target, uint32_t W, uint32_t H, auto first, auto last) {
        VkRenderingAttachmentInfo ca{}; ca.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
        ca.imageView = target;
        ca.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        ca.loadOp = draw_studio_ ? VK_ATTACHMENT_LOAD_OP_LOAD : VK_ATTACHMENT_LOAD_OP_CLEAR;
        ca.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
        ca.clearValue.color.float32[0] = 0.04f;
        ca.clearValue.color.float32[1] = 0.045f;
        ca.clearValue.color.float32[2] = 0.068f;
        ca.clearValue.color.float32[3] = 1.0f;

        VkRenderingInfo ri{}; ri.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
        ri.renderArea = {{0, 0}, {W, H}};
        ri.layerCount = 1;
        ri.colorAttachmentCount = 1;
        ri.pColorAttachments = &ca;
        ctx_->CmdBeginRendering(cb, &ri);

        VkViewport vp{0.0f, 0.0f, static_cast<float>(W), static_cast<float>(H), 0.0f, 1.0f};
        VkRect2D sc{{0, 0}, {W, H}};
        ctx_->CmdSetViewport(cb, 0, 1, &vp);
        ctx_->CmdSetScissor(cb, 0, 1, &sc);

        if (draw_bg_ && !draw_studio_ && first == runs.begin()) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, bg_pipe_);
            ctx_->CmdPushConstants(cb, bg_layout_, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(bg_push_), bg_push_);
            ctx_->CmdDraw(cb, 3, 1, 0, 0);
        }

        if (first != last) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, quad_pipe_);
            struct ScreenPush { float inv_w, inv_h; uint32_t base_inst, pad0; };
            for (auto it = first; it != last; ++it) {
                const auto& run = *it;
                const bool backdrop = run.first >= kBackdrop && run.first < static_cast<int32_t>(kMaxTextures - 1);
                const int32_t tid = backdrop ? run.first + static_cast<int32_t>(slot) : run.first;
                if (tid < 0 || static_cast<uint32_t>(tid) >= kMaxTextures) continue;
                ctx_->CmdBindDescriptorSets(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, quad_layout_, 0, 1,
                                            &desc_sets_[slot][tid], 0, nullptr);
                ScreenPush sp{1.0f / static_cast<float>(kVirtualW), 1.0f / static_cast<float>(kVirtualH),
                              run.second.first, 0u};
                ctx_->CmdPushConstants(cb, quad_layout_, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(sp), &sp);
                ctx_->CmdDraw(cb, 6, run.second.second, 0, 0);
            }
        }

        ctx_->CmdEndRendering(cb);
    };

    auto first = runs.begin();
    if (blur_ && !runs.empty()) {
        auto split = std::find_if(first, runs.end(), [](const auto& run) { return run.first == kBackdrop; });
        for (uint32_t pass = 0; pass < kBlurPasses && split != runs.end(); ++pass, ++split) {
            const auto& image = textures_[split->first + slot];
            VkImageMemoryBarrier barrier{};
            barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
            barrier.srcQueueFamilyIndex = barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
            barrier.image = image.image;
            barrier.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
            barrier.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
            barrier.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                     VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &barrier);
            paint(image.view, image.w, image.h, first, split);
            barrier.oldLayout = barrier.newLayout;
            barrier.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            barrier.srcAccessMask = barrier.dstAccessMask;
            barrier.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
            ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                     0, 0, nullptr, 0, nullptr, 1, &barrier);
            first = split;
        }
    }
    paint(swap_view, ctx_->swapchain_extent.width, ctx_->swapchain_extent.height, first, runs.end());
}

bool UiRenderer::PresentStandaloneFrame(const char* capture_ppm_path) {
    if (!initialized_ || !ctx_ || !ctx_->has_swapchain) return false;
    const uint32_t slot = standalone_slot_;
    standalone_slot_ = (standalone_slot_ + 1u) % kFrameSlots;

    if (fence_submitted_[slot]) {
        ctx_->WaitFence(fences_[slot]);
        fence_submitted_[slot] = false;
    }

    uint32_t swap_idx = 0;
    if (ctx_->AcquireNextImageKHR(ctx_->device, ctx_->swapchain, 5'000'000'000ull,
                                  img_avail_sems_[slot], VK_NULL_HANDLE, &swap_idx) != VK_SUCCESS) {
        return false;
    }

    ctx_->ResetCommandPool(ctx_->device, cmd_pools_[slot], 0);
    VkCommandBuffer cb = cmd_bufs_[slot];
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr, VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
    ctx_->BeginCommandBuffer(cb, &bi);

    VkImage swap_img = ctx_->swapchain_images[swap_idx];
    VkImageView swap_view = ctx_->swapchain_views[swap_idx];
    const uint32_t W = ctx_->swapchain_extent.width;
    const uint32_t H = ctx_->swapchain_extent.height;

    VkImageMemoryBarrier to_att{}; to_att.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
    to_att.dstAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
    to_att.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
    to_att.newLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    to_att.image = swap_img;
    to_att.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
    ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT,
                             0, 0, nullptr, 0, nullptr, 1, &to_att);

    RecordMenu(cb, swap_view, slot);

    gpu::DeviceBumpBuffer rb_buf;
#ifdef MARIACHII_PUBLIC_BUILD
    constexpr bool do_cap = false;
#else
    const bool do_cap = (capture_ppm_path != nullptr && capture_ppm_path[0] != '\0');
#endif
    if (do_cap && rb_buf.Init(ctx_, static_cast<size_t>(W) * H * 4u, VK_BUFFER_USAGE_TRANSFER_DST_BIT)) {
        VkImageMemoryBarrier to_src{}; to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_src.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_src.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_src.image = swap_img;
        to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_src);

        VkBufferImageCopy cp{};
        cp.imageSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        cp.imageExtent = {W, H, 1};
        ctx_->CmdCopyImageToBuffer(cb, swap_img, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, rb_buf.Handle(), 1, &cp);

        VkImageMemoryBarrier to_pres{}; to_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_pres.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
        to_pres.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
        to_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_pres.image = swap_img;
        to_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_pres);
    } else {
        VkImageMemoryBarrier to_pres{}; to_pres.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
        to_pres.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
        to_pres.oldLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
        to_pres.newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR;
        to_pres.image = swap_img;
        to_pres.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
        ctx_->CmdPipelineBarrier(cb, VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT,
                                 0, 0, nullptr, 0, nullptr, 1, &to_pres);
    }

    ctx_->EndCommandBuffer(cb);

    ctx_->ResetFence(fences_[slot]);
    VkPipelineStageFlags wait_stage = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COLOR_ATTACHMENT_OUTPUT_BIT;
    VkSemaphore pres_sem = render_done_sems_[swap_idx % gpu::VkContext::kMaxSwapchainImages];
    VkSubmitInfo si{}; si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
    si.waitSemaphoreCount = 1;
    si.pWaitSemaphores = &img_avail_sems_[slot];
    si.pWaitDstStageMask = &wait_stage;
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cb;
    si.signalSemaphoreCount = 1;
    si.pSignalSemaphores = &pres_sem;

    if (ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fences_[slot]) != VK_SUCCESS) {
        rb_buf.Shutdown();
        return false;
    }

    VkPresentInfoKHR pi{}; pi.sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores = &pres_sem;
    pi.swapchainCount = 1;
    pi.pSwapchains = &ctx_->swapchain;
    pi.pImageIndices = &swap_idx;

#ifndef MARIACHII_HOST_BUILD
    if (!flip_thread_pinned_) {
        // Ensure wsi_common_videoout's flip thread spawns on CPU 5 at realtime priority 350!
        scePthreadSetaffinity(pthread_self(), 1ull << 5);
        scePthreadSetprio(pthread_self(), 350);
    }
#endif
    const bool ok = (ctx_->QueuePresentKHR(ctx_->graphics_queue, &pi) == VK_SUCCESS);
#ifndef MARIACHII_HOST_BUILD
    if (!flip_thread_pinned_) {
        scePthreadSetaffinity(pthread_self(), 0x1FFFull);
        scePthreadSetprio(pthread_self(), 700);
        flip_thread_pinned_ = true;
    }
#endif

    if (do_cap && rb_buf.MappedBase() != nullptr) {
        ctx_->WaitFence(fences_[slot]);
        if (FILE* f = std::fopen(capture_ppm_path, "wb")) {
            const uint32_t sw = W / 2u;
            const uint32_t sh = H / 2u;
            std::fprintf(f, "P6\n%u %u\n255\n", sw, sh);
            const auto* px = reinterpret_cast<const uint32_t*>(rb_buf.MappedBase());
            const bool is_bgra = (ctx_->swapchain_format == VK_FORMAT_B8G8R8A8_UNORM ||
                                  ctx_->swapchain_format == VK_FORMAT_B8G8R8A8_SRGB);
            std::vector<uint8_t> row(sw * 3u);
            for (uint32_t y = 0; y < sh; ++y) {
                for (uint32_t x = 0; x < sw; ++x) {
                    const uint32_t v = px[static_cast<size_t>(y * 2u) * W + (x * 2u)];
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
            platform::Log("ui_ren: captured %s (%ux%u)", capture_ppm_path, sw, sh);
        }
        rb_buf.Shutdown();
        fence_submitted_[slot] = false;
    } else {
        fence_submitted_[slot] = true;
    }
    return ok;
}

} // namespace mariachii::ui
