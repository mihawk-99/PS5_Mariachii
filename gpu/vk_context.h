// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#define VK_NO_PROTOTYPES
#include <vulkan/vulkan.h>

#include "platform/memory_account.h"

#include <cstdint>
#include <pthread.h>
#ifdef MARIACHII_HOST_BUILD
#include <mutex>
#include <unordered_map>
#endif

namespace mariachii::gpu {

// PS5 RADV 1.4 Vulkan device configured for Mariachii's Phase 3–4 architecture:
// - VK_EXT_descriptor_buffer (zero vkUpdateDescriptorSets)
// - VK_KHR_dynamic_rendering (zero VkRenderPass / VkFramebuffer churn)
// - VK_KHR_buffer_device_address (direct GPU VA addressing)
// - VK_EXT_external_memory_host (zero-copy direct-memory import)
#ifdef MARIACHII_HOST_BUILD
// Window supplied by a desktop front end. Without one the context uses VK_KHR_display.
struct HostSurfaceProvider {
    const char* instance_extension = nullptr;
    VkResult (*create)(VkInstance instance, PFN_vkGetInstanceProcAddr load, VkSurfaceKHR* surface) = nullptr;
    VkExtent2D extent{1920, 1080};
    uint32_t refresh_mhz = 60000;
};
inline const HostSurfaceProvider* g_host_surface = nullptr;
#endif

struct VkContext {
    VkInstance instance = VK_NULL_HANDLE;
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    VkDebugReportCallbackEXT debug_report_callback = VK_NULL_HANDLE;
    PFN_vkDestroyDebugReportCallbackEXT DestroyDebugReportCallbackEXT = nullptr;
#endif
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue graphics_queue = VK_NULL_HANDLE;
    uint32_t graphics_queue_family = 0;

    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    VkPhysicalDeviceVulkan12Properties vk12_props{};
    VkPhysicalDeviceDescriptorBufferPropertiesEXT desc_buf_props{};

    float timestamp_period_ns = 1.0f;
    bool has_descriptor_buffer = false;
    bool has_dynamic_rendering = false;
    bool has_custom_border_color = false;
    bool has_sampler_minmax = false;
    bool has_anisotropy = false;
    bool has_sparse_buffer = false;
    bool has_sparse_image_2d = false;
    bool has_sparse_image_3d = false;
    bool has_sparse_aliased = false;
    bool has_subgroup_size_control = false;
    bool has_compute_full_subgroups = false;
    bool has_cooperative_hmma_16x8x16 = false;
    bool has_cooperative_hmma_16x16x16 = false;
    bool has_maximal_reconvergence = false;
    bool has_occlusion_query_precise = false;
    bool has_tessellation_shader = false;
    uint32_t max_tessellation_patch_size = 32u;
    uint32_t subgroup_size_stages = 0;
    bool swapchain_can_transfer_dst = false;
    float max_anisotropy = 1.0f;
    float max_lod_bias = 15.0f;
    uint32_t max_image_dim_2d = 4096u;
    uint32_t max_image_dim_3d = 2048u;

    // Zero-copy PS5 WSI (VK_KHR_display + VK_KHR_swapchain)
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    VkFormat swapchain_format = VK_FORMAT_B8G8R8A8_UNORM;
    VkExtent2D swapchain_extent{1920, 1080};
    uint32_t swapchain_refresh_mhz = 60000;
    uint32_t display_max_refresh_mhz = 60000;
    bool display_supports_120hz = false;
    bool high_refresh_output_active = false;
    static constexpr uint32_t kMaxSwapchainImages = 8;
    uint32_t swapchain_image_count = 0;
    VkImage swapchain_images[kMaxSwapchainImages]{};
    VkImageView swapchain_views[kMaxSwapchainImages]{};
    bool has_swapchain = false;

    // Device function pointers (direct RADV ICD dispatch, zero loader overhead)
    PFN_vkDestroyInstance DestroyInstance = nullptr;
    PFN_vkDestroySurfaceKHR DestroySurfaceKHR = nullptr;
    PFN_vkGetPhysicalDeviceSparseImageFormatProperties GetPhysicalDeviceSparseImageFormatProperties = nullptr;
    PFN_vkDestroyDevice DestroyDevice = nullptr;
    PFN_vkDeviceWaitIdle DeviceWaitIdle = nullptr;
    PFN_vkCreateSwapchainKHR CreateSwapchainKHR = nullptr;
    PFN_vkDestroySwapchainKHR DestroySwapchainKHR = nullptr;
    PFN_vkGetSwapchainImagesKHR GetSwapchainImagesKHR = nullptr;
    PFN_vkAcquireNextImageKHR AcquireNextImageKHR = nullptr;
    PFN_vkQueuePresentKHR QueuePresentKHR = nullptr;
    PFN_vkReleaseSwapchainImagesEXT ReleaseSwapchainImagesEXT = nullptr;
    PFN_vkCreateSemaphore CreateSemaphore = nullptr;
    PFN_vkDestroySemaphore DestroySemaphore = nullptr;
    PFN_vkCreateBuffer CreateBuffer = nullptr;
    PFN_vkDestroyBuffer DestroyBuffer = nullptr;
    PFN_vkGetBufferMemoryRequirements GetBufferMemoryRequirements = nullptr;
    PFN_vkGetBufferDeviceAddress GetBufferDeviceAddress = nullptr;
    PFN_vkCreateImage CreateImage = nullptr;
    PFN_vkDestroyImage DestroyImage = nullptr;
    PFN_vkGetImageMemoryRequirements GetImageMemoryRequirements = nullptr;
    PFN_vkGetImageSparseMemoryRequirements GetImageSparseMemoryRequirements = nullptr;
    PFN_vkBindImageMemory BindImageMemory = nullptr;
    PFN_vkQueueBindSparse QueueBindSparse = nullptr;
    PFN_vkCreateImageView CreateImageView = nullptr;
    PFN_vkDestroyImageView DestroyImageView = nullptr;
    PFN_vkAllocateMemory driver_allocate = nullptr;
    VkResult AllocateMemory(VkDevice, const VkMemoryAllocateInfo*, const VkAllocationCallbacks*,
                            VkDeviceMemory*, bool extra_capacity = false);
#ifdef MARIACHII_HOST_BUILD
    // When enabled, each live desktop Vulkan allocation also owns a simulated DM extent.
    bool shared_dm = false;
    PFN_vkFreeMemory driver_free = nullptr;
    using DmExtent = platform::MemoryAccount::HostDmExtent;
    std::mutex dm_mutex;
    std::unordered_map<VkDeviceMemory, DmExtent> dm_extents;
    size_t dm_live = 0, dm_peak = 0;
    void FreeMemory(VkDevice, VkDeviceMemory, const VkAllocationCallbacks*);
#else
    PFN_vkFreeMemory FreeMemory = nullptr;
#endif
    PFN_vkBindBufferMemory BindBufferMemory = nullptr;
    PFN_vkMapMemory MapMemory = nullptr;
    PFN_vkUnmapMemory UnmapMemory = nullptr;
    PFN_vkFlushMappedMemoryRanges FlushMappedMemoryRanges = nullptr;
    PFN_vkInvalidateMappedMemoryRanges InvalidateMappedMemoryRanges = nullptr;
    PFN_vkCreateShaderModule CreateShaderModule = nullptr;
    PFN_vkDestroyShaderModule DestroyShaderModule = nullptr;
    PFN_vkCreateDescriptorSetLayout CreateDescriptorSetLayout = nullptr;
    PFN_vkDestroyDescriptorSetLayout DestroyDescriptorSetLayout = nullptr;
    PFN_vkCreateDescriptorPool CreateDescriptorPool = nullptr;
    PFN_vkDestroyDescriptorPool DestroyDescriptorPool = nullptr;
    PFN_vkAllocateDescriptorSets AllocateDescriptorSets = nullptr;
    PFN_vkUpdateDescriptorSets UpdateDescriptorSets = nullptr;
    PFN_vkCmdBindDescriptorSets CmdBindDescriptorSets = nullptr;
    PFN_vkCreatePipelineLayout CreatePipelineLayout = nullptr;
    PFN_vkDestroyPipelineLayout DestroyPipelineLayout = nullptr;
    PFN_vkCreatePipelineCache CreatePipelineCache = nullptr;
    PFN_vkDestroyPipelineCache DestroyPipelineCache = nullptr;
    PFN_vkGetPipelineCacheData GetPipelineCacheData = nullptr;
    PFN_vkCreateGraphicsPipelines CreateGraphicsPipelines = nullptr;
    PFN_vkCreateComputePipelines CreateComputePipelines = nullptr;
    PFN_vkDestroyPipeline DestroyPipeline = nullptr;
    PFN_vkCreateSampler CreateSampler = nullptr;
    PFN_vkDestroySampler DestroySampler = nullptr;
    PFN_vkCreateCommandPool CreateCommandPool = nullptr;
    PFN_vkDestroyCommandPool DestroyCommandPool = nullptr;
    PFN_vkResetCommandPool ResetCommandPool = nullptr;
    PFN_vkAllocateCommandBuffers AllocateCommandBuffers = nullptr;
    PFN_vkBeginCommandBuffer BeginCommandBuffer = nullptr;
    PFN_vkEndCommandBuffer EndCommandBuffer = nullptr;
    PFN_vkCmdPipelineBarrier CmdPipelineBarrier = nullptr;
    PFN_vkCmdBeginRendering CmdBeginRendering = nullptr;
    PFN_vkCmdEndRendering CmdEndRendering = nullptr;
    PFN_vkCmdBindPipeline CmdBindPipeline = nullptr;
    PFN_vkCmdSetViewport CmdSetViewport = nullptr;
    PFN_vkCmdSetScissor CmdSetScissor = nullptr;
    PFN_vkCmdSetBlendConstants CmdSetBlendConstants = nullptr;
    PFN_vkCmdSetDepthBias CmdSetDepthBias = nullptr;
    PFN_vkCmdSetStencilCompareMask CmdSetStencilCompareMask = nullptr;
    PFN_vkCmdSetStencilWriteMask CmdSetStencilWriteMask = nullptr;
    PFN_vkCmdSetStencilReference CmdSetStencilReference = nullptr;
    // Vulkan 1.3 core dynamic state (eliminates cull/depth/stencil/topology pipeline permutations)
    PFN_vkCmdSetCullMode CmdSetCullMode = nullptr;
    PFN_vkCmdSetFrontFace CmdSetFrontFace = nullptr;
    PFN_vkCmdSetDepthTestEnable CmdSetDepthTestEnable = nullptr;
    PFN_vkCmdSetDepthWriteEnable CmdSetDepthWriteEnable = nullptr;
    PFN_vkCmdSetDepthCompareOp CmdSetDepthCompareOp = nullptr;
    PFN_vkCmdSetDepthBiasEnable CmdSetDepthBiasEnable = nullptr;
    PFN_vkCmdSetStencilTestEnable CmdSetStencilTestEnable = nullptr;
    PFN_vkCmdSetStencilOp CmdSetStencilOp = nullptr;
    PFN_vkCmdSetPrimitiveTopology CmdSetPrimitiveTopology = nullptr;
    PFN_vkCmdSetPrimitiveRestartEnable CmdSetPrimitiveRestartEnable = nullptr;
    PFN_vkCmdSetRasterizerDiscardEnable CmdSetRasterizerDiscardEnable = nullptr;
    bool has_vk13_dyn_state = false;
    // VK_EXT_extended_dynamic_state3 (eliminates blend/write-mask/depth-clamp/A2C PSO permutations)
    PFN_vkCmdSetColorBlendEnableEXT CmdSetColorBlendEnableEXT = nullptr;
    PFN_vkCmdSetColorBlendEquationEXT CmdSetColorBlendEquationEXT = nullptr;
    PFN_vkCmdSetColorWriteMaskEXT CmdSetColorWriteMaskEXT = nullptr;
    PFN_vkCmdSetDepthClampEnableEXT CmdSetDepthClampEnableEXT = nullptr;
    PFN_vkCmdSetAlphaToCoverageEnableEXT CmdSetAlphaToCoverageEnableEXT = nullptr;
    PFN_vkCmdSetPolygonModeEXT CmdSetPolygonModeEXT = nullptr;
    PFN_vkCmdSetLogicOpEnableEXT CmdSetLogicOpEnableEXT = nullptr;
    bool has_eds3_color_blend_enable = false;
    bool has_eds3_color_blend_equation = false;
    bool has_eds3_color_write_mask = false;
    bool has_eds3_depth_clamp_enable = false;
    bool has_eds3_alpha_to_coverage = false;
    bool has_eds3_polygon_mode = false;
    bool has_eds3_logic_op_enable = false;
    bool has_eds3_blend = false;
    // VK_EXT_graphics_pipeline_library (fast-link independently compiled stage libraries)
    bool has_gpl_fast_link = false;
    bool has_gpl_indep_interp = false;
    static constexpr uint32_t kEds3Blend = 1u << 0;
    static constexpr uint32_t kEds3ColorWriteMask = 1u << 1;
    static constexpr uint32_t kEds3DepthClamp = 1u << 2;
    static constexpr uint32_t kEds3AlphaToCoverage = 1u << 3;
    static constexpr uint32_t kEds3PolygonMode = 1u << 4;
    static constexpr uint32_t kEds3LogicOp = 1u << 5;
    uint32_t Eds3DynMask() const {
        return (has_eds3_blend ? kEds3Blend : 0u) |
               (has_eds3_color_write_mask ? kEds3ColorWriteMask : 0u) |
               (has_eds3_depth_clamp_enable ? kEds3DepthClamp : 0u) |
               (has_eds3_alpha_to_coverage ? kEds3AlphaToCoverage : 0u) |
               (has_eds3_polygon_mode ? kEds3PolygonMode : 0u) |
               (has_eds3_logic_op_enable ? kEds3LogicOp : 0u);
    }
    // VK_EXT_vertex_input_dynamic_state (eliminates per-mesh vertex layout pipeline permutations)
    PFN_vkCmdSetVertexInputEXT CmdSetVertexInputEXT = nullptr;
    bool has_vertex_input_dynamic_state = false;
    bool has_vertex_attribute_divisor = false;
    bool has_vertex_attribute_zero_divisor = false;
    // VK_EXT_transform_feedback (Maxwell3D stream-out / vertex skinning passes)
    PFN_vkCmdBindTransformFeedbackBuffersEXT CmdBindTransformFeedbackBuffersEXT = nullptr;
    PFN_vkCmdBeginTransformFeedbackEXT CmdBeginTransformFeedbackEXT = nullptr;
    PFN_vkCmdEndTransformFeedbackEXT CmdEndTransformFeedbackEXT = nullptr;
    bool has_transform_feedback = false;
    PFN_vkCmdPushConstants CmdPushConstants = nullptr;
    PFN_vkCmdDraw CmdDraw = nullptr;
    PFN_vkCmdDrawIndirect CmdDrawIndirect = nullptr;
    PFN_vkCmdDrawIndexedIndirect CmdDrawIndexedIndirect = nullptr;
    PFN_vkCmdDrawIndirectCount CmdDrawIndirectCount = nullptr;
    PFN_vkCmdDrawIndexedIndirectCount CmdDrawIndexedIndirectCount = nullptr;
    PFN_vkCmdBindVertexBuffers CmdBindVertexBuffers = nullptr;
    PFN_vkCmdBindIndexBuffer CmdBindIndexBuffer = nullptr;
    PFN_vkCmdDrawIndexed CmdDrawIndexed = nullptr;
    PFN_vkCmdDispatch CmdDispatch = nullptr;
    PFN_vkCmdDispatchIndirect CmdDispatchIndirect = nullptr;
    PFN_vkCmdFillBuffer CmdFillBuffer = nullptr;
    PFN_vkCmdUpdateBuffer CmdUpdateBuffer = nullptr;
    PFN_vkCmdCopyBuffer CmdCopyBuffer = nullptr;
    PFN_vkCmdCopyBufferToImage CmdCopyBufferToImage = nullptr;
    PFN_vkCmdCopyImageToBuffer CmdCopyImageToBuffer = nullptr;
    PFN_vkCmdCopyImage CmdCopyImage = nullptr;
    PFN_vkCmdBlitImage CmdBlitImage = nullptr;
    PFN_vkCmdClearColorImage CmdClearColorImage = nullptr;
    PFN_vkCmdClearDepthStencilImage CmdClearDepthStencilImage = nullptr;
    PFN_vkCmdClearAttachments CmdClearAttachments = nullptr;
    PFN_vkCmdExecuteCommands CmdExecuteCommands = nullptr;
    PFN_vkCmdResetQueryPool CmdResetQueryPool = nullptr;
    PFN_vkCmdWriteTimestamp CmdWriteTimestamp = nullptr;
    PFN_vkCmdBeginQuery CmdBeginQuery = nullptr;
    PFN_vkCmdEndQuery CmdEndQuery = nullptr;
    PFN_vkCmdCopyQueryPoolResults CmdCopyQueryPoolResults = nullptr;
    PFN_vkCreateQueryPool CreateQueryPool = nullptr;
    PFN_vkDestroyQueryPool DestroyQueryPool = nullptr;
    PFN_vkGetQueryPoolResults GetQueryPoolResults = nullptr;
    PFN_vkCreateFence CreateFence = nullptr;
    PFN_vkDestroyFence DestroyFence = nullptr;
    PFN_vkResetFences ResetFences = nullptr;
    PFN_vkWaitForFences WaitForFences = nullptr;
    PFN_vkGetFenceStatus GetFenceStatus = nullptr;
    PFN_vkCreateEvent CreateEvent = nullptr;
    PFN_vkDestroyEvent DestroyEvent = nullptr;
    PFN_vkResetEvent ResetEvent = nullptr;
    PFN_vkGetEventStatus GetEventStatus = nullptr;
    PFN_vkCmdSetEvent CmdSetEvent = nullptr;
    PFN_vkQueueSubmit QueueSubmit = nullptr;

    // VK_EXT_descriptor_buffer entry points
    PFN_vkGetDescriptorSetLayoutSizeEXT GetDescriptorSetLayoutSizeEXT = nullptr;
    PFN_vkGetDescriptorSetLayoutBindingOffsetEXT GetDescriptorSetLayoutBindingOffsetEXT = nullptr;
    PFN_vkGetDescriptorEXT GetDescriptorEXT = nullptr;
    PFN_vkCmdBindDescriptorBuffersEXT CmdBindDescriptorBuffersEXT = nullptr;
    PFN_vkCmdSetDescriptorBufferOffsetsEXT CmdSetDescriptorBufferOffsetsEXT = nullptr;

    bool Init(bool enable_wsi_swapchain = false);
    void Shutdown();

    // Switches PS5 WSI videoout flip rate between 119.88 Hz (rate=0, when adaptive FrameGen
    // targets >60 FPS on a 120 Hz display) and 59.94 Hz (rate=1, native 60 FPS / Frontend).
    bool SetHighRefreshOutput(bool enable);

    // Mandatory waits only return when it is safe to reclaim the resource.
    static void WaitSubmitted(PFN_vkWaitForFences wait, VkDevice dev, VkFence fence);
    void WaitFence(VkFence fence) const { WaitSubmitted(WaitForFences, device, fence); }
    void ResetFence(VkFence fence) const;
    void WaitDevice() const;
    // The caller owns an idle pool for this slot. Never reset a pending pool.
    [[nodiscard]] VkResult TryBeginOneShot(VkCommandPool pool, VkCommandBuffer cb) const;
    void BeginOneShot(VkCommandPool pool, VkCommandBuffer cb) const;
    [[noreturn]] static void StopOnGpuError(const char* operation, VkResult error);

    pthread_mutex_t queue_mtx = PTHREAD_MUTEX_INITIALIZER;
    void LockQueue() {
        if (pthread_mutex_trylock(&queue_mtx) != 0) {
            platform::ScopedStallNote note(platform::StallWaitKind::VkQueueLock);
            pthread_mutex_lock(&queue_mtx);
        }
    }
    void UnlockQueue() { pthread_mutex_unlock(&queue_mtx); }

    uint32_t FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required) const;
};

} // namespace mariachii::gpu
