// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/vk_context.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>

#ifdef MARIACHII_HOST_BUILD
#include <ps5platform/kernel.h>
extern "C" PFN_vkVoidFunction vkGetInstanceProcAddr(VkInstance instance, const char* pName);
#else
extern "C" PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char* pName);
// PS5_Mesa wsi_common_videoout.c: each flip shows for at least rate + 1 vblanks.
extern "C" int wsi_videoout_set_flip_rate(int rate);
extern "C" void catchReturnFromMain(int status);
#endif

namespace mariachii::gpu {

[[noreturn]] void VkContext::StopOnGpuError(const char* operation, VkResult error) {
    platform::Log("gpu: %s failed (%d), cannot safely release GPU resources", operation, static_cast<int>(error));
#ifndef MARIACHII_HOST_BUILD
    catchReturnFromMain(1);
#endif
    std::_Exit(1);
}

VkResult VkContext::TryBeginOneShot(VkCommandPool pool, VkCommandBuffer cb) const {
    VkCommandBufferBeginInfo info{};
    info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    const auto start = [&](VkCommandPoolResetFlags flags) {
        const VkResult reset = ResetCommandPool(device, pool, flags);
        return reset == VK_SUCCESS ? BeginCommandBuffer(cb, &info) : reset;
    };
    const VkResult first = start(0);
    // Only the idle slot's cached command storage can be returned here.
    // No commands have been recorded, so starting again is lossless.
    if (first == VK_ERROR_OUT_OF_DEVICE_MEMORY || first == VK_ERROR_OUT_OF_HOST_MEMORY)
        return start(VK_COMMAND_POOL_RESET_RELEASE_RESOURCES_BIT);
    return first;
}

void VkContext::BeginOneShot(VkCommandPool pool, VkCommandBuffer cb) const {
    const VkResult result = TryBeginOneShot(pool, cb);
    if (result != VK_SUCCESS) StopOnGpuError("begin one-shot command buffer", result);
}

void VkContext::WaitSubmitted(PFN_vkWaitForFences wait, VkDevice dev, VkFence fence) {
    for (;;) {
        const VkResult result = wait(dev, 1u, &fence, VK_TRUE, 5'000'000'000ull);
        if (result == VK_SUCCESS) return;
        if (result != VK_TIMEOUT) StopOnGpuError("WaitForFences", result);
        platform::Log("gpu: fence still pending after 5 s, retaining ownership");
    }
}

void VkContext::ResetFence(VkFence fence) const {
    const VkResult result = ResetFences(device, 1u, &fence);
    if (result != VK_SUCCESS) StopOnGpuError("ResetFences", result);
}

void VkContext::WaitDevice() const {
    const VkResult result = DeviceWaitIdle(device);
    if (result != VK_SUCCESS) StopOnGpuError("DeviceWaitIdle", result);
}


VkResult VkContext::AllocateMemory(VkDevice dev, const VkMemoryAllocateInfo* info,
                                   const VkAllocationCallbacks* callbacks, VkDeviceMemory* memory,
                                   bool extra_capacity) {
#ifdef MARIACHII_HOST_BUILD
    if (!shared_dm) return driver_allocate(dev, info, callbacks, memory);
#endif
    const platform::MemoryAccount::GpuRequest request(info->allocationSize);
    if (extra_capacity && !request.Leaves(platform::MemoryAccount::GpuRequest::kCommandReserve)) {
        *memory = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
#ifdef MARIACHII_HOST_BUILD
    DmExtent extent;
    if (!platform::MemoryAccount::ReserveHostGpuDm(info->allocationSize, extent)) {
        *memory = VK_NULL_HANDLE;
        return VK_ERROR_OUT_OF_DEVICE_MEMORY;
    }
    const VkResult result = driver_allocate(dev, info, callbacks, memory);
    if (result != VK_SUCCESS) {
        platform::MemoryAccount::ReleaseHostGpuDm(extent);
        return result;
    }
    std::lock_guard lock(dm_mutex);
    dm_live += extent.bytes;
    dm_extents.emplace(*memory, std::move(extent));
    dm_peak = std::max(dm_peak, dm_live);
    return result;
#else
    return driver_allocate(dev, info, callbacks, memory);
#endif
}

#ifdef MARIACHII_HOST_BUILD
void VkContext::FreeMemory(VkDevice dev, VkDeviceMemory memory, const VkAllocationCallbacks* callbacks) {
    if (shared_dm && memory) {
        std::lock_guard lock(dm_mutex);
        auto& extent = dm_extents.at(memory);
        dm_live -= extent.bytes;
        platform::MemoryAccount::ReleaseHostGpuDm(extent);
        dm_extents.erase(memory);
    }
    driver_free(dev, memory, callbacks);
}
#endif

#ifdef MARIACHII_LINUX_TITLE
namespace {
// Counts every image handed to the display, generated or real, and logs the spacing once a second.
PFN_vkQueuePresentKHR g_driver_present = nullptr;

VKAPI_ATTR VkResult VKAPI_CALL MeteredPresent(VkQueue queue, const VkPresentInfoKHR* info) {
    static std::mutex lock;
    static std::vector<double> gaps;
    static uint64_t last = 0, begin = 0;
    const VkResult result = g_driver_present(queue, info);
    if (result != VK_SUCCESS && result != VK_SUBOPTIMAL_KHR) return result;
    const uint64_t now = platform::NowNs();
    std::lock_guard guard(lock);
    if (last) gaps.push_back(static_cast<double>(now - last) / 1e6);
    else begin = now;
    last = now;
    if (now - begin >= 1'000'000'000ull && !gaps.empty()) {
        std::sort(gaps.begin(), gaps.end());
        platform::Log("present_meter: fps=%.1f p50=%.2f p99=%.2f max=%.2f ms",
                      static_cast<double>(gaps.size()) * 1e9 / static_cast<double>(now - begin),
                      gaps[gaps.size() / 2], gaps[(gaps.size() - 1) * 99 / 100], gaps.back());
        gaps.clear();
        begin = now;
    }
    return result;
}
} // namespace
#endif

bool VkContext::Init(bool enable_wsi_swapchain) {
    auto load_inst = [](VkInstance inst, const char* name) {
#ifdef MARIACHII_HOST_BUILD
        return vkGetInstanceProcAddr(inst, name);
#else
        return vk_icdGetInstanceProcAddr(inst, name);
#endif
    };

    auto pfnCreateInstance =
        reinterpret_cast<PFN_vkCreateInstance>(load_inst(VK_NULL_HANDLE, "vkCreateInstance"));
    if (!pfnCreateInstance) {
        platform::Log("vk_ctx: vkCreateInstance missing");
        return false;
    }

    VkApplicationInfo app{};
    app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app.pApplicationName = "PS5 Mariachii GPU";
    app.apiVersion = VK_API_VERSION_1_3;

    std::vector<const char*> inst_exts;
    bool inst_surf_maint1 = false;
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    bool inst_debug_report = false;
#endif
    if (enable_wsi_swapchain) {
        inst_exts.push_back(VK_KHR_SURFACE_EXTENSION_NAME);
#ifdef MARIACHII_HOST_BUILD
        inst_exts.push_back(g_host_surface ? g_host_surface->instance_extension : VK_KHR_DISPLAY_EXTENSION_NAME);
#else
        inst_exts.push_back(VK_KHR_DISPLAY_EXTENSION_NAME);
#endif
    }
    auto pfnEnumInstExts = reinterpret_cast<PFN_vkEnumerateInstanceExtensionProperties>(
        load_inst(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties"));
    if (pfnEnumInstExts) {
        uint32_t iec = 0;
        pfnEnumInstExts(nullptr, &iec, nullptr);
        if (iec > 0) {
            std::vector<VkExtensionProperties> iexts(iec);
            pfnEnumInstExts(nullptr, &iec, iexts.data());
            bool has_caps2 = false;
            bool has_sm1 = false;
            for (const auto& e : iexts) {
                if (std::strcmp(e.extensionName, VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME) == 0) {
                    has_caps2 = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME) == 0) {
                    has_sm1 = true;
                }
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
                else if (std::strcmp(e.extensionName, VK_EXT_DEBUG_REPORT_EXTENSION_NAME) == 0) {
                    inst_debug_report = true;
                }
#endif
            }
            if (enable_wsi_swapchain && has_caps2 && has_sm1) {
                inst_exts.push_back(VK_KHR_GET_SURFACE_CAPABILITIES_2_EXTENSION_NAME);
                inst_exts.push_back(VK_EXT_SURFACE_MAINTENANCE_1_EXTENSION_NAME);
                inst_surf_maint1 = true;
            }
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
            if (inst_debug_report) {
                inst_exts.push_back(VK_EXT_DEBUG_REPORT_EXTENSION_NAME);
            }
#endif
        }
    }
    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app;
    if (!inst_exts.empty()) {
        inst_ci.enabledExtensionCount = static_cast<uint32_t>(inst_exts.size());
        inst_ci.ppEnabledExtensionNames = inst_exts.data();
    }

    if (pfnCreateInstance(&inst_ci, nullptr, &instance) != VK_SUCCESS) {
        platform::Log("vk_ctx: vkCreateInstance failed");
        return false;
    }

#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
    if (inst_debug_report) {
        auto pfnCreateDbgRpt = reinterpret_cast<PFN_vkCreateDebugReportCallbackEXT>(
            load_inst(instance, "vkCreateDebugReportCallbackEXT"));
        DestroyDebugReportCallbackEXT = reinterpret_cast<PFN_vkDestroyDebugReportCallbackEXT>(
            load_inst(instance, "vkDestroyDebugReportCallbackEXT"));
        if (pfnCreateDbgRpt != nullptr && DestroyDebugReportCallbackEXT != nullptr) {
            auto cb_fn = +[](VkDebugReportFlagsEXT /*flags*/, VkDebugReportObjectTypeEXT /*obj_type*/,
                             uint64_t /*object*/, size_t /*location*/, int32_t /*message_code*/,
                             const char* layer_prefix, const char* message, void* /*user_data*/)
                             -> VkBool32 {
                platform::Log("[vk_debug_report] [%s] %s",
                              layer_prefix ? layer_prefix : "vk",
                              message ? message : "");
                return VK_FALSE;
            };
            VkDebugReportCallbackCreateInfoEXT dr_ci{};
            dr_ci.sType = VK_STRUCTURE_TYPE_DEBUG_REPORT_CALLBACK_CREATE_INFO_EXT;
            dr_ci.flags = VK_DEBUG_REPORT_ERROR_BIT_EXT | VK_DEBUG_REPORT_WARNING_BIT_EXT;
            dr_ci.pfnCallback = cb_fn;
            if (pfnCreateDbgRpt(instance, &dr_ci, nullptr, &debug_report_callback) == VK_SUCCESS) {
                platform::Log("vk_ctx: VK_EXT_debug_report callback registered");
            } else {
                debug_report_callback = VK_NULL_HANDLE;
                platform::Log("vk_ctx: WARN vkCreateDebugReportCallbackEXT failed");
            }
        }
    }
#endif

    DestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(load_inst(instance, "vkDestroyInstance"));
    DestroySurfaceKHR = reinterpret_cast<PFN_vkDestroySurfaceKHR>(load_inst(instance, "vkDestroySurfaceKHR"));
    GetPhysicalDeviceSparseImageFormatProperties =
        reinterpret_cast<PFN_vkGetPhysicalDeviceSparseImageFormatProperties>(
            load_inst(instance, "vkGetPhysicalDeviceSparseImageFormatProperties"));
    auto pfnEnumPds = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_inst(instance, "vkEnumeratePhysicalDevices"));
    auto pfnGetProps2 = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties2>(load_inst(instance, "vkGetPhysicalDeviceProperties2"));
    auto pfnGetMemProps = reinterpret_cast<PFN_vkGetPhysicalDeviceMemoryProperties>(load_inst(instance, "vkGetPhysicalDeviceMemoryProperties"));
    auto pfnGetQf = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(load_inst(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto pfnCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(load_inst(instance, "vkCreateDevice"));
    auto pfnGetDevProc = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load_inst(instance, "vkGetDeviceProcAddr"));

    uint32_t pd_count = 0;
    pfnEnumPds(instance, &pd_count, nullptr);
    if (pd_count == 0) {
        Shutdown();
        return false;
    }
    std::vector<VkPhysicalDevice> pds(pd_count);
    pfnEnumPds(instance, &pd_count, pds.data());
    physical_device = pds[0];
#ifdef MARIACHII_HOST_BUILD
    const char* want_dev = std::getenv("MARIACHII_VK_DEVICE");
    if (want_dev && want_dev[0] != '\0') {
        for (auto pd : pds) {
            VkPhysicalDeviceProperties2 p2{};
            p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
            pfnGetProps2(pd, &p2);
            if (std::strstr(p2.properties.deviceName, want_dev) != nullptr) {
                physical_device = pd;
                break;
            }
        }
    }
#endif

    VkPhysicalDeviceGraphicsPipelineLibraryPropertiesEXT gpl_props{};
    gpl_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_PROPERTIES_EXT;
    desc_buf_props = {};
    desc_buf_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_PROPERTIES_EXT;
    desc_buf_props.pNext = &gpl_props;
    vk12_props = {};
    vk12_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;
    vk12_props.pNext = &desc_buf_props;
    VkPhysicalDeviceVulkan13Properties vk13_props{};
    vk13_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    vk13_props.pNext = &vk12_props;
    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &vk13_props;
    pfnGetProps2(physical_device, &props2);
    props = props2.properties;
    timestamp_period_ns = props.limits.timestampPeriod;
    pfnGetMemProps(physical_device, &mem_props);

    uint32_t qf_count = 0;
    pfnGetQf(physical_device, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    pfnGetQf(physical_device, &qf_count, qfs.data());
    graphics_queue_family = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            graphics_queue_family = i;
            break;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci{};
    q_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_ci.queueFamilyIndex = graphics_queue_family;
    q_ci.queueCount = 1;
    q_ci.pQueuePriorities = &q_prio;

    auto pfnGetFeats2 = reinterpret_cast<PFN_vkGetPhysicalDeviceFeatures2>(load_inst(instance, "vkGetPhysicalDeviceFeatures2"));
    auto pfnEnumDevExts = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(
        load_inst(instance, "vkEnumerateDeviceExtensionProperties"));
    bool ext_custom_border = false;
    bool ext_ext_mem_host = false;
    bool ext_wg_explicit = false;
    bool ext_attr_robust = false;
    bool ext_vi_dyn = false;
    bool ext_vi_div = false;
    bool ext_coop_mat = false;
    bool ext_max_reconv = false;
    bool ext_xfb = false;
    bool ext_swap_maint1 = false;
    bool ext_eds3 = false;
    bool ext_gpl = false;
    bool ext_pipe_lib = false;
    if (pfnEnumDevExts) {
        uint32_t ec = 0;
        pfnEnumDevExts(physical_device, nullptr, &ec, nullptr);
        if (ec > 0) {
            std::vector<VkExtensionProperties> exts(ec);
            pfnEnumDevExts(physical_device, nullptr, &ec, exts.data());
            for (const auto& e : exts) {
                if (std::strcmp(e.extensionName, VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME) == 0) {
                    ext_custom_border = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME) == 0) {
                    ext_ext_mem_host = true;
                } else if (std::strcmp(e.extensionName, VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME) == 0) {
                    ext_wg_explicit = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME) == 0) {
                    ext_vi_dyn = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME) == 0) {
                    ext_vi_div = true;
                } else if (std::strcmp(e.extensionName, "VK_EXT_vertex_attribute_robustness") == 0) {
                    ext_attr_robust = true;
                } else if (std::strcmp(e.extensionName, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) == 0) {
                    ext_coop_mat = true;
                } else if (std::strcmp(e.extensionName, VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME) == 0) {
                    ext_max_reconv = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME) == 0) {
                    ext_xfb = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME) == 0) {
                    ext_swap_maint1 = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME) == 0) {
                    ext_eds3 = true;
                } else if (std::strcmp(e.extensionName, VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) {
                    ext_gpl = true;
                } else if (std::strcmp(e.extensionName, VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME) == 0) {
                    ext_pipe_lib = true;
                }
            }
        }
    }
#ifndef VK_EXT_vertex_attribute_robustness
    (void)ext_attr_robust;
#endif

    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR avail_wg_explicit{};
    avail_wg_explicit.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
#ifdef VK_EXT_vertex_attribute_robustness
    VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT avail_attr_robust{};
    avail_attr_robust.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT;
#endif
    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT avail_eds3{};
    avail_eds3.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT avail_gpl{};
    avail_gpl.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT avail_swap_maint1{};
    avail_swap_maint1.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT;
    VkPhysicalDeviceTransformFeedbackFeaturesEXT avail_xfb{};
    avail_xfb.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR avail_max_reconv{};
    avail_max_reconv.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR avail_coop_mat{};
    avail_coop_mat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT avail_vi_dyn{};
    avail_vi_dyn.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT avail_vi_div{};
    avail_vi_div.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
    VkPhysicalDeviceCustomBorderColorFeaturesEXT avail_cbc{};
    avail_cbc.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT;
    VkPhysicalDeviceDescriptorBufferFeaturesEXT avail_db{};
    avail_db.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
    void* avail_tail = nullptr;
    if (ext_wg_explicit) { avail_wg_explicit.pNext = avail_tail; avail_tail = &avail_wg_explicit; }
#ifdef VK_EXT_vertex_attribute_robustness
    if (ext_attr_robust) { avail_attr_robust.pNext = avail_tail; avail_tail = &avail_attr_robust; }
#endif
    if (ext_eds3) { avail_eds3.pNext = avail_tail; avail_tail = &avail_eds3; }
    if (ext_gpl && ext_pipe_lib) { avail_gpl.pNext = avail_tail; avail_tail = &avail_gpl; }
    if (enable_wsi_swapchain && inst_surf_maint1 && ext_swap_maint1) {
        avail_swap_maint1.pNext = avail_tail;
        avail_tail = &avail_swap_maint1;
    }
    if (ext_xfb) { avail_xfb.pNext = avail_tail; avail_tail = &avail_xfb; }
    if (ext_max_reconv) { avail_max_reconv.pNext = avail_tail; avail_tail = &avail_max_reconv; }
    if (ext_coop_mat) { avail_coop_mat.pNext = avail_tail; avail_tail = &avail_coop_mat; }
    if (ext_vi_dyn) { avail_vi_dyn.pNext = avail_tail; avail_tail = &avail_vi_dyn; }
    if (ext_vi_div) { avail_vi_div.pNext = avail_tail; avail_tail = &avail_vi_div; }
    if (ext_custom_border) { avail_cbc.pNext = avail_tail; avail_tail = &avail_cbc; }
    avail_db.pNext = avail_tail;
    VkPhysicalDeviceVulkan13Features avail_vk13{};
    avail_vk13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    avail_vk13.pNext = &avail_db;
    VkPhysicalDeviceVulkan12Features avail_vk12{};
    avail_vk12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    avail_vk12.pNext = &avail_vk13;
    VkPhysicalDeviceVulkan11Features avail_vk11{};
    avail_vk11.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    avail_vk11.pNext = &avail_vk12;
    VkPhysicalDeviceFeatures2 avail_f2{};
    avail_f2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2;
    avail_f2.pNext = &avail_vk11;
    if (pfnGetFeats2) {
        pfnGetFeats2(physical_device, &avail_f2);
    }

    bool coop_shape_16x8x16 = false;
    bool coop_shape_16x16x16 = false;
    uint32_t coop_shape_count = 0;
    if (ext_coop_mat && avail_coop_mat.cooperativeMatrix == VK_TRUE) {
        VkPhysicalDeviceCooperativeMatrixPropertiesKHR cm_props{};
        cm_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
        VkPhysicalDeviceProperties2 cm_p2{};
        cm_p2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        cm_p2.pNext = &cm_props;
        pfnGetProps2(physical_device, &cm_p2);
        auto pfnGetCoopProps = reinterpret_cast<PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>(
            load_inst(instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR"));
        const bool emulated_amd =
            (vk12_props.driverID == VK_DRIVER_ID_AMD_PROPRIETARY ||
             vk12_props.driverID == VK_DRIVER_ID_AMD_OPEN_SOURCE) &&
            !vk13_props.integerDotProduct4x8BitPackedMixedSignednessAccelerated;
        const bool coop_stage_ok =
            (cm_props.cooperativeMatrixSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u;
        const bool coop_prereqs =
            !emulated_amd && coop_stage_ok &&
            avail_vk12.shaderFloat16 == VK_TRUE &&
            avail_vk12.vulkanMemoryModel == VK_TRUE &&
            avail_vk12.vulkanMemoryModelDeviceScope == VK_TRUE &&
            avail_vk13.subgroupSizeControl == VK_TRUE &&
            avail_vk13.computeFullSubgroups == VK_TRUE &&
            (vk13_props.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
            vk13_props.minSubgroupSize <= 32u && vk13_props.maxSubgroupSize >= 32u;
        if (coop_prereqs && pfnGetCoopProps != nullptr) {
            pfnGetCoopProps(physical_device, &coop_shape_count, nullptr);
            if (coop_shape_count > 0u) {
                std::vector<VkCooperativeMatrixPropertiesKHR> shapes(coop_shape_count);
                for (auto& s : shapes) s.sType = VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR;
                if (pfnGetCoopProps(physical_device, &coop_shape_count, shapes.data()) == VK_SUCCESS) {
                    for (const auto& s : shapes) {
                        if (s.MSize == 16u && s.KSize == 16u &&
                            s.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            s.BType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            s.CType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            s.ResultType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                            s.saturatingAccumulation == VK_FALSE &&
                            s.scope == VK_SCOPE_SUBGROUP_KHR) {
                            if (s.NSize == 8u && vk13_props.minSubgroupSize == 32u &&
                                vk13_props.maxSubgroupSize == 32u) {
                                coop_shape_16x8x16 = true;
                            }
                            if (s.NSize == 16u) {
                                coop_shape_16x16x16 = true;
                            }
                        }
                    }
                }
            }
        }
    }
    const bool enable_coop_mat = coop_shape_16x8x16 || coop_shape_16x16x16;
    const bool enable_max_reconv = ext_max_reconv && (avail_max_reconv.shaderMaximalReconvergence == VK_TRUE);
    const bool enable_cbc = ext_custom_border && avail_cbc.customBorderColors && avail_cbc.customBorderColorWithoutFormat;
    const bool enable_vi_dyn = ext_vi_dyn && avail_vi_dyn.vertexInputDynamicState;
    const bool enable_vi_div = ext_vi_div && (avail_vi_div.vertexAttributeInstanceRateDivisor == VK_TRUE);
    const bool enable_xfb = ext_xfb && (avail_xfb.transformFeedback == VK_TRUE);
    const bool enable_swap_maint1 = enable_wsi_swapchain && inst_surf_maint1 && ext_swap_maint1 &&
                                    (avail_swap_maint1.swapchainMaintenance1 == VK_TRUE);
    const bool enable_eds3 = ext_eds3 &&
                             (avail_eds3.extendedDynamicState3ColorBlendEnable == VK_TRUE ||
                              avail_eds3.extendedDynamicState3ColorBlendEquation == VK_TRUE ||
                              avail_eds3.extendedDynamicState3ColorWriteMask == VK_TRUE ||
                              avail_eds3.extendedDynamicState3DepthClampEnable == VK_TRUE ||
                              avail_eds3.extendedDynamicState3AlphaToCoverageEnable == VK_TRUE ||
                              avail_eds3.extendedDynamicState3PolygonMode == VK_TRUE ||
                              avail_eds3.extendedDynamicState3LogicOpEnable == VK_TRUE);
    const bool enable_gpl = ext_gpl && ext_pipe_lib && (avail_gpl.graphicsPipelineLibrary == VK_TRUE) &&
                            (gpl_props.graphicsPipelineLibraryFastLinking == VK_TRUE);

    VkPhysicalDeviceExtendedDynamicState3FeaturesEXT eds3_feat{};
    eds3_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_3_FEATURES_EXT;
    // Keep alphaToOneEnable statically VK_FALSE so RADV GFX10.1 does not route MRTZ via PS epilogs.
    eds3_feat.extendedDynamicState3ColorBlendEnable = avail_eds3.extendedDynamicState3ColorBlendEnable;
    eds3_feat.extendedDynamicState3ColorBlendEquation = avail_eds3.extendedDynamicState3ColorBlendEquation;
    eds3_feat.extendedDynamicState3ColorWriteMask = avail_eds3.extendedDynamicState3ColorWriteMask;
    eds3_feat.extendedDynamicState3DepthClampEnable = avail_eds3.extendedDynamicState3DepthClampEnable;
    eds3_feat.extendedDynamicState3AlphaToCoverageEnable = avail_eds3.extendedDynamicState3AlphaToCoverageEnable;
    eds3_feat.extendedDynamicState3PolygonMode = avail_eds3.extendedDynamicState3PolygonMode;
    eds3_feat.extendedDynamicState3LogicOpEnable = avail_eds3.extendedDynamicState3LogicOpEnable;

    VkPhysicalDeviceGraphicsPipelineLibraryFeaturesEXT gpl_feat{};
    gpl_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_GRAPHICS_PIPELINE_LIBRARY_FEATURES_EXT;
    gpl_feat.graphicsPipelineLibrary = VK_TRUE;

    VkPhysicalDeviceSwapchainMaintenance1FeaturesEXT swap_maint1_feat{};
    swap_maint1_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SWAPCHAIN_MAINTENANCE_1_FEATURES_EXT;
    swap_maint1_feat.swapchainMaintenance1 = VK_TRUE;

    VkPhysicalDeviceTransformFeedbackFeaturesEXT xfb_feat{};
    xfb_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TRANSFORM_FEEDBACK_FEATURES_EXT;
    xfb_feat.transformFeedback = VK_TRUE;
    xfb_feat.geometryStreams = avail_xfb.geometryStreams;

    VkPhysicalDeviceShaderMaximalReconvergenceFeaturesKHR max_reconv_feat{};
    max_reconv_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MAXIMAL_RECONVERGENCE_FEATURES_KHR;
    max_reconv_feat.shaderMaximalReconvergence = VK_TRUE;

    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop_mat_feat{};
    coop_mat_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR;
    coop_mat_feat.cooperativeMatrix = VK_TRUE;

    VkPhysicalDeviceVertexInputDynamicStateFeaturesEXT vi_dyn_feat{};
    vi_dyn_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_INPUT_DYNAMIC_STATE_FEATURES_EXT;
    vi_dyn_feat.vertexInputDynamicState = VK_TRUE;

    VkPhysicalDeviceVertexAttributeDivisorFeaturesEXT vi_div_feat{};
    vi_div_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_DIVISOR_FEATURES_EXT;
    vi_div_feat.vertexAttributeInstanceRateDivisor = avail_vi_div.vertexAttributeInstanceRateDivisor;
    vi_div_feat.vertexAttributeInstanceRateZeroDivisor = avail_vi_div.vertexAttributeInstanceRateZeroDivisor;

    VkPhysicalDeviceCustomBorderColorFeaturesEXT cbc_feat{};
    cbc_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_CUSTOM_BORDER_COLOR_FEATURES_EXT;
    cbc_feat.customBorderColors = VK_TRUE;
    cbc_feat.customBorderColorWithoutFormat = VK_TRUE;

    VkPhysicalDeviceDescriptorBufferFeaturesEXT desc_buf_feat{};
    desc_buf_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DESCRIPTOR_BUFFER_FEATURES_EXT;
    void* feat_tail = nullptr;
    if (enable_eds3) { eds3_feat.pNext = feat_tail; feat_tail = &eds3_feat; }
    if (enable_gpl) { gpl_feat.pNext = feat_tail; feat_tail = &gpl_feat; }
    if (enable_swap_maint1) { swap_maint1_feat.pNext = feat_tail; feat_tail = &swap_maint1_feat; }
    if (enable_xfb) { xfb_feat.pNext = feat_tail; feat_tail = &xfb_feat; }
    if (enable_max_reconv) { max_reconv_feat.pNext = feat_tail; feat_tail = &max_reconv_feat; }
    if (enable_coop_mat) { coop_mat_feat.pNext = feat_tail; feat_tail = &coop_mat_feat; }
    if (enable_vi_dyn) { vi_dyn_feat.pNext = feat_tail; feat_tail = &vi_dyn_feat; }
    if (enable_vi_div) { vi_div_feat.pNext = feat_tail; feat_tail = &vi_div_feat; }
    if (enable_cbc) { cbc_feat.pNext = feat_tail; feat_tail = &cbc_feat; }
    desc_buf_feat.pNext = feat_tail;
    desc_buf_feat.descriptorBuffer = VK_TRUE;

    VkPhysicalDeviceVulkan13Features vk13_feat{};
    vk13_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    vk13_feat.pNext = &desc_buf_feat;
    vk13_feat.dynamicRendering = VK_TRUE;
    vk13_feat.synchronization2 = VK_TRUE;
    vk13_feat.shaderDemoteToHelperInvocation = avail_vk13.shaderDemoteToHelperInvocation;
    vk13_feat.maintenance4 = avail_vk13.maintenance4;
    vk13_feat.subgroupSizeControl = avail_vk13.subgroupSizeControl;
    vk13_feat.computeFullSubgroups = avail_vk13.computeFullSubgroups;
    has_subgroup_size_control = (avail_vk13.subgroupSizeControl == VK_TRUE) &&
                                (vk13_props.minSubgroupSize <= 32u) &&
                                (vk13_props.maxSubgroupSize >= 32u);
    has_compute_full_subgroups = (avail_vk13.computeFullSubgroups == VK_TRUE);
    subgroup_size_stages = has_subgroup_size_control ? static_cast<uint32_t>(vk13_props.requiredSubgroupSizeStages) : 0u;

    VkPhysicalDeviceVulkan12Features vk12_feat{};
    vk12_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    vk12_feat.pNext = &vk13_feat;
    vk12_feat.bufferDeviceAddress = VK_TRUE;
    vk12_feat.shaderOutputLayer = avail_vk12.shaderOutputLayer;
    vk12_feat.shaderOutputViewportIndex = avail_vk12.shaderOutputViewportIndex;
    vk12_feat.shaderFloat16 = avail_vk12.shaderFloat16;
    vk12_feat.shaderInt8 = avail_vk12.shaderInt8;
    vk12_feat.storageBuffer8BitAccess = avail_vk12.storageBuffer8BitAccess;
    vk12_feat.uniformAndStorageBuffer8BitAccess = avail_vk12.uniformAndStorageBuffer8BitAccess;
    vk12_feat.runtimeDescriptorArray = avail_vk12.runtimeDescriptorArray;
    vk12_feat.scalarBlockLayout = avail_vk12.scalarBlockLayout;
    vk12_feat.uniformBufferStandardLayout = avail_vk12.uniformBufferStandardLayout;
    vk12_feat.samplerFilterMinmax = avail_vk12.samplerFilterMinmax;
    vk12_feat.samplerMirrorClampToEdge = avail_vk12.samplerMirrorClampToEdge;
    vk12_feat.vulkanMemoryModel = avail_vk12.vulkanMemoryModel;
    vk12_feat.vulkanMemoryModelDeviceScope = avail_vk12.vulkanMemoryModelDeviceScope;
    vk12_feat.shaderSampledImageArrayNonUniformIndexing = avail_vk12.shaderSampledImageArrayNonUniformIndexing;
    vk12_feat.shaderStorageImageArrayNonUniformIndexing = avail_vk12.shaderStorageImageArrayNonUniformIndexing;
    vk12_feat.shaderBufferInt64Atomics = avail_vk12.shaderBufferInt64Atomics;
    vk12_feat.shaderSharedInt64Atomics = avail_vk12.shaderSharedInt64Atomics;
    vk12_feat.descriptorBindingPartiallyBound = avail_vk12.descriptorBindingPartiallyBound;
    vk12_feat.drawIndirectCount = avail_vk12.drawIndirectCount;

    VkPhysicalDeviceFeatures core_feat{};
    core_feat.shaderImageGatherExtended = avail_f2.features.shaderImageGatherExtended;
    core_feat.imageCubeArray = avail_f2.features.imageCubeArray;
    core_feat.independentBlend = avail_f2.features.independentBlend;
    core_feat.multiViewport = avail_f2.features.multiViewport;
    core_feat.geometryShader = avail_f2.features.geometryShader;
    core_feat.tessellationShader = avail_f2.features.tessellationShader;
    core_feat.shaderTessellationAndGeometryPointSize = avail_f2.features.shaderTessellationAndGeometryPointSize;
    core_feat.dualSrcBlend = avail_f2.features.dualSrcBlend;
    core_feat.sampleRateShading = avail_f2.features.sampleRateShading;
    core_feat.multiDrawIndirect = avail_f2.features.multiDrawIndirect;
    core_feat.drawIndirectFirstInstance = avail_f2.features.drawIndirectFirstInstance;
    core_feat.depthClamp = avail_f2.features.depthClamp;
    core_feat.depthBiasClamp = avail_f2.features.depthBiasClamp;
    core_feat.samplerAnisotropy = avail_f2.features.samplerAnisotropy;
    core_feat.vertexPipelineStoresAndAtomics = avail_f2.features.vertexPipelineStoresAndAtomics;
    core_feat.fragmentStoresAndAtomics = avail_f2.features.fragmentStoresAndAtomics;
    core_feat.shaderStorageImageReadWithoutFormat = avail_f2.features.shaderStorageImageReadWithoutFormat;
    core_feat.shaderStorageImageWriteWithoutFormat = avail_f2.features.shaderStorageImageWriteWithoutFormat;
    core_feat.shaderClipDistance = avail_f2.features.shaderClipDistance;
    core_feat.shaderFloat64 = avail_f2.features.shaderFloat64;
    core_feat.shaderInt64 = avail_f2.features.shaderInt64;
    core_feat.shaderInt16 = avail_f2.features.shaderInt16;
    core_feat.sparseBinding = avail_f2.features.sparseBinding;
    core_feat.sparseResidencyBuffer = avail_f2.features.sparseResidencyBuffer;
    core_feat.sparseResidencyImage2D = avail_f2.features.sparseResidencyImage2D;
    core_feat.sparseResidencyImage3D = avail_f2.features.sparseResidencyImage3D;
    core_feat.sparseResidencyAliased = avail_f2.features.sparseResidencyAliased;
    core_feat.shaderResourceMinLod = avail_f2.features.shaderResourceMinLod;
    core_feat.occlusionQueryPrecise = avail_f2.features.occlusionQueryPrecise;
    has_occlusion_query_precise = (avail_f2.features.occlusionQueryPrecise == VK_TRUE);

    std::vector<const char*> dev_exts;
    dev_exts.push_back(VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    if (ext_ext_mem_host) dev_exts.push_back(VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    if (enable_wsi_swapchain) dev_exts.push_back(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    if (enable_swap_maint1) dev_exts.push_back(VK_EXT_SWAPCHAIN_MAINTENANCE_1_EXTENSION_NAME);
    if (enable_cbc) dev_exts.push_back(VK_EXT_CUSTOM_BORDER_COLOR_EXTENSION_NAME);
    if (enable_vi_dyn) dev_exts.push_back(VK_EXT_VERTEX_INPUT_DYNAMIC_STATE_EXTENSION_NAME);
    if (enable_vi_div) dev_exts.push_back(VK_EXT_VERTEX_ATTRIBUTE_DIVISOR_EXTENSION_NAME);
    if (enable_coop_mat) dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
    if (enable_max_reconv) dev_exts.push_back(VK_KHR_SHADER_MAXIMAL_RECONVERGENCE_EXTENSION_NAME);
    if (enable_xfb) dev_exts.push_back(VK_EXT_TRANSFORM_FEEDBACK_EXTENSION_NAME);
    if (enable_eds3) dev_exts.push_back(VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    if (enable_gpl) {
        dev_exts.push_back(VK_KHR_PIPELINE_LIBRARY_EXTENSION_NAME);
        dev_exts.push_back(VK_EXT_GRAPHICS_PIPELINE_LIBRARY_EXTENSION_NAME);
    }

    VkPhysicalDeviceVulkan11Features vk11_feat{};
    vk11_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES;
    vk11_feat.pNext = &vk12_feat;
    vk11_feat.variablePointersStorageBuffer = avail_vk11.variablePointersStorageBuffer;
    vk11_feat.shaderDrawParameters = avail_vk11.shaderDrawParameters;
    vk11_feat.storageBuffer16BitAccess = avail_vk11.storageBuffer16BitAccess;
    vk11_feat.uniformAndStorageBuffer16BitAccess = avail_vk11.uniformAndStorageBuffer16BitAccess;

    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.pNext = &vk11_feat;
    VkPhysicalDeviceWorkgroupMemoryExplicitLayoutFeaturesKHR wg_feat{};
    wg_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_FEATURES_KHR;
    wg_feat.workgroupMemoryExplicitLayout = avail_wg_explicit.workgroupMemoryExplicitLayout;
    wg_feat.workgroupMemoryExplicitLayoutScalarBlockLayout = avail_wg_explicit.workgroupMemoryExplicitLayoutScalarBlockLayout;
    wg_feat.workgroupMemoryExplicitLayout8BitAccess = avail_wg_explicit.workgroupMemoryExplicitLayout8BitAccess;
    wg_feat.workgroupMemoryExplicitLayout16BitAccess = avail_wg_explicit.workgroupMemoryExplicitLayout16BitAccess;
    if (ext_wg_explicit && avail_wg_explicit.workgroupMemoryExplicitLayout == VK_TRUE) {
        dev_exts.push_back(VK_KHR_WORKGROUP_MEMORY_EXPLICIT_LAYOUT_EXTENSION_NAME);
        wg_feat.pNext = const_cast<void*>(dev_ci.pNext);
        dev_ci.pNext = &wg_feat;
    }
#ifdef VK_EXT_vertex_attribute_robustness
    VkPhysicalDeviceVertexAttributeRobustnessFeaturesEXT robust_feat{};
    robust_feat.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VERTEX_ATTRIBUTE_ROBUSTNESS_FEATURES_EXT;
    robust_feat.vertexAttributeRobustness = avail_attr_robust.vertexAttributeRobustness;
    if (ext_attr_robust && avail_attr_robust.vertexAttributeRobustness == VK_TRUE) {
        dev_exts.push_back(VK_EXT_VERTEX_ATTRIBUTE_ROBUSTNESS_EXTENSION_NAME);
        robust_feat.pNext = const_cast<void*>(dev_ci.pNext);
        dev_ci.pNext = &robust_feat;
    }
#endif
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &q_ci;
    dev_ci.pEnabledFeatures = pfnGetFeats2 ? &core_feat : nullptr;
    dev_ci.enabledExtensionCount = static_cast<uint32_t>(dev_exts.size());
    dev_ci.ppEnabledExtensionNames = dev_exts.data();

    const VkResult vr = pfnCreateDevice(physical_device, &dev_ci, nullptr, &device);
    if (vr != VK_SUCCESS) {
        platform::Log("vk_ctx: vkCreateDevice (descriptor_buffer + dynamic_rendering + BDA) failed: %d", vr);
        Shutdown();
        return false;
    }
    has_custom_border_color = enable_cbc;
    has_cooperative_hmma_16x8x16 = coop_shape_16x8x16;
    has_cooperative_hmma_16x16x16 = coop_shape_16x16x16;
    has_maximal_reconvergence = enable_max_reconv;
    has_sampler_minmax = (vk12_feat.samplerFilterMinmax == VK_TRUE);
    has_anisotropy = (core_feat.samplerAnisotropy == VK_TRUE);
    has_sparse_buffer = (core_feat.sparseBinding == VK_TRUE && core_feat.sparseResidencyBuffer == VK_TRUE);
    has_sparse_image_2d = (core_feat.sparseBinding == VK_TRUE && core_feat.sparseResidencyImage2D == VK_TRUE);
    has_sparse_image_3d = (core_feat.sparseBinding == VK_TRUE && core_feat.sparseResidencyImage3D == VK_TRUE);
    has_sparse_aliased = ((has_sparse_image_2d || has_sparse_image_3d) && core_feat.sparseResidencyAliased == VK_TRUE);
    has_tessellation_shader = (core_feat.tessellationShader == VK_TRUE);
    max_tessellation_patch_size = props.limits.maxTessellationPatchSize > 0u ? props.limits.maxTessellationPatchSize : 32u;
    max_anisotropy = props.limits.maxSamplerAnisotropy > 1.0f ? props.limits.maxSamplerAnisotropy : 1.0f;
    max_lod_bias = props.limits.maxSamplerLodBias > 0.0f ? props.limits.maxSamplerLodBias : 15.0f;
    max_image_dim_2d = props.limits.maxImageDimension2D > 0u ? props.limits.maxImageDimension2D : 4096u;
    max_image_dim_3d = props.limits.maxImageDimension3D > 0u ? props.limits.maxImageDimension3D : 2048u;

    auto load_dev = [&](const char* name) { return pfnGetDevProc(device, name); };
    #define LOAD_DEV(fn) fn = reinterpret_cast<PFN_vk##fn>(load_dev("vk" #fn))
    LOAD_DEV(DestroyDevice);
    LOAD_DEV(DeviceWaitIdle);
    LOAD_DEV(CreateSwapchainKHR);
    LOAD_DEV(DestroySwapchainKHR);
    LOAD_DEV(GetSwapchainImagesKHR);
    LOAD_DEV(AcquireNextImageKHR);
    LOAD_DEV(QueuePresentKHR);
#ifdef MARIACHII_LINUX_TITLE
    g_driver_present = QueuePresentKHR;
    QueuePresentKHR = MeteredPresent;
#endif
    if (enable_swap_maint1) {
        LOAD_DEV(ReleaseSwapchainImagesEXT);
    }
    LOAD_DEV(CreateSemaphore);
    LOAD_DEV(DestroySemaphore);
    LOAD_DEV(CreateBuffer);
    LOAD_DEV(DestroyBuffer);
    LOAD_DEV(GetBufferMemoryRequirements);
    LOAD_DEV(GetBufferDeviceAddress);
    LOAD_DEV(CreateImage);
    LOAD_DEV(DestroyImage);
    LOAD_DEV(GetImageMemoryRequirements);
    LOAD_DEV(GetImageSparseMemoryRequirements);
    LOAD_DEV(BindImageMemory);
    LOAD_DEV(QueueBindSparse);
    LOAD_DEV(CreateImageView);
    LOAD_DEV(DestroyImageView);
    driver_allocate = reinterpret_cast<PFN_vkAllocateMemory>(load_dev("vkAllocateMemory"));
    if (!driver_allocate) return false;
#ifdef MARIACHII_HOST_BUILD
    driver_free = reinterpret_cast<PFN_vkFreeMemory>(load_dev("vkFreeMemory"));
    if (!driver_free) return false;
#else
    LOAD_DEV(FreeMemory);
#endif
    LOAD_DEV(BindBufferMemory);
    LOAD_DEV(MapMemory);
    LOAD_DEV(UnmapMemory);
    LOAD_DEV(FlushMappedMemoryRanges);
    LOAD_DEV(InvalidateMappedMemoryRanges);
    LOAD_DEV(CreateShaderModule);
    LOAD_DEV(DestroyShaderModule);
    LOAD_DEV(CreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout);
    LOAD_DEV(CreateDescriptorSetLayout);
    LOAD_DEV(DestroyDescriptorSetLayout);
    LOAD_DEV(CreateDescriptorPool);
    LOAD_DEV(DestroyDescriptorPool);
    LOAD_DEV(AllocateDescriptorSets);
    LOAD_DEV(UpdateDescriptorSets);
    LOAD_DEV(CmdBindDescriptorSets);
    LOAD_DEV(CreatePipelineLayout);
    LOAD_DEV(DestroyPipelineLayout);
    LOAD_DEV(CreatePipelineCache);
    LOAD_DEV(DestroyPipelineCache);
    LOAD_DEV(GetPipelineCacheData);
    LOAD_DEV(CreateGraphicsPipelines);
    LOAD_DEV(CreateComputePipelines);
    LOAD_DEV(DestroyPipeline);
    LOAD_DEV(CreateSampler);
    LOAD_DEV(DestroySampler);
    LOAD_DEV(CreateCommandPool);
    LOAD_DEV(DestroyCommandPool);
    LOAD_DEV(ResetCommandPool);
    LOAD_DEV(AllocateCommandBuffers);
    LOAD_DEV(BeginCommandBuffer);
    LOAD_DEV(EndCommandBuffer);
    LOAD_DEV(CmdPipelineBarrier);
    LOAD_DEV(CmdBeginRendering);
    LOAD_DEV(CmdEndRendering);
    LOAD_DEV(CmdBindPipeline);
    LOAD_DEV(CmdSetViewport);
    LOAD_DEV(CmdSetScissor);
    LOAD_DEV(CmdSetBlendConstants);
    LOAD_DEV(CmdSetDepthBias);
    LOAD_DEV(CmdSetStencilCompareMask);
    LOAD_DEV(CmdSetStencilWriteMask);
    LOAD_DEV(CmdSetStencilReference);
    LOAD_DEV(CmdSetCullMode);
    LOAD_DEV(CmdSetFrontFace);
    LOAD_DEV(CmdSetDepthTestEnable);
    LOAD_DEV(CmdSetDepthWriteEnable);
    LOAD_DEV(CmdSetDepthCompareOp);
    LOAD_DEV(CmdSetDepthBiasEnable);
    LOAD_DEV(CmdSetStencilTestEnable);
    LOAD_DEV(CmdSetStencilOp);
    LOAD_DEV(CmdSetPrimitiveTopology);
    LOAD_DEV(CmdSetPrimitiveRestartEnable);
    LOAD_DEV(CmdSetRasterizerDiscardEnable);
    has_vk13_dyn_state = (CmdSetCullMode != nullptr && CmdSetFrontFace != nullptr &&
                          CmdSetDepthTestEnable != nullptr && CmdSetDepthWriteEnable != nullptr &&
                          CmdSetDepthCompareOp != nullptr && CmdSetDepthBiasEnable != nullptr &&
                          CmdSetStencilTestEnable != nullptr && CmdSetStencilOp != nullptr &&
                          CmdSetPrimitiveTopology != nullptr && CmdSetPrimitiveRestartEnable != nullptr);
    if (enable_eds3) {
        LOAD_DEV(CmdSetColorBlendEnableEXT);
        LOAD_DEV(CmdSetColorBlendEquationEXT);
        LOAD_DEV(CmdSetColorWriteMaskEXT);
        LOAD_DEV(CmdSetDepthClampEnableEXT);
        LOAD_DEV(CmdSetAlphaToCoverageEnableEXT);
        LOAD_DEV(CmdSetPolygonModeEXT);
        LOAD_DEV(CmdSetLogicOpEnableEXT);
        has_eds3_color_blend_enable = (eds3_feat.extendedDynamicState3ColorBlendEnable == VK_TRUE &&
                                       CmdSetColorBlendEnableEXT != nullptr);
        has_eds3_color_blend_equation = (eds3_feat.extendedDynamicState3ColorBlendEquation == VK_TRUE &&
                                         CmdSetColorBlendEquationEXT != nullptr);
        has_eds3_color_write_mask = (eds3_feat.extendedDynamicState3ColorWriteMask == VK_TRUE &&
                                     CmdSetColorWriteMaskEXT != nullptr);
        has_eds3_depth_clamp_enable = (eds3_feat.extendedDynamicState3DepthClampEnable == VK_TRUE &&
                                       CmdSetDepthClampEnableEXT != nullptr);
        has_eds3_alpha_to_coverage = (eds3_feat.extendedDynamicState3AlphaToCoverageEnable == VK_TRUE &&
                                      CmdSetAlphaToCoverageEnableEXT != nullptr);
        has_eds3_polygon_mode = (eds3_feat.extendedDynamicState3PolygonMode == VK_TRUE &&
                                 CmdSetPolygonModeEXT != nullptr);
        has_eds3_logic_op_enable = (eds3_feat.extendedDynamicState3LogicOpEnable == VK_TRUE &&
                                    CmdSetLogicOpEnableEXT != nullptr);
        has_eds3_blend = has_eds3_color_blend_enable && has_eds3_color_blend_equation;
    }
    has_gpl_fast_link = enable_gpl;
    has_gpl_indep_interp = enable_gpl && (gpl_props.graphicsPipelineLibraryIndependentInterpolationDecoration == VK_TRUE);
#ifdef MARIACHII_HOST_BUILD
    if (std::getenv("MARIACHII_NO_GPL")) {
        has_gpl_fast_link = false;
        has_gpl_indep_interp = false;
    }
    if (std::getenv("MARIACHII_NO_EDS3")) {
        has_eds3_blend = has_eds3_color_blend_enable = has_eds3_color_blend_equation = false;
        has_eds3_color_write_mask = has_eds3_depth_clamp_enable = has_eds3_alpha_to_coverage = false;
        has_eds3_polygon_mode = has_eds3_logic_op_enable = false;
    }
#endif
    platform::Log("vk_ctx: dyn13=%d vi_dyn=%d eds3(blend=%d mask=%d dclamp=%d a2c=%d) gpl_fast=%d",
                  has_vk13_dyn_state ? 1 : 0, (enable_vi_dyn ? 1 : 0),
                  has_eds3_blend ? 1 : 0, has_eds3_color_write_mask ? 1 : 0,
                  has_eds3_depth_clamp_enable ? 1 : 0, has_eds3_alpha_to_coverage ? 1 : 0,
                  has_gpl_fast_link ? 1 : 0);
    LOAD_DEV(CmdSetVertexInputEXT);
    has_vertex_input_dynamic_state = (enable_vi_dyn && CmdSetVertexInputEXT != nullptr);
    has_vertex_attribute_divisor = enable_vi_div;
    has_vertex_attribute_zero_divisor = enable_vi_div && (avail_vi_div.vertexAttributeInstanceRateZeroDivisor == VK_TRUE);
    LOAD_DEV(CmdBindTransformFeedbackBuffersEXT);
    LOAD_DEV(CmdBeginTransformFeedbackEXT);
    LOAD_DEV(CmdEndTransformFeedbackEXT);
    has_transform_feedback = (enable_xfb && CmdBindTransformFeedbackBuffersEXT != nullptr &&
                              CmdBeginTransformFeedbackEXT != nullptr && CmdEndTransformFeedbackEXT != nullptr);
    LOAD_DEV(CmdPushConstants);
    LOAD_DEV(CmdDraw);
    LOAD_DEV(CmdDrawIndirect);
    LOAD_DEV(CmdDrawIndexedIndirect);
    if (vk12_feat.drawIndirectCount) {
        LOAD_DEV(CmdDrawIndirectCount);
        if (CmdDrawIndirectCount == nullptr) {
            CmdDrawIndirectCount = reinterpret_cast<PFN_vkCmdDrawIndirectCount>(
                load_dev("vkCmdDrawIndirectCountKHR"));
        }
        LOAD_DEV(CmdDrawIndexedIndirectCount);
        if (CmdDrawIndexedIndirectCount == nullptr) {
            CmdDrawIndexedIndirectCount = reinterpret_cast<PFN_vkCmdDrawIndexedIndirectCount>(
                load_dev("vkCmdDrawIndexedIndirectCountKHR"));
        }
    }
    LOAD_DEV(CmdBindVertexBuffers);
    LOAD_DEV(CmdBindIndexBuffer);
    LOAD_DEV(CmdDrawIndexed);
    LOAD_DEV(CmdDispatch);
    LOAD_DEV(CmdDispatchIndirect);
    LOAD_DEV(CmdFillBuffer);
    LOAD_DEV(CmdUpdateBuffer);
    LOAD_DEV(CmdCopyBuffer);
    LOAD_DEV(CmdCopyBufferToImage);
    LOAD_DEV(CmdCopyImageToBuffer);
    LOAD_DEV(CmdCopyImage);
    LOAD_DEV(CmdBlitImage);
    LOAD_DEV(CmdClearColorImage);
    LOAD_DEV(CmdClearDepthStencilImage);
    LOAD_DEV(CmdClearAttachments);
    LOAD_DEV(CmdExecuteCommands);
    LOAD_DEV(CmdResetQueryPool);
    LOAD_DEV(CmdWriteTimestamp);
    LOAD_DEV(CmdBeginQuery);
    LOAD_DEV(CmdEndQuery);
    LOAD_DEV(CmdCopyQueryPoolResults);
    LOAD_DEV(CreateQueryPool);
    LOAD_DEV(DestroyQueryPool);
    LOAD_DEV(GetQueryPoolResults);
    LOAD_DEV(CreateFence);
    LOAD_DEV(DestroyFence);
    LOAD_DEV(GetFenceStatus);
    LOAD_DEV(CreateEvent);
    LOAD_DEV(DestroyEvent);
    LOAD_DEV(ResetEvent);
    LOAD_DEV(GetEventStatus);
    LOAD_DEV(CmdSetEvent);
    LOAD_DEV(ResetFences);
    LOAD_DEV(WaitForFences);
    LOAD_DEV(QueueSubmit);
    LOAD_DEV(GetDescriptorSetLayoutSizeEXT);
    LOAD_DEV(GetDescriptorSetLayoutBindingOffsetEXT);
    LOAD_DEV(GetDescriptorEXT);
    LOAD_DEV(CmdBindDescriptorBuffersEXT);
    LOAD_DEV(CmdSetDescriptorBufferOffsetsEXT);
    #undef LOAD_DEV

    auto pfnGetQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(load_dev("vkGetDeviceQueue"));
    pfnGetQueue(device, graphics_queue_family, 0, &graphics_queue);

    has_descriptor_buffer = (GetDescriptorEXT != nullptr && CmdBindDescriptorBuffersEXT != nullptr &&
                             CmdSetDescriptorBufferOffsetsEXT != nullptr);
    has_dynamic_rendering = (CmdBeginRendering != nullptr && CmdEndRendering != nullptr);

    if (enable_wsi_swapchain) {
        auto pfnDispProps = reinterpret_cast<PFN_vkGetPhysicalDeviceDisplayPropertiesKHR>(
            load_inst(instance, "vkGetPhysicalDeviceDisplayPropertiesKHR"));
        auto pfnModes = reinterpret_cast<PFN_vkGetDisplayModePropertiesKHR>(
            load_inst(instance, "vkGetDisplayModePropertiesKHR"));
        auto pfnCreateSurf = reinterpret_cast<PFN_vkCreateDisplayPlaneSurfaceKHR>(
            load_inst(instance, "vkCreateDisplayPlaneSurfaceKHR"));
        auto pfnSurfCaps = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceCapabilitiesKHR>(
            load_inst(instance, "vkGetPhysicalDeviceSurfaceCapabilitiesKHR"));
        auto pfnSurfFmts = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfaceFormatsKHR>(
            load_inst(instance, "vkGetPhysicalDeviceSurfaceFormatsKHR"));
        auto pfnSurfPModes = reinterpret_cast<PFN_vkGetPhysicalDeviceSurfacePresentModesKHR>(
            load_inst(instance, "vkGetPhysicalDeviceSurfacePresentModesKHR"));

        uint32_t dcount = 1;
        VkDisplayPropertiesKHR disp{};
        bool windowed = false;
#ifdef MARIACHII_HOST_BUILD
        windowed = (g_host_surface != nullptr);
#endif
        if (windowed || (pfnDispProps && pfnModes && pfnCreateSurf &&
                         pfnDispProps(physical_device, &dcount, &disp) >= 0 && dcount > 0)) {
            uint32_t mcount = 0;
            if (!windowed) pfnModes(physical_device, disp.display, &mcount, nullptr);
            std::vector<VkDisplayModePropertiesKHR> mlist(mcount);
            if (!windowed) pfnModes(physical_device, disp.display, &mcount, mlist.data());
#ifdef MARIACHII_HOST_BUILD
            if (windowed) {
                VkDisplayModePropertiesKHR mode{};
                mode.parameters.visibleRegion = g_host_surface->extent;
                mode.parameters.refreshRate = g_host_surface->refresh_mhz;
                mlist.push_back(mode);
            }
#endif
            // Largest mode up to 1080p; break equal-size ties by highest refresh rate up to 60 Hz
            // so CEA-861 EDIDs listing 1080p24/30 before 1080p60 don't lock the swapchain to 24/30 FPS.
            const VkDisplayModePropertiesKHR* chosen = mlist.empty() ? nullptr : &mlist.front();
            const VkDisplayModePropertiesKHR* best = nullptr;
            for (const auto& m : mlist) {
                const auto& r = m.parameters.visibleRegion;
                if (r.height > 1080) continue;
                if (!best || r.height > best->parameters.visibleRegion.height ||
                    (r.height == best->parameters.visibleRegion.height && r.width > best->parameters.visibleRegion.width)) {
                    best = &m;
                } else if (r.height == best->parameters.visibleRegion.height &&
                           r.width == best->parameters.visibleRegion.width) {
                    const uint32_t hz = m.parameters.refreshRate;
                    const uint32_t bhz = best->parameters.refreshRate;
                    const bool hz_ok = (hz > 0 && hz <= 60500u);
                    const bool bhz_ok = (bhz > 0 && bhz <= 60500u);
                    if ((hz_ok && (!bhz_ok || hz > bhz)) || (!hz_ok && !bhz_ok && hz > bhz)) {
                        best = &m;
                    }
                }
            }
            if (best) chosen = best;
#ifndef MARIACHII_HOST_BUILD
            // The driver lists 119.88 Hz modes only while the output runs at 119.88 Hz, and then flips on every
            // vblank whatever mode the swapchain uses: default to holding two vblanks (60 Hz) for Frontend and
            // native 60 FPS gameplay, and switch dynamically to rate=0 (119.88 Hz) when Adaptive FrameGen targets >60 FPS.
            bool fast_output = false;
            uint32_t max_hz = chosen ? chosen->parameters.refreshRate : 60000u;
            for (const auto& m : mlist) {
                if (m.parameters.refreshRate > max_hz) max_hz = m.parameters.refreshRate;
                fast_output |= m.parameters.refreshRate > 61000u;
            }
            display_supports_120hz = fast_output;
            display_max_refresh_mhz = fast_output ? std::max(max_hz, 119880u) : (max_hz > 0u ? max_hz : 60000u);
            high_refresh_output_active = false;
            if (chosen && fast_output && chosen->parameters.refreshRate <= 61000u) {
                const int fr = wsi_videoout_set_flip_rate(1);
                platform::SetFlipCadence(119880u, fr == 0 ? 2u : 0u);
                platform::Log("vk_wsi: 119.88 Hz display ready (max=%u mHz), %u mHz base mode: flip rate 1 (rc=%d)",
                              display_max_refresh_mhz, chosen->parameters.refreshRate, fr);
            } else if (chosen) {
                platform::SetFlipCadence(chosen->parameters.refreshRate, 1u);
            }
#else
            display_max_refresh_mhz = chosen && chosen->parameters.refreshRate > 0u
                                          ? chosen->parameters.refreshRate
                                          : 60000u;
            display_supports_120hz = (display_max_refresh_mhz > 61000u);
#endif
            if (chosen) {
                VkDisplaySurfaceCreateInfoKHR dsci{};
                dsci.sType = VK_STRUCTURE_TYPE_DISPLAY_SURFACE_CREATE_INFO_KHR;
                dsci.displayMode = chosen->displayMode;
                dsci.transform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
                dsci.globalAlpha = 1.0f;
                dsci.alphaMode = VK_DISPLAY_PLANE_ALPHA_OPAQUE_BIT_KHR;
                dsci.imageExtent = chosen->parameters.visibleRegion;
#ifdef MARIACHII_HOST_BUILD
                const VkResult surface_result =
                    windowed ? g_host_surface->create(instance, vkGetInstanceProcAddr, &surface)
                             : pfnCreateSurf(instance, &dsci, nullptr, &surface);
#else
                const VkResult surface_result = pfnCreateSurf(instance, &dsci, nullptr, &surface);
#endif
                if (surface_result == VK_SUCCESS) {
                    VkSurfaceCapabilitiesKHR caps{};
                    if (pfnSurfCaps) pfnSurfCaps(physical_device, surface, &caps);
                    uint32_t fcount = 0;
                    if (pfnSurfFmts) pfnSurfFmts(physical_device, surface, &fcount, nullptr);
                    std::vector<VkSurfaceFormatKHR> fmts(fcount);
                    if (fcount > 0) pfnSurfFmts(physical_device, surface, &fcount, fmts.data());
                    swapchain_format = fmts.empty() ? VK_FORMAT_B8G8R8A8_UNORM : fmts[0].format;
                    VkColorSpaceKHR cs = fmts.empty() ? VK_COLOR_SPACE_SRGB_NONLINEAR_KHR : fmts[0].colorSpace;
                    for (const auto& sf : fmts) {
                        if (sf.format == VK_FORMAT_B8G8R8A8_UNORM || sf.format == VK_FORMAT_R8G8B8A8_UNORM) {
                            swapchain_format = sf.format;
                            cs = sf.colorSpace;
                            break;
                        }
                    }
                    swapchain_extent = chosen->parameters.visibleRegion;
                    if (swapchain_extent.width != 1920u || swapchain_extent.height != 1080u) {
                        platform::Log("vk: WARN | display mode %ux%u is not 1920x1080; direct-to-swapchain passes may be clipped",
                                      swapchain_extent.width, swapchain_extent.height);
                    }

                    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
                    uint32_t pm_mask = 0;
                    if (pfnSurfPModes) {
                        uint32_t pmc = 0;
                        pfnSurfPModes(physical_device, surface, &pmc, nullptr);
                        if (pmc > 0) {
                            std::vector<VkPresentModeKHR> pms(pmc);
                            pfnSurfPModes(physical_device, surface, &pmc, pms.data());
                            bool has_mailbox = false, has_immediate = false;
                            for (auto pm : pms) {
                                if (static_cast<uint32_t>(pm) < 32u) pm_mask |= (1u << static_cast<uint32_t>(pm));
                                if (pm == VK_PRESENT_MODE_MAILBOX_KHR) has_mailbox = true;
                                if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) has_immediate = true;
                            }
                            // Guest TickVsync() already paces presentation to exact 60.0 Hz; prefer MAILBOX (tear-free, non-blocking Acquire)
                            if (has_mailbox) chosen_pm = VK_PRESENT_MODE_MAILBOX_KHR;
                            else if (has_immediate) chosen_pm = VK_PRESENT_MODE_IMMEDIATE_KHR;
                        }
                    }

                    VkSwapchainCreateInfoKHR sci{};
                    sci.sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
                    sci.surface = surface;
                    // 5 swapchain images (matching PS5 videoout caps 2..5) keeps FIFO vkAcquireNextImageKHR non-blocking
                    sci.minImageCount = caps.minImageCount > 5 ? caps.minImageCount : 5;
                    if (sci.minImageCount > kMaxSwapchainImages) sci.minImageCount = kMaxSwapchainImages;
                    if (caps.maxImageCount > 0 && sci.minImageCount > caps.maxImageCount) {
                        sci.minImageCount = caps.maxImageCount;
                    }
                    sci.imageFormat = swapchain_format;
                    sci.imageColorSpace = cs;
                    sci.imageExtent = swapchain_extent;
                    sci.imageArrayLayers = 1;
                    sci.imageUsage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT |
                                     (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_SRC_BIT) |
                                     (caps.supportedUsageFlags & VK_IMAGE_USAGE_TRANSFER_DST_BIT);
                    swapchain_can_transfer_dst = ((sci.imageUsage & VK_IMAGE_USAGE_TRANSFER_DST_BIT) != 0);
                    sci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
                    sci.preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR;
                    sci.compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
                    sci.presentMode = chosen_pm;
                    sci.clipped = VK_TRUE;

                    if (CreateSwapchainKHR(device, &sci, nullptr, &swapchain) == VK_SUCCESS) {
                        uint32_t icount = 0;
                        GetSwapchainImagesKHR(device, swapchain, &icount, nullptr);
                        if (icount == 0 || icount > kMaxSwapchainImages) {
                            platform::Log("vk_wsi: swapchain image count %u unsupported (max %u)", icount, kMaxSwapchainImages);
                            DestroySwapchainKHR(device, swapchain, nullptr);
                            swapchain = VK_NULL_HANDLE;
                        } else {
                            swapchain_image_count = icount;
                            GetSwapchainImagesKHR(device, swapchain, &icount, swapchain_images);
                            for (uint32_t i = 0; i < swapchain_image_count; ++i) {
                                VkImageViewCreateInfo ivci{};
                                ivci.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
                                ivci.image = swapchain_images[i];
                                ivci.viewType = VK_IMAGE_VIEW_TYPE_2D;
                                ivci.format = swapchain_format;
                                ivci.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};
                                CreateImageView(device, &ivci, nullptr, &swapchain_views[i]);
                            }
                            has_swapchain = (swapchain_image_count > 0);
                            swapchain_refresh_mhz = chosen->parameters.refreshRate > 0 ? chosen->parameters.refreshRate : 60000u;
                            platform::Log("vk_wsi: ZERO-COPY VK_KHR_swapchain OK | %ux%u @ %u mHz | %u images (caps %u..%u) | fmt=%d | pmode=%d (mask=0x%x)",
                                          swapchain_extent.width, swapchain_extent.height,
                                          chosen->parameters.refreshRate, swapchain_image_count,
                                          caps.minImageCount, caps.maxImageCount,
                                          static_cast<int>(swapchain_format),
                                          static_cast<int>(chosen_pm), pm_mask);
                        }
                    }
                }
            }
        }
    }

    platform::Log(
        "vk_ctx: init OK | dev=%s | ubo_desc_size=%zu | desc_buf_align=%llu | ts_period=%.2f ns | desc_buf=%d dyn_rend=%d dyn13=%d dyn_vi=%d xfb=%d sparse_buf=%d sparse_3d=%d max3d=%u sg32=0x%x coop_ext=%d(n=%u 16x8=%d 16x16=%d) wsi=%d",
        props.deviceName, desc_buf_props.uniformBufferDescriptorSize,
        static_cast<unsigned long long>(desc_buf_props.descriptorBufferOffsetAlignment),
        timestamp_period_ns, has_descriptor_buffer, has_dynamic_rendering,
        has_vk13_dyn_state, has_vertex_input_dynamic_state, has_transform_feedback ? 1 : 0,
        has_sparse_buffer ? 1 : 0, has_sparse_image_3d ? 1 : 0, max_image_dim_3d,
        subgroup_size_stages,
        ext_coop_mat ? 1 : 0, coop_shape_count,
        has_cooperative_hmma_16x8x16 ? 1 : 0, has_cooperative_hmma_16x16x16 ? 1 : 0,
        has_swapchain);
    const bool ready = has_descriptor_buffer && has_dynamic_rendering;
#ifndef MARIACHII_HOST_BUILD
    if (ready) platform::MemoryAccount::InitUploadReserve();
#endif
    return ready;
}

void VkContext::Shutdown() {
    if (device && DestroyDevice) {
        if (DeviceWaitIdle) WaitDevice();
        for (uint32_t i = 0; i < swapchain_image_count; ++i) {
            if (swapchain_views[i] && DestroyImageView) {
                DestroyImageView(device, swapchain_views[i], nullptr);
                swapchain_views[i] = VK_NULL_HANDLE;
            }
        }
        swapchain_image_count = 0;
        if (swapchain && DestroySwapchainKHR) {
            DestroySwapchainKHR(device, swapchain, nullptr);
            swapchain = VK_NULL_HANDLE;
        }
        has_swapchain = false;
        DestroyDevice(device, nullptr);
#ifndef MARIACHII_HOST_BUILD
        platform::MemoryAccount::ShutdownUploadReserve();
#endif
        device = VK_NULL_HANDLE;
    }
    if (surface && instance && DestroySurfaceKHR) {
        DestroySurfaceKHR(instance, surface, nullptr);
        surface = VK_NULL_HANDLE;
    }
    if (instance && DestroyInstance) {
#if !defined(MARIACHII_PUBLIC_BUILD) && !defined(MARIACHII_HOST_BUILD)
        if (debug_report_callback != VK_NULL_HANDLE && DestroyDebugReportCallbackEXT != nullptr) {
            DestroyDebugReportCallbackEXT(instance, debug_report_callback, nullptr);
            debug_report_callback = VK_NULL_HANDLE;
        }
#endif
        DestroyInstance(instance, nullptr);
        instance = VK_NULL_HANDLE;
    }
}

bool VkContext::SetHighRefreshOutput(bool enable) {
    const bool want = enable && display_supports_120hz;
    if (high_refresh_output_active == want) return want;
#ifndef MARIACHII_HOST_BUILD
    const int rate = want ? 0 : 1;
    const int rc = wsi_videoout_set_flip_rate(rate);
    if (rc == 0) {
        high_refresh_output_active = want;
        platform::UpdateFlipDivisor(want ? 1u : 2u);
        platform::Log("vk_wsi: output flip rate -> %d (%s)",
                      rate, want ? "119.88 Hz Adaptive FrameGen" : "59.94 Hz Native");
    } else {
        platform::Log("vk_wsi: WARN wsi_videoout_set_flip_rate(%d) failed (rc=%d)", rate, rc);
    }
#else
    high_refresh_output_active = want;
#endif
    return high_refresh_output_active;
}

uint32_t VkContext::FindMemoryType(uint32_t type_bits, VkMemoryPropertyFlags required) const {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        if ((type_bits & (1u << i)) &&
            (mem_props.memoryTypes[i].propertyFlags & required) == required) {
            return i;
        }
    }
    return UINT32_MAX;
}

} // namespace mariachii::gpu
