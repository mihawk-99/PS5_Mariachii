// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/vk_context.h"
#include "memory/guest_memory.h"
#include "shader/lichii_sass_bridge.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/fast_mem.h"
#include "platform/ps5/log.h"
#include "src/live_bringup.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "src/phase1_tests.h"
#include "src/phase3_tests.h"
#include "src/phase4_tests.h"
#include "ui/config.h"
#include "ui/frontend.h"
#include "ui/library.h"
#include "ui/players.h"
#include "ui/ui_renderer.h"
#include "platform/cache_flush.h"

#define VK_NO_PROTOTYPES
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>
#include <vulkan/vulkan.h>

extern "C" PFN_vkVoidFunction vk_icdGetInstanceProcAddr(VkInstance instance, const char* pName);

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <errno.h>
#include <immintrin.h>
#include <memory>
#include <pthread.h>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

using namespace mariachii;

namespace {

inline void FlushCacheLines(const void* ptr, size_t bytes) {
    const auto* p = static_cast<const uint8_t*>(ptr);
    for (size_t off = 0; off < bytes; off += 64) {
        mariachii::platform::FlushCacheLine(p + off);
    }
    _mm_mfence();
}

// ----------------------------------------------------------------- Memory tests

[[maybe_unused]] bool TestTouchAndCool(memory::GuestMemory& mem) {
    constexpr size_t kUnits = 256; // 16 MiB
    uint8_t* base = mem.BackingBase();
    mem.ResetFaultStats();

    // 1. Touch-on-demand via SIGSEGV (verify pre-zeroed and write unique pattern)
    const uint64_t t0 = platform::NowNs();
    bool zero_ok = true;
    for (size_t u = 0; u < kUnits; ++u) {
        auto* p = reinterpret_cast<uint64_t*>(base + u * memory::kUnitSize);
        if (p[0] != 0 || p[4095] != 0 || p[8191] != 0) {
            zero_ok = false;
        }
        p[0] = 0xCAFE000000000000ull | u;
        p[8191] = 0xBEEF000000000000ull | u;
    }
    const uint64_t t1 = platform::NowNs();
    const auto touch_stats = mem.GetFaultStats();
    const double us_per_touch = static_cast<double>(t1 - t0) / (1000.0 * kUnits);

    // 2. Park all 256 units in 64-unit batches
    const uint64_t c0 = platform::NowNs();
    const size_t parked = mem.CoolRange(0, kUnits);
    const uint64_t c1 = platform::NowNs();
    const double us_per_cool = static_cast<double>(c1 - c0) / (1000.0 * kUnits);

    // 3. Re-warm all 256 units via SIGSEGV and verify preserved data
    mem.ResetFaultStats();
    const uint64_t w0 = platform::NowNs();
    bool data_ok = true;
    for (size_t u = 0; u < kUnits; ++u) {
        auto* p = reinterpret_cast<const uint64_t*>(base + u * memory::kUnitSize);
        if (p[0] != (0xCAFE000000000000ull | u) || p[8191] != (0xBEEF000000000000ull | u)) {
            data_ok = false;
        }
    }
    const uint64_t w1 = platform::NowNs();
    const auto rewarm_stats = mem.GetFaultStats();
    const double us_per_rewarm = static_cast<double>(w1 - w0) / (1000.0 * kUnits);

    // 4. Verify fastmem alias maps the same physical unit
    bool fastmem_ok = mem.MapFastmemUnit(0x10000000ull, 42);
    if (fastmem_ok) {
        auto* alias = reinterpret_cast<uint64_t*>(mem.FastmemBase() + 0x10000000ull);
        if (alias[0] != (0xCAFE000000000000ull | 42ull)) {
            fastmem_ok = false;
        }
        alias[1] = 0x123456789abcdef0ull;
        auto* backing = reinterpret_cast<uint64_t*>(base + 42 * memory::kUnitSize);
        if (backing[1] != 0x123456789abcdef0ull) {
            fastmem_ok = false;
        }
    }

    const bool ok = zero_ok && data_ok && fastmem_ok && (parked == kUnits) &&
                    (touch_stats.backing_faults == kUnits) && (rewarm_stats.rewarm_faults == kUnits);
    platform::Log(
        "mem_touch_cool: %s | touch=%.2f us/unit (stock_hits=%llu/%llu) | cool=%.2f us/unit (%zu parked) | rewarm=%.2f us/unit (max=%.1f us) | fastmem_alias=%s",
        ok ? "PASS" : "FAIL", us_per_touch,
        static_cast<unsigned long long>(touch_stats.stock_hits),
        static_cast<unsigned long long>(touch_stats.backing_faults),
        us_per_cool, parked, us_per_rewarm,
        static_cast<double>(rewarm_stats.max_fault_ns) / 1000.0,
        fastmem_ok ? "OK" : "FAIL");
    return ok;
}

struct ParallelFaultArgs {
    memory::GuestMemory* mem;
    size_t start_unit;
    size_t count;
    uint32_t thread_id;
    std::atomic<int>* ready_barrier;
    bool ok;
};

void* ParallelFaultWorker(void* raw) {
    auto* a = static_cast<ParallelFaultArgs*>(raw);
    a->ready_barrier->fetch_add(1, std::memory_order_acq_rel);
    while (a->ready_barrier->load(std::memory_order_acquire) < 4) {
        _mm_pause();
    }

    uint8_t* base = a->mem->BackingBase();
    bool ok = true;
    for (size_t i = 0; i < a->count; ++i) {
        const size_t u = a->start_unit + i;
        auto* p = reinterpret_cast<uint64_t*>(base + u * memory::kUnitSize);
        if (p[0] != 0) ok = false;
        p[0] = (static_cast<uint64_t>(a->thread_id) << 32) | u;
    }
    for (size_t i = 0; i < a->count; ++i) {
        const size_t u = a->start_unit + i;
        auto* p = reinterpret_cast<const uint64_t*>(base + u * memory::kUnitSize);
        if (p[0] != ((static_cast<uint64_t>(a->thread_id) << 32) | u)) ok = false;
    }
    a->ok = ok;
    return nullptr;
}

[[maybe_unused]] bool TestParallelFaults(memory::GuestMemory& mem) {
    constexpr int kThreads = 4;
    constexpr size_t kUnitsPerThread = 128; // 512 units total (32 MiB)
    constexpr size_t kBaseUnit = 1024;

    std::atomic<int> barrier{0};
    ParallelFaultArgs args[kThreads]{};
    pthread_t threads[kThreads]{};

    mem.ResetFaultStats();
    const uint64_t t0 = platform::NowNs();
    for (int i = 0; i < kThreads; ++i) {
        args[i] = {&mem, kBaseUnit + static_cast<size_t>(i) * kUnitsPerThread,
                   kUnitsPerThread, static_cast<uint32_t>(i + 1), &barrier, false};
        pthread_create(&threads[i], nullptr, ParallelFaultWorker, &args[i]);
    }
    bool all_ok = true;
    for (int i = 0; i < kThreads; ++i) {
        pthread_join(threads[i], nullptr);
        all_ok = all_ok && args[i].ok;
    }
    const uint64_t t1 = platform::NowNs();
    const auto st = mem.GetFaultStats();
    const double total_ms = static_cast<double>(t1 - t0) / 1e6;
    const double us_per_unit = static_cast<double>(t1 - t0) / (1000.0 * kThreads * kUnitsPerThread);

    const bool ok = all_ok && (st.backing_faults == kThreads * kUnitsPerThread);
    platform::Log(
        "mem_parallel_4t: %s | 4 threads x %zu units = %.2f ms (%.2f us/unit wall, stock_hits=%llu/%llu)",
        ok ? "PASS" : "FAIL", kUnitsPerThread, total_ms, us_per_unit,
        static_cast<unsigned long long>(st.stock_hits),
        static_cast<unsigned long long>(st.backing_faults));
    return ok;
}

[[maybe_unused]] bool TestDirtyBitmap(memory::GuestMemory& mem) {
    auto& bm = mem.DirtyPages();
    bm.ClearAll();

    bool ok = true;
    // Correctness check across word boundaries
    bm.MarkRange(4096ull * 62, 4096ull * 5); // pages 62..66 (crosses 64-bit word boundary)
    if (bm.IsPageDirty(61) || !bm.IsPageDirty(62) || !bm.IsPageDirty(64) ||
        !bm.IsPageDirty(66) || bm.IsPageDirty(67)) {
        ok = false;
    }
    if (!bm.ConsumeRange(4096ull * 62, 4096ull * 5)) ok = false;
    if (bm.ConsumeRange(4096ull * 62, 4096ull * 5)) ok = false; // second consume must be clean

    // Throughput check: 200,000 mark + consume pairs
    constexpr int kOps = 200'000;
    const uint64_t t0 = platform::NowNs();
    for (int i = 0; i < kOps; ++i) {
        const uint64_t off = static_cast<uint64_t>(i & 65535) * 4096ull;
        bm.MarkRange(off, 4096);
    }
    const uint64_t t1 = platform::NowNs();
    int hits = 0;
    for (int i = 0; i < kOps; ++i) {
        const uint64_t off = static_cast<uint64_t>(i & 65535) * 4096ull;
        hits += bm.ConsumeRange(off, 4096) ? 1 : 0;
    }
    const uint64_t t2 = platform::NowNs();
    if (hits != 65536) ok = false;

    platform::Log("dirty_bitmap: %s | mark=%.1f ns/op | consume=%.1f ns/op",
                  ok ? "PASS" : "FAIL",
                  static_cast<double>(t1 - t0) / kOps,
                  static_cast<double>(t2 - t1) / kOps);
    return ok;
}

// ----------------------------------------------------------------- RADV + External Memory Host

bool HasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

[[maybe_unused]] bool TestRadvZeroCopyHostMemory(memory::GuestMemory& mem) {
    auto load_inst = [](VkInstance inst, const char* name) {
        return vk_icdGetInstanceProcAddr(inst, name);
    };
    auto pfnCreateInstance =
        reinterpret_cast<PFN_vkCreateInstance>(load_inst(VK_NULL_HANDLE, "vkCreateInstance"));
    if (pfnCreateInstance == nullptr) {
        platform::Log("radv: FAIL | vkCreateInstance not found via vk_icdGetInstanceProcAddr");
        return false;
    }

    VkApplicationInfo app_info{};
    app_info.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
    app_info.pApplicationName = "PS5 Mariachii Phase 0";
    app_info.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo inst_ci{};
    inst_ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
    inst_ci.pApplicationInfo = &app_info;

    VkInstance instance = VK_NULL_HANDLE;
    VkResult vr = pfnCreateInstance(&inst_ci, nullptr, &instance);
    if (vr != VK_SUCCESS) {
        platform::Log("radv: FAIL | vkCreateInstance returned %d", vr);
        return false;
    }

    auto pfnDestroyInstance = reinterpret_cast<PFN_vkDestroyInstance>(load_inst(instance, "vkDestroyInstance"));
    auto pfnEnumeratePhysicalDevices = reinterpret_cast<PFN_vkEnumeratePhysicalDevices>(load_inst(instance, "vkEnumeratePhysicalDevices"));
    auto pfnGetPhysicalDeviceProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceProperties>(load_inst(instance, "vkGetPhysicalDeviceProperties"));
    auto pfnEnumerateDeviceExtensionProperties = reinterpret_cast<PFN_vkEnumerateDeviceExtensionProperties>(load_inst(instance, "vkEnumerateDeviceExtensionProperties"));
    auto pfnGetPhysicalDeviceQueueFamilyProperties = reinterpret_cast<PFN_vkGetPhysicalDeviceQueueFamilyProperties>(load_inst(instance, "vkGetPhysicalDeviceQueueFamilyProperties"));
    auto pfnCreateDevice = reinterpret_cast<PFN_vkCreateDevice>(load_inst(instance, "vkCreateDevice"));
    auto pfnGetDeviceProcAddr = reinterpret_cast<PFN_vkGetDeviceProcAddr>(load_inst(instance, "vkGetDeviceProcAddr"));

    uint32_t pd_count = 0;
    pfnEnumeratePhysicalDevices(instance, &pd_count, nullptr);
    if (pd_count == 0) {
        platform::Log("radv: FAIL | no physical devices");
        pfnDestroyInstance(instance, nullptr);
        return false;
    }
    std::vector<VkPhysicalDevice> pds(pd_count);
    pfnEnumeratePhysicalDevices(instance, &pd_count, pds.data());
    VkPhysicalDevice pd = pds[0];

    VkPhysicalDeviceProperties props{};
    pfnGetPhysicalDeviceProperties(pd, &props);

    uint32_t ext_count = 0;
    pfnEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, nullptr);
    std::vector<VkExtensionProperties> exts(ext_count);
    pfnEnumerateDeviceExtensionProperties(pd, nullptr, &ext_count, exts.data());

    const bool has_ext_host = HasExtension(exts, VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME);
    const bool has_desc_buf = HasExtension(exts, VK_EXT_DESCRIPTOR_BUFFER_EXTENSION_NAME);
    const bool has_dyn_rend = HasExtension(exts, VK_KHR_DYNAMIC_RENDERING_EXTENSION_NAME);
    const bool has_eds3 = HasExtension(exts, VK_EXT_EXTENDED_DYNAMIC_STATE_3_EXTENSION_NAME);
    platform::Log(
        "radv: device='%s' api=%u.%u.%u | ext_mem_host=%d desc_buffer=%d dyn_render=%d eds3=%d",
        props.deviceName, VK_API_VERSION_MAJOR(props.apiVersion),
        VK_API_VERSION_MINOR(props.apiVersion), VK_API_VERSION_PATCH(props.apiVersion),
        has_ext_host, has_desc_buf, has_dyn_rend, has_eds3);

    if (!has_ext_host) {
        platform::Log("radv: FAIL | VK_EXT_external_memory_host not supported");
        pfnDestroyInstance(instance, nullptr);
        return false;
    }

    uint32_t qf_count = 0;
    pfnGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, nullptr);
    std::vector<VkQueueFamilyProperties> qfs(qf_count);
    pfnGetPhysicalDeviceQueueFamilyProperties(pd, &qf_count, qfs.data());
    uint32_t qf_idx = 0;
    for (uint32_t i = 0; i < qf_count; ++i) {
        if (qfs[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) {
            qf_idx = i;
            break;
        }
    }

    float q_prio = 1.0f;
    VkDeviceQueueCreateInfo q_ci{};
    q_ci.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
    q_ci.queueFamilyIndex = qf_idx;
    q_ci.queueCount = 1;
    q_ci.pQueuePriorities = &q_prio;

    const char* dev_exts[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME};
    VkDeviceCreateInfo dev_ci{};
    dev_ci.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
    dev_ci.queueCreateInfoCount = 1;
    dev_ci.pQueueCreateInfos = &q_ci;
    dev_ci.enabledExtensionCount = 1;
    dev_ci.ppEnabledExtensionNames = dev_exts;

    VkDevice device = VK_NULL_HANDLE;
    vr = pfnCreateDevice(pd, &dev_ci, nullptr, &device);
    if (vr != VK_SUCCESS) {
        platform::Log("radv: FAIL | vkCreateDevice returned %d", vr);
        pfnDestroyInstance(instance, nullptr);
        return false;
    }

    auto load_dev = [&](const char* name) { return pfnGetDeviceProcAddr(device, name); };
    auto pfnDestroyDevice = reinterpret_cast<PFN_vkDestroyDevice>(load_dev("vkDestroyDevice"));
    auto pfnGetDeviceQueue = reinterpret_cast<PFN_vkGetDeviceQueue>(load_dev("vkGetDeviceQueue"));
    auto pfnGetHostProps = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(load_dev("vkGetMemoryHostPointerPropertiesEXT"));
    auto pfnCreateBuffer = reinterpret_cast<PFN_vkCreateBuffer>(load_dev("vkCreateBuffer"));
    auto pfnDestroyBuffer = reinterpret_cast<PFN_vkDestroyBuffer>(load_dev("vkDestroyBuffer"));
    auto pfnGetBufferMemoryRequirements = reinterpret_cast<PFN_vkGetBufferMemoryRequirements>(load_dev("vkGetBufferMemoryRequirements"));
    auto pfnAllocateMemory = reinterpret_cast<PFN_vkAllocateMemory>(load_dev("vkAllocateMemory"));
    auto pfnFreeMemory = reinterpret_cast<PFN_vkFreeMemory>(load_dev("vkFreeMemory"));
    auto pfnBindBufferMemory = reinterpret_cast<PFN_vkBindBufferMemory>(load_dev("vkBindBufferMemory"));
    auto pfnCreateCommandPool = reinterpret_cast<PFN_vkCreateCommandPool>(load_dev("vkCreateCommandPool"));
    auto pfnDestroyCommandPool = reinterpret_cast<PFN_vkDestroyCommandPool>(load_dev("vkDestroyCommandPool"));
    auto pfnAllocateCommandBuffers = reinterpret_cast<PFN_vkAllocateCommandBuffers>(load_dev("vkAllocateCommandBuffers"));
    auto pfnCreateFence = reinterpret_cast<PFN_vkCreateFence>(load_dev("vkCreateFence"));
    auto pfnDestroyFence = reinterpret_cast<PFN_vkDestroyFence>(load_dev("vkDestroyFence"));
    auto pfnWaitForFences = reinterpret_cast<PFN_vkWaitForFences>(load_dev("vkWaitForFences"));
    auto pfnBeginCommandBuffer = reinterpret_cast<PFN_vkBeginCommandBuffer>(load_dev("vkBeginCommandBuffer"));
    auto pfnCmdCopyBuffer = reinterpret_cast<PFN_vkCmdCopyBuffer>(load_dev("vkCmdCopyBuffer"));
    auto pfnEndCommandBuffer = reinterpret_cast<PFN_vkEndCommandBuffer>(load_dev("vkEndCommandBuffer"));
    auto pfnQueueSubmit = reinterpret_cast<PFN_vkQueueSubmit>(load_dev("vkQueueSubmit"));

    VkQueue queue = VK_NULL_HANDLE;
    pfnGetDeviceQueue(device, qf_idx, 0, &queue);

    if (pfnGetHostProps == nullptr) {
        platform::Log("radv: FAIL | vkGetMemoryHostPointerPropertiesEXT missing");
        pfnDestroyDevice(device, nullptr);
        pfnDestroyInstance(instance, nullptr);
        return false;
    }

    // Use two warm 64 KiB direct-memory units from GuestMemory as zero-copy src and dst
    constexpr size_t kSrcUnit = 4096;
    constexpr size_t kDstUnit = 4097;
    if (!mem.EnsureWarm(kSrcUnit) || !mem.EnsureWarm(kDstUnit)) {
        platform::Log("radv: FAIL | EnsureWarm failed");
        pfnDestroyDevice(device, nullptr);
        pfnDestroyInstance(instance, nullptr);
        return false;
    }
    uint8_t* src_ptr = mem.BackingBase() + kSrcUnit * memory::kUnitSize;
    uint8_t* dst_ptr = mem.BackingBase() + kDstUnit * memory::kUnitSize;

    for (size_t i = 0; i < memory::kUnitSize; ++i) {
        src_ptr[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xffu);
        dst_ptr[i] = 0xAA;
    }
    // PS5 direct memory is CPU-cached (WB); flush before GPU reads src and writes dst
    FlushCacheLines(src_ptr, memory::kUnitSize);
    FlushCacheLines(dst_ptr, memory::kUnitSize);

    auto import_unit = [&](void* host_ptr, VkBuffer* out_buf, VkDeviceMemory* out_mem) -> bool {
        VkExternalMemoryBufferCreateInfo ext_buf_ci{};
        ext_buf_ci.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        ext_buf_ci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;

        VkBufferCreateInfo buf_ci{};
        buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        buf_ci.pNext = &ext_buf_ci;
        buf_ci.size = memory::kUnitSize;
        buf_ci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT |
                       VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        buf_ci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
        if (pfnCreateBuffer(device, &buf_ci, nullptr, out_buf) != VK_SUCCESS) {
            return false;
        }

        VkMemoryRequirements req{};
        pfnGetBufferMemoryRequirements(device, *out_buf, &req);

        VkMemoryHostPointerPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
        if (pfnGetHostProps(device, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                            host_ptr, &host_props) != VK_SUCCESS) {
            return false;
        }

        const uint32_t valid_bits = req.memoryTypeBits & host_props.memoryTypeBits;
        if (valid_bits == 0) {
            return false;
        }
        const uint32_t mem_type = static_cast<uint32_t>(__builtin_ctz(valid_bits));

        VkImportMemoryHostPointerInfoEXT import_info{};
        import_info.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        import_info.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        import_info.pHostPointer = host_ptr;

        VkMemoryAllocateInfo alloc_info{};
        alloc_info.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        alloc_info.pNext = &import_info;
        alloc_info.allocationSize = memory::kUnitSize;
        alloc_info.memoryTypeIndex = mem_type;

        if (pfnAllocateMemory(device, &alloc_info, nullptr, out_mem) != VK_SUCCESS) {
            return false;
        }
        return pfnBindBufferMemory(device, *out_buf, *out_mem, 0) == VK_SUCCESS;
    };

    VkBuffer src_buf = VK_NULL_HANDLE, dst_buf = VK_NULL_HANDLE;
    VkDeviceMemory src_mem = VK_NULL_HANDLE, dst_mem = VK_NULL_HANDLE;
    bool ok = import_unit(src_ptr, &src_buf, &src_mem) && import_unit(dst_ptr, &dst_buf, &dst_mem);

    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;

    if (ok) {
        VkCommandPoolCreateInfo pool_ci{};
        pool_ci.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pool_ci.queueFamilyIndex = qf_idx;
        ok = (pfnCreateCommandPool(device, &pool_ci, nullptr, &pool) == VK_SUCCESS);
    }
    if (ok) {
        VkCommandBufferAllocateInfo cb_ai{};
        cb_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        cb_ai.commandPool = pool;
        cb_ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
        cb_ai.commandBufferCount = 1;
        ok = (pfnAllocateCommandBuffers(device, &cb_ai, &cmd) == VK_SUCCESS);
    }
    if (ok) {
        VkFenceCreateInfo fence_ci{};
        fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        ok = (pfnCreateFence(device, &fence_ci, nullptr, &fence) == VK_SUCCESS);
    }
    if (ok) {
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        pfnBeginCommandBuffer(cmd, &bi);
        VkBufferCopy region{0, 0, memory::kUnitSize};
        pfnCmdCopyBuffer(cmd, src_buf, dst_buf, 1, &region);
        pfnEndCommandBuffer(cmd);

        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cmd;
        const uint64_t g0 = platform::NowNs();
        ok = pfnQueueSubmit(queue, 1, &si, fence) == VK_SUCCESS;
        if (ok) gpu::VkContext::WaitSubmitted(pfnWaitForFences, device, fence);
        const uint64_t g1 = platform::NowNs();

        // Invalidate CPU cache lines over dst before CPU reads GPU output
        FlushCacheLines(dst_ptr, memory::kUnitSize);
        const bool match = ok && (std::memcmp(src_ptr, dst_ptr, memory::kUnitSize) == 0);
        ok = match;
        platform::Log("radv_zero_copy: %s | 64 KiB host->GPU->host copy=%.1f us | match=%s",
                      ok ? "PASS" : "FAIL", static_cast<double>(g1 - g0) / 1000.0,
                      match ? "YES" : "NO");
    } else {
        platform::Log("radv_zero_copy: FAIL | buffer import or command setup failed");
    }

    if (fence) pfnDestroyFence(device, fence, nullptr);
    if (pool) pfnDestroyCommandPool(device, pool, nullptr);
    if (src_buf) pfnDestroyBuffer(device, src_buf, nullptr);
    if (dst_buf) pfnDestroyBuffer(device, dst_buf, nullptr);
    if (src_mem) pfnFreeMemory(device, src_mem, nullptr);
    if (dst_mem) pfnFreeMemory(device, dst_mem, nullptr);
    pfnDestroyDevice(device, nullptr);
    pfnDestroyInstance(instance, nullptr);
    return ok;
}

} // namespace

#ifdef MARIACHII_LINUX_TITLE
namespace mariachii::host { bool OpenWindow(); }
#endif

int main() {
#ifdef MARIACHII_LINUX_TITLE
    // Before anything reads the pool size: the memory accounting keeps its first reading as the total.
    const char* dm_mib = std::getenv("MARIACHII_DM_MIB");
    mariachii_host_set_dm_pool_bytes((dm_mib ? std::strtoull(dm_mib, nullptr, 10) : 10240ull) << 20);
#endif
    platform::Init("Mariachii");

    ::mkdir("/data/mariachii", 0777);
    ::mkdir("/data/mariachii/mesa_cache_v2", 0777);
    ::mkdir("/data/mariachii/spirv_cache", 0777);
    ::mkdir("/data/mariachii/covers", 0777);
    shader::PreloadSpirvDiskCache();

    ui::MariachiiConfig ui_cfg;
    const bool profile_ok = ui::Players::Open(ui_cfg);

    // Disable Mesa's redundant on-disk Fossilize shader cache: on cold installs, every cache miss
    // invokes foz_write_entry_to_file() (flock + fwrite + fflush x2 on /data during active gameplay),
    // which triggers 250-1875 ms PS5 PFS I/O stalls across cold_swap.bin and RomFS reads.
    // Mariachii's own VkPipelineCache (radv_pso_<pid>_v2.bin) persists 100% of compiled RADV
    // shaders (monolithic, GPL VS/FS libraries, compute, mesh-emul) cleanly ONCE at shutdown.
    ::setenv("MESA_SHADER_CACHE_DIR", "/data/mariachii/mesa_cache_v2", 1);
    ::setenv("MESA_SHADER_CACHE_DISABLE", "true", 1);
    ::setenv("MESA_DISK_CACHE_SINGLE_FILE", "1", 1);
    ::setenv("MESA_DISK_CACHE_DATABASE", "0", 1);

    uint64_t affinity = 0;
    scePthreadGetaffinity(pthread_self(), &affinity);
    ps5_memory_stats ms{};
    const bool has_ms = ps5_memory_query(&ms);
    if (has_ms) {
        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
    }
    platform::Log("hardware: cpu_mask=0x%llx cur_cpu=%d | dm_total=%.2f GiB dm_free=%.2f GiB largest=%.2f GiB",
                  static_cast<unsigned long long>(affinity), sceKernelGetCurrentCpu(),
                  has_ms ? static_cast<double>(ms.total_bytes) / (1024.0 * 1024.0 * 1024.0) : 0.0,
                  has_ms ? static_cast<double>(ms.free_bytes) / (1024.0 * 1024.0 * 1024.0) : 0.0,
                  has_ms ? static_cast<double>(ms.largest_bytes) / (1024.0 * 1024.0 * 1024.0) : 0.0);

    bool all_ok = true;
#ifdef MARIACHII_LINUX_TITLE
    if (!host::OpenWindow()) return 1;
#else
    all_ok &= platform::ClockSelfCheck();
    all_ok &= platform::FastMemSelfCheck();
#endif

    auto vk_ctx = std::make_unique<gpu::VkContext>();
#ifdef MARIACHII_LINUX_TITLE
    // Charge GPU memory to the guest pool, so memory pressure works as on the console.
    vk_ctx->shared_dm = std::getenv("MARIACHII_SPLIT_DM") == nullptr;
#endif
    auto ui_ren = std::make_unique<ui::UiRenderer>();
    const bool vk_ok = vk_ctx->Init(/*enable_wsi_swapchain=*/true);
    const bool ui_ok = vk_ok && ui_ren->Init(vk_ctx.get());

    // Check automation / quick-launch flags
    struct stat st_flag {};
    const auto frontend_mode = ui::MariachiiFrontend::ReadMode();
    const bool has_frontend_test = frontend_mode != ui::FrontendMode::Normal;
    const bool has_launch_txt = (::stat("/data/mariachii/launch.txt", &st_flag) == 0);
    const bool has_script_txt = (::stat("/data/mariachii/script.txt", &st_flag) == 0);

    const bool skip = ui_ok && !has_script_txt && !has_frontend_test &&
                      (has_launch_txt || ui_cfg.startup_mode) && ui::MariachiiFrontend::SkipShortcut();
    bool force_menu = skip || !profile_ok;
    bool soft_restart_active = false;
    ui::LaunchSelection soft_restart_sel{};
    std::string menu_error = profile_ok ? "" : "Player unavailable. Check local storage.";
    std::string menu_toast;
    ui::LaunchProblem problem;

#ifndef MARIACHII_PUBLIC_BUILD
    {
        mariachii::hot::HotHostApi hapi{};
        hapi.abi_version = mariachii::hot::kHotAbiVersion;
        hapi.struct_size = static_cast<uint32_t>(sizeof(mariachii::hot::HotHostApi));
        hapi.now_ns = &mariachii::platform::NowNs;
        hapi.get_hot_config = []() -> const void* {
            return &mariachii::hot::GlobalHotConfig().Active();
        };
        hapi.current_frame = []() -> uint64_t {
            return mariachii::hot::GlobalHotLoader().CurrentFrame();
        };
        mariachii::hot::GlobalHotLoader().Init(&hapi);
    }
#endif

    for (;;) {
        ui::LaunchSelection sel{};
        if (soft_restart_active) {
            sel = soft_restart_sel;
            soft_restart_active = false;
        }
        const bool show_frontend =
            !sel.launch && ui_ok &&
            (force_menu || has_frontend_test || (!has_launch_txt && !has_script_txt && ui_cfg.startup_mode == 0u));
        if (show_frontend) {
            if (!profile_ok && has_frontend_test && frontend_mode != ui::FrontendMode::HomeOnce) {
                platform::Log("ui_preview: FAIL player unavailable");
                all_ok = false;
                break;
            }
            if (frontend_mode == ui::FrontendMode::TestLaunch && !force_menu) {
                ui_cfg.overlay_mode = ui::OverlayMode::Full;
            }
            ui::MariachiiFrontend frontend;
            sel = frontend.Run(vk_ctx.get(), ui_ren.get(), ui_cfg,
                               menu_error.empty() ? nullptr : menu_error.c_str(),
                               force_menu ? ui::FrontendMode::Normal : frontend_mode,
                               menu_toast.empty() ? nullptr : menu_toast.c_str(), problem);
            problem = {};
            menu_error.clear();
            menu_toast.clear();
            if (!sel.launch) {
                break;
            }
        }

        if (!ui_cfg.profile_ready) {
            platform::Log("ui_menu: a local player must be selected before launch");
            all_ok = false;
            break;
        }
        // Fallback / automated quick-launch resolution (launch.txt, script.txt, or auto-launch last played)
        if (!sel.launch) {
            ui::GameLibrary lib;
            lib.Scan(ui_cfg);
            sel.interface_language = ui_cfg.interface_language;
            if (ui_ok) ui_ren->PrepareTitles(lib, sel.interface_language);
            std::string pick;
            if (FILE* fp = std::fopen("/data/mariachii/launch.txt", "r")) {
                char line[512]{};
                if (std::fgets(line, sizeof(line), fp)) pick = line;
                std::fclose(fp);
                while (!pick.empty() && (pick.back() == '\n' || pick.back() == '\r' || pick.back() == ' ' ||
                                         pick.back() == '/')) {
                    pick.pop_back();
                }
            }
            if (pick.empty() && ui_cfg.startup_mode == 1u && !ui_cfg.last_played.empty()) {
                pick = ui_cfg.last_played;
            }
            auto apply_entry = [&](const ui::TitleEntry& e) {
                sel.launch = true;
                sel.id_key = e.id_key;
                sel.title = e.title;
                sel.exefs_dir = e.exefs_dir;
                sel.program_id = e.program_id;
                sel.quit_hotkey = ui_cfg.quit_hotkey;
                std::memcpy(sel.accent_a, e.accent_a, sizeof(sel.accent_a));
                std::memcpy(sel.accent_b, e.accent_b, sizeof(sel.accent_b));
                std::memcpy(sel.monogram, e.monogram, sizeof(sel.monogram));
                if (ui_ok) {
                    if (!e.cover_path.empty()) {
                        sel.cover_tex_id = ui_ren->LoadImageTexture(e.cover_path.c_str());
                    }
                    if (sel.cover_tex_id < 0 && !e.cover_bytes.empty()) {
                        sel.cover_tex_id = ui_ren->LoadImageFromMemory(
                            e.cover_bytes.data(), e.cover_bytes.size(), e.id_key.c_str());
                    }
                }
            };
            const auto* target = lib.FindShortcut(pick.empty() ? ui_cfg.last_played : pick);
            if (target && target->ready_to_launch) apply_entry(*target);
            // launch.txt may also name an ExeFS folder, .nup container, or .nro binary by absolute path.
            if (!target && !pick.empty() && pick[0] == '/') {
                const bool is_nup = pick.size() >= 4 &&
                                    (pick.compare(pick.size() - 4, 4, ".nup") == 0 ||
                                     pick.compare(pick.size() - 4, 4, ".NUP") == 0);
                const bool is_nro = pick.size() >= 4 &&
                                    (pick.compare(pick.size() - 4, 4, ".nro") == 0 ||
                                     pick.compare(pick.size() - 4, 4, ".NRO") == 0);
                struct stat st_main {};
                if ((is_nup || is_nro) && ::stat(pick.c_str(), &st_main) == 0 && S_ISREG(st_main.st_mode)) {
                    sel.launch = true;
                    const size_t sl = pick.rfind('/');
                    sel.id_key = (sl != std::string::npos) ? pick.substr(sl + 1) : pick;
                    sel.title = sel.id_key;
                    sel.exefs_dir = pick;
                    sel.quit_hotkey = ui_cfg.quit_hotkey;
                } else {
                    const bool ends_exefs = pick.size() >= 6 && pick.compare(pick.size() - 6, 6, "/exefs") == 0;
                    const std::string exefs = ends_exefs ? pick : pick + "/exefs";
                    if (::stat((exefs + "/main").c_str(), &st_main) == 0) {
                        const std::string folder = exefs.substr(0, exefs.size() - 6);
                        sel.launch = true;
                        sel.id_key = folder.substr(folder.rfind('/') + 1);
                        sel.title = sel.id_key;
                        sel.exefs_dir = exefs;
                        sel.quit_hotkey = ui_cfg.quit_hotkey;
                    } else {
                        platform::Log("storage: launch.txt names %s, but %s/main is missing", pick.c_str(), exefs.c_str());
                    }
                }
                if (sel.launch && ui_ok) {
                    std::string cpath;
                    std::vector<uint8_t> cbytes;
                    ui::GameLibrary::ResolveCoverForSelection(sel.exefs_dir, sel.id_key, sel.program_id, cpath, cbytes);
                    if (!cpath.empty()) sel.cover_tex_id = ui_ren->LoadImageTexture(cpath.c_str());
                    if (sel.cover_tex_id < 0 && !cbytes.empty()) {
                        sel.cover_tex_id = ui_ren->LoadImageFromMemory(cbytes.data(), cbytes.size(), sel.id_key.c_str());
                    }
                }
            }
            if (!sel.launch && !pick.empty() && ui_ok && !has_frontend_test && !has_script_txt) {
                // A disconnected drive or broken shortcut must never play another game.
                force_menu = true;
                if (target) problem = {target->source_path, target->issue};
                menu_error = target ? "Failed to launch " + target->title :
                                      "Reconnect the drive and refresh your library.";
                continue;
            }
            if (!sel.launch) {
                for (const auto& e : lib.Entries()) {
                    if (e.ready_to_launch) {
                        apply_entry(e);
                        break;
                    }
                }
            }
            if (!sel.launch) {
                platform::Log("storage: no launchable application found in /data/mariachii/roms");
                if (ui_ok && !has_launch_txt && !has_script_txt && !has_frontend_test) {
                    force_menu = true;
                    continue;
                }
                break;
            }
        }

        platform::Log("storage: launching %s from %s (cover_tex=%d, quit_hk=%s)",
                      sel.title.c_str(), sel.exefs_dir.c_str(), sel.cover_tex_id,
                      ui::MariachiiConfig::QuitHotkeyName(ui_cfg.quit_hotkey));

        sel.dark = ui_cfg.dark;
        // Synthetic input runs and the launch smoke test are not play sessions.
        sel.record_session = frontend_mode != ui::FrontendMode::TestLaunch &&
                             (show_frontend || !has_script_txt);
        uint64_t played = 0;
        bool return_to_menu = false;
        bool soft_restart = false;
        bool run_ok = false;
        ui::LibraryIssue issue = ui::LibraryIssue::Startup;
        memory::GuestMemory mem;
        if (ui_ok) {
            ui::MariachiiFrontend::PresentLoadingFrame(
                ui_ren.get(), sel, "Getting ready", 0.08f, 0.1f);
        }
        if (mem.Init()) {
            run_ok = RunLiveTitleBringUp(mem, sel.title.c_str(), sel.exefs_dir.c_str(),
                                         vk_ok ? vk_ctx.get() : nullptr,
                                         ui_ok ? ui_ren.get() : nullptr,
                                         &ui_cfg, &sel, &return_to_menu, &played, &issue, &soft_restart);
            mem.Shutdown();
        }
        all_ok &= run_ok;
        bool backup_failed = false;
        if (run_ok && played && !soft_restart) {
            // The guest and its file handles are gone before we touch storage.
            backup_failed = !ui::MariachiiFrontend::BackUpAfterPlay(ui_ok ? ui_ren.get() : nullptr, ui_cfg, played);
            if (backup_failed) platform::Log("save: automatic backup failed");
        }

        if (soft_restart) {
            soft_restart_active = true;
            soft_restart_sel = sel;
            force_menu = false;
            continue;
        }
        if (return_to_menu && ui_ok) {
            force_menu = true;
            menu_error.clear();
            menu_toast = backup_failed ? "Automatic backup failed" : "Returned to Main Menu";
            continue;
        }
        if (!run_ok && ui_ok && !has_script_txt &&
            (!has_frontend_test || frontend_mode == ui::FrontendMode::HomeOnce)) {
            problem = {sel.exefs_dir, issue};
            force_menu = true;
            menu_error = "Failed to launch " + sel.title;
            menu_toast.clear();
            continue;
        }
        break;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    mariachii::hot::GlobalHotLoader().Shutdown();
#endif
    if (ui_ok) ui_ren->Shutdown();
    if (vk_ok) vk_ctx->Shutdown();

    platform::Log("PHASE6 BRINGUP COMPLETE: %s", all_ok ? "OK" : "FAILED");
    return all_ok ? 0 : 1;
}
