// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
//
// Switch 2 Multi-Core Kernel & A64 JIT Conformance / Torture Test:
//   1. Multi-core 32-bit & 64-bit LDXR/STXR (ldaxr/stlxr) exclusive monitor stress.
//   2. Multi-core ARMv8.1 LSE atomics (ldaddal 32/64, casal 32, swpal 64) stress.
//   3. Direct SVC 0x34 / 0x35 (svcWaitForAddress / svcSignalToAddress) across all 4
//      Switch 2 ArbitrationTypes (WaitIfLessThan, DecrementAndWaitIfLessThan,
//      WaitIfEqual, and HOS 19.0.0+ WaitIfEqual64) and SignalTypes 0..2.
//   4. Multi-core CNTPCT_EL0 monotonicity and 31.25 MHz Switch 2 timer validation.
//   5. OunceVK visual pass/fail indicator (Emerald Green = PASS, Crimson = FAIL).

#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <switch.h>

#define VK_USE_PLATFORM_VI_NN 1
#include <vulkan/vulkan.h>

#define NUM_WORKERS 4
#define ITERS_ATOMIC 2500
#define ITERS_CAS 1000
#define ITERS_TIMER 4000
#define MAX_IMAGES 8

typedef struct {
    alignas(64) volatile uint32_t ldxr32_sum;
    alignas(64) volatile uint64_t ldxr64_sum;
    alignas(64) volatile uint32_t lse32_sum;
    alignas(64) volatile uint64_t lse64_sum;
    alignas(64) volatile uint32_t cas32_sum;
    alignas(64) volatile uint64_t swp64_slot;
    alignas(64) volatile uint64_t swp64_collected[NUM_WORKERS];
    alignas(64) volatile uint32_t timer_errors[NUM_WORKERS];

    // SVC 0x34 / 0x35 arbitration targets
    alignas(64) int32_t arb_ready_count;
    alignas(64) int32_t arb_gate_eq;
    alignas(64) int32_t arb_sem_permits;
    alignas(64) int32_t arb_sem_consumed;
    alignas(64) int32_t arb_mod_word;
    alignas(64) int64_t arb_gate_eq64;
    alignas(64) volatile uint32_t arb_errors[NUM_WORKERS];
} SharedTorture;

typedef struct {
    SharedTorture *sh;
    uint32_t id;
} WorkerArg;

static inline uint32_t ldxr_stxr_inc32(volatile uint32_t *ptr) {
    uint32_t val = 0, status = 0;
    __asm__ volatile(
        "1:\n"
        "ldaxr %w0, [%2]\n"
        "add   %w0, %w0, #1\n"
        "stlxr %w1, %w0, [%2]\n"
        "cbnz  %w1, 1b\n"
        : "=&r"(val), "=&r"(status)
        : "r"(ptr)
        : "memory");
    return val;
}

static inline uint64_t ldxr_stxr_inc64(volatile uint64_t *ptr) {
    uint64_t val = 0;
    uint32_t status = 0;
    __asm__ volatile(
        "1:\n"
        "ldaxr %0, [%2]\n"
        "add   %0, %0, #1\n"
        "stlxr %w1, %0, [%2]\n"
        "cbnz  %w1, 1b\n"
        : "=&r"(val), "=&r"(status)
        : "r"(ptr)
        : "memory");
    return val;
}

static inline uint32_t lse_ldadd32(volatile uint32_t *ptr, uint32_t addend) {
    uint32_t old_val = 0;
    __asm__ volatile("ldaddal %w1, %w0, [%2]\n"
                     : "=r"(old_val)
                     : "r"(addend), "r"(ptr)
                     : "memory");
    return old_val;
}

static inline uint64_t lse_ldadd64(volatile uint64_t *ptr, uint64_t addend) {
    uint64_t old_val = 0;
    __asm__ volatile("ldaddal %1, %0, [%2]\n"
                     : "=r"(old_val)
                     : "r"(addend), "r"(ptr)
                     : "memory");
    return old_val;
}

static inline void lse_cas_inc32(volatile uint32_t *ptr) {
    uint32_t cur = __atomic_load_n(ptr, __ATOMIC_RELAXED);
    for (;;) {
        uint32_t expected = cur;
        uint32_t desired = cur + 1u;
        __asm__ volatile("casal %w0, %w1, [%2]\n"
                         : "+r"(expected)
                         : "r"(desired), "r"(ptr)
                         : "memory");
        if (expected == cur) {
            break;
        }
        cur = expected;
    }
}

static inline uint64_t lse_swp64(volatile uint64_t *ptr, uint64_t new_val) {
    uint64_t old_val = 0;
    __asm__ volatile("swpal %1, %0, [%2]\n"
                     : "=r"(old_val)
                     : "r"(new_val), "r"(ptr)
                     : "memory");
    return old_val;
}

static inline uint64_t read_cntpct_el0(void) {
    uint64_t v = 0;
    __asm__ volatile("mrs %0, cntpct_el0" : "=r"(v));
    return v;
}

static void worker_entry(void *raw_arg) {
    WorkerArg *wa = (WorkerArg *)raw_arg;
    SharedTorture *sh = wa->sh;
    const uint32_t id = wa->id;

    // 1. Exclusive monitor & LSE atomic stress
    uint64_t local_swp_sum = 0;
    for (uint32_t i = 0; i < ITERS_ATOMIC; ++i) {
        ldxr_stxr_inc32(&sh->ldxr32_sum);
        ldxr_stxr_inc64(&sh->ldxr64_sum);
        lse_ldadd32(&sh->lse32_sum, 1u);
        lse_ldadd64(&sh->lse64_sum, 1ull);
        const uint64_t token = (uint64_t)(id + 1u) * 10ull + (uint64_t)(i & 7u);
        local_swp_sum += lse_swp64(&sh->swp64_slot, token);
    }
    sh->swp64_collected[id] = local_swp_sum;

    for (uint32_t i = 0; i < ITERS_CAS; ++i) {
        lse_cas_inc32(&sh->cas32_sum);
    }

    // 2. Cross-check the inlined system tick against the counter on each core.
    uint64_t prev_tick = read_cntpct_el0();
    uint32_t terr = 0;
    for (uint32_t i = 0; i < ITERS_TIMER; ++i) {
        register uint64_t system_tick __asm__("x0");
        __asm__ volatile("svc #0x1e" : "=r"(system_tick) : : "memory", "cc");
        const uint64_t cur_tick = read_cntpct_el0();
        if (system_tick < prev_tick || cur_tick < system_tick) {
            ++terr;
        }
        prev_tick = cur_tick;
    }
    sh->timer_errors[id] = terr;

    // 3. SVC 0x34 / 0x35 barrier & arbitration handshakes
    // Announce worker ready via SignalAndIncrementIfEqual or atomic + Signal
    lse_ldadd32((volatile uint32_t *)&sh->arb_ready_count, 1u);
    svcSignalToAddress(&sh->arb_ready_count, SignalType_Signal, 0, -1);

    // Phase A: WaitIfEqual (type 2) while arb_gate_eq == 0
    while (__atomic_load_n(&sh->arb_gate_eq, __ATOMIC_ACQUIRE) == 0) {
        Result rc = svcWaitForAddress(&sh->arb_gate_eq, ArbitrationType_WaitIfEqual, 0,
                                      5000000000LL);
        if (R_FAILED(rc) && rc != 0xea01 && rc != 0xf601 &&
            __atomic_load_n(&sh->arb_gate_eq, __ATOMIC_ACQUIRE) == 0) {
            sh->arb_errors[id]++;
            break;
        }
    }

    // Phase B: DecrementAndWaitIfLessThan (type 1) semaphore gate
    // Starts at 0; each worker atomically decrements (< 1) and blocks until main releases 4 permits!
    {
        Result rc = svcWaitForAddress(&sh->arb_sem_permits,
                                      ArbitrationType_DecrementAndWaitIfLessThan, 1,
                                      5000000000LL);
        if (R_FAILED(rc)) {
            sh->arb_errors[id]++;
        } else {
            lse_ldadd32((volatile uint32_t *)&sh->arb_sem_consumed, 1u);
            svcSignalToAddress(&sh->arb_sem_consumed, SignalType_Signal, 0, -1);
        }
    }

    // Phase C: HOS 19.0.0+ / Switch 2 WaitIfEqual64 (type 3)
    // Initial 64-bit value = 0x1122334455667788. First verify mismatched upper 32 bits
    // (0x99AA000055667788) returns InvalidState IMMEDIATELY without blocking!
    {
        const int64_t mismatch64 = (int64_t)0x99AA000055667788ULL;
        Result rc_fast = svcWaitForAddress(&sh->arb_gate_eq64, ArbitrationType_WaitIfEqual64,
                                           mismatch64, 2000000000LL);
        if (rc_fast != MAKERESULT(Module_Kernel, KernelError_InvalidState)) {
            sh->arb_errors[id]++;
        }
        const int64_t match64 = (int64_t)0x1122334455667788ULL;
        while (__atomic_load_n(&sh->arb_gate_eq64, __ATOMIC_ACQUIRE) == match64) {
            Result rc = svcWaitForAddress(&sh->arb_gate_eq64, ArbitrationType_WaitIfEqual64,
                                          match64, 5000000000LL);
            if (R_FAILED(rc) && __atomic_load_n(&sh->arb_gate_eq64, __ATOMIC_ACQUIRE) == match64) {
                sh->arb_errors[id]++;
                break;
            }
        }
    }
}

static bool present_status_frames(bool ok, bool ctest_mode, PadState *pad) {
    const char *inst_exts[] = {
        VK_KHR_SURFACE_EXTENSION_NAME,
        VK_NN_VI_SURFACE_EXTENSION_NAME,
    };
    const VkApplicationInfo app_info = {
        .sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "kernel_jit_torture",
        .apiVersion = VK_API_VERSION_1_3,
    };
    const VkInstanceCreateInfo ici = {
        .sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app_info,
        .enabledExtensionCount = 2,
        .ppEnabledExtensionNames = inst_exts,
    };
    VkInstance instance = VK_NULL_HANDLE;
    if (vkCreateInstance(&ici, NULL, &instance) != VK_SUCCESS) return false;

    const VkViSurfaceCreateInfoNN sci = {
        .sType = VK_STRUCTURE_TYPE_VI_SURFACE_CREATE_INFO_NN,
        .window = nwindowGetDefault(),
    };
    VkSurfaceKHR surface = VK_NULL_HANDLE;
    if (vkCreateViSurfaceNN(instance, &sci, NULL, &surface) != VK_SUCCESS) return false;

    VkPhysicalDevice phys = VK_NULL_HANDLE;
    uint32_t pcnt = 1;
    vkEnumeratePhysicalDevices(instance, &pcnt, &phys);
    const float prio = 1.0f;
    const VkDeviceQueueCreateInfo qci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = 0,
        .queueCount = 1,
        .pQueuePriorities = &prio,
    };
    const char *dev_exts[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME};
    const VkDeviceCreateInfo dci = {
        .sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1,
        .pQueueCreateInfos = &qci,
        .enabledExtensionCount = 1,
        .ppEnabledExtensionNames = dev_exts,
    };
    VkDevice dev = VK_NULL_HANDLE;
    if (vkCreateDevice(phys, &dci, NULL, &dev) != VK_SUCCESS) return false;
    VkQueue queue = VK_NULL_HANDLE;
    vkGetDeviceQueue(dev, 0, 0, &queue);

    VkSurfaceCapabilitiesKHR caps;
    vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surface, &caps);
    uint32_t fcnt = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fcnt, NULL);
    VkSurfaceFormatKHR fmts[16];
    if (fcnt > 16) fcnt = 16;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surface, &fcnt, fmts);
    VkSurfaceFormatKHR chosen = fmts[0];
    for (uint32_t i = 0; i < fcnt; ++i) {
        if (fmts[i].format == VK_FORMAT_R8G8B8A8_UNORM ||
            fmts[i].format == VK_FORMAT_B8G8R8A8_UNORM) {
            chosen = fmts[i];
            break;
        }
    }

    const VkSwapchainCreateInfoKHR swci = {
        .sType = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR,
        .surface = surface,
        .minImageCount = caps.minImageCount,
        .imageFormat = chosen.format,
        .imageColorSpace = chosen.colorSpace,
        .imageExtent = caps.currentExtent,
        .imageArrayLayers = 1,
        .imageUsage = VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        .imageSharingMode = VK_SHARING_MODE_EXCLUSIVE,
        .preTransform = VK_SURFACE_TRANSFORM_IDENTITY_BIT_KHR,
        .compositeAlpha = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR,
        .presentMode = VK_PRESENT_MODE_FIFO_KHR,
        .clipped = VK_TRUE,
    };
    VkSwapchainKHR swapchain = VK_NULL_HANDLE;
    vkCreateSwapchainKHR(dev, &swci, NULL, &swapchain);
    uint32_t img_cnt = MAX_IMAGES;
    VkImage images[MAX_IMAGES];
    vkGetSwapchainImagesKHR(dev, swapchain, &img_cnt, images);

    const VkCommandPoolCreateInfo cpci = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
        .queueFamilyIndex = 0,
    };
    VkCommandPool pool = VK_NULL_HANDLE;
    vkCreateCommandPool(dev, &cpci, NULL, &pool);
    const VkCommandBufferAllocateInfo cbai = {
        .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = pool,
        .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY,
        .commandBufferCount = 1,
    };
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    vkAllocateCommandBuffers(dev, &cbai, &cmd);

    const VkSemaphoreCreateInfo semci = {.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
    VkSemaphore acq = VK_NULL_HANDLE, ren = VK_NULL_HANDLE;
    vkCreateSemaphore(dev, &semci, NULL, &acq);
    vkCreateSemaphore(dev, &semci, NULL, &ren);
    const VkFenceCreateInfo fci = {
        .sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT,
    };
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(dev, &fci, NULL, &fence);

    const VkClearColorValue color = ok ? (VkClearColorValue){{20.0f / 255.0f, 210.0f / 255.0f,
                                                              80.0f / 255.0f, 1.0f}}
                                       : (VkClearColorValue){{220.0f / 255.0f, 20.0f / 255.0f,
                                                              30.0f / 255.0f, 1.0f}};
    const VkImageSubresourceRange range = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1, 0, 1};

    for (uint32_t f = 0; appletMainLoop(); ++f) {
        padUpdate(pad);
        if (padGetButtonsDown(pad) & HidNpadButton_Plus) break;

        if (vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX) != VK_SUCCESS) return false;
        if (vkResetFences(dev, 1, &fence) != VK_SUCCESS) return false;
        uint32_t idx = 0;
        vkAcquireNextImageKHR(dev, swapchain, UINT64_MAX, acq, VK_NULL_HANDLE, &idx);

        const VkCommandBufferBeginInfo cbbi = {
            .sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            .flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT,
        };
        vkResetCommandBuffer(cmd, 0);
        vkBeginCommandBuffer(cmd, &cbbi);
        const VkImageMemoryBarrier b0 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = 0,
            .dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .oldLayout = VK_IMAGE_LAYOUT_UNDEFINED,
            .newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[idx],
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 0, NULL, 1, &b0);
        vkCmdClearColorImage(cmd, images[idx], VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &color, 1,
                             &range);
        const VkImageMemoryBarrier b1 = {
            .sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT,
            .dstAccessMask = 0,
            .oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
            .newLayout = VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .image = images[idx],
            .subresourceRange = range,
        };
        vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, 0, 0, NULL, 0, NULL, 1, &b1);
        vkEndCommandBuffer(cmd);

        const VkPipelineStageFlags ws = VK_PIPELINE_STAGE_TRANSFER_BIT;
        const VkSubmitInfo sub = {
            .sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &acq,
            .pWaitDstStageMask = &ws,
            .commandBufferCount = 1,
            .pCommandBuffers = &cmd,
            .signalSemaphoreCount = 1,
            .pSignalSemaphores = &ren,
        };
        if (vkQueueSubmit(queue, 1, &sub, fence) != VK_SUCCESS) return false;
        const VkPresentInfoKHR pres = {
            .sType = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR,
            .waitSemaphoreCount = 1,
            .pWaitSemaphores = &ren,
            .swapchainCount = 1,
            .pSwapchains = &swapchain,
            .pImageIndices = &idx,
        };
        vkQueuePresentKHR(queue, &pres);

        if (ctest_mode && f >= 2) break;
    }

    vkDeviceWaitIdle(dev);
    vkDestroyFence(dev, fence, NULL);
    vkDestroySemaphore(dev, ren, NULL);
    vkDestroySemaphore(dev, acq, NULL);
    vkDestroyCommandPool(dev, pool, NULL);
    vkDestroySwapchainKHR(dev, swapchain, NULL);
    vkDestroyDevice(dev, NULL);
    vkDestroySurfaceKHR(instance, surface, NULL);
    vkDestroyInstance(instance, NULL);
    return true;
}

int main(int argc, char *argv[]) {
    bool ctest_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--ctest") == 0) {
            ctest_mode = true;
        }
    }

    padConfigureInput(1, HidNpadStyleSet_NpadStandard);
    PadState pad;
    padInitializeDefault(&pad);

    SharedTorture *sh = (SharedTorture *)aligned_alloc(64, sizeof(SharedTorture));
    memset(sh, 0, sizeof(*sh));
    sh->swp64_slot = 777ull;
    sh->arb_gate_eq64 = (int64_t)0x1122334455667788ULL;

    uint64_t expected_swp_total = 777ull;
    for (uint32_t w = 0; w < NUM_WORKERS; ++w) {
        for (uint32_t i = 0; i < ITERS_ATOMIC; ++i) {
            expected_swp_total += (uint64_t)(w + 1u) * 10ull + (uint64_t)(i & 7u);
        }
    }

    const uint64_t tick_hz = armGetSystemTickFreq();
    const uint64_t t0 = read_cntpct_el0();

    Thread threads[NUM_WORKERS];
    WorkerArg args[NUM_WORKERS];
    for (uint32_t w = 0; w < NUM_WORKERS; ++w) {
        args[w].sh = sh;
        args[w].id = w;
        Result rc = threadCreate(&threads[w], worker_entry, &args[w], NULL, 0x20000, 0x2C,
                                 (int)(w % 4u));
        if (R_FAILED(rc)) {
            free(sh);
            return 2;
        }
        svcSetThreadCoreMask(threads[w].handle, (int)(w % 4u), 0xFu);
        threadStart(&threads[w]);
    }

    // Wait until all 4 workers reach the SVC barrier via WaitIfLessThan (type 0)
    while (__atomic_load_n(&sh->arb_ready_count, __ATOMIC_ACQUIRE) < NUM_WORKERS) {
        svcWaitForAddress(&sh->arb_ready_count, ArbitrationType_WaitIfLessThan, NUM_WORKERS,
                          50000000LL);
    }

    // Exercise SignalAndModifyByWaitingCountIfEqual (type 2) with 0 waiters (increments 10 -> 11)
    sh->arb_mod_word = 10;
    Result rc_mod = svcSignalToAddress(
        &sh->arb_mod_word, SignalType_SignalAndModifyBasedOnWaitingThreadCountIfEqual, 10, 1);

    // Release Phase A (WaitIfEqual) using SignalAndIncrementIfEqual (0 -> 1)
    svcSleepThread(4000000LL); // give workers 4 ms to park in WaitIfEqual
    Result rc_inc =
        svcSignalToAddress(&sh->arb_gate_eq, SignalType_SignalAndIncrementIfEqual, 0, -1);

    // Release Phase B (DecrementAndWaitIfLessThan): wait until all 4 decremented permits to -4
    while (__atomic_load_n(&sh->arb_sem_permits, __ATOMIC_ACQUIRE) > -NUM_WORKERS) {
        svcSleepThread(1000000LL);
    }
    svcSignalToAddress(&sh->arb_sem_permits, SignalType_Signal, 0, NUM_WORKERS);
    while (__atomic_load_n(&sh->arb_sem_consumed, __ATOMIC_ACQUIRE) < NUM_WORKERS) {
        svcWaitForAddress(&sh->arb_sem_consumed, ArbitrationType_WaitIfLessThan, NUM_WORKERS,
                          50000000LL);
    }

    // Release Phase C (HOS 19.0.0+ WaitIfEqual64)
    svcSleepThread(4000000LL);
    __atomic_store_n(&sh->arb_gate_eq64, (int64_t)0xCAFEBABE12345678ULL, __ATOMIC_RELEASE);
    svcSignalToAddress(&sh->arb_gate_eq64, SignalType_Signal, 0, -1);

    for (uint32_t w = 0; w < NUM_WORKERS; ++w) {
        threadWaitForExit(&threads[w]);
        threadClose(&threads[w]);
    }

    const uint64_t t1 = read_cntpct_el0();
    uint64_t actual_swp_total = sh->swp64_slot;
    uint32_t total_terr = 0, total_aerr = 0;
    for (uint32_t w = 0; w < NUM_WORKERS; ++w) {
        actual_swp_total += sh->swp64_collected[w];
        total_terr += sh->timer_errors[w];
        total_aerr += sh->arb_errors[w];
    }

    const uint32_t want_atomic = NUM_WORKERS * ITERS_ATOMIC;
    const uint32_t want_cas = NUM_WORKERS * ITERS_CAS;
    const bool ok = (sh->ldxr32_sum == want_atomic) &&
                    (sh->ldxr64_sum == (uint64_t)want_atomic) &&
                    (sh->lse32_sum == want_atomic) &&
                    (sh->lse64_sum == (uint64_t)want_atomic) &&
                    (sh->cas32_sum == want_cas) &&
                    (actual_swp_total == expected_swp_total) &&
                    (R_SUCCEEDED(rc_mod) && sh->arb_mod_word == 11) &&
                    (R_SUCCEEDED(rc_inc) && sh->arb_gate_eq == 1) &&
                    (sh->arb_sem_permits == -NUM_WORKERS && sh->arb_sem_consumed == NUM_WORKERS) &&
                    (total_terr == 0) && (total_aerr == 0) &&
                    (tick_hz == 31250000ULL) && (t1 > t0);

    FILE *fp = fopen("sdmc:/torture_result.txt", "w");
    if (fp) {
        fprintf(fp,
                "%s ldxr32=%u ldxr64=%llu lse32=%u lse64=%llu cas32=%u swp_ok=%d "
                "mod=%d gate=%d sem=%d/%d terr=%u aerr=%u hz=%llu dt=%llu\n",
                ok ? "PASS" : "FAIL", sh->ldxr32_sum, (unsigned long long)sh->ldxr64_sum,
                sh->lse32_sum, (unsigned long long)sh->lse64_sum, sh->cas32_sum,
                (actual_swp_total == expected_swp_total) ? 1 : 0, sh->arb_mod_word,
                sh->arb_gate_eq, sh->arb_sem_permits, sh->arb_sem_consumed, total_terr,
                total_aerr, (unsigned long long)tick_hz, (unsigned long long)(t1 - t0));
        fclose(fp);
    }

    present_status_frames(ok, ctest_mode, &pad);
    free(sh);
    return ok ? 0 : 1;
}
