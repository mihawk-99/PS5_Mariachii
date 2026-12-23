// SPDX-FileCopyrightText: Copyright 2026 Mariachii contributors
// SPDX-License-Identifier: GPL-3.0-only

// Memory the guest gives back must stop being reachable through its old GPU addresses.

#include "kernel/ipc_hle.h"
#include "kernel/microkernel.h"

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <memory>
#include <pthread.h>
#include <thread>
#include <vector>

namespace mariachii::kernel {

struct GpuUnmapTest {
    static void Map(IpcHle& ipc, uint64_t gpu_va, uint64_t cpu_va, uint64_t size) {
        ipc.AddGpuMap({gpu_va, cpu_va, size, 1u, 0ull});
    }
    static uint64_t Translate(const IpcHle& ipc, uint64_t gpu_va) { return ipc.TranslateGpuVaLockFree(gpu_va); }

    // Stand in for the GPU thread, so a test decides when a frame starts and ends.
    static void SetFrameRunning(IpcHle& ipc, bool running) {
        pthread_mutex_lock(&ipc.gpu_mtx_);
        ipc.gpu_thread_started_ = true;
        ipc.gpu_busy_ = running;
        pthread_cond_broadcast(&ipc.gpu_done_cv_);
        pthread_mutex_unlock(&ipc.gpu_mtx_);
    }
    static void RemoveGpuThread(IpcHle& ipc) { ipc.gpu_thread_started_ = false; }
    static uint32_t Waiters(const IpcHle& ipc) { return ipc.gpu_drain_waiters_.load(); }
    static pthread_mutex_t& Mutex(IpcHle& ipc) { return ipc.ipc_mtx_; }
};

}  // namespace mariachii::kernel

using namespace mariachii;
using kernel::GpuUnmapTest;

namespace {

constexpr uint64_t kPage = 0x1000;
constexpr uint64_t kUnit = 0x10000;
constexpr uint64_t kCpu = 0x100000;
constexpr uint64_t kGpu = 0x500000000ull;

int g_failures = 0;

void ExpectVa(const char* what, uint64_t got, uint64_t want) {
    if (got == want) return;
    std::fprintf(stderr, "FAIL: %s: got 0x%llx, want 0x%llx\n", what,
                 static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
    ++g_failures;
}

void Unmap(kernel::Microkernel& kern, uint64_t va, uint64_t size) {
    cpu::CpuState state{};
    state.svc_num = kernel::kSvcUnmapPhysicalMemory;
    state.x[0] = va;
    state.x[1] = size;
    (void)kern.HandleSvc(state);
}

}  // namespace

int RunGpuUnmapSelfTest() {
    std::vector<uint8_t> ram(0x800000, 0);
    auto kern = std::make_unique<kernel::Microkernel>();
    if (!kern->Init(nullptr, ram.data())) {
        std::fprintf(stderr, "FAIL: Microkernel::Init\n");
        return 1;
    }
    auto& ipc = kern->Ipc();

    // A 64 KiB unit given back in pieces that never cover it whole.
    GpuUnmapTest::Map(ipc, kGpu, kCpu, 2 * kUnit);
    Unmap(*kern, kCpu, 0xD000);
    ExpectVa("first piece", GpuUnmapTest::Translate(ipc, kGpu + 0xC000), 0);
    ExpectVa("page still owned", GpuUnmapTest::Translate(ipc, kGpu + 0xD000), kCpu + 0xD000);
    Unmap(*kern, kCpu + 0xD000, 0x3000);
    ExpectVa("last piece", GpuUnmapTest::Translate(ipc, kGpu + 0xF000), 0);
    ExpectVa("next unit", GpuUnmapTest::Translate(ipc, kGpu + kUnit), kCpu + kUnit);

    // An old map of the freed memory must not take down the newer map at the same GPU address.
    const uint64_t gpu_b = kGpu + 0x1000000;
    GpuUnmapTest::Map(ipc, gpu_b, kCpu + 4 * kUnit, 2 * kUnit);
    GpuUnmapTest::Map(ipc, gpu_b, kCpu + 8 * kUnit, kUnit);
    Unmap(*kern, kCpu + 4 * kUnit, 2 * kUnit);
    ExpectVa("newer map", GpuUnmapTest::Translate(ipc, gpu_b), kCpu + 8 * kUnit);
    ExpectVa("rest of the old map", GpuUnmapTest::Translate(ipc, gpu_b + kUnit), 0);

    // More GPU addresses for one range than the old limit of 256.
    const uint64_t gpu_c = kGpu + 0x2000000;
    const uint64_t cpu_c = kCpu + 16 * kUnit;
    constexpr uint64_t kAliases = 300;
    for (uint64_t i = 0; i < kAliases; ++i) GpuUnmapTest::Map(ipc, gpu_c + 2 * i * kPage, cpu_c, kPage);
    Unmap(*kern, cpu_c, kUnit);
    uint64_t left = 0;
    for (uint64_t i = 0; i < kAliases; ++i) left += GpuUnmapTest::Translate(ipc, gpu_c + 2 * i * kPage) != 0;
    ExpectVa("aliases left", left, 0);

    // A frame that starts while the unmap waits for the lock holds the old address until it ends, so
    // the memory must stay until then.
    const uint64_t cpu_d = kCpu + 32 * kUnit, gpu_d = kGpu + 0x4000000;
    GpuUnmapTest::Map(ipc, gpu_d, cpu_d, kUnit);
    GpuUnmapTest::SetFrameRunning(ipc, true);
    std::atomic<bool> released{false};
    std::thread guest([&] {
        ipc.OnCpuMemoryUnmap(cpu_d, kUnit);
        released = true;
    });
    while (GpuUnmapTest::Waiters(ipc) == 0) std::this_thread::yield();
    pthread_mutex_lock(&GpuUnmapTest::Mutex(ipc));
    GpuUnmapTest::SetFrameRunning(ipc, false);
    while (GpuUnmapTest::Waiters(ipc) != 0) std::this_thread::yield();
    GpuUnmapTest::SetFrameRunning(ipc, true);
    ExpectVa("address held by the new frame", GpuUnmapTest::Translate(ipc, gpu_d), cpu_d);
    pthread_mutex_unlock(&GpuUnmapTest::Mutex(ipc));
    while (GpuUnmapTest::Waiters(ipc) == 0 && !released) std::this_thread::yield();
    ExpectVa("memory released under a running frame", released, 0);
    GpuUnmapTest::SetFrameRunning(ipc, false);
    guest.join();
    ExpectVa("address after the frame", GpuUnmapTest::Translate(ipc, gpu_d), 0);
    GpuUnmapTest::RemoveGpuThread(ipc);

    kern->Shutdown();
    if (g_failures == 0) std::puts("PASS: GPU mappings end with the memory behind them");
    return g_failures == 0 ? 0 : 1;
}
