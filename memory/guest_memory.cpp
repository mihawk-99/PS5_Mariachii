// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "guest_memory.h"
#include "idle_page.h"
#include "scene_residency.h"
#include "cpu/cpu_state.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/log.h"

#include <ps5platform/heap.h>
#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#define ZSTD_STATIC_LINKING_ONLY
#include <zstd.h>

#include <algorithm>
#include <cerrno>
#include <csignal>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <immintrin.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <new>
#include <ucontext.h>
#include <unistd.h>

extern "C" int sceKernelUsleep(uint32_t microseconds);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#ifndef MARIACHII_HOST_BUILD
extern "C" int sceKernelDebugOutText(int channel, const char* text);
#endif

namespace mariachii::cpu {
struct PcTraceEntry {
    uint64_t ns;
    uint64_t pc;
    uint64_t tls;
    uint64_t x8;
    uint64_t val;
};
extern PcTraceEntry g_pc_trace[64];
extern std::atomic<uint64_t> g_pc_trace_idx;
} // namespace mariachii::cpu

namespace mariachii::memory {

namespace {

std::atomic<GuestMemory*> g_active_memory{nullptr};
struct sigaction g_prev_sigsegv {};
struct sigaction g_prev_sigbus {};
#ifndef MARIACHII_PUBLIC_BUILD
struct sigaction g_prev_sigill {};
struct sigaction g_prev_sigfpe {};
#endif
bool g_sig_installed = false;

bool CanReadHostRange(const void* ptr, size_t len) {
    if (ptr == nullptr || len == 0u) return false;
    uintptr_t cur = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t end_req = cur + len;
    if (end_req < cur) return false;
    while (cur < end_req) {
        void* seg_start = nullptr;
        void* seg_end = nullptr;
        uint32_t prot = 0;
        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0) {
            return false;
        }
        if ((prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
            return false;
        }
        const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
        if (se <= cur) {
            return false;
        }
        cur = se;
    }
    return true;
}

void CrashKlog(const char* fmt, ...) {
    char buf[512];
    int n = std::snprintf(buf, sizeof(buf), "[Mariachii] ");
    if (n < 0) n = 0;
    va_list ap;
    va_start(ap, fmt);
    const int m = std::vsnprintf(buf + n, sizeof(buf) - static_cast<size_t>(n) - 2u, fmt, ap);
    va_end(ap);
    size_t len = static_cast<size_t>(n) + (m > 0 ? static_cast<size_t>(m) : 0u);
    if (len > sizeof(buf) - 2u) len = sizeof(buf) - 2u;
    buf[len++] = '\n';
    buf[len] = '\0';
#ifndef MARIACHII_HOST_BUILD
    (void)sceKernelDebugOutText(0, buf);
#else
    std::fputs(buf, stderr);
    std::fflush(stderr);
#endif
}

void SigsegvHandler(int sig, siginfo_t* info, void* uctx) {
    GuestMemory* mem = g_active_memory.load(std::memory_order_acquire);
    if ((sig == SIGSEGV || sig == SIGBUS) && mem != nullptr && info != nullptr &&
        mem->HandleFault(info->si_addr)) {
        return;
    }
    if (info != nullptr && uctx != nullptr) {
        const auto* uc = static_cast<const ucontext_t*>(uctx);
#ifdef __linux__
        struct HostMcRegs {
            uint64_t mc_rip, mc_rdi, mc_rsi, mc_rbx, mc_rbp, mc_r9, mc_r11, mc_r12, mc_r13, mc_r14, mc_r15;
        } const mc{
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RIP]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RDI]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RSI]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RBX]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_RBP]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R9]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R11]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R12]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R13]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R14]),
            static_cast<uint64_t>(uc->uc_mcontext.gregs[REG_R15]),
        };
#else
        const auto& mc = uc->uc_mcontext;
#endif
        const uintptr_t faddr = reinterpret_cast<uintptr_t>(info->si_addr);
#ifndef MARIACHII_PUBLIC_BUILD
        // Attempt genuine async-signal-safe fault recovery if inside an armed HotFaultFrame.
        // Never returns if recovered (unblocks signal + siglongjmps to InvokeGuardedRaw).
        (void)mariachii::hot::GlobalHotLoader().TryRecoverFault(
            static_cast<uintptr_t>(mc.mc_rip), faddr, sig);
#endif
        const uintptr_t fbase = mem ? reinterpret_cast<uintptr_t>(mem->FastmemBase()) : 0;
        const uint64_t gva = (fbase && faddr >= fbase && faddr < fbase + kFastmemSize) ? (faddr - fbase) : faddr;
        uint64_t gpc = 0, glr = 0, gtls = 0, gx19 = 0, gx20 = 0, gx21 = 0, gx22 = 0, gx23 = 0;
        uint64_t gx8 = 0, gx9 = 0, gx10 = 0, gx11 = 0, gx12 = 0, gx13 = 0;
        uint32_t gcore = 0;
        const uintptr_t state_ptr = static_cast<uintptr_t>(mc.mc_r14) - cpu::kJitStateBias;
        const bool is_jit = (static_cast<uint64_t>(mc.mc_r14) > 0x100000ull + cpu::kJitStateBias &&
                             fbase != 0 &&
                             static_cast<uint64_t>(mc.mc_r15) == static_cast<uint64_t>(fbase));
        if (is_jit) {
            const auto* cs = reinterpret_cast<const uint8_t*>(state_ptr);
            gx8 = static_cast<uint64_t>(mc.mc_r11);  // X8 is pinned in R11
            std::memcpy(&gx9, cs + 9 * 8, 8);
            std::memcpy(&gx10, cs + 10 * 8, 8);
            std::memcpy(&gx11, cs + 11 * 8, 8);
            std::memcpy(&gx12, cs + 12 * 8, 8);
            std::memcpy(&gx13, cs + 13 * 8, 8);
            gx19 = static_cast<uint64_t>(mc.mc_r9);  // X19 is pinned in R9
            std::memcpy(&gx20, cs + 20 * 8, 8);
            std::memcpy(&gx21, cs + 21 * 8, 8);
            std::memcpy(&gx22, cs + 22 * 8, 8);
            std::memcpy(&gx23, cs + 23 * 8, 8);
            std::memcpy(&glr, cs + 0x0F0, 8);
            std::memcpy(&gpc, cs + 0x100, 8);
            std::memcpy(&gcore, cs + 0x114, 4);
            std::memcpy(&gtls, cs + 0x120, 8);
        }
        CrashKlog(
            "memory: CRASH sig=%d jit=%d gva=0x%llx rip=0x%llx core=%u blk_pc=0x%llx lr=0x%llx",
            sig, is_jit ? 1 : 0, static_cast<unsigned long long>(gva), static_cast<unsigned long long>(mc.mc_rip),
            gcore, static_cast<unsigned long long>(gpc), static_cast<unsigned long long>(glr));
#ifndef MARIACHII_PUBLIC_BUILD
        {
            mariachii::hot::HotFaultInfo hinfo{};
            if (mariachii::hot::GlobalHotLoader().ContainsCodeAddress(static_cast<uintptr_t>(mc.mc_rip), &hinfo)) {
                mariachii::hot::GlobalHotLoader().MarkSlotFaulted(hinfo.slot);
                CrashKlog("hot_loader: FAULT inside hot module slot=%s gen=%u rx_base=0x%llx offset=0x%llx",
                          mariachii::hot::HotSlotName(hinfo.slot), hinfo.gen,
                          static_cast<unsigned long long>(hinfo.rx_base),
                          static_cast<unsigned long long>(hinfo.offset));
            }
        }
#endif
        CrashKlog(
            "memory: sp=0x%llx tls=0x%llx x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx",
            static_cast<unsigned long long>(mc.mc_rsi), static_cast<unsigned long long>(gtls),
            static_cast<unsigned long long>(mc.mc_rbx), static_cast<unsigned long long>(mc.mc_rbp),
            static_cast<unsigned long long>(mc.mc_r12), static_cast<unsigned long long>(mc.mc_r13));
        if (is_jit) {
            CrashKlog("memory: x8=0x%llx x9=0x%llx x10=0x%llx x11=0x%llx x12=0x%llx x13=0x%llx x19=0x%llx x20=0x%llx",
                      static_cast<unsigned long long>(gx8), static_cast<unsigned long long>(gx9),
                      static_cast<unsigned long long>(gx10), static_cast<unsigned long long>(gx11),
                      static_cast<unsigned long long>(gx12), static_cast<unsigned long long>(gx13),
                      static_cast<unsigned long long>(gx19), static_cast<unsigned long long>(gx20));
            const auto* cs = reinterpret_cast<const uint8_t*>(state_ptr);
            uint64_t gx24 = 0, gx25 = 0, gx26 = 0, gx27 = 0, gx28 = 0;
            std::memcpy(&gx24, cs + 24 * 8, 8);
            std::memcpy(&gx25, cs + 25 * 8, 8);
            std::memcpy(&gx26, cs + 26 * 8, 8);
            std::memcpy(&gx27, cs + 27 * 8, 8);
            std::memcpy(&gx28, cs + 28 * 8, 8);
            CrashKlog("memory: x21=0x%llx x22=0x%llx x23=0x%llx x24=0x%llx x25=0x%llx x26=0x%llx x27=0x%llx x28=0x%llx",
                      static_cast<unsigned long long>(gx21), static_cast<unsigned long long>(gx22),
                      static_cast<unsigned long long>(gx23), static_cast<unsigned long long>(gx24),
                      static_cast<unsigned long long>(gx25), static_cast<unsigned long long>(gx26),
                      static_cast<unsigned long long>(gx27), static_cast<unsigned long long>(gx28));
            bool callee_dumped = false;
            if (fbase != 0 && glr >= 0x8000004ull && glr < 0x3F00000000ull && (glr & 3ull) == 0 &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 4), 4)) {
                uint32_t call_insn = 0;
                std::memcpy(&call_insn, reinterpret_cast<const void*>(fbase + glr - 4), 4);
                if ((call_insn & 0xFC000000u) == 0x94000000u) {
                    int32_t imm26 = static_cast<int32_t>(call_insn & 0x03FFFFFFu);
                    if (imm26 & 0x02000000) imm26 |= static_cast<int32_t>(0xFC000000u);
                    const uint64_t callee = (glr - 4ull) + static_cast<int64_t>(imm26) * 4ll;
                    if (callee >= 0x8000000ull && callee < 0x3F00000000ull &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + callee), 64)) {
                        uint32_t ci[16]{};
                        std::memcpy(ci, reinterpret_cast<const void*>(fbase + callee), 64);
                        CrashKlog("memory: callee@0x%llx+0:  %08x %08x %08x %08x %08x %08x %08x %08x",
                                  static_cast<unsigned long long>(callee),
                                  ci[0], ci[1], ci[2], ci[3], ci[4], ci[5], ci[6], ci[7]);
                        CrashKlog("memory: callee@0x%llx+32: %08x %08x %08x %08x %08x %08x %08x %08x",
                                  static_cast<unsigned long long>(callee),
                                  ci[8], ci[9], ci[10], ci[11], ci[12], ci[13], ci[14], ci[15]);
                        callee_dumped = true;
                    } else {
                        CrashKlog("memory: callee@0x%llx <unmapped>", static_cast<unsigned long long>(callee));
                    }
                }
            }
            if (!callee_dumped && fbase != 0) {
                const uint64_t gsp = static_cast<uint64_t>(mc.mc_rsi);
                if (gsp >= 0x08000000ull && gsp <= kFastmemSize - 64ull && (gsp & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp), 64)) {
                    uint64_t sw[8]{};
                    std::memcpy(sw, reinterpret_cast<const void*>(fbase + gsp), 64);
                    CrashKlog("memory: [sp=0x%llx+0..64]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(gsp),
                              static_cast<unsigned long long>(sw[0]), static_cast<unsigned long long>(sw[1]),
                              static_cast<unsigned long long>(sw[2]), static_cast<unsigned long long>(sw[3]),
                              static_cast<unsigned long long>(sw[4]), static_cast<unsigned long long>(sw[5]),
                              static_cast<unsigned long long>(sw[6]), static_cast<unsigned long long>(sw[7]));
                }
                const uint64_t gfp = static_cast<uint64_t>(mc.mc_rdi);
                if (gfp >= 0x08000080ull && gfp <= kFastmemSize - 16ull && (gfp & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gfp - 80ull), 96)) {
                    uint64_t fw[12]{};
                    std::memcpy(fw, reinterpret_cast<const void*>(fbase + gfp - 80ull), 96);
                    CrashKlog("memory: [fp=0x%llx-80..-16]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(gfp),
                              static_cast<unsigned long long>(fw[0]), static_cast<unsigned long long>(fw[1]),
                              static_cast<unsigned long long>(fw[2]), static_cast<unsigned long long>(fw[3]),
                              static_cast<unsigned long long>(fw[4]), static_cast<unsigned long long>(fw[5]),
                              static_cast<unsigned long long>(fw[6]), static_cast<unsigned long long>(fw[7]));
                    CrashKlog("memory: [fp=0x%llx-16..+16]: %016llx %016llx | %016llx %016llx",
                              static_cast<unsigned long long>(gfp),
                              static_cast<unsigned long long>(fw[8]), static_cast<unsigned long long>(fw[9]),
                              static_cast<unsigned long long>(fw[10]), static_cast<unsigned long long>(fw[11]));
                }
            }
            {
                const uint64_t gx0 = static_cast<uint64_t>(mc.mc_rbx);
                if (fbase != 0 && gx0 >= 0x10000000ull && gx0 < 0x3F00000000ull && (gx0 & 7ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gx0), 64)) {
                    uint64_t m0[8]{};
                    std::memcpy(m0, reinterpret_cast<const void*>(fbase + gx0), 64);
                    CrashKlog("memory: [x0+0..64]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                              static_cast<unsigned long long>(m0[0]), static_cast<unsigned long long>(m0[1]),
                              static_cast<unsigned long long>(m0[2]), static_cast<unsigned long long>(m0[3]),
                              static_cast<unsigned long long>(m0[4]), static_cast<unsigned long long>(m0[5]),
                              static_cast<unsigned long long>(m0[6]), static_cast<unsigned long long>(m0[7]));
                }
            }
        }
        if (is_jit && fbase != 0 && gpc >= 0x08000000ull && gpc < 0x100000000ull) {
            if (CanReadHostRange(reinterpret_cast<const void*>(fbase + gpc - 64), 160)) {
                const auto* w = reinterpret_cast<const uint32_t*>(fbase + gpc);
                CrashKlog("memory: insns-64:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-16], w[-15], w[-14], w[-13], w[-12], w[-11], w[-10], w[-9]);
                CrashKlog("memory: insns-32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[-8], w[-7], w[-6], w[-5], w[-4], w[-3], w[-2], w[-1]);
                CrashKlog("memory: insns+0:   %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
                CrashKlog("memory: insns+32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[8], w[9], w[10], w[11], w[12], w[13], w[14], w[15]);
                CrashKlog("memory: insns+64:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          w[16], w[17], w[18], w[19], w[20], w[21], w[22], w[23]);
            }
        }
        // Dump caller body independently of gpc (blk_pc can be stale on chained BL/B blocks).
        if (is_jit && fbase != 0 && glr != gpc &&
            glr >= 0x08000000ull && glr < 0x100000000ull && (glr & 3ull) == 0) {
            if (glr >= 0x080000a0ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 160ull), 128)) {
                const auto* lw = reinterpret_cast<const uint32_t*>(fbase + glr);
                CrashKlog("memory: lr-160:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-40], lw[-39], lw[-38], lw[-37], lw[-36], lw[-35], lw[-34], lw[-33]);
                CrashKlog("memory: lr-128:    %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-32], lw[-31], lw[-30], lw[-29], lw[-28], lw[-27], lw[-26], lw[-25]);
                CrashKlog("memory: lr-96:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-24], lw[-23], lw[-22], lw[-21], lw[-20], lw[-19], lw[-18], lw[-17]);
                CrashKlog("memory: lr-64:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-16], lw[-15], lw[-14], lw[-13], lw[-12], lw[-11], lw[-10], lw[-9]);
            }
            if (glr >= 0x08000020ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + glr - 32ull), 192)) {
                const auto* lw = reinterpret_cast<const uint32_t*>(fbase + glr);
                CrashKlog("memory: lr-32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[-8], lw[-7], lw[-6], lw[-5], lw[-4], lw[-3], lw[-2], lw[-1]);
                CrashKlog("memory: lr+0:      %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[0], lw[1], lw[2], lw[3], lw[4], lw[5], lw[6], lw[7]);
                CrashKlog("memory: lr+32:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[8], lw[9], lw[10], lw[11], lw[12], lw[13], lw[14], lw[15]);
                CrashKlog("memory: lr+64:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[16], lw[17], lw[18], lw[19], lw[20], lw[21], lw[22], lw[23]);
                CrashKlog("memory: lr+96:     %08x %08x %08x %08x | %08x %08x %08x %08x",
                          lw[24], lw[25], lw[26], lw[27], lw[28], lw[29], lw[30], lw[31]);
            }
        }
        if (is_jit && fbase != 0 && gpc >= 0x08000000ull && gpc < 0x100000000ull) {
            if (gx21 >= 0x08000000ull && gx21 < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx21), 64)) {
                uint64_t m21[8]{};
                std::memcpy(m21, reinterpret_cast<const void*>(fbase + gx21), 64);
                CrashKlog("memory: [x21=0x%llx]: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(gx21),
                          static_cast<unsigned long long>(m21[0]), static_cast<unsigned long long>(m21[1]),
                          static_cast<unsigned long long>(m21[2]), static_cast<unsigned long long>(m21[3]),
                          static_cast<unsigned long long>(m21[4]), static_cast<unsigned long long>(m21[5]),
                          static_cast<unsigned long long>(m21[6]), static_cast<unsigned long long>(m21[7]));
                char s21[65]{};
                const auto* p21 = reinterpret_cast<const uint8_t*>(m21);
                for (size_t i = 0; i < 64; ++i) {
                    s21[i] = (p21[i] >= 32 && p21[i] < 127) ? static_cast<char>(p21[i]) : '.';
                }
                CrashKlog("memory: [x21 ascii]: \"%s\"", s21);
            }
            if (gx23 >= 0x10000000ull && gx23 < 0x3F00000000ull && (gx23 & 3ull) == 0 &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx23), 96)) {
                uint32_t m23[24]{};
                std::memcpy(m23, reinterpret_cast<const void*>(fbase + gx23), 96);
                CrashKlog("memory: [x23=0x%llx]+0:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[0], m23[1], m23[2], m23[3], m23[4], m23[5], m23[6], m23[7]);
                CrashKlog("memory: [x23=0x%llx]+32: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[8], m23[9], m23[10], m23[11], m23[12], m23[13], m23[14], m23[15]);
                CrashKlog("memory: [x23=0x%llx]+64: %08x %08x %08x %08x | %08x %08x %08x %08x",
                          static_cast<unsigned long long>(gx23),
                          m23[16], m23[17], m23[18], m23[19], m23[20], m23[21], m23[22], m23[23]);
                // Dump FRHIGPUBufferReadback::Lock (0x90face4) and [sp] (readback obj)
                if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x90face4ull), 128)) {
                    uint32_t lk[32]{};
                    std::memcpy(lk, reinterpret_cast<const void*>(fbase + 0x90face4ull), 128);
                    for (int ri = 0; ri < 32; ri += 8) {
                        CrashKlog("memory: lock+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  ri * 4, lk[ri], lk[ri+1], lk[ri+2], lk[ri+3],
                                  lk[ri+4], lk[ri+5], lk[ri+6], lk[ri+7]);
                    }
                }
                if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x92b2700ull), 256)) {
                    uint32_t pr[64]{};
                    std::memcpy(pr, reinterpret_cast<const void*>(fbase + 0x92b2700ull), 256);
                    for (int ri = 0; ri < 64; ri += 8) {
                        CrashKlog("memory: pre+%02x:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                                  ri * 4, pr[ri], pr[ri+1], pr[ri+2], pr[ri+3],
                                  pr[ri+4], pr[ri+5], pr[ri+6], pr[ri+7]);
                    }
                }
                uint64_t gsp = 0;
                std::memcpy(&gsp, reinterpret_cast<const uint8_t*>(state_ptr) + 31 * 8, 8);
                uint64_t rb_obj = 0;
                if (gsp >= 0x10000000ull && gsp < 0x3F00000000ull &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp), 16)) {
                    std::memcpy(&rb_obj, reinterpret_cast<const void*>(fbase + gsp), 8);
                    if (rb_obj >= 0x10000000ull && rb_obj < 0x3F00000000ull &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + rb_obj), 96)) {
                        uint64_t rbm[12]{};
                        std::memcpy(rbm, reinterpret_cast<const void*>(fbase + rb_obj), 96);
                        CrashKlog("memory: rb_obj=0x%llx: %016llx %016llx %016llx %016llx | %016llx %016llx",
                                  static_cast<unsigned long long>(rb_obj),
                                  static_cast<unsigned long long>(rbm[0]), static_cast<unsigned long long>(rbm[1]),
                                  static_cast<unsigned long long>(rbm[2]), static_cast<unsigned long long>(rbm[3]),
                                  static_cast<unsigned long long>(rbm[4]), static_cast<unsigned long long>(rbm[5]));
                        CrashKlog("memory: rb_obj+48: %016llx %016llx %016llx %016llx | %016llx %016llx",
                                  static_cast<unsigned long long>(rbm[6]), static_cast<unsigned long long>(rbm[7]),
                                  static_cast<unsigned long long>(rbm[8]), static_cast<unsigned long long>(rbm[9]),
                                  static_cast<unsigned long long>(rbm[10]), static_cast<unsigned long long>(rbm[11]));
                        const uint64_t vt = rbm[0];
                        if (vt >= 0x08000000ull && vt < 0x100000000ull && (vt & 7ull) == 0 &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + vt), 64)) {
                            const auto* vtw = reinterpret_cast<const uint64_t*>(fbase + vt);
                            const uint64_t pfn = vtw[3];
                            CrashKlog("memory: rb_vt=0x%llx poll_fn=0x%llx v[0..5]=%llx,%llx,%llx,%llx,%llx,%llx",
                                      static_cast<unsigned long long>(vt), static_cast<unsigned long long>(pfn),
                                      static_cast<unsigned long long>(vtw[0]), static_cast<unsigned long long>(vtw[1]),
                                      static_cast<unsigned long long>(vtw[2]), static_cast<unsigned long long>(vtw[3]),
                                      static_cast<unsigned long long>(vtw[4]), static_cast<unsigned long long>(vtw[5]));
                            if (pfn >= 0x08000000ull && pfn < 0x100000000ull && (pfn & 3ull) == 0 &&
                                CanReadHostRange(reinterpret_cast<const void*>(fbase + pfn), 192)) {
                                const auto* pw = reinterpret_cast<const uint32_t*>(fbase + pfn);
                                for (uint32_t k = 0; k < 48; k += 8) {
                                    CrashKlog("memory: poll+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                              k * 4u, pw[k], pw[k+1], pw[k+2], pw[k+3],
                                              pw[k+4], pw[k+5], pw[k+6], pw[k+7]);
                                }
                            }
                        }
                        if (gx21 >= 0x100000000ull && gx21 < 0x3F00000000ull &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + gx21 + 480), 48)) {
                            uint64_t rdata = 0; uint32_t rcap = 0, rhead = 0, rnum = 0;
                            std::memcpy(&rdata, reinterpret_cast<const void*>(fbase + gx21 + 488), 8);
                            std::memcpy(&rcap, reinterpret_cast<const void*>(fbase + gx21 + 504), 4);
                            std::memcpy(&rhead, reinterpret_cast<const void*>(fbase + gx21 + 508), 4);
                            std::memcpy(&rnum, reinterpret_cast<const void*>(fbase + gx21 + 512), 4);
                            CrashKlog("memory: ring data=0x%llx cap=%u head=%u num=%u",
                                      static_cast<unsigned long long>(rdata), rcap, rhead, rnum);
                            if (rdata >= 0x100000000ull && rdata < 0x3F00000000ull && rcap > 0 && rcap <= 16) {
                                for (uint32_t ri = 0; ri < rcap && ri < 8; ++ri) {
                                    uint64_t ep = 0;
                                    if (CanReadHostRange(reinterpret_cast<const void*>(fbase + rdata + ri * 8ull), 8))
                                        std::memcpy(&ep, reinterpret_cast<const void*>(fbase + rdata + ri * 8ull), 8);
                                    uint64_t ef[4]{};
                                    if (ep >= 0x100000000ull && ep < 0x3F00000000ull &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ep), 32))
                                        std::memcpy(ef, reinterpret_cast<const void*>(fbase + ep), 32);
                                    uint64_t ff[8]{};
                                    if (ef[1] >= 0x100000000ull && ef[1] < 0x3F00000000ull &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ef[1]), 64))
                                        std::memcpy(ff, reinterpret_cast<const void*>(fbase + ef[1]), 64);
                                    CrashKlog("memory: ring[%u]=0x%llx e={%llx,%llx,%llx,%llx} f={%llx,%llx,%llx,%llx,%llx,%llx}",
                                              ri, static_cast<unsigned long long>(ep),
                                              static_cast<unsigned long long>(ef[0]), static_cast<unsigned long long>(ef[1]),
                                              static_cast<unsigned long long>(ef[2]), static_cast<unsigned long long>(ef[3]),
                                              static_cast<unsigned long long>(ff[0]), static_cast<unsigned long long>(ff[2]),
                                              static_cast<unsigned long long>(ff[3]), static_cast<unsigned long long>(ff[4]),
                                              static_cast<unsigned long long>(ff[5]), static_cast<unsigned long long>(ff[6]));
                                    if (ri == 2 && ff[0] >= 0x08000000ull && ff[0] < 0x100000000ull && (ff[0] & 7ull) == 0 &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ff[0]), 64)) {
                                        const auto* fvt = reinterpret_cast<const uint64_t*>(fbase + ff[0]);
                                        const uint64_t fp = fvt[3];
                                        CrashKlog("memory: fence_vt=0x%llx fence_poll=0x%llx",
                                                  static_cast<unsigned long long>(ff[0]), static_cast<unsigned long long>(fp));
                                        if (fp >= 0x08000000ull && fp < 0x100000000ull && (fp & 3ull) == 0 &&
                                            CanReadHostRange(reinterpret_cast<const void*>(fbase + fp), 256)) {
                                            const auto* fpw = reinterpret_cast<const uint32_t*>(fbase + fp);
                                            for (uint32_t k = 0; k < 64; k += 8) {
                                                CrashKlog("memory: fpoll+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                                          k * 4u, fpw[k], fpw[k+1], fpw[k+2], fpw[k+3],
                                                          fpw[k+4], fpw[k+5], fpw[k+6], fpw[k+7]);
                                            }
                                        }
                                    }
                                    if (ri == 2 && ff[4] >= 0x100000000ull && ff[4] < 0x3F00000000ull && (ff[4] & 7ull) == 0 &&
                                        CanReadHostRange(reinterpret_cast<const void*>(fbase + ff[4]), 128)) {
                                        const auto* sn = reinterpret_cast<const uint64_t*>(fbase + ff[4]);
                                        CrashKlog("memory: sync_obj=0x%llx: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                                                  static_cast<unsigned long long>(ff[4]),
                                                  static_cast<unsigned long long>(sn[0]), static_cast<unsigned long long>(sn[1]),
                                                  static_cast<unsigned long long>(sn[2]), static_cast<unsigned long long>(sn[3]),
                                                  static_cast<unsigned long long>(sn[4]), static_cast<unsigned long long>(sn[5]),
                                                  static_cast<unsigned long long>(sn[6]), static_cast<unsigned long long>(sn[7]));
                                        CrashKlog("memory: sync_obj+64: %016llx %016llx %016llx %016llx | %016llx %016llx %016llx %016llx",
                                                  static_cast<unsigned long long>(sn[8]), static_cast<unsigned long long>(sn[9]),
                                                  static_cast<unsigned long long>(sn[10]), static_cast<unsigned long long>(sn[11]),
                                                  static_cast<unsigned long long>(sn[12]), static_cast<unsigned long long>(sn[13]),
                                                  static_cast<unsigned long long>(sn[14]), static_cast<unsigned long long>(sn[15]));
                                    }
                                    if (ri == 2) {
                                        uint64_t sw_fn = 0;
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0x11d325c8ull), 8)) {
                                            std::memcpy(&sw_fn, reinterpret_cast<const void*>(fbase + 0x11d325c8ull), 8);
                                        }
                                        uint32_t s1 = 0, s2 = 0, s3 = 0;
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8a111000ull), 4))
                                            std::memcpy(&s1, reinterpret_cast<const void*>(fbase + 0xa8a111000ull), 4);
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8a112000ull), 4))
                                            std::memcpy(&s2, reinterpret_cast<const void*>(fbase + 0xa8a112000ull), 4);
                                        if (CanReadHostRange(reinterpret_cast<const void*>(fbase + 0xa8d54d000ull), 4))
                                            std::memcpy(&s3, reinterpret_cast<const void*>(fbase + 0xa8d54d000ull), 4);
                                        CrashKlog("memory: nvnSyncWait=0x%llx sem[a8a111]=0x%x(%u) sem[a8a112]=0x%x(%u) sem[a8d54d]=0x%x(%u)",
                                                  static_cast<unsigned long long>(sw_fn), s1, s1, s2, s2, s3, s3);
                                        if (sw_fn >= 0x08000000ull && sw_fn < 0x100000000ull && (sw_fn & 3ull) == 0 &&
                                            CanReadHostRange(reinterpret_cast<const void*>(fbase + sw_fn), 256)) {
                                            const auto* sw = reinterpret_cast<const uint32_t*>(fbase + sw_fn);
                                            for (uint32_t k = 0; k < 64; k += 8) {
                                                CrashKlog("memory: swait+%02x: %08x %08x %08x %08x | %08x %08x %08x %08x",
                                                          k * 4u, sw[k], sw[k+1], sw[k+2], sw[k+3],
                                                          sw[k+4], sw[k+5], sw[k+6], sw[k+7]);
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
            uint64_t gx25_str = 0;
            std::memcpy(&gx25_str, reinterpret_cast<const uint8_t*>(state_ptr) + 25 * 8, 8);
            if (gx25_str >= 0x08000000ull && gx25_str < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx25_str), 64)) {
                char s25[65]{};
                const auto* p25 = reinterpret_cast<const uint8_t*>(fbase + gx25_str);
                for (size_t i = 0; i < 64 && p25[i] != 0; ++i) {
                    s25[i] = (p25[i] >= 32 && p25[i] < 127) ? static_cast<char>(p25[i]) : '.';
                }
                if (s25[0] != '\0') {
                    CrashKlog("memory: [x25=0x%llx] str=\"%s\"", static_cast<unsigned long long>(gx25_str), s25);
                }
            }
            const uint64_t gx2 = static_cast<uint64_t>(mc.mc_r12);
            if (gx2 >= 0x40000000ull && gx2 < 0x3F00000000ull &&
                CanReadHostRange(reinterpret_cast<const void*>(fbase + gx2), 64)) {
                char sbuf[65]{};
                const auto* p = reinterpret_cast<const uint8_t*>(fbase + gx2);
                for (size_t i = 0; i < 64 && p[i] != 0; ++i) {
                    sbuf[i] = (p[i] >= 32 && p[i] < 127) ? static_cast<char>(p[i]) : '.';
                }
                if (sbuf[0] != '\0') {
                    CrashKlog("memory: [x2=0x%llx] str=\"%s\"", static_cast<unsigned long long>(gx2), sbuf);
                }
            }
            if (gpc == 0x80a5ae0ull || gpc == 0x80a5b14ull) {
                const uint64_t gsp = static_cast<uint64_t>(mc.mc_rsi);
                uint64_t gx27_cur = 0;
                std::memcpy(&gx27_cur, reinterpret_cast<const uint8_t*>(state_ptr) + 27 * 8, 8);
                if (gsp >= 0x1500000000ull && gsp < 0x1520000000ull &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + gsp + 0x98), 0x90)) {
                    uint8_t bidx = 0;
                    uint64_t saved_cnt = 0, saved_i = 0;
                    std::memcpy(&bidx, reinterpret_cast<const void*>(fbase + gsp + 0x120), 1);
                    std::memcpy(&saved_cnt, reinterpret_cast<const void*>(fbase + gsp + 0x98), 8);
                    std::memcpy(&saved_i, reinterpret_cast<const void*>(fbase + gsp + 0xb8), 8);
                    platform::Log("memory: loop bidx=%u saved_cnt=%llu saved_i=%llu x23=0x%llx x27=0x%llx",
                                  bidx, static_cast<unsigned long long>(saved_cnt),
                                  static_cast<unsigned long long>(saved_i),
                                  static_cast<unsigned long long>(gx23),
                                  static_cast<unsigned long long>(gx27_cur));
                    uint64_t base_guess = gx27_cur - saved_i * 0x28ull;
                    if (base_guess >= 0x100000000ull && base_guess < 0x3F00000000ull && (base_guess & 7ull) == 0) {
                        const uint64_t nshow = (saved_i + 1 < 22) ? (saved_i + 1) : 22;
                        for (uint64_t ei = 0; ei < nshow; ++ei) {
                            if (!CanReadHostRange(reinterpret_cast<const void*>(fbase + base_guess + ei * 40), 40)) break;
                            uint64_t b0[5]{};
                            std::memcpy(b0, reinterpret_cast<const void*>(fbase + base_guess + ei * 40), 40);
                            platform::Log("memory: arr[%2llu]@0x%llx: %016llx %016llx %016llx %016llx %016llx",
                                          static_cast<unsigned long long>(ei),
                                          static_cast<unsigned long long>(base_guess + ei * 40),
                                          static_cast<unsigned long long>(b0[0]), static_cast<unsigned long long>(b0[1]),
                                          static_cast<unsigned long long>(b0[2]), static_cast<unsigned long long>(b0[3]),
                                          static_cast<unsigned long long>(b0[4]));
                        }
                    }
                    if (gx23 >= 0x100000000ull && gx23 < 0x3F00000000ull && (gx23 & 7ull) == 0 &&
                        CanReadHostRange(reinterpret_cast<const void*>(fbase + gx23 + 0x30), 16)) {
                        uint32_t nbuckets = 0;
                        uint64_t bptr = 0;
                        std::memcpy(&nbuckets, reinterpret_cast<const void*>(fbase + gx23 + 0x30), 4);
                        std::memcpy(&bptr, reinterpret_cast<const void*>(fbase + gx23 + 0x38), 8);
                        uint32_t bcnt = 0;
                        uint64_t bitems = 0;
                        if (bptr >= 0x100000000ull && bptr < 0x3F00000000ull && bidx < nbuckets &&
                            CanReadHostRange(reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull), 16)) {
                            std::memcpy(&bcnt, reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull), 4);
                            std::memcpy(&bitems, reinterpret_cast<const void*>(fbase + bptr + bidx * 16ull + 8), 8);
                        }
                        platform::Log("memory: x23 nbuckets=%u bptr=0x%llx bucket[%u]={cnt=%u items=0x%llx}",
                                      nbuckets, static_cast<unsigned long long>(bptr), bidx,
                                      bcnt, static_cast<unsigned long long>(bitems));
                    }
                }
            }
            uint64_t fp = static_cast<uint64_t>(mc.mc_rdi);
            for (int f = 0; f < 10 && fp >= 0x1500000000ull && fp < 0x1520000000ull && (fp & 7ull) == 0; ++f) {
                if (!CanReadHostRange(reinterpret_cast<const void*>(fbase + fp), 16)) {
                    CrashKlog("memory:   bt[%d] fp=0x%llx <unmapped>", f, static_cast<unsigned long long>(fp));
                    break;
                }
                uint64_t next_fp = 0, next_lr = 0;
                std::memcpy(&next_fp, reinterpret_cast<const void*>(fbase + fp), 8);
                std::memcpy(&next_lr, reinterpret_cast<const void*>(fbase + fp + 8), 8);
                CrashKlog("memory:   bt[%d] fp=0x%llx lr=0x%llx", f,
                          static_cast<unsigned long long>(fp), static_cast<unsigned long long>(next_lr));
                if (f <= 2 && next_lr >= 0x08000000ull && next_lr < 0x100000000ull && (next_lr & 3ull) == 0 &&
                    CanReadHostRange(reinterpret_cast<const void*>(fbase + next_lr - 32), 64)) {
                    const auto* bw = reinterpret_cast<const uint32_t*>(fbase + next_lr);
                    CrashKlog("memory:   bt%d-32:  %08x %08x %08x %08x | %08x %08x %08x %08x",
                              f, bw[-8], bw[-7], bw[-6], bw[-5], bw[-4], bw[-3], bw[-2], bw[-1]);
                    CrashKlog("memory:   bt%d+0:   %08x %08x %08x %08x | %08x %08x %08x %08x",
                              f, bw[0], bw[1], bw[2], bw[3], bw[4], bw[5], bw[6], bw[7]);
                }
                if (next_fp <= fp) break;
                fp = next_fp;
            }
        }
        sceKernelUsleep(400000);
    }
    const struct sigaction* prev_sa = &g_prev_sigsegv;
    if (sig == SIGBUS) {
        prev_sa = &g_prev_sigbus;
#ifndef MARIACHII_PUBLIC_BUILD
    } else if (sig == SIGILL) {
        prev_sa = &g_prev_sigill;
    } else if (sig == SIGFPE) {
        prev_sa = &g_prev_sigfpe;
#endif
    }
    if (prev_sa->sa_flags & SA_SIGINFO) {
        if (prev_sa->sa_sigaction != nullptr) {
            prev_sa->sa_sigaction(sig, info, uctx);
            return;
        }
    } else if (prev_sa->sa_handler != SIG_DFL && prev_sa->sa_handler != SIG_IGN) {
        prev_sa->sa_handler(sig);
        return;
    }
    signal(sig, SIG_DFL);
    raise(sig);
}

void UpdateMax(std::atomic<uint64_t>& target, uint64_t val) {
    uint64_t cur = target.load(std::memory_order_relaxed);
    while (val > cur && !target.compare_exchange_weak(cur, val, std::memory_order_relaxed)) {
    }
}

// Async-signal-safe static ZSTD_DCtx scratch pool for SIGSEGV unpacking (zero malloc/free inside signal handler!)
// Slot kPrefetchScratchSlot is reserved exclusively for low-priority background prefetch (prio 725)
// so it can never cause priority inversion or starve SIGSEGV/demand fault handlers on slots 0..kFaultScratchSlots-1.
constexpr size_t kFaultScratchSlots = 8u;
constexpr size_t kPrefetchScratchSlot = kFaultScratchSlots;
struct FaultDecompScratch {
    std::atomic<bool> busy{false};
    ZSTD_DCtx* dctx = nullptr;
    alignas(64) uint8_t workspace[256 * 1024];
    alignas(64) uint8_t gathered[PackedSlab::kMaxPayload];

    // The format follows the slot through slab compaction and emergency
    // spill. Swap is session-private and never used to identify a codec.
    size_t Restore(bool idle, void* dst, const uint8_t* source, uint32_t bytes) {
        static_assert(IdlePage::kBytes == kUnitSize);
        if (!source) return 0;
        if (idle) {
            // Even fragmented or spilled data fits below the scratch tail.
            static_assert(IdlePage::kLimit + IdlePage::kMaskBytes <= sizeof(gathered));
            return IdlePage::Load(source, bytes, static_cast<uint8_t*>(dst), gathered + IdlePage::kLimit)
                ? kUnitSize : 0;
        }
        return dctx ? ZSTD_decompressDCtx(dctx, dst, kUnitSize, source, bytes) : 0;
    }
};
FaultDecompScratch g_fault_decomp[kFaultScratchSlots + 1u]{};

FaultDecompScratch* ClaimDecompScratch(bool is_prefetch = false) {
    if (is_prefetch) {
        FaultDecompScratch& s = g_fault_decomp[kPrefetchScratchSlot];
        if (s.busy.exchange(true, std::memory_order_acquire)) {
            return nullptr;
        }
        if (s.dctx == nullptr) {
            s.dctx = ZSTD_initStaticDCtx(s.workspace, sizeof(s.workspace));
        }
        return &s;
    }
    constexpr uint32_t kMaxSleepRounds = 10000u; // ~500 ms bounded wait
    uint32_t spins = 0u;
    uint32_t sleep_rounds = 0u;
    for (;;) {
        for (size_t i = 0u; i < kFaultScratchSlots; ++i) {
            FaultDecompScratch& s = g_fault_decomp[i];
            if (!s.busy.exchange(true, std::memory_order_acquire)) {
                if (s.dctx == nullptr) {
                    s.dctx = ZSTD_initStaticDCtx(s.workspace, sizeof(s.workspace));
                }
                return &s;
            }
        }
        if (++spins < 256u) {
            _mm_pause();
        } else {
            if (++sleep_rounds > kMaxSleepRounds) {
                return nullptr;
            }
            const struct timespec ts { 0, 50000 };
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
}

bool IsAllZero64K(const uint8_t* ptr) {
    const auto* w = reinterpret_cast<const uint64_t*>(ptr);
    for (size_t i = 0; i < kUnitSize / 8; ++i) {
        if (w[i] != 0ull) return false;
    }
    return true;
}

struct Hash128 {
    uint64_t lo = 0;
    uint64_t hi = 0;
};

// Identical page comparisons for whole reads and any sequence of contiguous reads.
struct CleanRoDigest {
    uint64_t s0 = 0x9e3779b97f4a7c15ull;
    uint64_t s1 = 0xbf58476d1ce4e5b9ull;
    uint64_t s2 = 0x94d049bb133111ebull;
    uint64_t s3 = 0xd6e8feb86659fd93ull;
    void AddBlocks(const uint8_t* ptr, size_t bytes) {
        for (size_t i = 0; i < bytes; i += 32u) {
            uint64_t v0, v1, v2, v3;
            std::memcpy(&v0, ptr + i, 8);
            std::memcpy(&v1, ptr + i + 8, 8);
            std::memcpy(&v2, ptr + i + 16, 8);
            std::memcpy(&v3, ptr + i + 24, 8);
            s0 = (s0 ^ v0) * 0x9e3779b185ebca87ull;
            s0 ^= s0 >> 31;
            s1 = (s1 ^ v1) * 0xc2b2ae3d27d4eb4full;
            s1 ^= s1 >> 29;
            s2 = (s2 ^ v2) * 0x165667b19e3779f9ull;
            s2 ^= s2 >> 32;
            s3 = (s3 ^ v3) * 0x85ebca77c2b2ae63ull;
            s3 ^= s3 >> 27;
        }
    }
    Hash128 Finish() const {
        uint64_t lo = (s0 ^ (s2 * 0x94d049bb133111ebull)) + 0x9e3779b97f4a7c15ull;
        lo = (lo ^ (lo >> 30)) * 0xbf58476d1ce4e5b9ull;
        lo = (lo ^ (lo >> 27)) * 0x94d049bb133111ebull;
        lo ^= lo >> 31;
        uint64_t hi = (s1 ^ (s3 * 0xbf58476d1ce4e5b9ull)) + 0xd6e8feb86659fd93ull;
        hi = (hi ^ (hi >> 30)) * 0x94d049bb133111ebull;
        hi = (hi ^ (hi >> 27)) * 0xbf58476d1ce4e5b9ull;
        hi ^= hi >> 31;
        return {lo, hi};
    }
};

Hash128 HashCleanRo64K(const uint8_t* ptr) {
    CleanRoDigest digest;
    digest.AddBlocks(ptr, kUnitSize);
    return digest.Finish();
}

} // namespace

// Bounded, best-effort coverage. Collisions discard evidence, never guest bytes.
// Only incomplete reads use the carry buffer. No guest pointer survives the call.
struct GuestMemory::CleanRoFragment {
    std::atomic_flag busy = ATOMIC_FLAG_INIT;
    std::atomic<uint64_t> writes{0};
    uint64_t last_write = 0, tag = 0;
    size_t unit = kTotalUnits, next = 0;
    CleanRoDigest digest{};
    uint8_t tail[32]{};

    void Append(const uint8_t* data, size_t n) {
        const size_t carried = next % sizeof(tail);
        next += n;
        if (carried) {
            const size_t take = std::min(n, sizeof(tail) - carried);
            std::memcpy(tail + carried, data, take);
            if (carried + take != sizeof(tail)) return;
            digest.AddBlocks(tail, sizeof(tail));
            data += take;
            n -= take;
        }
        const size_t rem = n % sizeof(tail);
        digest.AddBlocks(data, n - rem);
        if (rem) std::memcpy(tail, data + n - rem, rem);
    }
};

// ----------------------------------------------------------------- DirtyBitmap

void DirtyBitmap::ClearAll() {
    for (size_t i = 0; i < kWordCount; ++i) {
        words_[i].store(0, std::memory_order_relaxed);
    }
}

void DirtyBitmap::MarkRange(uint64_t guest_offset, size_t size) {
    if (size == 0 || guest_offset >= kGuestDramSize) {
        return;
    }
    const size_t first_page = static_cast<size_t>(guest_offset / kGuestPageSize);
    const size_t last_page = static_cast<size_t>(
        (guest_offset + size - 1 < kGuestDramSize ? guest_offset + size - 1 : kGuestDramSize - 1) /
        kGuestPageSize);

    size_t word = first_page >> 6;
    const size_t end_word = last_page >> 6;
    const unsigned first_bit = static_cast<unsigned>(first_page & 63);
    const unsigned last_bit = static_cast<unsigned>(last_page & 63);

    if (word == end_word) {
        const uint64_t mask = (~0ull << first_bit) & (~0ull >> (63 - last_bit));
        words_[word].fetch_or(mask, std::memory_order_relaxed);
        return;
    }

    words_[word].fetch_or(~0ull << first_bit, std::memory_order_relaxed);
    for (size_t w = word + 1; w < end_word; ++w) {
        words_[w].store(~0ull, std::memory_order_relaxed);
    }
    words_[end_word].fetch_or(~0ull >> (63 - last_bit), std::memory_order_relaxed);
}

bool DirtyBitmap::ConsumeRange(uint64_t guest_offset, size_t size) {
    if (size == 0 || guest_offset >= kGuestDramSize) {
        return false;
    }
    const size_t first_page = static_cast<size_t>(guest_offset / kGuestPageSize);
    const size_t last_page = static_cast<size_t>(
        (guest_offset + size - 1 < kGuestDramSize ? guest_offset + size - 1 : kGuestDramSize - 1) /
        kGuestPageSize);

    size_t word = first_page >> 6;
    const size_t end_word = last_page >> 6;
    const unsigned first_bit = static_cast<unsigned>(first_page & 63);
    const unsigned last_bit = static_cast<unsigned>(last_page & 63);

    if (word == end_word) {
        const uint64_t mask = (~0ull << first_bit) & (~0ull >> (63 - last_bit));
        return (words_[word].fetch_and(~mask, std::memory_order_acq_rel) & mask) != 0;
    }

    uint64_t dirty = 0;
    const uint64_t head_mask = ~0ull << first_bit;
    dirty |= words_[word].fetch_and(~head_mask, std::memory_order_acq_rel) & head_mask;
    for (size_t w = word + 1; w < end_word; ++w) {
        if (words_[w].load(std::memory_order_relaxed) != 0) {
            dirty |= words_[w].exchange(0, std::memory_order_acq_rel);
        }
    }
    const uint64_t tail_mask = ~0ull >> (63 - last_bit);
    dirty |= words_[end_word].fetch_and(~tail_mask, std::memory_order_acq_rel) & tail_mask;
    return dirty != 0;
}

bool DirtyBitmap::IsPageDirty(size_t page_index) const {
    if (page_index >= kTotalPages) {
        return false;
    }
    return (words_[page_index >> 6].load(std::memory_order_relaxed) & (1ull << (page_index & 63))) != 0;
}

// ----------------------------------------------------------------- GuestMemory

// A disk block is immutable until its owning packed slot is retired. Speculative reads
// never take unit locks. The generation tags prevent reuse of a retired block from
// publishing stale data even when an adjacent pread overlaps a later pwrite.
struct GuestMemory::SwapCache {
    static constexpr size_t kLines = 256;
    static constexpr size_t kRun = 8;
    static constexpr size_t kBuffers = 4;
    static constexpr size_t kBytes = (kLines + kRun * kBuffers) * kUnitSize;
    static constexpr uint64_t kOwnerMask = (1ull << 20) - 1;
    static constexpr uint64_t kCompOwnerBit = 1ull << 19;
    static constexpr uint64_t kCompOwner = kOwnerMask;
    static_assert(kTotalUnits < kCompOwnerBit);
    struct Line {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        uint64_t tag = 0;
        bool speculative = false;
    };
    Line lines[kLines]{};
    std::atomic_flag buffers[kBuffers]{};
    std::atomic<uint64_t> tags[kMaxSwapBlocks]{};
    // Packer-only hints. Never retain a block in the free bitmap. Any intervening
    // write attempt, including a short write, invalidates the previous identity.
    struct Retired { uint64_t tag = 0; uint16_t block = 0; };
    Retired retired[kLines]{};
    uint16_t by_owner[kLines]{};
    std::atomic<uint32_t> pending{0}; // latest hint only, block index + 1
    uint64_t generation = 0; // single producer
    uint32_t comp_run_id = 0; // single producer monotonic compressed-batch ID
    uint8_t* data = nullptr;
};

GuestMemory::~GuestMemory() {
    Shutdown();
}

// Initial reservations are hints. Fixed mappings may replace pages only inside
// these reservations, never inside RADV's 32-bit or general device VA windows.
static constexpr bool SafeGuestWindow(uintptr_t start, size_t size) {
    return start && size <= UINTPTR_MAX - start &&
           (start + size <= 0x200000000ull || start >= 0x300000000ull) &&
           (start + size <= 0x4000000000ull || start >= 0x8000000000ull);
}
static_assert(!SafeGuestWindow(0x200000000ull - kUnitSize, 2 * kUnitSize));
static_assert(!SafeGuestWindow(0x8000000000ull - kUnitSize, kUnitSize));
static_assert(SafeGuestWindow(0x8000000000ull, kUnitSize));

static int32_t ReserveGuestWindow(void** address, size_t bytes, size_t alignment) {
    int32_t rc = -1;
    for (unsigned attempt = 0; attempt < 2; ++attempt) {
        void* candidate = attempt ? nullptr : *address;
        rc = sceKernelReserveVirtualRange(&candidate, bytes, 0, alignment);
        if (rc) continue;
        const uintptr_t base = reinterpret_cast<uintptr_t>(candidate);
        if (SafeGuestWindow(base, bytes) && base % alignment == 0) {
            *address = candidate;
            return 0;
        }
        if (candidate) sceKernelMunmap(candidate, bytes);
        rc = -1;
    }
    *address = nullptr;
    return rc;
}

bool GuestMemory::Init() {
    if (initialized_) {
        return true;
    }

    {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&park_io_mtx_, &mattr) != 0) {
            pthread_mutex_init(&park_io_mtx_, nullptr);
        }
        pthread_mutexattr_destroy(&mattr);
    }

    unit_table_ = new (std::nothrow) std::atomic<uint64_t>[kTotalUnits];
    park_sec_ = new (std::nothrow) std::atomic<uint32_t>[kTotalUnits]{};
    history_ = new (std::nothrow) AccessHistory[kTotalUnits]{};
    pin_count_ = new (std::nothrow) std::atomic<uint16_t>[kTotalUnits];
    packed_slots_ = new (std::nothrow) PackedSlot[kMaxPackedSlots];
    for (auto& bits : retired_packed_bits_) bits.store(0, std::memory_order_relaxed);
    dm_blocks_ = new (std::nothrow) DmBlock[kMaxDmBlocks]{};
    dm_owner_unit_ = new (std::nothrow) std::atomic<uint32_t>[kMaxDmBlocks * kDmBlockUnits];
    {
        void* crm = mmap(nullptr, kTotalUnits * sizeof(CleanRoMeta), PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        clean_ro_ = (crm != MAP_FAILED && crm != nullptr) ? static_cast<CleanRoMeta*>(crm) : nullptr;
    }
    if (clean_ro_) clean_ro_fragments_ = new (std::nothrow) CleanRoFragment[kFragmentSlots];
    for (auto& slot : clean_ro_fds_) slot = {};
    clean_ro_fd_count_.store(0u, std::memory_order_relaxed);
    for (size_t i = 0; i < kUnitBitWords; ++i) clean_ro_bits_[i].store(0ull, std::memory_order_relaxed);
    packed_clean_ro_units_.store(0u, std::memory_order_relaxed);
    std::memset(dm_has_free_bits_, 0, sizeof(dm_has_free_bits_));
    std::memset(dm_has_released_bits_, 0, sizeof(dm_has_released_bits_));
    std::memset(swap_block_used_, 0, sizeof(swap_block_used_));
    std::memset(swap_block_refcnt_, 0, sizeof(swap_block_refcnt_));
    last_swap_read_ns_.store(0u, std::memory_order_relaxed);
    swap_preallocated_.store(false, std::memory_order_relaxed);
    swap_prealloc_blocks_.store(0u, std::memory_order_relaxed);
    standalone_units_.store(0u, std::memory_order_relaxed);
    flex_slab_bytes_.store(0u, std::memory_order_relaxed);
    packed_dm_bytes_.store(0u, std::memory_order_relaxed);
    dm_blocks_live_.store(0u, std::memory_order_relaxed);
    dm_lower_blocks_live_.store(0u, std::memory_order_relaxed);
    dm_free_subunits_.store(0u, std::memory_order_relaxed);
    compacted_blocks_.store(0u, std::memory_order_relaxed);
    total_packed_units_.store(0u, std::memory_order_relaxed);
    if (unit_table_ == nullptr || park_sec_ == nullptr || history_ == nullptr || pin_count_ == nullptr ||
        packed_slots_ == nullptr || dm_blocks_ == nullptr || dm_owner_unit_ == nullptr) {
        platform::Log("memory: failed to allocate unit/packer tables");
        Shutdown();
        return false;
    }
    for (size_t i = 0; i < kTotalUnits; ++i) {
        unit_table_[i].store(0, std::memory_order_relaxed);
        pin_count_[i].store(0u, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < kMaxDmBlocks * kDmBlockUnits; ++i) {
        dm_owner_unit_[i].store(kDmOwnerNone, std::memory_order_relaxed);
    }

    for (size_t i = 0; i < kStockCapacity; ++i) {
        stock_ring_[i].seq.store(i, std::memory_order_relaxed);
        stock_ring_[i].phys = -1;
    }
    stock_head_.store(0, std::memory_order_relaxed);
    stock_tail_.store(0, std::memory_order_relaxed);

    constexpr uintptr_t backing_va = 0x8200000000ull;
    constexpr uintptr_t dm_view_va = backing_va + kGuestDramSize;
    constexpr uintptr_t fastmem_va = 0xa000000000ull;
    static_assert(dm_view_va % kDmBlockSize == 0 && dm_view_va + kDmViewBytes <= fastmem_va);
    void* backing_hint = reinterpret_cast<void*>(backing_va);
    int32_t rc = ReserveGuestWindow(&backing_hint, kGuestDramSize, kUnitSize);
    if (rc != 0 || backing_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(%zu GiB backing) failed: 0x%x", kGuestDramSize >> 30, rc);
        Shutdown();
        return false;
    }
    backing_base_ = static_cast<uint8_t*>(backing_hint);

    // Reserve 16 GiB 2 MiB-aligned physical Direct Memory CPU view window above backing_base_
    // so PackWorkerLoop, DmBlock compaction, and Parked texture uploads read/copy physical units
    // directly without per-64 KiB sceKernelMapDirectMemory / ReserveVirtualRange TLB shootdowns.
    void* dm_view_hint = reinterpret_cast<void*>(dm_view_va);
    rc = ReserveGuestWindow(&dm_view_hint, kDmViewBytes, kDmBlockSize);
    if (rc == 0 && dm_view_hint != nullptr) {
        dm_phys_view_base_ = static_cast<uint8_t*>(dm_view_hint);
    } else {
        platform::Log("memory: warning: 16 GiB dm_phys_view reserve failed (0x%x); using staging fallback", rc);
        dm_phys_view_base_ = nullptr;
    }

    void* fastmem_hint = reinterpret_cast<void*>(fastmem_va);
    rc = ReserveGuestWindow(&fastmem_hint, kFastmemSize, kUnitSize);
    if (rc != 0 || fastmem_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(256 GiB fastmem) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    fastmem_base_ = static_cast<uint8_t*>(fastmem_hint);

    // Reserve 4 MiB staging window for the zero-unit stock helper above RADV_PS5_REGION_BASE (0x40..0x80 GiB)
    void* staging_hint = reinterpret_cast<void*>(0x8100000000ull);
    rc = ReserveGuestWindow(&staging_hint, kStockChunkUnits * kUnitSize, kUnitSize);
    if (rc != 0 || staging_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(4 MiB staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    staging_base_ = static_cast<uint8_t*>(staging_hint);

    // Reserve 64 KiB private staging window for the cold-unit zstd packer above RADV
    void* pack_hint = reinterpret_cast<void*>(0x8101000000ull);
    rc = ReserveGuestWindow(&pack_hint, kUnitSize, kUnitSize);
    if (rc != 0 || pack_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(64 KiB pack staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    pack_staging_ = static_cast<uint8_t*>(pack_hint);

    // Reserve private source and destination staging windows for 2 MiB DmBlock defragmentation/compaction
    void* compact_hint = reinterpret_cast<void*>(0x8101010000ull);
    rc = ReserveGuestWindow(&compact_hint, 2 * kUnitSize, kUnitSize);
    if (rc != 0 || compact_hint == nullptr) {
        platform::Log("memory: sceKernelReserveVirtualRange(128 KiB compact staging) failed: 0x%x", rc);
        Shutdown();
        return false;
    }
    compact_staging_ = static_cast<uint8_t*>(compact_hint);

    // Reserve third 64 KiB private staging window for zero-fault Parked reads (ReadFastmemNoUnpack)
    void* read_hint = reinterpret_cast<void*>(0x8101030000ull);
    rc = ReserveGuestWindow(&read_hint, kUnitSize, kUnitSize);
    if (rc == 0 && read_hint != nullptr) {
        read_staging_ = static_cast<uint8_t*>(read_hint);
    }
    platform::RegisterGuestRangeReader(
        [](const uint8_t* ptr, size_t len, uint8_t* dst, size_t cap,
           platform::GuestParallelForFn pfor, void* pctx, void* rctx) -> const uint8_t* {
            return static_cast<GuestMemory*>(rctx)->ReadFastmemNoUnpack(ptr, len, dst, cap, pfor, pctx);
        },
        this);
    platform::RegisterGuestColdHint(
        [](const uint8_t* ptr, size_t len, void* rctx) {
            static_cast<GuestMemory*>(rctx)->CoolUploadedTextureFastmem(ptr, len);
        },
        this);
    platform::RegisterGuestPrefetchHint(
        [](const uint8_t* ptr, size_t len, uint8_t priority, void* rctx) {
            (void)static_cast<GuestMemory*>(rctx)->PrefetchFastmemRange(ptr, len, priority);
        },
        this);
    platform::RegisterGuestGpuActiveHook(
        [](uint64_t cpu_va, size_t bytes, void* rctx) {
            static_cast<GuestMemory*>(rctx)->MarkGpuActiveUnits(cpu_va, bytes);
        },
        this);
    for (size_t i = 0; i < kUnitBitWords; ++i) {
        incompressible_bits_[i].store(0ull, std::memory_order_relaxed);
        large_payload_bits_[i].store(0ull, std::memory_order_relaxed);
        tex_cold_bits_[i].store(0ull, std::memory_order_relaxed);
        prefetched_bits_[i].store(0ull, std::memory_order_relaxed);
    }
    for (auto& w : prefetch_inflight_bits_) w.store(0ull, std::memory_order_relaxed);
    for (auto& s : stride_ring_) s.store(0ull, std::memory_order_relaxed);
    for (auto& s : reserve_history_) s.store(0, std::memory_order_relaxed);
    stride_ring_write_.store(0u, std::memory_order_relaxed);
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    last_fault_unit_.store(SIZE_MAX, std::memory_order_relaxed);
    last_prefetch_read_.store(UINT64_MAX, std::memory_order_relaxed);
    stride_streak_.store(0u, std::memory_order_relaxed);
    fault_active_.store(0u, std::memory_order_relaxed);
    gameplay_cold_active_.store(false, std::memory_order_relaxed);
    steady_rendering_.store(false, std::memory_order_relaxed);
    prefetch_enabled_.store(true, std::memory_order_release);
    prefetch_q_count_ = 0u;
    prefetch_epoch_.store(1ull, std::memory_order_release);
    {
        pthread_mutexattr_t mattr{};
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        pthread_mutex_init(&prefetch_mtx_, &mattr);
        pthread_mutexattr_destroy(&mattr);
        pthread_cond_init(&prefetch_cv_, nullptr);
    }
    scene_transition_reclaim_.store(0u, std::memory_order_relaxed);
    transition_start_sec_.store(0u, std::memory_order_relaxed);
    transition_reset_cursor_.store(0u, std::memory_order_relaxed);

    // Install SIGSEGV handler for touch-on-demand backing & re-warming
    g_active_memory.store(this, std::memory_order_release);
    struct sigaction sa {};
    sa.sa_sigaction = SigsegvHandler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = SA_SIGINFO;
    if (sigaction(SIGSEGV, &sa, &g_prev_sigsegv) != 0) {
        platform::Log("memory: sigaction(SIGSEGV) failed");
        Shutdown();
        return false;
    }
    sigaction(SIGBUS, &sa, &g_prev_sigbus);
#ifndef MARIACHII_PUBLIC_BUILD
    sigaction(SIGILL, &sa, &g_prev_sigill);
    sigaction(SIGFPE, &sa, &g_prev_sigfpe);
#endif
    g_sig_installed = true;

    // Optional bounded read cache. It uses flexible memory, never the shared Direct
    // Memory pool, and starts only if the packer's emergency reserve remains intact.
    size_t avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&avail);
    if (avail >= (96ull << 20) + SwapCache::kBytes) {
        swap_cache_ = new (std::nothrow) SwapCache;
        if (swap_cache_) {
            void* p = mmap(nullptr, SwapCache::kBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
            if (p == MAP_FAILED || !p) {
                delete swap_cache_;
                swap_cache_ = nullptr;
            } else {
                swap_cache_->data = static_cast<uint8_t*>(p);
            }
        }
    }

    // Launch zero-unit stock helper thread + background zstd-1 cold-unit packer thread
    launch_ns_ = platform::NowNs();
    stop_stock_.store(false, std::memory_order_relaxed);
    if (pthread_create(&stock_thread_, nullptr, StockWorkerEntry, this) == 0) {
        stock_thread_running_ = true;
    } else {
        platform::Log("memory: warning: failed to create stock helper thread (will use fallback)");
    }
    if (pthread_create(&pack_thread_, nullptr, PackWorkerEntry, this) == 0) {
        pack_thread_running_ = true;
    }

    if (pthread_create(&prefetch_thread_, nullptr, PrefetchEntry, this) == 0) {
        prefetch_thread_running_ = true;
    }

    // Give stock helper a brief moment to pre-populate the first chunk
    usleep(5000);

    initialized_ = true;
#ifndef MARIACHII_PUBLIC_BUILD
    const uint32_t init_ballast = HOT_PARAM(sim_dm_ballast_mib);
    if (init_ballast > 0u) {
        (void)SyncSimDmBallast(init_ballast);
    }
#endif
    platform::Log("memory: init OK | backing=%p (%zu GiB) | fastmem=%p (%zu GiB) | dm_view=%p (%zu GiB) | "
                  "staging=%p (%zu MiB) | zstd1_packer=%s",
                  backing_base_, kGuestDramSize >> 30, fastmem_base_, kFastmemSize >> 30,
                  dm_phys_view_base_, dm_phys_view_base_ ? kDmViewBytes >> 30 : 0,
                  staging_base_, kStockChunkUnits * kUnitSize >> 20, pack_thread_running_ ? "on" : "off");
    return true;
}

void GuestMemory::Shutdown() {
    stop_stock_.store(true, std::memory_order_release);
    pthread_mutex_lock(&prefetch_mtx_);
    pthread_cond_broadcast(&prefetch_cv_);
    pthread_mutex_unlock(&prefetch_mtx_);
    if (pack_thread_running_) {
        pthread_join(pack_thread_, nullptr);
        pack_thread_running_ = false;
    }
    if (stock_thread_running_) {
        pthread_join(stock_thread_, nullptr);
        stock_thread_running_ = false;
    }
    if (prefetch_thread_running_) {
        pthread_join(prefetch_thread_, nullptr);
        prefetch_thread_running_ = false;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    (void)SyncSimDmBallast(0u);
#endif

    if (initialized_) LogResidency();
    if (g_sig_installed) {
        sigaction(SIGSEGV, &g_prev_sigsegv, nullptr);
        sigaction(SIGBUS, &g_prev_sigbus, nullptr);
#ifndef MARIACHII_PUBLIC_BUILD
        sigaction(SIGILL, &g_prev_sigill, nullptr);
        sigaction(SIGFPE, &g_prev_sigfpe, nullptr);
#endif
        g_sig_installed = false;
    }
    g_active_memory.store(nullptr, std::memory_order_release);
    platform::RegisterGuestRangeReader(nullptr, nullptr);
    platform::RegisterGuestColdHint(nullptr, nullptr);
    platform::RegisterGuestPrefetchHint(nullptr, nullptr);
    platform::RegisterGuestGpuActiveHook(nullptr, nullptr);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestWarm, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestPoolFree, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::PackedDm, 0ull);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::FlexPack, 0ull);

    if (read_staging_ != nullptr) {
        sceKernelMunmap(read_staging_, kUnitSize);
        read_staging_ = nullptr;
    }
    if (compact_staging_ != nullptr) {
        sceKernelMunmap(compact_staging_, 2 * kUnitSize);
        compact_staging_ = nullptr;
    }
    if (pack_staging_ != nullptr) {
        sceKernelMunmap(pack_staging_, kUnitSize);
        pack_staging_ = nullptr;
    }
    if (swap_cache_) {
        munmap(swap_cache_->data, SwapCache::kBytes);
        delete swap_cache_;
        swap_cache_ = nullptr;
    }
    if (swap_fd_ >= 0) {
        close(swap_fd_);
        swap_fd_ = -1;
    }
    swap_preallocated_.store(false, std::memory_order_relaxed);
    swap_prealloc_blocks_.store(0u, std::memory_order_relaxed);
    std::memset(swap_block_used_, 0, sizeof(swap_block_used_));
    std::memset(swap_block_refcnt_, 0, sizeof(swap_block_refcnt_));
    last_swap_read_ns_.store(0u, std::memory_order_relaxed);
    if (staging_base_ != nullptr) {
        sceKernelMunmap(staging_base_, kStockChunkUnits * kUnitSize);
        staging_base_ = nullptr;
    }
    if (fastmem_base_ != nullptr) {
        sceKernelMunmap(fastmem_base_, kFastmemSize);
        fastmem_base_ = nullptr;
    }
    if (backing_base_ != nullptr) {
        sceKernelMunmap(backing_base_, kGuestDramSize);
        backing_base_ = nullptr;
    }
    if (dm_phys_view_base_ != nullptr) {
        sceKernelMunmap(dm_phys_view_base_, kDmViewBytes);
        dm_phys_view_base_ = nullptr;
    }

    if (unit_table_ != nullptr) {
        for (size_t i = 0; i < kTotalUnits; ++i) {
            const uint64_t w = unit_table_[i].load(std::memory_order_relaxed);
            const auto st = static_cast<UnitState>(w & kStateMask);
            if (st == UnitState::Warm || st == UnitState::Parked) {
                const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
                const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
                const uint32_t sub = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
                if (dm_blocks_ == nullptr || idx >= kMaxDmBlocks || dm_blocks_[idx].active == 0u ||
                    ((dm_blocks_[idx].released_mask >> sub) & 1u) != 0u) {
                    sceKernelReleaseDirectMemory(phys, kUnitSize);
                }
            }
        }
    }
    int64_t rem_phys = 0;
    while (PopStockUnit(&rem_phys)) {
        const size_t idx = static_cast<size_t>(rem_phys >> kDmBlockShift);
        const uint32_t sub = static_cast<uint32_t>((rem_phys >> kUnitShift) & (kDmBlockUnits - 1u));
        if (dm_blocks_ == nullptr || idx >= kMaxDmBlocks || dm_blocks_[idx].active == 0u ||
            ((dm_blocks_[idx].released_mask >> sub) & 1u) != 0u) {
            sceKernelReleaseDirectMemory(rem_phys, kUnitSize);
        }
    }
    scene_transition_reclaim_.store(0u, std::memory_order_relaxed);
    transition_start_sec_.store(0u, std::memory_order_relaxed);
    transition_reset_cursor_.store(0u, std::memory_order_relaxed);
    if (packed_slots_ != nullptr) {
        for (size_t i = 0; i < kMaxPackedSlots; ++i) {
            if (packed_slots_[i].size != kCleanRoMarker &&
                packed_slots_[i].data != nullptr && packed_slots_[i].slab_idx == kFlexSlabMalloc) {
                std::free(packed_slots_[i].data);
            }
            packed_slots_[i].data = nullptr;
            packed_slots_[i].slab_idx = kFlexSlabMalloc;
        }
        delete[] packed_slots_;
        packed_slots_ = nullptr;
    }
    const uint32_t ro_cnt = clean_ro_fd_count_.exchange(0u, std::memory_order_acq_rel);
    for (uint32_t i = 0; i < ro_cnt && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].dup_fd >= 0) close(clean_ro_fds_[i].dup_fd);
        clean_ro_fds_[i] = {};
    }
    delete[] clean_ro_fragments_;
    clean_ro_fragments_ = nullptr;
    if (clean_ro_ != nullptr) {
        munmap(clean_ro_, kTotalUnits * sizeof(CleanRoMeta));
        clean_ro_ = nullptr;
    }
    for (size_t i = 0; i < kUnitBitWords; ++i) clean_ro_bits_[i].store(0ull, std::memory_order_relaxed);
    packed_clean_ro_units_.store(0u, std::memory_order_relaxed);
    // Piecewise slabs own standalone kernel allocations, never pool subunits.
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        if (flex_slabs_[i].pool.Base() != nullptr) {
            munmap(flex_slabs_[i].pool.Base(), kFlexPackSlabBytes);
            if (flex_slabs_[i].dm_phys >= 0) {
                sceKernelReleaseDirectMemory(flex_slabs_[i].dm_phys, kFlexPackSlabBytes);
            } else if (flex_slabs_[i].dm_sub_count > 0u) {
                for (uint8_t k = 0; k < flex_slabs_[i].dm_sub_count; ++k) {
                    sceKernelReleaseDirectMemory(flex_slabs_[i].dm_sub_phys[k], kUnitSize);
                }
            }
            flex_slabs_[i] = {};
        }
    }
    flex_slab_count_ = 0;
    packed_dm_bytes_.store(0u, std::memory_order_relaxed);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::PackedDm, 0ull);
    if (dm_blocks_ != nullptr) {
        for (size_t i = 0; i < kMaxDmBlocks; ++i) {
            if (dm_blocks_[i].active != 0u) {
                dm_blocks_[i].view_mapped.store(0u, std::memory_order_relaxed);
                const uint32_t owned = ~dm_blocks_[i].released_mask;
                if (owned == 0xFFFFFFFFu) {
                    sceKernelReleaseDirectMemory(static_cast<int64_t>(i) << kDmBlockShift, kDmBlockSize);
                } else {
                    uint32_t m = owned;
                    while (m != 0u) {
                        const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                        uint32_t run = 1u;
                        while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                        const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                        m &= ~rmask;
                        sceKernelReleaseDirectMemory(
                            (static_cast<int64_t>(i) << kDmBlockShift) +
                                static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                            static_cast<size_t>(run) * kUnitSize);
                    }
                }
                dm_blocks_[i].active = 0u;
                dm_blocks_[i].free_mask = 0u;
                dm_blocks_[i].released_mask = 0u;
            }
        }
        std::memset(dm_has_free_bits_, 0, sizeof(dm_has_free_bits_));
        std::memset(dm_has_released_bits_, 0, sizeof(dm_has_released_bits_));
        delete[] dm_blocks_;
        dm_blocks_ = nullptr;
    }
    dm_released_subunits_.store(0u, std::memory_order_relaxed);
    delete[] dm_owner_unit_;
    dm_owner_unit_ = nullptr;
    delete[] pin_count_;
    pin_count_ = nullptr;
    delete[] history_;
    history_ = nullptr;
    delete[] park_sec_;
    park_sec_ = nullptr;
    delete[] unit_table_;
    unit_table_ = nullptr;
    initialized_ = false;
}

uint64_t GuestMemory::LockUnit(size_t unit_index) {
    auto& slot = unit_table_[unit_index];
    uint32_t spins = 0u;
    for (;;) {
        uint64_t w = slot.load(std::memory_order_relaxed);
        if ((w & kBusyBit) == 0 &&
            slot.compare_exchange_weak(w, w | kBusyBit, std::memory_order_acquire,
                                       std::memory_order_relaxed)) {
            return w;
        }
        if (++spins < 256u) {
            _mm_pause();
        } else {
            // Async-signal-safe yield prevents SCHED_FIFO spinlock deadlock on PS5.
            platform::ScopedSignalSafeStallNote stall_note(platform::StallWaitKind::UnitLockSpin, unit_index);
            const struct timespec ts { 0, 50000 };
            nanosleep(&ts, nullptr);
            spins = 0u;
        }
    }
}

bool GuestMemory::TryLockUnit(size_t unit_index, uint64_t& word) {
    auto& slot = unit_table_[unit_index];
    word = slot.load(std::memory_order_relaxed);
    return !(word & kBusyBit) && slot.compare_exchange_strong(
        word, word | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
}

void GuestMemory::UnlockUnit(size_t unit_index, uint64_t new_word) {
    unit_table_[unit_index].store(new_word & ~(kBusyBit | kSnapshotBit), std::memory_order_release);
}

size_t GuestMemory::PopStockRun(size_t limit, int64_t& first_phys) {
    uint64_t head = stock_head_.load(std::memory_order_relaxed);
    size_t n = 0;
    int64_t start = 0;
    for (; n < limit; ++n) {
        const StockSlot& slot = stock_ring_[(head + n) & (kStockCapacity - 1)];
        if (slot.seq.load(std::memory_order_acquire) != head + n + 1) break;
        const int64_t phys = slot.phys.load(std::memory_order_relaxed);
        if (n == 0) {
            if (phys < 0 || static_cast<uint64_t>(phys) >= kDmViewBytes ||
                (phys & (kUnitSize - 1))) return 0;
            start = phys;
            limit = std::min(limit, kDmBlockUnits - ((phys >> kUnitShift) & (kDmBlockUnits - 1)));
        } else if (phys != start + static_cast<int64_t>(n * kUnitSize)) {
            break;
        }
    }
    // A competing consumer may already have recycled any of the observed slots.
    // Only an unchanged monotonic head validates the observed sequence numbers.
    if (n < 2 || !stock_head_.compare_exchange_strong(head, head + n, std::memory_order_relaxed)) return 0;
    for (size_t i = 0; i < n; ++i)
        stock_ring_[(head + i) & (kStockCapacity - 1)].seq.store(head + i + kStockCapacity,
                                                                std::memory_order_release);
    first_phys = start;
    return n;
}

bool GuestMemory::PopStockUnit(int64_t* out_phys) {
    uint64_t head = stock_head_.load(std::memory_order_relaxed);
    for (;;) {
        StockSlot& slot = stock_ring_[head & (kStockCapacity - 1)];
        const uint64_t seq = slot.seq.load(std::memory_order_acquire);
        const int64_t diff = static_cast<int64_t>(seq) - static_cast<int64_t>(head + 1);
        if (diff == 0) {
            if (stock_head_.compare_exchange_weak(head, head + 1, std::memory_order_relaxed)) {
                *out_phys = slot.phys.load(std::memory_order_relaxed);
                slot.seq.store(head + kStockCapacity, std::memory_order_release);
                return true;
            }
        } else if (diff < 0) {
            return false; // empty
        } else {
            head = stock_head_.load(std::memory_order_relaxed);
        }
    }
}

void* GuestMemory::StockWorkerEntry(void* arg) {
    scePthreadSetaffinity(pthread_self(), 1ull << 12); // Isolated CPU 12 (off Guest Cores 0-5 CPUs 0..11; yields to gpu_thread prio 384)
    scePthreadSetprio(pthread_self(), 650);
    platform::StallWatchdog::SetCurrentThreadName("guest-stock");
    static_cast<GuestMemory*>(arg)->StockWorkerLoop();
    return nullptr;
}

size_t GuestMemory::AllocPhys64KBatch(int64_t* out_phys, size_t max_count, bool allow_64k_fallback,
                                      int32_t* out_last_rc) {
    if (max_count == 0 || dm_blocks_ == nullptr) return 0;
    size_t got = 0;

    // Fast path: reuse cached 64 KiB sub-units inside existing 2 MiB DmBlocks (zero kernel syscalls!).
    // Scanning high-to-low prefers upper physical blocks (>= kGpuDmReserve) so any lower blocks drain first.
    if (dm_free_subunits_.load(std::memory_order_relaxed) != 0u) {
        LockDmBlocks();
        for (int w = static_cast<int>(kMaxDmBlocks / 64) - 1; w >= 0 && got < max_count; --w) {
            uint64_t bits = dm_has_free_bits_[w];
            while (bits != 0 && got < max_count) {
                const uint32_t b = 63u - static_cast<uint32_t>(__builtin_clzll(bits));
                const size_t idx = static_cast<size_t>(w) * 64u + b;
                uint32_t fm = dm_blocks_[idx].free_mask;
                while (fm != 0 && got < max_count) {
                    const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(fm));
                    fm &= fm - 1u;
                    out_phys[got++] = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                      (static_cast<int64_t>(sub) << kUnitShift);
                }
                dm_blocks_[idx].free_mask = fm;
                if (fm == 0u) {
                    dm_has_free_bits_[w] &= ~(1ull << b);
                }
                bits &= ~(1ull << b);
            }
        }
        if (got > 0) {
            dm_free_subunits_.fetch_sub(static_cast<uint32_t>(got), std::memory_order_relaxed);
        }
        UnlockDmBlocks();
        if (got > 0) {
            if (out_last_rc) *out_last_rc = 0;
            return got;
        }
    }

    // A released range temporarily disappears from released_mask during kernel
    // reacquisition. A competing 64 KiB fallback must not acquire one of those holes
    // without restoring its physical view. Cached subunits above remain concurrent.
    if (dm_refill_busy_.test_and_set(std::memory_order_acquire)) {
        if (out_last_rc) *out_last_rc = EAGAIN;
        return 0;
    }
    struct RefillGuard {
        std::atomic_flag& busy;
        ~RefillGuard() { busy.clear(std::memory_order_release); }
    } refill{dm_refill_busy_};
    auto remap = [&](size_t idx, int64_t start, size_t bytes, uint32_t mask) {
        void* va = dm_phys_view_base_ + static_cast<size_t>(start);
        if (sceKernelMapDirectMemory(&va, bytes, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                     PS5_KERNEL_MAP_FIXED, start, kUnitSize) != 0) {
            dm_blocks_[idx].missing_views.fetch_or(mask, std::memory_order_relaxed);
            residency_.partial_remap_failures.fetch_add(1, std::memory_order_relaxed);
        } else {
            dm_blocks_[idx].missing_views.fetch_and(~mask, std::memory_order_relaxed);
        }
    };

    // Second path: reclaim previously released 64 KiB sub-units inside anchored DmBlocks before
    // consuming clean 2 MiB contiguous extents that RADV / TextureCache need for >= 2 MiB BOs.
    // Fault-path fallbacks cap attempts to 2 blocks so dm_refill_busy_ is never held for 20-38 ms.
    if (dm_released_subunits_.load(std::memory_order_relaxed) != 0u) {
        const uint32_t max_reclaim_attempts = allow_64k_fallback ? 2u : 8u;
        for (uint32_t attempt = 0u; attempt < max_reclaim_attempts && got == 0u; ++attempt) {
            size_t r_idx = kMaxDmBlocks;
            uint32_t rel_all = 0u;
            bool view_active = false;
            LockDmBlocks();
            for (int w = static_cast<int>(kMaxDmBlocks / 64) - 1; w >= 0; --w) {
                uint64_t rbits = dm_has_released_bits_[w];
                if (rbits == 0ull) continue;
                const uint32_t b = 63u - static_cast<uint32_t>(__builtin_clzll(rbits));
                const size_t idx = static_cast<size_t>(w) * 64u + b;
                dm_has_released_bits_[w] &= ~(1ull << b);
                const uint32_t rel = (dm_blocks_[idx].active != 0u) ? dm_blocks_[idx].released_mask : 0u;
                if (rel == 0u) {
                    continue;
                }
                rel_all = rel;
                dm_blocks_[idx].released_mask = 0u;
                dm_released_subunits_.fetch_sub(
                    static_cast<uint32_t>(__builtin_popcount(rel_all)), std::memory_order_relaxed);
                view_active = (dm_blocks_[idx].view_mapped.load(std::memory_order_relaxed) != 0u);
                r_idx = idx;
                break;
            }
            UnlockDmBlocks();
            if (r_idx >= kMaxDmBlocks) break;

            uint32_t reclaimed_mask = 0u;
            uint32_t m = rel_all;
            while (m != 0u) {
                const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                uint32_t run = 1u;
                while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                m &= ~rmask;

                const int64_t run_phys = (static_cast<int64_t>(r_idx) << kDmBlockShift) +
                                         static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize);
                const size_t run_bytes = static_cast<size_t>(run) * kUnitSize;
                int64_t got_phys = -1;
                if (sceKernelAllocateDirectMemory(run_phys, run_phys + static_cast<int64_t>(run_bytes),
                                                  run_bytes, kUnitSize, PS5_KERNEL_DIRECT_TYPE_CPU, &got_phys) == 0 &&
                    got_phys == run_phys) {
                    if (view_active && dm_phys_view_base_ != nullptr) {
                        remap(r_idx, run_phys, run_bytes, rmask);
                    }
                    reclaimed_mask |= rmask;
                } else {
                    for (uint32_t k = 0u; k < run; ++k) {
                        const int64_t p1 = run_phys + static_cast<int64_t>(k) * static_cast<int64_t>(kUnitSize);
                        int64_t gp1 = -1;
                        if (sceKernelAllocateDirectMemory(p1, p1 + static_cast<int64_t>(kUnitSize),
                                                          kUnitSize, kUnitSize, PS5_KERNEL_DIRECT_TYPE_CPU, &gp1) == 0 &&
                            gp1 == p1) {
                            if (view_active && dm_phys_view_base_ != nullptr) {
                                remap(r_idx, p1, kUnitSize, 1u << (s0 + k));
                            }
                            reclaimed_mask |= (1u << (s0 + k));
                        }
                    }
                }
            }

            uint32_t taken_mask = 0u;
            uint32_t rem_reclaimed = reclaimed_mask;
            while (rem_reclaimed != 0u && got < max_count) {
                const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(rem_reclaimed));
                rem_reclaimed &= rem_reclaimed - 1u;
                taken_mask |= (1u << sub);
                out_phys[got++] = (static_cast<int64_t>(r_idx) << kDmBlockShift) +
                                  (static_cast<int64_t>(sub) << kUnitShift);
            }
            const uint32_t leftover_free = reclaimed_mask & ~taken_mask;
            const uint32_t still_released = rel_all & ~reclaimed_mask;
            bool unmap_retired_view = false;
            LockDmBlocks();
            if (still_released != 0u) {
                dm_blocks_[r_idx].released_mask |= still_released;
                dm_released_subunits_.fetch_add(
                    static_cast<uint32_t>(__builtin_popcount(still_released)), std::memory_order_relaxed);
            }
            if (leftover_free != 0u) {
                dm_blocks_[r_idx].free_mask |= leftover_free;
                dm_has_free_bits_[r_idx >> 6] |= (1ull << (r_idx & 63u));
                dm_free_subunits_.fetch_add(
                    static_cast<uint32_t>(__builtin_popcount(leftover_free)), std::memory_order_relaxed);
            }
            if (taken_mask == 0u && dm_blocks_[r_idx].free_mask == 0u &&
                dm_blocks_[r_idx].released_mask == 0xFFFFFFFFu) {
                unmap_retired_view = (dm_blocks_[r_idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                dm_blocks_[r_idx].active = 0u;
                dm_blocks_[r_idx].released_mask = 0u;
                dm_has_released_bits_[r_idx >> 6] &= ~(1ull << (r_idx & 63u));
                dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                if (r_idx < (5632u / 2u)) {
                    dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                }
                dm_released_subunits_.fetch_sub(kDmBlockUnits, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            if (unmap_retired_view && dm_phys_view_base_ != nullptr) {
                void* vva = dm_phys_view_base_ + (r_idx << kDmBlockShift);
                sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            if (got > 0u) {
                SyncMemoryAccount();
                if (out_last_rc) *out_last_rc = 0;
                return got;
            }
        }
    }

    // Slow path: allocate one clean 2 MiB-aligned contiguous block from Direct Memory (preferring >= 5.5 GiB
    // so the lower 5.5 GiB stays 100% contiguous for RADV Vulkan, TextureCache slabs, RTs, and ps5_heap_malloc).
    const int64_t dm_size = sceKernelGetDirectMemorySize();
    constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
    int64_t phys = 0;
    int32_t rc = (dm_size > kGpuDmReserve)
                     ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kDmBlockSize, kDmBlockSize,
                                                     PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                     : -1;
    if (rc != 0) {
        rc = sceKernelAllocateDirectMemory(0, dm_size, kDmBlockSize, kDmBlockSize,
                                           PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
    }
    if (rc == 0) {
        const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
        const size_t take = (max_count < kDmBlockUnits) ? max_count : kDmBlockUnits;
        for (size_t k = 0; k < take; ++k) {
            out_phys[k] = phys + static_cast<int64_t>(k) * static_cast<int64_t>(kUnitSize);
        }
        if (idx < kMaxDmBlocks) {
            bool view_ok = false;
            if (dm_phys_view_base_ != nullptr) {
                void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                int32_t vrc = sceKernelMapDirectMemory(
                    &vva, kDmBlockSize,
                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                    PS5_KERNEL_MAP_FIXED, phys, kDmBlockSize);
                if (vrc != 0) {
                    vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                    vrc = sceKernelMapDirectMemory(
                        &vva, kDmBlockSize,
                        PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                        PS5_KERNEL_MAP_FIXED, phys, kUnitSize);
                }
                view_ok = (vrc == 0);
            }
            const uint32_t rem_mask = (take >= kDmBlockUnits) ? 0u : (~((1u << take) - 1u));
            LockDmBlocks();
            dm_blocks_[idx].active = 1u;
            dm_blocks_[idx].missing_views.store(0, std::memory_order_relaxed);
            dm_blocks_[idx].view_mapped.store(view_ok ? 1u : 0u, std::memory_order_release);
            dm_blocks_[idx].free_mask = rem_mask;
            dm_blocks_[idx].released_mask = 0u;
            dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
            if (rem_mask != 0u) {
                dm_has_free_bits_[idx >> 6] |= (1ull << (idx & 63u));
                dm_free_subunits_.fetch_add(static_cast<uint32_t>(kDmBlockUnits - take), std::memory_order_relaxed);
            }
            dm_blocks_live_.fetch_add(1u, std::memory_order_relaxed);
            if (idx < static_cast<size_t>(kGpuDmReserve >> kDmBlockShift)) {
                dm_lower_blocks_live_.fetch_add(1u, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            SyncMemoryAccount();
        } else {
            standalone_units_.fetch_add(static_cast<uint32_t>(take), std::memory_order_relaxed);
            if (take < kDmBlockUnits)
                sceKernelReleaseDirectMemory(phys + static_cast<int64_t>(take) * static_cast<int64_t>(kUnitSize),
                                             (kDmBlockUnits - take) * kUnitSize);
        }
        if (out_last_rc) *out_last_rc = 0;
        return take;
    }

    if (allow_64k_fallback) {
        int32_t rc64 = (dm_size > kGpuDmReserve)
                           ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kUnitSize, kUnitSize,
                                                           PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                           : -1;
        if (rc64 != 0) {
            rc64 = sceKernelAllocateDirectMemory(0, dm_size, kUnitSize, kUnitSize,
                                                 PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
        }
        if (rc64 == 0) {
            const size_t idx64 = static_cast<size_t>(phys >> kDmBlockShift);
            const uint32_t sub64 = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
            const uint32_t bit64 = 1u << sub64;
            bool remap_view64 = false;
            LockDmBlocks();
            if (dm_blocks_ != nullptr && idx64 < kMaxDmBlocks && dm_blocks_[idx64].active != 0u &&
                (dm_blocks_[idx64].released_mask & bit64) != 0u) {
                dm_blocks_[idx64].released_mask &= ~bit64;
                if (dm_blocks_[idx64].released_mask == 0u) {
                    dm_has_released_bits_[idx64 >> 6] &= ~(1ull << (idx64 & 63u));
                }
                dm_released_subunits_.fetch_sub(1u, std::memory_order_relaxed);
                remap_view64 = (dm_blocks_[idx64].view_mapped.load(std::memory_order_relaxed) != 0u);
            } else {
                standalone_units_.fetch_add(1, std::memory_order_relaxed);
            }
            UnlockDmBlocks();
            if (remap_view64 && dm_phys_view_base_ != nullptr) {
                remap(idx64, phys, kUnitSize, bit64);
            }
            out_phys[0] = phys;
            if (out_last_rc) *out_last_rc = 0;
            return 1;
        }
        rc = rc64;
    }
    if (out_last_rc) *out_last_rc = rc;
    return 0;
}

void GuestMemory::FreePhys64K(int64_t phys) {
    const size_t idx = static_cast<size_t>(phys >> kDmBlockShift);
    const uint32_t sub = static_cast<uint32_t>((phys >> kUnitShift) & (kDmBlockUnits - 1u));
    bool release_block = false;
    bool release_2m_view = false;
    bool release_64k = false;
    uint32_t to_release_mask = 0u;
    LockDmBlocks();
    if (dm_blocks_ != nullptr && idx < kMaxDmBlocks && dm_blocks_[idx].active != 0u) {
        const uint32_t bit = 1u << sub;
        if ((dm_blocks_[idx].released_mask & bit) != 0u) {
            release_64k = true;
        } else {
            if (dm_owner_unit_ != nullptr) {
                dm_owner_unit_[idx * kDmBlockUnits + sub].store(kDmOwnerNone, std::memory_order_relaxed);
            }
            if ((dm_blocks_[idx].free_mask & bit) == 0u) {
                const uint32_t prev_fm = dm_blocks_[idx].free_mask;
                const uint32_t nfm = prev_fm | bit;
                const uint32_t rel = dm_blocks_[idx].released_mask;
                if ((nfm | rel) == 0xFFFFFFFFu) {
                    release_2m_view = (dm_blocks_[idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                    dm_blocks_[idx].active = 0u;
                    dm_blocks_[idx].free_mask = 0u;
                    dm_blocks_[idx].released_mask = 0u;
                    dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                    if (idx < (5632u / 2u)) {
                        dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                    }
                    const uint32_t prev_cnt = static_cast<uint32_t>(__builtin_popcount(prev_fm));
                    if (prev_cnt > 0u) {
                        dm_free_subunits_.fetch_sub(prev_cnt, std::memory_order_relaxed);
                    }
                    const uint32_t rel_cnt = static_cast<uint32_t>(__builtin_popcount(rel));
                    if (rel_cnt > 0u) {
                        dm_released_subunits_.fetch_sub(rel_cnt, std::memory_order_relaxed);
                    }
                    to_release_mask = nfm;
                    release_block = true;
                } else {
                    dm_blocks_[idx].free_mask = nfm;
                    dm_has_free_bits_[idx >> 6] |= (1ull << (idx & 63u));
                    dm_free_subunits_.fetch_add(1u, std::memory_order_relaxed);
                }
            }
        }
    } else {
        release_64k = true;
    }
    UnlockDmBlocks();
    if (release_block) {
        if (release_2m_view && dm_phys_view_base_ != nullptr) {
            void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
            sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
        }
        if (to_release_mask == 0xFFFFFFFFu) {
            sceKernelReleaseDirectMemory(static_cast<int64_t>(idx) << kDmBlockShift, kDmBlockSize);
        } else {
            uint32_t m = to_release_mask;
            while (m != 0u) {
                const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                uint32_t run = 1u;
                while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                m &= ~rmask;
                sceKernelReleaseDirectMemory(
                    (static_cast<int64_t>(idx) << kDmBlockShift) +
                        static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                    static_cast<size_t>(run) * kUnitSize);
            }
        }
        SyncMemoryAccount();
    } else if (release_64k) {
        standalone_units_.fetch_sub(1, std::memory_order_relaxed);
        sceKernelReleaseDirectMemory(phys, kUnitSize);
    }
}

size_t GuestMemory::ReleaseTrappedDmSubunits(size_t max_subunits, size_t keep_pool_subunits) {
    if (dm_blocks_ == nullptr || max_subunits == 0u) return 0u;
    size_t released_subs = 0u;
    static constexpr uint32_t kMinTierFree[2] = {4u, 1u};
    for (uint32_t tier = 0u; tier < 2u && released_subs < max_subunits &&
                             !stop_stock_.load(std::memory_order_acquire); ++tier) {
        const uint32_t min_fc = kMinTierFree[tier];
        for (size_t w = 0; w < kMaxDmBlocks / 64 && released_subs < max_subunits &&
                           !stop_stock_.load(std::memory_order_acquire); ++w) {
            if (dm_free_subunits_.load(std::memory_order_relaxed) <= keep_pool_subunits) {
                if (released_subs > 0u) SyncMemoryAccount();
                return released_subs;
            }
            LockDmBlocks();
            uint64_t bits = dm_has_free_bits_[w];
            UnlockDmBlocks();
            while (bits != 0u && released_subs < max_subunits &&
                   !stop_stock_.load(std::memory_order_acquire)) {
                if (dm_free_subunits_.load(std::memory_order_relaxed) <= keep_pool_subunits) {
                    if (released_subs > 0u) SyncMemoryAccount();
                    return released_subs;
                }
                const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
                bits &= bits - 1ull;
                const size_t idx = w * 64u + b;
                uint32_t take_mask = 0u;
                bool view_active = false;
                bool retired_whole = false;
                LockDmBlocks();
                const uint32_t cur_pool = dm_free_subunits_.load(std::memory_order_relaxed);
                if (cur_pool > keep_pool_subunits && dm_blocks_[idx].active != 0u) {
                    const uint32_t fm = dm_blocks_[idx].free_mask;
                    const uint32_t fc = static_cast<uint32_t>(__builtin_popcount(fm));
                    if (fc >= min_fc) {
                        take_mask = fm;
                        const uint32_t rel = dm_blocks_[idx].released_mask;
                        if ((fm | rel) == 0xFFFFFFFFu) {
                            view_active = (dm_blocks_[idx].view_mapped.exchange(0u, std::memory_order_acq_rel) != 0u);
                            dm_blocks_[idx].active = 0u;
                            dm_blocks_[idx].free_mask = 0u;
                            dm_blocks_[idx].released_mask = 0u;
                            dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_has_released_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                            if (idx < (5632u / 2u)) {
                                dm_lower_blocks_live_.fetch_sub(1u, std::memory_order_relaxed);
                            }
                            dm_free_subunits_.fetch_sub(fc, std::memory_order_relaxed);
                            const uint32_t rel_cnt = static_cast<uint32_t>(__builtin_popcount(rel));
                            if (rel_cnt > 0u) {
                                dm_released_subunits_.fetch_sub(rel_cnt, std::memory_order_relaxed);
                            }
                            retired_whole = true;
                        } else {
                            view_active = (dm_blocks_[idx].view_mapped.load(std::memory_order_relaxed) != 0u);
                            dm_blocks_[idx].free_mask = 0u;
                            dm_blocks_[idx].released_mask = rel | fm;
                            dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                            dm_free_subunits_.fetch_sub(fc, std::memory_order_relaxed);
                            dm_released_subunits_.fetch_add(fc, std::memory_order_relaxed);
                        }
                        residency_.released.fetch_add(fc, std::memory_order_relaxed);
                        released_subs += fc;
                    }
                }
                UnlockDmBlocks();
                if (take_mask == 0u) continue;
                if (retired_whole && view_active && dm_phys_view_base_ != nullptr) {
                    void* vva = dm_phys_view_base_ + (idx << kDmBlockShift);
                    sceKernelReserveVirtualRange(&vva, kDmBlockSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                }
                uint32_t m = take_mask;
                while (m != 0u) {
                    const uint32_t s0 = static_cast<uint32_t>(__builtin_ctz(m));
                    uint32_t run = 1u;
                    while (s0 + run < kDmBlockUnits && ((m >> (s0 + run)) & 1u) != 0u) ++run;
                    const uint32_t rmask = (run >= 32u) ? 0xFFFFFFFFu : (((1u << run) - 1u) << s0);
                    m &= ~rmask;
                    if (!retired_whole && view_active && dm_phys_view_base_ != nullptr) {
                        void* vva = dm_phys_view_base_ + (idx << kDmBlockShift) + static_cast<size_t>(s0) * kUnitSize;
                        sceKernelReserveVirtualRange(&vva, static_cast<size_t>(run) * kUnitSize,
                                                     PS5_KERNEL_MAP_FIXED, kUnitSize);
                    }
                    sceKernelReleaseDirectMemory(
                        (static_cast<int64_t>(idx) << kDmBlockShift) +
                            static_cast<int64_t>(s0) * static_cast<int64_t>(kUnitSize),
                        static_cast<size_t>(run) * kUnitSize);
                }
                if (!retired_whole) {
                    LockDmBlocks();
                    if (dm_blocks_[idx].active != 0u && dm_blocks_[idx].released_mask != 0u) {
                        dm_has_released_bits_[idx >> 6] |= (1ull << (idx & 63u));
                    }
                    UnlockDmBlocks();
                }
            }
        }
    }
    if (released_subs > 0u) SyncMemoryAccount();
    return released_subs;
}

// Resolve the expensive reverse-owner and lazy-range hints once per compaction
// pass, outside the spinlock shared with guest faults. Stale ranks are harmless:
// only free_mask under the lock can convey ownership of a destination.
void GuestMemory::RankDenseDestinations() {
    auto& plan = compact_plan_;
    std::memset(plan.head, 0, sizeof(plan.head));
    std::memset(plan.used, 0, sizeof(plan.used));
    LazyRangeSnap range{};
    for (size_t w = 0; w < kMaxDmBlocks / 64; ++w) {
        uint32_t masks[64];
        LockDmBlocks();
        const uint64_t bits = dm_has_free_bits_[w];
        for (uint64_t left = bits; left; left &= left - 1) {
            const unsigned bit = __builtin_ctzll(left);
            const auto& blk = dm_blocks_[64 * w + bit];
            masks[bit] = blk.free_mask | blk.released_mask;
        }
        UnlockDmBlocks();
        for (uint64_t left = bits; left; left &= left - 1) {
            const unsigned bit = __builtin_ctzll(left);
            const size_t idx = 64 * w + bit;
            bool anchored = false;
            for (uint32_t live = ~masks[bit]; live; live &= live - 1) {
                const uint32_t u = dm_owner_unit_[idx * kDmBlockUnits + __builtin_ctz(live)]
                                       .load(std::memory_order_relaxed);
                if (u >= kTotalUnits || IsUnitPinned(u) || park_sec_[u] == UINT32_MAX ||
                    ((u < range.first_unit || u - range.first_unit >= range.count) &&
                     !FindLazyRangeForUnit(u, &range))) {
                    anchored = true;
                    break;
                }
            }
            // Upper physical memory first, then pinned blocks and the tightest fit.
            const unsigned group = (idx < CompactPlan::kUpper ? 2u : 0u) + !anchored;
            auto& head = plan.head[group][__builtin_popcount(masks[bit])];
            plan.next[idx] = head;
            head = static_cast<uint16_t>(idx + 1u);
        }
    }
    plan.built = true;
}

bool GuestMemory::AllocDenseSubunit(int64_t* out_phys, size_t exclude_idx, uint32_t src_free_bits) {
    auto& plan = compact_plan_;
    if (!plan.built) RankDenseDestinations();
    for (unsigned group = 0; group < 4u; ++group) {
        const bool escape_low = exclude_idx < CompactPlan::kUpper && group < 2u;
        const bool anchored = (group & 1u) == 0u;
        for (unsigned count = 1; count <= kDmBlockUnits; ++count) {
            auto* link = &plan.head[group][count];
            while (*link) {
                const size_t idx = *link - 1u;
                if (idx == exclude_idx) {
                    *link = plan.next[idx];
                    continue;
                }
                LockDmBlocks();
                auto& dst = dm_blocks_[idx];
                const uint32_t fm = dst.free_mask;
                if (!dst.active || !fm) {
                    UnlockDmBlocks();
                    *link = plan.next[idx];
                    continue;
                }
                const uint32_t holes = __builtin_popcount(fm | dst.released_mask);
                if (!escape_low && !anchored &&
                    (holes > src_free_bits || (holes == src_free_bits && idx < exclude_idx))) {
                    UnlockDmBlocks();
                    link = &plan.next[idx];
                    continue;
                }
                const unsigned sub = __builtin_ctz(fm);
                dst.free_mask = fm & (fm - 1u);
                if (!dst.free_mask) {
                    dm_has_free_bits_[idx >> 6] &= ~(1ull << (idx & 63u));
                    *link = plan.next[idx];
                }
                dm_free_subunits_.fetch_sub(1u, std::memory_order_relaxed);
                UnlockDmBlocks();
                plan.used[idx >> 6] |= 1ull << (idx & 63u);
                *out_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                            (static_cast<int64_t>(sub) << kUnitShift);
                return true;
            }
        }
    }
    return false;
}

size_t GuestMemory::CompactNearlyEmptyDmBlocks(uint32_t max_blocks, bool urgent, bool critical) {
    if (dm_blocks_ == nullptr || dm_owner_unit_ == nullptr ||
        compact_staging_ == nullptr || max_blocks == 0u) {
        return 0u;
    }
    // Step down all the way to 1 free sub-unit during scene transitions or heavy pool bloat
    // (e.g. 3,600+ DmBlocks holding 1..3 free sub-units each = 600-700 MiB trapped Direct Memory!),
    // scanning sparsest blocks first (>=12 free -> 4..11 free -> 1..3 free) to minimize copies.
    const uint32_t free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
    if (free_subs < kDmBlockUnits) {
        return 0u;
    }
    // The transition owner may also request compaction. Never wait for it or share
    // a staging mapping with the packer while compressing a different unit.
    if (compact_busy_.test_and_set(std::memory_order_acquire)) return 0;
    struct Finish {
        GuestMemory* owner;
        uint64_t started;
        ~Finish() {
            owner->residency_.compact_ns.fetch_add(platform::NowNs() - started, std::memory_order_relaxed);
            owner->compact_busy_.clear(std::memory_order_release);
        }
    } finish{this, platform::NowNs()};
    const bool transition = (scene_transition_reclaim_.load(std::memory_order_relaxed) != 0u);
    const uint64_t comp_now_ns = platform::NowNs();
    const uint32_t comp_now_sec = static_cast<uint32_t>(
        (comp_now_ns > launch_ns_ ? (comp_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    const uint32_t min_free_bits =
        ((transition && free_subs >= kDmBlockUnits) || (critical && free_subs >= 512u) ||
         (urgent && free_subs >= 2048u) || (free_subs >= 6144u)) ? 1u
        : ((critical && free_subs >= 256u) ? 4u
        : ((urgent && free_subs >= 1024u) ? 4u
        : ((urgent || free_subs >= 3072u) ? 8u : 16u)));
    compact_plan_.built = false;
    size_t released = 0u;

    static constexpr uint32_t kTierBounds[3][2] = {
        {12u, kDmBlockUnits - 1u},
        {4u, 11u},
        {1u, 3u},
    };
    for (uint32_t tier = 0u; tier < 3u && released < max_blocks &&
                             !stop_stock_.load(std::memory_order_acquire); ++tier) {
        const uint32_t tier_hi = kTierBounds[tier][1];
        if (min_free_bits > tier_hi) continue;
        const uint32_t tier_lo = (min_free_bits > kTierBounds[tier][0]) ? min_free_bits : kTierBounds[tier][0];

    // Scan low-to-high physical address so lower DmBlocks closest to GPU Direct Memory drain first.
    for (size_t w = 0; w < kMaxDmBlocks / 64 && released < max_blocks &&
                       !stop_stock_.load(std::memory_order_acquire); ++w) {
        uint64_t bits = 0u;
        LockDmBlocks();
        // A kernel release may leave zero locally free units and just one
        // relocatable page. Evacuate that page without reclaiming OS-owned holes.
        bits = dm_has_free_bits_[w] | dm_has_released_bits_[w];
        UnlockDmBlocks();
        while (bits != 0u && released < max_blocks && !stop_stock_.load(std::memory_order_acquire)) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(bits));
            bits &= bits - 1ull;
            if (compact_plan_.built && (compact_plan_.used[w] & (1ull << b))) continue;
            const size_t idx = w * 64u + b;

            uint32_t fm = 0u;
            uint32_t rel = 0u;
            uint8_t active = 0u;
            LockDmBlocks();
            active = dm_blocks_[idx].active;
            fm = dm_blocks_[idx].free_mask;
            rel = dm_blocks_[idx].released_mask;
            UnlockDmBlocks();
            if (active == 0u) continue;
            const uint32_t nonlive_mask = fm | rel;
            const uint32_t free_cnt = static_cast<uint32_t>(__builtin_popcount(nonlive_mask));
            if (free_cnt < tier_lo || free_cnt > tier_hi || free_cnt >= kDmBlockUnits) continue;

            // Pre-verify every remaining live sub-unit in this 2 MiB block is a relocatable,
            // non-pinned lazy unit before doing any copy work.
            uint32_t live_subs[kDmBlockUnits]{};
            uint32_t live_units[kDmBlockUnits]{};
            uint32_t live_cnt = 0u;
            bool block_relocatable = true;
            uint32_t live_mask = ~nonlive_mask;
            while (live_mask != 0u) {
                const uint32_t sub = static_cast<uint32_t>(__builtin_ctz(live_mask));
                live_mask &= live_mask - 1u;
                const uint32_t u = dm_owner_unit_[idx * kDmBlockUnits + sub].load(std::memory_order_relaxed);
                if (u == kDmOwnerNone || !FindLazyRangeForUnit(u, nullptr) || IsUnitPinned(u) ||
                    park_sec_[u] == UINT32_MAX) {
                    block_relocatable = false;
                    break;
                }
                const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
                if ((wp & kBusyBit) != 0ull) {
                    block_relocatable = false;
                    break;
                }
                const auto st = static_cast<UnitState>(wp & kStateMask);
                const int64_t exp_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                         (static_cast<int64_t>(sub) << kUnitShift);
                const int64_t cur_phys = static_cast<int64_t>(wp >> kPhysShift) << kUnitShift;
                const bool allow_warm = urgent;
                const bool protected_hot = !critical && history_ != nullptr &&
                                           history_[u].no_swap_until.load(std::memory_order_relaxed) > comp_now_sec;
                if (protected_hot ||
                    (st != UnitState::Parked && !(allow_warm && st == UnitState::Warm)) || cur_phys != exp_phys) {
                    block_relocatable = false;
                    break;
                }
                live_subs[live_cnt] = sub;
                live_units[live_cnt] = u;
                ++live_cnt;
            }
            if (!block_relocatable || live_cnt == 0u) continue;
            const uint32_t cur_free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
            const uint32_t self_fm_cnt = static_cast<uint32_t>(__builtin_popcount(fm));
            if (cur_free_subs < self_fm_cnt + live_cnt) {
                if (cur_free_subs < kDmBlockUnits) return released;
                continue;
            }

            bool all_moved = true;
            for (uint32_t k = 0; k < live_cnt && !stop_stock_.load(std::memory_order_acquire); ++k) {
                const uint32_t sub = live_subs[k];
                const size_t u = live_units[k];
                const int64_t old_phys = (static_cast<int64_t>(idx) << kDmBlockShift) +
                                         (static_cast<int64_t>(sub) << kUnitShift);
                int64_t new_phys = -1;
                if (!AllocDenseSubunit(&new_phys, idx, free_cnt)) {
                    all_moved = false;
                    break;
                }

                // Fast peek to choose lock order: Parked needs only LockUnit; Warm needs park_io_mtx_ first.
                const uint64_t peek_w = unit_table_[u].load(std::memory_order_acquire);
                const auto peek_st = static_cast<UnitState>(peek_w & kStateMask);
                bool need_io_mtx = (peek_st == UnitState::Warm);
                if (need_io_mtx) {
                    pthread_mutex_lock(&park_io_mtx_);
                    packer_parking_.store(1u, std::memory_order_seq_cst);
                    if (host_io_active_.load(std::memory_order_seq_cst) != 0u) {
                        packer_parking_.store(0u, std::memory_order_release);
                        pthread_mutex_unlock(&park_io_mtx_);
                        FreePhys64K(new_phys);
                        all_moved = false;
                        break;
                    }
                }
                uint64_t uw = 0;
                if (!TryLockUnit(u, uw)) {
                    if (need_io_mtx) {
                        packer_parking_.store(0u, std::memory_order_release);
                        pthread_mutex_unlock(&park_io_mtx_);
                    }
                    FreePhys64K(new_phys);
                    all_moved = false;
                    break;
                }
                const auto st = static_cast<UnitState>(uw & kStateMask);
                const int64_t cur_phys = static_cast<int64_t>(uw >> kPhysShift) << kUnitShift;
                bool moved = false;
                const bool protected_hot_lk = !critical && history_ != nullptr &&
                                              history_[u].no_swap_until.load(std::memory_order_relaxed) > comp_now_sec;
                // Re-verify the lazy range after acquiring the unit lock so concurrent
                // unmap/remap cannot leave us remapping a stale fastmem VA.
                LazyRangeSnap lr{};
                bool can_reloc = !protected_hot_lk &&
                                 (st == UnitState::Parked || (urgent && need_io_mtx && st == UnitState::Warm)) &&
                                 cur_phys == old_phys && !IsUnitPinned(u) && park_sec_[u] != UINT32_MAX &&
                                 fastmem_base_ != nullptr && FindLazyRangeForUnit(u, &lr);
                uint64_t fastmem_gva = 0ull;
                if (can_reloc) {
                    const uint64_t unit_off = static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
                    if ((lr.va & (kUnitSize - 1u)) != 0ull || lr.va > kFastmemSize - kUnitSize ||
                        unit_off > (kFastmemSize - kUnitSize) - lr.va) {
                        can_reloc = false;
                    } else {
                        fastmem_gva = lr.va + unit_off;
                    }
                }
                if (can_reloc) {
                    void* bva = backing_base_ + u * kUnitSize;
                    void* fva = fastmem_base_ + fastmem_gva;
                    const bool unmapped_warm = st == UnitState::Warm &&
                                               ReserveUnitViews(u, 1, &uw, fastmem_base_ + fastmem_gva);
                    if (st == UnitState::Parked || unmapped_warm) {
                        const uint8_t* src_view = PhysViewPtr(old_phys);
                        uint8_t* dst_view = PhysViewPtr(new_phys);
                        bool copy_ok = false;
                        int32_t m1 = -1;
                        if (src_view != nullptr && dst_view != nullptr) {
                            std::memcpy(dst_view, src_view, kUnitSize);
                            copy_ok = true;
                        } else {
                            void* sva = compact_staging_ + kUnitSize;
                            void* dva = compact_staging_;
                            m1 = sceKernelMapDirectMemory(&sva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                                          PS5_KERNEL_MAP_FIXED, old_phys, kUnitSize);
                            const int32_t m2 = (m1 == 0)
                                                   ? sceKernelMapDirectMemory(
                                                         &dva, kUnitSize,
                                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                         PS5_KERNEL_MAP_FIXED, new_phys, kUnitSize)
                                                   : -1;
                            if (m1 == 0 && m2 == 0) {
                                std::memcpy(compact_staging_, compact_staging_ + kUnitSize, kUnitSize);
                                void* us = compact_staging_ + kUnitSize;
                                void* ud = compact_staging_;
                                sceKernelReserveVirtualRange(&us, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                                sceKernelReserveVirtualRange(&ud, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                                copy_ok = true;
                            }
                        }
                        if (m1 == 0 && !copy_ok) {
                            void* us = compact_staging_ + kUnitSize;
                            sceKernelReserveVirtualRange(&us, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                        }
                        // Commit the copy once, including on a partial remap. A fault
                        // repairs a missing alias on the same physical page. Rolling
                        // back after publishing either alias could lose a CPU write.
                        const auto dest = copy_ok ? new_phys : old_phys;
                        uint64_t new_word = (static_cast<uint64_t>(dest >> kUnitShift) << kPhysShift) |
                                            static_cast<uint64_t>(st);
                        if (unmapped_warm) {
                            if ((uw & kMissingBackingBit) ||
                                sceKernelMapDirectMemory(&bva, kUnitSize,
                                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                    PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                    PS5_KERNEL_MAP_FIXED, dest, kUnitSize) != 0) {
                                new_word |= kMissingBackingBit;
                            }
                            if (sceKernelMapDirectMemory(&fva, kUnitSize,
                                    PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                    PS5_KERNEL_MAP_FIXED, dest, kUnitSize) != 0) {
                                new_word |= kMissingFastmemBit;
                            }
                        }
                        if (copy_ok) {
                            const auto sub = static_cast<size_t>(new_phys >> kUnitShift);
                            if (sub < kMaxDmBlocks * kDmBlockUnits)
                                dm_owner_unit_[sub].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
                            moved = true;
                        }
                        UnlockUnit(u, new_word);
                    } else {
                        UnlockUnit(u, uw);
                    }
                } else {
                    UnlockUnit(u, uw);
                }

                if (need_io_mtx) {
                    packer_parking_.store(0u, std::memory_order_release);
                    pthread_mutex_unlock(&park_io_mtx_);
                }
                if (moved) {
                    FreePhys64K(old_phys);
                    if (!transition && !critical && (k & 3u) == 3u) usleep(1000);
                } else {
                    FreePhys64K(new_phys);
                    all_moved = false;
                    break;
                }
            }

            if (all_moved) {
                LockDmBlocks();
                const bool freed_2m = (dm_blocks_[idx].active == 0u);
                UnlockDmBlocks();
                if (freed_2m) {
                    ++released;
                    compacted_blocks_.fetch_add(1u, std::memory_order_relaxed);
                    if (!transition && !critical) usleep(urgent ? 400 : 2000);
                }
            }
        }
    }
    }
    return released;
}

void GuestMemory::StockWorkerLoop() {
    while (!stop_stock_.load(std::memory_order_acquire)) {
        const bool in_trans = (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u);
        const uint64_t tail = stock_tail_.load(std::memory_order_relaxed);
        const uint64_t head = stock_head_.load(std::memory_order_acquire);
        const uint64_t queued = tail - head;
        uint64_t dm_free_hint = 0ull;
        const bool have_dm_hint = platform::GetCachedDmStats(&dm_free_hint);
        if (in_trans && (!have_dm_hint || dm_free_hint < (2048ull << 20) || queued >= 64u)) {
            usleep(2000);
            continue;
        }
        if (have_dm_hint && dm_free_hint < 144ull * 1024 * 1024) {
            usleep(2000);
            continue;
        }
        const uint64_t target_cap =
            (in_trans
                 ? 64u
                 : ((have_dm_hint && dm_free_hint < 224ull * 1024 * 1024) ? kStockChunkUnits : kStockCapacity));
        if (queued >= target_cap || queued + kStockChunkUnits > kStockCapacity) {
            usleep(1000);
            continue;
        }

        int64_t raw_phys[kStockChunkUnits];
        size_t raw_got = 0;
        const size_t replenish = std::min<size_t>(kStockChunkUnits, target_cap - queued);
        // Under pressure refill in half-chunks, without waiting for the last unit to fault.
        if (replenish < kStockChunkUnits / 2) {
            usleep(1000);
            continue;
        }
        while (raw_got < replenish) {
            const size_t n = AllocPhys64KBatch(raw_phys + raw_got, replenish - raw_got, false);
            if (n == 0) break;
            raw_got += n;
        }
        size_t got = 0, staged_end = 0;
        const size_t run_cap = HOT_PARAM(warm_run_units);
        while (got < raw_got) {
            const int64_t first = raw_phys[got];
            size_t n = 1;
            const size_t in_block = (first >> kUnitShift) & (kDmBlockUnits - 1);
            while (n < run_cap && got + n < raw_got && in_block + n < kDmBlockUnits &&
                   raw_phys[got + n] == first + static_cast<int64_t>(n * kUnitSize)) ++n;
            // Stock owns these subunits until publication. Touch the same private
            // alias used for subsequent restores, without remapping it twice.
            if (auto* view = PhysViewPtr(first)) {
                size_t covered = 1;
                while (covered < n && PhysViewPtr(raw_phys[got + covered])) ++covered;
                std::memset(view, 0, covered * kUnitSize);
                got += covered;
                continue;
            }
            void* va = staging_base_ + got * kUnitSize;
            auto map = [&](size_t count) {
                va = staging_base_ + got * kUnitSize;
                return sceKernelMapDirectMemory(&va, count * kUnitSize,
                                                PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                PS5_KERNEL_MAP_FIXED, first, kUnitSize) == 0;
            };
            if (n > 1 && !map(n)) n = 1;
            if (n == 1 && !map(1)) {
                for (size_t j = got; j < raw_got; ++j) FreePhys64K(raw_phys[j]);
                break;
            }
            std::memset(va, 0, n * kUnitSize);
            got += n;
            staged_end = got;
        }
        if (got == 0) {
            usleep(5000);
            continue;
        }
        if (staged_end) {
            void* park_va = staging_base_;
            sceKernelReserveVirtualRange(&park_va, staged_end * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
        }

        uint64_t cur_tail = tail;
        for (size_t i = 0; i < got; ++i) {
            StockSlot& slot = stock_ring_[cur_tail & (kStockCapacity - 1)];
            uint32_t spins = 0u;
            while (slot.seq.load(std::memory_order_acquire) != cur_tail) {
                if (stop_stock_.load(std::memory_order_acquire)) {
                    for (size_t j = i; j < got; ++j) {
                        FreePhys64K(raw_phys[j]);
                    }
                    return;
                }
                if (++spins < 256u) {
                    _mm_pause();
                } else {
                    usleep(50);
                    spins = 0u;
                }
            }
            slot.phys.store(raw_phys[i], std::memory_order_relaxed);
            slot.seq.store(cur_tail + 1, std::memory_order_release);
            ++cur_tail;
        }
        stock_tail_.store(cur_tail, std::memory_order_release);
    }
}

uint8_t* GuestMemory::FlexPackAlloc(const uint8_t* src, uint32_t bytes, uint16_t* out_slab_idx,
                                    size_t* flex_avail_inout, bool allow_dm_overflow) {
    if (!src || !bytes || bytes > PackedSlab::kMaxPayload) return nullptr;
    size_t free_slot = kMaxFlexPackSlabs;
    size_t best = kMaxFlexPackSlabs;
    // Fill existing Flex holes before Direct Memory. Within each pool use the
    // fullest slab that fits, allowing sparse DM slabs to drain and be released.
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (!sl.pool.Base()) {
            if (free_slot == kMaxFlexPackSlabs) free_slot = i;
            continue;
        }
        if (sl.pool.FreeBytes() < bytes) continue;
        const bool is_dm_slab = sl.dm_phys >= 0 || sl.dm_sub_count;
        if (!allow_dm_overflow && is_dm_slab) continue;
        if (best != kMaxFlexPackSlabs) {
            const auto& cur = flex_slabs_[best];
            const bool cur_dm = cur.dm_phys >= 0 || cur.dm_sub_count;
            if (is_dm_slab != cur_dm ? is_dm_slab : sl.pool.FreeBytes() >= cur.pool.FreeBytes()) continue;
        }
        best = i;
    }
    if (best != kMaxFlexPackSlabs) {
        *out_slab_idx = static_cast<uint16_t>(best);
        return flex_slabs_[best].pool.Store(src, bytes);
    }
    if (free_slot >= kMaxFlexPackSlabs) return nullptr;
    size_t avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&avail);
    if (flex_avail_inout) *flex_avail_inout = avail;
    // Preserve 32 MiB of PS5 Flexible Memory for per-title PSO cache mmap (~12 MiB) + emergency PwAlloc
    // fallback so shader compilation / libc allocations never throw std::bad_alloc under DM spikes.
    constexpr size_t kMinFlexHeadroom = 32ull * 1024 * 1024;
    void* slab = nullptr;
    int64_t dm_phys = -1;
    int64_t dm_subs[kDmBlockUnits]{};
    uint8_t dm_sub_cnt = 0;
    if (avail >= kMinFlexHeadroom + kFlexPackSlabBytes) {
        void* fslab = mmap(nullptr, kFlexPackSlabBytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (fslab != MAP_FAILED && fslab != nullptr) {
            slab = fslab;
            if (flex_avail_inout) {
                *flex_avail_inout = (avail > kFlexPackSlabBytes) ? (avail - kFlexPackSlabBytes) : 0;
            }
        }
    }
    if (slab == nullptr && allow_dm_overflow) {
        const int64_t dm_size = sceKernelGetDirectMemorySize();
        constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
        auto try_alloc_2m_dm = [&](int64_t* out_p) -> bool {
            int64_t p = -1;
            int32_t rc = (dm_size > kGpuDmReserve)
                             ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kFlexPackSlabBytes,
                                                             kFlexPackSlabBytes, PS5_KERNEL_DIRECT_TYPE_CPU, &p)
                             : -1;
            if (rc != 0) {
                rc = sceKernelAllocateDirectMemory(0, dm_size, kFlexPackSlabBytes, kFlexPackSlabBytes,
                                                   PS5_KERNEL_DIRECT_TYPE_CPU, &p);
            }
            if (rc == 0 && p >= 0) {
                *out_p = p;
                return true;
            }
            return false;
        };
        int64_t phys = -1;
        (void)try_alloc_2m_dm(&phys);
        if (phys >= 0) {
            void* va = nullptr;
            if (sceKernelMapDirectMemory(&va, kFlexPackSlabBytes,
                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                         0, phys, kFlexPackSlabBytes) == 0 && va != nullptr) {
                slab = va;
                dm_phys = phys;
            } else {
                sceKernelReleaseDirectMemory(phys, kFlexPackSlabBytes);
            }
        }
        // Standalone kernel 64 KiB page fallback: allocates directly from sceKernelAllocateDirectMemory
        // WITHOUT touching dm_blocks_ / AllocPhys64KBatch (so DmBlocks are never pinned with kDmOwnerNone!).
        if (slab == nullptr) {
            size_t got_subs = 0;
            while (got_subs < kDmBlockUnits) {
                int64_t sp = -1;
                int32_t src64 = (dm_size > kGpuDmReserve)
                                    ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, kUnitSize, kUnitSize,
                                                                    PS5_KERNEL_DIRECT_TYPE_CPU, &sp)
                                    : -1;
                if (src64 != 0) {
                    src64 = sceKernelAllocateDirectMemory(0, dm_size, kUnitSize, kUnitSize,
                                                          PS5_KERNEL_DIRECT_TYPE_CPU, &sp);
                }
                if (src64 != 0 || sp < 0) break;
                dm_subs[got_subs++] = sp;
            }
            if (got_subs == kDmBlockUnits) {
                void* rva = nullptr;
                if (sceKernelReserveVirtualRange(&rva, kFlexPackSlabBytes, 0, kUnitSize) == 0 && rva != nullptr) {
                    auto* base_va = static_cast<uint8_t*>(rva);
                    bool map_ok = true;
                    for (size_t k = 0; k < kDmBlockUnits; ++k) {
                        void* pva = base_va + k * kUnitSize;
                        if (sceKernelMapDirectMemory(&pva, kUnitSize,
                                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                     PS5_KERNEL_MAP_FIXED, dm_subs[k], kUnitSize) != 0) {
                            map_ok = false;
                            break;
                        }
                    }
                    if (map_ok) {
                        slab = base_va;
                        dm_sub_cnt = static_cast<uint8_t>(kDmBlockUnits);
                    } else {
                        munmap(base_va, kFlexPackSlabBytes);
                        for (size_t k = 0; k < kDmBlockUnits; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
                    }
                } else {
                    for (size_t k = 0; k < kDmBlockUnits; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
                }
            } else {
                for (size_t k = 0; k < got_subs; ++k) sceKernelReleaseDirectMemory(dm_subs[k], kUnitSize);
            }
        }
    }
    if (slab == nullptr) return nullptr;
    auto& sl = flex_slabs_[free_slot];
    sl.pool.Init(static_cast<uint8_t*>(slab));
    sl.dm_phys = dm_phys;
    sl.dm_sub_count = dm_sub_cnt;
    const uint64_t now_t = platform::NowNs();
    sl.created_sec = static_cast<uint32_t>(
        (now_t > launch_ns_ ? (now_t - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    if (dm_phys >= 0 || dm_sub_cnt) {
        packed_dm_bytes_.fetch_add(kFlexPackSlabBytes, std::memory_order_relaxed);
        platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, kFlexPackSlabBytes);
    } else {
        flex_slab_bytes_.fetch_add(kFlexPackSlabBytes, std::memory_order_relaxed);
    }
    for (uint8_t k = 0; k < dm_sub_cnt; ++k) sl.dm_sub_phys[k] = dm_subs[k];
    ++flex_slab_count_;
    *out_slab_idx = static_cast<uint16_t>(free_slot);
    return sl.pool.Store(src, bytes);
}

const uint8_t* GuestMemory::PackedSource(const PackedSlot& slot, uint8_t* scratch, size_t cap) {
    if (slot.slab_idx == kFlexSlabMalloc) return slot.size <= cap ? slot.data : nullptr;
    if (slot.slab_idx >= kMaxFlexPackSlabs) return nullptr;
    const auto* p = flex_slabs_[slot.slab_idx].pool.Read(slot.data, slot.size, scratch, cap);
    if (p == scratch) residency_.gathered.fetch_add(1, std::memory_order_relaxed);
    return p;
}

// A fault can retire a slot but must never unmap storage in the signal
// handler. The packer is the sole consumer and never reuses an unretired slot.
void GuestMemory::RetirePackedSlot(PackedSlot& slot) {
    const size_t index = static_cast<size_t>(&slot - packed_slots_);
    slot.state.store(2u, std::memory_order_release);
    retired_packed_bits_[index >> 6].fetch_or(1ull << (index & 63), std::memory_order_release);
}

void GuestMemory::ReapPackedSlots() {
    for (size_t group = 0; group < kMaxPackedSlots / 64; ++group) {
        auto& bits = retired_packed_bits_[group];
        if (!bits.load(std::memory_order_relaxed)) continue;
        uint64_t retired = bits.exchange(0, std::memory_order_acquire);
        while (retired) {
            auto& ps = packed_slots_[group * 64 + __builtin_ctzll(retired)];
            retired &= retired - 1;
            if (ps.state.load(std::memory_order_acquire) != 2u) continue;
            if (IsAnySwapSize(ps.size)) FreeSwapSlot(ps.slab_idx, ps.size);
            else if (ps.size != kCleanRoMarker && ps.data) FlexPackFree(ps.data, ps.slab_idx, ps.size);
            ps.data = nullptr;
            ps.slab_idx = kFlexSlabMalloc;
            ps.size = 0;
            ps.idle_reserve = false;
            ps.state.store(0u, std::memory_order_release);
        }
    }
}

void GuestMemory::FlexPackFree(uint8_t* ptr, uint16_t slab_idx, uint32_t bytes) {
    if (!ptr) return;
    if (slab_idx == kFlexSlabMalloc) {
        std::free(ptr);
        return;
    }
    if (slab_idx >= kMaxFlexPackSlabs || !flex_slabs_[slab_idx].pool.Release(ptr, bytes)) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    auto& sl = flex_slabs_[slab_idx];
    if (!sl.pool.Empty()) return;
    const bool direct = sl.dm_phys >= 0 || sl.dm_sub_count;
    if (!direct && flex_slab_count_ == 1) return;
    munmap(sl.pool.Base(), kFlexPackSlabBytes);
    if (sl.dm_phys >= 0) {
        sceKernelReleaseDirectMemory(sl.dm_phys, kFlexPackSlabBytes);
    } else {
        for (uint8_t k = 0; k < sl.dm_sub_count; ++k)
            sceKernelReleaseDirectMemory(sl.dm_sub_phys[k], kUnitSize);
    }
    if (direct) {
        const uint64_t prev = packed_dm_bytes_.load(std::memory_order_relaxed);
        if (prev >= kFlexPackSlabBytes) {
            packed_dm_bytes_.fetch_sub(kFlexPackSlabBytes, std::memory_order_relaxed);
        } else {
            packed_dm_bytes_.store(0u, std::memory_order_relaxed);
        }
        platform::MemoryAccount::AddPoolBytes(platform::MemPool::PackedDm, -static_cast<int64_t>(kFlexPackSlabBytes));
    } else {
        flex_slab_bytes_.fetch_sub(kFlexPackSlabBytes, std::memory_order_relaxed);
    }
    sl = {};
    --flex_slab_count_;
}

bool GuestMemory::UpdateGameplayColdBand(uint64_t dm_free_bytes, bool gameplay) {
    if (!gameplay) {
        gameplay_cold_active_.store(false, std::memory_order_relaxed);
        return true;
    }
    bool active = gameplay_cold_active_.load(std::memory_order_relaxed);
    if (active) {
        if (dm_free_bytes > kGameplayColdExitWater) active = false;
    } else {
        if (dm_free_bytes < kGameplayColdEnterWater) active = true;
    }
    gameplay_cold_active_.store(active, std::memory_order_relaxed);
    return active;
}

bool GuestMemory::IsPrefetchThrottled(uint8_t priority) const {
    if (priority == 0u) return false;
    const uint64_t useful = residency_.prefetch_useful.load(std::memory_order_relaxed);
    const uint64_t wasted = residency_.prefetch_wasted.load(std::memory_order_relaxed);
    const uint64_t total = useful + wasted;
    if (total < 32ull) return false;
    return useful * 2ull < total;
}

bool GuestMemory::ReserveReadAheadFull() const {
    // Allow at most 64 MiB of unconfirmed speculation, including ordinary
    // prefetch. A raw guest load can go unobserved, so err on the low side.
    const auto issued = residency_.prefetch_warmed.load(std::memory_order_relaxed);
    const auto retired = residency_.prefetch_useful.load(std::memory_order_relaxed) +
                         residency_.prefetch_wasted.load(std::memory_order_relaxed);
    return issued > retired && issued - retired >= (64ull << 20) / kUnitSize;
}

void GuestMemory::NoteReserveReturn(size_t unit, uint64_t now_ns) {
    // A burst can revisit a region in a different order from its upload.
    // Six different demand restores within ~1 s earn one bounded RAM hint.
    // No waiting, retry loop, or slot access on the signal path.
    auto& bucket = reserve_history_[unit / kNeighborhood];
    const uint64_t epoch = prefetch_epoch_.load(std::memory_order_relaxed) & 0xffffu;
    const uint32_t tick = static_cast<uint32_t>(now_ns >> 20);
    uint64_t old = bucket.load(std::memory_order_relaxed);
    const bool fresh = (old >> 48) == epoch && tick - uint32_t(old >> 16) < 1024u;
    const uint64_t tag = (epoch << 48) | (uint64_t(tick) << 16);
    const uint64_t hit = 1ull << (unit % kNeighborhood);
    const uint64_t next = (fresh ? old : tag) | hit;
    if (next == old || !bucket.compare_exchange_strong(old, next, std::memory_order_relaxed)) return;
    if (__builtin_popcount(unsigned(next & 0xffffu)) != 6 || ReserveReadAheadFull()) return;
    PushSignalSafeStrideHint(unit & ~(kNeighborhood - 1), kNeighborhood, true);
}

void GuestMemory::ContinueReserveStride(size_t u) {
    // Only actual, first-time consumption can renew a run. Neither a
    // speculative mapping nor a second read of it creates another request.
    if (!residency_.reserve_units.load(std::memory_order_relaxed)) return;
    const auto key = (prefetch_epoch_.load(std::memory_order_relaxed) << 32) | u;
    const auto prev = last_prefetch_read_.exchange(key, std::memory_order_relaxed);
    if ((u & 7u) != 7u || prev != key - 1 || ReserveReadAheadFull()) return;
    PushSignalSafeStrideHint(u + 1, 16, true);
}

void GuestMemory::PushSignalSafeStrideHint(size_t first_unit, uint8_t unit_count, bool reserve_only) {
    if (!prefetch_enabled_.load(std::memory_order_relaxed) ||
        first_unit >= kTotalUnits || unit_count == 0u) return;
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    if (max_units == 0u) return;
    const uint8_t capped = static_cast<uint8_t>(std::min<uint32_t>({unit_count, max_units, 16u}));
    const uint64_t ep = prefetch_epoch_.load(std::memory_order_relaxed) & 0xFFFFFFFFull;
    const uint64_t packed =
        (static_cast<uint64_t>(first_unit & 0xFFFFFFull)) |
        (static_cast<uint64_t>(capped) << 24) | (reserve_only ? kReserveStride : 0u) |
        (ep << 32);
    if (packed == 0ull) return;
    const uint32_t idx = stride_ring_write_.fetch_add(1u, std::memory_order_relaxed) & (kStrideRingCap - 1u);
    stride_ring_[idx].store(packed, std::memory_order_release);
    stride_ring_pending_.fetch_add(1u, std::memory_order_release);
}

void GuestMemory::DrainStrideRingLocked() {
    if (stride_ring_pending_.load(std::memory_order_acquire) == 0u) return;
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    const bool enabled = prefetch_enabled_.load(std::memory_order_acquire) && (max_units > 0u);
    const bool cold = gameplay_cold_active_.load(std::memory_order_relaxed);
    const size_t q_cap = enabled ? std::min<size_t>(kPrefetchQueueCap, max_units) : 0u;
    const size_t span_cap = enabled ? std::min<size_t>(16u, max_units) : 0u;
    const uint64_t cur_epoch = prefetch_epoch_.load(std::memory_order_acquire);
    const uint32_t cur_ep32 = static_cast<uint32_t>(cur_epoch & 0xFFFFFFFFull);
    for (size_t i = 0; i < kStrideRingCap; ++i) {
        const uint64_t packed = stride_ring_[i].exchange(0ull, std::memory_order_acquire);
        if (packed == 0ull) continue;
        const bool reserve_only = (packed & kReserveStride) != 0;
        if (!enabled || (cold && !reserve_only)) continue;
        const size_t u0 = static_cast<size_t>(packed & 0xFFFFFFull);
        const uint16_t cnt = static_cast<uint16_t>((packed >> 24) & 0x7Fu);
        const uint32_t ep32 = static_cast<uint32_t>(packed >> 32);
        if (ep32 != cur_ep32 || u0 >= kTotalUnits || cnt == 0u) {
            residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if (IsPrefetchThrottled(2u)) {
            residency_.prefetch_throttled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        const size_t max_cnt = std::min<size_t>(cnt, std::min<size_t>(span_cap, kTotalUnits - u0));
        // Coalesce into prefetch_q_ (caller holds prefetch_mtx_).
        bool merged = false;
        const size_t u_end = u0 + max_cnt;
        for (size_t q = 0; q < prefetch_q_count_; ++q) {
            auto& qr = prefetch_q_[q];
            if (qr.epoch != cur_epoch || bool(qr.flags & PrefetchRequest::kReserveOnly) != reserve_only) continue;
            const size_t q_end = qr.unit_begin + qr.unit_count;
            if (u0 <= q_end && qr.unit_begin <= u_end) {
                const size_t lo = std::min(u0, qr.unit_begin);
                const size_t hi = std::max(u_end, q_end);
                if (hi - lo > span_cap) continue;
                qr.unit_begin = lo;
                qr.unit_count = static_cast<uint16_t>(hi - lo);
                residency_.prefetch_coalesced.fetch_add(1u, std::memory_order_relaxed);
                merged = true;
                break;
            }
        }
        if (!merged && prefetch_q_count_ < q_cap) {
            const uint8_t flags = reserve_only ? PrefetchRequest::kReserveOnly : 0x3u;
            prefetch_q_[prefetch_q_count_++] = {u0, static_cast<uint16_t>(max_cnt), 2u, flags, cur_epoch};
            residency_.prefetch_enqueued.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

bool GuestMemory::EnqueuePrefetchUnits(size_t first_unit, size_t unit_count, uint8_t priority,
                                       uint64_t epoch) {
    if (!initialized_ || unit_table_ == nullptr || first_unit >= kTotalUnits || unit_count == 0u) {
        return false;
    }
    const uint32_t max_units = HOT_PARAM(prefetch_max_units);
    if (!prefetch_enabled_.load(std::memory_order_acquire) || max_units == 0u) {
        return false;
    }
    if (IsPrefetchThrottled(priority)) {
        residency_.prefetch_throttled.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }
    const size_t span_cap = std::min<size_t>(16u, max_units);
    const size_t q_cap = std::min<size_t>(kPrefetchQueueCap, max_units);
    size_t u0 = first_unit;
    size_t cnt = std::min<size_t>(unit_count, std::min<size_t>(span_cap, kTotalUnits - u0));
    // Trim leading/trailing units that are already Warm, Unbacked, or currently in-flight.
    auto need_prefetch = [&](size_t u) -> bool {
        const uint64_t w = unit_table_[u].load(std::memory_order_relaxed);
        const auto st = static_cast<UnitState>(w & kStateMask);
        if (st != UnitState::Parked && st != UnitState::Packed) return false;
        const size_t hb = u & 255u;
        if ((prefetch_inflight_bits_[hb >> 6].load(std::memory_order_relaxed) & (1ull << (hb & 63u))) != 0ull) {
            return false;
        }
        return true;
    };
    while (cnt > 0u && !need_prefetch(u0)) {
        ++u0;
        --cnt;
    }
    while (cnt > 0u && !need_prefetch(u0 + cnt - 1u)) {
        --cnt;
    }
    if (cnt == 0u) return false;

    const uint64_t cur_epoch = prefetch_epoch_.load(std::memory_order_acquire);
    const uint64_t req_epoch = (epoch != 0ull) ? epoch : cur_epoch;
    if (req_epoch != cur_epoch) {
        residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    pthread_mutex_lock(&prefetch_mtx_);
    const size_t u_end = u0 + cnt;
    for (size_t i = 0; i < prefetch_q_count_; ++i) {
        auto& qr = prefetch_q_[i];
        if (qr.epoch != req_epoch || (qr.flags & PrefetchRequest::kReserveOnly)) continue;
        const size_t q_end = qr.unit_begin + qr.unit_count;
        if (u0 <= q_end && qr.unit_begin <= u_end) {
            const size_t lo = std::min(u0, qr.unit_begin);
            const size_t hi = std::min(lo + span_cap, std::max(u_end, q_end));
            qr.unit_begin = lo;
            qr.unit_count = static_cast<uint16_t>(hi - lo);
            if (priority < qr.priority) qr.priority = priority;
            residency_.prefetch_coalesced.fetch_add(1u, std::memory_order_relaxed);
            pthread_cond_signal(&prefetch_cv_);
            pthread_mutex_unlock(&prefetch_mtx_);
            return true;
        }
    }
    if (prefetch_q_count_ >= q_cap) {
        size_t victim = q_cap;
        uint8_t worst_prio = priority;
        for (size_t i = 0; i < prefetch_q_count_; ++i) {
            if (prefetch_q_[i].epoch != cur_epoch) {
                victim = i;
                break;
            }
            if (prefetch_q_[i].priority > worst_prio) {
                worst_prio = prefetch_q_[i].priority;
                victim = i;
            }
        }
        if (victim >= q_cap) {
            pthread_mutex_unlock(&prefetch_mtx_);
            return false;
        }
        residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
        prefetch_q_[victim] = {u0, static_cast<uint16_t>(cnt), priority, 0x3u, req_epoch};
    } else {
        prefetch_q_[prefetch_q_count_++] = {u0, static_cast<uint16_t>(cnt), priority, 0x3u, req_epoch};
    }
    residency_.prefetch_enqueued.fetch_add(1u, std::memory_order_relaxed);
    pthread_cond_signal(&prefetch_cv_);
    pthread_mutex_unlock(&prefetch_mtx_);
    return true;
}

bool GuestMemory::PrefetchFastmemRange(const uint8_t* fastmem_ptr, size_t len, uint8_t priority) {
    if (!initialized_ || fastmem_ptr == nullptr || fastmem_base_ == nullptr || len == 0u) return false;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(fastmem_base_);
    const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    if (ptr_addr < base_addr || ptr_addr >= base_addr + kFastmemSize) return false;
    const uint64_t gva = static_cast<uint64_t>(ptr_addr - base_addr);
    if (len > kFastmemSize || gva > kFastmemSize - len) return false;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr) || lr.size < kUnitSize) return false;
    const size_t u0 = lr.first_unit + static_cast<size_t>((gva - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((gva + len - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits || u1 < u0) return false;
    return EnqueuePrefetchUnits(u0, (u1 - u0) + 1u, priority, prefetch_epoch_.load(std::memory_order_acquire));
}

void GuestMemory::CancelPendingPrefetch() {
    prefetch_epoch_.fetch_add(1u, std::memory_order_acq_rel);
    pthread_mutex_lock(&prefetch_mtx_);
    if (prefetch_q_count_ > 0u) {
        residency_.prefetch_cancelled.fetch_add(prefetch_q_count_, std::memory_order_relaxed);
        prefetch_q_count_ = 0u;
    }
    for (auto& s : stride_ring_) s.store(0ull, std::memory_order_relaxed);
    stride_ring_pending_.store(0u, std::memory_order_relaxed);
    pthread_mutex_unlock(&prefetch_mtx_);
}

#ifndef MARIACHII_PUBLIC_BUILD
uint32_t GuestMemory::SyncSimDmBallast(uint32_t target_mib) {
    constexpr uint64_t mib = 1ull << 20;
    if (target_mib > 4096u) target_mib = 4096u;
    const uint64_t target_bytes = static_cast<uint64_t>(target_mib) * mib;
    pthread_mutex_lock(&sim_dm_ballast_mtx_);
    uint64_t cur_bytes = sim_dm_ballast_bytes_.load(std::memory_order_relaxed);
    bool changed = false;

    // Shrink first (LIFO) when target_mib decreases or disables (0).
    while (sim_dm_ballast_count_ > 0u && cur_bytes > target_bytes) {
        const auto& top = sim_dm_ballast_chunks_[sim_dm_ballast_count_ - 1u];
        if (top.phys >= 0 && top.bytes > 0u) {
            (void)sceKernelReleaseDirectMemory(top.phys, top.bytes);
            cur_bytes = (cur_bytes >= top.bytes) ? (cur_bytes - top.bytes) : 0ull;
            changed = true;
        }
        sim_dm_ballast_chunks_[--sim_dm_ballast_count_] = {};
    }

    // Grow using real unmapped kernel Direct Memory (64 MiB -> 16 MiB -> 2 MiB steps,
    // preferring the upper DM band above GPU reserve so RADV's lower DM mirrors Fat/Slim).
    if (cur_bytes < target_bytes) {
        const int64_t dm_size = sceKernelGetDirectMemorySize();
        constexpr int64_t kGpuDmReserve = 5632ll * 1024 * 1024;
        const size_t steps[3] = {64ull * mib, 16ull * mib, 2ull * mib};
        while (cur_bytes < target_bytes && sim_dm_ballast_count_ < kMaxSimDmBallastChunks) {
            const uint64_t rem = target_bytes - cur_bytes;
            bool allocated = false;
            for (size_t step : steps) {
                if (step > rem && step > 2ull * mib) continue;
                const size_t req = (rem < step) ? ((rem + (2ull * mib - 1ull)) & ~(2ull * mib - 1ull)) : step;
                if (req == 0u || req > rem) continue;
                int64_t phys = -1;
                int32_t rc = (dm_size > kGpuDmReserve)
                                 ? sceKernelAllocateDirectMemory(kGpuDmReserve, dm_size, req, 2ull * mib,
                                                                 PS5_KERNEL_DIRECT_TYPE_CPU, &phys)
                                 : -1;
                if (rc != 0) {
                    rc = sceKernelAllocateDirectMemory(0, dm_size, req, 2ull * mib,
                                                       PS5_KERNEL_DIRECT_TYPE_CPU, &phys);
                }
                if (rc == 0 && phys >= 0) {
                    sim_dm_ballast_chunks_[sim_dm_ballast_count_++] = {phys, req};
                    cur_bytes += req;
                    changed = true;
                    allocated = true;
                    break;
                }
            }
            if (!allocated) break;
        }
    }

    sim_dm_ballast_bytes_.store(cur_bytes, std::memory_order_release);
    const uint32_t actual_mib = static_cast<uint32_t>(cur_bytes >> 20);
    hot::GlobalHotConfig().RecordSimDmBallast(actual_mib);
    pthread_mutex_unlock(&sim_dm_ballast_mtx_);

    if (changed) {
        struct ps5_memory_stats ms{};
        if (ps5_memory_query(&ms)) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            platform::Log("memory: sim_dm_ballast -> %u/%u MiB (chunks=%zu dm_free=%llu MiB largest=%llu MiB)",
                          actual_mib, target_mib, sim_dm_ballast_count_,
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20));
        } else {
            platform::Log("memory: sim_dm_ballast -> %u/%u MiB (chunks=%zu)",
                          actual_mib, target_mib, sim_dm_ballast_count_);
        }
    }
    return actual_mib;
}
#endif

void GuestMemory::MarkGpuActiveUnits(uint64_t cpu_va, size_t bytes, uint32_t now_sec) {
    if (!initialized_ || history_ == nullptr || park_sec_ == nullptr || bytes == 0u) return;
    if (bytes > kFastmemSize || cpu_va > kFastmemSize - bytes) return;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(cpu_va, bytes, &lr) || lr.size < kUnitSize) return;
    const size_t u0 = lr.first_unit + static_cast<size_t>((cpu_va - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((cpu_va + bytes - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits || u1 < u0) return;
    uint32_t eff_sec = now_sec;
    if (eff_sec == 0u) {
        const uint64_t t_now = platform::NowNs();
        eff_sec = static_cast<uint32_t>(
            (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    }
    const uint32_t swap_until = eff_sec + 60u;
    const uint32_t park_until = eff_sec + 30u;
    for (size_t u = u0; u <= u1; ++u) {
        RecordPrefetchConsumed(u);
        SetUnitTexCold(u, false);
        ProtectFromSwap(u, swap_until);
        uint32_t ps = park_sec_[u].load(std::memory_order_relaxed);
        while (ps != UINT32_MAX && ps < park_until &&
               !park_sec_[u].compare_exchange_weak(ps, park_until, std::memory_order_relaxed)) {}
    }
}

bool GuestMemory::PrefetchSingleUnit(size_t u, uint64_t req_epoch, bool reserve_only) {
    if (u >= kTotalUnits || unit_table_ == nullptr || backing_base_ == nullptr || fastmem_base_ == nullptr) {
        return false;
    }
    if (stop_stock_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire)) {
        return false;
    }
    if (IsUnitPinned(u)) return false;

    const uint64_t peek = unit_table_[u].load(std::memory_order_acquire);
    if ((peek & kBusyBit) != 0ull) return false;
    const auto peek_st = static_cast<UnitState>(peek & kStateMask);
    if (peek_st != UnitState::Parked && peek_st != UnitState::Packed) return false;
    if (reserve_only && !(peek & kReserveRamBit)) return false;

    LazyRangeSnap lr{};
    const auto range_gen = lazy_ranges_gen_.load(std::memory_order_acquire);
    if (!FindLazyRangeForUnit(u, &lr)) return false;
    if (reserve_only && (lr.slot || peek_st != UnitState::Packed)) return false;
    const uint64_t fastmem_gva = lr.va + static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
    if ((fastmem_gva & (kUnitSize - 1u)) != 0ull || fastmem_gva > kFastmemSize - kUnitSize) return false;

    if (peek_st == UnitState::Packed && stock_thread_running_ && StockCount() < kPrefetchMinStockUnits) {
        residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
        return false;
    }

    const size_t hb = u & 255u;
    const uint64_t hmask = 1ull << (hb & 63u);
    prefetch_inflight_bits_[hb >> 6].fetch_or(hmask, std::memory_order_relaxed);
    struct InflightClear {
        std::atomic<uint64_t>* word;
        uint64_t mask;
        ~InflightClear() { word->fetch_and(~mask, std::memory_order_relaxed); }
    } clear_inflight{&prefetch_inflight_bits_[hb >> 6], hmask};

    uint64_t word = 0;
    if (!TryLockUnit(u, word)) return false;
    const auto state = static_cast<UnitState>(word & kStateMask);
    if ((state != UnitState::Parked && state != UnitState::Packed) || IsUnitPinned(u) ||
        (reserve_only && state != UnitState::Packed) ||
        stop_stock_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire)) {
        UnlockUnit(u, word);
        return false;
    }

    const uint64_t t0 = platform::NowNs();
    const uint32_t now_sec = static_cast<uint32_t>(
        (t0 > launch_ns_ ? (t0 - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;

    int64_t phys = static_cast<int64_t>(word >> kPhysShift) << kUnitShift;
    PackedSlot* ps = nullptr;
    if (state == UnitState::Packed) {
        const size_t slot = word >> kPhysShift;
        if (slot >= kMaxPackedSlots || packed_slots_[slot].state.load(std::memory_order_acquire) != 1u) {
            UnlockUnit(u, word);
            return false;
        }
        ps = packed_slots_ + slot;
        // At low water only restore RAM-backed reserve units from stock.
        // No speculative storage reads or fallback allocations.
        if (reserve_only && (!ps->idle_reserve || ps->size > ColdReserve::kMaxPayload ||
                             StockCount() < kPrefetchMinStockUnits ||
                             scene_transition_reclaim_.load(std::memory_order_acquire))) {
            UnlockUnit(u, word);
            return false;
        }
        if (stock_thread_running_ && StockCount() < kPrefetchMinStockUnits) {
            residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            UnlockUnit(u, word);
            return false;
        }
        if (!PopStockUnit(&phys)) {
            residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            UnlockUnit(u, word);
            return false;
        }
        auto fail_packed = [&]() -> bool {
            FreePhys64K(phys);
            UnlockUnit(u, word);
            return false;
        };
        if (ps->size != 0u) {
            void* staging = PhysViewPtr(phys);
            const bool temporary = (staging == nullptr);
            if (temporary) {
                if (sceKernelMapDirectMemory(&staging, kUnitSize,
                                             PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                             0, phys, kUnitSize) != 0) {
                    return fail_packed();
                }
            }
            bool restored = true;
            if (ps->size == kCleanRoMarker) {
                restored = ReadCleanRo(ps->slab_idx, reinterpret_cast<uintptr_t>(ps->data),
                                       static_cast<uint8_t*>(staging), kUnitSize, false);
            } else if (ps->size == kSwapSizeMarker) {
                restored = ReadSwap(ps->slab_idx, 0, static_cast<uint8_t*>(staging), kUnitSize, false);
            } else if (IsSwapCompSize(ps->size)) {
                const uint32_t off = SwapCompOffset(ps->size);
                const uint32_t clen = SwapCompLen(ps->size);
                FaultDecompScratch* sc = ClaimDecompScratch(/*is_prefetch=*/true);
                if (sc == nullptr) {
                    restored = false;
                } else {
                    const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                    const bool read_ok = bounds_ok && ReadSwapCompressed(ps->slab_idx, off, sc->gathered, clen, false);
                    restored = read_ok && sc->Restore(ps->idle_reserve, staging, sc->gathered, clen) == kUnitSize;
                    sc->busy.store(false, std::memory_order_release);
                }
            } else {
                FaultDecompScratch* sc = ClaimDecompScratch(/*is_prefetch=*/true);
                if (sc == nullptr) {
                    restored = false;
                } else {
                    const auto* source = PackedSource(*ps, sc->gathered, sizeof(sc->gathered));
                    restored = sc->Restore(ps->idle_reserve, staging, source, ps->size) == kUnitSize;
                    sc->busy.store(false, std::memory_order_release);
                }
            }
            if (temporary) sceKernelMunmap(staging, kUnitSize);
            if (!restored) return fail_packed();
        }
    }

    if (range_gen != lazy_ranges_gen_.load(std::memory_order_acquire) ||
        req_epoch != prefetch_epoch_.load(std::memory_order_acquire) ||
        !prefetch_enabled_.load(std::memory_order_acquire)) {
        if (state == UnitState::Packed) FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    const bool defer_backing = reserve_only && !IsUnitPinned(u) && PhysViewPtr(phys);
    void* bva = backing_base_ + u * kUnitSize;
    if (!defer_backing && sceKernelMapDirectMemory(&bva, kUnitSize,
                                 PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                 PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
        if (state == UnitState::Packed) FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    void* fva = fastmem_base_ + fastmem_gva;
    const bool fastmem_ok = (sceKernelMapDirectMemory(&fva, kUnitSize,
                                                      PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                                      PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0);
    if (defer_backing && !fastmem_ok) {
        FreePhys64K(phys);
        UnlockUnit(u, word);
        return false;
    }
    if (state == UnitState::Packed && ps != nullptr) {
        if (ps->size == 0u) {
            packed_zero_units_.fetch_sub(1, std::memory_order_relaxed);
        } else if (ps->size == kCleanRoMarker) {
            packed_clean_ro_units_.fetch_sub(1, std::memory_order_relaxed);
        } else if (IsAnySwapSize(ps->size)) {
            packed_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            if (ps->size == kSwapSizeMarker) {
                const uint64_t prev_lu = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                if (prev_lu > 0u) live_uncomp_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            }
        } else {
            packed_bytes_.fetch_sub(ps->size, std::memory_order_relaxed);
        }
        packed_units_.fetch_sub(1, std::memory_order_relaxed);
        RetirePackedSlot(*ps);
    }
    SetUnitIncompressible(u, false);
    SetUnitTexCold(u, false);
    SetUnitPrefetched(u);
    const uint32_t cooldown = (state == UnitState::Packed) ? 25u : 20u;
    if (park_sec_[u] < now_sec + cooldown) park_sec_[u] = now_sec + cooldown;
    const size_t sub = static_cast<size_t>(phys >> kUnitShift);
    if (sub < kMaxDmBlocks * kDmBlockUnits) {
        dm_owner_unit_[sub].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
    }
    const uint64_t new_word = (static_cast<uint64_t>(sub) << kPhysShift) |
                              static_cast<uint64_t>(UnitState::Warm) |
                              kPrefetchedBit |
                              (defer_backing ? kMissingBackingBit : 0u) |
                              (!fastmem_ok ? kMissingFastmemBit : 0u);
    UnlockUnit(u, new_word);
    residency_.prefetch_warmed.fetch_add(1u, std::memory_order_relaxed);
    residency_.prefetch_ns.fetch_add(platform::NowNs() - t0, std::memory_order_relaxed);
    return true;
}

void* GuestMemory::PrefetchEntry(void* arg) {
    auto* self = static_cast<GuestMemory*>(arg);
#ifndef MARIACHII_HOST_BUILD
    // Run off CPU 5 (presentation) and Guest Cores 0-3 at priority 725 (below guest 600 & GPU 384).
    (void)scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 11) | (1ull << 9) | (1ull << 7));
#endif
    scePthreadSetprio(pthread_self(), 725);
    platform::StallWatchdog::SetCurrentThreadName("guest-prefetch");
    unsigned stride_polls = 0;
    while (!self->stop_stock_.load(std::memory_order_acquire)) {
        // 1. Service lock-free swap-cache run-ahead hints first (zero contention with demand reads).
        const bool demand_busy =
            self->swap_readers_.load(std::memory_order_acquire) != 0u ||
            self->emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
            self->fault_active_.load(std::memory_order_acquire) != 0u;
        if (!demand_busy && self->swap_cache_ != nullptr) {
            const uint32_t hint = self->swap_cache_->pending.exchange(0u, std::memory_order_acquire);
            if (hint != 0u) {
                self->ReadSwapRun(static_cast<uint16_t>(hint - 1u), 0, nullptr, 0, false);
                continue;
            }
        }

        // 2. Pop highest-priority predictive residency request (or sleep on prefetch_cv_).
        const uint32_t max_units_now = HOT_PARAM(prefetch_max_units);
        const bool prefetch_allowed =
            self->prefetch_enabled_.load(std::memory_order_acquire) && (max_units_now > 0u);
        PrefetchRequest req{};
        bool have_req = false;
        pthread_mutex_lock(&self->prefetch_mtx_);
        self->DrainStrideRingLocked();
        if (prefetch_allowed && self->prefetch_q_count_ > 0u && !demand_busy) {
            size_t best = 0u;
            for (size_t i = 1u; i < self->prefetch_q_count_; ++i) {
                if (self->prefetch_q_[i].priority < self->prefetch_q_[best].priority) {
                    best = i;
                }
            }
            req = self->prefetch_q_[best];
            self->prefetch_q_[best] = self->prefetch_q_[--self->prefetch_q_count_];
            have_req = true;
        }
        if (!have_req && !self->stop_stock_.load(std::memory_order_acquire)) {
            struct timespec ts{};
            clock_gettime(CLOCK_REALTIME, &ts);
            const bool fast_poll =
                (self->packed_swap_units_.load(std::memory_order_relaxed) != 0u) ||
                (self->stride_ring_pending_.load(std::memory_order_relaxed) != 0u) ||
                (self->prefetch_q_count_ > 0u) || stride_polls;
            if (stride_polls) --stride_polls;
            const long wait_ns = fast_poll ? 1'000'000l : 20'000'000l;
            ts.tv_nsec += wait_ns;
            if (ts.tv_nsec >= 1'000'000'000l) {
                ts.tv_sec += 1;
                ts.tv_nsec -= 1'000'000'000l;
            }
            (void)pthread_cond_timedwait(&self->prefetch_cv_, &self->prefetch_mtx_, &ts);
        }
        pthread_mutex_unlock(&self->prefetch_mtx_);

        if (!have_req) continue;

        const uint64_t cur_epoch = self->prefetch_epoch_.load(std::memory_order_acquire);
        if (req.epoch != cur_epoch) {
            self->residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        uint64_t dm_free = UINT64_MAX;
        uint64_t dm_total = 0ull;
        const bool have_dm0 = platform::GetCachedDmStats(&dm_free, nullptr, &dm_total);
        // A renderer can request an imminent upload before normal read-ahead
        // is affordable. Restrict the whole request to the in-RAM reserve.
        const bool reserve_only = (req.flags & PrefetchRequest::kReserveOnly) ||
            (req.priority == 0u && have_dm0 && dm_total >= (6144ull << 20) &&
             dm_free < kGameplayColdEnterWater &&
             self->residency_.reserve_units.load(std::memory_order_relaxed) != 0);
        auto can_spend = [&](bool known) {
            if (reserve_only) return known && dm_free >= ColdReserve::kStorageFloor &&
                                     (req.priority == 0u || !self->ReserveReadAheadFull());
            return !known || dm_free >= (dm_total >= (6144ull << 20) ? kGameplayColdEnterWater : kPrefetchMinFreeDm);
        };
        if (!can_spend(have_dm0)) {
            self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
            continue;
        }
        if (req.flags & PrefetchRequest::kReserveOnly) stride_polls = 6;
        for (uint16_t k = 0; k < req.unit_count; ++k) {
            if (self->stop_stock_.load(std::memory_order_acquire) ||
                !self->prefetch_enabled_.load(std::memory_order_acquire) ||
                HOT_PARAM(prefetch_max_units) == 0u ||
                req.epoch != self->prefetch_epoch_.load(std::memory_order_acquire)) {
                self->residency_.prefetch_cancelled.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            if (self->swap_readers_.load(std::memory_order_acquire) != 0u ||
                self->emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
                self->fault_active_.load(std::memory_order_acquire) != 0u) {
                self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
                if (req.priority == 0u && k < req.unit_count) {
                    (void)self->EnqueuePrefetchUnits(req.unit_begin + k, req.unit_count - k, 0u, req.epoch);
                }
                break;
            }
            const bool have_dm_k = platform::GetCachedDmStats(&dm_free, nullptr, &dm_total);
            if (!can_spend(have_dm_k)) {
                self->residency_.prefetch_preempted.fetch_add(1u, std::memory_order_relaxed);
                break;
            }
            (void)self->PrefetchSingleUnit(req.unit_begin + k, req.epoch, reserve_only);
        }
    }
    return nullptr;
}

bool GuestMemory::ReadSwap(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy) {
    swap_readers_.fetch_add(1u, std::memory_order_acq_rel);
    const bool ok = ReadSwapRun(block, offset, dst, size, lazy);
    swap_readers_.fetch_sub(1u, std::memory_order_release);
    if (!ok) residency_.errors.fetch_add(1, std::memory_order_relaxed);
    return ok;
}

bool GuestMemory::ReadSwapCompressed(uint16_t block, uint32_t offset, uint8_t* dst, uint32_t comp_len, bool lazy) {
    if (comp_len == 0u || comp_len > PackedSlab::kMaxPayload || offset >= kUnitSize) return false;
    if (offset + comp_len <= kUnitSize) {
        return ReadSwap(block, offset, dst, comp_len, lazy);
    }
    if (static_cast<size_t>(block) + 1u >= kMaxSwapBlocks) return false;
    const uint32_t first = static_cast<uint32_t>(kUnitSize) - offset;
    const uint32_t second = comp_len - first;
    return ReadSwap(block, offset, dst, first, lazy) &&
           ReadSwap(static_cast<uint16_t>(block + 1u), 0u, dst + first, second, lazy);
}

bool GuestMemory::ReadSwapRun(uint16_t block, size_t offset, uint8_t* dst, size_t size, bool lazy) {
    const bool background = !dst;
    auto* cache = swap_cache_;
    uint64_t tags[SwapCache::kRun]{};
    size_t n = 1;
    size_t buf = SwapCache::kBuffers;
    uint8_t* scratch = nullptr;
    if (cache) {
        tags[0] = cache->tags[block].load(std::memory_order_acquire);
        if (!tags[0]) return false;
        const size_t idx = block % SwapCache::kLines;
        auto& line = cache->lines[idx];
        if (!line.busy.test_and_set(std::memory_order_acquire)) {
            const bool hit = line.tag == tags[0];
            if (hit && !background) {
                std::memcpy(dst, cache->data + idx * kUnitSize + offset, size);
                residency_.hits.fetch_add(1, std::memory_order_relaxed);
                if (line.speculative) {
                    line.speculative = false;
                    residency_.prefetch_hits.fetch_add(1, std::memory_order_relaxed);
                }
            }
            line.busy.clear(std::memory_order_release);
            if (hit) return true;
        }
        // Never wait for a busy cache line or bounce buffer in a fault handler
        // unless O_DIRECT requires a 64 KiB-aligned buffer (brief bounded spin).
        const uint32_t max_tries = (swap_o_direct_ && !background) ? 64u : 1u;
        for (uint32_t tr = 0u; tr < max_tries && !scratch; ++tr) {
            for (size_t i = 0; i < SwapCache::kBuffers; ++i) {
                if (!cache->buffers[i].test_and_set(std::memory_order_acquire)) {
                    buf = i;
                    scratch = cache->data + (SwapCache::kLines + i * SwapCache::kRun) * kUnitSize;
                    break;
                }
            }
            if (!scratch && tr + 1u < max_tries) _mm_pause();
        }
        // Only read ahead within a contiguous guest AND physical run (or same compressed batch run ID).
        // The owning unit lock keeps the requested block valid, while neighbors are validated by tag.
        const uint64_t owner = tags[0] & SwapCache::kOwnerMask;
        const bool is_comp_run = (owner & SwapCache::kCompOwnerBit) != 0ull && owner != SwapCache::kCompOwner;
        if (scratch && (is_comp_run || (owner & SwapCache::kCompOwnerBit) == 0ull)) {
            while (n < SwapCache::kRun && block + n < kMaxSwapBlocks) {
                tags[n] = cache->tags[block + n].load(std::memory_order_acquire);
                const uint64_t next_owner = tags[n] & SwapCache::kOwnerMask;
                if (is_comp_run ? (next_owner != owner) : (next_owner != owner + n)) break;
                ++n;
            }
        }
        if (!background && (is_comp_run || (owner & SwapCache::kCompOwnerBit) == 0ull) &&
            n == SwapCache::kRun && block + n < kMaxSwapBlocks) {
            const uint64_t pref_owner = cache->tags[block + n].load(std::memory_order_acquire) & SwapCache::kOwnerMask;
            if (is_comp_run ? (pref_owner == owner) : (pref_owner == owner + n)) {
                cache->pending.store(static_cast<uint32_t>(block + n + 1), std::memory_order_release);
            }
        }
    }
    if (background && !scratch) return false;
    const uint64_t start = platform::NowNs();
    if (!background) {
        last_swap_read_ns_.store(start, std::memory_order_relaxed);
    }
    const off_t base = static_cast<off_t>(block) * kUnitSize + (scratch ? 0 : offset);
    uint8_t* target = scratch ? scratch : dst;
    const size_t bytes = scratch ? n * kUnitSize : size;
    size_t done = 0;
    while (swap_fd_ >= 0 && done < bytes) {
        const ssize_t got = pread(swap_fd_, target + done, bytes - done, base + done);
        if (got > 0) done += static_cast<size_t>(got);
        else if (got < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    if (dt >= 20'000'000ull) NoteStorageLatency(end, dt);
    if (background) {
        residency_.prefetch_ns.fetch_add(dt, std::memory_order_relaxed);
    } else {
        residency_.reads.fetch_add(1, std::memory_order_relaxed);
        residency_.read_ns.fetch_add(dt, std::memory_order_relaxed);
        if (lazy) {
            residency_.lazy_reads.fetch_add(1, std::memory_order_relaxed);
            residency_.lazy_read_ns.fetch_add(dt, std::memory_order_relaxed);
        }
        UpdateMax(residency_.max_read_ns, dt);
    }
    if (!scratch) return done == size;
    const size_t complete = done / kUnitSize;
    if (complete && !background) {
        std::memcpy(dst, scratch + offset, size);
        residency_.coalesced.fetch_add(complete - 1, std::memory_order_relaxed);
    }
    for (size_t i = 0; i < complete; ++i) {
        const size_t idx = (block + i) % SwapCache::kLines;
        auto& line = cache->lines[idx];
        if (line.busy.test_and_set(std::memory_order_acquire)) continue;
        if (cache->tags[block + i].load(std::memory_order_acquire) == tags[i] && line.tag != tags[i]) {
            std::memcpy(cache->data + idx * kUnitSize, scratch + i * kUnitSize, kUnitSize);
            line.tag = tags[i];
            line.speculative = background;
            if (background) residency_.prefetched.fetch_add(1, std::memory_order_relaxed);
        }
        line.busy.clear(std::memory_order_release);
    }
    cache->buffers[buf].clear(std::memory_order_release);
    return complete > 0;
}

void GuestMemory::NoteStorageLatency(uint64_t end_ns, uint64_t duration_ns) {
    if (duration_ns < 20'000'000ull) return;
    const uint64_t delay = duration_ns >= 100'000'000ull ? 1'000'000'000ull :
                           duration_ns >= 40'000'000ull ? 250'000'000ull : 40'000'000ull;
    UpdateMax(write_after_ns_, end_ns + delay);
    residency_.storage_backoffs.fetch_add(1, std::memory_order_relaxed);
}

bool GuestMemory::BackgroundWriteAllowed(uint64_t now_ns, uint64_t free_bytes,
                                         bool transition, bool gameplay) const {
    // The SDK documents a finite fast-write burst shared across the whole title.
    // Count all attempts including cancelled snapshots; do not replenish per scene.
    if (now_ns < write_after_ns_.load(std::memory_order_relaxed) ||
        swap_readers_.load(std::memory_order_acquire) || host_io_active_.load(std::memory_order_acquire))
        return false;
    // Pause background swap writes briefly after a demand swap read so UFS vnode-lock
    // writeback never collides with active streaming read bursts (25 ms avoids starving Flex rotation).
    const uint64_t last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
    if (last_rd != 0u && now_ns >= last_rd && now_ns - last_rd < 25'000'000ull)
        return false;
    if (residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit) {
        const uint64_t denied = platform::MemoryAccount::LastImageDenialNs();
        return free_bytes < (112ull << 20) && denied && now_ns >= denied && now_ns - denied < 250'000'000ull;
    }
    // PS5 UFS fast-write burst stays <= 12 ms/batch up to ~32,000 x 64 KiB (2.0 GiB); crossing
    // 32,000 writes triggers 448 ms FreeBSD UFS bwillwrite() flushes and 208 ms demand read stalls.
    // Pause speculative cold-maintenance writes at 30,500 while DM Free >= 1.5 GiB.
    if (!transition && ColdReserve::StorageCapped(free_bytes, residency_.writes.load(std::memory_order_relaxed))) {
        return false;
    }
    // Storage writes use the lower pressure threshold even during memory-only reclamation.
    if (gameplay && !transition) {
        const uint64_t gameplay_low =
            swap_preallocated_.load(std::memory_order_acquire) ? (kGameplaySwapCapWater >> 20) : 224u;
        return free_bytes < (gameplay_low << 20);
    }
    const uint64_t low = swap_preallocated_.load(std::memory_order_acquire)
                             ? 6144u
                             : (transition ? 1536u : 224u);
    return free_bytes < (low << 20);
}

int GuestMemory::RegisterCleanRoFd(int src_fd, uint64_t generation, const char* src_path) {
    if (src_fd < 0) return -1;
    const uint32_t cur = clean_ro_fd_count_.load(std::memory_order_acquire);
    for (uint32_t i = 0; i < cur && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].src_fd == src_fd && clean_ro_fds_[i].generation == generation) return static_cast<int>(i);
    }
    pthread_mutex_lock(&clean_ro_fd_mtx_);
    const uint32_t n = clean_ro_fd_count_.load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < n && i < kMaxCleanRoFds; ++i) {
        if (clean_ro_fds_[i].src_fd == src_fd && clean_ro_fds_[i].generation == generation) {
            pthread_mutex_unlock(&clean_ro_fd_mtx_);
            return static_cast<int>(i);
        }
    }
    if (n >= kMaxCleanRoFds) {
        pthread_mutex_unlock(&clean_ro_fd_mtx_);
        return -1;
    }
    int dfd = dup(src_fd);
    if (dfd < 0) {
        const int dup_err = errno;
        if (src_path && src_path[0]) {
            dfd = ::open(src_path, O_RDONLY);
        }
        static std::atomic<uint32_t> s_dup_log{0};
        if (s_dup_log.fetch_add(1u, std::memory_order_relaxed) < 4u) {
            platform::Log("memory: clean_ro dup(fd=%d) failed errno=%d -> open(%s)=%d",
                          src_fd, dup_err, (src_path && src_path[0]) ? src_path : "<null>", dfd);
        }
        if (dfd < 0) {
            pthread_mutex_unlock(&clean_ro_fd_mtx_);
            return -1;
        }
    }
    (void)fcntl(dfd, F_SETFD, FD_CLOEXEC);
    clean_ro_fds_[n].dup_fd = dfd;
    clean_ro_fds_[n].src_fd = src_fd;
    clean_ro_fds_[n].generation = generation;
    clean_ro_fd_count_.store(n + 1u, std::memory_order_release);
    pthread_mutex_unlock(&clean_ro_fd_mtx_);
    return static_cast<int>(n);
}

void GuestMemory::NoteCleanRoRead(uint64_t guest_va, size_t bytes, int src_fd, uint64_t generation,
                                  uint64_t src_off, const uint8_t* data, const char* src_path) {
    const size_t inner = guest_va & (kUnitSize - 1u);
    if (!initialized_ || !clean_ro_ || !data || !bytes || bytes > kUnitSize - inner) return;
    if (src_fd < 0 || !generation || src_off > (1ull << 56) - kUnitSize || !PrivateIoSource(data, bytes)) {
        NoteUntrackedRead(bytes, false);
        return;
    }
    LazyRangeSnap lr{};
    const uint64_t page = guest_va - inner;
    if (!FindLazyRangeForVa(page, kUnitSize, &lr)) {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_no_lazy.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const size_t u = lr.first_unit + static_cast<size_t>((page - lr.va) >> kUnitShift);
    if (u >= kTotalUnits) return;
    const int slot = RegisterCleanRoFd(src_fd, generation, src_path);
    if (slot < 0) {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_bad_fd.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    const uint64_t tag = (static_cast<uint64_t>(slot + 1) << 56) | src_off;
    Hash128 h{};
    if (bytes == kUnitSize) {
        h = HashCleanRo64K(data);
    } else {
        if (!clean_ro_fragments_) return;
        auto& frag = clean_ro_fragments_[u % kFragmentSlots];
        if (frag.busy.test_and_set(std::memory_order_acquire)) {
            residency_.ro_gaps.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        const auto serial = frag.writes.load(std::memory_order_acquire);
        if (!inner) {
            frag.unit = u;
            frag.tag = tag;
            frag.next = 0;
            frag.digest = {};
        } else if (frag.unit != u || frag.tag != tag || frag.next != inner || serial != frag.last_write + 1) {
            if (frag.unit == u) frag.unit = kTotalUnits;
            frag.busy.clear(std::memory_order_release);
            residency_.ro_gaps.fetch_add(1, std::memory_order_relaxed);
            return;
        }
        frag.Append(data, bytes);
        frag.last_write = serial;
        const bool complete = frag.next == kUnitSize;
        if (complete) {
            h = frag.digest.Finish();
            frag.unit = kTotalUnits;
        }
        frag.busy.clear(std::memory_order_release);
        if (!complete) return;
    }
    const uint64_t w = LockUnit(u);
    if (static_cast<UnitState>(w & kStateMask) == UnitState::Warm &&
        (!pin_count_ || pin_count_[u].load(std::memory_order_relaxed) <= 1u)) {
        clean_ro_[u] = {tag, h.lo, h.hi};
        SetUnitCleanRo(u, true);
        (bytes == kUnitSize ? residency_.ro_full : residency_.ro_split).fetch_add(1, std::memory_order_relaxed);
    } else {
        residency_.ro_unavailable.fetch_add(1, std::memory_order_relaxed);
        residency_.ro_bad_state.fetch_add(1, std::memory_order_relaxed);
    }
    UnlockUnit(u, w);
}

bool GuestMemory::ReadCleanRo(uint16_t fd_slot, uint64_t file_off, uint8_t* dst, size_t size, bool lazy) {
    if (!dst || size == 0u) return false;
    const uint32_t cnt = clean_ro_fd_count_.load(std::memory_order_acquire);
    if (fd_slot >= cnt || fd_slot >= kMaxCleanRoFds) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const int fd = clean_ro_fds_[fd_slot].dup_fd;
    if (fd < 0) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    const uint64_t t0 = platform::NowNs();
    size_t done = 0;
    while (done < size) {
        const ssize_t r = pread(fd, dst + done, size - done, static_cast<off_t>(file_off + done));
        if (r > 0) {
            done += static_cast<size_t>(r);
        } else if (r < 0 && errno == EINTR) {
            continue;
        } else {
            break;
        }
    }
    const uint64_t dt = platform::NowNs() - t0;
    residency_.clean_ro_reads.fetch_add(1, std::memory_order_relaxed);
    residency_.clean_ro_read_ns.fetch_add(dt, std::memory_order_relaxed);
    if (!lazy) UpdateMax(residency_.max_read_ns, dt);
    if (done != size) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    return true;
}

uint16_t GuestMemory::TryReuseSwap(size_t u, const uint8_t* src) {
    auto* cache = swap_cache_;
    if (!cache) return kFlexSlabMalloc;
    const uint16_t block = cache->by_owner[u % SwapCache::kLines];
    const size_t idx = block % SwapCache::kLines;
    auto& candidate = cache->retired[idx];
    const uint64_t bit = 1ull << (block & 63u);
    if (candidate.block != block || (candidate.tag & SwapCache::kOwnerMask) != u + 1 ||
        (swap_block_used_[block >> 6] & bit)) return kFlexSlabMalloc;
    auto& line = cache->lines[idx];
    if (line.busy.test_and_set(std::memory_order_acquire)) return kFlexSlabMalloc;
    bool exact = line.tag == candidate.tag;
    for (size_t i = 0; exact && i < kUnitSize; i += 16) {
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(cache->data + idx * kUnitSize + i));
        exact = _mm_movemask_epi8(_mm_cmpeq_epi8(a, b)) == 0xffff;
    }
    line.busy.clear(std::memory_order_release);
    if (!exact) {
        candidate.tag = 0;
        return kFlexSlabMalloc;
    }
    swap_block_used_[block >> 6] |= bit;
    swap_block_refcnt_[block] = 1u;
    cache->tags[block].store(candidate.tag, std::memory_order_release);
    candidate.tag = 0;
    residency_.reused_blocks.fetch_add(1, std::memory_order_relaxed);
    return block;
}

void GuestMemory::InitSwapFile() {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    if (swap_fd_ < 0) {
        swap_fd_ = memfd_create("mariachii_cold_swap", 0);
    }
    if (swap_fd_ >= 0) {
        swap_prealloc_blocks_.store(kPreallocSwapBlocks, std::memory_order_release);
        swap_preallocated_.store(true, std::memory_order_release);
    }
#else
    const uint64_t t0 = platform::NowNs();
    if (swap_fd_ < 0) {
        // Keep cold_swap.bin persistent across launches (never O_TRUNC) so UFS extents stay
        // preallocated and buffered pread/pwrite keeps demand swap latency <= 4 ms via FreeBSD cache.
        swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
        swap_o_direct_ = false;
        if (swap_fd_ < 0) return;
    }
    struct stat st {};
    size_t existing_blocks = 0u;
    if (fstat(swap_fd_, &st) == 0 && st.st_size > 0) {
        existing_blocks = std::min<size_t>(static_cast<size_t>(static_cast<uint64_t>(st.st_size) >> kUnitShift),
                                           kPreallocSwapBlocks);
    }
    swap_prealloc_blocks_.store(existing_blocks, std::memory_order_release);
    if (existing_blocks >= 4096u) { // >= 256 MiB already preallocated on disk
        swap_preallocated_.store(true, std::memory_order_release);
    }
    platform::Log("memory: cold_swap.bin opened (%.0f/%.0f MiB preallocated, o_direct=%d in %.2f ms)",
                  static_cast<double>(existing_blocks) / 16.0,
                  static_cast<double>(kPreallocSwapBlocks) / 16.0,
                  swap_o_direct_ ? 1 : 0,
                  static_cast<double>(platform::NowNs() - t0) / 1e6);
#endif
}

void GuestMemory::GrowSwapPreallocStep(uint8_t* zero_chunk, size_t chunk_bytes) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
    (void)zero_chunk;
    (void)chunk_bytes;
#else
    if (swap_fd_ < 0 || !zero_chunk || chunk_bytes < kUnitSize) return;
    const size_t cur_blocks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    if (cur_blocks >= kPreallocSwapBlocks) return;
    if (host_io_active_.load(std::memory_order_acquire) != 0u ||
        swap_readers_.load(std::memory_order_acquire) != 0u) return;
    const uint64_t off = static_cast<uint64_t>(cur_blocks) * kUnitSize;
    const uint64_t rem = static_cast<uint64_t>(kPreallocSwapBlocks - cur_blocks) * kUnitSize;
    const size_t want = static_cast<size_t>(std::min<uint64_t>(chunk_bytes, rem));
    size_t done = 0;
    while (done < want) {
        const ssize_t wr = pwrite(swap_fd_, zero_chunk + done, want - done, static_cast<off_t>(off + done));
        if (wr > 0) done += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const size_t added_blocks = done >> kUnitShift;
    if (added_blocks > 0u) {
        const size_t next_blocks = cur_blocks + added_blocks;
        swap_prealloc_blocks_.store(next_blocks, std::memory_order_release);
        if (next_blocks >= 4096u && !swap_preallocated_.load(std::memory_order_relaxed)) {
            swap_preallocated_.store(true, std::memory_order_release);
        }
        if (next_blocks >= kPreallocSwapBlocks) {
            platform::Log("memory: cold_swap.bin prealloc complete (%.0f MiB)",
                          static_cast<double>(next_blocks) / 16.0);
        }
    }
#endif
}

bool GuestMemory::WriteSwap(uint16_t block, size_t u, const uint8_t* src) {
    const uint64_t start = platform::NowNs();
    if (swap_cache_) swap_cache_->retired[block % SwapCache::kLines].tag = 0;
    if (swap_fd_ < 0) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
        swap_fd_ = memfd_create("mariachii_cold_swap", 0);
#else
        swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
#endif
    }
    const off_t off = static_cast<off_t>(block) * kUnitSize;
    size_t written = 0;
    while (swap_fd_ >= 0 && written < kUnitSize) {
        const ssize_t wr = pwrite(swap_fd_, src + written, kUnitSize - written, off + written);
        if (wr > 0) written += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    if (dt >= 24'000'000ull) NoteStorageLatency(end, dt);
    residency_.writes.fetch_add(1, std::memory_order_relaxed);
    residency_.write_ns.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(residency_.max_write_ns, dt);
    if (written != kUnitSize) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (swap_cache_) {
        const uint64_t owner = (u == kSwapCompUnitSentinel) ? SwapCache::kCompOwner : (u + 1u);
        const uint64_t tag = (++swap_cache_->generation << 20) | owner;
        swap_cache_->tags[block].store(tag, std::memory_order_release);
    }
    return true;
}

bool GuestMemory::WriteSwapRun(uint16_t start_block, const size_t* units, size_t count, const uint8_t* src) {
    if (count == 0u || !units || !src) return false;
    if (count == 1u) return WriteSwap(start_block, units[0], src);
    const uint64_t start = platform::NowNs();
    if (swap_cache_) {
        for (size_t i = 0; i < count; ++i) {
            swap_cache_->retired[(start_block + i) % SwapCache::kLines].tag = 0;
        }
    }
    if (swap_fd_ < 0) {
#if defined(MARIACHII_HOST_BUILD) && !defined(MARIACHII_LINUX_TITLE)
        swap_fd_ = memfd_create("mariachii_cold_swap", 0);
#else
        swap_fd_ = open("/data/mariachii/cold_swap.bin", O_RDWR | O_CREAT, 0600);
#endif
    }
    const off_t off = static_cast<off_t>(start_block) * kUnitSize;
    const size_t total_bytes = count * kUnitSize;
    size_t written = 0;
    while (swap_fd_ >= 0 && written < total_bytes) {
        const ssize_t wr = pwrite(swap_fd_, src + written, total_bytes - written, off + written);
        if (wr > 0) written += static_cast<size_t>(wr);
        else if (wr < 0 && errno == EINTR) continue;
        else break;
    }
    const uint64_t end = platform::NowNs();
    const uint64_t dt = end - start;
    // Only back off on genuine multi-page storage stalls (>= 40 ms total or >= 20 ms/page).
    const uint64_t eff_dt = (dt >= 40'000'000ull) ? dt : (dt / count);
    NoteStorageLatency(end, eff_dt);
    residency_.writes.fetch_add(count, std::memory_order_relaxed);
    residency_.write_ns.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(residency_.max_write_ns, dt);
    if (written != total_bytes) {
        residency_.errors.fetch_add(1, std::memory_order_relaxed);
        return false;
    }
    if (swap_cache_) {
        uint64_t comp_owner = SwapCache::kCompOwner;
        if (units[0] == kSwapCompUnitSentinel) {
            uint32_t rid = (++swap_cache_->comp_run_id) & 0x7FFFFu;
            if (rid == 0u || rid == 0x7FFFFu) rid = (swap_cache_->comp_run_id = 1u);
            comp_owner = SwapCache::kCompOwnerBit | static_cast<uint64_t>(rid);
        }
        for (size_t i = 0; i < count; ++i) {
            const uint64_t owner = (units[i] == kSwapCompUnitSentinel) ? comp_owner : (units[i] + 1u);
            const uint64_t tag = (++swap_cache_->generation << 20) | owner;
            swap_cache_->tags[start_block + i].store(tag, std::memory_order_release);
        }
    }
    return true;
}

uint16_t GuestMemory::AllocSwapBlock() {
    const size_t prealloc_blks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    const size_t limit_blks =
        (swap_preallocated_.load(std::memory_order_relaxed) && prealloc_blks > 0u) ? prealloc_blks : kMaxSwapBlocks;
    const size_t max_words = (limit_blks + 63u) / 64u;
    for (size_t w = 0; w < max_words; ++w) {
        const uint64_t inv = ~swap_block_used_[w];
        if (inv != 0ull) {
            const uint32_t b = static_cast<uint32_t>(__builtin_ctzll(inv));
            const size_t idx = w * 64u + b;
            if (idx >= limit_blks) return kFlexSlabMalloc;
            swap_block_used_[w] |= (1ull << b);
            swap_block_refcnt_[idx] = 1u;
            return static_cast<uint16_t>(idx);
        }
    }
    return kFlexSlabMalloc;
}

uint16_t GuestMemory::AllocSwapRun(size_t count) {
    if (count <= 1u) return AllocSwapBlock();
    const size_t prealloc_blks = swap_prealloc_blocks_.load(std::memory_order_relaxed);
    const size_t limit_blks =
        (swap_preallocated_.load(std::memory_order_relaxed) && prealloc_blks > 0u) ? prealloc_blks : kMaxSwapBlocks;
    if (count > limit_blks) return kFlexSlabMalloc;
    const size_t max_words = (limit_blks + 63u) / 64u;
    size_t run_start = 0u;
    size_t run_len = 0u;
    for (size_t w = 0; w < max_words; ++w) {
        const uint64_t word = swap_block_used_[w];
        if (word == 0ull) {
            if (run_len == 0u) run_start = w * 64u;
            const size_t avail = std::min<size_t>(64u, limit_blks - w * 64u);
            run_len += avail;
            if (run_len >= count) break;
            continue;
        }
        if (word == ~0ull) {
            run_len = 0u;
            continue;
        }
        const size_t bit_limit = std::min<size_t>(64u, limit_blks - w * 64u);
        for (size_t b = 0; b < bit_limit; ++b) {
            if (((word >> b) & 1ull) == 0ull) {
                if (run_len == 0u) run_start = w * 64u + b;
                if (++run_len >= count) break;
            } else {
                run_len = 0u;
            }
        }
        if (run_len >= count) break;
    }
    if (run_len < count || run_start + count > limit_blks) return kFlexSlabMalloc;
    for (size_t i = 0; i < count; ++i) {
        const size_t idx = run_start + i;
        swap_block_used_[idx >> 6] |= (1ull << (idx & 63u));
        swap_block_refcnt_[idx] = 1u;
    }
    return static_cast<uint16_t>(run_start);
}

void GuestMemory::FreeSwapBlock(uint16_t blk) {
    if (blk < kMaxSwapBlocks) {
        if (swap_block_refcnt_[blk] > 1u) {
            --swap_block_refcnt_[blk];
            return;
        }
        swap_block_refcnt_[blk] = 0u;
        if (swap_cache_) {
            const uint64_t tag = swap_cache_->tags[blk].exchange(0, std::memory_order_acq_rel);
            if (tag) {
                const uint64_t owner = tag & SwapCache::kOwnerMask;
                if (owner != 0u && (owner & SwapCache::kCompOwnerBit) == 0ull) {
                    swap_cache_->retired[blk % SwapCache::kLines] = {tag, blk};
                    swap_cache_->by_owner[(owner - 1u) % SwapCache::kLines] = blk;
                }
            }
        }
        swap_block_used_[blk >> 6] &= ~(1ull << (blk & 63u));
    }
}

void GuestMemory::FreeSwapSlot(uint16_t blk, uint32_t size_word) {
    FreeSwapBlock(blk);
    if (IsSwapCompSize(size_word)) {
        const uint32_t off = SwapCompOffset(size_word);
        const uint32_t clen = SwapCompLen(size_word);
        if (off + clen > kUnitSize && static_cast<size_t>(blk) + 1u < kMaxSwapBlocks) {
            FreeSwapBlock(static_cast<uint16_t>(blk + 1u));
        }
    }
}

void* GuestMemory::PackWorkerEntry(void* arg) {
    scePthreadSetaffinity(pthread_self(), 1ull << 12); // Isolated non-SMT CPU 12 (0 interference with Guest Cores 0-5 CPUs 0..11; yields to gpu_thread prio 384)
    scePthreadSetprio(pthread_self(), 710);
    platform::StallWatchdog::SetCurrentThreadName("guest-packer");
    static_cast<GuestMemory*>(arg)->PackWorkerLoop();
    return nullptr;
}

void GuestMemory::SyncMemoryAccount() const {
    const uint64_t raw_dm_units =
        static_cast<uint64_t>(dm_blocks_live_.load(std::memory_order_relaxed)) * kDmBlockUnits +
        standalone_units_.load(std::memory_order_relaxed);
    const uint64_t rel_subs = dm_released_subunits_.load(std::memory_order_relaxed);
    const uint64_t total_dm_units = (raw_dm_units > rel_subs) ? (raw_dm_units - rel_subs) : 0ull;
    const uint64_t free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
    const uint64_t sh = stock_head_.load(std::memory_order_relaxed);
    const uint64_t st = stock_tail_.load(std::memory_order_relaxed);
    const uint64_t stock_cnt = (st >= sh && (st - sh) <= kStockCapacity) ? (st - sh) : 0ull;
    const uint64_t pool_free_bytes = (free_subs + stock_cnt) * kUnitSize;
    const uint64_t total_dm_bytes = total_dm_units * kUnitSize;
    const uint64_t guest_warm_bytes =
        (total_dm_bytes > pool_free_bytes) ? (total_dm_bytes - pool_free_bytes) : 0ull;
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestWarm, guest_warm_bytes);
    platform::MemoryAccount::SetPoolBytes(platform::MemPool::GuestPoolFree, pool_free_bytes);
    platform::MemoryAccount::SetPoolBytes(
        platform::MemPool::FlexPack, flex_slab_bytes_.load(std::memory_order_relaxed) +
            (swap_cache_ ? SwapCache::kBytes : 0u));
}

void GuestMemory::CoolUploadedTextureFastmem(const uint8_t* fastmem_ptr, size_t len) {
    constexpr size_t kMinTexUnitBytes = (kUnitSize * 3u) / 4u; // >= 48 KiB of a 64 KiB unit
    if (fastmem_ptr == nullptr || fastmem_base_ == nullptr || len < kMinTexUnitBytes) return;
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(fastmem_base_);
    const uintptr_t ptr_addr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    if (ptr_addr < base_addr || ptr_addr >= base_addr + kFastmemSize) return;
    const uint64_t gva = static_cast<uint64_t>(ptr_addr - base_addr);
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr) || lr.size < kUnitSize) return;

    const uint64_t end_gva = gva + len;
    const size_t u0 = lr.first_unit + static_cast<size_t>((gva - lr.va) >> kUnitShift);
    const size_t u1 = lr.first_unit + static_cast<size_t>(((end_gva - 1ull) - lr.va) >> kUnitShift);
    if (u1 >= kTotalUnits) return;

    const uint64_t t_now = platform::NowNs();
    const uint32_t now_sec = static_cast<uint32_t>(
        (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;

    // Mark every 64 KiB unit where >= 48 KiB is uploaded GPU texture data so unaligned
    // 64-96 KiB ASTC/BCn textures cool without spilling half-CPU-data mixed units. Release
    // one-shot NoteHostIo park/swap delays (never reused I/O buffers or previously swapped pages).
    for (size_t u = u0; u <= u1; ++u) {
        const uint64_t unit_gva = lr.va + static_cast<uint64_t>(u - lr.first_unit) * kUnitSize;
        const uint64_t seg_lo = (gva > unit_gva) ? gva : unit_gva;
        const uint64_t seg_hi = (end_gva < unit_gva + kUnitSize) ? end_gva : (unit_gva + kUnitSize);
        if (seg_hi <= seg_lo || (seg_hi - seg_lo) < kMinTexUnitBytes) continue;
        if (IsUnitPinned(u)) continue;
        SetUnitTexCold(u, true);
        if ((history_[u].last_io_sec & 0x80000000u) == 0u) {
            const uint32_t ps = park_sec_[u].load(std::memory_order_relaxed);
            if (ps != UINT32_MAX && ps > now_sec) {
                park_sec_[u].store(now_sec, std::memory_order_relaxed);
            }
            if (history_[u].last_swap_sec == 0u) {
                const uint32_t ns = history_[u].no_swap_until.load(std::memory_order_relaxed);
                if (ns > now_sec + 30u) {
                    history_[u].no_swap_until.store(now_sec + 30u, std::memory_order_relaxed);
                }
            }
        }
    }
}

// Caller owns every unit in this batch. No page may become Parked until both
// canonical views are inaccessible. If the second reservation fails, keep the
// physical page live and repair the backing, retrying on the next fault if needed.
bool GuestMemory::ReserveUnitViews(size_t first, size_t count, uint64_t* words, uint8_t* fastmem) {
    void* backing = backing_base_ + first * kUnitSize;
    const bool mapped = std::any_of(words, words + count, [](uint64_t word) {
        return (word & kMissingBackingBit) == 0;
    });
    if (mapped && sceKernelReserveVirtualRange(&backing, count * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize) != 0)
        return false;
    void* fast = fastmem;
    if (!fast || sceKernelReserveVirtualRange(&fast, count * kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize) == 0)
        return true;
    for (size_t k = 0; k < count; ++k) {
        if (words[k] & kMissingBackingBit) continue;
        const int64_t phys = static_cast<int64_t>(words[k] >> kPhysShift) << kUnitShift;
        void* p = backing_base_ + (first + k) * kUnitSize;
        if (sceKernelMapDirectMemory(&p, kUnitSize,
                                     PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                     PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                     PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0)
            words[k] |= kMissingBackingBit;
    }
    return false;
}

void GuestMemory::BeginSceneTransitionReclaim() {
    if (!initialized_ || park_sec_ == nullptr) return;
    CancelPendingPrefetch();
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    const uint64_t now_ns = platform::NowNs();
    const uint32_t trans_sec = static_cast<uint32_t>(
        (now_ns > launch_ns_ ? (now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    size_t expired_cd = 0;
    size_t batch_parked = 0;
    // Preserve recent streaming buffers, including writes concurrent with this
    // traversal. A transition may still compress older buffers in RAM.
    auto recent_io = [&](size_t u) {
        const uint32_t stamp = history_[u].last_io_sec;
        const uint32_t sec = stamp & 0x7fffffffu;
        return sec && sec + ((stamp >> 31) ? 30u : 2u) >= trans_sec;
    };
    for (size_t ri = 0; ri < range_cnt && backing_base_ != nullptr && fastmem_base_ != nullptr; ++ri) {
        const uint64_t lva = ranges[ri].va;
        const size_t lfirst = ranges[ri].first_unit;
        const size_t lcount = ranges[ri].count;
        if (lcount == 0 || lfirst + lcount > kTotalUnits) continue;
        size_t rel = 0;
        while (rel < lcount) {
            pthread_mutex_lock(&park_io_mtx_);
            packer_parking_.store(1u, std::memory_order_seq_cst);
            if (host_io_active_.load(std::memory_order_seq_cst)) {
                packer_parking_.store(0u, std::memory_order_release);
                pthread_mutex_unlock(&park_io_mtx_);
                break;
            }
            const size_t slice_end = (lcount - rel > 512u) ? (rel + 512u) : lcount;
            while (rel < slice_end) {
                const size_t u0 = lfirst + rel;
                if (IsUnitPinned(u0) || park_sec_[u0] == UINT32_MAX) {
                    ++rel;
                    continue;
                }
                uint64_t lw0 = 0;
                if (!TryLockUnit(u0, lw0)) { ++rel; continue; }
                const auto st0 = static_cast<UnitState>(lw0 & kStateMask);
                if (IsUnitPinned(u0) || park_sec_[u0] == UINT32_MAX || recent_io(u0)) {
                    UnlockUnit(u0, lw0);
                    ++rel;
                    continue;
                }
                if (st0 != UnitState::Warm) {
                    if (st0 == UnitState::Parked) {
                        if (park_sec_[u0] != trans_sec) {
                            if (park_sec_[u0] > trans_sec) ++expired_cd;
                            park_sec_[u0] = trans_sec;
                        }
                    } else if (park_sec_[u0] > trans_sec) {
                        park_sec_[u0] = trans_sec;
                        ++expired_cd;
                    }
                    UnlockUnit(u0, lw0);
                    ++rel;
                    continue;
                }
                uint64_t run_words[128];
                run_words[0] = lw0;
                size_t run = 1u;
                while (run < 128u && rel + run < slice_end) {
                    const size_t uk = u0 + run;
                    if (IsUnitPinned(uk) || park_sec_[uk] == UINT32_MAX) break;
                    uint64_t wk = 0;
                    if (!TryLockUnit(uk, wk)) break;
                    if (static_cast<UnitState>(wk & kStateMask) != UnitState::Warm ||
                        IsUnitPinned(uk) || park_sec_[uk] == UINT32_MAX || recent_io(uk)) {
                        UnlockUnit(uk, wk);
                        break;
                    }
                    run_words[run++] = wk;
                }
                const bool parked = ReserveUnitViews(u0, run, run_words, fastmem_base_ + lva + rel * kUnitSize);
                for (size_t k = 0; k < run; ++k) {
                    if (parked) {
                        if (park_sec_[u0 + k] > trans_sec) ++expired_cd;
                        park_sec_[u0 + k] = trans_sec;
                        SetUnitIncompressible(u0 + k, false);
                        const uint64_t pw = (run_words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                        UnlockUnit(u0 + k, pw);
                        ++batch_parked;
                    } else {
                        UnlockUnit(u0 + k, run_words[k]);
                    }
                }
                rel += run;
            }
            packer_parking_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&park_io_mtx_);
        }
    }
    transition_start_sec_.store(trans_sec, std::memory_order_release);
    transition_reset_cursor_.store(1u, std::memory_order_release);
    transition_pass_done_.store(0u, std::memory_order_release);
    scene_transition_reclaim_.store(1u, std::memory_order_release);
    int64_t sphys = -1;
    while (PopStockUnit(&sphys)) {
        FreePhys64K(sphys);
    }
    platform::Log("memory: scene-transition reclaim armed (batch-parked %zu units = %.0f MiB, expired %zu cooldowns, epoch=%u)",
                  batch_parked, static_cast<double>(batch_parked) / 16.0, expired_cd, trans_sec);
}

void GuestMemory::EndSceneTransitionReclaim() {
    if (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
        for (int w = 0; w < 80 &&
                        transition_pass_done_.load(std::memory_order_acquire) == 0u &&
                        pack_thread_running_ &&
                        !stop_stock_.load(std::memory_order_acquire); ++w) {
            usleep(1000);
        }
        if (dm_free_subunits_.load(std::memory_order_relaxed) >= 32u) {
            (void)CompactNearlyEmptyDmBlocks(256u, true, true);
        }
        if (dm_free_subunits_.load(std::memory_order_relaxed) > 256u) {
            (void)ReleaseTrappedDmSubunits(8192u, 256u);
        }
    }
    if (scene_transition_reclaim_.exchange(0u, std::memory_order_acq_rel) != 0u) {
        const uint64_t end_ns = platform::NowNs();
        const uint32_t end_sec = static_cast<uint32_t>(
            (end_ns > launch_ns_ ? (end_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
        transition_end_sec_.store(end_sec, std::memory_order_release);
#ifndef MARIACHII_HOST_BUILD
        ps5_heap_trim();
#endif
        struct ps5_memory_stats ms {};
        if (ps5_memory_query(&ms)) {
            platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            platform::Log("memory: scene-transition reclaim completed | dm_free=%llu MiB largest=%llu MiB blocks=%u(pool=%u MiB) packed=%llu(%.0f MiB RAM, swap=%llu)",
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20),
                          dm_blocks_live_.load(std::memory_order_relaxed),
                          dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                          static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                          static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)));
        }
    }
}

#ifndef MARIACHII_PUBLIC_BUILD
GuestMemory::ColdInventory GuestMemory::CountColdUnits(uint32_t now_sec) const {
    ColdInventory result{};
    // Advisory sample only. Never lock a unit or use these numbers to
    // retire storage. Actual packing rechecks ownership and the snapshot.
    for (size_t u = 0; u < kTotalUnits; ++u) {
        const auto w = unit_table_[u].load(std::memory_order_relaxed);
        const auto state = static_cast<UnitState>(w & kStateMask);
        if (state == UnitState::Warm) ++result.mapped;
        if (state != UnitState::Parked) continue;
        ++result.parked;
        if ((w & (kBusyBit | kSnapshotBit)) || IsUnitPinned(u) ||
            !ColdReserve::Eligible(now_sec, park_sec_[u].load(std::memory_order_relaxed),
                                   history_[u].no_swap_until.load(std::memory_order_relaxed))) {
            ++result.protected_units;
            continue;
        }
        if (IsUnitCleanRo(u)) ++result.file_hints;
        if (IsUnitIncompressible(u) ||
            (large_payload_bits_[u >> 6].load(std::memory_order_relaxed) & (1ull << (u & 63))))
            ++result.poor_fit;
        else
            ++result.candidates;
    }
    return result;
}
#endif

void GuestMemory::LogResidency() {
    const auto& r = residency_;
    auto count = [](const std::atomic<uint64_t>& v) {
        return static_cast<unsigned long long>(v.load(std::memory_order_relaxed));
    };
    auto ms = [&](const std::atomic<uint64_t>& v) { return static_cast<double>(count(v)) / 1e6; };
    // Packer thread only (or after join). Counts include slots awaiting retirement.
    uint64_t payload = 0, holes = 0;
    uint32_t fragmented = 0;
    for (const auto& sl : flex_slabs_) {
        payload += sl.pool.PayloadBytes();
        holes += sl.pool.FreeBytes();
        fragmented += sl.pool.Fragmented();
    }
    const uint64_t metadata = flex_slab_count_ * PackedSlab::kMetadata;
    const uint64_t allocated = flex_slab_count_ * kFlexPackSlabBytes;
#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t now = platform::NowNs();
    const auto inventory = CountColdUnits(static_cast<uint32_t>(
        (now > launch_ns_ ? now - launch_ns_ : 0ull) / 1'000'000'000ull) + 1u);
    platform::Log("memory: 64k units mapped=%u parked=%u protected=%u poor_fit=%u candidates=%u file_hints=%u",
                  inventory.mapped, inventory.parked, inventory.protected_units, inventory.poor_fit,
                  inventory.candidates, inventory.file_hints);
#endif
    platform::Log("memory: file backing full=%llu split=%llu no_source_kib=%llu gaps=%llu unavailable=%llu(nl=%llu fd=%llu st=%llu sb=%llu) changed=%llu",
                  count(r.ro_full), count(r.ro_split), count(r.ro_no_source) >> 10, count(r.ro_gaps),
                  count(r.ro_unavailable), count(r.ro_no_lazy), count(r.ro_bad_fd),
                  count(r.ro_bad_state), count(r.ro_stage_busy), count(r.ro_changed));
    platform::Log("memory: packed slabs=%zu KiB payload=%zu rounding=%zu metadata=%zu holes=%zu fragmented=%u gathered=%llu",
                  allocated >> 10, payload >> 10, (allocated - payload - holes - metadata) >> 10,
                  metadata >> 10, holes >> 10, fragmented, count(r.gathered));
    platform::Log("memory: idle reserve packed=%llu restored_on_demand=%llu relocated=%llu empty_dm_released_mib=%llu",
                  count(r.reserve_units), count(r.reserve_faults), count(r.ram_relocated), count(r.ram_returned) >> 20);
    platform::Log("memory: pressure cumulative shortages=%llu emergency_packed=%llu emergency_spills=%llu "
                  "released64k=%llu remap_errors=%llu | standalone64k=%u flex_slabs=%llu MiB "
                  "reused=%llu image_spills=%llu backoffs=%llu",
                  count(r.shortages), count(r.emergency_packed), count(r.emergency_spills),
                  count(r.released), count(r.partial_remap_failures), standalone_units_.load(std::memory_order_relaxed),
                  count(flex_slab_bytes_) >> 20, count(r.reused_blocks), count(r.image_spills),
                  count(r.storage_backoffs));
    platform::Log("memory: residency cumulative ms fault=%.2f n=%llu max=%.2f pin=%.2f n=%llu bypass=%llu "
                  "lock=%.2f alloc=%.2f map=%.2f zstd=%.2f compact=%.2f lazy=%.2f lazy_lock=%.2f lazy_zstd=%.2f",
                  ms(r.fault_ns), count(r.faults), ms(r.max_fault_ns), ms(r.pin_ns), count(r.pins),
                  count(r.overwritten), ms(r.lock_ns), ms(r.alloc_ns), ms(r.map_ns), ms(r.unpack_ns),
                  ms(r.compact_ns), ms(r.lazy_ns), ms(r.lazy_lock_ns), ms(r.lazy_unpack_ns));
    platform::Log("memory: swap cumulative ms demand=%.2f n=%llu max=%.2f lazy_subset=%.2f n=%llu "
                  "write=%.2f n=%llu max=%.2f coalesced=%llu hit=%llu prefetch=%.2f pages=%llu used=%llu "
                  "warmed=%llu useful=%llu wasted=%llu enq=%llu coal=%llu canc=%llu preempt=%llu throt=%llu "
                  "refault=%llu cancelled=%llu errors=%llu cache=%u MiB | clean_ro discard=%llu read=%llu (%.2f ms)",
                  ms(r.read_ns), count(r.reads), ms(r.max_read_ns), ms(r.lazy_read_ns), count(r.lazy_reads),
                  ms(r.write_ns), count(r.writes), ms(r.max_write_ns), count(r.coalesced), count(r.hits),
                  ms(r.prefetch_ns), count(r.prefetched), count(r.prefetch_hits),
                  count(r.prefetch_warmed), count(r.prefetch_useful), count(r.prefetch_wasted),
                  count(r.prefetch_enqueued), count(r.prefetch_coalesced), count(r.prefetch_cancelled),
                  count(r.prefetch_preempted), count(r.prefetch_throttled),
                  count(r.refaults),
                  count(r.cancelled), count(r.errors), swap_cache_ ? static_cast<unsigned>(SwapCache::kBytes >> 20) : 0u,
                  count(r.clean_ro_discards), count(r.clean_ro_reads), ms(r.clean_ro_read_ns));
}

// Only the packer allocates or reclaims these chains. Readers hold their
// unit lock and retire a slot without releasing the bytes themselves.
size_t GuestMemory::CompactPackedDm(uint8_t* scratch, const LazyRangeSnap* ranges, size_t count, size_t limit) {
    if (!scratch || !ranges || !count || !limit || !packed_dm_bytes_.load(std::memory_order_relaxed)) return 0;
    constexpr uint32_t capacity = PackedSlab::kCapacity * PackedSlab::kChunk;
    size_t from = kMaxFlexPackSlabs, to = kMaxFlexPackSlabs;
    uint32_t space = capacity / 2;
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (!sl.pool.Base() || (sl.dm_phys < 0 && !sl.dm_sub_count) || sl.pool.Empty()) continue;
        if (sl.pool.FreeBytes() >= space) {
            from = i;
            space = sl.pool.FreeBytes();
        }
    }
    if (from == kMaxFlexPackSlabs) return 0;
    // Require room for the entire source. Move into existing holes only,
    // preferring Flex and then the fullest compatible direct slab.
    bool to_direct = true;
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (i == from || !sl.pool.Base() || sl.pool.FreeBytes() < capacity - space) continue;
        const bool direct = sl.dm_phys >= 0 || sl.dm_sub_count;
        if (direct && (sl.pool.Empty() || !to_direct)) continue;
        if (to != kMaxFlexPackSlabs && direct == to_direct &&
            sl.pool.FreeBytes() >= flex_slabs_[to].pool.FreeBytes()) continue;
        to = i;
        to_direct = direct;
    }
    if (to == kMaxFlexPackSlabs) return 0;
    auto& dest = flex_slabs_[to].pool;
    const auto busy = [&] {
        return host_io_active_.load(std::memory_order_acquire) ||
               fault_active_.load(std::memory_order_relaxed) ||
               swap_readers_.load(std::memory_order_acquire) ||
               emergency_reclaim_waiters_.load(std::memory_order_acquire) ||
               external_dm_waiters_.load(std::memory_order_acquire) ||
               scene_transition_reclaim_.load(std::memory_order_acquire);
    };
    size_t moved = 0;
    for (size_t i = 0; i < count; ++i) {
        const auto& r = ranges[i];
        if (r.first_unit >= kTotalUnits || r.count > kTotalUnits - r.first_unit) continue;
        for (size_t n = 0; n < r.count; ++n) {
            if ((n & 255u) == 0 && busy()) return moved;
            const size_t u = r.first_unit + n;
            const uint64_t w = unit_table_[u].load(std::memory_order_acquire);
            const size_t slot = w >> kPhysShift;
            if ((w & (kStateMask | kBusyBit | kSnapshotBit)) != static_cast<uint64_t>(UnitState::Packed) ||
                slot >= kMaxPackedSlots) continue;
            auto& ps = packed_slots_[slot];
            if (ps.slab_idx != from || !ps.size || ps.size > PackedSlab::kMaxPayload ||
                ps.state.load(std::memory_order_acquire) != 1 || IsUnitPinned(u)) continue;
            if (busy()) return moved;
            // Copy outside the unit lock. If a reader took ownership,
            // discard the unpublished copy and leave retirement to the packer.
            const auto* src = PackedSource(ps, scratch, kUnitSize);
            auto* copy = src ? dest.Store(src, ps.size) : nullptr;
            if (!copy) return moved;
            uint64_t expected = w;
            if (!unit_table_[u].compare_exchange_strong(expected, w | kBusyBit,
                                                        std::memory_order_acquire, std::memory_order_relaxed)) {
                dest.Release(copy, ps.size);
                continue;
            }
            if (IsUnitPinned(u) || ps.state.load(std::memory_order_relaxed) != 1) {
                UnlockUnit(u, w);
                dest.Release(copy, ps.size);
                continue;
            }
            auto* old = ps.data;
            ps.data = copy;
            ps.slab_idx = static_cast<uint16_t>(to);
            UnlockUnit(u, w);
            FlexPackFree(old, static_cast<uint16_t>(from), ps.size);
            ++moved;
            if (!flex_slabs_[from].pool.Base() || moved == limit) return moved;
        }
    }
    return moved;
}

size_t GuestMemory::DrainPackedDmToSwapStep(void* dctx_ptr, uint8_t* gather_tmp, uint8_t* comp_tmp,
                                            uint8_t* swap_batch_buf, size_t max_batch,
                                            const LazyRangeSnap* ranges, size_t range_cnt,
                                            uint32_t cur_now_sec, uint64_t dm_free_bytes,
                                            size_t max_slabs, size_t max_units, bool pace_sleep,
                                            bool allow_flex_rotate, bool gameplay) {
    (void)dctx_ptr;
    if (!gather_tmp || !comp_tmp || !swap_batch_buf || !ranges || range_cnt == 0u ||
        max_batch == 0u || max_slabs == 0u || max_units == 0u ||
        !swap_preallocated_.load(std::memory_order_relaxed)) {
        return 0u;
    }
    // slab_kind: 0 = skip, 1 = Direct Memory slab (always drained first),
    // 2 = old Flexible Memory slab (>= 25s old, rotated to compressed swap when Flex headroom is low
    //     so swap-protected pages can compress into zero-DM Flex RAM instead of staying uncompressed).
    uint8_t slab_kind[kMaxFlexPackSlabs]{};
    bool any_cand_slab = false;
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        const auto& sl = flex_slabs_[i];
        if (!sl.pool.Base()) continue;
        const bool is_dm = (sl.dm_phys >= 0 || sl.dm_sub_count > 0u);
        if (is_dm) {
            slab_kind[i] = 1u;
            any_cand_slab = true;
        } else if (allow_flex_rotate &&
                   sl.created_sec + ((dm_free_bytes < (gameplay ? kGameplayColdWater : (5120ull << 20))) ? 15u : 20u) <= cur_now_sec) {
            slab_kind[i] = 2u;
            any_cand_slab = true;
        }
    }
    if (!any_cand_slab) return 0u;

    // Fast read-only pre-scan: identify slabs that actually have swap-eligible payloads and
    // prioritize completely unblockable slabs (blocked_cnt == 0) so they empty 100% and return
    // contiguous 2 MiB Direct/Flex Memory blocks immediately instead of stalling on pinned slabs.
    uint32_t slab_elig_bytes[kMaxFlexPackSlabs]{};
    uint32_t slab_blocked_cnt[kMaxFlexPackSlabs]{};
    for (size_t ri = 0; ri < range_cnt; ++ri) {
        const auto& r = ranges[ri];
        if (r.count == 0u || r.first_unit + r.count > kTotalUnits) continue;
        for (size_t rel = 0; rel < r.count; ++rel) {
            const size_t u = r.first_unit + rel;
            const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(wp & kStateMask) != UnitState::Packed) continue;
            const uint32_t sidx = static_cast<uint32_t>(wp >> kPhysShift);
            if (sidx >= kMaxPackedSlots) continue;
            const uint16_t si = packed_slots_[sidx].slab_idx;
            const uint32_t csz = packed_slots_[sidx].size;
            if (csz == 0u || IsAnySwapSize(csz) || csz > PackedSlab::kMaxPayload ||
                si >= kMaxFlexPackSlabs || slab_kind[si] == 0u) continue;
            if (history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec) {
                ++slab_blocked_cnt[si];
            } else {
                slab_elig_bytes[si] += csz;
            }
        }
    }
    struct DmSlabCand {
        uint16_t idx;
        uint8_t kind;
        uint32_t blocked;
        uint32_t created_sec;
        uint32_t elig_bytes;
    };
    DmSlabCand cands[kMaxFlexPackSlabs]{};
    size_t cand_cnt = 0u;
    for (size_t i = 0; i < kMaxFlexPackSlabs; ++i) {
        if (slab_kind[i] == 0u || slab_elig_bytes[i] == 0u) continue;
        cands[cand_cnt++] = {
            static_cast<uint16_t>(i), slab_kind[i], slab_blocked_cnt[i],
            flex_slabs_[i].created_sec, slab_elig_bytes[i]
        };
    }
    if (cand_cnt == 0u) return 0u;
    std::sort(cands, cands + cand_cnt, [](const DmSlabCand& a, const DmSlabCand& b) {
        if (a.kind != b.kind) return a.kind < b.kind; // DM slabs (1) strictly before Flex slabs (2)
        const bool a_clean = (a.blocked == 0u);
        const bool b_clean = (b.blocked == 0u);
        if (a_clean != b_clean) return a_clean;
        if (a.kind == 2u && a.created_sec != b.created_sec) return a.created_sec < b.created_sec; // Oldest Flex LRU first
        if (a.elig_bytes != b.elig_bytes) return a.elig_bytes < b.elig_bytes;
        return a.idx < b.idx;
    });
    uint8_t target_slab[kMaxFlexPackSlabs]{};
    // Focus strictly on cands[0].kind (DM slabs first; only Flex slabs when no drainable DM
    // slab exists) and limit to a small focused batch so each targeted slab empties completely
    // and immediately returns contiguous 2 MiB DM/Flex memory instead of scattering holes.
    const uint8_t focus_kind = cands[0].kind;
    size_t picked = 0u;
    for (size_t i = 0; i < cand_cnt && picked < max_slabs; ++i) {
        if (cands[i].kind != focus_kind) break;
        target_slab[cands[i].idx] = 1u;
        ++picked;
    }

    constexpr size_t kDrainBlkCap = 8u;
    constexpr size_t kDrainItemCap = 128u;
    const size_t bcap = (max_batch < kDrainBlkCap) ? max_batch : kDrainBlkCap;
    struct DrainItem {
        size_t u = 0;
        uint64_t w = 0;
        uint32_t sidx = 0;
        uint8_t* old_ptr = nullptr;
        uint16_t old_slab = kFlexSlabMalloc;
        uint32_t old_sz = 0;
        uint8_t blk_idx = 0;
        uint32_t off = 0;
    };
    const bool high_writes = residency_.writes.load(std::memory_order_relaxed) >= 20000u;
    const size_t eff_bcap = (pace_sleep && high_writes && bcap > 4u) ? 4u : bcap;
    const size_t stream_cap = eff_bcap * kUnitSize;
    const size_t max_blocks_step = eff_bcap;
    DrainItem items[kDrainItemCap]{};
    size_t item_cnt = 0u;
    size_t stream_off = 0u;
    size_t drained = 0u;
    size_t blocks_flushed = 0u;

    auto interrupted = [&]() -> bool {
        return stop_stock_.load(std::memory_order_acquire) ||
               emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u ||
               external_dm_waiters_.load(std::memory_order_acquire) != 0u ||
               scene_transition_reclaim_.load(std::memory_order_acquire) != 0u ||
               host_io_active_.load(std::memory_order_acquire) != 0u;
    };

    auto flush_batch = [&]() {
        if (item_cnt == 0u || stream_off == 0u) {
            item_cnt = 0u;
            stream_off = 0u;
            return;
        }
        const size_t nblks = (stream_off + kUnitSize - 1u) >> kUnitShift;
        const size_t padded_bytes = nblks * kUnitSize;
        if (stream_off < padded_bytes) {
            std::memset(swap_batch_buf + stream_off, 0, padded_bytes - stream_off);
        }
        const size_t nitems = item_cnt;
        item_cnt = 0u;
        stream_off = 0u;
        const bool abort_all = interrupted();
        uint16_t run_blk = kFlexSlabMalloc;
        bool write_ok = false;
        uint16_t blk_items[kDrainBlkCap]{};
        for (size_t k = 0; k < nitems; ++k) {
            const auto& it = items[k];
            ++blk_items[it.blk_idx];
            if (it.off + it.old_sz > kUnitSize) ++blk_items[it.blk_idx + 1u];
        }
        if (!abort_all) {
            run_blk = AllocSwapRun(nblks);
            if (run_blk != kFlexSlabMalloc) {
                size_t comp_units[kDrainBlkCap]{};
                for (size_t b = 0; b < nblks; ++b) comp_units[b] = kSwapCompUnitSentinel;
                if (WriteSwapRun(run_blk, comp_units, nblks, swap_batch_buf)) {
                    write_ok = true;
                    for (size_t b = 0; b < nblks; ++b) {
                        swap_block_refcnt_[run_blk + b] = blk_items[b];
                    }
                    blocks_flushed += nblks;
                    if (pace_sleep && (nblks >= eff_bcap || (high_writes && nblks >= 2u))) {
                        const bool sustained = residency_.writes.load(std::memory_order_relaxed) >= 16384u;
                        usleep(sustained ? 8000 : 4000);
                    }
                } else {
                    for (size_t b = 0; b < nblks; ++b) FreeSwapBlock(static_cast<uint16_t>(run_blk + b));
                    run_blk = kFlexSlabMalloc;
                }
            }
        }
        for (size_t k = 0; k < nitems; ++k) {
            const auto& it = items[k];
            const uint32_t sz_word = MakeSwapCompSize(it.off, it.old_sz);
            const uint16_t blk = write_ok ? static_cast<uint16_t>(run_blk + it.blk_idx) : kFlexSlabMalloc;
            uint64_t exp = it.w | kSnapshotBit;
            const bool acq = unit_table_[it.u].compare_exchange_strong(
                exp, it.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acq || !write_ok ||
                packed_slots_[it.sidx].state.load(std::memory_order_acquire) != 1u ||
                history_[it.u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec ||
                scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
                if (acq) UnlockUnit(it.u, it.w);
                if (write_ok && blk != kFlexSlabMalloc) FreeSwapSlot(blk, sz_word);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            packed_slots_[it.sidx].data = nullptr;
            packed_slots_[it.sidx].slab_idx = blk;
            packed_slots_[it.sidx].size = sz_word;
            packed_bytes_.fetch_sub(it.old_sz, std::memory_order_relaxed);
            packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
            UnlockUnit(it.u, it.w & ~kReserveRamBit);
            FlexPackFree(it.old_ptr, it.old_slab, it.old_sz);
            ++drained;
        }
    };

    bool stop_scan = false;
    for (size_t ri = 0; ri < range_cnt && !stop_scan; ++ri) {
        const auto& r = ranges[ri];
        if (r.count == 0u || r.first_unit + r.count > kTotalUnits) continue;
        for (size_t rel = 0; rel < r.count; ++rel) {
            if ((rel & 255u) == 0u && interrupted()) {
                stop_scan = true;
                break;
            }
            if (drained + item_cnt >= max_units || (pace_sleep && blocks_flushed >= max_blocks_step)) {
                stop_scan = true;
                break;
            }
            const size_t u = r.first_unit + rel;
            const uint64_t wp = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(wp & kStateMask) != UnitState::Packed) continue;
            const uint32_t sidx = static_cast<uint32_t>(wp >> kPhysShift);
            if (sidx >= kMaxPackedSlots) continue;
            const uint16_t si = packed_slots_[sidx].slab_idx;
            const uint32_t csz = packed_slots_[sidx].size;
            if (csz == 0u || IsAnySwapSize(csz) || csz > PackedSlab::kMaxPayload ||
                si >= kMaxFlexPackSlabs || !target_slab[si]) continue;
            if (history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec) continue;
            if (!BackgroundWriteAllowed(platform::NowNs(), dm_free_bytes, false, gameplay)) {
                stop_scan = true;
                break;
            }
            uint64_t w = 0;
            if (!TryLockUnit(u, w)) continue;
            if (static_cast<UnitState>(w & kStateMask) != UnitState::Packed ||
                static_cast<uint32_t>(w >> kPhysShift) != sidx ||
                packed_slots_[sidx].state.load(std::memory_order_acquire) != 1u ||
                packed_slots_[sidx].slab_idx != si ||
                packed_slots_[sidx].size != csz ||
                history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec) {
                UnlockUnit(u, w);
                continue;
            }
            uint8_t* old_ptr = packed_slots_[sidx].data;
            const uint8_t* csrc = PackedSource(packed_slots_[sidx], gather_tmp, kUnitSize);
            if (!csrc || csz > PackedSlab::kMaxPayload) {
                UnlockUnit(u, w);
                continue;
            }
            std::memcpy(comp_tmp, csrc, csz);
            unit_table_[u].store(w | kSnapshotBit, std::memory_order_release);

            // Continuous stream-packing across the contiguous 512 KiB run (99%+ density,
            // allowing items to cleanly span across adjacent 64 KiB swap blocks).
            const uint32_t aligned = (csz + 15u) & ~15u;
            if (stream_off + aligned > stream_cap || item_cnt >= kDrainItemCap) {
                flush_batch();
                if (pace_sleep && blocks_flushed >= max_blocks_step) {
                    uint64_t exp = w | kSnapshotBit;
                    if (unit_table_[u].compare_exchange_strong(exp, w | kBusyBit,
                                                               std::memory_order_acquire,
                                                               std::memory_order_relaxed)) {
                        UnlockUnit(u, w);
                    }
                    stop_scan = true;
                    break;
                }
            }
            const uint8_t blk_idx = static_cast<uint8_t>(stream_off >> kUnitShift);
            const uint32_t off = static_cast<uint32_t>(stream_off & (kUnitSize - 1u));
            uint8_t* dst = swap_batch_buf + stream_off;
            std::memcpy(dst, comp_tmp, csz);
            if (aligned > csz) std::memset(dst + csz, 0, aligned - csz);
            items[item_cnt++] = {u, w, sidx, old_ptr, si, csz, blk_idx, off};
            stream_off += aligned;
            if (item_cnt >= kDrainItemCap) {
                flush_batch();
                if (pace_sleep && blocks_flushed >= max_blocks_step) {
                    stop_scan = true;
                    break;
                }
            }
        }
    }
    flush_batch();
    return drained;
}

void GuestMemory::PackWorkerLoop() {
    ZSTD_CCtx* cctx = ZSTD_createCCtx();
    ZSTD_DCtx* dctx = ZSTD_createDCtx();
    auto alloc_aligned_4k = [](size_t sz) -> uint8_t* {
        void* p = nullptr;
        return (posix_memalign(&p, 4096u, sz) == 0) ? static_cast<uint8_t*>(p) : nullptr;
    };
    auto* comp_tmp = static_cast<uint8_t*>(std::malloc(ZSTD_compressBound(kUnitSize)));
    auto* gather_tmp = static_cast<uint8_t*>(std::malloc(kUnitSize));
    auto* snapshot = alloc_aligned_4k(kUnitSize);
    constexpr size_t kSwapBatchMax = 8u; // 512 KiB sequential NVMe writes
    auto* swap_batch_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    auto* comp_swap_buf = alloc_aligned_4k(kSwapBatchMax * kUnitSize);
    if (cctx == nullptr || dctx == nullptr || comp_tmp == nullptr || gather_tmp == nullptr ||
        snapshot == nullptr || swap_batch_buf == nullptr || comp_swap_buf == nullptr) {
        std::free(comp_swap_buf);
        std::free(swap_batch_buf);
        std::free(snapshot);
        std::free(gather_tmp);
        if (dctx) ZSTD_freeDCtx(dctx);
        if (cctx) ZSTD_freeCCtx(cctx);
        std::free(comp_tmp);
        return;
    }

    std::vector<size_t> park_cursors(kMaxLazyRanges, 0);
    std::vector<size_t> pack_cursors(kMaxLazyRanges, 0);
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    size_t cached_range_cnt = 0;
    uint64_t cached_ranges_gen = 0;
    struct ps5_memory_stats cached_ms {};
    bool cached_have_ms = false;
    uint64_t last_ms_query_ns = 0;
    size_t range_rr = 0;
    size_t same_range_streak = 0;
    size_t idle_ranges_swept = 0;
    uint32_t last_log_sec = 0;
    uint32_t last_residency_log = 0;
    uint64_t budget_start = 0;
    uint32_t budget_spent = 0;
    uint64_t uncomp_writes = 0;
    uint32_t trans_uncomp_epoch = 0;
    uint32_t trans_uncomp_writes = 0;
    uint32_t comp_idle_streak = 0;
    // Scope pressure history to this worker so a soft restart never inherits another guest's backoff.
    ColdReserve reserve;
    uint64_t next_slab_compaction = 0;
    uint32_t gov_sec = 0u;
    uint64_t gov_refaults = 0u;
    uint64_t gov_unpacks = 0u;
    uint64_t gov_reads = 0u;
    uint32_t cold_maint_extra_age = 0u;
    uint32_t swap_backoff_until = 0u;
    uint32_t cold_maint_backoff_until = 0u;
    bool retry_emergency = false;
    InitSwapFile();
    constexpr size_t kPreallocChunkBytes = 4u * 1024u * 1024u;
    uint8_t* prealloc_zeros = nullptr;
    while (!stop_stock_.load(std::memory_order_acquire)) {
        // Incrementally finish one-time cold_swap.bin extent allocation without ever blocking PackWorkerLoop.
        if (swap_prealloc_blocks_.load(std::memory_order_relaxed) < kPreallocSwapBlocks &&
            emergency_reclaim_waiters_.load(std::memory_order_relaxed) == 0u &&
            external_dm_waiters_.load(std::memory_order_relaxed) == 0u &&
            host_io_active_.load(std::memory_order_acquire) == 0u) {
            if (!prealloc_zeros) {
                prealloc_zeros = alloc_aligned_4k(kPreallocChunkBytes);
                if (prealloc_zeros) std::memset(prealloc_zeros, 0, kPreallocChunkBytes);
            }
            if (prealloc_zeros) {
                GrowSwapPreallocStep(prealloc_zeros, kPreallocChunkBytes);
            }
        } else if (prealloc_zeros && swap_prealloc_blocks_.load(std::memory_order_relaxed) >= kPreallocSwapBlocks) {
            std::free(prealloc_zeros);
            prealloc_zeros = nullptr;
        }
        ReapPackedSlots();

        const uint64_t cur_gen = lazy_ranges_gen_.load(std::memory_order_acquire);
        if (cur_gen != cached_ranges_gen || cached_range_cnt == 0u) {
            cached_range_cnt = SnapshotLazyRanges(ranges.data());
            cached_ranges_gen = cur_gen;
            if (cached_range_cnt > 1u) {
                std::sort(ranges.begin(), ranges.begin() + static_cast<ptrdiff_t>(cached_range_cnt),
                          [](const LazyRangeSnap& a, const LazyRangeSnap& b) {
                              return (a.count != b.count) ? (a.count > b.count) : (a.slot < b.slot);
                          });
            }
        }
        const size_t range_cnt = cached_range_cnt;
        if (range_cnt == 0u) {
            usleep(2000);
            continue;
        }
        const LazyRangeSnap& cur_r = ranges[range_rr % range_cnt];
        const uint64_t lva = cur_r.va;
        const size_t lfirst = cur_r.first_unit;
        const size_t lcount = cur_r.count;
        size_t& park_cursor = park_cursors[cur_r.slot];
        size_t& pack_cursor = pack_cursors[cur_r.slot];
        if (lcount == 0 || lfirst + lcount > kTotalUnits) {
            ++range_rr;
            same_range_streak = 0u;
            usleep(2000);
            continue;
        }

        const uint64_t now_ns = platform::NowNs();
#ifndef MARIACHII_PUBLIC_BUILD
        const uint32_t want_ballast_mib = HOT_PARAM(sim_dm_ballast_mib);
        if (want_ballast_mib != SimDmBallastMiB()) {
            (void)SyncSimDmBallast(want_ballast_mib);
            cached_have_ms = false;
        }
#endif
        const bool need_fresh_ms =
            !cached_have_ms || cur_r.count >= 256u ||
            (now_ns >= last_ms_query_ns + 20'000'000ull) ||
            emergency_reclaim_waiters_.load(std::memory_order_relaxed) != 0u ||
            external_dm_waiters_.load(std::memory_order_relaxed) != 0u;
        if (need_fresh_ms) {
            cached_have_ms = ps5_memory_query(&cached_ms);
            last_ms_query_ns = now_ns;
            SyncMemoryAccount();
            if (cached_have_ms) {
                platform::UpdateCachedDmStats(cached_ms.total_bytes, cached_ms.free_bytes, cached_ms.largest_bytes);
            }
        }
        struct ps5_memory_stats ms = cached_ms;
        const bool have_ms = cached_have_ms;
        const uint32_t elapsed_sec = static_cast<uint32_t>(
            (now_ns > launch_ns_ ? (now_ns - launch_ns_) : 0ull) / 1'000'000'000ull);
        const uint32_t now_sec = elapsed_sec + 1u; // Keep 0 reserved for "not parked"
        if (now_sec >= last_residency_log + 10u) {
            last_residency_log = now_sec;
            LogResidency();
        }
        const uint32_t pmode = packer_mode_.load(std::memory_order_acquire);
        if (pmode == 2u) {
            usleep(500000);
            continue;
        }
        const bool aggressive_pack = (pmode == 1u);
        const bool transition = (scene_transition_reclaim_.load(std::memory_order_acquire) != 0u);
        const bool gameplay = !transition && !aggressive_pack && (elapsed_sec >= 85u ||
            (have_ms && SceneResidency::Early(steady_rendering_.load(std::memory_order_relaxed),
                                             ms.free_bytes, ms.largest_bytes, HOT_PARAM(scene_residency))));
        constexpr uint64_t mib = 1ull << 20;
        constexpr uint64_t kColdMaintWater = 6144ull * mib;    // 6.0 GiB boot/load headroom target
        constexpr uint64_t kCleanRoWater = 6656ull * mib;      // 6.5 GiB boot/load Clean-RO target
        if (now_sec < gov_sec) {
            gov_sec = now_sec;
            gov_refaults = residency_.refaults.load(std::memory_order_relaxed);
            gov_unpacks = unpack_faults_.load(std::memory_order_relaxed);
            gov_reads = residency_.reads.load(std::memory_order_relaxed);
            cold_maint_extra_age = 0u;
            swap_backoff_until = 0u;
            cold_maint_backoff_until = 0u;
        } else if (now_sec >= gov_sec + 10u) {
            const uint64_t cur_ref = residency_.refaults.load(std::memory_order_relaxed);
            const uint64_t cur_unp = unpack_faults_.load(std::memory_order_relaxed);
            const uint64_t cur_rds = residency_.reads.load(std::memory_order_relaxed);
            const uint64_t delta_ref = (cur_ref >= gov_refaults) ? (cur_ref - gov_refaults) : 0u;
            const uint64_t delta_unp = (cur_unp >= gov_unpacks) ? (cur_unp - gov_unpacks) : 0u;
            const uint64_t delta_rds = (cur_rds >= gov_reads) ? (cur_rds - gov_reads) : 0u;
            gov_sec = now_sec;
            gov_refaults = cur_ref;
            gov_unpacks = cur_unp;
            gov_reads = cur_rds;
            // Below 1.5 GiB DM Free, never let normal unpacks freeze cold reclaim for 30s;
            // above 1.5 GiB (both Pro and Fat/Slim gameplay), back off immediately on live churn.
            const bool below_low_dm = have_ms && ms.free_bytes < (1536ull * mib);
            if (delta_ref > 8u || (!below_low_dm && (delta_unp > 32u || delta_rds > 8u))) {
                cold_maint_extra_age = std::min<uint32_t>(below_low_dm ? 10u : 40u, cold_maint_extra_age + 15u);
                swap_backoff_until = now_sec + (below_low_dm ? 8u : 30u);
                cold_maint_backoff_until = now_sec + (below_low_dm ? 8u : 30u);
            } else if (delta_ref > 4u || (!below_low_dm && (delta_unp > 12u || delta_rds > 3u))) {
                cold_maint_extra_age = std::min<uint32_t>(below_low_dm ? 8u : 25u, cold_maint_extra_age + 5u);
                if (swap_backoff_until < now_sec + 8u) swap_backoff_until = now_sec + 8u;
            } else if (delta_ref == 0u && (below_low_dm || (delta_unp == 0u && delta_rds == 0u)) && cold_maint_extra_age > 0u) {
                cold_maint_extra_age = (cold_maint_extra_age >= 5u) ? (cold_maint_extra_age - 5u) : 0u;
            }
        }
        const uint64_t eff_cold_maint_water = gameplay ? kGameplayColdWater : kColdMaintWater;
        const uint64_t eff_clean_ro_water = gameplay ? kGameplayColdExitWater : kCleanRoWater;
        const bool gameplay_cold_needed = UpdateGameplayColdBand(ms.free_bytes, gameplay);
        // Fragmentation alone justifies compaction, not parking the live working set.
        const uint64_t park_water = (transition ? 5120u : gameplay ? 320u : aggressive_pack ? 4096u : 2304u) * mib;
        const uint64_t pack_water = (transition ? 4096u : gameplay ? 320u : aggressive_pack ? 2048u : 1792u) * mib;
        const uint64_t high_water = (transition ? 4352u : gameplay ? 320u : aggressive_pack ? 2304u : 2048u) * mib;
        const bool upper_dm_full = (dm_lower_blocks_live_.load(std::memory_order_relaxed) > 16u);
        const bool low_contig = (ms.largest_bytes < 24ull * 1024 * 1024);
        const uint32_t pool_free_subs_init = dm_free_subunits_.load(std::memory_order_relaxed);
        uint32_t pool_free_subs = pool_free_subs_init;
        // Only run Pass 0 compaction when pool fragmentation is genuinely high, DM/largest is tight,
        // or a loading-screen scene transition is actively compacting old-map blocks.
        const uint32_t waiters = emergency_reclaim_waiters_.load(std::memory_order_acquire);
        const uint32_t ext_waiters = external_dm_waiters_.load(std::memory_order_acquire);
        const bool emerg = (waiters != 0u) || (ext_waiters != 0u);
        if (emerg && ext_waiters == 0u && pool_free_subs >= waiters) {
            usleep(250);
            continue;
        }
        size_t flex_avail_pre = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail_pre);
        auto calc_flex_holes = [&]() -> uint64_t {
            uint64_t holes = 0ull;
            for (size_t fi = 0; fi < kMaxFlexPackSlabs; ++fi) {
                const auto& sl = flex_slabs_[fi];
                if (sl.pool.Base() && sl.dm_phys < 0 && sl.dm_sub_count == 0u) {
                    holes += sl.pool.FreeBytes();
                }
            }
            return holes;
        };
        uint64_t flex_hole_bytes = calc_flex_holes();
        const uint64_t flex_free_above_floor = (flex_avail_pre > 32ull * mib) ? (flex_avail_pre - 32ull * mib) : 0ull;
        uint64_t flex_headroom_bytes = flex_free_above_floor + flex_hole_bytes;
        // Use Flex first, retaining the same headroom for shader compilation and heap fallback.
        const bool boot_flex_precool =
            have_ms && !emerg && !transition && !gameplay && elapsed_sec >= 15u &&
            dm_blocks_live_.load(std::memory_order_relaxed) >= 1792u &&
            flex_avail_pre >= 128ull * mib;
        // When writes are capped, reclaim old, unmapped content without inducing new
        // storage traffic. A recently faulted page or a demand read yields the worker.
        const uint64_t write_count = residency_.writes.load(std::memory_order_relaxed);
        const uint64_t last_read = last_swap_read_ns_.load(std::memory_order_relaxed);
        const bool storage_capped = gameplay && (ms.free_bytes >= kGameplaySwapCapWater ||
                                                 ColdReserve::StorageCapped(ms.free_bytes, write_count));
        const bool idle = reserve.Update(have_ms && gameplay, ms.free_bytes, now_ns,
                                         unpack_faults_.load(std::memory_order_relaxed),
                                         residency_.reserve_faults.load(std::memory_order_relaxed)) &&
            !emerg && elapsed_sec >= 8u &&
            now_ns >= last_read && now_ns - last_read >= ColdReserve::kQuietNs &&
            !swap_readers_.load(std::memory_order_acquire) &&
            !host_io_active_.load(std::memory_order_acquire);
        if (idle && now_ns >= next_slab_compaction && packed_dm_bytes_.load(std::memory_order_relaxed)) {
            const auto before = packed_dm_bytes_.load(std::memory_order_relaxed);
            const size_t moved = CompactPackedDm(gather_tmp, ranges.data(), range_cnt, ColdReserve::kBatch);
            const auto after = packed_dm_bytes_.load(std::memory_order_relaxed);
            residency_.ram_relocated.fetch_add(moved, std::memory_order_relaxed);
            if (after < before) residency_.ram_returned.fetch_add(before - after, std::memory_order_relaxed);
            next_slab_compaction = now_ns + (moved ? 50'000'000ull : ColdReserve::kQuietNs);
        }
        const bool reserve_only = idle && storage_capped &&
            (flex_headroom_bytes >= 2ull * mib ||
             packed_dm_bytes_.load(std::memory_order_relaxed) < ColdReserve::SlabBudget(ms.free_bytes));
        const bool normal_maint =
            have_ms && !emerg && !transition && !storage_capped && elapsed_sec >= 8u &&
            now_sec >= cold_maint_backoff_until &&
            (gameplay ? gameplay_cold_needed : (ms.free_bytes < kCleanRoWater || boot_flex_precool));
        const bool cold_maint = normal_maint || reserve_only;
        const uint64_t flex_rot_thresh = (ms.free_bytes < eff_clean_ro_water) ? (96ull * mib) : (80ull * mib);
        const bool need_flex_rotate =
            have_ms && !emerg && !transition &&
            swap_preallocated_.load(std::memory_order_relaxed) &&
            ms.free_bytes < eff_cold_maint_water &&
            flex_headroom_bytes < flex_rot_thresh &&
            now_sec >= swap_backoff_until &&
            host_io_active_.load(std::memory_order_acquire) == 0u;
        const bool need_dm_drain =
            have_ms && !emerg && !transition && !reserve_only &&
            BackgroundWriteAllowed(now_ns, ms.free_bytes, false, gameplay) &&
            swap_preallocated_.load(std::memory_order_relaxed) &&
            (packed_dm_bytes_.load(std::memory_order_relaxed) > 0u || need_flex_rotate) &&
            now_sec >= swap_backoff_until &&
            host_io_active_.load(std::memory_order_acquire) == 0u;
        const bool texcold_flex_only = false;
        const bool frag_danger = (ms.largest_bytes < 16ull * 1024 * 1024 && ms.free_bytes < 768ull * 1024 * 1024);
        // Give sequential reserve sweeps time to empty adjacent blocks.
        // Repacking each handful of holes moves the very next pages to
        // be compressed. Keep the pressure and transition triggers intact.
        const uint32_t cold_compact_at = reserve_only ? 512u : 128u;
        const bool pool_bloated = (pool_free_subs >= 2048u) ||
                                  (pool_free_subs >= 1024u && (ms.free_bytes < 512ull * 1024 * 1024 || ms.largest_bytes < 32ull * 1024 * 1024)) ||
                                  (upper_dm_full && pool_free_subs >= 512u) ||
                                  (emerg && pool_free_subs >= (ext_waiters != 0u ? 1u : 512u)) ||
                                  (frag_danger && pool_free_subs >= 128u) ||
                                  (cold_maint && pool_free_subs >= cold_compact_at) ||
                                  (transition && pool_free_subs >= 64u);
        if (!emerg) retry_emergency = false;
        if (!have_ms || (!emerg && !transition && !cold_maint && !need_dm_drain &&
            (elapsed_sec < 8u || (ms.free_bytes >= park_water && !pool_bloated && !frag_danger)))) {
            range_rr = 0u;
            same_range_streak = 0u;
            idle_ranges_swept = 0u;
            for (int sl = 0; sl < 50 && !stop_stock_.load(std::memory_order_acquire) &&
                             emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                             external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                             scene_transition_reclaim_.load(std::memory_order_acquire) == 0u; ++sl) {
                usleep(1000);
            }
            continue;
        }
        const uint64_t urgent_water = (gameplay ? 224u : 448u) * mib;
        const bool urgent = emerg || transition || ms.free_bytes < urgent_water;
        const bool critical = emerg || transition || ms.free_bytes < 128u * mib ||
                              (ms.free_bytes < 256u * mib && ms.largest_bytes < 8u * mib);
        const bool force_cold = emerg && retry_emergency;
        if (!emerg && !transition && !critical && host_io_active_.load(std::memory_order_acquire) != 0u) {
            usleep(2000);
            continue;
        }
        if (ext_waiters != 0u || ((emerg || transition || ms.free_bytes < 224ull * 1024 * 1024) && pool_free_subs >= 256u)) {
            int64_t sphys = -1;
            while (PopStockUnit(&sphys)) {
                FreePhys64K(sphys);
            }
            pool_free_subs = dm_free_subunits_.load(std::memory_order_relaxed);
        }
        // Strictly below Guest CPU (600) and GPU (384) during normal play; elevate to 600 on CCX-1
        // during loading-screen transitions and 590 while a faulting guest thread waits on OOM reclaim.
        const int base_pack_prio = emerg ? 590 : (transition ? 600 : (critical ? 610 : (urgent ? 660 : 720)));
        scePthreadSetprio(pthread_self(), base_pack_prio);
        uint64_t pass_parked = 0;
        uint64_t pass_packed = 0;
        uint64_t pass_comp_packed = 0;
        uint64_t pass_compacted = 0;
        const auto keep_warm = [&] {
            const auto reserve_mib = SceneResidency::ParkReserve(
                steady_rendering_.load(std::memory_order_relaxed), ms.largest_bytes,
                HOT_PARAM(scene_residency), HOT_PARAM(dm_park_under_mib));
            return KeepActiveMappings(gameplay, emerg, ms.free_bytes, ms.largest_bytes, reserve_mib);
        };

        // Spill Direct Memory packed slabs first (kind=1), and automatically fall through to
        // oldest cold Flex slabs (kind=2, >= 20s old) whenever Flex headroom < 80 MiB so pinned
        // DM slabs can never deadlock Flex rotation and swap-protected pages always fit in Flex RAM.
        if (need_dm_drain && !keep_warm() && !stop_stock_.load(std::memory_order_acquire)) {
            const uint64_t dm_now_ns = platform::NowNs();
            const uint64_t dm_last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
            const uint64_t pdm_cur = packed_dm_bytes_.load(std::memory_order_relaxed);
            const bool reads_quiet = (dm_last_rd == 0u || dm_now_ns < dm_last_rd ||
                                      dm_now_ns - dm_last_rd >= 50'000'000ull);
            const bool allow_drain_now =
                (reads_quiet || flex_headroom_bytes < (64ull * mib) || pdm_cur > (64ull * mib) ||
                 ms.free_bytes < (1024ull * mib)) &&
                BackgroundWriteAllowed(dm_now_ns, ms.free_bytes, false, gameplay);
            if (allow_drain_now && (pdm_cur > 0u || need_flex_rotate)) {
                const size_t drained = DrainPackedDmToSwapStep(
                    dctx, gather_tmp, comp_tmp, comp_swap_buf, kSwapBatchMax,
                    ranges.data(), range_cnt, now_sec, ms.free_bytes,
                    /*max_slabs=*/need_flex_rotate ? 8u : 4u,
                    /*max_units=*/(pdm_cur > (48ull * mib) || flex_headroom_bytes < (80ull * mib)) ? 192u : 64u,
                    /*pace_sleep=*/true,
                    /*allow_flex_rotate=*/need_flex_rotate,
                    /*gameplay=*/gameplay);
                pass_packed += drained;
                if (drained > 0u) {
                    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail_pre);
                    flex_hole_bytes = calc_flex_holes();
                    flex_headroom_bytes =
                        ((flex_avail_pre > 32ull * mib) ? (flex_avail_pre - 32ull * mib) : 0ull) + flex_hole_bytes;
                    if (ps5_memory_query(&ms)) {
                        platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                    }
                }
            }
        }

        // Pass 0: Gently defragment nearly-empty 2 MiB DmBlocks per pass (only touching Warm pages when critical)
        // so contiguous chunks return to PS5 DM without vm_map TLB-shootdown bursts!
        if (pool_bloated) {
            // Coalesce fragmented 2 MiB DmBlocks via dm_phys_view_base_ (zero syscalls on Parked units!),
            // scaling aggressively when hundreds of MiB of free sub-units are trapped across dense blocks.
            const uint32_t compact_max = emerg ? ((pool_free_subs >= 1024u) ? 32u : 8u)
                                               : (transition ? 384u
                                               : (critical ? ((pool_free_subs >= 4096u) ? 128u : ((pool_free_subs >= 1024u) ? 64u : 24u))
                                                           : (urgent ? ((pool_free_subs >= 4096u) ? 64u : 24u)
                                                                     : (pool_free_subs >= 4096u ? 16u : 4u))));
            pass_compacted = CompactNearlyEmptyDmBlocks(
                reserve_only ? 16u : compact_max,
                !reserve_only && (critical || (urgent && pool_free_subs >= 1024u) || upper_dm_full || low_contig) &&
                    (emerg || transition || host_io_active_.load(std::memory_order_acquire) == 0u),
                critical);
            if (pass_compacted > 0u && ps5_memory_query(&ms)) {
                platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            }
            // When anchored (pinned / non-lazy) DmBlocks hold free sub-units that cannot coalesce into
            // whole 2 MiB blocks, return those free 64 KiB sub-ranges directly to PS5 Direct Memory.
            if (!transition && (ext_waiters != 0u || emerg || frag_danger || cold_maint || ms.free_bytes < 768ull * 1024 * 1024) &&
                dm_free_subunits_.load(std::memory_order_relaxed) > (ext_waiters != 0u ? 0u : (emerg ? 64u : ((frag_danger || cold_maint) ? 128u : 512u)))) {
                const size_t rel_s = ReleaseTrappedDmSubunits(
                    (ext_waiters != 0u || emerg) ? 8192u : (critical || frag_danger ? 4096u : 1024u),
                    ext_waiters != 0u ? 0u : (emerg ? 64u : ((frag_danger || cold_maint) ? 128u : 512u)));
                if (rel_s > 0u && ps5_memory_query(&ms)) {
                    platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                }
            }
        }
        // The reserve pass only visits parked units. It never revokes active mappings.
        if (!emerg && ((!cold_maint && !need_dm_drain) || (!pool_bloated && !reserve_only && keep_warm())) &&
            (!transition || transition_pass_done_.load(std::memory_order_relaxed) != 0u) &&
            ms.free_bytes >= park_water) {
            if (pass_compacted > 0u && now_sec >= last_log_sec + 5u) {
                last_log_sec = now_sec;
                platform::Log("memory: zstd1_packer | dm_free=%llu MiB largest=%llu MiB blocks=%u(pool=%u MiB, comp=%llu) | packed=%llu units (%.0f MiB -> %.0f MiB RAM, zero=%llu swap=%llu) | unpacks=%llu",
                              static_cast<unsigned long long>(ms.free_bytes >> 20),
                              static_cast<unsigned long long>(ms.largest_bytes >> 20),
                              dm_blocks_live_.load(std::memory_order_relaxed),
                              dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                              static_cast<unsigned long long>(compacted_blocks_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                              static_cast<double>(packed_units_.load(std::memory_order_relaxed)) / 16.0,
                              static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                              static_cast<unsigned long long>(packed_zero_units_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)),
                              static_cast<unsigned long long>(unpack_faults_.load(std::memory_order_relaxed)));
            }
            for (int sl = 0; sl < 60 && !stop_stock_.load(std::memory_order_acquire) &&
                             emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                             external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                             (scene_transition_reclaim_.load(std::memory_order_acquire) == 0u ||
                              transition_pass_done_.load(std::memory_order_relaxed) != 0u); ++sl) {
                usleep(1000);
            }
            continue;
        }

        // Pass 1: Park Warm lazy-heap units below park_water in batched 8 MiB runs.
        // Skip Pass 1 during normal loading-screen transitions because BeginSceneTransitionReclaim()
        // already batch-parked 100% of old-map units, so every remaining Warm unit belongs to the
        // incoming map and must stay Warm in RAM!
        const bool low_load_reclaim = !gameplay ? (ms.free_bytes < (2560ull * mib)) : (ms.free_bytes < (1280ull * mib));
        const size_t max_park_chunks = (reserve_only || keep_warm()) ? 0u : emerg ? (force_cold ? 1u : 8u)
                                             : (transition ? ((ms.free_bytes < 512ull * 1024 * 1024) ? 16u : 0u)
                                                           : (critical ? 12u
                                                                       : (urgent ? 8u : ((gameplay && !low_load_reclaim) ? 2u : 4u))));
        size_t park_scanned = 0;
        size_t park_chunks = 0;
        while (park_chunks < max_park_chunks && park_scanned < lcount && !stop_stock_.load(std::memory_order_acquire) &&
               host_io_active_.load(std::memory_order_acquire) == 0u) {
            pthread_mutex_lock(&park_io_mtx_);
            packer_parking_.store(1u, std::memory_order_seq_cst);
            if (host_io_active_.load(std::memory_order_seq_cst) != 0u) {
                packer_parking_.store(0u, std::memory_order_release);
                pthread_mutex_unlock(&park_io_mtx_);
                break;
            }
            if (park_cursor >= lcount) park_cursor = 0;
            const size_t rel0 = park_cursor;
            const size_t cap_run = (!emerg && !transition && !critical && cold_maint) ? 16u : 128u;
            const size_t max_run = (lcount - rel0 < cap_run) ? (lcount - rel0) : cap_run;
            park_cursor += max_run;
            park_scanned += max_run;

            size_t run_start = 0;
            bool parked_any = false;
            auto park_blocked_by_cd = [&](size_t uid) -> bool {
                if (IsUnitPinned(uid) || park_sec_[uid] == UINT32_MAX) return true;
                if (texcold_flex_only && !IsUnitTexCold(uid)) return true;
                return !force_cold && park_sec_[uid] > now_sec;
            };
            while (run_start < max_run) {
                const size_t u0 = lfirst + rel0 + run_start;
                if (park_blocked_by_cd(u0)) {
                    ++run_start;
                    continue;
                }
                const uint64_t w0 = unit_table_[u0].load(std::memory_order_relaxed);
                if (static_cast<UnitState>(w0 & kStateMask) != UnitState::Warm) {
                    ++run_start;
                    continue;
                }
                const bool bump_prio = (base_pack_prio > 599);
                if (bump_prio) {
                    // Allow CPU 5 backup strictly during the ~50 us TryLockUnit critical section so
                    // gpu_thread waking on CPU 12 never delays kBusyBit release, while staying off Guest Cores 4-5.
                    scePthreadSetaffinity(pthread_self(), (1ull << 12) | (1ull << 5));
                    scePthreadSetprio(pthread_self(), 599);
                }
                uint64_t lw0 = 0;
                if (!TryLockUnit(u0, lw0)) {
                    if (bump_prio) {
                        scePthreadSetprio(pthread_self(), base_pack_prio);
                        scePthreadSetaffinity(pthread_self(), 1ull << 12);
                    }
                    ++run_start;
                    continue;
                }
                if (static_cast<UnitState>(lw0 & kStateMask) != UnitState::Warm ||
                    park_blocked_by_cd(u0)) {
                    UnlockUnit(u0, lw0);
                    if (bump_prio) {
                        scePthreadSetprio(pthread_self(), base_pack_prio);
                        scePthreadSetaffinity(pthread_self(), 1ull << 12);
                    }
                    ++run_start;
                    continue;
                }
                uint64_t run_words[128];
                run_words[0] = lw0;
                size_t run = 1;
                while (run < cap_run && run_start + run < max_run) {
                    const size_t uk = u0 + run;
                    if (park_blocked_by_cd(uk)) break;
                    uint64_t wk = 0;
                    if (!TryLockUnit(uk, wk)) break;
                    if (static_cast<UnitState>(wk & kStateMask) != UnitState::Warm ||
                        park_blocked_by_cd(uk)) {
                        UnlockUnit(uk, wk);
                        break;
                    }
                    run_words[run++] = wk;
                }
                const bool parked = ReserveUnitViews(u0, run, run_words, fastmem_base_ + lva + (rel0 + run_start) * kUnitSize);
                for (size_t k = 0; k < run; ++k) {
                    if (parked) {
                        park_sec_[u0 + k] = now_sec;
                        RecordPrefetchWasted(u0 + k);
                        // Any Warm page was mapped RW in fastmem, so prior compressibility is stale.
                        SetUnitIncompressible(u0 + k, false);
                        const uint64_t pw = (run_words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                        UnlockUnit(u0 + k, pw);
                        ++pass_parked;
                        parked_any = true;
                    } else {
                        UnlockUnit(u0 + k, run_words[k]);
                    }
                }
                if (bump_prio) {
                    scePthreadSetprio(pthread_self(), base_pack_prio);
                    scePthreadSetaffinity(pthread_self(), 1ull << 12);
                }
                run_start += run;
            }
            packer_parking_.store(0u, std::memory_order_release);
            pthread_mutex_unlock(&park_io_mtx_);
            if (parked_any) {
                ++park_chunks;
                if (!emerg && !transition && emergency_reclaim_waiters_.load(std::memory_order_relaxed) == 0u) {
                    const bool fast_cold = cold_maint && ms.free_bytes < eff_clean_ro_water;
                    usleep(critical ? 1500 : (fast_cold ? 1500 : (urgent ? 2500 : 6000)));
                }
            }
        }

        // Pass 2: Pack cold Parked pages into PS5 Flexible Memory + 2 MiB Zstd DM slabs
        // in paced batches (or unthrottled zero-syscall sweeps during loading-screen transitions).
        if (transition && transition_reset_cursor_.exchange(0u, std::memory_order_acq_rel) != 0u) {
            for (size_t& pc : pack_cursors) pc = 0;
        }
        const uint32_t trans_sec = transition_start_sec_.load(std::memory_order_acquire);
        const bool pure_boot_precool = boot_flex_precool && ms.free_bytes >= eff_cold_maint_water;
        const uint32_t cold_maint_gen_age =
            ((gameplay && !low_load_reclaim) ? 24u : (low_load_reclaim ? 6u : (pure_boot_precool ? 25u : 10u))) +
            cold_maint_extra_age;
        const uint32_t pack_age = (emerg || transition) ? 0u : (critical ? 5u : (cold_maint ? cold_maint_gen_age : (gameplay ? 50u : (urgent ? 8u : 15u))));
        const size_t max_attempts = reserve_only ? ColdReserve::kBatch : transition ? 32768u : (emerg ? 4096u : (critical ? 2048u : (urgent ? 1024u : (cold_maint ? ((gameplay && !low_load_reclaim) ? 4096u : ((ms.free_bytes < eff_clean_ro_water) ? 8192u : 4096u)) : 384u))));
        const size_t pace_mask = (cold_maint && ms.free_bytes < eff_clean_ro_water) ? 255u : ((urgent || cold_maint) ? 127u : 7u);
        bool cur_emerg = emerg;
        const bool cur_transition = transition;
        auto transition_changed = [&] {
            return (scene_transition_reclaim_.load(std::memory_order_acquire) != 0) != cur_transition ||
                   (cur_transition && (transition_start_sec_.load(std::memory_order_acquire) != trans_sec ||
                                       transition_reset_cursor_.load(std::memory_order_acquire) != 0u));
        };
        uint32_t cur_now_sec = now_sec;
        size_t attempts = 0;
        size_t last_query_attempts = 0;
        size_t flex_avail = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
        size_t scanned_total = 0;
        struct PendingSwap {
            size_t u = 0;
            uint64_t w = 0;
            int64_t phys = -1;
            uint32_t ps = 0;
            bool incompressible = false;
        };
        PendingSwap pending_swaps[kSwapBatchMax]{};
        size_t pending_cnt = 0u;
        constexpr size_t kCompSwapItemCap = 128u;
        struct PendingCompSwap {
            size_t u = 0;
            uint64_t w = 0;
            int64_t phys = -1;
            uint32_t ps = 0;
            uint8_t blk_idx = 0;
            uint32_t off = 0;
            uint32_t len = 0;
        };
        PendingCompSwap pending_comp[kCompSwapItemCap]{};
        size_t pending_comp_cnt = 0u;
        size_t comp_stream_off = 0u;
        const bool cur_high_writes = residency_.writes.load(std::memory_order_relaxed) >= 20000u;
        const size_t eff_swap_batch = (!cur_emerg && !cur_transition && cur_high_writes) ? 4u : kSwapBatchMax;
        const size_t eff_comp_stream_cap = eff_swap_batch * kUnitSize;
        auto alloc_packed_slot = [&]() -> uint32_t {
            for (uint32_t tries = 0; tries < 256u; ++tries) {
                const uint32_t cand = (packed_cursor_++) & (kMaxPackedSlots - 1u);
                if (packed_slots_[cand].state.load(std::memory_order_acquire) == 0u) {
                    return cand;
                }
            }
            return UINT32_MAX;
        };
        auto flush_swap_batch = [&]() {
            if (pending_cnt == 0u) return;
            const size_t n = pending_cnt;
            pending_cnt = 0u;
            const bool abort_all = transition_changed() || stop_stock_.load(std::memory_order_acquire);
            uint16_t blks[kSwapBatchMax]{};
            bool write_ok[kSwapBatchMax]{};
            for (size_t k = 0; k < n; ++k) blks[k] = kFlexSlabMalloc;
            if (!abort_all) {
                const uint16_t run_blk = AllocSwapRun(n);
                if (run_blk != kFlexSlabMalloc) {
                    size_t run_units[kSwapBatchMax]{};
                    for (size_t k = 0; k < n; ++k) {
                        blks[k] = static_cast<uint16_t>(run_blk + k);
                        run_units[k] = pending_swaps[k].u;
                    }
                    if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                        residency_.image_spills.fetch_add(n, std::memory_order_relaxed);
                    if (WriteSwapRun(run_blk, run_units, n, swap_batch_buf)) {
                        for (size_t k = 0; k < n; ++k) write_ok[k] = true;
                        uncomp_writes += n;
                        if (cur_transition) trans_uncomp_writes += static_cast<uint32_t>(n);
                        // Gentle breath after a full 512 KiB batch lets FreeBSD UFS bufdaemon drain
                        // continuously without hitting synchronous bwillwrite() or reader collisions.
                        if (!cur_emerg && n >= eff_swap_batch) {
                            const bool sustained = residency_.writes.load(std::memory_order_relaxed) >= 16384u;
                            usleep(cur_transition ? 2000 : (sustained ? 4000 : 2000));
                        }
                    } else {
                        for (size_t k = 0; k < n; ++k) {
                            FreeSwapBlock(blks[k]);
                            blks[k] = kFlexSlabMalloc;
                        }
                    }
                } else {
                    for (size_t k = 0; k < n; ++k) {
                        const uint16_t sb = AllocSwapBlock();
                        if (sb == kFlexSlabMalloc) break;
                        if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                            residency_.image_spills.fetch_add(1, std::memory_order_relaxed);
                        if (WriteSwap(sb, pending_swaps[k].u, swap_batch_buf + k * kUnitSize)) {
                            blks[k] = sb;
                            write_ok[k] = true;
                            ++uncomp_writes;
                        } else {
                            FreeSwapBlock(sb);
                        }
                    }
                }
            }
            for (size_t k = 0; k < n; ++k) {
                const auto& p = pending_swaps[k];
                uint64_t exp = p.w | kSnapshotBit;
                const bool acq = unit_table_[p.u].compare_exchange_strong(
                    exp, p.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
                if (!acq || !write_ok[k] || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || transition_changed() ||
                    (!force_cold && history_[p.u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec)) {
                    if (acq) {
                        if (!write_ok[k] && !abort_all) park_sec_[p.u] = cur_now_sec + 90u;
                        SetUnitIncompressible(p.u, p.incompressible);
                        UnlockUnit(p.u, p.w);
                    }
                    if (blks[k] != kFlexSlabMalloc) FreeSwapBlock(blks[k]);
                    residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const uint32_t sidx = alloc_packed_slot();
                if (sidx == UINT32_MAX) {
                    SetUnitIncompressible(p.u, p.incompressible);
                    UnlockUnit(p.u, p.w);
                    FreeSwapBlock(blks[k]);
                    continue;
                }
                SetUnitIncompressible(p.u, p.incompressible);
                packed_slots_[sidx].data = nullptr;
                packed_slots_[sidx].slab_idx = blks[k];
                packed_slots_[sidx].size = kSwapSizeMarker;
                packed_slots_[sidx].idle_reserve = false;
                packed_slots_[sidx].state.store(1u, std::memory_order_release);
                park_sec_[p.u] = 0u;
                SetUnitTexCold(p.u, false);
                const uint64_t pw = (static_cast<uint64_t>(sidx) << kPhysShift) |
                                    static_cast<uint64_t>(UnitState::Packed);
                packed_units_.fetch_add(1, std::memory_order_relaxed);
                total_packed_units_.fetch_add(1, std::memory_order_relaxed);
                packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
                UnlockUnit(p.u, pw);
                FreePhys64K(p.phys);
                ++pass_packed;
                if (cur_emerg) {
                    residency_.emergency_packed.fetch_add(1, std::memory_order_relaxed);
                    residency_.emergency_spills.fetch_add(1, std::memory_order_relaxed);
                }
            }
        };
        auto flush_comp_swap_batch = [&]() {
            if (pending_comp_cnt == 0u || comp_stream_off == 0u) {
                pending_comp_cnt = 0u;
                comp_stream_off = 0u;
                return;
            }
            const size_t nblks = (comp_stream_off + kUnitSize - 1u) >> kUnitShift;
            const size_t padded_bytes = nblks * kUnitSize;
            if (comp_stream_off < padded_bytes) {
                std::memset(comp_swap_buf + comp_stream_off, 0, padded_bytes - comp_stream_off);
            }
            const size_t nitems = pending_comp_cnt;
            pending_comp_cnt = 0u;
            comp_stream_off = 0u;
            const bool abort_all = transition_changed() || stop_stock_.load(std::memory_order_acquire);
            uint16_t run_blk = kFlexSlabMalloc;
            bool write_ok = false;
            uint16_t blk_items[kSwapBatchMax]{};
            for (size_t k = 0; k < nitems; ++k) {
                const auto& p = pending_comp[k];
                ++blk_items[p.blk_idx];
                if (p.off + p.len > kUnitSize) ++blk_items[p.blk_idx + 1u];
            }
            if (!abort_all) {
                run_blk = AllocSwapRun(nblks);
                if (run_blk != kFlexSlabMalloc) {
                    size_t comp_units[kSwapBatchMax]{};
                    for (size_t b = 0; b < nblks; ++b) comp_units[b] = kSwapCompUnitSentinel;
                    if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                        residency_.image_spills.fetch_add(nblks, std::memory_order_relaxed);
                    if (WriteSwapRun(run_blk, comp_units, nblks, comp_swap_buf)) {
                        write_ok = true;
                        for (size_t b = 0; b < nblks; ++b) {
                            swap_block_refcnt_[run_blk + b] = blk_items[b];
                        }
                        budget_spent += static_cast<uint32_t>(nblks);
                        if (!cur_emerg && !cur_transition && nblks >= eff_swap_batch) {
                            const bool sustained = residency_.writes.load(std::memory_order_relaxed) >= 16384u;
                            usleep(sustained ? 4000 : 2000);
                        }
                    } else {
                        for (size_t b = 0; b < nblks; ++b) FreeSwapBlock(static_cast<uint16_t>(run_blk + b));
                        run_blk = kFlexSlabMalloc;
                    }
                }
            }
            for (size_t k = 0; k < nitems; ++k) {
                const auto& p = pending_comp[k];
                const uint32_t sz_word = MakeSwapCompSize(p.off, p.len);
                const uint16_t blk = write_ok ? static_cast<uint16_t>(run_blk + p.blk_idx) : kFlexSlabMalloc;
                uint64_t exp = p.w | kSnapshotBit;
                const bool acq = unit_table_[p.u].compare_exchange_strong(
                    exp, p.w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
                if (!acq || !write_ok || IsUnitPinned(p.u) || park_sec_[p.u] != p.ps || transition_changed() ||
                    (!force_cold && history_[p.u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec)) {
                    if (acq) {
                        if (!write_ok && !abort_all) park_sec_[p.u] = cur_now_sec + 90u;
                        SetUnitIncompressible(p.u, false);
                        UnlockUnit(p.u, p.w);
                    }
                    if (write_ok && blk != kFlexSlabMalloc) FreeSwapSlot(blk, sz_word);
                    residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                const uint32_t sidx = alloc_packed_slot();
                if (sidx == UINT32_MAX) {
                    SetUnitIncompressible(p.u, false);
                    UnlockUnit(p.u, p.w);
                    FreeSwapSlot(blk, sz_word);
                    continue;
                }
                SetUnitIncompressible(p.u, false);
                packed_slots_[sidx].data = nullptr;
                packed_slots_[sidx].slab_idx = blk;
                packed_slots_[sidx].size = sz_word;
                packed_slots_[sidx].idle_reserve = false;
                packed_slots_[sidx].state.store(1u, std::memory_order_release);
                park_sec_[p.u] = 0u;
                SetUnitTexCold(p.u, false);
                const uint64_t pw = (static_cast<uint64_t>(sidx) << kPhysShift) |
                                    static_cast<uint64_t>(UnitState::Packed);
                packed_units_.fetch_add(1, std::memory_order_relaxed);
                total_packed_units_.fetch_add(1, std::memory_order_relaxed);
                packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
                UnlockUnit(p.u, pw);
                FreePhys64K(p.phys);
                ++pass_packed;
                ++pass_comp_packed;
            }
        };
        if (cur_emerg || cur_transition || ms.free_bytes < pack_water || cold_maint)
        for (size_t scanned = 0; scanned < lcount && attempts < max_attempts && !stop_stock_.load(std::memory_order_acquire); ++scanned) {
            if ((scanned & 255u) == 0u && transition_changed()) break;
            if (reserve_only && (scanned & 63u) == 0u &&
                (unpack_faults_.load(std::memory_order_relaxed) != reserve.last_faults ||
                 swap_readers_.load(std::memory_order_acquire) ||
                 emergency_reclaim_waiters_.load(std::memory_order_acquire) ||
                 external_dm_waiters_.load(std::memory_order_acquire))) break;
            if (cur_emerg && external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                dm_free_subunits_.load(std::memory_order_relaxed) >=
                    emergency_reclaim_waiters_.load(std::memory_order_acquire)) break;
            if (!cur_emerg && !cur_transition && !critical && host_io_active_.load(std::memory_order_acquire) != 0u) break;
            scanned_total = scanned + 1u;
            if (attempts >= last_query_attempts + (cur_transition ? 256u : 64u)) {
                last_query_attempts = attempts;
                if (!cur_emerg && (emergency_reclaim_waiters_.load(std::memory_order_acquire) > 0u ||
                                   external_dm_waiters_.load(std::memory_order_acquire) > 0u)) {
                    cur_emerg = true;
                    scePthreadSetprio(pthread_self(), 590);
                }
                if (!cur_transition && scene_transition_reclaim_.load(std::memory_order_acquire) != 0u) {
                    // Abort throttled gameplay pass immediately so next iteration resets pack_cursor=0 with max_attempts=32768!
                    break;
                }
                const uint64_t t_now = platform::NowNs();
                cur_now_sec = static_cast<uint32_t>(
                    (t_now > launch_ns_ ? (t_now - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
                (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
                flex_hole_bytes = calc_flex_holes();
                flex_headroom_bytes =
                    ((flex_avail > 32ull * mib) ? (flex_avail - 32ull * mib) : 0ull) + flex_hole_bytes;
                if (ps5_memory_query(&ms)) {
                    platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
                    if (!cur_emerg && !cur_transition && !cold_maint && ms.free_bytes >= high_water) {
                        break;
                    }
                    if (cold_maint && !cur_emerg && ms.free_bytes >= eff_clean_ro_water &&
                        flex_avail < 128ull * mib) {
                        break;
                    }
                }
            }
            if (pack_cursor >= lcount) pack_cursor = 0;
            const size_t u = lfirst + pack_cursor++;
            const bool is_texcold = IsUnitTexCold(u);
            const uint64_t w_peek = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(w_peek & kStateMask) != UnitState::Parked) continue;
            const uint32_t ps = park_sec_[u];
            const bool stale_prev_scene =
                !cur_transition && !cur_emerg && trans_sec != 0u && ps != 0u && ps <= trans_sec &&
                cur_now_sec >= trans_sec + 4u &&
                dm_blocks_live_.load(std::memory_order_relaxed) >= 2048u;
            const uint32_t cur_pack_age =
                (cur_emerg || cur_transition) ? 0u
                : (stale_prev_scene ? 4u : (is_texcold ? (flex_avail >= 36ull * mib ? 2u : 4u) : pack_age));
            if (IsUnitPinned(u) || ps == 0u || ps == UINT32_MAX || cur_now_sec < ps + cur_pack_age) continue;
            if (cur_transition && !cur_emerg && ps > trans_sec) continue;
            if (reserve_only && !ColdReserve::Eligible(
                    cur_now_sec, ps, history_[u].no_swap_until.load(std::memory_order_relaxed))) continue;

            // One background writer, no write queue. Count attempts across passes,
            // including cancelled snapshots. Emergency reclaim is the only override.
            const bool swap_ready = swap_preallocated_.load(std::memory_order_relaxed);
            auto can_spill = [&](bool reuse, bool for_compressed = false) {
                if (reserve_only) return false;
                if ((texcold_flex_only || (!swap_ready && cold_maint && ms.free_bytes >= urgent_water)) && !cur_emerg)
                    return false;
                if (!cur_emerg && !cur_transition && !stale_prev_scene &&
                    cur_now_sec < swap_backoff_until && ms.free_bytes >= urgent_water)
                    return false;
                const bool tex = IsUnitTexCold(u);
                const bool old_scene = cur_transition && ps <= trans_sec &&
                    dm_blocks_live_.load(std::memory_order_relaxed) >= 2304u;
                // Give RAM and zero pages the first chance even at real exhaustion.
                if (cur_emerg) return force_cold && emergency_reclaim_waiters_.load(std::memory_order_acquire);
                if (cur_transition && !old_scene) return false;
                if (!force_cold && history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec)
                    return false;
                const bool tight = ms.free_bytes < 256 * mib;
                // Prioritize high-ROI stream-packed compressed swap (150-220 KiB DM freed per 64 KiB
                // write vs 64 KiB for 1:1 uncompressed spills) across the 30.5k PS5 fast-write budget.
                // Base the 1:1 cap on LIVE uncompressed swap blocks (not lifetime monotonic count) so
                // multi-map transitions never permanently lock out incompressible spills, while bounding
                // per-transition 1:1 spills so compressible pages stream-pack first.
                if (!for_compressed && !tight && ms.free_bytes >= (512ull << 20)) {
                    const uint64_t total_w = residency_.writes.load(std::memory_order_relaxed);
                    if (old_scene) {
                        if (trans_uncomp_epoch != trans_sec) {
                            trans_uncomp_epoch = trans_sec;
                            trans_uncomp_writes = 0u;
                        }
                        if (ms.free_bytes >= (3072ull << 20) || trans_uncomp_writes >= 500u ||
                            uncomp_writes >= 3000u || total_w >= 28500u) {
                            return false;
                        }
                    } else {
                        const uint64_t live_uncomp = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                        const uint64_t uncomp_cap =
                            (elapsed_sec >= 115u && comp_idle_streak >= 3u &&
                             ms.free_bytes < (5888ull << 20) && total_w < 28500u)
                                ? 6000u
                                : 1500u;
                        if (live_uncomp >= uncomp_cap || uncomp_writes >= 6000u || total_w >= 28500u) {
                            return false;
                        }
                    }
                }
                const uint32_t base_age = for_compressed ? (ms.free_bytes < (2560ull << 20) ? 8u : 16u) : 28u;
                // Give old-scene parked pages a 2s survival window before SSD spill so hot shared
                // engine/allocator pages fault back to Warm with 0 SSD writes & 0 cooldown lockout.
                // Pages parked at <= trans_sec that survived untouched past trans_sec + 4s belong to
                // the unloaded previous scene and drain via 2.4x compressed swap immediately without
                // wasting 1:1 uncompressed writes or blowing PS5's ~30k UFS fast-write budget.
                const bool fast_stale_comp = stale_prev_scene && for_compressed;
                const uint32_t age = old_scene ? 2u
                                               : (fast_stale_comp ? 4u
                                                                  : (tex ? (for_compressed ? 24u : 36u)
                                                                         : (tight ? 10u : (base_age + cold_maint_extra_age))));
                if (cur_now_sec < ps + age) return false;
                if (reuse) {
                    if (!swap_cache_) return false;
                    const auto block = swap_cache_->by_owner[u % SwapCache::kLines];
                    const auto& candidate = swap_cache_->retired[block % SwapCache::kLines];
                    return candidate.block == block && (candidate.tag & SwapCache::kOwnerMask) == u + 1;
                }
                const uint64_t t = platform::NowNs();
                if (t - budget_start >= 16'000'000ull) {
                    budget_start = t;
                    budget_spent = 0;
                }
                const unsigned limit = swap_ready ? (old_scene ? 64u : (fast_stale_comp ? 48u : ((tight || tex) ? 32u : 24u)))
                                                  : (old_scene ? 8u : (fast_stale_comp ? 6u : (tight ? 4u : 2u)));
                return budget_spent < limit && !keep_warm() &&
                       BackgroundWriteAllowed(t, ms.free_bytes, cur_transition, gameplay);
            };
            const bool known_incomp = IsUnitIncompressible(u);
            const bool is_clean_ro_hint = (clean_ro_ != nullptr) && IsUnitCleanRo(u);
            const uint32_t clean_ro_age = is_texcold ? 2u : 4u;
            const bool clean_ro_no_swap_ok =
                force_cold || is_texcold || cur_emerg || cur_transition ||
                (history_[u].no_swap_until.load(std::memory_order_relaxed) <= cur_now_sec);
            const bool can_clean_ro =
                is_clean_ro_hint && clean_ro_no_swap_ok &&
                (cur_emerg || cur_transition || cur_now_sec >= ps + clean_ro_age);
            const uint64_t cur_t_ns = platform::NowNs();
            const uint64_t last_rd_ns = last_swap_read_ns_.load(std::memory_order_relaxed);
            const bool swap_active_reads = (last_rd_ns != 0u && cur_t_ns >= last_rd_ns &&
                                            cur_t_ns - last_rd_ns < 250'000'000ull);
            // can_spill(false, true) already enforces BackgroundWriteAllowed (100 ms reader priority).
            // Allow stream-packed compressed swap during transitions too (~2.2-2.6x higher write ROI
            // than 1:1 spills and avoids dumping 300+ MiB into fragmented packed_dm!).
            const bool want_comp_swap =
                swap_ready && !cur_emerg && can_spill(false, true);
            const bool unit_swap_blocked =
                (!force_cold && history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec);
            // Only compact, cold pages may exceed the transient DM allowance.
            const bool dm_burst_mode = !swap_ready || cur_emerg || cur_transition || swap_active_reads;
            const bool write_budget_left =
                residency_.writes.load(std::memory_order_relaxed) < 30200u;
            const uint64_t dm_cur_limit =
                (!swap_ready || cur_emerg) ? (192ull * mib)
                : cur_transition ? (48ull * mib)
                : (dm_burst_mode && !unit_swap_blocked && write_budget_left) ? (16ull * mib)
                : 0ull;
            const uint64_t packed_dm = packed_dm_bytes_.load(std::memory_order_relaxed);
            const uint64_t page_bit = 1ull << (u & 63u);
            if (reserve_only && (large_payload_bits_[u >> 6].load(std::memory_order_relaxed) & page_bit)) continue;
            const bool slab_room = reserve_only && packed_dm < ColdReserve::SlabBudget(ms.free_bytes);
            const bool can_ram_now =
                (flex_avail >= 36ull * mib) || (flex_hole_bytes >= 2ull * mib) || slab_room ||
                (!reserve_only && (!swap_ready || cur_emerg || packed_dm < dm_cur_limit));
            if (!can_clean_ro) {
                if (known_incomp) {
                    if (!can_spill(true) && !can_spill(false)) continue;
                } else if (!can_ram_now && !want_comp_swap && !can_spill(true) && !can_spill(false)) {
                    // Fast lockless peek: still catch zero-cost all-zero pages during write backoffs,
                    // while skipping non-zero pages that cannot enter Flex/DM or swap yet.
                    const int64_t peek_phys = static_cast<int64_t>(w_peek >> kPhysShift) << kUnitShift;
                    const uint8_t* pv = PhysViewPtr(peek_phys);
                    bool maybe_zero = false;
                    if (pv != nullptr) {
                        uint64_t q0 = 1, q1 = 1;
                        std::memcpy(&q0, pv, sizeof(q0));
                        std::memcpy(&q1, pv + (kUnitSize / 2u), sizeof(q1));
                        maybe_zero = (q0 == 0ull && q1 == 0ull);
                    }
                    if (!maybe_zero) continue;
                }
            }
            ++attempts;
            if (!urgent && !critical && !cur_emerg && !cur_transition && (attempts & pace_mask) == 0u) {
                usleep(1000);
            }

            uint64_t w = 0;
            if (!TryLockUnit(u, w)) continue;
            if (static_cast<UnitState>(w & kStateMask) != UnitState::Parked ||
                IsUnitPinned(u) || park_sec_[u] != ps || transition_changed()) {
                UnlockUnit(u, w);
                continue;
            }
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            const uint8_t* src_page = PhysViewPtr(phys);
            bool used_pack_staging = false;
            if (src_page == nullptr) {
                void* sva = pack_staging_;
                if (sceKernelMapDirectMemory(&sva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                             PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
                    UnlockUnit(u, w);
                    continue;
                }
                src_page = pack_staging_;
                used_pack_staging = true;
            }
            uint32_t slot_idx = alloc_packed_slot();
            if (slot_idx == UINT32_MAX) {
                if (used_pack_staging) {
                    void* unmap_va = pack_staging_;
                    sceKernelReserveVirtualRange(&unmap_va, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                }
                UnlockUnit(u, w);
                break;
            }

            std::memcpy(snapshot, src_page, kUnitSize);
            const CleanRoMeta ro_meta =
                (clean_ro_ != nullptr && is_clean_ro_hint && clean_ro_no_swap_ok) ? clean_ro_[u] : CleanRoMeta{};
            if (used_pack_staging) {
                void* unmap_va = pack_staging_;
                sceKernelReserveVirtualRange(&unmap_va, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            // No unit, DM or eviction lock spans Zstd, slab allocation or storage I/O.
            unit_table_[u].store(w | kSnapshotBit, std::memory_order_release);
            bool incompressible = known_incomp;
            uint32_t comp_sz = 0;
            uint8_t* dst_buf = nullptr;
            uint16_t dst_slab = kFlexSlabMalloc;
            bool got_dst = false;
            bool tried_swap = false;
            bool clear_stale_ro = false;
            bool large_payload = false;
            constexpr uint64_t kMaxPackedRamBytes = 3072ull * 1024 * 1024;
            constexpr uint32_t kMaxFlexBlock = PackedSlab::kMaxPayload;
            if (IsAllZero64K(snapshot)) {
                incompressible = false;
                comp_sz = 0;
                got_dst = true;
            } else {
                // Clean read-only discard-and-reload (0 DM, 0 Flex RAM, 0 SSD writes!):
                // verify 128-bit content digest against the raw NUP/spill read before discarding.
                if (ro_meta.tag_off != 0ull) {
                    const Hash128 sh = HashCleanRo64K(snapshot);
                    if (sh.lo == ro_meta.hash_lo && sh.hi == ro_meta.hash_hi) {
                        incompressible = false;
                        comp_sz = kCleanRoMarker;
                        dst_slab = static_cast<uint16_t>((ro_meta.tag_off >> 56) - 1u);
                        dst_buf = reinterpret_cast<uint8_t*>(
                            static_cast<uintptr_t>(ro_meta.tag_off & 0x00FFFFFFFFFFFFFFull));
                        got_dst = true;
                    } else {
                        residency_.ro_changed.fetch_add(1, std::memory_order_relaxed);
                        clear_stale_ro = true;
                    }
                }
                const bool ram_budget_ok =
                    !got_dst && !known_incomp &&
                    (packed_bytes_.load(std::memory_order_relaxed) < kMaxPackedRamBytes);
                if (reserve_only && ram_budget_ok && can_ram_now) {
                    // Optional reclaim must never add a full Zstd decode to a
                    // demand fault. Leave expensive pages alone.
                    static_assert(IdlePage::kLimit + IdlePage::kMaskBytes <= kUnitSize);
                    const uint32_t size = IdlePage::Store(snapshot, comp_tmp, comp_tmp + IdlePage::kLimit);
                    large_payload = !size;
                    if (size) {
                        dst_buf = FlexPackAlloc(comp_tmp, size, &dst_slab, &flex_avail, slab_room);
                        if (dst_buf) {
                            comp_sz = size;
                            got_dst = true;
                        }
                    }
                } else if (!reserve_only && ram_budget_ok && (can_ram_now || want_comp_swap)) {
                    // Use Zstd level 1 during emergency, transitions, and cold maintenance (4-6x faster
                    // on isolated CPU 12 with ~3% size delta) and level 2 for quiet idle sweeps.
                    const int zlevel = (cur_emerg || cur_transition || cold_maint) ? 1 : 2;
                    const size_t zrc = ZSTD_compressCCtx(cctx, comp_tmp, ZSTD_compressBound(kUnitSize),
                                                         snapshot, kUnitSize, zlevel);
                    if (!ZSTD_isError(zrc) && zrc > 0 && zrc <= kMaxFlexBlock) {
                        incompressible = false;
                        const uint32_t zsz = static_cast<uint32_t>(zrc);
                        const uint32_t dm_max_zsz = dm_burst_mode ? 45056u : 20480u;
                        const bool dm_cap_ok =
                            !swap_ready || cur_emerg ||
                            (packed_dm_bytes_.load(std::memory_order_relaxed) < dm_cur_limit && zsz <= dm_max_zsz);
                        const uint32_t cold_dm_max =
                            (!swap_ready || ms.free_bytes < 3584ull * mib) ? 45056u : 36864u;
                        const bool allow_burst =
                            !texcold_flex_only && dm_cap_ok &&
                            (zsz <= kMaxFlexBlock &&
                             (cur_emerg || cur_transition ||
                              (cold_maint && ms.free_bytes < eff_cold_maint_water && zsz <= cold_dm_max) ||
                              (ms.free_bytes < high_water &&
                               (ms.free_bytes >= 512ull * 1024 * 1024 || zsz <= 32768u))));
                        // Reserve the last 96 MiB of zero-DM Flex headroom exclusively for swap-protected
                        // or freshly-parked pages: already-cold swappable pages go straight to 99%-dense
                        // compressed swap (zero double-handling!). Prioritize <= 40 KiB (>= 1.6x) pages
                        // first, then open to all Zstd-compressible pages once high-ROI sweeps finish.
                        const uint64_t cur_w = residency_.writes.load(std::memory_order_relaxed);
                        const uint32_t swap_max_zsz =
                            (cur_emerg || cur_transition || ms.free_bytes < (1536ull << 20) ||
                             cur_w >= 15000u || comp_idle_streak >= 2u)
                                ? kMaxFlexBlock
                                : 40960u;
                        const bool high_roi_comp_swap = want_comp_swap && (zsz <= swap_max_zsz);
                        const uint64_t direct_flex_thresh =
                            (ms.free_bytes < eff_clean_ro_water) ? (160ull * mib) : (96ull * mib);
                        const bool prefer_direct_comp_swap =
                            high_roi_comp_swap && !unit_swap_blocked &&
                            (stale_prev_scene || flex_headroom_bytes < direct_flex_thresh);
                        dst_buf = prefer_direct_comp_swap
                                      ? nullptr
                                      : FlexPackAlloc(comp_tmp, zsz, &dst_slab, &flex_avail, allow_burst);
                        if (dst_buf != nullptr) {
                            comp_sz = zsz;
                            got_dst = true;
                        } else if (high_roi_comp_swap && !transition_changed() &&
                                   unit_table_[u].load(std::memory_order_acquire) == (w | kSnapshotBit)) {
                            // Continuous stream-packing across 512 KiB contiguous swap runs (~99% density):
                            // even 34-56 KiB compressed pages pack back-to-back across 64 KiB boundaries
                            // with zero container-tail waste (cutting compressed SSD writes nearly in half!).
                            const uint32_t aligned = (zsz + 15u) & ~15u;
                            if (comp_stream_off + aligned > eff_comp_stream_cap || pending_comp_cnt >= kCompSwapItemCap) {
                                flush_comp_swap_batch();
                            }
                            const uint8_t blk_idx = static_cast<uint8_t>(comp_stream_off >> kUnitShift);
                            const uint32_t off = static_cast<uint32_t>(comp_stream_off & (kUnitSize - 1u));
                            uint8_t* cdst = comp_swap_buf + comp_stream_off;
                            std::memcpy(cdst, comp_tmp, zsz);
                            if (aligned > zsz) std::memset(cdst + zsz, 0, aligned - zsz);
                            pending_comp[pending_comp_cnt++] = {u, w, phys, ps, blk_idx, off, zsz};
                            comp_stream_off += aligned;
                            if (pending_comp_cnt >= kCompSwapItemCap) {
                                flush_comp_swap_batch();
                            }
                            continue;
                        }
                    } else if (!ZSTD_isError(zrc) && zrc > kMaxFlexBlock) {
                        incompressible = true;
                    }
                }
                if (!got_dst && !transition_changed() &&
                    unit_table_[u].load(std::memory_order_acquire) == (w | kSnapshotBit)) {
                    const uint16_t reuse = can_spill(true) ? TryReuseSwap(u, snapshot) : kFlexSlabMalloc;
                    if (reuse != kFlexSlabMalloc) {
                        comp_sz = kSwapSizeMarker;
                        dst_slab = reuse;
                        got_dst = true;
                    } else if ((incompressible || !swap_ready || cur_emerg || cur_transition) && can_spill(false)) {
                        if (swap_ready && !cur_emerg) {
                            // Pack sequential NVMe pwrite batches (512 KiB below 20k writes, 256 KiB above).
                            if (pending_cnt >= eff_swap_batch) {
                                flush_swap_batch();
                            }
                            std::memcpy(swap_batch_buf + pending_cnt * kUnitSize, snapshot, kUnitSize);
                            pending_swaps[pending_cnt++] = {u, w, phys, ps, incompressible};
                            ++budget_spent;
                            if (pending_cnt >= eff_swap_batch) {
                                flush_swap_batch();
                            }
                            continue;
                        }
                        const uint16_t swap_blk = AllocSwapBlock();
                        if (swap_blk != kFlexSlabMalloc) {
                            ++budget_spent;
                            tried_swap = true;
                            if (!cur_emerg && residency_.writes.load(std::memory_order_relaxed) >= kSpeculativeWriteLimit)
                                residency_.image_spills.fetch_add(1, std::memory_order_relaxed);
                            if (WriteSwap(swap_blk, u, snapshot)) {
                                ++uncomp_writes;
                                comp_sz = kSwapSizeMarker;
                                dst_slab = swap_blk;
                                got_dst = true;
                            } else {
                                FreeSwapBlock(swap_blk);
                            }
                        }
                    }
                }
            }

            // ABA-safe even if a fault reuses the same physical unit. No other
            // thread can restore kSnapshotBit after taking the unit lock.
            uint64_t expected = w | kSnapshotBit;
            const bool acquired = unit_table_[u].compare_exchange_strong(
                expected, w | kBusyBit, std::memory_order_acquire, std::memory_order_relaxed);
            if (!acquired || IsUnitPinned(u) || park_sec_[u] != ps || transition_changed() ||
                (!force_cold && (comp_sz == kSwapSizeMarker || comp_sz == kCleanRoMarker) &&
                 history_[u].no_swap_until.load(std::memory_order_relaxed) > cur_now_sec)) {
                if (acquired) {
                    if (clear_stale_ro && clean_ro_ != nullptr) {
                        clean_ro_[u].tag_off = 0ull;
                        SetUnitCleanRo(u, false);
                    }
                    UnlockUnit(u, w);
                }
                if (comp_sz == kSwapSizeMarker) FreeSwapBlock(dst_slab);
                if (dst_buf && comp_sz != kCleanRoMarker) FlexPackFree(dst_buf, dst_slab, comp_sz);
                residency_.cancelled.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            if (clear_stale_ro && clean_ro_ != nullptr) {
                clean_ro_[u].tag_off = 0ull;
                SetUnitCleanRo(u, false);
            }
            SetUnitIncompressible(u, incompressible);
            if (!got_dst) {
                if (large_payload)
                    large_payload_bits_[u >> 6].fetch_or(page_bit, std::memory_order_relaxed);
                if (tried_swap) park_sec_[u] = cur_now_sec + 90u;
                UnlockUnit(u, w);
                continue;
            }
            packed_slots_[slot_idx].data = dst_buf;
            packed_slots_[slot_idx].slab_idx = dst_slab;
            packed_slots_[slot_idx].size = comp_sz;
            packed_slots_[slot_idx].idle_reserve = reserve_only;
            packed_slots_[slot_idx].state.store(1u, std::memory_order_release);

            // All virtual views (backing_base_, fastmem_base_, pack_staging_) are already reserved — return to 2 MiB DmBlock!
            park_sec_[u] = 0u;
            SetUnitTexCold(u, false);
            const uint64_t packed_w = (static_cast<uint64_t>(slot_idx) << kPhysShift) |
                                      (reserve_only ? kReserveRamBit : 0u) |
                                      static_cast<uint64_t>(UnitState::Packed);
            packed_units_.fetch_add(1, std::memory_order_relaxed);
            total_packed_units_.fetch_add(1, std::memory_order_relaxed);
            if (comp_sz == 0) {
                packed_zero_units_.fetch_add(1, std::memory_order_relaxed);
            } else if (comp_sz == kCleanRoMarker) {
                packed_clean_ro_units_.fetch_add(1, std::memory_order_relaxed);
                residency_.clean_ro_discards.fetch_add(1, std::memory_order_relaxed);
            } else if (comp_sz == kSwapSizeMarker) {
                packed_swap_units_.fetch_add(1, std::memory_order_relaxed);
                live_uncomp_swap_units_.fetch_add(1, std::memory_order_relaxed);
            } else {
                packed_bytes_.fetch_add(comp_sz, std::memory_order_relaxed);
                ++pass_comp_packed;
            }
            UnlockUnit(u, packed_w);
            FreePhys64K(phys);
            ++pass_packed;
            if (reserve_only) residency_.reserve_units.fetch_add(1, std::memory_order_relaxed);
            if (cur_emerg) {
                residency_.emergency_packed.fetch_add(1, std::memory_order_relaxed);
                if (comp_sz == kSwapSizeMarker) residency_.emergency_spills.fetch_add(1, std::memory_order_relaxed);
                // A boosted packer must yield to the guest as soon as a batch is available.
                if ((pass_packed & 7u) == 0) usleep(250);
            }
            if (cur_transition && (pass_packed & 255u) == 0u &&
                dm_free_subunits_.load(std::memory_order_relaxed) >= 128u) {
                pass_compacted += CompactNearlyEmptyDmBlocks(16u, true, true);
            }
        }
        flush_swap_batch();
        flush_comp_swap_batch();
        if (normal_maint && !cur_emerg && !cur_transition && lcount >= 16384u && elapsed_sec >= 55u) {
            if (pass_comp_packed >= 128u) {
                comp_idle_streak = 0u;
            } else if (scanned_total >= lcount || attempts >= max_attempts) {
                if (comp_idle_streak < 12u) ++comp_idle_streak;
            }
        }

        // Second-chance DM drain / cold Flex rotation if Pass 2 did not hit a storage backoff.
        if (!reserve_only) {
            const uint64_t dm_now_ns = platform::NowNs();
            const uint64_t dm_last_rd = last_swap_read_ns_.load(std::memory_order_relaxed);
            const uint64_t pdm_cur = packed_dm_bytes_.load(std::memory_order_relaxed);
            const bool reads_quiet = (dm_last_rd == 0u || dm_now_ns < dm_last_rd ||
                                      dm_now_ns - dm_last_rd >= 50'000'000ull);
            const bool do_flex = ms.free_bytes < eff_cold_maint_water &&
                                 flex_headroom_bytes < (80ull * mib);
            const bool allow_drain_now =
                (reads_quiet || flex_headroom_bytes < (64ull * mib) || pdm_cur > (32ull * mib) ||
                 ms.free_bytes < (1024ull * mib)) &&
                BackgroundWriteAllowed(dm_now_ns, ms.free_bytes, false, gameplay);
            if (allow_drain_now && !keep_warm() && !stop_stock_.load(std::memory_order_acquire) &&
                !cur_emerg && !cur_transition && !transition_changed() &&
                swap_preallocated_.load(std::memory_order_relaxed) &&
                (pdm_cur > 0u || do_flex) &&
                cur_now_sec >= swap_backoff_until &&
                host_io_active_.load(std::memory_order_acquire) == 0u &&
                emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                external_dm_waiters_.load(std::memory_order_acquire) == 0u) {
                const size_t drained = DrainPackedDmToSwapStep(
                    dctx, gather_tmp, comp_tmp, comp_swap_buf, kSwapBatchMax,
                    ranges.data(), range_cnt, cur_now_sec, ms.free_bytes,
                    /*max_slabs=*/do_flex ? 8u : 4u,
                    /*max_units=*/(pdm_cur > (48ull * mib) || flex_headroom_bytes < (80ull * mib)) ? 192u : 64u,
                    /*pace_sleep=*/true,
                    /*allow_flex_rotate=*/do_flex,
                    /*gameplay=*/gameplay);
                pass_packed += drained;
            }
        }

        // Only override working-set protection after a failed reclaim pass with
        // real allocation waiters. Hardware aliases and active pins always win.
        const bool cur_ext_wait = external_dm_waiters_.load(std::memory_order_acquire) != 0u;
        retry_emergency = cur_emerg && pass_packed == 0 &&
                          (emergency_reclaim_waiters_.load(std::memory_order_acquire) != 0u || cur_ext_wait);
        if (transition_changed()) continue;

        // Immediately coalesce newly freed 64 KiB sub-units from Pass 2 into released 2 MiB DM blocks
        // during transitions, critical pressure, or cold_maint instead of leaving hundreds of MiB trapped.
        // During gentle cold_maint (>= 512 MiB free & >= 24 MiB largest), avoid touching Warm units
        // (allow_warm=false) to eliminate guest CPU lock contention; ReleaseTrappedDmSubunits frees 64K holes.
        const bool batch_done = reserve_only && scanned_total >= lcount && attempts < max_attempts;
        if (((!reserve_only && pass_packed >= 16u) || batch_done || cur_transition || cur_ext_wait) &&
            (cur_transition || critical || cur_emerg || cold_maint) &&
            dm_free_subunits_.load(std::memory_order_relaxed) >= (cur_ext_wait ? 1u : (cur_transition ? 32u : (cold_maint ? 128u : 512u)))) {
            const bool allow_warm_compact =
                cur_transition || cur_emerg || critical || ms.free_bytes < 512ull * mib ||
                ms.largest_bytes < 24ull * mib;
            pass_compacted += CompactNearlyEmptyDmBlocks(
                cur_transition ? 256u : (cold_maint ? 8u : 64u),
                !reserve_only && allow_warm_compact && (cur_transition || cur_emerg || host_io_active_.load(std::memory_order_acquire) == 0u),
                cur_transition || critical || cur_emerg);
        }
        const bool trans_heavy_pool =
            cur_transition && dm_blocks_live_.load(std::memory_order_relaxed) >= 2304u &&
            ms.free_bytes < 3328ull * 1024 * 1024;
        if (((!cur_transition && (cur_ext_wait || cur_emerg || critical || (cold_maint && (!reserve_only || batch_done)) ||
                                   ms.free_bytes < 768ull * 1024 * 1024)) ||
             trans_heavy_pool) &&
            dm_free_subunits_.load(std::memory_order_relaxed) > (cur_ext_wait ? 0u : (cur_emerg ? 64u : ((trans_heavy_pool || cold_maint) ? 128u : 512u)))) {
            (void)ReleaseTrappedDmSubunits(
                (cur_ext_wait || cur_emerg || trans_heavy_pool) ? 8192u : 4096u,
                cur_ext_wait ? 0u : (cur_emerg ? 64u : ((trans_heavy_pool || cold_maint) ? 128u : 512u)));
        }
        if (transition && transition_reset_cursor_.load(std::memory_order_acquire) == 0u &&
            (scanned_total >= lcount || (pass_packed == 0u && pass_compacted == 0u))) {
            transition_pass_done_.store(1u, std::memory_order_release);
            if (pass_packed == 0u && pass_compacted == 0u) {
                for (int sl = 0; sl < 20 && !stop_stock_.load(std::memory_order_acquire) &&
                                 emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                                 external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                                 scene_transition_reclaim_.load(std::memory_order_acquire) != 0u; ++sl) {
                    usleep(1000);
                }
            }
        }

        if (urgent && (!emerg || !retry_emergency)) ps5_heap_trim();
        if (retry_emergency) usleep(250);
        if (((pass_packed > 0 || pass_parked > 0 || pass_compacted > 0) && now_sec >= last_log_sec + 5u) ||
            now_sec >= last_log_sec + 10u) {
            last_log_sec = now_sec;
            ps5_heap_trim();
            if (ps5_memory_query(&ms)) {
                cached_ms = ms;
                cached_have_ms = true;
                last_ms_query_ns = platform::NowNs();
                platform::UpdateCachedDmStats(ms.total_bytes, ms.free_bytes, ms.largest_bytes);
            }
            (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
            struct ps5_heap_stats hs {};
            ps5_heap_stats(&hs);
            platform::Log("memory: zstd1_packer | dm_free=%llu MiB largest=%llu MiB flex=%zu MiB heap=%zu/%zu MiB blocks=%u(pool=%u MiB, comp=%llu) | packed=%llu units (%.0f MiB -> %.0f MiB RAM, dm=%llu MiB, zero=%llu ro=%llu swap=%llu uw=%llu) | unpacks=%llu",
                          static_cast<unsigned long long>(ms.free_bytes >> 20),
                          static_cast<unsigned long long>(ms.largest_bytes >> 20),
                          flex_avail >> 20,
                          hs.in_use_bytes >> 20,
                          hs.mapped_bytes >> 20,
                          dm_blocks_live_.load(std::memory_order_relaxed),
                          dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                          static_cast<unsigned long long>(compacted_blocks_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                          static_cast<double>(packed_units_.load(std::memory_order_relaxed)) / 16.0,
                          static_cast<double>(packed_bytes_.load(std::memory_order_relaxed)) / (1024.0 * 1024.0),
                          static_cast<unsigned long long>(packed_dm_bytes_.load(std::memory_order_relaxed) >> 20),
                          static_cast<unsigned long long>(packed_zero_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_clean_ro_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(packed_swap_units_.load(std::memory_order_relaxed)),
                          static_cast<unsigned long long>(uncomp_writes),
                          static_cast<unsigned long long>(unpack_faults_.load(std::memory_order_relaxed)));
        }
        if (pass_parked > 0u || pass_packed > 0u || pass_compacted > 0u) {
            idle_ranges_swept = 0u;
            // Give multi-GiB primary heaps proportional turns instead of spending 55s cycling
            // through hundreds of tiny 1-4 MiB MapPhysicalMemory ranges at 80 ms each.
            const size_t max_streak = (cur_r.count >= 16384u) ? 64u : ((cur_r.count >= 4096u) ? 16u : 1u);
            if (same_range_streak + 1u < max_streak) {
                ++same_range_streak;
            } else {
                ++range_rr;
                same_range_streak = 0u;
            }
            // Do not incur an 80 ms stall after touching a tiny (< 16 MiB) range with few units.
            if (cur_r.count < 256u && pass_parked + pass_packed < 64u) {
                usleep(1000);
                continue;
            }
        } else {
            ++range_rr;
            same_range_streak = 0u;
            ++idle_ranges_swept;
            if (idle_ranges_swept < range_cnt) {
                if ((idle_ranges_swept & 15u) == 0u) usleep(500);
                continue;
            }
            idle_ranges_swept = 0u;
        }
        const int sleep_ticks = (emerg || transition) ? 0
                              : (critical ? 2
                              : (urgent ? 3
                              : (cold_maint ? ((pass_parked > 0u || pass_packed > 0u || pass_compacted > 0u) ? 2 : 30)
                                            : 16)));
        for (int sl = 0; sl < sleep_ticks && !stop_stock_.load(std::memory_order_acquire) &&
                         emergency_reclaim_waiters_.load(std::memory_order_acquire) == 0u &&
                         external_dm_waiters_.load(std::memory_order_acquire) == 0u &&
                         scene_transition_reclaim_.load(std::memory_order_acquire) == 0u; ++sl) {
            usleep(5000);
        }
    }
    std::free(prealloc_zeros);
    std::free(comp_swap_buf);
    std::free(swap_batch_buf);

    ZSTD_freeDCtx(dctx);
    ZSTD_freeCCtx(cctx);
    std::free(gather_tmp);
    std::free(comp_tmp);
    std::free(snapshot);
}

bool GuestMemory::AllocateDirectUnitFallback(int64_t* out_phys) {
    platform::ScopedSignalSafeStallNote stall_note(platform::StallWaitKind::DmFallbackWait);
    int32_t rc = -1;
    bool armed_emerg = false;
    // Wait up to ~1.5 s with zero reclaim progress (and ~8.0 s hard cap while PackWorkerLoop is
    // actively freeing 64 KiB sub-units into FlexPackPool or swap) so concurrent warm-cache load
    // faults never time out prematurely while hundreds of MiB of Flex RAM remain free.
    const uint64_t start = platform::NowNs();
    uint64_t progress = start;
    uint64_t last_total_packed = total_packed_units_.load(std::memory_order_relaxed);
    uint64_t last_compacted = compacted_blocks_.load(std::memory_order_relaxed);
    uint64_t last_stock_tail = stock_tail_.load(std::memory_order_relaxed);
    for (int attempt = 0; ; ++attempt) {
        int64_t phys = 0;
        if (attempt > 0 && PopStockUnit(&phys)) {
            if (armed_emerg) emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_release);
            *out_phys = phys;
            return true;
        }
        // Try 2 MiB block first, then immediately fall back to 64 KiB on the very first attempt
        // so fragmented DM never causes 40 ms / 80 ms sleep stalls on page faults or romfs reads!
        if (AllocPhys64KBatch(&phys, 1u, /*allow_64k_fallback=*/true, &rc) == 1u) {
            if (armed_emerg) emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_release);
            *out_phys = phys;
            return true;
        }
        if (rc == EAGAIN && attempt < 200) {
            const struct timespec ts{0, 50000};
            nanosleep(&ts, nullptr);
            continue;
        }
        // Only count a Direct Memory shortage on real ENOMEM, never on refill lock contention (EAGAIN).
        if (!armed_emerg && rc != EAGAIN) {
            armed_emerg = true;
            residency_.shortages.fetch_add(1, std::memory_order_relaxed);
            emergency_reclaim_waiters_.fetch_add(1u, std::memory_order_acq_rel);
        }
        const uint64_t cur_total_packed = total_packed_units_.load(std::memory_order_relaxed);
        const uint64_t cur_compacted = compacted_blocks_.load(std::memory_order_relaxed);
        const uint64_t cur_stock_tail = stock_tail_.load(std::memory_order_relaxed);
        if (cur_total_packed != last_total_packed || cur_compacted != last_compacted ||
            cur_stock_tail != last_stock_tail) {
            last_total_packed = cur_total_packed;
            last_compacted = cur_compacted;
            last_stock_tail = cur_stock_tail;
            progress = platform::NowNs();
        }
        const uint64_t now = platform::NowNs();
        if (now - start >= 8'000'000'000ull || now - progress >= 1'500'000'000ull) break;
        const struct timespec wait{0, now - progress < 50'000'000ull ? 250000L : 5000000L};
        nanosleep(&wait, nullptr);
    }
    if (armed_emerg) {
        emergency_reclaim_waiters_.fetch_sub(1u, std::memory_order_release);
    }
    static std::atomic<bool> logged{false};
    if (!logged.exchange(true, std::memory_order_relaxed)) {
        struct ps5_memory_stats ms {};
        const bool have_ms = ps5_memory_query(&ms);
        size_t flex_avail = 0;
        (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
        platform::Log("memory: FAIL | direct memory exhausted (rc=0x%x dm_free=%llu MiB largest=%llu MiB flex=%zu MiB blocks=%u pool=%u MiB packed=%llu total_packed=%llu host_io=%u)",
                      static_cast<unsigned>(rc),
                      have_ms ? static_cast<unsigned long long>(ms.free_bytes >> 20) : 0ull,
                      have_ms ? static_cast<unsigned long long>(ms.largest_bytes >> 20) : 0ull,
                      flex_avail >> 20,
                      dm_blocks_live_.load(std::memory_order_relaxed),
                      dm_free_subunits_.load(std::memory_order_relaxed) / 16u,
                      static_cast<unsigned long long>(packed_units_.load(std::memory_order_relaxed)),
                      static_cast<unsigned long long>(total_packed_units_.load(std::memory_order_relaxed)),
                      host_io_active_.load(std::memory_order_relaxed));
    }
    return false;
}

void GuestMemory::ProtectFromSwap(size_t u, uint32_t until_sec) {
    auto& deadline = history_[u].no_swap_until;
    uint32_t old = deadline.load(std::memory_order_relaxed);
    while (old < until_sec && !deadline.compare_exchange_weak(old, until_sec, std::memory_order_relaxed)) {}
}

void GuestMemory::NoteHostIo(size_t u, uint32_t now_sec) {
    if (clean_ro_fragments_)
        clean_ro_fragments_[u % kFragmentSlots].writes.fetch_add(1, std::memory_order_release);
    auto& stamp = history_[u].last_io_sec;
    const uint32_t prev = stamp & 0x7fffffffu;
    const bool reused = prev && prev + 30u >= now_sec;
    stamp = now_sec | (reused ? 0x80000000u : 0u);
    ProtectFromSwap(u, now_sec + (reused ? 90u : 12u));
    if (park_sec_[u] < now_sec + 25u) park_sec_[u] = now_sec + 25u;
    if (clean_ro_ != nullptr) {
        clean_ro_[u].tag_off = 0ull;
        SetUnitCleanRo(u, false);
    }
}

bool GuestMemory::EnsureWarm(size_t unit_index, uint64_t fastmem_gva, WarmTimings* timings) {
    return WarmUnit(unit_index, fastmem_gva, timings, nullptr);
}

namespace {
struct FaultActiveGuard {
    std::atomic<uint32_t>& cnt;
    explicit FaultActiveGuard(std::atomic<uint32_t>& c) : cnt(c) {
        cnt.fetch_add(1u, std::memory_order_acq_rel);
    }
    ~FaultActiveGuard() { cnt.fetch_sub(1u, std::memory_order_release); }
};
}

// Called only for explicit contiguous requests within one registered fastmem range.
// Contention, discontinuities and unsupported mappings take the scalar fault path.
bool GuestMemory::TryWarmStockRun(size_t first, uint64_t gva, size_t count, WarmTimings* timings) {
    count = std::min<size_t>(count, HOT_PARAM(warm_run_units));
    if (count < 2 || first > kTotalUnits - count || !gva || (gva & (kUnitSize - 1)) ||
        gva > kFastmemSize - count * kUnitSize) return false;
    FaultActiveGuard fault_guard(fault_active_);
    const uint64_t start = platform::NowNs();
    size_t locked = 0;
    for (; locked < count; ++locked) {
        uint64_t empty = 0;
        if (!unit_table_[first + locked].compare_exchange_strong(
                empty, kBusyBit, std::memory_order_acquire, std::memory_order_relaxed)) break;
    }
    const uint64_t before_pop = platform::NowNs();
    int64_t phys = -1;
    const size_t n = locked > 1 ? PopStockRun(locked, phys) : 0;
    while (locked > n) UnlockUnit(first + --locked, 0);
    if (!n) return false;
    stock_hits_.fetch_add(n, std::memory_order_relaxed);
    const uint64_t before_map = platform::NowNs();
    const int cpu = PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE;
    void* backing = backing_base_ + first * kUnitSize;
    const bool backed = sceKernelMapDirectMemory(&backing, n * kUnitSize,
        cpu | PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE, PS5_KERNEL_MAP_FIXED,
        phys, kUnitSize) == 0;
    void* fast = fastmem_base_ + gva;
    const bool mapped = backed && sceKernelMapDirectMemory(&fast, n * kUnitSize, cpu,
        PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0;
    const uint64_t done = platform::NowNs();
    residency_.lock_ns.fetch_add(before_pop - start, std::memory_order_relaxed);
    residency_.alloc_ns.fetch_add(before_map - before_pop, std::memory_order_relaxed);
    residency_.map_ns.fetch_add(done - before_map, std::memory_order_relaxed);
    if (timings) {
        timings->lock_ns += before_pop - start;
        timings->alloc_ns += before_map - before_pop;
        timings->map_ns += done - before_map;
    }
    if (!backed) {
        for (size_t i = 0; i < n; ++i) {
            FreePhys64K(phys + static_cast<int64_t>(i * kUnitSize));
            UnlockUnit(first + i, 0);
        }
        return false;
    }
    const uint32_t now_sec = static_cast<uint32_t>(
        (start > launch_ns_ ? start - launch_ns_ : 0ull) / 1'000'000'000ull) + 1u;
    const size_t base = static_cast<size_t>(phys) >> kUnitShift;
    const uint64_t flags = static_cast<uint64_t>(UnitState::Warm) | (mapped ? 0u : kMissingFastmemBit);
    backing_faults_.fetch_add(n, std::memory_order_relaxed);
    for (size_t i = 0; i < n; ++i) {
        const size_t u = first + i;
        SetUnitIncompressible(u, false);
        SetUnitTexCold(u, false);
        if (park_sec_[u] < now_sec + 15u) park_sec_[u] = now_sec + 15u;
        dm_owner_unit_[base + i].store(static_cast<uint32_t>(u), std::memory_order_relaxed);
        // Keep ownership even on a fastmem failure. EnsureWarm repairs the alias.
        UnlockUnit(u, (static_cast<uint64_t>(base + i) << kPhysShift) | flags);
    }
    return mapped;
}

bool GuestMemory::WarmUnit(size_t unit_index, uint64_t fastmem_gva, WarmTimings* timings,
                           const uint8_t* full_unit, bool primary_fault) {
    if (unit_index >= kTotalUnits || (fastmem_gva & (kUnitSize - 1)) ||
        fastmem_gva > kFastmemSize - kUnitSize) return false;
    FaultActiveGuard fault_guard(fault_active_);
    const uint64_t t0 = platform::NowNs();
    const uint64_t word = LockUnit(unit_index);
    const auto state = static_cast<UnitState>(word & kStateMask);
    uint64_t mark = platform::NowNs();
    residency_.lock_ns.fetch_add(mark - t0, std::memory_order_relaxed);
    if (timings) timings->lock_ns += mark - t0;
    const uint32_t now_sec = static_cast<uint32_t>(
        (t0 > launch_ns_ ? (t0 - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    if (full_unit) {
        NoteHostIo(unit_index, now_sec);
        if (clean_ro_ != nullptr) {
            clean_ro_[unit_index].tag_off = 0ull;
            SetUnitCleanRo(unit_index, false);
        }
    }
    SetUnitIncompressible(unit_index, false);
    SetUnitTexCold(unit_index, false);
    int64_t phys = static_cast<int64_t>(word >> kPhysShift) << kUnitShift;
    auto map_fastmem = [&] {
        if (!fastmem_gva) return true;
        void* fva = fastmem_base_ + fastmem_gva;
        return sceKernelMapDirectMemory(&fva, kUnitSize, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                        PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0;
    };
    auto charge = [&](std::atomic<uint64_t>& total, uint64_t WarmTimings::* field) {
        const uint64_t now = platform::NowNs();
        total.fetch_add(now - mark, std::memory_order_relaxed);
        if (timings) timings->*field += now - mark;
        mark = now;
    };
    if (state == UnitState::Warm) {
        RecordPrefetchConsumed(unit_index);
        if (word & kMissingBackingBit) {
            void* p = backing_base_ + unit_index * kUnitSize;
            if (sceKernelMapDirectMemory(&p, kUnitSize,
                                         PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
                                         PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
                                         PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) {
                UnlockUnit(unit_index, word);
                return false;
            }
        }
        const bool need_map = !full_unit || (word & kMissingFastmemBit);
        const bool ok = !need_map || map_fastmem();
        if (need_map && fastmem_gva) charge(residency_.map_ns, &WarmTimings::map_ns);
        if (full_unit && ok) std::memcpy(fastmem_base_ + fastmem_gva, full_unit, kUnitSize);
        const uint64_t repaired = word & ~kMissingBackingBit;
        UnlockUnit(unit_index, (ok && fastmem_gva) ? repaired & ~kMissingFastmemBit : repaired);
        return ok;
    }

    const bool packed = state == UnitState::Packed;
    bool reserve_return = false;
    PackedSlot* ps = nullptr;
    if (packed) {
        const size_t slot = word >> kPhysShift;
        if (slot >= kMaxPackedSlots || packed_slots_[slot].state.load(std::memory_order_acquire) != 1u) {
            UnlockUnit(unit_index, word);
            return false;
        }
        ps = packed_slots_ + slot;
    }
    bool needs_zero = false;
    if (state != UnitState::Parked) {
        if (PopStockUnit(&phys)) {
            stock_hits_.fetch_add(1, std::memory_order_relaxed);
        } else {
            if (timings) ++timings->fallback_units;
            stock_misses_.fetch_add(1, std::memory_order_relaxed);
            if (!AllocateDirectUnitFallback(&phys)) {
                charge(residency_.alloc_ns, &WarmTimings::alloc_ns);
                UnlockUnit(unit_index, word);
                return false;
            }
            needs_zero = true;
        }
        charge(residency_.alloc_ns, &WarmTimings::alloc_ns);
    }
    auto fail = [&] {
        if (state != UnitState::Parked) FreePhys64K(phys);
        UnlockUnit(unit_index, word);
        return false;
    };

    // Initialize privately. Mapping a half-restored backing page would allow a second
    // CPU access to bypass the unit lock, observe stale bytes or lose a concurrent write.
    if (state != UnitState::Parked && (full_unit || needs_zero || (ps && ps->size))) {
        void* staging = PhysViewPtr(phys);
        const bool temporary = !staging;
        if (temporary) {
            if (sceKernelMapDirectMemory(&staging, kUnitSize, PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE,
                                         0, phys, kUnitSize) != 0) return fail();
            charge(residency_.map_ns, &WarmTimings::map_ns);
        }
        bool restored = true;
        if (full_unit) {
            std::memcpy(staging, full_unit, kUnitSize);
        } else if (!ps || !ps->size) {
            std::memset(staging, 0, kUnitSize);
        } else if (ps->size == kCleanRoMarker) {
            restored = ReadCleanRo(ps->slab_idx, reinterpret_cast<uintptr_t>(ps->data),
                                   static_cast<uint8_t*>(staging), kUnitSize, false);
            if (timings) {
                ++timings->swap_units;
                timings->swap_ns += platform::NowNs() - mark;
            }
        } else if (ps->size == kSwapSizeMarker) {
            restored = ReadSwap(ps->slab_idx, 0, static_cast<uint8_t*>(staging), kUnitSize, false);
            if (timings) {
                ++timings->swap_units;
                timings->swap_ns += platform::NowNs() - mark;
            }
        } else if (IsSwapCompSize(ps->size)) {
            const uint32_t off = SwapCompOffset(ps->size);
            const uint32_t clen = SwapCompLen(ps->size);
            FaultDecompScratch* sc = ClaimDecompScratch();
            if (sc == nullptr) {
                restored = false;
            } else {
                const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                const bool read_ok = bounds_ok && ReadSwapCompressed(ps->slab_idx, off, sc->gathered, clen, false);
                if (timings) {
                    ++timings->swap_units;
                    timings->swap_ns += platform::NowNs() - mark;
                }
                const uint64_t decomp_t0 = platform::NowNs();
                restored = read_ok && sc->Restore(ps->idle_reserve, staging, sc->gathered, clen) == kUnitSize;
                sc->busy.store(false, std::memory_order_release);
                const uint64_t decomp_dt = platform::NowNs() - decomp_t0;
                residency_.unpack_ns.fetch_add(decomp_dt, std::memory_order_relaxed);
                if (timings) timings->unpack_ns += decomp_dt;
            }
            if (!restored) residency_.errors.fetch_add(1, std::memory_order_relaxed);
        } else {
            FaultDecompScratch* sc = ClaimDecompScratch();
            if (sc == nullptr) {
                restored = false;
            } else {
                const auto* source = PackedSource(*ps, sc->gathered, sizeof(sc->gathered));
                restored = sc->Restore(ps->idle_reserve, staging, source, ps->size) == kUnitSize;
                sc->busy.store(false, std::memory_order_release);
                charge(residency_.unpack_ns, &WarmTimings::unpack_ns);
            }
            if (!restored) residency_.errors.fetch_add(1, std::memory_order_relaxed);
        }
        if (temporary) sceKernelMunmap(staging, kUnitSize);
        if (!restored) return fail();
        mark = platform::NowNs();
    }

    // A CPU fault only needs fastmem. The private physical view supplies
    // mixed-range reads under the unit lock. Direct access to BackingBase()
    // still faults in the canonical alias on the same physical unit.
    const bool defer_backing = (packed || state == UnitState::Parked || primary_fault) && !full_unit &&
                               fastmem_gva && !IsUnitPinned(unit_index) && PhysViewPtr(phys);
    void* va = backing_base_ + unit_index * kUnitSize;
    if (!defer_backing && sceKernelMapDirectMemory(&va, kUnitSize,
            PS5_KERNEL_PROT_CPU_READ | PS5_KERNEL_PROT_CPU_WRITE |
            PS5_KERNEL_PROT_GPU_READ | PS5_KERNEL_PROT_GPU_WRITE,
            PS5_KERNEL_MAP_FIXED, phys, kUnitSize) != 0) return fail();
    const bool fastmem_ok = map_fastmem();
    if (defer_backing && !fastmem_ok) return fail();
    charge(residency_.map_ns, &WarmTimings::map_ns);
    if (state == UnitState::Parked) {
        if (full_unit && fastmem_ok) std::memcpy(va, full_unit, kUnitSize);
        rewarm_faults_.fetch_add(1, std::memory_order_relaxed);
        ProtectFromSwap(unit_index, now_sec + (full_unit ? 15u : 45u));
    } else if (packed) {
        if (full_unit) {
            residency_.overwritten.fetch_add(1, std::memory_order_relaxed);
            if (timings) ++timings->overwritten;
        } else {
            unpack_faults_.fetch_add(1, std::memory_order_relaxed);
            platform::GlobalUnpackFaultCounter().fetch_add(1, std::memory_order_relaxed);
        }
        const uint32_t tr_sec = transition_start_sec_.load(std::memory_order_relaxed);
        if (ps->size == 0u) {
            packed_zero_units_.fetch_sub(1, std::memory_order_relaxed);
        } else if (ps->size == kCleanRoMarker) {
            packed_clean_ro_units_.fetch_sub(1, std::memory_order_relaxed);
            auto& last = history_[unit_index].last_swap_sec;
            const bool same_scene_prev = (last != 0u && last > tr_sec);
            const bool repeated = same_scene_prev && now_sec <= last + 600u;
            if (same_scene_prev && now_sec <= last + 180u && !full_unit)
                residency_.refaults.fetch_add(1, std::memory_order_relaxed);
            last = now_sec;
            ProtectFromSwap(unit_index,
                            now_sec + (full_unit ? 30u : (repeated ? 360u : 120u)));
            if (repeated && clean_ro_ != nullptr) {
                clean_ro_[unit_index].tag_off = 0ull;
                SetUnitCleanRo(unit_index, false);
            }
        } else if (IsAnySwapSize(ps->size)) {
            packed_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            if (ps->size == kSwapSizeMarker) {
                const uint64_t prev_lu = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                if (prev_lu > 0u) live_uncomp_swap_units_.fetch_sub(1, std::memory_order_relaxed);
            }
            auto& last = history_[unit_index].last_swap_sec;
            const bool same_scene_prev = (last != 0u && last > tr_sec);
            const bool repeated = same_scene_prev && now_sec <= last + 600u;
            if (same_scene_prev && now_sec <= last + 180u && !full_unit)
                residency_.refaults.fetch_add(1, std::memory_order_relaxed);
            last = now_sec;
            ProtectFromSwap(unit_index,
                            now_sec + (full_unit ? 30u : (repeated ? 360u : 120u)));
        } else {
            packed_bytes_.fetch_sub(ps->size, std::memory_order_relaxed);
            ProtectFromSwap(unit_index, now_sec + (full_unit ? 30u : 75u));
        }
        packed_units_.fetch_sub(1, std::memory_order_relaxed);
        reserve_return = ps->idle_reserve && !full_unit;
        if (reserve_return) residency_.reserve_faults.fetch_add(1, std::memory_order_relaxed);
        RetirePackedSlot(*ps);
    } else {
        backing_faults_.fetch_add(1, std::memory_order_relaxed);
    }
    uint64_t cached_dm_free = UINT64_MAX;
    const bool low_dm_load = platform::GetCachedDmStats(&cached_dm_free) && cached_dm_free < (2560ull << 20);
    const uint32_t fresh_cd = low_dm_load ? 5u : 15u;
    // The packer owns the slot again as soon as it is retired.
    const uint32_t cooldown = packed ? (full_unit ? 15u : 60u)
                                     : (state == UnitState::Parked ? (full_unit ? 15u : 35u) : fresh_cd);
    if (park_sec_[unit_index] < now_sec + cooldown) park_sec_[unit_index] = now_sec + cooldown;
    const size_t sub = static_cast<size_t>(phys >> kUnitShift);
    if (sub < kMaxDmBlocks * kDmBlockUnits) {
        dm_owner_unit_[sub].store(static_cast<uint32_t>(unit_index), std::memory_order_relaxed);
    }
    const uint64_t new_word = (static_cast<uint64_t>(sub) << kPhysShift) | static_cast<uint64_t>(UnitState::Warm) |
                              (defer_backing ? kMissingBackingBit : 0u) |
                              ((!fastmem_ok || !fastmem_gva) ? kMissingFastmemBit : 0u);
    UnlockUnit(unit_index, new_word);
    if (!full_unit && (state == UnitState::Parked || state == UnitState::Packed)) {
        const size_t prev_u = last_fault_unit_.exchange(unit_index, std::memory_order_relaxed);
        if (prev_u != SIZE_MAX && unit_index == prev_u + 1u) {
            const uint32_t streak = stride_streak_.fetch_add(1u, std::memory_order_relaxed) + 1u;
            if (unit_index + 1u < kTotalUnits && (!reserve_return || (streak & 7u) == 1u)) {
                PushSignalSafeStrideHint(unit_index + 1u, reserve_return ? 12u : 4u, reserve_return);
            }
        } else {
            stride_streak_.store(0u, std::memory_order_relaxed);
            if (reserve_return && (word & kReserveRamBit)) NoteReserveReturn(unit_index, t0);
        }
    }
    const uint64_t dt = platform::NowNs() - t0;
    total_fault_ns_.fetch_add(dt, std::memory_order_relaxed);
    UpdateMax(max_fault_ns_, dt);
    // A staged replacement of a freshly allocated unit was committed to the backing
    // even if the fastmem view failed. A later fastmem fault retries that alias.
    return fastmem_ok || (full_unit && state != UnitState::Parked);
}

size_t GuestMemory::CoolRange(size_t first_unit, size_t count) {
    if (first_unit >= kTotalUnits || !count) return 0;
    count = std::min(count, kTotalUnits - first_unit);
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    const uint32_t now_sec = static_cast<uint32_t>((platform::NowNs() - launch_ns_) / 1'000'000'000ull) + 1u;
    size_t parked = 0;
    for (size_t i = 0; i < count; ) {
        const size_t u = first_unit + i;
        bool lazy = false;
        uint64_t lazy_va = 0;
        size_t lazy_first = 0;
        size_t limit = kTotalUnits;
        for (size_t ri = 0; ri < range_cnt; ++ri) {
            const size_t rf = ranges[ri].first_unit;
            const size_t re = rf + ranges[ri].count;
            if (u >= rf && u < re) {
                lazy = true;
                lazy_va = ranges[ri].va;
                lazy_first = rf;
                limit = re;
                break;
            }
            if (rf > u && rf < limit) limit = rf;
        }
        const size_t capacity = std::min<size_t>(64, std::min(count - i, limit - u));
        uint64_t words[64];
        size_t run = 0;
        pthread_mutex_lock(&park_io_mtx_);
        packer_parking_.store(1u, std::memory_order_seq_cst);
        if (!host_io_active_.load(std::memory_order_seq_cst)) {
            while (run < capacity && TryLockUnit(u + run, words[run])) {
                if (static_cast<UnitState>(words[run] & kStateMask) != UnitState::Warm || IsUnitPinned(u + run)) {
                    UnlockUnit(u + run, words[run]);
                    break;
                }
                ++run;
            }
        }
        auto* view = lazy ? fastmem_base_ + lazy_va + (u - lazy_first) * kUnitSize : nullptr;
        const bool ok = run && ReserveUnitViews(u, run, words, view);
        for (size_t k = 0; k < run; ++k) {
            if (ok) {
                if (park_sec_[u + k] < now_sec) park_sec_[u + k] = now_sec;
                SetUnitIncompressible(u + k, false);
                words[k] = (words[k] & ~kStateMask) | static_cast<uint64_t>(UnitState::Parked);
                ++parked;
            }
            UnlockUnit(u + k, words[k]);
        }
        packer_parking_.store(0u, std::memory_order_release);
        pthread_mutex_unlock(&park_io_mtx_);
        i += run ? run : 1;
    }
    return parked;
}

bool GuestMemory::MapFastmemUnit(uint64_t guest_va, size_t unit_index) {
    if (guest_va == 0 || (guest_va & (kUnitSize - 1)) != 0 || guest_va > kFastmemSize - kUnitSize) {
        return false;
    }
    return EnsureWarm(unit_index, guest_va);
}

bool GuestMemory::PinAndAliasUnit(size_t unit_index, uint64_t src_gva, uint64_t dst_gva) {
    if (unit_index >= kTotalUnits || src_gva == 0 || dst_gva == 0 ||
        (src_gva & (kUnitSize - 1)) != 0 || (dst_gva & (kUnitSize - 1)) != 0 ||
        src_gva > kFastmemSize - kUnitSize || dst_gva > kFastmemSize - kUnitSize) {
        return false;
    }
    // Pin first under LockUnit so no background park, pack, or DM block compaction can move or release
    // this unit between warming src_gva and mapping dst_gva.
    PinUnit(unit_index);
    if (!EnsureWarm(unit_index, src_gva) || !EnsureWarm(unit_index, dst_gva)) {
        UnpinUnit(unit_index);
        return false;
    }
    return true;
}

bool GuestMemory::ReserveFastmemRange(uint64_t guest_va, size_t size) {
    if (!fastmem_base_ || size == 0 || (guest_va & (kUnitSize - 1)) != 0 ||
        (size & (kUnitSize - 1)) != 0 || size > kFastmemSize || guest_va > kFastmemSize - size) {
        return false;
    }
    void* fva = fastmem_base_ + guest_va;
    return sceKernelReserveVirtualRange(&fva, size, PS5_KERNEL_MAP_FIXED, kUnitSize) == 0;
}

bool GuestMemory::EnsureFastmemRangeResident(uint64_t guest_va, size_t size) {
    if (size == 0) return true;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    if (end_va < guest_va) return true;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        if (end_va <= lva || guest_va >= lva + lsz) continue;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lva + lsz) ? end_va : (lva + lsz);
        const size_t first_rel = static_cast<size_t>((clip_lo - lva) >> kUnitShift);
        const size_t last_rel = static_cast<size_t>((clip_hi - 1 - lva) >> kUnitShift);
        for (size_t rel = first_rel; rel <= last_rel; ++rel) {
            const size_t u = lfirst + rel;
            if (u >= kTotalUnits) return false;
            const uint64_t w = unit_table_[u].load(std::memory_order_acquire);
            if ((w & kMissingFastmemBit) || static_cast<UnitState>(w & kStateMask) != UnitState::Warm) {
                if (w == 0 && rel < last_rel &&
                    TryWarmStockRun(u, lva + rel * kUnitSize, last_rel - rel + 1, nullptr)) continue;
                if (!EnsureWarm(u, lva + rel * kUnitSize)) return false;
            } else if ((w & kPrefetchedBit) && RecordPrefetchConsumed(u)) {
                ContinueReserveStride(u);
            }
        }
    }
    return true;
}

bool GuestMemory::HasPackedOverwrite(uint64_t guest_va, size_t size) const {
    if (!unit_table_ || size < kUnitSize) return false;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        const uint64_t lend = lva + lsz;
        if (end_va <= lva || guest_va >= lend) continue;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lend) ? end_va : lend;
        const size_t begin = lfirst + ((clip_lo - lva + kUnitSize - 1) >> kUnitShift);
        const size_t end = lfirst + ((clip_hi - lva) >> kUnitShift);
        if (end <= begin || end > kTotalUnits) continue;
        for (size_t u = begin; u < end; ++u) {
            const uint64_t w = unit_table_[u].load(std::memory_order_relaxed);
            if (static_cast<UnitState>(w & kStateMask) == UnitState::Packed) return true;
        }
    }
    return false;
}

bool GuestMemory::PrivateIoSource(const uint8_t* src, size_t actual_size) const {
    const uintptr_t p = reinterpret_cast<uintptr_t>(src);
    auto overlaps = [&](const uint8_t* start, size_t bytes) {
        const uintptr_t addr = reinterpret_cast<uintptr_t>(start);
        return p < addr + bytes && p + actual_size > addr;
    };
    return src && p <= UINTPTR_MAX - actual_size && !overlaps(fastmem_base_, kFastmemSize) &&
           !overlaps(backing_base_, kGuestDramSize) &&
           !(dm_phys_view_base_ && overlaps(dm_phys_view_base_, kDmViewBytes));
}

size_t GuestMemory::WriteStagedHostIo(uint64_t guest_va, const uint8_t* src, size_t actual_size,
                                      WarmTimings* timings) {
    if (!actual_size || actual_size > kFastmemSize || guest_va > kFastmemSize - actual_size ||
        !PrivateIoSource(src, actual_size)) return 0;
    size_t done = 0;
    while (done < actual_size) {
        const uint64_t addr = guest_va + done;
        const size_t off = static_cast<size_t>(addr & (kUnitSize - 1));
        const size_t n = std::min(kUnitSize - off, actual_size - done);
        LazyRangeSnap lr{};
        const bool in_lazy = FindLazyRangeForVa(addr, n, &lr);
        if (in_lazy && n == kUnitSize) {
            const size_t uid = lr.first_unit + static_cast<size_t>((addr - lr.va) >> kUnitShift);
            if (uid >= kTotalUnits) break;
            const uint64_t start = platform::NowNs();
            const bool ok = WarmUnit(uid, addr, timings, src + done);
            residency_.pin_ns.fetch_add(platform::NowNs() - start, std::memory_order_relaxed);
            residency_.pins.fetch_add(1, std::memory_order_relaxed);
            if (!ok) break;
        } else {
            HostIoPin pin{};
            const bool ok = BeginHostIoRange(addr, n, &pin);
            if (timings) {
                timings->lock_ns += pin.timings.lock_ns;
                timings->alloc_ns += pin.timings.alloc_ns;
                timings->map_ns += pin.timings.map_ns;
                timings->swap_ns += pin.timings.swap_ns;
                timings->unpack_ns += pin.timings.unpack_ns;
                timings->swap_units += pin.timings.swap_units;
                timings->fallback_units += pin.timings.fallback_units;
            }
            if (!ok) break;
            std::memcpy(fastmem_base_ + addr, src + done, n);
            EndHostIoRange(pin);
        }
        done += n;
    }
    return done;
}

bool GuestMemory::BeginHostIoRange(uint64_t guest_va, size_t size, HostIoPin* out_pin) {
    if (out_pin == nullptr) return false;
    *out_pin = {};
    if (size == 0) return true;
    if (size > kFastmemSize || guest_va > kFastmemSize - size) return false;
    const uint64_t end_va = guest_va + size;
    if (end_va < guest_va) return true;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    const uint64_t io_now_ns = platform::NowNs();
    const uint32_t io_now_sec = static_cast<uint32_t>(
        (io_now_ns > launch_ns_ ? (io_now_ns - launch_ns_) : 0ull) / 1'000'000'000ull) + 1u;
    bool matched_any = false;
    auto finish = [&](bool ok) {
        if (matched_any) {
            residency_.pins.fetch_add(1, std::memory_order_relaxed);
            residency_.pin_ns.fetch_add(platform::NowNs() - io_now_ns, std::memory_order_relaxed);
        }
        return ok;
    };
    auto rollback = [&]() {
        EndHostIoRange(*out_pin);
        *out_pin = {};
    };
    for (size_t ri = 0; ri < hi; ++ri) {
        const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
        if (end_va <= lva || guest_va >= lva + lsz) continue;
        matched_any = true;
        const uint64_t clip_lo = (guest_va > lva) ? guest_va : lva;
        const uint64_t clip_hi = (end_va < lva + lsz) ? end_va : (lva + lsz);
        const size_t first_rel = static_cast<size_t>((clip_lo - lva) >> kUnitShift);
        const size_t last_rel = static_cast<size_t>((clip_hi - 1 - lva) >> kUnitShift);
        size_t pinned = 0;
        for (size_t rel = first_rel; rel <= last_rel; ++rel) {
            const size_t u = lfirst + rel;
            if (u >= kTotalUnits) {
                for (size_t j = 0; j < pinned; ++j) UnpinUnit(lfirst + first_rel + j);
                rollback();
                return finish(false);
            }
            uint64_t w = 0;
            if (pin_count_ != nullptr) {
                const uint64_t start = platform::NowNs();
                w = LockUnit(u);
                const uint64_t wait = platform::NowNs() - start;
                out_pin->timings.lock_ns += wait;
                residency_.lock_ns.fetch_add(wait, std::memory_order_relaxed);
                NoteHostIo(u, io_now_sec);
                const uint16_t cur = pin_count_[u].load(std::memory_order_relaxed);
                if (cur < UINT16_MAX) {
                    pin_count_[u].store(static_cast<uint16_t>(cur + 1u), std::memory_order_release);
                }
                UnlockUnit(u, w);
                ++pinned;
            } else {
                w = unit_table_[u].load(std::memory_order_acquire);
            }
            if ((w & kMissingFastmemBit) || static_cast<UnitState>(w & kStateMask) != UnitState::Warm) {
                if (w == 0 && rel < last_rel &&
                    TryWarmStockRun(u, lva + rel * kUnitSize, last_rel - rel + 1, &out_pin->timings)) continue;
                if (!EnsureWarm(u, lva + rel * kUnitSize, &out_pin->timings)) {
                    for (size_t j = 0; j < pinned; ++j) UnpinUnit(lfirst + first_rel + j);
                    rollback();
                    return finish(false);
                }
            }
        }
        if (pinned > 0) {
            const HostIoPin::Span sp{lfirst + first_rel, pinned};
            if (out_pin->span_count == 0 && out_pin->overflow_spans.empty()) {
                out_pin->first_unit = sp.first_unit;
            }
            if (out_pin->span_count < HostIoPin::kInlineSpans) {
                out_pin->spans[out_pin->span_count++] = sp;
            } else {
                out_pin->overflow_spans.push_back(sp);
            }
            out_pin->count += pinned;
        }
    }
    return finish(true);
}

void GuestMemory::EndHostIoRange(const HostIoPin& pin) {
    for (size_t s = 0; s < pin.span_count; ++s) {
        for (size_t j = 0; j < pin.spans[s].count; ++j) {
            UnpinUnit(pin.spans[s].first_unit + j);
        }
    }
    for (const auto& sp : pin.overflow_spans) {
        for (size_t j = 0; j < sp.count; ++j) {
            UnpinUnit(sp.first_unit + j);
        }
    }
}

// Inspect a stable CPU view without faulting a second alias into the process.
// The debug worker must never block on a paused guest holding a unit lock.
template<class F>
bool GuestMemory::WithDebugUnit(size_t u, F access) const {
    if (GetUnitState(u) != UnitState::Warm) return false;
    auto* self = const_cast<GuestMemory*>(this);
    uint64_t word = 0;
    if (!self->TryLockUnit(u, word)) return false;
    uint8_t* view = nullptr;
    if (static_cast<UnitState>(word & kStateMask) == UnitState::Warm) {
        view = (word & kMissingBackingBit)
            ? PhysViewPtr(static_cast<int64_t>(word >> kPhysShift) << kUnitShift)
            : backing_base_ + u * kUnitSize;
        if (view) access(view);
    }
    self->UnlockUnit(u, word);
    return view != nullptr;
}

size_t GuestMemory::DebugPeek(uint64_t guest_va, uint8_t* out, size_t len) const {
    size_t done = 0;
    while (done < len) {
        const uint64_t va = guest_va + done;
        LazyRangeSnap lr{};
        if (FindLazyRangeForVa(va, 1u, &lr)) {
            const size_t u = lr.first_unit + static_cast<size_t>((va - lr.va) >> kUnitShift);
            const size_t in_unit = static_cast<size_t>(va & (kUnitSize - 1));
            const size_t n = (len - done < kUnitSize - in_unit) ? (len - done) : (kUnitSize - in_unit);
            if (!WithDebugUnit(u, [&](const uint8_t* p) { std::memcpy(out + done, p + in_unit, n); })) break;
            done += n;
            continue;
        }
#ifndef MARIACHII_HOST_BUILD
        if (fastmem_base_ == nullptr || va >= kFastmemSize) break;
        void* seg_start = nullptr;
        void* seg_end = nullptr;
        uint32_t prot = 0;
        const uintptr_t ptr = reinterpret_cast<uintptr_t>(fastmem_base_ + va);
        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(ptr), &seg_start, &seg_end, &prot) != 0 ||
            (prot & PS5_KERNEL_PROT_CPU_READ) == 0u || reinterpret_cast<uintptr_t>(seg_end) <= ptr) {
            break;
        }
        const size_t seg_rem = static_cast<size_t>(reinterpret_cast<uintptr_t>(seg_end) - ptr);
        const size_t n = (len - done < seg_rem) ? (len - done) : seg_rem;
        std::memcpy(out + done, fastmem_base_ + va, n);
        done += n;
#else
        break;
#endif
    }
    return done;
}

size_t GuestMemory::DebugPoke(uint64_t guest_va, const uint8_t* src, size_t len) {
    size_t done = 0;
    while (done < len) {
        const uint64_t va = guest_va + done;
        LazyRangeSnap lr{};
        if (!FindLazyRangeForVa(va, 1u, &lr)) break;
        const size_t u = lr.first_unit + static_cast<size_t>((va - lr.va) >> kUnitShift);
        const size_t in_unit = static_cast<size_t>(va & (kUnitSize - 1));
        const size_t n = (len - done < kUnitSize - in_unit) ? (len - done) : (kUnitSize - in_unit);
        if (!WithDebugUnit(u, [&](uint8_t* p) {
            std::memcpy(p + in_unit, src + done, n);
            SetUnitCleanRo(u, false);
            SetUnitIncompressible(u, false);
        })) break;
        done += n;
    }
    return done;
}

size_t GuestMemory::DebugScanF32(float lo, float hi, float ratio1, float ratio2, uint64_t* out_vas, size_t max_hits) const {
    std::vector<LazyRangeSnap> ranges(kMaxLazyRanges);
    const size_t range_cnt = SnapshotLazyRanges(ranges.data());
    size_t hits = 0;
    for (size_t ri = 0; ri < range_cnt && hits < max_hits; ++ri) {
        const uint64_t lva = ranges[ri].va;
        const uint64_t lsz = ranges[ri].size;
        const size_t first = ranges[ri].first_unit;
        for (uint64_t off = 0; off < lsz && hits < max_hits; off += kUnitSize) {
            const size_t u = first + static_cast<size_t>(off >> kUnitShift);
            if (u >= kTotalUnits) break;
            WithDebugUnit(u, [&](const uint8_t* p) {
                for (size_t i = 0; i < kUnitSize && hits < max_hits; i += 4) {
                    float f;
                    std::memcpy(&f, p + i, 4);
                    if (!(f >= lo && f <= hi)) continue;
                    if (ratio1 > 0.0f && i + 12 <= kUnitSize) { // optional: the next two floats are f * ratio1, f * ratio2 (0.5%)
                        float g[2];
                        std::memcpy(g, p + i + 4, 8);
                        if (!(std::fabs(g[0] - f * ratio1) <= f * 0.005f && std::fabs(g[1] - f * ratio2) <= f * 0.005f)) continue;
                    }
                    out_vas[hits++] = lva + off + i;
                }
            });
        }
    }
    return hits;
}

UnitState GuestMemory::GetUnitState(size_t unit_index) const {
    if (unit_index >= kTotalUnits) {
        return UnitState::Unbacked;
    }
    return static_cast<UnitState>(unit_table_[unit_index].load(std::memory_order_acquire) & kStateMask);
}

int64_t GuestMemory::GetUnitPhysical(size_t unit_index) const {
    if (unit_index >= kTotalUnits) {
        return -1;
    }
    const uint64_t w = unit_table_[unit_index].load(std::memory_order_acquire);
    const auto st = static_cast<UnitState>(w & kStateMask);
    if (st != UnitState::Warm && st != UnitState::Parked) {
        return -1;
    }
    return static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
}

FaultStats GuestMemory::GetFaultStats() const {
    FaultStats s{};
    s.backing_faults = backing_faults_.load(std::memory_order_relaxed);
    s.rewarm_faults = rewarm_faults_.load(std::memory_order_relaxed);
    s.unpack_faults = unpack_faults_.load(std::memory_order_relaxed);
    s.packed_units = packed_units_.load(std::memory_order_relaxed);
    s.packed_zero_units = packed_zero_units_.load(std::memory_order_relaxed);
    s.packed_swap_units = packed_swap_units_.load(std::memory_order_relaxed);
    s.packed_clean_ro_units = packed_clean_ro_units_.load(std::memory_order_relaxed);
    s.packed_bytes = packed_bytes_.load(std::memory_order_relaxed);
    s.compacted_blocks = compacted_blocks_.load(std::memory_order_relaxed);
    s.dm_free_subunits = dm_free_subunits_.load(std::memory_order_relaxed);
    s.stock_hits = stock_hits_.load(std::memory_order_relaxed);
    s.stock_misses = stock_misses_.load(std::memory_order_relaxed);
    s.total_fault_ns = total_fault_ns_.load(std::memory_order_relaxed);
    s.max_fault_ns = max_fault_ns_.load(std::memory_order_relaxed);
    s.signal_ns = residency_.fault_ns.load(std::memory_order_relaxed);
    s.pin_ns = residency_.pin_ns.load(std::memory_order_relaxed);
    s.lazy_ns = residency_.lazy_ns.load(std::memory_order_relaxed);
    s.swap_ns = residency_.read_ns.load(std::memory_order_relaxed);
    s.lazy_swap_ns = residency_.lazy_read_ns.load(std::memory_order_relaxed);
    s.writes_ns = residency_.write_ns.load(std::memory_order_relaxed);
    s.lock_ns = residency_.lock_ns.load(std::memory_order_relaxed) +
                residency_.lazy_lock_ns.load(std::memory_order_relaxed);
    s.map_ns = residency_.map_ns.load(std::memory_order_relaxed);
    s.alloc_ns = residency_.alloc_ns.load(std::memory_order_relaxed);
    s.decomp_ns = residency_.unpack_ns.load(std::memory_order_relaxed) +
                  residency_.lazy_unpack_ns.load(std::memory_order_relaxed);
    s.swap_reads = residency_.reads.load(std::memory_order_relaxed);
    s.swap_writes = residency_.writes.load(std::memory_order_relaxed);
    s.lazy_reads = residency_.lazy_reads.load(std::memory_order_relaxed);
    s.prefetch_warmed = residency_.prefetch_warmed.load(std::memory_order_relaxed);
    s.prefetch_useful = residency_.prefetch_useful.load(std::memory_order_relaxed);
    s.prefetch_wasted = residency_.prefetch_wasted.load(std::memory_order_relaxed);
    s.prefetch_enqueued = residency_.prefetch_enqueued.load(std::memory_order_relaxed);
    s.prefetch_coalesced = residency_.prefetch_coalesced.load(std::memory_order_relaxed);
    s.prefetch_cancelled = residency_.prefetch_cancelled.load(std::memory_order_relaxed);
    s.prefetch_preempted = residency_.prefetch_preempted.load(std::memory_order_relaxed);
    s.prefetch_throttled = residency_.prefetch_throttled.load(std::memory_order_relaxed);
    return s;
}

void GuestMemory::ResetFaultStats() {
    backing_faults_.store(0, std::memory_order_relaxed);
    rewarm_faults_.store(0, std::memory_order_relaxed);
    stock_hits_.store(0, std::memory_order_relaxed);
    stock_misses_.store(0, std::memory_order_relaxed);
    total_fault_ns_.store(0, std::memory_order_relaxed);
    max_fault_ns_.store(0, std::memory_order_relaxed);
}

size_t GuestMemory::SnapshotLazyRanges(LazyRangeSnap* out) const {
    size_t n = 0;
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t count = static_cast<size_t>(sz >> kUnitShift);
        if (count == 0u || first + count > kTotalUnits) continue;
        out[n++] = {va, sz, first, count, i};
    }
    return n;
}

bool GuestMemory::FindLazyRangeForVa(uint64_t gva, size_t len, LazyRangeSnap* out) const {
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        if (gva >= va && len <= sz && gva - va <= sz - len) {
            const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
            const size_t count = static_cast<size_t>(sz >> kUnitShift);
            if (count > 0u && first + count <= kTotalUnits) {
                if (out) *out = {va, sz, first, count, i};
                return true;
            }
        }
    }
    return false;
}

bool GuestMemory::FindLazyRangeForUnit(size_t u, LazyRangeSnap* out) const {
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    for (size_t i = 0; i < hi; ++i) {
        const uint64_t sz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (sz == 0ull) continue;
        const size_t first = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t count = static_cast<size_t>(sz >> kUnitShift);
        if (u >= first && u < first + count && first + count <= kTotalUnits) {
            const uint64_t va = lazy_ranges_[i].va.load(std::memory_order_relaxed);
            if (out) *out = {va, sz, first, count, i};
            return true;
        }
    }
    return false;
}

void GuestMemory::SetLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit) {
    if ((guest_va & (kUnitSize - 1)) || size > kFastmemSize || guest_va > kFastmemSize - size ||
        first_backing_unit > kTotalUnits || size > (kTotalUnits - first_backing_unit) * kUnitSize) return;
    lazy_ranges_[0].first_unit.store(first_backing_unit, std::memory_order_relaxed);
    lazy_ranges_[0].va.store(guest_va, std::memory_order_relaxed);
    lazy_ranges_[0].size.store(size, std::memory_order_release);
    lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
}

bool GuestMemory::AddLazyFastmemRange(uint64_t guest_va, uint64_t size, size_t first_backing_unit) {
    if (size == 0ull || (guest_va & (kUnitSize - 1)) != 0ull || (size & (kUnitSize - 1)) != 0ull ||
        size > kFastmemSize || guest_va > kFastmemSize - size ||
        first_backing_unit > kTotalUnits || size > (kTotalUnits - first_backing_unit) * kUnitSize) {
        return false;
    }
    const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
    // Forward-coalesce contiguous VA + backing-unit appends in place (lock-free reader safe:
    // va & first_unit stay fixed while size grows with release ordering).
    for (size_t i = 1; i < hi; ++i) {
        const uint64_t lsz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const size_t lfirst = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
        const size_t add_cnt = static_cast<size_t>(size >> kUnitShift);
        if (lva + lsz == guest_va && lfirst + lcnt == first_backing_unit &&
            size <= kFastmemSize - (lva + lsz) && lfirst + lcnt + add_cnt <= kTotalUnits) {
            lazy_ranges_[i].size.store(lsz + size, std::memory_order_release);
            lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
            return true;
        }
    }
    for (size_t i = 1; i < kMaxLazyRanges; ++i) {
        if (lazy_ranges_[i].size.load(std::memory_order_acquire) == 0ull) {
            lazy_ranges_[i].first_unit.store(first_backing_unit, std::memory_order_relaxed);
            lazy_ranges_[i].va.store(guest_va, std::memory_order_relaxed);
            lazy_ranges_[i].size.store(size, std::memory_order_release);
            if (i + 1u > hi) {
                lazy_range_hi_.store(i + 1u, std::memory_order_release);
            }
            lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
            return true;
        }
    }
    return false;
}

void GuestMemory::ReleaseLazyUnits(size_t first_unit, size_t count) {
    if (!initialized_ || unit_table_ == nullptr || count == 0u || first_unit >= kTotalUnits) return;
    const size_t end_u = std::min(first_unit + count, kTotalUnits);
    for (size_t u = first_unit; u < end_u; ++u) {
        const uint64_t peek = unit_table_[u].load(std::memory_order_acquire);
        if (static_cast<UnitState>(peek & kStateMask) == UnitState::Unbacked &&
            (peek & (kBusyBit | kSnapshotBit)) == 0ull) {
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            if (clean_ro_ != nullptr) clean_ro_[u].tag_off = 0ull;
            SetUnitCleanRo(u, false);
            continue;
        }
        const uint64_t w = LockUnit(u);
        const auto st = static_cast<UnitState>(w & kStateMask);
        if (clean_ro_ != nullptr) clean_ro_[u].tag_off = 0ull;
        SetUnitCleanRo(u, false);
        if (st == UnitState::Warm) {
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            if (backing_base_ != nullptr && (w & kMissingBackingBit) == 0ull) {
                void* bva = backing_base_ + u * kUnitSize;
                (void)sceKernelReserveVirtualRange(&bva, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
            }
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
            FreePhys64K(phys);
        } else if (st == UnitState::Parked) {
            const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
            FreePhys64K(phys);
        } else if (st == UnitState::Packed) {
            const uint32_t slot = static_cast<uint32_t>(w >> kPhysShift);
            if (slot < kMaxPackedSlots) {
                const uint32_t csz = packed_slots_[slot].size;
                packed_units_.fetch_sub(1, std::memory_order_relaxed);
                if (csz == 0u) {
                    packed_zero_units_.fetch_sub(1, std::memory_order_relaxed);
                } else if (csz == kCleanRoMarker) {
                    packed_clean_ro_units_.fetch_sub(1, std::memory_order_relaxed);
                } else if (IsAnySwapSize(csz)) {
                    packed_swap_units_.fetch_sub(1, std::memory_order_relaxed);
                    if (csz == kSwapSizeMarker) {
                        const uint64_t prev_lu = live_uncomp_swap_units_.load(std::memory_order_relaxed);
                        if (prev_lu > 0u) live_uncomp_swap_units_.fetch_sub(1, std::memory_order_relaxed);
                    }
                } else {
                    packed_bytes_.fetch_sub(csz, std::memory_order_relaxed);
                }
                RetirePackedSlot(packed_slots_[slot]);
            }
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
        } else {
            if (park_sec_ != nullptr) park_sec_[u] = 0u;
            SetUnitIncompressible(u, false);
            SetUnitTexCold(u, false);
            UnlockUnit(u, static_cast<uint64_t>(UnitState::Unbacked));
        }
    }
}

bool GuestMemory::RemoveLazyFastmemSubrange(uint64_t guest_va, uint64_t size,
                                            size_t* out_released_first, size_t* out_released_count) {
    if (out_released_first) *out_released_first = 0;
    if (out_released_count) *out_released_count = 0;
    if (size == 0ull || (guest_va & (kUnitSize - 1)) != 0ull || (size & (kUnitSize - 1)) != 0ull) {
        return false;
    }
    const uint64_t unmap_end = guest_va + size;
    if (unmap_end < guest_va) return false;
    for (size_t i = 1; i < kMaxLazyRanges; ++i) {
        const uint64_t lsz = lazy_ranges_[i].size.load(std::memory_order_acquire);
        if (lsz == 0ull) continue;
        const uint64_t lva = lazy_ranges_[i].va.load(std::memory_order_relaxed);
        const uint64_t lend = lva + lsz;
        if (guest_va < lva || unmap_end > lend) continue;
        const size_t lfirst = lazy_ranges_[i].first_unit.load(std::memory_order_relaxed);
        const size_t rel_first = lfirst + static_cast<size_t>((guest_va - lva) >> kUnitShift);
        const size_t rel_count = static_cast<size_t>(size >> kUnitShift);
        if (guest_va == lva && unmap_end == lend) {
            lazy_ranges_[i].size.store(0ull, std::memory_order_release);
        } else if (unmap_end == lend) {
            lazy_ranges_[i].size.store(guest_va - lva, std::memory_order_release);
        } else if (guest_va == lva) {
            lazy_ranges_[i].size.store(0ull, std::memory_order_release);
            lazy_ranges_[i].va.store(unmap_end, std::memory_order_relaxed);
            lazy_ranges_[i].first_unit.store(rel_first + rel_count, std::memory_order_relaxed);
            lazy_ranges_[i].size.store(lend - unmap_end, std::memory_order_release);
        } else {
            // Interior split: shrink left in place and add right half to a free slot.
            const uint64_t right_va = unmap_end;
            const uint64_t right_sz = lend - unmap_end;
            const size_t right_first = rel_first + rel_count;
            if (!AddLazyFastmemRange(right_va, right_sz, right_first)) {
                return false;
            }
            lazy_ranges_[i].size.store(guest_va - lva, std::memory_order_release);
        }
        lazy_ranges_gen_.fetch_add(1u, std::memory_order_release);
        CancelPendingPrefetch();
        (void)ReserveFastmemRange(guest_va, static_cast<size_t>(size));
        ReleaseLazyUnits(rel_first, rel_count);
        if (out_released_first) *out_released_first = rel_first;
        if (out_released_count) *out_released_count = rel_count;
        return true;
    }
    return false;
}

const uint8_t* GuestMemory::ReadFastmemNoUnpack(const uint8_t* fastmem_ptr, size_t len,
                                                uint8_t* dst_buf, size_t dst_cap,
                                                platform::GuestParallelForFn pfor, void* pctx) {
    if (fastmem_ptr == nullptr || dst_buf == nullptr || len == 0u || len > dst_cap ||
        fastmem_base_ == nullptr || unit_table_ == nullptr) {
        return fastmem_ptr;
    }
    const uintptr_t paddr = reinterpret_cast<uintptr_t>(fastmem_ptr);
    const uintptr_t fbase = reinterpret_cast<uintptr_t>(fastmem_base_);
    if (paddr < fbase || paddr >= fbase + kFastmemSize) return fastmem_ptr;
    const uint64_t gva = static_cast<uint64_t>(paddr - fbase);
    if (len > kFastmemSize || gva > kFastmemSize - len) return fastmem_ptr;
    LazyRangeSnap lr{};
    if (!FindLazyRangeForVa(gva, len, &lr)) {
        // Multi-range or eager+lazy boundary read: check if any lazy range overlaps [gva, gva + len).
        const uint64_t end_va = gva + len;
        const size_t hi = std::min(lazy_range_hi_.load(std::memory_order_acquire), kMaxLazyRanges);
        bool any_overlap = false;
        bool all_warm = true;
        for (size_t ri = 0; ri < hi; ++ri) {
            const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
            if (lsz == 0ull) continue;
            const uint64_t rlo = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
            const size_t lfirst = lazy_ranges_[ri].first_unit.load(std::memory_order_relaxed);
            const size_t lcnt = static_cast<size_t>(lsz >> kUnitShift);
            if (lcnt == 0u || lfirst + lcnt > kTotalUnits) continue;
            const uint64_t rhi = rlo + lsz;
            if (end_va <= rlo || gva >= rhi) continue;
            any_overlap = true;
            const uint64_t clo = (gva > rlo) ? gva : rlo;
            const uint64_t chi = (end_va < rhi) ? end_va : rhi;
            const size_t u0 = lfirst + static_cast<size_t>((clo - rlo) >> kUnitShift);
            const size_t u1 = lfirst + static_cast<size_t>(((chi - 1ull) - rlo) >> kUnitShift);
            if (u1 >= kTotalUnits) return fastmem_ptr;
            for (size_t u = u0; u <= u1; ++u) {
                if (static_cast<UnitState>(unit_table_[u].load(std::memory_order_acquire) & kStateMask) !=
                    UnitState::Warm) {
                    all_warm = false;
                    break;
                }
            }
        }
        if (!any_overlap || all_warm) return fastmem_ptr;
        // Assemble from lazy subranges (via single-range no-unpack path) and eager gaps.
        size_t pos = 0;
        while (pos < len) {
            const uint64_t cur = gva + pos;
            LazyRangeSnap sub{};
            if (FindLazyRangeForVa(cur, 1u, &sub)) {
                const uint64_t sub_end = std::min<uint64_t>(end_va, sub.va + sub.size);
                const size_t take = static_cast<size_t>(sub_end - cur);
                const uint8_t* src = ReadFastmemNoUnpack(fastmem_base_ + cur, take, dst_buf + pos, take, pfor, pctx);
                if (src != dst_buf + pos) {
                    std::memcpy(dst_buf + pos, src, take);
                }
                pos += take;
            } else {
                uint64_t next_lo = end_va;
                for (size_t ri = 0; ri < hi; ++ri) {
                    const uint64_t lsz = lazy_ranges_[ri].size.load(std::memory_order_acquire);
                    if (lsz == 0ull) continue;
                    const uint64_t rlo = lazy_ranges_[ri].va.load(std::memory_order_relaxed);
                    if (rlo > cur && rlo < next_lo) {
                        next_lo = rlo;
                    }
                }
                const size_t take = static_cast<size_t>(next_lo - cur);
                std::memcpy(dst_buf + pos, fastmem_base_ + cur, take);
                pos += take;
            }
        }
        return dst_buf;
    }
    const uint64_t lva = lr.va;
    const size_t lfirst = lr.first_unit;
    const size_t u0 = lfirst + static_cast<size_t>((gva - lva) >> kUnitShift);
    const size_t u1 = lfirst + static_cast<size_t>(((gva + len - 1ull) - lva) >> kUnitShift);
    if (u1 >= kTotalUnits) return fastmem_ptr;

    const uint64_t start = platform::NowNs();
    const uint32_t sec = static_cast<uint32_t>((start > launch_ns_ ? start - launch_ns_ : 0u) /
                                               1'000'000'000ull) + 1u;
    bool all_warm = true;
    for (size_t u = u0; u <= u1; ++u) {
        const uint32_t prev = history_[u].source_sec.exchange(sec, std::memory_order_relaxed);
        // Distinguish a one-shot upload from a source being reconstructed again.
        // A later cold hint may still permit RAM compression, but not an immediate spill.
        ProtectFromSwap(u, sec + (prev && prev + 30u >= sec ? 60u : 5u));
        if (static_cast<UnitState>(unit_table_[u].load(std::memory_order_acquire) & kStateMask) != UnitState::Warm)
            all_warm = false;
        else
            RecordPrefetchConsumed(u);
    }
    if (all_warm) {
        return fastmem_ptr;
    }

    struct ReadRangeCtx {
        GuestMemory* self;
        uint64_t gva;
        size_t len;
        size_t u0;
        uint64_t lva;
        size_t lfirst;
        uint8_t* dst_buf;
        std::atomic<bool> failed{false};
    } rctx{this, gva, len, u0, lva, lfirst, dst_buf};

    auto process_slice = [](uint32_t begin, uint32_t end, uint32_t /*wid*/, void* raw) {
        auto* c = static_cast<ReadRangeCtx*>(raw);
        GuestMemory* self = c->self;
        const uint64_t lva_c = c->lva;
        const size_t lfirst_c = c->lfirst;
        uint8_t tmp64k[kUnitSize];
        for (uint32_t idx = begin; idx < end; ++idx) {
            const size_t u = c->u0 + idx;
            const uint64_t unit_gva = lva_c + (u - lfirst_c) * kUnitSize;
            const uint64_t seg_lo = (c->gva > unit_gva) ? c->gva : unit_gva;
            const uint64_t seg_hi = ((c->gva + c->len) < (unit_gva + kUnitSize))
                                        ? (c->gva + c->len)
                                        : (unit_gva + kUnitSize);
            if (seg_hi <= seg_lo) continue;
            const size_t chunk_off = static_cast<size_t>(seg_lo - unit_gva);
            const size_t chunk_len = static_cast<size_t>(seg_hi - seg_lo);
            uint8_t* dst_cur = c->dst_buf + static_cast<size_t>(seg_lo - c->gva);

            const uint64_t lock_start = platform::NowNs();
            const uint64_t w = self->LockUnit(u);
            self->residency_.lazy_lock_ns.fetch_add(platform::NowNs() - lock_start, std::memory_order_relaxed);
            const auto st = static_cast<UnitState>(w & kStateMask);
            if (st == UnitState::Warm && !(w & kMissingBackingBit)) {
                std::memcpy(dst_cur, self->backing_base_ + u * kUnitSize + chunk_off, chunk_len);
                self->UnlockUnit(u, w);
            } else if (st == UnitState::Unbacked) {
                std::memset(dst_cur, 0, chunk_len);
                self->UnlockUnit(u, w);
            } else if (st == UnitState::Parked || st == UnitState::Warm) {
                const int64_t phys = static_cast<int64_t>(w >> kPhysShift) << kUnitShift;
                if (const uint8_t* pview = self->PhysViewPtr(phys)) {
                    std::memcpy(dst_cur, pview + chunk_off, chunk_len);
                    self->UnlockUnit(u, w);
                } else if (self->read_staging_ != nullptr) {
                    pthread_mutex_lock(&self->read_staging_mtx_);
                    void* rva = self->read_staging_;
                    if (sceKernelMapDirectMemory(&rva, kUnitSize, PS5_KERNEL_PROT_CPU_READ,
                                                 PS5_KERNEL_MAP_FIXED, phys, kUnitSize) == 0) {
                        std::memcpy(dst_cur, self->read_staging_ + chunk_off, chunk_len);
                        void* uva = self->read_staging_;
                        sceKernelReserveVirtualRange(&uva, kUnitSize, PS5_KERNEL_MAP_FIXED, kUnitSize);
                    } else {
                        c->failed.store(true, std::memory_order_relaxed);
                    }
                    pthread_mutex_unlock(&self->read_staging_mtx_);
                    self->UnlockUnit(u, w);
                } else {
                    self->UnlockUnit(u, w);
                    std::memcpy(dst_cur, self->fastmem_base_ + seg_lo, chunk_len);
                }
            } else { // UnitState::Packed — decompress directly without allocating DM or remapping!
                const uint32_t slot = static_cast<uint32_t>(w >> kPhysShift);
                if (slot < kMaxPackedSlots) {
                    const auto& ps = self->packed_slots_[slot];
                    const uint32_t csz = ps.size;
                    if (csz == 0u) {
                        std::memset(dst_cur, 0, chunk_len);
                    } else if (csz == kCleanRoMarker) {
                        if (!self->ReadCleanRo(ps.slab_idx, reinterpret_cast<uintptr_t>(ps.data) + chunk_off,
                                               dst_cur, chunk_len, true))
                            c->failed.store(true, std::memory_order_relaxed);
                    } else if (csz == kSwapSizeMarker) {
                        if (!self->ReadSwap(ps.slab_idx, chunk_off, dst_cur, chunk_len, true))
                            c->failed.store(true, std::memory_order_relaxed);
                    } else if (IsSwapCompSize(csz)) {
                        const uint32_t off = SwapCompOffset(csz);
                        const uint32_t clen = SwapCompLen(csz);
                        uint8_t* decomp_dst = (chunk_off == 0u && chunk_len == kUnitSize) ? dst_cur : tmp64k;
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const bool bounds_ok = (clen > 0u && clen <= sizeof(sc->gathered) && off < kUnitSize);
                            const bool read_ok = bounds_ok && self->ReadSwapCompressed(ps.slab_idx, off, sc->gathered, clen, true);
                            const uint64_t decomp_start = platform::NowNs();
                            drc = read_ok ? sc->Restore(ps.idle_reserve, decomp_dst, sc->gathered, clen) : 0;
                            sc->busy.store(false, std::memory_order_release);
                            self->residency_.lazy_unpack_ns.fetch_add(platform::NowNs() - decomp_start,
                                                                       std::memory_order_relaxed);
                        }
                        if (drc != kUnitSize) {
                            self->residency_.errors.fetch_add(1, std::memory_order_relaxed);
                            c->failed.store(true, std::memory_order_relaxed);
                        } else if (decomp_dst != dst_cur) {
                            std::memcpy(dst_cur, tmp64k + chunk_off, chunk_len);
                        }
                    } else {
                        uint8_t* decomp_dst = (chunk_off == 0u && chunk_len == kUnitSize) ? dst_cur : tmp64k;
                        const uint64_t decomp_start = platform::NowNs();
                        FaultDecompScratch* sc = ClaimDecompScratch();
                        size_t drc = 0;
                        if (sc != nullptr) {
                            const auto* source = self->PackedSource(ps, sc->gathered, sizeof(sc->gathered));
                            drc = sc->Restore(ps.idle_reserve, decomp_dst, source, csz);
                            sc->busy.store(false, std::memory_order_release);
                            self->residency_.lazy_unpack_ns.fetch_add(platform::NowNs() - decomp_start,
                                                                       std::memory_order_relaxed);
                        }
                        if (drc != kUnitSize) {
                            self->residency_.errors.fetch_add(1, std::memory_order_relaxed);
                            c->failed.store(true, std::memory_order_relaxed);
                        } else if (decomp_dst != dst_cur) {
                            std::memcpy(dst_cur, tmp64k + chunk_off, chunk_len);
                        }
                    }
                } else {
                    c->failed.store(true, std::memory_order_relaxed);
                }
                self->UnlockUnit(u, w);
            }
        }
    };

    const uint32_t n_units = static_cast<uint32_t>(u1 - u0 + 1u);
    if (pfor != nullptr && n_units >= 16u) {
        pfor(n_units, process_slice, &rctx, pctx);
    } else {
        process_slice(0u, n_units, 0u, &rctx);
    }
    residency_.lazy_ns.fetch_add(platform::NowNs() - start, std::memory_order_relaxed);
    // A direct guest read takes the normal fault path. Never expose partial,
    // stale or fabricated data on a short read or invalid compressed payload.
    if (rctx.failed.load(std::memory_order_relaxed)) return fastmem_ptr;
    return dst_buf;
}

bool GuestMemory::HandleFault(void* fault_addr) {
    auto restore = [&](size_t u, uint64_t gva, bool primary_fault) {
        const uint64_t start = platform::NowNs();
        const bool ok = WarmUnit(u, gva, nullptr, nullptr, primary_fault);
        const uint64_t dt = platform::NowNs() - start;
        residency_.faults.fetch_add(1, std::memory_order_relaxed);
        residency_.fault_ns.fetch_add(dt, std::memory_order_relaxed);
        UpdateMax(residency_.max_fault_ns, dt);
        return ok;
    };
    const auto addr = reinterpret_cast<uintptr_t>(fault_addr);
    const auto base = reinterpret_cast<uintptr_t>(backing_base_);
    if (addr >= base && addr < base + kGuestDramSize) {
        const size_t unit_index = static_cast<size_t>((addr - base) >> kUnitShift);
        return restore(unit_index, 0, false);
    }
    const auto fbase = reinterpret_cast<uintptr_t>(fastmem_base_);
    if (addr >= fbase && addr < fbase + kFastmemSize) {
        const uint64_t gva = static_cast<uint64_t>(addr - fbase);
        LazyRangeSnap lr{};
        if (FindLazyRangeForVa(gva, 1u, &lr)) {
            const size_t rel_unit = static_cast<size_t>((gva - lr.va) >> kUnitShift);
            const size_t unit_index = lr.first_unit + rel_unit;
            if (unit_index < kTotalUnits) {
                return restore(unit_index, lr.va + rel_unit * kUnitSize, lr.slot == 0);
            }
        }
    }
    return false;
}

} // namespace mariachii::memory
