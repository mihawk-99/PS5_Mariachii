// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "cpu/a64_jit.h"
#include "cpu/x64_emitter.h"
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "platform/ps5/clock.h"
#include "platform/ps5/log.h"

#include <ps5platform/kernel.h>
#ifndef MARIACHII_HOST_BUILD
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
#endif

#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <new>
#include <sys/mman.h>
#include <unistd.h>
#include <vector>
#include <x86intrin.h>

namespace mariachii::cpu {

struct PcTraceEntry {
    uint64_t ns;
    uint64_t pc;
    uint64_t tls;
    uint64_t x8;
    uint64_t val;
};
PcTraceEntry g_pc_trace[64]{};
std::atomic<uint64_t> g_pc_trace_idx{0};

namespace {

void MariachiiSimdCrypto(CpuState* st, uint32_t insn) {
    auto rol32 = [](uint32_t v, unsigned s) -> uint32_t { return (v << s) | (v >> (32u - s)); };
    auto ror32 = [](uint32_t v, unsigned s) -> uint32_t { return (v >> s) | (v << (32u - s)); };
    const uint32_t rd = insn & 31u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rm = (insn >> 16) & 31u;

    // 3-register SHA-1 / SHA-256: 0101 1110 000 Rm 0 opcode(14:12) 00 Rn Rd
    if ((insn & 0xFFE08C00u) == 0x5E000000u) {
        const uint32_t opc = (insn >> 12) & 7u;
        uint32_t x[4], y[4], z[4];
        std::memcpy(x, &st->v[rd], 16);
        std::memcpy(y, &st->v[rn], 16);
        std::memcpy(z, &st->v[rm], 16);
        if (opc <= 2u) { // SHA1C (0), SHA1P (1), SHA1M (2)
            uint32_t e = y[0];
            for (int i = 0; i < 4; ++i) {
                uint32_t t = 0;
                if (opc == 0u) t = ((x[2] ^ x[3]) & x[1]) ^ x[3];
                else if (opc == 1u) t = x[1] ^ x[2] ^ x[3];
                else t = (x[1] & x[2]) | ((x[1] | x[2]) & x[3]);
                const uint32_t next_a = e + rol32(x[0], 5u) + t + z[i];
                const uint32_t rot_b = rol32(x[1], 30u);
                e = x[3];
                x[3] = x[2];
                x[2] = rot_b;
                x[1] = x[0];
                x[0] = next_a;
            }
            std::memcpy(&st->v[rd], x, 16);
            return;
        }
        if (opc == 3u) { // SHA1SU0
            uint32_t res[4];
            res[0] = x[2] ^ x[0] ^ z[0];
            res[1] = x[3] ^ x[1] ^ z[1];
            res[2] = y[0] ^ x[2] ^ z[2];
            res[3] = y[1] ^ x[3] ^ z[3];
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 4u || opc == 5u) { // SHA256H (4), SHA256H2 (5)
            uint32_t a[4], b[4];
            if (opc == 4u) {
                std::memcpy(a, x, 16);
                std::memcpy(b, y, 16);
            } else {
                std::memcpy(a, y, 16);
                std::memcpy(b, x, 16);
            }
            for (int i = 0; i < 4; ++i) {
                const uint32_t chs = ((b[1] ^ b[2]) & b[0]) ^ b[2];
                const uint32_t maj = (a[0] & a[1]) | ((a[0] | a[1]) & a[2]);
                const uint32_t s1 = ror32(b[0], 6u) ^ ror32(b[0], 11u) ^ ror32(b[0], 25u);
                const uint32_t s0 = ror32(a[0], 2u) ^ ror32(a[0], 13u) ^ ror32(a[0], 22u);
                const uint32_t t1 = b[3] + s1 + chs + z[i];
                const uint32_t t2 = s0 + maj;
                b[3] = b[2]; b[2] = b[1]; b[1] = b[0]; b[0] = a[3] + t1;
                a[3] = a[2]; a[2] = a[1]; a[1] = a[0]; a[0] = t1 + t2;
            }
            std::memcpy(&st->v[rd], (opc == 4u) ? a : b, 16);
            return;
        }
        if (opc == 6u) { // SHA256SU1
            auto sig1 = [&](uint32_t v) -> uint32_t {
                return ror32(v, 17u) ^ ror32(v, 19u) ^ (v >> 10u);
            };
            const uint32_t t0[4] = {y[1], y[2], y[3], z[0]};
            uint32_t res[4];
            res[0] = x[0] + t0[0] + sig1(z[2]);
            res[1] = x[1] + t0[1] + sig1(z[3]);
            res[2] = x[2] + t0[2] + sig1(res[0]);
            res[3] = x[3] + t0[3] + sig1(res[1]);
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        return;
    }

    // 2-register SHA-1 / SHA-256: 0101 1110 0010 1000 000 opcode(13:12) 10 Rn Rd
    if ((insn & 0xFFFFCC00u) == 0x5E280800u) {
        const uint32_t opc = (insn >> 12) & 3u;
        uint32_t x[4], y[4];
        std::memcpy(x, &st->v[rd], 16);
        std::memcpy(y, &st->v[rn], 16);
        if (opc == 0u) { // SHA1H
            const uint32_t res[4] = {rol32(y[0], 30u), 0u, 0u, 0u};
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 1u) { // SHA1SU1
            uint32_t res[4];
            res[0] = rol32(x[0] ^ y[1], 1u);
            res[1] = rol32(x[1] ^ y[2], 1u);
            res[2] = rol32(x[2] ^ y[3], 1u);
            res[3] = rol32(x[3] ^ res[0], 1u);
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        if (opc == 2u) { // SHA256SU0
            const uint32_t t[4] = {x[1], x[2], x[3], y[0]};
            uint32_t res[4];
            for (int i = 0; i < 4; ++i) {
                const uint32_t sig0 = ror32(t[i], 7u) ^ ror32(t[i], 18u) ^ (t[i] >> 3u);
                res[i] = x[i] + sig0;
            }
            std::memcpy(&st->v[rd], res, 16);
            return;
        }
        return;
    }

    // AES single-round / MixColumns: 0100 1110 0010 1000 01 opcode(13:12) 10 Rn Rd
    if ((insn & 0xFFFFCC00u) == 0x4E284800u) {
        static constexpr uint8_t kSbox[256] = {
            0x63,0x7c,0x77,0x7b,0xf2,0x6b,0x6f,0xc5,0x30,0x01,0x67,0x2b,0xfe,0xd7,0xab,0x76,
            0xca,0x82,0xc9,0x7d,0xfa,0x59,0x47,0xf0,0xad,0xd4,0xa2,0xaf,0x9c,0xa4,0x72,0xc0,
            0xb7,0xfd,0x93,0x26,0x36,0x3f,0xf7,0xcc,0x34,0xa5,0xe5,0xf1,0x71,0xd8,0x31,0x15,
            0x04,0xc7,0x23,0xc3,0x18,0x96,0x05,0x9a,0x07,0x12,0x80,0xe2,0xeb,0x27,0xb2,0x75,
            0x09,0x83,0x2c,0x1a,0x1b,0x6e,0x5a,0xa0,0x52,0x3b,0xd6,0xb3,0x29,0xe3,0x2f,0x84,
            0x53,0xd1,0x00,0xed,0x20,0xfc,0xb1,0x5b,0x6a,0xcb,0xbe,0x39,0x4a,0x4c,0x58,0xcf,
            0xd0,0xef,0xaa,0xfb,0x43,0x4d,0x33,0x85,0x45,0xf9,0x02,0x7f,0x50,0x3c,0x9f,0xa8,
            0x51,0xa3,0x40,0x8f,0x92,0x9d,0x38,0xf5,0xbc,0xb6,0xda,0x21,0x10,0xff,0xf3,0xd2,
            0xcd,0x0c,0x13,0xec,0x5f,0x97,0x44,0x17,0xc4,0xa7,0x7e,0x3d,0x64,0x5d,0x19,0x73,
            0x60,0x81,0x4f,0xdc,0x22,0x2a,0x90,0x88,0x46,0xee,0xb8,0x14,0xde,0x5e,0x0b,0xdb,
            0xe0,0x32,0x3a,0x0a,0x49,0x06,0x24,0x5c,0xc2,0xd3,0xac,0x62,0x91,0x95,0xe4,0x79,
            0xe7,0xc8,0x37,0x6d,0x8d,0xd5,0x4e,0xa9,0x6c,0x56,0xf4,0xea,0x65,0x7a,0xae,0x08,
            0xba,0x78,0x25,0x2e,0x1c,0xa6,0xb4,0xc6,0xe8,0xdd,0x74,0x1f,0x4b,0xbd,0x8b,0x8a,
            0x70,0x3e,0xb5,0x66,0x48,0x03,0xf6,0x0e,0x61,0x35,0x57,0xb9,0x86,0xc1,0x1d,0x9e,
            0xe1,0xf8,0x98,0x11,0x69,0xd9,0x8e,0x94,0x9b,0x1e,0x87,0xe9,0xce,0x55,0x28,0xdf,
            0x8c,0xa1,0x89,0x0d,0xbf,0xe6,0x42,0x68,0x41,0x99,0x2d,0x0f,0xb0,0x54,0xbb,0x16,
        };
        static constexpr uint8_t kInvSbox[256] = {
            0x52,0x09,0x6a,0xd5,0x30,0x36,0xa5,0x38,0xbf,0x40,0xa3,0x9e,0x81,0xf3,0xd7,0xfb,
            0x7c,0xe3,0x39,0x82,0x9b,0x2f,0xff,0x87,0x34,0x8e,0x43,0x44,0xc4,0xde,0xe9,0xcb,
            0x54,0x7b,0x94,0x32,0xa6,0xc2,0x23,0x3d,0xee,0x4c,0x95,0x0b,0x42,0xfa,0xc3,0x4e,
            0x08,0x2e,0xa1,0x66,0x28,0xd9,0x24,0xb2,0x76,0x5b,0xa2,0x49,0x6d,0x8b,0xd1,0x25,
            0x72,0xf8,0xf6,0x64,0x86,0x68,0x98,0x16,0xd4,0xa4,0x5c,0xcc,0x5d,0x65,0xb6,0x92,
            0x6c,0x70,0x48,0x50,0xfd,0xed,0xb9,0xda,0x5e,0x15,0x46,0x57,0xa7,0x8d,0x9d,0x84,
            0x90,0xd8,0xab,0x00,0x8c,0xbc,0xd3,0x0a,0xf7,0xe4,0x58,0x05,0xb8,0xb3,0x45,0x06,
            0xd0,0x2c,0x1e,0x8f,0xca,0x3f,0x0f,0x02,0xc1,0xaf,0xbd,0x03,0x01,0x13,0x8a,0x6b,
            0x3a,0x91,0x11,0x41,0x4f,0x67,0xdc,0xea,0x97,0xf2,0xcf,0xce,0xf0,0xb4,0xe6,0x73,
            0x96,0xac,0x74,0x22,0xe7,0xad,0x35,0x85,0xe2,0xf9,0x37,0xe8,0x1c,0x75,0xdf,0x6e,
            0x47,0xf1,0x1a,0x71,0x1d,0x29,0xc5,0x89,0x6f,0xb7,0x62,0x0e,0xaa,0x18,0xbe,0x1b,
            0xfc,0x56,0x3e,0x4b,0xc6,0xd2,0x79,0x20,0x9a,0xdb,0xc0,0xfe,0x78,0xcd,0x5a,0xf4,
            0x1f,0xdd,0xa8,0x33,0x88,0x07,0xc7,0x31,0xb1,0x12,0x10,0x59,0x27,0x80,0xec,0x5f,
            0x60,0x51,0x7f,0xa9,0x19,0xb5,0x4a,0x0d,0x2d,0xe5,0x7a,0x9f,0x93,0xc9,0x9c,0xef,
            0xa0,0xe0,0x3b,0x4d,0xae,0x2a,0xf5,0xb0,0xc8,0xeb,0xbb,0x3c,0x83,0x53,0x99,0x61,
            0x17,0x2b,0x04,0x7e,0xba,0x77,0xd6,0x26,0xe1,0x69,0x14,0x63,0x55,0x21,0x0c,0x7d,
        };
        static constexpr uint8_t kShiftRows[16] = {0,5,10,15, 4,9,14,3, 8,13,2,7, 12,1,6,11};
        static constexpr uint8_t kInvShiftRows[16] = {0,13,10,7, 4,1,14,11, 8,5,2,15, 12,9,6,3};
        auto xtime = [](uint8_t a) -> uint8_t {
            return static_cast<uint8_t>((a << 1) ^ ((a & 0x80u) ? 0x1Bu : 0u));
        };
        auto gf_mul = [&](uint8_t a, uint8_t b) -> uint8_t {
            uint8_t p = 0;
            for (int i = 0; i < 4; ++i) {
                if (b & 1u) p ^= a;
                a = xtime(a);
                b >>= 1;
            }
            return p;
        };
        const uint32_t opc = (insn >> 12) & 3u;
        uint8_t d[16], n[16], out[16];
        std::memcpy(d, &st->v[rd], 16);
        std::memcpy(n, &st->v[rn], 16);
        if (opc == 0u || opc == 1u) { // AESE / AESD
            uint8_t xored[16];
            for (int i = 0; i < 16; ++i) xored[i] = d[i] ^ n[i];
            if (opc == 0u) {
                for (int i = 0; i < 16; ++i) out[i] = kSbox[xored[kShiftRows[i]]];
            } else {
                for (int i = 0; i < 16; ++i) out[i] = kInvSbox[xored[kInvShiftRows[i]]];
            }
        } else if (opc == 2u) { // AESMC
            for (int c = 0; c < 4; ++c) {
                const uint8_t s0 = n[4 * c + 0], s1 = n[4 * c + 1], s2 = n[4 * c + 2], s3 = n[4 * c + 3];
                const uint8_t x0 = xtime(s0), x1 = xtime(s1), x2 = xtime(s2), x3 = xtime(s3);
                out[4 * c + 0] = x0 ^ x1 ^ s1 ^ s2 ^ s3;
                out[4 * c + 1] = s0 ^ x1 ^ x2 ^ s2 ^ s3;
                out[4 * c + 2] = s0 ^ s1 ^ x2 ^ x3 ^ s3;
                out[4 * c + 3] = x0 ^ s0 ^ s1 ^ s2 ^ x3;
            }
        } else { // AESIMC
            for (int c = 0; c < 4; ++c) {
                const uint8_t s0 = n[4 * c + 0], s1 = n[4 * c + 1], s2 = n[4 * c + 2], s3 = n[4 * c + 3];
                out[4 * c + 0] = gf_mul(s0, 14) ^ gf_mul(s1, 11) ^ gf_mul(s2, 13) ^ gf_mul(s3, 9);
                out[4 * c + 1] = gf_mul(s0, 9)  ^ gf_mul(s1, 14) ^ gf_mul(s2, 11) ^ gf_mul(s3, 13);
                out[4 * c + 2] = gf_mul(s0, 13) ^ gf_mul(s1, 9)  ^ gf_mul(s2, 14) ^ gf_mul(s3, 11);
                out[4 * c + 3] = gf_mul(s0, 11) ^ gf_mul(s1, 13) ^ gf_mul(s2, 9)  ^ gf_mul(s3, 14);
            }
        }
        std::memcpy(&st->v[rd], out, 16);
    }
}

// Use the result of LAHF and SETO in the JIT, with x86 subtraction's
// borrow convention. Architectural NZCV is materialized only at boundaries.
constexpr uint32_t PackJitFlags(uint32_t nzcv) {
    return (((nzcv >> 28) * 0x1081u) & 0xc101u) ^ 0x300u;
}
constexpr uint32_t GuestFlags(uint32_t native) {
    return (((native & 0xc101u) * 0x10210000u) & 0xf0000000u) ^ 0x20000000u;
}
static_assert([] {
    for (uint32_t i = 0; i < 16; ++i)
        if (GuestFlags(PackJitFlags(i << 28)) != (i << 28)) return false;
    return true;
}());

void MariachiiSimdLdStMulti(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool post_idx = ((insn >> 23) & 1u) != 0;
    const bool is_load = ((insn >> 22) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t sz = (insn >> 10) & 3u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rt = insn & 31u;
    int nregs = 0, interleave = 1;
    switch (opc) {
    case 0x0u: nregs = 4; interleave = 4; break;
    case 0x2u: nregs = 4; interleave = 1; break;
    case 0x4u: nregs = 3; interleave = 3; break;
    case 0x6u: nregs = 3; interleave = 1; break;
    case 0x7u: nregs = 1; interleave = 1; break;
    case 0x8u: nregs = 2; interleave = 2; break;
    case 0xAu: nregs = 2; interleave = 1; break;
    default: return;
    }
    const int reg_bytes = is_q ? 16 : 8;
    const int esize = 1 << sz;
    const int elems = reg_bytes / esize;
    const uint64_t addr = (rn == 31u) ? st->sp : st->x[rn];
    uint8_t* mem = st->fastmem_base + addr;
    if (interleave == 1) {
        for (int r = 0; r < nregs; ++r) {
            const uint32_t v = (rt + r) & 31u;
            if (is_load) {
                uint8_t tmp[16]{};
                std::memcpy(tmp, mem + r * reg_bytes, static_cast<size_t>(reg_bytes));
                std::memcpy(&st->v[v], tmp, 16);
            } else {
                std::memcpy(mem + r * reg_bytes, &st->v[v], static_cast<size_t>(reg_bytes));
            }
        }
    } else {
        uint8_t regs[4][16]{};
        if (!is_load) {
            for (int r = 0; r < nregs; ++r) std::memcpy(regs[r], &st->v[(rt + r) & 31u], 16);
        }
        size_t off = 0;
        for (int e = 0; e < elems; ++e) {
            for (int r = 0; r < nregs; ++r) {
                if (is_load) std::memcpy(regs[r] + e * esize, mem + off, static_cast<size_t>(esize));
                else std::memcpy(mem + off, regs[r] + e * esize, static_cast<size_t>(esize));
                off += static_cast<size_t>(esize);
            }
        }
        if (is_load) {
            for (int r = 0; r < nregs; ++r) std::memcpy(&st->v[(rt + r) & 31u], regs[r], 16);
        }
    }
    if (is_load) {
        if (st->read_watch_table != nullptr && st->read_watch_fn != nullptr && rn != 31u) {
            const uint64_t bytes = static_cast<uint64_t>(nregs * reg_bytes);
            const uint64_t b0 = addr >> kReadWatchShift;
            const uint64_t b1 = (addr + (bytes > 0u ? bytes - 1ull : 0ull)) >> kReadWatchShift;
            for (uint64_t b = b0; b <= b1; ++b) {
                if (st->read_watch_table[b & kReadWatchMask] != 0u) {
                    st->read_watch_fn(addr, st->read_watch_ctx);
                    break;
                }
            }
        }
    } else {
        uint8_t* dp = (st->dirty_pages_ptr != nullptr) ? *st->dirty_pages_ptr : st->dirty_pages;
        if (dp != nullptr) {
            MarkGuestDirtyPages(dp, addr, static_cast<uint64_t>(nregs * reg_bytes));
        }
    }
    if (post_idx) {
        const uint64_t delta = (rm == 31u) ? static_cast<uint64_t>(nregs * reg_bytes) : st->x[rm];
        if (rn == 31u) st->sp += delta;
        else st->x[rn] += delta;
    }
}

void MariachiiSimd3SameInt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t a[16], b[16], d[16];
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);
    const int esize = 1 << sz;
    const int nbytes = is_scalar ? esize : (is_q ? 16 : 8);
    const int lanes = is_scalar ? 1 : (nbytes / esize);
    const uint64_t emask = (esize == 8) ? ~0ull : ((1ull << (esize * 8)) - 1ull);
    const int bits = esize * 8;
    uint8_t out[16]{};
    if (!is_scalar && (opc == 0x14u || opc == 0x15u || (opc == 0x17u && !is_u))) {
        const int half = lanes / 2;
        for (int i = 0; i < lanes; ++i) {
            const uint8_t* src = (i < half) ? a : b;
            const int pair_idx = (i < half) ? (i * 2) : ((i - half) * 2);
            uint64_t ua = 0, ub = 0;
            std::memcpy(&ua, src + pair_idx * esize, static_cast<size_t>(esize));
            std::memcpy(&ub, src + (pair_idx + 1) * esize, static_cast<size_t>(esize));
            const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
            const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
            uint64_t r = 0;
            if (opc == 0x17u) r = ua + ub; // ADDP
            else if (opc == 0x14u) r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); // UMAXP/SMAXP
            else r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); // UMINP/SMINP
            r &= emask;
            std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    for (int i = 0; i < lanes; ++i) {
        uint64_t ua = 0, ub = 0, ud = 0;
        std::memcpy(&ua, a + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ub, b + i * esize, static_cast<size_t>(esize));
        std::memcpy(&ud, d + i * esize, static_cast<size_t>(esize));
        const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
        const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u: { // SHADD / UHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb) >> 1);
            break;
        }
        case 0x01u: { // SQADD / UQADD
            if (is_u) {
                const __uint128_t s = static_cast<__uint128_t>(ua) + ub;
                r = (s > emask) ? emask : static_cast<uint64_t>(s);
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) + sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                r = static_cast<uint64_t>(s > smax ? smax : (s < smin ? smin : s));
            }
            break;
        }
        case 0x02u: { // SRHADD / URHADD
            if (is_u) r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + ub + 1) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + sb + 1) >> 1);
            break;
        }
        case 0x04u: { // SHSUB / UHSUB
            if (is_u) r = static_cast<uint64_t>((static_cast<__int128_t>(ua) - static_cast<__int128_t>(ub)) >> 1);
            else r = static_cast<uint64_t>((static_cast<__int128_t>(sa) - sb) >> 1);
            break;
        }
        case 0x05u: { // SQSUB / UQSUB
            if (is_u) {
                r = (ua > ub) ? (ua - ub) : 0ull;
            } else {
                const __int128_t s = static_cast<__int128_t>(sa) - sb;
                const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                r = static_cast<uint64_t>(s > smax ? smax : (s < smin ? smin : s));
            }
            break;
        }
        case 0x06u: r = (is_u ? (ua > ub) : (sa > sb)) ? emask : 0ull; break;   // CMGT / CMHI
        case 0x07u: r = (is_u ? (ua >= ub) : (sa >= sb)) ? emask : 0ull; break; // CMGE / CMHS
        case 0x0Eu: { // SABD / UABD
            if (is_u) r = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                r = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            break;
        }
        case 0x0Fu: { // SABA / UABA
            uint64_t ad = 0;
            if (is_u) ad = (ua >= ub) ? (ua - ub) : (ub - ua);
            else {
                const __int128_t diff = static_cast<__int128_t>(sa) - sb;
                ad = static_cast<uint64_t>(diff < 0 ? -diff : diff);
            }
            r = ud + ad;
            break;
        }
        case 0x11u: r = (is_u ? (ua == ub) : ((ua & ub) != 0)) ? emask : 0ull; break; // CMEQ / CMTST
        case 0x0Cu: r = is_u ? (ua > ub ? ua : ub) : static_cast<uint64_t>(sa > sb ? sa : sb); break; // UMAX/SMAX
        case 0x0Du: r = is_u ? (ua < ub ? ua : ub) : static_cast<uint64_t>(sa < sb ? sa : sb); break; // UMIN/SMIN
        case 0x10u: r = is_u ? (ua - ub) : (ua + ub); break;                    // SUB / ADD
        case 0x13u: // MUL (U=0) / PMUL (U=1, sz=0: 8-bit GF(2) polynomial multiply)
            if (is_u) {
                uint64_t pr = 0;
                for (int bit = 0; bit < bits; ++bit) {
                    if ((ub >> bit) & 1ull) pr ^= (ua << bit);
                }
                r = pr;
            } else {
                r = ua * ub;
            }
            break;
        case 0x12u: r = is_u ? (ud - ua * ub) : (ud + ua * ub); break;          // MLS / MLA
        case 0x08u: // SSHL / USHL
        case 0x09u: // SQSHL / UQSHL
        case 0x0Au: // SRSHL / URSHL
        case 0x0Bu: { // SQRSHL / UQRSHL
            const int sh = static_cast<int8_t>(ub & 0xFFu);
            const bool rounding = (opc == 0x0Au || opc == 0x0Bu);
            const bool saturating = (opc == 0x09u || opc == 0x0Bu);
            if (sh >= 0) {
                if (!saturating) {
                    r = (sh >= bits) ? 0ull : (ua << sh);
                } else if (is_u) {
                    if (ua == 0ull) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = emask;
                    } else {
                        const __uint128_t val = static_cast<__uint128_t>(ua) << sh;
                        r = (val > emask) ? emask : static_cast<uint64_t>(val);
                    }
                } else {
                    const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
                    const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
                    if (sa == 0) {
                        r = 0ull;
                    } else if (sh >= bits) {
                        r = static_cast<uint64_t>(sa > 0 ? smax : smin);
                    } else {
                        const __int128_t val = static_cast<__int128_t>(
                            static_cast<__uint128_t>(static_cast<__int128_t>(sa)) << sh);
                        r = static_cast<uint64_t>(val > smax ? smax : (val < smin ? smin : val));
                    }
                }
            } else {
                const int rsh = -sh;
                if (is_u) {
                    if (rsh < bits) {
                        const __uint128_t round = rounding ? (static_cast<__uint128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__uint128_t>(ua) + round) >> rsh);
                    } else if (rsh == bits && rounding) {
                        r = (ua >> (bits - 1)) & 1ull;
                    } else {
                        r = 0ull;
                    }
                } else {
                    if (rsh < bits) {
                        const __int128_t round = rounding ? (static_cast<__int128_t>(1) << (rsh - 1)) : 0;
                        r = static_cast<uint64_t>((static_cast<__int128_t>(sa) + round) >> rsh);
                    } else {
                        r = rounding ? 0ull : static_cast<uint64_t>(sa < 0 ? -1ll : 0ll);
                    }
                }
            }
            break;
        }
        case 0x16u: { // SQDMULH (U=0) / SQRDMULH (U=1), sz=1 (16-bit) or sz=2 (32-bit)
            const __int128_t round = is_u ? (static_cast<__int128_t>(1) << (bits - 1)) : 0;
            const __int128_t prod = (static_cast<__int128_t>(sa) * sb * 2 + round) >> bits;
            const __int128_t smax = (static_cast<__int128_t>(1) << (bits - 1)) - 1;
            const __int128_t smin = -(static_cast<__int128_t>(1) << (bits - 1));
            r = static_cast<uint64_t>(prod > smax ? smax : (prod < smin ? smin : prod));
            break;
        }
        default: break;
        }
        r &= emask;
        std::memcpy(out + i * esize, &r, static_cast<size_t>(esize));
    }
    std::memcpy(&st->v[rd], out, 16);
}

void MariachiiSimdDotProd(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const bool by_elem = ((insn >> 24) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const uint32_t idx = (((insn >> 11) & 1u) << 1) | ((insn >> 21) & 1u);
    uint8_t src_n[16], src_m[16];
    uint32_t dst[4]{}, out[4]{};
    std::memcpy(src_n, &st->v[rn], 16);
    std::memcpy(src_m, &st->v[rm], 16);
    std::memcpy(dst, &st->v[rd], 16);
    const uint32_t lanes = q ? 4u : 2u;
    for (uint32_t i = 0; i < lanes; ++i) {
        uint32_t acc = dst[i];
        const uint32_t m_base = by_elem ? (idx * 4u) : (i * 4u);
        for (uint32_t k = 0; k < 4u; ++k) {
            if (is_u) {
                acc += static_cast<uint32_t>(src_n[i * 4u + k]) *
                       static_cast<uint32_t>(src_m[m_base + k]);
            } else {
                const int32_t a = static_cast<int8_t>(src_n[i * 4u + k]);
                const int32_t b = static_cast<int8_t>(src_m[m_base + k]);
                acc += static_cast<uint32_t>(a * b);
            }
        }
        out[i] = acc;
    }
    std::memcpy(&st->v[rd], out, 16);
}

// BEGIN arm-fp-minmax (exact A64 FMAX/FMIN/FMAXNM/FMINNM, FPCR.DN=0; tested against arm64 hardware)
// x86 max/min (and a > b ? a : b) return the second operand for NaN and for +0 vs -0; A64 propagates
// the NaN (signaling first, then quiet, operand n before m, quieted) and orders -0 below +0.
template <typename F> struct ArmFpBits;
template <> struct ArmFpBits<float> { using U = uint32_t; static constexpr U kQuiet = 1u << 22; };
template <> struct ArmFpBits<double> { using U = uint64_t; static constexpr U kQuiet = 1ull << 51; };
template <typename F> inline typename ArmFpBits<F>::U ArmFpToBits(F x) {
    typename ArmFpBits<F>::U u; std::memcpy(&u, &x, sizeof(u)); return u;
}
template <typename F> inline F ArmFpFromBits(typename ArmFpBits<F>::U u) {
    F x; std::memcpy(&x, &u, sizeof(x)); return x;
}
template <typename F> inline bool ArmIsSNaN(F x) {
    return std::isnan(x) && (ArmFpToBits(x) & ArmFpBits<F>::kQuiet) == 0;
}
template <typename F> inline F ArmProcessNaNs(F a, F b) {
    if (ArmIsSNaN(a)) return ArmFpFromBits<F>(ArmFpToBits(a) | ArmFpBits<F>::kQuiet);
    if (ArmIsSNaN(b)) return ArmFpFromBits<F>(ArmFpToBits(b) | ArmFpBits<F>::kQuiet);
    return std::isnan(a) ? a : b;
}
template <typename F> inline F ArmFmax(F a, F b) {
    if (std::isnan(a) || std::isnan(b)) return ArmProcessNaNs(a, b);
    if (a == b) return ArmFpFromBits<F>(ArmFpToBits(a) & ArmFpToBits(b)); // max(+0,-0) = +0
    return a > b ? a : b;
}
template <typename F> inline F ArmFmin(F a, F b) {
    if (std::isnan(a) || std::isnan(b)) return ArmProcessNaNs(a, b);
    if (a == b) return ArmFpFromBits<F>(ArmFpToBits(a) | ArmFpToBits(b)); // min(+0,-0) = -0
    return a < b ? a : b;
}
template <typename F> inline F ArmFmaxnm(F a, F b) {
    const bool qa = std::isnan(a) && !ArmIsSNaN(a), qb = std::isnan(b) && !ArmIsSNaN(b);
    if (qa && !std::isnan(b)) return b;
    if (qb && !std::isnan(a)) return a;
    return ArmFmax(a, b);
}
template <typename F> inline F ArmFminnm(F a, F b) {
    const bool qa = std::isnan(a) && !ArmIsSNaN(a), qb = std::isnan(b) && !ArmIsSNaN(b);
    if (qa && !std::isnan(b)) return b;
    if (qb && !std::isnan(a)) return a;
    return ArmFmin(a, b);
}
// END arm-fp-minmax

// A64 FPRoundInt / FPToFixed: mode 0 N (ties to even), 1 P, 2 M, 3 Z, 4 A (ties away); NaN -> 0, saturating.
inline double ArmRoundMode(double v, int mode) {
    switch (mode) {
    case 1: return std::ceil(v);
    case 2: return std::floor(v);
    case 3: return std::trunc(v);
    case 4: return std::round(v);
    default: return std::nearbyint(v);
    }
}
inline uint64_t ArmFpToInt(double v, int mode, bool is_unsigned, bool is64) {
    if (std::isnan(v)) return 0;
    const double r = ArmRoundMode(v, mode);
    if (is_unsigned) {
        if (r <= 0.0) return 0;
        if (r >= (is64 ? 18446744073709551616.0 : 4294967296.0)) return is64 ? ~0ull : 0xFFFFFFFFull;
        return static_cast<uint64_t>(r);
    }
    const double lim = is64 ? 9223372036854775808.0 : 2147483648.0;
    if (r >= lim) return is64 ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull;
    if (r < -lim) return is64 ? 0x8000000000000000ull : 0x80000000ull;
    const int64_t i = static_cast<int64_t>(r);
    return is64 ? static_cast<uint64_t>(i) : static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(i)));
}
// AdvSIMD 2-reg misc decode: FCVT{N,M,A,P,Z}{S,U} rounding mode, or -1.
inline int ArmSimdFcvtMode(uint32_t opc, bool sz_hi) {
    if (opc == 0x1Au) return sz_hi ? 1 : 0;
    if (opc == 0x1Bu) return sz_hi ? 3 : 2;
    if (opc == 0x1Cu && !sz_hi) return 4;
    return -1;
}
// FRINT{N,M,P,Z,A,X,I} rounding mode (X and I use FPCR's, round to nearest even), or -1.
inline int ArmSimdFrintMode(uint32_t opc, bool u, bool sz_hi) {
    if (opc == 0x18u && !u) return sz_hi ? 1 : 0;
    if (opc == 0x19u && !u) return sz_hi ? 3 : 2;
    if (opc == 0x18u && u && !sz_hi) return 4;
    if (opc == 0x19u && u) return 0;
    return -1;
}

// UCVTF from a 64-bit register: CVTSI2SS/SD is signed only. Returns the result's bit pattern.
extern "C" [[maybe_unused]] uint64_t MariachiiU64ToFp(uint64_t x, uint32_t is_d) {
    uint64_t out = 0;
    if (is_d != 0u) {
        const double d = static_cast<double>(x);
        std::memcpy(&out, &d, 8);
    } else {
        const float f = static_cast<float>(x);
        std::memcpy(&out, &f, 4);
    }
    return out;
}

// Scalar FRINTA: x86 ROUNDSS/SD has no ties-away mode.
extern "C" void MariachiiScalarFrinta(CpuState* st, uint32_t insn) {
    const uint32_t rn = (insn >> 5) & 31u, rd = insn & 31u;
    uint64_t out = 0;
    if (((insn >> 22) & 1u) != 0) {
        double d;
        std::memcpy(&d, &st->v[rn][0], 8);
        d = std::round(d);
        std::memcpy(&out, &d, 8);
    } else {
        float f;
        std::memcpy(&f, &st->v[rn][0], 4);
        f = std::round(f);
        std::memcpy(&out, &f, 4);
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}

template <typename F>
static inline F ArmFrecps(F a, F b) {
    if ((a == F(0) && std::isinf(b)) || (std::isinf(a) && b == F(0))) return F(2);
    return std::fma(-a, b, F(2));
}
template <typename F>
static inline F ArmFrsqrts(F a, F b) {
    if ((a == F(0) && std::isinf(b)) || (std::isinf(a) && b == F(0))) return F(1.5);
    return std::fma(-a, b, F(3)) * F(0.5);
}
template <typename F>
static inline F ArmFmulx(F a, F b) {
    if ((a == F(0) && std::isinf(b)) || (std::isinf(a) && b == F(0))) {
        return (std::signbit(a) != std::signbit(b)) ? F(-2) : F(2);
    }
    return a * b;
}
static inline float ArmF64ToF32RoundOdd(double d) {
    const float f = static_cast<float>(d);
    if (std::isnan(d) || static_cast<double>(f) == d) return f;
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    const uint32_t sign = u & 0x80000000u;
    if (std::isinf(f)) {
        // Finite double overflow in round-to-odd yields max finite float (odd LSB).
        u = sign | 0x7F7FFFFFu;
    } else if (f == 0.0f) {
        // Non-zero double underflow in round-to-odd yields min subnormal float (odd LSB).
        u = sign | 0x00000001u;
    } else if ((u & 1u) == 0u) {
        u = (std::fabs(static_cast<double>(f)) > std::fabs(d)) ? (u - 1u) : (u + 1u);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, 4);
    return out;
}
static inline uint16_t ArmFpToInt16(double v, bool is_unsigned) {
    if (std::isnan(v)) return 0u;
    const double r = std::trunc(v);
    if (is_unsigned) {
        if (r <= 0.0) return 0u;
        if (r >= 65535.0) return 0xFFFFu;
        return static_cast<uint16_t>(r);
    }
    if (r >= 32767.0) return 0x7FFFu;
    if (r <= -32768.0) return 0x8000u;
    return static_cast<uint16_t>(static_cast<int16_t>(r));
}

// AdvSIMD 3-Same FP catch-all (FADD/FSUB/FMUL/FMULX/FDIV/FMLA/FMLS/FADDP/FMAX/FMIN/FMAXP/FMINP/FMAXNMP/FMINNMP/FCM*/FABD for 2S/4S/2D)
extern "C" void MariachiiSimd3SameFp(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        float a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        uint32_t ri[4]{};
        bool is_cmp = false;
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = a[i] + b[i];                          // FADD
            else if (opc == 0x1Au && !u && sz_hi) r[i] = a[i] - b[i];                      // FSUB
            else if (opc == 0x1Au && u && !sz_hi) {                                        // FADDP
                const int p = i * 2;
                const float x = (p < n) ? a[p] : b[p - n];
                const float y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = x + y;
            } else if (opc == 0x1Bu && u && !sz_hi) r[i] = a[i] * b[i];                    // FMUL
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = ArmFmulx(a[i], b[i]);            // FMULX
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = a[i] / b[i];                      // FDIV
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = ArmFrecps(a[i], b[i]);           // FRECPS
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = ArmFrsqrts(a[i], b[i]);           // FRSQRTS
            else if (opc == 0x19u && !u && !sz_hi) r[i] = std::fma(a[i], b[i], d[i]);      // FMLA
            else if (opc == 0x19u && !u && sz_hi) r[i] = std::fma(-a[i], b[i], d[i]);      // FMLS
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = ArmFmax(a[i], b[i]);             // FMAX
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = ArmFmin(a[i], b[i]);              // FMIN
            else if (opc == 0x18u && !u && !sz_hi) r[i] = ArmFmaxnm(a[i], b[i]);           // FMAXNM
            else if (opc == 0x18u && !u && sz_hi) r[i] = ArmFminnm(a[i], b[i]);            // FMINNM
            else if (opc == 0x18u && u && !sz_hi) {                                        // FMAXNMP
                const int p = i * 2;
                const float x = (p < n) ? a[p] : b[p - n];
                const float y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = ArmFmaxnm(x, y);
            } else if (opc == 0x18u && u && sz_hi) {                                       // FMINNMP
                const int p = i * 2;
                const float x = (p < n) ? a[p] : b[p - n];
                const float y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = ArmFminnm(x, y);
            } else if (opc == 0x1Eu && u && !sz_hi) {                                      // FMAXP
                const int p = i * 2;
                const float x = (p < n) ? a[p] : b[p - n];
                const float y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = ArmFmax(x, y);
            } else if (opc == 0x1Eu && u && sz_hi) {                                       // FMINP
                const int p = i * 2;
                const float x = (p < n) ? a[p] : b[p - n];
                const float y = (p + 1 < n) ? a[p + 1] : b[p + 1 - n];
                r[i] = ArmFmin(x, y);
            } else if (opc == 0x1Au && u && sz_hi) r[i] = std::fabs(a[i] - b[i]);          // FABD
            else if (opc == 0x1Cu && !u && !sz_hi) { is_cmp = true; ri[i] = (a[i] == b[i]) ? ~0u : 0u; } // FCMEQ
            else if (opc == 0x1Cu && u && !sz_hi) { is_cmp = true; ri[i] = (a[i] >= b[i]) ? ~0u : 0u; }  // FCMGE
            else if (opc == 0x1Cu && u && sz_hi) { is_cmp = true; ri[i] = (a[i] > b[i]) ? ~0u : 0u; }    // FCMGT
            else if (opc == 0x1Du && u && !sz_hi) { is_cmp = true; ri[i] = (std::fabs(a[i]) >= std::fabs(b[i])) ? ~0u : 0u; } // FACGE
            else if (opc == 0x1Du && u && sz_hi) { is_cmp = true; ri[i] = (std::fabs(a[i]) > std::fabs(b[i])) ? ~0u : 0u; }   // FACGT
        }
        std::memcpy(out, is_cmp ? static_cast<const void*>(ri) : static_cast<const void*>(r), static_cast<size_t>(n * 4));
    } else if (q || is_scalar) {
        const int n = is_scalar ? 1 : 2;
        double a[2]{}, b[2]{}, d[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        uint64_t ri[2]{};
        bool is_cmp = false;
        for (int i = 0; i < n; ++i) {
            if (opc == 0x1Au && !u && !sz_hi) r[i] = a[i] + b[i];
            else if (opc == 0x1Au && !u && sz_hi) r[i] = a[i] - b[i];
            else if (opc == 0x1Au && u && !sz_hi) r[i] = (i == 0) ? (a[0] + a[1]) : (b[0] + b[1]);
            else if (opc == 0x1Bu && u && !sz_hi) r[i] = a[i] * b[i];
            else if (opc == 0x1Bu && !u && !sz_hi) r[i] = ArmFmulx(a[i], b[i]);
            else if (opc == 0x1Fu && u && !sz_hi) r[i] = a[i] / b[i];
            else if (opc == 0x1Fu && !u && !sz_hi) r[i] = ArmFrecps(a[i], b[i]);
            else if (opc == 0x1Fu && !u && sz_hi) r[i] = ArmFrsqrts(a[i], b[i]);
            else if (opc == 0x19u && !u && !sz_hi) r[i] = std::fma(a[i], b[i], d[i]);
            else if (opc == 0x19u && !u && sz_hi) r[i] = std::fma(-a[i], b[i], d[i]);
            else if (opc == 0x1Eu && !u && !sz_hi) r[i] = ArmFmax(a[i], b[i]);
            else if (opc == 0x1Eu && !u && sz_hi) r[i] = ArmFmin(a[i], b[i]);
            else if (opc == 0x1Eu && u && !sz_hi) r[i] = (i == 0) ? ArmFmax(a[0], a[1]) : ArmFmax(b[0], b[1]);
            else if (opc == 0x1Eu && u && sz_hi) r[i] = (i == 0) ? ArmFmin(a[0], a[1]) : ArmFmin(b[0], b[1]);
            else if (opc == 0x18u && !u && !sz_hi) r[i] = ArmFmaxnm(a[i], b[i]);
            else if (opc == 0x18u && !u && sz_hi) r[i] = ArmFminnm(a[i], b[i]);
            else if (opc == 0x18u && u && !sz_hi) r[i] = (i == 0) ? ArmFmaxnm(a[0], a[1]) : ArmFmaxnm(b[0], b[1]);
            else if (opc == 0x18u && u && sz_hi) r[i] = (i == 0) ? ArmFminnm(a[0], a[1]) : ArmFminnm(b[0], b[1]);
            else if (opc == 0x1Au && u && sz_hi) r[i] = std::fabs(a[i] - b[i]);
            else if (opc == 0x1Cu && !u && !sz_hi) { is_cmp = true; ri[i] = (a[i] == b[i]) ? ~0ull : 0ull; }
            else if (opc == 0x1Cu && u && !sz_hi) { is_cmp = true; ri[i] = (a[i] >= b[i]) ? ~0ull : 0ull; }
            else if (opc == 0x1Cu && u && sz_hi) { is_cmp = true; ri[i] = (a[i] > b[i]) ? ~0ull : 0ull; }
            else if (opc == 0x1Du && u && !sz_hi) { is_cmp = true; ri[i] = (std::fabs(a[i]) >= std::fabs(b[i])) ? ~0ull : 0ull; }
            else if (opc == 0x1Du && u && sz_hi) { is_cmp = true; ri[i] = (std::fabs(a[i]) > std::fabs(b[i])) ? ~0ull : 0ull; }
        }
        std::memcpy(out, is_cmp ? static_cast<const void*>(ri) : static_cast<const void*>(r), static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
extern "C" void MariachiiSimd2RegMiscFp(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool sz_hi = ((insn >> 23) & 1u) != 0;
    const bool is_d = ((insn >> 22) & 1u) != 0;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    uint8_t out[16]{};
    if (!is_d) {
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        float a[4]{}, r[4]{};
        uint32_t au[4]{}, ru[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(au, &st->v[rn], 16);
        bool out_int = false;
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = std::fabs(a[i]);                       // FABS
            else if (opc == 0x0Fu && u && sz_hi) r[i] = -a[i];                             // FNEG
            else if (opc == 0x1Fu && u && sz_hi) r[i] = std::sqrt(a[i]);                   // FSQRT
            else if (opc == 0x1Du && !u && sz_hi) r[i] = 1.0f / a[i];                      // FRECPE
            else if (opc == 0x1Du && u && sz_hi) r[i] = 1.0f / std::sqrt(a[i]);            // FRSQRTE
            else if (opc == 0x1Du && !u && !sz_hi) r[i] = static_cast<float>(static_cast<int32_t>(au[i])); // SCVTF
            else if (opc == 0x1Du && u && !sz_hi) r[i] = static_cast<float>(au[i]);        // UCVTF
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) {                                    // FCVT{N,M,A,P,Z}{S,U}
                out_int = true;
                ru[i] = static_cast<uint32_t>(ArmFpToInt(a[i], ArmSimdFcvtMode(opc, sz_hi), u, false));
            } else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) {                              // FRINT{N,M,P,Z,A,X,I}
                r[i] = static_cast<float>(ArmRoundMode(a[i], ArmSimdFrintMode(opc, u, sz_hi)));
            }
            else if (opc == 0x0Cu && !u && sz_hi) { out_int = true; ru[i] = (a[i] > 0.0f) ? ~0u : 0u; }  // FCMGT #0
            else if (opc == 0x0Cu && u && sz_hi) { out_int = true; ru[i] = (a[i] >= 0.0f) ? ~0u : 0u; }  // FCMGE #0
            else if (opc == 0x0Du && !u && sz_hi) { out_int = true; ru[i] = (a[i] == 0.0f) ? ~0u : 0u; } // FCMEQ #0
            else if (opc == 0x0Du && u && sz_hi) { out_int = true; ru[i] = (a[i] <= 0.0f) ? ~0u : 0u; }  // FCMLE #0
            else if (opc == 0x0Eu && !u && sz_hi) { out_int = true; ru[i] = (a[i] < 0.0f) ? ~0u : 0u; }  // FCMLT #0
        }
        std::memcpy(out, out_int ? static_cast<const void*>(ru) : static_cast<const void*>(r), static_cast<size_t>(n * 4));
    } else if (is_scalar || q) {
        const int n = is_scalar ? 1 : 2;
        double a[2]{}, r[2]{};
        uint64_t au[2]{}, ru[2]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(au, &st->v[rn], 16);
        bool out_int = false;
        for (int i = 0; i < n; ++i) {
            if (opc == 0x0Fu && !u && sz_hi) r[i] = std::fabs(a[i]);
            else if (opc == 0x0Fu && u && sz_hi) r[i] = -a[i];
            else if (opc == 0x1Fu && u && sz_hi) r[i] = std::sqrt(a[i]);
            else if (opc == 0x1Du && !u && sz_hi) r[i] = 1.0 / a[i];
            else if (opc == 0x1Du && u && sz_hi) r[i] = 1.0 / std::sqrt(a[i]);
            else if (opc == 0x1Du && !u && !sz_hi) r[i] = static_cast<double>(static_cast<int64_t>(au[i]));
            else if (opc == 0x1Du && u && !sz_hi) r[i] = static_cast<double>(au[i]);
            else if (ArmSimdFcvtMode(opc, sz_hi) >= 0) {
                out_int = true;
                ru[i] = ArmFpToInt(a[i], ArmSimdFcvtMode(opc, sz_hi), u, true);
            } else if (ArmSimdFrintMode(opc, u, sz_hi) >= 0) {
                r[i] = ArmRoundMode(a[i], ArmSimdFrintMode(opc, u, sz_hi));
            }
            else if (opc == 0x0Cu && !u && sz_hi) { out_int = true; ru[i] = (a[i] > 0.0) ? ~0ull : 0ull; }
            else if (opc == 0x0Cu && u && sz_hi) { out_int = true; ru[i] = (a[i] >= 0.0) ? ~0ull : 0ull; }
            else if (opc == 0x0Du && !u && sz_hi) { out_int = true; ru[i] = (a[i] == 0.0) ? ~0ull : 0ull; }
            else if (opc == 0x0Du && u && sz_hi) { out_int = true; ru[i] = (a[i] <= 0.0) ? ~0ull : 0ull; }
            else if (opc == 0x0Eu && !u && sz_hi) { out_int = true; ru[i] = (a[i] < 0.0) ? ~0ull : 0ull; }
        }
        std::memcpy(out, out_int ? static_cast<const void*>(ru) : static_cast<const void*>(r), static_cast<size_t>(n * 8));
    }
    std::memcpy(&st->v[rd], out, 16);
}

static inline uint16_t ArmF32ToF16(float f);
static inline uint16_t ArmF64ToF16(double d);
static inline float ArmF16ToF32(uint16_t h);
static inline double ArmF16ToF64(uint16_t h);

// AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMULX/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMLAL/SQDMLSL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
extern "C" void MariachiiSimdByElem(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool u = ((insn >> 29) & 1u) != 0;
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t L = (insn >> 21) & 1u;
    const uint32_t M = (insn >> 20) & 1u;
    const uint32_t rm_low = (insn >> 16) & 0xFu;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t H = (insn >> 11) & 1u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);
    const bool is_widen = (opc == 0x2u || opc == 0x3u || opc == 0x6u || opc == 0x7u || opc == 0xAu || opc == 0xBu);
    const bool is_qdmulh = (opc == 0xCu || opc == 0xDu || opc == 0xFu);
    auto sat_s16 = [](int64_t v) -> int16_t {
        if (v > 32767) return 32767;
        if (v < -32768) return -32768;
        return static_cast<int16_t>(v);
    };
    auto sat_s32 = [](__int128 v) -> int32_t {
        if (v > INT32_MAX) return INT32_MAX;
        if (v < INT32_MIN) return INT32_MIN;
        return static_cast<int32_t>(v);
    };
    auto sat_s64 = [](__int128 v) -> int64_t {
        if (v > INT64_MAX) return INT64_MAX;
        if (v < INT64_MIN) return INT64_MIN;
        return static_cast<int64_t>(v);
    };

    uint8_t out[16]{};
    if (is_fp && size == 0u) { // H / 4H / 8H (ARMv8.2-FP16)
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const double s = ArmF16ToF64(b[idx & 7u]);
        for (int i = 0; i < n; ++i) {
            const double av = ArmF16ToF64(a[i]);
            const double dv = ArmF16ToF64(d[i]);
            double rv = 0.0;
            if (opc == 0x9u && !u) rv = av * s;
            else if (opc == 0x9u && u) rv = ArmFmulx(av, s);
            else if (opc == 0x1u && !u) rv = std::fma(av, s, dv);
            else if (opc == 0x5u && !u) rv = std::fma(-av, s, dv);
            r[i] = ArmF64ToF16(rv);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (is_fp && size == 2u) { // S / 2S / 4S
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        float a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const float s = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x9u && !u) r[i] = a[i] * s;
            else if (opc == 0x9u && u) r[i] = ArmFmulx(a[i], s);
            else if (opc == 0x1u && !u) r[i] = std::fma(a[i], s, d[i]);
            else if (opc == 0x5u && !u) r[i] = std::fma(-a[i], s, d[i]);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_fp && size == 3u && q) { // D / 2D
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = H;
        const int n = is_scalar ? 1 : 2;
        double a[2]{}, b[2]{}, d[2]{}, r[2]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const double s = b[idx & 1u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x9u && !u) r[i] = a[i] * s;
            else if (opc == 0x9u && u) r[i] = ArmFmulx(a[i], s);
            else if (opc == 0x1u && !u) r[i] = std::fma(a[i], s, d[i]);
            else if (opc == 0x5u && !u) r[i] = std::fma(-a[i], s, d[i]);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    } else if (is_widen && size == 1u) { // 4H -> 4S (or scalar H -> S)
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : 4;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint16_t a[4]{}, b[8]{};
        uint32_t d[4]{}, r[4]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint32_t prod = u ? (static_cast<uint32_t>(a[i]) * static_cast<uint32_t>(sb))
                                        : static_cast<uint32_t>(static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                                                static_cast<int32_t>(static_cast<int16_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else { // SQDMULL / SQDMLAL / SQDMLSL (ARM two-step saturation: sat(2*a*b), then sat(acc +/- prod))
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int32_t>(static_cast<int16_t>(a[i])) *
                                    static_cast<int32_t>(static_cast<int16_t>(sb));
                const int32_t prod = sat_s32(dp);
                const __int128 acc = static_cast<int32_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint32_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint32_t>(sat_s32(acc + prod));
                else r[i] = static_cast<uint32_t>(sat_s32(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (is_widen && size == 2u) { // 2S -> 2D (or scalar S -> D)
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : 2;
        const uint8_t* src_n = reinterpret_cast<const uint8_t*>(&st->v[rn]) + ((!is_scalar && q) ? 8 : 0);
        uint32_t a[2]{}, b[4]{};
        uint64_t d[2]{}, r[2]{};
        std::memcpy(a, src_n, 8);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0xAu || opc == 0x2u || opc == 0x6u) {
                const uint64_t prod = u ? (static_cast<uint64_t>(a[i]) * static_cast<uint64_t>(sb))
                                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                                                static_cast<int64_t>(static_cast<int32_t>(sb)));
                if (opc == 0xAu) r[i] = prod;
                else if (opc == 0x2u) r[i] = d[i] + prod;
                else r[i] = d[i] - prod;
            } else { // SQDMULL / SQDMLAL / SQDMLSL (ARM two-step saturation: sat(2*a*b), then sat(acc +/- prod))
                const __int128 dp = static_cast<__int128>(2) *
                                    static_cast<int64_t>(static_cast<int32_t>(a[i])) *
                                    static_cast<int64_t>(static_cast<int32_t>(sb));
                const int64_t prod = sat_s64(dp);
                const __int128 acc = static_cast<int64_t>(d[i]);
                if (opc == 0xBu) r[i] = static_cast<uint64_t>(prod);
                else if (opc == 0x3u) r[i] = static_cast<uint64_t>(sat_s64(acc + prod));
                else r[i] = static_cast<uint64_t>(sat_s64(acc - prod));
            }
        }
        std::memcpy(out, r, static_cast<size_t>(n * 8));
    } else if (is_qdmulh && size == 1u) { // H / 4H / 8H SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = is_scalar ? 1 : (q ? 8 : 4);
        int16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const int64_t sb = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            const int64_t prod = 2ll * static_cast<int64_t>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s16(prod >> 16);
            else if (opc == 0xDu && !u) r[i] = sat_s16((prod + (1ll << 15)) >> 16);
            else if (opc == 0xDu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) + prod + (1ll << 15)) >> 16);
            else if (opc == 0xFu && u) r[i] = sat_s16(((static_cast<int64_t>(d[i]) << 16) - prod + (1ll << 15)) >> 16);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    } else if (is_qdmulh && size == 2u) { // S / 2S / 4S SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = is_scalar ? 1 : (q ? 4 : 2);
        int32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const __int128 sb = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            const __int128 prod = static_cast<__int128>(2) * static_cast<__int128>(a[i]) * sb;
            if (opc == 0xCu && !u) r[i] = sat_s32(prod >> 32);
            else if (opc == 0xDu && !u) r[i] = sat_s32((prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xDu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) + prod + (static_cast<__int128>(1) << 31)) >> 32);
            else if (opc == 0xFu && u) r[i] = sat_s32(((static_cast<__int128>(d[i]) << 32) - prod + (static_cast<__int128>(1) << 31)) >> 32);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 2u) { // 2S / 4S integer MUL/MLA/MLS
        const uint32_t rm = (M << 4) | rm_low;
        const uint32_t idx = (H << 1) | L;
        const int n = q ? 4 : 2;
        uint32_t a[4]{}, b[4]{}, d[4]{}, r[4]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint32_t s = b[idx & 3u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = a[i] * s;
            else if (opc == 0x0u) r[i] = d[i] + a[i] * s;
            else if (opc == 0x4u) r[i] = d[i] - a[i] * s;
        }
        std::memcpy(out, r, static_cast<size_t>(n * 4));
    } else if (!is_fp && size == 1u) { // 4H / 8H integer MUL/MLA/MLS
        const uint32_t rm = rm_low;
        const uint32_t idx = (H << 2) | (L << 1) | M;
        const int n = q ? 8 : 4;
        uint16_t a[8]{}, b[8]{}, d[8]{}, r[8]{};
        std::memcpy(a, &st->v[rn], 16);
        std::memcpy(b, &st->v[rm], 16);
        std::memcpy(d, &st->v[rd], 16);
        const uint16_t s = b[idx & 7u];
        for (int i = 0; i < n; ++i) {
            if (opc == 0x8u) r[i] = static_cast<uint16_t>(a[i] * s);
            else if (opc == 0x0u) r[i] = static_cast<uint16_t>(d[i] + a[i] * s);
            else if (opc == 0x4u) r[i] = static_cast<uint16_t>(d[i] - a[i] * s);
        }
        std::memcpy(out, r, static_cast<size_t>(n * 2));
    }
    std::memcpy(&st->v[rd], out, 16);
}

static inline uint16_t ArmF32ToF16(float f) {
    uint32_t bits = 0;
    std::memcpy(&bits, &f, 4);
    const uint16_t sign = static_cast<uint16_t>((bits >> 16) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 23) & 0xFFu);
    const uint32_t frac = bits & 0x7FFFFFu;
    if (exp == 0xFF) {
        if (frac == 0u) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(frac >> 13));
    }
    const int32_t h_exp = exp - 127 + 15;
    if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (h_exp < -10) return sign;
        const uint32_t sig = frac | 0x800000u;
        const uint32_t shift = static_cast<uint32_t>(14 - h_exp);
        const uint32_t round_bit = 1u << (shift - 1u);
        const uint32_t rem = sig & ((round_bit << 1) - 1u);
        uint32_t mant = sig >> shift;
        if (rem > round_bit || (rem == round_bit && (mant & 1u) != 0u)) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t mant = frac >> 13;
    const uint32_t rem = frac & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            if (h_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | mant);
}

static inline uint16_t ArmF64ToF16(double d) {
    uint64_t bits = 0;
    std::memcpy(&bits, &d, 8);
    const uint16_t sign = static_cast<uint16_t>((bits >> 48) & 0x8000u);
    const int32_t exp = static_cast<int32_t>((bits >> 52) & 0x7FFu);
    const uint64_t frac = bits & ((1ull << 52) - 1ull);
    if (exp == 0x7FF) {
        if (frac == 0ull) return static_cast<uint16_t>(sign | 0x7C00u);
        return static_cast<uint16_t>(sign | 0x7E00u | static_cast<uint16_t>(frac >> 42));
    }
    const int32_t h_exp = exp - 1023 + 15;
    if (h_exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    if (h_exp <= 0) {
        if (h_exp < -10) return sign;
        const uint64_t sig = frac | (1ull << 52);
        const uint32_t shift = static_cast<uint32_t>(43 - h_exp); // 43..53
        const uint64_t round_bit = 1ull << (shift - 1u);
        const uint64_t rem = sig & ((round_bit << 1) - 1ull);
        uint32_t mant = static_cast<uint32_t>(sig >> shift);
        if (rem > round_bit || (rem == round_bit && (mant & 1u) != 0u)) ++mant;
        return static_cast<uint16_t>(sign | mant);
    }
    uint32_t mant = static_cast<uint32_t>(frac >> 42);
    const uint64_t rem = frac & ((1ull << 42) - 1ull);
    constexpr uint64_t kHalf = 1ull << 41;
    if (rem > kHalf || (rem == kHalf && (mant & 1u) != 0u)) {
        ++mant;
        if (mant == 0x400u) {
            mant = 0u;
            if (h_exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
            return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp + 1) << 10));
        }
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(h_exp) << 10) | mant);
}

static inline float ArmF16ToF32(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t frac = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --e; }
            frac &= 0x3FFu;
            out = sign | (static_cast<uint32_t>(e + 127) << 23) | (frac << 13);
        }
    } else if (exp == 31u) {
        out = (frac == 0u) ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (frac << 13));
    } else {
        out = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

static inline double ArmF16ToF64(uint16_t h) {
    const uint64_t sign = static_cast<uint64_t>(h & 0x8000u) << 48;
    const uint64_t exp = (h >> 10) & 0x1Fu;
    uint64_t frac = h & 0x3FFu;
    uint64_t out = 0;
    if (exp == 0u) {
        if (frac == 0u) {
            out = sign;
        } else {
            int32_t e = -14;
            while ((frac & 0x400u) == 0u) { frac <<= 1; --e; }
            frac &= 0x3FFu;
            out = sign | (static_cast<uint64_t>(e + 1023) << 52) | (frac << 42);
        }
    } else if (exp == 31u) {
        out = (frac == 0u) ? (sign | 0x7FF0000000000000ull) : (sign | 0x7FF8000000000000ull | (frac << 42));
    } else {
        out = sign | ((exp + 1008ull) << 52) | (frac << 42);
    }
    double d = 0.0;
    std::memcpy(&d, &out, 8);
    return d;
}

// AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2 (0x12 U=0), SQXTUN (0x12 U=1), SQXTN/UQXTN (0x14), FCVTN/FCVTXN (0x16), FCVTL (0x17)
extern "C" void MariachiiSimdNarrowWiden(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool u = ((insn >> 29) & 1u) != 0;
    const uint32_t size = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t out[16]{};
    if (q) std::memcpy(out, &st->v[rd], 16); // *2 variants preserve lower 64 bits
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    uint8_t* dst = out + (q ? 8 : 0);

    if (opc == 0x12u || opc == 0x14u) { // XTN / SQXTUN / SQXTN / UQXTN
        if (size > 2u) return;
        const int dst_bytes = 1 << size;
        const int src_bytes = dst_bytes * 2;
        const int lanes = is_scalar ? 1 : (8 / dst_bytes);
        const int src_bits = src_bytes * 8;
        const int dst_bits = dst_bytes * 8;
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * src_bytes, static_cast<size_t>(src_bytes));
            uint64_t r = uv;
            if (opc == 0x12u && u) { // SQXTUN: signed -> unsigned saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                r = (sv < 0) ? 0ull : (static_cast<uint64_t>(sv) > umax ? umax : static_cast<uint64_t>(sv));
            } else if (opc == 0x14u && !u) { // SQXTN: signed -> signed saturate
                const int64_t sv = static_cast<int64_t>(uv << (64 - src_bits)) >> (64 - src_bits);
                const int64_t smin = -(1ll << (dst_bits - 1));
                const int64_t smax = (1ll << (dst_bits - 1)) - 1ll;
                r = static_cast<uint64_t>(sv < smin ? smin : (sv > smax ? smax : sv));
            } else if (opc == 0x14u && u) { // UQXTN: unsigned -> unsigned saturate
                const uint64_t umax = (1ull << dst_bits) - 1ull;
                r = (uv > umax) ? umax : uv;
            }
            std::memcpy(dst + i * dst_bytes, &r, static_cast<size_t>(dst_bytes));
        }
    } else if (opc == 0x16u && !u && size == 0u) { // FCVTN / FCVTN2 (4S -> 4H)
        float a[4]{};
        std::memcpy(a, src, 16);
        uint16_t r[4] = {ArmF32ToF16(a[0]), ArmF32ToF16(a[1]), ArmF32ToF16(a[2]), ArmF32ToF16(a[3])};
        std::memcpy(dst, r, 8);
    } else if (opc == 0x17u && !u && size == 0u) { // FCVTL / FCVTL2 (4H -> 4S)
        uint16_t a[4]{};
        std::memcpy(a, src + (q ? 8 : 0), 8);
        float r[4] = {ArmF16ToF32(a[0]), ArmF16ToF32(a[1]), ArmF16ToF32(a[2]), ArmF16ToF32(a[3])};
        std::memcpy(out, r, 16);
    } else if (opc == 0x16u && !u && size == 1u) { // FCVTN / FCVTN2 (2D -> 2S)
        double a[2]{};
        std::memcpy(a, src, 16);
        float r[2] = {static_cast<float>(a[0]), static_cast<float>(a[1])};
        std::memcpy(dst, r, 8);
    } else if (opc == 0x16u && u && size == 1u) { // FCVTXN / FCVTXN2 (2D -> 2S / D -> S, round-to-odd)
        if (is_scalar) {
            double a = 0.0;
            std::memcpy(&a, src, 8);
            const float r = ArmF64ToF32RoundOdd(a);
            std::memcpy(out, &r, 4);
        } else {
            double a[2]{};
            std::memcpy(a, src, 16);
            float r[2] = {ArmF64ToF32RoundOdd(a[0]), ArmF64ToF32RoundOdd(a[1])};
            std::memcpy(dst, r, 8);
        }
    } else if (opc == 0x17u && !u && size == 1u) { // FCVTL / FCVTL2 (2S -> 2D)
        float a[2]{};
        std::memcpy(a, src + (q ? 8 : 0), 8);
        double r[2] = {static_cast<double>(a[0]), static_cast<double>(a[1])};
        std::memcpy(out, r, 16);
    }
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
extern "C" void MariachiiSimdScalarDup(CpuState* st, uint32_t insn) {
    const uint32_t imm5 = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    size_t esize = 0, idx = 0;
    if (imm5 & 1u) { esize = 1; idx = imm5 >> 1; }
    else if (imm5 & 2u) { esize = 2; idx = imm5 >> 2; }
    else if (imm5 & 4u) { esize = 4; idx = imm5 >> 3; }
    else if (imm5 & 8u) { esize = 8; idx = imm5 >> 4; }
    else return;
    uint8_t out[16]{};
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]);
    std::memcpy(out, src + idx * esize, esize);
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD EXT (extract vector from pair of vectors: 8B / 16B)
extern "C" void MariachiiSimdExt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t imm4 = (insn >> 11) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const size_t nbytes = q ? 16u : 8u;
    const size_t pos = imm4 & (nbytes - 1u);
    uint8_t cat[32]{};
    std::memcpy(cat, &st->v[rn], nbytes);
    std::memcpy(cat + nbytes, &st->v[rm], nbytes);
    uint8_t out[16]{};
    std::memcpy(out, cat + pos, nbytes);
    std::memcpy(&st->v[rd], out, 16);
}

// AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (including SXTL / UXTL when shift == 0) + 2-reg misc SHLL/SHLL2
extern "C" void MariachiiSimdShll(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
        // 2-reg misc SHLL / SHLL2: widen esize -> 2*esize and shift left by esize*8
        const uint32_t sz = (insn >> 22) & 3u;
        if (sz > 2u) return;
        const int esize = 1 << sz;
        const int dsize = esize * 2;
        const int count = 8 / esize;
        const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
        uint8_t out[16]{};
        for (int i = 0; i < count; ++i) {
            uint64_t v = 0;
            std::memcpy(&v, src + i * esize, static_cast<size_t>(esize));
            v <<= (esize * 8);
            std::memcpy(out + i * dsize, &v, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    int esize = 0;
    if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else if (immh & 1u) esize = 1;
    else return;
    const int src_bits = esize * 8;
    const int dst_bytes = esize * 2;
    const int shift = static_cast<int>((immh << 3) | immb) - src_bits;
    const int lanes = 8 / esize;
    const uint8_t* src = reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0);
    uint8_t out[16]{};
    const uint64_t dmask = (dst_bytes == 8) ? ~0ull : ((1ull << (dst_bytes * 8)) - 1ull);
    for (int i = 0; i < lanes; ++i) {
        uint64_t u = 0;
        std::memcpy(&u, src + i * esize, static_cast<size_t>(esize));
        uint64_t res = 0;
        if (is_u) {
            res = (u << shift) & dmask;
        } else {
            const int64_t s = static_cast<int64_t>(u << (64 - src_bits)) >> (64 - src_bits);
            res = (static_cast<uint64_t>(s) << shift) & dmask;
        }
        std::memcpy(out + i * dst_bytes, &res, static_cast<size_t>(dst_bytes));
    }
    std::memcpy(&st->v[rd], out, 16);
}

void MariachiiSimdRev(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    if (opc == 0x05u && is_u) { // NOT (sz=0) / RBIT (sz=1)
        for (int i = 0; i < n; ++i) {
            if (sz == 0) {
                dst[i] = static_cast<uint8_t>(~src[i]);
            } else {
                uint8_t b = src[i], r = 0;
                for (int k = 0; k < 8; ++k) r = static_cast<uint8_t>((r << 1) | ((b >> k) & 1u));
                dst[i] = r;
            }
        }
    } else {
        // REV64 (U=0,opc=0): container=8; REV32 (U=1,opc=0): container=4; REV16 (U=0,opc=1): container=2
        const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
        const int elem = 1 << sz;
        for (int c = 0; c < n; c += cont) {
            for (int e = 0; e < cont; e += elem) {
                const int rev_e = cont - elem - e;
                for (int b = 0; b < elem; ++b) {
                    dst[c + e + b] = src[c + rev_e + b];
                }
            }
        }
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdCnt(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    uint8_t dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    const int n = is_q ? 16 : 8;
    for (int i = 0; i < n; ++i) {
        dst[i] = static_cast<uint8_t>(__builtin_popcount(src[i]));
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdScalarPairwise(CpuState* st, uint32_t insn) {
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    uint64_t out = 0;
    if (!is_u && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
        uint64_t a = 0, b = 0;
        std::memcpy(&a, src, 8);
        std::memcpy(&b, src + 8, 8);
        out = a + b;
    } else if (is_u) {
        const bool is_d = (sz & 1u) != 0;
        const bool is_min = (sz & 2u) != 0;
        if (!is_d) {
            float a = 0.0f, b = 0.0f, r = 0.0f;
            std::memcpy(&a, src, 4);
            std::memcpy(&b, src + 4, 4);
            if (opc == 0x0Du) r = a + b;
            else if (opc == 0x0Fu) r = is_min ? ArmFmin(a, b) : ArmFmax(a, b);       // FMAXP/FMINP
            else if (opc == 0x0Cu) r = is_min ? ArmFminnm(a, b) : ArmFmaxnm(a, b);   // FMAXNMP/FMINNMP
            uint32_t bits = 0;
            std::memcpy(&bits, &r, 4);
            out = bits;
        } else {
            double a = 0.0, b = 0.0, r = 0.0;
            std::memcpy(&a, src, 8);
            std::memcpy(&b, src + 8, 8);
            if (opc == 0x0Du) r = a + b;
            else if (opc == 0x0Fu) r = is_min ? ArmFmin(a, b) : ArmFmax(a, b);       // FMAXP/FMINP
            else if (opc == 0x0Cu) r = is_min ? ArmFminnm(a, b) : ArmFmaxnm(a, b);   // FMAXNMP/FMINNMP
            std::memcpy(&out, &r, 8);
        }
    }
    st->v[rd][0] = out;
    st->v[rd][1] = 0;
}

void MariachiiSimdAcrossLanes(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16];
    std::memcpy(src, &st->v[rn], 16);
    const int bytes = is_q ? 16 : 8;
    const int esize = 1 << sz;
    const int lanes = bytes / esize;
    uint64_t acc = 0;
    if (opc == 0x03u || opc == 0x1Bu) { // SADDLV/UADDLV (0x03) or ADDV (0x1B)
        int64_t ssum = 0;
        uint64_t usum = 0;
        for (int i = 0; i < lanes; ++i) {
            if (sz == 0) {
                if (is_u) usum += src[i];
                else ssum += static_cast<int8_t>(src[i]);
            } else if (sz == 1) {
                uint16_t v = 0; std::memcpy(&v, src + i * 2, 2);
                if (is_u) usum += v;
                else ssum += static_cast<int16_t>(v);
            } else if (sz == 2) {
                uint32_t v = 0; std::memcpy(&v, src + i * 4, 4);
                if (is_u) usum += v;
                else ssum += static_cast<int32_t>(v);
            }
        }
        acc = is_u ? usum : static_cast<uint64_t>(ssum);
        if (opc == 0x1Bu) { // ADDV: truncate to esize
            if (sz == 0) acc &= 0xFFull;
            else if (sz == 1) acc &= 0xFFFFull;
            else if (sz == 2) acc &= 0xFFFFFFFFull;
        } else { // SADDLV/UADDLV: truncate to 2*esize
            if (sz == 0) acc &= 0xFFFFull;
            else if (sz == 1) acc &= 0xFFFFFFFFull;
        }
    } else if (opc == 0x0Au || opc == 0x1Au) { // SMAXV/UMAXV (0x0A) or SMINV/UMINV (0x1A)
        const bool is_min = (opc == 0x1Au);
        for (int i = 0; i < lanes; ++i) {
            uint64_t uv = 0;
            int64_t sv = 0;
            if (sz == 0) { uv = src[i]; sv = static_cast<int8_t>(src[i]); }
            else if (sz == 1) { uint16_t v = 0; std::memcpy(&v, src + i * 2, 2); uv = v; sv = static_cast<int16_t>(v); }
            else if (sz == 2) { uint32_t v = 0; std::memcpy(&v, src + i * 4, 4); uv = v; sv = static_cast<int32_t>(v); }
            if (i == 0) {
                acc = is_u ? uv : static_cast<uint64_t>(sv);
            } else if (is_u) {
                if (is_min ? (uv < acc) : (uv > acc)) acc = uv;
            } else {
                const int64_t cur = static_cast<int64_t>(acc);
                if (is_min ? (sv < cur) : (sv > cur)) acc = static_cast<uint64_t>(sv);
            }
        }
        if (sz == 0) acc &= 0xFFull;
        else if (sz == 1) acc &= 0xFFFFull;
        else if (sz == 2) acc &= 0xFFFFFFFFull;
    } else if (opc == 0x0Cu || opc == 0x0Fu) { // FMAXNMV/FMINNMV (0x0C) / FMAXV/FMINV (0x0F): U=1 -> 4S, U=0 -> 4H/8H
        const bool is_min = (sz & 2u) != 0;
        const bool is_nm = (opc == 0x0Cu);
        auto op = [&](float x, float y) {
            return is_nm ? (is_min ? ArmFminnm(x, y) : ArmFmaxnm(x, y)) : (is_min ? ArmFmin(x, y) : ArmFmax(x, y));
        };
        if (is_u) {
            float f[4]{};
            std::memcpy(f, src, 16);
            // A64 Reduce() is a pairwise tree: op(op(e0, e1), op(e2, e3)).
            const float res = op(op(f[0], f[1]), op(f[2], f[3]));
            uint32_t bits = 0;
            std::memcpy(&bits, &res, 4);
            acc = bits;
        } else {
            uint16_t h[8]{};
            std::memcpy(h, src, is_q ? 16 : 8);
            const float lo = op(op(ArmF16ToF32(h[0]), ArmF16ToF32(h[1])),
                                op(ArmF16ToF32(h[2]), ArmF16ToF32(h[3])));
            float res = lo;
            if (is_q) {
                const float hi = op(op(ArmF16ToF32(h[4]), ArmF16ToF32(h[5])),
                                    op(ArmF16ToF32(h[6]), ArmF16ToF32(h[7])));
                res = op(lo, hi);
            }
            acc = static_cast<uint64_t>(ArmF32ToF16(res));
        }
    }
    uint64_t dst[2] = {acc, 0ull};
    std::memcpy(&st->v[rd], dst, 16);
}

[[maybe_unused]] void MariachiiSimdPermuteBH(CpuState* st, uint32_t insn) {
    const bool is_q = ((insn >> 30) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u; // 0=B, 1=H
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 7u; // 1=UZP1, 2=TRN1, 3=ZIP1, 5=UZP2, 6=TRN2, 7=ZIP2
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int esize = 1 << sz;
    const int total = is_q ? 16 : 8;
    const int lanes = total / esize;
    uint8_t a[16], b[16], out[16]{};
    std::memcpy(a, &st->v[rn], 16);
    std::memcpy(b, &st->v[rm], 16);
    auto copy_lane = [&](int d_idx, const uint8_t* src, int s_idx) {
        std::memcpy(out + d_idx * esize, src + s_idx * esize, static_cast<size_t>(esize));
    };
    const int half = lanes / 2;
    if (opc == 3u || opc == 7u) { // ZIP1 / ZIP2
        const int base = (opc == 7u) ? half : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, base + i);
            copy_lane(i * 2 + 1, b, base + i);
        }
    } else if (opc == 1u || opc == 5u) { // UZP1 / UZP2
        const int part = (opc == 5u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i, a, i * 2 + part);
            copy_lane(half + i, b, i * 2 + part);
        }
    } else if (opc == 2u || opc == 6u) { // TRN1 / TRN2
        const int part = (opc == 6u) ? 1 : 0;
        for (int i = 0; i < half; ++i) {
            copy_lane(i * 2, a, i * 2 + part);
            copy_lane(i * 2 + 1, b, i * 2 + part);
        }
    }
    std::memcpy(&st->v[rd], out, 16);
}

extern "C" uint64_t MariachiiFpFixedToInt(CpuState* st, uint32_t insn) {
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    const double mult = std::ldexp(1.0, fbits);
    double val = 0.0;
    if (ftype == 1u) { std::memcpy(&val, &st->v[rn], 8); }
    else if (ftype == 3u) { uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2); val = ArmF16ToF64(h); }
    else { float f = 0.0f; std::memcpy(&f, &st->v[rn], 4); val = static_cast<double>(f); }
    return ArmFpToInt(val * mult, 3, opc == 1u, is64);
}

void MariachiiFpFixedCvt(CpuState* st, uint32_t insn) {
    const bool is64 = (insn >> 31) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode = (insn >> 19) & 3u;
    const uint32_t opc = (insn >> 16) & 7u;
    const uint32_t scale = (insn >> 10) & 63u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    const int fbits = 64 - static_cast<int>(scale);
    const double mult = std::ldexp(1.0, fbits);
    const bool is_d = (ftype == 1u);
    const bool is_h = (ftype == 3u);
    if (rmode == 3u && (opc == 0u || opc == 1u)) { // FCVTZS / FCVTZU
        const uint64_t res = MariachiiFpFixedToInt(st, insn);
        if (rd != 31u) st->x[rd] = res;
    } else if (rmode == 0u && (opc == 2u || opc == 3u)) { // SCVTF / UCVTF
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        double val = 0.0;
        if (opc == 2u) {
            val = is64 ? static_cast<double>(static_cast<int64_t>(raw))
                       : static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(raw)));
        } else {
            val = is64 ? static_cast<double>(raw)
                       : static_cast<double>(static_cast<uint32_t>(raw));
        }
        val /= mult;
        uint64_t dst[2] = {0ull, 0ull};
        if (is_d) std::memcpy(&dst[0], &val, 8);
        else if (is_h) { const uint16_t h = ArmF64ToF16(val); std::memcpy(&dst[0], &h, 2); }
        else { float f = static_cast<float>(val); std::memcpy(&dst[0], &f, 4); }
        std::memcpy(&st->v[rd], dst, 16);
    }
}

void MariachiiSimd3Diff(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u; // 0=B->H, 1=H->S, 2=S->D, 3=D->Q (PMULL)
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t opc = (insn >> 12) & 0xFu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (sz == 3u && opc == 0xEu && !is_u) { // PMULL / PMULL2 (1D -> 1Q)
        uint64_t a = 0, b = 0;
        std::memcpy(&a, reinterpret_cast<const uint8_t*>(&st->v[rn]) + (q ? 8 : 0), 8);
        std::memcpy(&b, reinterpret_cast<const uint8_t*>(&st->v[rm]) + (q ? 8 : 0), 8);
        unsigned __int128 acc = 0;
        const unsigned __int128 wa = a;
        for (int bit = 0; bit < 64; ++bit) {
            if ((b >> bit) & 1ull) acc ^= (wa << bit);
        }
        std::memcpy(&st->v[rd], &acc, 16);
        return;
    }
    if (sz > 2u) return;

    uint8_t s1[16], s2[16], d[16];
    std::memcpy(s1, &st->v[rn], 16);
    std::memcpy(s2, &st->v[rm], 16);
    std::memcpy(d, &st->v[rd], 16);

    const int esize = 1 << sz;       // 1, 2, 4
    const int dsize = esize * 2;     // 2, 4, 8
    const int lanes = 8 / esize;     // 8, 4, 2
    const int part_off = q ? 8 : 0;

    auto read_narrow = [&](const uint8_t* p, int idx) -> uint64_t {
        if (esize == 1) {
            return is_u ? static_cast<uint64_t>(p[part_off + idx])
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int8_t>(p[part_off + idx])));
        } else if (esize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + part_off + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else {
            uint32_t v = 0; std::memcpy(&v, p + part_off + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        }
    };
    auto read_wide = [&](const uint8_t* p, int idx) -> uint64_t {
        if (dsize == 2) {
            uint16_t v = 0; std::memcpy(&v, p + idx * 2, 2);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int16_t>(v)));
        } else if (dsize == 4) {
            uint32_t v = 0; std::memcpy(&v, p + idx * 4, 4);
            return is_u ? static_cast<uint64_t>(v)
                        : static_cast<uint64_t>(static_cast<int64_t>(static_cast<int32_t>(v)));
        } else {
            uint64_t v = 0; std::memcpy(&v, p + idx * 8, 8);
            return v;
        }
    };
    auto write_wide = [&](uint8_t* p, int idx, uint64_t v) {
        if (dsize == 2) { uint16_t w = static_cast<uint16_t>(v); std::memcpy(p + idx * 2, &w, 2); }
        else if (dsize == 4) { uint32_t w = static_cast<uint32_t>(v); std::memcpy(p + idx * 4, &w, 4); }
        else { std::memcpy(p + idx * 8, &v, 8); }
    };

    if (opc == 0x4u || opc == 0x6u) { // ADDHN/SUBHN/RADDHN/RSUBHN
        const bool is_sub = (opc == 0x6u);
        uint8_t out[16]{};
        if (q) std::memcpy(out, d, 8);
        const uint64_t rnd = is_u ? (1ull << (esize * 8 - 1)) : 0ull;
        for (int i = 0; i < lanes; ++i) {
            const uint64_t a = read_wide(s1, i);
            const uint64_t b = read_wide(s2, i);
            const uint64_t r = (is_sub ? (a - b) : (a + b)) + rnd;
            const uint64_t hi = r >> (esize * 8);
            if (esize == 1) out[part_off + i] = static_cast<uint8_t>(hi);
            else if (esize == 2) { uint16_t w = static_cast<uint16_t>(hi); std::memcpy(out + part_off + i * 2, &w, 2); }
            else { uint32_t w = static_cast<uint32_t>(hi); std::memcpy(out + part_off + i * 4, &w, 4); }
        }
        std::memcpy(&st->v[rd], out, 16);
        return;
    }

    uint8_t out[16]{};
    for (int i = 0; i < lanes; ++i) {
        uint64_t r = 0;
        switch (opc) {
        case 0x0u: r = read_narrow(s1, i) + read_narrow(s2, i); break; // SADDL/UADDL
        case 0x1u: r = read_wide(s1, i) + read_narrow(s2, i); break;   // SADDW/UADDW
        case 0x2u: r = read_narrow(s1, i) - read_narrow(s2, i); break; // SSUBL/USUBL
        case 0x3u: r = read_wide(s1, i) - read_narrow(s2, i); break;   // SSUBW/USUBW
        case 0x5u: { // SABAL/UABAL
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            const uint64_t diff = is_u ? (a >= b ? a - b : b - a)
                                       : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                                   ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                                   : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            r = read_wide(d, i) + diff;
            break;
        }
        case 0x7u: { // SABDL/UABDL
            const uint64_t a = read_narrow(s1, i), b = read_narrow(s2, i);
            r = is_u ? (a >= b ? a - b : b - a)
                     : static_cast<uint64_t>(static_cast<int64_t>(a) >= static_cast<int64_t>(b)
                                                 ? (static_cast<int64_t>(a) - static_cast<int64_t>(b))
                                                 : (static_cast<int64_t>(b) - static_cast<int64_t>(a)));
            break;
        }
        case 0x8u: r = read_wide(d, i) + read_narrow(s1, i) * read_narrow(s2, i); break; // SMLAL/UMLAL
        case 0x9u: case 0xBu: case 0xDu: { // SQDMLAL (0x9) / SQDMLSL (0xB) / SQDMULL (0xD) — two-step ARM saturation
            const __int128 dp = static_cast<__int128>(2) *
                                static_cast<int64_t>(read_narrow(s1, i)) *
                                static_cast<int64_t>(read_narrow(s2, i));
            const __int128 acc = static_cast<int64_t>(read_wide(d, i));
            if (dsize == 4) {
                const int32_t prod = (dp > INT32_MAX) ? INT32_MAX : (dp < INT32_MIN ? INT32_MIN : static_cast<int32_t>(dp));
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                const int32_t cl = (val > INT32_MAX) ? INT32_MAX : (val < INT32_MIN ? INT32_MIN : static_cast<int32_t>(val));
                r = static_cast<uint32_t>(cl);
            } else {
                const int64_t prod = (dp > INT64_MAX) ? INT64_MAX : (dp < INT64_MIN ? INT64_MIN : static_cast<int64_t>(dp));
                const __int128 val = (opc == 0xDu) ? static_cast<__int128>(prod)
                                                   : ((opc == 0x9u) ? (acc + prod) : (acc - prod));
                const int64_t cl = (val > INT64_MAX) ? INT64_MAX : (val < INT64_MIN ? INT64_MIN : static_cast<int64_t>(val));
                r = static_cast<uint64_t>(cl);
            }
            break;
        }
        case 0xAu: r = read_wide(d, i) - read_narrow(s1, i) * read_narrow(s2, i); break; // SMLSL/UMLSL
        case 0xCu: r = read_narrow(s1, i) * read_narrow(s2, i); break;                   // SMULL/UMULL
        case 0xEu: { // PMULL (8B -> 8H)
            const uint8_t a8 = s1[part_off + i];
            const uint8_t b8 = s2[part_off + i];
            uint16_t res = 0;
            for (int bit = 0; bit < 8; ++bit) {
                if ((b8 >> bit) & 1u) res ^= static_cast<uint16_t>(static_cast<uint16_t>(a8) << bit);
            }
            r = res;
            break;
        }
        default: r = 0; break;
        }
        write_wide(out, i, r);
    }
    std::memcpy(&st->v[rd], out, 16);
}

uint64_t MariachiiScalarFpToInt(CpuState* st, uint32_t insn) {
    const bool sf = ((insn >> 31) & 1u) != 0;
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    double v = 0.0;
    if (ftype == 1u) { std::memcpy(&v, &st->v[rn], 8); }
    else if (ftype == 3u) { uint16_t h = 0; std::memcpy(&h, &st->v[rn], 2); v = ArmF16ToF64(h); }
    else { float f = 0.0f; std::memcpy(&f, &st->v[rn], 4); v = static_cast<double>(f); }
    switch (rmode_op >> 1) {
    case 0x0u: v = std::nearbyint(v); break; // N
    case 0x2u: v = std::round(v); break;     // A
    case 0x4u: v = std::ceil(v); break;      // P
    case 0x8u: v = std::floor(v); break;     // M
    default: v = std::trunc(v); break;       // Z
    }
    const bool is_u = (rmode_op & 1u) != 0;
    if (std::isnan(v)) return 0ull;
    if (is_u) {
        if (v <= 0.0) return 0ull;
        if (sf) return (v >= 18446744073709551616.0) ? UINT64_MAX : static_cast<uint64_t>(v);
        return (v >= 4294967296.0) ? static_cast<uint64_t>(UINT32_MAX) : static_cast<uint64_t>(static_cast<uint32_t>(v));
    } else {
        if (sf) {
            if (v >= 9223372036854775808.0) return static_cast<uint64_t>(INT64_MAX);
            if (v <= -9223372036854775808.0) return static_cast<uint64_t>(INT64_MIN);
            return static_cast<uint64_t>(static_cast<int64_t>(v));
        }
        if (v >= 2147483648.0) return static_cast<uint64_t>(static_cast<uint32_t>(INT32_MAX));
        if (v <= -2147483648.0) return static_cast<uint64_t>(static_cast<uint32_t>(INT32_MIN));
        return static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(v)));
    }
}

static bool EvalA64CondHost(uint32_t nzcv, uint32_t cond) {
    const bool n = ((nzcv >> 31) & 1u) != 0;
    const bool z = ((nzcv >> 30) & 1u) != 0;
    const bool c = ((nzcv >> 29) & 1u) != 0;
    const bool v = ((nzcv >> 28) & 1u) != 0;
    bool res = false;
    switch (cond >> 1) {
    case 0: res = z; break;
    case 1: res = c; break;
    case 2: res = n; break;
    case 3: res = v; break;
    case 4: res = c && !z; break;
    case 5: res = (n == v); break;
    case 6: res = !z && (n == v); break;
    default: res = true; break;
    }
    return ((cond & 1u) != 0 && (cond >> 1) != 7u) ? !res : res;
}

// Scalar FP16 helper: FCVT (H<->S/D), 1-source H (FMOV/FABS/FNEG/FSQRT/FRINT*),
// 2-source H (FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL),
// 3-source H (FMADD/FMSUB/FNMADD/FNMSUB), FCMP/FCCMP H, SCVTF/UCVTF H.
extern "C" void MariachiiScalarFp16(CpuState* st, uint32_t insn) {
    const uint32_t ftype = (insn >> 22) & 3u;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    auto read_h = [&](uint32_t r) -> uint16_t {
        uint16_t h = 0;
        std::memcpy(&h, &st->v[r], 2);
        return h;
    };
    auto write_h = [&](uint32_t r, uint16_t h) {
        uint64_t dst[2] = {static_cast<uint64_t>(h), 0ull};
        std::memcpy(&st->v[r], dst, 16);
    };

    // 3-source FP16: FMADD / FMSUB / FNMADD / FNMSUB (0x1FC00000)
    if ((insn & 0xFFC00000u) == 0x1FC00000u) {
        const bool o1 = ((insn >> 21) & 1u) != 0;
        const bool o0 = ((insn >> 15) & 1u) != 0;
        const uint32_t rm = (insn >> 16) & 31u;
        const uint32_t ra = (insn >> 10) & 31u;
        double a = ArmF16ToF64(read_h(ra));
        double n = ArmF16ToF64(read_h(rn));
        double m = ArmF16ToF64(read_h(rm));
        if (o1) a = -a;
        if (o1 != o0) n = -n;
        write_h(rd, ArmF64ToF16(std::fma(n, m, a)));
        return;
    }

    // 1-source FP: FCVT (H<->S/D) and H unary ops (0x1E204000)
    if ((insn & 0xFF207C00u) == 0x1E204000u) {
        const uint32_t opc = (insn >> 15) & 0x3Fu;
        if (opc == 7u && ftype == 0u) { // FCVT Hd, Sn
            float f = 0.0f;
            std::memcpy(&f, &st->v[rn], 4);
            write_h(rd, ArmF32ToF16(f));
            return;
        }
        if (opc == 7u && ftype == 1u) { // FCVT Hd, Dn
            double d = 0.0;
            std::memcpy(&d, &st->v[rn], 8);
            write_h(rd, ArmF64ToF16(d));
            return;
        }
        if (opc == 4u && ftype == 3u) { // FCVT Sd, Hn
            const float f = ArmF16ToF32(read_h(rn));
            uint64_t dst[2] = {0ull, 0ull};
            std::memcpy(&dst[0], &f, 4);
            std::memcpy(&st->v[rd], dst, 16);
            return;
        }
        if (opc == 5u && ftype == 3u) { // FCVT Dd, Hn
            const double d = ArmF16ToF64(read_h(rn));
            uint64_t dst[2] = {0ull, 0ull};
            std::memcpy(&dst[0], &d, 8);
            std::memcpy(&st->v[rd], dst, 16);
            return;
        }
        if (ftype == 3u) {
            const uint16_t h = read_h(rn);
            if (opc == 0u) { write_h(rd, h); return; }
            if (opc == 1u) { write_h(rd, static_cast<uint16_t>(h & 0x7FFFu)); return; }
            if (opc == 2u) { write_h(rd, static_cast<uint16_t>(h ^ 0x8000u)); return; }
            const float f = ArmF16ToF32(h);
            float res = f;
            switch (opc) {
            case 3u: res = std::sqrt(f); break;
            case 8u: case 14u: case 15u: res = std::nearbyint(f); break;
            case 9u: res = std::ceil(f); break;
            case 10u: res = std::floor(f); break;
            case 11u: res = std::trunc(f); break;
            case 12u: res = std::round(f); break;
            default: break;
            }
            write_h(rd, ArmF32ToF16(res));
            return;
        }
    }

    // 2-source FP16: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1EE00800)
    if ((insn & 0xFF200C00u) == 0x1E200800u && ftype == 3u) {
        const uint32_t op = (insn >> 12) & 0xFu;
        const uint32_t rm = (insn >> 16) & 31u;
        const double a = ArmF16ToF64(read_h(rn));
        const double b = ArmF16ToF64(read_h(rm));
        double r = 0.0;
        switch (op) {
        case 0u: r = a * b; break;
        case 1u: r = a / b; break;
        case 2u: r = a + b; break;
        case 3u: r = a - b; break;
        case 4u: r = (std::isnan(a) || std::isnan(b)) ? (a + b) : ((a == 0.0 && b == 0.0) ? ((std::signbit(a) && std::signbit(b)) ? -0.0 : 0.0) : (a > b ? a : b)); break;
        case 5u: r = (std::isnan(a) || std::isnan(b)) ? (a + b) : ((a == 0.0 && b == 0.0) ? ((std::signbit(a) || std::signbit(b)) ? -0.0 : 0.0) : (a < b ? a : b)); break;
        case 6u: r = std::isnan(a) ? b : (std::isnan(b) ? a : ((a == 0.0 && b == 0.0) ? ((std::signbit(a) && std::signbit(b)) ? -0.0 : 0.0) : (a > b ? a : b))); break;
        case 7u: r = std::isnan(a) ? b : (std::isnan(b) ? a : ((a == 0.0 && b == 0.0) ? ((std::signbit(a) || std::signbit(b)) ? -0.0 : 0.0) : (a < b ? a : b))); break;
        case 8u: r = -(a * b); break;
        default: break;
        }
        write_h(rd, ArmF64ToF16(r));
        return;
    }

    // FCMP H (0x1EE02000) / FCCMP H (0x1EE00400)
    if (((insn & 0xFF20FC07u) == 0x1E202000u || (insn & 0xFF200C00u) == 0x1E200400u) && ftype == 3u) {
        const bool is_ccmp = (insn & 0xFF200C00u) == 0x1E200400u;
        if (is_ccmp) {
            const uint32_t cond = (insn >> 12) & 15u;
            if (!EvalA64CondHost(GuestFlags(st->jit_flags), cond)) {
                st->jit_flags = PackJitFlags((insn & 15u) << 28);
                return;
            }
        }
        const bool cmp_zero = !is_ccmp && (((insn >> 3) & 1u) != 0);
        const uint32_t rm = (insn >> 16) & 31u;
        const float a = ArmF16ToF32(read_h(rn));
        const float b = cmp_zero ? 0.0f : ArmF16ToF32(read_h(rm));
        if (std::isnan(a) || std::isnan(b)) st->jit_flags = PackJitFlags(0x30000000u);
        else if (a == b) st->jit_flags = PackJitFlags(0x60000000u);
        else if (a < b) st->jit_flags = PackJitFlags(0x80000000u);
        else st->jit_flags = PackJitFlags(0x20000000u);
        return;
    }

    // SCVTF / UCVTF Hd, Wn/Xn (0x1EE20000 / 0x1EE30000 / 0x9EE20000 / 0x9EE30000)
    if ((insn & 0x7F20FC00u) == 0x1E200000u && ftype == 3u) {
        const bool sf = ((insn >> 31) & 1u) != 0;
        const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
        const uint64_t raw = (rn == 31u) ? 0ull : st->x[rn];
        double v = 0.0;
        if (rmode_op == 0x02u) {
            v = sf ? static_cast<double>(static_cast<int64_t>(raw))
                   : static_cast<double>(static_cast<int32_t>(static_cast<uint32_t>(raw)));
        } else {
            v = sf ? static_cast<double>(raw)
                   : static_cast<double>(static_cast<uint32_t>(raw));
        }
        write_h(rd, ArmF64ToF16(v));
        return;
    }
}

void MariachiiSimd2RegMiscInt(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t sz = (insn >> 22) & 3u;
    const uint32_t opc = (insn >> 12) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x06u) std::memcpy(dst, &st->v[rd], q ? 16u : 8u); // SADALP/UADALP accumulate into Rd (Q=0 zeros hi64)

    const int esize = 1 << sz; // 1, 2, 4, 8
    const int total = q ? 16 : 8;
    const int lanes = total / esize;

    auto read_lane = [&](const uint8_t* p, int idx) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p + idx * esize, static_cast<size_t>(esize));
        return v;
    };
    auto sign_ext = [&](uint64_t v) -> int64_t {
        if (esize == 1) return static_cast<int8_t>(v);
        if (esize == 2) return static_cast<int16_t>(v);
        if (esize == 4) return static_cast<int32_t>(v);
        return static_cast<int64_t>(v);
    };
    auto write_lane = [&](uint8_t* p, int idx, uint64_t v) {
        std::memcpy(p + idx * esize, &v, static_cast<size_t>(esize));
    };

    if ((opc == 0x02u || opc == 0x06u) && sz <= 2u) { // SADDLP/UADDLP (0x02), SADALP/UADALP (0x06)
        const int dsize = esize * 2;
        const int dlanes = total / dsize;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t a = read_lane(src, i * 2), b = read_lane(src, i * 2 + 1);
            uint64_t sum = is_u ? (a + b) : static_cast<uint64_t>(sign_ext(a) + sign_ext(b));
            if (opc == 0x06u) {
                uint64_t prev = 0;
                std::memcpy(&prev, dst + i * dsize, static_cast<size_t>(dsize));
                sum += prev;
            }
            std::memcpy(dst + i * dsize, &sum, static_cast<size_t>(dsize));
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        if (opc == 0x08u) { // U=0: CMGT #0, U=1: CMGE #0
            r = (is_u ? (sv >= 0) : (sv > 0)) ? ~0ull : 0ull;
        } else if (opc == 0x09u) { // U=0: CMEQ #0, U=1: CMLE #0
            r = (is_u ? (sv <= 0) : (sv == 0)) ? ~0ull : 0ull;
        } else if (opc == 0x0Au && !is_u) { // CMLT #0
            r = (sv < 0) ? ~0ull : 0ull;
        } else if (opc == 0x0Bu) { // U=0: ABS, U=1: NEG
            r = is_u ? static_cast<uint64_t>(-sv) : static_cast<uint64_t>(sv < 0 ? -sv : sv);
        } else if (opc == 0x04u) { // U=0: CLS, U=1: CLZ
            const int bits = esize * 8;
            if (is_u) {
                r = (uv == 0) ? static_cast<uint64_t>(bits)
                              : static_cast<uint64_t>(__builtin_clzll(uv) - (64 - bits));
            } else {
                const uint64_t sign_bit = (uv >> (bits - 1)) & 1ull;
                int cnt = 0;
                for (int b = bits - 2; b >= 0; --b) {
                    if (((uv >> b) & 1ull) == sign_bit) ++cnt;
                    else break;
                }
                r = static_cast<uint64_t>(cnt);
            }
        } else if (opc == 0x07u) { // SQABS (U=0) / SQNEG (U=1) with exact INT_MIN saturation
            const int bits = esize * 8;
            const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
            const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
            if (!is_u) { // SQABS
                r = static_cast<uint64_t>((sv == smin) ? smax : (sv < 0 ? -sv : sv));
            } else { // SQNEG
                r = static_cast<uint64_t>((sv == smin) ? smax : -sv);
            }
        }
        write_lane(dst, i, r);
    }
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdShiftImm(CpuState* st, uint32_t insn) {
    const bool is_scalar = ((insn >> 28) & 1u) != 0;
    const bool q = !is_scalar && (((insn >> 30) & 1u) != 0);
    const bool is_u = ((insn >> 29) & 1u) != 0;
    const uint32_t immh = (insn >> 19) & 0xFu;
    const uint32_t immb = (insn >> 16) & 0x7u;
    const uint32_t opc = (insn >> 11) & 0x1Fu;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;
    if (immh == 0) return;

    int esize = 1;
    if (immh & 8u) esize = 8;
    else if (immh & 4u) esize = 4;
    else if (immh & 2u) esize = 2;
    else esize = 1;
    const int bits = esize * 8;
    const uint32_t immhb = (immh << 3) | immb;
    const int lshift = static_cast<int>(immhb) - bits;      // 0..bits-1
    const int rshift = (bits * 2) - static_cast<int>(immhb); // 1..bits

    uint8_t src[16], dst[16]{};
    std::memcpy(src, &st->v[rn], 16);
    if (opc == 0x02u || opc == 0x06u || opc == 0x08u || (opc == 0x0Au && is_u)) {
        std::memcpy(dst, &st->v[rd], is_scalar ? static_cast<size_t>(esize) : 16u);
    }
    const int total = q ? 16 : 8;
    const int lanes = is_scalar ? 1 : (total / esize);
    const uint64_t emask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);

    auto read_lane = [&](const uint8_t* p, int idx) -> uint64_t {
        uint64_t v = 0;
        std::memcpy(&v, p + idx * esize, static_cast<size_t>(esize));
        return v;
    };
    auto sign_ext = [&](uint64_t v) -> int64_t {
        if (esize == 1) return static_cast<int8_t>(v);
        if (esize == 2) return static_cast<int16_t>(v);
        if (esize == 4) return static_cast<int32_t>(v);
        return static_cast<int64_t>(v);
    };
    auto write_lane = [&](uint8_t* p, int idx, uint64_t v) {
        std::memcpy(p + idx * esize, &v, static_cast<size_t>(esize));
    };

    if (opc >= 0x10u && opc <= 0x13u && esize <= 4) {
        // Narrowing shift right by immediate:
        // U=0: 0x10=SHRN, 0x11=RSHRN, 0x12=SQSHRN, 0x13=SQRSHRN
        // U=1: 0x10=SQSHRUN, 0x11=SQRSHRUN, 0x12=UQSHRN, 0x13=UQRSHRN
        const int dsize = esize * 2;
        const int dbits = dsize * 8;
        const int nbits = esize * 8;
        const int dlanes = is_scalar ? 1 : (8 / esize);
        const int part_off = q ? 8 : 0;
        if (q) std::memcpy(dst, &st->v[rd], 8);
        const bool is_round = (opc & 1u) != 0;
        const uint64_t rnd = (is_round && rshift > 0) ? (1ull << (rshift - 1)) : 0ull;
        const int64_t smin = -(1ll << (nbits - 1));
        const int64_t smax = (1ll << (nbits - 1)) - 1ll;
        const uint64_t umax = (1ull << nbits) - 1ull;
        for (int i = 0; i < dlanes; ++i) {
            uint64_t uv = 0;
            std::memcpy(&uv, src + i * dsize, static_cast<size_t>(dsize));
            const int64_t sv = (dbits == 64) ? static_cast<int64_t>(uv)
                                             : (static_cast<int64_t>(uv << (64 - dbits)) >> (64 - dbits));
            uint64_t r = 0;
            if (!is_u && (opc == 0x10u || opc == 0x11u)) { // SHRN / RSHRN
                const unsigned __int128 sum = static_cast<unsigned __int128>(uv) + rnd;
                r = static_cast<uint64_t>(sum >> rshift);
            } else if (!is_u && (opc == 0x12u || opc == 0x13u)) { // SQSHRN / SQRSHRN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                const int64_t clamped = (qv < smin) ? smin : (qv > smax ? smax : static_cast<int64_t>(qv));
                r = static_cast<uint64_t>(clamped);
            } else if (is_u && (opc == 0x10u || opc == 0x11u)) { // SQSHRUN / SQRSHRUN
                const __int128 qv = (static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift;
                r = (qv <= 0) ? 0ull : (qv > static_cast<__int128>(umax) ? umax : static_cast<uint64_t>(qv));
            } else { // UQSHRN / UQRSHRN
                const unsigned __int128 qv = (static_cast<unsigned __int128>(uv) + rnd) >> rshift;
                r = (qv > umax) ? umax : static_cast<uint64_t>(qv);
            }
            std::memcpy(dst + part_off + i * esize, &r, static_cast<size_t>(esize));
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    if ((opc == 0x1Cu || opc == 0x1Fu) && (esize == 2 || esize == 4 || esize == 8)) { // SCVTF/UCVTF, FCVTZS/FCVTZU fixed
        const double scale = std::ldexp(1.0, rshift);
        for (int i = 0; i < lanes; ++i) {
            if (opc == 0x1Cu) {
                const uint64_t uv = read_lane(src, i);
                const double dv = is_u ? (static_cast<double>(uv) / scale)
                                       : (static_cast<double>(sign_ext(uv)) / scale);
                if (esize == 2) { const uint16_t h = ArmF64ToF16(dv); std::memcpy(dst + i * 2, &h, 2); }
                else if (esize == 4) { const float f = static_cast<float>(dv); std::memcpy(dst + i * 4, &f, 4); }
                else { std::memcpy(dst + i * 8, &dv, 8); }
            } else {
                double dv = 0.0;
                if (esize == 2) { uint16_t h = 0; std::memcpy(&h, src + i * 2, 2); dv = ArmF16ToF64(h); }
                else if (esize == 4) { float f = 0.0f; std::memcpy(&f, src + i * 4, 4); dv = static_cast<double>(f); }
                else { std::memcpy(&dv, src + i * 8, 8); }
                dv *= scale;
                const uint64_t r = (esize == 2) ? static_cast<uint64_t>(ArmFpToInt16(dv, is_u))
                                                : ArmFpToInt(dv, 3, is_u, esize == 8);
                write_lane(dst, i, r);
            }
        }
        std::memcpy(&st->v[rd], dst, 16);
        return;
    }

    for (int i = 0; i < lanes; ++i) {
        const uint64_t uv = read_lane(src, i);
        const int64_t sv = sign_ext(uv);
        uint64_t r = 0;
        switch (opc) {
        case 0x00u: // SSHR / USHR
            r = is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                     : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift));
            break;
        case 0x02u: // SSRA / USRA
            r = read_lane(dst, i) +
                (is_u ? (rshift >= 64 ? 0ull : (uv >> rshift))
                      : static_cast<uint64_t>(rshift >= 64 ? (sv >> 63) : (sv >> rshift)));
            break;
        case 0x04u: { // SRSHR / URSHR (128-bit widening prevents 64-bit add overflow and rshift==64 UB)
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            r = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            break;
        }
        case 0x06u: { // SRSRA / URSRA
            const unsigned __int128 rnd = (rshift > 0 && rshift <= 64) ? (static_cast<unsigned __int128>(1) << (rshift - 1)) : 0;
            const uint64_t sh = is_u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rshift)
                                     : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rshift);
            r = read_lane(dst, i) + sh;
            break;
        }
        case 0x08u: { // SRI
            const uint64_t mask = (rshift >= bits) ? 0ull : (emask >> rshift);
            r = (rshift >= bits) ? read_lane(dst, i) : ((read_lane(dst, i) & ~mask) | ((uv >> rshift) & mask));
            break;
        }
        case 0x0Au: // SHL (U=0) / SLI (U=1)
            if (!is_u) {
                r = (lshift >= 64) ? 0ull : ((uv << lshift) & emask);
            } else {
                const uint64_t mask = (lshift >= bits) ? 0ull : ((emask << lshift) & emask);
                r = (read_lane(dst, i) & ~mask) | ((uv << lshift) & mask);
            }
            break;
        case 0x0Cu: { // SQSHLU (U=1): signed -> unsigned saturating left shift
            if (sv <= 0) {
                r = 0ull;
            } else {
                const unsigned __int128 sh = static_cast<unsigned __int128>(static_cast<uint64_t>(sv)) << lshift;
                r = (sh > emask) ? emask : static_cast<uint64_t>(sh);
            }
            break;
        }
        case 0x0Eu: { // SQSHL (U=0) / UQSHL (U=1): saturating left shift
            if (is_u) {
                const unsigned __int128 sh = static_cast<unsigned __int128>(uv) << lshift;
                r = (sh > emask) ? emask : static_cast<uint64_t>(sh);
            } else {
                const __int128 sh = static_cast<__int128>(sv) << lshift;
                const int64_t smin = (bits == 64) ? INT64_MIN : -(1ll << (bits - 1));
                const int64_t smax = (bits == 64) ? INT64_MAX : ((1ll << (bits - 1)) - 1ll);
                const int64_t cl = (sh < smin) ? smin : (sh > smax ? smax : static_cast<int64_t>(sh));
                r = static_cast<uint64_t>(cl);
            }
            break;
        }
        default:
            r = (lshift >= 0 && lshift < 64) ? ((uv << lshift) & emask) : 0ull;
            break;
        }
        write_lane(dst, i, r);
    }
    if (is_scalar) std::memset(dst + esize, 0, static_cast<size_t>(16 - esize));
    else if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}

void MariachiiSimdTbl(CpuState* st, uint32_t insn) {
    const bool q = ((insn >> 30) & 1u) != 0;
    const uint32_t rm = (insn >> 16) & 31u;
    const uint32_t len = ((insn >> 13) & 3u) + 1u; // 1..4 table registers
    const bool is_tbx = ((insn >> 12) & 1u) != 0;
    const uint32_t rn = (insn >> 5) & 31u;
    const uint32_t rd = insn & 31u;

    uint8_t table[64];
    for (uint32_t r = 0; r < len; ++r) {
        std::memcpy(table + r * 16, &st->v[(rn + r) & 31u], 16);
    }
    uint8_t idx[16], dst[16]{};
    std::memcpy(idx, &st->v[rm], 16);
    if (is_tbx) std::memcpy(dst, &st->v[rd], 16);
    const int n = q ? 16 : 8;
    const uint32_t tlen = len * 16u;
    for (int i = 0; i < n; ++i) {
        if (idx[i] < tlen) dst[i] = table[idx[i]];
        else if (!is_tbx) dst[i] = 0;
    }
    if (!q) std::memset(dst + 8, 0, 8);
    std::memcpy(&st->v[rd], dst, 16);
}

constexpr int32_t kOffX(uint32_t rn) { return static_cast<int32_t>(offsetof(CpuState, x) + rn * 8) - kJitStateBias; }
static_assert(kOffX(4) >= -128 && kOffX(30) <= 127);

void EmitStateArg(X64Emitter& e) {
    e.Lea(RDI, R14, -kJitStateBias, true);
}

constexpr int32_t kOffSp = static_cast<int32_t>(offsetof(CpuState, sp)) - kJitStateBias;
constexpr int32_t kOffPc = static_cast<int32_t>(offsetof(CpuState, pc)) - kJitStateBias;
constexpr int32_t kOffNzcv = static_cast<int32_t>(offsetof(CpuState, nzcv)) - kJitStateBias;
constexpr int32_t kOffJitFlags = static_cast<int32_t>(offsetof(CpuState, jit_flags)) - kJitStateBias;
constexpr int32_t kOffHalt = static_cast<int32_t>(offsetof(CpuState, halt_reason)) - kJitStateBias;
constexpr int32_t kOffSvc = static_cast<int32_t>(offsetof(CpuState, svc_num)) - kJitStateBias;
constexpr int32_t kOffCoreId = static_cast<int32_t>(offsetof(CpuState, core_id)) - kJitStateBias;
constexpr int32_t kOffTpidr = static_cast<int32_t>(offsetof(CpuState, tpidr_el0)) - kJitStateBias;
constexpr int32_t kOffTpidrro = static_cast<int32_t>(offsetof(CpuState, tpidrro_el0)) - kJitStateBias;
constexpr int32_t kOffFastmem = static_cast<int32_t>(offsetof(CpuState, fastmem_base)) - kJitStateBias;
constexpr int32_t kOffCntMul = static_cast<int32_t>(offsetof(CpuState, cntpct_mul)) - kJitStateBias;
constexpr int32_t kOffCntBase = static_cast<int32_t>(offsetof(CpuState, cntpct_base)) - kJitStateBias;
constexpr int32_t kOffExclAddr = static_cast<int32_t>(offsetof(CpuState, excl_addr)) - kJitStateBias;
constexpr int32_t kOffExclVal = static_cast<int32_t>(offsetof(CpuState, excl_val)) - kJitStateBias;
constexpr int32_t kOffExclValid = static_cast<int32_t>(offsetof(CpuState, excl_valid)) - kJitStateBias;
constexpr int32_t kOffPreemptPtr = static_cast<int32_t>(offsetof(CpuState, preempt_ptr)) - kJitStateBias;
constexpr int32_t kOffDirtyPages = static_cast<int32_t>(offsetof(CpuState, dirty_pages)) - kJitStateBias;
constexpr int32_t kOffDirtyPagesPtr = static_cast<int32_t>(offsetof(CpuState, dirty_pages_ptr)) - kJitStateBias;
constexpr int32_t kOffWaitersPtr = static_cast<int32_t>(offsetof(CpuState, waiters_ptr)) - kJitStateBias;
constexpr int32_t kOffReadWatchTable = static_cast<int32_t>(offsetof(CpuState, read_watch_table)) - kJitStateBias;
constexpr int32_t kOffReadWatchFn = static_cast<int32_t>(offsetof(CpuState, read_watch_fn)) - kJitStateBias;
constexpr int32_t kOffReadWatchCtx = static_cast<int32_t>(offsetof(CpuState, read_watch_ctx)) - kJitStateBias;
std::atomic<uint32_t> g_zero_preempt{0};
constexpr int32_t kOffVMem(uint32_t vn) { return static_cast<int32_t>(offsetof(CpuState, v) + vn * 16) - kJitStateBias; }

struct ColdStub {
    enum Kind : uint8_t { PreemptPc, PreemptReg, ChainPc, FlatLookupOnly, DynJump, DynCall, JmpRcx, RetMiss, RetMismatch, DirtyCross, ReadWatch };
    Kind kind;
    size_t patch_off = 0;
    uint64_t pc = 0;
    bool check_preempt = false;
    size_t resume_off = 0;
};

// Marks 4 KiB page(s) touched by guest store [addr_reg + disp .. +span_bytes-1] in CpuState::dirty_pages.
// Preserves addr_reg, all pinned guest registers, and all XMM registers; clobbers only t1, t2, and host EFLAGS.
inline void EmitMarkDirtyPage(X64Emitter& e, uint8_t track_dirty, Reg addr_reg, int32_t disp,
                              uint32_t span_bytes, Reg t1 = R8, Reg t2 = R10,
                              std::vector<ColdStub>* cold_stubs = nullptr) {
    if (track_dirty == 0u) return;
    auto load_dp_table = [&]() {
        if (track_dirty >= 2u) {
            e.Load64(t2, R14, kOffDirtyPagesPtr);
            e.Load64(t2, t2, 0);
        } else {
            e.Load64(t2, R14, kOffDirtyPages);
        }
    };
    if (disp != 0) e.Lea(t1, addr_reg, disp, true);
    else e.Mov(t1, addr_reg, true);
    if (span_bytes > 1u && span_bytes <= kDirtyPageSize) {
        // Zero-RFO fast path: cmp byte [t2+t1], 1 keeps dirty_pages cache lines in Shared (S) state
        // across all 6 Zen 2 cores after the first store to a 16 KiB page this frame!
        e.Mov(t2, t1, false);
        e.ShrImm(t1, kDirtyPageShift, true);
        e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
        e.AndImm32(t2, kDirtyPageSize - 1u, false);
        e.CmpImm32(t2, static_cast<int32_t>(kDirtyPageSize - span_bytes), false);
        load_dp_table();
        if (cold_stubs != nullptr && t1 == R8 && t2 == R10) {
            const size_t j_cross = e.JccRel32Placeholder(CC_A);
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
            cold_stubs->push_back({ColdStub::DirtyCross, j_cross, 0, false, e.Size()});
        } else {
            const size_t j_cross = e.JccRel8Placeholder(CC_A);
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            const size_t j_done2 = e.JmpRel8Placeholder();
            e.PatchRel8(j_cross, e.Size());
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.AddImm32(t1, 1, false);
            e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
            e.PatchRel8(j_done2, e.Size());
        }
    } else {
        e.ShrImm(t1, kDirtyPageShift, true);
        e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
        load_dp_table();
        if (span_bytes <= 1u) {
            e.CmpMem8IndexedImm(t2, t1, 0, 1);
            const size_t j_done = e.JccRel8Placeholder(CC_E);
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.PatchRel8(j_done, e.Size());
        } else {
            e.StoreImm8Indexed(t2, t1, 0, 1);
            e.Lea(t1, addr_reg, disp + static_cast<int32_t>(span_bytes - 1u), true);
            e.ShrImm(t1, kDirtyPageShift, true);
            e.AndImm32(t1, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(t2, t1, 0, 1);
        }
    }
}

// 10 hot A64 SIMD/FP registers v0..v9 pinned into Zen 2 XMM8..XMM15 (v0..v7) + XMM6..XMM7 (v8..v9)
// across all blocks (leaving XMM0..XMM5 as scratch). All 10 are caller-saved on System V / PS5 ABI.
constexpr uint32_t kNumPinnedV = 10u;
inline Xmm PinnedV(uint32_t vn) { return (vn < 8u) ? static_cast<Xmm>(8u + vn) : static_cast<Xmm>(vn - 2u); }
inline void EmitLoadV128(X64Emitter& e, Xmm dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.Movdqa(dst, PinnedV(vn));
    else e.MovdquLoad(dst, R14, kOffVMem(vn));
}
inline void EmitStoreV128(X64Emitter& e, uint32_t vd, Xmm src) {
    if (vd < kNumPinnedV) e.Movdqa(PinnedV(vd), src);
    else e.MovdquStore(R14, kOffVMem(vd), src);
}
inline void EmitFastLoadV128(X64Emitter& e, uint32_t rt, Reg base, Reg idx, int32_t disp) {
    if (rt < kNumPinnedV) {
        e.MovdquLoadIndexed(PinnedV(rt), base, idx, disp);
    } else {
        e.MovdquLoadIndexed(XMM0, base, idx, disp);
        e.MovdquStore(R14, kOffVMem(rt), XMM0);
    }
}
inline void EmitFastStoreV128(X64Emitter& e, Reg base, Reg idx, int32_t disp, uint32_t rt,
                              uint8_t track_dirty = 0u) {
    if (rt < kNumPinnedV) {
        e.MovdquStoreIndexed(base, idx, disp, PinnedV(rt));
    } else {
        e.MovdquLoad(XMM0, R14, kOffVMem(rt));
        e.MovdquStoreIndexed(base, idx, disp, XMM0);
    }
    if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 16u);
}
inline void EmitFastLoadVs(X64Emitter& e, uint32_t rt, Reg base, Reg idx, int32_t disp) {
    if (rt < kNumPinnedV) {
        e.MovssLoadIndexed(PinnedV(rt), base, idx, disp); // zeroes bits 32..127
    } else {
        e.MovssLoadIndexed(XMM0, base, idx, disp);
        e.MovdquStore(R14, kOffVMem(rt), XMM0);
    }
}
inline void EmitFastLoadVd(X64Emitter& e, uint32_t rt, Reg base, Reg idx, int32_t disp) {
    if (rt < kNumPinnedV) {
        e.MovsdLoadIndexed(PinnedV(rt), base, idx, disp); // zeroes bits 64..127
    } else {
        e.MovsdLoadIndexed(XMM0, base, idx, disp);
        e.MovdquStore(R14, kOffVMem(rt), XMM0);
    }
}
inline void EmitFastStoreVs(X64Emitter& e, Reg base, Reg idx, int32_t disp, uint32_t rt,
                            uint8_t track_dirty = 0u) {
    if (rt < kNumPinnedV) {
        e.MovssStoreIndexed(base, idx, disp, PinnedV(rt));
    } else {
        e.MovssLoad(XMM0, R14, kOffVMem(rt));
        e.MovssStoreIndexed(base, idx, disp, XMM0);
    }
    if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 4u);
}
inline void EmitFastStoreVd(X64Emitter& e, Reg base, Reg idx, int32_t disp, uint32_t rt,
                            uint8_t track_dirty = 0u) {
    if (rt < kNumPinnedV) {
        e.MovsdStoreIndexed(base, idx, disp, PinnedV(rt));
    } else {
        e.MovsdLoad(XMM0, R14, kOffVMem(rt));
        e.MovsdStoreIndexed(base, idx, disp, XMM0);
    }
    if (track_dirty != 0u && base == R15) EmitMarkDirtyPage(e, track_dirty, idx, disp, 8u);
}
inline Xmm ReadVRef128(X64Emitter& e, uint32_t vn, Xmm scratch) {
    if (vn < kNumPinnedV) return PinnedV(vn);
    e.MovdquLoad(scratch, R14, kOffVMem(vn));
    return scratch;
}
inline Xmm ReadVsRef(X64Emitter& e, uint32_t vn, Xmm scratch) {
    if (vn < kNumPinnedV) return PinnedV(vn);
    e.MovssLoad(scratch, R14, kOffVMem(vn));
    return scratch;
}
inline Xmm ReadVdRef(X64Emitter& e, uint32_t vn, Xmm scratch) {
    if (vn < kNumPinnedV) return PinnedV(vn);
    e.MovsdLoad(scratch, R14, kOffVMem(vn));
    return scratch;
}
inline void EmitLoadVs(X64Emitter& e, Xmm dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.Vinsertps(dst, PinnedV(vn), PinnedV(vn), 0x0E);
    else e.MovssLoad(dst, R14, kOffVMem(vn));
}
inline void EmitLoadVd(X64Emitter& e, Xmm dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.MovqXmm(dst, PinnedV(vn));
    else e.MovsdLoad(dst, R14, kOffVMem(vn));
}
inline void EmitLoadV64ToGpr(X64Emitter& e, Reg dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.MovXmmToGpr(dst, PinnedV(vn), true);
    else e.Load64(dst, R14, kOffVMem(vn));
}
inline void EmitLoadV32ToGpr(X64Emitter& e, Reg dst, uint32_t vn) {
    if (vn < kNumPinnedV) e.MovXmmToGpr(dst, PinnedV(vn), false);
    else e.Load32(dst, R14, kOffVMem(vn));
}
inline void EmitStoreGprToV64ZeroHi(X64Emitter& e, uint32_t vd, Reg src) {
    if (vd < kNumPinnedV) {
        e.MovGprToXmm(PinnedV(vd), src, true); // MOVQ xmm, r64 zeroes bits 64..127!
    } else {
        e.Store64(R14, kOffVMem(vd), src);
        e.StoreImm32(R14, kOffVMem(vd) + 8, 0);
        e.StoreImm32(R14, kOffVMem(vd) + 12, 0);
    }
}
inline void EmitZeroVHi64(X64Emitter& e, uint32_t vd) {
    if (vd < kNumPinnedV) {
        e.MovqXmm(PinnedV(vd), PinnedV(vd));
    } else {
        e.StoreImm32(R14, kOffVMem(vd) + 8, 0);
        e.StoreImm32(R14, kOffVMem(vd) + 12, 0);
    }
}
inline void EmitFlushOneV(X64Emitter& e, uint32_t vn) {
    if (vn < kNumPinnedV) e.MovdquStore(R14, kOffVMem(vn), PinnedV(vn));
}
inline void EmitReloadOneV(X64Emitter& e, uint32_t vn) {
    if (vn < kNumPinnedV) e.MovdquLoad(PinnedV(vn), R14, kOffVMem(vn));
}
inline void EmitFlushPinnedV(X64Emitter& e) {
    for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquStore(R14, kOffVMem(v), PinnedV(v));
    e.Store64(R14, kOffX(19), R9);
}
inline void EmitReloadPinnedV(X64Emitter& e) {
    for (uint32_t v = 0; v < kNumPinnedV; ++v) e.MovdquLoad(PinnedV(v), R14, kOffVMem(v));
    e.Load64(R9, R14, kOffX(19));
}
constexpr int32_t kOffTrampolineRsp = static_cast<int32_t>(offsetof(CpuState, trampoline_rsp)) - kJitStateBias;
constexpr int32_t kOffRspLimit = static_cast<int32_t>(offsetof(CpuState, rsb_guest)) - kJitStateBias; // trampoline_rsp - 512
constexpr int32_t kHwRsbMaxBytes = 512; // 32 nested BL/BLR calls * 16 B (matches Zen 2 32-entry HW RAS)
constexpr int32_t kOffIcacheGuest = static_cast<int32_t>(offsetof(CpuState, icache)) - kJitStateBias;
constexpr int32_t kOffIcacheHost = kOffIcacheGuest + 8;

// BEGIN exclusive-8-16 (byte/halfword LDXR/LDAXR + STXR/STLXR; tested standalone under x86-64)
// In: RCX = guest address. Out: RAX = loaded value, zero-extended. Arms the exclusive monitor.
inline void EmitLoadExclusiveNarrow(X64Emitter& e, uint32_t size) {
    if (size == 0) e.LoadIndexed8Zx(RAX, R15, RCX, 0);
    else e.LoadIndexed16Zx(RAX, R15, RCX, 0);
    e.Store64(R14, kOffExclAddr, RCX);
    e.Store64(R14, kOffExclVal, RAX);
    e.StoreImm32(R14, kOffExclValid, 1);
}
// In: RCX = guest address, RDX = value (low 8/16 bits stored). Out: R8 = 0 stored, 1 failed.
// Same rule as the 32/64-bit path: fails if the monitor was cleared, else a locked compare-exchange
// against the value LDXR saw. Always disarms the monitor.
inline void EmitStoreExclusiveNarrow(X64Emitter& e, uint32_t size, uint8_t track_dirty = 0u) {
    e.Load32(R8, R14, kOffExclValid);
    e.Test(R8, R8, false);
    const size_t j_invalid = e.JccRel32Placeholder(CC_E);
    e.Load64(R8, R14, kOffExclAddr);
    e.Cmp(R8, RCX, true);
    const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
    e.Load64(RAX, R14, kOffExclVal);
    if (size == 0) e.LockCmpxchgIndexed8(R15, RCX, RDX);
    else e.LockCmpxchgIndexed16(R15, RCX, RDX);
    e.Setcc(CC_NE, R8);
    e.Movzx8To32(R8, R8);
    EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size, RAX, R10);
    const size_t j_done = e.JmpRel32Placeholder();
    e.PatchRel32(j_invalid, e.Size());
    e.PatchRel32(j_addr_mismatch, e.Size());
    e.MovImm32(R8, 1);
    e.PatchRel32(j_done, e.Size());
    e.StoreImm32(R14, kOffExclValid, 0);
}
// END exclusive-8-16

// 8 hot A64 guest registers pinned into Zen 2 host registers across all blocks:
//   X0 -> RBX, X1 -> RBP, X2 -> R12, X3 -> R13, X8 -> R11, X19 -> R9, SP -> RSI, X29(FP) -> RDI
//   R14 = biased CpuState base, R15 = fastmem_base
//   Scratch: RAX, RCX, RDX, R8, R10
inline bool GetPinnedReg(uint32_t rn, bool sp_mode, Reg* out) {
    if (rn == 0) { *out = RBX; return true; }
    if (rn == 1) { *out = RBP; return true; }
    if (rn == 2) { *out = R12; return true; }
    if (rn == 3) { *out = R13; return true; }
    if (rn == 8) { *out = R11; return true; }
    if (rn == 19) { *out = R9; return true; }
    if (rn == 29) { *out = RDI; return true; }
    if (rn == 31 && sp_mode) { *out = RSI; return true; }
    return false;
}

// BEGIN scalar-fp-minmax (tested as x86-64 against arm64 hardware results)
// XMM0 = Vn, XMM1 = Vm (scalar in lane 0, upper lanes zero) -> XMM0 = A64 FMAX/FMIN/FMAXNM/FMINNM.
// Fast path (ordered, not equal) is ucomis + two untaken branches + max/min. Equal values take the
// AND/OR of the bit patterns so +0/-0 come out as A64 has them. NaNs go through add, which returns
// the first NaN operand quieted. Known gap: with a quiet NaN in Vn and a signaling NaN in Vm, A64
// returns the quieted Vm and this returns Vn; FMAXNM/FMINNM treat a signaling NaN like a quiet one.
inline void EmitScalarFpMinMax(X64Emitter& e, bool is_d, bool is_max, bool is_nm) {
    if (is_d) e.Ucomisd(XMM0, XMM1); else e.Ucomiss(XMM0, XMM1);
    const size_t j_nan = e.JccRel32Placeholder(CC_P);
    const size_t j_ne = e.JccRel32Placeholder(CC_NE);
    if (is_max) e.Pand(XMM0, XMM1); else e.Por(XMM0, XMM1);
    const size_t j_done0 = e.JmpRel32Placeholder();
    e.PatchRel32(j_ne, e.Size());
    if (is_d) { if (is_max) e.Maxsd(XMM0, XMM1); else e.Minsd(XMM0, XMM1); }
    else { if (is_max) e.Maxss(XMM0, XMM1); else e.Minss(XMM0, XMM1); }
    const size_t j_done1 = e.JmpRel32Placeholder();
    e.PatchRel32(j_nan, e.Size());
    size_t j_done2 = 0, j_done3 = 0;
    if (is_nm) {
        if (is_d) e.Ucomisd(XMM0, XMM0); else e.Ucomiss(XMM0, XMM0);
        const size_t j_a_nan = e.JccRel32Placeholder(CC_P);
        j_done2 = e.JmpRel32Placeholder(); // Vn is a number, Vm is the NaN: keep Vn
        e.PatchRel32(j_a_nan, e.Size());
        if (is_d) e.Ucomisd(XMM1, XMM1); else e.Ucomiss(XMM1, XMM1);
        const size_t j_both = e.JccRel32Placeholder(CC_P);
        e.Xorps(XMM0, XMM0); // Vn is the NaN, Vm a number: result Vm
        e.Por(XMM0, XMM1);
        j_done3 = e.JmpRel32Placeholder();
        e.PatchRel32(j_both, e.Size());
    }
    if (is_d) e.Addsd(XMM0, XMM1); else e.Addss(XMM0, XMM1);
    e.PatchRel32(j_done0, e.Size());
    e.PatchRel32(j_done1, e.Size());
    if (is_nm) { e.PatchRel32(j_done2, e.Size()); e.PatchRel32(j_done3, e.Size()); }
}
// END scalar-fp-minmax

inline int64_t SignExtend(uint64_t val, unsigned bits) {
    const unsigned shift = 64 - bits;
    return static_cast<int64_t>(val << shift) >> shift;
}

// ARMv8 DecodeBitMasks for logical immediate instructions (AND/ORR/EOR/ANDS imm)
bool DecodeBitMask(bool is64, uint32_t n, uint32_t imms, uint32_t immr, uint64_t* out_mask) {
    const uint32_t combined = (n << 6) | (~imms & 0x3Fu);
    if (combined == 0) return false;
    const unsigned len = 31u - static_cast<unsigned>(__builtin_clz(combined));
    if (len < 1 || (!is64 && len >= 6)) return false;

    const uint32_t levels = (1u << len) - 1u;
    const uint32_t s = imms & levels;
    const uint32_t r = immr & levels;
    if (s == levels) return false;

    const unsigned esize = 1u << len;
    const uint64_t welem = (s + 1 == 64) ? ~0ull : ((1ull << (s + 1)) - 1ull);
    // Rotate right `welem` by `r` within `esize` bits
    uint64_t rotated = welem;
    if (r != 0) {
        const uint64_t emask = (esize == 64) ? ~0ull : ((1ull << esize) - 1ull);
        rotated = ((welem >> r) | (welem << (esize - r))) & emask;
    }
    // Replicate `rotated` across 64 bits
    uint64_t result = 0;
    for (unsigned pos = 0; pos < 64; pos += esize) {
        result |= rotated << pos;
    }
    if (!is64) result &= 0xffffffffull;
    *out_mask = result;
    return true;
}

void LoadGuestReg(X64Emitter& e, Reg dst, uint32_t rn, bool is64, bool sp_mode = false) {
    Reg pinned{};
    if (GetPinnedReg(rn, sp_mode, &pinned)) {
        e.Mov(dst, pinned, is64);
        return;
    }
    if (rn == 31) {
        e.Xor(dst, dst, false);
        return;
    }
    if (e.ForwardGpr(rn, dst, is64)) return;
    if (is64) {
        e.Load64(dst, R14, kOffX(rn));
        e.RememberGpr(rn, dst);
    } else {
        e.Load32(dst, R14, kOffX(rn));
    }
}

// Returns either the pinned host register directly (if is64) or loads into `scratch`.
Reg ReadGuestRegRef(X64Emitter& e, uint32_t rn, Reg scratch, bool is64, bool sp_mode = false) {
    Reg pinned{};
    if (GetPinnedReg(rn, sp_mode, &pinned)) {
        return pinned;
    }
    LoadGuestReg(e, scratch, rn, is64, sp_mode);
    return scratch;
}

void StoreGuestReg(X64Emitter& e, uint32_t rd, Reg src, bool is64, bool sp_mode = false) {
    Reg pinned{};
    if (GetPinnedReg(rd, sp_mode, &pinned)) {
        if (is64) {
            if (pinned != src) e.Mov(pinned, src, true);
        } else {
            e.Mov(pinned, src, false); // 32-bit mov zero-extends to 64 bits
        }
        return;
    }
    if (rd == 31) {
        return;
    }
    if (!is64) {
        // Single aligned 64-bit zero-extended store eliminates Zen 2 store-to-load forwarding stalls.
        const bool is_scratch = (src == RAX || src == RCX || src == RDX || src == R8 || src == R10);
        const Reg tmp = is_scratch ? src : RAX;
        e.Mov(tmp, src, false);
        src = tmp;
    }
    e.StoreGpr(rd, src, kOffX(rd));
}

// LAHF, SETO and MOV leave EFLAGS intact, so a following branch or
// conditional move can consume the original CMP directly.
void SaveCompareFlags(X64Emitter& e) {
    e.Lahf();
    e.Setcc(CC_O, RAX);
    e.Store32(R14, kOffJitFlags, RAX);
}

void CaptureFlags(X64Emitter& e, bool is_sub) {
    e.Mov(RDX, RAX);
    // ADD returns carry, AND clears carry and overflow. Both need !CF.
    if (!is_sub) e.Cmc();
    SaveCompareFlags(e);
    e.Mov(RAX, RDX);
}

void ReadNzcv(X64Emitter& e) {
    e.Load32(RAX, R14, kOffJitFlags);
    e.AndImm32(RAX, 0xc101, false);
    e.ImulImm32(RAX, RAX, 0x10210000);
    e.AndImm32(RAX, static_cast<int32_t>(0xf0000000u), false);
    e.XorImm32(RAX, 1u << 29, false);
}

void WriteNzcv(X64Emitter& e) {
    e.ShrImm(RAX, 28, false);
    e.ImulImm32(RAX, RAX, 0x1081);
    e.AndImm32(RAX, 0xc101, false);
    e.XorImm32(RAX, 0x300, false);
    e.Store32(R14, kOffJitFlags, RAX);
}

// Maps A64 condition code directly to x86_64 Jcc after native SUB/CMP (exact 1:1!)
bool A64CondToX64AfterSub(uint32_t cond, Cc* out_cc) {
    switch (cond) {
    case 0x0: *out_cc = CC_E;  return true; // EQ
    case 0x1: *out_cc = CC_NE; return true; // NE
    case 0x2: *out_cc = CC_AE; return true; // CS/HS (A64 C==1 == x86 CF==0)
    case 0x3: *out_cc = CC_B;  return true; // CC/LO (A64 C==0 == x86 CF==1)
    case 0x4: *out_cc = CC_S;  return true; // MI
    case 0x5: *out_cc = CC_NS; return true; // PL
    case 0x6: *out_cc = CC_O;  return true; // VS
    case 0x7: *out_cc = CC_NO; return true; // VC
    case 0x8: *out_cc = CC_A;  return true; // HI (CF==0 && ZF==0)
    case 0x9: *out_cc = CC_BE; return true; // LS (CF==1 || ZF==1)
    case 0xA: *out_cc = CC_GE; return true; // GE
    case 0xB: *out_cc = CC_L;  return true; // LT
    case 0xC: *out_cc = CC_G;  return true; // GT
    case 0xD: *out_cc = CC_LE; return true; // LE
    default: return false;
    }
}

// Returns true ONLY when ARMv8 NZCV is provably clobbered before any instruction can read it.
bool AreFlagsDeadAt(const uint32_t* code, size_t count, size_t start_idx) {
    const size_t limit = (start_idx + 16 < count) ? (start_idx + 16) : count;
    for (size_t i = start_idx; i < limit; ++i) {
        const uint32_t w = code[i];
        // Flag readers -> NOT dead
        if ((w & 0xFF000010u) == 0x54000000u) return false; // B.cond
        if ((w & 0x1FE00800u) == 0x1A800000u) return false; // CSEL/CSINC/CSINV/CSNEG
        if ((w & 0x3FE00400u) == 0x3A400000u) return false; // CCMN/CCMP
        if ((w & 0x1FE0FC00u) == 0x1A000000u) return false; // ADC/ADCS/SBC/SBCS
        if ((w & 0xFF200C00u) == 0x1E200C00u) return false; // FCSEL
        if ((w & 0xFF200C00u) == 0x1E200400u) return false; // FCCMP/FCCMPE
        if ((w & 0xFFF00000u) == 0xD5300000u) return false; // MRS
        // Branches out of linear path -> conservative false
        if ((w & 0xFC000000u) == 0x14000000u) return false; // B
        if ((w & 0x7E000000u) == 0x34000000u) return false; // CBZ/CBNZ
        if ((w & 0x7E000000u) == 0x36000000u) return false; // TBZ/TBNZ
        if ((w & 0xFFFFFC1Fu) == 0xD61F0000u || (w & 0xFFFFFB1Fu) == 0xD61F081Fu ||
            (w & 0xFFFFFB00u) == 0xD71F0800u) return false; // BR/BRAA*
        // The guest can observe NZCV across an ABI boundary even if its
        // calling convention permits the callee to clobber those flags.
        if ((w & 0xFC000000u) == 0x94000000u || (w & 0xFE000000u) == 0xD6000000u ||
            (w & 0xFF000000u) == 0xD4000000u) return false; // BL, register branches, exceptions
        // Flag clobberers -> provably DEAD
        if ((w & 0x3F000000u) == 0x31000000u) return true;  // ADDS/SUBS imm
        if ((w & 0x3F200000u) == 0x2B000000u) return true;  // ADDS/SUBS shifted reg
        if ((w & 0x3FE00000u) == 0x2B200000u) return true;  // ADDS/SUBS extended reg
        if ((w & 0x7F800000u) == 0x72000000u) return true;  // ANDS imm
        if ((w & 0x7F000000u) == 0x6A000000u) return true;  // ANDS/BICS shifted reg
        if ((w & 0xFF20FC07u) == 0x1E202000u) return true;  // FCMP
    }
    return false;
}

// BEGIN exclusive-pairs (LDXP/LDAXP + STXP/STLXP; tested standalone under x86-64)
constexpr int32_t kOffExclValHi = static_cast<int32_t>(offsetof(CpuState, excl_val_hi)) - kJitStateBias;
// In: RCX = guest address. Out: RAX = first register's value, RDX = second's. Arms the monitor
// (32-bit pair: one 64-bit value in excl_val; 64-bit pair: excl_val + excl_val_hi).
inline void EmitLoadExclusivePair(X64Emitter& e, bool is64) {
    e.LoadIndexed64(RAX, R15, RCX, 0);
    if (is64) {
        e.LoadIndexed64(RDX, R15, RCX, 8);
        e.Store64(R14, kOffExclValHi, RDX);
    } else {
        e.Mov(RDX, RAX);
        e.ShrImm(RDX, 32);
    }
    e.Store64(R14, kOffExclAddr, RCX);
    e.Store64(R14, kOffExclVal, RAX);
    e.StoreImm32(R14, kOffExclValid, 1);
}
// In: R8 = guest address, R10 = low 64 bits to store, RCX = high 64 bits (64-bit pair only; for a
// 32-bit pair R10 already holds both words). Out: R8 = 0 stored, 1 failed. Same monitor rule as STXR.
// cmpxchg16b needs RCX:RBX, and RBX holds guest X0, so RBX is saved on the host stack around it.
inline void EmitStoreExclusivePair(X64Emitter& e, bool is64, uint8_t track_dirty = 0u) {
    e.Load32(RAX, R14, kOffExclValid);
    e.Test(RAX, RAX, false);
    const size_t j_invalid = e.JccRel32Placeholder(CC_E);
    e.Load64(RAX, R14, kOffExclAddr);
    e.Cmp(RAX, R8, true);
    const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
    e.Load64(RAX, R14, kOffExclVal);
    if (is64) {
        e.Load64(RDX, R14, kOffExclValHi);
        e.Push(RBX);
        e.Mov(RBX, R10);
        e.LockCmpxchg16bIndexed(R15, R8);
        e.Pop(RBX);
    } else {
        e.LockCmpxchgIndexed(R15, R8, R10, true);
    }
    e.Setcc(CC_NE, R10);
    e.Movzx8To32(R10, R10);
    EmitMarkDirtyPage(e, track_dirty, R8, 0, is64 ? 16u : 8u, RAX, RDX);
    e.Mov(R8, R10, false);
    const size_t j_done = e.JmpRel32Placeholder();
    e.PatchRel32(j_invalid, e.Size());
    e.PatchRel32(j_addr_mismatch, e.Size());
    e.MovImm32(R8, 1);
    e.PatchRel32(j_done, e.Size());
    e.StoreImm32(R14, kOffExclValid, 0);
}
// END exclusive-pairs

// Simple predicates read AH or AL directly. For signed comparisons,
// AL is exactly 0 or 1. Adding 127 restores OF, then SAHF restores SF/ZF.
Cc EmitCondition(X64Emitter& e, uint32_t cond) {
    if (cond < 10u) {
        constexpr uint8_t masks[] = {0x40, 0x01, 0x80, 0x01, 0x41};
        e.TestMem8Imm(R14, kOffJitFlags + (cond / 2u == 3u ? 0 : 1), masks[cond >> 1]);
        const bool inverted = cond / 2u == 1u || cond / 2u == 4u;
        return ((cond & 1u) != 0u) != inverted ? CC_E : CC_NE;
    }
    if (cond < 14u) {
        e.Load32(RAX, R14, kOffJitFlags);
        e.AddAlImm8(127);
        e.Sahf();
        constexpr Cc codes[] = {CC_GE, CC_L, CC_G, CC_LE};
        return codes[cond - 10];
    }
    e.Xor(RAX, RAX, false);
    return CC_E;
}

void EmitExit(X64Emitter& e, uint64_t next_pc, HaltReason reason, uint32_t svc_num = 0) {
    e.MovImm64(RAX, next_pc);
    e.Store64(R14, kOffPc, RAX);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(reason));
    if (reason == HaltReason::Svc) {
        e.StoreImm32(R14, kOffSvc, svc_num);
    }
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();
}

void EmitDynamicExit(X64Emitter& e, Reg pc_reg, HaltReason reason) {
    e.Store64(R14, kOffPc, pc_reg);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(reason));
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();
}

struct LocalBranchPatch {
    uint32_t target_idx = 0;
    uint8_t* rw_jmp = nullptr;
    const uint8_t* rx_jmp = nullptr;
};

void EmitFlatLookupFallback(X64Emitter& e, const uint32_t* flat_table, uint64_t rx_base,
                            uint64_t flat_base, size_t flat_entries, uint64_t target_pc) {
    if (flat_table != nullptr && target_pc >= flat_base) {
        const uint64_t idx = (target_pc - flat_base) >> 2;
        if (idx < flat_entries) {
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&flat_table[idx]));
            e.Load32(RAX, RAX, 0);
            e.Test(RAX, RAX, false);
            const size_t j_miss = e.JccRel32Placeholder(CC_E);
            e.MovImm64(RCX, rx_base);
            e.Add(RAX, RCX, true);
            e.JmpReg(RAX);
            e.PatchRel32(j_miss, e.Size());
        }
    }
    EmitExit(e, target_pc, HaltReason::UncompiledBranch);
}

void EmitFastChainExit(X64Emitter& e, uint8_t* slice_rw, const uint8_t* slice_rx,
                       const uint32_t* flat_table, uint64_t rx_base, uint64_t flat_base, size_t flat_entries,
                       uint64_t target_pc, std::vector<LocalBranchPatch>* out_patches = nullptr,
                       std::vector<ColdStub>* out_cold = nullptr) {
    if (flat_table != nullptr && target_pc >= flat_base) {
        const uint64_t idx = (target_pc - flat_base) >> 2;
        if (idx < flat_entries) {
            if (const uint32_t off = flat_table[idx]; off != 0u && slice_rx != nullptr) {
                const intptr_t existing = static_cast<intptr_t>(rx_base + off);
                const intptr_t next_rip = reinterpret_cast<intptr_t>(slice_rx) + static_cast<intptr_t>(e.Size()) + 5;
                const int64_t rel = existing - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.JmpRel32Imm(static_cast<int32_t>(rel));
                    return;
                }
            }
            // Emit a 4-byte-aligned-disp JMP placeholder so GetOrCompile atomically back-patches
            // rel32 into a direct 0-cycle JMP rel32 as soon as target_pc is compiled!
            if (out_patches != nullptr && slice_rw != nullptr && slice_rx != nullptr) {
                // Stop alignment padding if the emitter overflowed so CompileRegion can retry with a larger slice.
                while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                    e.Emit8(0x90);
                }
                const size_t jmp_off = e.Size();
                const size_t disp_off = e.JmpRel32Placeholder();
                out_patches->push_back({static_cast<uint32_t>(idx), slice_rw + jmp_off, slice_rx + jmp_off});
                if (out_cold != nullptr) {
                    // Keep the cold lookup/exit out of the hot path (L1I / Op-Cache win!).
                    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false});
                    return;
                }
            }
            EmitFlatLookupFallback(e, flat_table, rx_base, flat_base, flat_entries, target_pc);
            return;
        }
    }
    EmitExit(e, target_pc, HaltReason::UncompiledBranch);
}

void EmitFastChainCall(X64Emitter& e, uint8_t* slice_rw, const uint8_t* slice_rx,
                       const uint32_t* flat_table, uint64_t rx_base, uint64_t flat_base, size_t flat_entries,
                       uint64_t target_pc, std::vector<LocalBranchPatch>* out_patches,
                       std::vector<ColdStub>* out_cold) {
    if (flat_table != nullptr && target_pc >= flat_base) {
        const uint64_t idx = (target_pc - flat_base) >> 2;
        if (idx < flat_entries) {
            if (const uint32_t off = flat_table[idx]; off != 0u && slice_rx != nullptr) {
                const intptr_t existing = static_cast<intptr_t>(rx_base + off);
                const intptr_t next_rip = reinterpret_cast<intptr_t>(slice_rx) + static_cast<intptr_t>(e.Size()) + 5;
                const int64_t rel = existing - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.CallRel32Imm(static_cast<int32_t>(rel));
                    return;
                }
            }
            if (out_patches != nullptr && slice_rw != nullptr && slice_rx != nullptr) {
                while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice_rw + e.Size()) + 1u) & 3u) != 0u) {
                    e.Emit8(0x90);
                }
                const size_t call_off = e.Size();
                const size_t disp_off = e.CallRel32Placeholder();
                out_patches->push_back({static_cast<uint32_t>(idx), slice_rw + call_off, slice_rx + call_off});
                if (out_cold != nullptr) {
                    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false, 0});
                    return;
                }
            }
        }
    }
    const size_t disp_off = e.CallRel32Placeholder();
    out_cold->push_back({ColdStub::FlatLookupOnly, disp_off, target_pc, false, 0});
}

void EmitFastChainDynamicExit(X64Emitter& e, const uint32_t* flat_table, uint64_t rx_base,
                              uint64_t flat_base, size_t flat_entries,
                              Reg pc_reg, std::vector<ColdStub>* out_cold = nullptr) {
    if (flat_table != nullptr) {
        if (pc_reg != R10) e.Mov(R10, pc_reg, true);
        if (out_cold != nullptr) {
            // Fast 8 KiB L1D-resident XOR-hashed indirect jump cache (avoids 96 MiB flat_table_ L3/DRAM misses!).
            e.Mov(RAX, R10, true);
            e.ShrImm(RAX, 2, true);
            e.Mov(RCX, RAX, true);
            e.ShrImm(RCX, 9, true);
            e.Xor(RAX, RCX, false);
            e.AndImm32(RAX, static_cast<int32_t>(CpuState::kIcacheEntries - 1u), false);
            e.ShlImm(RAX, 4, true);
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
            e.Cmp(RCX, R10, true);
            out_cold->push_back({ColdStub::DynJump, e.JccRel32Placeholder(CC_NE), 0, false});
            e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
            e.JmpReg(RCX);
            return;
        }
        if (pc_reg != RAX) e.Mov(RAX, pc_reg, true);
        e.SubImm32(RAX, static_cast<int32_t>(flat_base), true);
        e.ShrImm(RAX, 2, true);
        e.CmpImm32(RAX, static_cast<int32_t>(flat_entries), true);
        const size_t j_miss1 = e.JccRel32Placeholder(CC_AE);
        e.ShlImm(RAX, 2, true);
        e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table));
        e.LoadIndexed32(RAX, RCX, RAX, 0);
        e.Test(RAX, RAX, false);
        const size_t j_miss2 = e.JccRel32Placeholder(CC_E);
        e.MovImm64(RCX, rx_base);
        e.Add(RAX, RCX, true);
        e.JmpReg(RAX);
        const size_t miss_off = e.Size();
        e.PatchRel32(j_miss1, miss_off);
        e.PatchRel32(j_miss2, miss_off);
        EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
        return;
    }
    EmitDynamicExit(e, pc_reg, HaltReason::UncompiledBranch);
}

// Applies A64 extend option (UXTB=0, UXTH=1, UXTW=2, UXTX=3, SXTB=4, SXTH=5, SXTW=6, SXTX=7)
void ApplyExtend(X64Emitter& e, Reg dst, uint32_t option, uint8_t shift, bool is64) {
    switch (option) {
    case 0: e.Movzx8To32(dst, dst); break;
    case 1: e.Movzx16To32(dst, dst); break;
    case 2: e.Mov(dst, dst, false); break;
    case 3: break;
    case 4: e.Movsx8To64(dst, dst); break;
    case 5: e.Movsx16To64(dst, dst); break;
    case 6: e.Movsx32To64(dst, dst); break;
    case 7: break;
    default: break;
    }
    if (shift != 0) e.ShlImm(dst, shift, is64);
}

uint16_t VfpExpandImm16(uint32_t imm8) {
    const uint32_t sign = (imm8 >> 7) & 1u;
    const uint32_t exp_b = (imm8 >> 6) & 1u;
    const uint32_t exp_lo = (imm8 >> 4) & 3u;
    const uint32_t mant = imm8 & 0xFu;
    const uint32_t exp = ((exp_b ^ 1u) << 4) | (exp_b ? 0x0Cu : 0x00u) | exp_lo;
    return static_cast<uint16_t>((sign << 15) | (exp << 10) | (mant << 6));
}

uint32_t VfpExpandImm32(uint32_t imm8) {
    const uint32_t sign = (imm8 >> 7) & 1u;
    const uint32_t exp_b = (imm8 >> 6) & 1u;
    const uint32_t exp_lo = (imm8 >> 4) & 3u;
    const uint32_t mant = imm8 & 0xFu;
    const uint32_t exp = ((exp_b ^ 1u) << 7) | (exp_b ? 0x7Cu : 0x00u) | exp_lo;
    return (sign << 31) | (exp << 23) | (mant << 19);
}

uint64_t VfpExpandImm64(uint32_t imm8) {
    const uint64_t sign = (imm8 >> 7) & 1u;
    const uint64_t exp_b = (imm8 >> 6) & 1u;
    const uint64_t exp_lo = (imm8 >> 4) & 3u;
    const uint64_t mant = imm8 & 0xFu;
    const uint64_t exp = ((exp_b ^ 1u) << 10) | (exp_b ? 0x3FCull : 0x000ull) | exp_lo;
    return (sign << 63) | (exp << 52) | (mant << 48);
}

uint64_t AdvSimdExpandImm(uint32_t op, uint32_t cmode, uint32_t imm8) {
    uint64_t imm64 = 0;
    const uint32_t cm_hi = (cmode >> 1) & 7u;
    if (cm_hi <= 3) {
        const uint64_t w = static_cast<uint64_t>(imm8) << (cm_hi * 8);
        imm64 = w | (w << 32);
    } else if (cm_hi == 4 || cm_hi == 5) {
        const uint64_t h = static_cast<uint64_t>(imm8) << ((cm_hi - 4) * 8);
        imm64 = h | (h << 16) | (h << 32) | (h << 48);
    } else if (cm_hi == 6) {
        const uint64_t w = (cmode & 1u)
                               ? ((static_cast<uint64_t>(imm8) << 16) | 0xFFFFull)
                               : ((static_cast<uint64_t>(imm8) << 8) | 0xFFull);
        imm64 = w | (w << 32);
    } else {
        if ((cmode & 1u) == 0 && op == 0) {
            imm64 = static_cast<uint64_t>(imm8) * 0x0101010101010101ull;
        } else if ((cmode & 1u) == 0 && op == 1) {
            for (int b = 0; b < 8; ++b) {
                if ((imm8 >> b) & 1u) imm64 |= (0xFFull << (b * 8));
            }
        } else if ((cmode & 1u) == 1 && op == 0) {
            const uint64_t f = VfpExpandImm32(imm8);
            imm64 = f | (f << 32);
        } else {
            imm64 = VfpExpandImm64(imm8);
        }
    }
    return imm64;
}

extern "C" uint32_t MariachiiCrc32(uint32_t crc, uint64_t val, uint32_t sz_and_c) {
    const uint32_t poly = (sz_and_c & 4u) ? 0x82F63B78u : 0xEDB88320u;
    const uint32_t nbytes = 1u << (sz_and_c & 3u);
    for (uint32_t b = 0; b < nbytes; ++b) {
        crc ^= static_cast<uint32_t>((val >> (b * 8)) & 0xFFu);
        for (int i = 0; i < 8; ++i) {
            crc = (crc & 1u) ? ((crc >> 1) ^ poly) : (crc >> 1);
        }
    }
    return crc;
}

const uint32_t* GetCrc32IeeeTable() {
    alignas(64) static uint32_t table[256];
    static bool inited = false;
    if (!inited) {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int b = 0; b < 8; ++b) c = (c & 1u) ? ((c >> 1) ^ 0xEDB88320u) : (c >> 1);
            table[i] = c;
        }
        inited = true;
    }
    return table;
}

inline void EmitLoadConst128(X64Emitter& e, Xmm dst, Xmm tmp, uint64_t lo, uint64_t hi) {
    e.MovImm64(RAX, lo);
    e.MovGprToXmm(dst, RAX, true);
    e.MovImm64(RAX, hi);
    e.MovGprToXmm(tmp, RAX, true);
    e.Punpcklqdq(dst, tmp);
}

// XTN and the non-saturating shift-narrow instructions share the final
// deinterleave. A byte-aligned shift can be folded into the shuffle.
void EmitNarrow(X64Emitter& e, uint32_t rd, uint32_t rn, unsigned size, bool high,
                unsigned shift = 0, bool round = false) {
    const unsigned bytes = 1u << size;
    EmitLoadV128(e, XMM0, rn);
    if (round) {
        // The discarded carry is beyond the retained bits even at the
        // largest legal shift, so a wrapping lane addition is exact.
        uint64_t value = 1ull << (shift - 1);
        if (size == 0) value |= value << 16;
        if (size <= 1) value |= value << 32;
        e.MovImm64(RAX, value);
        e.MovGprToXmm(XMM1, RAX);
        e.Punpcklqdq(XMM1, XMM1);
        if (size == 0) e.Paddw(XMM0, XMM1);
        if (size == 1) e.Paddd(XMM0, XMM1);
        if (size == 2) e.Paddq(XMM0, XMM1);
    }
    if (const auto bits = static_cast<uint8_t>(shift & 7u)) {
        if (size == 0) e.Psrlw(XMM0, bits);
        if (size == 1) e.Psrld(XMM0, bits);
        if (size == 2) e.Psrlq(XMM0, bits);
    }
    uint64_t mask = 0;
    for (unsigned i = 0; i < 8; ++i)
        mask |= static_cast<uint64_t>(i + (i / bytes) * bytes + (shift >> 3)) << (8 * i);
    EmitLoadConst128(e, XMM2, XMM3, mask, 0x8080808080808080ull);
    e.Pshufb(XMM0, XMM2);
    if (high) {
        EmitLoadV128(e, XMM1, rd);
        e.Punpcklqdq(XMM1, XMM0);
        EmitStoreV128(e, rd, XMM1);
    } else {
        EmitStoreV128(e, rd, XMM0);
    }
}

// Inline SQXTUN/SQXTUN2 (signed -> unsigned saturate) and SQXTN/SQXTN2 (signed -> signed saturate)
// for 8H->8B/16B (size=0) and 4S->4H/8H (size=1). Matches MariachiiSimdNarrowWiden (no FPSR.QC).
void EmitSatNarrow(X64Emitter& e, uint32_t rd, uint32_t rn, uint32_t size,
                   bool is_unsigned_dst, bool high) {
    EmitLoadV128(e, XMM0, rn);
    e.Pxor(XMM1, XMM1);
    if (is_unsigned_dst) {
        if (size == 0u) e.Packuswb(XMM0, XMM1);
        else e.Packusdw(XMM0, XMM1);
    } else {
        if (size == 0u) e.Packsswb(XMM0, XMM1);
        else e.Packssdw(XMM0, XMM1);
    }
    if (high) {
        if (rd < kNumPinnedV) {
            e.Punpcklqdq(PinnedV(rd), XMM0);
        } else {
            EmitLoadV128(e, XMM1, rd);
            e.Punpcklqdq(XMM1, XMM0);
            EmitStoreV128(e, rd, XMM1);
        }
    } else {
        EmitStoreV128(e, rd, XMM0);
    }
}

// Each adjacent input pair occupies one output lane. Extend the halves
// independently to avoid saturation or cross-lane carry.
void EmitPairwiseLong(X64Emitter& e, uint32_t rd, uint32_t rn, uint32_t sz,
                      bool is_u, bool accumulate, bool q) {
    EmitLoadV128(e, XMM0, rn);
    if (sz == 2) {
        e.Pshufd(XMM1, XMM0, 0xdd);
        e.Pshufd(XMM0, XMM0, 0x88);
        if (is_u) { e.Pmovzxdq(XMM0, XMM0); e.Pmovzxdq(XMM1, XMM1); }
        else { e.Pmovsxdq(XMM0, XMM0); e.Pmovsxdq(XMM1, XMM1); }
    } else {
        e.Movdqa(XMM1, XMM0);
        if (!sz) {
            e.Psllw(XMM0, 8);
            if (is_u) { e.Psrlw(XMM0, 8); e.Psrlw(XMM1, 8); }
            else { e.Psraw(XMM0, 8); e.Psraw(XMM1, 8); }
        } else {
            e.Pslld(XMM0, 16);
            if (is_u) { e.Psrld(XMM0, 16); e.Psrld(XMM1, 16); }
            else { e.Psrad(XMM0, 16); e.Psrad(XMM1, 16); }
        }
    }
    auto add = [&] {
        if (!sz) e.Paddw(XMM0, XMM1);
        else if (sz == 1) e.Paddd(XMM0, XMM1);
        else e.Paddq(XMM0, XMM1);
    };
    add();
    if (accumulate) {
        EmitLoadV128(e, XMM1, rd);
        add();
    }
    EmitStoreV128(e, rd, XMM0);
    if (!q) EmitZeroVHi64(e, rd);
}

void EmitTableLookup(X64Emitter& e, uint32_t rd, uint32_t rn, uint32_t rm,
                     uint32_t len, bool keep, bool q) {
    auto splat = [&](Xmm dst, uint32_t byte) {
        e.MovImm32(RAX, byte * 0x01010101u);
        e.MovGprToXmm(dst, RAX, false);
        e.Pshufd(dst, dst, 0);
    };
    EmitLoadV128(e, XMM1, rm);
    splat(XMM2, 0x70u);
    if (keep) {
        // Preserve only out-of-range destination bytes for TBX.
        splat(XMM0, len * 16);
        e.Pmaxub(XMM0, XMM1);
        e.Pcmpeqb(XMM0, XMM1);
        EmitLoadV128(e, XMM3, rd);
        e.Pand(XMM0, XMM3);
    }
    if (len > 1) splat(XMM5, 16);
    for (uint32_t i = 0; i < len; ++i) {
        // Wrap previous indices high. The saturating addition then maps
        // only indices in this 16-byte table to nonzero PSHUFB lanes.
        if (i) e.Psubb(XMM1, XMM5);
        const Xmm table = i || keep ? XMM3 : XMM0;
        EmitLoadV128(e, table, (rn + i) & 31u);
        e.Movdqa(XMM4, XMM1);
        e.Paddusb(XMM4, XMM2);
        e.Pshufb(table, XMM4);
        if (table != XMM0) e.Por(XMM0, table);
    }
    EmitStoreV128(e, rd, XMM0);
    if (!q) EmitZeroVHi64(e, rd);
}

} // namespace

// ----------------------------------------------------------------- A64Jit

A64Jit::~A64Jit() {
    Shutdown();
}

bool A64Jit::Init(uint8_t* fastmem_base, size_t cache_bytes, uint64_t max_code_va) {
    if (initialized_) {
        return true;
    }
    fastmem_base_ = fastmem_base;
    if (!jit_mem_.Init(cache_bytes)) {
        return false;
    }

    SetGuestCounterHz(kSwitch2CounterHz);
    leaves_.reset(new (std::nothrow) Leaf[kLeafCount]{});
    inlined_calls_.store(0, std::memory_order_relaxed);
    cntpct_base_ = __rdtsc();

    // Size the flat dispatch table to the loaded executable span (1M-entry / 4 MiB granularity,
    // +1M headroom) instead of eagerly reserving 256 MiB of PS5 Flexible Memory for every title.
    constexpr size_t kFlatTableMinEntries = 4u * 1024u * 1024u;
    size_t want_entries = kFlatTableMaxEntries;
    if (max_code_va > kFlatTableBase) {
        const uint64_t raw_entries = ((max_code_va - kFlatTableBase) + 3ull) >> 2;
        const uint64_t aligned = ((raw_entries + (1ull << 20)) & ~((1ull << 20) - 1ull));
        if (aligned <= kFlatTableMinEntries) want_entries = kFlatTableMinEntries;
        else if (aligned >= kFlatTableMaxEntries) want_entries = kFlatTableMaxEntries;
        else want_entries = static_cast<size_t>(aligned);
    }
    void* ft = mmap(nullptr, want_entries * sizeof(uint32_t), PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (ft != MAP_FAILED) {
        flat_table_ = static_cast<uint32_t*>(ft);
        flat_table_entries_ = want_entries;
        flat_table_mmapped_ = true;
    } else {
        const size_t fb = std::min(want_entries, kFlatTableFallbackEntries);
        ft = mmap(nullptr, fb * sizeof(uint32_t), PROT_READ | PROT_WRITE,
                  MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (ft != MAP_FAILED) {
            flat_table_ = static_cast<uint32_t*>(ft);
            flat_table_entries_ = fb;
            flat_table_mmapped_ = true;
        } else {
            flat_table_ = static_cast<uint32_t*>(std::calloc(fb, sizeof(uint32_t)));
            flat_table_entries_ = flat_table_ ? fb : 0u;
            flat_table_mmapped_ = false;
        }
    }
    if (flat_table_ == nullptr) {
        platform::Log("a64_jit: FAIL | flat dispatch table alloc(%zu MiB) failed (low memory?)",
                      static_cast<size_t>(kFlatTableFallbackEntries * sizeof(uint32_t) / (1024 * 1024)));
        jit_mem_.Shutdown();
        return false;
    }
    std::memset(flat_table_chunk_dirty_, 0, sizeof(flat_table_chunk_dirty_));
    // Reserve Page 0 (4 KiB) exclusively for shared RIP-relative loop-safepoint flag
    // so code starts on Page 1+ (zero Zen 2 SMC cross-page penalty, 1-uop safepoints!).
    {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        if (pthread_mutex_init(&compile_mutex_, &mattr) != 0) pthread_mutex_init(&compile_mutex_, nullptr);
        if (pthread_mutex_init(&reclaim_mtx_, &mattr) != 0) pthread_mutex_init(&reclaim_mtx_, nullptr);
        pthread_mutexattr_destroy(&mattr);
    }
    JitSlice hdr = jit_mem_.Reserve(4096);
    if (hdr.rw != nullptr && hdr.rx != nullptr) {
        std::memset(hdr.rw, 0, 64);
        jit_mem_.Commit(hdr, 4096);
        preempt_mask_rw_ = reinterpret_cast<std::atomic<uint32_t>*>(hdr.rw);
        preempt_mask_rx_ = hdr.rx;
    }
    EmitTrampoline();
    EmitFastSvcStub();
    EmitDirtyStubs();
    EmitReadWatchStub();
    trampoline_end_offset_ = jit_mem_.UsedBytes();
    flat_table_hi_ = 0;
    for (auto& slot : core_active_) {
        slot.active.store(0u, std::memory_order_relaxed);
    }
    reclaim_requested_.store(false, std::memory_order_relaxed);
    jit_epoch_.store(0u, std::memory_order_relaxed);
    init_ns_ = platform::NowNs();
    last_reclaim_ns_ = 0;
    quiet_sample_ns_ = init_ns_;
    quiet_sample_compiles_ = 0;
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    tier2_promotions_.store(0u, std::memory_order_relaxed);
    initialized_ = true;
    platform::Log("a64_jit: init OK (6-reg pinned + CMP/B.cond fusion + %zuM flat zero-collision dispatch) | trampoline=%p",
                  flat_table_entries_ >> 20, reinterpret_cast<void*>(trampoline_));
    return true;
}

void A64Jit::Shutdown() {
    StopWarmup();
    plan_.reset();
    plan_path_.clear();
    pending_patches_.clear();
    shared_exits_ = {};
    leaves_.reset();
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    jit_mem_.Shutdown();
    if (flat_table_) {
        if (flat_table_mmapped_) {
            munmap(flat_table_, flat_table_entries_ * sizeof(uint32_t));
        } else {
            std::free(flat_table_);
        }
    }
    flat_table_ = nullptr;
    flat_table_entries_ = 0;
    flat_table_mmapped_ = false;
    preempt_mask_rw_ = nullptr;
    preempt_mask_rx_ = nullptr;
    trampoline_ = nullptr;
    fast_svc_stub_ = nullptr;
    read_watch_stub_ = nullptr;
    fast_svc_fn_.store(nullptr, std::memory_order_release);
    fast_svc_user_ = nullptr;
    initialized_ = false;
}

void A64Jit::InitState(CpuState& state, uint32_t core_id, uint64_t entry_pc, uint64_t sp) const {
    state = CpuState{};
    for (uint32_t i = 0; i < 16u; ++i) {
        state.rsb_guest[i] = ~0ull;
    }
    for (uint32_t i = 0; i < CpuState::kIcacheEntries; ++i) {
        state.icache[i] = {~0ull, 0ull};
    }
    state.pc = entry_pc;
    state.sp = sp;
    state.core_id = core_id;
    state.fastmem_base = fastmem_base_;
    state.dirty_pages = dirty_pages_;
    state.dirty_pages_ptr = reinterpret_cast<uint8_t* const*>(dirty_pages_ptr_);
    state.read_watch_table = read_watch_table_;
    state.read_watch_fn = read_watch_fn_;
    state.read_watch_ctx = read_watch_ctx_;
    state.cntpct_mul = cntpct_mul_;
    state.cntpct_base = cntpct_base_;
    state.preempt_ptr = reinterpret_cast<const volatile uint32_t*>(&g_zero_preempt);
    state.jit_epoch = jit_epoch_.load(std::memory_order_acquire);
}

void A64Jit::SetGuestCounterHz(uint64_t hz) {
    guest_counter_hz_ = (hz != 0) ? hz : kSwitch2CounterHz;
    const uint64_t tsc_freq = sceKernelGetTscFrequency();
    cntpct_mul_ = tsc_freq != 0
                      ? static_cast<uint64_t>(
                            (static_cast<unsigned __int128>(guest_counter_hz_) << 32) / tsc_freq)
                      : (1ull << 32);
}

// Keep the timestamp between the two offset loads, as in EmitGuestTick.
// A resumed renderer publishes the new offset before lifting the ceiling.
uint64_t CompileClock::Read() const {
    for (;;) {
        const auto offset = excluded.load(std::memory_order_acquire);
        _mm_lfence();
        const uint64_t now = __rdtsc();
        _mm_lfence();
        const auto limit = ceiling.load(std::memory_order_acquire);
        if (excluded.load(std::memory_order_acquire) == offset)
            return std::min(now - offset, limit);
    }
}

CompileClock::Wait::Wait(CompileClock* clock) : clock_(clock) {
    if (clock_) clock_->ceiling.store(clock_->Read() + clock_->grace_cycles, std::memory_order_release);
}

CompileClock::Wait::~Wait() {
    if (!clock_) return;
    const auto limit = clock_->ceiling.load(std::memory_order_relaxed);
    const uint64_t now = __rdtsc();
    const auto offset = clock_->excluded.load(std::memory_order_relaxed);
    if (now - offset > limit) clock_->excluded.store(now - limit, std::memory_order_release);
    clock_->ceiling.store(UINT64_MAX, std::memory_order_release);
}

uint64_t A64Jit::CurrentGuestTick() const {
    const uint64_t dt = (compile_clock_ ? compile_clock_->Read() : __rdtsc()) - cntpct_base_;
    return static_cast<uint64_t>((static_cast<unsigned __int128>(dt) * cntpct_mul_) >> 32);
}

static void EmitGuestTick(X64Emitter& e, const CompileClock* clock, uint32_t rt) {
    if (clock) e.MovImm64(R8, reinterpret_cast<uintptr_t>(clock));
    const auto retry = e.Size();
    if (clock) {
        e.Load64(R10, R8, offsetof(CompileClock, excluded));
        e.Lfence();
    }
    e.Rdtsc();
    if (clock) e.Lfence();
    e.ShlImm(RDX, 32, true);
    e.Or(RAX, RDX, true);
    if (clock) {
        e.Load64(RCX, R8, offsetof(CompileClock, ceiling));
        e.CmpMem64(R10, R8, offsetof(CompileClock, excluded));
        e.PatchRel8(e.JccRel8Placeholder(CC_NE), retry);
        e.Sub(RAX, R10, true);
        e.Cmp(RAX, RCX, true);
        e.Cmovcc(CC_A, RAX, RCX, true);
    }
    e.Load64(RCX, R14, kOffCntBase);
    e.Sub(RAX, RCX, true);
    e.Load64(RCX, R14, kOffCntMul);
    e.MulRax(RCX, true);
    e.ShrImm(RAX, 32, true);
    e.ShlImm(RDX, 32, true);
    e.Or(RAX, RDX, true);
    StoreGuestReg(e, rt, RAX, true);
}

void A64Jit::EmitTrampoline() {
    // SysV ABI: rdi = CpuState*, rsi = rx_code
    JitSlice slice = jit_mem_.Reserve(512);
    X64Emitter e(slice.rw, slice.capacity);

    e.Push(RBX);
    e.Push(RBP);
    e.Push(R12);
    e.Push(R13);
    e.Push(R14);
    e.Push(R15);
    e.SubImm32(RSP, 8, true);

    e.Lea(R14, RDI, kJitStateBias, true);
    e.Mov(R10, RSI, true);
    e.Load64(R15, R14, kOffFastmem);

    // Load 8 pinned guest registers once on JIT entry
    e.Load64(RBX, R14, kOffX(0));
    e.Load64(RBP, R14, kOffX(1));
    e.Load64(R12, R14, kOffX(2));
    e.Load64(R13, R14, kOffX(3));
    e.Load64(R11, R14, kOffX(8));
    e.Load64(RSI, R14, kOffSp);
    e.Load64(RDI, R14, kOffX(29));
    EmitReloadPinnedV(e);

    // Save post-CallReg RSP and HW-RSB depth limit so BL/BLR/RET use Zen 2's hardware RAS
    // and any exit (SVC/SliceDone/UncompiledBranch) unwinds all nested frames in 1 instruction.
    e.Mov(RAX, RSP, true);
    e.SubImm32(RAX, 8, true);
    e.Store64(R14, kOffTrampolineRsp, RAX);
    e.SubImm32(RAX, kHwRsbMaxBytes, true);
    e.Store64(R14, kOffRspLimit, RAX);

    // Inline fast-dispatch loop: stays inside JIT across B/BL/RET/BR/BLR without spilling pinned regs!
    const size_t loop_off = e.Size();
    e.CallReg(R10);

    e.Load32(RAX, R14, kOffHalt);
    e.CmpImm32(RAX, static_cast<int32_t>(HaltReason::UncompiledBranch), false);
    const size_t j_exit1 = e.JccRel32Placeholder(CC_NE);

    e.Load64(RAX, R14, kOffPc);
    e.SubImm32(RAX, static_cast<int32_t>(kFlatTableBase), true);
    e.ShrImm(RAX, 2, true);
    e.CmpImm32(RAX, static_cast<int32_t>(flat_table_entries_), true);
    const size_t j_exit2 = e.JccRel32Placeholder(CC_AE);

    e.ShlImm(RAX, 2, true);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(flat_table_));
    e.LoadIndexed32(R10, RDX, RAX, 0);
    e.Test(R10, R10, false);
    const size_t j_exit3 = e.JccRel32Placeholder(CC_E);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(jit_mem_.RxBase()));
    e.Add(R10, RDX, true);
    e.JmpRel32To(loop_off);

    const size_t exit_off = e.Size();
    e.PatchRel32(j_exit1, exit_off);
    e.PatchRel32(j_exit2, exit_off);
    e.PatchRel32(j_exit3, exit_off);

    // Store 8 pinned guest registers back on JIT exit
    e.Store64(R14, kOffX(0), RBX);
    e.Store64(R14, kOffX(1), RBP);
    e.Store64(R14, kOffX(2), R12);
    e.Store64(R14, kOffX(3), R13);
    e.Store64(R14, kOffX(8), R11);
    e.Store64(R14, kOffSp, RSI);
    e.Store64(R14, kOffX(29), RDI);
    EmitFlushPinnedV(e);

    e.AddImm32(RSP, 8, true);
    e.Pop(R15);
    e.Pop(R14);
    e.Pop(R13);
    e.Pop(R12);
    e.Pop(RBP);
    e.Pop(RBX);
    e.Ret();

    jit_mem_.Commit(slice, e.Size());
    trampoline_ = reinterpret_cast<TrampolineFn>(slice.rx);
}

namespace {
inline bool IsFastStubSvc(uint32_t svc_num) {
    constexpr uint64_t kMask =
        (1ull << 0x0bu) | // SleepThread (yield when ns<=0 && !waiters && !preempt)
        (1ull << 0x0cu) | // GetThreadPriority
        (1ull << 0x0eu) | // GetThreadCoreMask
        (1ull << 0x11u) | // SignalEvent
        (1ull << 0x12u) | // ClearEvent
        (1ull << 0x17u) | // ResetSignal
        (1ull << 0x18u) | // WaitSynchronization (ready or timeout==0)
        (1ull << 0x19u) | // CancelSynchronization
        (1ull << 0x1au) | // ArbitrateLock (uncontended / short spin)
        (1ull << 0x1bu) | // ArbitrateUnlock
        (1ull << 0x1du) | // SignalProcessWideKey
        (1ull << 0x25u) | // GetThreadId
        (1ull << 0x29u) | // GetInfo
        (1ull << 0x34u) | // WaitForAddress (non-blocking / short spin)
        (1ull << 0x35u) | // SignalToAddress
        (1ull << 0x36u);  // SynchronizePreemptionState (when !waiters && !preempt)
    return svc_num < 64u && ((kMask >> svc_num) & 1ull) != 0ull;
}
} // namespace

void A64Jit::EmitFastSvcStub() {
    static_assert(sizeof(std::atomic<FastSvcFn>) == sizeof(void*), "atomic<FastSvcFn> must be 64-bit");
    // Entry from JIT CallRel32Imm: [R14 + kOffPc] == pc + 4, ECX == svc_num, RSP % 16 == 0.
    // Performs 0 stack pushes so RSP stays 16-byte aligned for SysV AMD64 CallReg(RAX), and
    // returns via RET on handled=true so all nested Zen 2 HW RAS frames remain intact.
    JitSlice slice = jit_mem_.Reserve(512);
    X64Emitter e(slice.rw, slice.capacity);

    e.Store32(R14, kOffSvc, RCX);
    ReadNzcv(e);
    e.Store32(R14, kOffNzcv, RAX);

    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&fast_svc_fn_));
    e.Load64(RAX, RAX, 0);
    e.Test(RAX, RAX, true);
    const size_t j_null = e.JccRel32Placeholder(CC_E);

    // Flush all 8 pinned GPRs (RBX..RDI + R9 inside EmitFlushPinnedV) + 10 pinned XMMs.
    e.Store64(R14, kOffX(0), RBX);
    e.Store64(R14, kOffX(1), RBP);
    e.Store64(R14, kOffX(2), R12);
    e.Store64(R14, kOffX(3), R13);
    e.Store64(R14, kOffX(8), R11);
    e.Store64(R14, kOffSp, RSI);
    e.Store64(R14, kOffX(29), RDI);
    EmitFlushPinnedV(e); // does not clobber RAX or RCX

    // SysV AMD64 call: bool fast_svc_fn(RDI=CpuState*, ESI=svc_num, RDX=user)
    EmitStateArg(e);
    e.Mov(RSI, RCX, false);
    e.MovImm64(RDX, reinterpret_cast<uint64_t>(&fast_svc_user_));
    e.Load64(RDX, RDX, 0);
    e.CallReg(RAX);
    e.Movzx8To32(R10, RAX);
    e.Load32(RAX, R14, kOffNzcv);
    WriteNzcv(e);

    // Unconditionally reload ALL pinned GPRs + XMMs BEFORE branching so slow exit's
    // trampoline flush writes intact architectural state back to CpuState.
    e.Load64(RBX, R14, kOffX(0));
    e.Load64(RBP, R14, kOffX(1));
    e.Load64(R12, R14, kOffX(2));
    e.Load64(R13, R14, kOffX(3));
    e.Load64(R11, R14, kOffX(8));
    e.Load64(RSI, R14, kOffSp);
    e.Load64(RDI, R14, kOffX(29));
    EmitReloadPinnedV(e); // does not clobber R10

    e.Test(R10, R10, false);
    const size_t j_slow = e.JccRel8Placeholder(CC_E);
    e.Ret();

    const size_t slow_off = e.Size();
    e.PatchRel32(j_null, slow_off);
    e.PatchRel8(j_slow, slow_off);
    e.StoreImm32(R14, kOffHalt, static_cast<uint32_t>(HaltReason::Svc));
    e.Load64(RSP, R14, kOffTrampolineRsp);
    e.Ret();

    jit_mem_.Commit(slice, e.Size());
    fast_svc_stub_ = slice.rx;
}

void A64Jit::EmitDirtyStubs() {
    // All regions share the exact same short-store checks. Keep these with
    // the trampoline so that even an epoch reset leaves each target valid.
    std::memset(dirty_stubs_, 0, sizeof(dirty_stubs_));
    JitSlice slice = jit_mem_.Reserve(2u * kDirtyStubLimit * 128u);
    if (!slice.rw || !slice.rx) return;
    X64Emitter e(slice.rw, slice.capacity);
    for (uint8_t mode = 1u; mode <= 2u; ++mode) {
        for (uint32_t width = 1; width <= kDirtyStubLimit; ++width) {
            while (!e.Overflowed() && (e.Size() & 15u)) e.Emit8(0x90);
            dirty_stubs_[mode - 1u][width] = slice.rx + e.Size();
            // R8 holds the first guest byte. Only R8, R10 and flags change.
            EmitMarkDirtyPage(e, mode, R8, 0, width);
            e.Ret();
        }
    }
    if (e.Overflowed()) {
        std::memset(dirty_stubs_, 0, sizeof(dirty_stubs_));
        return;
    }
    jit_mem_.Commit(slice, e.Size());
}

void A64Jit::EmitReadWatchStub() {
    // Shared cold stub invoked via CallRel32Imm when a non-stack guest load hits a 1 KiB
    // watched SSBO bloom entry. Entry: R8 = exact 64-bit guest cpu_va, RSP % 16 == 0 or 8
    // (odd HW-RSB BL nesting depth shifts RSP by 8 bytes, so align dynamically via RBP).
    // Preserves all live guest GPRs (RBX, RBP, R12..R15 callee-saved; RCX, RDX, RSI, RDI,
    // R11, RAX pushed; R9 + XMM6..XMM15 flushed to CpuState). Clobbers only R8, R10, EFLAGS.
    read_watch_stub_ = nullptr;
    JitSlice slice = jit_mem_.Reserve(512);
    if (!slice.rw || !slice.rx) return;
    X64Emitter e(slice.rw, slice.capacity);

    e.Push(RBP);
    e.Mov(RBP, RSP, true);
    e.AndImm32(RSP, -16, true);
    e.Push(RCX);
    e.Push(RDX);
    e.Push(RSI);
    e.Push(RDI);
    e.Push(R11);
    e.Push(RAX);
    EmitFlushPinnedV(e);

    e.Load64(RAX, R14, kOffReadWatchFn);
    e.Test(RAX, RAX, true);
    const size_t j_null = e.JccRel8Placeholder(CC_E);
    e.Mov(RDI, R8, true);
    e.Load64(RSI, R14, kOffReadWatchCtx);
    e.CallReg(RAX);
    e.PatchRel8(j_null, e.Size());

    EmitReloadPinnedV(e);
    e.Pop(RAX);
    e.Pop(R11);
    e.Pop(RDI);
    e.Pop(RSI);
    e.Pop(RDX);
    e.Pop(RCX);
    e.Mov(RSP, RBP, true);
    e.Pop(RBP);
    e.Ret();

    if (e.Overflowed()) return;
    jit_mem_.Commit(slice, e.Size());
    read_watch_stub_ = slice.rx;
}

bool A64Jit::StartTranslationPlan(const TranslationPlan::Text* text, size_t n, const char* path) {
    if (!initialized_ || !flat_table_ || !path || !*path || plan_ || !HOT_PARAM(jit_warm_plan))
        return false;
    auto plan = std::unique_ptr<TranslationPlan>(new (std::nothrow) TranslationPlan);
    if (!plan || !plan->Init(fastmem_base_, kFlatTableBase, kFlatTableMaxEntries * 4ull, text, n))
        return false;
    plan_path_ = path;
    plan_epoch_ = JitEpoch();
    plan_ = std::move(plan);
    if (!plan_->Load(path)) return true;
    warm_stop_.store(false, std::memory_order_release);
    warming_.store(true, std::memory_order_release);
    warm_started_ = pthread_create(&warm_thread_, nullptr, [](void* ctx) -> void* {
        auto* jit = static_cast<A64Jit*>(ctx);
        jit->WarmStaticRegions();
        jit->warming_.store(false, std::memory_order_release);
        return nullptr;
    }, this) == 0;
    if (!warm_started_) warming_.store(false, std::memory_order_release);
    return true;
}

void A64Jit::StopWarmup() {
    if (!warm_started_) return;
    warm_stop_.store(true, std::memory_order_release);
    pthread_join(warm_thread_, nullptr);
    warm_started_ = false;
}

bool A64Jit::SaveTranslationPlan() const {
    return plan_ && !warm_started_ && JitEpoch() == plan_epoch_ && plan_->Save(plan_path_.c_str());
}

void A64Jit::WarmStaticRegions() {
#ifndef MARIACHII_HOST_BUILD
    (void)scePthreadSetaffinity(pthread_self(), sched::kBgAcoCpuMasks[0]);
    (void)scePthreadSetprio(pthread_self(), sched::kPrioBgAco + 5);
#endif
    // No second publisher. Take the normal compilation lock for one translation
    // at a time, yield to all cold requests and stop at any invalidation.
    const size_t limit = std::min<size_t>(jit_mem_.TotalBytes() / 3u, 256u << 20);
    const uint64_t begin = platform::NowNs();
    size_t cursor = 0, built = 0;
    while (cursor < plan_->Size() && !warm_stop_.load(std::memory_order_acquire) &&
           plan_epoch_ == JitEpoch() && !reclaim_requested_.load(std::memory_order_acquire)) {
        if (jit_mem_.UsedBytes() >= limit || !HOT_PARAM(jit_warm_plan)) break;
        if (!(cursor & 127u)) {
            uint64_t free = 0;
            if (platform::GetCachedDmStats(&free) && free < (2048ull << 20)) break;
            if (platform::NowNs() - begin > 45'000'000'000ull) break;
        }
        const uint64_t pc = plan_->Pc(cursor);
        if (pc < kFlatTableBase || ((pc - kFlatTableBase) >> 2) >= flat_table_entries_) {
            ++cursor;
            continue;
        }
        const size_t idx = (pc - kFlatTableBase) >> 2;
        if (compile_waiters_.load(std::memory_order_acquire) || pthread_mutex_trylock(&compile_mutex_)) {
            usleep(100);
            continue;
        }
        if (plan_epoch_ != JitEpoch() || reclaim_requested_.load(std::memory_order_acquire)) {
            pthread_mutex_unlock(&compile_mutex_);
            break;
        }
        bool ok = true;
        if (!__atomic_load_n(&flat_table_[idx], __ATOMIC_ACQUIRE)) {
            ok = CompileAndPublish(pc) != nullptr;
            if (ok) ++built;
        }
        pthread_mutex_unlock(&compile_mutex_);
        if (!ok) break;
        if (!(++cursor & 31u)) usleep(80);
    }
    platform::Log("a64_jit: warmed %zu translations, visited %zu/%zu sites in %.1f ms",
                  built, cursor, plan_->Size(), static_cast<double>(platform::NowNs() - begin) / 1e6);
}

void* A64Jit::GetOrCompile(uint64_t guest_pc) {
    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = (flat_table_ != nullptr && guest_pc >= kFlatTableBase &&
                          ((guest_pc - kFlatTableBase) >> 2) < flat_table_entries_);
    const uint64_t flat_idx = in_flat ? ((guest_pc - kFlatTableBase) >> 2) : 0ull;
    if (in_flat) {
        if (const uint32_t off = __atomic_load_n(&flat_table_[flat_idx], __ATOMIC_ACQUIRE); off != 0u) {
            return reinterpret_cast<void*>(rx_base + off);
        }
    } else if (void* existing = jit_mem_.Lookup(guest_pc)) {
        return existing;
    }

#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t queued = platform::NowNs();
#endif
    compile_waiters_.fetch_add(1, std::memory_order_release);
    pthread_mutex_lock(&compile_mutex_);
    compile_waiters_.fetch_sub(1, std::memory_order_release);
#ifndef MARIACHII_PUBLIC_BUILD
    const uint64_t acquired = platform::NowNs();
    queued_ns_.fetch_add(acquired - queued, std::memory_order_relaxed);
#endif
    if (in_flat) {
        if (const uint32_t off = __atomic_load_n(&flat_table_[flat_idx], __ATOMIC_ACQUIRE); off != 0u) {
            pthread_mutex_unlock(&compile_mutex_);
            cache_hits_.fetch_add(1, std::memory_order_relaxed);
            return reinterpret_cast<void*>(rx_base + off);
        }
    } else if (void* existing = jit_mem_.Lookup(guest_pc)) {
        pthread_mutex_unlock(&compile_mutex_);
        cache_hits_.fetch_add(1, std::memory_order_relaxed);
        return existing;
    }
    void* compiled = CompileAndPublish(guest_pc);
#ifndef MARIACHII_PUBLIC_BUILD
    cold_ns_.fetch_add(platform::NowNs() - acquired, std::memory_order_relaxed);
    cold_blocks_.fetch_add(1, std::memory_order_relaxed);
#endif
    pthread_mutex_unlock(&compile_mutex_);
    return compiled;
}

void* A64Jit::CompileAndPublish(uint64_t guest_pc) {
    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = flat_table_ && guest_pc >= kFlatTableBase &&
                         ((guest_pc - kFlatTableBase) >> 2) < flat_table_entries_;
    const uint64_t flat_idx = in_flat ? ((guest_pc - kFlatTableBase) >> 2) : 0;
    void* compiled = CompileRegion(guest_pc);
    if (compiled != nullptr) {
        bool published_flat = false;
        if (in_flat) {
            const uintptr_t comp_addr = reinterpret_cast<uintptr_t>(compiled);
            const uintptr_t rel_off = (comp_addr > rx_base) ? (comp_addr - rx_base) : 0u;
            if (rel_off > 0u && rel_off <= UINT32_MAX) {
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&flat_table_[flat_idx], static_cast<uint32_t>(rel_off), __ATOMIC_RELEASE);
                if (flat_idx + 1u > flat_table_hi_) flat_table_hi_ = static_cast<size_t>(flat_idx + 1u);
                const size_t cidx = static_cast<size_t>(flat_idx >> kFlatChunkShift);
                if (cidx < kFlatChunkCount) flat_table_chunk_dirty_[cidx] = 1u;
                jit_mem_.NotePublishedBlock();
                published_flat = true;
                auto pit = pending_patches_.find(static_cast<uint32_t>(flat_idx));
                if (pit != pending_patches_.end()) {
                    auto apply_patch = [&](const PendingBranchPatch& ps) {
                        const int64_t rel = reinterpret_cast<intptr_t>(compiled) -
                                            (reinterpret_cast<intptr_t>(ps.rx_jmp) + 5);
                        if (rel >= INT32_MIN && rel <= INT32_MAX) {
                            __atomic_store_n(reinterpret_cast<int32_t*>(ps.rw_jmp + 1),
                                             static_cast<int32_t>(rel), __ATOMIC_RELEASE);
                            ++patches_applied_;
                        }
                    };
                    for (uint8_t i = 0; i < pit->second.inline_cnt; ++i) {
                        apply_patch(pit->second.inline_p[i]);
                    }
                    if (pit->second.extra) {
                        for (const auto& ps : *pit->second.extra) apply_patch(ps);
                    }
                    pending_patches_.erase(pit);
                }
            }
        }
        if (!published_flat) {
            jit_mem_.Publish(guest_pc, compiled);
        }
        if (plan_ && plan_epoch_ == JitEpoch()) plan_->Note(guest_pc);
        compiles_.fetch_add(1, std::memory_order_relaxed);
    }
    return compiled;
}

void* A64Jit::MaybePromoteTier2(uint64_t guest_pc, uint32_t core_id) {
    HotPcEntry& he = hot_pcs_[((guest_pc >> 2) * 2654435761u) & (kHotPcTableSize - 1u)];
    const uint64_t cur_pc = __atomic_load_n(&he.pc, __ATOMIC_RELAXED);
    uint32_t hits = 1u;
    uint8_t promoted = 0u;
    if (cur_pc != guest_pc) {
        __atomic_store_n(&he.pc, guest_pc, __ATOMIC_RELAXED);
        __atomic_store_n(&he.hits, 1u, __ATOMIC_RELAXED);
        __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
    } else {
        hits = __atomic_load_n(&he.hits, __ATOMIC_RELAXED);
        if (hits < UINT32_MAX) {
            ++hits;
            __atomic_store_n(&he.hits, hits, __ATOMIC_RELAXED);
        }
        promoted = __atomic_load_n(&he.promoted, __ATOMIC_ACQUIRE);
    }
    if (promoted != 0u) {
        return nullptr;
    }

    bool promote = (HOT_PARAM(jit_tier2_enable) != 0u) && (hits >= HOT_PARAM(jit_tier2_threshold));
    if (MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit)) {
        bool hot_ok = false;
        bool hot_prom = false;
        (void)core_id;
        MARIACHII_HOT_CALL_GUARDED(
            hot::HotSlot::JitTier2Emit, hot::HotJitOps,
            static_cast<uint32_t>(hot::HotReaderId::GuestCore0) + (core_id % 6u),
            should_promote_tier2, hot_ok, hot_prom, guest_pc, hits, 32u);
        if (hot_ok) {
            promote = hot_prom;
        }
    }
    if (!promote) {
        return nullptr;
    }

    uint8_t expected = 0u;
    if (!__atomic_compare_exchange_n(&he.promoted, &expected, 1u, false,
                                     __ATOMIC_ACQ_REL, __ATOMIC_RELAXED)) {
        return nullptr;
    }

    const uintptr_t rx_base = reinterpret_cast<uintptr_t>(jit_mem_.RxBase());
    const bool in_flat = (flat_table_ != nullptr && guest_pc >= kFlatTableBase &&
                          ((guest_pc - kFlatTableBase) >> 2) < flat_table_entries_);
    const uint64_t flat_idx = in_flat ? ((guest_pc - kFlatTableBase) >> 2) : 0ull;

    pthread_mutex_lock(&compile_mutex_);
    void* compiled = CompileRegion(guest_pc, /*bytes_per_insn=*/512);
    if (compiled != nullptr) {
        bool published_flat = false;
        if (in_flat) {
            const uintptr_t comp_addr = reinterpret_cast<uintptr_t>(compiled);
            const uintptr_t rel_off = (comp_addr > rx_base) ? (comp_addr - rx_base) : 0u;
            if (rel_off > 0u && rel_off <= UINT32_MAX) {
                std::atomic_thread_fence(std::memory_order_release);
                __atomic_store_n(&flat_table_[flat_idx], static_cast<uint32_t>(rel_off), __ATOMIC_RELEASE);
                if (flat_idx + 1u > flat_table_hi_) flat_table_hi_ = static_cast<size_t>(flat_idx + 1u);
                const size_t cidx = static_cast<size_t>(flat_idx >> kFlatChunkShift);
                if (cidx < kFlatChunkCount) flat_table_chunk_dirty_[cidx] = 1u;
                jit_mem_.NotePublishedBlock();
                published_flat = true;
                auto pit = pending_patches_.find(static_cast<uint32_t>(flat_idx));
                if (pit != pending_patches_.end()) {
                    auto apply_patch = [&](const PendingBranchPatch& ps) {
                        const int64_t rel = reinterpret_cast<intptr_t>(compiled) -
                                            (reinterpret_cast<intptr_t>(ps.rx_jmp) + 5);
                        if (rel >= INT32_MIN && rel <= INT32_MAX) {
                            __atomic_store_n(reinterpret_cast<int32_t*>(ps.rw_jmp + 1),
                                             static_cast<int32_t>(rel), __ATOMIC_RELEASE);
                            ++patches_applied_;
                        }
                    };
                    for (uint8_t i = 0; i < pit->second.inline_cnt; ++i) {
                        apply_patch(pit->second.inline_p[i]);
                    }
                    if (pit->second.extra) {
                        for (const auto& ps : *pit->second.extra) apply_patch(ps);
                    }
                    pending_patches_.erase(pit);
                }
            }
        }
        if (!published_flat) {
            jit_mem_.Publish(guest_pc, compiled);
        }
        compiles_.fetch_add(1, std::memory_order_relaxed);
        tier2_promotions_.fetch_add(1, std::memory_order_relaxed);
        hot::GlobalHotConfig().RecordJitTier2Promotion();
    } else {
        __atomic_store_n(&he.promoted, 0u, __ATOMIC_RELEASE);
    }
    pthread_mutex_unlock(&compile_mutex_);
    return compiled;
}

HaltReason A64Jit::RunUntilHalt(CpuState& state) {
#ifndef MARIACHII_PUBLIC_BUILD
    uint64_t prev_block_pc = 0ull;
    uint64_t recent_pcs[4]{};
    uint32_t recent_idx = 0u;
#endif
    uint64_t reclaim_retry_pc = ~0ull;
    for (;;) {
        if (state.pc == 0 || (state.pc & 3ull) != 0 || state.pc < 0x08000000ull || state.pc >= 0x100000000ull) {
#ifndef MARIACHII_PUBLIC_BUILD
            constexpr uint64_t kGuestCodeStart = 0x08000000ull;
            constexpr uint64_t kGuestCodeEnd = 0x100000000ull;
            const uint64_t pc_rol8 = (state.pc << 8u) | (state.pc >> 56u);
            auto can_read_guest = [this](uint64_t gva, size_t len, uint64_t limit) -> bool {
                if (fastmem_base_ == nullptr || len == 0u || gva >= limit || len > limit - gva) {
                    return false;
                }
                uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
                const uintptr_t end_req = cur + len;
                if (end_req < cur) return false;
                while (cur < end_req) {
                    void* seg_start = nullptr;
                    void* seg_end = nullptr;
                    uint32_t prot = 0;
                    if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0 ||
                        (prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
                        return false;
                    }
                    const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                    if (se <= cur) return false;
                    cur = se;
                }
                return true;
            };
            auto dump_insns = [&](const char* label, uint64_t center) {
                if (center < kGuestCodeStart || center >= kGuestCodeEnd || (center & 3ull) != 0ull) {
                    platform::Log("a64_jit: %s insns @0x%llx: <out-of-range/unaligned>",
                                  label, static_cast<unsigned long long>(center));
                    return;
                }
                // Dump 16 instruction words spanning [center - 32, center + 28] safely word-by-word.
                char buf_lo[128]{};
                char buf_hi[128]{};
                int pos_lo = 0;
                int pos_hi = 0;
                for (uint32_t k = 0; k < 16u; ++k) {
                    const uint64_t back = (k < 8u) ? static_cast<uint64_t>(8u - k) * 4ull : 0ull;
                    const uint64_t fwd = (k >= 8u) ? static_cast<uint64_t>(k - 8u) * 4ull : 0ull;
                    const bool valid_addr = (k < 8u) ? (center >= back) : (center <= UINT64_MAX - fwd);
                    const uint64_t waddr = (k < 8u) ? (center - back) : (center + fwd);
                    char* dst = (k < 8u) ? buf_lo : buf_hi;
                    int& pos = (k < 8u) ? pos_lo : pos_hi;
                    const size_t rem = (k < 8u) ? (sizeof(buf_lo) - static_cast<size_t>(pos))
                                                : (sizeof(buf_hi) - static_cast<size_t>(pos));
                    if (rem == 0u) continue;
                    int n = 0;
                    if (valid_addr && waddr >= kGuestCodeStart && can_read_guest(waddr, 4u, kGuestCodeEnd)) {
                        uint32_t word = 0u;
                        std::memcpy(&word, fastmem_base_ + waddr, sizeof(word));
                        n = std::snprintf(dst + pos, rem, "%s%08x", (pos > 0) ? " " : "", word);
                    } else {
                        n = std::snprintf(dst + pos, rem, "%s????????", (pos > 0) ? " " : "");
                    }
                    if (n > 0) pos += (static_cast<size_t>(n) < rem) ? n : static_cast<int>(rem - 1u);
                }
                platform::Log("a64_jit: %s@0x%llx [-32..-4]:  %s",
                              label, static_cast<unsigned long long>(center), buf_lo);
                platform::Log("a64_jit: %s@0x%llx [+0..+28]:  %s",
                              label, static_cast<unsigned long long>(center), buf_hi);
            };
            platform::Log("a64_jit: BAD PC=0x%llx (rol8=0x%llx) prev_block_pc=0x%llx lr=0x%llx sp=0x%llx fp=0x%llx core=%u",
                          static_cast<unsigned long long>(state.pc),
                          static_cast<unsigned long long>(pc_rol8),
                          static_cast<unsigned long long>(prev_block_pc),
                          static_cast<unsigned long long>(state.x[30]),
                          static_cast<unsigned long long>(state.sp),
                          static_cast<unsigned long long>(state.x[29]), state.core_id);
            platform::Log("a64_jit: recent_pcs[old..new]: 0x%llx -> 0x%llx -> 0x%llx -> 0x%llx (entries=%u)",
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 0u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 1u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 2u) & 3u]),
                          static_cast<unsigned long long>(recent_pcs[(recent_idx + 3u) & 3u]),
                          recent_idx);
            platform::Log("a64_jit: x0..x5:   %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[0]),
                          static_cast<unsigned long long>(state.x[1]),
                          static_cast<unsigned long long>(state.x[2]),
                          static_cast<unsigned long long>(state.x[3]),
                          static_cast<unsigned long long>(state.x[4]),
                          static_cast<unsigned long long>(state.x[5]));
            platform::Log("a64_jit: x6..x11:  %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[6]),
                          static_cast<unsigned long long>(state.x[7]),
                          static_cast<unsigned long long>(state.x[8]),
                          static_cast<unsigned long long>(state.x[9]),
                          static_cast<unsigned long long>(state.x[10]),
                          static_cast<unsigned long long>(state.x[11]));
            platform::Log("a64_jit: x12..x17: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[12]),
                          static_cast<unsigned long long>(state.x[13]),
                          static_cast<unsigned long long>(state.x[14]),
                          static_cast<unsigned long long>(state.x[15]),
                          static_cast<unsigned long long>(state.x[16]),
                          static_cast<unsigned long long>(state.x[17]));
            platform::Log("a64_jit: x19..x24: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[19]),
                          static_cast<unsigned long long>(state.x[20]),
                          static_cast<unsigned long long>(state.x[21]),
                          static_cast<unsigned long long>(state.x[22]),
                          static_cast<unsigned long long>(state.x[23]),
                          static_cast<unsigned long long>(state.x[24]));
            platform::Log("a64_jit: x25..x30: %016llx %016llx %016llx %016llx %016llx %016llx",
                          static_cast<unsigned long long>(state.x[25]),
                          static_cast<unsigned long long>(state.x[26]),
                          static_cast<unsigned long long>(state.x[27]),
                          static_cast<unsigned long long>(state.x[28]),
                          static_cast<unsigned long long>(state.x[29]),
                          static_cast<unsigned long long>(state.x[30]));
            const uint32_t ridx = state.rsb_idx;
            platform::Log("a64_jit: rsb[top..top-7] (idx=%u): %llx %llx %llx %llx | %llx %llx %llx %llx",
                          ridx,
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 1u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 2u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 3u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 4u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 5u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 6u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 7u) & 15u]),
                          static_cast<unsigned long long>(state.rsb_guest[(ridx - 8u) & 15u]));
            dump_insns("prev_block", prev_block_pc);
            if (state.x[30] != prev_block_pc) {
                dump_insns("lr", state.x[30]);
            }
            uint64_t fp = state.x[29];
            for (int f = 0; f < 16 && fp >= 0x10000000ull && fp < 0x2000000000ull && (fp & 7ull) == 0; ++f) {
                if (!can_read_guest(fp, 16u, 0x2000000000ull)) {
                    break;
                }
                uint64_t next_fp = 0, next_lr = 0;
                std::memcpy(&next_fp, fastmem_base_ + fp, 8);
                std::memcpy(&next_lr, fastmem_base_ + fp + 8, 8);
                platform::Log("a64_jit:   bt[%d] lr=0x%llx fp=0x%llx",
                              f, static_cast<unsigned long long>(next_lr), static_cast<unsigned long long>(next_fp));
                if (next_fp <= fp || next_fp - fp > 0x100000ull) break;
                fp = next_fp;
            }
#endif
            state.halt_reason = static_cast<uint32_t>(state.pc == 0 ? HaltReason::Return : HaltReason::InvalidInsn);
            return static_cast<HaltReason>(state.halt_reason);
        }
        while (reclaim_requested_.load(std::memory_order_acquire)) {
            usleep(200);
        }
        auto& active_slot = core_active_[state.core_id & 7u].active;
        active_slot.fetch_add(1u, std::memory_order_seq_cst);
        if (reclaim_requested_.load(std::memory_order_seq_cst)) {
            active_slot.fetch_sub(1u, std::memory_order_acq_rel);
            continue;
        }
        const uint32_t cur_epoch = jit_epoch_.load(std::memory_order_acquire);
        if (state.jit_epoch != cur_epoch) {
            for (uint32_t i = 0; i < 16u; ++i) state.rsb_guest[i] = ~0ull;
            for (uint32_t i = 0; i < CpuState::kIcacheEntries; ++i) state.icache[i] = {~0ull, 0ull};
            state.jit_epoch = cur_epoch;
        }
        void* code = nullptr;
        if (HOT_PARAM(jit_tier2_enable) != 0u || MARIACHII_HOT_HAS_ACTIVE(hot::HotSlot::JitTier2Emit)) {
            code = MaybePromoteTier2(state.pc, state.core_id);
        }
        if (code == nullptr) {
            code = GetOrCompile(state.pc);
        }
        if (code == nullptr) {
            active_slot.fetch_sub(1u, std::memory_order_acq_rel);
            if (jit_mem_.IsLazyVrange() && reclaim_retry_pc != state.pc) {
                reclaim_retry_pc = state.pc;
                const size_t freed = ReclaimColdCacheNow(600);
                if (freed > 0u || jit_mem_.UsedBytes() < (128ull << 20)) {
                    continue;
                }
            }
            state.halt_reason = static_cast<uint32_t>(HaltReason::InvalidInsn);
            return HaltReason::InvalidInsn;
        }
#ifndef MARIACHII_PUBLIC_BUILD
        prev_block_pc = state.pc;
        recent_pcs[recent_idx & 3u] = state.pc;
        ++recent_idx;
#endif
        state.halt_reason = static_cast<uint32_t>(HaltReason::None);
        state.jit_flags = PackJitFlags(state.nzcv);
        trampoline_(&state, code);
        state.nzcv = GuestFlags(state.jit_flags);
        active_slot.fetch_sub(1u, std::memory_order_acq_rel);
        const auto reason = static_cast<HaltReason>(state.halt_reason);
        if (reason == HaltReason::SliceDone && reclaim_requested_.load(std::memory_order_acquire)) {
            continue;
        }
        if (reason != HaltReason::UncompiledBranch) {
            if (reason == HaltReason::InvalidInsn) {
#ifdef MARIACHII_PUBLIC_BUILD
                platform::Log("a64_jit: unsupported guest instruction");
#else
                auto can_read_mapped = [this](uint64_t gva, size_t len, uint64_t limit) -> bool {
                    if (fastmem_base_ == nullptr || len == 0u || gva >= limit || len > limit - gva) {
                        return false;
                    }
                    uintptr_t cur = reinterpret_cast<uintptr_t>(fastmem_base_ + gva);
                    const uintptr_t end_req = cur + len;
                    if (end_req < cur) return false;
                    while (cur < end_req) {
                        void* seg_start = nullptr;
                        void* seg_end = nullptr;
                        uint32_t prot = 0;
                        if (sceKernelQueryMemoryProtection(reinterpret_cast<void*>(cur), &seg_start, &seg_end, &prot) != 0 ||
                            (prot & PS5_KERNEL_PROT_CPU_READ) == 0u) {
                            return false;
                        }
                        const uintptr_t se = reinterpret_cast<uintptr_t>(seg_end);
                        if (se <= cur) return false;
                        cur = se;
                    }
                    return true;
                };
                uint32_t bad_insn = 0u;
                const bool pc_mapped = ((state.pc & 3ull) == 0ull && can_read_mapped(state.pc, 4u, 0x4000000000ull));
                if (pc_mapped) {
                    std::memcpy(&bad_insn, fastmem_base_ + state.pc, sizeof(bad_insn));
                }
                auto probe_str = [&](uint64_t addr, char* out, size_t max_chars) -> size_t {
                    size_t len = 0u;
                    if (addr < 0x100000ull || addr >= 0x4000000000ull) {
                        out[0] = '\0';
                        return 0u;
                    }
                    const uint64_t max_probe = std::min<uint64_t>(max_chars, 0x4000000000ull - addr);
                    for (uint64_t i = 0u; i < max_probe; ++i) {
                        if ((i == 0u || ((addr + i) & 0xFFFull) == 0ull) &&
                            !can_read_mapped(addr + i, 1u, 0x4000000000ull)) {
                            break;
                        }
                        const unsigned char ch = static_cast<unsigned char>(fastmem_base_[addr + i]);
                        if (ch == 0u) break;
                        if (ch >= 0x20u && ch <= 0x7Eu) {
                            out[len++] = (ch == '"') ? '\'' : static_cast<char>(ch);
                        } else if (ch == '\n' || ch == '\r' || ch == '\t') {
                            out[len++] = ' ';
                        } else {
                            if (i == 0u) len = 0u;
                            break;
                        }
                    }
                    out[len] = '\0';
                    return len;
                };
                char x0_str[97]{};
                char x1_str[97]{};
                const uint64_t x0 = state.x[0];
                const uint64_t x1 = state.x[1];
                const size_t x0_len = probe_str(x0, x0_str, 96u);
                const size_t x1_len = probe_str(x1, x1_str, 96u);
                const bool x0_mapped = (x0 >= 0x100000ull && x0 <= 0x4000000000ull - 32ull &&
                                        can_read_mapped(x0, 32u, 0x4000000000ull));
                char x0_hex[96]{};
                if (x0_mapped) {
                    static constexpr char kHex[] = "0123456789abcdef";
                    size_t p = 0u;
                    for (uint32_t i = 0u; i < 32u && p + 3u < sizeof(x0_hex); ++i) {
                        const uint8_t b = static_cast<uint8_t>(fastmem_base_[x0 + i]);
                        x0_hex[p++] = kHex[b >> 4];
                        x0_hex[p++] = kHex[b & 0xFu];
                        if ((i & 3u) == 3u && i + 1u < 32u) x0_hex[p++] = ' ';
                    }
                    x0_hex[p] = '\0';
                }
                platform::Log("a64_jit: unhandled insn 0x%08x (pc_mapped=%u) at pc=0x%llx lr=0x%llx x0=0x%llx(mapped=%u) x1=0x%llx",
                              bad_insn, pc_mapped ? 1u : 0u,
                              static_cast<unsigned long long>(state.pc),
                              static_cast<unsigned long long>(state.x[30]),
                              static_cast<unsigned long long>(x0), x0_mapped ? 1u : 0u,
                              static_cast<unsigned long long>(x1));
                if (x0_mapped) {
                    platform::Log("a64_jit:   x0[0..31]: %s", x0_hex);
                }
                if (x0_len >= 2u) {
                    platform::Log("a64_jit:   x0_str=\"%s\"", x0_str);
                }
                if (x1_len >= 2u) {
                    platform::Log("a64_jit:   x1_str=\"%s\"", x1_str);
                }
                // For UDF #imm16 traps (e.g. runtime assertions), dump up to 96 printable ASCII chars
                // and 16 hex bytes at x0 even when fewer than 32 bytes are mapped or byte 0 is non-ASCII.
                if (pc_mapped && (bad_insn & 0xffff0000u) == 0u &&
                    x0 >= 0x100000ull && x0 < 0x4000000000ull &&
                    can_read_mapped(x0, 1u, 0x4000000000ull)) {
                    const uint64_t udf_max = std::min<uint64_t>(96u, 0x4000000000ull - x0);
                    char udf_str[97]{};
                    char udf_hex[52]{};
                    static constexpr char kHex[] = "0123456789abcdef";
                    size_t hp = 0u;
                    size_t sp = 0u;
                    for (uint64_t i = 0u; i < udf_max; ++i) {
                        if (i > 0u && ((x0 + i) & 0xFFFull) == 0ull &&
                            !can_read_mapped(x0 + i, 1u, 0x4000000000ull)) {
                            break;
                        }
                        const unsigned char ch = static_cast<unsigned char>(fastmem_base_[x0 + i]);
                        if (i < 16u && hp + 3u < sizeof(udf_hex)) {
                            udf_hex[hp++] = kHex[ch >> 4];
                            udf_hex[hp++] = kHex[ch & 0xFu];
                            if ((i & 3u) == 3u && i + 1u < 16u) udf_hex[hp++] = ' ';
                        }
                        if (ch == 0u && sp > 0u) break;
                        udf_str[sp++] = (ch >= 0x20u && ch <= 0x7Eu)
                                            ? ((ch == '"') ? '\'' : static_cast<char>(ch))
                                            : '.';
                    }
                    udf_hex[hp] = '\0';
                    udf_str[sp] = '\0';
                    if (hp > 0u) {
                        platform::Log("a64_jit:   udf=0x%04x x0_hex16=%s x0_ascii=\"%s\"",
                                      bad_insn & 0xFFFFu, udf_hex, udf_str);
                    }
                }
#endif
            }
            return reason;
        }
    }
}

size_t A64Jit::ReclaimColdCacheNow(int restore_prio) {
    if (!initialized_ || preempt_mask_rw_ == nullptr || trampoline_end_offset_ == 0u) return 0u;
    pthread_mutex_lock(&reclaim_mtx_);
#ifndef MARIACHII_HOST_BUILD
    // Temporarily lift caller priority above guest cores (600) while staying below GPU (384)
    // so runnable guest threads cannot starve the clear and decommit.
    scePthreadSetprio(pthread_self(), 595);
#else
    (void)restore_prio;
#endif
    reclaim_requested_.store(true, std::memory_order_seq_cst);
    preempt_mask_rw_->fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    g_zero_preempt.fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    for (auto* p : core_preempt_ptrs_) {
        if (p != nullptr) p->fetch_or(kPreemptBitReclaim, std::memory_order_seq_cst);
    }

    const uint64_t t0 = platform::NowNs();
    bool quiesced = false;
    while (platform::NowNs() - t0 < 50'000'000ull) {
        if (!AnyJitCoreActive()) {
            quiesced = true;
            break;
        }
        usleep(50);
    }

    size_t freed = 0u;
    uint32_t new_epoch = jit_epoch_.load(std::memory_order_relaxed);
    if (quiesced) {
        pthread_mutex_lock(&compile_mutex_);
        if (!AnyJitCoreActive()) {
            if (flat_table_ != nullptr && flat_table_hi_ > 0u) {
                const size_t chunk_entries = size_t{1} << kFlatChunkShift;
                for (size_t c = 0; c < kFlatChunkCount; ++c) {
                    if (!flat_table_chunk_dirty_[c]) continue;
                    const size_t off = c << kFlatChunkShift;
                    if (off < flat_table_entries_) {
                        const size_t n = (flat_table_entries_ - off < chunk_entries)
                                             ? (flat_table_entries_ - off)
                                             : chunk_entries;
                        std::memset(flat_table_ + off, 0, n * sizeof(uint32_t));
                    }
                    flat_table_chunk_dirty_[c] = 0u;
                }
                flat_table_hi_ = 0u;
            }
            pending_patches_.clear();
            shared_exits_ = {};
            if (leaves_) std::memset(leaves_.get(), 0, kLeafCount * sizeof(Leaf));
            std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
            freed = jit_mem_.ResetAndDecommitAfterFirstChunk(trampoline_end_offset_);
            new_epoch = jit_epoch_.fetch_add(1u, std::memory_order_acq_rel) + 1u;
        }
        pthread_mutex_unlock(&compile_mutex_);
    }

    for (auto* p : core_preempt_ptrs_) {
        if (p != nullptr) p->fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    }
    g_zero_preempt.fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    preempt_mask_rw_->fetch_and(~kPreemptBitReclaim, std::memory_order_seq_cst);
    reclaim_requested_.store(false, std::memory_order_seq_cst);
#ifndef MARIACHII_HOST_BUILD
    scePthreadSetprio(pthread_self(), restore_prio);
#endif
    if (freed > 0u) {
        const uint64_t finished = platform::NowNs();
        // The monitor owns the quiet-window samples. An allocation failure can
        // also enter this function on a guest core.
        last_reclaim_ns_.store(finished, std::memory_order_release);
        platform::Log("a64_jit: reclaimed %.1f MiB cold JIT cache (epoch=%u, quiesce=%.2f ms)",
                      static_cast<double>(freed) / (1024.0 * 1024.0), new_epoch,
                      static_cast<double>(finished - t0) / 1e6);
    }
    pthread_mutex_unlock(&reclaim_mtx_);
    return freed;
}

size_t A64Jit::InvalidateCache(uint32_t scope) {
    if (!initialized_) return 0u;
    const char* scope_name = (scope == 1u) ? "tier2" : "all";
    pthread_mutex_lock(&compile_mutex_);
    std::memset(hot_pcs_, 0, sizeof(hot_pcs_));
    pthread_mutex_unlock(&compile_mutex_);
    const size_t freed = ReclaimColdCacheNow(595);
    const uint32_t epoch = jit_epoch_.load(std::memory_order_acquire);
    platform::Log("a64_jit: hot_jit_invalidate scope=%s epoch=%u freed=%.1f MiB",
                  scope_name, epoch, static_cast<double>(freed) / (1024.0 * 1024.0));
    return freed;
}

size_t A64Jit::MaybeReclaimColdCache(uint64_t dm_free_bytes, bool on_scene_transition) {
    if (!initialized_ || !jit_mem_.IsLazyVrange()) return 0u;
    const uint64_t now_ns = platform::NowNs();
    const uint64_t cur_comp = compiles_.load(std::memory_order_relaxed);
    const size_t committed = jit_mem_.CommittedBytes();
    const uint64_t last = last_reclaim_ns_.load(std::memory_order_acquire);
    uint64_t high_mib = HOT_PARAM(jit_reclaim_high_mib);
    const uint64_t low_mib = HOT_PARAM(jit_reclaim_low_mib);
    bool hot_ok = false;
    uint32_t hot_high_mib = 0u;
    MARIACHII_HOT_CALL_GUARDED(hot::HotSlot::JitTier2Emit, hot::HotJitOps,
                               hot::HotReaderId::PrefetchThread,
                               pick_reclaim_threshold_mib, hot_ok, hot_high_mib,
                               dm_free_bytes, static_cast<uint32_t>(committed >> 20));
    if (hot_ok && hot_high_mib > 0u) {
        high_mib = hot_high_mib;
    }
    const bool pressure = ShouldReclaimCode(dm_free_bytes, committed, on_scene_transition, high_mib, low_mib);
    if (on_scene_transition) {
        if (!pressure || (last && now_ns < last + 30'000'000'000ull)) return 0u;
        return ReclaimColdCacheNow();
    }
    if (!pressure || now_ns < init_ns_ + 45'000'000'000ull ||
        (last && now_ns < last + 120'000'000'000ull)) {
        quiet_sample_ns_ = now_ns;
        quiet_sample_compiles_ = cur_comp;
        return 0u;
    }
    if (now_ns < quiet_sample_ns_ + 6'000'000'000ull) return 0u;
    const uint64_t delta_comp = (cur_comp >= quiet_sample_compiles_) ? (cur_comp - quiet_sample_compiles_) : 0u;
    quiet_sample_ns_ = now_ns;
    quiet_sample_compiles_ = cur_comp;
    if (delta_comp > 240u) return 0u; // Active loading/compile burst — wait for steady gameplay.
    return ReclaimColdCacheNow();
}

JitStats A64Jit::GetStats() const {
    return {
        compiles_.load(std::memory_order_relaxed),
        cache_hits_.load(std::memory_order_relaxed),
        jit_mem_.PublishedBlocks(),
        jit_mem_.UsedBytes(),
    };
}

namespace {
// BEGIN vector-fp-minmax (tested as x86-64 against arm64 hardware results)
// XMM0 = Vn, XMM1 = Vm (4 x f32) -> XMM0 = A64 FMAX/FMIN/FMAXNM/FMINNM per lane, branch-free.
// maxps/minps return the second operand for NaN lanes and for +0 vs -0; A64 propagates the NaN and orders
// -0 below +0. Equal lanes take the AND (max) / OR (min) of the bit patterns, unordered lanes take
// Vn + Vm (the first NaN, quieted). NM forms first replace a lone NaN with the other lane's number.
// Uses XMM2-XMM5 as scratch. Known gap, as in the scalar path: signaling NaNs are treated as quiet.
inline void EmitVectorFpMinMax4S(X64Emitter& e, bool is_max, bool is_nm) {
    auto copy = [&](Xmm d, Xmm s) { e.Xorps(d, d); e.Por(d, s); };
    if (is_nm) {
        copy(XMM2, XMM0); e.Cmpps(XMM2, XMM2, 3);  // Na
        copy(XMM3, XMM1); e.Cmpps(XMM3, XMM3, 3);  // Nb
        copy(XMM4, XMM2); e.Pand(XMM4, XMM3);      // both NaN
        e.Pxor(XMM2, XMM4);                        // only Vn is NaN
        e.Pxor(XMM3, XMM4);                        // only Vm is NaN
        copy(XMM5, XMM0); e.Pxor(XMM5, XMM1);      // Vn ^ Vm
        copy(XMM4, XMM5); e.Pand(XMM4, XMM2);
        e.Pxor(XMM0, XMM4);                        // Vn := Vm where only Vn is NaN
        e.Pand(XMM5, XMM3);
        e.Pxor(XMM1, XMM5);                        // Vm := Vn where only Vm is NaN
    }
    copy(XMM2, XMM0); e.Cmpps(XMM2, XMM1, 0);      // E: ordered and equal (+0 == -0)
    copy(XMM3, XMM0);
    if (is_max) e.Maxps(XMM3, XMM1); else e.Minps(XMM3, XMM1);  // M
    copy(XMM4, XMM0);
    if (is_max) e.Pand(XMM4, XMM1); else e.Por(XMM4, XMM1);     // Z
    e.Pxor(XMM4, XMM3); e.Pand(XMM4, XMM2); e.Pxor(XMM3, XMM4); // M := Z on equal lanes
    copy(XMM2, XMM0); e.Cmpps(XMM2, XMM1, 3);      // U: unordered
    e.Addps(XMM0, XMM1);                           // Q (only kept on U lanes)
    e.Pxor(XMM0, XMM3); e.Pand(XMM0, XMM2); e.Pxor(XMM0, XMM3); // result = U ? Q : M
}
// END vector-fp-minmax
} // namespace

// ----------------------------------------------------------------- A64 Region Compiler

// Only straight-line, position-independent translations ending in RET X30
// can be spliced into a direct caller. Exclude LR writes, writeback loads,
// NZCV producers, control transfers, and instructions that can call helpers.
// ADR(P) is already lowered to the original absolute guest address.
static bool ReusableLeaf(const uint32_t* words, size_t body) {
    if (body > 8 || words[body] != 0xd65f03c0u) return false;
    for (size_t i = 0; i < body; ++i) {
        const uint32_t w = words[i];
        if ((w & 31u) == 30u) return false;
        if (w == 0xd503201fu || (w & ~31u) == 0xd53bd040u || (w & ~31u) == 0xd53bd060u ||
            (w & 0x1f000000u) == 0x10000000u || // ADR, ADRP
            (w & 0x3f800000u) == 0x11000000u || // ADD, SUB immediate
            (w & 0x3f200000u) == 0x0b000000u || // ADD, SUB shifted
            ((w & 0x1f000000u) == 0x0a000000u && (w & 0x60000000u) != 0x60000000u) ||
            (w & 0x7f800000u) == 0x52800000u || // MOVZ
            (w & 0x7f800000u) == 0x72800000u || // MOVK
            (w & 0x3fc00000u) == 0x39400000u)   // unsigned immediate LDR
            continue;
        return false;
    }
    return true;
}

void* A64Jit::CompileRegion(uint64_t entry_pc, size_t bytes_per_insn) {
    constexpr size_t kMaxInsns = TranslationPlan::kDecodeBytes / sizeof(uint32_t);
    const auto* guest_code = reinterpret_cast<const uint32_t*>(fastmem_base_ + entry_pc);

    size_t count = 0;
    size_t max_seen_fwd_target = 0;
    while (count < kMaxInsns) {
        const uint32_t insn = guest_code[count];
        // Stop before zero padding / UDF#0 between functions so we never scan across
        // inter-function padding into unrelated stubs (if it's the very first insn, keep 1).
        if (insn == 0x00000000u) {
            if (count == 0) ++count;
            break;
        }
        const size_t cur_i = count;
        ++count;
        // Track forward conditional branch targets so intra-function if/else unconditional B
        // merges compile into a single region without ever scanning past standalone tail B / NRO0 headers.
        int64_t fwd_rel = 0;
        if ((insn & 0xFF000010u) == 0x54000000u) { // B.cond
            fwd_rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
        } else if ((insn & 0x7E000000u) == 0x34000000u) { // CBZ / CBNZ
            fwd_rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
        } else if ((insn & 0x7E000000u) == 0x36000000u) { // TBZ / TBNZ
            fwd_rel = SignExtend((insn >> 5) & 0x3FFFu, 14);
        }
        if (fwd_rel > 0) {
            const size_t t = cur_i + static_cast<size_t>(fwd_rel);
            if (t < kMaxInsns && t > max_seen_fwd_target) max_seen_fwd_target = t;
        }
        if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFBFFu) == 0xD65F0BFFu) {
            if (count > max_seen_fwd_target) break; // RET / RETAA / RETAB
            continue;
        }
        if ((insn & 0xFFFFFC1Fu) == 0xD61F0000u || (insn & 0xFFFFFB1Fu) == 0xD61F081Fu ||
            (insn & 0xFFFFFB00u) == 0xD71F0800u) break; // BR / BRAAZ / BRABZ / BRAA / BRAB
        if ((insn & 0xFFE0001Fu) == 0xD4000001u) {
            const uint32_t svc_num = (insn >> 5) & 0xFFFFu;
            const bool inline_svc =
                (svc_num == 0x10u || svc_num == 0x1eu ||
                 (fast_svc_stub_ != nullptr &&
                  fast_svc_fn_.load(std::memory_order_acquire) != nullptr &&
                  IsFastStubSvc(svc_num)));
            if (!inline_svc) break;
        } else if ((insn & 0xFFE0001Fu) == 0xD4200000u) {
            break;
        }
        if ((insn & 0xFC000000u) == 0x14000000u) {
            // Only cross unconditional B when an earlier conditional branch in this function
            // already jumps past it (if/else diamond), never on standalone tail B or NRO0 headers.
            if (count > max_seen_fwd_target) break;
            const int64_t b_rel = SignExtend(insn & 0x03FFFFFFu, 26);
            if (b_rel > 0) {
                const size_t bt = cur_i + static_cast<size_t>(b_rel);
                if (bt < kMaxInsns && bt > max_seen_fwd_target) max_seen_fwd_target = bt;
            }
        }
    }

    // Reserve bytes_per_insn + 8 KiB (Commit() reclaims unused tail bytes back into write_offset_).
    JitSlice slice = jit_mem_.Reserve(count * bytes_per_insn + 8192);
    if (slice.rw == nullptr) {
        platform::Log("a64_jit: code cache full at pc=0x%llx (used=%zu)",
                      static_cast<unsigned long long>(entry_pc), jit_mem_.UsedBytes());
        return nullptr;
    }
    X64Emitter e(slice.rw, slice.capacity);
    const uint8_t track_dirty = (dirty_pages_ptr_ != nullptr) ? 2u : ((dirty_pages_ != nullptr) ? 1u : 0u);

    uint8_t is_branch_target[kMaxInsns]{};
    uint8_t is_back_target[kMaxInsns]{};
    for (size_t i = 0; i < count; ++i) {
        const uint32_t w = guest_code[i];
        int64_t rel = 0;
        bool has_rel = false;
        if ((w & 0x7C000000u) == 0x14000000u) { // B / BL
            rel = SignExtend(w & 0x03FFFFFFu, 26);
            has_rel = true;
            if ((w >> 31) != 0 && i + 1 < count) is_branch_target[i + 1] = 1; // BL return continuation
        } else if ((w & 0xFFFFFC1Fu) == 0xD63F0000u || (w & 0xFFFFFB1Fu) == 0xD63F081Fu ||
                   (w & 0xFFFFFB00u) == 0xD73F0800u) { // BLR / BLRAA* / BLRAB*
            if (i + 1 < count) is_branch_target[i + 1] = 1;
        } else if ((w & 0xFFE0001Fu) == 0xD4000001u) { // SVC
            const uint32_t s = (w >> 5) & 0xFFFFu;
            if (fast_svc_stub_ != nullptr && IsFastStubSvc(s) && i + 1 < count) {
                is_branch_target[i + 1] = 1;
            }
        } else if ((w & 0xFF000010u) == 0x54000000u) { // B.cond
            rel = SignExtend((w >> 5) & 0x7FFFFu, 19);
            has_rel = true;
        } else if ((w & 0x7E000000u) == 0x34000000u) { // CBZ / CBNZ
            rel = SignExtend((w >> 5) & 0x7FFFFu, 19);
            has_rel = true;
        } else if ((w & 0x7E000000u) == 0x36000000u) { // TBZ / TBNZ
            rel = SignExtend((w >> 5) & 0x3FFFu, 14);
            has_rel = true;
        }
        if (has_rel) {
            const int64_t tidx = static_cast<int64_t>(i) + rel;
            if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
                is_branch_target[static_cast<size_t>(tidx)] = 1;
                if (rel <= 0) is_back_target[static_cast<size_t>(tidx)] = 1;
            }
        }
    }

    // Pre-pass for dirty-page tracking:
    // 1) Skip all SP-relative stores (rn == 31u: Horizon OS thread stacks live in StackRegion and are never GPU-mapped).
    // 2) Coalesce runs of non-writeback base+disp stores to the same rn within one 4 KiB span (separated only by
    //    whitelisted straight-line non-rn-writing instructions) into ONE EmitMarkDirtyPage at the last store of the run.
    uint8_t dirty_skip[kMaxInsns]{};
    int32_t dirty_coal_disp[kMaxInsns]{};
    uint32_t dirty_coal_span[kMaxInsns]{};
    if (track_dirty) {
        auto decode_pure_store = [](uint32_t w, uint32_t* out_rn, int32_t* out_disp, uint32_t* out_span) -> bool {
            // STP non-writeback (mode == 0 or 2, is_load == 0)
            if ((w & 0x3A400000u) == 0x28000000u) {
                const uint32_t mode = (w >> 23) & 3u;
                if (mode != 0u && mode != 2u) return false;
                const uint32_t opc = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const int32_t imm7 = static_cast<int32_t>(SignExtend((w >> 15) & 0x7Fu, 7));
                if (!is_vec) {
                    if (opc != 0u && opc != 2u) return false;
                    const int32_t elem = (opc == 2u) ? 8 : 4;
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = imm7 * elem;
                    *out_span = static_cast<uint32_t>(elem * 2);
                    return true;
                }
                if (opc <= 2u) {
                    const int32_t elem = (opc == 0u) ? 4 : ((opc == 1u) ? 8 : 16);
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = imm7 * elem;
                    *out_span = static_cast<uint32_t>(elem * 2);
                    return true;
                }
                return false;
            }
            // STR unsigned offset (GPR + SIMD Q/B/H/S/D)
            if ((w & 0x3B000000u) == 0x39000000u) {
                const uint32_t size = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                const uint32_t imm12 = (w >> 10) & 0xFFFu;
                if (!is_vec) {
                    if (opc != 0u) return false;
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << size);
                    *out_span = 1u << size;
                    return true;
                }
                if (size == 0u && opc == 2u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << 4);
                    *out_span = 16u;
                    return true;
                }
                if (opc == 0u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = static_cast<int32_t>(imm12 << size);
                    *out_span = 1u << size;
                    return true;
                }
                return false;
            }
            // STUR unscaled (mode == 0)
            if ((w & 0x3B200C00u) == 0x38000000u) {
                const uint32_t size = (w >> 30) & 3u;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                const int32_t imm9 = static_cast<int32_t>(SignExtend((w >> 12) & 0x1FFu, 9));
                if (!is_vec) {
                    if (opc != 0u) return false;
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = imm9;
                    *out_span = 1u << size;
                    return true;
                }
                if (size == 0u && opc == 2u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = imm9;
                    *out_span = 16u;
                    return true;
                }
                if (opc == 0u) {
                    *out_rn = (w >> 5) & 31u;
                    *out_disp = imm9;
                    *out_span = 1u << size;
                    return true;
                }
                return false;
            }
            return false;
        };
        auto is_safe_between = [](uint32_t w, uint32_t rn) -> bool {
            // Non-writeback unsigned-offset LDR/STR (never modifies rn unless GPR load targets rn)
            if ((w & 0x3B000000u) == 0x39000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Unscaled LDUR/STUR (mode == 0)
            if ((w & 0x3B200C00u) == 0x38000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Non-writeback LDP/STP (mode == 0 or 2)
            if ((w & 0x3A000000u) == 0x28000000u) {
                const uint32_t mode = (w >> 23) & 3u;
                if (mode != 0u && mode != 2u) return false;
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const bool is_load = ((w >> 22) & 1u) != 0u;
                if (is_vec || !is_load) return true;
                return ((w & 31u) != rn) && (((w >> 10) & 31u) != rn);
            }
            // Pure GPR ALU: ADD/SUB imm/shifted-reg, logical shifted-reg, MOVZ/MOVN/MOVK,
            // bitfield (UBFM/SBFM/BFM), CSEL/CSINC/CSINV/CSNEG, MADD/MSUB/MUL, ADR/ADRP
            if ((w & 0x1F000000u) == 0x11000000u || (w & 0x1F200000u) == 0x0B000000u ||
                (w & 0x1F000000u) == 0x0A000000u || (w & 0x1F800000u) == 0x12800000u ||
                (w & 0x1F800000u) == 0x13000000u || (w & 0x1FE00800u) == 0x1A800000u ||
                (w & 0x1FE00000u) == 0x1B000000u || (w & 0x1F000000u) == 0x10000000u) {
                return (w & 31u) != rn;
            }
            // LDR literal (GPR or SIMD)
            if ((w & 0x3B000000u) == 0x18000000u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                return is_vec || (w & 31u) != rn;
            }
            // Register-offset LDR/STR (never writes base rn unless GPR load targets rn)
            if ((w & 0x3B200C00u) == 0x38200800u) {
                const bool is_vec = ((w >> 26) & 1u) != 0u;
                const uint32_t opc = (w >> 22) & 3u;
                if (is_vec || opc == 0u) return true;
                return (w & 31u) != rn;
            }
            // Pure FP / AdvSIMD data-processing (never writes GPRs)
            if ((w & 0xFF200C00u) == 0x1E200800u || (w & 0xFF000000u) == 0x1F000000u ||
                (w & 0x9F200400u) == 0x0E200400u || (w & 0xFF207C00u) == 0x1E204000u ||
                (w & 0x0F000000u) == 0x0E000000u || (w & 0x5F000000u) == 0x0F000000u) {
                // Exclude SMOV/UMOV and scalar FP-to-GPR (FMOV/FCVT* Wd/Xd) which write GPR Rd
                if ((w & 0xBFE0AC00u) == 0x0E002C00u || (w & 0x5F000000u) == 0x1E000000u) {
                    return (w & 31u) != rn;
                }
                return true;
            }
            return false;
        };
        for (size_t i = 0; i < count; ++i) {
            if (dirty_skip[i]) continue;
            uint32_t rn0 = 0, sp0 = 0;
            int32_t d0 = 0;
            if (!decode_pure_store(guest_code[i], &rn0, &d0, &sp0)) continue;
            if (rn0 == 31u) {
                dirty_skip[i] = 1u;
                continue;
            }
            int32_t min_d = d0;
            int32_t max_e = d0 + static_cast<int32_t>(sp0) - 1;
            size_t last_j = i;
            size_t run_indices[64]{};
            size_t run_cnt = 0;
            run_indices[run_cnt++] = i;
            for (size_t j = i + 1u; j < count && run_cnt < 64u; ++j) {
                if (is_branch_target[j]) break;
                uint32_t rn2 = 0, sp2 = 0;
                int32_t d2 = 0;
                if (decode_pure_store(guest_code[j], &rn2, &d2, &sp2)) {
                    if (rn2 == rn0) {
                        const int32_t nmin = (d2 < min_d) ? d2 : min_d;
                        const int32_t e2 = d2 + static_cast<int32_t>(sp2) - 1;
                        const int32_t nmax = (e2 > max_e) ? e2 : max_e;
                        if (nmax - nmin < static_cast<int32_t>(kDirtyPageSize)) {
                            min_d = nmin;
                            max_e = nmax;
                            last_j = j;
                            run_indices[run_cnt++] = j;
                            continue;
                        }
                        break;
                    }
                    // Store to another register doesn't modify rn0 — keep scanning
                    continue;
                }
                if (!is_safe_between(guest_code[j], rn0)) break;
            }
            if (run_cnt > 1u) {
                for (size_t k = 0; k + 1u < run_cnt; ++k) {
                    dirty_skip[run_indices[k]] = 1u;
                }
                dirty_coal_disp[last_j] = min_d;
                dirty_coal_span[last_j] = static_cast<uint32_t>(max_e - min_d + 1);
            }
        }
    }

    std::vector<ColdStub> cold_stubs;
    cold_stubs.reserve(32);

    const bool compact_marks = HOT_PARAM(jit_compact_marks) != 0u;
    const bool use_leaves = leaves_ && HOT_PARAM(jit_leaf_inline);
    auto leaf_index = [](uint64_t pc) { return ((pc >> 2) ^ (pc >> 14)) & (kLeafCount - 1u); };
    size_t leaf_length = SIZE_MAX;
    unsigned spliced = 0;
    auto emit_dirty_for_insn = [&](size_t ii, Reg addr_r, int32_t disp, uint32_t span, uint32_t rn_reg) {
        if (track_dirty == 0u || rn_reg == 31u || dirty_skip[ii]) return;
        if (dirty_coal_span[ii] != 0u) {
            disp = dirty_coal_disp[ii];
            span = dirty_coal_span[ii];
        }
        if (compact_marks && span <= kDirtyStubLimit) {
            const auto* target = dirty_stubs_[track_dirty - 1u][span];
            if (target && slice.rx && slice.capacity < INT32_MAX &&
                reinterpret_cast<intptr_t>(slice.rx) - reinterpret_cast<intptr_t>(target) <=
                    INT32_MAX - static_cast<intptr_t>(slice.capacity)) {
                if (disp) e.Lea(R8, addr_r, disp, true);
                else e.Mov(R8, addr_r, true);
                const intptr_t next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
                e.CallDirtyTracker(static_cast<int32_t>(reinterpret_cast<intptr_t>(target) - next));
                return;
            }
        }
        EmitMarkDirtyPage(e, track_dirty, addr_r, disp, span, R8, R10, &cold_stubs);
    };
    const bool track_read_watch = (read_watch_table_ != nullptr && read_watch_stub_ != nullptr &&
                                   slice.rx != nullptr && slice.capacity < INT32_MAX);
    auto emit_read_watch = [&](Reg addr_r, int32_t disp, uint32_t rn_reg) {
        if (!track_read_watch || rn_reg == 31u) return;
        if (disp != 0) e.Lea(R8, addr_r, disp, true);
        else e.Mov(R8, addr_r, true);
        e.Mov(R10, R8, true);
        e.ShrImm(R10, kReadWatchShift, true);
        e.AndImm32(R10, static_cast<uint32_t>(kReadWatchMask), false);
        e.Load64(RAX, R14, kOffReadWatchTable);
        e.CmpMem8IndexedImm(RAX, R10, 0, 0);
        const size_t j_hit = e.JccRel32Placeholder(CC_NE);
        cold_stubs.push_back({ColdStub::ReadWatch, j_hit, 0, false, e.Size()});
    };

    std::vector<size_t> insn_x64_off(count + 1, 0);
    struct Fixup {
        size_t patch_off;
        size_t target_idx;
    };
    std::vector<Fixup> fixups;
    fixups.reserve(64);
    std::vector<LocalBranchPatch> local_patches;
    local_patches.reserve(16);

    auto are_flags_dead_at_target = [&](int64_t tidx, uint64_t target_pc) -> bool {
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            return AreFlagsDeadAt(guest_code, count, static_cast<size_t>(tidx));
        }
        // Safe same-64KiB-page peek lets out-of-region CMP/TST/FCMP + B.cond elide CaptureFlags!
        if ((target_pc & ~0xFFFFull) == (entry_pc & ~0xFFFFull) &&
            ((target_pc + 64ull) & ~0xFFFFull) == (target_pc & ~0xFFFFull)) {
            return AreFlagsDeadAt(reinterpret_cast<const uint32_t*>(fastmem_base_ + target_pc), 16, 0);
        }
        return false;
    };

    auto emit_cond_branch = [&](Cc cc, int64_t rel_insns, int64_t tidx, uint64_t target_pc) {
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            fixups.push_back({e.JccRel32Placeholder(cc), static_cast<size_t>(tidx)});
        } else if (rel_insns > 0 && flat_table_ != nullptr && slice.rx != nullptr && target_pc >= kFlatTableBase) {
            const uint64_t fidx = (target_pc - kFlatTableBase) >> 2;
            if (fidx < flat_table_entries_) {
                if (const uint32_t off = flat_table_[fidx]; off != 0u) {
                    const intptr_t existing = static_cast<intptr_t>(reinterpret_cast<uint64_t>(jit_mem_.RxBase()) + off);
                    const intptr_t cur_next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 6;
                    const int64_t rel = existing - cur_next;
                    if (rel >= INT32_MIN && rel <= INT32_MAX) {
                        const size_t p = e.JccRel32Placeholder(cc);
                        if (!e.Overflowed()) {
                            const int32_t d32 = static_cast<int32_t>(rel);
                            std::memcpy(slice.rw + p, &d32, 4);
                        }
                        return;
                    }
                }
                if (slice.rw != nullptr) {
                    // Align Jcc disp32 (offset +2) to 4 bytes so GetOrCompile back-patches atomically!
                    while (!e.Overflowed() && ((reinterpret_cast<uintptr_t>(slice.rw + e.Size()) + 2u) & 3u) != 0u) {
                        e.Emit8(0x90);
                    }
                    const size_t p = e.JccRel32Placeholder(cc);
                    if (!e.Overflowed() && p >= 1u) {
                        local_patches.push_back({static_cast<uint32_t>(fidx), slice.rw + (p - 1u), slice.rx + (p - 1u)});
                    }
                    cold_stubs.push_back({ColdStub::FlatLookupOnly, p, target_pc, false, 0});
                    return;
                }
            }
            cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(cc), target_pc, false});
        } else {
            cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(cc), target_pc, rel_insns <= 0});
        }
    };

    // Per-core private safepoint: reads only this core's cache-line-isolated CoreSched::preempt_req
    // (bit 0 = core preempt, bit 31 = JIT reclaim), eliminating cross-core false trips and RFO ping-pong!
    auto emit_safepoint_pc = [&](uint64_t target_pc) {
        e.Load64(RAX, R14, kOffPreemptPtr);
        e.Load32(RAX, RAX, 0);
        e.Test(RAX, RAX, false);
        cold_stubs.push_back({ColdStub::PreemptPc, e.JccRel32Placeholder(CC_NE), target_pc, false, 0});
    };
    auto emit_safepoint_reg = [&]() {
        e.Load64(RAX, R14, kOffPreemptPtr);
        e.Load32(RAX, RAX, 0);
        e.Test(RAX, RAX, false);
        cold_stubs.push_back({ColdStub::PreemptReg, e.JccRel32Placeholder(CC_NE), 0, false, 0});
    };

    auto emit_branch_target = [&](size_t cur_idx, int64_t rel_insns, uint64_t target_pc, bool is_call = false) {
        const int64_t tidx = static_cast<int64_t>(cur_idx) + rel_insns;
        if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
            const size_t p = e.JmpRel32Placeholder();
            fixups.push_back({p, static_cast<size_t>(tidx)});
        } else {
            if (!is_call && rel_insns <= 0) {
                emit_safepoint_pc(target_pc);
            }
            EmitFastChainExit(e, slice.rw, slice.rx, flat_table_,
                              reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                              target_pc, &local_patches, &cold_stubs);
        }
    };

    size_t idx = 0;
    bool terminal = false;
    for (; idx < count; ++idx) {
        if (idx > 0 && e.Size() + 1024 + cold_stubs.size() * 160 > slice.capacity) {
            break;
        }
        insn_x64_off[idx] = e.Size();
        if (is_branch_target[idx]) e.ForgetGpr();
        const uint64_t pc = entry_pc + idx * 4;
        if (is_back_target[idx]) {
            // 1-uop RIP-relative loop safepoint (13 B inline; per-core verification + exit live in cold tail).
            emit_safepoint_pc(pc);
        }
        const uint32_t insn = guest_code[idx];

        // 1. HINT space (NOP / YIELD / WFE / WFI / SEV / SEVL / BTI / PACIASP / AUTIASP / XPACLRI) & Barriers
        if ((insn & 0xFFFFF01Fu) == 0xD503201Fu) {
            if (insn == 0xD503203Fu || insn == 0xD503205Fu || insn == 0xD503207Fu) {
                e.Pause();
                // Spin-wait hint (YIELD / WFE / WFI): if another thread is waiting on this guest core,
                // exit with SliceDone so CoreSched can hand off the core (prevents same-core spinlock livelock).
                e.Load64(RAX, R14, kOffWaitersPtr);
                e.Test(RAX, RAX, true);
                const size_t j_no_waiters = e.JccRel32Placeholder(CC_E);
                e.Load32(RAX, RAX, 0);
                e.Test(RAX, RAX, false);
                cold_stubs.push_back({ColdStub::PreemptPc, e.JccRel32Placeholder(CC_NE), pc + 4, false, 0});
                e.PatchRel32(j_no_waiters, e.Size());
            }
            continue;
        }
        // DMB / DSB / ISB / CLREX (x86-64 TSO satisfies LD/ST barriers and ISB; only full SY/ISH needs MFENCE)
        if ((insn & 0xFFFFF01Fu) == 0xD503301Fu) {
            const uint32_t opc = (insn >> 5) & 7u;
            const uint32_t crm = (insn >> 8) & 0xFu;
            if (opc == 2u) { // CLREX
                e.StoreImm32(R14, kOffExclValid, 0);
            } else if ((opc == 4u || opc == 5u) && (crm & 3u) == 3u) {
                e.Mfence();
            }
            continue;
        }
        // ARMv8.3 PACIA/PACIB/PACDA/PACDB/AUTIA/AUTIB/AUTDA/AUTDB/PAC*Z*/AUT*Z*/XPACI/XPACD (pass-through)
        if ((insn & 0xFFFF8000u) == 0xDAC10000u) {
            continue;
        }
        // ARMv8.3 PACGA (pass-through: xor operands)
        if ((insn & 0xFFE0FC00u) == 0x9AC03000u) {
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            LoadGuestReg(e, RAX, rn, true);
            LoadGuestReg(e, RDX, rm, true);
            e.Xor(RAX, RDX, true);
            StoreGuestReg(e, rd, RAX, true);
            continue;
        }
        // PRFM (prefetch memory - unsigned offset, literal, unscaled, reg-offset) -> NOP
        if ((insn & 0xFFC00000u) == 0xF9800000u || (insn & 0xFF000000u) == 0xD8000000u ||
            (insn & 0xFFE00C00u) == 0xF8800000u || (insn & 0xFFE00C00u) == 0xF8A00800u) {
            continue;
        }

        // 2. SVC #imm16 / BRK #imm16 (inline pure read-only SVCs 0x10 GetCurrentProcessorNumber & 0x1e GetSystemTick)
        if ((insn & 0xFFE0001Fu) == 0xD4000001u) {
            const uint32_t svc_num = (insn >> 5) & 0xFFFFu;
            if (svc_num == 0x10u) {
                e.Load32(RBX, R14, kOffCoreId); // X0 is pinned to RBX; 32-bit load zero-extends
                continue;
            }
            if (svc_num == 0x1eu) {
                EmitGuestTick(e, compile_clock_, 0u);
                continue;
            }
            if (fast_svc_stub_ != nullptr && fast_svc_fn_.load(std::memory_order_acquire) != nullptr &&
                IsFastStubSvc(svc_num)) {
                const uint64_t next_pc = pc + 4;
                if (next_pc <= 0xFFFFFFFFull) e.MovImm32(RAX, static_cast<uint32_t>(next_pc));
                else e.MovImm64(RAX, next_pc);
                e.Store64(R14, kOffPc, RAX);
                e.MovImm32(RCX, svc_num);
                const intptr_t next_rip =
                    reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
                const int64_t rel = reinterpret_cast<intptr_t>(fast_svc_stub_) - next_rip;
                if (rel >= INT32_MIN && rel <= INT32_MAX) {
                    e.CallRel32Imm(static_cast<int32_t>(rel));
                    continue;
                }
            }
            EmitExit(e, pc + 4, HaltReason::Svc, svc_num);
            terminal = idx + 1 == count;
            continue;
        }
        if ((insn & 0xFFE0001Fu) == 0xD4200000u) {
            EmitExit(e, pc, HaltReason::Brk);
            terminal = idx + 1 == count;
            continue;
        }

        // 3. MRS / MSR
        if ((insn & 0xFFF00000u) == 0xD5300000u) {
            const uint32_t rt = insn & 31u;
            const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
            if (sysreg == 0xDF02u || sysreg == 0xDF01u) { // CNTVCT_EL0 / CNTPCT_EL0
                EmitGuestTick(e, compile_clock_, rt);
                continue;
            }
            if (sysreg == 0xDF00u) { e.MovImm64(RAX, guest_counter_hz_); StoreGuestReg(e, rt, RAX, true); continue; }
            if (sysreg == 0xDE82u) { e.Load64(RAX, R14, kOffTpidr); StoreGuestReg(e, rt, RAX, true); continue; }
            if (sysreg == 0xDE83u) { e.Load64(RAX, R14, kOffTpidrro); StoreGuestReg(e, rt, RAX, true); continue; }
            if (sysreg == 0xDA10u) { // NZCV (bits [31:28], upper bits zero)
                ReadNzcv(e);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            }
            if (sysreg == 0xDA20u || sysreg == 0xDA21u) { // FPCR / FPSR
                e.Xor(RAX, RAX, false);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            }
            if (sysreg == 0xD801u) { e.MovImm64(RAX, 0x84448004ull); StoreGuestReg(e, rt, RAX, true); continue; } // CTR_EL0
            if (sysreg == 0xD807u) { e.MovImm64(RAX, 4ull); StoreGuestReg(e, rt, RAX, true); continue; } // DCZID_EL0 (64B)
            if (sysreg == 0xDCE8u) { // PMCCNTR_EL0
                e.Rdtsc();
                e.ShlImm(RDX, 32, true);
                e.Or(RAX, RDX, true);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            }
            if (sysreg >= 0xDCE0u && sysreg <= 0xDCFFu) { // PMCR/PMCEID0/PMCEID1/PMEVCNTR EL0
                e.Xor(RAX, RAX, false);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            }
        }
        if ((insn & 0xFFF00000u) == 0xD5100000u) {
            const uint32_t rt = insn & 31u;
            const uint32_t sysreg = (insn >> 5) & 0xFFFFu;
            if (sysreg == 0xDE82u) {
                const Reg src = ReadGuestRegRef(e, rt, RAX, true);
                e.Store64(R14, kOffTpidr, src);
                continue;
            }
            if (sysreg == 0xDA10u) { // MSR NZCV, Xt
                LoadGuestReg(e, RAX, rt, false);
                WriteNzcv(e);
                continue;
            }
            if (sysreg == 0xDA20u || sysreg == 0xDA21u || // MSR FPCR / FPSR -> accept
                (sysreg >= 0xDCE0u && sysreg <= 0xDCFFu)) { // PMU EL0 control/counter writes -> NOP
                continue;
            }
        }
        // 3b. SYS cache ops: DC ZVA (zero 64 bytes) & DC/IC clean/invalidate -> NOP
        if ((insn & 0xFFFFFFE0u) == 0xD50B7420u) { // DC ZVA, Xt
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rt, true);
            e.MovImm64(RAX, ~63ull);
            e.And(RCX, RAX, true);
            e.Xor(RAX, RAX, false);
            for (int off = 0; off < 64; off += 8) {
                e.StoreIndexed64(R15, RCX, off, RAX);
            }
            EmitMarkDirtyPage(e, track_dirty, RCX, 0, 64u);
            continue;
        }
        if ((insn & 0xFFF8F000u) == 0xD5087000u) { // DC CVAU/CIVAC/CVAC, IC IVAU -> NOP
            continue;
        }

        // 4. Fused CMP / TST / FCMP + B.cond (direct native Jcc with provable dead-NZCV elision, in & out of region!)
        if (idx + 1 < count && !is_branch_target[idx + 1] &&
            (guest_code[idx + 1] & 0xFF000010u) == 0x54000000u) {
            const uint32_t next_insn = guest_code[idx + 1];
            const uint32_t cond = next_insn & 0xFu;
            const int64_t rel = SignExtend((next_insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx + 1) + rel;
            const uint64_t target_pc = pc + 4 + static_cast<uint64_t>(rel * 4);
            const bool flags_dead =
                AreFlagsDeadAt(guest_code, count, idx + 2) &&
                are_flags_dead_at_target(tidx, target_pc);
            Cc xcc{};
            if (A64CondToX64AfterSub(cond, &xcc)) {
                // Keep a loop counter update and its branch on the same set of
                // host flags. MOV, LAHF and SETO preserve the branch condition.
                const bool alu_imm = (insn & 0x3f800000u) == 0x31000000u;
                const bool alu_reg = (insn & 0x3fe0fc00u) == 0x2b000000u;
                const uint32_t rd = insn & 31u;
                if ((alu_imm || alu_reg) && rd != 31u) {
                    const bool is64 = (insn >> 31) != 0;
                    const bool sub = (insn & (1u << 30)) != 0;
                    const uint32_t rn = (insn >> 5) & 31u;
                    Reg dst = RAX;
                    if (rn != rd || !GetPinnedReg(rd, false, &dst))
                        LoadGuestReg(e, dst, rn, is64, alu_imm);
                    if (alu_imm) {
                        const int32_t imm = static_cast<int32_t>(((insn >> 10) & 4095u)
                                                                << ((insn & (1u << 22)) ? 12 : 0));
                        if (sub) e.SubImm32(dst, imm, is64);
                        else e.AddImm32(dst, imm, is64);
                    } else {
                        const Reg rhs = ReadGuestRegRef(e, (insn >> 16) & 31u, RCX, is64);
                        if (sub) e.Sub(dst, rhs, is64);
                        else e.Add(dst, rhs, is64);
                    }
                    StoreGuestReg(e, rd, dst, true);
                    if (!sub) e.Cmc();
                    if (!flags_dead) SaveCompareFlags(e);
                    emit_cond_branch(xcc, rel, tidx, target_pc);
                    insn_x64_off[++idx] = e.Size();
                    continue;
                }
                const bool is_cmp_reg = ((insn & 0x7FE0001Fu) == 0x6B00001Fu); // SUBS XZR, Rn, Rm (shift 0)
                const bool is_cmp_imm = ((insn & 0x7F00001Fu) == 0x7100001Fu); // SUBS XZR, Rn, #imm
                if (is_cmp_reg || is_cmp_imm) {
                    const bool is64 = (insn >> 31) != 0;
                    const uint32_t rn = (insn >> 5) & 31u;
                    bool matched = false;
                    if (is_cmp_reg) {
                        const uint32_t rm = (insn >> 16) & 31u;
                        const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
                        if (imm6 == 0) {
                            const Reg lhs = ReadGuestRegRef(e, rn, RAX, is64);
                            const Reg rhs = ReadGuestRegRef(e, rm, RCX, is64);
                            e.Cmp(lhs, rhs, is64);
                            matched = true;
                        }
                    } else {
                        const uint32_t sh = (insn >> 22) & 1u;
                        const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
                        const Reg lhs = ReadGuestRegRef(e, rn, RAX, is64, true);
                        e.CmpImm32(lhs, imm, is64);
                        matched = true;
                    }
                    if (matched) {
                        if (!flags_dead) SaveCompareFlags(e);
                        emit_cond_branch(xcc, rel, tidx, target_pc);
                        insn_x64_off[idx + 1] = e.Size();
                        ++idx; // consumed B.cond!
                        continue;
                    }
                }
            }
            // Fused TST (ANDS XZR, Rn, Rm/#imm) + B.EQ/B.NE when flags are dead
            if (flags_dead && (cond == 0x0u || cond == 0x1u)) {
                const bool is_tst_reg = ((insn & 0x7FE0001Fu) == 0x6A00001Fu) && (((insn >> 10) & 63u) == 0u);
                const bool is_tst_imm = ((insn & 0x7F80001Fu) == 0x7200001Fu);
                if (is_tst_reg) {
                    const bool is64 = (insn >> 31) != 0;
                    const Reg lhs = ReadGuestRegRef(e, (insn >> 5) & 31u, RAX, is64);
                    const Reg rhs = ReadGuestRegRef(e, (insn >> 16) & 31u, RCX, is64);
                    e.Test(lhs, rhs, is64);
                    emit_cond_branch(cond == 0x0u ? CC_E : CC_NE, rel, tidx, target_pc);
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    continue;
                }
                if (is_tst_imm) {
                    const bool is64 = (insn >> 31) != 0;
                    uint64_t mask = 0;
                    if (DecodeBitMask(is64, (insn >> 22) & 1u, (insn >> 10) & 63u, (insn >> 16) & 63u, &mask)) {
                        const Reg lhs = ReadGuestRegRef(e, (insn >> 5) & 31u, RAX, is64);
                        e.MovImm64(RCX, mask);
                        e.Test(lhs, RCX, is64);
                        emit_cond_branch(cond == 0x0u ? CC_E : CC_NE, rel, tidx, target_pc);
                        insn_x64_off[idx + 1] = e.Size();
                        ++idx;
                        continue;
                    }
                }
            }
            // Fused FCMP + B.cond (ordering conditions with exact NaN semantics) when flags are dead
            if (flags_dead && (insn & 0xFF20FC07u) == 0x1E202000u &&
                (((insn >> 22) & 3u) <= 1u) &&
                (cond == 0x4u || cond == 0x5u || cond == 0x8u || cond == 0x9u ||
                 cond == 0xAu || cond == 0xBu || cond == 0xCu || cond == 0xDu)) {
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const bool cmp_zero = ((insn >> 3) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const bool swap = (cond == 0x4u || cond == 0x5u || cond == 0x8u || cond == 0x9u);
                if (is_d) {
                    EmitLoadVd(e, XMM0, rn);
                    if (cmp_zero) e.Xorps(XMM1, XMM1);
                    else EmitLoadVd(e, XMM1, rm);
                    if (swap) e.Ucomisd(XMM1, XMM0);
                    else e.Ucomisd(XMM0, XMM1);
                } else {
                    EmitLoadVs(e, XMM0, rn);
                    if (cmp_zero) e.Xorps(XMM1, XMM1);
                    else EmitLoadVs(e, XMM1, rm);
                    if (swap) e.Ucomiss(XMM1, XMM0);
                    else e.Ucomiss(XMM0, XMM1);
                }
                Cc fcc = CC_A;
                switch (cond) {
                case 0xCu: fcc = CC_A;  break; // GT (ordered >)
                case 0xAu: fcc = CC_AE; break; // GE (ordered >=)
                case 0xBu: fcc = CC_B;  break; // LT (< or NaN)
                case 0xDu: fcc = CC_BE; break; // LE (<= or NaN)
                case 0x4u: fcc = CC_A;  break; // MI (swapped: ordered <)
                case 0x9u: fcc = CC_AE; break; // LS (swapped: ordered <=)
                case 0x8u: fcc = CC_B;  break; // HI (swapped: > or NaN)
                case 0x5u: fcc = CC_BE; break; // PL (swapped: >= or NaN)
                default: break;
                }
                emit_cond_branch(fcc, rel, tidx, target_pc);
                insn_x64_off[idx + 1] = e.Size();
                ++idx;
                continue;
            }
        }

        // 4b. Fused CMP (SUBS XZR, Rn, Rm/#imm) + CSEL/CSINC/CSINV/CSNEG
        if (idx + 1 < count && !is_branch_target[idx + 1] &&
            (guest_code[idx + 1] & 0x1FE00800u) == 0x1A800000u) {
            const uint32_t next_insn = guest_code[idx + 1];
            const uint32_t cond = (next_insn >> 12) & 15u;
            Cc xcc{};
            const bool is_cmp_reg = ((insn & 0x7FE0001Fu) == 0x6B00001Fu) && (((insn >> 10) & 63u) == 0u);
            const bool is_cmp_imm = ((insn & 0x7F00001Fu) == 0x7100001Fu);
            if ((is_cmp_reg || is_cmp_imm) && A64CondToX64AfterSub(cond, &xcc)) {
                const bool cmp64 = (insn >> 31) != 0;
                const bool sel64 = (next_insn >> 31) != 0;
                const bool is_inv = ((next_insn >> 30) & 1u) != 0;
                const bool is_inc = ((next_insn >> 10) & 1u) != 0;
                const uint32_t sel_rm = (next_insn >> 16) & 31u;
                const uint32_t sel_rn = (next_insn >> 5) & 31u;
                const uint32_t sel_rd = next_insn & 31u;
                LoadGuestReg(e, R8, sel_rn, sel64);
                LoadGuestReg(e, R10, sel_rm, sel64);
                if (is_inv && is_inc) e.Neg(R10, sel64);
                else if (is_inv) e.Not(R10, sel64);
                else if (is_inc) e.AddImm32(R10, 1, sel64);
                if (is_cmp_reg) {
                    const Reg lhs = ReadGuestRegRef(e, (insn >> 5) & 31u, RAX, cmp64);
                    const Reg rhs = ReadGuestRegRef(e, (insn >> 16) & 31u, RCX, cmp64);
                    e.Cmp(lhs, rhs, cmp64);
                } else {
                    const uint32_t sh = (insn >> 22) & 1u;
                    const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
                    const Reg lhs = ReadGuestRegRef(e, (insn >> 5) & 31u, RAX, cmp64, true);
                    e.CmpImm32(lhs, imm, cmp64);
                }
                if (!AreFlagsDeadAt(guest_code, count, idx + 2)) SaveCompareFlags(e);
                e.Cmovcc(xcc, R10, R8, sel64);
                StoreGuestReg(e, sel_rd, R10, sel64);
                insn_x64_off[idx + 1] = e.Size();
                ++idx;
                continue;
            }
        }


        // 5. Unconditional B / BL (Hardware Zen 2 CALL/RET RAS pairing!)
        if ((insn & 0x7C000000u) == 0x14000000u) {
            const bool is_bl = (insn >> 31) != 0;
            const int64_t rel = SignExtend(insn & 0x03FFFFFFu, 26);
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            if (is_bl) {
                e.MovImm64(RAX, pc + 4);
                e.Store64(R14, kOffX(30), RAX);
                // A cold or evicted callee still takes the regular direct
                // call. Never probe an unexecuted target's guest mapping.
                if (use_leaves && spliced < 8u) {
                    const Leaf& leaf = leaves_[leaf_index(target_pc)];
                    if (leaf.source && leaf.pc == target_pc) {
                        e.ForgetGpr();
                        for (uint32_t n = 0; n < leaf.bytes; ++n) e.Emit8(leaf.source[n]);
                        ++spliced;
                        continue;
                    }
                }
                if (idx + 1 == count || guest_code[idx + 1] != 0x00000000u) {
                    // Push expected guest return PC + native CALL (16B aligned, paired with RET 8!)
                    // Falls straight through into idx+1 (or chains to pc+4 at region tail) with 0-cycle HW RAS!
                    e.CmpMem64(RSP, R14, kOffRspLimit);
                    cold_stubs.push_back({ColdStub::ChainPc, e.JccRel32Placeholder(CC_BE), target_pc, false, 0});
                    e.Push(RAX);
                    const int64_t tidx = static_cast<int64_t>(idx) + rel;
                    if (tidx >= 0 && tidx < static_cast<int64_t>(count)) {
                        fixups.push_back({e.CallRel32Placeholder(), static_cast<size_t>(tidx)});
                    } else {
                        EmitFastChainCall(e, slice.rw, slice.rx, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          target_pc, &local_patches, &cold_stubs);
                    }
                    if (idx + 1 == count) {
                        EmitFastChainExit(e, slice.rw, slice.rx, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          pc + 4, &local_patches, &cold_stubs);
                        terminal = true;
                    }
                    continue;
                }
            }
            emit_branch_target(idx, rel, target_pc, is_bl);
            terminal = idx + 1 == count;
            continue;
        }

        // 6. RET / BR / BLR + ARMv8.3 PAC RETAA/RETAB/BRAA*/BLRAA* (Hardware Zen 2 RAS!)
        if ((insn & 0xFFFFFC1Fu) == 0xD65F0000u || (insn & 0xFFFFFC1Fu) == 0xD61F0000u ||
            (insn & 0xFFFFFC1Fu) == 0xD63F0000u || (insn & 0xFFFFFBFFu) == 0xD65F0BFFu ||
            (insn & 0xFFFFFB1Fu) == 0xD61F081Fu || (insn & 0xFFFFFB00u) == 0xD71F0800u ||
            (insn & 0xFFFFFB1Fu) == 0xD63F081Fu || (insn & 0xFFFFFB00u) == 0xD73F0800u) {
            const bool is_pac_ret = (insn & 0xFFFFFBFFu) == 0xD65F0BFFu;
            const bool is_ret = (insn & 0xFFFFFC1Fu) == 0xD65F0000u || is_pac_ret;
            const uint32_t rn = is_pac_ret ? 30u : ((insn >> 5) & 31u);
            const bool is_blr = (insn & 0xFFFFFC1Fu) == 0xD63F0000u ||
                                (insn & 0xFFFFFB1Fu) == 0xD63F081Fu ||
                                (insn & 0xFFFFFB00u) == 0xD73F0800u;
            if (use_leaves && idx + 1 == count && e.Size() <= 80 && cold_stubs.empty() &&
                fixups.empty() && local_patches.empty() && ReusableLeaf(guest_code, idx))
                leaf_length = e.Size();
            LoadGuestReg(e, R10, rn, true);
            if (is_blr) {
                e.MovImm64(RAX, pc + 4);
                e.Store64(R14, kOffX(30), RAX);
                if ((idx + 1 == count || guest_code[idx + 1] != 0x00000000u) && flat_table_ != nullptr) {
                    // L1D XOR-hashed icache lookup -> hardware CALL RCX so virtual method returns hit Zen 2 HW RAS!
                    e.Mov(RDX, R10, true);
                    e.ShrImm(RDX, 2, true);
                    e.Mov(RCX, RDX, true);
                    e.ShrImm(RCX, 9, true);
                    e.Xor(RDX, RCX, false);
                    e.AndImm32(RDX, static_cast<int32_t>(CpuState::kIcacheEntries - 1u), false);
                    e.ShlImm(RDX, 4, true);
                    e.LoadIndexed64(RCX, R14, RDX, kOffIcacheGuest);
                    e.Cmp(RCX, R10, true);
                    const size_t j_ic_miss = e.JccRel32Placeholder(CC_NE);
                    e.LoadIndexed64(RCX, R14, RDX, kOffIcacheHost);
                    const size_t do_call_off = e.Size();
                    cold_stubs.push_back({ColdStub::DynCall, j_ic_miss, 0, false, do_call_off});
                    e.CmpMem64(RSP, R14, kOffRspLimit);
                    cold_stubs.push_back({ColdStub::JmpRcx, e.JccRel32Placeholder(CC_BE), 0, false, 0});
                    e.Push(RAX);
                    e.CallReg(RCX);
                    if (idx + 1 == count) {
                        EmitFastChainExit(e, slice.rw, slice.rx, flat_table_,
                                          reinterpret_cast<uint64_t>(jit_mem_.RxBase()), kFlatTableBase, flat_table_entries_,
                                          pc + 4, &local_patches, &cold_stubs);
                        terminal = true;
                    }
                } else {
                    EmitFastChainDynamicExit(e, flat_table_, reinterpret_cast<uint64_t>(jit_mem_.RxBase()),
                                             kFlatTableBase, flat_table_entries_, R10, &cold_stubs);
                }
            } else if (is_ret) {
                terminal = idx + 1 == count;
                // 0-cycle Hardware Zen 2 RAS return: validate top frame [RSP+8] == X30, then RET 8!
                e.CmpMem64(RSP, R14, kOffTrampolineRsp);
                cold_stubs.push_back({ColdStub::RetMiss, e.JccRel32Placeholder(CC_AE), 0, false, 0});
                e.CmpMem64(R10, RSP, 8);
                cold_stubs.push_back({ColdStub::RetMismatch, e.JccRel32Placeholder(CC_NE), 0, false, 0});
                e.RetImm16(8);
            } else {
                terminal = idx + 1 == count;
                // 1-uop RIP-relative safepoint at indirect BR (per-core check + exit in cold tail).
                emit_safepoint_reg();
                EmitFastChainDynamicExit(e, flat_table_, reinterpret_cast<uint64_t>(jit_mem_.RxBase()),
                                         kFlatTableBase, flat_table_entries_, R10, &cold_stubs);
            }
            continue;
        }
        // 6b. ARMv8.3 PAC LDRAA / LDRAB (0xF8200400 / 0xF8A00400)
        if ((insn & 0xFF200400u) == 0xF8200400u) {
            const uint32_t s_bit = (insn >> 22) & 1u;
            const uint32_t imm9 = (insn >> 12) & 0x1FFu;
            const bool wback = ((insn >> 11) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            const int32_t off = static_cast<int32_t>(SignExtend((s_bit << 9) | imm9, 10) * 8);
            LoadGuestReg(e, RCX, rn, true, true);
            if (wback) {
                e.AddImm32(RCX, off, true);
                StoreGuestReg(e, rn, RCX, true, true);
                e.LoadIndexed64(RAX, R15, RCX, 0);
            } else {
                e.LoadIndexed64(RAX, R15, RCX, off);
            }
            StoreGuestReg(e, rt, RAX, true);
            continue;
        }

        // 7. B.cond (direct Jcc in-region or single Jcc to cold tail out-of-region)
        if ((insn & 0xFF000010u) == 0x54000000u) {
            const uint32_t cond = insn & 0xFu;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            emit_cond_branch(EmitCondition(e, cond), rel, tidx, target_pc);
            continue;
        }

        // 8. CBZ / CBNZ (direct TEST on pinned reg + single Jcc!)
        if ((insn & 0x7E000000u) == 0x34000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_nz = ((insn >> 24) & 1u) != 0;
            const uint32_t rt = insn & 31u;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            const Reg r = ReadGuestRegRef(e, rt, RAX, is64);
            e.Test(r, r, is64);
            emit_cond_branch(is_nz ? CC_NE : CC_E, rel, tidx, target_pc);
            continue;
        }

        // 9. TBZ / TBNZ (single TEST imm32 for bits 0..31 + single Jcc!)
        if ((insn & 0x7E000000u) == 0x36000000u) {
            const bool is_nz = ((insn >> 24) & 1u) != 0;
            const uint32_t bit = (((insn >> 31) & 1u) << 5) | ((insn >> 19) & 31u);
            const uint32_t rt = insn & 31u;
            const int64_t rel = SignExtend((insn >> 5) & 0x3FFFu, 14);
            const int64_t tidx = static_cast<int64_t>(idx) + rel;
            const uint64_t target_pc = pc + static_cast<uint64_t>(rel * 4);
            if (bit <= 31u) {
                const Reg r = ReadGuestRegRef(e, rt, RAX, false);
                e.TestImm32(r, static_cast<int32_t>(1u << bit), false);
            } else {
                LoadGuestReg(e, RAX, rt, true);
                e.ShrImm(RAX, static_cast<uint8_t>(bit), true);
                e.TestImm32(RAX, 1, false);
            }
            emit_cond_branch(is_nz ? CC_NE : CC_E, rel, tidx, target_pc);
            continue;
        }

        // 10. ADR / ADRP (with ADRP+ADD and ADRP+LDR peephole fusion!)
        if ((insn & 0x1F000000u) == 0x10000000u) {
            const bool is_adrp = (insn >> 31) != 0;
            const uint32_t rd = insn & 31u;
            const uint64_t imm21 = (((insn >> 5) & 0x7FFFFu) << 2) | ((insn >> 29) & 3u);
            int64_t off = SignExtend(imm21, 21);
            uint64_t base = pc;
            if (is_adrp) {
                base &= ~0xFFFull;
                off <<= 12;
            }
            const uint64_t addr = base + static_cast<uint64_t>(off);
            if (is_adrp && rd != 31u && idx + 1 < count && !is_branch_target[idx + 1]) {
                const uint32_t next = guest_code[idx + 1];
                // Fuse ADRP Xd, page + ADD Xd, Xd, #imm12
                if ((next & 0xFF800000u) == 0x91000000u &&
                    ((next >> 5) & 31u) == rd && (next & 31u) == rd) {
                    const uint32_t sh = (next >> 22) & 1u;
                    const uint64_t imm = static_cast<uint64_t>((next >> 10) & 0xFFFu) << (sh ? 12 : 0);
                    Reg pinned{};
                    if (GetPinnedReg(rd, false, &pinned)) {
                        e.MovImm64(pinned, addr + imm);
                    } else {
                        e.MovImm64(RAX, addr + imm);
                        StoreGuestReg(e, rd, RAX, true);
                    }
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    continue;
                }
                // Fuse ADRP Xd, page + LDR Xd/Wd, [Xd, #uimm12*scale] (global load overwriting Xd)
                if (((next & 0xFFC00000u) == 0xF9400000u || (next & 0xFFC00000u) == 0xB9400000u) &&
                    ((next >> 5) & 31u) == rd && (next & 31u) == rd) {
                    const bool ldr64 = (next & 0x40000000u) != 0;
                    const uint64_t uoff = static_cast<uint64_t>((next >> 10) & 0xFFFu) * (ldr64 ? 8ull : 4ull);
                    e.MovImm64(RCX, addr + uoff);
                    Reg pinned{};
                    if (GetPinnedReg(rd, false, &pinned)) {
                        if (ldr64) e.LoadIndexed64(pinned, R15, RCX, 0);
                        else e.LoadIndexed32(pinned, R15, RCX, 0);
                    } else {
                        if (ldr64) e.LoadIndexed64(RAX, R15, RCX, 0);
                        else e.LoadIndexed32(RAX, R15, RCX, 0);
                        StoreGuestReg(e, rd, RAX, ldr64);
                    }
                    insn_x64_off[idx + 1] = e.Size();
                    ++idx;
                    continue;
                }
            }
            Reg pinned{};
            if (GetPinnedReg(rd, false, &pinned)) {
                e.MovImm64(pinned, addr);
            } else {
                e.MovImm64(RAX, addr);
                StoreGuestReg(e, rd, RAX, true);
            }
            continue;
        }

        // 11. MOVZ / MOVN / MOVK
        if ((insn & 0x1F800000u) == 0x12800000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t hw = (insn >> 21) & 3u;
            const uint64_t imm16 = (insn >> 5) & 0xFFFFu;
            const uint32_t rd = insn & 31u;
            const uint64_t shifted = imm16 << (hw * 16);
            Reg dst = RAX;
            Reg pinned{};
            const bool is_pinned = GetPinnedReg(rd, false, &pinned);
            if (is_pinned) dst = pinned;

            if (opc == 2) {
                e.MovImm64(dst, shifted);
            } else if (opc == 0) {
                e.MovImm64(dst, is64 ? ~shifted : static_cast<uint32_t>(~shifted));
            } else if (opc == 3) {
                if (!is_pinned) LoadGuestReg(e, dst, rd, is64);
                e.MovImm64(RCX, ~(0xFFFFull << (hw * 16)));
                e.And(dst, RCX, is64);
                e.MovImm64(RCX, shifted);
                e.Or(dst, RCX, is64);
            }
            if (!is_pinned) StoreGuestReg(e, rd, dst, is64);
            continue;
        }

        // 12. Logical immediate: AND/ORR/EOR/ANDS (0x12000000)
        if ((insn & 0x1F800000u) == 0x12000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t n = (insn >> 22) & 1u;
            const uint32_t immr = (insn >> 16) & 63u;
            const uint32_t imms = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            uint64_t mask = 0;
            if (DecodeBitMask(is64, n, imms, immr, &mask)) {
                const bool imm32_ok = !is64 ||
                    (static_cast<int64_t>(mask) >= INT32_MIN && static_cast<int64_t>(mask) <= INT32_MAX);
                Reg dst_pin{};
                if (opc != 3 && imm32_ok && GetPinnedReg(rd, true, &dst_pin)) {
                    if (!(rd == rn && rd != 31u)) LoadGuestReg(e, dst_pin, rn, is64);
                    const int32_t imm32 = static_cast<int32_t>(static_cast<uint32_t>(mask));
                    if (opc == 0) e.AndImm32(dst_pin, imm32, is64);
                    else if (opc == 1) e.OrImm32(dst_pin, imm32, is64);
                    else e.XorImm32(dst_pin, imm32, is64);
                    continue;
                }
                LoadGuestReg(e, RAX, rn, is64);
                if (imm32_ok) {
                    const int32_t imm32 = static_cast<int32_t>(static_cast<uint32_t>(mask));
                    if (opc == 0 || opc == 3) e.AndImm32(RAX, imm32, is64);
                    else if (opc == 1) e.OrImm32(RAX, imm32, is64);
                    else e.XorImm32(RAX, imm32, is64);
                } else {
                    e.MovImm64(RCX, mask);
                    if (opc == 0 || opc == 3) e.And(RAX, RCX, is64);
                    else if (opc == 1) e.Or(RAX, RCX, is64);
                    else e.Xor(RAX, RCX, is64);
                }
                if (opc == 3) CaptureFlags(e, false);
                // The native 32-bit logical operation already zeroed the upper half.
                StoreGuestReg(e, rd, RAX, true, opc != 3);
                continue;
            }
        }

        // 13. ADD / ADDS / SUB / SUBS (immediate) — direct in-place on pinned regs!
        if ((insn & 0x1F000000u) == 0x11000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t sh = (insn >> 22) & 1u;
            const int32_t imm = static_cast<int32_t>(((insn >> 10) & 0xFFFu) << (sh ? 12 : 0));
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg dst_pin{};
            if (!sets_flags) {
                if (GetPinnedReg(rd, true, &dst_pin)) {
                    if (rd == rn) {
                        if (imm != 0) {
                            if (is_sub) e.SubImm32(dst_pin, imm, is64);
                            else e.AddImm32(dst_pin, imm, is64);
                        } else if (!is64) {
                            e.Mov(dst_pin, dst_pin, false);
                        }
                    } else {
                        const Reg src = ReadGuestRegRef(e, rn, dst_pin, is64, true);
                        if (imm != 0) e.Lea(dst_pin, src, is_sub ? -imm : imm, is64);
                        else if (dst_pin != src || !is64) e.Mov(dst_pin, src, is64);
                    }
                    continue;
                }
                // Keep the result available to the next address calculation.
                // Memory RMW followed by a dependent address load serializes both.
                const Reg src = ReadGuestRegRef(e, rn, RAX, is64, true);
                if (imm) e.Lea(RAX, src, is_sub ? -imm : imm, is64);
                else e.Mov(RAX, src, is64);
                StoreGuestReg(e, rd, RAX, true, true);
                continue;
            }
            LoadGuestReg(e, RAX, rn, is64, true);
            if (is_sub) e.SubImm32(RAX, imm, is64);
            else e.AddImm32(RAX, imm, is64);
            CaptureFlags(e, is_sub);
            StoreGuestReg(e, rd, RAX, true);
            continue;
        }

        // 14. ADD / ADDS / SUB / SUBS (shifted register) — direct in-place on pinned regs!
        if ((insn & 0x1F200000u) == 0x0B000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t shift_type = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg dst_pin{};
            const bool direct = !sets_flags && GetPinnedReg(rd, false, &dst_pin);
            if (!sets_flags && !is_sub && shift_type == 0 && imm6 <= 3u && rn != 31u && rm != 31u) {
                const Reg r1 = ReadGuestRegRef(e, rn, RAX, is64);
                const Reg r2 = ReadGuestRegRef(e, rm, RCX, is64);
                e.LeaIndexedScale(direct ? dst_pin : RAX, r1, r2, imm6, 0, is64);
                if (!direct) StoreGuestReg(e, rd, RAX, true);
                continue;
            }
            if (direct) {
                if (rd == rn && imm6 == 0) {
                    const Reg rhs = ReadGuestRegRef(e, rm, RCX, is64);
                    if (is_sub) e.Sub(dst_pin, rhs, is64);
                    else e.Add(dst_pin, rhs, is64);
                    continue;
                }
                if (is_sub && imm6 == 0 && rd != rm) {
                    LoadGuestReg(e, dst_pin, rn, is64);
                    e.Sub(dst_pin, ReadGuestRegRef(e, rm, RCX, is64), is64);
                    continue;
                }
            }

            LoadGuestReg(e, RAX, rn, is64);
            LoadGuestReg(e, RCX, rm, is64);
            if (imm6 != 0) {
                if (shift_type == 0) e.ShlImm(RCX, imm6, is64);
                else if (shift_type == 1) e.ShrImm(RCX, imm6, is64);
                else if (shift_type == 2) e.SarImm(RCX, imm6, is64);
                else e.RorImm(RCX, imm6, is64);
            }
            if (is_sub) e.Sub(RAX, RCX, is64);
            else e.Add(RAX, RCX, is64);
            if (sets_flags) CaptureFlags(e, is_sub);
            StoreGuestReg(e, rd, RAX, true);
            continue;
        }

        // 15. ADD / ADDS / SUB / SUBS (extended register: 0x0B200000)
        if ((insn & 0x1FE00000u) == 0x0B200000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0;
            const bool sets_flags = ((insn >> 29) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t option = (insn >> 13) & 7u;
            const uint8_t shift = static_cast<uint8_t>((insn >> 10) & 7u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            LoadGuestReg(e, RAX, rn, is64, true);
            LoadGuestReg(e, RCX, rm, is64);
            ApplyExtend(e, RCX, option, shift, is64);
            if (is_sub) e.Sub(RAX, RCX, is64);
            else e.Add(RAX, RCX, is64);
            if (sets_flags) CaptureFlags(e, is_sub);
            StoreGuestReg(e, rd, RAX, true, !sets_flags);
            continue;
        }

        // 16. Logical shifted register: AND/BIC/ORR/ORN/EOR/EON/ANDS/BICS
        if ((insn & 0x1F000000u) == 0x0A000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t shift_type = (insn >> 22) & 3u;
            const bool invert = ((insn >> 21) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imm6 = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            // Fast path for MOV Rd, Rm (ORR Rd, XZR, Rm)
            if (opc == 1 && !invert && imm6 == 0 && rn == 31) {
                const Reg src = ReadGuestRegRef(e, rm, RAX, is64);
                StoreGuestReg(e, rd, src, is64);
                continue;
            }
            Reg dst_pin{};
            if (opc != 3 && !invert && imm6 == 0 && rd == rn && GetPinnedReg(rd, false, &dst_pin)) {
                const Reg rhs = ReadGuestRegRef(e, rm, RCX, is64);
                if (opc == 0) e.And(dst_pin, rhs, is64);
                else if (opc == 1) e.Or(dst_pin, rhs, is64);
                else e.Xor(dst_pin, rhs, is64);
                continue;
            }

            LoadGuestReg(e, RAX, rn, is64);
            LoadGuestReg(e, RCX, rm, is64);
            if (imm6 != 0) {
                if (shift_type == 0) e.ShlImm(RCX, imm6, is64);
                else if (shift_type == 1) e.ShrImm(RCX, imm6, is64);
                else if (shift_type == 2) e.SarImm(RCX, imm6, is64);
                else e.RorImm(RCX, imm6, is64);
            }
            if (invert) e.Not(RCX, is64);
            if (opc == 0 || opc == 3) e.And(RAX, RCX, is64);
            else if (opc == 1) e.Or(RAX, RCX, is64);
            else e.Xor(RAX, RCX, is64);
            if (opc == 3) CaptureFlags(e, false);
            StoreGuestReg(e, rd, RAX, true);
            continue;
        }

        // 17. MADD / MSUB / MUL
        if ((insn & 0x7FE00000u) == 0x1B000000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            Reg mul_pin{};
            if (ra == 31 && !is_sub && GetPinnedReg(rd, false, &mul_pin)) {
                if (rd == rn) {
                    e.Imul(mul_pin, ReadGuestRegRef(e, rm, RCX, is64), is64);
                } else if (rd == rm) {
                    e.Imul(mul_pin, ReadGuestRegRef(e, rn, RCX, is64), is64);
                } else {
                    LoadGuestReg(e, mul_pin, rn, is64);
                    e.Imul(mul_pin, ReadGuestRegRef(e, rm, RCX, is64), is64);
                }
                continue;
            }
            LoadGuestReg(e, RAX, rn, is64);
            e.Imul(RAX, ReadGuestRegRef(e, rm, RCX, is64), is64);
            if (ra != 31) {
                LoadGuestReg(e, RDX, ra, is64);
                if (is_sub) {
                    e.Sub(RDX, RAX, is64);
                    e.Mov(RAX, RDX, is64);
                } else {
                    e.Add(RAX, RDX, is64);
                }
            } else if (is_sub) {
                e.Neg(RAX, is64);
            }
            StoreGuestReg(e, rd, RAX, is64);
            continue;
        }

        // 17b. UMULH (0x9BC07C00) / UMADDL (0x9BA00000) / SMADDL (0x9B200000)
        if ((insn & 0xFFE0FC00u) == 0x9BC07C00u) { // UMULH Xd, Xn, Xm -> high 64 bits in RDX
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            LoadGuestReg(e, RAX, rn, true);
            LoadGuestReg(e, RCX, rm, true);
            e.MulRax(RCX, true); // RDX:RAX = RAX * RCX
            StoreGuestReg(e, rd, RDX, true);
            continue;
        }
        if ((insn & 0xFF600000u) == 0x9B200000u) { // SMADDL/SMSUBL (bit23=0) & UMADDL/UMSUBL (bit23=1)
            const bool is_unsigned = ((insn >> 23) & 1u) != 0;
            const bool is_sub = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            LoadGuestReg(e, RAX, rn, false);
            LoadGuestReg(e, RCX, rm, false);
            if (!is_unsigned) {
                e.Movsx32To64(RAX, RAX);
                e.Movsx32To64(RCX, RCX);
            }
            e.Imul(RAX, RCX, true);
            if (ra != 31) {
                LoadGuestReg(e, RDX, ra, true);
                if (is_sub) { e.Sub(RDX, RAX, true); e.Mov(RAX, RDX, true); }
                else { e.Add(RAX, RDX, true); }
            } else if (is_sub) {
                e.Neg(RAX, true);
            }
            StoreGuestReg(e, rd, RAX, true);
            continue;
        }
        // 17c. SMULH / UMULH (64x64 -> upper 64 bits)
        if ((insn & 0xFF60FC00u) == 0x9B407C00u) {
            const bool is_unsigned = ((insn >> 23) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            LoadGuestReg(e, RAX, rn, true);
            LoadGuestReg(e, RCX, rm, true);
            if (is_unsigned) e.MulRax(RCX, true);
            else e.ImulRax(RCX, true);
            StoreGuestReg(e, rd, RDX, true);
            continue;
        }

        // 17d. EXTR / ROR (immediate): 0x13800000 / 0x93C00000
        if ((insn & 0x7FA00000u) == 0x13800000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint8_t imms = static_cast<uint8_t>((insn >> 10) & 63u);
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imms == 0) {
                LoadGuestReg(e, RAX, rm, is64);
            } else {
                LoadGuestReg(e, RAX, rm, is64);
                e.ShrImm(RAX, imms, is64);
                LoadGuestReg(e, RCX, rn, is64);
                e.ShlImm(RCX, static_cast<uint8_t>((is64 ? 64u : 32u) - imms), is64);
                e.Or(RAX, RCX, is64);
            }
            StoreGuestReg(e, rd, RAX, is64);
            continue;
        }

        // 18. Data processing 2-source (UDIV/SDIV/LSLV/LSRV/ASRV/RORV)
        if ((insn & 0x5FE00000u) == 0x1AC00000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t op2 = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            LoadGuestReg(e, RAX, rn, is64);
            LoadGuestReg(e, RCX, rm, is64);
            if (op2 == 2 || op2 == 3) {
                e.Test(RCX, RCX, is64);
                const size_t nonzero = e.JccRel32Placeholder(CC_NE);
                e.Xor(RAX, RAX, false);
                const size_t done = e.JmpRel32Placeholder();
                e.PatchRel32(nonzero, e.Size());
                if (op2 == 2) {
                    e.Xor(RDX, RDX, false);
                    e.DivRax(RCX, is64);
                } else {
                    // x / -1 == -x; avoids x86 #DE on INT_MIN / -1 (ARM returns INT_MIN).
                    e.CmpImm32(RCX, -1, is64);
                    const size_t not_m1 = e.JccRel32Placeholder(CC_NE);
                    e.Neg(RAX, is64);
                    const size_t done_neg = e.JmpRel32Placeholder();
                    e.PatchRel32(not_m1, e.Size());
                    if (is64) e.Cqo();
                    else e.Cdq();
                    e.IdivRax(RCX, is64);
                    e.PatchRel32(done_neg, e.Size());
                }
                e.PatchRel32(done, e.Size());
                StoreGuestReg(e, rd, RAX, is64);
                continue;
            }
            if (op2 == 8) { e.ShlCl(RAX, is64); StoreGuestReg(e, rd, RAX, is64); continue; }
            if (op2 == 9) { e.ShrCl(RAX, is64); StoreGuestReg(e, rd, RAX, is64); continue; }
            if (op2 >= 16 && op2 <= 23) { // CRC32B/H/W/X (16..19) & CRC32CB/CH/CW/CX (20..23)
                const uint32_t sz_and_c = op2 - 16u;
                const uint32_t sz = sz_and_c & 3u;
                const bool is_c = (sz_and_c & 4u) != 0u;
                const uint32_t nbytes = 1u << sz;
                LoadGuestReg(e, RAX, rn, false);
                LoadGuestReg(e, RCX, rm, sz == 3u);
                if (is_c) {
                    // Hardware SSE4.2 CRC32C (Castagnoli poly 0x82F63B78)
                    e.Crc32(RAX, RCX, nbytes);
                    e.Mov(RAX, RAX, false);
                } else {
                    // Inline Sarwate IEEE 802.3 CRC32 table lookup (zero XMM flush, zero C++ call)
                    e.MovImm64(R8, reinterpret_cast<uint64_t>(GetCrc32IeeeTable()));
                    for (uint32_t b = 0; b < nbytes; ++b) {
                        e.Mov(RDX, RCX, false);
                        e.Xor(RDX, RAX, false);
                        e.AndImm32(RDX, 0xFF, false);
                        e.ShlImm(RDX, 2, false);
                        e.ShrImm(RAX, 8, false);
                        e.LoadIndexed32(RDX, R8, RDX, 0);
                        e.Xor(RAX, RDX, false);
                        if (b + 1u < nbytes) {
                            e.ShrImm(RCX, 8, sz == 3u);
                        }
                    }
                }
                StoreGuestReg(e, rd, RAX, false);
                continue;
            }
            if (op2 == 10) { e.SarCl(RAX, is64); StoreGuestReg(e, rd, RAX, is64); continue; }
            if (op2 == 11) { e.RorCl(RAX, is64); StoreGuestReg(e, rd, RAX, is64); continue; }
        }

        // 19. Data processing 1-source: RBIT / REV16 / REV32 / REV / CLZ / CLS (0x5AC00000)
        if ((insn & 0x5FFF0000u) == 0x5AC00000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0) { // RBIT
                LoadGuestReg(e, RAX, rn, is64);
                e.Bswap(RAX, is64);
                // Swap 4-bit nibbles, 2-bit pairs, 1-bit pairs within each byte
                const uint64_t masks[3] = {
                    0x0F0F0F0F0F0F0F0Full, 0x3333333333333333ull, 0x5555555555555555ull};
                const uint8_t shifts[3] = {4, 2, 1};
                for (int s = 0; s < 3; ++s) {
                    e.MovImm64(R8, is64 ? masks[s] : (masks[s] & 0xFFFFFFFFull));
                    e.Mov(RDX, RAX, is64);
                    e.And(RDX, R8, is64);
                    e.ShlImm(RDX, shifts[s], is64);
                    e.ShrImm(RAX, shifts[s], is64);
                    e.And(RAX, R8, is64);
                    e.Or(RAX, RDX, is64);
                }
                StoreGuestReg(e, rd, RAX, is64);
                continue;
            }
            if (opc == 1) { // REV16
                LoadGuestReg(e, RAX, rn, is64);
                e.MovImm64(R8, is64 ? 0x00FF00FF00FF00FFull : 0x00FF00FFull);
                e.Mov(RDX, RAX, is64);
                e.And(RDX, R8, is64);
                e.ShlImm(RDX, 8, is64);
                e.ShrImm(RAX, 8, is64);
                e.And(RAX, R8, is64);
                e.Or(RAX, RDX, is64);
                StoreGuestReg(e, rd, RAX, is64);
                continue;
            }
            if (opc == 2 || opc == 3) { // REV32 / REV
                LoadGuestReg(e, RAX, rn, is64);
                if (opc == 2 && is64) {
                    e.Bswap(RAX, true);
                    e.Mov(RDX, RAX, true);
                    e.ShrImm(RAX, 32, true);
                    e.ShlImm(RDX, 32, true);
                    e.Or(RAX, RDX, true);
                } else {
                    e.Bswap(RAX, opc == 3 && is64);
                }
                StoreGuestReg(e, rd, RAX, is64);
                continue;
            }
            if (opc == 4) { // CLZ
                const Reg src = ReadGuestRegRef(e, rn, RAX, is64);
                e.Lzcnt(RCX, src, is64);
                StoreGuestReg(e, rd, RCX, is64);
                continue;
            }
            if (opc == 5) { // CLS
                LoadGuestReg(e, RAX, rn, is64);
                e.Mov(RDX, RAX, is64);
                e.SarImm(RDX, is64 ? 63 : 31, is64);
                e.Xor(RAX, RDX, is64);
                e.Lzcnt(RCX, RAX, is64);
                e.SubImm32(RCX, 1, is64);
                StoreGuestReg(e, rd, RCX, is64);
                continue;
            }
        }

        // 20. UBFM / SBFM
        if ((insn & 0x1F800000u) == 0x13000000u) {
            const bool is64 = (insn >> 31) != 0;
            const uint32_t opc = (insn >> 29) & 3u;
            const uint32_t immr = (insn >> 16) & 63u;
            const uint32_t imms = (insn >> 10) & 63u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t width = is64 ? 64u : 32u;

            if (opc == 0 || opc == 2) {
                Reg dst_pin{};
                const bool has_pin = (rd != 31u) && GetPinnedReg(rd, false, &dst_pin);
                if (opc == 2 && immr == 0 && (imms == 7 || imms == 15)) {
                    const Reg src = ReadGuestRegRef(e, rn, RAX, false);
                    const Reg dst = has_pin ? dst_pin : RAX;
                    if (imms == 7) e.Movzx8To32(dst, src);
                    else e.Movzx16To32(dst, src);
                    if (!has_pin) StoreGuestReg(e, rd, RAX, false);
                    continue;
                }
                if (opc == 0 && immr == 0 && is64 && (imms == 7 || imms == 15 || imms == 31)) {
                    const Reg src = ReadGuestRegRef(e, rn, RAX, false);
                    const Reg dst = has_pin ? dst_pin : RAX;
                    if (imms == 7) e.Movsx8To64(dst, src);
                    else if (imms == 15) e.Movsx16To64(dst, src);
                    else e.Movsx32To64(dst, src);
                    if (!has_pin) StoreGuestReg(e, rd, RAX, true);
                    continue;
                }
                if (has_pin && rd == rn && (imms == width - 1 || imms + 1 == immr)) {
                    if (imms == width - 1) {
                        if (opc == 0) e.SarImm(dst_pin, static_cast<uint8_t>(immr), is64);
                        else e.ShrImm(dst_pin, static_cast<uint8_t>(immr), is64);
                    } else {
                        e.ShlImm(dst_pin, static_cast<uint8_t>(width - immr), is64);
                    }
                    continue;
                }
                LoadGuestReg(e, RAX, rn, is64);
                if (imms == width - 1) {
                    if (opc == 0) e.SarImm(RAX, static_cast<uint8_t>(immr), is64);
                    else e.ShrImm(RAX, static_cast<uint8_t>(immr), is64);
                } else if (imms + 1 == immr) {
                    e.ShlImm(RAX, static_cast<uint8_t>(width - immr), is64);
                } else if (immr == 0) {
                    const uint8_t shift = static_cast<uint8_t>(width - 1 - imms);
                    e.ShlImm(RAX, shift, is64);
                    if (opc == 0) e.SarImm(RAX, shift, is64);
                    else e.ShrImm(RAX, shift, is64);
                } else if (imms >= immr) {
                    const uint8_t lsh = static_cast<uint8_t>(width - 1 - imms);
                    const uint8_t rsh = static_cast<uint8_t>(lsh + immr);
                    e.ShlImm(RAX, lsh, is64);
                    if (opc == 0) e.SarImm(RAX, rsh, is64);
                    else e.ShrImm(RAX, rsh, is64);
                } else {
                    // General UBFIZ / SBFIZ (imms < immr): low (imms+1) bits shifted left by (width-immr)
                    const uint8_t lsb = static_cast<uint8_t>(width - immr);
                    const uint8_t bits = static_cast<uint8_t>(imms + 1);
                    if (opc == 0) {
                        // SBFIZ: sign-extend low `bits` bits, then shift left by `lsb`
                        const uint8_t lsh = static_cast<uint8_t>(width - bits);
                        e.ShlImm(RAX, lsh, is64);
                        e.SarImm(RAX, static_cast<uint8_t>(lsh - lsb), is64);
                    } else {
                        const uint64_t mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                        e.MovImm64(RCX, mask);
                        e.And(RAX, RCX, is64);
                        e.ShlImm(RAX, lsb, is64);
                    }
                }
                StoreGuestReg(e, rd, RAX, is64);
                continue;
            } else if (opc == 1) { // BFM (BFI / BFXIL)
                LoadGuestReg(e, RAX, rn, is64);
                LoadGuestReg(e, RDX, rd, is64);
                if (imms >= immr) { // BFXIL: insert Rn[imms:immr] into Rd[bits-1:0]
                    const uint32_t bits = imms - immr + 1;
                    const uint64_t mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                    if (immr > 0) e.ShrImm(RAX, static_cast<uint8_t>(immr), is64);
                    e.MovImm64(RCX, mask);
                    e.And(RAX, RCX, is64);
                    e.MovImm64(RCX, is64 ? ~mask : static_cast<uint32_t>(~mask));
                    e.And(RDX, RCX, is64);
                    e.Or(RDX, RAX, is64);
                } else { // BFI: insert Rn[imms:0] into Rd[lsb+bits-1:lsb]
                    const uint32_t lsb = width - immr;
                    const uint32_t bits = imms + 1;
                    const uint64_t raw_mask = (bits == 64) ? ~0ull : ((1ull << bits) - 1ull);
                    const uint64_t shifted_mask = raw_mask << lsb;
                    e.MovImm64(RCX, raw_mask);
                    e.And(RAX, RCX, is64);
                    e.ShlImm(RAX, static_cast<uint8_t>(lsb), is64);
                    e.MovImm64(RCX, is64 ? ~shifted_mask : static_cast<uint32_t>(~shifted_mask));
                    e.And(RDX, RCX, is64);
                    e.Or(RDX, RAX, is64);
                }
                StoreGuestReg(e, rd, RDX, is64);
                continue;
            }
        }

        // 21. CSEL / CSINC / CSINV / CSNEG
        if ((insn & 0x1FE00800u) == 0x1A800000u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_inv = ((insn >> 30) & 1u) != 0;
            const bool is_inc = ((insn >> 10) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;

            LoadGuestReg(e, R8, rn, is64);
            LoadGuestReg(e, R10, rm, is64);
            if (is_inv && is_inc) e.Neg(R10, is64);
            else if (is_inv) e.Not(R10, is64);
            else if (is_inc) e.AddImm32(R10, 1, is64);
            e.Cmovcc(EmitCondition(e, cond), R10, R8, is64);
            StoreGuestReg(e, rd, R10, is64);
            continue;
        }

        // 21b. CCMP / CCMN (register & immediate: 0x1A400000 / 0x1A400800)
        if ((insn & 0x1FE00410u) == 0x1A400000u && ((insn >> 29) & 1u) == 1u) {
            const bool is64 = (insn >> 31) != 0;
            const bool is_sub = ((insn >> 30) & 1u) != 0; // 1=CCMP, 0=CCMN
            const bool is_imm = ((insn >> 11) & 1u) != 0;
            const uint32_t rm_or_imm5 = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t nzcv_imm = insn & 15u;

            const auto cc = EmitCondition(e, cond);
            const size_t use_imm = e.JccRel32Placeholder(static_cast<Cc>(cc ^ 1u));
            LoadGuestReg(e, RAX, rn, is64);
            if (is_imm) {
                if (is_sub) e.SubImm32(RAX, static_cast<int32_t>(rm_or_imm5), is64);
                else e.AddImm32(RAX, static_cast<int32_t>(rm_or_imm5), is64);
            } else {
                LoadGuestReg(e, RCX, rm_or_imm5, is64);
                if (is_sub) e.Sub(RAX, RCX, is64);
                else e.Add(RAX, RCX, is64);
            }
            CaptureFlags(e, is_sub);
            const size_t done = e.JmpRel32Placeholder();
            e.PatchRel32(use_imm, e.Size());
            e.StoreImm32(R14, kOffJitFlags, PackJitFlags(nzcv_imm << 28));
            e.PatchRel32(done, e.Size());
            continue;
        }

        // 22. LDR literal (PC-relative 32/64-bit / LDRSW)
        if ((insn & 0x3B000000u) == 0x18000000u) {
            const uint32_t opc = (insn >> 30) & 3u;
            const int64_t rel = SignExtend((insn >> 5) & 0x7FFFFu, 19);
            const uint64_t target_va = pc + static_cast<uint64_t>(rel * 4);
            const uint32_t rt = insn & 31u;
            e.MovImm64(RCX, target_va);
            if (((insn >> 26) & 1u) != 0) {
                // SIMD&FP literal: opc 0/1/2 = S/D/Q into Vt, upper bits zeroed (was decoded as the GPR form).
                if (opc == 2) {
                    e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                    EmitStoreV128(e, rt, XMM0);
                    continue;
                } else if (opc < 2) {
                    if (opc == 1) e.LoadIndexed64(RAX, R15, RCX, 0);
                    else e.LoadIndexed32(RAX, R15, RCX, 0);
                    EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    continue;
                }
            } else if (opc == 0) {
                e.LoadIndexed32(RAX, R15, RCX, 0);
                StoreGuestReg(e, rt, RAX, false);
                continue;
            } else if (opc == 1) {
                e.LoadIndexed64(RAX, R15, RCX, 0);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            } else if (opc == 2) {
                e.LoadIndexed32Sx64(RAX, R15, RCX, 0);
                StoreGuestReg(e, rt, RAX, true);
                continue;
            }
        }

        // 23. LDP / STP (32/64-bit & 128-bit Q-reg)
        if ((insn & 0x3A000000u) == 0x28000000u) {
            const uint32_t opc = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t mode = (insn >> 23) & 3u;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const int32_t imm7 = static_cast<int32_t>(SignExtend((insn >> 15) & 0x7Fu, 7));
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec && (opc == 0 || opc == 2 || (opc == 1 && is_load))) {
                const bool is64 = (opc == 2);
                const bool is_sw = (opc == 1);
                const int32_t elem = is64 ? 8 : 4;
                const int32_t off = imm7 * elem;

                const bool no_wb = (mode == 0 || mode == 2);
                const Reg base_r = no_wb ? ReadGuestRegRef(e, rn, RCX, true, true) : RCX;
                if (!no_wb) LoadGuestReg(e, RCX, rn, true, true);
                if (mode == 3) {
                    e.AddImm32(RCX, off, true);
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                const int32_t disp0 = no_wb ? off : 0;
                if (is_load) {
                    emit_read_watch(base_r, disp0, rn);
                    Reg p0{}, p1{};
                    const bool d0 = (rt != 31u) && GetPinnedReg(rt, false, &p0) && p0 != base_r;
                    const Reg dst0 = d0 ? p0 : RAX;
                    const bool d1 = (rt2 != 31u) && GetPinnedReg(rt2, false, &p1) && p1 != base_r && p1 != dst0;
                    const Reg dst1 = d1 ? p1 : RDX;
                    if (is64) {
                        e.LoadIndexed64(dst0, R15, base_r, disp0);
                        e.LoadIndexed64(dst1, R15, base_r, disp0 + 8);
                    } else if (is_sw) {
                        e.LoadIndexed32Sx64(dst0, R15, base_r, disp0);
                        e.LoadIndexed32Sx64(dst1, R15, base_r, disp0 + 4);
                    } else {
                        e.LoadIndexed32(dst0, R15, base_r, disp0);
                        e.LoadIndexed32(dst1, R15, base_r, disp0 + 4);
                    }
                    if (!d0) StoreGuestReg(e, rt, RAX, true);
                    if (!d1) StoreGuestReg(e, rt2, RDX, true);
                } else {
                    const Reg v0 = ReadGuestRegRef(e, rt, RAX, is64);
                    const Reg v1 = ReadGuestRegRef(e, rt2, RDX, is64);
                    if (is64) {
                        e.StoreIndexed64(R15, base_r, disp0, v0);
                        e.StoreIndexed64(R15, base_r, disp0 + 8, v1);
                    } else {
                        e.StoreIndexed32(R15, base_r, disp0, v0);
                        e.StoreIndexed32(R15, base_r, disp0 + 4, v1);
                    }
                    emit_dirty_for_insn(idx, base_r, disp0, is64 ? 16u : 8u, rn);
                }
                if (mode == 1) {
                    e.AddImm32(RCX, off, true);
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                continue;
            } else if (is_vec && (opc == 0 || opc == 1 || opc == 2)) { // 32/64/128-bit S/D/Q LDP/STP
                const int32_t elem = (opc == 0) ? 4 : (opc == 1 ? 8 : 16);
                const int32_t off = imm7 * elem;
                Reg base_r = RCX;
                if (mode == 0 || mode == 2) {
                    base_r = ReadGuestRegRef(e, rn, RCX, true, true);
                } else {
                    LoadGuestReg(e, RCX, rn, true, true);
                    if (mode == 3) {
                        e.AddImm32(RCX, off, true);
                        StoreGuestReg(e, rn, RCX, true, true);
                    }
                }
                const int32_t disp0 = (mode == 0 || mode == 2) ? off : 0;
                if (opc == 2) {
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        EmitFastLoadV128(e, rt, R15, base_r, disp0);
                        EmitFastLoadV128(e, rt2, R15, base_r, disp0 + 16);
                    } else {
                        EmitFastStoreV128(e, R15, base_r, disp0, rt);
                        EmitFastStoreV128(e, R15, base_r, disp0 + 16, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 32u, rn);
                    }
                } else if (opc == 1) { // 64-bit D-reg
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        EmitFastLoadVd(e, rt, R15, base_r, disp0);
                        EmitFastLoadVd(e, rt2, R15, base_r, disp0 + 8);
                    } else {
                        EmitFastStoreVd(e, R15, base_r, disp0, rt);
                        EmitFastStoreVd(e, R15, base_r, disp0 + 8, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 16u, rn);
                    }
                } else { // 32-bit S-reg
                    if (is_load) {
                        emit_read_watch(base_r, disp0, rn);
                        EmitFastLoadVs(e, rt, R15, base_r, disp0);
                        EmitFastLoadVs(e, rt2, R15, base_r, disp0 + 4);
                    } else {
                        EmitFastStoreVs(e, R15, base_r, disp0, rt);
                        EmitFastStoreVs(e, R15, base_r, disp0 + 4, rt2);
                        emit_dirty_for_insn(idx, base_r, disp0, 8u, rn);
                    }
                }
                if (mode == 1) {
                    e.AddImm32(RCX, off, true);
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                continue;
            }
        }

        // 24. LDR / STR (unsigned offset: GPR 8/16/32/64 & SIMD Q 128-bit)
        if ((insn & 0x3B000000u) == 0x39000000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const uint32_t imm12 = (insn >> 10) & 0xFFFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            const Reg base_idx = ReadGuestRegRef(e, rn, RCX, true, true);
            if (!is_vec) {
                const int32_t disp = static_cast<int32_t>(imm12 << size);
                if (opc == 0) { // STR
                    const Reg val = ReadGuestRegRef(e, rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, base_idx, disp, val);
                    else if (size == 2) e.StoreIndexed32(R15, base_idx, disp, val);
                    else if (size == 1) e.StoreIndexed16(R15, base_idx, disp, val);
                    else e.StoreIndexed8(R15, base_idx, disp, val);
                    emit_dirty_for_insn(idx, base_idx, disp, 1u << size, rn);
                    continue;
                } else if (opc == 1) { // LDR (unsigned) — load directly into pinned dst when possible
                    emit_read_watch(base_idx, disp, rn);
                    Reg dst = RAX;
                    Reg pinned{};
                    const bool direct = (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, base_idx, disp);
                    else if (size == 2) e.LoadIndexed32(dst, R15, base_idx, disp);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, base_idx, disp);
                    else e.LoadIndexed8Zx(dst, R15, base_idx, disp);
                    if (!direct) StoreGuestReg(e, rt, RAX, true);
                    continue;
                } else if (opc == 2 || opc == 3) { // LDRSW / LDRSH / LDRSB
                    emit_read_watch(base_idx, disp, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX;
                    Reg pinned{};
                    const bool direct = is64_dst && (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, base_idx, disp);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, base_idx, disp);
                    else if (size == 0) e.LoadIndexed8Sx64(dst, R15, base_idx, disp);
                    if (!direct) StoreGuestReg(e, rt, RAX, is64_dst);
                    continue;
                }
            } else if (size == 0 && (opc == 2 || opc == 3)) {
                const int32_t disp = static_cast<int32_t>(imm12 << 4);
                if (opc == 3) {
                    emit_read_watch(base_idx, disp, rn);
                    EmitFastLoadV128(e, rt, R15, base_idx, disp);
                } else {
                    EmitFastStoreV128(e, R15, base_idx, disp, rt, false);
                    emit_dirty_for_insn(idx, base_idx, disp, 16u, rn);
                }
                continue;
            } else if (opc == 0 || opc == 1) {
                // Scalar FP/SIMD LDR/STR B (8-bit) / H (16-bit) / S (32-bit) / D (64-bit)
                const int32_t disp = static_cast<int32_t>(imm12 << size);
                if (opc == 1) {
                    emit_read_watch(base_idx, disp, rn);
                    if (size == 3) { EmitFastLoadVd(e, rt, R15, base_idx, disp); }
                    else if (size == 2) { EmitFastLoadVs(e, rt, R15, base_idx, disp); }
                    else {
                        if (size == 1) e.LoadIndexed16Zx(RAX, R15, base_idx, disp);
                        else e.LoadIndexed8Zx(RAX, R15, base_idx, disp);
                        EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    }
                } else {
                    if (size == 3) {
                        EmitFastStoreVd(e, R15, base_idx, disp, rt, false);
                        emit_dirty_for_insn(idx, base_idx, disp, 8u, rn);
                    } else if (size == 2) {
                        EmitFastStoreVs(e, R15, base_idx, disp, rt, false);
                        emit_dirty_for_insn(idx, base_idx, disp, 4u, rn);
                    } else if (size == 1) {
                        EmitLoadV32ToGpr(e, RAX, rt);
                        e.StoreIndexed16(R15, base_idx, disp, RAX);
                        emit_dirty_for_insn(idx, base_idx, disp, 2u, rn);
                    } else {
                        EmitLoadV32ToGpr(e, RAX, rt);
                        e.StoreIndexed8(R15, base_idx, disp, RAX);
                        emit_dirty_for_insn(idx, base_idx, disp, 1u, rn);
                    }
                }
                continue;
            }
        }

        // 25. LDUR / STUR / LDR / STR pre-index & post-index (0x38000000, bit 21 == 0)
        if ((insn & 0x3B200000u) == 0x38000000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const int32_t imm9 = static_cast<int32_t>(SignExtend((insn >> 12) & 0x1FFu, 9));
            const uint32_t mode = (insn >> 10) & 3u; // 0=unscaled, 1=post, 3=pre
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec && (mode == 0 || mode == 1 || mode == 3)) {
                const Reg base_r = (mode == 0) ? ReadGuestRegRef(e, rn, RCX, true, true) : RCX;
                if (mode != 0) LoadGuestReg(e, RCX, rn, true, true);
                if (mode == 3) {
                    e.AddImm32(RCX, imm9, true);
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                const int32_t disp = (mode == 0) ? imm9 : 0;
                if (opc == 0) {
                    const Reg val = ReadGuestRegRef(e, rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, base_r, disp, val);
                    else if (size == 2) e.StoreIndexed32(R15, base_r, disp, val);
                    else if (size == 1) e.StoreIndexed16(R15, base_r, disp, val);
                    else e.StoreIndexed8(R15, base_r, disp, val);
                    emit_dirty_for_insn(idx, base_r, disp, 1u << size, rn);
                } else if (opc == 1) {
                    emit_read_watch(base_r, disp, rn);
                    Reg dst = RAX, pinned{};
                    const bool direct = (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, base_r, disp);
                    else if (size == 2) e.LoadIndexed32(dst, R15, base_r, disp);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, base_r, disp);
                    else e.LoadIndexed8Zx(dst, R15, base_r, disp);
                    if (!direct) StoreGuestReg(e, rt, RAX, true);
                } else {
                    emit_read_watch(base_r, disp, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX, pinned{};
                    const bool direct = is64_dst && (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, base_r, disp);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, base_r, disp);
                    else e.LoadIndexed8Sx64(dst, R15, base_r, disp);
                    if (!direct) StoreGuestReg(e, rt, RAX, is64_dst);
                }
                if (mode == 1) {
                    e.AddImm32(RCX, imm9, true);
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                continue;
            } else if (is_vec && (mode == 0 || mode == 1 || mode == 3)) {
                const bool is_q = (size == 0 && (opc == 2 || opc == 3));
                const bool is_bhsd = (opc == 0 || opc == 1);
                if (is_q || is_bhsd) {
                    const Reg base_r = (mode == 0) ? ReadGuestRegRef(e, rn, RCX, true, true) : RCX;
                    if (mode != 0) LoadGuestReg(e, RCX, rn, true, true);
                    if (mode == 3) {
                        e.AddImm32(RCX, imm9, true);
                        StoreGuestReg(e, rn, RCX, true, true);
                    }
                    const int32_t disp = (mode == 0) ? imm9 : 0;
                    if (is_q) {
                        if (opc == 3) {
                            emit_read_watch(base_r, disp, rn);
                            EmitFastLoadV128(e, rt, R15, base_r, disp);
                        } else {
                            EmitFastStoreV128(e, R15, base_r, disp, rt, false);
                            emit_dirty_for_insn(idx, base_r, disp, 16u, rn);
                        }
                    } else if (opc == 1) {
                        emit_read_watch(base_r, disp, rn);
                        if (size == 3) EmitFastLoadVd(e, rt, R15, base_r, disp);
                        else if (size == 2) EmitFastLoadVs(e, rt, R15, base_r, disp);
                        else {
                            if (size == 1) e.LoadIndexed16Zx(RAX, R15, base_r, disp);
                            else e.LoadIndexed8Zx(RAX, R15, base_r, disp);
                            EmitStoreGprToV64ZeroHi(e, rt, RAX);
                        }
                    } else {
                        if (size == 3) EmitFastStoreVd(e, R15, base_r, disp, rt, false);
                        else if (size == 2) EmitFastStoreVs(e, R15, base_r, disp, rt, false);
                        else if (size == 1) {
                            EmitLoadV32ToGpr(e, RAX, rt);
                            e.StoreIndexed16(R15, base_r, disp, RAX);
                        } else {
                            EmitLoadV32ToGpr(e, RAX, rt);
                            e.StoreIndexed8(R15, base_r, disp, RAX);
                        }
                        emit_dirty_for_insn(idx, base_r, disp, 1u << size, rn);
                    }
                    if (mode == 1) {
                        e.AddImm32(RCX, imm9, true);
                        StoreGuestReg(e, rn, RCX, true, true);
                    }
                    continue;
                }
            }
        }


        // 26. LDR / STR register offset ([Xn, Xm/Wm, extend/LSL]: 0x38200800)
        if ((insn & 0x3B200C00u) == 0x38200800u) {
            const uint32_t size = (insn >> 30) & 3u;
            const bool is_vec = ((insn >> 26) & 1u) != 0;
            const uint32_t opc = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t option = (insn >> 13) & 7u;
            const bool scale = ((insn >> 12) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            if (!is_vec) {
                if (option == 3u) {
                    const Reg r1 = ReadGuestRegRef(e, rn, RCX, true, true);
                    const Reg r2 = ReadGuestRegRef(e, rm, RDX, true);
                    e.LeaIndexedScale(RCX, r1, r2, scale ? static_cast<uint8_t>(size) : 0u, 0, true);
                } else {
                    LoadGuestReg(e, RCX, rn, true, true);
                    LoadGuestReg(e, RDX, rm, true);
                    ApplyExtend(e, RDX, option, scale ? static_cast<uint8_t>(size) : 0, true);
                    e.Add(RCX, RDX, true);
                }
                if (opc == 0) {
                    const Reg val = ReadGuestRegRef(e, rt, RAX, size == 3);
                    if (size == 3) e.StoreIndexed64(R15, RCX, 0, val);
                    else if (size == 2) e.StoreIndexed32(R15, RCX, 0, val);
                    else if (size == 1) e.StoreIndexed16(R15, RCX, 0, val);
                    else e.StoreIndexed8(R15, RCX, 0, val);
                    if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size);
                } else if (opc == 1) {
                    emit_read_watch(RCX, 0, rn);
                    Reg dst = RAX, pinned{};
                    const bool direct = (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 3) e.LoadIndexed64(dst, R15, RCX, 0);
                    else if (size == 2) e.LoadIndexed32(dst, R15, RCX, 0);
                    else if (size == 1) e.LoadIndexed16Zx(dst, R15, RCX, 0);
                    else e.LoadIndexed8Zx(dst, R15, RCX, 0);
                    if (!direct) StoreGuestReg(e, rt, RAX, true);
                } else {
                    emit_read_watch(RCX, 0, rn);
                    const bool is64_dst = (opc == 2);
                    Reg dst = RAX, pinned{};
                    const bool direct = is64_dst && (rt != 31u) && GetPinnedReg(rt, false, &pinned);
                    if (direct) dst = pinned;
                    if (size == 2) e.LoadIndexed32Sx64(dst, R15, RCX, 0);
                    else if (size == 1) e.LoadIndexed16Sx64(dst, R15, RCX, 0);
                    else e.LoadIndexed8Sx64(dst, R15, RCX, 0);
                    if (!direct) StoreGuestReg(e, rt, RAX, is64_dst);
                }
                continue;
            } else {
                const bool is_load = (opc & 1u) != 0;
                const bool is_q = (size == 0 && (opc >> 1) == 1);
                const uint8_t shift_amt = scale ? (is_q ? 4 : static_cast<uint8_t>(size)) : 0;
                LoadGuestReg(e, RCX, rn, true, true);
                LoadGuestReg(e, RDX, rm, true);
                ApplyExtend(e, RDX, option, shift_amt, true);
                e.Add(RCX, RDX, true);
                if (is_load) emit_read_watch(RCX, 0, rn);
                if (is_q) {
                    if (is_load) EmitFastLoadV128(e, rt, R15, RCX, 0);
                    else EmitFastStoreV128(e, R15, RCX, 0, rt, (rn != 31u) ? track_dirty : 0u);
                } else if (size == 3) {
                    if (is_load) {
                        e.LoadIndexed64(RAX, R15, RCX, 0);
                        EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    } else {
                        EmitLoadV64ToGpr(e, RAX, rt);
                        e.StoreIndexed64(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 8u);
                    }
                } else if (size == 2) {
                    if (is_load) {
                        e.LoadIndexed32(RAX, R15, RCX, 0);
                        EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    } else {
                        EmitLoadV32ToGpr(e, RAX, rt);
                        e.StoreIndexed32(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 4u);
                    }
                } else if (size == 1) {
                    if (is_load) {
                        e.LoadIndexed16Zx(RAX, R15, RCX, 0);
                        EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    } else {
                        EmitLoadV32ToGpr(e, RAX, rt);
                        e.StoreIndexed16(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 2u);
                    }
                } else {
                    if (is_load) {
                        e.LoadIndexed8Zx(RAX, R15, RCX, 0);
                        EmitStoreGprToV64ZeroHi(e, rt, RAX);
                    } else {
                        EmitLoadV32ToGpr(e, RAX, rt);
                        e.StoreIndexed8(R15, RCX, 0, RAX);
                        if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u);
                    }
                }
                continue;
            }
        }

        // 27a. Load-Acquire / Store-Release: LDAR/LDARB/LDARH, STLR/STLRB/STLRH, LDAPR/LDAPRB/LDAPRH, LDAPUR/STLUR
        if ((insn & 0x3FFFFC00u) == 0x08DFFC00u || (insn & 0x3FFFFC00u) == 0x38BFC000u) {
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            if (size == 3) e.LoadIndexed64(RAX, R15, RCX, 0);
            else if (size == 2) e.LoadIndexed32(RAX, R15, RCX, 0);
            else if (size == 1) e.LoadIndexed16Zx(RAX, R15, RCX, 0);
            else e.LoadIndexed8Zx(RAX, R15, RCX, 0);
            StoreGuestReg(e, rt, RAX, true);
            continue;
        }
        if ((insn & 0x3FFFFC00u) == 0x089FFC00u) {
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            LoadGuestReg(e, RAX, rt, size == 3);
            if (size == 3) e.StoreIndexed64(R15, RCX, 0, RAX);
            else if (size == 2) e.StoreIndexed32(R15, RCX, 0, RAX);
            else if (size == 1) e.StoreIndexed16(R15, RCX, 0, RAX);
            else e.StoreIndexed8(R15, RCX, 0, RAX);
            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << size);
            e.Mfence();
            continue;
        }
        if ((insn & 0x3F200C00u) == 0x19000000u) { // LDAPUR* / STLUR*
            const uint32_t size = (insn >> 30) & 3u;
            const uint32_t opc = (insn >> 22) & 3u;
            const int32_t imm9 = static_cast<int32_t>(SignExtend((insn >> 12) & 0x1FFu, 9));
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            if (opc == 0) {
                LoadGuestReg(e, RAX, rt, size == 3);
                if (size == 3) e.StoreIndexed64(R15, RCX, imm9, RAX);
                else if (size == 2) e.StoreIndexed32(R15, RCX, imm9, RAX);
                else if (size == 1) e.StoreIndexed16(R15, RCX, imm9, RAX);
                else e.StoreIndexed8(R15, RCX, imm9, RAX);
                if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, imm9, 1u << size);
                e.Mfence();
            } else if (opc == 1) {
                emit_read_watch(RCX, imm9, rn);
                if (size == 3) e.LoadIndexed64(RAX, R15, RCX, imm9);
                else if (size == 2) e.LoadIndexed32(RAX, R15, RCX, imm9);
                else if (size == 1) e.LoadIndexed16Zx(RAX, R15, RCX, imm9);
                else e.LoadIndexed8Zx(RAX, R15, RCX, imm9);
                StoreGuestReg(e, rt, RAX, true);
            } else {
                emit_read_watch(RCX, imm9, rn);
                const bool is64_dst = (opc == 2);
                if (size == 2) e.LoadIndexed32Sx64(RAX, R15, RCX, imm9);
                else if (size == 1) e.LoadIndexed16Sx64(RAX, R15, RCX, imm9);
                else e.LoadIndexed8Sx64(RAX, R15, RCX, imm9);
                StoreGuestReg(e, rt, RAX, is64_dst);
            }
            continue;
        }

        // 27-. LDXRB / LDAXRB / LDXRH / LDAXRH and STXRB / STLXRB / STXRH / STLXRH. These used to fall
        //      through to "unhandled insn" and halt the thread. Bit 23 is checked, so LDAR*/STLR* and
        //      LDLAR*/STLLR* (decoded in 27a) never land here.
        if ((insn & 0x3FFF0000u) == 0x085F0000u && ((insn >> 30) < 2)) {
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            EmitLoadExclusiveNarrow(e, insn >> 30);
            StoreGuestReg(e, rt, RAX, false);
            continue;
        }
        if ((insn & 0x3FE00000u) == 0x08000000u && ((insn >> 30) < 2)) {
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            LoadGuestReg(e, RDX, rt, false);
            EmitStoreExclusiveNarrow(e, insn >> 30, track_dirty);
            StoreGuestReg(e, rs, R8, false);
            continue;
        }

        // 27. LDXR / LDAXR / STXR / STLXR
        if ((insn & 0x3F7F0000u) == 0x085F0000u && ((insn >> 30) >= 2)) {
            const bool is64 = ((insn >> 30) & 3u) == 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            emit_read_watch(RCX, 0, rn);
            if (is64) e.LoadIndexed64(RAX, R15, RCX, 0);
            else e.LoadIndexed32(RAX, R15, RCX, 0);
            e.Store64(R14, kOffExclAddr, RCX);
            e.Store64(R14, kOffExclVal, RAX);
            e.StoreImm32(R14, kOffExclValid, 1);
            StoreGuestReg(e, rt, RAX, is64);
            continue;
        }
        if ((insn & 0x3FE00000u) == 0x08000000u && ((insn >> 30) >= 2)) {
            const bool is64 = ((insn >> 30) & 3u) == 3u;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            LoadGuestReg(e, RDX, rt, is64);
            e.Load32(R8, R14, kOffExclValid);
            e.Test(R8, R8, false);
            const size_t j_invalid = e.JccRel32Placeholder(CC_E);
            e.Load64(R8, R14, kOffExclAddr);
            e.Cmp(R8, RCX, true);
            const size_t j_addr_mismatch = e.JccRel32Placeholder(CC_NE);
            e.Load64(RAX, R14, kOffExclVal);
            e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
            e.Setcc(CC_NE, R8);
            e.Movzx8To32(R8, R8);
            EmitMarkDirtyPage(e, track_dirty, RCX, 0, is64 ? 8u : 4u, RAX, R10);
            const size_t j_done = e.JmpRel32Placeholder();
            e.PatchRel32(j_invalid, e.Size());
            e.PatchRel32(j_addr_mismatch, e.Size());
            e.MovImm32(R8, 1);
            e.PatchRel32(j_done, e.Size());
            e.StoreImm32(R14, kOffExclValid, 0);
            StoreGuestReg(e, rs, R8, false);
            continue;
        }

        // 27p. LDXP / LDAXP and STXP / STLXP (32- and 64-bit register pairs). These used to fall through to
        //      "unhandled insn" and halt the thread.
        if ((insn & 0xBFFF0000u) == 0x887F0000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            EmitLoadExclusivePair(e, is64);
            StoreGuestReg(e, rt2, RDX, is64); // second register first: a 32-bit StoreGuestReg may rewrite its source
            StoreGuestReg(e, rt, RAX, is64);
            continue;
        }
        if ((insn & 0xBFE00000u) == 0x88200000u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rt2 = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, R8, rn, true, true);
            if (is64) {
                LoadGuestReg(e, R10, rt, true);
                LoadGuestReg(e, RCX, rt2, true);
            } else {
                LoadGuestReg(e, R10, rt, false);
                LoadGuestReg(e, RCX, rt2, false);
                e.ShlImm(RCX, 32);
                e.Or(R10, RCX);
            }
            EmitStoreExclusivePair(e, is64, track_dirty);
            StoreGuestReg(e, rs, R8, false);
            continue;
        }

        // 27b. ARMv8.1 LSE Atomics: LDADD/LDCLR/LDEOR/LDSET/LDSMAX/LDSMIN/LDUMAX/LDUMIN/SWP (8/16/32/64) & CAS/CASAL
        if ((insn & 0x3F200C00u) == 0x38200000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc <= 8u) {
                const uint32_t sz = (insn >> 30) & 3u;
                const bool is64 = (sz == 3u);
                const uint32_t rs = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rt = insn & 31u;
                LoadGuestReg(e, RCX, rn, true, true);
                LoadGuestReg(e, R8, rs, is64);
                if (opc == 1) e.Not(R8, is64); // LDCLR: old & ~rs
                if (sz == 3) e.LoadIndexed64(RAX, R15, RCX, 0);
                else if (sz == 2) e.LoadIndexed32(RAX, R15, RCX, 0);
                else if (sz == 1) e.LoadIndexed16Zx(RAX, R15, RCX, 0);
                else e.LoadIndexed8Zx(RAX, R15, RCX, 0);
                const size_t retry = e.Size();
                if (opc == 8) {
                    e.Mov(RDX, R8, is64); // SWP
                } else if (opc <= 3) {
                    e.Mov(RDX, RAX, is64);
                    if (opc == 0) e.Add(RDX, R8, is64);      // LDADD
                    else if (opc == 1) e.And(RDX, R8, is64); // LDCLR
                    else if (opc == 2) e.Xor(RDX, R8, is64); // LDEOR
                    else e.Or(RDX, R8, is64);                // LDSET
                } else {
                    // LDSMAX (4), LDSMIN (5), LDUMAX (6), LDUMIN (7)
                    const bool is_signed = (opc == 4u || opc == 5u);
                    const Cc pick_rs = (opc == 4u) ? CC_L : (opc == 5u) ? CC_G : (opc == 6u) ? CC_B : CC_A;
                    if (sz == 0) {
                        if (is_signed) {
                            e.Movsx8To64(RDX, RAX);
                            e.Movsx8To64(R10, R8);
                        } else {
                            e.Movzx8To32(RDX, RAX);
                            e.Movzx8To32(R10, R8);
                        }
                        e.Cmp(RDX, R10, is_signed);
                        e.Cmovcc(pick_rs, RDX, R10, is_signed);
                    } else if (sz == 1) {
                        if (is_signed) {
                            e.Movsx16To64(RDX, RAX);
                            e.Movsx16To64(R10, R8);
                        } else {
                            e.Movzx16To32(RDX, RAX);
                            e.Movzx16To32(R10, R8);
                        }
                        e.Cmp(RDX, R10, is_signed);
                        e.Cmovcc(pick_rs, RDX, R10, is_signed);
                    } else {
                        e.Mov(RDX, RAX, is64);
                        e.Cmp(RAX, R8, is64);
                        e.Cmovcc(pick_rs, RDX, R8, is64);
                    }
                }
                if (sz == 0) e.LockCmpxchgIndexed8(R15, RCX, RDX);
                else if (sz == 1) e.LockCmpxchgIndexed16(R15, RCX, RDX);
                else e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
                const size_t j_retry = e.JccRel32Placeholder(CC_NE);
                e.PatchRel32(j_retry, retry);
                if (sz == 0) e.Movzx8To32(RAX, RAX);
                else if (sz == 1) e.Movzx16To32(RAX, RAX);
                StoreGuestReg(e, rt, RAX, is64);
                EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << sz);
                continue;
            }
        }
        // CAS(B/H/W/X)(A)(L): [31:30]=size(0=8,1=16,2=32,3=64), [29:23]=0010001, [21]=1, [14:10]=11111
        if ((insn & 0x3FA07C00u) == 0x08A07C00u) {
            const uint32_t sz = (insn >> 30) & 3u;
            const bool is64 = (sz == 3u);
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            LoadGuestReg(e, RCX, rn, true, true);
            LoadGuestReg(e, RAX, rs, is64);
            LoadGuestReg(e, RDX, rt, is64);
            if (sz == 0) {
                e.LockCmpxchgIndexed8(R15, RCX, RDX);
                e.Movzx8To32(RAX, RAX);
            } else if (sz == 1) {
                e.LockCmpxchgIndexed16(R15, RCX, RDX);
                e.Movzx16To32(RAX, RAX);
            } else {
                e.LockCmpxchgIndexed(R15, RCX, RDX, is64);
            }
            StoreGuestReg(e, rs, RAX, is64);
            EmitMarkDirtyPage(e, track_dirty, RCX, 0, 1u << sz);
            continue;
        }
        // CASP(A)(L) (32-bit / 64-bit pair): [31]=0, [30]=sz(0=32-bit pair, 1=64-bit pair),
        // [29:23]=0010000, [21]=1, [14:10]=11111
        if ((insn & 0xBFA07C00u) == 0x08207C00u) {
            const bool is64 = ((insn >> 30) & 1u) != 0;
            const uint32_t rs = (insn >> 16) & 31u;
            const uint32_t rs2 = (rs + 1u) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            const uint32_t rt2 = (rt + 1u) & 31u;
            LoadGuestReg(e, R8, rn, true, true);
            if (is64) {
                LoadGuestReg(e, RAX, rs, true);
                LoadGuestReg(e, RDX, rs2, true);
                LoadGuestReg(e, R10, rt, true);
                LoadGuestReg(e, RCX, rt2, true);
                e.Push(RBX);
                e.Mov(RBX, R10, true);
                e.LockCmpxchg16bIndexed(R15, R8);
                e.Pop(RBX);
                StoreGuestReg(e, rs, RAX, true);
                StoreGuestReg(e, rs2, RDX, true);
            } else {
                LoadGuestReg(e, RAX, rs, false);
                LoadGuestReg(e, RCX, rs2, false);
                e.ShlImm(RCX, 32, true);
                e.Or(RAX, RCX, true);
                LoadGuestReg(e, RDX, rt, false);
                LoadGuestReg(e, RCX, rt2, false);
                e.ShlImm(RCX, 32, true);
                e.Or(RDX, RCX, true);
                e.LockCmpxchgIndexed(R15, R8, RDX, true);
                e.Mov(RDX, RAX, true);
                e.ShrImm(RDX, 32, true);
                StoreGuestReg(e, rs, RAX, false);
                StoreGuestReg(e, rs2, RDX, false);
            }
            EmitMarkDirtyPage(e, track_dirty, R8, 0, is64 ? 16u : 8u, RAX, RDX);
            continue;
        }

        // 28a. Scalar FP S/D/H: FMUL/FDIV/FADD/FSUB/FMAX/FMIN/FMAXNM/FMINNM/FNMUL (0x1E200800 / 0x1E600800 / 0x1EE00800)
        if ((insn & 0xFF200C00u) == 0x1E200800u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t op = (insn >> 12) & 0xFu;
            if (ftype == 3u && op <= 8u) {
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                continue;
            }
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype <= 1u && op <= 8) { // 0=FMUL,1=FDIV,2=FADD,3=FSUB,4=FMAX,5=FMIN,6=FMAXNM,7=FMINNM,8=FNMUL
                if (op <= 3) {
                    if (is_d) {
                        const Xmm xn = ReadVdRef(e, rn, XMM0);
                        const Xmm xm = ReadVdRef(e, rm, XMM1);
                        if (op == 0) e.Vmulsd(XMM0, xn, xm);
                        else if (op == 1) e.Vdivsd(XMM0, xn, xm);
                        else if (op == 2) e.Vaddsd(XMM0, xn, xm);
                        else e.Vsubsd(XMM0, xn, xm);
                        if (rd < kNumPinnedV) {
                            e.MovqXmm(PinnedV(rd), XMM0);
                        } else {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        }
                    } else {
                        const Xmm xn = ReadVsRef(e, rn, XMM0);
                        const Xmm xm = ReadVsRef(e, rm, XMM1);
                        if (op == 0) e.Vmulss(XMM0, xn, xm);
                        else if (op == 1) e.Vdivss(XMM0, xn, xm);
                        else if (op == 2) e.Vaddss(XMM0, xn, xm);
                        else e.Vsubss(XMM0, xn, xm);
                        const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                        e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                    continue;
                }
                if (is_d) {
                    if (op == 8) {
                        const Xmm xn = ReadVdRef(e, rn, XMM0);
                        const Xmm xm = ReadVdRef(e, rm, XMM1);
                        e.Vmulsd(XMM0, xn, xm);
                    } else {
                        EmitLoadVd(e, XMM0, rn);
                        EmitLoadVd(e, XMM1, rm);
                        EmitScalarFpMinMax(e, true, op == 4 || op == 6, op >= 6);
                    }
                } else {
                    if (op == 8) {
                        const Xmm xn = ReadVsRef(e, rn, XMM0);
                        const Xmm xm = ReadVsRef(e, rm, XMM1);
                        e.Vmulss(XMM0, xn, xm);
                    } else {
                        EmitLoadVs(e, XMM0, rn);
                        EmitLoadVs(e, XMM1, rm);
                        EmitScalarFpMinMax(e, false, op == 4 || op == 6, op >= 6);
                    }
                }
                if (op == 8) {
                    e.MovXmmToGpr(RAX, XMM0, is_d);
                    e.MovImm64(RCX, is_d ? 0x8000000000000000ull : 0x80000000ull);
                    e.Xor(RAX, RCX, is_d);
                    EmitStoreGprToV64ZeroHi(e, rd, RAX);
                } else {
                    EmitStoreV128(e, rd, XMM0);
                }
                continue;
            }
        }

        // 28a2. Scalar FP 3-source: FMADD / FMSUB / FNMADD / FNMSUB (S/D: 0x1F000000..0x1F600000, H: 0x1FC00000)
        if ((insn & 0xFFC00000u) == 0x1FC00000u) {
            e.Push(RDI); e.Push(RSI); e.Push(R11);
            EmitStateArg(e); e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
            continue;
        }
        if ((insn & 0xFF800000u) == 0x1F000000u) {
            const bool is_d = ((insn >> 22) & 1u) != 0;
            const bool o1 = ((insn >> 21) & 1u) != 0;
            const bool o0 = ((insn >> 15) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t ra = (insn >> 10) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const bool direct_d = (rd < kNumPinnedV && rd != rn && rd != rm);
            const Xmm xa = direct_d ? PinnedV(rd) : XMM2;
            if (is_d) {
                const Xmm xn = ReadVdRef(e, rn, XMM0);
                const Xmm xm = ReadVdRef(e, rm, XMM1);
                EmitLoadVd(e, xa, ra);
                if (!o1 && !o0) e.Vfmadd231sd(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231sd(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231sd(xa, xn, xm);
                else e.Vfmsub231sd(xa, xn, xm);
            } else {
                const Xmm xn = ReadVsRef(e, rn, XMM0);
                const Xmm xm = ReadVsRef(e, rm, XMM1);
                EmitLoadVs(e, xa, ra);
                if (!o1 && !o0) e.Vfmadd231ss(xa, xn, xm);
                else if (!o1 && o0) e.Vfnmadd231ss(xa, xn, xm);
                else if (o1 && !o0) e.Vfnmsub231ss(xa, xn, xm);
                else e.Vfmsub231ss(xa, xn, xm);
            }
            if (!direct_d) EmitStoreV128(e, rd, XMM2);
            continue;
        }

        // 28b. Scalar FP: SCVTF/UCVTF (GPR -> S/D/H), FCVT* (S/D/H -> GPR), FMOV (GPR <-> S/D/H/D[1])
        if ((insn & 0x7F20FC00u) == 0x1E200000u) {
            const bool sf = ((insn >> 31) & 1u) != 0;
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rmode_op = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (ftype == 2u && sf && (rmode_op == 0x0Eu || rmode_op == 0x0Fu)) {
                // FMOV Xd, Vn.D[1] (0x0E) / FMOV Vd.D[1], Xn (0x0F)
                if (rmode_op == 0x0Eu) {
                    if (rd != 31u) {
                        const Xmm xs = ReadVRef128(e, rn, XMM0);
                        e.Pextrq(RAX, xs, 1);
                        StoreGuestReg(e, rd, RAX, true);
                    }
                } else {
                    LoadGuestReg(e, RAX, rn, true);
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                    e.Pinsrq(xd, RAX, 1);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                continue;
            }
            if (ftype == 3u) {
                if (rmode_op == 0x07u) { // FMOV Hd, Wn/Xn
                    LoadGuestReg(e, RAX, rn, sf);
                    e.Movzx16To32(RAX, RAX);
                    EmitStoreGprToV64ZeroHi(e, rd, RAX);
                    continue;
                }
                if (rmode_op == 0x06u) { // FMOV Wd/Xd, Hn
                    if (rd != 31u) {
                        EmitLoadV32ToGpr(e, RAX, rn);
                        e.Movzx16To32(RAX, RAX);
                        StoreGuestReg(e, rd, RAX, sf);
                    }
                    continue;
                }
                if (rmode_op == 0x02u || rmode_op == 0x03u) { // SCVTF / UCVTF Hd, Wn/Xn
                    if (rn != 31u) {
                        LoadGuestReg(e, RAX, rn, true);
                        e.Store64(R14, kOffX(rn), RAX);
                    }
                    e.Push(RDI); e.Push(RSI); e.Push(R11);
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
                    EmitFlushPinnedV(e);
                    e.CallReg(RAX);
                    EmitReloadPinnedV(e);
                    e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                    continue;
                }
                if (rmode_op == 0x00u || rmode_op == 0x01u || rmode_op == 0x04u || rmode_op == 0x05u ||
                    rmode_op == 0x08u || rmode_op == 0x09u || rmode_op == 0x10u || rmode_op == 0x11u ||
                    rmode_op == 0x18u || rmode_op == 0x19u) {
                    e.Push(RDI); e.Push(RSI); e.Push(R11);
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt));
                    EmitFlushPinnedV(e);
                    e.CallReg(RAX);
                    EmitReloadPinnedV(e);
                    e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                    StoreGuestReg(e, rd, RAX, sf);
                    continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x02 || rmode_op == 0x03)) { // SCVTF (2) / UCVTF (3)
                LoadGuestReg(e, RAX, rn, sf);
                if (rmode_op == 0x03 && sf) { // Exact IEEE-754 UCVTF S/D, Xn (bit-exact sticky rounding for >= 2^63)
                    e.Xorps(XMM0, XMM0);
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    if (is_d) { e.Cvtsi2sd(XMM0, RAX, true); e.Addsd(XMM0, XMM0); }
                    else { e.Cvtsi2ss(XMM0, RAX, true); e.Addss(XMM0, XMM0); }
                    e.PatchRel32(j_done, e.Size());
                    EmitStoreV128(e, rd, XMM0);
                    continue;
                }
                e.Xorps(XMM0, XMM0);
                if (rmode_op == 0x03 && !sf) {
                    // 32-bit unsigned -> zero-extended in RAX, convert as 64-bit signed!
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, true);
                    else e.Cvtsi2ss(XMM0, RAX, true);
                } else {
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, sf);
                    else e.Cvtsi2ss(XMM0, RAX, sf);
                }
                EmitStoreV128(e, rd, XMM0);
                continue;
            }
            if (ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x04 || rmode_op == 0x08 || rmode_op == 0x10 || rmode_op == 0x18 ||
                (!sf && (rmode_op == 0x01 || rmode_op == 0x05 || rmode_op == 0x09 || rmode_op == 0x11 || rmode_op == 0x19)))) {
                // Fast native FCVT{N,A,P,M,Z}{S,U} (S/D -> W/X signed, or S/D -> W unsigned) with exact overflow/NaN fallback
                if (is_d) EmitLoadVd(e, XMM0, rn);
                else EmitLoadVs(e, XMM0, rn);
                const uint32_t rmode = rmode_op >> 1;
                if (rmode == 0x0u) { // N (ties to even)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x8); else e.Roundss(XMM0, XMM0, 0x8);
                } else if (rmode == 0x4u) { // P (+inf / ceil)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0xA); else e.Roundss(XMM0, XMM0, 0xA);
                } else if (rmode == 0x8u) { // M (-inf / floor)
                    if (is_d) e.Roundsd(XMM0, XMM0, 0x9); else e.Roundss(XMM0, XMM0, 0x9);
                } else if (rmode == 0x2u) { // A (ties away from zero: trunc(x + copysign(nextafter(0.5, 0), x)))
                    if (is_d) {
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0xB);
                    } else {
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Pand(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0xB);
                    }
                }
                if ((rmode_op & 1u) == 0u) { // Signed W/X
                    if (is_d) e.Cvttsd2si(RAX, XMM0, sf);
                    else e.Cvttss2si(RAX, XMM0, sf);
                    if (sf) {
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                    e.Push(RDI); e.Push(RSI); e.Push(R11);
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt));
                    EmitFlushPinnedV(e);
                    e.CallReg(RAX);
                    EmitReloadPinnedV(e);
                    e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                    e.PatchRel32(j_ok, e.Size());
                    StoreGuestReg(e, rd, RAX, sf);
                    continue;
                } else { // Unsigned W
                    if (is_d) e.Cvttsd2si(RAX, XMM0, true);
                    else e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    const size_t j_ok = e.JccRel32Placeholder(CC_E);
                    e.Push(RDI); e.Push(RSI); e.Push(R11);
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt));
                    EmitFlushPinnedV(e);
                    e.CallReg(RAX);
                    EmitReloadPinnedV(e);
                    e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                    e.PatchRel32(j_ok, e.Size());
                    StoreGuestReg(e, rd, RAX, false);
                    continue;
                }
            }
            if (ftype <= 1u && (rmode_op == 0x00 || rmode_op == 0x01 || rmode_op == 0x04 || rmode_op == 0x05 ||
                rmode_op == 0x08 || rmode_op == 0x09 || rmode_op == 0x10 || rmode_op == 0x11 ||
                rmode_op == 0x18 || rmode_op == 0x19)) {
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFpToInt));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                StoreGuestReg(e, rd, RAX, sf);
                continue;
            }
            if (ftype <= 1u && rmode_op == 0x07) { // FMOV S/D, W/X
                const Reg rsrc = ReadGuestRegRef(e, rn, RAX, is_d);
                if (rd < kNumPinnedV) {
                    e.MovGprToXmm(PinnedV(rd), rsrc, is_d); // MOVD/MOVQ zeroes upper 96/64 bits!
                } else {
                    if (!is_d && rsrc != RAX) {
                        e.Mov(RAX, rsrc, false);
                        e.Store64(R14, kOffVMem(rd), RAX);
                    } else {
                        e.Store64(R14, kOffVMem(rd), rsrc);
                    }
                    e.StoreImm32(R14, kOffVMem(rd) + 8, 0);
                    e.StoreImm32(R14, kOffVMem(rd) + 12, 0);
                }
                continue;
            }
            if (ftype <= 1u && rmode_op == 0x06) { // FMOV W/X, S/D
                if (rd == 31u) continue;
                Reg pinned_d{};
                if (rn < kNumPinnedV && GetPinnedReg(rd, false, &pinned_d)) {
                    e.MovXmmToGpr(pinned_d, PinnedV(rn), is_d);
                } else {
                    if (is_d) EmitLoadV64ToGpr(e, RAX, rn);
                    else EmitLoadV32ToGpr(e, RAX, rn);
                    StoreGuestReg(e, rd, RAX, is_d);
                }
                continue;
            }
        }

        // 28c. Scalar FP: FCMP S/D/H (reg & zero) -> sets ARMv8 NZCV
        if ((insn & 0xFF20FC07u) == 0x1E202000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                continue;
            }
            if (ftype <= 1u) {
            const bool is_d = (ftype == 1u);
            const bool cmp_zero = ((insn >> 3) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            if (is_d) {
                const Xmm lhs = ReadVdRef(e, rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); e.Ucomisd(lhs, XMM1); }
                else { e.Ucomisd(lhs, ReadVdRef(e, rm, XMM1)); }
            } else {
                const Xmm lhs = ReadVsRef(e, rn, XMM0);
                if (cmp_zero) { e.Xorps(XMM1, XMM1); e.Ucomiss(lhs, XMM1); }
                else { e.Ucomiss(lhs, ReadVsRef(e, rm, XMM1)); }
            }
            // Map x86 UCOMIS flags (ZF, CF, PF) -> ARMv8 NZCV:
            //   Equal (ZF=1, PF=0):       Z=1, C=1 (0x60000000)
            //   Less  (CF=1, ZF=0, PF=0): N=1      (0x80000000)
            //   Greater (CF=0, ZF=0):     C=1      (0x20000000)
            //   Unordered (PF=1):         C=1, V=1 (0x30000000)
            e.MovImm32(RAX, PackJitFlags(0x20000000u)); // default: Greater (C=1)
            e.MovImm32(R8, PackJitFlags(0x80000000u));  // Less (N=1)
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));  // Equal (Z=1, C=1)
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u)); // Unordered (C=1, V=1)
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            continue;
            }
        }

        // 28c2. Scalar FP: FCCMP / FCCMPE S/D/H (0x1E200400 / 0x1E600400 / 0x1EE00400)
        if ((insn & 0xFF200C00u) == 0x1E200400u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            if (ftype == 3u) {
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                continue;
            }
            if (ftype <= 1u) {
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t nzcv_imm = insn & 15u;
            const auto cc = EmitCondition(e, cond);
            const size_t use_imm = e.JccRel32Placeholder(static_cast<Cc>(cc ^ 1u));
            if (is_d) {
                EmitLoadVd(e, XMM0, rn);
                EmitLoadVd(e, XMM1, rm);
                e.Ucomisd(XMM0, XMM1);
            } else {
                EmitLoadVs(e, XMM0, rn);
                EmitLoadVs(e, XMM1, rm);
                e.Ucomiss(XMM0, XMM1);
            }
            e.MovImm32(RAX, PackJitFlags(0x20000000u));
            e.MovImm32(R8, PackJitFlags(0x80000000u));
            e.Cmovcc(CC_B, RAX, R8, false);
            e.MovImm32(RCX, PackJitFlags(0x60000000u));
            e.Cmovcc(CC_E, RAX, RCX, false);
            e.MovImm32(R10, PackJitFlags(0x30000000u));
            e.Cmovcc(CC_P, RAX, R10, false);
            e.Store32(R14, kOffJitFlags, RAX);
            const size_t done = e.JmpRel32Placeholder();
            e.PatchRel32(use_imm, e.Size());
            e.StoreImm32(R14, kOffJitFlags, PackJitFlags(nzcv_imm << 28));
            e.PatchRel32(done, e.Size());
            continue;
            }
        }

        // 28. NEON 2S/4S/2D FP: FADD / FSUB / FMUL / FDIV / FMLA / FMLS / FMAX / FMIN / FMAXNM / FMINNM / FADDP(4S) / FCMEQ / FCMGE / FCMGT
        if ((insn & 0x9F200400u) == 0x0E200400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op_key = insn & 0xBFE0FC00u;

            bool handled = true;
            if ((op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u) && is_q) {
                const Xmm xn = ReadVRef128(e, rn, XMM0);
                const Xmm xm = ReadVRef128(e, rm, XMM1);
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (EmitLoadV128(e, XMM2, rd), XMM2);
                if (op_key == 0x0E20CC00u) e.Vfmadd231ps(xd, xn, xm);
                else e.Vfnmadd231ps(xd, xn, xm);
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                continue;
            }
            if ((op_key == 0x0E20D400u || op_key == 0x0EA0D400u ||
                 op_key == 0x2E20DC00u || op_key == 0x2E20FC00u) && is_q) {
                const Xmm xn = ReadVRef128(e, rn, XMM0);
                const Xmm xm = ReadVRef128(e, rm, XMM1);
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (op_key == 0x0E20D400u) e.Vaddps(xd, xn, xm);
                else if (op_key == 0x0EA0D400u) e.Vsubps(xd, xn, xm);
                else if (op_key == 0x2E20DC00u) e.Vmulps(xd, xn, xm);
                else e.Vdivps(xd, xn, xm);
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                continue;
            }
            if (op_key == 0x0E20D400u || op_key == 0x0EA0D400u || op_key == 0x2E20DC00u ||
                op_key == 0x2E20FC00u || op_key == 0x0E20CC00u || op_key == 0x0EA0CC00u ||
                op_key == 0x0E20F400u || op_key == 0x0EA0F400u || op_key == 0x0E20C400u ||
                op_key == 0x0EA0C400u || op_key == 0x2E20D400u ||
                op_key == 0x0E20E400u || op_key == 0x2E20E400u || op_key == 0x2EA0E400u ||
                op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u || op_key == 0x2EA0D400u) {
                EmitLoadV128(e, XMM0, rn);
                EmitLoadV128(e, XMM1, rm);
                if (op_key == 0x0E20D400u) { e.Addps(XMM0, XMM1); EmitStoreV128(e, rd, XMM0); }
                else if (op_key == 0x0EA0D400u) { e.Subps(XMM0, XMM1); EmitStoreV128(e, rd, XMM0); }
                else if (op_key == 0x2E20DC00u) { e.Mulps(XMM0, XMM1); EmitStoreV128(e, rd, XMM0); }
                else if (op_key == 0x2E20FC00u) { e.Divps(XMM0, XMM1); EmitStoreV128(e, rd, XMM0); }
                else if (op_key == 0x0E20CC00u) {
                    EmitLoadV128(e, XMM2, rd);
                    e.Vfmadd231ps(XMM2, XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM2);
                } else if (op_key == 0x0EA0CC00u) {
                    EmitLoadV128(e, XMM2, rd);
                    e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM2);
                } else if (op_key == 0x0E20F400u || op_key == 0x0E20C400u) { // FMAX / FMAXNM
                    EmitVectorFpMinMax4S(e, true, op_key == 0x0E20C400u); EmitStoreV128(e, rd, XMM0);
                } else if (op_key == 0x0EA0F400u || op_key == 0x0EA0C400u) { // FMIN / FMINNM
                    EmitVectorFpMinMax4S(e, false, op_key == 0x0EA0C400u); EmitStoreV128(e, rd, XMM0);
                } else if (op_key == 0x2E20D400u) { // FADDP 4S/2S
                    e.Haddps(XMM0, XMM1);
                    if (!is_q) e.Shufps(XMM0, XMM0, 0x08);
                    EmitStoreV128(e, rd, XMM0);
                } else if (op_key == 0x0E20E400u) { // FCMEQ
                    e.Cmpps(XMM0, XMM1, 0); EmitStoreV128(e, rd, XMM0);
                } else if (op_key == 0x2E20E400u) { // FCMGE (rm <= rn)
                    e.Cmpps(XMM1, XMM0, 2); EmitStoreV128(e, rd, XMM1);
                } else if (op_key == 0x2EA0E400u) { // FCMGT (rm < rn)
                    e.Cmpps(XMM1, XMM0, 1); EmitStoreV128(e, rd, XMM1);
                } else if (op_key == 0x0E20FC00u || op_key == 0x0EA0FC00u) { // FRECPS / FRSQRTS
                    if (op_key == 0x0E20FC00u) { // FRECPS: 2.0f - a * b
                        e.MovImm32(RAX, 0x40000000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                    } else { // FRSQRTS: (3.0f - a * b) * 0.5f
                        e.MovImm32(RAX, 0x40400000u);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        e.MovImm32(RAX, 0x3F000000u);
                        e.MovGprToXmm(XMM3, RAX, false);
                        e.Shufps(XMM3, XMM3, 0x00);
                        e.Mulps(XMM2, XMM3);
                    }
                    // Guard 0*inf / inf*0 (ARM returns 2.0f / 1.5f instead of NaN); keep v[rd] untouched on fallback.
                    e.Movdqa(XMM3, XMM2);
                    e.Cmpps(XMM3, XMM2, 3); // UNORD: all-1s in any NaN lane
                    e.Movmskps(RAX, XMM3);
                    if (!is_q) e.AndImm32(RAX, 3, false);
                    e.Test(RAX, RAX, false);
                    const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                    EmitStoreV128(e, rd, XMM2);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_slow, e.Size());
                    e.Push(RDI); e.Push(RSI); e.Push(R11);
                    EmitStateArg(e); e.MovImm32(RSI, insn);
                    e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp));
                    EmitFlushPinnedV(e);
                    e.CallReg(RAX);
                    EmitReloadPinnedV(e);
                    e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                    e.PatchRel32(j_done, e.Size());
                } else { // FABD: |a - b|
                    e.Subps(XMM0, XMM1);
                    e.MovImm32(RAX, 0x7FFFFFFFu);
                    e.MovGprToXmm(XMM2, RAX, false);
                    e.Shufps(XMM2, XMM2, 0x00);
                    e.Andps(XMM0, XMM2);
                    EmitStoreV128(e, rd, XMM0);
                }
                if (!is_q) {
                    EmitZeroVHi64(e, rd);
                }
            } else if (is_q && (op_key == 0x0E60D400u || op_key == 0x0EE0D400u ||
                                op_key == 0x2E60DC00u || op_key == 0x2E60FC00u ||
                                op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u)) {
                const Xmm xn = ReadVRef128(e, rn, XMM0);
                const Xmm xm = ReadVRef128(e, rm, XMM1);
                if (op_key == 0x0E60CC00u || op_key == 0x0EE0CC00u) {
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (EmitLoadV128(e, XMM2, rd), XMM2);
                    if (op_key == 0x0E60CC00u) e.Vfmadd231pd(xd, xn, xm);
                    else e.Vfnmadd231pd(xd, xn, xm);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                } else {
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                    if (op_key == 0x0E60D400u) e.Vaddpd(xd, xn, xm);
                    else if (op_key == 0x0EE0D400u) e.Vsubpd(xd, xn, xm);
                    else if (op_key == 0x2E60DC00u) e.Vmulpd(xd, xn, xm);
                    else e.Vdivpd(xd, xn, xm);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                }
            } else {
                handled = false;
            }
            if (handled) continue;
        }

        // 28d. Scalar FP Immediate: FMOV Sd/Dd/Hd, #imm (0x1E201000 / 0x1E601000 / 0x1EE01000)
        if ((insn & 0xFF201FE0u) == 0x1E201000u && ((insn >> 22) & 3u) != 2u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t imm8 = (insn >> 13) & 0xFFu;
            const uint32_t rd = insn & 31u;
            const uint64_t val = (ftype == 1u) ? VfpExpandImm64(imm8)
                                               : (ftype == 3u ? static_cast<uint64_t>(VfpExpandImm16(imm8))
                                                              : static_cast<uint64_t>(VfpExpandImm32(imm8)));
            e.MovImm64(RAX, val);
            EmitStoreGprToV64ZeroHi(e, rd, RAX);
            continue;
        }

        // 28e. Scalar FP 1-source: FMOV (reg), FABS, FNEG, FSQRT, FCVT (S<->D<->H), FRINT* (0x1E204000) & FCSEL (0x1E200C00)
        if ((insn & 0xFF207C00u) == 0x1E204000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 15) & 0x3Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if ((ftype <= 1u && opc == 7u) ||
                (ftype == 3u && (opc <= 5u || (opc >= 8u && opc <= 15u)))) {
                // FCVT H<->S/D and all scalar FP16 1-source ops (FMOV/FABS/FNEG/FSQRT/FRINT*)
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiScalarFp16));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                continue;
            }
            const bool is_d = (ftype == 1u);
            if (ftype <= 1u && (opc == 3 || (opc == 5 && !is_d) || (opc == 4 && is_d) || (opc >= 8 && opc <= 15))) {
                if (opc == 3) { // FSQRT
                    if (is_d) { EmitLoadVd(e, XMM0, rn); e.Sqrtsd(XMM0, XMM0); }
                    else { EmitLoadVs(e, XMM0, rn); e.Sqrtss(XMM0, XMM0); }
                } else if (opc == 5 && !is_d) { // FCVT Dd, Sn
                    e.Xorps(XMM0, XMM0);
                    EmitLoadVs(e, XMM1, rn);
                    e.Cvtss2sd(XMM0, XMM1);
                } else if (opc == 4 && is_d) { // FCVT Sd, Dn
                    e.Xorps(XMM0, XMM0);
                    EmitLoadVd(e, XMM1, rn);
                    e.Cvtsd2ss(XMM0, XMM1);
                } else if (opc == 12) { // FRINTA (ties away): trunc(x + copysign(nextafter(0.5, 0), x))
                    if (is_d) {
                        EmitLoadVd(e, XMM0, rn);
                        e.MovImm64(RAX, 0x8000000000000000ull);
                        e.MovGprToXmm(XMM1, RAX, true);
                        e.Pand(XMM1, XMM0);
                        e.MovImm64(RAX, 0x3FDFFFFFFFFFFFFFull);
                        e.MovGprToXmm(XMM2, RAX, true);
                        e.Por(XMM1, XMM2);
                        e.Addsd(XMM0, XMM1);
                        e.Roundsd(XMM0, XMM0, 0x0B);
                    } else {
                        EmitLoadVs(e, XMM0, rn);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Andps(XMM1, XMM0);
                        e.MovImm32(RAX, 0x3EFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Por(XMM1, XMM2);
                        e.Addss(XMM0, XMM1);
                        e.Roundss(XMM0, XMM0, 0x0B);
                    }
                } else { // FRINTN(8)/P(9)/M(10)/Z(11)/X(14)/I(15)
                    uint8_t mode = 0x08;
                    if (opc == 9) mode = 0x0A;
                    else if (opc == 10) mode = 0x09;
                    else if (opc == 11) mode = 0x0B;
                    if (is_d) { EmitLoadVd(e, XMM0, rn); e.Roundsd(XMM0, XMM0, mode); }
                    else { EmitLoadVs(e, XMM0, rn); e.Roundss(XMM0, XMM0, mode); }
                }
                EmitStoreV128(e, rd, XMM0);
                continue;
            }
            if (ftype <= 1u && opc <= 2) {
                if (opc == 0) {
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                    if (is_d) EmitLoadVd(e, xd, rn);
                    else EmitLoadVs(e, xd, rn);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    continue;
                }
                const Xmm xn = is_d ? ReadVdRef(e, rn, XMM1) : ReadVsRef(e, rn, XMM1);
                e.Pcmpeqd(XMM2, XMM2);
                if (opc == 1) {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(XMM0, xn, XMM2);
                } else {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(XMM0, xn, XMM2);
                }
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (is_d) e.MovqXmm(xd, XMM0);
                else e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                continue;
            }
        }
        if ((insn & 0xFF200C00u) == 0x1E200C00u && ((insn >> 22) & 3u) != 2u) { // FCSEL Sd/Dd/Hd, Sn/Dn/Hn, Sm/Dm/Hm, cond
            const uint32_t ftype = (insn >> 22) & 3u;
            const bool is_d = (ftype == 1u);
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t cond = (insn >> 12) & 15u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_d) { EmitLoadV64ToGpr(e, R8, rn); EmitLoadV64ToGpr(e, R10, rm); }
            else {
                EmitLoadV32ToGpr(e, R8, rn);
                EmitLoadV32ToGpr(e, R10, rm);
                if (ftype == 3u) { e.Movzx16To32(R8, R8); e.Movzx16To32(R10, R10); }
            }
            e.Cmovcc(EmitCondition(e, cond), R10, R8, is_d);
            EmitStoreGprToV64ZeroHi(e, rd, R10);
            continue;
        }

        // 28f. AdvSIMD Modified Immediate: MOVI / MVNI / ORR / BIC / FMOV (imm)
        // [31]=0, [30]=Q, [29]=op, [28:19]=0111100000, [11:10]=01
        if ((insn & 0x9FF80C00u) == 0x0F000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t abc = (insn >> 16) & 7u;
            const uint32_t cmode = (insn >> 12) & 0xFu;
            const uint32_t defgh = (insn >> 5) & 0x1Fu;
            const uint32_t rd = insn & 31u;
            const uint32_t imm8 = (abc << 5) | defgh;
            const uint64_t imm64 = AdvSimdExpandImm(op, cmode, imm8);

            const bool is_orr = (op == 0 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_bic = (op == 1 && (cmode == 1 || cmode == 3 || cmode == 5 || cmode == 7 || cmode == 9 || cmode == 11));
            const bool is_mvni = (op == 1 && !is_bic && cmode < 14);
            const uint64_t val = is_mvni ? ~imm64 : imm64;

            if (is_orr || is_bic) {
                const Xmm xd_in = ReadVRef128(e, rd, XMM1);
                const Xmm xd_out = (rd < kNumPinnedV && is_q) ? PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(XMM2, RAX, true);
                if (is_q) e.Punpcklqdq(XMM2, XMM2);
                if (is_orr) e.Vpor(xd_out, xd_in, XMM2);
                else e.Vpandn(xd_out, XMM2, xd_in);
                if (!is_q) {
                    if (rd < kNumPinnedV) e.MovqXmm(PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (rd >= kNumPinnedV) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (val == 0ull) {
                if (rd < kNumPinnedV) {
                    e.Pxor(PinnedV(rd), PinnedV(rd));
                } else {
                    e.Pxor(XMM0, XMM0);
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
            } else if (is_q) {
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                e.MovImm64(RAX, val);
                e.MovGprToXmm(xd, RAX, true);
                e.Punpcklqdq(xd, xd);
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
            } else {
                e.MovImm64(RAX, val);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
            }
            continue;
        }

        // 28g. AdvSIMD Bitwise 3-Same: AND/BIC/ORR(MOV)/ORN/EOR/BSL/BIT/BIF (0x0E201C00)
        if ((insn & 0x9F20FC00u) == 0x0E201C00u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t op = (u_bit << 2) | sz; // 0=AND,1=BIC,2=ORR,3=ORN,4=EOR,5=BSL,6=BIT,7=BIF
            if (op == 2 && rn == rm) { // MOV Vd.16B/8B, Vn.16B/8B
                if (is_q) {
                    if (rd < kNumPinnedV && rn < kNumPinnedV) {
                        e.Movdqa(PinnedV(rd), PinnedV(rn));
                    } else if (rd < kNumPinnedV) {
                        e.MovdquLoad(PinnedV(rd), R14, kOffVMem(rn));
                    } else if (rn < kNumPinnedV) {
                        e.MovdquStore(R14, kOffVMem(rd), PinnedV(rn));
                    } else {
                        e.MovdquLoad(XMM0, R14, kOffVMem(rn));
                        e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    }
                } else {
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                    EmitLoadVd(e, xd, rn);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                continue;
            }
            const Xmm xn = ReadVRef128(e, rn, XMM1);
            const Xmm xm = ReadVRef128(e, rm, XMM2);
            const Xmm xd_out = (rd < kNumPinnedV && is_q) ? PinnedV(rd) : XMM0;
            switch (op) {
            case 0: e.Vpand(xd_out, xn, xm); break;             // AND: Rn & Rm
            case 1: e.Vpandn(xd_out, xm, xn); break;            // BIC: (~Rm) & Rn
            case 2: e.Vpor(xd_out, xn, xm); break;              // ORR: Rn | Rm
            case 3:                                             // ORN: Rn | ~Rm
                e.Pcmpeqd(XMM0, XMM0);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpor(xd_out, xn, XMM0);
                break;
            case 4: e.Vpxor(xd_out, xn, xm); break;             // EOR: Rn ^ Rm
            case 5: {                                           // BSL: Rm ^ (Rd & (Rn ^ Rm))
                const Xmm xd_in = ReadVRef128(e, rd, XMM3);
                e.Vpxor(XMM0, xn, xm);
                e.Vpand(XMM0, XMM0, xd_in);
                e.Vpxor(xd_out, XMM0, xm);
                break;
            }
            case 6: {                                           // BIT: Rd ^ (Rm & (Rn ^ Rd))
                const Xmm xd_in = ReadVRef128(e, rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpand(XMM0, XMM0, xm);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            case 7: {                                           // BIF: Rd ^ ((~Rm) & (Rn ^ Rd))
                const Xmm xd_in = ReadVRef128(e, rd, XMM3);
                e.Vpxor(XMM0, xn, xd_in);
                e.Vpandn(XMM0, xm, XMM0);
                e.Vpxor(xd_out, XMM0, xd_in);
                break;
            }
            default: break;
            }
            if (!is_q) {
                if (rd < kNumPinnedV) e.MovqXmm(PinnedV(rd), XMM0);
                else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
            } else if (rd >= kNumPinnedV) {
                e.MovdquStore(R14, kOffVMem(rd), XMM0);
            }
            continue;
        }

        // 28h. AdvSIMD Copy: DUP (general), INS (general), UMOV, SMOV, DUP (element)
        // [31]=0, [30]=Q, [29]=op, [28:21]=01110000, [15]=0, [10]=1
        if ((insn & 0x9FE08400u) == 0x0E000400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t op = (insn >> 29) & 1u;
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 != 0) {
                const uint32_t tz = static_cast<uint32_t>(__builtin_ctz(imm5)); // 0=B, 1=H, 2=S, 3=D
                const uint32_t idx = imm5 >> (tz + 1);
                const int32_t byte_off = static_cast<int32_t>(idx << tz);
                if (op == 0 && imm4 == 1) { // DUP Vd.T, Rn (general)
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                    if (tz == 2) {
                        const Reg rsrc = ReadGuestRegRef(e, rn, RAX, false);
                        e.MovGprToXmm(xd, rsrc, false);
                        if (is_q) {
                            e.Pshufd(xd, xd, 0x00);
                        } else {
                            e.Pshufd(XMM0, xd, 0x00);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        continue;
                    }
                    if (tz == 3) {
                        const Reg rsrc = ReadGuestRegRef(e, rn, RAX, true);
                        e.MovGprToXmm(xd, rsrc, true);
                        if (is_q) e.Punpcklqdq(xd, xd);
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        continue;
                    }
                    LoadGuestReg(e, RAX, rn, false);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    continue;
                }
                if (op == 0 && imm4 == 3) { // INS Vd.T[idx], Rn (general)
                    if (tz == 2 || tz == 3) {
                        const Reg rsrc = ReadGuestRegRef(e, rn, RAX, tz == 3);
                        const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) e.Pinsrd(xd, rsrc, static_cast<uint8_t>(idx));
                        else e.Pinsrq(xd, rsrc, static_cast<uint8_t>(idx));
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        continue;
                    }
                    EmitFlushOneV(e, rd);
                    LoadGuestReg(e, RAX, rn, false);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << bit_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (bit_shift != 0) e.ShlImm(RAX, bit_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + qoff, RCX);
                    EmitReloadOneV(e, rd);
                    continue;
                }
                if (op == 0 && (imm4 == 7 || imm4 == 5)) { // UMOV (7) / SMOV (5)
                    const bool is_signed = (imm4 == 5);
                    const bool is64_dst = is_q;
                    if (rd == 31u) continue;
                    if (!is_signed && (tz == 2 || tz == 3)) {
                        const Xmm xn = ReadVRef128(e, rn, XMM0);
                        Reg pinned_d{};
                        if (GetPinnedReg(rd, false, &pinned_d)) {
                            if (tz == 2) e.Pextrd(pinned_d, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(pinned_d, xn, static_cast<uint8_t>(idx));
                        } else {
                            if (tz == 2) e.Pextrd(RAX, xn, static_cast<uint8_t>(idx));
                            else e.Pextrq(RAX, xn, static_cast<uint8_t>(idx));
                            e.Store64(R14, kOffX(rd), RAX);
                        }
                        continue;
                    }
                    EmitFlushOneV(e, rn);
                    if (tz == 3) {
                        e.Load64(RAX, R14, kOffVMem(rn) + byte_off);
                    } else if (tz == 2) {
                        e.Load32(RAX, R14, kOffVMem(rn) + byte_off);
                        if (is_signed && is64_dst) e.Movsx32To64(RAX, RAX);
                    } else {
                        const int32_t qoff = (byte_off & 8);
                        const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                        e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                        if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                        if (tz == 0) { if (is_signed) e.Movsx8To64(RAX, RAX); else e.Movzx8To32(RAX, RAX); }
                        else { if (is_signed) e.Movsx16To64(RAX, RAX); else e.Movzx16To32(RAX, RAX); }
                    }
                    StoreGuestReg(e, rd, RAX, is64_dst);
                    continue;
                }
                if (op == 0 && imm4 == 0) { // DUP Vd.T, Vn.T[idx] (element)
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = ReadVRef128(e, rn, XMM1);
                        const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                        const uint8_t shuf = (tz == 2)
                                                 ? static_cast<uint8_t>((idx & 3u) * 0x55u)
                                                 : ((idx & 1u) ? 0xEEu : 0x44u);
                        if (is_q) {
                            e.Pshufd(xd, xn, shuf);
                        } else {
                            e.Pshufd(XMM0, xn, shuf);
                            e.MovqXmm(xd, XMM0);
                        }
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        continue;
                    }
                    EmitFlushOneV(e, rn);
                    const int32_t qoff = (byte_off & 8);
                    const uint8_t bit_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + qoff);
                    if (bit_shift != 0) e.ShrImm(RAX, bit_shift, true);
                    if (tz == 0) { e.Movzx8To32(RAX, RAX); e.MovImm64(RCX, 0x0101010101010101ull); e.Imul(RAX, RCX, true); }
                    else { e.Movzx16To32(RAX, RAX); e.MovImm64(RCX, 0x0001000100010001ull); e.Imul(RAX, RCX, true); }
                    const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                    e.MovGprToXmm(xd, RAX, true);
                    if (is_q) e.Punpcklqdq(xd, xd);
                    if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                    continue;
                }
                if (op == 1 && is_q) { // INS Vd.T[dst_idx], Vn.T[src_idx]
                    const uint32_t src_idx = imm4 >> tz;
                    if (tz == 2 || tz == 3) {
                        const Xmm xn = ReadVRef128(e, rn, XMM1);
                        const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (e.MovdquLoad(XMM0, R14, kOffVMem(rd)), XMM0);
                        if (tz == 2) {
                            e.Vinsertps(xd, xd, xn, static_cast<uint8_t>(((src_idx & 3u) << 6) | ((idx & 3u) << 4)));
                        } else if ((idx & 1u) == 0u) {
                            e.Vshufps(xd, xn, xd, (src_idx & 1u) ? 0xEEu : 0xE4u);
                        } else if ((src_idx & 1u) == 0u) {
                            e.Vpunpcklqdq(xd, xd, xn);
                        } else {
                            e.Vshufps(xd, xd, xn, 0xE4u);
                        }
                        if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        continue;
                    }
                    EmitFlushOneV(e, rn);
                    if (rd != rn) EmitFlushOneV(e, rd);
                    const int32_t src_byte_off = static_cast<int32_t>(src_idx << tz);
                    const int32_t src_qoff = (src_byte_off & 8);
                    const uint8_t src_shift = static_cast<uint8_t>((src_byte_off & 7) * 8);
                    e.Load64(RAX, R14, kOffVMem(rn) + src_qoff);
                    if (src_shift != 0) e.ShrImm(RAX, src_shift, true);
                    const int32_t dst_qoff = (byte_off & 8);
                    const uint8_t dst_shift = static_cast<uint8_t>((byte_off & 7) * 8);
                    const uint64_t mask = (tz == 0 ? 0xFFull : 0xFFFFull) << dst_shift;
                    if (tz == 0) e.Movzx8To32(RAX, RAX); else e.Movzx16To32(RAX, RAX);
                    if (dst_shift != 0) e.ShlImm(RAX, dst_shift, true);
                    e.Load64(RCX, R14, kOffVMem(rd) + dst_qoff);
                    e.MovImm64(RDX, ~mask);
                    e.And(RCX, RDX, true);
                    e.Or(RCX, RAX, true);
                    e.Store64(R14, kOffVMem(rd) + dst_qoff, RCX);
                    EmitReloadOneV(e, rd);
                    continue;
                }
            }
        }

        // 28i. AdvSIMD Load/Store Single Structure: LD1/ST1/LD1R (and LD2..4/ST2..4 single)
        if ((insn & 0xBF9F0000u) == 0x0D000000u || (insn & 0xBF800000u) == 0x0D800000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool post_idx = ((insn >> 23) & 1u) != 0;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const uint32_t r_bit = (insn >> 21) & 1u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 13) & 7u;
            const uint32_t s_bit = (insn >> 12) & 1u;
            const uint32_t sz = (insn >> 10) & 3u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;

            const uint32_t regs = (((opc & 1u) << 1) | r_bit) + 1u; // 00->1, 01->2, 10->3, 11->4
            const uint32_t scale_grp = opc >> 1; // 0=B, 1=H, 2=S/D, 3=replicate(LD1R..LD4R)

            uint32_t ebytes = 0;
            uint32_t elem_idx = 0;
            bool is_rep = false;
            if (scale_grp == 0) {
                ebytes = 1;
                elem_idx = (static_cast<uint32_t>(is_q) << 3) | (s_bit << 2) | sz;
            } else if (scale_grp == 1 && (sz & 1u) == 0) {
                ebytes = 2;
                elem_idx = (static_cast<uint32_t>(is_q) << 2) | (s_bit << 1) | (sz >> 1);
            } else if (scale_grp == 2 && (sz & 1u) == 0) {
                ebytes = 4;
                elem_idx = (static_cast<uint32_t>(is_q) << 1) | s_bit;
            } else if (scale_grp == 2 && (sz & 1u) == 1 && s_bit == 0) {
                ebytes = 8;
                elem_idx = static_cast<uint32_t>(is_q);
            } else if (scale_grp == 3 && is_load) {
                is_rep = true;
                ebytes = 1u << sz;
            }

            if (ebytes != 0) {
                LoadGuestReg(e, RCX, rn, true, true);
                for (uint32_t r = 0; r < regs; ++r) {
                    const uint32_t vr = (rt + r) & 31u;
                    const int32_t disp = static_cast<int32_t>(r * ebytes);
                    if (is_rep) {
                        if (ebytes == 8) e.LoadIndexed64(RAX, R15, RCX, disp);
                        else if (ebytes == 4) {
                            e.LoadIndexed32(RAX, R15, RCX, disp);
                            e.Mov(RDX, RAX, false); e.ShlImm(RDX, 32, true); e.Or(RAX, RDX, true);
                        } else if (ebytes == 2) {
                            e.LoadIndexed16Zx(RAX, R15, RCX, disp);
                            e.MovImm64(RDX, 0x0001000100010001ull); e.Imul(RAX, RDX, true);
                        } else {
                            e.LoadIndexed8Zx(RAX, R15, RCX, disp);
                            e.MovImm64(RDX, 0x0101010101010101ull); e.Imul(RAX, RDX, true);
                        }
                        if (is_q) {
                            const Xmm xd = (vr < kNumPinnedV) ? PinnedV(vr) : XMM0;
                            e.MovGprToXmm(xd, RAX, true);
                            e.Punpcklqdq(xd, xd);
                            if (vr >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(vr), XMM0);
                        } else {
                            EmitStoreGprToV64ZeroHi(e, vr, RAX);
                        }
                    } else if (ebytes == 4 || ebytes == 8) {
                        if (is_load) {
                            if (ebytes == 8) e.LoadIndexed64(RAX, R15, RCX, disp);
                            else e.LoadIndexed32(RAX, R15, RCX, disp);
                            const Xmm xd = (vr < kNumPinnedV) ? PinnedV(vr) : (e.MovdquLoad(XMM0, R14, kOffVMem(vr)), XMM0);
                            if (ebytes == 8) e.Pinsrq(xd, RAX, static_cast<uint8_t>(elem_idx));
                            else e.Pinsrd(xd, RAX, static_cast<uint8_t>(elem_idx));
                            if (vr >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(vr), XMM0);
                        } else {
                            const Xmm xs = ReadVRef128(e, vr, XMM0);
                            if (ebytes == 8) {
                                e.Pextrq(RAX, xs, static_cast<uint8_t>(elem_idx));
                                e.StoreIndexed64(R15, RCX, disp, RAX);
                            } else {
                                e.Pextrd(RAX, xs, static_cast<uint8_t>(elem_idx));
                                e.StoreIndexed32(R15, RCX, disp, RAX);
                            }
                        }
                    } else {
                        const int32_t boff = static_cast<int32_t>(elem_idx * ebytes);
                        EmitFlushOneV(e, vr);
                        if (is_load) {
                            if (ebytes == 2) e.LoadIndexed16Zx(RAX, R15, RCX, disp);
                            else e.LoadIndexed8Zx(RAX, R15, RCX, disp);
                            const int32_t qoff = boff & 8;
                            const uint8_t bsh = static_cast<uint8_t>((boff & 7) * 8);
                            const uint64_t mask = (ebytes == 1 ? 0xFFull : 0xFFFFull) << bsh;
                            if (bsh != 0) e.ShlImm(RAX, bsh, true);
                            e.Load64(RDX, R14, kOffVMem(vr) + qoff);
                            e.MovImm64(R8, ~mask);
                            e.And(RDX, R8, true);
                            e.Or(RDX, RAX, true);
                            e.Store64(R14, kOffVMem(vr) + qoff, RDX);
                            EmitReloadOneV(e, vr);
                        } else {
                            const int32_t qoff = boff & 8;
                            const uint8_t bsh = static_cast<uint8_t>((boff & 7) * 8);
                            e.Load64(RAX, R14, kOffVMem(vr) + qoff);
                            if (bsh != 0) e.ShrImm(RAX, bsh, true);
                            if (ebytes == 2) e.StoreIndexed16(R15, RCX, disp, RAX);
                            else e.StoreIndexed8(R15, RCX, disp, RAX);
                        }
                    }
                    if (!is_load) {
                        EmitMarkDirtyPage(e, track_dirty, RCX, 0, regs * ebytes);
                    }
                }
                if (post_idx) {
                    if (rm == 31) e.AddImm32(RCX, static_cast<int32_t>(regs * ebytes), true);
                    else { LoadGuestReg(e, RDX, rm, true); e.Add(RCX, RDX, true); }
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                continue;
            }
        }

        // 28j. AdvSIMD Load/Store Multiple Structures: LD1 / ST1 (1..4 registers)
        if ((insn & 0xBF9F0000u) == 0x0C000000u || (insn & 0xBF800000u) == 0x0C800000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool post_idx = ((insn >> 23) & 1u) != 0;
            const bool is_load = ((insn >> 22) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rt = insn & 31u;
            uint32_t regs = 0;
            if (opc == 7) regs = 1;
            else if (opc == 10) regs = 2;
            else if (opc == 6) regs = 3;
            else if (opc == 2) regs = 4;
            if (regs != 0) {
                const uint32_t stride = is_q ? 16u : 8u;
                LoadGuestReg(e, RCX, rn, true, true);
                for (uint32_t r = 0; r < regs; ++r) {
                    const uint32_t vr = (rt + r) & 31u;
                    const int32_t disp = static_cast<int32_t>(r * stride);
                    if (is_q) {
                        if (is_load) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, disp);
                            EmitStoreV128(e, vr, XMM0);
                        } else {
                            EmitLoadV128(e, XMM0, vr);
                            e.MovdquStoreIndexed(R15, RCX, disp, XMM0);
                        }
                    } else {
                        if (is_load) {
                            e.LoadIndexed64(RAX, R15, RCX, disp);
                            EmitStoreGprToV64ZeroHi(e, vr, RAX);
                        } else {
                            EmitLoadV64ToGpr(e, RAX, vr);
                            e.StoreIndexed64(R15, RCX, disp, RAX);
                        }
                    }
                }
                if (!is_load) {
                    EmitMarkDirtyPage(e, track_dirty, RCX, 0, regs * stride);
                }
                if (post_idx) {
                    if (rm == 31) e.AddImm32(RCX, static_cast<int32_t>(regs * stride), true);
                    else { LoadGuestReg(e, RDX, rm, true); e.Add(RCX, RDX, true); }
                    StoreGuestReg(e, rn, RCX, true, true);
                }
                continue;
            }
        }

        // 28k. AdvSIMD 2-reg misc: FNEG, FABS, NOT(MVN), NEG (S/D), SCVTF/FCVTZS (S/D)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0F && (sz & 2u) != 0) { // FABS (U=0) / FNEG (U=1), sz=2(S) or 3(D)
                const bool is_d = (sz == 3);
                const Xmm xn = ReadVRef128(e, rn, XMM1);
                const Xmm xd_out = (rd < kNumPinnedV && is_q) ? PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                if (u_bit == 1) {
                    if (is_d) e.Psllq(XMM2, 63);
                    else e.Pslld(XMM2, 31);
                    e.Vpxor(xd_out, xn, XMM2);
                } else {
                    if (is_d) e.Psrlq(XMM2, 1);
                    else e.Psrld(XMM2, 1);
                    e.Vpand(xd_out, xn, XMM2);
                }
                if (!is_q) {
                    if (rd < kNumPinnedV) e.MovqXmm(PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (rd >= kNumPinnedV) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                continue;
            }
            if (opc == 0x05 && u_bit == 1 && sz == 0) { // NOT / MVN
                const Xmm xn = ReadVRef128(e, rn, XMM1);
                const Xmm xd_out = (rd < kNumPinnedV && is_q) ? PinnedV(rd) : XMM0;
                e.Pcmpeqd(XMM2, XMM2);
                e.Vpxor(xd_out, xn, XMM2);
                if (!is_q) {
                    if (rd < kNumPinnedV) e.MovqXmm(PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (rd >= kNumPinnedV) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz >= 2) { // NEG (2S/4S/2D)
                const Xmm xn = ReadVRef128(e, rn, XMM1);
                const Xmm xd_out = (rd < kNumPinnedV && is_q) ? PinnedV(rd) : XMM0;
                e.Pxor(XMM2, XMM2);
                if (sz == 3) e.Vpsubq(xd_out, XMM2, xn);
                else e.Vpsubd(xd_out, XMM2, xn);
                if (!is_q) {
                    if (rd < kNumPinnedV) e.MovqXmm(PinnedV(rd), XMM0);
                    else { e.MovqXmm(XMM0, XMM0); e.MovdquStore(R14, kOffVMem(rd), XMM0); }
                } else if (rd >= kNumPinnedV) {
                    e.MovdquStore(R14, kOffVMem(rd), XMM0);
                }
                continue;
            }
            if (opc == 0x1F && u_bit == 1 && (sz == 2 || (sz == 3 && is_q))) { // FSQRT (2S/4S/2D)
                EmitLoadV128(e, XMM0, rn);
                if (sz == 3) e.Sqrtpd(XMM0, XMM0);
                else e.Sqrtps(XMM0, XMM0);
                EmitStoreV128(e, rd, XMM0);
                if (!is_q) { EmitZeroVHi64(e, rd); }
                continue;
            }
            if ((opc == 0x1D && (sz & 2u) == 0 && u_bit == 0) ||
                (opc == 0x1B && (sz & 2u) != 0 && u_bit == 0 && (sz & 1u) == 0)) { // SCVTF (2S/4S/2D) / FCVTZS (2S/4S)
                const bool is_d = (sz & 1u) != 0;
                if (!is_d) {
                    EmitLoadV128(e, XMM0, rn);
                    if (opc == 0x1D) {
                        e.Cvtdq2ps(XMM0, XMM0);
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) { EmitZeroVHi64(e, rd); }
                    } else {
                        // FCVTZS 2S/4S: x86 CVTTPS2DQ produces 0x80000000 on NaN/overflow; fall back for exact ARM saturation.
                        e.Cvttps2dq(XMM0, XMM0);
                        e.MovImm32(RAX, 0x80000000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        e.Pcmpeqd(XMM1, XMM0);
                        e.Movmskps(RAX, XMM1);
                        if (!is_q) e.AndImm32(RAX, 3, false);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) { EmitZeroVHi64(e, rd); }
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp));
                        EmitFlushPinnedV(e);
                        e.CallReg(RAX);
                        EmitReloadPinnedV(e);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        e.PatchRel32(j_done, e.Size());
                    }
                    continue;
                }
                // SCVTF 2D (FCVTZS 2D falls through to Section 28v for exact saturating 64-bit conversion)
                EmitFlushOneV(e, rn);
                const int lanes = is_q ? 2 : 1;
                for (int l = 0; l < lanes; ++l) {
                    const int32_t off = l * 8;
                    e.Load64(RAX, R14, kOffVMem(rn) + off);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.MovXmmToGpr(RAX, XMM0, true);
                    e.Store64(R14, kOffVMem(rd) + off, RAX);
                }
                if (!is_q) { e.StoreImm32(R14, kOffVMem(rd) + 8, 0); e.StoreImm32(R14, kOffVMem(rd) + 12, 0); }
                EmitReloadOneV(e, rd);
                continue;
            }
        }


        // 28l. AdvSIMD 3-Same Integer ADD / SUB (8B/16B/4H/8H/2S/4S/2D) via native SSE2
        if ((insn & 0x9F20FC00u) == 0x0E208400u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_sub = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q || sz < 3u) {
                EmitLoadV128(e, XMM0, rn);
                EmitLoadV128(e, XMM1, rm);
                if (sz == 0) { if (is_sub) e.Psubb(XMM0, XMM1); else e.Paddb(XMM0, XMM1); }
                else if (sz == 1) { if (is_sub) e.Psubw(XMM0, XMM1); else e.Paddw(XMM0, XMM1); }
                else if (sz == 2) { if (is_sub) e.Psubd(XMM0, XMM1); else e.Paddd(XMM0, XMM1); }
                else { if (is_sub) e.Psubq(XMM0, XMM1); else e.Paddq(XMM0, XMM1); }
                EmitStoreV128(e, rd, XMM0);
                if (!is_q) { EmitZeroVHi64(e, rd); }
                continue;
            }
        }


        // 28m. AdvSIMD Permute: ZIP1/ZIP2/UZP1/UZP2/TRN1/TRN2 (bit 29 == 0; EXT has bit 29 == 1)
        if ((insn & 0xBF208C00u) == 0x0E000800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 7u; // 1=UZP1, 2=TRN1, 3=ZIP1, 5=UZP2, 6=TRN2, 7=ZIP2
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (sz == 3 && is_q && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = ReadVRef128(e, rn, XMM1);
                const Xmm xm = ReadVRef128(e, rm, XMM2);
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (opc < 5) e.Vpunpcklqdq(xd, xn, xm);
                else e.Vpunpckhqdq(xd, xn, xm);
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                continue;
            }
            if (sz == 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                const Xmm xn = ReadVRef128(e, rn, XMM1);
                const Xmm xm = ReadVRef128(e, rm, XMM2);
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (!is_q) {
                    e.Vpunpckldq(XMM0, xn, xm);
                    if (opc >= 5) e.Pshufd(XMM0, XMM0, 0xEE);
                    e.MovqXmm(xd, XMM0);
                } else if (opc == 3) { // ZIP1 4S: [rn0, rm0, rn1, rm1]
                    e.Vpunpckldq(xd, xn, xm);
                } else if (opc == 7) { // ZIP2 4S: [rn2, rm2, rn3, rm3]
                    e.Vpunpckhdq(xd, xn, xm);
                } else if (opc == 1) { // UZP1 4S: [rn0, rn2, rm0, rm2]
                    e.Vshufps(xd, xn, xm, 0x88);
                } else if (opc == 5) { // UZP2 4S: [rn1, rn3, rm1, rm3]
                    e.Vshufps(xd, xn, xm, 0xDD);
                } else if (opc == 2) { // TRN1 4S: [rn0, rm0, rn2, rm2]
                    e.Vshufps(XMM0, xn, xm, 0x88);
                    e.Pshufd(xd, XMM0, 0xD8);
                } else { // TRN2 4S: [rn1, rm1, rn3, rm3]
                    e.Vshufps(XMM0, xn, xm, 0xDD);
                    e.Pshufd(xd, XMM0, 0xD8);
                }
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                continue;
            }
            if (sz < 2 && (opc == 1 || opc == 2 || opc == 3 || opc == 5 || opc == 6 || opc == 7)) {
                EmitLoadV128(e, XMM0, rn);
                EmitLoadV128(e, XMM1, rm);
                if (opc == 3u) { // ZIP1
                    if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                    else e.Punpcklwd(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) EmitZeroVHi64(e, rd);
                } else if (opc == 7u) { // ZIP2
                    if (is_q) {
                        if (sz == 0u) e.Punpckhbw(XMM0, XMM1);
                        else e.Punpckhwd(XMM0, XMM1);
                    } else {
                        e.Psrldq(XMM0, 4);
                        e.Psrldq(XMM1, 4);
                        if (sz == 0u) e.Punpcklbw(XMM0, XMM1);
                        else e.Punpcklwd(XMM0, XMM1);
                    }
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) EmitZeroVHi64(e, rd);
                } else { // UZP1(1) / UZP2(5) / TRN1(2) / TRN2(6)
                    uint8_t ma[16], mb[16];
                    std::memset(ma, 0x80, 16);
                    std::memset(mb, 0x80, 16);
                    const int esize = 1 << sz;
                    const int total = is_q ? 16 : 8;
                    const int half = (total / esize) / 2;
                    if (opc == 1u || opc == 5u) {
                        const int part = (opc == 5u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[i * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(half + i) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    } else {
                        const int part = (opc == 6u) ? 1 : 0;
                        for (int i = 0; i < half; ++i) {
                            for (int b = 0; b < esize; ++b) {
                                ma[(i * 2) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                                mb[(i * 2 + 1) * esize + b] = static_cast<uint8_t>((i * 2 + part) * esize + b);
                            }
                        }
                    }
                    uint64_t alo = 0, ahi = 0, blo = 0, bhi = 0;
                    std::memcpy(&alo, ma, 8); std::memcpy(&ahi, ma + 8, 8);
                    std::memcpy(&blo, mb, 8); std::memcpy(&bhi, mb + 8, 8);
                    EmitLoadConst128(e, XMM2, XMM4, alo, ahi);
                    EmitLoadConst128(e, XMM3, XMM4, blo, bhi);
                    e.Pshufb(XMM0, XMM2);
                    e.Pshufb(XMM1, XMM3);
                    e.Por(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                }
                continue;
            }
        }

        // 28n. AdvSIMD Scalar 2-reg misc: SCVTF / UCVTF / FCVTZS / FCVTZU / NEG (0x5E200800 / 0x7E200800)
        if ((insn & 0xDF3E0C00u) == 0x5E200800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x1D && (sz & 2u) == 0) {
                // SCVTF (U=0, opc=0x1D), UCVTF (U=1, opc=0x1D)
                const bool is_d = (sz & 1u) != 0;
                if (is_d) EmitLoadV64ToGpr(e, RAX, rn);
                else EmitLoadV32ToGpr(e, RAX, rn);
                e.Xorps(XMM0, XMM0);
                if (is_d && u_bit == 1u) { // Exact IEEE-754 UCVTF Dd, Dn (sticky rounding for >= 2^63)
                    e.Test(RAX, RAX, true);
                    const size_t j_big = e.JccRel32Placeholder(CC_S);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    const size_t j_done = e.JmpRel32Placeholder();
                    e.PatchRel32(j_big, e.Size());
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RAX, 1, true);
                    e.AndImm32(RCX, 1, false);
                    e.Or(RAX, RCX, true);
                    e.Cvtsi2sd(XMM0, RAX, true);
                    e.Addsd(XMM0, XMM0);
                    e.PatchRel32(j_done, e.Size());
                } else {
                    const bool use64 = is_d || (u_bit == 1u);
                    if (is_d) e.Cvtsi2sd(XMM0, RAX, use64);
                    else e.Cvtsi2ss(XMM0, RAX, use64);
                }
                e.MovXmmToGpr(RAX, XMM0, is_d);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                continue;
            }
            if (opc == 0x1B && (sz & 2u) != 0 && !(u_bit == 1u && (sz & 1u) != 0)) {
                // Fast FCVTZS (Sd/Dd) and FCVTZU (Sd) with exact saturation/NaN fallback; FCVTZU Dd falls through below.
                const bool is_d = (sz & 1u) != 0;
                if (is_d) EmitLoadVd(e, XMM0, rn);
                else EmitLoadVs(e, XMM0, rn);
                size_t j_slow = 0;
                if (u_bit == 0u) {
                    if (is_d) {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.MovImm64(RCX, 0x8000000000000000ull);
                        e.Cmp(RAX, RCX, true);
                    } else {
                        e.Cvttss2si(RAX, XMM0, false);
                        e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                    }
                    j_slow = e.JccRel32Placeholder(CC_E);
                } else {
                    e.Cvttss2si(RAX, XMM0, true);
                    e.Mov(RCX, RAX, true);
                    e.ShrImm(RCX, 32, true);
                    e.Test(RCX, RCX, true);
                    j_slow = e.JccRel32Placeholder(CC_NE);
                }
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                const size_t j_done = e.JmpRel32Placeholder();
                e.PatchRel32(j_slow, e.Size());
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                e.PatchRel32(j_done, e.Size());
                continue;
            }
            if ((opc == 0x16u && u_bit == 1u && sz == 1u) ||
                (((opc == 0x12u && u_bit == 1u) || opc == 0x14u) && sz <= 2u)) {
                // Scalar FCVTXN (Sd, Dn) and scalar saturating narrow (SQXTUN / SQXTN / UQXTN)
                e.Push(RDI); e.Push(RSI); e.Push(R11);
                EmitStateArg(e); e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                continue;
            }
            if (opc == 0x0B && u_bit == 1 && sz == 3) { // NEG Dd, Dn
                EmitLoadV64ToGpr(e, RAX, rn);
                e.Neg(RAX, true);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                continue;
            }
            const bool sz_hi = (sz & 2u) != 0;
            if (ArmSimdFcvtMode(opc, sz_hi) >= 0 ||
                (sz_hi && (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !u_bit) || opc == 0x1Du))) {
                // Scalar FCVT{N,M,A,P,Z}{S,U}, FRECPE, FRSQRTE, FCM{GT,GE,EQ,LE,LT} #0
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28n2. AdvSIMD Scalar Pairwise: ADDP / FADDP / FMAXP / FMINP / FMAXNMP / FMINNMP (0x5E300800 / 0x7E300800)
        if ((insn & 0xDF3E0C00u) == 0x5E300800u) {
            const uint32_t u_bit = (insn >> 29) & 1u;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (!u_bit && sz == 3u && opc == 0x1Bu) { // ADDP Dd, Vn.2D
                EmitLoadV128(e, XMM0, rn);
                e.Movdqa(XMM1, XMM0);
                e.Psrldq(XMM1, 8);
                e.Paddq(XMM0, XMM1);
                e.MovqXmm(XMM0, XMM0);
                EmitStoreV128(e, rd, XMM0);
                continue;
            }
            if (u_bit && (opc == 0x0Du || opc == 0x0Fu || opc == 0x0Cu)) {
                const bool is_d = (sz & 1u) != 0;
                const bool is_min = (sz & 2u) != 0;
                if (!is_d) {
                    EmitLoadV128(e, XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Shufps(XMM1, XMM1, 0x55);
                    if (opc == 0x0Du) {
                        e.Addss(XMM0, XMM1);
                    } else {
                        EmitVectorFpMinMax4S(e, !is_min, opc == 0x0Cu);
                    }
                    e.MovXmmToGpr(RAX, XMM0, false);
                    EmitStoreGprToV64ZeroHi(e, rd, RAX);
                    continue;
                }
                if (opc == 0x0Du) { // FADDP Dd, Vn.2D
                    EmitLoadV128(e, XMM0, rn);
                    e.Movdqa(XMM1, XMM0);
                    e.Psrldq(XMM1, 8);
                    e.Addsd(XMM0, XMM1);
                    e.MovqXmm(XMM0, XMM0);
                    EmitStoreV128(e, rd, XMM0);
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdScalarPairwise));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28o. AdvSIMD CNT (8B/16B), REV64/REV32/REV16/NOT/RBIT, and Across-Lanes
        if ((insn & 0xBFFFFC00u) == 0x0E205800u ||
            ((insn & 0x9F3E0C00u) == 0x0E200800u &&
             ((((insn >> 12) & 0x1Fu) == 0x00u) ||
              (((insn >> 12) & 0x1Fu) == 0x01u && ((insn >> 29) & 1u) == 0u) ||
              (((insn >> 12) & 0x1Fu) == 0x05u && ((insn >> 29) & 1u) == 1u && ((insn >> 22) & 3u) <= 1u))) ||
            ((insn & 0x9F3E0C00u) == 0x0E300800u &&
             (((insn >> 12) & 0x1Fu) == 0x03u || ((insn >> 12) & 0x1Fu) == 0x1Bu ||
              ((insn >> 12) & 0x1Fu) == 0x0Au || ((insn >> 12) & 0x1Fu) == 0x1Au ||
              ((insn >> 12) & 0x1Fu) == 0x0Cu || ((insn >> 12) & 0x1Fu) == 0x0Fu))) {
            const bool is_cnt = (insn & 0xBFFFFC00u) == 0x0E205800u;
            const bool is_rev_not = !is_cnt && ((insn & 0x9F3E0C00u) == 0x0E200800u);
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u;
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_rev_not && !(opc == 0x05u && is_u && sz == 1u)) {
                EmitLoadV128(e, XMM0, rn);
                if (opc == 0x05u && is_u && sz == 0u) { // NOT
                    e.Pcmpeqd(XMM1, XMM1);
                    e.Pxor(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) EmitZeroVHi64(e, rd);
                } else if (opc == 0x00u && !is_u && sz == 2u) { // REV64 .4S / .2S
                    e.Pshufd(XMM0, XMM0, 0xB1);
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) EmitZeroVHi64(e, rd);
                } else {
                    uint8_t m[16];
                    std::memset(m, 0x80, 16);
                    const int n = is_q ? 16 : 8;
                    const int cont = (opc == 1u) ? 2 : (is_u ? 4 : 8);
                    const int elem = 1 << sz;
                    for (int c = 0; c < n; c += cont) {
                        for (int ei = 0; ei < cont; ei += elem) {
                            const int rev_e = cont - elem - ei;
                            for (int b = 0; b < elem; ++b) {
                                m[c + ei + b] = static_cast<uint8_t>(c + rev_e + b);
                            }
                        }
                    }
                    uint64_t mlo = 0, mhi = 0;
                    std::memcpy(&mlo, m, 8); std::memcpy(&mhi, m + 8, 8);
                    EmitLoadConst128(e, XMM1, XMM2, mlo, mhi);
                    e.Pshufb(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                }
                continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && !is_u && opc == 0x1Bu) { // ADDV Sd, Vn.4S
                EmitLoadV128(e, XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                e.Paddd(XMM0, XMM1);
                e.Pshufd(XMM1, XMM0, 0xB1);
                e.Paddd(XMM0, XMM1);
                e.MovXmmToGpr(RAX, XMM0, false);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                continue;
            }
            if (!is_cnt && !is_rev_not && is_q && sz == 2u && (opc == 0x0Au || opc == 0x1Au)) { // SMAXV/UMAXV/SMINV/UMINV 4S
                EmitLoadV128(e, XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0x4E);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.Pshufd(XMM1, XMM0, 0xB1);
                if (opc == 0x0Au) { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                e.MovXmmToGpr(RAX, XMM0, false);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                continue;
            }
            if (!is_cnt && !is_rev_not && is_q && is_u && (opc == 0x0Cu || opc == 0x0Fu)) { // FMAXV/FMINV/FMAXNMV/FMINNMV 4S (U=1; U=0 is FP16 4H/8H)
                const bool is_min = (sz & 2u) != 0;
                const bool is_nm = (opc == 0x0Cu);
                EmitLoadV128(e, XMM0, rn);
                e.Pshufd(XMM1, XMM0, 0xB1); // [e1, e0, e3, e2] -> lane0=op(e0,e1), lane2=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.Pshufd(XMM1, XMM0, 0x4E); // lane0=op(e2,e3)
                EmitVectorFpMinMax4S(e, !is_min, is_nm);
                e.MovXmmToGpr(RAX, XMM0, false);
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
                continue;
            }
            if (is_cnt) { // CNT Vd.8B / Vd.16B (nibble popcount LUT via pshufb)
                EmitLoadV128(e, XMM0, rn);
                if (!is_q) e.MovqXmm(XMM0, XMM0); // zero upper 64 bits so upper popcounts stay 0
                EmitLoadConst128(e, XMM1, XMM4, 0x0302020102010100ull, 0x0403030203020201ull);
                EmitLoadConst128(e, XMM2, XMM4, 0x0F0F0F0F0F0F0F0Full, 0x0F0F0F0F0F0F0F0Full);
                e.Movdqa(XMM3, XMM0);
                e.Pand(XMM3, XMM2);   // low nibbles
                e.Psrlw(XMM0, 4);
                e.Pand(XMM0, XMM2);   // high nibbles
                e.Movdqa(XMM4, XMM1);
                e.Pshufb(XMM4, XMM3);
                e.Pshufb(XMM1, XMM0);
                e.Paddb(XMM4, XMM1);
                EmitStoreV128(e, rd, XMM4);
                continue;
            }
            const uint64_t fn = is_cnt
                                    ? reinterpret_cast<uint64_t>(&MariachiiSimdCnt)
                                    : (is_rev_not
                                           ? reinterpret_cast<uint64_t>(&MariachiiSimdRev)
                                           : reinterpret_cast<uint64_t>(&MariachiiSimdAcrossLanes));
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, fn);
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28p. FP <-> Fixed-Point Convert: SCVTF / UCVTF / FCVTZS / FCVTZU (fixed-point)
        if ((insn & 0x5F200000u) == 0x1E000000u) {
            const uint32_t ftype = (insn >> 22) & 3u;
            const uint32_t rmode = (insn >> 19) & 3u;
            const uint32_t opc = (insn >> 16) & 7u;
            const uint32_t scale = (insn >> 10) & 63u;
            const bool is64 = (insn >> 31) != 0;
            if ((ftype == 0u || ftype == 1u || ftype == 3u) && (is64 || scale >= 32u) &&
                ((rmode == 3u && (opc == 0u || opc == 1u)) || (rmode == 0u && (opc == 2u || opc == 3u)))) {
                const bool is_d = (ftype == 1u);
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const int fbits = 64 - static_cast<int>(scale);
                const double mult = std::ldexp(1.0, fbits);
                if (ftype <= 1u && rmode == 0u && (opc == 2u || (opc == 3u && !is64))) { // SCVTF (32/64) or UCVTF (32)
                    LoadGuestReg(e, RAX, rn, is64);
                    e.Xorps(XMM0, XMM0);
                    e.Cvtsi2sd(XMM0, RAX, is64 || opc == 3u);
                    const double inv = std::ldexp(1.0, -fbits);
                    uint64_t inv_bits = 0;
                    std::memcpy(&inv_bits, &inv, 8);
                    e.MovImm64(RAX, inv_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (!is_d) {
                        e.Xorps(XMM1, XMM1);
                        e.Cvtsd2ss(XMM1, XMM0);
                        EmitStoreV128(e, rd, XMM1);
                    } else {
                        EmitStoreV128(e, rd, XMM0);
                    }
                    continue;
                }
                if (ftype <= 1u && rmode == 3u && (opc == 0u || (opc == 1u && !is64))) { // FCVTZS (32/64) or FCVTZU (32)
                    if (is_d) {
                        EmitLoadVd(e, XMM0, rn);
                    } else {
                        e.Xorps(XMM0, XMM0);
                        EmitLoadVs(e, XMM1, rn);
                        e.Cvtss2sd(XMM0, XMM1);
                    }
                    uint64_t mult_bits = 0;
                    std::memcpy(&mult_bits, &mult, 8);
                    e.MovImm64(RAX, mult_bits);
                    e.MovGprToXmm(XMM1, RAX, true);
                    e.Mulsd(XMM0, XMM1);
                    if (opc == 0u) {
                        e.Cvttsd2si(RAX, XMM0, is64);
                        if (is64) {
                            e.MovImm64(RCX, 0x8000000000000000ull);
                            e.Cmp(RAX, RCX, true);
                        } else {
                            e.CmpImm32(RAX, static_cast<int32_t>(0x80000000u), false);
                        }
                        const size_t j_ok = e.JccRel32Placeholder(CC_NE);
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt));
                        EmitFlushPinnedV(e);
                        e.CallReg(RAX);
                        EmitReloadPinnedV(e);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        e.PatchRel32(j_ok, e.Size());
                        StoreGuestReg(e, rd, RAX, is64);
                    } else {
                        e.Cvttsd2si(RAX, XMM0, true);
                        e.Mov(RCX, RAX, true);
                        e.ShrImm(RCX, 32, true);
                        e.Test(RCX, RCX, true);
                        const size_t j_ok = e.JccRel32Placeholder(CC_E);
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiFpFixedToInt));
                        EmitFlushPinnedV(e);
                        e.CallReg(RAX);
                        EmitReloadPinnedV(e);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        e.PatchRel32(j_ok, e.Size());
                        StoreGuestReg(e, rd, RAX, false);
                    }
                    continue;
                }
                // Sync pinned GPRs if read/written by helper (64-bit unsigned fixed-point)
                if (rmode == 0u && rn != 31u) {
                    LoadGuestReg(e, RAX, rn, true);
                    e.Store64(R14, kOffX(rn), RAX);
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiFpFixedCvt));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                if (rmode == 3u && rd != 31u) {
                    e.Load64(RAX, R14, kOffX(rd));
                    StoreGuestReg(e, rd, RAX, is64);
                }
                continue;
            }
        }

        // 28t. AdvSIMD EXT (0 Q 101110 00 0 Rm 0 imm4 0 Rn Rd) -> native SSSE3 PALIGNR (16B) or GPR shift/or (8B)
        if ((insn & 0xBFE08400u) == 0x2E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t imm4 = (insn >> 11) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (is_q) {
                EmitLoadV128(e, XMM0, rm);
                EmitLoadV128(e, XMM1, rn);
                e.Palignr(XMM0, XMM1, static_cast<uint8_t>(imm4));
                EmitStoreV128(e, rd, XMM0);
            } else {
                const uint32_t pos = imm4 & 7u;
                EmitLoadV64ToGpr(e, RAX, rn);
                if (pos != 0) {
                    EmitLoadV64ToGpr(e, RCX, rm);
                    e.ShrImm(RAX, static_cast<uint8_t>(pos * 8u), true);
                    e.ShlImm(RCX, static_cast<uint8_t>((8u - pos) * 8u), true);
                    e.Or(RAX, RCX, true);
                }
                EmitStoreGprToV64ZeroHi(e, rd, RAX);
            }
            continue;
        }

        // 28s. AdvSIMD SSHLL / USHLL / SSHLL2 / USHLL2 (SXTL / UXTL) + 2-reg misc SHLL/SHLL2
        if (((insn & 0x9F80FC00u) == 0x0F00A400u && ((insn >> 19) & 0x7u) != 0) ||
            (insn & 0xBF3FFC00u) == 0x2E213800u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            bool is_u = true;
            int esize = 0;
            uint8_t shift = 0;
            if ((insn & 0xBF3FFC00u) == 0x2E213800u) {
                const uint32_t sz = (insn >> 22) & 3u;
                if (sz <= 2u) {
                    esize = 1 << sz;
                    shift = static_cast<uint8_t>(esize * 8);
                }
            } else {
                is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t immh = (insn >> 19) & 0xFu;
                const uint32_t immb = (insn >> 16) & 0x7u;
                if (immh & 4u) esize = 4;
                else if (immh & 2u) esize = 2;
                else if (immh & 1u) esize = 1;
                if (esize > 0) {
                    shift = static_cast<uint8_t>(((immh << 3) | immb) - static_cast<uint32_t>(esize * 8));
                }
            }
            if (esize > 0) {
                EmitLoadV128(e, XMM0, rn);
                if (is_q) e.Psrldq(XMM0, 8);
                if (esize == 1) {
                    if (is_u) e.Pmovzxbw(XMM0, XMM0);
                    else e.Pmovsxbw(XMM0, XMM0);
                    if (shift != 0u) e.Psllw(XMM0, shift);
                } else if (esize == 2) {
                    if (is_u) e.Pmovzxwd(XMM0, XMM0);
                    else e.Pmovsxwd(XMM0, XMM0);
                    if (shift != 0u) e.Pslld(XMM0, shift);
                } else {
                    if (is_u) e.Pmovzxdq(XMM0, XMM0);
                    else e.Pmovsxdq(XMM0, XMM0);
                    if (shift != 0u) e.Psllq(XMM0, shift);
                }
                EmitStoreV128(e, rd, XMM0);
                continue;
            }
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdShll));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28s2. AdvSIMD Vector & Scalar Shift by Immediate (SHL/SSHR/USHR/SRSHR/URSHR/SSRA/USRA/SLI/SRI/SHRN/fixed-CVT)
        if (((insn & 0x9F800400u) == 0x0F000400u || (insn & 0xDF800400u) == 0x5F000400u) &&
            ((insn >> 19) & 0xFu) != 0) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const bool is_q = !is_scalar && (((insn >> 30) & 1u) != 0);
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t immh = (insn >> 19) & 0xFu;
            const uint32_t immb = (insn >> 16) & 0x7u;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const uint32_t immhb = (immh << 3) | immb;
            if (!is_scalar && !is_u && immh < 8u && (opc == 0x10u || opc == 0x11u) &&
                HOT_PARAM(jit_vector_fast)) {
                const unsigned sz = immh >= 4 ? 2 : immh >= 2 ? 1 : 0;
                EmitNarrow(e, rd, rn, sz, is_q, (16u << sz) - immhb, opc == 0x11u);
                continue;
            }
            // Native SSE2 fast-path for SHL (!is_u, opc=0x0A), USHR (is_u, opc=0x00), SSHR (!is_u, opc=0x00) on H/S/D,
            // plus 8-bit SHL/USHR, USRA/SSRA (opc=0x02, B/H/S), and URSHR/SRSHR (opc=0x04, B/H/S).
            int esize = 0;
            if (immh & 8u) esize = 8;
            else if (immh & 4u) esize = 4;
            else if (immh & 2u) esize = 2;
            else if (immh & 1u) esize = 1;
            if ((!is_scalar || esize == 8) && esize >= 2 &&
                ((opc == 0x0Au && !is_u) || (opc == 0x00u && (is_u || esize <= 4)))) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                EmitLoadV128(e, XMM0, rn);
                if (opc == 0x0Au) { // SHL
                    if (esize == 2) e.Psllw(XMM0, lsh);
                    else if (esize == 4) e.Pslld(XMM0, lsh);
                    else e.Psllq(XMM0, lsh);
                } else if (is_u) { // USHR
                    if (esize == 2) e.Psrlw(XMM0, rsh);
                    else if (esize == 4) e.Psrld(XMM0, rsh);
                    else e.Psrlq(XMM0, rsh);
                } else { // SSHR (H/S)
                    if (esize == 2) e.Psraw(XMM0, rsh);
                    else e.Psrad(XMM0, rsh);
                }
                EmitStoreV128(e, rd, XMM0);
                if (!is_q) { EmitZeroVHi64(e, rd); }
                continue;
            }
            if (!is_scalar && esize >= 1 && esize <= 4 &&
                ((esize == 1 && ((opc == 0x0Au && !is_u) || (opc == 0x00u && is_u))) ||
                 opc == 0x02u || opc == 0x04u)) {
                const uint8_t lsh = static_cast<uint8_t>(immhb - static_cast<uint32_t>(esize * 8));
                const uint8_t rsh = static_cast<uint8_t>(static_cast<uint32_t>(esize * 16) - immhb);
                auto splat_byte = [&](Xmm dst, uint8_t b) {
                    e.MovImm32(RAX, static_cast<uint32_t>(b) * 0x01010101u);
                    e.MovGprToXmm(dst, RAX, false);
                    e.Pshufd(dst, dst, 0);
                };
                auto emit_shr_vec = [&](Xmm dst, int esz, uint8_t sh, bool is_unsigned) {
                    if (esz == 1) {
                        if (is_unsigned) {
                            if (sh >= 8u) e.Pxor(dst, dst);
                            else {
                                e.Psrlw(dst, sh);
                                splat_byte(XMM3, static_cast<uint8_t>(0xFFu >> sh));
                                e.Pand(dst, XMM3);
                            }
                        } else {
                            // Arithmetic right shift of packed int8 via int16 shifts (clamps count >= 8 to 7).
                            const uint8_t eff = (sh >= 8u) ? 7u : sh;
                            e.Movdqa(XMM2, dst);
                            e.Psllw(XMM2, 8);
                            e.Psraw(XMM2, static_cast<uint8_t>(8u + eff));
                            e.MovImm32(RAX, 0x00FF00FFu);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Pshufd(XMM3, XMM3, 0);
                            e.Pand(XMM2, XMM3);
                            e.Psraw(dst, static_cast<uint8_t>(8u + eff));
                            e.Psllw(dst, 8);
                            e.Por(dst, XMM2);
                        }
                    } else if (esz == 2) {
                        if (is_unsigned) {
                            if (sh >= 16u) e.Pxor(dst, dst);
                            else e.Psrlw(dst, sh);
                        } else {
                            e.Psraw(dst, sh);
                        }
                    } else {
                        if (is_unsigned) {
                            if (sh >= 32u) e.Pxor(dst, dst);
                            else e.Psrld(dst, sh);
                        } else {
                            e.Psrad(dst, sh);
                        }
                    }
                };
                EmitLoadV128(e, XMM0, rn);
                if (opc == 0x0Au) { // 8-bit SHL
                    if (lsh > 0u) {
                        e.Psllw(XMM0, lsh);
                        splat_byte(XMM1, static_cast<uint8_t>(0xFFu << lsh));
                        e.Pand(XMM0, XMM1);
                    }
                    EmitStoreV128(e, rd, XMM0);
                } else if (opc == 0x00u) { // 8-bit USHR
                    emit_shr_vec(XMM0, 1, rsh, true);
                    EmitStoreV128(e, rd, XMM0);
                } else if (opc == 0x02u) { // USRA / SSRA (B/H/S)
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    EmitLoadV128(e, XMM1, rd);
                    if (esize == 1) e.Paddb(XMM1, XMM0);
                    else if (esize == 2) e.Paddw(XMM1, XMM0);
                    else e.Paddd(XMM1, XMM0);
                    EmitStoreV128(e, rd, XMM1);
                } else { // URSHR / SRSHR (B/H/S): (x >> rsh) + ((x >> (rsh - 1)) & 1) avoids all overflow!
                    e.Movdqa(XMM1, XMM0);
                    if (rsh > 1u) {
                        if (esize == 1) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else if (esize == 2) e.Psrlw(XMM1, static_cast<uint8_t>(rsh - 1u));
                        else e.Psrld(XMM1, static_cast<uint8_t>(rsh - 1u));
                    }
                    const uint32_t one_pat = (esize == 1) ? 0x01010101u : (esize == 2 ? 0x00010001u : 0x00000001u);
                    e.MovImm32(RAX, one_pat);
                    e.MovGprToXmm(XMM3, RAX, false);
                    e.Pshufd(XMM3, XMM3, 0);
                    e.Pand(XMM1, XMM3);
                    emit_shr_vec(XMM0, esize, rsh, is_u);
                    if (esize == 1) e.Paddb(XMM0, XMM1);
                    else if (esize == 2) e.Paddw(XMM0, XMM1);
                    else e.Paddd(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                }
                if (!is_q) { EmitZeroVHi64(e, rd); }
                continue;
            }
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdShiftImm));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28s3. AdvSIMD Table Lookup (TBL / TBX): 0 Q 001110 000 Rm 0 len op 00 Rn Rd
        if ((insn & 0xBFE08C00u) == 0x0E000000u) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t len = ((insn >> 13) & 3u) + 1u;
            const bool is_tbx = ((insn >> 12) & 1u) != 0;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (((len == 1u || len == 2u) && !is_tbx) || HOT_PARAM(jit_vector_fast)) {
                EmitTableLookup(e, rd, rn, rm, len, is_tbx, is_q);
                continue;
            }
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdTbl));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28y. AdvSIMD Narrow/Widen 2-Reg Misc: XTN/XTN2, SQXTUN, SQXTN/UQXTN, FCVTN, FCVTL
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if (opc == 0x12u || opc == 0x14u || opc == 0x16u || opc == 0x17u) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (opc == 0x12u && !is_u && size <= 2u) { // XTN / XTN2
                    EmitNarrow(e, rd, rn, size, is_q);
                    continue;
                }
                if (((opc == 0x12u && is_u) || (opc == 0x14u && !is_u)) && size <= 1u) { // SQXTUN / SQXTN (8H/4S)
                    EmitSatNarrow(e, rd, rn, size, is_u, is_q);
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdNarrowWiden));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28z. AdvSIMD Three Different (SADDL/UADDL/SADDW/UADDW/SSUBL/USUBL/SSUBW/USUBW/SMULL/UMULL/SMLAL/UMLAL/SQDMULL/SQDMLAL/SQDMLSL/PMULL/ADDHN)
        if ((insn & 0x9F200C00u) == 0x0E200000u &&
            (((insn >> 22) & 3u) != 3u ||
             ((((insn >> 12) & 0xFu) == 0xEu) && (((insn >> 29) & 1u) == 0u)))) {
            const bool is_q = ((insn >> 30) & 1u) != 0;
            const bool is_u = ((insn >> 29) & 1u) != 0;
            const uint32_t sz = (insn >> 22) & 3u; // 0=B->H, 1=H->S, 2=S->D
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t opc = (insn >> 12) & 0xFu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (opc == 0x0u || opc == 0x1u || opc == 0x2u || opc == 0x3u ||
                opc == 0x8u || opc == 0xAu || opc == 0xCu) {
                auto emit_widen = [&](Xmm dst, uint32_t vreg) {
                    EmitLoadV128(e, dst, vreg);
                    if (is_q) e.Psrldq(dst, 8);
                    if (sz == 0u) { if (is_u) e.Pmovzxbw(dst, dst); else e.Pmovsxbw(dst, dst); }
                    else if (sz == 1u) { if (is_u) e.Pmovzxwd(dst, dst); else e.Pmovsxwd(dst, dst); }
                    else { if (is_u) e.Pmovzxdq(dst, dst); else e.Pmovsxdq(dst, dst); }
                };
                auto emit_add_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Paddw(d, s);
                    else if (sz == 1u) e.Paddd(d, s);
                    else e.Paddq(d, s);
                };
                auto emit_sub_wide = [&](Xmm d, Xmm s) {
                    if (sz == 0u) e.Psubw(d, s);
                    else if (sz == 1u) e.Psubd(d, s);
                    else e.Psubq(d, s);
                };
                if (opc == 0x0u || opc == 0x2u) { // ADDL / SUBL
                    emit_widen(XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x0u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    continue;
                }
                if (opc == 0x1u || opc == 0x3u) { // ADDW / SUBW
                    EmitLoadV128(e, XMM0, rn);
                    emit_widen(XMM1, rm);
                    if (opc == 0x1u) emit_add_wide(XMM0, XMM1); else emit_sub_wide(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    continue;
                }
                // MULL (0xC) / MLAL (0x8) / MLSL (0xA)
                emit_widen(XMM0, rn);
                emit_widen(XMM1, rm);
                if (sz == 0u) e.Pmullw(XMM0, XMM1);
                else if (sz == 1u) e.Pmulld(XMM0, XMM1);
                else { if (is_u) e.Pmuludq(XMM0, XMM1); else e.Pmuldq(XMM0, XMM1); }
                if (opc == 0x8u) {
                    EmitLoadV128(e, XMM2, rd);
                    emit_add_wide(XMM2, XMM0);
                    EmitStoreV128(e, rd, XMM2);
                } else if (opc == 0xAu) {
                    EmitLoadV128(e, XMM2, rd);
                    emit_sub_wide(XMM2, XMM0);
                    EmitStoreV128(e, rd, XMM2);
                } else {
                    EmitStoreV128(e, rd, XMM0);
                }
                continue;
            }
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3Diff));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28x. AdvSIMD Scalar DUP (element): 0101 1110 000 imm5 000001 Rn Rd
        if ((insn & 0xFFE0FC00u) == 0x5E000400u) {
            const uint32_t imm5 = (insn >> 16) & 0x1Fu;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            if (imm5 & 4u) { // Sd = Vn.S[idx]
                const uint32_t lane = (imm5 >> 3) & 3u;
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (rn < kNumPinnedV) {
                    e.Vinsertps(xd, PinnedV(rn), PinnedV(rn), static_cast<uint8_t>((lane << 6) | 0x0Eu));
                } else {
                    e.MovssLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(lane * 4u));
                }
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                continue;
            }
            if (imm5 & 8u) { // Dd = Vn.D[idx]
                const uint32_t idx = (imm5 >> 4) & 1u;
                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                if (rn < kNumPinnedV) {
                    if (idx == 0u) {
                        e.MovqXmm(xd, PinnedV(rn));
                    } else {
                        e.Pshufd(XMM0, PinnedV(rn), 0xEE);
                        e.MovqXmm(xd, XMM0);
                    }
                } else {
                    e.MovsdLoad(xd, R14, kOffVMem(rn) + static_cast<int32_t>(idx * 8u));
                }
                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                continue;
            }
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdScalarDup));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28w. AdvSIMD Vector & Scalar x Indexed Element (FMUL/FMLA/FMLS/MUL/MLA/MLS/SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL/SQDMULL/SQDMULH/SQRDMULH/SQRDMLAH/SQRDMLSH)
        if ((insn & 0x9F000400u) == 0x0F000000u || (insn & 0xDF000400u) == 0x5F000000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc != 0xEu) {
                const bool q = ((insn >> 30) & 1u) != 0;
                const bool u = ((insn >> 29) & 1u) != 0;
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const uint32_t size = (insn >> 22) & 3u;
                const uint32_t L = (insn >> 21) & 1u;
                const uint32_t M = (insn >> 20) & 1u;
                const uint32_t rm_low = (insn >> 16) & 0xFu;
                const uint32_t H = (insn >> 11) & 1u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                const bool is_fp = (opc == 0x1u || opc == 0x5u || opc == 0x9u);

                if (is_fp && !u && size == 2u && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    const uint32_t eidx = (H << 1) | L;
                    if (is_scalar) {
                        const Xmm xn = ReadVsRef(e, rn, XMM0);
                        Xmm xm = XMM1;
                        if (rm < kNumPinnedV) {
                            if (eidx == 0u) xm = PinnedV(rm);
                            else e.Pshufd(XMM1, PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.MovssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulss(XMM0, xn, xm);
                            const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                            e.Vinsertps(xd, XMM0, XMM0, 0x0E);
                            if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (rd < kNumPinnedV && rd != rn && (xm != PinnedV(rd)));
                            const Xmm xd = direct_d ? PinnedV(rd) : XMM2;
                            EmitLoadVs(e, xd, rd);
                            if (opc == 0x1u) e.Vfmadd231ss(xd, xn, xm);
                            else e.Vfnmadd231ss(xd, xn, xm);
                            if (!direct_d) EmitStoreV128(e, rd, XMM2);
                        }
                    } else {
                        const Xmm xn = ReadVRef128(e, rn, XMM0);
                        if (rm < kNumPinnedV) {
                            e.Pshufd(XMM1, PinnedV(rm), static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.VbroadcastssLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(eidx * 4u));
                        }
                        if (q) {
                            if (opc == 0x9u) {
                                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                                e.Vmulps(xd, xn, XMM1);
                                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                            } else {
                                const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (EmitLoadV128(e, XMM2, rd), XMM2);
                                if (opc == 0x1u) e.Vfmadd231ps(xd, xn, XMM1);
                                else e.Vfnmadd231ps(xd, xn, XMM1);
                                if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), xd);
                            }
                        } else {
                            Xmm res = XMM0;
                            if (opc == 0x9u) {
                                e.Vmulps(XMM0, xn, XMM1);
                            } else {
                                EmitLoadV128(e, XMM2, rd);
                                if (opc == 0x1u) e.Vfmadd231ps(XMM2, xn, XMM1);
                                else e.Vfnmadd231ps(XMM2, xn, XMM1);
                                res = XMM2;
                            }
                            if (rd < kNumPinnedV) {
                                e.MovqXmm(PinnedV(rd), res);
                            } else {
                                e.MovqXmm(XMM0, res);
                                e.MovdquStore(R14, kOffVMem(rd), XMM0);
                            }
                        }
                    }
                    continue;
                }
                if (is_fp && !u && size == 3u && q && (opc == 0x9u || opc == 0x1u || opc == 0x5u)) {
                    const uint32_t rm = (M << 4) | rm_low;
                    if (is_scalar) {
                        const Xmm xn = ReadVdRef(e, rn, XMM0);
                        Xmm xm = XMM1;
                        if (rm < kNumPinnedV) {
                            if (H == 0u) xm = PinnedV(rm);
                            else e.Pshufd(XMM1, PinnedV(rm), 0xEE);
                        } else {
                            e.MovsdLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            e.Vmulsd(XMM0, xn, xm);
                            const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                            e.MovqXmm(xd, XMM0);
                            if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const bool direct_d = (rd < kNumPinnedV && rd != rn && (xm != PinnedV(rd)));
                            const Xmm xd = direct_d ? PinnedV(rd) : XMM2;
                            EmitLoadVd(e, xd, rd);
                            if (opc == 0x1u) e.Vfmadd231sd(xd, xn, xm);
                            else e.Vfnmadd231sd(xd, xn, xm);
                            if (!direct_d) EmitStoreV128(e, rd, XMM2);
                        }
                    } else {
                        const Xmm xn = ReadVRef128(e, rn, XMM0);
                        if (rm < kNumPinnedV) {
                            e.Pshufd(XMM1, PinnedV(rm), H ? 0xEEu : 0x44u);
                        } else {
                            e.MovddupLoad(XMM1, R14, kOffVMem(rm) + static_cast<int32_t>(H * 8u));
                        }
                        if (opc == 0x9u) {
                            const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : XMM0;
                            e.Vmulpd(xd, xn, XMM1);
                            if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM0);
                        } else {
                            const Xmm xd = (rd < kNumPinnedV) ? PinnedV(rd) : (EmitLoadV128(e, XMM2, rd), XMM2);
                            if (opc == 0x1u) e.Vfmadd231pd(xd, xn, XMM1);
                            else e.Vfnmadd231pd(xd, xn, XMM1);
                            if (rd >= kNumPinnedV) e.MovdquStore(R14, kOffVMem(rd), XMM2);
                        }
                    }
                    continue;
                }
                if (!is_fp && !is_scalar && !u && (size == 1u || size == 2u) &&
                    (opc == 0x8u || opc == 0x0u || opc == 0x4u)) { // Integer MUL / MLA / MLS by element (4H/8H/2S/4S)
                    if (size == 1u) {
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        EmitLoadV128(e, XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0x00u);
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        EmitLoadV128(e, XMM0, rn);
                        e.Pmullw(XMM0, XMM1);
                        if (opc == 0x8u) {
                            EmitStoreV128(e, rd, XMM0);
                        } else {
                            EmitLoadV128(e, XMM2, rd);
                            if (opc == 0x0u) e.Paddw(XMM2, XMM0);
                            else e.Psubw(XMM2, XMM0);
                            EmitStoreV128(e, rd, XMM2);
                        }
                    } else {
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        EmitLoadV128(e, XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        EmitLoadV128(e, XMM0, rn);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0x8u) {
                            EmitStoreV128(e, rd, XMM0);
                        } else {
                            EmitLoadV128(e, XMM2, rd);
                            if (opc == 0x0u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            EmitStoreV128(e, rd, XMM2);
                        }
                    }
                    if (!q) EmitZeroVHi64(e, rd);
                    continue;
                }
                if (!is_fp && !is_scalar && (size == 1u || size == 2u) &&
                    (opc == 0xAu || opc == 0x2u || opc == 0x6u)) { // Widening SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL by element
                    if (size == 1u) { // 4H -> 4S (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = rm_low;
                        const uint32_t eidx = (H << 2) | (L << 1) | M;
                        EmitLoadV128(e, XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        if (u) e.Pmovzxwd(XMM0, XMM0);
                        else e.Pmovsxwd(XMM0, XMM0);
                        EmitLoadV128(e, XMM1, rm);
                        if (eidx < 4u) {
                            e.Pshuflw(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        } else {
                            e.Pshufhw(XMM1, XMM1, static_cast<uint8_t>((eidx - 4u) * 0x55u));
                            e.Pshufd(XMM1, XMM1, 0xAAu);
                        }
                        if (u) e.Pmovzxwd(XMM1, XMM1);
                        else e.Pmovsxwd(XMM1, XMM1);
                        e.Pmulld(XMM0, XMM1);
                        if (opc == 0xAu) {
                            EmitStoreV128(e, rd, XMM0);
                        } else {
                            EmitLoadV128(e, XMM2, rd);
                            if (opc == 0x2u) e.Paddd(XMM2, XMM0);
                            else e.Psubd(XMM2, XMM0);
                            EmitStoreV128(e, rd, XMM2);
                        }
                    } else { // 2S -> 2D (Q=1 selects high 64 bits of Rn)
                        const uint32_t rm = (M << 4) | rm_low;
                        const uint32_t eidx = (H << 1) | L;
                        EmitLoadV128(e, XMM0, rn);
                        if (q) e.Pshufd(XMM0, XMM0, 0xEEu);
                        e.Pshufd(XMM0, XMM0, 0x50u); // [a0, a0, a1, a1]
                        EmitLoadV128(e, XMM1, rm);
                        e.Pshufd(XMM1, XMM1, static_cast<uint8_t>(eidx * 0x55u));
                        if (u) e.Pmuludq(XMM0, XMM1);
                        else e.Pmuldq(XMM0, XMM1);
                        if (opc == 0xAu) {
                            EmitStoreV128(e, rd, XMM0);
                        } else {
                            EmitLoadV128(e, XMM2, rd);
                            if (opc == 0x2u) e.Paddq(XMM2, XMM0);
                            else e.Psubq(XMM2, XMM0);
                            EmitStoreV128(e, rd, XMM2);
                        }
                    }
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdByElem));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28v. AdvSIMD 2-Reg Misc FP catch-all (FABS/FNEG/FSQRT/FRECPE/FRSQRTE/SCVTF/UCVTF/FCVT*/FRINT*/FCM* #0)
        if ((insn & 0x9F3E0C00u) == 0x0E200800u) {
            const uint32_t opc = (insn >> 12) & 0x1Fu;
            if ((opc >= 0x0Cu && opc <= 0x0Fu) || (opc >= 0x18u && opc <= 0x1Fu)) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!is_d && !sz_hi && opc == 0x1Du) { // SCVTF (!u) / UCVTF (u) 4S / 2S
                    EmitLoadV128(e, XMM0, rn);
                    if (!is_u) {
                        e.Cvtdq2ps(XMM0, XMM0);
                    } else {
                        // Exact IEEE-754 u32->f32: lo16 + 65536.0f * hi16 (both halves exact in f32, single rounding)
                        e.Movdqa(XMM1, XMM0);
                        e.Psrld(XMM1, 16);
                        e.Pslld(XMM0, 16);
                        e.Psrld(XMM0, 16);
                        e.Cvtdq2ps(XMM0, XMM0);
                        e.Cvtdq2ps(XMM1, XMM1);
                        e.MovImm32(RAX, 0x47800000u); // 65536.0f
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Vfmadd231ps(XMM0, XMM1, XMM2);
                    }
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                if (sz_hi && (opc == 0x0Fu || (opc == 0x1Fu && is_u)) && (!is_d || is_q)) { // FABS / FNEG / FSQRT 4S/2S/2D
                    EmitLoadV128(e, XMM0, rn);
                    if (opc == 0x1Fu) {
                        if (is_d) e.Sqrtpd(XMM0, XMM0);
                        else e.Sqrtps(XMM0, XMM0);
                    } else if (!is_d) {
                        e.MovImm32(RAX, is_u ? 0x80000000u : 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        if (is_u) e.Xorps(XMM0, XMM1);
                        else e.Andps(XMM0, XMM1);
                    } else {
                        const uint64_t m64 = is_u ? 0x8000000000000000ull : 0x7FFFFFFFFFFFFFFFull;
                        EmitLoadConst128(e, XMM1, XMM2, m64, m64);
                        if (is_u) e.Pxor(XMM0, XMM1);
                        else e.Pand(XMM0, XMM1);
                    }
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                if (!is_d && sz_hi &&
                    (opc == 0x0Cu || opc == 0x0Du || (opc == 0x0Eu && !is_u) || opc == 0x1Du)) {
                    EmitLoadV128(e, XMM0, rn);
                    if (opc == 0x0Cu && !is_u) { // FCMGT #0 (0 < a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 1); EmitStoreV128(e, rd, XMM1);
                    } else if (opc == 0x0Cu && is_u) { // FCMGE #0 (0 <= a)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM1, XMM0, 2); EmitStoreV128(e, rd, XMM1);
                    } else if (opc == 0x0Du && !is_u) { // FCMEQ #0 (a == 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 0); EmitStoreV128(e, rd, XMM0);
                    } else if (opc == 0x0Du && is_u) { // FCMLE #0 (a <= 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 2); EmitStoreV128(e, rd, XMM0);
                    } else if (opc == 0x0Eu) { // FCMLT #0 (a < 0)
                        e.Xorps(XMM1, XMM1); e.Cmpps(XMM0, XMM1, 1); EmitStoreV128(e, rd, XMM0);
                    } else { // FRECPE (!u: 1/a) / FRSQRTE (u: 1/sqrt(a))
                        if (is_u) e.Sqrtps(XMM0, XMM0);
                        e.MovImm32(RAX, 0x3F800000u);
                        e.MovGprToXmm(XMM1, RAX, false);
                        e.Shufps(XMM1, XMM1, 0x00);
                        e.Divps(XMM1, XMM0);
                        EmitStoreV128(e, rd, XMM1);
                    }
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                if (const int rmode = ArmSimdFrintMode(opc, is_u, sz_hi); rmode >= 0 && rmode <= 3 && (!is_d || is_q)) {
                    static constexpr uint8_t kSseRmode[4] = {0x8, 0xA, 0x9, 0xB}; // N, P, M, Z
                    EmitLoadV128(e, XMM0, rn);
                    if (is_d) e.Roundpd(XMM0, XMM0, kSseRmode[rmode]);
                    else e.Roundps(XMM0, XMM0, kSseRmode[rmode]);
                    EmitStoreV128(e, rd, XMM0);
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscFp));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
            if (opc == 0x02u || opc == 0x04u || opc == 0x06u || opc == 0x07u ||
                opc == 0x08u || opc == 0x09u || opc == 0x0Au || opc == 0x0Bu) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (sz <= 2u && (opc == 0x02u || opc == 0x06u) && HOT_PARAM(jit_vector_fast)) {
                    EmitPairwiseLong(e, rd, rn, sz, is_u, opc == 0x06u, is_q);
                    continue;
                }
                if (sz <= 2u && (opc == 0x08u || opc == 0x09u || (opc == 0x0Au && !is_u) || opc == 0x0Bu)) {
                    EmitLoadV128(e, XMM0, rn);
                    if (opc == 0x0Bu && !is_u) { // ABS
                        if (sz == 0) e.Pabsb(XMM0, XMM0);
                        else if (sz == 1) e.Pabsw(XMM0, XMM0);
                        else e.Pabsd(XMM0, XMM0);
                        EmitStoreV128(e, rd, XMM0);
                    } else if (opc == 0x0Bu && is_u) { // NEG
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Psubb(XMM1, XMM0);
                        else if (sz == 1) e.Psubw(XMM1, XMM0);
                        else e.Psubd(XMM1, XMM0);
                        EmitStoreV128(e, rd, XMM1);
                    } else if (opc == 0x08u && !is_u) { // CMGT #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        EmitStoreV128(e, rd, XMM0);
                    } else if (opc == 0x08u && is_u) { // CMGE #0 (a >= 0 == !(0 > a))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM1, XMM2);
                        EmitStoreV128(e, rd, XMM1);
                    } else if (opc == 0x09u && !is_u) { // CMEQ #0
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                        else e.Pcmpeqd(XMM0, XMM1);
                        EmitStoreV128(e, rd, XMM0);
                    } else if (opc == 0x09u && is_u) { // CMLE #0 (a <= 0 == !(a > 0))
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                        else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                        else e.Pcmpgtd(XMM0, XMM1);
                        e.Pcmpeqd(XMM2, XMM2);
                        e.Pxor(XMM0, XMM2);
                        EmitStoreV128(e, rd, XMM0);
                    } else { // CMLT #0 (0 > a)
                        e.Pxor(XMM1, XMM1);
                        if (sz == 0) e.Pcmpgtb(XMM1, XMM0);
                        else if (sz == 1) e.Pcmpgtw(XMM1, XMM0);
                        else e.Pcmpgtd(XMM1, XMM0);
                        EmitStoreV128(e, rd, XMM1);
                    }
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd2RegMiscInt));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28u. AdvSIMD 3-Same FP catch-all (vector + scalar: FADDP/FMAX/FMIN/FMLS/FCM*/FABD/2D)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            if (opc >= 0x18u && opc <= 0x1Fu) {
                const bool is_scalar = ((insn >> 28) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const bool sz_hi = ((insn >> 23) & 1u) != 0;
                const bool is_d = ((insn >> 22) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                if (!is_scalar && !is_d) {
                    const bool is_q = ((insn >> 30) & 1u) != 0;
                    if (opc == 0x1Au && is_u && !sz_hi) { // FADDP 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        if (is_q) {
                            e.Haddps(XMM0, XMM1);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1);
                            e.Haddps(XMM0, XMM0);
                        }
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) EmitZeroVHi64(e, rd);
                        continue;
                    }
                    if ((opc == 0x1Eu || opc == 0x18u) && !is_u) { // FMAX / FMIN / FMAXNM / FMINNM 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        EmitVectorFpMinMax4S(e, !sz_hi, opc == 0x18u);
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) EmitZeroVHi64(e, rd);
                        continue;
                    }
                    if (opc == 0x1Eu && is_u) { // FMAXP / FMINP 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        if (is_q) {
                            e.Movdqa(XMM2, XMM0);
                            e.Shufps(XMM2, XMM1, 0x88); // [a0, a2, b0, b2]
                            e.Shufps(XMM0, XMM1, 0xDD); // [a1, a3, b1, b3]
                            e.Movdqa(XMM1, XMM0);
                            e.Movdqa(XMM0, XMM2);
                        } else {
                            e.Punpcklqdq(XMM0, XMM1); // [a0, a1, b0, b1]
                            e.Movdqa(XMM1, XMM0);
                            e.Shufps(XMM0, XMM0, 0x88); // [a0, b0, ...]
                            e.Shufps(XMM1, XMM1, 0xDD); // [a1, b1, ...]
                        }
                        EmitVectorFpMinMax4S(e, !sz_hi, false);
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) EmitZeroVHi64(e, rd);
                        continue;
                    }
                    if (opc == 0x1Au && is_u && sz_hi) { // FABD 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        e.Subps(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Shufps(XMM2, XMM2, 0x00);
                        e.Andps(XMM0, XMM2);
                        EmitStoreV128(e, rd, XMM0);
                        if (!is_q) EmitZeroVHi64(e, rd);
                        continue;
                    }
                    if (opc == 0x1Fu && !is_u) { // vector FRECPS (!sz_hi) / FRSQRTS (sz_hi) 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        if (!is_q) {
                            e.MovqXmm(XMM0, XMM0);
                            e.MovqXmm(XMM1, XMM1);
                        }
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u); // 2.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u); // 3.0f
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Shufps(XMM2, XMM2, 0x00);
                            e.Vfnmadd231ps(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u); // 0.5f
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Shufps(XMM3, XMM3, 0x00);
                            e.Mulps(XMM2, XMM3);
                        }
                        e.Movdqa(XMM3, XMM2);
                        e.Cmpps(XMM3, XMM2, 3); // UNORD (NaN lanes -> 0xFFFFFFFF)
                        e.Movmskps(RAX, XMM3);
                        e.Test(RAX, RAX, false);
                        const size_t j_slow = e.JccRel32Placeholder(CC_NE);
                        if (!is_q) e.MovqXmm(XMM2, XMM2);
                        EmitStoreV128(e, rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp));
                        EmitFlushPinnedV(e);
                        e.CallReg(RAX);
                        EmitReloadPinnedV(e);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        e.PatchRel32(j_done, e.Size());
                        continue;
                    }
                    if (opc == 0x1Cu && (!is_u ? !sz_hi : true)) { // FCMEQ / FCMGE / FCMGT 4S / 2S
                        EmitLoadV128(e, XMM0, rn);
                        EmitLoadV128(e, XMM1, rm);
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); EmitStoreV128(e, rd, XMM0); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); EmitStoreV128(e, rd, XMM1); }
                        else { e.Cmpps(XMM1, XMM0, 1); EmitStoreV128(e, rd, XMM1); }
                        if (!is_q) EmitZeroVHi64(e, rd);
                        continue;
                    }
                }
                if (is_scalar && !is_d &&
                    ((opc == 0x1Fu && !is_u) || (opc == 0x1Au && is_u && sz_hi) ||
                     (opc == 0x1Cu && (!is_u ? !sz_hi : true)))) {
                    EmitLoadVs(e, XMM0, rn);
                    EmitLoadVs(e, XMM1, rm);
                    if (opc == 0x1Fu) { // scalar FRECPS (!sz_hi) / FRSQRTS (sz_hi)
                        if (!sz_hi) {
                            e.MovImm32(RAX, 0x40000000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                        } else {
                            e.MovImm32(RAX, 0x40400000u);
                            e.MovGprToXmm(XMM2, RAX, false);
                            e.Vfnmadd231ss(XMM2, XMM0, XMM1);
                            e.MovImm32(RAX, 0x3F000000u);
                            e.MovGprToXmm(XMM3, RAX, false);
                            e.Mulss(XMM2, XMM3);
                        }
                        e.Ucomiss(XMM2, XMM2);
                        const size_t j_slow = e.JccRel32Placeholder(CC_P);
                        EmitStoreV128(e, rd, XMM2);
                        const size_t j_done = e.JmpRel32Placeholder();
                        e.PatchRel32(j_slow, e.Size());
                        e.Push(RDI); e.Push(RSI); e.Push(R11);
                        EmitStateArg(e); e.MovImm32(RSI, insn);
                        e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp));
                        EmitFlushPinnedV(e);
                        e.CallReg(RAX);
                        EmitReloadPinnedV(e);
                        e.Pop(R11); e.Pop(RSI); e.Pop(RDI);
                        e.PatchRel32(j_done, e.Size());
                    } else if (opc == 0x1Au) { // scalar FABD
                        e.Subss(XMM0, XMM1);
                        e.MovImm32(RAX, 0x7FFFFFFFu);
                        e.MovGprToXmm(XMM2, RAX, false);
                        e.Andps(XMM0, XMM2);
                        EmitStoreV128(e, rd, XMM0);
                    } else { // scalar FCMEQ / FCMGE / FCMGT
                        if (!is_u) { e.Cmpps(XMM0, XMM1, 0); e.MovXmmToGpr(RAX, XMM0, false); }
                        else if (!sz_hi) { e.Cmpps(XMM1, XMM0, 2); e.MovXmmToGpr(RAX, XMM1, false); }
                        else { e.Cmpps(XMM1, XMM0, 1); e.MovXmmToGpr(RAX, XMM1, false); }
                        EmitStoreGprToV64ZeroHi(e, rd, RAX);
                    }
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3SameFp));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28q. AdvSIMD 3-Same Integer catch-all (vector + scalar: CMGT/CMHI/CMGE/CMHS/CMEQ/CMTST/SMAX/UMAX/SMIN/UMIN/MUL/MLA/MLS/SSHL/USHL/SQSHL/UQSHL/SRSHL/URSHL/SQRSHL/UQRSHL/SQDMULH/SQRDMULH/ADD/SUB/ADDP/SMAXP/UMAXP/SMINP/UMINP)
        if ((insn & 0x9F200400u) == 0x0E200400u || (insn & 0xDF200400u) == 0x5E200400u) {
            const bool is_scalar = ((insn >> 28) & 1u) != 0;
            const uint32_t opc = (insn >> 11) & 0x1Fu;
            const bool is_u_3s = ((insn >> 29) & 1u) != 0;
            const uint32_t sz_3s = (insn >> 22) & 3u;
            const bool is_pairwise = !is_scalar &&
                (((opc == 0x14u || opc == 0x15u) && sz_3s <= 2u) || (opc == 0x17u && !is_u_3s));
            const bool is_qdmulh = (opc == 0x16u && (sz_3s == 1u || sz_3s == 2u));
            if (opc == 0x00u || opc == 0x01u || opc == 0x02u || opc == 0x04u || opc == 0x05u ||
                opc == 0x06u || opc == 0x07u || opc == 0x08u || opc == 0x09u || opc == 0x0Au ||
                opc == 0x0Bu || opc == 0x0Cu || opc == 0x0Du || opc == 0x0Eu || opc == 0x0Fu ||
                opc == 0x10u || opc == 0x11u || opc == 0x12u || opc == 0x13u ||
                is_pairwise || is_qdmulh) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool is_u = ((insn >> 29) & 1u) != 0;
                const uint32_t sz = (insn >> 22) & 3u;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rd = insn & 31u;
                bool handled = false;
                if (is_scalar) {
                    // Fall through directly to MariachiiSimd3SameInt (exact scalar lane + upper-bit zeroing)
                } else if (opc == 0x11u && is_u && (sz <= 2u || is_q)) { // CMEQ
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x11u && !is_u && (sz <= 2u || is_q)) { // CMTST ((a & b) != 0)
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    e.Pand(XMM0, XMM1);
                    e.Pxor(XMM1, XMM1);
                    if (sz == 0) e.Pcmpeqb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpeqw(XMM0, XMM1);
                    else if (sz == 2) e.Pcmpeqd(XMM0, XMM1);
                    else e.Pcmpeqq(XMM0, XMM1);
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && !is_u && sz <= 2u) { // CMGT signed
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (sz == 0) e.Pcmpgtb(XMM0, XMM1);
                    else if (sz == 1) e.Pcmpgtw(XMM0, XMM1);
                    else e.Pcmpgtd(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x06u && is_u && sz <= 2u) { // CMHI unsigned (a > b == max_u(a,b) != b)
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM1); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM1); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM1); }
                    e.Pcmpeqd(XMM2, XMM2);
                    e.Pxor(XMM0, XMM2);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && !is_u && sz <= 2u) { // CMGE signed
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    EmitLoadV128(e, XMM2, rn);
                    if (sz == 0) { e.Pcmpgtb(XMM0, XMM1); e.Pcmpeqb(XMM2, XMM1); }
                    else if (sz == 1) { e.Pcmpgtw(XMM0, XMM1); e.Pcmpeqw(XMM2, XMM1); }
                    else { e.Pcmpgtd(XMM0, XMM1); e.Pcmpeqd(XMM2, XMM1); }
                    e.Por(XMM0, XMM2);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x07u && is_u && sz <= 2u) { // CMHS unsigned (a >= b == max_u(a,b) == a)
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    EmitLoadV128(e, XMM2, rn);
                    if (sz == 0) { e.Pmaxub(XMM0, XMM1); e.Pcmpeqb(XMM0, XMM2); }
                    else if (sz == 1) { e.Pmaxuw(XMM0, XMM1); e.Pcmpeqw(XMM0, XMM2); }
                    else { e.Pmaxud(XMM0, XMM1); e.Pcmpeqd(XMM0, XMM2); }
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x13u && !is_u && (sz == 1u || sz == 2u)) { // MUL H/S
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (sz == 1u) e.Pmullw(XMM0, XMM1); else e.Pmulld(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if (opc == 0x12u && (sz == 1u || sz == 2u)) { // MLA/MLS H/S
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    EmitLoadV128(e, XMM2, rd);
                    if (sz == 1u) {
                        e.Pmullw(XMM0, XMM1);
                        if (is_u) e.Psubw(XMM2, XMM0); else e.Paddw(XMM2, XMM0);
                    } else {
                        e.Pmulld(XMM0, XMM1);
                        if (is_u) e.Psubd(XMM2, XMM0); else e.Paddd(XMM2, XMM0);
                    }
                    EmitStoreV128(e, rd, XMM2);
                    handled = true;
                } else if (opc == 0x08u && sz == 2u) { // USHL / SSHL 4S / 2S via AVX2 variable shifts
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    e.Pslld(XMM1, 24);
                    e.Psrad(XMM1, 24); // sign-extend low byte of each 32-bit lane -> [-128, 127]
                    e.Vpsllvd(XMM2, XMM0, XMM1); // valid for s >= 0; auto-zero for s < 0 (uint32(s) >= 32)
                    e.Pxor(XMM3, XMM3);
                    e.Psubd(XMM3, XMM1); // -s
                    if (is_u) {
                        e.Vpsrlvd(XMM4, XMM0, XMM3); // valid for s <= 0; auto-zero for s > 0
                        e.Por(XMM2, XMM4);
                    } else {
                        e.Vpsravd(XMM4, XMM0, XMM3); // arithmetic right shift for s < 0
                        e.Psrad(XMM1, 31);           // mask = 0xFFFFFFFF where s < 0, else 0
                        e.Pxor(XMM4, XMM2);
                        e.Pand(XMM4, XMM1);
                        e.Pxor(XMM2, XMM4);
                    }
                    EmitStoreV128(e, rd, XMM2);
                    handled = true;
                } else if (opc == 0x02u && is_u && (sz == 0u || sz == 1u)) { // URHADD B/H
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (sz == 0u) e.Pavgb(XMM0, XMM1);
                    else e.Pavgw(XMM0, XMM1);
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if ((opc == 0x01u || opc == 0x05u) && (sz == 0u || sz == 1u)) { // UQADD/SQADD/UQSUB/SQSUB B/H
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (opc == 0x01u) {
                        if (sz == 0u) { if (is_u) e.Paddusb(XMM0, XMM1); else e.Paddsb(XMM0, XMM1); }
                        else { if (is_u) e.Paddusw(XMM0, XMM1); else e.Paddsw(XMM0, XMM1); }
                    } else {
                        if (sz == 0u) { if (is_u) e.Psubusb(XMM0, XMM1); else e.Psubsb(XMM0, XMM1); }
                        else { if (is_u) e.Psubusw(XMM0, XMM1); else e.Psubsw(XMM0, XMM1); }
                    }
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Eu || opc == 0x0Fu) && sz <= 2u) { // UABD/SABD/UABA/SABA B/H/S: max - min avoids signed overflow
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    e.Movdqa(XMM2, XMM0);
                    if (sz == 0u) {
                        if (is_u) { e.Pmaxub(XMM0, XMM1); e.Pminub(XMM2, XMM1); }
                        else { e.Pmaxsb(XMM0, XMM1); e.Pminsb(XMM2, XMM1); }
                        e.Psubb(XMM0, XMM2);
                    } else if (sz == 1u) {
                        if (is_u) { e.Pmaxuw(XMM0, XMM1); e.Pminuw(XMM2, XMM1); }
                        else { e.Pmaxsw(XMM0, XMM1); e.Pminsw(XMM2, XMM1); }
                        e.Psubw(XMM0, XMM2);
                    } else {
                        if (is_u) { e.Pmaxud(XMM0, XMM1); e.Pminud(XMM2, XMM1); }
                        else { e.Pmaxsd(XMM0, XMM1); e.Pminsd(XMM2, XMM1); }
                        e.Psubd(XMM0, XMM2);
                    }
                    if (opc == 0x0Fu) {
                        EmitLoadV128(e, XMM3, rd);
                        if (sz == 0u) e.Paddb(XMM0, XMM3);
                        else if (sz == 1u) e.Paddw(XMM0, XMM3);
                        else e.Paddd(XMM0, XMM3);
                    }
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                } else if ((opc == 0x0Cu || opc == 0x0Du) && sz <= 2u) { // SMAX/UMAX/SMIN/UMIN
                    EmitLoadV128(e, XMM0, rn);
                    EmitLoadV128(e, XMM1, rm);
                    if (opc == 0x0Cu) {
                        if (sz == 0) { if (is_u) e.Pmaxub(XMM0, XMM1); else e.Pmaxsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pmaxuw(XMM0, XMM1); else e.Pmaxsw(XMM0, XMM1); }
                        else { if (is_u) e.Pmaxud(XMM0, XMM1); else e.Pmaxsd(XMM0, XMM1); }
                    } else {
                        if (sz == 0) { if (is_u) e.Pminub(XMM0, XMM1); else e.Pminsb(XMM0, XMM1); }
                        else if (sz == 1) { if (is_u) e.Pminuw(XMM0, XMM1); else e.Pminsw(XMM0, XMM1); }
                        else { if (is_u) e.Pminud(XMM0, XMM1); else e.Pminsd(XMM0, XMM1); }
                    }
                    EmitStoreV128(e, rd, XMM0);
                    handled = true;
                }
                if (handled) {
                    if (!is_q) { EmitZeroVHi64(e, rd); }
                    continue;
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimd3SameInt));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                continue;
            }
        }

        // 28q2. AdvSIMD Dot Product: SDOT / UDOT (vector 0x0E809400 and by-element 0x0F80E000)
        if ((insn & 0x9FE0FC00u) == 0x0E809400u || (insn & 0x9FC0F400u) == 0x0F80E000u) {
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdDotProd));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28r. AdvSIMD Load/Store Multiple Structures (LD1-4 / ST1-4, optional post-index)
        if ((insn & 0xBFBF0000u) == 0x0C000000u || (insn & 0xBFA00000u) == 0x0C800000u) {
            const uint32_t opc = (insn >> 12) & 0xFu;
            if (opc == 0x0u || opc == 0x2u || opc == 0x4u || opc == 0x6u ||
                opc == 0x7u || opc == 0x8u || opc == 0xAu) {
                const bool is_q = ((insn >> 30) & 1u) != 0;
                const bool post_idx = ((insn >> 23) & 1u) != 0;
                const bool is_load = ((insn >> 22) & 1u) != 0;
                const uint32_t rm = (insn >> 16) & 31u;
                const uint32_t sz = (insn >> 10) & 3u;
                const uint32_t rn = (insn >> 5) & 31u;
                const uint32_t rt = insn & 31u;
                const int reg_bytes = is_q ? 16 : 8;
                auto emit_post_idx = [&](int nregs) {
                    if (!post_idx) return;
                    if (rm == 31u) {
                        e.AddImm32(RCX, nregs * reg_bytes, true);
                    } else {
                        LoadGuestReg(e, RAX, rm, true);
                        e.Add(RCX, RAX, true);
                    }
                    StoreGuestReg(e, rn, RCX, true, true);
                };
                // Fast native LD1/ST1 (1..4 registers, interleave == 1)
                if (opc == 0x7u || opc == 0xAu || opc == 0x6u || opc == 0x2u) {
                    const int nregs = (opc == 0x7u) ? 1 : ((opc == 0xAu) ? 2 : ((opc == 0x6u) ? 3 : 4));
                    LoadGuestReg(e, RCX, rn, true, true);
                    for (int r = 0; r < nregs; ++r) {
                        const uint32_t v = (rt + static_cast<uint32_t>(r)) & 31u;
                        const int32_t disp = r * reg_bytes;
                        if (is_load) {
                            if (is_q) EmitFastLoadV128(e, v, R15, RCX, disp);
                            else EmitFastLoadVd(e, v, R15, RCX, disp);
                        } else {
                            if (is_q) EmitFastStoreV128(e, R15, RCX, disp, v, 0u);
                            else EmitFastStoreVd(e, R15, RCX, disp, v, 0u);
                        }
                    }
                    if (!is_load && rn != 31u) {
                        EmitMarkDirtyPage(e, track_dirty, RCX, 0, static_cast<uint32_t>(nregs * reg_bytes));
                    }
                    emit_post_idx(nregs);
                    continue;
                }
                // Fast native LD4 / ST4 {Vt..Vt+3.2S / .4S} (4x4 32-bit transpose)
                if (opc == 0x0u && sz == 2u) {
                    LoadGuestReg(e, RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,d0]
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16); // [a1,b1,c1,d1]
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,a1,b0,b1]
                            e.Movdqa(XMM3, XMM0); e.Punpckhdq(XMM3, XMM1); // [c0,c1,d0,d1]
                            e.MovqXmm(XMM0, XMM2); EmitStoreV128(e, (rt + 0u) & 31u, XMM0);
                            e.Psrldq(XMM2, 8);     EmitStoreV128(e, (rt + 1u) & 31u, XMM2);
                            e.MovqXmm(XMM0, XMM3); EmitStoreV128(e, (rt + 2u) & 31u, XMM0);
                            e.Psrldq(XMM3, 8);     EmitStoreV128(e, (rt + 3u) & 31u, XMM3);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                            e.MovdquLoadIndexed(XMM2, R15, RCX, 32);
                            e.MovdquLoadIndexed(XMM3, R15, RCX, 48);
                            e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM1); // [a0,a1,b0,b1]
                            e.Movdqa(XMM5, XMM0); e.Punpckhdq(XMM5, XMM1); // [c0,c1,d0,d1]
                            e.Movdqa(XMM0, XMM2); e.Punpckldq(XMM0, XMM3); // [a2,a3,b2,b3]
                            e.Movdqa(XMM1, XMM2); e.Punpckhdq(XMM1, XMM3); // [c2,c3,d2,d3]
                            e.Movdqa(XMM2, XMM4); e.Punpcklqdq(XMM2, XMM0); EmitStoreV128(e, (rt + 0u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM4); e.Punpckhqdq(XMM2, XMM0); EmitStoreV128(e, (rt + 1u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpcklqdq(XMM2, XMM1); EmitStoreV128(e, (rt + 2u) & 31u, XMM2);
                            e.Movdqa(XMM2, XMM5); e.Punpckhqdq(XMM2, XMM1); EmitStoreV128(e, (rt + 3u) & 31u, XMM2);
                        }
                        emit_post_idx(4);
                        continue;
                    } else if (is_q) {
                        EmitLoadV128(e, XMM0, (rt + 0u) & 31u);
                        EmitLoadV128(e, XMM1, (rt + 1u) & 31u);
                        EmitLoadV128(e, XMM2, (rt + 2u) & 31u);
                        EmitLoadV128(e, XMM3, (rt + 3u) & 31u);
                        e.Movdqa(XMM4, XMM0); e.Punpckldq(XMM4, XMM1);
                        e.Movdqa(XMM5, XMM0); e.Punpckhdq(XMM5, XMM1);
                        e.Movdqa(XMM0, XMM2); e.Punpckldq(XMM0, XMM3);
                        e.Movdqa(XMM1, XMM2); e.Punpckhdq(XMM1, XMM3);
                        e.Movdqa(XMM2, XMM4); e.Punpcklqdq(XMM2, XMM0); e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                        e.Movdqa(XMM2, XMM4); e.Punpckhqdq(XMM2, XMM0); e.MovdquStoreIndexed(R15, RCX, 16, XMM2);
                        e.Movdqa(XMM2, XMM5); e.Punpcklqdq(XMM2, XMM1); e.MovdquStoreIndexed(R15, RCX, 32, XMM2);
                        e.Movdqa(XMM2, XMM5); e.Punpckhqdq(XMM2, XMM1); e.MovdquStoreIndexed(R15, RCX, 48, XMM2);
                        EmitMarkDirtyPage(e, track_dirty, RCX, 0, 64u);
                        emit_post_idx(4);
                        continue;
                    }
                }
                // Fast native LD2 / ST2 {Vt..Vt+1.2S / .4S}
                if (opc == 0x8u && sz == 2u) {
                    LoadGuestReg(e, RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.Pshufd(XMM1, XMM0, 0x08); e.MovqXmm(XMM1, XMM1); EmitStoreV128(e, (rt + 0u) & 31u, XMM1);
                            e.Pshufd(XMM2, XMM0, 0x0D); e.MovqXmm(XMM2, XMM2); EmitStoreV128(e, (rt + 1u) & 31u, XMM2);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                            e.Movdqa(XMM2, XMM0); e.Shufps(XMM2, XMM1, 0x88); EmitStoreV128(e, (rt + 0u) & 31u, XMM2);
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0xDD); EmitStoreV128(e, (rt + 1u) & 31u, XMM3);
                        }
                    } else {
                        EmitLoadV128(e, XMM0, (rt + 0u) & 31u);
                        EmitLoadV128(e, XMM1, (rt + 1u) & 31u);
                        if (!is_q) {
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,b0,a1,b1]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 16u);
                        } else {
                            e.Movdqa(XMM2, XMM0); e.Punpckldq(XMM2, XMM1); // [a0,b0,a1,b1]
                            e.Movdqa(XMM3, XMM0); e.Punpckhdq(XMM3, XMM1); // [a2,b2,a3,b3]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM2);
                            e.MovdquStoreIndexed(R15, RCX, 16, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 32u);
                        }
                    }
                    emit_post_idx(2);
                    continue;
                }
                // Fast native LD3 / ST3 {Vt..Vt+2.2S / .4S} (3-component XYZ/RGB/normal de/interleave)
                if (opc == 0x4u && sz == 2u) {
                    LoadGuestReg(e, RCX, rn, true, true);
                    if (is_load) {
                        if (!is_q) {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,a1]
                            e.MovsdLoadIndexed(XMM1, R15, RCX, 16);  // [b1,c1,0,0]
                            e.Pshufd(XMM2, XMM0, 0x0C); e.MovqXmm(XMM2, XMM2); EmitStoreV128(e, (rt + 0u) & 31u, XMM2);
                            e.Pshufd(XMM2, XMM0, 0x55); e.Punpckldq(XMM2, XMM1); e.MovqXmm(XMM2, XMM2); EmitStoreV128(e, (rt + 1u) & 31u, XMM2);
                            e.Pshufd(XMM2, XMM0, 0xAA); e.Pshufd(XMM3, XMM1, 0x55); e.Punpckldq(XMM2, XMM3); e.MovqXmm(XMM2, XMM2); EmitStoreV128(e, (rt + 2u) & 31u, XMM2);
                        } else {
                            e.MovdquLoadIndexed(XMM0, R15, RCX, 0);  // [a0,b0,c0,a1]
                            e.MovdquLoadIndexed(XMM1, R15, RCX, 16); // [b1,c1,a2,b2]
                            e.MovdquLoadIndexed(XMM2, R15, RCX, 32); // [c2,a3,b3,c3]
                            // v0 = [a0,a1,a2,a3]
                            e.Pshufd(XMM3, XMM0, 0x0C);              // [a0,a1,a0,a0]
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0x5A); // [a2,a2,a3,a3]
                            e.Shufps(XMM3, XMM4, 0x84); EmitStoreV128(e, (rt + 0u) & 31u, XMM3);
                            // v1 = [b0,b1,b2,b3]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x01); // [b0,a0,b1,b1]
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0xAF); // [b2,b2,b3,b3]
                            e.Shufps(XMM3, XMM4, 0x88); EmitStoreV128(e, (rt + 1u) & 31u, XMM3);
                            // v2 = [c0,c1,c2,c3]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x5A); // [c0,c0,c1,c1]
                            e.Pshufd(XMM4, XMM2, 0xCC);                       // [c2,c3,c2,c3]
                            e.Shufps(XMM3, XMM4, 0x48); EmitStoreV128(e, (rt + 2u) & 31u, XMM3);
                        }
                    } else {
                        EmitLoadV128(e, XMM0, (rt + 0u) & 31u);
                        EmitLoadV128(e, XMM1, (rt + 1u) & 31u);
                        EmitLoadV128(e, XMM2, (rt + 2u) & 31u);
                        if (!is_q) {
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x00); // [a0,a0,b0,b0]
                            e.Movdqa(XMM4, XMM2); e.Shufps(XMM4, XMM0, 0x50); // [c0,c0,a1,a1]
                            e.Shufps(XMM3, XMM4, 0x88);                       // [a0,b0,c0,a1]
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM3);
                            e.Movdqa(XMM3, XMM1); e.Shufps(XMM3, XMM2, 0x55); // [b1,b1,c1,c1]
                            e.Pshufd(XMM3, XMM3, 0x08);                       // [b1,c1,b1,b1]
                            e.MovsdStoreIndexed(R15, RCX, 16, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 24u);
                        } else {
                            // Out0 = [a0,b0,c0,a1]
                            e.Movdqa(XMM3, XMM0); e.Shufps(XMM3, XMM1, 0x00);
                            e.Movdqa(XMM4, XMM2); e.Shufps(XMM4, XMM0, 0x50);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 0, XMM3);
                            // Out1 = [b1,c1,a2,b2]
                            e.Movdqa(XMM3, XMM1); e.Shufps(XMM3, XMM2, 0x55);
                            e.Movdqa(XMM4, XMM0); e.Shufps(XMM4, XMM1, 0xAA);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 16, XMM3);
                            // Out2 = [c2,a3,b3,c3]
                            e.Movdqa(XMM3, XMM2); e.Shufps(XMM3, XMM0, 0xFA);
                            e.Movdqa(XMM4, XMM1); e.Shufps(XMM4, XMM2, 0xFF);
                            e.Shufps(XMM3, XMM4, 0x88);
                            e.MovdquStoreIndexed(R15, RCX, 32, XMM3);
                            if (rn != 31u) EmitMarkDirtyPage(e, track_dirty, RCX, 0, 48u);
                        }
                    }
                    emit_post_idx(3);
                    continue;
                }
                // Fast native LD4 {Vt..Vt+3.4H / .8H} (4-way 16-bit de-interleave transpose)
                if (opc == 0x0u && is_load && sz == 1u) {
                    LoadGuestReg(e, RCX, rn, true, true);
                    e.MovdquLoadIndexed(XMM0, R15, RCX, 0);
                    e.MovdquLoadIndexed(XMM1, R15, RCX, 16);
                    e.Movdqa(XMM2, XMM0); e.Punpcklwd(XMM2, XMM1);
                    e.Movdqa(XMM3, XMM0); e.Punpckhwd(XMM3, XMM1);
                    e.Movdqa(XMM0, XMM2); e.Punpcklwd(XMM0, XMM3); // [a0..3 | b0..3]
                    e.Movdqa(XMM1, XMM2); e.Punpckhwd(XMM1, XMM3); // [c0..3 | d0..3]
                    if (!is_q) {
                        e.MovqXmm(XMM2, XMM0); EmitStoreV128(e, (rt + 0u) & 31u, XMM2);
                        e.Psrldq(XMM0, 8);     EmitStoreV128(e, (rt + 1u) & 31u, XMM0);
                        e.MovqXmm(XMM2, XMM1); EmitStoreV128(e, (rt + 2u) & 31u, XMM2);
                        e.Psrldq(XMM1, 8);     EmitStoreV128(e, (rt + 3u) & 31u, XMM1);
                    } else {
                        e.MovdquLoadIndexed(XMM4, R15, RCX, 32);
                        e.MovdquLoadIndexed(XMM5, R15, RCX, 48);
                        e.Movdqa(XMM2, XMM4); e.Punpcklwd(XMM2, XMM5);
                        e.Movdqa(XMM3, XMM4); e.Punpckhwd(XMM3, XMM5);
                        e.Movdqa(XMM4, XMM2); e.Punpcklwd(XMM4, XMM3); // [a4..7 | b4..7]
                        e.Movdqa(XMM5, XMM2); e.Punpckhwd(XMM5, XMM3); // [c4..7 | d4..7]
                        e.Movdqa(XMM2, XMM0); e.Punpcklqdq(XMM2, XMM4); EmitStoreV128(e, (rt + 0u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM0); e.Punpckhqdq(XMM2, XMM4); EmitStoreV128(e, (rt + 1u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM1); e.Punpcklqdq(XMM2, XMM5); EmitStoreV128(e, (rt + 2u) & 31u, XMM2);
                        e.Movdqa(XMM2, XMM1); e.Punpckhqdq(XMM2, XMM5); EmitStoreV128(e, (rt + 3u) & 31u, XMM2);
                    }
                    emit_post_idx(4);
                    continue;
                }
                // Sync pinned base/index registers into CpuState before calling helper
                LoadGuestReg(e, RAX, rn, true, true);
                if (rn == 31u) e.Store64(R14, kOffSp, RAX);
                else e.Store64(R14, kOffX(rn), RAX);
                if (post_idx && rm != 31u) {
                    LoadGuestReg(e, RAX, rm, true);
                    e.Store64(R14, kOffX(rm), RAX);
                }
                e.Push(RDI);
                e.Push(RSI);
                e.Push(R11);
                EmitStateArg(e);
                e.MovImm32(RSI, insn);
                e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdLdStMulti));
                EmitFlushPinnedV(e);
                e.CallReg(RAX);
                EmitReloadPinnedV(e);
                e.Pop(R11);
                e.Pop(RSI);
                e.Pop(RDI);
                if (post_idx) {
                    if (rn == 31u) { e.Load64(RAX, R14, kOffSp); StoreGuestReg(e, 31u, RAX, true, true); }
                    else { e.Load64(RAX, R14, kOffX(rn)); StoreGuestReg(e, rn, RAX, true); }
                }
                continue;
            }
        }

        // 28r. ARMv8.0 Cryptographic Extension (SHA-1, SHA-256, AES)
        if (((insn & 0xFFE08C00u) == 0x5E000000u && (((insn >> 12) & 7u) <= 6u)) ||
            ((insn & 0xFFFFCC00u) == 0x5E280800u && (((insn >> 12) & 3u) <= 2u)) ||
            ((insn & 0xFFFFCC00u) == 0x4E284800u)) {
            e.Push(RDI);
            e.Push(RSI);
            e.Push(R11);
            EmitStateArg(e);
            e.MovImm32(RSI, insn);
            e.MovImm64(RAX, reinterpret_cast<uint64_t>(&MariachiiSimdCrypto));
            EmitFlushPinnedV(e);
            e.CallReg(RAX);
            EmitReloadPinnedV(e);
            e.Pop(R11);
            e.Pop(RSI);
            e.Pop(RDI);
            continue;
        }

        // 28s. ADC / ADCS / SBC / SBCS
        if ((insn & 0x1FE0FC00u) == 0x1A000000u) {
            const uint32_t rm = (insn >> 16) & 31u;
            const uint32_t rn = (insn >> 5) & 31u;
            const uint32_t rd = insn & 31u;
            const bool is64 = (insn >> 31) != 0;
            const bool sub = (insn & (1u << 30)) != 0;
            LoadGuestReg(e, RAX, rn, is64);
            const Reg rhs = ReadGuestRegRef(e, rm, RCX, is64);
            // CF holds the borrow bit, so only ADC needs it inverted.
            e.Load32(RDX, R14, kOffJitFlags);
            e.ShrImm(RDX, 9, false);
            if (sub) e.Sbb(RAX, rhs, is64);
            else { e.Cmc(); e.Adc(RAX, rhs, is64); }
            if (insn & (1u << 29)) CaptureFlags(e, sub);
            StoreGuestReg(e, rd, RAX, is64);
            continue;
        }

        platform::Log("a64_jit: unhandled insn 0x%08x at pc=0x%llx", insn,
                      static_cast<unsigned long long>(pc));
        EmitExit(e, pc, HaltReason::InvalidInsn);
        terminal = true;
        ++idx;
        break;
    }

    const uint64_t jit_rx_base = reinterpret_cast<uint64_t>(jit_mem_.RxBase());
    const size_t compiled_count = idx;
    insn_x64_off[compiled_count] = e.Size();
    // Calls, inline services and truncated translations can still fall through.
    if (!terminal) {
        EmitFastChainExit(e, slice.rw, slice.rx, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_,
                          entry_pc + compiled_count * 4, &local_patches);
    }

    auto retry_after_overflow = [&](const char* phase) -> void* {
        // compile_mutex_ is held and nothing outside slice has been published; reclaim it before retrying.
        jit_mem_.Commit(slice, 0);
        if (bytes_per_insn < 2048u) {
            platform::Log("a64_jit: emitter overflow at pc=0x%llx (%s, %zu/%zu insns, %zu B/insn), retrying with %zu",
                          static_cast<unsigned long long>(entry_pc), phase, compiled_count, count,
                          bytes_per_insn, bytes_per_insn * 2u);
            return CompileRegion(entry_pc, bytes_per_insn * 2u);
        }
        platform::Log("a64_jit: emitter overflow at pc=0x%llx (%s, compiled=%zu/%zu cap=%zu)",
                      static_cast<unsigned long long>(entry_pc), phase, compiled_count, count, slice.capacity);
        return nullptr;
    };

    if (e.Overflowed()) {
        return retry_after_overflow("body");
    }

    for (const auto& f : fixups) {
        if (f.target_idx < compiled_count) {
            e.PatchRel32(f.patch_off, insn_x64_off[f.target_idx]);
        } else {
            const size_t stub_off = e.Size();
            EmitFastChainExit(e, slice.rw, slice.rx, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_, entry_pc + f.target_idx * 4, &local_patches);
            e.PatchRel32(f.patch_off, stub_off);
        }
    }

    // Emit out-of-line cold stubs (preempt exits, out-of-region chain targets, BL flat lookups, icache misses)
    // after the hot body so loops and calls stay compact inside Zen 2's 32 KiB L1I & 4K Op-Cache.
    // Share only exits with no embedded guest PC, local continuation or writable
    // chain patch. Branch directly to the existing RX address, without a veneer.
    // Keep new targets private until Commit so an overflow retry cannot see them.
    auto exits = shared_exits_;
    for (const auto& cs : cold_stubs) {
        if (e.Overflowed()) return retry_after_overflow("cold stubs");
        const uint8_t** shared = nullptr;
        switch (cs.kind) {
        case ColdStub::PreemptReg: shared = &exits.preempt_reg; break;
        case ColdStub::DynJump: shared = &exits.dyn_jump; break;
        case ColdStub::JmpRcx: shared = &exits.jmp_rcx; break;
        case ColdStub::RetMiss: shared = &exits.ret_miss; break;
        case ColdStub::RetMismatch: shared = &exits.ret_mismatch; break;
        default: break;
        }
        if (shared) {
            if (*shared) {
                const intptr_t disp = reinterpret_cast<intptr_t>(*shared) -
                                      reinterpret_cast<intptr_t>(slice.rx + cs.patch_off + 4u);
                if (disp >= INT32_MIN && disp <= INT32_MAX) {
                    const auto rel = static_cast<int32_t>(disp);
                    std::memcpy(slice.rw + cs.patch_off, &rel, sizeof(rel));
                    continue;
                }
            }
            *shared = slice.rx + e.Size();
        }
        const size_t stub_off = e.Size();
        e.PatchRel32(cs.patch_off, stub_off);
        switch (cs.kind) {
        case ColdStub::PreemptPc:
            EmitExit(e, cs.pc, HaltReason::SliceDone);
            break;
        case ColdStub::PreemptReg:
            EmitDynamicExit(e, R10, HaltReason::SliceDone);
            break;
        case ColdStub::ChainPc:
            if (cs.check_preempt) {
                e.Load64(RAX, R14, kOffPreemptPtr);
                e.Load32(RAX, RAX, 0);
                e.Test(RAX, RAX, false);
                const size_t j_no = e.JccRel32Placeholder(CC_E);
                EmitExit(e, cs.pc, HaltReason::SliceDone);
                e.PatchRel32(j_no, e.Size());
            }
            EmitFastChainExit(e, slice.rw, slice.rx, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_, cs.pc, &local_patches);
            break;
        case ColdStub::FlatLookupOnly:
            EmitFlatLookupFallback(e, flat_table_, jit_rx_base, kFlatTableBase, flat_table_entries_, cs.pc);
            break;
        case ColdStub::DynJump: {
            // In: R10 = guest target PC, RAX = icache byte offset (slot * 16)
            e.Mov(RDX, R10, true);
            e.SubImm32(RDX, static_cast<int32_t>(kFlatTableBase), true);
            e.ShrImm(RDX, 2, true);
            e.CmpImm32(RDX, static_cast<int32_t>(flat_table_entries_), true);
            const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
            e.ShlImm(RDX, 2, true);
            e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
            e.LoadIndexed32(RDX, RCX, RDX, 0);
            e.Test(RDX, RDX, false);
            const size_t j_m2 = e.JccRel32Placeholder(CC_E);
            e.MovImm64(RCX, jit_rx_base);
            e.Add(RDX, RCX, true);
            e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
            e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
            e.JmpReg(RDX);
            const size_t m_off = e.Size();
            e.PatchRel32(j_m1, m_off);
            e.PatchRel32(j_m2, m_off);
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        case ColdStub::DynCall: {
            // In: R10 = guest target PC, RDX = icache byte offset, RAX = pc+4 (preserved!).
            e.Mov(R8, R10, true);
            e.SubImm32(R8, static_cast<int32_t>(kFlatTableBase), true);
            e.ShrImm(R8, 2, true);
            e.CmpImm32(R8, static_cast<int32_t>(flat_table_entries_), true);
            const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
            e.ShlImm(R8, 2, true);
            e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
            e.LoadIndexed32(RCX, RCX, R8, 0);
            e.Test(RCX, RCX, false);
            const size_t j_m2 = e.JccRel32Placeholder(CC_E);
            e.MovImm64(R8, jit_rx_base);
            e.Add(RCX, R8, true);
            e.StoreIndexed64(R14, RDX, kOffIcacheGuest, R10);
            e.StoreIndexed64(R14, RDX, kOffIcacheHost, RCX);
            e.JmpRel32To(cs.resume_off);
            const size_t m_off = e.Size();
            e.PatchRel32(j_m1, m_off);
            e.PatchRel32(j_m2, m_off);
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        case ColdStub::JmpRcx:
            e.JmpReg(RCX);
            break;
        case ColdStub::DirtyCross:
            e.StoreImm8Indexed(R10, R8, 0, 1);
            e.AddImm32(R8, 1, false);
            e.AndImm32(R8, static_cast<uint32_t>(kDirtyPageMask), false);
            e.StoreImm8Indexed(R10, R8, 0, 1);
            e.JmpRel32To(cs.resume_off);
            break;
        case ColdStub::ReadWatch: {
            const intptr_t next = reinterpret_cast<intptr_t>(slice.rx) + static_cast<intptr_t>(e.Size()) + 5;
            e.CallRel32Imm(static_cast<int32_t>(reinterpret_cast<intptr_t>(read_watch_stub_) - next));
            e.JmpRel32To(cs.resume_off);
            break;
        }
        case ColdStub::RetMismatch: {
            // Check 1 skipped frame (e.g., helper returned via BR or 1-level unwind), else unwind cleanly.
            e.AddImm32(RSP, 16, true);
            e.CmpMem64(RSP, R14, kOffTrampolineRsp);
            const size_t j_empty = e.JccRel8Placeholder(CC_AE);
            e.CmpMem64(R10, RSP, 8);
            const size_t j_still_bad = e.JccRel8Placeholder(CC_NE);
            e.RetImm16(8);
            const size_t reset_off = e.Size();
            e.PatchRel8(j_empty, reset_off);
            e.PatchRel8(j_still_bad, reset_off);
            e.Load64(RSP, R14, kOffTrampolineRsp);
            [[fallthrough]];
        }
        case ColdStub::RetMiss: {
            if (flat_table_ != nullptr) {
                e.Mov(RAX, R10, true);
                e.ShrImm(RAX, 2, true);
                e.Mov(RCX, RAX, true);
                e.ShrImm(RCX, 9, true);
                e.Xor(RAX, RCX, false);
                e.AndImm32(RAX, static_cast<int32_t>(CpuState::kIcacheEntries - 1u), false);
                e.ShlImm(RAX, 4, true);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheGuest);
                e.Cmp(RCX, R10, true);
                const size_t j_ic_miss = e.JccRel8Placeholder(CC_NE);
                e.LoadIndexed64(RCX, R14, RAX, kOffIcacheHost);
                e.JmpReg(RCX);
                e.PatchRel8(j_ic_miss, e.Size());
                e.Mov(RDX, R10, true);
                e.SubImm32(RDX, static_cast<int32_t>(kFlatTableBase), true);
                e.ShrImm(RDX, 2, true);
                e.CmpImm32(RDX, static_cast<int32_t>(flat_table_entries_), true);
                const size_t j_m1 = e.JccRel32Placeholder(CC_AE);
                e.ShlImm(RDX, 2, true);
                e.MovImm64(RCX, reinterpret_cast<uint64_t>(flat_table_));
                e.LoadIndexed32(RDX, RCX, RDX, 0);
                e.Test(RDX, RDX, false);
                const size_t j_m2 = e.JccRel32Placeholder(CC_E);
                e.MovImm64(RCX, jit_rx_base);
                e.Add(RDX, RCX, true);
                e.StoreIndexed64(R14, RAX, kOffIcacheGuest, R10);
                e.StoreIndexed64(R14, RAX, kOffIcacheHost, RDX);
                e.JmpReg(RDX);
                const size_t m_off = e.Size();
                e.PatchRel32(j_m1, m_off);
                e.PatchRel32(j_m2, m_off);
            }
            EmitDynamicExit(e, R10, HaltReason::UncompiledBranch);
            break;
        }
        }
    }

    if (e.Overflowed()) {
        return retry_after_overflow("post-patch");
    }

    jit_mem_.Commit(slice, e.Size());
    shared_exits_ = exits;
    if (leaf_length != SIZE_MAX)
        leaves_[leaf_index(entry_pc)] = {entry_pc, slice.rw, static_cast<uint32_t>(leaf_length)};
    if (spliced) inlined_calls_.fetch_add(spliced, std::memory_order_relaxed);
    if (pending_patches_.size() >= kMaxPendingPatchTargets) {
        // Bound cold-target metadata (~1.8 MiB max); unpatched branches still dispatch via
        // ColdStub::FlatLookupOnly at full speed and new hot areas get fresh patch slots.
        pending_patches_.clear();
        pending_patches_.rehash(0);
    }
    for (const auto& lp : local_patches) {
        pending_patches_[lp.target_idx].Push({lp.rw_jmp, lp.rx_jmp});
    }
    return slice.rx;
}

} // namespace mariachii::cpu
