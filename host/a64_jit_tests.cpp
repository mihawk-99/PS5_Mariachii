// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// A64 JIT instruction tests on the Linux host: each case runs one instruction through cpu::A64Jit and
// compares the register file with A64 semantics computed natively.
#include "cpu/a64_jit.h"
#include "cpu/x64_emitter.h"
#include "gpu/ssbo_read_watch.h"
#include "platform/hot_config.h"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <sys/mman.h>
#include <vector>

namespace {

using mariachii::cpu::A64Jit;
using mariachii::cpu::CpuState;
using mariachii::cpu::HaltReason;

constexpr uint64_t kGuestBase = 0x10000000ull;
constexpr uint32_t kEnd = 0xD4000001u; // svc #0: halts the run without the JIT's bad-PC report

struct Harness {
    uint8_t* map = nullptr;
    uint8_t* fastmem = nullptr;
    A64Jit jit;
    // Keep generated blocks separate from fixed test PCs and data buffers.
    uint64_t next_pc = kGuestBase + (6u << 20);
    uint32_t failures = 0, checks = 0;

    bool Init() {
        map = static_cast<uint8_t*>(mmap(nullptr, 16u << 20, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
        if (map == MAP_FAILED) return false;
        fastmem = map - kGuestBase; // guest VA kGuestBase.. lands in the mapping
        return jit.Init(fastmem, 8u << 20);
    }
    // Runs `code` followed by SVC (plus optional literal words placed right after it).
    void Run(std::initializer_list<uint32_t> code, CpuState& st, std::initializer_list<uint32_t> literals = {}) {
        std::vector<uint32_t> prog(code);
        prog.push_back(kEnd);
        prog.insert(prog.end(), literals);
        std::memcpy(fastmem + next_pc, prog.data(), prog.size() * 4u);
        const uint64_t x[31] = {st.x[0], st.x[1], st.x[2], st.x[3]};
        uint64_t v[32][2];
        std::memcpy(v, st.v, sizeof(v));
        jit.InitState(st, 0, next_pc, kGuestBase + (8u << 20));
        std::memcpy(st.x, x, 4 * sizeof(uint64_t));
        std::memcpy(st.v, v, sizeof(v));
        const HaltReason halt = jit.RunUntilHalt(st);
        if (halt != HaltReason::Svc) Fail("halt", static_cast<uint64_t>(halt), static_cast<uint64_t>(HaltReason::Svc), *code.begin());
        next_pc += (prog.size() * 4u + 63u) & ~63ull;
    }
    void Fail(const char* what, uint64_t got, uint64_t want, uint32_t insn) {
        if (++failures <= 40u) std::printf("  a64_jit FAIL %-10s insn=0x%08x got=0x%016llx want=0x%016llx\n", what, insn,
                                           static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
    }
    void Expect(const char* what, uint64_t got, uint64_t want, uint32_t insn) {
        ++checks;
        if (got != want) Fail(what, got, want, insn);
    }
};

template <typename F, typename U> U Bits(F f) { U u; std::memcpy(&u, &f, sizeof(u)); return u; }
uint64_t FBits(float f) { return Bits<float, uint32_t>(f); }
uint64_t DBits(double d) { return Bits<double, uint64_t>(d); }
// NaN payloads differ between host SSE and A64 propagation rules; any NaN matches any NaN.
uint64_t CanonF(uint64_t b) { float f; uint32_t u = static_cast<uint32_t>(b); std::memcpy(&f, &u, 4); return std::isnan(f) ? 0x7FC00000u : u; }
uint64_t CanonD(uint64_t b) { double d; std::memcpy(&d, &b, 8); return std::isnan(d) ? 0x7FF8000000000000ull : b; }

double RoundMode(double v, int mode) { // 0 N (ties even), 1 P, 2 M, 3 Z, 4 A (ties away)
    switch (mode) {
    case 1: return std::ceil(v);
    case 2: return std::floor(v);
    case 3: return std::trunc(v);
    case 4: return std::round(v);
    default: return std::nearbyint(v);
    }
}
uint64_t ToInt(double v, int mode, bool is_unsigned, bool is64) { // A64 FPToFixed: NaN -> 0, saturating
    if (std::isnan(v)) return 0;
    const double r = RoundMode(v, mode);
    if (is_unsigned) {
        if (r <= 0.0) return 0;
        const double lim = is64 ? 18446744073709551616.0 : 4294967296.0;
        if (r >= lim) return is64 ? ~0ull : 0xFFFFFFFFull;
        return static_cast<uint64_t>(r);
    }
    const double lim = is64 ? 9223372036854775808.0 : 2147483648.0;
    if (r >= lim) return is64 ? 0x7FFFFFFFFFFFFFFFull : 0x7FFFFFFFull;
    if (r < -lim) return is64 ? 0x8000000000000000ull : 0x80000000ull;
    const int64_t i = static_cast<int64_t>(r);
    return is64 ? static_cast<uint64_t>(i) : static_cast<uint64_t>(static_cast<uint32_t>(static_cast<int32_t>(i)));
}

const double kVals[] = {0.0, -0.0, 0.5, -0.5, 1.5, -1.5, 2.5, -2.5, 3.7, -3.7, 0.49999997, 1e10, -1e10, 3e9, 1e20, -1e20,
                        2147483647.0, -2147483648.0, std::numeric_limits<double>::infinity(),
                        -std::numeric_limits<double>::infinity(), std::numeric_limits<double>::quiet_NaN()};

void TestLiterals(Harness& h) {
    CpuState st{};
    st.x[0] = 0x1111;
    h.Run({0x1C000040u}, st, {0x3F317218u}); // ldr s0, pc+8 (ln 2)
    h.Expect("ldr_s_lit", st.v[0][0], 0x3F317218u, 0x1C000040u);
    h.Expect("ldr_s_gpr", st.x[0], 0x1111, 0x1C000040u); // must not touch X0
    st = {};
    h.Run({0x5C000041u}, st, {0x54442D18u, 0x400921FBu}); // ldr d1, pc+8 (pi)
    h.Expect("ldr_d_lit", st.v[1][0], 0x400921FB54442D18ull, 0x5C000041u);
    st = {};
    h.Run({0x9C000042u}, st, {1, 2, 3, 4}); // ldr q2, pc+8
    h.Expect("ldr_q_lo", st.v[2][0], 0x0000000200000001ull, 0x9C000042u);
    h.Expect("ldr_q_hi", st.v[2][1], 0x0000000400000003ull, 0x9C000042u);
}

void TestScalarArith(Harness& h) {
    struct Op { uint32_t base; int kind; } ops[] = {{0x1E202800u, 0}, {0x1E203800u, 1}, {0x1E200800u, 2}, {0x1E201800u, 3}};
    for (const auto& op : ops) {
        for (double a : kVals) {
            for (double b : {1.5, -2.5, 0.0, 3e9}) {
                for (int is_d = 0; is_d < 2; ++is_d) {
                    const uint32_t insn = op.base | (is_d ? 0x00400000u : 0u) | (1u << 16) | (0u << 5) | 2u; // v2 = v0 op v1
                    CpuState st{};
                    const float fa = static_cast<float>(a), fb = static_cast<float>(b);
                    st.v[0][0] = is_d ? DBits(a) : FBits(fa);
                    st.v[1][0] = is_d ? DBits(b) : FBits(fb);
                    h.Run({insn}, st);
                    auto calc = [&](auto x, auto y) { return op.kind == 0 ? x + y : op.kind == 1 ? x - y : op.kind == 2 ? x * y : x / y; };
                    if (is_d) h.Expect("fp_arith_d", CanonD(st.v[2][0]), CanonD(DBits(calc(a, b))), insn);
                    else h.Expect("fp_arith_s", CanonF(st.v[2][0]), CanonF(FBits(calc(fa, fb))), insn);
                }
            }
        }
    }
    // FMADD / FMSUB / FNMADD / FNMSUB: d3 = f(a = v2, n = v0, m = v1), fused
    const uint32_t fma_base[4] = {0x1F000000u, 0x1F008000u, 0x1F200000u, 0x1F208000u};
    for (int k = 0; k < 4; ++k) {
        for (double n : {1.0000001, 3.7, -2.5}) {
            for (double m : {1.0000003, 1e10, 0.3}) {
                const double a = -1.0;
                const uint32_t insn = fma_base[k] | 0x00400000u | (1u << 16) | (2u << 10) | (0u << 5) | 3u;
                CpuState st{};
                st.v[0][0] = DBits(n); st.v[1][0] = DBits(m); st.v[2][0] = DBits(a);
                h.Run({insn}, st);
                const double want = k == 0 ? std::fma(n, m, a) : k == 1 ? std::fma(-n, m, a) : k == 2 ? std::fma(-n, m, -a) : std::fma(n, m, -a);
                h.Expect("fmadd_d", st.v[3][0], DBits(want), insn);
            }
        }
    }
}

void TestConversions(Harness& h) {
    // Scalar FP -> GPR: rmode/opcode pairs for N, P, M, Z, A (signed and unsigned)
    struct Cv { uint32_t rmode, opc; int mode; bool uns; } cvs[] = {
        {0, 0, 0, false}, {0, 1, 0, true}, {1, 0, 1, false}, {1, 1, 1, true}, {2, 0, 2, false},
        {2, 1, 2, true},  {3, 0, 3, false}, {3, 1, 3, true}, {0, 4, 4, false}, {0, 5, 4, true}};
    for (const auto& cv : cvs) {
        for (double v : kVals) {
            for (int sf = 0; sf < 2; ++sf) {
                for (int is_d = 0; is_d < 2; ++is_d) {
                    const uint32_t insn = 0x1E200000u | (static_cast<uint32_t>(sf) << 31) | (is_d ? 0x00400000u : 0u) |
                                          (cv.rmode << 19) | (cv.opc << 16) | (0u << 5) | 1u; // x1 = cvt(v0)
                    CpuState st{};
                    const float fv = static_cast<float>(v);
                    st.v[0][0] = is_d ? DBits(v) : FBits(fv);
                    h.Run({insn}, st);
                    h.Expect("fcvt_gpr", st.x[1], ToInt(is_d ? v : static_cast<double>(fv), cv.mode, cv.uns, sf != 0), insn);
                }
            }
        }
    }
    // Scalar FRINT N, P, M, Z, A, X, I (opcodes 8..12, 14, 15); X and I use the current mode (nearest even)
    const int frint_mode[] = {0, 1, 2, 3, 4, -1, 0, 0};
    for (uint32_t opc = 8; opc <= 15; ++opc) {
        if (opc == 13) continue;
        for (double v : kVals) {
            for (int is_d = 0; is_d < 2; ++is_d) {
                const uint32_t insn = 0x1E204000u | (is_d ? 0x00400000u : 0u) | (opc << 15) | (0u << 5) | 1u;
                CpuState st{};
                const float fv = static_cast<float>(v);
                st.v[0][0] = is_d ? DBits(v) : FBits(fv);
                h.Run({insn}, st);
                const int mode = frint_mode[opc - 8];
                if (is_d) h.Expect("frint_d", CanonD(st.v[1][0]), CanonD(DBits(RoundMode(v, mode))), insn);
                else h.Expect("frint_s", CanonF(st.v[1][0]), CanonF(FBits(static_cast<float>(RoundMode(fv, mode)))), insn);
            }
        }
    }
    // AdvSIMD 2-reg misc, 4S and 2D: FCVT{N,M,A,P,Z}{S,U} and FRINT{N,M,P,Z,A,X,I}
    struct Vc { uint32_t u, sz_hi, opc; int mode; bool to_int; bool uns; } vcs[] = {
        {0, 0, 0x1A, 0, true, false}, {0, 0, 0x1B, 2, true, false}, {0, 0, 0x1C, 4, true, false}, {0, 1, 0x1A, 1, true, false},
        {0, 1, 0x1B, 3, true, false}, {1, 0, 0x1A, 0, true, true},  {1, 0, 0x1B, 2, true, true},  {1, 0, 0x1C, 4, true, true},
        {1, 1, 0x1A, 1, true, true},  {1, 1, 0x1B, 3, true, true},  {0, 0, 0x18, 0, false, false}, {0, 0, 0x19, 2, false, false},
        {0, 1, 0x18, 1, false, false}, {0, 1, 0x19, 3, false, false}, {1, 0, 0x18, 4, false, false}, {1, 0, 0x19, 0, false, false},
        {1, 1, 0x19, 0, false, false}};
    const double vin[4] = {2.5, -1.5, 3.7, -0.5};
    for (const auto& vc : vcs) {
        for (int is_d = 0; is_d < 2; ++is_d) {
            const uint32_t insn = 0x4E200800u | (vc.u << 29) | (vc.sz_hi << 23) | (is_d ? 0x00400000u : 0u) | (vc.opc << 12) | (0u << 5) | 1u;
            CpuState st{};
            if (is_d) { st.v[0][0] = DBits(vin[0]); st.v[0][1] = DBits(vin[1]); }
            else {
                st.v[0][0] = FBits(static_cast<float>(vin[0])) | (FBits(static_cast<float>(vin[1])) << 32);
                st.v[0][1] = FBits(static_cast<float>(vin[2])) | (FBits(static_cast<float>(vin[3])) << 32);
            }
            h.Run({insn}, st);
            for (int lane = 0; lane < (is_d ? 2 : 4); ++lane) {
                const uint64_t got = is_d ? st.v[1][lane] : ((st.v[1][lane / 2] >> (32 * (lane & 1))) & 0xFFFFFFFFull);
                uint64_t want;
                if (vc.to_int) want = ToInt(vin[lane], vc.mode, vc.uns, is_d != 0);
                else want = is_d ? DBits(RoundMode(vin[lane], vc.mode)) : FBits(static_cast<float>(RoundMode(vin[lane], vc.mode)));
                h.Expect(vc.to_int ? "simd_fcvt" : "simd_frint", got, want, insn);
            }
        }
    }
    // SCVTF / UCVTF from W and X
    for (uint64_t x : {0ull, 1ull, 0x7FFFFFFFull, 0x80000000ull, 0xFFFFFFFFull, 0x8000000000000001ull, 0xFFFFFFFFFFFFFFFFull}) {
        for (int uns = 0; uns < 2; ++uns) {
            for (int sf = 0; sf < 2; ++sf) {
                const uint32_t insn = 0x1E620000u | (static_cast<uint32_t>(sf) << 31) | (static_cast<uint32_t>(uns) << 16) | (0u << 5) | 1u; // d1 = cvtf(x0)
                CpuState st{};
                st.x[0] = x;
                h.Run({insn}, st);
                const double want = sf ? (uns ? static_cast<double>(x) : static_cast<double>(static_cast<int64_t>(x)))
                                       : (uns ? static_cast<double>(static_cast<uint32_t>(x)) : static_cast<double>(static_cast<int32_t>(x)));
                h.Expect("cvtf_d", st.v[1][0], DBits(want), insn);
            }
        }
    }
}

void TestIntegerFlags(Harness& h) {
    for (uint32_t flags = 0; flags < 16; ++flags) {
        const bool n = flags & 8u, z = flags & 4u, c = flags & 2u, v = flags & 1u;
        const bool truth[] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z, n == v, n != v,
                              !z && n == v, z || n != v, true, true};
        for (uint32_t cond = 0; cond < 16; ++cond) {
            CpuState st{};
            st.x[0] = flags << 28;
            st.x[1] = 23;
            st.x[2] = 47;
            const uint32_t sel = 0x9A820023u | (cond << 12); // csel x3, x1, x2, cond
            const uint32_t branch = 0x54000040u | cond;       // b.cond +8
            h.Run({0xD51B4200u, sel, branch, 0x91000421u}, st);
            h.Expect("flags_select", st.x[3], truth[cond] ? 23 : 47, sel);
            h.Expect("flags_branch", st.x[1], truth[cond] ? 23 : 24, branch);
            h.Expect("flags_kept", st.nzcv, flags << 28, branch);
        }
    }
    for (unsigned width : {32u, 64u}) {
        const uint64_t sign = 1ull << (width - 1u);
        const uint64_t mask = sign | (sign - 1u);
        const uint64_t values[] = {0, 1, 0xF5, sign - 1, sign, sign + 1, mask};
        for (auto a : values) for (auto b : values) {
            for (uint32_t bits = 0; bits < 8; ++bits) {
                const bool sub = bits & 4u, set = bits & 2u;
                const unsigned carry_in = bits & 1u;
                const uint64_t rhs = sub ? (~b & mask) : b;
                const __uint128_t sum = static_cast<__uint128_t>(a) + rhs + carry_in;
                const uint64_t value = static_cast<uint64_t>(sum) & mask;
                const bool ov = (~(a ^ rhs) & (a ^ value) & sign) != 0;
                const uint32_t flags = ((value & sign) ? 8u : 0u) | (!value ? 4u : 0u) |
                                       ((sum >> width) ? 2u : 0u) | (ov ? 1u : 0u);
                const uint32_t op = 0x1a010002u | ((bits & 6u) << 28) | (width == 64 ? 1u << 31 : 0u);
                CpuState st{};
                st.x[0] = a;
                st.x[1] = b;
                st.x[3] = (9u | (carry_in << 1)) << 28;
                h.Run({0xd51b4203u, op}, st);
                h.Expect("carry_value", st.x[2], value, op);
                h.Expect("carry_nzcv", st.nzcv, set ? flags << 28 : st.x[3], op);
            }
            for (uint32_t op : {0x2B010002u, 0x6B010002u, 0x6A010002u}) {
                const bool sub = op == 0x6B010002u;
                const bool logical = op == 0x6A010002u;
                const uint64_t result = (logical ? (a & b) : sub ? a - b : a + b) & mask;
                const bool carry = !logical && (sub ? a >= b : result < a);
                const bool ov = !logical && ((a ^ result) & (sub ? a ^ b : ~(a ^ b)) & sign);
                const uint32_t flags = ((result & sign) ? 8u : 0u) | (!result ? 4u : 0u) |
                                       (carry ? 2u : 0u) | (ov ? 1u : 0u);
                CpuState st{};
                st.x[0] = a;
                st.x[1] = b;
                if (width == 64) op |= 1u << 31;
                h.Run({op}, st);
                h.Expect("alu_value", st.x[2], result, op);
                h.Expect("alu_nzcv", st.nzcv, flags << 28, op);
                if (logical) continue;
                const bool n = flags & 8u, z = flags & 4u, c = flags & 2u, v = flags & 1u;
                const bool truth[] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z,
                                      n == v, n != v, !z && n == v, z || n != v};
                const uint32_t cmp = op | 31u;
                for (uint32_t cond = 0; cond < 14; ++cond) {
                    const uint32_t branch = 0x54000040u | cond;
                    for (bool imm : {false, true}) {
                        if (imm && b > 4095) continue;
                        const uint32_t update = imm ? ((op & 0xc0000000u) | 0x31000000u |
                                                       (static_cast<uint32_t>(b) << 10))
                                                    : ((op & ~31u) | 7u);
                        CpuState test{};
                        test.x[0] = a;
                        test.x[1] = b;
                        h.Run({update, branch, 0x91000442u, 0xd53b4203u}, test);
                        h.Expect("update_value", test.x[imm ? 0 : 7], result, update);
                        h.Expect("update_branch", test.x[2], !truth[cond], branch);
                        h.Expect("update_nzcv", test.x[3], flags << 28, update);
                    }
                    if (!sub) continue;
                    const uint32_t sel = 0x9a810002u | (cond << 12); // csel x2, x0, x1, cond
                    st.x[2] = 0;
                    h.Run({cmp, branch, 0x91000442u, 0xd53b4203u}, st);
                    h.Expect("cmp_branch", st.x[2], !truth[cond], branch);
                    h.Expect("branch_mrs", st.x[3], flags << 28, branch);
                    h.Run({cmp, sel, 0xd53b4203u}, st);
                    h.Expect("cmp_select", st.x[2], truth[cond] ? a : b, sel);
                    h.Expect("select_mrs", st.x[3], flags << 28, sel);
                }
            }
        }
    }
}

void TestFastSvcFlags(Harness& h) {
    uint32_t observed = 0;
    h.jit.SetFastSvcCallback([](CpuState* s, uint32_t svc, void* p) {
        *static_cast<uint32_t*>(p) = s->nzcv | svc;
        s->nzcv = 0x90000000u;
        return true;
    }, &observed);
    CpuState st{};
    // cmp x0,x1; csel x2,x0,x1,eq; svc #0xc; mrs x3,nzcv
    constexpr uint32_t svc = 0xd4000181u;
    h.Run({0xeb01001fu, 0x9a810002u, svc, 0xd53b4203u}, st);
    h.Expect("svc_in", observed, 0x6000000cu, svc);
    h.Expect("svc_out", st.x[3], 0x90000000u, svc);
    h.Expect("svc_exit", st.nzcv, 0x90000000u, svc);
    h.jit.SetFastSvcCallback(nullptr, nullptr);
}

void TestGprForwarding(Harness& h) {
    // Mixed W/X chains exercise pinned and spilled registers, overlapping
    // destinations and stale aliases. Check every live register at exit.
    uint32_t seed = 0x452af5d3u;
    const auto pick = [&]() {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        return seed;
    };
    for (unsigned case_no = 0; case_no < 128; ++case_no) {
        uint32_t code[49];
        uint64_t expected[31];
        CpuState state{};
        h.jit.InitState(state, 0, h.next_pc, kGuestBase + (8u << 20));
        for (unsigned i = 0; i < 31; ++i) {
            const uint64_t hi = pick();
            state.x[i] = expected[i] = (hi << 32) | pick();
        }
        uint32_t last = pick() % 31;
        for (int i = 0; i < 48; ++i) {
            const auto dst = pick() % 31;
            const auto a = (pick() & 1) ? last : pick() % 31;
            const auto b = (pick() & 1) ? last : pick() % 31;
            const auto bit = pick() & 0x80000000u;
            const auto op = pick() % 5;
            const auto shift = pick() % 4;
            uint32_t word = bit | (a << 5) | dst;
            if (op < 2) {
                const auto imm = pick() & 4095;
                word |= (op == 0 ? 0x11000000u : 0x51000000u) | (imm << 10);
                expected[dst] = op == 0 ? expected[a] + imm : expected[a] - imm;
            } else {
                word |= (b << 16) | (shift << 10);
                const auto rhs = expected[b] << shift;
                if (op == 2) { word |= 0x0b000000u; expected[dst] = expected[a] + rhs; }
                if (op == 3) { word |= 0x4b000000u; expected[dst] = expected[a] - rhs; }
                if (op == 4) { word |= 0x4a000000u; expected[dst] = expected[a] ^ rhs; }
            }
            if (!bit) expected[dst] &= 0xffffffffull;
            code[i] = word;
            last = dst;
        }
        code[48] = kEnd;
        std::memcpy(h.fastmem + h.next_pc, code, sizeof(code));
        h.next_pc += 256;
        h.Expect("copy_exit", static_cast<uint64_t>(h.jit.RunUntilHalt(state)),
                 static_cast<uint64_t>(HaltReason::Svc), code[0]);
        for (unsigned i = 0; i < 31; ++i) h.Expect("copy_chain", state.x[i], expected[i], code[0]);
    }
    {
        using namespace mariachii::cpu;
        uint8_t block[512]{};
        X64Emitter e(block, sizeof(block));
        e.RememberGpr(7, RCX);
        e.StoreGpr(4, RAX, 0);
        e.LoadIndexed32(RDX, R15, RCX, 16);
        e.Lea(R8, RDX, 32, true);
        h.Expect("survive_load", e.ForwardGpr(7, RDX, true), true, 0);
        h.Expect("survive_lea", e.ForwardGpr(4, R8, true), true, 0);
        e.AddImm32(RCX, 1, false);
        h.Expect("clobber_low", e.ForwardGpr(7, RDX, true), false, 0);
        e.RememberGpr(4, RCX);
        e.Load64(RCX, R14, 32);
        h.Expect("no_old_alias", e.ForwardGpr(4, RDX, true), false, 0);
        e.RememberGpr(5, RAX);
        e.Emit8(0x90);
        e.Mov(R8, RDX, true);
        h.Expect("raw_barrier", e.ForwardGpr(5, RCX, false), false, 0);
        e.RememberGpr(6, RCX);
        e.ForgetGpr();
        e.RememberGpr(9, RAX);
        h.Expect("join_barrier", e.ForwardGpr(6, RDX, true), false, 0);
        e.Store64(R14, 0, R8);
        h.Expect("state_barrier", e.ForwardGpr(9, R8, true), false, 0);
        e.RememberGpr(5, RAX);
        e.RememberGpr(6, R8);
        e.RememberGpr(7, R10);
        e.StoreIndexed8(R15, RCX, 3, RAX);
        e.MovdquStoreIndexed(R15, RDX, 8, XMM0);
        e.CallDirtyTracker(0);
        h.Expect("dirty_addr_clobber", e.ForwardGpr(6, RDX, true), false, 0);
        h.Expect("dirty_tmp_clobber", e.ForwardGpr(7, RDX, true), false, 0);
        h.Expect("store_src_live", e.ForwardGpr(5, RAX, true), true, 0);
        h.Expect("noop_src_live", e.ForwardGpr(5, RDX, true), true, 0);
        e.StoreIndexed64(R14, RCX, 0, RAX);
        h.Expect("indexed_state_barrier", e.ForwardGpr(5, RDX, true), false, 0);
        e.RememberGpr(8, RDX);
        e.CallRel32Imm(0);
        e.CallDirtyTracker(0);
        h.Expect("unmodelled_call", e.ForwardGpr(8, RAX, true), false, 0);
    }
    for (uint32_t take : {0u, 1u}) {
        CpuState st{};
        st.x[0] = take;
        st.x[1] = 0x20000001bull;
        // mov x4,#17; cbz x0,+8; add x4,x1,#1; add x2,x4,#5
        h.Run({0xd2800224u, 0xb4000040u, 0x91000424u, 0x91001482u}, st);
        h.Expect("copy_join", st.x[2], take ? st.x[1] + 6 : 22, 0xb4000040u);
        h.Expect("copy_stored", st.x[4], take ? st.x[1] + 1 : 17, 0x91000424u);
        // An unpinned 32-bit result must be extended before a 64-bit read.
        h.Run({0x11000424u, 0x91001482u}, st);
        h.Expect("copy_w_x", st.x[2], 33, 0x11000424u);
        h.Run({0x91000424u, 0x11001482u}, st);
        h.Expect("copy_x_w", st.x[2], 33, 0x11001482u);
        h.Expect("copy_preserve", st.x[4], st.x[1] + 1, 0x11001482u);
    }
}

void TestCompare(Harness& h) {
    for (double a : {1.0, 2.0, -0.0, std::numeric_limits<double>::quiet_NaN()}) {
        for (double b : {1.0, 2.0, 0.0, std::numeric_limits<double>::quiet_NaN()}) {
            const uint32_t nzcv = (std::isnan(a) || std::isnan(b)) ? 0x3u : a == b ? 0x6u : a < b ? 0x8u : 0x2u;
            const bool n = nzcv & 8u, z = nzcv & 4u, c = nzcv & 2u, v = nzcv & 1u;
            const bool conds[14] = {z, !z, c, !c, n, !n, v, !v, c && !z, !c || z, n == v, n != v, !z && n == v, z || n != v};
            for (uint32_t cond = 0; cond < 14; ++cond) {
                const uint32_t fcmp = 0x1E602000u | (1u << 16) | (0u << 5);         // fcmp d0, d1
                const uint32_t cset = 0x1A9F07E0u | ((cond ^ 1u) << 12) | 2u;       // cset w2, cond
                CpuState st{};
                st.v[0][0] = DBits(a); st.v[1][0] = DBits(b);
                h.Run({fcmp, cset}, st);
                h.Expect("fcmp_cset", st.x[2], conds[cond] ? 1u : 0u, fcmp | cond);
            }
        }
    }
}

} // namespace

void TestPackedInteger(Harness& h) {
    using Bytes = std::array<uint8_t, 16>;
    auto load = [](const void* p, unsigned offset, unsigned bytes) {
        uint64_t result = 0;
        std::memcpy(&result, static_cast<const uint8_t*>(p) + offset, bytes);
        return result;
    };
    auto check = [&](const char* what, uint32_t op, CpuState& st, Bytes result) {
        h.Run({op}, st);
        for (unsigned j = 0; j < 2; ++j)
            h.Expect(what, st.v[op & 31u][j], load(result.data(), 8 * j, 8), op);
    };
    auto init = [](CpuState& st) {
        for (unsigned v = 0; v < 32; ++v) {
            st.v[v][0] = 0xffff80007fff0041ull ^ (v * 0x5010040401ull);
            st.v[v][1] = 0x80018080ff00ff7full + v * 0x100101ull;
        }
    };
    for (unsigned sz = 0; sz < 3; ++sz) {
        const unsigned bytes = 1u << sz;
        for (unsigned q : {0u, 1u}) for (unsigned u : {0u, 1u}) for (unsigned rd : {0u, 17u}) {
            for (unsigned sh = 0; sh <= 8 * bytes; ++sh) {
                CpuState st{};
                init(st);
                if (rd == 17u) st.v[0][1] = UINT64_MAX;
                Bytes out{};
                if (q) std::memcpy(out.data(), st.v[rd], 8);
                const uint32_t op = sh ? 0x0f008400u | ((16 * bytes - sh) << 16) | (u << 11) :
                                         0x0e212800u | (sz << 22);
                for (unsigned j = 0; j < 8; j += bytes) {
                    const uint64_t x = load(st.v[0], 2 * j, bytes * 2);
                    const uint64_t y = (x + (u && sh ? 1ull << (sh - 1) : 0ull)) >> sh;
                    std::memcpy(out.data() + q * 8 + j, &y, bytes);
                }
                check("narrow", op | (q << 30) | rd, st, out);
            }
            for (unsigned acc : {0u, 1u}) {
                CpuState st{};
                init(st);
                Bytes out{};
                const unsigned op = 0x0e202800u | (sz << 22) | (u << 29) | (q << 30) | (acc << 14) | rd;
                for (unsigned j = 0; j < (q ? 16u : 8u); j += 2 * bytes) {
                    uint64_t x = acc ? load(st.v[rd], j, 2 * bytes) : 0u;
                    for (unsigned off : {j, j + bytes}) {
                        uint64_t elem = load(st.v[0], off, bytes);
                        if (!u && (elem >> (8 * bytes - 1))) elem |= UINT64_MAX << (8 * bytes);
                        x += elem;
                    }
                    std::memcpy(out.data() + j, &x, 2 * bytes);
                }
                check("pair_long", op, st, out);
            }
        }
    }
    for (unsigned len = 1; len <= 4; ++len) for (unsigned keep : {0u, 1u})
        for (unsigned q : {0u, 1u}) for (unsigned rd : {0u, 31u, 23u, 7u}) {
            CpuState st{};
            init(st);
            const Bytes index{0, 15, 16, 31, 32, 47, 48, 63, 64, 65, 127, 128, 255, 12, 56, 27};
            std::memcpy(st.v[7], index.data(), 16);
            Bytes out{};
            for (unsigned j = 0; j < (q ? 16u : 8u); ++j) {
                const unsigned idx = index[j];
                if (idx < len * 16)
                    out[j] = load(st.v[(31u + idx / 16) & 31u], idx & 15u, 1);
                else if (keep) out[j] = load(st.v[rd], j, 1);
            }
            check("table", 0x0e0703e0u | (q << 30) | ((len - 1) << 13) | (keep << 12) | rd, st, out);
        }
}

void TestDirtyPageTracking(Harness& h) {
    // Dedicated JIT instance with an 8 MiB dirty-page table attached BEFORE block compilation.
    std::vector<uint8_t> dirty(mariachii::cpu::kDirtyPageEntries, 0u);
    A64Jit djit;
    djit.SetDirtyPageTable(dirty.data());
    if (!djit.Init(h.fastmem, 4u << 20)) {
        h.Fail("dp_init", 0, 1, 0);
        return;
    }

    // Use pages inside h.map (guest VA kGuestBase + 0x200000 .. +0x240000) for store targets.
    const uint64_t code_base = kGuestBase + 0x100000ull;
    const uint64_t data_base = kGuestBase + 0x200000ull;
    uint64_t pc = code_base;

    auto run_dp = [&](std::initializer_list<uint32_t> code, CpuState& st) {
        std::vector<uint32_t> prog(code);
        prog.push_back(kEnd);
        std::memcpy(h.fastmem + pc, prog.data(), prog.size() * 4u);
        const uint64_t saved_x[8] = {st.x[0], st.x[1], st.x[2], st.x[3], st.x[4], st.x[5], st.x[6], st.x[7]};
        uint64_t saved_v[4][2];
        std::memcpy(saved_v, st.v, sizeof(saved_v));
        djit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        std::memcpy(st.x, saved_x, sizeof(saved_x));
        std::memcpy(st.v, saved_v, sizeof(saved_v));
        const HaltReason halt = djit.RunUntilHalt(st);
        h.Expect("dp_halt", static_cast<uint64_t>(halt), static_cast<uint64_t>(HaltReason::Svc), *code.begin());
        pc += (prog.size() * 4u + 63u) & ~63ull;
    };
    auto pg_idx = [](uint64_t va) -> size_t {
        return static_cast<size_t>((va >> mariachii::cpu::kDirtyPageShift) & (mariachii::cpu::kDirtyPageEntries - 1u));
    };
    constexpr uint32_t kSh = mariachii::cpu::kDirtyPageShift;
    constexpr uint64_t kSz = mariachii::cpu::kDirtyPageSize;
    auto clear_window = [&]() {
        for (uint64_t p = 0; p < 32u; ++p) dirty[pg_idx(data_base + (p << kSh))] = 0u;
    };

    // 1. STR (64-bit), STRB (8-bit), STRH (16-bit), STUR (negative disp), STP (16-byte pair), ST1 (16-byte SIMD)
    struct StoreCase {
        const char* name;
        uint32_t insn;
        uint64_t addr_off;
        uint64_t page;
    };
    const StoreCase cases[] = {
        {"str_x",   0xF9000001u, 0x000u, 1u}, // str  x1, [x0]
        {"strb_w",  0x39000001u, 0x010u, 2u}, // strb w1, [x0]
        {"strh_w",  0x79000001u, 0x020u, 3u}, // strh w1, [x0]
        {"stur_x",  0xF81F8001u, 0x040u, 4u}, // stur x1, [x0, #-8]
        {"stp_x",   0xA9000801u, 0x080u, 5u}, // stp  x1, x2, [x0]
        {"st1_16b", 0x4C007800u, 0x100u, 6u}, // st1  {v0.16b}, [x0]
        {"dc_zva",  0xD50B7420u, 0x200u, 7u}, // dc   zva, x0
    };
    for (const auto& tc : cases) {
        clear_window();
        CpuState st{};
        st.x[0] = data_base + (tc.page << kSh) + tc.addr_off;
        st.x[1] = 0x1122334455667788ull;
        st.x[2] = 0x99AABBCCDDEEFF00ull;
        st.v[0][0] = 0xCAFEBABE12345678ull;
        st.v[0][1] = 0xDEADBEEF87654321ull;
        run_dp({tc.insn}, st);
        h.Expect(tc.name, dirty[pg_idx(data_base + (tc.page << kSh))], 1u, tc.insn);
        h.Expect("dp_adj_clean", dirty[pg_idx(data_base + ((tc.page + 1u) << kSh))], 0u, tc.insn);
    }

    // 2. Exclusive store (LDXR + STXR), LSE CAS (64-bit), LSE CASP (64-bit pair)
    {
        clear_window();
        const uint64_t a_ex = data_base + (8ull << kSh);
        std::memset(h.fastmem + a_ex, 0, 64);
        CpuState st{};
        st.x[0] = a_ex;
        st.x[1] = 0xAABBCCDD11223344ull;
        run_dp({0xC85F7C02u, 0xC8037C01u}, st);
        h.Expect("stxr_ok", st.x[3], 0u, 0xC8037C01u);
        h.Expect("stxr_dp", dirty[pg_idx(a_ex)], 1u, 0xC8037C01u);
    }
    {
        clear_window();
        const uint64_t a_cas = data_base + (9ull << kSh);
        const uint64_t init_v = 0x1234ull;
        std::memcpy(h.fastmem + a_cas, &init_v, 8);
        CpuState st{};
        st.x[0] = a_cas;
        st.x[1] = 0x5678ull;
        st.x[2] = 0x1234ull;
        run_dp({0xC8A27C01u}, st);
        uint64_t got_v = 0;
        std::memcpy(&got_v, h.fastmem + a_cas, 8);
        h.Expect("cas_val", got_v, 0x5678ull, 0xC8A27C01u);
        h.Expect("cas_dp", dirty[pg_idx(a_cas)], 1u, 0xC8A27C01u);
    }
    {
        clear_window();
        const uint64_t a_casp = data_base + (10ull << kSh);
        const uint64_t init_p[2] = {0x1111ull, 0x2222ull};
        std::memcpy(h.fastmem + a_casp, init_p, 16);
        CpuState st{};
        st.x[4] = a_casp;
        st.x[0] = 0x3333ull; st.x[1] = 0x4444ull;
        st.x[2] = 0x1111ull; st.x[3] = 0x2222ull;
        run_dp({0x48227C80u}, st);
        uint64_t got_p[2]{};
        std::memcpy(got_p, h.fastmem + a_casp, 16);
        h.Expect("casp_lo", got_p[0], 0x3333ull, 0x48227C80u);
        h.Expect("casp_hi", got_p[1], 0x4444ull, 0x48227C80u);
        h.Expect("casp_dp", dirty[pg_idx(a_casp)], 1u, 0x48227C80u);
    }

    // 3. Cross-page unaligned 8-byte store spanning page 12 and page 13
    {
        clear_window();
        const uint64_t p12 = data_base + (12ull << kSh);
        const uint64_t p13 = data_base + (13ull << kSh);
        CpuState st{};
        st.x[0] = p12 + (kSz - 4ull);
        st.x[1] = 0xFEDCBA9876543210ull;
        run_dp({0xF9000001u}, st); // str x1, [x0]
        h.Expect("cross_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("cross_p1", dirty[pg_idx(p13)], 1u, 0xF9000001u);
        h.Expect("cross_p2_clean", dirty[pg_idx(data_base + (14ull << kSh))], 0u, 0xF9000001u);

        // Exact 1-store fast-path boundary: 8-byte store at +(kSz-8) stays in p12; +(kSz-7) crosses into p13.
        clear_window();
        st = {};
        st.x[0] = p12 + (kSz - 8ull);
        st.x[1] = 0x1122334455667788ull;
        run_dp({0xF9000001u}, st);
        h.Expect("edge_stay_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("edge_stay_p1_clean", dirty[pg_idx(p13)], 0u, 0xF9000001u);

        clear_window();
        st = {};
        st.x[0] = p12 + (kSz - 7ull);
        st.x[1] = 0x1122334455667788ull;
        run_dp({0xF9000001u}, st);
        h.Expect("edge_cross_p0", dirty[pg_idx(p12)], 1u, 0xF9000001u);
        h.Expect("edge_cross_p1_dirty", dirty[pg_idx(p13)], 1u, 0xF9000001u);
    }

    // 4. 3-state (0 -> 1 -> 2 -> 0) concurrent-write safety:
    {
        clear_window();
        const size_t i15 = pg_idx(data_base + (15ull << kSh));
        const size_t i16 = pg_idx(data_base + (16ull << kSh));
        dirty[i15] = 2u;
        dirty[i16] = 2u;
        CpuState st{};
        st.x[0] = data_base + (15ull << kSh) + 0x100u;
        st.x[1] = 0x42ull;
        run_dp({0xF9000001u}, st);
        uint8_t exp15 = 2u, exp16 = 2u;
        __atomic_compare_exchange_n(&dirty[i15], &exp15, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        __atomic_compare_exchange_n(&dirty[i16], &exp16, 0u, false, __ATOMIC_ACQ_REL, __ATOMIC_RELAXED);
        h.Expect("cas3_conc_kept", dirty[i15], 1u, 0xF9000001u);
        h.Expect("cas3_clean_clr", dirty[i16], 0u, 0xF9000001u);
    }

    // 5. MarkGuestDirtyPages helper across multi-page & boundary spans
    {
        clear_window();
        const uint64_t base_s = data_base + (20ull << kSh) + (kSz - 0x100u);
        mariachii::cpu::MarkGuestDirtyPages(dirty.data(), base_s, 2ull * kSz + 0x200ull); // touches pages 20..23
        h.Expect("mark_p20", dirty[pg_idx(data_base + (20ull << kSh))], 1u, 0u);
        h.Expect("mark_p21", dirty[pg_idx(data_base + (21ull << kSh))], 1u, 0u);
        h.Expect("mark_p22", dirty[pg_idx(data_base + (22ull << kSh))], 1u, 0u);
        h.Expect("mark_p23", dirty[pg_idx(data_base + (23ull << kSh))], 1u, 0u);
        h.Expect("mark_p24_clean", dirty[pg_idx(data_base + (24ull << kSh))], 0u, 0u);
    }

    // 6. Rotating indirect dirty_pages_ptr (zero-RFO multi-table mode)
    {
        std::vector<uint8_t> d0(mariachii::cpu::kDirtyPageEntries, 0u);
        std::vector<uint8_t> d1(mariachii::cpu::kDirtyPageEntries, 0u);
        std::atomic<uint8_t*> active_dp{d0.data()};
        A64Jit rjit;
        rjit.SetDirtyPageTablePtr(&active_dp);
        if (!rjit.Init(h.fastmem, 4u << 20)) {
            h.Fail("rdp_init", 0, 1, 0);
            return;
        }
        const uint64_t rpc = code_base + 0x40000ull;
        const uint32_t prog[2] = {0xF9000001u, kEnd}; // str x1, [x0]; svc #0
        std::memcpy(h.fastmem + rpc, prog, sizeof(prog));
        const uint64_t a0 = data_base + (25ull << kSh) + 0x40u;
        const uint64_t a1 = data_base + (26ull << kSh) + 0x40u;
        CpuState st{};
        rjit.InitState(st, 0, rpc, kGuestBase + (8u << 20));
        st.x[0] = a0; st.x[1] = 0xAA55ull;
        rjit.RunUntilHalt(st);
        h.Expect("rdp_t0_hit", d0[pg_idx(a0)], 1u, 0xF9000001u);
        h.Expect("rdp_t1_clean", d1[pg_idx(a0)], 0u, 0xF9000001u);
        // Flip active pointer without recompiling block -> subsequent store must land in d1!
        active_dp.store(d1.data(), std::memory_order_release);
        rjit.InitState(st, 0, rpc, kGuestBase + (8u << 20));
        st.x[0] = a1; st.x[1] = 0x55AAull;
        rjit.RunUntilHalt(st);
        h.Expect("rdp_t1_hit", d1[pg_idx(a1)], 1u, 0xF9000001u);
        h.Expect("rdp_t0_clean", d0[pg_idx(a1)], 0u, 0xF9000001u);
        // Two byte stores form a variable-width span. Exercise the shared
        // dirty stubs from a nested guest call and rotate tables without
        // recompiling that call. Include the first inline-only width.
        auto& cfg = mariachii::hot::GlobalHotConfig();
        for (unsigned compact = 0; compact <= 1; ++compact) {
            if (!cfg.StageTransaction({{"jit_compact_marks", compact ? "1" : "0"}}) ||
                !cfg.CommitAtFrameBoundary(compact + 1)) {
                h.Fail("rdp_toggle", 0, 1, 0);
                break;
            }
            for (uint32_t width = 1; width <= 65; ++width) {
                const auto entry = rpc + 64u * (width + compact * 128u);
                const uint32_t code[] = {
                    0x94000002u, kEnd,  // bl +8
                    0x39000001u, 0x39000002u | ((width - 1u) << 10), // strb w1/w2
                    0xD65F03C0u, // ret
                };
                std::memcpy(h.fastmem + entry, code, sizeof(code));
                for (uint32_t cross = 0; cross < 2; ++cross) {
                    const auto boundary = data_base + (17ull << kSh);
                    const size_t next = pg_idx(boundary);
                    const auto start = boundary - width + cross;
                    auto& table = cross ? d1 : d0;
                    auto& other = cross ? d0 : d1;
                    table[next - 1] = 2;
                    table[next] = other[next - 1] = other[next] = 0;
                    active_dp.store(table.data(), std::memory_order_release);
                    rjit.InitState(st, 0, entry, kGuestBase + (8u << 20));
                    st.x[0] = start;
                    st.x[1] = 0x55;
                    st.x[2] = 0xAA;
                    const auto halt = rjit.RunUntilHalt(st);
                    h.Expect("rdp_ret", halt == HaltReason::Svc, 1u, width);
                    h.Expect("rdp_first", table[next - 1], cross && width == 1 ? 2u : 1u, width);
                    h.Expect("rdp_cross", table[next], cross, width);
                    h.Expect("rdp_inactive", other[next - 1] | other[next], 0u, width);
                    h.Expect("rdp_data", h.fastmem[start + width - 1], 0xAA, width);
                }
            }
        }
        cfg.StageRestoreBaseline();
        cfg.CommitAtFrameBoundary(3);
    }
}

void TestHwCallRet(Harness& h) {
    auto enc_b = [](int32_t delta_insns, bool is_bl) -> uint32_t {
        return (is_bl ? 0x94000000u : 0x14000000u) | (static_cast<uint32_t>(delta_insns) & 0x03FFFFFFu);
    };
    auto place = [&](uint64_t pc, std::initializer_list<uint32_t> code) {
        std::vector<uint32_t> v(code);
        std::memcpy(h.fastmem + pc, v.data(), v.size() * 4u);
    };
    const uint64_t base = (h.next_pc + 0xFFFull) & ~0xFFFull;
    h.next_pc = base + 0x8000ull;

    // The first caller compiles the callee. A second caller can reuse its
    // straight-line body, preserving both the callee's PC and the new LR.
    {
        const uint64_t fn = base + 0x6400u;
        const uint64_t mem = kGuestBase + 0x280000u;
        place(fn, {0xAA1E03E2u, 0x10000003u, 0xB9400020u, 0x91001400u, 0xD65F03C0u});
        const auto before = h.jit.InlinedCalls();
        for (int i = 1; i <= 2; ++i) {
            const auto caller = fn + 0x100u * i;
            place(caller, {enc_b(-64 * i, true), kEnd});
            place(mem, {uint32_t(7 + i)});
            CpuState st{};
            h.jit.InitState(st, 0, caller, kGuestBase + (8u << 20));
            st.x[1] = mem;
            const auto halt = h.jit.RunUntilHalt(st);
            h.Expect("leaf_exit", halt == HaltReason::Svc, 1, 0);
            h.Expect("leaf_load", st.x[0], 12 + i, 0);
            h.Expect("leaf_lr", st.x[2], caller + 4, 0);
            h.Expect("leaf_pc", st.x[3], fn + 4, 0);
        }
        h.Expect("leaf_inlined", h.jit.InlinedCalls() - before, 1, 0);
        // A leaf modifying the return address must use the guarded RET path.
        const auto ret = fn + 0x40;
        place(ret, {0x910013DEu, 0xD65F03C0u}); // add x30, x30, #4
        h.jit.GetOrCompile(ret);
        const auto count = h.jit.InlinedCalls();
        place(ret + 0x100, {enc_b(-64, true), 0x91000400u, kEnd});
        CpuState st{};
        h.jit.InitState(st, 0, ret + 0x100, kGuestBase + (8u << 20));
        st.x[0] = 46;
        h.Expect("leaf_redirect_exit", h.jit.RunUntilHalt(st) == HaltReason::Svc, 1, 0);
        h.Expect("leaf_redirect", st.x[0], 46, 0);
        h.Expect("leaf_guard", h.jit.InlinedCalls(), count, 0);
    }

    // 1. Deep recursive BL (depth 48 > 32 HW-RAS limit): sum(1..48) == 1176
    const uint64_t rec_fn = base + 0x0000ull;
    const uint64_t rec_main = base + 0x0100ull;
    place(rec_fn, {
        0xB4000100u, // cbz x0, +8 (-> ret)
        0xA9BE7BFDu, // stp x29, x30, [sp, #-32]!
        0xF9000BE0u, // str x0, [sp, #16]
        0xD1000400u, // sub x0, x0, #1
        enc_b(-4, true), // bl rec_fn
        0xF9400BE1u, // ldr x1, [sp, #16]
        0x8B010000u, // add x0, x0, x1
        0xA8C27BFDu, // ldp x29, x30, [sp], #32
        0xD65F03C0u, // ret
    });
    place(rec_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(rec_fn) - static_cast<int64_t>(rec_main)) / 4), true),
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, rec_main, kGuestBase + (8u << 20));
        st.x[0] = 48ull;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_rec_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0x94000000u);
        h.Expect("hw_rec_sum48", st.x[0], 1176ull, 0x94000000u);
    }

    // 2. Cross-region BL + BLR + tail-call B + RET (run twice to test back-patched CALL & warm icache!)
    const uint64_t add7_pc = base + 0x1000ull;
    const uint64_t tail_pc = base + 0x2000ull;
    const uint64_t call_main = base + 0x3000ull;
    place(add7_pc, {
        0x91001C00u, // add x0, x0, #7
        0xD65F03C0u, // ret
    });
    place(tail_pc, {
        0x91000C00u, // add x0, x0, #3
        enc_b(static_cast<int32_t>((static_cast<int64_t>(add7_pc) - static_cast<int64_t>(tail_pc + 4)) / 4), false), // b add7
    });
    place(call_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(add7_pc) - static_cast<int64_t>(call_main)) / 4), true), // bl add7 (+7)
        0xD63F0020u, // blr x1 (tail_pc: +10 via tail call!)
        enc_b(static_cast<int32_t>((static_cast<int64_t>(tail_pc) - static_cast<int64_t>(call_main + 8)) / 4), true), // bl tail_pc (+10)
        0xD63F0040u, // blr x2 (add7_pc: +7)
        kEnd,
    });
    for (int iter = 0; iter < 3; ++iter) {
        CpuState st{};
        h.jit.InitState(st, 0, call_main, kGuestBase + (8u << 20));
        st.x[0] = 5ull;
        st.x[1] = tail_pc;
        st.x[2] = add7_pc;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_blr_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD63F0020u);
        h.Expect("hw_blr_res", st.x[0], 39ull, 0xD63F0020u); // 5 + 7 + 10 + 10 + 7 = 39
    }

    // 3. Mismatched RET (1-frame skip: inner overwrites X30 with outer return PC) + nested SVC unwind
    const uint64_t skip_inner = base + 0x4000ull;
    const uint64_t skip_mid = base + 0x4100ull;
    const uint64_t skip_main = base + 0x4200ull;
    place(skip_inner, {
        0x91005000u, // add x0, x0, #20
        0xAA0203FEu, // mov x30, x2 (skip skip_mid -> return straight to skip_main!)
        0xD65F03C0u, // ret
    });
    place(skip_mid, {
        0xAA1E03E2u, // mov x2, x30 (save outer ret addr in x2)
        enc_b(static_cast<int32_t>((static_cast<int64_t>(skip_inner) - static_cast<int64_t>(skip_mid + 4)) / 4), true),
        0x910FA000u, // add x0, x0, #1000 (MUST BE SKIPPED!)
        0xD65F03C0u, // ret
    });
    place(skip_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(skip_mid) - static_cast<int64_t>(skip_main)) / 4), true),
        0x91000400u, // add x0, x0, #1
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, skip_main, kGuestBase + (8u << 20));
        st.x[0] = 100ull;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("hw_skip_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD65F03C0u);
        h.Expect("hw_skip_res", st.x[0], 121ull, 0xD65F03C0u);
    }

    // 4. Nested SVC inside BL unwinds RSP cleanly so caller resumes properly after SVC
    const uint64_t svc_callee = base + 0x5000ull;
    const uint64_t svc_main = base + 0x5100ull;
    place(svc_callee, {
        0x91002800u, // add x0, x0, #10
        kEnd,        // svc #0 (exits from depth 1 -> EmitExit must restore trampoline_rsp!)
        0x91001400u, // add x0, x0, #5
        0xD65F03C0u, // ret (host stack is now empty -> ColdStub::RetMiss returns via X30!)
    });
    place(svc_main, {
        enc_b(static_cast<int32_t>((static_cast<int64_t>(svc_callee) - static_cast<int64_t>(svc_main)) / 4), true),
        0x91000800u, // add x0, x0, #2
        kEnd,
    });
    {
        CpuState st{};
        h.jit.InitState(st, 0, svc_main, kGuestBase + (8u << 20));
        st.x[0] = 1ull;
        const HaltReason hr1 = h.jit.RunUntilHalt(st);
        h.Expect("hw_svc1_halt", static_cast<uint64_t>(hr1), static_cast<uint64_t>(HaltReason::Svc), kEnd);
        h.Expect("hw_svc1_x0", st.x[0], 11ull, kEnd);
        // Resume after SVC inside callee, then RET back to svc_main -> final SVC
        const HaltReason hr2 = h.jit.RunUntilHalt(st);
        h.Expect("hw_svc2_halt", static_cast<uint64_t>(hr2), static_cast<uint64_t>(HaltReason::Svc), kEnd);
        h.Expect("hw_svc2_x0", st.x[0], 18ull, kEnd); // 11 + 5 + 2 = 18
    }
}

void TestRipSafepoint(Harness& h) {
    const uint64_t pc = kGuestBase + 0x50000ull;
    const uint32_t loop_code[] = {
        0x91000400u, // add x0, x0, #1
        0xF1000421u, // subs x1, x1, #1
        0x54FFFFC1u, // b.ne -8 (back to loop_code[0])
        kEnd,
    };
    std::memcpy(h.fastmem + pc, loop_code, sizeof(loop_code));

    // 1. No preempt: runs all 50 iterations cleanly.
    volatile uint32_t my_preempt = 0;
    h.jit.SetCorePreempt(0, false);
    h.jit.SetCorePreempt(2, false);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 50;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_none_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        h.Expect("rip_sp_none_x0", st.x[0], 50ull, 0);
    }
    // 2. Another core preempted (global flag != 0, own my_preempt == 0): cold verify resumes seamlessly!
    h.jit.SetCorePreempt(2, true);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 35;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_other_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        h.Expect("rip_sp_other_x0", st.x[0], 35ull, 0);
    }
    // 3. Own core preempted (global flag != 0 AND my_preempt == 1): halts immediately with SliceDone at loop pc.
    my_preempt = 1;
    h.jit.SetCorePreempt(0, true);
    {
        CpuState st{};
        h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
        st.preempt_ptr = &my_preempt;
        st.x[0] = 0; st.x[1] = 100;
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("rip_sp_own_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::SliceDone), 0);
        h.Expect("rip_sp_own_pc", st.pc, pc, 0);
    }
    h.jit.SetCorePreempt(0, false);
    h.jit.SetCorePreempt(2, false);
}

void TestGprFastPaths(Harness& h) {
    const uint64_t pc = kGuestBase + 0x52000ull;
    const uint64_t buf_va = kGuestBase + (4u << 20);
    auto* buf64 = reinterpret_cast<uint64_t*>(h.fastmem + buf_va);
    buf64[0] = 0x1122334455667788ull;
    buf64[1] = 0x99AABBCCDDEEFF00ull;
    buf64[2] = 0xCAFEBABE12345678ull;
    buf64[3] = 0xDEADBEEF87654321ull;
    const uint32_t code[] = {
        0x910103E0u, // add x0, sp, #0x40 (LEA pinned <- SP)
        0xD1004001u, // sub x1, x0, #0x10 (LEA pinned <- pinned)
        0x11001C22u, // add w2, w1, #7 (32-bit zero-ext LEA)
        0x91004294u, // add x20, x20, #16 (unpinned direct mem RMW)
        0xD1002294u, // sub x20, x20, #8
        0x8B020C63u, // add x3, x3, x2, lsl #3 (LEA indexed scale 8)
        0x92401C00u, // and x0, x0, #0xFF (logical imm pinned)
        0x1B027C28u, // mul w8, w1, w2 (MUL pinned 32-bit)
        0x53001FA9u, // uxtb w9, w29 (REX on RDI!)
        0x53003C2Au, // uxth w10, w1 (REX on RBP!)
        0x93407FA4u, // sxtw x4, w29 (SXTW on RDI!)
        0xD342FC00u, // lsr x0, x0, #2 (in-place pinned LSR)
        0xF865788Bu, // ldr x11, [x4, x5, lsl #3] -> will be patched below
        kEnd,
    };
    // Run arithmetic & extend checks
    std::memcpy(h.fastmem + pc, code, sizeof(code));
    uint32_t patched_ldr = 0xF86678EBu; // ldr x11, [x7, x6, lsl #3]
    std::memcpy(h.fastmem + pc + 12 * 4, &patched_ldr, 4);
    CpuState st{};
    h.jit.InitState(st, 0, pc, 0x0000000100001000ull);
    st.x[3] = 100ull;
    st.x[6] = 2ull;
    st.x[7] = buf_va;
    st.x[20] = 1000ull;
    st.x[29] = 0x00000000FFFFFF85ull;
    const HaltReason hr = h.jit.RunUntilHalt(st);
    h.Expect("gpr_fast_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
    h.Expect("gpr_lea_sub", st.x[1], 0x0000000100001030ull, 0);
    h.Expect("gpr_lea_w", st.x[2], 0x00001037ull, 0);
    h.Expect("gpr_mem_rmw", st.x[20], 1008ull, 0);
    h.Expect("gpr_lea_scale", st.x[3], 100ull + (0x00001037ull << 3), 0);
    h.Expect("gpr_and_lsr", st.x[0], 0x40ull >> 2, 0);
    h.Expect("gpr_mul_w", st.x[8], static_cast<uint32_t>(0x1030u * 0x1037u), 0);
    h.Expect("gpr_uxtb_rdi", st.x[9], 0x85ull, 0);
    h.Expect("gpr_uxth_rbp", st.x[10], 0x1030ull, 0);
    h.Expect("gpr_sxtw_rdi", st.x[4], 0xFFFFFFFFFFFFFF85ull, 0);
    h.Expect("gpr_ldr_reg_lsl3", st.x[11], buf64[2], 0);

    // Aliasing LDP X0, X1, [X0, #0] and LDP X2, X1, [X1, #0]
    const uint64_t pc2 = kGuestBase + 0x52400ull;
    const uint32_t code2[] = {
        0xA9400400u, // ldp x0, x1, [x0]
        0xA9400863u, // ldp x3, x2, [x3]
        0xF84080A5u, // ldur x5, [x5, #8]
        0xBC4040C0u, // ldur s0, [x6, #4]
        kEnd,
    };
    std::memcpy(h.fastmem + pc2, code2, sizeof(code2));
    CpuState st2{};
    h.jit.InitState(st2, 0, pc2, kGuestBase + (8u << 20));
    st2.x[0] = buf_va;
    st2.x[3] = buf_va + 16;
    st2.x[5] = buf_va;
    st2.x[6] = buf_va;
    st2.v[0][0] = ~0ull; st2.v[0][1] = ~0ull;
    h.jit.RunUntilHalt(st2);
    h.Expect("ldp_alias_x0", st2.x[0], buf64[0], 0);
    h.Expect("ldp_alias_x1", st2.x[1], buf64[1], 0);
    h.Expect("ldp_alias_x3", st2.x[3], buf64[2], 0);
    h.Expect("ldp_alias_x2", st2.x[2], buf64[3], 0);
    h.Expect("ldur_x5", st2.x[5], buf64[1], 0);
    h.Expect("ldur_s0_lo", st2.v[0][0], 0x11223344ull, 0); // hi32 of buf64[0] at +4, bits 32..63 zeroed
    h.Expect("ldur_s0_hi", st2.v[0][1], 0ull, 0);
}

void TestVexFpSimd(Harness& h) {
    const uint64_t pc = kGuestBase + 0x54000ull;
    auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
    auto dbits = [](double d) -> uint64_t { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; };
    auto pack4f = [&](float a, float b, float c, float d, uint64_t out[2]) {
        out[0] = static_cast<uint64_t>(fbits(a)) | (static_cast<uint64_t>(fbits(b)) << 32);
        out[1] = static_cast<uint64_t>(fbits(c)) | (static_cast<uint64_t>(fbits(d)) << 32);
    };
    const uint32_t code[] = {
        0x1E212802u, // fadd s2, s0, s1 (scalar S, must zero upper 96 bits!)
        0x1E640863u, // fmul d3, d3, d4 (scalar D rd==rn, must zero upper 64 bits!)
        0x1F011805u, // fmadd s5, s0, s1, s6 (scalar FMADD direct PinnedV(5))
        0x4E27D4C7u, // fadd v7.4s, v6.4s, v7.4s (vector 4S rd==rm!)
        0x4E28CCEAu, // fmla v10.4s, v7.4s, v8.4s (unpinned rd=10, pinned v8!)
        0x4E27CD08u, // fmla v8.4s, v8.4s, v7.4s (pinned rd=v8: tests kNumPinnedV=10!)
        0x4F861829u, // fmla v9.4s, v1.4s, v6.s[2] (H=1,L=0 -> eidx=2, pinned rm=v6=3.0f)
        0x4FB01820u, // fmla v0.4s, v1.4s, v16.s[3] (M=1,rm=0->v16, H=1,L=1->eidx=3, VbroadcastssLoad!)
        0x0F829024u, // fmul v4.2s, v1.2s, v2.s[0] (2S: must zero upper 64 bits!)
        kEnd,
    };
    std::memcpy(h.fastmem + pc, code, sizeof(code));
    CpuState st{};
    h.jit.InitState(st, 0, pc, kGuestBase + (8u << 20));
    pack4f(2.0f, 99.0f, 88.0f, 77.0f, st.v[0]);
    pack4f(3.0f, 4.0f, 5.0f, 6.0f, st.v[1]);
    pack4f(10.0f, 20.0f, 30.0f, 40.0f, st.v[2]);
    st.v[3][0] = dbits(2.5); st.v[3][1] = 0xDEADBEEFCAFEBABEull;
    st.v[4][0] = dbits(4.0); st.v[4][1] = 0x1122334455667788ull;
    pack4f(1.0f, 2.0f, 3.0f, 4.0f, st.v[6]);
    pack4f(10.0f, 20.0f, 30.0f, 40.0f, st.v[7]);
    pack4f(1.0f, 1.0f, 1.0f, 1.0f, st.v[8]);
    pack4f(5.0f, 6.0f, 7.0f, 8.0f, st.v[9]);
    pack4f(0.5f, 0.5f, 0.5f, 0.5f, st.v[10]);
    pack4f(0.0f, 0.0f, 0.0f, 2.0f, st.v[16]); // v16.s[3] = 2.0f

    const HaltReason hr = h.jit.RunUntilHalt(st);
    h.Expect("vex_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
    // s2 = 2+3 = 5.0f, upper 96 bits MUST be 0!
    h.Expect("vex_fadd_s_lo", st.v[2][0], static_cast<uint64_t>(fbits(5.0f)), 0);
    h.Expect("vex_fadd_s_hi", st.v[2][1], 0ull, 0);
    // d3 = 2.5*4.0 = 10.0, upper 64 bits MUST be 0!
    h.Expect("vex_fmul_d_lo", st.v[3][0], dbits(10.0), 0);
    h.Expect("vex_fmul_d_hi", st.v[3][1], 0ull, 0);
    // s5 = 1.0 + 2.0*3.0 = 7.0f, upper 96 bits 0!
    h.Expect("vex_fmadd_s_lo", st.v[5][0], static_cast<uint64_t>(fbits(7.0f)), 0);
    h.Expect("vex_fmadd_s_hi", st.v[5][1], 0ull, 0);
    // v7 = (1,2,3,4) + (10,20,30,40) = (11,22,33,44)
    uint64_t exp_v7[2]; pack4f(11.0f, 22.0f, 33.0f, 44.0f, exp_v7);
    h.Expect("vex_vadd_4s_lo", st.v[7][0], exp_v7[0], 0);
    h.Expect("vex_vadd_4s_hi", st.v[7][1], exp_v7[1], 0);
    // v10 = 0.5 + v7*1 = (11.5, 22.5, 33.5, 44.5)
    uint64_t exp_v10[2]; pack4f(11.5f, 22.5f, 33.5f, 44.5f, exp_v10);
    h.Expect("vex_fmla_v10_lo", st.v[10][0], exp_v10[0], 0);
    h.Expect("vex_fmla_v10_hi", st.v[10][1], exp_v10[1], 0);
    // v8 = 1 + 1*v7 = (12, 23, 34, 45)
    uint64_t exp_v8[2]; pack4f(12.0f, 23.0f, 34.0f, 45.0f, exp_v8);
    h.Expect("vex_fmla_v8_lo", st.v[8][0], exp_v8[0], 0);
    h.Expect("vex_fmla_v8_hi", st.v[8][1], exp_v8[1], 0);
    // v9 = (5,6,7,8) + (3,4,5,6) * v6.s[2](3.0f) = (14,18,22,26)
    uint64_t exp_v9[2]; pack4f(14.0f, 18.0f, 22.0f, 26.0f, exp_v9);
    h.Expect("vex_fmla_elem_p_lo", st.v[9][0], exp_v9[0], 0);
    h.Expect("vex_fmla_elem_p_hi", st.v[9][1], exp_v9[1], 0);
    // v0 = (2,99,88,77) + (3,4,5,6)*2.0f = (8, 107, 98, 89)
    uint64_t exp_v0[2]; pack4f(8.0f, 107.0f, 98.0f, 89.0f, exp_v0);
    h.Expect("vex_fmla_elem_u_lo", st.v[0][0], exp_v0[0], 0);
    h.Expect("vex_fmla_elem_u_hi", st.v[0][1], exp_v0[1], 0);
    // v4 = (3,4) * v2.s[0](5.0f) = (15, 20), upper 64 bits ZEROED!
    uint64_t exp_v4[2]; pack4f(15.0f, 20.0f, 0.0f, 0.0f, exp_v4);
    h.Expect("vex_fmul_2s_lo", st.v[4][0], exp_v4[0], 0);
    h.Expect("vex_fmul_2s_hi", st.v[4][1], 0ull, 0);

    // FMOV S/D <-> W/X across pinned & unpinned GPRs and V0..V31 (including WZR/XZR & zero-extension)
    const uint64_t pc2 = kGuestBase + 0x54200ull;
    const uint32_t fmov_code[] = {
        0x1E270022u, // fmov s2, w1  (pinned GPR x1 -> pinned v2, must zero upper 96 bits)
        0x9E670043u, // fmov d3, x2  (pinned GPR x2 -> pinned v3, must zero upper 64 bits)
        0x1E27028Cu, // fmov s12, w20 (pinned x20 -> unpinned v12, must zero upper 96 bits)
        0x9E67016Du, // fmov d13, x11 (unpinned x11 -> unpinned v13, must zero upper 64 bits)
        0x1E2703EEu, // fmov s14, wzr (wzr -> unpinned v14, all 128 bits zero)
        0x9E6703E4u, // fmov d4, xzr  (xzr -> pinned v4, all 128 bits zero)
        0x1E260040u, // fmov w0, s2   (pinned v2 -> pinned x0, must zero upper 32 bits)
        0x9E660073u, // fmov x19, d3  (pinned v3 -> pinned x19)
        0x1E26018Au, // fmov w10, s12 (unpinned v12 -> unpinned x10, must zero upper 32 bits)
        0x9E6601A5u, // fmov x5, d13  (unpinned v13 -> unpinned x5)
        kEnd,
    };
    std::memcpy(h.fastmem + pc2, fmov_code, sizeof(fmov_code));
    CpuState st2{};
    h.jit.InitState(st2, 0, pc2, kGuestBase + (8u << 20));
    st2.x[0] = 0xFFFFFFFF11111111ull;
    st2.x[1] = 0xDEADBEEF3F800000ull;
    st2.x[2] = 0x400921FB54442D18ull;
    st2.x[10] = 0xAAAAAAAA22222222ull;
    st2.x[11] = 0xCAFEBABE12345678ull;
    st2.x[20] = 0xFEEDFACEBF000000ull;
    st2.v[2][0] = st2.v[2][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[3][0] = st2.v[3][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[4][0] = st2.v[4][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[12][0] = st2.v[12][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[13][0] = st2.v[13][1] = 0xFFFFFFFFFFFFFFFFull;
    st2.v[14][0] = st2.v[14][1] = 0xFFFFFFFFFFFFFFFFull;
    const HaltReason hr2 = h.jit.RunUntilHalt(st2);
    h.Expect("fmov_halt", static_cast<uint64_t>(hr2), static_cast<uint64_t>(HaltReason::Svc), 0);
    h.Expect("fmov_s2_lo", st2.v[2][0], 0x3F800000ull, 0);
    h.Expect("fmov_s2_hi", st2.v[2][1], 0ull, 0);
    h.Expect("fmov_d3_lo", st2.v[3][0], 0x400921FB54442D18ull, 0);
    h.Expect("fmov_d3_hi", st2.v[3][1], 0ull, 0);
    h.Expect("fmov_s12_lo", st2.v[12][0], 0xBF000000ull, 0);
    h.Expect("fmov_s12_hi", st2.v[12][1], 0ull, 0);
    h.Expect("fmov_d13_lo", st2.v[13][0], 0xCAFEBABE12345678ull, 0);
    h.Expect("fmov_d13_hi", st2.v[13][1], 0ull, 0);
    h.Expect("fmov_s14_lo", st2.v[14][0], 0ull, 0);
    h.Expect("fmov_s14_hi", st2.v[14][1], 0ull, 0);
    h.Expect("fmov_d4_lo", st2.v[4][0], 0ull, 0);
    h.Expect("fmov_d4_hi", st2.v[4][1], 0ull, 0);
    h.Expect("fmov_w0", st2.x[0], 0x3F800000ull, 0);
    h.Expect("fmov_x19", st2.x[19], 0x400921FB54442D18ull, 0);
    h.Expect("fmov_w10", st2.x[10], 0xBF000000ull, 0);
    h.Expect("fmov_x5", st2.x[5], 0xCAFEBABE12345678ull, 0);
}

uint32_t RunA64JitTests() {
    {
        mariachii::cpu::CompileClock clock;
        Harness timed;
        if (!timed.Init()) return 1;
        timed.jit.SetCompileClock(&clock);
        CpuState st{};
        constexpr uint32_t cntvct = 0xd53be041u, cntpct = 0xd53be022u, tick = 0xd40003c1u;
        const auto pc = timed.next_pc;
        timed.Run({cntvct, cntpct, tick}, st);
        timed.Expect("running counter", st.x[1] <= st.x[2] && st.x[2] <= st.x[0], true, tick);
        clock.grace_cycles = 1ull << 40;
        {
            mariachii::cpu::CompileClock::Wait wait(&clock);
            const auto start = timed.jit.CurrentGuestTick();
            timed.Expect("short wait advances", timed.jit.CurrentGuestTick() > start, true, tick);
        }
        timed.Expect("short wait excluded", clock.excluded.load(), 0, tick);
        clock.grace_cycles = 0;
        for (int i = 0; i < 2; ++i) {
            const auto before = timed.jit.CurrentGuestTick();
            uint64_t capped;
            {
                // Zero grace exercises an arbitrarily long wait without sleeping.
                mariachii::cpu::CompileClock::Wait wait(&clock);
                capped = timed.jit.CurrentGuestTick();
                timed.Expect("no rewind", capped >= before, true, tick);
                timed.jit.InitState(st, 1, pc, kGuestBase + (8u << 20));
                timed.Expect("counter block", timed.jit.RunUntilHalt(st) == HaltReason::Svc, true, tick);
                timed.Expect("CNTVCT", st.x[1], capped, cntvct);
                timed.Expect("CNTPCT", st.x[2], capped, cntpct);
                timed.Expect("GetSystemTick", st.x[0], capped, tick);
            }
            timed.Expect("counter resumed", timed.jit.CurrentGuestTick() > capped, true, tick);
        }
        timed.jit.Shutdown();
        munmap(timed.map, 16u << 20);
        if (timed.failures) return timed.failures;
    }
    Harness h;
    if (!h.Init()) {
        std::printf("  a64_jit FAIL: harness init\n");
        return 1;
    }
    TestLiterals(h);
    TestScalarArith(h);
    TestConversions(h);
    TestIntegerFlags(h);
    TestFastSvcFlags(h);
    TestGprForwarding(h);
    TestCompare(h);
    TestDirtyPageTracking(h);
    TestPackedInteger(h);
    TestHwCallRet(h);
    TestRipSafepoint(h);
    TestGprFastPaths(h);
    TestVexFpSimd(h);
    {
        auto enc_1src = [](bool d, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x1E204000u | (d ? (1u << 22) : 0u) | (opc << 15) | (rn << 5) | rd;
        };
        auto enc_movi = [](bool q, uint32_t op, uint32_t cmode, uint32_t imm8, uint32_t rd) {
            return 0x0F000400u | (q ? (1u << 30) : 0u) | (op << 29) |
                   (((imm8 >> 5) & 7u) << 16) | (cmode << 12) | ((imm8 & 31u) << 5) | rd;
        };
        auto enc_bit3 = [](bool q, uint32_t op, uint32_t rn, uint32_t rm, uint32_t rd) {
            return 0x0E201C00u | (q ? (1u << 30) : 0u) | ((op >> 2) << 29) | ((op & 3u) << 22) |
                   (rm << 16) | (rn << 5) | rd;
        };
        auto enc_copy = [](bool q, uint32_t op, uint32_t imm5, uint32_t imm4, uint32_t rn, uint32_t rd) {
            return 0x0E000400u | (q ? (1u << 30) : 0u) | (op << 29) | (imm5 << 16) |
                   (imm4 << 11) | (rn << 5) | rd;
        };
        auto enc_misc2 = [](bool q, uint32_t u, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200800u | (q ? (1u << 30) : 0u) | (u << 29) | (sz << 22) |
                   (opc << 12) | (rn << 5) | rd;
        };
        auto enc_perm = [](bool q, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rm, uint32_t rd) {
            return 0x0E000800u | (q ? (1u << 30) : 0u) | (sz << 22) | (rm << 16) |
                   (opc << 12) | (rn << 5) | rd;
        };
        auto enc_sdup = [](uint32_t imm5, uint32_t rn, uint32_t rd) {
            return 0x5E000400u | (imm5 << 16) | (rn << 5) | rd;
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("zstall_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };

        // Block 1: Scalar FMOV/FABS/FNEG + MOVI/ORR/BIC + Bitwise 3-same (all 8 ops + MOV + !is_q + aliasing)
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x56000ull, kGuestBase + (8u << 20));
        st.v[0][0] = 0xBF800000DEADBEEFull; st.v[0][1] = 0xCAFEBABE12345678ull; // S0 = 0xDEADBEEF, D0 = -1.0f..
        st.v[1][0] = 0x0F0F0F0F00FF00FFull; st.v[1][1] = 0xF0F0F0F0FF00FF00ull;
        st.v[2][0] = 0x3333333355555555ull; st.v[2][1] = 0xCCCCCCCCAAAAAAAAull;
        st.v[3][0] = 0xAAAAAAAAAAAAAAAAull; st.v[3][1] = 0x5555555555555555ull; // mask for BSL
        st.v[4][0] = 0x1111111122222222ull; st.v[4][1] = 0x3333333344444444ull; // dst for BIT
        st.v[5][0] = 0x1111111122222222ull; st.v[5][1] = 0x3333333344444444ull; // dst for BIF
        st.v[11][0] = 0xFFFFFFFFFFFFFFFFull; st.v[11][1] = 0xFFFFFFFFFFFFFFFFull;
        const uint32_t blk1[] = {
            enc_1src(false, 1, 0, 6),          // fabs s6, s0
            enc_1src(true,  2, 0, 7),          // fneg d7, d0
            enc_movi(true, 1, 14, 0, 11),      // movi v11.2d, #0 (unpinned!)
            enc_movi(true, 0, 0, 0xAB, 8),     // movi v8.4s, #0xAB
            enc_movi(true, 0, 1, 0x50, 8),     // orr v8.4s, #0x50 -> 0xFB
            enc_movi(false, 1, 1, 0x0B, 8),    // bic v8.2s, #0x0B -> lo 0xF0, hi 0!
            enc_bit3(true, 0, 1, 2, 9),        // and v9.16b, v1, v2
            enc_bit3(true, 1, 1, 2, 10),       // bic v10.16b, v1, v2
            enc_bit3(true, 3, 1, 2, 12),       // orn v12.16b, v1, v2
            enc_bit3(true, 4, 1, 2, 13),       // eor v13.16b, v1, v2
            enc_bit3(true, 5, 1, 2, 3),        // bsl v3.16b, v1, v2 (pinned)
            enc_bit3(true, 6, 1, 2, 4),        // bit v4.16b, v1, v2 (pinned)
            enc_bit3(false, 7, 1, 2, 5),       // bif v5.8b, v1, v2 (!is_q -> hi 0!)
            kEnd,
        };
        run_blk(kGuestBase + 0x56000ull, blk1, std::size(blk1), st);
        h.Expect("s_fabs_lo", st.v[6][0], 0x5EADBEEFull, 0);
        h.Expect("s_fabs_hi", st.v[6][1], 0ull, 0);
        h.Expect("d_fneg_lo", st.v[7][0], 0x3F800000DEADBEEFull, 0);
        h.Expect("d_fneg_hi", st.v[7][1], 0ull, 0);
        h.Expect("movi0_lo", st.v[11][0], 0ull, 0);
        h.Expect("movi0_hi", st.v[11][1], 0ull, 0);
        h.Expect("movi_orr_bic_lo", st.v[8][0], 0x000000F0000000F0ull, 0);
        h.Expect("movi_orr_bic_hi", st.v[8][1], 0ull, 0);
        h.Expect("bit_and_lo", st.v[9][0], st.v[1][0] & st.v[2][0], 0);
        h.Expect("bit_and_hi", st.v[9][1], st.v[1][1] & st.v[2][1], 0);
        h.Expect("bit_bic_lo", st.v[10][0], st.v[1][0] & ~st.v[2][0], 0);
        h.Expect("bit_bic_hi", st.v[10][1], st.v[1][1] & ~st.v[2][1], 0);
        h.Expect("bit_orn_lo", st.v[12][0], st.v[1][0] | ~st.v[2][0], 0);
        h.Expect("bit_orn_hi", st.v[12][1], st.v[1][1] | ~st.v[2][1], 0);
        h.Expect("bit_eor_lo", st.v[13][0], st.v[1][0] ^ st.v[2][0], 0);
        h.Expect("bit_eor_hi", st.v[13][1], st.v[1][1] ^ st.v[2][1], 0);
        h.Expect("bit_bsl_lo", st.v[3][0], (0xAAAAAAAAAAAAAAAAull & st.v[1][0]) | (~0xAAAAAAAAAAAAAAAAull & st.v[2][0]), 0);
        h.Expect("bit_bsl_hi", st.v[3][1], (0x5555555555555555ull & st.v[1][1]) | (~0x5555555555555555ull & st.v[2][1]), 0);
        h.Expect("bit_bit_lo", st.v[4][0], (st.v[2][0] & st.v[1][0]) | (~st.v[2][0] & 0x1111111122222222ull), 0);
        h.Expect("bit_bit_hi", st.v[4][1], (st.v[2][1] & st.v[1][1]) | (~st.v[2][1] & 0x3333333344444444ull), 0);
        h.Expect("bit_bif_lo", st.v[5][0], (~st.v[2][0] & st.v[1][0]) | (st.v[2][0] & 0x1111111122222222ull), 0);
        h.Expect("bit_bif_hi", st.v[5][1], 0ull, 0);

        // Block 2: DUP gen/elem, INS gen/elem (S & D), UMOV (S & D), scalar DUP (S & D), 28k FABS/FNEG/NOT/NEG, 28m Permutes
        CpuState st2{};
        h.jit.InitState(st2, 0, kGuestBase + 0x57000ull, kGuestBase + (8u << 20));
        st2.x[0] = 0xAABBCCDDEEFF1122ull;
        st2.x[5] = 0x1122334455667788ull;
        st2.v[0][0] = 0x2222222211111111ull; st2.v[0][1] = 0x4444444433333333ull; // [11, 22, 33, 44]
        st2.v[1][0] = 0x6666666655555555ull; st2.v[1][1] = 0x8888888877777777ull; // [55, 66, 77, 88]
        st2.v[2][0] = 0x00000002FFFFFFFFull; st2.v[2][1] = 0x8000000000000003ull;
        const uint32_t blk2[] = {
            enc_copy(true, 0, 4, 1, 0, 3),           // dup v3.4s, w0
            enc_copy(false, 0, (2u << 3) | 4u, 0, 0, 4), // dup v4.2s, v0.s[2] -> [33,33,0,0]
            enc_copy(true, 0, (1u << 4) | 8u, 0, 0, 5),  // dup v5.2d, v0.d[1]
            enc_copy(true, 0, (3u << 3) | 4u, 3, 5, 3),  // ins v3.s[3], w5
            enc_copy(true, 1, (1u << 3) | 4u, 2u << 2, 1, 3), // ins v3.s[1], v1.s[2] (77)
            enc_copy(true, 1, (0u << 4) | 8u, 1u << 3, 1, 5), // ins v5.d[0], v1.d[1]
            enc_copy(false, 0, (3u << 3) | 4u, 7, 3, 1), // umov w1, v3.s[3] (pinned X1!)
            enc_copy(true, 0, (0u << 4) | 8u, 7, 5, 6),  // umov x6, v5.d[0] (unpinned X6!)
            enc_sdup((3u << 3) | 4u, 0, 6),              // dup s6, v0.s[3] -> [44,0,0,0]
            enc_sdup((1u << 4) | 8u, 1, 7),              // dup d7, v1.d[1] -> [88..77.., 0]
            enc_misc2(true, 1, 2, 0xB, 2, 8),            // neg v8.4s, v2.4s
            enc_misc2(false, 1, 0, 0x5, 0, 9),           // not v9.8b, v0.8b (!is_q -> hi 0)
            enc_perm(true, 2, 3, 0, 1, 10),              // zip1 v10.4s, v0, v1 -> [11,55,22,66]
            enc_perm(true, 2, 7, 0, 1, 11),              // zip2 v11.4s, v0, v1 -> [33,77,44,88]
            enc_perm(true, 2, 1, 0, 1, 12),              // uzp1 v12.4s, v0, v1 -> [11,33,55,77]
            enc_perm(true, 2, 5, 0, 1, 13),              // uzp2 v13.4s, v0, v1 -> [22,44,66,88]
            enc_perm(true, 2, 2, 0, 1, 14),              // trn1 v14.4s, v0, v1 -> [11,55,33,77]
            enc_perm(true, 2, 6, 0, 1, 15),              // trn2 v15.4s, v0, v1 -> [22,66,44,88]
            enc_perm(false, 2, 5, 0, 1, 16),             // uzp2 v16.2s, v0, v1 -> [22,66,0,0]
            enc_perm(true, 3, 7, 0, 1, 17),              // zip2 v17.2d, v0, v1 -> [v0.d1, v1.d1]
            kEnd,
        };
        run_blk(kGuestBase + 0x57000ull, blk2, std::size(blk2), st2);
        h.Expect("dup_ins_v3_lo", st2.v[3][0], 0x77777777EEFF1122ull, 0);
        h.Expect("dup_ins_v3_hi", st2.v[3][1], 0x55667788EEFF1122ull, 0);
        h.Expect("dup_2s_lo", st2.v[4][0], 0x3333333333333333ull, 0);
        h.Expect("dup_2s_hi", st2.v[4][1], 0ull, 0);
        h.Expect("dup_ins_d_lo", st2.v[5][0], st2.v[1][1], 0);
        h.Expect("dup_ins_d_hi", st2.v[5][1], st2.v[0][1], 0);
        h.Expect("umov_w1", st2.x[1], 0x55667788ull, 0);
        h.Expect("umov_x6", st2.x[6], st2.v[1][1], 0);
        h.Expect("sdup_s6_lo", st2.v[6][0], 0x44444444ull, 0);
        h.Expect("sdup_s6_hi", st2.v[6][1], 0ull, 0);
        h.Expect("sdup_d7_lo", st2.v[7][0], st2.v[1][1], 0);
        h.Expect("sdup_d7_hi", st2.v[7][1], 0ull, 0);
        h.Expect("neg_4s_lo", st2.v[8][0], 0xFFFFFFFE00000001ull, 0);
        h.Expect("neg_4s_hi", st2.v[8][1], 0x80000000FFFFFFFDull, 0);
        h.Expect("not_8b_lo", st2.v[9][0], ~st2.v[0][0], 0);
        h.Expect("not_8b_hi", st2.v[9][1], 0ull, 0);
        h.Expect("zip1_4s_lo", st2.v[10][0], 0x5555555511111111ull, 0);
        h.Expect("zip1_4s_hi", st2.v[10][1], 0x6666666622222222ull, 0);
        h.Expect("zip2_4s_lo", st2.v[11][0], 0x7777777733333333ull, 0);
        h.Expect("zip2_4s_hi", st2.v[11][1], 0x8888888844444444ull, 0);
        h.Expect("uzp1_4s_lo", st2.v[12][0], 0x3333333311111111ull, 0);
        h.Expect("uzp1_4s_hi", st2.v[12][1], 0x7777777755555555ull, 0);
        h.Expect("uzp2_4s_lo", st2.v[13][0], 0x4444444422222222ull, 0);
        h.Expect("uzp2_4s_hi", st2.v[13][1], 0x8888888866666666ull, 0);
        h.Expect("trn1_4s_lo", st2.v[14][0], 0x5555555511111111ull, 0);
        h.Expect("trn1_4s_hi", st2.v[14][1], 0x7777777733333333ull, 0);
        h.Expect("trn2_4s_lo", st2.v[15][0], 0x6666666622222222ull, 0);
        h.Expect("trn2_4s_hi", st2.v[15][1], 0x8888888844444444ull, 0);
        h.Expect("uzp2_2s_lo", st2.v[16][0], 0x6666666622222222ull, 0);
        h.Expect("uzp2_2s_hi", st2.v[16][1], 0ull, 0);
        h.Expect("zip2_2d_lo", st2.v[17][0], st2.v[0][1], 0);
        h.Expect("zip2_2d_hi", st2.v[17][1], st2.v[1][1], 0);

        // Block 3: Scalar & vector FP16 conversions (FCVT H<->S<->D, FMOV H, FCVTN/FCVTL) + FCVTNS
        CpuState st3{};
        h.jit.InitState(st3, 0, kGuestBase + 0x58000ull, kGuestBase + (8u << 20));
        st3.v[0][0] = 0x3FC00000ull; // S0 = 1.5f
        st3.v[1][0] = 0xC004000000000000ull; // D1 = -2.5
        st3.v[2][0] = 0x40000000BF800000ull; // V2.4S = {-1.0f, 2.0f, 0.5f, -0.25f}
        st3.v[2][1] = 0xBE8000003F000000ull;
        st3.v[3][0] = 0x40200000ull; // S3 = 2.5f (round-to-nearest-even -> 2)
        st3.v[4][0] = 0xC0600000ull; // S4 = -3.5f (round-to-nearest-even -> -4)
        st3.x[0] = 0x3E00ull; // FP16 1.5
        const uint32_t blk3[] = {
            0x1E23C005u, // fcvt h5, s0       (1.5f -> 0x3E00)
            0x1EE240A6u, // fcvt s6, h5       (0x3E00 -> 1.5f = 0x3FC00000)
            0x1E63C027u, // fcvt h7, d1       (-2.5 -> 0xC100)
            0x1EE2C0E8u, // fcvt d8, h7       (0xC100 -> -2.5 = 0xC004000000000000)
            0x1EE70009u, // fmov h9, w0       (0x3E00)
            0x1EE60121u, // fmov w1, h9       (w1 = 0x3E00)
            0x0E21684Au, // fcvtn v10.4h, v2.4s -> {0xBC00, 0x4000, 0x3800, 0xB400}
            0x0E21794Bu, // fcvtl v11.4s, v10.4h -> {-1.0f, 2.0f, 0.5f, -0.25f}
            0x1E200062u, // fcvtns w2, s3     (2.5f -> 2)
            0x1E200083u, // fcvtns w3, s4     (-3.5f -> -4 = 0xFFFFFFFC)
            kEnd,
        };
        run_blk(kGuestBase + 0x58000ull, blk3, std::size(blk3), st3);
        h.Expect("fcvt_h_s", st3.v[5][0], 0x3E00ull, 0);
        h.Expect("fcvt_s_h", st3.v[6][0], 0x3FC00000ull, 0);
        h.Expect("fcvt_h_d", st3.v[7][0], 0xC100ull, 0);
        h.Expect("fcvt_d_h", st3.v[8][0], 0xC004000000000000ull, 0);
        h.Expect("fmov_h_w", st3.v[9][0], 0x3E00ull, 0);
        h.Expect("fmov_w_h", st3.x[1], 0x3E00ull, 0);
        h.Expect("fcvtn_4h_lo", st3.v[10][0], 0xB40038004000BC00ull, 0);
        h.Expect("fcvtn_4h_hi", st3.v[10][1], 0ull, 0);
        h.Expect("fcvtl_4s_lo", st3.v[11][0], st3.v[2][0], 0);
        h.Expect("fcvtl_4s_hi", st3.v[11][1], st3.v[2][1], 0);
        h.Expect("fcvtns_pos", st3.x[2], 2ull, 0);
        h.Expect("fcvtns_neg", st3.x[3], 0xFFFFFFFCull, 0);
    }

    // Comprehensive regression suite for A64 FP/SIMD & X64Emitter correctness fixes:
    // 1. Pinned GPR flush before FP16 SCVTF/UCVTF Hd, Wn/Xn
    // 2. AdvSIMD scalar FCVTZU/FCVTZS/UCVTF (saturation, NaN, >=2^63 sticky rounding, rd==rn)
    // 3. Scalar FP <-> fixed-point (saturation, NaN, scale==0/#64, FP16)
    // 4. Vector FCVTZS 4S/2S/2D (saturation, NaN, rd==rn, upper-64 zeroing)
    // 5. FRECPS/FRSQRTS 0*inf -> 2.0/1.5 (vector 4S + scalar S/D, rd==rn)
    // 6. FMULX (3-same + by-elem), FP16 by-element (FMUL/FMLA/FMLS/FMULX), FP16 across-lanes,
    //    pairwise 2D & FMAXNMP/FMINNMP, FCVTXN/FCVTXN2 (scalar + vector round-to-odd)
    // 7. AdvSIMD shift-imm fixed-point (4H/H/4S/D), 64-bit URSHR/SRSHR (#1/#64),
    //    SQSHL/UQSHL/SQSHLU, SQABS/SQNEG (INT_MIN), SQDMULL/SQDMLAL/SQDMLSL/PMULL (8B & 1D)
    // 8. X64Emitter EmitRex on XMM8..XMM15 (via Paddd/Psubd/Pshufb/Pmaxsd on direct emitter buffer)
    {
        auto fbits = [](float f) -> uint32_t { uint32_t u = 0; std::memcpy(&u, &f, 4); return u; };
        auto dbits = [](double d) -> uint64_t { uint64_t u = 0; std::memcpy(&u, &d, 8); return u; };
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        auto pack4f = [&](float a, float b, float c, float d, uint64_t out[2]) {
            pack4u(fbits(a), fbits(b), fbits(c), fbits(d), out);
        };
        auto pack8h = [](uint16_t h0, uint16_t h1, uint16_t h2, uint16_t h3,
                         uint16_t h4, uint16_t h5, uint16_t h6, uint16_t h7, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(h0) | (static_cast<uint64_t>(h1) << 16) |
                     (static_cast<uint64_t>(h2) << 32) | (static_cast<uint64_t>(h3) << 48);
            out[1] = static_cast<uint64_t>(h4) | (static_cast<uint64_t>(h5) << 16) |
                     (static_cast<uint64_t>(h6) << 32) | (static_cast<uint64_t>(h7) << 48);
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("edge_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };
        const float qnan_f = std::numeric_limits<float>::quiet_NaN();
        const float inf_f = std::numeric_limits<float>::infinity();
        const double qnan_d = std::numeric_limits<double>::quiet_NaN();
        const double inf_d = std::numeric_limits<double>::infinity();

        // A. Pinned GPR -> FP16 SCVTF/UCVTF + Scalar fixed-point FCVTZS/FCVTZU/SCVTF (S/D/H, #4/#64)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59000ull, kGuestBase + (8u << 20));
            st.x[0] = 0; // modified in-block to 42 in pinned RBX before SCVTF H0, W0
            st.x[1] = 0; // modified in-block to 100 in pinned RBP before UCVTF H1, X1
            st.v[0][0] = fbits(inf_f);       // s0 = +inf -> FCVTZS w0, s0, #4 == INT32_MAX
            st.v[1][0] = fbits(-1.5f);       // s1 = -1.5f -> FCVTZU w1, s1, #4 == 0
            st.v[2][0] = dbits(0.25);        // d2 = 0.25 -> FCVTZS x2, d2, #64 == 2^62
            st.v[3][0] = dbits(0.75);        // d3 = 0.75 -> FCVTZU x3, d3, #64 == 3*2^62
            st.v[5][0] = 0xBE00ull;          // h5 = -1.5 -> FCVTZU w3, h5, #4 == 0
            const uint32_t blk[] = {
                0x1100A800u, // add w0, w0, #42
                0x1EE20000u, // scvtf h0, w0    -> 42.0 (0x5140)
                0x91019021u, // add x1, x1, #100
                0x9EE30021u, // ucvtf h1, x1    -> 100.0 (0x5640)
                0x1EC2F004u, // scvtf h4, w0, #4 -> 42/16 = 2.625 (0x4140)
                0x1ED8F082u, // fcvtzs w2, h4, #4 -> 42
                0x1ED9F0A3u, // fcvtzu w3, h5, #4 -> 0 (-1.5 saturated)
                kEnd,
            };
            run_blk(kGuestBase + 0x59000ull, blk, std::size(blk), st);
            h.Expect("fp16_scvtf_pin", st.v[0][0], 0x5140ull, 0x1EE20000u);
            h.Expect("fp16_ucvtf_pin", st.v[1][0], 0x5640ull, 0x9EE30021u);
            h.Expect("fix_scvtf_h", st.v[4][0], 0x4140ull, 0x1EC2F004u);
            h.Expect("fix_fcvtzs_h", st.x[2], 42ull, 0x1ED8F082u);
            h.Expect("fix_fcvtzu_h_neg", st.x[3], 0ull, 0x1ED9F0A3u);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x59200ull, kGuestBase + (8u << 20));
            st2.v[0][0] = fbits(inf_f);
            st2.v[1][0] = fbits(-1.5f);
            st2.v[2][0] = dbits(0.25);
            st2.v[3][0] = dbits(0.75);
            const uint32_t blk2[] = {
                0x1E18F000u, // fcvtzs w0, s0, #4 (+inf -> INT32_MAX)
                0x1E19F021u, // fcvtzu w1, s1, #4 (-1.5 -> 0)
                0x9E580042u, // fcvtzs x2, d2, #64 (0.25 * 2^64 -> 0x4000000000000000)
                0x9E590063u, // fcvtzu x3, d3, #64 (0.75 * 2^64 -> 0xC000000000000000)
                kEnd,
            };
            run_blk(kGuestBase + 0x59200ull, blk2, std::size(blk2), st2);
            h.Expect("fix_fcvtzs_inf", st2.x[0], 0x7FFFFFFFull, 0x1E18F000u);
            h.Expect("fix_fcvtzu_neg", st2.x[1], 0ull, 0x1E19F021u);
            h.Expect("fix_fcvtzs_64", st2.x[2], 0x4000000000000000ull, 0x9E580042u);
            h.Expect("fix_fcvtzu_64", st2.x[3], 0xC000000000000000ull, 0x9E590063u);

            // Also NaN and overflow on fixed-point FCVTZS/FCVTZU
            st2.v[0][0] = fbits(qnan_f);
            st2.v[1][0] = fbits(1e20f);
            st2.v[2][0] = dbits(1.0);   // 1.0 * 2^64 saturates to INT64_MAX
            st2.v[3][0] = dbits(-0.5);  // negative unsigned saturates to 0
            run_blk(kGuestBase + 0x59200ull, blk2, std::size(blk2), st2);
            h.Expect("fix_fcvtzs_nan", st2.x[0], 0ull, 0x1E18F000u);
            h.Expect("fix_fcvtzu_ovf", st2.x[1], 0xFFFFFFFFull, 0x1E19F021u);
            h.Expect("fix_fcvtzs_64_ovf", st2.x[2], 0x7FFFFFFFFFFFFFFFull, 0x9E580042u);
            h.Expect("fix_fcvtzu_64_neg", st2.x[3], 0ull, 0x9E590063u);
        }

        // B. AdvSIMD Scalar FCVTZU/FCVTZS/UCVTF (rd==rn aliasing + saturation + >=2^63 sticky rounding)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59400ull, kGuestBase + (8u << 20));
            st.v[0][0] = fbits(-1.5f); st.v[0][1] = ~0ull;
            st.v[1][0] = fbits(1e20f); st.v[1][1] = ~0ull;
            st.v[2][0] = dbits(-10.5); st.v[2][1] = ~0ull;
            st.v[3][0] = fbits(1e20f); st.v[3][1] = ~0ull;
            st.v[4][0] = dbits(1e30);  st.v[4][1] = ~0ull;
            st.v[5][0] = 0x8000000000000801ull; st.v[5][1] = ~0ull; // sticky-bit rounding test >= 2^63
            const uint32_t blk[] = {
                0x7EA1B800u, // fcvtzu s0, s0 (-1.5f -> 0, not 0xFFFFFFFF!)
                0x7EA1B821u, // fcvtzu s1, s1 (1e20f -> 0xFFFFFFFF)
                0x7EE1B842u, // fcvtzu d2, d2 (-10.5 -> 0)
                0x5EA1B863u, // fcvtzs s3, s3 (1e20f -> 0x7FFFFFFF, not 0x80000000!)
                0x5EE1B884u, // fcvtzs d4, d4 (1e30 -> INT64_MAX)
                0x7E61D8A5u, // ucvtf  d5, d5 (>= 2^63 unsigned -> positive double)
                kEnd,
            };
            run_blk(kGuestBase + 0x59400ull, blk, std::size(blk), st);
            h.Expect("sfcvtzu_s_neg", st.v[0][0], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_hi", st.v[0][1], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_ovf", st.v[1][0], 0xFFFFFFFFull, 0x7EA1B821u);
            h.Expect("sfcvtzu_d_neg", st.v[2][0], 0ull, 0x7EE1B842u);
            h.Expect("sfcvtzs_s_ovf", st.v[3][0], 0x7FFFFFFFull, 0x5EA1B863u);
            h.Expect("sfcvtzs_d_ovf", st.v[4][0], 0x7FFFFFFFFFFFFFFFull, 0x5EE1B884u);
            h.Expect("sucvtf_d_big", st.v[5][0], dbits(static_cast<double>(0x8000000000000801ull)), 0x7E61D8A5u);

            // NaN & in-range >2^63 unsigned cases
            st.v[0][0] = fbits(qnan_f);
            st.v[1][0] = fbits(42.9f);
            st.v[2][0] = dbits(15000000000000000000.0); // between 2^63 and 2^64
            st.v[3][0] = fbits(qnan_f);
            st.v[4][0] = dbits(qnan_d);
            st.v[5][0] = 0xFFFFFFFFFFFFFFFFull;
            run_blk(kGuestBase + 0x59400ull, blk, std::size(blk), st);
            h.Expect("sfcvtzu_s_nan", st.v[0][0], 0ull, 0x7EA1B800u);
            h.Expect("sfcvtzu_s_ok", st.v[1][0], 42ull, 0x7EA1B821u);
            h.Expect("sfcvtzu_d_big", st.v[2][0], static_cast<uint64_t>(15000000000000000000.0), 0x7EE1B842u);
            h.Expect("sfcvtzs_s_nan", st.v[3][0], 0ull, 0x5EA1B863u);
            h.Expect("sfcvtzs_d_nan", st.v[4][0], 0ull, 0x5EE1B884u);
            h.Expect("sucvtf_d_max", st.v[5][0], dbits(static_cast<double>(0xFFFFFFFFFFFFFFFFull)), 0x7E61D8A5u);
        }

        // C. Vector FCVTZS 4S / 2S / 2D (with rd==rn aliasing + NaN + overflow)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59600ull, kGuestBase + (8u << 20));
            pack4f(qnan_f, 1e20f, -1e20f, -2147483648.0f, st.v[0]);
            pack4f(1e20f, -5.9f, qnan_f, qnan_f, st.v[1]);
            st.v[2][0] = dbits(1e30);
            st.v[2][1] = dbits(qnan_d);
            const uint32_t blk[] = {
                0x4EA1B800u, // fcvtzs v0.4s, v0.4s
                0x0EA1B821u, // fcvtzs v1.2s, v1.2s
                0x4EE1B842u, // fcvtzs v2.2d, v2.2d
                kEnd,
            };
            run_blk(kGuestBase + 0x59600ull, blk, std::size(blk), st);
            uint64_t exp0[2]; pack4u(0u, 0x7FFFFFFFu, 0x80000000u, 0x80000000u, exp0);
            uint64_t exp1[2]; pack4u(0x7FFFFFFFu, 0xFFFFFFFBu, 0u, 0u, exp1);
            h.Expect("vfcvtzs_4s_lo", st.v[0][0], exp0[0], 0x4EA1B800u);
            h.Expect("vfcvtzs_4s_hi", st.v[0][1], exp0[1], 0x4EA1B800u);
            h.Expect("vfcvtzs_2s_lo", st.v[1][0], exp1[0], 0x0EA1B821u);
            h.Expect("vfcvtzs_2s_hi", st.v[1][1], 0ull, 0x0EA1B821u);
            h.Expect("vfcvtzs_2d_lo", st.v[2][0], 0x7FFFFFFFFFFFFFFFull, 0x4EE1B842u);
            h.Expect("vfcvtzs_2d_hi", st.v[2][1], 0ull, 0x4EE1B842u);
        }

        // D. FRECPS / FRSQRTS 0*inf (vector 4S + scalar S/D, rd==rn aliasing)
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59800ull, kGuestBase + (8u << 20));
            pack4f(0.0f, inf_f, 2.0f, -0.0f, st.v[0]);
            pack4f(inf_f, -0.0f, 0.5f, -inf_f, st.v[1]);
            pack4f(0.0f, -inf_f, 1.0f, 2.0f, st.v[2]);
            pack4f(inf_f, 0.0f, 1.0f, 0.5f, st.v[3]);
            st.v[4][0] = fbits(0.0f);  st.v[5][0] = fbits(inf_f);
            st.v[6][0] = fbits(-inf_f); st.v[7][0] = fbits(0.0f);
            st.v[8][0] = dbits(0.0);   st.v[9][0] = dbits(inf_d);
            st.v[10][0] = dbits(inf_d); st.v[11][0] = dbits(-0.0);
            const uint32_t blk[] = {
                0x4E21FC00u, // frecps  v0.4s, v0.4s, v1.4s
                0x4EA3FC42u, // frsqrts v2.4s, v2.4s, v3.4s
                0x5E25FC84u, // frecps  s4, s4, s5
                0x5EA7FCC6u, // frsqrts s6, s6, s7
                0x5E69FD08u, // frecps  d8, d8, d9
                0x5EEBFD4Au, // frsqrts d10, d10, d11
                kEnd,
            };
            run_blk(kGuestBase + 0x59800ull, blk, std::size(blk), st);
            uint64_t exp_rec[2]; pack4f(2.0f, 2.0f, 1.0f, 2.0f, exp_rec);
            uint64_t exp_rsq[2]; pack4f(1.5f, 1.5f, 1.0f, 1.0f, exp_rsq);
            h.Expect("frecps_4s_lo", st.v[0][0], exp_rec[0], 0x4E21FC00u);
            h.Expect("frecps_4s_hi", st.v[0][1], exp_rec[1], 0x4E21FC00u);
            h.Expect("frsqrts_4s_lo", st.v[2][0], exp_rsq[0], 0x4EA3FC42u);
            h.Expect("frsqrts_4s_hi", st.v[2][1], exp_rsq[1], 0x4EA3FC42u);
            h.Expect("frecps_s", st.v[4][0], fbits(2.0f), 0x5E25FC84u);
            h.Expect("frsqrts_s", st.v[6][0], fbits(1.5f), 0x5EA7FCC6u);
            h.Expect("frecps_d", st.v[8][0], dbits(2.0), 0x5E69FD08u);
            h.Expect("frsqrts_d", st.v[10][0], dbits(1.5), 0x5EEBFD4Au);
        }

        // E1. FMULX (3-same + by-elem) + Pairwise 2D & FMAXNMP/FMINNMP + FCVTXN/FCVTXN2
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x59A00ull, kGuestBase + (8u << 20));
            pack4f(0.0f, -0.0f, 2.0f, inf_f, st.v[1]);
            pack4f(inf_f, inf_f, 3.0f, -0.0f, st.v[2]);
            st.v[4][0] = dbits(0.0);  st.v[4][1] = dbits(-inf_d);
            st.v[5][0] = dbits(-inf_d); st.v[5][1] = dbits(0.0);
            st.v[7][0] = fbits(0.0f); st.v[8][0] = fbits(inf_f);
            pack4f(0.0f, -0.0f, 3.0f, 0.0f, st.v[10]);
            pack4f(1.0f, 2.0f, inf_f, 4.0f, st.v[11]); // s[2] = +inf
            st.v[13][0] = dbits(-0.0);
            st.v[14][0] = dbits(1.0); st.v[14][1] = dbits(-inf_d); // d[1] = -inf
            const uint32_t blk[] = {
                0x4E22DC20u, // fmulx v0.4s, v1.4s, v2.4s
                0x4E65DC83u, // fmulx v3.2d, v4.2d, v5.2d
                0x5E28DCE6u, // fmulx s6, s7, s8
                0x6F8B9949u, // fmulx v9.4s, v10.4s, v11.s[2]
                0x7FCE99ACu, // fmulx d12, d13, v14.d[1]
                kEnd,
            };
            run_blk(kGuestBase + 0x59A00ull, blk, std::size(blk), st);
            uint64_t exp_m0[2]; pack4f(2.0f, -2.0f, 6.0f, -2.0f, exp_m0);
            uint64_t exp_m9[2]; pack4f(2.0f, -2.0f, inf_f, 2.0f, exp_m9);
            h.Expect("fmulx_4s_lo", st.v[0][0], exp_m0[0], 0x4E22DC20u);
            h.Expect("fmulx_4s_hi", st.v[0][1], exp_m0[1], 0x4E22DC20u);
            h.Expect("fmulx_2d_lo", st.v[3][0], dbits(-2.0), 0x4E65DC83u);
            h.Expect("fmulx_2d_hi", st.v[3][1], dbits(-2.0), 0x4E65DC83u);
            h.Expect("fmulx_s", st.v[6][0], fbits(2.0f), 0x5E28DCE6u);
            h.Expect("fmulx_el4s_lo", st.v[9][0], exp_m9[0], 0x6F8B9949u);
            h.Expect("fmulx_el4s_hi", st.v[9][1], exp_m9[1], 0x6F8B9949u);
            h.Expect("fmulx_eld", st.v[12][0], dbits(2.0), 0x7FCE99ACu);

            // Pairwise FMAXP/FMINP/FMINNMP 2D, FMAXNMP 4S, and FCVTXN/FCVTXN2 round-to-odd
            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x59C00ull, kGuestBase + (8u << 20));
            st2.v[1][0] = dbits(3.0);  st2.v[1][1] = dbits(7.0);
            st2.v[2][0] = dbits(qnan_d); st2.v[2][1] = dbits(-4.0);
            pack4f(qnan_f, 5.0f, -2.0f, 1.0f, st2.v[5]);
            pack4f(9.0f, qnan_f, 4.0f, 8.0f, st2.v[6]);
            const uint32_t blk2[] = {
                0x6E62F420u, // fmaxp   v0.2d, v1.2d, v2.2d -> {7.0, NaN}
                0x6EE2F423u, // fminp   v3.2d, v1.2d, v2.2d -> {3.0, NaN}
                0x6E26C4A4u, // fmaxnmp v4.4s, v5.4s, v6.4s -> {5.0, 1.0, 9.0, 8.0}
                0x6EE2C427u, // fminnmp v7.2d, v1.2d, v2.2d -> {3.0, -4.0}
                kEnd,
            };
            run_blk(kGuestBase + 0x59C00ull, blk2, std::size(blk2), st2);
            uint64_t exp_nm4s[2]; pack4f(5.0f, 1.0f, 9.0f, 8.0f, exp_nm4s);
            h.Expect("fmaxp_2d_0", st2.v[0][0], dbits(7.0), 0x6E62F420u);
            h.Expect("fmaxp_2d_1", CanonD(st2.v[0][1]), 0x7FF8000000000000ull, 0x6E62F420u);
            h.Expect("fminp_2d_0", st2.v[3][0], dbits(3.0), 0x6EE2F423u);
            h.Expect("fmaxnmp_4s_lo", st2.v[4][0], exp_nm4s[0], 0x6E26C4A4u);
            h.Expect("fmaxnmp_4s_hi", st2.v[4][1], exp_nm4s[1], 0x6E26C4A4u);
            h.Expect("fminnmp_2d_0", st2.v[7][0], dbits(3.0), 0x6EE2C427u);
            h.Expect("fminnmp_2d_1", st2.v[7][1], dbits(-4.0), 0x6EE2C427u);

            // FCVTXN scalar & vector + FCVTXN2 (1.0 + 2^-52 rounds to odd 0x3F800001; exact 1.0 stays 0x3F800000)
            CpuState st3{};
            h.jit.InitState(st3, 0, kGuestBase + 0x59E00ull, kGuestBase + (8u << 20));
            st3.v[1][0] = 0x3FF0000000000001ull; // 1.0 + 2^-52 -> 0x3F800001 (odd!)
            st3.v[3][0] = 0x3FF0000000000001ull; st3.v[3][1] = 0x3FF0000000000000ull; // {inexact, exact 1.0}
            st3.v[4][0] = 0x4000000000000001ull; st3.v[4][1] = 0xBFF0000000000001ull; // {2.0+eps, -1.0-eps}
            const uint32_t blk3[] = {
                0x7E616820u, // fcvtxn  s0, d1
                0x2E616862u, // fcvtxn  v2.2s, v3.2d
                0x6E616882u, // fcvtxn2 v2.4s, v4.2d
                kEnd,
            };
            run_blk(kGuestBase + 0x59E00ull, blk3, std::size(blk3), st3);
            uint64_t exp_xn[2]; pack4u(0x3F800001u, 0x3F800000u, 0x40000001u, 0xBF800001u, exp_xn);
            h.Expect("fcvtxn_s", st3.v[0][0], 0x3F800001ull, 0x7E616820u);
            h.Expect("fcvtxn_s_hi", st3.v[0][1], 0ull, 0x7E616820u);
            h.Expect("fcvtxn_v_lo", st3.v[2][0], exp_xn[0], 0x2E616862u);
            h.Expect("fcvtxn2_v_hi", st3.v[2][1], exp_xn[1], 0x6E616882u);
        }

        // E2. FP16 By-Element (FMUL/FMLA/FMLS/FMULX) & FP16 Across-Lanes (FMAXV/FMINV/FMAXNMV/FMINNMV)
        {
            // FP16 encodings: 0.0=0x0000, 1.0=0x3C00, 1.5=0x3E00, 2.0=0x4000, 3.0=0x4200, 4.0=0x4400,
            //                 -1.0=0xBC00, -2.0=0xC000, +inf=0x7C00, qNaN=0x7E00
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5A000ull, kGuestBase + (8u << 20));
            pack8h(0x3C00, 0x4000, 0xBC00, 0x4200, 0x3E00, 0x0000, 0x4400, 0xC000, st.v[1]); // {1,2,-1,3,1.5,0,4,-2}
            pack8h(0x0000, 0x0000, 0x0000, 0x4000, 0x3C00, 0x4000, 0x7C00, 0x0000, st.v[2]); // h[3]=2, h[4]=1, h[5]=2, h[6]=+inf
            st.v[4][0] = 0x0000ull; // h4 = 0.0
            pack8h(0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x0000, 0x7C00, 0x0000, st.v[5]); // h[6] = +inf
            const uint32_t blk[] = {
                0x4F329020u, // fmul  v0.8h, v1.8h, v2.h[3] (*2 -> {2,4,-2,6,3,0,8,-4})
                0x4F021820u, // fmla  v0.8h, v1.8h, v2.h[4] (+v1*1 -> {3,6,-3,9,4.5,0,12,-6})
                0x0F125820u, // fmls  v0.4h, v1.4h, v2.h[5] (-v1*2 -> {1,2,-1,3}, upper 64 bits zeroed!)
                0x7F259883u, // fmulx h3, h4, v5.h[6]       (0.0 * +inf -> +2.0 = 0x4000)
                kEnd,
            };
            run_blk(kGuestBase + 0x5A000ull, blk, std::size(blk), st);
            uint64_t exp_h0[2]; pack8h(0x3C00, 0x4000, 0xBC00, 0x4200, 0, 0, 0, 0, exp_h0);
            h.Expect("fp16_byel_lo", st.v[0][0], exp_h0[0], 0x0F125820u);
            h.Expect("fp16_byel_hi", st.v[0][1], 0ull, 0x0F125820u);
            h.Expect("fp16_fmulx_h", st.v[3][0], 0x4000ull, 0x7F259883u);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x5A200ull, kGuestBase + (8u << 20));
            pack8h(0x3C00, 0x4400, 0xBC00, 0x4000, 0x7E00, 0xC000, 0x4200, 0x3E00, st2.v[1]); // lo:{1,4,-1,2}, hi:{NaN,-2,3,1.5}
            pack4f(1.0f, 9.0f, -3.0f, 4.0f, st2.v[6]);
            const uint32_t blk2[] = {
                0x0E30F820u, // fmaxv   h0, v1.4h -> 4.0 (0x4400)
                0x4EB0F822u, // fminv   h2, v1.8h -> NaN (propagates NaN)
                0x4E30C823u, // fmaxnmv h3, v1.8h -> 4.0 (0x4400, ignores NaN)
                0x0EB0C824u, // fminnmv h4, v1.4h -> -1.0 (0xBC00)
                0x6E30F8C5u, // fmaxv   s5, v6.4s -> 9.0f
                kEnd,
            };
            run_blk(kGuestBase + 0x5A200ull, blk2, std::size(blk2), st2);
            h.Expect("fmaxv_4h", st2.v[0][0], 0x4400ull, 0x0E30F820u);
            h.Expect("fminv_8h_nan", (st2.v[2][0] & 0x7C00u) == 0x7C00u && (st2.v[2][0] & 0x03FFu) != 0u ? 1ull : 0ull, 1ull, 0x4EB0F822u);
            h.Expect("fmaxnmv_8h", st2.v[3][0], 0x4400ull, 0x4E30C823u);
            h.Expect("fminnmv_4h", st2.v[4][0], 0xBC00ull, 0x0EB0C824u);
            h.Expect("fmaxv_4s", st2.v[5][0], fbits(9.0f), 0x6E30F8C5u);
        }

        // F. AdvSIMD Shift-Imm Fixed-Point (4H/H/4S/D), 64-bit URSHR/SRSHR, SQSHL/UQSHL/SQSHLU, SQABS/SQNEG, SQDMULL/PMULL
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5A400ull, kGuestBase + (8u << 20));
            pack8h(16, static_cast<uint16_t>(-24), 32, 0, 0, 0, 0, 0, st.v[1]);
            pack8h(0x3E00, 0xC100, 0x7C00, 0x7E00, 0, 0, 0, 0, st.v[3]); // {1.5, -2.5, +inf, NaN}
            pack8h(0x3E00, 0xBE00, 0x7C00, 0x7E00, 0, 0, 0, 0, st.v[5]); // {1.5, -1.5, +inf, NaN}
            st.v[7][0] = static_cast<uint16_t>(-32);
            pack4f(-1.5f, 2.5f, inf_f, qnan_f, st.v[9]);
            st.v[11][0] = dbits(0.25);
            const uint32_t blk[] = {
                0x0F1CE420u, // scvtf  v0.4h, v1.4h, #4 -> {1.0, -1.5, 2.0, 0.0}
                0x0F1CFC62u, // fcvtzs v2.4h, v3.4h, #4 -> {24, -40, 32767, 0}
                0x2F1CFCA4u, // fcvtzu v4.4h, v5.4h, #4 -> {24, 0, 65535, 0}
                0x5F1CE4E6u, // scvtf  h6, h7, #4       -> -2.0 (0xC000)
                0x6F3CFD28u, // fcvtzu v8.4s, v9.4s, #4 -> {0, 40, 0xFFFFFFFF, 0}
                0x5F40FD6Au, // fcvtzs d10, d11, #64    -> 0x4000000000000000
                kEnd,
            };
            run_blk(kGuestBase + 0x5A400ull, blk, std::size(blk), st);
            uint64_t exp_h_f[2]; pack8h(0x3C00, 0xBE00, 0x4000, 0x0000, 0, 0, 0, 0, exp_h_f);
            uint64_t exp_h_s[2]; pack8h(24, static_cast<uint16_t>(-40), 0x7FFF, 0, 0, 0, 0, 0, exp_h_s);
            uint64_t exp_h_u[2]; pack8h(24, 0, 0xFFFF, 0, 0, 0, 0, 0, exp_h_u);
            uint64_t exp_4s_u[2]; pack4u(0u, 40u, 0xFFFFFFFFu, 0u, exp_4s_u);
            h.Expect("sh_scvtf_4h", st.v[0][0], exp_h_f[0], 0x0F1CE420u);
            h.Expect("sh_fcvtzs_4h", st.v[2][0], exp_h_s[0], 0x0F1CFC62u);
            h.Expect("sh_fcvtzu_4h", st.v[4][0], exp_h_u[0], 0x2F1CFCA4u);
            h.Expect("sh_scvtf_h", st.v[6][0], 0xC000ull, 0x5F1CE4E6u);
            h.Expect("sh_fcvtzu_4s_lo", st.v[8][0], exp_4s_u[0], 0x6F3CFD28u);
            h.Expect("sh_fcvtzu_4s_hi", st.v[8][1], exp_4s_u[1], 0x6F3CFD28u);
            h.Expect("sh_fcvtzs_d64", st.v[10][0], 0x4000000000000000ull, 0x5F40FD6Au);

            CpuState st2{};
            h.jit.InitState(st2, 0, kGuestBase + 0x5A600ull, kGuestBase + (8u << 20));
            st2.v[1][0] = 0xFFFFFFFFFFFFFFFFull; st2.v[1][1] = 0x7FFFFFFFFFFFFFFFull;
            st2.v[4][0] = 0x7FFFFFFFFFFFFFFFull;
            pack4u(static_cast<uint32_t>(-5), 1u, 0x10000000u, 0xF0000000u, st2.v[6]);
            pack4u(1u, 0x10000000u, 0x0FFFFFFFu, 0u, st2.v[9]);
            pack4u(0x80000000u, static_cast<uint32_t>(-42), 42u, 0x7FFFFFFFu, st2.v[11]);
            const uint32_t blk2[] = {
                0x6F7F2420u, // urshr  v0.2d, v1.2d, #1  -> {2^63, 2^62}
                0x6F402422u, // urshr  v2.2d, v1.2d, #64 -> {1, 0}
                0x5F7F2483u, // srshr  d3, d4, #1        -> 2^62 (no signed overflow!)
                0x6F2464C5u, // sqshlu v5.4s, v6.4s, #4  -> {0, 16, 0xFFFFFFFF, 0}
                0x4F2474C7u, // sqshl  v7.4s, v6.4s, #4  -> {-80, 16, 0x7FFFFFFF, 0x80000000}
                0x6F247528u, // uqshl  v8.4s, v9.4s, #4  -> {16, 0xFFFFFFFF, 0xFFFFFFF0, 0}
                0x4EA0796Au, // sqabs  v10.4s, v11.4s    -> {0x7FFFFFFF, 42, 42, 0x7FFFFFFF}
                0x6EA0796Cu, // sqneg  v12.4s, v11.4s    -> {0x7FFFFFFF, 42, -42, -0x7FFFFFFF}
                kEnd,
            };
            run_blk(kGuestBase + 0x5A600ull, blk2, std::size(blk2), st2);
            uint64_t exp_sqshlu[2]; pack4u(0u, 16u, 0xFFFFFFFFu, 0u, exp_sqshlu);
            uint64_t exp_sqshl[2];  pack4u(static_cast<uint32_t>(-80), 16u, 0x7FFFFFFFu, 0x80000000u, exp_sqshl);
            uint64_t exp_uqshl[2];  pack4u(16u, 0xFFFFFFFFu, 0xFFFFFFF0u, 0u, exp_uqshl);
            uint64_t exp_sqabs[2];  pack4u(0x7FFFFFFFu, 42u, 42u, 0x7FFFFFFFu, exp_sqabs);
            uint64_t exp_sqneg[2];  pack4u(0x7FFFFFFFu, 42u, static_cast<uint32_t>(-42), static_cast<uint32_t>(-0x7FFFFFFF), exp_sqneg);
            h.Expect("urshr_d1_0", st2.v[0][0], 0x8000000000000000ull, 0x6F7F2420u);
            h.Expect("urshr_d1_1", st2.v[0][1], 0x4000000000000000ull, 0x6F7F2420u);
            h.Expect("urshr_d64_0", st2.v[2][0], 1ull, 0x6F402422u);
            h.Expect("urshr_d64_1", st2.v[2][1], 0ull, 0x6F402422u);
            h.Expect("srshr_d1", st2.v[3][0], 0x4000000000000000ull, 0x5F7F2483u);
            h.Expect("sqshlu_lo", st2.v[5][0], exp_sqshlu[0], 0x6F2464C5u);
            h.Expect("sqshlu_hi", st2.v[5][1], exp_sqshlu[1], 0x6F2464C5u);
            h.Expect("sqshl_lo", st2.v[7][0], exp_sqshl[0], 0x4F2474C7u);
            h.Expect("sqshl_hi", st2.v[7][1], exp_sqshl[1], 0x4F2474C7u);
            h.Expect("uqshl_lo", st2.v[8][0], exp_uqshl[0], 0x6F247528u);
            h.Expect("uqshl_hi", st2.v[8][1], exp_uqshl[1], 0x6F247528u);
            h.Expect("sqabs_lo", st2.v[10][0], exp_sqabs[0], 0x4EA0796Au);
            h.Expect("sqabs_hi", st2.v[10][1], exp_sqabs[1], 0x4EA0796Au);
            h.Expect("sqneg_lo", st2.v[12][0], exp_sqneg[0], 0x6EA0796Cu);
            h.Expect("sqneg_hi", st2.v[12][1], exp_sqneg[1], 0x6EA0796Cu);

            // SQDMULL / SQDMLAL / SQDMLSL / PMULL (8B->8H & 1D->1Q & PMULL2)
            CpuState st3{};
            h.jit.InitState(st3, 0, kGuestBase + 0x5A800ull, kGuestBase + (8u << 20));
            pack8h(0x8000, 100, static_cast<uint16_t>(-100), 32767, 0, 0, 0, 0, st3.v[1]);
            pack8h(0x8000, 200, 200, 32767, 0, 0, 0, 0, st3.v[2]);
            pack4u(10u, 1000u, 1000u, 0x80000000u, st3.v[3]); // initial acc for SQDMLSL
            st3.v[5][0] = 0x0000000000008003ull; // b[0]=0x03, b[1]=0x80
            st3.v[6][0] = 0x0000000000008005ull; // b[0]=0x05, b[1]=0x80
            st3.v[8][0] = 0x8000000000000003ull; st3.v[8][1] = 0x0000000000000007ull;
            st3.v[9][0] = 0x8000000000000005ull; st3.v[9][1] = 0x8000000000000001ull;
            const uint32_t blk3[] = {
                0x0E62D020u, // sqdmull v0.4s, v1.4h, v2.4h -> {INT32_MAX, 40000, -40000, 2*32767*32767}
                0x0E629020u, // sqdmlal v0.4s, v1.4h, v2.4h -> {INT32_MAX, 80000, -80000, INT32_MAX}
                0x0E62B023u, // sqdmlsl v3.4s, v1.4h, v2.4h -> {10 - sat(2^31)=0x8000000B, -39000, 41000, INT32_MIN}
                0x0E26E0A4u, // pmull   v4.8h, v5.8b, v6.8b -> h[0]=0x000F, h[1]=0x4000
                0x0EE9E107u, // pmull   v7.1q, v8.1d, v9.1d -> {0x000000000000000F, 0x4000000000000003}
                0x4EE9E10Au, // pmull2  v10.1q, v8.2d, v9.2d -> {0x0000000000000007, 0x0000000000000003}
                kEnd,
            };
            run_blk(kGuestBase + 0x5A800ull, blk3, std::size(blk3), st3);
            uint64_t exp_dmlal[2]; pack4u(0x7FFFFFFFu, 80000u, static_cast<uint32_t>(-80000), 0x7FFFFFFFu, exp_dmlal);
            uint64_t exp_dmlsl[2]; pack4u(0x8000000Bu, static_cast<uint32_t>(-39000), 41000u, 0x80000000u, exp_dmlsl);
            uint64_t exp_pm8[2]; pack8h(0x000F, 0x4000, 0, 0, 0, 0, 0, 0, exp_pm8);
            // (2^63 + 3) * (2^63 + 5) in GF(2)[x] = 2^126 + (5+3)*2^63 + 3*5 = 2^126 + 6*2^63 + 15
            // = 2^126 + 0x06 * 2^63 (bit 63 = 0, hi bits = 0x03) + 0x0F -> hi = 0x4000000000000003, lo = 0x000000000000000F
            // (7) * (2^63 + 1) in GF(2)[x] = 7*2^63 + 7 -> lo = 0x8000000000000007, hi = 0x0000000000000003
            h.Expect("sqdmlal_lo", st3.v[0][0], exp_dmlal[0], 0x0E629020u);
            h.Expect("sqdmlal_hi", st3.v[0][1], exp_dmlal[1], 0x0E629020u);
            h.Expect("sqdmlsl_lo", st3.v[3][0], exp_dmlsl[0], 0x0E62B023u);
            h.Expect("sqdmlsl_hi", st3.v[3][1], exp_dmlsl[1], 0x0E62B023u);
            h.Expect("pmull_8b_lo", st3.v[4][0], exp_pm8[0], 0x0E26E0A4u);
            h.Expect("pmull_1d_lo", st3.v[7][0], 0x000000000000000Full, 0x0EE9E107u);
            h.Expect("pmull_1d_hi", st3.v[7][1], 0x4000000000000003ull, 0x0EE9E107u);
            h.Expect("pmull2_1d_lo", st3.v[10][0], 0x8000000000000007ull, 0x4EE9E10Au);
            h.Expect("pmull2_1d_hi", st3.v[10][1], 0x0000000000000003ull, 0x4EE9E10Au);
        }

        // G. X64Emitter REX encoding check for high XMM8..XMM15 operands (Paddd, Pshufb, Psllw, Pabsd, Movmskps)
        {
            using namespace mariachii::cpu;
            uint8_t buf[64]{};
            X64Emitter em(buf, sizeof(buf));
            em.Paddd(XMM10, XMM12); // 66 45 0F FE D4 (REX.R=1, REX.B=1)
            h.Expect("rex_paddd_len", em.Size(), 5ull, 0);
            h.Expect("rex_paddd_b0", buf[0], 0x66ull, 0);
            h.Expect("rex_paddd_rex", buf[1], 0x45ull, 0);
            h.Expect("rex_paddd_op", buf[3], 0xFEull, 0);
            X64Emitter em2(buf, sizeof(buf));
            em2.Psllw(XMM9, 3); // 66 41 0F 71 F1 03 (REX.B=1)
            h.Expect("rex_psllw_len", em2.Size(), 6ull, 0);
            h.Expect("rex_psllw_rex", buf[1], 0x41ull, 0);
            X64Emitter em3(buf, sizeof(buf));
            em3.Pshufb(XMM11, XMM8); // 66 45 0F 38 00 D8 (REX.R=1, REX.B=1)
            h.Expect("rex_pshufb_len", em3.Size(), 6ull, 0);
            h.Expect("rex_pshufb_rex", buf[1], 0x45ull, 0);
            X64Emitter em4(buf, sizeof(buf));
            em4.Movmskps(R8, XMM11); // 45 0F 50 C3 (REX.R=1, REX.B=1)
            h.Expect("rex_movmskps_len", em4.Size(), 4ull, 0);
            h.Expect("rex_movmskps_rex", buf[0], 0x45ull, 0);
            h.Expect("rex_movmskps_op", buf[2], 0x50ull, 0);
        }
    }
    // H. ARMv8.0 Cryptographic Extension (FIPS 180-4 SHA-1 / SHA-256 + FIPS 197 AES-128)
    {
        auto enc_aese   = [](uint32_t rn, uint32_t rd) { return 0x4E284800u | (rn << 5) | rd; };
        auto enc_aesd   = [](uint32_t rn, uint32_t rd) { return 0x4E285800u | (rn << 5) | rd; };
        auto enc_aesmc  = [](uint32_t rn, uint32_t rd) { return 0x4E286800u | (rn << 5) | rd; };
        auto enc_aesimc = [](uint32_t rn, uint32_t rd) { return 0x4E287800u | (rn << 5) | rd; };
        auto enc_sha1h  = [](uint32_t rn, uint32_t rd) { return 0x5E280800u | (rn << 5) | rd; };
        auto enc_sha1su1 = [](uint32_t rn, uint32_t rd) { return 0x5E281800u | (rn << 5) | rd; };
        auto enc_sha256su0 = [](uint32_t rn, uint32_t rd) { return 0x5E282800u | (rn << 5) | rd; };
        auto enc_sha1c  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E000000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1p  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E001000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1m  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E002000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha1su0 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E003000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256h  = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E004000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256h2 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E005000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_sha256su1 = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x5E006000u | (rm << 16) | (rn << 5) | rd; };
        auto enc_add4s = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x4EA08400u | (rm << 16) | (rn << 5) | rd; };
        auto enc_eor16b = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x6E201C00u | (rm << 16) | (rn << 5) | rd; };
        auto enc_orr16b = [](uint32_t rm, uint32_t rn, uint32_t rd) { return 0x4EA01C00u | (rm << 16) | (rn << 5) | rd; }; // mov vd, vn when rm==rn
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        auto run_blk = [&](uint64_t pc, const uint32_t* insns, size_t n, CpuState& st) {
            std::memcpy(h.fastmem + pc, insns, n * sizeof(uint32_t));
            st.pc = pc;
            st.halt_reason = 0;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            h.Expect("crypto_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0);
        };

        // 1. FIPS 180-4 SHA-1("abc") full 80 rounds
        {
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B000ull, kGuestBase + (8u << 20));
            pack4u(0x67452301u, 0xEFCDAB89u, 0x98BADCFEu, 0x10325476u, st.v[0]); // abcd
            st.v[1][0] = 0xC3D2E1F0u; // e
            pack4u(0x61626380u, 0u, 0u, 0u, st.v[4]); // w0..3
            pack4u(0u, 0u, 0u, 0u, st.v[5]);          // w4..7
            pack4u(0u, 0u, 0u, 0u, st.v[6]);          // w8..11
            pack4u(0u, 0u, 0u, 24u, st.v[7]);         // w12..15 (len = 24 bits)
            pack4u(0x5A827999u, 0x5A827999u, 0x5A827999u, 0x5A827999u, st.v[8]);  // k0
            pack4u(0x6ED9EBA1u, 0x6ED9EBA1u, 0x6ED9EBA1u, 0x6ED9EBA1u, st.v[9]);  // k1
            pack4u(0x8F1BBCDCu, 0x8F1BBCDCu, 0x8F1BBCDCu, 0x8F1BBCDCu, st.v[10]); // k2
            pack4u(0xCA62C1D6u, 0xCA62C1D6u, 0xCA62C1D6u, 0xCA62C1D6u, st.v[11]); // k3
            std::vector<uint32_t> code;
            code.push_back(enc_orr16b(0, 0, 12)); // v12 = abcd_init
            code.push_back(enc_orr16b(1, 1, 13)); // v13 = e_init
            for (uint32_t blk = 0; blk < 20u; ++blk) {
                const uint32_t wreg = 4u + (blk & 3u);
                const uint32_t kreg = 8u + (blk / 5u);
                code.push_back(enc_add4s(kreg, wreg, 2)); // v2 = w + k
                code.push_back(enc_sha1h(0, 3));          // s3 = sha1h(v0.s[0])
                if (blk < 5u) code.push_back(enc_sha1c(2, 1, 0));
                else if (blk < 10u) code.push_back(enc_sha1p(2, 1, 0));
                else if (blk < 15u) code.push_back(enc_sha1m(2, 1, 0));
                else code.push_back(enc_sha1p(2, 1, 0));
                code.push_back(enc_orr16b(3, 3, 1));      // v1 = next e
                if (blk < 16u) {
                    const uint32_t w_m3 = 4u + ((blk + 1u) & 3u);
                    const uint32_t w_m2 = 4u + ((blk + 2u) & 3u);
                    const uint32_t w_m1 = 4u + ((blk + 3u) & 3u);
                    code.push_back(enc_sha1su0(w_m2, w_m3, wreg));
                    code.push_back(enc_sha1su1(w_m1, wreg));
                }
            }
            code.push_back(enc_add4s(12, 0, 0)); // abcd += abcd_init
            code.push_back(enc_add4s(13, 1, 1)); // e += e_init
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B000ull, code.data(), code.size(), st);
            uint64_t exp_abcd[2];
            pack4u(0xA9993E36u, 0x4706816Au, 0xBA3E2571u, 0x7850C26Cu, exp_abcd);
            h.Expect("sha1_abc_lo", st.v[0][0], exp_abcd[0], 0x5E000000u);
            h.Expect("sha1_abc_hi", st.v[0][1], exp_abcd[1], 0x5E000000u);
            h.Expect("sha1_abc_e",  st.v[1][0] & 0xFFFFFFFFull, 0x9CD0D89Dull, 0x5E280800u);
        }

        // 2. FIPS 180-4 SHA-256("abc") full 64 rounds
        {
            static constexpr uint32_t kSha256K[64] = {
                0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
                0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
                0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
                0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
                0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
                0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
                0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
                0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
            };
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B400ull, kGuestBase + (8u << 20));
            pack4u(0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, st.v[0]); // abcd
            pack4u(0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u, st.v[1]); // efgh
            pack4u(0x61626380u, 0u, 0u, 0u, st.v[4]);
            pack4u(0u, 0u, 0u, 0u, st.v[5]);
            pack4u(0u, 0u, 0u, 0u, st.v[6]);
            pack4u(0u, 0u, 0u, 24u, st.v[7]);
            for (uint32_t i = 0; i < 16u; ++i) {
                pack4u(kSha256K[i * 4u + 0u], kSha256K[i * 4u + 1u], kSha256K[i * 4u + 2u], kSha256K[i * 4u + 3u],
                       st.v[12u + i]);
            }
            std::vector<uint32_t> code;
            code.push_back(enc_orr16b(0, 0, 8)); // v8 = abcd_init
            code.push_back(enc_orr16b(1, 1, 9)); // v9 = efgh_init
            for (uint32_t blk = 0; blk < 16u; ++blk) {
                const uint32_t wreg = 4u + (blk & 3u);
                const uint32_t kreg = 12u + blk;
                code.push_back(enc_add4s(kreg, wreg, 2)); // v2 = w + k
                code.push_back(enc_orr16b(0, 0, 3));      // v3 = old abcd
                code.push_back(enc_sha256h(2, 1, 0));     // v0 = new abcd
                code.push_back(enc_sha256h2(2, 3, 1));    // v1 = new efgh
                if (blk < 12u) {
                    const uint32_t w_m3 = 4u + ((blk + 1u) & 3u);
                    const uint32_t w_m2 = 4u + ((blk + 2u) & 3u);
                    const uint32_t w_m1 = 4u + ((blk + 3u) & 3u);
                    code.push_back(enc_sha256su0(w_m3, wreg));
                    code.push_back(enc_sha256su1(w_m1, w_m2, wreg));
                }
            }
            code.push_back(enc_add4s(8, 0, 0));
            code.push_back(enc_add4s(9, 1, 1));
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B400ull, code.data(), code.size(), st);
            uint64_t exp0[2], exp1[2];
            pack4u(0xBA7816BFu, 0x8F01CFEAu, 0x414140DEu, 0x5DAE2223u, exp0);
            pack4u(0xB00361A3u, 0x96177A9Cu, 0xB410FF61u, 0xF20015ADu, exp1);
            h.Expect("sha256_abc_0", st.v[0][0], exp0[0], 0x5E004000u);
            h.Expect("sha256_abc_1", st.v[0][1], exp0[1], 0x5E004000u);
            h.Expect("sha256_abc_2", st.v[1][0], exp1[0], 0x5E005000u);
            h.Expect("sha256_abc_3", st.v[1][1], exp1[1], 0x5E005000u);
        }

        // 3. FIPS 197 Appendix B AES-128 Encrypt (AESE/AESMC) + Decrypt (AESD/AESIMC)
        {
            static constexpr uint8_t kAesRkeys[11][16] = {
                {0x2b,0x7e,0x15,0x16,0x28,0xae,0xd2,0xa6,0xab,0xf7,0x15,0x88,0x09,0xcf,0x4f,0x3c},
                {0xa0,0xfa,0xfe,0x17,0x88,0x54,0x2c,0xb1,0x23,0xa3,0x39,0x39,0x2a,0x6c,0x76,0x05},
                {0xf2,0xc2,0x95,0xf2,0x7a,0x96,0xb9,0x43,0x59,0x35,0x80,0x7a,0x73,0x59,0xf6,0x7f},
                {0x3d,0x80,0x47,0x7d,0x47,0x16,0xfe,0x3e,0x1e,0x23,0x7e,0x44,0x6d,0x7a,0x88,0x3b},
                {0xef,0x44,0xa5,0x41,0xa8,0x52,0x5b,0x7f,0xb6,0x71,0x25,0x3b,0xdb,0x0b,0xad,0x00},
                {0xd4,0xd1,0xc6,0xf8,0x7c,0x83,0x9d,0x87,0xca,0xf2,0xb8,0xbc,0x11,0xf9,0x15,0xbc},
                {0x6d,0x88,0xa3,0x7a,0x11,0x0b,0x3e,0xfd,0xdb,0xf9,0x86,0x41,0xca,0x00,0x93,0xfd},
                {0x4e,0x54,0xf7,0x0e,0x5f,0x5f,0xc9,0xf3,0x84,0xa6,0x4f,0xb2,0x4e,0xa6,0xdc,0x4f},
                {0xea,0xd2,0x73,0x21,0xb5,0x8d,0xba,0xd2,0x31,0x2b,0xf5,0x60,0x7f,0x8d,0x29,0x2f},
                {0xac,0x77,0x66,0xf3,0x19,0xfa,0xdc,0x21,0x28,0xd1,0x29,0x41,0x57,0x5c,0x00,0x6e},
                {0xd0,0x14,0xf9,0xa8,0xc9,0xee,0x25,0x89,0xe1,0x3f,0x0c,0xc8,0xb6,0x63,0x0c,0xa6},
            };
            static constexpr uint8_t kPt[16] = {
                0x32,0x43,0xf6,0xa8,0x88,0x5a,0x30,0x8d,0x31,0x31,0x98,0xa2,0xe0,0x37,0x07,0x34
            };
            static constexpr uint8_t kCt[16] = {
                0x39,0x25,0x84,0x1d,0x02,0xdc,0x09,0xfb,0xdc,0x11,0x85,0x97,0x19,0x6a,0x0b,0x32
            };
            CpuState st{};
            h.jit.InitState(st, 0, kGuestBase + 0x5B800ull, kGuestBase + (8u << 20));
            std::memcpy(st.v[0], kPt, 16);
            for (uint32_t r = 0; r < 11u; ++r) std::memcpy(st.v[1u + r], kAesRkeys[r], 16);
            std::vector<uint32_t> code;
            for (uint32_t r = 0; r < 9u; ++r) {
                code.push_back(enc_aese(1u + r, 0));
                code.push_back(enc_aesmc(0, 0));
            }
            code.push_back(enc_aese(10, 0));
            code.push_back(enc_eor16b(11, 0, 0)); // v0 = ciphertext
            code.push_back(enc_orr16b(0, 0, 12)); // v12 = copy of ciphertext to decrypt
            // Equivalent inverse cipher: AESD(r10), AESIMC, AESD(AESIMC(r9)), AESIMC, ... AESD(AESIMC(r1)), EOR(r0)
            code.push_back(enc_aesd(11, 12));
            code.push_back(enc_aesimc(12, 12));
            for (uint32_t r = 9u; r >= 1u; --r) {
                code.push_back(enc_aesimc(1u + r, 13));
                code.push_back(enc_aesd(13, 12));
                if (r > 1u) code.push_back(enc_aesimc(12, 12));
            }
            code.push_back(enc_eor16b(1, 12, 12)); // v12 = recovered plaintext
            code.push_back(kEnd);
            run_blk(kGuestBase + 0x5B800ull, code.data(), code.size(), st);
            uint64_t exp_ct[2], exp_pt[2];
            std::memcpy(exp_ct, kCt, 16);
            std::memcpy(exp_pt, kPt, 16);
            h.Expect("aes128_enc_lo", st.v[0][0], exp_ct[0], 0x4E284800u);
            h.Expect("aes128_enc_hi", st.v[0][1], exp_ct[1], 0x4E284800u);
            h.Expect("aes128_dec_lo", st.v[12][0], exp_pt[0], 0x4E285800u);
            h.Expect("aes128_dec_hi", st.v[12][1], exp_pt[1], 0x4E285800u);
        }
    }
    // MRS Xt, NZCV & MSR NZCV, Xt round-trip and flag propagation
    {
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x5BC00ull, kGuestBase + (8u << 20));
        st.x[0] = 5;
        st.x[1] = 5;
        st.x[2] = 0xFFFFFFFFFFFFFFFFull;
        st.x[3] = 0x5FFFFFFFull; // N=0, Z=1, C=0, V=1 -> masked to 0x50000000
        st.x[4] = 11;
        st.x[5] = 22;
        const uint32_t blk[] = {
            0xEB01001Fu, // cmp x0, x1        (Z=1, C=1 -> NZCV = 0x60000000)
            0xD53B420Cu, // mrs x12, nzcv     -> 0x60000000
            0xD51B4203u, // msr nzcv, x3      -> 0x50000000 (Z=1, V=1; low 28 bits cleared)
            0xD53B420Du, // mrs x13, nzcv     -> 0x50000000
            0x9A850086u, // csel x6, x4, x5, eq (Z==1 -> x4=11)
            0x9A856087u, // csel x7, x4, x5, vs (V==1 -> x4=11)
            0x9A852088u, // csel x8, x4, x5, cs (C==0 -> x5=22)
            0xB100045Fu, // cmn x2, #1        (0xFFFFFFFFFFFFFFFF + 1 -> Z=1, C=1 -> 0x60000000)
            0xD53B420Eu, // mrs x14, nzcv     -> 0x60000000
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5BC00ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("nzcv_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xD53B420Cu);
        h.Expect("nzcv_mrs_cmp", st.x[12], 0x60000000ull, 0xD53B420Cu);
        h.Expect("nzcv_msr_mrs", st.x[13], 0x50000000ull, 0xD51B4203u);
        h.Expect("nzcv_csel_eq", st.x[6], 11ull, 0x9A850086u);
        h.Expect("nzcv_csel_vs", st.x[7], 11ull, 0x9A856087u);
        h.Expect("nzcv_csel_cs", st.x[8], 22ull, 0x9A852088u);
        h.Expect("nzcv_mrs_cmn", st.x[14], 0x60000000ull, 0xD53B420Eu);
    }
    // AdvSIMD 3-Same SQSHL/UQSHL/SRSHL/URSHL/SQRSHL/UQRSHL + SQDMULH/SQRDMULH (vector & scalar)
    {
        CpuState st{};
        h.jit.InitState(st, 0, kGuestBase + 0x5BE00ull, kGuestBase + (8u << 20));
        auto pack4u = [](uint32_t a, uint32_t b, uint32_t c, uint32_t d, uint64_t out[2]) {
            out[0] = static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 32);
            out[1] = static_cast<uint64_t>(c) | (static_cast<uint64_t>(d) << 32);
        };
        pack4u(0x40000000u, 0xC0000000u, 0xFFFFFFFBu, 0x80000000u, st.v[5]);
        pack4u(2u, 2u, 0xFFu, 0xE0u, st.v[4]); // shifts: +2, +2, -1, -32
        st.v[0][0] = 0x0001FFFF40008000ull; // 16-bit lanes: -32768, 16384, -1, 1
        st.v[0][1] = 0x0000000000000000ull;
        st.v[1][0] = 0x0001000140008000ull; // 16-bit lanes: -32768, 16384, 1, 1
        st.v[1][1] = 0x0000000000000000ull;
        pack4u(0xFFFFFFFFu, 0x80000000u, 0x40000000u, 0x00000000u, st.v[2]);
        pack4u(0x00000001u, 0x80000000u, 0x40000000u, 0x00000000u, st.v[3]);
        st.v[11][0] = 0x4000000000000000ull; st.v[11][1] = ~0ull;
        st.v[12][0] = 0x8000000000000000ull; st.v[12][1] = ~0ull;
        st.v[13][0] = 2ull;                  // scalar shift +2
        st.v[14][0] = static_cast<uint64_t>(static_cast<uint8_t>(-64)); // scalar shift -64
        const uint32_t blk[] = {
            0x6EA44CA6u, // uqshl  v6.4s, v5.4s, v4.4s
            0x4EA454A7u, // srshl  v7.4s, v5.4s, v4.4s
            0x6EA454A8u, // urshl  v8.4s, v5.4s, v4.4s
            0x4EA45CA9u, // sqrshl v9.4s, v5.4s, v4.4s
            0x6EA45CAAu, // uqrshl v10.4s, v5.4s, v4.4s
            0x4EA44CA5u, // sqshl  v5.4s, v5.4s, v4.4s
            0x5EED4D6Bu, // sqshl  d11, d11, d13  (0x4000... << 2 -> INT64_MAX, upper zeroed)
            0x7EEE558Cu, // urshl  d12, d12, d14  (0x8000... rsh 64 rounding -> 1, upper zeroed)
            0x4E61B40Fu, // sqdmulh  v15.8h, v0.8h, v1.8h
            0x6EA3B450u, // sqrdmulh v16.4s, v2.4s, v3.4s
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5BE00ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("simd_qshl_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0x4EA44CA5u);
        uint64_t exp[2];
        pack4u(0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFDu, 0xFFFFFFFFu, exp);
        h.Expect("sqshl_4s_lo", st.v[5][0], exp[0], 0x4EA44CA5u);
        h.Expect("sqshl_4s_hi", st.v[5][1], exp[1], 0x4EA44CA5u);
        pack4u(0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFDu, 0x00000000u, exp);
        h.Expect("uqshl_4s_lo", st.v[6][0], exp[0], 0x6EA44CA6u);
        h.Expect("uqshl_4s_hi", st.v[6][1], exp[1], 0x6EA44CA6u);
        pack4u(0x00000000u, 0x00000000u, 0xFFFFFFFEu, 0x00000000u, exp);
        h.Expect("srshl_4s_lo", st.v[7][0], exp[0], 0x4EA454A7u);
        h.Expect("srshl_4s_hi", st.v[7][1], exp[1], 0x4EA454A7u);
        pack4u(0x00000000u, 0x00000000u, 0x7FFFFFFEu, 0x00000001u, exp);
        h.Expect("urshl_4s_lo", st.v[8][0], exp[0], 0x6EA454A8u);
        h.Expect("urshl_4s_hi", st.v[8][1], exp[1], 0x6EA454A8u);
        pack4u(0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFEu, 0x00000000u, exp);
        h.Expect("sqrshl_4s_lo", st.v[9][0], exp[0], 0x4EA45CA9u);
        h.Expect("sqrshl_4s_hi", st.v[9][1], exp[1], 0x4EA45CA9u);
        pack4u(0xFFFFFFFFu, 0xFFFFFFFFu, 0x7FFFFFFEu, 0x00000001u, exp);
        h.Expect("uqrshl_4s_lo", st.v[10][0], exp[0], 0x6EA45CAAu);
        h.Expect("uqrshl_4s_hi", st.v[10][1], exp[1], 0x6EA45CAAu);
        h.Expect("sqshl_d_sat", st.v[11][0], 0x7FFFFFFFFFFFFFFFull, 0x5EED4D6Bu);
        h.Expect("sqshl_d_hi0", st.v[11][1], 0ull, 0x5EED4D6Bu);
        h.Expect("urshl_d_64", st.v[12][0], 1ull, 0x7EEE558Cu);
        h.Expect("urshl_d_hi0", st.v[12][1], 0ull, 0x7EEE558Cu);
        h.Expect("sqdmulh_8h_lo", st.v[15][0], 0x0000FFFF20007FFFull, 0x4E61B40Fu);
        pack4u(0x00000000u, 0x7FFFFFFFu, 0x20000000u, 0x00000000u, exp);
        h.Expect("sqrdmulh_4s_lo", st.v[16][0], exp[0], 0x6EA3B450u);
        h.Expect("sqrdmulh_4s_hi", st.v[16][1], exp[1], 0x6EA3B450u);
    }
    // Exclusive store address-mismatch check (STXR, STXRB, STXP must fail and not store if addr != excl_addr)
    {
        CpuState st{};
        const uint64_t a0 = kGuestBase + 0x180000ull;
        const uint64_t a1 = kGuestBase + 0x180020ull;
        std::memset(h.fastmem + a0, 0, 64);
        const uint64_t init_a = 0x1122334455667788ull;
        const uint64_t init_b = 0xAABBCCDDEEFF0011ull;
        std::memcpy(h.fastmem + a0, &init_a, 8);
        std::memcpy(h.fastmem + a0 + 8, &init_b, 8);
        std::memcpy(h.fastmem + a1, &init_a, 8);
        std::memcpy(h.fastmem + a1 + 8, &init_b, 8);

        h.jit.InitState(st, 0, kGuestBase + 0x5C000ull, kGuestBase + (8u << 20));
        st.x[0] = a0;
        st.x[1] = a1;
        st.x[2] = 0xDEADBEEFCAFEBABEull;
        st.x[3] = 0x0102030405060708ull;
        const uint32_t blk[] = {
            // 64-bit LDXR [x0], STXR w4, x2, [x1] -> must fail (w4=1), [x1] unchanged
            0xC85F7C0Au, // ldxr x10, [x0]
            0xC8047C22u, // stxr w4, x2, [x1]
            // 8-bit LDXRB [x0], STXRB w5, w2, [x1] -> must fail (w5=1), [x1] unchanged
            0x085F7C0Bu, // ldxrb w11, [x0]
            0x08057C22u, // stxrb w5, w2, [x1]
            // 64-bit pair LDXP x12, x13, [x0], STXP w6, x2, x3, [x1] -> must fail (w6=1), [x1] unchanged
            0xC87F340Cu, // ldxp x12, x13, [x0]
            0xC8260C22u, // stxp w6, x2, x3, [x1]
            // Matching address STXR w7, x2, [x0] -> must succeed (w7=0)
            0xC85F7C0Au, // ldxr x10, [x0]
            0xC8077C02u, // stxr w7, x2, [x0]
            kEnd,
        };
        std::memcpy(h.fastmem + kGuestBase + 0x5C000ull, blk, sizeof(blk));
        const HaltReason hr = h.jit.RunUntilHalt(st);
        h.Expect("excl_mismatch_halt", static_cast<uint64_t>(hr), static_cast<uint64_t>(HaltReason::Svc), 0xC8047C22u);
        h.Expect("stxr_mismatch_fail", st.x[4], 1ull, 0xC8047C22u);
        h.Expect("stxrb_mismatch_fail", st.x[5], 1ull, 0x08057C22u);
        h.Expect("stxp_mismatch_fail", st.x[6], 1ull, 0xC8260C22u);
        h.Expect("stxr_match_ok", st.x[7], 0ull, 0xC8077C02u);
        uint64_t got_a1_lo = 0, got_a1_hi = 0, got_a0_lo = 0;
        std::memcpy(&got_a1_lo, h.fastmem + a1, 8);
        std::memcpy(&got_a1_hi, h.fastmem + a1 + 8, 8);
        std::memcpy(&got_a0_lo, h.fastmem + a0, 8);
        h.Expect("excl_a1_lo_untouched", got_a1_lo, init_a, 0xC8047C22u);
        h.Expect("excl_a1_hi_untouched", got_a1_hi, init_b, 0xC8260C22u);
        h.Expect("excl_a0_lo_updated", got_a0_lo, 0xDEADBEEFCAFEBABEull, 0xC8077C02u);
    }
    // LSE CASAL/LDADDAL + CMN/BICS/BFXIL bitmap allocator sequence (verifies exact bit-find & atomic count)
    {
        const uint64_t pool_va = kGuestBase + 0x181000ull;
        const uint64_t flag_va = kGuestBase + 0x182000ull;
        const uint64_t data_va = kGuestBase + 0x200000ull;
        std::memset(h.fastmem + pool_va, 0, 0x1000);
        std::memset(h.fastmem + flag_va, 0, 64);
        // Header at pool_va: +8=block_size(128), +12=used_count(1 sentinel), +16=bitmap[500]
        const uint32_t bs = 128u, uc = 1u;
        std::memcpy(h.fastmem + pool_va + 8, &bs, 4);
        std::memcpy(h.fastmem + pool_va + 12, &uc, 4);

        const uint64_t alloc_va = kGuestBase + 0x5C400ull;
        const uint32_t alloc_fn[] = {
            0x2a1f03e9u, 0x91002008u, 0x88e9fd1fu, 0x7100013fu, 0x54000061u, // 0x00..0x10
            0xaa1f03e0u, 0xd65f03c0u,                                        // 0x14..0x18: ret NULL
            0x5288000au, 0x2a1f03e8u, 0x9100300bu, 0x72a003eau, 0x88e8fd7fu, // 0x1c..0x2c
            0x1ac90d4au, 0xd503201fu, 0xd503201fu, 0xd503201fu,              // 0x30..0x3c
            0x6b03011fu, 0x54fffe8bu, 0x6b0a011fu, 0x540007a0u,              // 0x40..0x4c
            0x1100050bu, 0x9100300cu, 0x2a0803edu, 0x88edfd8bu,              // 0x50..0x5c
            0x6b0d011fu, 0x2a0d03e8u, 0x54fffec1u,                           // 0x60..0x68
            0x11007d48u, 0x7100811fu, 0x54fffd03u, 0xaa1f03eau,              // 0x6c..0x78
            0x53057d0bu, 0x529fe00cu, 0x52801e0du, 0x5280018eu, 0x5280002fu, // 0x7c..0x8c
            0x8b0a0808u, 0x2a1f03f0u, 0x91004108u, 0x88f0fd1fu,              // 0x90..0x9c
            0x3100061fu, 0x54000440u,                                        // 0xa0..0xa4
            0x3140421fu, 0x1a9f27f1u, 0x531c6e31u,                           // 0xa8..0xb0
            0x1ad12a12u, 0x6a32019fu, 0x1a9f07f2u, 0x2a120e31u,              // 0xb4..0xc0
            0x1ad12a12u, 0x6a3201bfu, 0x1a9f07f2u, 0x2a120a31u,              // 0xc4..0xd0
            0x1ad12a12u, 0x6a3201dfu, 0x1a9f07f2u, 0x2a120631u,              // 0xd4..0xe0
            0x1ad12a12u, 0x33010651u, 0x52000231u, 0x1ad121f2u,              // 0xe4..0xf0
            0xd503201fu, 0xd503201fu, 0xd503201fu,                           // 0xf4..0xfc
            0x6a12021fu, 0x54000101u, 0x2a120202u, 0x2a1003e3u,              // 0x100..0x10c
            0x88e3fd02u, 0x6b03021fu, 0x2a0303f0u, 0x54ffff21u,              // 0x110..0x11c
            0x14000012u,                                                     // 0x120: b +72 -> 0x168
            0x2a1f03f0u, 0x17ffffddu,                                        // 0x124..0x128
            0xaa1f03e8u, 0x9100054au, 0xeb0b015fu, 0x54fffac1u, 0x1400000eu, // 0x12c..0x13c
            0x2a1f03e8u, 0x88e8fc5fu, 0x36fff668u, 0x12007909u,              // 0x140..0x14c
            0x2a0803eau, 0x88eafc49u, 0x6b0a011fu, 0x2a0a03e8u,              // 0x150..0x15c
            0x54ffff41u, 0x17ffffacu,                                        // 0x160..0x164
            0x2a0a1628u, 0x1b097d08u, 0x8b010108u, 0xaa0803e0u, 0xd65f03c0u, // 0x168..0x178
        };
        const uint64_t driver_va = kGuestBase + 0x5C800ull;
        const uint32_t driver[] = {
            0x97ffff00u, // bl alloc_va (driver - 0x400 = -256 insns)
            kEnd,
        };
        std::memcpy(h.fastmem + alloc_va, alloc_fn, sizeof(alloc_fn));
        std::memcpy(h.fastmem + driver_va, driver, sizeof(driver));

        bool seen[128]{};
        bool dup = false;
        for (uint32_t k = 0; k < 128u; ++k) {
            CpuState st{};
            h.jit.InitState(st, 0, driver_va, kGuestBase + (8u << 20));
            st.x[0] = pool_va;
            st.x[1] = data_va;
            st.x[2] = flag_va;
            st.x[3] = 1;
            const HaltReason hr = h.jit.RunUntilHalt(st);
            if (hr != HaltReason::Svc || st.x[0] < data_va) {
                h.Expect("lse_bmp_alloc_ok", st.x[0], data_va, 0x88e3fd02u);
                break;
            }
            const uint64_t slot = (st.x[0] - data_va) / 128ull;
            if (slot >= 128u || seen[slot]) dup = true;
            else seen[slot] = true;
        }
        uint32_t final_uc = 0, bmp0 = 0, bmp1 = 0, bmp2 = 0, bmp3 = 0;
        std::memcpy(&final_uc, h.fastmem + pool_va + 12, 4);
        std::memcpy(&bmp0, h.fastmem + pool_va + 16, 4);
        std::memcpy(&bmp1, h.fastmem + pool_va + 20, 4);
        std::memcpy(&bmp2, h.fastmem + pool_va + 24, 4);
        std::memcpy(&bmp3, h.fastmem + pool_va + 28, 4);
        h.Expect("lse_bmp_no_dup", dup ? 1ull : 0ull, 0ull, 0x33010651u);
        h.Expect("lse_bmp_used_count", final_uc, 129ull, 0x88edfd8bu);
        h.Expect("lse_bmp_word0", bmp0, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word1", bmp1, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word2", bmp2, 0xFFFFFFFFull, 0x88e3fd02u);
        h.Expect("lse_bmp_word3", bmp3, 0xFFFFFFFFull, 0x88e3fd02u);
    }

    // 41. SsboReadWatcher + A64Jit read-watch bloom + cold-stub ABI preservation test
    {
        auto watcher = std::make_unique<mariachii::gpu::SsboReadWatcher>();
        A64Jit rw_jit;
        rw_jit.SetReadWatch(watcher->Table(), &mariachii::gpu::SsboReadWatcher::OnGuestReadTrampoline,
                            watcher.get());
        if (!rw_jit.Init(h.fastmem, 4u << 20)) {
            h.Fail("rw_jit_init", 0, 1, 0);
        } else {
            const uint64_t ssbo_cpu = kGuestBase + 0x00402000ull; // inside same 16 KiB page as sibling
            const uint64_t ssbo_gva = 0x1200402000ull;
            const uint64_t sib_cpu  = kGuestBase + 0x00400100ull; // sibling on same 16 KiB page, different 1 KiB block
            const uint64_t adj_cpu  = kGuestBase + 0x00402100ull; // sibling in SAME 1 KiB block, outside [ssbo_cpu, +64)
            const uint64_t ldp_cpu  = kGuestBase + 0x00406000ull;
            const uint64_t ldp_gva  = 0x1200406000ull;
            const uint64_t val_ssbo = 0xCAFEBABE12345678ull;
            const uint64_t val_sib  = 0x1122334455667788ull;
            const uint64_t val_adj  = 0x99AABBCCDDEEFF00ull;
            std::memcpy(h.fastmem + ssbo_cpu, &val_ssbo, 8);
            std::memcpy(h.fastmem + sib_cpu, &val_sib, 8);
            std::memcpy(h.fastmem + adj_cpu, &val_adj, 8);
            std::memcpy(h.fastmem + ldp_cpu + 8, &val_ssbo, 8);

            const uint64_t pf_cpu   = kGuestBase + 0x0040A000ull;
            const uint64_t pf_gva   = 0x120040A000ull;
            const uint64_t ar_cpu   = kGuestBase + 0x0040E000ull;
            const uint64_t ar_gva   = 0x120040E000ull;
            std::memcpy(h.fastmem + pf_cpu, &val_ssbo, 8);
            std::memcpy(h.fastmem + ar_cpu, &val_ssbo, 8);

            const mariachii::gpu::SsboReadWatcher::WatchedRange ranges[4] = {
                {ssbo_cpu, ssbo_cpu + 64ull, ssbo_gva, 0u, 100u, 0u, 0u}, // age == 0 -> SameFrame
                {ldp_cpu, ldp_cpu + 64ull, ldp_gva, 1u, 100u, 0u, 0u},    // age == 0 -> SameFrame
                {pf_cpu, pf_cpu + 64ull, pf_gva, 2u, 99u, 0u, 0u},        // age == 1 -> PrevFrame
                {ar_cpu, ar_cpu + 64ull, ar_gva, 3u, 98u, 0u, 0u},        // age == 2 -> AsyncRing
            };
            watcher->Publish(ranges, 4u, false, 100u);

            // Code: ldr x1, [x0]; svc #0 (unsigned offset, rn=x0)
            const uint64_t pc_ldr = kGuestBase + 0x62000ull;
            const uint32_t prog_ldr[2] = {0xF9400001u, kEnd};
            std::memcpy(h.fastmem + pc_ldr, prog_ldr, sizeof(prog_ldr));

            // Code: str x1, [x0]; svc #0 (store into SSBO range must NOT trigger read watch)
            const uint64_t pc_str = kGuestBase + 0x62100ull;
            const uint32_t prog_str[2] = {0xF9000001u, kEnd};
            std::memcpy(h.fastmem + pc_str, prog_str, sizeof(prog_str));

            // Code: ldp x2, x3, [x0]; svc #0 (verify LDP catches hit and preserves regs)
            const uint64_t pc_ldp = kGuestBase + 0x62200ull;
            const uint32_t prog_ldp[2] = {0xA9400C02u, kEnd};
            std::memcpy(h.fastmem + pc_ldp, prog_ldp, sizeof(prog_ldp));

            CpuState st{};
            // 1. Sibling LDR on same 16 KiB page -> NOT observed
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = sib_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_sib_val", st.x[1], val_sib, 0xF9400001u);
            h.Expect("rw_sib_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 2. Sibling LDR in SAME 1 KiB bloom block (cold stub runs!) but outside byte range -> NOT observed, regs intact!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = adj_cpu; st.x[2] = 0xDEADBEEFull; st.x[8] = 0x13579BDFull; st.x[19] = 0x2468ACE0ull;
            st.v[0][0] = 0x0102030405060708ull; st.v[0][1] = 0x090A0B0C0D0E0F10ull;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_adj_val", st.x[1], val_adj, 0xF9400001u);
            h.Expect("rw_adj_x2", st.x[2], 0xDEADBEEFull, 0xF9400001u);
            h.Expect("rw_adj_x8", st.x[8], 0x13579BDFull, 0xF9400001u);
            h.Expect("rw_adj_x19", st.x[19], 0x2468ACE0ull, 0xF9400001u);
            h.Expect("rw_adj_v0lo", st.v[0][0], 0x0102030405060708ull, 0xF9400001u);
            h.Expect("rw_adj_v0hi", st.v[0][1], 0x090A0B0C0D0E0F10ull, 0xF9400001u);
            h.Expect("rw_adj_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 3. STR inside SSBO byte range -> NOT observed (write is not a CPU read)
            rw_jit.InitState(st, 0, pc_str, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu; st.x[1] = val_ssbo;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_str_unobs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 0ull, 0xF9000001u);

            // 4. Direct LDR inside age==0 SSBO -> kTierSameFrame IMMEDIATELY observed!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ldr_val", st.x[1], val_ssbo, 0xF9400001u);
            h.Expect("rw_ldr_obs", watcher->IsObserved(ssbo_gva, ssbo_cpu) ? 1ull : 0ull, 1ull, 0xF9400001u);
            h.Expect("rw_ldr_recent_150", watcher->IsSameFrameRecent(ssbo_gva, 150u, 60u) ? 1ull : 0ull, 1ull, 0xF9400001u);
            h.Expect("rw_ldr_expired_200", watcher->IsSameFrameRecent(ssbo_gva, 200u, 60u) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_ldp_still_unobs", watcher->IsObserved(ldp_gva, ldp_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);

            // 5. LDP inside second age==0 SSBO -> kTierSameFrame IMMEDIATELY observed!
            rw_jit.InitState(st, 0, pc_ldp, kGuestBase + (8u << 20));
            st.x[0] = ldp_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ldp_x3", st.x[3], val_ssbo, 0xA9400C02u);
            h.Expect("rw_ldp_obs", watcher->IsObserved(ldp_gva, ldp_cpu) ? 1ull : 0ull, 1ull, 0xA9400C02u);

            // 5b. Odd-depth BL call into LDR inside watched SSBO -> dynamic RSP alignment & X1(RBP) preserved!
            const uint64_t pc_bl_caller = kGuestBase + 0x62300ull;
            const uint64_t pc_bl_callee = kGuestBase + 0x62310ull; // +16 bytes = +4 insns
            const uint32_t prog_caller[2] = {0x94000004u, kEnd};   // bl +16; svc #0
            const uint32_t prog_callee[2] = {0xF9400001u, 0xD65F03C0u}; // ldr x1, [x0]; ret
            std::memcpy(h.fastmem + pc_bl_caller, prog_caller, sizeof(prog_caller));
            std::memcpy(h.fastmem + pc_bl_callee, prog_callee, sizeof(prog_callee));
            rw_jit.InitState(st, 0, pc_bl_caller, kGuestBase + (8u << 20));
            st.x[0] = ssbo_cpu; st.x[1] = 0x1122334455667788ull;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_bl_odd_val", st.x[1], val_ssbo, 0x94000004u);

            // 6. LDR inside age==1 (2-frame ping-pong) -> kTierPrevFrame ONLY, NOT kTierSameFrame!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = pf_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_pf_not_sf", watcher->IsObserved(pf_gva, pf_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_pf_tier", watcher->GetObservedTier(pf_gva),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierPrevFrame), 0xF9400001u);

            // 7. LDR inside age==2 (4-frame async ring) -> kTierAsyncRing ONLY, NOT kTierSameFrame!
            rw_jit.InitState(st, 0, pc_ldr, kGuestBase + (8u << 20));
            st.x[0] = ar_cpu;
            rw_jit.RunUntilHalt(st);
            h.Expect("rw_ar_not_sf", watcher->IsObserved(ar_gva, ar_cpu) ? 1ull : 0ull, 0ull, 0xF9400001u);
            h.Expect("rw_ar_tier", watcher->GetObservedTier(ar_gva),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierAsyncRing), 0xF9400001u);

            // 8. Capacity stress test: 2,500 distinct buffers must not overflow kObservedSlots (16384)
            std::vector<mariachii::gpu::SsboReadWatcher::WatchedRange> bulk;
            bulk.reserve(2500u);
            for (uint32_t bi = 0u; bi < 2500u; ++bi) {
                const uint64_t bc = kGuestBase + 0x01000000ull + static_cast<uint64_t>(bi) * 64ull;
                bulk.push_back({bc, bc + 64ull, 0x1300000000ull + static_cast<uint64_t>(bi) * 64ull, bi, 200u, 0u, 0u});
            }
            watcher->Publish(bulk.data(), bulk.size(), false, 202u);
            for (uint32_t bi = 0u; bi < 2500u; ++bi) {
                watcher->OnGuestRead(bulk[bi].cpu_lo);
            }
            h.Expect("rw_bulk_no_ovf", watcher->Overflowed() ? 1ull : 0ull, 0ull, 0u);
            h.Expect("rw_bulk_tier", watcher->GetObservedTier(bulk[2499].guest_va),
                     static_cast<uint64_t>(mariachii::gpu::SsboReadWatcher::kTierAsyncRing), 0u);
            h.Expect("rw_bulk_unobs_ok", watcher->GetObservedTier(0x1399999900ull), 0ull, 0u);
            rw_jit.Shutdown();
        }
    }
    // Exhaustive differential tests for Pkg C inlined AdvSIMD/NEON opcodes
    // (ByElem MUL/MLA/MLS & widening, ShiftImm B/USRA/SSRA/URSHR/SRSHR,
    //  3SameInt URHADD/UQADD/SQADD/UQSUB/SQSUB/UABD/SABD/UABA/SABA,
    //  TBL1/TBL2 with out-of-range indices, and 2RegMiscInt ABS/NEG).
    {
        auto exec_neon = [&](uint32_t insn, const CpuState& init, CpuState& out) {
            static uint64_t s_slot = 0u;
            const uint64_t pc = kGuestBase + 0x70000ull + ((s_slot++ & 0xFFFu) * 16ull);
            const uint32_t prog[2] = {insn, kEnd};
            std::memcpy(h.fastmem + pc, prog, sizeof(prog));
            h.jit.InitState(out, 0, pc, kGuestBase + (8u << 20));
            std::memcpy(out.v, init.v, sizeof(out.v));
            h.jit.RunUntilHalt(out);
        };
        auto check_v = [&](const char* name, uint32_t insn, uint32_t rd,
                           const uint8_t exp[16], const CpuState& got) {
            uint64_t elo = 0, ehi = 0;
            std::memcpy(&elo, exp, 8);
            std::memcpy(&ehi, exp + 8, 8);
            h.Expect(name, got.v[rd][0], elo, insn);
            h.Expect(name, got.v[rd][1], ehi, insn);
        };
        uint64_t rng = 0xD00DFEEDCAFEBABEull;
        auto next_u64 = [&]() -> uint64_t {
            rng ^= rng >> 12;
            rng ^= rng << 25;
            rng ^= rng >> 27;
            return rng * 2685821657736338717ull;
        };
        auto fill_edges = [&](CpuState& st) {
            static constexpr uint8_t kBEdges[16] = {
                0x00, 0x01, 0x7E, 0x7F, 0x80, 0x81, 0xFE, 0xFF,
                0x40, 0xC0, 0x3F, 0xBF, 0x55, 0xAA, 0x10, 0x20};
            static constexpr uint16_t kHEdges[8] = {
                0x0000, 0x0001, 0x7FFF, 0x8000, 0x8001, 0xFFFF, 0x4000, 0xC000};
            static constexpr uint32_t kSEdges[4] = {
                0x00000000u, 0x7FFFFFFFu, 0x80000000u, 0xFFFFFFFFu};
            std::memcpy(&st.v[0], kBEdges, 16);
            std::memcpy(&st.v[1], kHEdges, 16);
            std::memcpy(&st.v[2], kSEdges, 16);
            for (int r = 3; r < 16; ++r) {
                st.v[r][0] = next_u64();
                st.v[r][1] = next_u64();
            }
        };

        auto enc_by_elem = [](bool q, bool u, uint32_t sz, uint32_t rm, uint32_t opc, uint32_t idx, uint32_t rn, uint32_t rd) {
            uint32_t H = 0, L = 0, M = 0, rml = rm & 0xFu;
            if (sz == 1u) { H = (idx >> 2) & 1u; L = (idx >> 1) & 1u; M = idx & 1u; }
            else { H = (idx >> 1) & 1u; L = idx & 1u; M = (rm >> 4) & 1u; }
            return 0x0F000000u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) | (sz << 22) |
                   (L << 21) | (M << 20) | (rml << 16) | (opc << 12) | (H << 11) | (rn << 5) | rd;
        };
        auto enc_shift_imm = [](bool q, bool u, uint32_t immh, uint32_t immb, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0F000400u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (immh << 19) | (immb << 16) | (opc << 11) | (rn << 5) | rd;
        };
        auto enc_3same = [](bool q, bool u, uint32_t sz, uint32_t rm, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200400u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (sz << 22) | (rm << 16) | (opc << 11) | (rn << 5) | rd;
        };
        auto enc_tbl = [](bool q, uint32_t rm, uint32_t len_m1, uint32_t rn, uint32_t rd) {
            return 0x0E000000u | (q ? (1u << 30) : 0u) | (rm << 16) | (len_m1 << 13) | (rn << 5) | rd;
        };
        auto enc_misc2 = [](bool q, bool u, uint32_t sz, uint32_t opc, uint32_t rn, uint32_t rd) {
            return 0x0E200800u | (q ? (1u << 30) : 0u) | (u ? (1u << 29) : 0u) |
                   (sz << 22) | (opc << 12) | (rn << 5) | rd;
        };

        CpuState st{}, got{};
        fill_edges(st);

        // 1. ByElem integer MUL / MLA / MLS + widening SMULL/UMULL/SMLAL/UMLAL/SMLSL/UMLSL
        for (int trial = 0; trial < 4; ++trial) {
            if (trial > 0) {
                for (int r = 0; r < 16; ++r) { st.v[r][0] = next_u64(); st.v[r][1] = next_u64(); }
            }
            for (bool q : {false, true}) {
                const uint32_t rn = 1u, rm = (trial == 0 ? 1u : 3u), rd = (trial == 3 ? 1u : 4u);
                for (uint32_t opc : {0x8u, 0x0u, 0x4u}) {
                    for (uint32_t idx : {0u, 3u, 4u, 7u}) {
                        const uint32_t insn = enc_by_elem(q, false, 1u, rm, opc, idx, rn, rd);
                        exec_neon(insn, st, got);
                        uint16_t a[8], b[8], d[8], r[8]{};
                        std::memcpy(a, &st.v[rn], 16); std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                        const int n = q ? 8 : 4;
                        for (int i = 0; i < n; ++i) {
                            const uint16_t p = static_cast<uint16_t>(a[i] * b[idx]);
                            r[i] = (opc == 0x8u) ? p : (opc == 0x0u ? static_cast<uint16_t>(d[i] + p) : static_cast<uint16_t>(d[i] - p));
                        }
                        uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                        check_v("byelem_h", insn, rd, exp, got);
                    }
                    for (uint32_t idx : {0u, 1u, 2u, 3u}) {
                        const uint32_t rm32 = 2u;
                        const uint32_t insn = enc_by_elem(q, false, 2u, rm32, opc, idx, 2u, rd);
                        exec_neon(insn, st, got);
                        uint32_t a[4], b[4], d[4], r[4]{};
                        std::memcpy(a, &st.v[2], 16); std::memcpy(b, &st.v[rm32], 16); std::memcpy(d, &st.v[rd], 16);
                        const int n = q ? 4 : 2;
                        for (int i = 0; i < n; ++i) {
                            const uint32_t p = a[i] * b[idx];
                            r[i] = (opc == 0x8u) ? p : (opc == 0x0u ? (d[i] + p) : (d[i] - p));
                        }
                        uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                        check_v("byelem_s", insn, rd, exp, got);
                    }
                }
                for (bool u : {false, true}) {
                    for (uint32_t opc : {0xAu, 0x2u, 0x6u}) {
                        for (uint32_t idx : {0u, 3u, 5u, 7u}) {
                            const uint32_t insn = enc_by_elem(q, u, 1u, rm, opc, idx, rn, rd);
                            exec_neon(insn, st, got);
                            uint16_t a[4], b[8]; uint32_t d[4], r[4]{};
                            std::memcpy(a, reinterpret_cast<const uint8_t*>(&st.v[rn]) + (q ? 8 : 0), 8);
                            std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                            for (int i = 0; i < 4; ++i) {
                                const uint32_t p = u ? (uint32_t(a[i]) * uint32_t(b[idx]))
                                                     : uint32_t(int32_t(int16_t(a[i])) * int32_t(int16_t(b[idx])));
                                r[i] = (opc == 0xAu) ? p : (opc == 0x2u ? (d[i] + p) : (d[i] - p));
                            }
                            uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                            check_v("byelem_widen_hs", insn, rd, exp, got);
                        }
                        for (uint32_t idx : {0u, 1u, 2u, 3u}) {
                            const uint32_t insn = enc_by_elem(q, u, 2u, 2u, opc, idx, 2u, rd);
                            exec_neon(insn, st, got);
                            uint32_t a[2], b[4]; uint64_t d[2], r[2]{};
                            std::memcpy(a, reinterpret_cast<const uint8_t*>(&st.v[2]) + (q ? 8 : 0), 8);
                            std::memcpy(b, &st.v[2], 16); std::memcpy(d, &st.v[rd], 16);
                            for (int i = 0; i < 2; ++i) {
                                const uint64_t p = u ? (uint64_t(a[i]) * uint64_t(b[idx]))
                                                     : uint64_t(int64_t(int32_t(a[i])) * int64_t(int32_t(b[idx])));
                                r[i] = (opc == 0xAu) ? p : (opc == 0x2u ? (d[i] + p) : (d[i] - p));
                            }
                            uint8_t exp[16]{}; std::memcpy(exp, r, 16);
                            check_v("byelem_widen_sd", insn, rd, exp, got);
                        }
                    }
                }
            }
        }

        // 2. ShiftImm: 8-bit SHL/USHR, USRA/SSRA (B/H/S), URSHR/SRSHR (B/H/S) across full shift range
        fill_edges(st);
        for (bool q : {false, true}) {
            const uint32_t rd = 5u;
            for (uint32_t sh = 0u; sh <= 7u; ++sh) { // 8-bit SHL
                const uint32_t insn = enc_shift_imm(q, false, 1u, sh, 0x0Au, 0u, rd);
                exec_neon(insn, st, got);
                uint8_t a[16], exp[16]{}; std::memcpy(a, &st.v[0], 16);
                for (int i = 0; i < (q ? 16 : 8); ++i) exp[i] = static_cast<uint8_t>(a[i] << sh);
                check_v("shl_b", insn, rd, exp, got);
            }
            for (int esz : {1, 2, 4}) {
                const int bits = esz * 8;
                const uint32_t rn = (esz == 1) ? 0u : (esz == 2 ? 1u : 2u);
                const uint32_t rsh_list[5] = {1u, 2u, static_cast<uint32_t>(bits / 2),
                                              static_cast<uint32_t>(bits - 1), static_cast<uint32_t>(bits)};
                for (uint32_t rsh : rsh_list) {
                    const uint32_t immhb = static_cast<uint32_t>(bits * 2) - rsh;
                    const uint32_t immh = immhb >> 3, immb = immhb & 7u;
                    for (uint32_t opc : {0x00u, 0x02u, 0x04u}) {
                        for (bool u : {false, true}) {
                            if (opc == 0x00u && (!u || esz != 1)) continue;
                            const uint32_t insn = enc_shift_imm(q, u, immh, immb, opc, rn, rd);
                            exec_neon(insn, st, got);
                            uint8_t a[16], d[16], exp[16]{};
                            std::memcpy(a, &st.v[rn], 16); std::memcpy(d, &st.v[rd], 16);
                            const int n = (q ? 16 : 8) / esz;
                            for (int i = 0; i < n; ++i) {
                                uint64_t uv = 0, dv = 0;
                                std::memcpy(&uv, a + i * esz, static_cast<size_t>(esz));
                                std::memcpy(&dv, d + i * esz, static_cast<size_t>(esz));
                                const int64_t sv = static_cast<int64_t>(uv << (64 - bits)) >> (64 - bits);
                                uint64_t res = 0;
                                if (opc == 0x00u) res = uv >> rsh;
                                else if (opc == 0x02u) res = dv + (u ? (uv >> rsh) : static_cast<uint64_t>(sv >> rsh));
                                else {
                                    const unsigned __int128 rnd = static_cast<unsigned __int128>(1) << (rsh - 1u);
                                    res = u ? static_cast<uint64_t>((static_cast<unsigned __int128>(uv) + rnd) >> rsh)
                                            : static_cast<uint64_t>((static_cast<__int128>(sv) + static_cast<__int128>(rnd)) >> rsh);
                                }
                                std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                            }
                            check_v("shift_imm", insn, rd, exp, got);
                        }
                    }
                }
            }
        }

        // 3. 3SameInt: URHADD, UQADD/SQADD/UQSUB/SQSUB, UABD/SABD/UABA/SABA
        for (bool q : {false, true}) {
            const uint32_t rd = 6u;
            for (int sz = 0; sz <= 2; ++sz) {
                const uint32_t rn = static_cast<uint32_t>(sz);
                const uint32_t rm = 3u;
                const int esz = 1 << sz, bits = esz * 8;
                const int n = (q ? 16 : 8) / esz;
                const uint64_t umax = (1ull << bits) - 1ull;
                const __int128 smin = -(static_cast<__int128>(1) << (bits - 1));
                const __int128 smax = (static_cast<__int128>(1) << (bits - 1)) - 1;
                const uint32_t opcs[] = {0x02u, 0x01u, 0x05u, 0x0Eu, 0x0Fu};
                for (uint32_t opc : opcs) {
                    for (bool u : {false, true}) {
                        if (opc == 0x02u && (!u || sz == 2)) continue;
                        if ((opc == 0x01u || opc == 0x05u) && sz == 2) continue;
                        const uint32_t insn = enc_3same(q, u, static_cast<uint32_t>(sz), rm, opc, rn, rd);
                        exec_neon(insn, st, got);
                        uint8_t a[16], b[16], d[16], exp[16]{};
                        std::memcpy(a, &st.v[rn], 16); std::memcpy(b, &st.v[rm], 16); std::memcpy(d, &st.v[rd], 16);
                        for (int i = 0; i < n; ++i) {
                            uint64_t ua = 0, ub = 0, ud = 0;
                            std::memcpy(&ua, a + i * esz, static_cast<size_t>(esz));
                            std::memcpy(&ub, b + i * esz, static_cast<size_t>(esz));
                            std::memcpy(&ud, d + i * esz, static_cast<size_t>(esz));
                            const int64_t sa = static_cast<int64_t>(ua << (64 - bits)) >> (64 - bits);
                            const int64_t sb = static_cast<int64_t>(ub << (64 - bits)) >> (64 - bits);
                            uint64_t res = 0;
                            if (opc == 0x02u) res = (ua + ub + 1ull) >> 1;
                            else if (opc == 0x01u) {
                                if (u) res = std::min<uint64_t>(ua + ub, umax);
                                else { __int128 s = __int128(sa) + sb; res = static_cast<uint64_t>(std::clamp(s, smin, smax)); }
                            } else if (opc == 0x05u) {
                                if (u) res = (ua > ub) ? (ua - ub) : 0ull;
                                else { __int128 s = __int128(sa) - sb; res = static_cast<uint64_t>(std::clamp(s, smin, smax)); }
                            } else {
                                const uint64_t ad = u ? (ua >= ub ? ua - ub : ub - ua)
                                                      : static_cast<uint64_t>((__int128(sa) - sb) < 0 ? -( __int128(sa) - sb) : (__int128(sa) - sb));
                                res = (opc == 0x0Fu) ? (ud + ad) : ad;
                            }
                            std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                        }
                        check_v("3same_int", insn, rd, exp, got);
                    }
                }
            }
        }

        // 4. TBL1 & TBL2 with in-range and out-of-range indices (0..255)
        for (int sweep = 0; sweep < 16; ++sweep) {
            uint8_t idx_bytes[16]{};
            for (int i = 0; i < 16; ++i) idx_bytes[i] = static_cast<uint8_t>((sweep * 16 + i) & 0xFFu);
            std::memcpy(&st.v[7], idx_bytes, 16);
            uint8_t tbl[32]{};
            std::memcpy(tbl, &st.v[8], 16);
            std::memcpy(tbl + 16, &st.v[9], 16);
            for (bool q : {false, true}) {
                for (uint32_t len_m1 : {0u, 1u}) {
                    const uint32_t insn = enc_tbl(q, 7u, len_m1, 8u, 10u);
                    exec_neon(insn, st, got);
                    uint8_t exp[16]{};
                    const uint32_t tlen = (len_m1 + 1u) * 16u;
                    for (int i = 0; i < (q ? 16 : 8); ++i) {
                        exp[i] = (idx_bytes[i] < tlen) ? tbl[idx_bytes[i]] : 0u;
                    }
                    check_v("tbl12", insn, 10u, exp, got);
                }
            }
        }

        // 5. 2RegMiscInt ABS / NEG (B/H/S) including INT_MIN wrap semantics
        for (bool q : {false, true}) {
            for (int sz = 0; sz <= 2; ++sz) {
                const uint32_t rn = static_cast<uint32_t>(sz);
                const int esz = 1 << sz, bits = esz * 8;
                const int n = (q ? 16 : 8) / esz;
                for (bool u : {false, true}) {
                    const uint32_t insn = enc_misc2(q, u, static_cast<uint32_t>(sz), 0x0Bu, rn, 11u);
                    exec_neon(insn, st, got);
                    uint8_t a[16], exp[16]{};
                    std::memcpy(a, &st.v[rn], 16);
                    for (int i = 0; i < n; ++i) {
                        uint64_t uv = 0;
                        std::memcpy(&uv, a + i * esz, static_cast<size_t>(esz));
                        const int64_t sv = static_cast<int64_t>(uv << (64 - bits)) >> (64 - bits);
                        const uint64_t res = u ? static_cast<uint64_t>(-sv)
                                               : static_cast<uint64_t>(sv < 0 ? -sv : sv);
                        std::memcpy(exp + i * esz, &res, static_cast<size_t>(esz));
                    }
                    check_v("abs_neg", insn, 11u, exp, got);
                }
            }
        }
    }
    std::printf("  a64_jit: %u checks, %u failures\n", h.checks, h.failures);
    return h.failures;
}
