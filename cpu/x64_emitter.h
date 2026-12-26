// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mariachii::cpu {

enum Reg : uint8_t {
    RAX = 0, RCX = 1, RDX = 2, RBX = 3,
    RSP = 4, RBP = 5, RSI = 6, RDI = 7,
    R8  = 8, R9  = 9, R10 = 10, R11 = 11,
    R12 = 12, R13 = 13, R14 = 14, R15 = 15,
};

enum Xmm : uint8_t {
    XMM0 = 0, XMM1 = 1, XMM2 = 2, XMM3 = 3,
    XMM4 = 4, XMM5 = 5, XMM6 = 6, XMM7 = 7,
    XMM8 = 8, XMM9 = 9, XMM10 = 10, XMM11 = 11,
    XMM12 = 12, XMM13 = 13, XMM14 = 14, XMM15 = 15,
};

// x86_64 condition codes (low 4 bits of Jcc / CMOVcc / SETcc opcodes)
enum Cc : uint8_t {
    CC_O  = 0x0, CC_NO = 0x1,
    CC_B  = 0x2, CC_AE = 0x3, // unsigned < / >= (C=0 / C=1 after CMP; note A64 C is inverted on SUB!)
    CC_E  = 0x4, CC_NE = 0x5,
    CC_BE = 0x6, CC_A  = 0x7,
    CC_S  = 0x8, CC_NS = 0x9,
    CC_P  = 0xA, CC_NP = 0xB,
    CC_L  = 0xC, CC_GE = 0xD,
    CC_LE = 0xE, CC_G  = 0xF,
};

class X64Emitter {
public:
    X64Emitter(uint8_t* rw_start, size_t capacity)
        : start_(rw_start), cur_(rw_start), end_(rw_start + capacity) {}

    size_t Size() const { return static_cast<size_t>(cur_ - start_); }
    uint8_t* Cursor() const { return cur_; }
    bool Overflowed() const { return overflow_; }

    // Write through the state file, but retain available copies within a
    // straight-line block. Only explicitly modelled instructions advance
    // copy_end_. Raw bytes, helper calls and control transfers kill all copies.
    void RememberGpr(uint32_t slot, Reg src) {
        if (copy_end_ != cur_) std::memset(copy_tags_, 0, sizeof(copy_tags_));
        copy_end_ = cur_;
        copy_regs_[slot] = src;
        copy_tags_[src] = static_cast<uint8_t>(slot + 1u);
    }
    void StoreGpr(uint32_t slot, Reg src, int32_t displacement) {
        const bool live = copy_end_ == cur_;
        Store64(R14, displacement, src);
        if (live) copy_end_ = cur_;
        RememberGpr(slot, src);
    }
    bool ForwardGpr(uint32_t slot, Reg dst, bool is64) {
        if (copy_end_ != cur_) return false;
        const Reg src = copy_regs_[slot];
        if (copy_tags_[src] != slot + 1u) return false;
        Mov(dst, src, is64);
        return true;
    }
    void ForgetGpr() { copy_end_ = nullptr; }

    void Emit8(uint8_t v) {
        if (cur_ < end_) {
            *cur_++ = v;
        } else {
            overflow_ = true;
        }
    }
    void Emit16(uint16_t v) { EmitBytes(&v, 2); }
    void Emit32(uint32_t v) { EmitBytes(&v, 4); }
    void Emit64(uint64_t v) { EmitBytes(&v, 8); }

    // --- Basic ALU & Moves ---
    void MovImm64(Reg dst, uint64_t imm);
    void MovImm32(Reg dst, uint32_t imm);
    void Mov(Reg dst, Reg src, bool is64 = true);

    void Add(Reg dst, Reg src, bool is64 = true);
    void Adc(Reg dst, Reg src, bool is64 = true);
    void Sbb(Reg dst, Reg src, bool is64 = true);
    void Sub(Reg dst, Reg src, bool is64 = true);
    void And(Reg dst, Reg src, bool is64 = true);
    void Or(Reg dst, Reg src, bool is64 = true);
    void Xor(Reg dst, Reg src, bool is64 = true);
    void Cmp(Reg lhs, Reg rhs, bool is64 = true);
    void Test(Reg lhs, Reg rhs, bool is64 = true);

    void AddImm32(Reg dst, int32_t imm, bool is64 = true);
    void SubImm32(Reg dst, int32_t imm, bool is64 = true);
    void AndImm32(Reg dst, int32_t imm, bool is64 = true);
    void OrImm32(Reg dst, int32_t imm, bool is64 = true);
    void XorImm32(Reg dst, int32_t imm, bool is64 = true);
    void CmpImm32(Reg dst, int32_t imm, bool is64 = true);
    void TestImm32(Reg dst, int32_t imm, bool is64 = true);
    void TestMem8Imm(Reg base, int32_t disp, uint8_t mask);
    void BitTest32(Reg bits, Reg index);
    void Lahf() { Emit8(0x9F); }
    void Sahf() { Emit8(0x9E); }
    void Cmc() { Emit8(0xF5); }
    void AddAlImm8(uint8_t x) { Emit8(0x04); Emit8(x); }

    void Neg(Reg dst, bool is64 = true);
    void Not(Reg dst, bool is64 = true);
    void Imul(Reg dst, Reg src, bool is64 = true);
    void ImulImm32(Reg dst, Reg src, uint32_t imm);
    void MulRax(Reg src, bool is64 = true);  // RDX:RAX = RAX * src (unsigned)
    void ImulRax(Reg src, bool is64 = true); // RDX:RAX = RAX * src (signed)
    void DivRax(Reg src, bool is64 = true);  // RAX = RDX:RAX / src (unsigned)
    void IdivRax(Reg src, bool is64 = true); // RAX = RDX:RAX / src (signed)
    void Cqo();
    void Cdq();

    void ShlImm(Reg dst, uint8_t shift, bool is64 = true);
    void ShrImm(Reg dst, uint8_t shift, bool is64 = true);
    void SarImm(Reg dst, uint8_t shift, bool is64 = true);
    void RorImm(Reg dst, uint8_t shift, bool is64 = true);
    void ShlCl(Reg dst, bool is64 = true);
    void ShrCl(Reg dst, bool is64 = true);
    void SarCl(Reg dst, bool is64 = true);
    void RorCl(Reg dst, bool is64 = true);

    void Movsx32To64(Reg dst, Reg src);
    void Movsx16To64(Reg dst, Reg src);
    void Movsx8To64(Reg dst, Reg src);
    void Movzx16To32(Reg dst, Reg src);
    void Movzx8To32(Reg dst, Reg src);

    void Setcc(Cc cc, Reg dst_low8);
    void Cmovcc(Cc cc, Reg dst, Reg src, bool is64 = true);

    // --- Memory: [base + disp32] (R14 uses biased CpuState offsets) ---
    void Load64(Reg dst, Reg base, int32_t disp);
    void CmpMem64(Reg lhs, Reg base, int32_t disp);
    void Load32(Reg dst, Reg base, int32_t disp);
    void Store64(Reg base, int32_t disp, Reg src);
    void Store32(Reg base, int32_t disp, Reg src);
    void StoreImm32(Reg base, int32_t disp, uint32_t imm);
    void StoreImm8(Reg base, int32_t disp, uint8_t imm);
    void CmpMem8Imm(Reg base, int32_t disp, uint8_t imm);
    void OrMemImm32(Reg base, int32_t disp, uint32_t imm);
    void OrMemReg32(Reg base, int32_t disp, Reg src);
    void AddMemImm32(Reg base, int32_t disp, int32_t imm, bool is64 = true);
    void SubMemImm32(Reg base, int32_t disp, int32_t imm, bool is64 = true);
    void Lea(Reg dst, Reg base, int32_t disp, bool is64 = true);
    void LeaIndexedScale(Reg dst, Reg base, Reg idx, uint8_t scale_pow2, int32_t disp = 0, bool is64 = true);
    void CmpRipRelImm8(int32_t rel32, uint8_t imm8);
    void TestRipRelImm8(int32_t rel32, uint8_t imm8);

    // --- Memory: [base + idx + disp32] (for fastmem [R15 + addr]) ---
    void LoadIndexed64(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed32(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed16Zx(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed8Zx(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed32Sx64(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed16Sx64(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void LoadIndexed8Sx64(Reg dst, Reg base, Reg idx, int32_t disp = 0);
    void Bswap(Reg dst, bool is64 = true);
    void Lzcnt(Reg dst, Reg src, bool is64 = true);
    void StoreIndexed64(Reg base, Reg idx, int32_t disp, Reg src);
    void StoreIndexed32(Reg base, Reg idx, int32_t disp, Reg src);
    void StoreIndexed16(Reg base, Reg idx, int32_t disp, Reg src);
    void StoreIndexed8(Reg base, Reg idx, int32_t disp, Reg src);
    void StoreImm8Indexed(Reg base, Reg idx, int32_t disp, uint8_t imm);
    void CmpMem8IndexedImm(Reg base, Reg idx, int32_t disp, uint8_t imm);

    // --- Atomic memory: LOCK CMPXCHG [base + idx], src (compares RAX) ---
    void LockCmpxchgIndexed(Reg base, Reg idx, Reg src, bool is64 = true);
    void LockCmpxchgIndexed16(Reg base, Reg idx, Reg src);
    void LockCmpxchgIndexed8(Reg base, Reg idx, Reg src);
    // lock cmpxchg16b [base+idx]: compares RDX:RAX, stores RCX:RBX on match (ZF=1), else loads RDX:RAX.
    void LockCmpxchg16bIndexed(Reg base, Reg idx);

    // --- Stack & Control Flow ---
    void Push(Reg r);
    void Pop(Reg r);
    void Ret();
    void RetImm16(uint16_t imm);
    void JmpReg(Reg r);
    void CallReg(Reg r);
    size_t CallRel32Placeholder();
    void CallRel32Imm(int32_t rel);
    // The paired dirty tracker is a private leaf with a fixed ABI. A
    // general call (including a C helper) still ends all forwarding.
    void CallDirtyTracker(int32_t rel) {
        const bool live = copy_end_ == cur_;
        CallRel32Imm(rel);
        if (live) {
            copy_tags_[R8] = copy_tags_[R10] = 0;
            copy_end_ = cur_;
        }
    }

    // Returns offset of the 4-byte rel32 patch site
    size_t JmpRel32Placeholder();
    size_t JccRel32Placeholder(Cc cc);
    size_t JccRel8Placeholder(Cc cc);
    size_t JmpRel8Placeholder();
    void PatchRel32(size_t patch_offset, size_t target_offset);
    void PatchRel8(size_t patch_offset, size_t target_offset);
    void JmpRel32To(size_t target_offset);
    void JmpRel32Imm(int32_t rel);

    // --- System / Hardware ---
    void Rdtsc();
    void Lfence() { Emit8(0x0F); Emit8(0xAE); Emit8(0xE8); }
    void Pause();
    void Mfence();
    void Nop();

    // --- SSE / NEON (128-bit & scalar FP) ---
    void MovdquLoad(Xmm dst, Reg base, int32_t disp);
    void MovdquStore(Reg base, int32_t disp, Xmm src);
    void MovdquLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp = 0);
    void MovdquStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src);
    void MovssLoad(Xmm dst, Reg base, int32_t disp);
    void MovsdLoad(Xmm dst, Reg base, int32_t disp);
    void MovssLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp = 0);
    void MovssStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src);
    void MovsdLoadIndexed(Xmm dst, Reg base, Reg idx, int32_t disp = 0);
    void MovsdStoreIndexed(Reg base, Reg idx, int32_t disp, Xmm src);
    void MovddupLoad(Xmm dst, Reg base, int32_t disp);
    void Movdqa(Xmm dst, Xmm src);
    void MovqXmm(Xmm dst, Xmm src);   // copies low 64 bits, zeroes upper 64 bits
    void MovssReg(Xmm dst, Xmm src);  // copies low 32 bits (preserves upper 96 bits)
    void MovsdReg(Xmm dst, Xmm src);  // copies low 64 bits (preserves upper 64 bits)
    void Xorps(Xmm dst, Xmm src);
    void Andps(Xmm dst, Xmm src);
    void Shufps(Xmm dst, Xmm src, uint8_t imm8);
    void Pshufd(Xmm dst, Xmm src, uint8_t imm8);
    void Pshuflw(Xmm dst, Xmm src, uint8_t imm8);
    void Pshufhw(Xmm dst, Xmm src, uint8_t imm8);
    void Psrldq(Xmm dst, uint8_t imm8);
    void Punpcklbw(Xmm dst, Xmm src);
    void Punpckhbw(Xmm dst, Xmm src);
    void Punpcklwd(Xmm dst, Xmm src);
    void Punpckhwd(Xmm dst, Xmm src);
    void Punpckldq(Xmm dst, Xmm src);
    void Punpckhdq(Xmm dst, Xmm src);
    void Punpcklqdq(Xmm dst, Xmm src);
    void Punpckhqdq(Xmm dst, Xmm src);
    void Packsswb(Xmm dst, Xmm src);
    void Packuswb(Xmm dst, Xmm src);
    void Packssdw(Xmm dst, Xmm src);
    void Packusdw(Xmm dst, Xmm src);
    void Pmovzxbw(Xmm dst, Xmm src);
    void Pmovzxwd(Xmm dst, Xmm src);
    void Pmovzxdq(Xmm dst, Xmm src);
    void Pmovsxbw(Xmm dst, Xmm src);
    void Pmovsxwd(Xmm dst, Xmm src);
    void Pmovsxdq(Xmm dst, Xmm src);
    void Crc32(Reg dst, Reg src, uint32_t size_bytes); // SSE4.2 hardware CRC32C (1, 2, 4, or 8 bytes)
    void Palignr(Xmm dst, Xmm src, uint8_t imm8);
    void Pshufb(Xmm dst, Xmm src);
    void Paddusb(Xmm dst, Xmm src);
    void Paddusw(Xmm dst, Xmm src);
    void Paddsb(Xmm dst, Xmm src);
    void Paddsw(Xmm dst, Xmm src);
    void Psubusb(Xmm dst, Xmm src);
    void Psubusw(Xmm dst, Xmm src);
    void Psubsb(Xmm dst, Xmm src);
    void Psubsw(Xmm dst, Xmm src);
    void Pavgb(Xmm dst, Xmm src);
    void Pavgw(Xmm dst, Xmm src);
    void Paddb(Xmm dst, Xmm src);
    void Paddw(Xmm dst, Xmm src);
    void Paddd(Xmm dst, Xmm src);
    void Paddq(Xmm dst, Xmm src);
    void Psubb(Xmm dst, Xmm src);
    void Psubw(Xmm dst, Xmm src);
    void Psubd(Xmm dst, Xmm src);
    void Psubq(Xmm dst, Xmm src);
    void Pcmpeqb(Xmm dst, Xmm src);
    void Pcmpeqw(Xmm dst, Xmm src);
    void Pcmpeqd(Xmm dst, Xmm src);
    void Pcmpeqq(Xmm dst, Xmm src);
    void Pcmpgtb(Xmm dst, Xmm src);
    void Pcmpgtw(Xmm dst, Xmm src);
    void Pcmpgtd(Xmm dst, Xmm src);
    void Pmullw(Xmm dst, Xmm src);
    void Pmulld(Xmm dst, Xmm src);
    void Pmuludq(Xmm dst, Xmm src);
    void Pmuldq(Xmm dst, Xmm src);
    void Pmaxsb(Xmm dst, Xmm src);
    void Pminsb(Xmm dst, Xmm src);
    void Pmaxub(Xmm dst, Xmm src);
    void Pminub(Xmm dst, Xmm src);
    void Pmaxsw(Xmm dst, Xmm src);
    void Pminsw(Xmm dst, Xmm src);
    void Pmaxuw(Xmm dst, Xmm src);
    void Pminuw(Xmm dst, Xmm src);
    void Pmaxsd(Xmm dst, Xmm src);
    void Pminsd(Xmm dst, Xmm src);
    void Pmaxud(Xmm dst, Xmm src);
    void Pminud(Xmm dst, Xmm src);
    void Por(Xmm dst, Xmm src);
    void Pand(Xmm dst, Xmm src);
    void Pandn(Xmm dst, Xmm src);
    void Pxor(Xmm dst, Xmm src);
    void Psllw(Xmm dst, uint8_t imm8);
    void Pslld(Xmm dst, uint8_t imm8);
    void Psllq(Xmm dst, uint8_t imm8);
    void Psrlw(Xmm dst, uint8_t imm8);
    void Psrld(Xmm dst, uint8_t imm8);
    void Psrlq(Xmm dst, uint8_t imm8);
    void Psraw(Xmm dst, uint8_t imm8);
    void Psrad(Xmm dst, uint8_t imm8);
    void Pabsb(Xmm dst, Xmm src);
    void Pabsw(Xmm dst, Xmm src);
    void Pabsd(Xmm dst, Xmm src);
    void Addps(Xmm dst, Xmm src);
    void Subps(Xmm dst, Xmm src);
    void Mulps(Xmm dst, Xmm src);
    void Divps(Xmm dst, Xmm src);
    void Minps(Xmm dst, Xmm src);
    void Maxps(Xmm dst, Xmm src);
    void Sqrtps(Xmm dst, Xmm src);
    void Haddps(Xmm dst, Xmm src);
    void Cmpps(Xmm dst, Xmm src, uint8_t imm8);
    void Cvtdq2ps(Xmm dst, Xmm src);
    void Cvttps2dq(Xmm dst, Xmm src);
    void Addpd(Xmm dst, Xmm src);
    void Subpd(Xmm dst, Xmm src);
    void Mulpd(Xmm dst, Xmm src);
    void Divpd(Xmm dst, Xmm src);
    void Sqrtpd(Xmm dst, Xmm src);
    void Addss(Xmm dst, Xmm src);
    void Subss(Xmm dst, Xmm src);
    void Mulss(Xmm dst, Xmm src);
    void Divss(Xmm dst, Xmm src);
    void Addsd(Xmm dst, Xmm src);
    void Subsd(Xmm dst, Xmm src);
    void Mulsd(Xmm dst, Xmm src);
    void Divsd(Xmm dst, Xmm src);
    void Sqrtss(Xmm dst, Xmm src);
    void Sqrtsd(Xmm dst, Xmm src);
    void Minss(Xmm dst, Xmm src);
    void Maxss(Xmm dst, Xmm src);
    void Minsd(Xmm dst, Xmm src);
    void Maxsd(Xmm dst, Xmm src);
    void Cvtss2sd(Xmm dst, Xmm src);
    void Cvtsd2ss(Xmm dst, Xmm src);
    void Roundps(Xmm dst, Xmm src, uint8_t mode);
    void Roundpd(Xmm dst, Xmm src, uint8_t mode);
    void Roundss(Xmm dst, Xmm src, uint8_t mode);
    void Roundsd(Xmm dst, Xmm src, uint8_t mode);
    void Ucomiss(Xmm lhs, Xmm rhs);
    void Ucomisd(Xmm lhs, Xmm rhs);
    void Cvtsi2ss(Xmm dst, Reg src, bool is64 = true);
    void Cvtsi2sd(Xmm dst, Reg src, bool is64 = true);
    void Cvttss2si(Reg dst, Xmm src, bool is64 = true);
    void Cvttsd2si(Reg dst, Xmm src, bool is64 = true);
    void MovGprToXmm(Xmm dst, Reg src, bool is64 = true);
    void MovXmmToGpr(Reg dst, Xmm src, bool is64 = true);
    void Movmskps(Reg dst, Xmm src);
    void Vfmadd231ps(Xmm dst, Xmm src1, Xmm src2);  // dst = +(src1 * src2) + dst
    void Vfnmadd231ps(Xmm dst, Xmm src1, Xmm src2); // dst = -(src1 * src2) + dst
    void Vfmadd231pd(Xmm dst, Xmm src1, Xmm src2);
    void Vfnmadd231pd(Xmm dst, Xmm src1, Xmm src2);
    void Vfmadd231ss(Xmm dst, Xmm src1, Xmm src2);
    void Vfnmadd231ss(Xmm dst, Xmm src1, Xmm src2);
    void Vfmsub231ss(Xmm dst, Xmm src1, Xmm src2);  // dst = +(src1 * src2) - dst
    void Vfnmsub231ss(Xmm dst, Xmm src1, Xmm src2); // dst = -(src1 * src2) - dst
    void Vfmadd231sd(Xmm dst, Xmm src1, Xmm src2);
    void Vfnmadd231sd(Xmm dst, Xmm src1, Xmm src2);
    void Vfmsub231sd(Xmm dst, Xmm src1, Xmm src2);
    void Vfnmsub231sd(Xmm dst, Xmm src1, Xmm src2);
    void Vpsllvd(Xmm dst, Xmm src, Xmm cnt); // AVX2 per-lane 32-bit left shift (zero on cnt >= 32)
    void Vpsrlvd(Xmm dst, Xmm src, Xmm cnt); // AVX2 per-lane 32-bit logical right shift (zero on cnt >= 32)
    void Vpsravd(Xmm dst, Xmm src, Xmm cnt); // AVX2 per-lane 32-bit arithmetic right shift (clamps cnt >= 32)
    void Vaddps(Xmm dst, Xmm src1, Xmm src2);
    void Vsubps(Xmm dst, Xmm src1, Xmm src2);
    void Vmulps(Xmm dst, Xmm src1, Xmm src2);
    void Vdivps(Xmm dst, Xmm src1, Xmm src2);
    void Vaddpd(Xmm dst, Xmm src1, Xmm src2);
    void Vsubpd(Xmm dst, Xmm src1, Xmm src2);
    void Vmulpd(Xmm dst, Xmm src1, Xmm src2);
    void Vdivpd(Xmm dst, Xmm src1, Xmm src2);
    void Vaddss(Xmm dst, Xmm src1, Xmm src2);
    void Vsubss(Xmm dst, Xmm src1, Xmm src2);
    void Vmulss(Xmm dst, Xmm src1, Xmm src2);
    void Vdivss(Xmm dst, Xmm src1, Xmm src2);
    void Vaddsd(Xmm dst, Xmm src1, Xmm src2);
    void Vsubsd(Xmm dst, Xmm src1, Xmm src2);
    void Vmulsd(Xmm dst, Xmm src1, Xmm src2);
    void Vdivsd(Xmm dst, Xmm src1, Xmm src2);
    void Vinsertps(Xmm dst, Xmm src1, Xmm src2, uint8_t imm8);
    void VbroadcastssLoad(Xmm dst, Reg base, int32_t disp);
    void Vpand(Xmm dst, Xmm src1, Xmm src2);
    void Vpandn(Xmm dst, Xmm src1, Xmm src2);
    void Vpor(Xmm dst, Xmm src1, Xmm src2);
    void Vpxor(Xmm dst, Xmm src1, Xmm src2);
    void Vpsubd(Xmm dst, Xmm src1, Xmm src2);
    void Vpsubq(Xmm dst, Xmm src1, Xmm src2);
    void Vpunpckldq(Xmm dst, Xmm src1, Xmm src2);
    void Vpunpckhdq(Xmm dst, Xmm src1, Xmm src2);
    void Vpunpcklqdq(Xmm dst, Xmm src1, Xmm src2);
    void Vpunpckhqdq(Xmm dst, Xmm src1, Xmm src2);
    void Vshufps(Xmm dst, Xmm src1, Xmm src2, uint8_t imm8);
    void Pinsrd(Xmm dst, Reg src, uint8_t lane);
    void Pinsrq(Xmm dst, Reg src, uint8_t lane);
    void Pextrd(Reg dst, Xmm src, uint8_t lane);
    void Pextrq(Reg dst, Xmm src, uint8_t lane);

private:
    void EmitBytes(const void* data, size_t len) {
        if (cur_ + len <= end_) {
            std::memcpy(cur_, data, len);
            cur_ += len;
        } else {
            overflow_ = true;
        }
    }

    void EmitRex(bool w, uint8_t r, uint8_t x, uint8_t b, bool force = false);
    void EmitModRM(uint8_t mod, uint8_t reg, uint8_t rm);
    void EmitSIB(uint8_t scale, uint8_t index, uint8_t base);
    void EmitMemBaseDisp(uint8_t reg_field, Reg base, int32_t disp);
    void EmitMemIndexed(uint8_t reg_field, Reg base, Reg idx, int32_t disp);

    uint8_t* start_;
    uint8_t* cur_;
    uint8_t* end_;
    const uint8_t* copy_end_ = nullptr;
    Reg copy_regs_[32]{};
    uint8_t copy_tags_[16]{};

    // Only for a single instruction with a known destination and no
    // control flow, implicit clobbers or writes to the guest register file.
    struct GprWrite {
        X64Emitter& e;
        Reg reg;
        bool live = e.copy_end_ == e.cur_;
        ~GprWrite() {
            if (live) {
                e.copy_tags_[reg] = 0;
                e.copy_end_ = e.cur_;
            }
        }
    };
    // Only guest fastmem stores are disjoint from the CPU state file.
    struct GuestStore {
        X64Emitter& e;
        Reg base;
        bool live = e.copy_end_ == e.cur_;
        ~GuestStore() {
            if (live && base == R15) e.copy_end_ = e.cur_;
        }
    };
    bool overflow_ = false;
};

} // namespace mariachii::cpu
