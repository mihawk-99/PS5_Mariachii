// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/lichii_sass_bridge.h"
#include "shader/geometry_link.h"
#include "shader/pending_records.h"
#include "shader/constant_footprint.h"
#include "platform/ps5/log.h"
#include "platform/ps5/clock.h"

#include "common/container/unordered_map.h"
#include "shader_recompiler/backend/bindings.h"
#include "shader_recompiler/backend/spirv/emit_spirv.h"
#include "shader_recompiler/environment.h"
#include "shader_recompiler/exception.h"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/ir/ir_emitter.h"
#include "shader_recompiler/frontend/maxwell/control_flow.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/frontend/maxwell/translate_program.h"
#include "shader_recompiler/host_translate_info.h"
#include "shader_recompiler/ir_opt/passes.h"
#include "shader_recompiler/object_pool.h"
#include "shader_recompiler/profile.h"
#include "shader_recompiler/runtime_info.h"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <map>
#include <mutex>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#ifndef MARIACHII_HOST_BUILD
#include "kernel/deadline_sched.h"
#include "platform/hot_config.h"
#include "shader/spirv_prewarm.h"
#include <pthread.h>
#include <zstd.h>
extern "C" int scePthreadSetprio(pthread_t, int);
extern "C" int scePthreadSetaffinity(pthread_t, uint64_t);
#endif

namespace mariachii::shader {

namespace {

ConstantFootprint AnalyzeConstantRanges(const Shader::IR::Program& program) {
    ConstantFootprint footprint;
    if (program.info.uses_cbuf_indirect) return footprint;
    for (uint32_t bank = 0; bank < 18u; ++bank) {
        if (program.info.constant_buffer_used_sizes[bank] != ConstantFootprint::kFull) continue;
        for (const auto* block : program.post_order_blocks)
            for (const auto& inst : block->Instructions()) footprint.Observe(inst);
        break;
    }
    return footprint;
}

struct CachedEnvProbe {
    uint8_t kind;     // 0=cbuf, 1=is_ssbo, 2=is_ind_ssbo, 3=tex_type, 4=tex_fmt, 5=tex_int
    uint8_t st_idx;
    uint16_t cbuf_idx;
    uint32_t arg1;
    uint32_t arg2;
    uint32_t result;
};
static_assert(sizeof(CachedEnvProbe) == 16);

u32 EvalReadCbufValue(const ShaderEnvContext* env_ctx, u32 st_idx, u32 cbuf_index, u32 cbuf_offset) {
    if (env_ctx && st_idx < 5u && cbuf_index < 18u) {
        const uint8_t* p = env_ctx->cbuf_ptrs[st_idx][cbuf_index];
        const uint32_t sz = env_ctx->cbuf_sizes[st_idx][cbuf_index];
        if (p != nullptr && cbuf_offset + 4u <= sz) {
            u32 v = 0;
            std::memcpy(&v, p + cbuf_offset, 4);
            return v;
        }
    }
    return 0;
}

uint64_t MakeSsboProbeKey(u32 cbuf_index, u32 cbuf_offset, u32 indirect) {
    if (indirect != 0xFFFFFFFFu) {
        return (1ull << 63) | (static_cast<uint64_t>(indirect & 0x3FFFFFu) << 40) |
               (static_cast<uint64_t>(cbuf_index & 0xFFu) << 32) | cbuf_offset;
    }
    return (static_cast<uint64_t>(cbuf_index & 0xFFu) << 32) | cbuf_offset;
}

bool HasKeepSsboKey(const ShaderEnvContext* env_ctx, uint64_t key) {
    if (!env_ctx || !env_ctx->keep_ssbo_keys || env_ctx->keep_ssbo_count == 0) return false;
    for (uint32_t i = 0; i < env_ctx->keep_ssbo_count; ++i) {
        if (env_ctx->keep_ssbo_keys[i] == key) return true;
    }
    return false;
}

bool EvalIsCbufSsbo(const ShaderEnvContext* env_ctx, u32 st_idx, bool is_compute, u32 cbuf_index, u32 cbuf_offset) {
    if (is_compute && HasKeepSsboKey(env_ctx, MakeSsboProbeKey(cbuf_index, cbuf_offset, 0xFFFFFFFFu))) {
        return true;
    }
    if (!env_ctx || !env_ctx->translate_va || st_idx >= 5u || cbuf_index >= 18u) return true;
    if (env_ctx->cbuf_ptrs[st_idx][cbuf_index] == nullptr ||
        cbuf_offset + 8u > env_ctx->cbuf_sizes[st_idx][cbuf_index]) {
        return !is_compute;
    }
    const u64 addr = u64{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset)} |
                     (u64{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset + 4u)} << 32);
    if (addr == 0ULL) return !is_compute;
    if (addr < 0x100000ULL || (addr >> 40) != 0ULL) return false;
    const uint64_t cpu = env_ctx->translate_va(addr, env_ctx->translate_user);
    return cpu >= 0x100000ULL && cpu < 0x4000000000ULL;
}

bool EvalIsCbufIndirectSsbo(const ShaderEnvContext* env_ctx, u32 st_idx, bool is_compute,
                            u32 cbuf_index, u32 cbuf_offset, u32 indirect) {
    if (is_compute && HasKeepSsboKey(env_ctx, MakeSsboProbeKey(cbuf_index, cbuf_offset, indirect))) {
        return true;
    }
    if (!env_ctx || !env_ctx->translate_va || !env_ctx->fastmem_base || st_idx >= 5u || cbuf_index >= 18u) return true;
    if (env_ctx->cbuf_ptrs[st_idx][cbuf_index] == nullptr ||
        cbuf_offset + 8u > env_ctx->cbuf_sizes[st_idx][cbuf_index]) {
        return !is_compute;
    }
    const u64 holder = u64{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset)} |
                       (u64{EvalReadCbufValue(env_ctx, st_idx, cbuf_index, cbuf_offset + 4u)} << 32);
    if (holder == 0ULL) return !is_compute;
    if (holder < 0x100000ULL || (holder >> 40) != 0ULL) return false;
    const uint64_t h_cpu = env_ctx->translate_va(holder + indirect, env_ctx->translate_user);
    if (h_cpu < 0x100000ULL || h_cpu >= 0x4000000000ULL) return false;
    u64 addr = 0;
    std::memcpy(&addr, env_ctx->fastmem_base + h_cpu, 8);
    if (addr == 0ULL) return !is_compute;
    if (addr < 0x100000ULL || (addr >> 40) != 0ULL) return false;
    const uint64_t a_cpu = env_ctx->translate_va(addr, env_ctx->translate_user);
    return a_cpu >= 0x100000ULL && a_cpu < 0x4000000000ULL;
}

void PopulateSsboProbeMetadata(const std::vector<CachedEnvProbe>& probes, Switch2SpirvOutput& out) {
    out.unbound_ssbo_slots.clear();
    out.mapped_ssbo_keys.clear();
    for (const auto& p : probes) {
        if (p.kind != 1u && p.kind != 2u) continue;
        const uint32_t ind = (p.kind == 2u) ? p.arg2 : 0xFFFFFFFFu;
        if (p.result == 0u) {
            out.unbound_ssbo_slots.push_back({p.cbuf_idx, p.arg1, ind});
        } else {
            out.mapped_ssbo_keys.push_back(MakeSsboProbeKey(p.cbuf_idx, p.arg1, ind));
        }
    }
}

bool ReadTicEntry(const ShaderEnvContext* env_ctx, u32 raw_handle, u32* out0, u32* out4, u32* out5) {
    if (!env_ctx) return false;
    const u32 tic_idx = raw_handle & 0xFFFFFu;
    if (tic_idx == 0u) return false;
    const uint8_t* entry = nullptr;
    if (env_ctx->tic_pool_gpu_va != 0ull && env_ctx->translate_va != nullptr && env_ctx->fastmem_base != nullptr) {
        const uint64_t entry_gva = env_ctx->tic_pool_gpu_va + static_cast<uint64_t>(tic_idx) * 32ull;
        const uint64_t entry_cpu = env_ctx->translate_va(entry_gva, env_ctx->translate_user);
        if (entry_cpu < 0x100000ull || entry_cpu + 32ull > 0x4000000000ull) return false;
        entry = env_ctx->fastmem_base + entry_cpu;
    } else if (env_ctx->tic_pool_ptr != nullptr && tic_idx < 65536u) {
        entry = env_ctx->tic_pool_ptr + static_cast<size_t>(tic_idx) * 32u;
    } else {
        return false;
    }
    if (out0) std::memcpy(out0, entry, 4);
    if (out4) std::memcpy(out4, entry + 16u, 4);
    if (out5) std::memcpy(out5, entry + 20u, 4);
    return true;
}

Shader::TextureType EvalReadTextureType(const ShaderEnvContext* env_ctx, u32 raw_handle) {
    u32 tic4 = 0;
    u32 tic5 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, nullptr, &tic4, &tic5)) {
        const bool normalized = (tic5 >> 31) != 0u;
        switch ((tic4 >> 23) & 0xFu) {
        case 0u: return Shader::TextureType::Color1D;
        case 1u:
        case 7u: return normalized ? Shader::TextureType::Color2D : Shader::TextureType::Color2DRect;
        case 2u: return Shader::TextureType::Color3D;
        case 3u: return Shader::TextureType::ColorCube;
        case 4u: return Shader::TextureType::ColorArray1D;
        case 5u: return Shader::TextureType::ColorArray2D;
        case 6u: return Shader::TextureType::Buffer;
        case 8u: return Shader::TextureType::ColorArrayCube;
        default: break;
        }
    }
    return Shader::TextureType::Color2D;
}

Shader::TexturePixelFormat EvalReadTexturePixelFormat(const ShaderEnvContext* env_ctx, u32 raw_handle) {
    u32 tic0 = 0;
    u32 tic4 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, &tic0, &tic4, nullptr)) {
        const u32 fmt = tic0 & 0x7Fu;
        const u32 comp = (tic0 >> 7) & 7u;
        const bool srgb = ((tic4 >> 22) & 1u) != 0u;
        switch (fmt) {
        case 0x01u:
            if (comp == 4u) return Shader::TexturePixelFormat::R32G32B32A32_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R32G32B32A32_SINT;
            return Shader::TexturePixelFormat::R32G32B32A32_FLOAT;
        case 0x03u:
            if (comp == 4u) return Shader::TexturePixelFormat::R16G16B16A16_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R16G16B16A16_SINT;
            if (comp == 2u) return Shader::TexturePixelFormat::R16G16B16A16_UNORM;
            if (comp == 1u) return Shader::TexturePixelFormat::R16G16B16A16_SNORM;
            return Shader::TexturePixelFormat::R16G16B16A16_FLOAT;
        case 0x04u:
            if (comp == 4u) return Shader::TexturePixelFormat::R32G32_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R32G32_SINT;
            return Shader::TexturePixelFormat::R32G32_FLOAT;
        case 0x08u:
        case 0x07u:
            if (comp == 4u) return Shader::TexturePixelFormat::A8B8G8R8_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::A8B8G8R8_SINT;
            if (comp == 1u) return Shader::TexturePixelFormat::A8B8G8R8_SNORM;
            return srgb ? Shader::TexturePixelFormat::A8B8G8R8_SRGB : Shader::TexturePixelFormat::A8B8G8R8_UNORM;
        case 0x09u:
            return (comp == 4u) ? Shader::TexturePixelFormat::A2B10G10R10_UINT
                                : Shader::TexturePixelFormat::A2B10G10R10_UNORM;
        case 0x0Cu:
            if (comp == 4u) return Shader::TexturePixelFormat::R16G16_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R16G16_SINT;
            if (comp == 2u) return Shader::TexturePixelFormat::R16G16_UNORM;
            if (comp == 1u) return Shader::TexturePixelFormat::R16G16_SNORM;
            return Shader::TexturePixelFormat::R16G16_FLOAT;
        case 0x0Fu:
            if (comp == 4u) return Shader::TexturePixelFormat::R32_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R32_SINT;
            return Shader::TexturePixelFormat::R32_FLOAT;
        case 0x18u:
            if (comp == 4u) return Shader::TexturePixelFormat::R8G8_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R8G8_SINT;
            if (comp == 1u) return Shader::TexturePixelFormat::R8G8_SNORM;
            return Shader::TexturePixelFormat::R8G8_UNORM;
        case 0x1Bu:
            if (comp == 4u) return Shader::TexturePixelFormat::R16_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R16_SINT;
            if (comp == 2u) return Shader::TexturePixelFormat::R16_UNORM;
            if (comp == 1u) return Shader::TexturePixelFormat::R16_SNORM;
            return Shader::TexturePixelFormat::R16_FLOAT;
        case 0x1Du:
            if (comp == 4u) return Shader::TexturePixelFormat::R8_UINT;
            if (comp == 3u) return Shader::TexturePixelFormat::R8_SINT;
            if (comp == 1u) return Shader::TexturePixelFormat::R8_SNORM;
            return Shader::TexturePixelFormat::R8_UNORM;
        case 0x21u:
            return Shader::TexturePixelFormat::B10G11R11_FLOAT;
        case 0x05u:
        case 0x30u:
            return Shader::TexturePixelFormat::D32_FLOAT_S8_UINT;
        case 0x0Du:
        case 0x29u:
            return Shader::TexturePixelFormat::D24_UNORM_S8_UINT;
        case 0x0Eu:
        case 0x2Bu:
            return Shader::TexturePixelFormat::S8_UINT_D24_UNORM;
        case 0x2Au:
            return Shader::TexturePixelFormat::X8_D24_UNORM;
        case 0x2Fu:
            return Shader::TexturePixelFormat::D32_FLOAT;
        case 0x3Au:
            return Shader::TexturePixelFormat::D16_UNORM;
        case 0x26u:
            return Shader::TexturePixelFormat::R16G16B16A16_FLOAT;
        default: break;
        }
    }
    return Shader::TexturePixelFormat::A8B8G8R8_UNORM;
}

bool EvalIsTexturePixelFormatInteger(const ShaderEnvContext* env_ctx, u32 raw_handle) {
    u32 tic0 = 0;
    if (ReadTicEntry(env_ctx, raw_handle, &tic0, nullptr, nullptr)) {
        // Mixed depth/stencil TIC formats (e.g. G24R8=0x0E, S8Z24=0x2B, R32B24G8=0x05,
        // G8R24=0x0D, Z24S8=0x29, Z32_X24S8=0x30) store different component types in R vs G;
        // inspect the component actually selected by the TIC swizzle (x_source, else y/z/w).
        u32 comp = (tic0 >> 7) & 7u;
        for (u32 ch = 0u; ch < 4u; ++ch) {
            const u32 src = (tic0 >> (19u + ch * 3u)) & 7u;
            if (src >= 2u && src <= 5u) {
                comp = (tic0 >> (7u + (src - 2u) * 3u)) & 7u;
                break;
            }
        }
        return comp == 3u || comp == 4u;
    }
    return false;
}

bool VerifyCachedProbes(const std::vector<CachedEnvProbe>& probes, const ShaderEnvContext* env_ctx, bool is_compute) {
    for (const auto& p : probes) {
        uint32_t cur = 0u;
        switch (p.kind) {
        case 0u: cur = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1); break;
        case 1u: cur = EvalIsCbufSsbo(env_ctx, p.st_idx, is_compute, p.cbuf_idx, p.arg1) ? 1u : 0u; break;
        case 2u: cur = EvalIsCbufIndirectSsbo(env_ctx, p.st_idx, is_compute, p.cbuf_idx, p.arg1, p.arg2) ? 1u : 0u; break;
        case 3u: cur = static_cast<uint32_t>(EvalReadTextureType(env_ctx, p.arg1)); break;
        case 4u: cur = static_cast<uint32_t>(EvalReadTexturePixelFormat(env_ctx, p.arg1)); break;
        case 5u: cur = EvalIsTexturePixelFormatInteger(env_ctx, p.arg1) ? 1u : 0u; break;
        case 6u: { // Semantic cbuf[st][cb][off] -> TextureType (immune to TIC slot shifts across boots!)
            const u32 h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = static_cast<uint32_t>(EvalReadTextureType(env_ctx, h));
            break;
        }
        case 7u: { // Semantic cbuf[st][cb][off] -> TexturePixelFormat
            const u32 h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = static_cast<uint32_t>(EvalReadTexturePixelFormat(env_ctx, h));
            break;
        }
        case 8u: { // Semantic cbuf[st][cb][off] -> IsTexturePixelFormatInteger
            const u32 h = EvalReadCbufValue(env_ctx, p.st_idx, p.cbuf_idx, p.arg1);
            cur = EvalIsTexturePixelFormatInteger(env_ctx, h) ? 1u : 0u;
            break;
        }
        default: return false;
        }
        if (cur != p.result) return false;
    }
    return true;
}

Shader::Stage ToLichiiStage(uint32_t stage) {
    switch (stage) {
    case 0: return Shader::Stage::VertexA;
    case 1: return Shader::Stage::VertexB;
    case 2: return Shader::Stage::TessellationControl;
    case 3: return Shader::Stage::TessellationEval;
    case 4: return Shader::Stage::Geometry;
    case 5: return Shader::Stage::Fragment;
    case 6: return Shader::Stage::Compute;
    case 7: return Shader::Stage::Task;
    case 8: return Shader::Stage::Mesh;
    default: return Shader::Stage::VertexB;
    }
}

class MariachiiShaderEnv final : public Shader::Environment {
public:
    MariachiiShaderEnv(std::vector<u64> code, const Shader::ProgramHeader& header,
                       Shader::Stage st, u32 start_addr, u32 tex_buf,
                       const ShaderEnvContext* env_ctx = nullptr, u32 cbuf_stage_idx = 0u,
                       std::vector<CachedEnvProbe>* probe_log = nullptr,
                       bool is_maxwell_sass = false, const uint8_t* raw_code_base = nullptr,
                       size_t raw_code_limit = 0, uint64_t maxwell_prog_base = 0,
                       u32 maxwell_prog_off = 0, bool has_maxwell_gpu_va = false)
        : code_(std::move(code)), tex_bound_buf_(tex_buf), env_ctx_(env_ctx),
          st_idx_(cbuf_stage_idx < 5u ? cbuf_stage_idx : 0u), probe_log_(probe_log),
          is_maxwell_sass_(is_maxwell_sass), raw_code_base_(raw_code_base),
          raw_code_limit_(raw_code_limit), maxwell_prog_base_(maxwell_prog_base),
          maxwell_prog_off_(maxwell_prog_off), has_maxwell_gpu_va_(has_maxwell_gpu_va) {
        sph = header;
        stage = st;
        start_address = start_addr;
        is_proprietary_driver = env_ctx_ ? env_ctx_->is_proprietary_driver : true;
        if (st == Shader::Stage::Compute) {
            local_mem_size_ = env_ctx_ ? env_ctx_->local_mem_size : 0u;
        } else {
            local_mem_size_ = static_cast<u32>(sph.LocalMemorySize()) + sph.common3.shader_local_memory_crs_size;
        }
        if (env_ctx_ && (st == Shader::Stage::Task || st == Shader::Stage::Mesh)) {
            mesh_registers = {env_ctx_->mesh_regs[0], env_ctx_->mesh_regs[1], env_ctx_->mesh_regs[2]};
            if (st == Shader::Stage::Mesh && env_ctx_->mesh_prim_hdr_ptr != nullptr) {
                std::memcpy(&mesh_primitive_header, env_ctx_->mesh_prim_hdr_ptr, sizeof(mesh_primitive_header));
            }
        }
    }

    u64 ReadInstruction(u32 address) override {
        if (is_maxwell_sass_) {
            if (has_maxwell_gpu_va_ && env_ctx_ != nullptr && env_ctx_->translate_va != nullptr &&
                env_ctx_->fastmem_base != nullptr) {
                const uint64_t gva = maxwell_prog_base_ + static_cast<uint64_t>(address);
                if ((gva & 0xFFFull) + sizeof(u64) <= 0x1000ull) {
                    const uint64_t cva = env_ctx_->translate_va(gva, env_ctx_->translate_user);
                    if (cva >= 0x100000ull && cva + sizeof(u64) <= 0x4000000000ull) {
                        u64 v = 0;
                        std::memcpy(&v, env_ctx_->fastmem_base + cva, sizeof(v));
                        return v;
                    }
                }
            }
            if (raw_code_base_ != nullptr && address >= maxwell_prog_off_) {
                const size_t rel = static_cast<size_t>(address - maxwell_prog_off_);
                if (rel + sizeof(u64) <= raw_code_limit_) {
                    u64 v = 0;
                    std::memcpy(&v, raw_code_base_ + rel, sizeof(v));
                    return v;
                }
            }
            return 0ULL;
        }
        const size_t idx = address / sizeof(u64);
        return idx < code_.size() ? code_[idx] : 0ULL;
    }

    u32 TranslateProgramAddress(u32 address) const override {
        if (is_maxwell_sass_) return address;
        if (const auto translated = Shader::Ampere::NativeProgramAddress(code_, address)) {
            return *translated;
        }
        throw Shader::RuntimeError("Invalid native indirect branch address {:#x}", address);
    }

    bool IsNativeProgram() const override { return !is_maxwell_sass_; }
    bool HasNativeInstructions() const override { return !is_maxwell_sass_; }

    bool IsCbufStorageBufferPointer(u32 cbuf_index, u32 cbuf_offset) override {
        const bool r = EvalIsCbufSsbo(env_ctx_, st_idx_, stage == Shader::Stage::Compute, cbuf_index, cbuf_offset);
        RecordProbe(1u, static_cast<uint8_t>(st_idx_), static_cast<uint16_t>(cbuf_index), cbuf_offset, 0u, r ? 1u : 0u);
        return r;
    }

    bool IsCbufIndirectStorageBufferPointer(u32 cbuf_index, u32 cbuf_offset, u32 indirect) override {
        const bool r = EvalIsCbufIndirectSsbo(env_ctx_, st_idx_, stage == Shader::Stage::Compute, cbuf_index, cbuf_offset, indirect);
        RecordProbe(2u, static_cast<uint8_t>(st_idx_), static_cast<uint16_t>(cbuf_index), cbuf_offset, indirect, r ? 1u : 0u);
        return r;
    }

    u32 ReadCbufValue(u32 cbuf_index, u32 cbuf_offset) override {
        const u32 v = EvalReadCbufValue(env_ctx_, st_idx_, cbuf_index, cbuf_offset);
        if (cbuf_index < 18u) {
            read_cbuf_mask_ |= (1u << cbuf_index);
            const uint32_t end = cbuf_offset + 4u;
            if (end > read_cbuf_end_[cbuf_index]) read_cbuf_end_[cbuf_index] = end;
        }
        recent_cb_[recent_cb_head_ & 7u] = {static_cast<uint16_t>(cbuf_index), cbuf_offset, v, true};
        ++recent_cb_head_;
        RecordProbe(0u, static_cast<uint8_t>(st_idx_), static_cast<uint16_t>(cbuf_index), cbuf_offset, 0u, v);
        return v;
    }
    uint32_t ReadCbufMask() const { return read_cbuf_mask_; }
    void CopyReadCbufEnds(uint32_t out_ends[18]) const {
        std::memcpy(out_ends, read_cbuf_end_, sizeof(read_cbuf_end_));
    }
    Shader::TextureType ReadTextureType(u32 raw_handle) override {
        const auto t = EvalReadTextureType(env_ctx_, raw_handle);
        if (!TryUpgradeTexProbe(6u, raw_handle, static_cast<uint32_t>(t))) {
            RecordProbe(3u, 0u, 0u, raw_handle, 0u, static_cast<uint32_t>(t));
        }
        return t;
    }
    Shader::TexturePixelFormat ReadTexturePixelFormat(u32 raw_handle) override {
        const auto f = EvalReadTexturePixelFormat(env_ctx_, raw_handle);
        if (!TryUpgradeTexProbe(7u, raw_handle, static_cast<uint32_t>(f))) {
            RecordProbe(4u, 0u, 0u, raw_handle, 0u, static_cast<uint32_t>(f));
        }
        return f;
    }
    bool IsTexturePixelFormatInteger(u32 raw_handle) override {
        const bool r = EvalIsTexturePixelFormatInteger(env_ctx_, raw_handle);
        if (!TryUpgradeTexProbe(8u, raw_handle, r ? 1u : 0u)) {
            RecordProbe(5u, 0u, 0u, raw_handle, 0u, r ? 1u : 0u);
        }
        return r;
    }
    u32 ReadViewportTransformState() override {
        return env_ctx_ ? (env_ctx_->viewport_scale_offset_enabled ? 1u : 0u) : 1u;
    }
    u32 TextureBoundBuffer() const override { return tex_bound_buf_; }
    u32 LocalMemorySize() const override { return local_mem_size_; }
    u32 SharedMemorySize() const override {
        return env_ctx_ ? env_ctx_->shared_mem_size : 0xC000u;
    }
    std::array<u32, 3> WorkgroupSize() const override {
        if (env_ctx_ && env_ctx_->workgroup_size[0] > 0 &&
            env_ctx_->workgroup_size[1] > 0 && env_ctx_->workgroup_size[2] > 0) {
            return {env_ctx_->workgroup_size[0], env_ctx_->workgroup_size[1], env_ctx_->workgroup_size[2]};
        }
        return {64, 1, 1};
    }
    bool HasHLEMacroState() const override {
        return env_ctx_ != nullptr && env_ctx_->has_hle_draw_params;
    }
    std::optional<Shader::ReplaceConstant> GetReplaceConstBuffer(u32 bank, u32 offset) override {
        if (env_ctx_ == nullptr || !env_ctx_->has_hle_draw_params) return std::nullopt;
        if (bank != env_ctx_->hle_cb_bank) return std::nullopt;
        if (env_ctx_->hle_bv_off != UINT32_MAX && offset == env_ctx_->hle_bv_off) {
            return Shader::ReplaceConstant::BaseVertex;
        }
        if (env_ctx_->hle_bi_off != UINT32_MAX && offset == env_ctx_->hle_bi_off) {
            return Shader::ReplaceConstant::BaseInstance;
        }
        return std::nullopt;
    }
    void Dump(u64, u64) override {}

private:
    bool TryUpgradeTexProbe(uint8_t sem_kind, u32 raw_handle, uint32_t res) {
        if (!probe_log_ || raw_handle == 0u) {
            return false;
        }
        uint16_t cb_idx = 0;
        uint32_t cb_off = 0;
        bool matched = false;
        for (uint32_t k = 0; k < 8u; ++k) {
            const auto& r = recent_cb_[(recent_cb_head_ - 1u - k) & 7u];
            if (r.valid && r.val == raw_handle) {
                cb_idx = r.cb_idx;
                cb_off = r.cb_off;
                matched = true;
                break;
            }
        }
        if (!matched) return false;
        // Remove the raw ReadCbufValue probe for this texture handle and replace with semantic cbuf->tex probe
        for (size_t i = probe_log_->size(); i > 0u; --i) {
            const auto& p = (*probe_log_)[i - 1u];
            if (p.kind == 0u && p.st_idx == static_cast<uint8_t>(st_idx_) &&
                p.cbuf_idx == cb_idx && p.arg1 == cb_off && p.result == raw_handle) {
                probe_log_->erase(probe_log_->begin() + static_cast<ptrdiff_t>(i - 1u));
                break;
            }
        }
        RecordProbe(sem_kind, static_cast<uint8_t>(st_idx_), cb_idx, cb_off, 0u, res);
        return true;
    }

    void RecordProbe(uint8_t kind, uint8_t st, uint16_t cb, uint32_t a1, uint32_t a2, uint32_t res) {
        if (!probe_log_) return;
        for (const auto& p : *probe_log_) {
            if (p.kind == kind && p.st_idx == st && p.cbuf_idx == cb && p.arg1 == a1 && p.arg2 == a2) return;
        }
        if (probe_log_->size() < 256u) {
            probe_log_->push_back({kind, st, cb, a1, a2, res});
        }
    }

    struct RecentCbRead {
        uint16_t cb_idx = 0;
        uint32_t cb_off = 0;
        uint32_t val = 0;
        bool valid = false;
    };
    std::vector<u64> code_;
    u32 tex_bound_buf_ = 2;
    const ShaderEnvContext* env_ctx_ = nullptr;
    u32 st_idx_ = 0;
    u32 local_mem_size_ = 0;
    std::vector<CachedEnvProbe>* probe_log_ = nullptr;
    RecentCbRead recent_cb_[8]{};
    uint32_t recent_cb_head_ = 0;
    uint32_t read_cbuf_mask_ = 0;
    uint32_t read_cbuf_end_[18]{};
    bool is_maxwell_sass_ = false;
    const uint8_t* raw_code_base_ = nullptr;
    size_t raw_code_limit_ = 0;
    uint64_t maxwell_prog_base_ = 0;
    u32 maxwell_prog_off_ = 0;
    bool has_maxwell_gpu_va_ = false;
};

uint32_t g_host_max_subgroup = 64u;
bool g_host_is_radv = true;
uint32_t g_host_sg32_stages = 0xFFFFFFFFu;
bool g_host_coop_hmma_16x8x16 = false;
bool g_host_coop_hmma_16x16x16 = false;
bool g_host_maximal_reconvergence = false;
uint32_t g_host_max_shared_mem = 65536u;
HostFloatControls g_host_fc{};

Shader::Profile MakePs5RadvProfile(uint32_t stage = 6u) {
    uint32_t stage_bit = 0u;
    if (stage == 1u) stage_bit = 0x01u;      // VK_SHADER_STAGE_VERTEX_BIT
    else if (stage == 2u) stage_bit = 0x02u; // VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT
    else if (stage == 3u) stage_bit = 0x04u; // VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT
    else if (stage == 4u) stage_bit = 0x08u; // VK_SHADER_STAGE_GEOMETRY_BIT
    else if (stage == 5u) stage_bit = 0x10u; // VK_SHADER_STAGE_FRAGMENT_BIT
    else if (stage == 6u) stage_bit = 0x20u; // VK_SHADER_STAGE_COMPUTE_BIT
    const uint32_t eff_sg = (g_host_is_radv && stage_bit != 0u && (g_host_sg32_stages & stage_bit) == 0u)
                                ? 64u
                                : g_host_max_subgroup;
    Shader::Profile p{};
    p.supported_spirv = 0x00010500U; // SPIR-V 1.5
    p.unified_descriptor_binding = true;
    p.support_descriptor_aliasing = true;
    p.support_int8 = true;
    p.support_uniform_and_storage_buffer_8bit = true;
    p.support_storage_buffer_8bit = true;
    p.support_int16 = true;
    p.support_uniform_and_storage_buffer_16bit = true;
    p.support_storage_buffer_16bit = true;
    p.support_int64 = true;
    p.support_vertex_instance_id = false; // Vulkan uses VertexIndex and InstanceIndex - BaseInstance.
    p.support_float_controls = true;
    p.support_separate_denorm_behavior = g_host_fc.separate_denorm;
    p.support_separate_rounding_mode = g_host_fc.separate_rounding;
    p.support_fp16_denorm_preserve = g_host_fc.fp16_denorm_preserve;
    p.support_fp16_rounding_rte = g_host_fc.fp16_rounding_rte;
    p.fp16_float_controls_shared_with_fp64 = g_host_fc.fp16_shared_with_fp64;
    p.fp16_float_controls_independent_of_fp32 = g_host_fc.fp16_independent_of_fp32;
    p.support_fp64_rounding_rte = g_host_fc.fp64_rounding_rte;
    p.support_fp64_denorm_preserve = g_host_fc.fp64_denorm_preserve;
    p.support_fp32_denorm_preserve = g_host_fc.fp32_denorm_preserve;
    p.support_fp16_denorm_flush = g_host_fc.fp16_denorm_flush;
    p.support_fp32_denorm_flush = g_host_fc.fp32_denorm_flush;
    p.support_fp16_signed_zero_nan_preserve = g_host_fc.fp16_signed_zero_nan_preserve;
    p.support_fp32_signed_zero_nan_preserve = g_host_fc.fp32_signed_zero_nan_preserve;
    p.support_fp64_signed_zero_nan_preserve = g_host_fc.fp64_signed_zero_nan_preserve;
    p.support_explicit_workgroup_layout = true;
    p.support_workgroup_layout_8bit_access = true;
    p.support_workgroup_layout_16bit_access = true;
    p.support_maximal_reconvergence = g_host_maximal_reconvergence;
    p.support_quad_shuffles = true;
    p.support_vote = true;
    p.support_shuffle_relative = true;
    p.supported_subgroup_stages = 0x7Fu;
    p.support_viewport_index_layer_non_geometry = true;
    p.support_viewport_mask = false;
    p.support_typeless_image_loads = true;
    p.support_demote_to_helper_invocation = true;
    p.support_int64_atomics = true;
    p.support_derivative_control = true;
    p.support_geometry_shader_passthrough = false;
    p.support_native_ndc = false;
    p.support_scaled_attributes = true;
    p.support_multi_viewport = true;
    p.support_sampled_image_array_nonuniform_indexing = true;
    p.support_storage_image_array_nonuniform_indexing = true;
    p.warp_size_potentially_larger_than_guest = (eff_sg > 32u);
    p.lower_left_origin_mode = false;
    p.need_declared_frag_colors = false;
    p.need_gather_subpixel_offset = g_host_is_radv; // Mesa RADV (vk_pipeline_cache.cpp:690)
    p.has_broken_spirv_clamp = false;
    p.has_broken_unsigned_image_offsets = false;
    p.has_broken_signed_operations = false;
    p.has_broken_fp16_float_controls = false;
    p.max_compute_shared_memory_size = g_host_max_shared_mem;
    p.ignore_nan_fp_comparisons = false;
    p.support_cooperative_hmma = g_host_coop_hmma_16x8x16;
    p.support_cooperative_hmma_16x16x16 = !g_host_coop_hmma_16x8x16 && g_host_coop_hmma_16x16x16;
    p.max_subgroup_size = eff_sg; // RDNA2 wave64 on PS5 (VS/GS), 32 on FS/CS with sg32, 32 on NVIDIA, 8 on llvmpipe
    p.min_ssbo_alignment = 16;
    p.max_user_clip_distances = 8;
    return p;
}

} // namespace

void SetHostShaderProfile(uint32_t max_subgroup_size, bool is_radv, uint32_t sg32_stages,
                          bool coop_hmma_16x8x16, bool coop_hmma_16x16x16,
                          bool maximal_reconvergence, uint32_t max_compute_shared_memory_size) {
    if (max_subgroup_size >= 4u && max_subgroup_size <= 128u) {
        g_host_max_subgroup = max_subgroup_size;
    }
    g_host_is_radv = is_radv;
    g_host_sg32_stages = sg32_stages;
    g_host_coop_hmma_16x8x16 = coop_hmma_16x8x16;
    g_host_coop_hmma_16x16x16 = coop_hmma_16x16x16;
    g_host_maximal_reconvergence = maximal_reconvergence;
    if (max_compute_shared_memory_size >= 16384u) {
        g_host_max_shared_mem = max_compute_shared_memory_size;
    }
}

void SetHostFloatControls(const HostFloatControls& fc) {
    g_host_fc = fc;
}

static Shader::InputTopology DecodeInputTopology(uint32_t topo) {
    switch (topo) {
    case 0u: return Shader::InputTopology::Points;
    case 1u:
    case 2u:
    case 3u: return Shader::InputTopology::Lines;
    case 10u:
    case 11u: return Shader::InputTopology::LinesAdjacency;
    case 12u:
    case 13u: return Shader::InputTopology::TrianglesAdjacency;
    default: return Shader::InputTopology::Triangles;
    }
}

struct CapturedAmpereStage {
    bool ok = false;
    Shader::ProgramHeader sph{};
    std::vector<Shader::Ampere::Instruction> native_code;
    char error[128]{};
};

// Vector TEX keeps the complete coordinate in Ra and starts Rb with
// LOD/bias, offset or reference (NAK nak_nir_lower_tex.c). The bridge
// already handles this for register-bindless TEX.B. For bound and uniform
// forms it currently emits the scalar-mode split even when bit 60 is clear.
// Adjust only the validated operand copies. Branch destinations stay fixed.
static void ResolveVectorTexSources(const std::vector<Shader::Ampere::Instruction>& native,
                                    Shader::Ampere::LoweredProgram& program) {
    if (program.source_instruction_offsets.size() != native.size()) return;
    constexpr u32 coord_count[] = {1, 2, 3, 3, 2, 3, 0, 4};
    for (size_t i = 0; i < native.size(); ++i) {
        const auto& op = native[i];
        const u32 opcode = op.Bits(0, 12);
        if ((opcode != 0xb60 && opcode != 0xf60) || op.Bits(60, 1)) continue;
        const u32 coords = coord_count[op.Bits(61, 3)];
        const u32 lod = op.Bits(87, 3);
        const u32 meta = (lod == 2 || lod == 3 || lod == 6 || lod == 7) +
                         op.Bits(76, 1) + op.Bits(78, 1);
        const u32 a = op.Bits(24, 8), b = op.Bits(32, 8);
        if ((a != 255 && a + coords > 246) || (b != 255 && b + meta > 246)) continue;
        const size_t begin = program.source_instruction_offsets[i];
        const size_t end = i + 1 < native.size() ? program.source_instruction_offsets[i + 1]
                                                 : program.instructions.size();
        // LowerToMaxwell::general_tex uses R250+ for coordinates and R246+
        // for metadata, with a leading handle for a secondary descriptor bank.
        const u32 raw_b = op.Bits(54, 5);
        const u32 tex_b = raw_b >= 24u ? 17u : raw_b;
        const u32 handle = opcode == 0xf60 || program.required_texture_buffer != tex_b;
        if (end <= begin + coords + handle + meta) continue;
        auto* moves = program.instructions.data() + begin;
        auto is_group = [](const u64* p, u32 count, u32 dst) {
            for (u32 k = 0; k < count; ++k) {
                if ((p[k] >> 32) != 0x5c980780u || (p[k] & 255u) != dst + k) return false;
            }
            return true;
        };
        auto copy_group = [](u64* p, u32 count, u32 src) {
            for (u32 k = 0; k < count; ++k) {
                const u32 reg = src == 255 ? 255 : src + k;
                p[k] = (p[k] & ~(u64{255} << 20)) | (u64{reg} << 20);
            }
        };
        auto* params = moves + coords + handle;
        if (!is_group(moves, coords, 250) || !is_group(params, meta, 246 + handle)) continue;
        copy_group(moves, coords, a);
        copy_group(params, meta, b);
    }
}

static std::vector<u32> CollectNativeTrapOffsets(const std::vector<Shader::Ampere::Instruction>& native) {
    std::vector<u32> offsets;
    for (u32 i = 0; i < native.size(); ++i) {
        if (native[i].Bits(0, 12) == 0x95c) {
            offsets.push_back(i * sizeof(Shader::Ampere::Instruction));
        }
    }
    return offsets;
}

// NAK sm70_encode.rs leaves NTZ (bit 77) clear. For FP32 -> {U,S}32 the
// graphics PASS_ZERO mode has the same NaN result as explicit NTZ, which
// LowerToMaxwell handles with saturation before conversion. Compute uses QMD.
static constexpr u32 CanonicalF2IRegisterMode(u32 mode, bool is_compute, bool nan_indefinite) {
    constexpr u32 modifiers = (1u << 8) | (3u << 14) | (1u << 16); // signed, rounding, FTZ
    constexpr u32 ntz = 1u << (77 - 64);
    if (!is_compute && !nan_indefinite && (mode & ~modifiers) == 0x00201000u)
        return mode | ntz;
    return mode;
}

static_assert(CanonicalF2IRegisterMode(0x0021d000u, false, false) == 0x0021f000u); // U32 RZ FTZ
static_assert(CanonicalF2IRegisterMode(0x00205100u, false, false) == 0x00207100u); // S32 RM
static_assert(CanonicalF2IRegisterMode(0x0021d000u, false, true) == 0x0021d000u);
static_assert(CanonicalF2IRegisterMode(0x0021d000u, true, false) == 0x0021d000u);
static_assert(CanonicalF2IRegisterMode(0x0021c800u, false, false) == 0x0021c800u); // U16

static CapturedAmpereStage CaptureAmpereStage(const uint8_t* fastmem_base, uint64_t shader_cpu_va, bool is_compute,
                                              const ShaderEnvContext* env_ctx) {
    CapturedAmpereStage cap{};
    if (!fastmem_base || shader_cpu_va < 0x100000ULL || shader_cpu_va >= 0x4000000000ULL) {
        std::snprintf(cap.error, sizeof(cap.error), "invalid shader_cpu_va");
        return cap;
    }
    const uint32_t header_size = is_compute ? 0U : 128U;
    if (!is_compute) {
        std::memcpy(&cap.sph, fastmem_base + shader_cpu_va, sizeof(cap.sph));
    }
    const auto* native_base = reinterpret_cast<const Shader::Ampere::Instruction*>(
        fastmem_base + shader_cpu_va + header_size);
    Shader::Ampere::ProgramCaptureState capture{};
    cap.native_code.reserve(256);
    const u32 max_insns = Shader::Ampere::ProgramCaptureState::MaximumInstructions;
    bool completed = false;
    for (u32 idx = 0; idx < max_insns; ++idx) {
        const Shader::Ampere::Instruction insn = native_base[idx];
        cap.native_code.push_back(insn);
        const auto res = capture.Observe(insn, idx);
        if (res == Shader::Ampere::ProgramCaptureState::Result::Complete) {
            completed = true;
            break;
        }
        if (res == Shader::Ampere::ProgramCaptureState::Result::InvalidTarget) {
            std::snprintf(cap.error, sizeof(cap.error), "capture invalid target at insn %u", idx);
            return cap;
        }
    }
    if (!completed || cap.native_code.empty()) {
        std::snprintf(cap.error, sizeof(cap.error), "capture incomplete (%zu insns)", cap.native_code.size());
        return cap;
    }
    if (!env_ctx || env_ctx->is_proprietary_driver) {
        cap.ok = true;
        return cap;
    }
    // Canonicalize open-source Mesa NVK (nak) SM86 encodings to match LowerToMaxwell expectations:
    // 1. Unused carry-in predicate fields when .X (bit 74) is 0 (nak leaves 0 vs !PT/!UPT all-1s).
    // 2. Global load/store via default memory descriptor desc[URZ][Ra.64] and .STRONG.GPU (order 7).
    // 3. 32-bit I2F.F32.{U,S}32 encoded with opcode 0x306/0xd06 instead of I2FP 0x245/0xc45.
    for (auto& insn : cap.native_code) {
        const u32 op = insn.Bits(0, 12);
        if (op == 0x305U && insn.Bits(24, 8) == 0U && (insn.words[3] & 0xc00001ffU) == 0U) {
            insn.words[2] = CanonicalF2IRegisterMode(insn.words[2], is_compute, env_ctx->f2i_nan_indefinite);
            continue;
        }
        if (op == 0x355U && insn.Bits(16, 8) == 0xffU) {
            // BMOV.32.CLEAR RZ, Bn: convergence barrier clear (no-op like BSSY/BSYNC/WARPSYNC 0x948).
            insn.words[0] = (insn.words[0] & ~0xfffU) | 0x948U;
            continue;
        }
        if (op == 0x306U && (insn.words[2] & ~(0x400U | 0xc000U)) == 0x00201000U &&
            (insn.words[1] & ~0xffU) == 0U && insn.Bits(24, 8) == 0U) {
            insn.words[0] = (insn.words[0] & ~0xfffU) | 0x245U;
            continue;
        }
        if (op == 0xd06U && (insn.words[2] & ~(0x400U | 0xc000U)) == 0x08201000U &&
            (insn.words[1] & ~0xffU) == 0U && insn.Bits(24, 8) == 0U) {
            insn.words[0] = (insn.words[0] & ~0xfffU) | 0xc45U;
            continue;
        }
        if (op == 0x986U) {
            const u32 ur = insn.Bits(64, 6);
            const u32 ra = insn.Bits(24, 8);
            const bool has_ra64 = (insn.words[2] & 0x04000000U) != 0U;
            if (ur == 0x3fU && has_ra64 && (insn.words[2] & 0x100U) != 0U) {
                insn.words[0] = (insn.words[0] & ~0xfffU) | 0x386U;
                insn.words[2] = 0x0010a100U | (insn.words[2] & 0xe00U);
                continue;
            }
            if (ra < 246U && (ra & 1U) == 0U && (insn.words[2] & 0x8000U) == 0U &&
                (insn.words[2] & 0x0c000000U) == 0x0c000000U &&
                (insn.words[2] & ~(0x3fU | 0xf000U | 0xe00U)) == 0x0c100100U) {
                insn.words[2] = (insn.words[2] & ~0xf000U) | 0x1000U;
            } else if ((insn.words[2] & 0xf000U) == 0xe000U) {
                insn.words[2] = (insn.words[2] & ~0xf000U) | 0xa000U;
            }
            continue;
        }
        if (op == 0x981U) {
            const u32 ur = insn.Bits(32, 6);
            const u32 ra = insn.Bits(24, 8);
            const bool has_ra64 = (insn.words[2] & 0x04000000U) != 0U;
            if (ur == 0x3fU && insn.Bits(38, 2) == 0U && has_ra64 && (insn.words[2] & 0x100U) != 0U) {
                const bool strong = insn.Bits(77, 4) == 7U;
                insn.words[0] = (insn.words[0] & ~0xfffU) | 0x381U;
                insn.words[1] &= ~0xffU;
                insn.words[2] =
                    0x001e8100U | (insn.words[2] & (0xe00U | 0xfU)) | (strong ? 0x2000U : 0U);
                continue;
            }
            if (ra < 246U && (ra & 1U) == 0U && (insn.words[2] & 0x8000U) == 0U &&
                (insn.words[2] & 0x0c000000U) == 0x0c000000U &&
                insn.words[2] != 0x0c1ebd00U &&
                (insn.words[2] & ~(0x3fU | 0xf000U | 0xe00U)) == 0x0c1e0100U) {
                insn.words[2] = (insn.words[2] & ~0xf000U) | 0x1000U;
            }
            continue;
        }
        if ((insn.words[2] & 0x400U) != 0U) continue;
        switch (op) {
        case 0x224: case 0x424: case 0x624: case 0x824:
        case 0xa24: case 0xc24: case 0xe24:
        case 0x225: case 0x227: case 0x625: case 0x825: case 0x827: case 0xa27:
        case 0x2a4: case 0x4a4: case 0x6a4: case 0x8a4: case 0xaa4:
            if ((insn.words[2] & 0x07800000U) == 0U) {
                insn.words[2] |= 0x07800000U;
            }
            break;
        case 0x2a5: case 0x8a5:
            if ((insn.words[2] & 0x0f800000U) == 0U) {
                insn.words[2] |= 0x0f800000U;
            }
            break;
        case 0x210: case 0x410: case 0x610: case 0x810: case 0xa10: case 0xc10:
            if ((insn.words[2] & 0x07800000U) == 0U) insn.words[2] |= 0x07800000U;
            if ((insn.words[2] & 0x0001e000U) == 0U) insn.words[2] |= 0x0001e000U;
            break;
        default:
            break;
        }
    }
    // 4. Mesa NVK loads 16-byte SSBO descriptors {u64 addr, u32 size, u32 zero} with LDG.E.128;
    //    when the upper 64 bits (Rd+2, Rd+3) are dead across the program, narrow in-place to
    //    LDG.E.64 so GlobalMemoryToStorageBufferPass tracks the indirect SSBO pointer natively.
    for (size_t idx = 0; idx < cap.native_code.size(); ++idx) {
        auto& insn = cap.native_code[idx];
        const u32 op = insn.Bits(0, 12);
        if ((op == 0x381U || op == 0x981U) && insn.Bits(73, 3) == 6U) {
            const u32 rd = insn.Bits(16, 8);
            if (rd < 244U && (rd & 3U) == 0U) {
                bool upper_used = false;
                for (size_t j = 0; j < cap.native_code.size() && !upper_used; ++j) {
                    if (j == idx) continue;
                    const auto& o = cap.native_code[j];
                    const u32 oop = o.Bits(0, 12);
                    const u32 r24 = o.Bits(24, 8);
                    const u32 r64 = o.Bits(64, 8);
                    if (r24 == rd + 2U || r24 == rd + 3U || r64 == rd + 2U || r64 == rd + 3U) {
                        upper_used = true;
                        break;
                    }
                    const bool has_reg32 = (o.Bits(9, 3) == 1U) || oop == 0x386U || oop == 0x986U ||
                                           oop == 0x387U || oop == 0x987U || oop == 0x388U ||
                                           oop == 0x988U || oop == 0x9a8U || oop == 0x99cU ||
                                           oop == 0xb9bU || oop == 0x322U || oop == 0x589U ||
                                           oop == 0x361U || oop == 0xb60U || oop == 0xf60U ||
                                           oop == 0xb63U || oop == 0xf63U || oop == 0x364U ||
                                           oop == 0x367U || oop == 0xb66U || oop == 0xf66U ||
                                           oop == 0xb6cU || oop == 0xf6cU;
                    // HMMA.16816 (0x23c, bit 75 == 1) reads 4 registers Ra..Ra+3 from r24;
                    // texture/surface/gather ops can also consume 3-4 consecutive coords from r24.
                    if ((oop == 0x23cU && o.Bits(75, 1) == 1U && r24 == rd) ||
                        ((oop == 0x361U || oop == 0xb60U || oop == 0xf60U || oop == 0xb63U ||
                          oop == 0xf63U || oop == 0x364U || oop == 0x367U || oop == 0xb66U ||
                          oop == 0xf66U || oop == 0xb6cU || oop == 0xf6cU) &&
                         r24 == rd)) {
                        upper_used = true;
                        break;
                    }
                    if (has_reg32) {
                        const u32 r32 = o.Bits(32, 8);
                        if (r32 == rd + 2U || r32 == rd + 3U) {
                            upper_used = true;
                            break;
                        }
                        if (((oop == 0x386U || oop == 0x986U || oop == 0x387U || oop == 0x987U ||
                              oop == 0x388U || oop == 0x988U) &&
                             o.Bits(73, 3) == 6U && r32 == rd) ||
                            ((oop == 0x99cU || oop == 0xb9bU || oop == 0x322U) && r32 == rd)) {
                            upper_used = true;
                            break;
                        }
                    }
                }
                if (!upper_used) {
                    insn.words[2] = (insn.words[2] & ~0xe00U) | 0xa00U; // .128 (6) -> .64 (5)
                }
            }
        }
    }
    cap.ok = true;
    return cap;
}

// Straight-line predication expands to a separate branch per instruction.
// Only extend through instructions whose Maxwell translations cannot write
// predicates. Flag writes are independent of a plain predicate test.
static bool PreservesPredicate(Shader::Maxwell::Opcode op) {
    using Shader::Maxwell::Opcode;
    switch (op) {
    case Opcode::IADD_reg:
    case Opcode::IADD32I:
    case Opcode::ISCADD_reg:
    case Opcode::IMAD_reg:
    case Opcode::XMAD_reg:
    case Opcode::XMAD_imm:
    case Opcode::MOV_reg:
    case Opcode::MOV32I:
    case Opcode::MOV_cbuf:
    case Opcode::LDG:
    case Opcode::LDS:
    case Opcode::STG:
    case Opcode::STL:
    case Opcode::STS:
    case Opcode::SHL_imm:
    case Opcode::SHR_imm:
    case Opcode::LOP32I:
        return true;
    default:
        return false;
    }
}

static bool IsPredicatedInstruction(const Shader::Maxwell::Flow::Block& guard) {
    using Shader::Maxwell::Flow::EndClass;
    if (!guard.begin.IsVirtual() || guard.end != guard.begin || guard.end_class != EndClass::Branch ||
        guard.cond.GetFlowTest() != Shader::IR::FlowTest::T ||
        guard.cond.GetPred().first == Shader::IR::Pred::PT || !guard.branch_true || !guard.branch_false)
        return false;
    const auto& body = *guard.branch_true;
    return !body.begin.IsVirtual() && body.begin.Virtual() == guard.begin && body.end == body.begin + 1 &&
           body.end_class == EndClass::Branch && body.cond == Shader::IR::Condition{true} &&
           !body.branch_false && body.branch_true == guard.branch_false;
}

static void MergePredicatedInstructions(Shader::Maxwell::Flow::CFG& cfg, MariachiiShaderEnv& env) {
    using Shader::Maxwell::Flow::Block;
    for (auto& fn : cfg.Functions()) {
        // Wait until all branch targets are known. Any other entry into a
        // guard or its body must still be able to start at that instruction.
        Common::unordered_map<const Block*, uint32_t> incoming;
        incoming.reserve(fn.blocks.size());
        for (const auto& b : fn.blocks) {
            if (b.branch_true) ++incoming[b.branch_true];
            if (b.branch_false) ++incoming[b.branch_false];
            if (b.return_block) ++incoming[b.return_block];
            for (const auto& edge : b.indirect_branches) ++incoming[edge.block];
            if (b.begin == fn.entrypoint || b.begin == fn.entrypoint.Virtual()) ++incoming[&b];
        }
        for (auto& guard : fn.blocks) {
            if (!IsPredicatedInstruction(guard) || incoming[guard.branch_true] != 1) continue;
            auto& body = *guard.branch_true;
            auto last = body.begin;
            for (;;) {
                auto* next = guard.branch_false;
                if (next->begin != body.end.Virtual() || next->cond != guard.cond ||
                    !IsPredicatedInstruction(*next) || incoming[next] != 2 ||
                    incoming[next->branch_true] != 1 ||
                    !PreservesPredicate(Shader::Maxwell::Decode(env.ReadInstruction(last.Offset()))))
                    break;

                // Both incoming edges move together. The next join retains
                // its predecessor count, and memory operations stay guarded.
                auto* tail = next->branch_true;
                last = tail->begin;
                body.end = tail->end;
                guard.branch_false = body.branch_true = next->branch_false;
                fn.blocks.erase(fn.blocks.iterator_to(*tail));
                fn.blocks.erase(fn.blocks.iterator_to(*next));
            }
        }
    }
}

struct TranslatedStage {
    Shader::ObjectPool<Shader::IR::Inst> inst_pool{8192};
    Shader::ObjectPool<Shader::IR::Block> block_pool{256};
    Shader::IR::Program program;
    uint32_t env_cbuf_mask = 0;
    uint32_t env_cbuf_end[18]{};
};

static bool TranslateStage(std::optional<TranslatedStage>& ir, Switch2SpirvOutput& out,
                           const uint8_t* fastmem_base, uint64_t shader_cpu_va, uint64_t shader_gpu_va,
                           uint32_t stage, const ShaderEnvContext* env_ctx,
                           std::vector<CachedEnvProbe>* probe_log, const CapturedAmpereStage* pre_cap) {
    if (!pre_cap && (!fastmem_base || shader_cpu_va < 0x100000ULL || shader_cpu_va >= 0x4000000000ULL)) {
        std::snprintf(out.error, sizeof(out.error), "invalid shader_cpu_va");
        return false;
    }

    try {
        const bool is_compute = (stage == 6);
        if (env_ctx != nullptr && env_ctx->is_maxwell_sass) {
            if (!fastmem_base || shader_cpu_va < 0x100000ULL || shader_cpu_va >= 0x4000000000ULL) {
                std::snprintf(out.error, sizeof(out.error), "invalid maxwell shader_cpu_va");
                return false;
            }
            Shader::ProgramHeader sph{};
            if (!is_compute) {
                std::memcpy(&sph, fastmem_base + shader_cpu_va, sizeof(sph));
            }
            // Maxwell SM53 places an 8-byte scheduling control word at every 32-byte-aligned
            // GPU VA (Shader::Maxwell::Location skips address % 32 == 0). Graphics SPH headers
            // are placed at ...30 so header + 0x50 = ...80 is 32-byte aligned; using the 4 GiB
            // program-region base preserves both 32-byte bundle alignment and BRX/BRA.ABS offsets.
            const bool has_gpu_va = (shader_gpu_va != 0ull);
            const uint64_t prog_base = has_gpu_va ? (shader_gpu_va & ~0xFFFFFFFFULL) : 0ull;
            const u32 prog_off = has_gpu_va ? static_cast<u32>(shader_gpu_va - prog_base) : 0u;
            const u32 start_addr = prog_off + (is_compute ? 0U : 0x50U);
            const u32 tex_buf = (env_ctx->has_tex_cb_slot) ? env_ctx->tex_cb_slot : 2U;
            const u32 cbuf_st = (stage == 5) ? 1u : ((stage == 4) ? 2u : ((stage == 2) ? 3u : ((stage == 3) ? 4u : 0u)));
            const size_t max_lim = std::min<size_t>(0x100000u, static_cast<size_t>(0x4000000000ULL - shader_cpu_va));
            MariachiiShaderEnv env({}, sph, ToLichiiStage(stage), start_addr, tex_buf,
                                   env_ctx, cbuf_st, probe_log, true,
                                   fastmem_base + shader_cpu_va, max_lim, prog_base, prog_off, has_gpu_va);

            Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block_pool{256};
            Shader::HostTranslateInfo host_info{};
            host_info.support_float64 = true;
            host_info.support_float16 = true;
            host_info.support_int64 = true;
            host_info.needs_demote_reorder = false;
            host_info.support_snorm_render_buffer = true;
            host_info.support_viewport_index_layer = true;
            host_info.min_ssbo_alignment = 16;
            host_info.max_compute_shared_memory_size = g_host_max_shared_mem;
            host_info.support_geometry_shader_passthrough = false;
            host_info.support_conditional_barrier = true;
            host_info.support_byte_addressed_r16 = true;

            Shader::Maxwell::Flow::CFG cfg(env, flow_block_pool, Shader::Maxwell::Location{env.StartAddress()});
            ir.emplace();
            ir->program = Shader::Maxwell::TranslateProgram(ir->inst_pool, ir->block_pool, env, cfg, host_info);
            ir->env_cbuf_mask = env.ReadCbufMask();
            env.CopyReadCbufEnds(ir->env_cbuf_end);
            Shader::Optimization::VerificationPass(ir->program);
            return true;
        }
        const uint32_t header_size = is_compute ? 0U : 128U;
        CapturedAmpereStage local_cap{};
        const CapturedAmpereStage* cap = pre_cap;
        if (cap == nullptr) {
            local_cap = CaptureAmpereStage(fastmem_base, shader_cpu_va, is_compute, env_ctx);
            if (!local_cap.ok) {
                std::snprintf(out.error, sizeof(out.error), "%s", local_cap.error);
                return false;
            }
            cap = &local_cap;
        }
        const Shader::ProgramHeader& sph = cap->sph;
        const auto& native_code = cap->native_code;
        out.native_insns = static_cast<uint32_t>(native_code.size());

        const std::vector<u32> verified_traps = CollectNativeTrapOffsets(native_code);
        Shader::Ampere::LoweringOptions opts{};
        opts.geometry = (stage == 4);
        opts.tensor = is_compute || g_host_coop_hmma_16x8x16 || g_host_coop_hmma_16x16x16;
        opts.compute = is_compute;
        if (is_compute && env_ctx != nullptr && env_ctx->workgroup_size[0] > 0 &&
            env_ctx->workgroup_size[1] > 0 && env_ctx->workgroup_size[2] > 0) {
            const uint64_t wg_threads = uint64_t{env_ctx->workgroup_size[0]} *
                                        uint64_t{env_ctx->workgroup_size[1]} *
                                        uint64_t{env_ctx->workgroup_size[2]};
            opts.single_warp = (wg_threads <= 32ull);
        }
        for (const auto& ni : native_code) {
            if (ni.Bits(0, 12) == 0x23cu) {
                out.uses_hmma = true;
                break;
            }
        }
        opts.native_code_address = shader_gpu_va + header_size;
        opts.verified_traps = verified_traps;
        if (stage == 2) opts.tessellation_stage = Shader::Ampere::TessellationStage::Control;
        else if (stage == 3) opts.tessellation_stage = Shader::Ampere::TessellationStage::Evaluation;

        auto lowered = Shader::Ampere::LowerToMaxwell(native_code, opts);
        if (!lowered) {
            const size_t fail_idx = lowered.error_offset / 16u;
            if (fail_idx < native_code.size()) {
                const auto& fi = native_code[fail_idx];
                std::snprintf(out.error, sizeof(out.error),
                              "lower failed at +0x%x [%08x %08x %08x %08x]: %.64s",
                              lowered.error_offset, fi.words[0], fi.words[1], fi.words[2], fi.words[3],
                              lowered.error.data());
            } else {
                std::snprintf(out.error, sizeof(out.error), "lower failed at +0x%x: %.80s",
                              lowered.error_offset, lowered.error.data());
            }
            return false;
        }
        out.lowered_insns = static_cast<uint32_t>(lowered.instructions.size());
        ResolveVectorTexSources(native_code, lowered);

        std::vector<u64> lowered_code(sizeof(sph) / sizeof(u64), 0ULL);
        std::memcpy(lowered_code.data(), &sph, sizeof(sph));
        for (const u64 insn : lowered.instructions) {
            if ((lowered_code.size() * sizeof(u64)) % 32 == 0) {
                lowered_code.push_back(0ULL);
            }
            lowered_code.push_back(insn);
        }
        lowered_code.push_back(0ULL);
        Shader::Ampere::AppendNativeAddressMap(lowered_code, lowered.source_instruction_offsets);

        const u32 tex_buf = (lowered.required_texture_buffer != ~0U) ? lowered.required_texture_buffer : ((env_ctx && env_ctx->has_tex_cb_slot) ? env_ctx->tex_cb_slot : 2U);
        const u32 cbuf_st = (stage == 5) ? 1u : ((stage == 4) ? 2u : ((stage == 2) ? 3u : ((stage == 3) ? 4u : 0u)));
        MariachiiShaderEnv env(std::move(lowered_code), sph, ToLichiiStage(stage), 0x50U, tex_buf,
                               env_ctx, cbuf_st, probe_log);

        Shader::ObjectPool<Shader::Maxwell::Flow::Block> flow_block_pool{256};
        Shader::HostTranslateInfo host_info{};
        host_info.support_float64 = true;
        host_info.support_float16 = true;
        host_info.support_int64 = true;
        host_info.needs_demote_reorder = false;
        host_info.support_snorm_render_buffer = true;
        host_info.support_viewport_index_layer = true;
        host_info.min_ssbo_alignment = 16;
        host_info.max_compute_shared_memory_size = g_host_max_shared_mem;
        host_info.support_geometry_shader_passthrough = false;
        host_info.support_conditional_barrier = true;
        host_info.support_byte_addressed_r16 = true;

        Shader::Maxwell::Flow::CFG cfg(env, flow_block_pool, Shader::Maxwell::Location{env.StartAddress()});
        if (is_compute) MergePredicatedInstructions(cfg, env);
        ir.emplace();
        ir->program = Shader::Maxwell::TranslateProgram(ir->inst_pool, ir->block_pool, env, cfg, host_info);
        ir->env_cbuf_mask = env.ReadCbufMask();
        env.CopyReadCbufEnds(ir->env_cbuf_end);
        Shader::Optimization::VerificationPass(ir->program);
        return true;
    } catch (const std::exception& e) {
        std::snprintf(out.error, sizeof(out.error), "exception: %.100s", e.what());
    } catch (...) {
        std::snprintf(out.error, sizeof(out.error), "unknown exception");
    }
    return false;
}

static void InjectTessPointMode(std::vector<uint32_t>& spv) {
    if (spv.size() < 8u || spv[0] != 0x07230203u) return;
    uint32_t entry_id = 0u;
    size_t insert_pos = 0u;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) return;
        if (op == 15u /*OpEntryPoint*/ && wc >= 3u) {
            entry_id = spv[i + 2u];
            insert_pos = i + wc;
        } else if (op == 16u /*OpExecutionMode*/ && wc >= 3u && spv[i + 1u] == entry_id) {
            if (spv[i + 2u] == static_cast<uint32_t>(spv::ExecutionMode::PointMode)) return;
            insert_pos = i + wc;
        } else if (op == 54u /*OpFunction*/ || op == 71u /*OpDecorate*/ || op == 59u /*OpVariable*/) {
            break;
        }
        i += wc;
    }
    if (entry_id != 0u && insert_pos != 0u) {
        const uint32_t insn[3] = {
            (3u << 16) | static_cast<uint32_t>(spv::Op::OpExecutionMode),
            entry_id,
            static_cast<uint32_t>(spv::ExecutionMode::PointMode),
        };
        spv.insert(spv.begin() + static_cast<ptrdiff_t>(insert_pos), insn, insn + 3);
    }
}

static Switch2SpirvOutput CompileSwitch2StageInternal(const uint8_t* fastmem_base, uint64_t shader_cpu_va,
                                                      uint64_t shader_gpu_va, uint32_t stage,
                                                      Shader::Backend::Bindings& bindings,
                                                      const Shader::VaryingState* prev_stores = nullptr,
                                                      Shader::VaryingState* out_stores = nullptr,
                                                      const ShaderEnvContext* env_ctx = nullptr,
                                                      uint32_t* out_frag_color_mask = nullptr,
                                                      bool is_last_pre_raster = true,
                                                      std::vector<CachedEnvProbe>* probe_log = nullptr,
                                                      const CapturedAmpereStage* pre_cap = nullptr,
                                                      TranslatedStage* ready = nullptr,
                                                      const Shader::Info* consumer = nullptr,
                                                      bool pack_inputs = false,
                                                      bool pack_outputs = false,
                                                      const Shader::InputTopology* override_input_topo = nullptr,
                                                      const std::map<Shader::IR::Attribute, Shader::IR::Attribute>* prev_legacy_map = nullptr,
                                                      std::map<Shader::IR::Attribute, Shader::IR::Attribute>* out_legacy_map = nullptr) {
    Switch2SpirvOutput out{};
    std::optional<TranslatedStage> local;
    if (!ready) {
        if (!TranslateStage(local, out, fastmem_base, shader_cpu_va, shader_gpu_va, stage,
                            env_ctx, probe_log, pre_cap)) return out;
        ready = &*local;
    }
    try {
        auto& program = ready->program;
        if (consumer || (stage == 4u && !local)) {
            geometry::Prune(program.info.stores, consumer);
        }

        // General IR detection of pointer-list constant scatter-fill vertex shaders (e.g. GPU indirect draw record reset):
        // Reads a 64-bit GPU pointer per gl_VertexID from SSBO[0] and writes immediate 32-bit constants to ptr + small_offset.
        if (stage == 1u && program.info.stores_global_memory &&
            program.info.storage_buffers_descriptors.size() == 1u &&
            program.info.storage_buffers_descriptors[0].indirect_offset == ~0u &&
            program.info.image_descriptors.empty() && program.info.image_buffer_descriptors.empty()) {
            bool ok_fill = true;
            uint32_t word_mask = 0u;
            uint32_t fill_words[16]{};
            const Shader::IR::Inst* common_load = nullptr;

            auto trace_load64 = [](const Shader::IR::Value& v, int depth, auto& self) -> const Shader::IR::Inst* {
                if (v.IsImmediate() || depth > 8) return nullptr;
                const Shader::IR::Inst* in = v.InstRecursive();
                switch (in->GetOpcode()) {
                case Shader::IR::Opcode::LoadStorage64:
                    return (in->Arg(0).IsImmediate() && in->Arg(0).U32() == 0u) ? in : nullptr;
                case Shader::IR::Opcode::PackUint2x32:
                    return self(in->Arg(0), depth + 1, self);
                case Shader::IR::Opcode::CompositeConstructU32x2: {
                    const auto* a = self(in->Arg(0), depth + 1, self);
                    const auto* b = self(in->Arg(1), depth + 1, self);
                    return (a != nullptr && a == b) ? a : nullptr;
                }
                case Shader::IR::Opcode::CompositeExtractU32x2:
                    return self(in->Arg(0), depth + 1, self);
                default:
                    return nullptr;
                }
            };

            auto uses_vertex_id_stride8 = [](const Shader::IR::Value& v, int depth, auto& self) -> bool {
                if (v.IsImmediate() || depth > 8) return false;
                const Shader::IR::Inst* in = v.InstRecursive();
                switch (in->GetOpcode()) {
                case Shader::IR::Opcode::ShiftLeftLogical32:
                    if (in->Arg(1).IsImmediate() && in->Arg(1).U32() == 3u && !in->Arg(0).IsImmediate()) {
                        const Shader::IR::Inst* src = in->Arg(0).InstRecursive();
                        if (src->GetOpcode() == Shader::IR::Opcode::GetAttributeU32 &&
                            src->Arg(0).IsImmediate() &&
                            src->Arg(0).Attribute() == Shader::IR::Attribute::VertexId) {
                            return true;
                        }
                    }
                    return false;
                case Shader::IR::Opcode::IMul32:
                    for (int k = 0; k < 2; ++k) {
                        if (in->Arg(k ^ 1).IsImmediate() && in->Arg(k ^ 1).U32() == 8u && !in->Arg(k).IsImmediate()) {
                            const Shader::IR::Inst* src = in->Arg(k).InstRecursive();
                            if (src->GetOpcode() == Shader::IR::Opcode::GetAttributeU32 &&
                                src->Arg(0).IsImmediate() &&
                                src->Arg(0).Attribute() == Shader::IR::Attribute::VertexId) {
                                return true;
                            }
                        }
                    }
                    return false;
                case Shader::IR::Opcode::IAdd32:
                case Shader::IR::Opcode::ISub32:
                    return self(in->Arg(0), depth + 1, self) || self(in->Arg(1), depth + 1, self);
                default:
                    return false;
                }
            };

            for (const Shader::IR::Block* blk : program.blocks) {
                for (const Shader::IR::Inst& inst : blk->Instructions()) {
                    const auto op = inst.GetOpcode();
                    if (op == Shader::IR::Opcode::WriteGlobal32) {
                        const Shader::IR::Value addr = inst.Arg(0);
                        const Shader::IR::Value val = inst.Arg(1);
                        if (!val.IsImmediate() || addr.IsImmediate()) { ok_fill = false; break; }
                        uint64_t off = 0;
                        Shader::IR::Value base_val = addr;
                        const Shader::IR::Inst* a_inst = addr.InstRecursive();
                        if (a_inst->GetOpcode() == Shader::IR::Opcode::IAdd64) {
                            if (a_inst->Arg(1).IsImmediate()) {
                                off = a_inst->Arg(1).U64();
                                base_val = a_inst->Arg(0);
                            } else if (a_inst->Arg(0).IsImmediate()) {
                                off = a_inst->Arg(0).U64();
                                base_val = a_inst->Arg(1);
                            } else {
                                ok_fill = false; break;
                            }
                        }
                        if (off >= 64u || (off & 3u) != 0u) { ok_fill = false; break; }
                        const Shader::IR::Inst* ld = trace_load64(base_val, 0, trace_load64);
                        if (ld == nullptr) { ok_fill = false; break; }
                        if (common_load == nullptr) common_load = ld;
                        else if (common_load != ld) { ok_fill = false; break; }
                        const uint32_t widx = static_cast<uint32_t>(off >> 2);
                        word_mask |= (1u << widx);
                        fill_words[widx] = val.U32();
                    } else if (op == Shader::IR::Opcode::WriteGlobalU8 || op == Shader::IR::Opcode::WriteGlobalS8 ||
                               op == Shader::IR::Opcode::WriteGlobalU16 || op == Shader::IR::Opcode::WriteGlobalS16 ||
                               op == Shader::IR::Opcode::WriteGlobal64 || op == Shader::IR::Opcode::WriteGlobal128 ||
                               op == Shader::IR::Opcode::WriteStorageU8 || op == Shader::IR::Opcode::WriteStorageS8 ||
                               op == Shader::IR::Opcode::WriteStorageU16 || op == Shader::IR::Opcode::WriteStorageS16 ||
                               op == Shader::IR::Opcode::WriteStorage32 || op == Shader::IR::Opcode::WriteStorage64 ||
                               op == Shader::IR::Opcode::WriteStorage128 || op == Shader::IR::Opcode::GlobalAtomicIAdd32 ||
                               op == Shader::IR::Opcode::GlobalAtomicCompareExchange32 ||
                               op == Shader::IR::Opcode::StorageAtomicIAdd32) {
                        ok_fill = false;
                        break;
                    }
                }
                if (!ok_fill) break;
            }
            if (ok_fill && common_load != nullptr && word_mask != 0u &&
                ((word_mask + 1u) & word_mask) == 0u &&
                uses_vertex_id_stride8(common_load->Arg(1), 0, uses_vertex_id_stride8)) {
                const uint32_t nwords = static_cast<uint32_t>(__builtin_popcount(word_mask));
                out.ptr_list_fill.valid = true;
                out.ptr_list_fill.cbuf_index = program.info.storage_buffers_descriptors[0].cbuf_index;
                out.ptr_list_fill.cbuf_offset = program.info.storage_buffers_descriptors[0].cbuf_offset;
                out.ptr_list_fill.stride = 8u;
                out.ptr_list_fill.word_count = nwords;
                for (uint32_t w = 0; w < nwords; ++w) out.ptr_list_fill.words[w] = fill_words[w];
                // The pointer list itself is read-only; do not let AddNVNStorageBuffers mark it as GPU-written.
                program.info.storage_buffers_descriptors[0].is_written = false;
            }
        }

        // General IR detection of compute descriptor-table batch copy/fill kernels:
        // Each workgroup reads a fixed-stride descriptor from c[base_cb][wg_id * stride]
        // (optionally overflowing sequentially to c[overflow_cb][(wg_id - overflow_wg) * stride])
        // with {u64 dst_va, u64 src_va_or_fill_u32, u32 count, u32 op}, and performs only
        // unmodified copy (load -> store) and/or constant fill (fill_u32 -> store) operations.
        if (stage == 6u &&
            program.info.texture_descriptors.empty() &&
            program.info.image_descriptors.empty() &&
            program.info.texture_buffer_descriptors.empty() &&
            program.info.image_buffer_descriptors.empty() &&
            (!program.info.storage_buffers_descriptors.empty() || program.info.stores_global_memory)) {
            struct ValId {
                uint64_t hi = 0; // 0 = inst ptr, 1 = u32 imm, 2 = u64 imm, 3 = u1 imm, 4 = other
                uint64_t lo = 0;
                bool operator==(const ValId& o) const noexcept { return hi == o.hi && lo == o.lo; }
                bool operator<(const ValId& o) const noexcept { return (hi != o.hi) ? (hi < o.hi) : (lo < o.lo); }
            };
            auto make_val_id = [](const Shader::IR::Value& v) -> ValId {
                if (v.IsImmediate()) {
                    switch (v.Type()) {
                    case Shader::IR::Type::U32: return {1u, static_cast<uint64_t>(v.U32())};
                    case Shader::IR::Type::U64: return {2u, v.U64()};
                    case Shader::IR::Type::U1:  return {3u, v.U1() ? 1u : 0u};
                    default:                    return {4u, 0u};
                    }
                }
                return {0u, reinterpret_cast<uintptr_t>(v.InstRecursive())};
            };
            struct PredKey {
                Shader::IR::Opcode op = Shader::IR::Opcode::Void;
                ValId a0{};
                ValId a1{};
                bool valid() const noexcept { return op != Shader::IR::Opcode::Void; }
                bool operator==(const PredKey& o) const noexcept {
                    return op == o.op && a0 == o.a0 && a1 == o.a1;
                }
            };
            struct PredFact {
                PredKey key{};
                bool val = false;
            };
            constexpr size_t kMaxPredFacts = 16;
            struct PredFactSet {
                PredFact items[kMaxPredFacts]{};
                size_t count = 0;

                int find(const PredKey& k) const noexcept {
                    for (size_t i = 0; i < count; ++i) {
                        if (items[i].key == k) return static_cast<int>(i);
                    }
                    return -1;
                }
                bool contradicts(const PredFact& f) const noexcept {
                    if (!f.key.valid()) return false;
                    const int idx = find(f.key);
                    return idx >= 0 && items[idx].val != f.val;
                }
                void add(const PredFact& f) noexcept {
                    if (!f.key.valid()) return;
                    const int idx = find(f.key);
                    if (idx >= 0) return;
                    if (count < kMaxPredFacts) {
                        items[count++] = f;
                    }
                }
                void merge_from(const PredFactSet& o) noexcept {
                    for (size_t i = 0; i < o.count; ++i) {
                        add(o.items[i]);
                    }
                }
            };
            auto canon_pred = [&](const Shader::IR::Value& cond, PredKey* out_key, bool* out_val) -> bool {
                bool neg = false;
                Shader::IR::Value cur = cond;
                for (int d = 0; d < 12; ++d) {
                    if (cur.IsImmediate()) return false;
                    const Shader::IR::Inst* in = cur.InstRecursive();
                    const auto op = in->GetOpcode();
                    if (op == Shader::IR::Opcode::ConditionRef) {
                        cur = in->Arg(0);
                        continue;
                    }
                    if (op == Shader::IR::Opcode::LogicalNot) {
                        neg = !neg;
                        cur = in->Arg(0);
                        continue;
                    }
                    switch (op) {
                    case Shader::IR::Opcode::IEqual:
                        neg = !neg;
                        [[fallthrough]];
                    case Shader::IR::Opcode::INotEqual: {
                        ValId a0 = make_val_id(in->Arg(0));
                        ValId a1 = make_val_id(in->Arg(1));
                        if ((a0.hi != 0u && a1.hi == 0u) || (a0.hi == a1.hi && a1 < a0)) {
                            std::swap(a0, a1);
                        }
                        *out_key = {Shader::IR::Opcode::INotEqual, a0, a1};
                        *out_val = !neg;
                        return true;
                    }
                    case Shader::IR::Opcode::ULessThan:
                        neg = !neg;
                        [[fallthrough]];
                    case Shader::IR::Opcode::UGreaterThanEqual:
                        *out_key = {Shader::IR::Opcode::UGreaterThanEqual,
                                    make_val_id(in->Arg(0)), make_val_id(in->Arg(1))};
                        *out_val = !neg;
                        return true;
                    case Shader::IR::Opcode::UGreaterThan:
                        neg = !neg;
                        [[fallthrough]];
                    case Shader::IR::Opcode::ULessThanEqual:
                        *out_key = {Shader::IR::Opcode::UGreaterThanEqual,
                                    make_val_id(in->Arg(1)), make_val_id(in->Arg(0))};
                        *out_val = !neg;
                        return true;
                    case Shader::IR::Opcode::SLessThan:
                        neg = !neg;
                        [[fallthrough]];
                    case Shader::IR::Opcode::SGreaterThanEqual:
                        *out_key = {Shader::IR::Opcode::SGreaterThanEqual,
                                    make_val_id(in->Arg(0)), make_val_id(in->Arg(1))};
                        *out_val = !neg;
                        return true;
                    case Shader::IR::Opcode::SGreaterThan:
                        neg = !neg;
                        [[fallthrough]];
                    case Shader::IR::Opcode::SLessThanEqual:
                        *out_key = {Shader::IR::Opcode::SGreaterThanEqual,
                                    make_val_id(in->Arg(1)), make_val_id(in->Arg(0))};
                        *out_val = !neg;
                        return true;
                    default:
                        *out_key = {Shader::IR::Opcode::Identity,
                                    {0u, reinterpret_cast<uintptr_t>(in)}, {}};
                        *out_val = !neg;
                        return true;
                    }
                }
                return false;
            };

            struct IfMergeEdge {
                const Shader::IR::Block* header = nullptr;
                const Shader::IR::Block* body_exit = nullptr;
                PredFact then_fact{};
                uint32_t loop_id = 0u;
            };
            std::unordered_map<const Shader::IR::Inst*, const Shader::IR::Block*> inst_block;
            std::unordered_map<const Shader::IR::Block*, PredFactSet> block_facts;
            std::unordered_map<const Shader::IR::Block*, uint32_t> block_loop_id;
            std::unordered_map<const Shader::IR::Block*, IfMergeEdge> if_merge_map;
            bool cfg_facts_built = false;
            auto ensure_cfg_facts = [&]() {
                if (cfg_facts_built) return;
                cfg_facts_built = true;
                for (const Shader::IR::Block* blk : program.blocks) {
                    for (const Shader::IR::Inst& inst : blk->Instructions()) {
                        const auto op = inst.GetOpcode();
                        if (op == Shader::IR::Opcode::Phi ||
                            op == Shader::IR::Opcode::GetCbufU32 ||
                            op == Shader::IR::Opcode::GetCbufU32x2 ||
                            op == Shader::IR::Opcode::WriteGlobal32 ||
                            op == Shader::IR::Opcode::WriteGlobal64 ||
                            op == Shader::IR::Opcode::WriteGlobal128 ||
                            op == Shader::IR::Opcode::WriteStorage32 ||
                            op == Shader::IR::Opcode::WriteStorage64 ||
                            op == Shader::IR::Opcode::WriteStorage128) {
                            inst_block.emplace(&inst, blk);
                        }
                    }
                }
                struct SyntaxIfFrame {
                    const Shader::IR::Block* header = nullptr;
                    const Shader::IR::Block* merge = nullptr;
                    PredFact then_fact{};
                    size_t saved_facts = 0;
                    bool saved_live = true;
                    uint32_t loop_id = 0u;
                };
                struct SyntaxLoopFrame {
                    const Shader::IR::Block* merge = nullptr;
                    size_t saved_facts = 0;
                    bool saved_live = true;
                    uint32_t saved_loop_id = 0u;
                };
                PredFactSet cur_facts{};
                bool cur_live = true;
                uint32_t cur_loop_id = 0u;
                uint32_t next_loop_id = 1u;
                const Shader::IR::Block* prev_block = nullptr;
                std::vector<SyntaxIfFrame> if_stack;
                std::vector<SyntaxLoopFrame> loop_stack;
                for (const auto& node : program.syntax_list) {
                    if (node.type == Shader::IR::AbstractSyntaxNode::Type::Block && node.data.block) {
                        const Shader::IR::Block* b = node.data.block;
                        block_facts[b] = cur_facts;
                        block_loop_id[b] = cur_loop_id;
                        prev_block = b;
                    } else if (node.type == Shader::IR::AbstractSyntaxNode::Type::If) {
                        const Shader::IR::Block* body = node.data.if_node.body;
                        const Shader::IR::Block* header =
                            (body && body->ImmPredecessors().size() == 1u)
                                ? body->ImmPredecessors()[0]
                                : prev_block;
                        PredKey pk{};
                        bool pv = false;
                        PredFact tf{};
                        if (canon_pred(node.data.if_node.cond, &pk, &pv)) {
                            tf = {pk, pv};
                        }
                        if_stack.push_back({header, node.data.if_node.merge, tf,
                                            cur_facts.count, cur_live, cur_loop_id});
                        cur_facts.add(tf);
                        cur_live = true;
                        prev_block = nullptr;
                    } else if (node.type == Shader::IR::AbstractSyntaxNode::Type::EndIf) {
                        if (!if_stack.empty() && if_stack.back().merge == node.data.end_if.merge) {
                            const SyntaxIfFrame f = if_stack.back();
                            if_stack.pop_back();
                            const bool body_exited = !cur_live;
                            cur_facts.count = f.saved_facts;
                            cur_live = f.saved_live;
                            if (f.then_fact.key.valid() && f.header != nullptr && f.merge != nullptr) {
                                const auto preds = f.merge->ImmPredecessors();
                                if (body_exited || (preds.size() == 1u && preds[0] == f.header)) {
                                    // Every path in the If body returned/exited: negated predicate dominates merge.
                                    cur_facts.add({f.then_fact.key, !f.then_fact.val});
                                } else if (preds.size() == 2u) {
                                    if (preds[0] == f.header) {
                                        if_merge_map[f.merge] = {f.header, preds[1], f.then_fact, f.loop_id};
                                    } else if (preds[1] == f.header) {
                                        if_merge_map[f.merge] = {f.header, preds[0], f.then_fact, f.loop_id};
                                    }
                                }
                            }
                        }
                        prev_block = nullptr;
                    } else if (node.type == Shader::IR::AbstractSyntaxNode::Type::Loop) {
                        loop_stack.push_back({node.data.loop.merge, cur_facts.count, cur_live, cur_loop_id});
                        cur_loop_id = next_loop_id++;
                        prev_block = nullptr;
                    } else if (node.type == Shader::IR::AbstractSyntaxNode::Type::Repeat) {
                        if (!loop_stack.empty() && loop_stack.back().merge == node.data.repeat.merge) {
                            cur_facts.count = loop_stack.back().saved_facts;
                            cur_live = loop_stack.back().saved_live;
                            cur_loop_id = loop_stack.back().saved_loop_id;
                            loop_stack.pop_back();
                        }
                        prev_block = nullptr;
                    } else if (node.type == Shader::IR::AbstractSyntaxNode::Type::Return ||
                               node.type == Shader::IR::AbstractSyntaxNode::Type::Unreachable) {
                        cur_live = false;
                        prev_block = nullptr;
                    } else {
                        prev_block = nullptr;
                    }
                }
            };
            auto get_phi_edge_fact = [&](const Shader::IR::Inst* phi, size_t arm_idx,
                                         uint32_t use_loop_id, PredFact* out_fact) -> bool {
                const auto bi = inst_block.find(phi);
                if (bi == inst_block.end()) return false;
                const auto mi = if_merge_map.find(bi->second);
                if (mi == if_merge_map.end()) return false;
                if (mi->second.loop_id != 0u && mi->second.loop_id != use_loop_id) return false;
                const Shader::IR::Block* pred_blk = phi->PhiBlock(arm_idx);
                if (pred_blk == mi->second.header) {
                    *out_fact = {mi->second.then_fact.key, !mi->second.then_fact.val};
                    return true;
                }
                if (pred_blk == mi->second.body_exit) {
                    *out_fact = mi->second.then_fact;
                    return true;
                }
                return false;
            };
            auto get_inst_facts = [&](const Shader::IR::Inst* inst, PredFactSet* out_facts,
                                      uint32_t* out_loop_id) {
                const auto bi = inst_block.find(inst);
                if (bi == inst_block.end()) {
                    *out_facts = {};
                    *out_loop_id = 0u;
                    return;
                }
                const auto fi = block_facts.find(bi->second);
                *out_facts = (fi != block_facts.end()) ? fi->second : PredFactSet{};
                const auto li = block_loop_id.find(bi->second);
                *out_loop_id = (li != block_loop_id.end()) ? li->second : 0u;
            };

            auto is_zero_or_undef = [](const Shader::IR::Value& v) -> bool {
                if (v.IsImmediate()) return v.Type() == Shader::IR::Type::U32 && v.U32() == 0u;
                return v.InstRecursive()->GetOpcode() == Shader::IR::Opcode::UndefU32;
            };
            auto is_wg_x = [](const Shader::IR::Value& v) -> bool {
                if (v.IsImmediate()) return false;
                const Shader::IR::Inst* in = v.InstRecursive();
                if (in->GetOpcode() == Shader::IR::Opcode::CompositeExtractU32x3 &&
                    in->Arg(1).IsImmediate() && in->Arg(1).U32() == 0u &&
                    !in->Arg(0).IsImmediate()) {
                    return in->Arg(0).InstRecursive()->GetOpcode() == Shader::IR::Opcode::WorkgroupId;
                }
                return false;
            };
            auto is_tid_x = [](const Shader::IR::Value& v, int depth, auto& self) -> bool {
                if (v.IsImmediate() || depth > 6) return false;
                const Shader::IR::Inst* in = v.InstRecursive();
                switch (in->GetOpcode()) {
                case Shader::IR::Opcode::CompositeExtractU32x3:
                    return in->Arg(1).IsImmediate() && in->Arg(1).U32() == 0u &&
                           !in->Arg(0).IsImmediate() &&
                           in->Arg(0).InstRecursive()->GetOpcode() == Shader::IR::Opcode::LocalInvocationId;
                case Shader::IR::Opcode::IAdd32:
                case Shader::IR::Opcode::ISub32:
                    return self(in->Arg(0), depth + 1, self) || self(in->Arg(1), depth + 1, self);
                case Shader::IR::Opcode::Phi:
                    for (size_t a = 0; a < in->NumArgs(); ++a) {
                        if (self(in->Arg(a), depth + 1, self)) return true;
                    }
                    return false;
                default:
                    return false;
                }
            };
            auto match_wg_base = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                     uint32_t loop_id, uint32_t* out_bias,
                                     int depth, auto& self) -> bool {
                if (depth > 8) return false;
                if (is_wg_x(v)) {
                    *out_bias = 0u;
                    return true;
                }
                if (v.IsImmediate()) return false;
                const Shader::IR::Inst* in = v.InstRecursive();
                if (in->GetOpcode() == Shader::IR::Opcode::IAdd32) {
                    for (int k = 0; k < 2; ++k) {
                        if (in->Arg(k ^ 1).IsImmediate() && is_wg_x(in->Arg(k))) {
                            const int32_t imm = static_cast<int32_t>(in->Arg(k ^ 1).U32());
                            if (imm < 0) {
                                *out_bias = static_cast<uint32_t>(-imm);
                                return true;
                            }
                        }
                    }
                } else if (in->GetOpcode() == Shader::IR::Opcode::ISub32) {
                    if (in->Arg(1).IsImmediate() && is_wg_x(in->Arg(0))) {
                        const uint32_t imm = in->Arg(1).U32();
                        if (imm > 0u) {
                            *out_bias = imm;
                            return true;
                        }
                    }
                } else if (in->GetOpcode() == Shader::IR::Opcode::Phi) {
                    bool found = false;
                    uint32_t bi = 0u;
                    for (size_t a = 0; a < in->NumArgs(); ++a) {
                        PredFact ef{};
                        const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                        if (has_ef && facts.contradicts(ef)) continue;
                        PredFactSet arm_facts = facts;
                        if (has_ef) arm_facts.add(ef);
                        uint32_t abi = 0u;
                        if (!self(in->Arg(a), arm_facts, loop_id, &abi, depth + 1, self)) return false;
                        if (!found) { bi = abi; found = true; }
                        else if (bi != abi) return false;
                    }
                    if (found) {
                        *out_bias = bi;
                        return true;
                    }
                }
                return false;
            };
            auto match_wg_scaled = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                       uint32_t loop_id, uint32_t* out_stride,
                                       uint32_t* out_field, uint32_t* out_bias,
                                       int depth, auto& self) -> bool {
                if (v.IsImmediate() || depth > 10) return false;
                const Shader::IR::Inst* in = v.InstRecursive();
                const auto op = in->GetOpcode();
                if (op == Shader::IR::Opcode::ShiftLeftLogical32 && in->Arg(1).IsImmediate()) {
                    const uint32_t sh = in->Arg(1).U32();
                    if (sh >= 4u && sh <= 6u &&
                        match_wg_base(in->Arg(0), facts, loop_id, out_bias, 0, match_wg_base)) {
                        *out_stride = 1u << sh;
                        *out_field = 0u;
                        return true;
                    }
                } else if (op == Shader::IR::Opcode::IMul32) {
                    for (int k = 0; k < 2; ++k) {
                        if (in->Arg(k ^ 1).IsImmediate()) {
                            const uint32_t mul = in->Arg(k ^ 1).U32();
                            if ((mul == 16u || mul == 24u || mul == 32u || mul == 48u || mul == 64u) &&
                                match_wg_base(in->Arg(k), facts, loop_id, out_bias, 0, match_wg_base)) {
                                *out_stride = mul;
                                *out_field = 0u;
                                return true;
                            }
                        }
                    }
                } else if (op == Shader::IR::Opcode::IAdd32) {
                    for (int k = 0; k < 2; ++k) {
                        if (in->Arg(k ^ 1).IsImmediate()) {
                            uint32_t st = 0u, fo = 0u, bi = 0u;
                            if (self(in->Arg(k), facts, loop_id, &st, &fo, &bi, depth + 1, self)) {
                                const uint32_t nfo = fo + in->Arg(k ^ 1).U32();
                                if (nfo < st && (nfo & 3u) == 0u) {
                                    *out_stride = st;
                                    *out_field = nfo;
                                    *out_bias = bi;
                                    return true;
                                }
                            }
                        }
                    }
                } else if (op == Shader::IR::Opcode::Phi) {
                    bool found = false;
                    uint32_t st = 0u, fo = 0u, bi = 0u;
                    for (size_t a = 0; a < in->NumArgs(); ++a) {
                        PredFact ef{};
                        const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                        if (has_ef && facts.contradicts(ef)) continue;
                        const auto av = in->Arg(a);
                        if (is_zero_or_undef(av)) continue;
                        PredFactSet arm_facts = facts;
                        if (has_ef) arm_facts.add(ef);
                        uint32_t ast = 0u, afo = 0u, abi = 0u;
                        if (!self(av, arm_facts, loop_id, &ast, &afo, &abi, depth + 1, self)) return false;
                        if (!found) {
                            st = ast; fo = afo; bi = abi; found = true;
                        } else if (st != ast || fo != afo || bi != abi) {
                            return false;
                        }
                    }
                    if (found) {
                        *out_stride = st;
                        *out_field = fo;
                        *out_bias = bi;
                        return true;
                    }
                } else if (op == Shader::IR::Opcode::SelectU32) {
                    const auto tv = in->Arg(1);
                    const auto fv = in->Arg(2);
                    if (is_zero_or_undef(tv)) {
                        return self(fv, facts, loop_id, out_stride, out_field, out_bias, depth + 1, self);
                    }
                    if (is_zero_or_undef(fv)) {
                        return self(tv, facts, loop_id, out_stride, out_field, out_bias, depth + 1, self);
                    }
                }
                return false;
            };

            struct DescCbufRead {
                const Shader::IR::Inst* inst;
                uint32_t cb;
                uint32_t stride;
                uint32_t field;
                uint32_t bias;
                bool is_vec2;
            };
            bool bt_ok = true;
            [[maybe_unused]] const char* bt_reject_reason = nullptr; // Development diagnostics only.
            uint32_t write_128_cnt = 0u, write_64_cnt = 0u, write_32_cnt = 0u;
            uint32_t load_cnt = 0u;
            std::vector<const Shader::IR::Inst*> cand_cbuf_reads;
            std::vector<DescCbufRead> desc_reads;
            std::vector<const Shader::IR::Inst*> all_writes;
            std::vector<const Shader::IR::Inst*> all_cmp_insts;
            std::vector<const Shader::IR::Inst*> all_mask_insts;

            for (const Shader::IR::Block* blk : program.blocks) {
                for (const Shader::IR::Inst& inst : blk->Instructions()) {
                    const auto op = inst.GetOpcode();
                    if ((op >= Shader::IR::Opcode::SharedAtomicIAdd32 &&
                         op <= Shader::IR::Opcode::StorageAtomicMaxF32x2) ||
                        op == Shader::IR::Opcode::WriteGlobalU8 || op == Shader::IR::Opcode::WriteGlobalS8 ||
                        op == Shader::IR::Opcode::WriteGlobalU16 || op == Shader::IR::Opcode::WriteGlobalS16 ||
                        op == Shader::IR::Opcode::WriteStorageU8 || op == Shader::IR::Opcode::WriteStorageS8 ||
                        op == Shader::IR::Opcode::WriteStorageU16 || op == Shader::IR::Opcode::WriteStorageS16 ||
                        op == Shader::IR::Opcode::LoadGlobalU8 || op == Shader::IR::Opcode::LoadGlobalS8 ||
                        op == Shader::IR::Opcode::LoadGlobalU16 || op == Shader::IR::Opcode::LoadGlobalS16 ||
                        op == Shader::IR::Opcode::LoadStorageU8 || op == Shader::IR::Opcode::LoadStorageS8 ||
                        op == Shader::IR::Opcode::LoadStorageU16 || op == Shader::IR::Opcode::LoadStorageS16 ||
                        op == Shader::IR::Opcode::WriteSharedU8 || op == Shader::IR::Opcode::WriteSharedU16 ||
                        op == Shader::IR::Opcode::WriteSharedU32 || op == Shader::IR::Opcode::WriteSharedU64 ||
                        op == Shader::IR::Opcode::WriteSharedU128 || op == Shader::IR::Opcode::WriteLocal ||
                        op == Shader::IR::Opcode::Barrier || op == Shader::IR::Opcode::BarrierVoteInit ||
                        op == Shader::IR::Opcode::BarrierVote) {
                        bt_ok = false;
                        break;
                    }
                    if (op == Shader::IR::Opcode::WriteGlobal128 || op == Shader::IR::Opcode::WriteStorage128) {
                        ++write_128_cnt;
                        all_writes.push_back(&inst);
                    } else if (op == Shader::IR::Opcode::WriteGlobal64 || op == Shader::IR::Opcode::WriteStorage64) {
                        ++write_64_cnt;
                        all_writes.push_back(&inst);
                    } else if (op == Shader::IR::Opcode::WriteGlobal32 || op == Shader::IR::Opcode::WriteStorage32) {
                        ++write_32_cnt;
                        all_writes.push_back(&inst);
                    } else if (op == Shader::IR::Opcode::LoadGlobal32 || op == Shader::IR::Opcode::LoadGlobal64 ||
                               op == Shader::IR::Opcode::LoadGlobal128 || op == Shader::IR::Opcode::LoadStorage32 ||
                               op == Shader::IR::Opcode::LoadStorage64 || op == Shader::IR::Opcode::LoadStorage128) {
                        ++load_cnt;
                    } else if ((op == Shader::IR::Opcode::GetCbufU32 || op == Shader::IR::Opcode::GetCbufU32x2) &&
                               inst.Arg(0).IsImmediate() && inst.Arg(0).U32() < 18u && !inst.Arg(1).IsImmediate()) {
                        cand_cbuf_reads.push_back(&inst);
                    } else if (op == Shader::IR::Opcode::ULessThan || op == Shader::IR::Opcode::SLessThan ||
                               op == Shader::IR::Opcode::UGreaterThan || op == Shader::IR::Opcode::SGreaterThan ||
                               op == Shader::IR::Opcode::ULessThanEqual || op == Shader::IR::Opcode::SLessThanEqual ||
                               op == Shader::IR::Opcode::UGreaterThanEqual || op == Shader::IR::Opcode::SGreaterThanEqual) {
                        all_cmp_insts.push_back(&inst);
                    } else if (op == Shader::IR::Opcode::BitwiseAnd32 || op == Shader::IR::Opcode::BitFieldUExtract) {
                        all_mask_insts.push_back(&inst);
                    }
                }
                if (!bt_ok) break;
            }

            if (bt_ok && !all_writes.empty() && !cand_cbuf_reads.empty() && !all_mask_insts.empty()) {
                ensure_cfg_facts();
                for (const Shader::IR::Inst* ci : cand_cbuf_reads) {
                    PredFactSet cf{};
                    uint32_t cloop = 0u;
                    get_inst_facts(ci, &cf, &cloop);
                    uint32_t st = 0u, fo = 0u, bi = 0u;
                    if (match_wg_scaled(ci->Arg(1), cf, cloop, &st, &fo, &bi, 0, match_wg_scaled)) {
                        desc_reads.push_back({ci, ci->Arg(0).U32(), st, fo, bi,
                                              ci->GetOpcode() == Shader::IR::Opcode::GetCbufU32x2});
                    }
                }
                if (desc_reads.empty()) {
#ifndef MARIACHII_PUBLIC_BUILD
                    auto refs_wg_x = [](const Shader::IR::Value& v, int depth, auto& self) -> bool {
                        if (v.IsImmediate() || depth > 8) return false;
                        const Shader::IR::Inst* in = v.InstRecursive();
                        if (in->GetOpcode() == Shader::IR::Opcode::WorkgroupId) return true;
                        for (size_t a = 0; a < in->NumArgs() && a < 4u; ++a) {
                            if (self(in->Arg(a), depth + 1, self)) return true;
                        }
                        return false;
                    };
                    bool any_wg_cb = false;
                    for (const Shader::IR::Inst* ci : cand_cbuf_reads) {
                        if (refs_wg_x(ci->Arg(1), 0, refs_wg_x)) { any_wg_cb = true; break; }
                    }
                    if (any_wg_cb) {
                        static std::atomic<uint32_t> s_bt_nodesc_logs{0};
                        if (s_bt_nodesc_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                            platform::Log(
                                "batch_transfer: rejected cs=0x%llx reason=no_desc_reads cand_cb=%zu "
                                "if_merges=%zu writes=%zu masks=%zu cmps=%zu",
                                static_cast<unsigned long long>(shader_gpu_va),
                                cand_cbuf_reads.size(), if_merge_map.size(),
                                all_writes.size(), all_mask_insts.size(), all_cmp_insts.size());
                        }
                    }
#endif
                }
            }

            if (bt_ok && !all_writes.empty() && !desc_reads.empty() && !all_mask_insts.empty()) {
                // Pick the unique primary table bank (bias == 0) with a valid stride in {16,24,32,48,64}.
                uint32_t base_cb = 0xFFu;
                uint32_t bt_stride = 0u;
                uint32_t ovf_cb = 0xFFu;
                uint32_t ovf_wg = 0u;
                uint32_t dst_off = 0xFFu;
                uint32_t src_off = 0xFFu;
                uint32_t count_off = 0xFFu;
                uint32_t op_off = 0xFFu;
                uint32_t op_mask_union = 0u;
                uint32_t tail_mask = 0u;
                uint32_t tail_shift = 0u;
                uint8_t ev_w128[2]{}, ev_w32[2]{}, ev_fill[2]{}, ev_copy[2]{};

                for (const auto& dr : desc_reads) {
                    if (dr.bias == 0u) {
                        if (base_cb == 0xFFu) {
                            base_cb = dr.cb;
                            bt_stride = dr.stride;
                        } else if (dr.cb != base_cb || dr.stride != bt_stride) {
                            bt_ok = false;
                            bt_reject_reason = "cb_or_stride_mismatch";
                            break;
                        }
                    }
                }
                if (bt_ok && base_cb < 18u && bt_stride >= 24u) {
                    for (const auto& dr : desc_reads) {
                        if (dr.bias == 0u) continue;
                        if (dr.stride != bt_stride || dr.cb == base_cb || dr.cb >= 18u ||
                            static_cast<uint64_t>(dr.bias) * bt_stride != 65536ull) {
                            bt_ok = false;
                            bt_reject_reason = "bad_overflow_cb_or_bias";
                            break;
                        }
                        if (ovf_cb == 0xFFu) {
                            ovf_cb = dr.cb;
                            ovf_wg = dr.bias;
                        } else if (dr.cb != ovf_cb || dr.bias != ovf_wg) {
                            bt_ok = false;
                            bt_reject_reason = "bad_overflow_cb_or_bias";
                            break;
                        }
                    }
                } else if (bt_ok) {
                    bt_ok = false;
                    bt_reject_reason = "bad_base_cb_or_stride";
                }

                // Determine dst_off from consecutive written SSBO slots on base_cb (or WriteGlobal traces).
                uint32_t src_ssbo_off = 0xFFu;
                if (bt_ok) {
                    for (const auto& sd : program.info.storage_buffers_descriptors) {
                        if (sd.indirect_offset != ~0u) continue;
                        if (sd.cbuf_index != base_cb && sd.cbuf_index != ovf_cb) {
                            bt_ok = false;
                            bt_reject_reason = "bad_ssbo_layout";
                            break;
                        }
                        const uint32_t fo = sd.cbuf_offset % bt_stride;
                        if (sd.is_written) {
                            if (dst_off == 0xFFu) dst_off = fo;
                            else if (dst_off != fo) {
                                bt_ok = false;
                                bt_reject_reason = "bad_ssbo_layout";
                                break;
                            }
                        } else {
                            if (src_ssbo_off == 0xFFu) src_ssbo_off = fo;
                            else if (src_ssbo_off != fo) {
                                bt_ok = false;
                                bt_reject_reason = "bad_ssbo_layout";
                                break;
                            }
                        }
                    }
                }
                // Identify which field offset feeds count (compared against TID.x) and which feeds op (masked).
                auto trace_desc_field = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                            uint32_t loop_id, uint32_t* out_fo,
                                            int depth, auto& self) -> bool {
                    if (v.IsImmediate() || depth > 12) return false;
                    const Shader::IR::Inst* in = v.InstRecursive();
                    const auto op = in->GetOpcode();
                    if (op == Shader::IR::Opcode::GetCbufU32 || op == Shader::IR::Opcode::GetCbufU32x2) {
                        if (!in->Arg(0).IsImmediate()) return false;
                        const uint32_t cb = in->Arg(0).U32();
                        if (cb != base_cb && cb != ovf_cb) return false;
                        if (op == Shader::IR::Opcode::GetCbufU32x2) return false;
                        PredFactSet cf = facts;
                        PredFactSet inst_f{};
                        uint32_t iloop = loop_id;
                        get_inst_facts(in, &inst_f, &iloop);
                        cf.merge_from(inst_f);
                        uint32_t st = 0u, fo = 0u, bi = 0u;
                        if (!match_wg_scaled(in->Arg(1), cf, iloop, &st, &fo, &bi, 0, match_wg_scaled)) return false;
                        if (st != bt_stride) return false;
                        *out_fo = fo;
                        return true;
                    }
                    if (op == Shader::IR::Opcode::CompositeExtractU32x2 && in->Arg(1).IsImmediate() &&
                        !in->Arg(0).IsImmediate()) {
                        const Shader::IR::Inst* src = in->Arg(0).InstRecursive();
                        if (src->GetOpcode() == Shader::IR::Opcode::GetCbufU32x2 &&
                            src->Arg(0).IsImmediate()) {
                            const uint32_t cb = src->Arg(0).U32();
                            if (cb != base_cb && cb != ovf_cb) return false;
                            PredFactSet cf = facts;
                            PredFactSet inst_f{};
                            uint32_t iloop = loop_id;
                            get_inst_facts(src, &inst_f, &iloop);
                            cf.merge_from(inst_f);
                            uint32_t st = 0u, fo = 0u, bi = 0u;
                            if (!match_wg_scaled(src->Arg(1), cf, iloop, &st, &fo, &bi, 0, match_wg_scaled)) return false;
                            if (st != bt_stride) return false;
                            *out_fo = fo + in->Arg(1).U32() * 4u;
                            return true;
                        }
                        return false;
                    }
                    if (op == Shader::IR::Opcode::Phi) {
                        bool any = false;
                        uint32_t fo = 0u;
                        for (size_t a = 0; a < in->NumArgs(); ++a) {
                            PredFact ef{};
                            const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                            if (has_ef && facts.contradicts(ef)) continue;
                            const auto av = in->Arg(a);
                            if (is_zero_or_undef(av)) continue;
                            PredFactSet arm_facts = facts;
                            if (has_ef) arm_facts.add(ef);
                            uint32_t afo = 0u;
                            if (!self(av, arm_facts, loop_id, &afo, depth + 1, self)) return false;
                            if (!any) { fo = afo; any = true; }
                            else if (fo != afo) return false;
                        }
                        if (any) { *out_fo = fo; return true; }
                    } else if (op == Shader::IR::Opcode::SelectU32) {
                        uint32_t f1 = 0u, f2 = 0u;
                        const bool ok1 = self(in->Arg(1), facts, loop_id, &f1, depth + 1, self);
                        const bool ok2 = self(in->Arg(2), facts, loop_id, &f2, depth + 1, self);
                        if (ok1 && ok2 && f1 == f2) { *out_fo = f1; return true; }
                        if (ok1 && is_zero_or_undef(in->Arg(2))) { *out_fo = f1; return true; }
                        if (ok2 && is_zero_or_undef(in->Arg(1))) { *out_fo = f2; return true; }
                    }
                    return false;
                };

                std::vector<std::pair<const Shader::IR::Inst*, uint32_t>> op_bit_tests;
                if (bt_ok) {
                    const PredFactSet empty_facts{};
                    for (const auto* ci : all_cmp_insts) {
                        for (int k = 0; k < 2; ++k) {
                            uint32_t fo = 0u;
                            if (is_tid_x(ci->Arg(k), 0, is_tid_x) &&
                                trace_desc_field(ci->Arg(k ^ 1), empty_facts, 0u, &fo, 0, trace_desc_field)) {
                                if (count_off == 0xFFu) count_off = fo;
                                else if (count_off != fo) { bt_ok = false; bt_reject_reason = "count_off_mismatch"; }
                            }
                        }
                    }
                    for (const auto* mi : all_mask_insts) {
                        uint32_t fo = 0u;
                        uint32_t mask = 0u;
                        bool matched = false;
                        if (mi->GetOpcode() == Shader::IR::Opcode::BitwiseAnd32) {
                            for (int k = 0; k < 2; ++k) {
                                if (mi->Arg(k ^ 1).IsImmediate() &&
                                    trace_desc_field(mi->Arg(k), empty_facts, 0u, &fo, 0, trace_desc_field)) {
                                    mask = mi->Arg(k ^ 1).U32();
                                    matched = (mask != 0u);
                                    break;
                                }
                            }
                        } else if (mi->GetOpcode() == Shader::IR::Opcode::BitFieldUExtract &&
                                   mi->Arg(1).IsImmediate() && mi->Arg(2).IsImmediate()) {
                            const uint32_t off = mi->Arg(1).U32();
                            const uint32_t cnt = mi->Arg(2).U32();
                            if (cnt > 0u && off + cnt <= 32u &&
                                trace_desc_field(mi->Arg(0), empty_facts, 0u, &fo, 0, trace_desc_field)) {
                                // Ignore 16-bit hi/lo splits of non-op descriptor fields (emulated 64-bit addr math).
                                if (cnt == 16u && (off == 0u || off == 16u) &&
                                    (fo == count_off || fo == dst_off || fo == src_ssbo_off)) {
                                    continue;
                                }
                                mask = (cnt == 32u) ? 0xFFFFFFFFu : (((1u << cnt) - 1u) << off);
                                matched = true;
                            }
                        }
                        if (!matched) continue;
                        if (op_off == 0xFFu) op_off = fo;
                        else if (op_off != fo) { bt_ok = false; bt_reject_reason = "op_off_mismatch"; break; }
                        op_mask_union |= mask;
                        if (__builtin_popcount(mask) == 1) {
                            op_bit_tests.push_back({mi, mask});
                        } else {
                            if (tail_mask == 0u) {
                                tail_mask = mask;
                                tail_shift = static_cast<uint32_t>(__builtin_ctz(mask));
                                // Tail count must be a contiguous low-bit range (e.g. 2 bits = 0..3 dwords).
                                const uint32_t norm = tail_mask >> tail_shift;
                                if (norm != 3u) { bt_ok = false; bt_reject_reason = "bad_tail_mask"; break; }
                            } else if (tail_mask != mask) {
                                bt_ok = false;
                                bt_reject_reason = "bad_tail_mask";
                                break;
                            }
                        }
                    }
                }

                // Determine src_off from dataflow purity of every write value (and fallback src_ssbo_off).
                src_off = src_ssbo_off;
                bool saw_copy = false, saw_fill = false;
                auto check_write_val = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                           uint32_t loop_id, int depth, auto& self) -> bool {
                    if (depth > 14) return false;
                    if (v.IsImmediate()) return (v.U32() == 0u); // OOB SSBO lookup sentinel
                    const Shader::IR::Inst* in = v.InstRecursive();
                    switch (in->GetOpcode()) {
                    case Shader::IR::Opcode::LoadGlobal32:
                    case Shader::IR::Opcode::LoadGlobal64:
                    case Shader::IR::Opcode::LoadGlobal128:
                    case Shader::IR::Opcode::LoadStorage32:
                    case Shader::IR::Opcode::LoadStorage64:
                    case Shader::IR::Opcode::LoadStorage128:
                        saw_copy = true;
                        return true;
                    case Shader::IR::Opcode::CompositeConstructU32x2:
                    case Shader::IR::Opcode::CompositeConstructU32x3:
                    case Shader::IR::Opcode::CompositeConstructU32x4:
                        for (size_t a = 0; a < in->NumArgs(); ++a) {
                            if (!self(in->Arg(a), facts, loop_id, depth + 1, self)) return false;
                        }
                        return true;
                    case Shader::IR::Opcode::CompositeExtractU32x2:
                    case Shader::IR::Opcode::CompositeExtractU32x3:
                    case Shader::IR::Opcode::CompositeExtractU32x4: {
                        uint32_t fo = 0u;
                        if (in->GetOpcode() == Shader::IR::Opcode::CompositeExtractU32x2 &&
                            in->Arg(1).IsImmediate() && in->Arg(1).U32() == 0u &&
                            trace_desc_field(v, facts, loop_id, &fo, 0, trace_desc_field)) {
                            if (fo == count_off || fo == op_off || fo == dst_off || fo + 8u > bt_stride) return false;
                            if (src_off == 0xFFu) src_off = fo;
                            else if (src_off != fo) return false;
                            saw_fill = true;
                            return true;
                        }
                        return self(in->Arg(0), facts, loop_id, depth + 1, self);
                    }
                    case Shader::IR::Opcode::GetCbufU32: {
                        uint32_t fo = 0u;
                        if (!trace_desc_field(v, facts, loop_id, &fo, 0, trace_desc_field)) return false;
                        if (fo == count_off || fo == op_off || fo == dst_off || fo + 8u > bt_stride) return false;
                        if (src_off == 0xFFu) src_off = fo;
                        else if (src_off != fo) return false;
                        saw_fill = true;
                        return true;
                    }
                    case Shader::IR::Opcode::Phi: {
                        bool ok_p = false;
                        for (size_t a = 0; a < in->NumArgs(); ++a) {
                            PredFact ef{};
                            const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                            if (has_ef && facts.contradicts(ef)) continue;
                            const auto av = in->Arg(a);
                            if (is_zero_or_undef(av)) continue;
                            PredFactSet arm_facts = facts;
                            if (has_ef) arm_facts.add(ef);
                            if (!self(av, arm_facts, loop_id, depth + 1, self)) return false;
                            ok_p = true;
                        }
                        return ok_p;
                    }
                    case Shader::IR::Opcode::SelectU32: {
                        PredKey sk{};
                        bool sv = false;
                        if (canon_pred(in->Arg(0), &sk, &sv)) {
                            const PredFact sf{sk, sv};
                            const PredFact nsf{sk, !sv};
                            bool ok_s = false;
                            if (!facts.contradicts(sf)) {
                                PredFactSet tf = facts;
                                tf.add(sf);
                                if (!self(in->Arg(1), tf, loop_id, depth + 1, self)) return false;
                                ok_s = true;
                            }
                            if (!facts.contradicts(nsf)) {
                                PredFactSet ff = facts;
                                ff.add(nsf);
                                if (!self(in->Arg(2), ff, loop_id, depth + 1, self)) return false;
                                ok_s = true;
                            }
                            return ok_s;
                        }
                        const bool ok1 = self(in->Arg(1), facts, loop_id, depth + 1, self);
                        const bool ok2 = self(in->Arg(2), facts, loop_id, depth + 1, self);
                        return ok1 && ok2;
                    }
                    default:
                        return false;
                    }
                };
                if (bt_ok && dst_off != 0xFFu && count_off != 0xFFu && op_off != 0xFFu) {
                    for (const auto* wi : all_writes) {
                        const Shader::IR::Value wval =
                            (wi->GetOpcode() == Shader::IR::Opcode::WriteGlobal32 ||
                             wi->GetOpcode() == Shader::IR::Opcode::WriteGlobal64 ||
                             wi->GetOpcode() == Shader::IR::Opcode::WriteGlobal128)
                                ? wi->Arg(1)
                                : wi->Arg(2);
                        PredFactSet wf{};
                        uint32_t wloop = 0u;
                        get_inst_facts(wi, &wf, &wloop);
                        if (!check_write_val(wval, wf, wloop, 0, check_write_val)) {
                            bt_ok = false;
                            bt_reject_reason = "bad_write_val";
                            break;
                        }
                    }
                } else if (bt_ok) {
                    bt_ok = false;
                    bt_reject_reason = "missing_dst_count_op";
                }

                // Resolve vec_bit (guards 128-bit vs 32-bit writes) and fill_bit (guards fill vs copy)
                // directly from program.syntax_list facts, Phi merge predicates, and SelectU32 predicates.
                uint32_t single_bits_mask = op_mask_union & ~tail_mask;
                if (bt_ok && src_off != 0xFFu && (saw_copy || saw_fill) &&
                    __builtin_popcount(single_bits_mask) == 2 &&
                    dst_off + 8u <= bt_stride && src_off + 8u <= bt_stride &&
                    count_off + 4u <= bt_stride && op_off + 4u <= bt_stride &&
                    dst_off != src_off && dst_off != count_off && dst_off != op_off &&
                    src_off != count_off && src_off != op_off && count_off != op_off &&
                    write_128_cnt > 0u && write_32_cnt > 0u) {
                    const uint32_t b0_mask = single_bits_mask & (~single_bits_mask + 1u);
                    const uint32_t b1_mask = single_bits_mask ^ b0_mask;
                    auto bit_idx = [](uint32_t m) -> uint8_t { return static_cast<uint8_t>(__builtin_ctz(m)); };
                    auto pred_key_to_op_bit = [&](const PredKey& pk, uint8_t* out_idx) -> bool {
                        if (pk.op != Shader::IR::Opcode::INotEqual || pk.a0.hi != 0u ||
                            pk.a1.hi != 1u || pk.a1.lo != 0u) {
                            return false;
                        }
                        const auto* mi = reinterpret_cast<const Shader::IR::Inst*>(pk.a0.lo);
                        for (const auto& bt_item : op_bit_tests) {
                            if (bt_item.first == mi) {
                                if (bt_item.second == b0_mask) { *out_idx = 0u; return true; }
                                if (bt_item.second == b1_mask) { *out_idx = 1u; return true; }
                            }
                        }
                        return false;
                    };
                    auto match_op_bit_cond = [&](const Shader::IR::Value& cond, uint8_t* out_idx,
                                                 bool* out_active) -> bool {
                        PredKey pk{};
                        bool pv = false;
                        if (!canon_pred(cond, &pk, &pv)) return false;
                        if (!pred_key_to_op_bit(pk, out_idx)) return false;
                        *out_active = pv;
                        return true;
                    };
                    // Returns bitmask: bit 0 = fill (desc[src_off]), bit 1 = copy (LoadGlobal/LoadStorage).
                    auto classify_val = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                            uint32_t loop_id, int depth, auto& self) -> uint8_t {
                        if (v.IsImmediate() || depth > 12) return 0u;
                        const Shader::IR::Inst* in = v.InstRecursive();
                        const auto op = in->GetOpcode();
                        if (op == Shader::IR::Opcode::LoadGlobal32 || op == Shader::IR::Opcode::LoadGlobal64 ||
                            op == Shader::IR::Opcode::LoadGlobal128 || op == Shader::IR::Opcode::LoadStorage32 ||
                            op == Shader::IR::Opcode::LoadStorage64 || op == Shader::IR::Opcode::LoadStorage128) {
                            return 2u;
                        }
                        if (op == Shader::IR::Opcode::GetCbufU32 || op == Shader::IR::Opcode::CompositeExtractU32x2) {
                            uint32_t fo = 0u;
                            if (trace_desc_field(v, facts, loop_id, &fo, 0, trace_desc_field) && fo == src_off) {
                                return 1u;
                            }
                            return (op == Shader::IR::Opcode::CompositeExtractU32x2)
                                       ? self(in->Arg(0), facts, loop_id, depth + 1, self)
                                       : 0u;
                        }
                        if (op == Shader::IR::Opcode::Phi) {
                            uint8_t cls = 0u;
                            for (size_t a = 0; a < in->NumArgs(); ++a) {
                                PredFact ef{};
                                const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                                if (has_ef && facts.contradicts(ef)) continue;
                                const auto av = in->Arg(a);
                                if (is_zero_or_undef(av)) continue;
                                PredFactSet arm_facts = facts;
                                if (has_ef) arm_facts.add(ef);
                                cls |= self(av, arm_facts, loop_id, depth + 1, self);
                            }
                            return cls;
                        }
                        if (op == Shader::IR::Opcode::SelectU32) {
                            PredKey sk{};
                            bool sv = false;
                            if (canon_pred(in->Arg(0), &sk, &sv)) {
                                const PredFact sf{sk, sv};
                                const PredFact nsf{sk, !sv};
                                uint8_t cls = 0u;
                                if (!facts.contradicts(sf)) {
                                    PredFactSet tf = facts;
                                    tf.add(sf);
                                    cls |= self(in->Arg(1), tf, loop_id, depth + 1, self);
                                }
                                if (!facts.contradicts(nsf)) {
                                    PredFactSet ff = facts;
                                    ff.add(nsf);
                                    cls |= self(in->Arg(2), ff, loop_id, depth + 1, self);
                                }
                                return cls;
                            }
                            return static_cast<uint8_t>(
                                self(in->Arg(1), facts, loop_id, depth + 1, self) |
                                self(in->Arg(2), facts, loop_id, depth + 1, self));
                        }
                        uint8_t cls = 0u;
                        for (size_t a = 0; a < in->NumArgs() && a < 4u; ++a) {
                            cls |= self(in->Arg(a), facts, loop_id, depth + 1, self);
                        }
                        return cls;
                    };
                    // Evidence masks: [0]=b0, [1]=b1; bits: 1=seen_true, 2=seen_false
                    std::vector<const Shader::IR::Inst*> visited_phis;
                    auto walk_write_phi_evidence = [&](const Shader::IR::Value& v, const PredFactSet& facts,
                                                       uint32_t loop_id, int depth, auto& self) -> void {
                        if (v.IsImmediate() || depth > 8) return;
                        const Shader::IR::Inst* in = v.InstRecursive();
                        const auto op = in->GetOpcode();
                        if (op == Shader::IR::Opcode::CompositeConstructU32x2 ||
                            op == Shader::IR::Opcode::CompositeConstructU32x3 ||
                            op == Shader::IR::Opcode::CompositeConstructU32x4) {
                            for (size_t a = 0; a < in->NumArgs(); ++a) {
                                self(in->Arg(a), facts, loop_id, depth + 1, self);
                            }
                            return;
                        }
                        if (op == Shader::IR::Opcode::CompositeExtractU32x2 ||
                            op == Shader::IR::Opcode::CompositeExtractU32x3 ||
                            op == Shader::IR::Opcode::CompositeExtractU32x4) {
                            self(in->Arg(0), facts, loop_id, depth + 1, self);
                            return;
                        }
                        if (op == Shader::IR::Opcode::Phi) {
                            if (visited_phis.size() >= 64u ||
                                std::find(visited_phis.begin(), visited_phis.end(), in) != visited_phis.end()) {
                                return;
                            }
                            visited_phis.push_back(in);
                            const auto bi = inst_block.find(in);
                            if (bi != inst_block.end()) {
                                const auto mi = if_merge_map.find(bi->second);
                                uint8_t bidx = 0xFFu;
                                const bool is_op_bit_merge =
                                    mi != if_merge_map.end() &&
                                    (mi->second.loop_id == 0u || mi->second.loop_id == loop_id) &&
                                    pred_key_to_op_bit(mi->second.then_fact.key, &bidx);
                                for (size_t a = 0; a < in->NumArgs(); ++a) {
                                    PredFact ef{};
                                    const bool has_ef = get_phi_edge_fact(in, a, loop_id, &ef);
                                    if (has_ef && facts.contradicts(ef)) continue;
                                    const auto av = in->Arg(a);
                                    if (is_zero_or_undef(av)) continue;
                                    PredFactSet arm_facts = facts;
                                    if (has_ef) arm_facts.add(ef);
                                    if (is_op_bit_merge && has_ef) {
                                        const uint8_t cls = classify_val(av, arm_facts, loop_id, 0, classify_val);
                                        if (cls == 1u) ev_fill[bidx] |= (ef.val ? 1u : 2u);
                                        else if (cls == 2u) ev_copy[bidx] |= (ef.val ? 1u : 2u);
                                    }
                                    self(av, arm_facts, loop_id, depth + 1, self);
                                }
                            }
                        }
                    };

                    for (const Shader::IR::Block* blk : program.blocks) {
                        const auto fi = block_facts.find(blk);
                        const PredFactSet bf = (fi != block_facts.end()) ? fi->second : PredFactSet{};
                        const auto li = block_loop_id.find(blk);
                        const uint32_t bloop = (li != block_loop_id.end()) ? li->second : 0u;
                        for (const Shader::IR::Inst& inst : blk->Instructions()) {
                            const auto op = inst.GetOpcode();
                            const bool is_w128 = (op == Shader::IR::Opcode::WriteGlobal128 || op == Shader::IR::Opcode::WriteStorage128);
                            const bool is_w32  = (op == Shader::IR::Opcode::WriteGlobal32  || op == Shader::IR::Opcode::WriteStorage32);
                            const bool is_w64  = (op == Shader::IR::Opcode::WriteGlobal64  || op == Shader::IR::Opcode::WriteStorage64);
                            if (is_w128 || is_w32 || is_w64) {
                                const bool is_glob = (op == Shader::IR::Opcode::WriteGlobal32 ||
                                                      op == Shader::IR::Opcode::WriteGlobal64 ||
                                                      op == Shader::IR::Opcode::WriteGlobal128);
                                const Shader::IR::Value wval = is_glob ? inst.Arg(1) : inst.Arg(2);
                                const uint8_t cls = classify_val(wval, bf, bloop, 0, classify_val);
                                for (size_t i = 0; i < bf.count; ++i) {
                                    uint8_t idx = 0xFFu;
                                    if (!pred_key_to_op_bit(bf.items[i].key, &idx)) continue;
                                    const uint8_t pol = bf.items[i].val ? 1u : 2u;
                                    if (is_w128) ev_w128[idx] |= pol;
                                    if (is_w32)  ev_w32[idx]  |= pol;
                                    if (cls == 1u) ev_fill[idx] |= pol;
                                    if (cls == 2u) ev_copy[idx] |= pol;
                                }
                                walk_write_phi_evidence(wval, bf, bloop, 0, walk_write_phi_evidence);
                            }
                            if (op == Shader::IR::Opcode::SelectU32) {
                                uint8_t idx = 0xFFu;
                                bool act = false;
                                if (match_op_bit_cond(inst.Arg(0), &idx, &act)) {
                                    const uint8_t c1 = classify_val(inst.Arg(1), bf, bloop, 0, classify_val);
                                    const uint8_t c2 = classify_val(inst.Arg(2), bf, bloop, 0, classify_val);
                                    if (c1 == 1u && c2 == 2u) {
                                        ev_fill[idx] |= (act ? 1u : 2u);
                                        ev_copy[idx] |= (act ? 2u : 1u);
                                    } else if (c2 == 1u && c1 == 2u) {
                                        ev_fill[idx] |= (act ? 2u : 1u);
                                        ev_copy[idx] |= (act ? 1u : 2u);
                                    }
                                }
                            }
                        }
                    }

                    uint8_t vec_idx = 0xFFu;
                    uint8_t fill_idx = 0xFFu;
                    for (uint8_t k = 0u; k < 2u; ++k) {
                        // Tail writes in 16-byte mode may emit 32-bit stores under vec_bit==1, so
                        // require all 128-bit writes strictly under vec_bit==1 and at least one
                        // 32-bit write under vec_bit==0.
                        if (ev_w128[k] == 1u && (ev_w32[k] & 2u) != 0u) vec_idx = k;
                        if (ev_fill[k] == 1u && ev_copy[k] == 2u) fill_idx = k;
                    }
                    // Fallback if only one polarity was seen under a structured If (e.g. early return on !vec_bit):
                    if (vec_idx == 0xFFu && fill_idx != 0xFFu) {
                        const uint8_t cand = fill_idx ^ 1u;
                        if (ev_w128[cand] != 2u && ev_w32[cand] != 1u && (ev_w128[cand] | ev_w32[cand]) != 0u) {
                            vec_idx = cand;
                        }
                    } else if (fill_idx == 0xFFu && vec_idx != 0xFFu) {
                        const uint8_t cand = vec_idx ^ 1u;
                        if (ev_fill[cand] != 2u && ev_copy[cand] != 1u && (ev_fill[cand] | ev_copy[cand]) != 0u) {
                            fill_idx = cand;
                        }
                    }
                    if (vec_idx != 0xFFu && fill_idx != 0xFFu && vec_idx != fill_idx &&
                        (write_64_cnt == 0u || write_128_cnt > 0u) && load_cnt > 0u) {
                        out.batch_transfer.valid = true;
                        out.batch_transfer.base_cbuf = static_cast<uint8_t>(base_cb);
                        out.batch_transfer.overflow_cbuf = static_cast<uint8_t>(ovf_cb);
                        out.batch_transfer.stride_bytes = static_cast<uint8_t>(bt_stride);
                        out.batch_transfer.overflow_wg = static_cast<uint16_t>(ovf_wg);
                        out.batch_transfer.dst_offset = static_cast<uint8_t>(dst_off);
                        out.batch_transfer.src_offset = static_cast<uint8_t>(src_off);
                        out.batch_transfer.count_offset = static_cast<uint8_t>(count_off);
                        out.batch_transfer.op_offset = static_cast<uint8_t>(op_off);
                        out.batch_transfer.vec_bit = bit_idx(vec_idx == 0u ? b0_mask : b1_mask);
                        out.batch_transfer.fill_bit = bit_idx(fill_idx == 0u ? b0_mask : b1_mask);
                        out.batch_transfer.tail_mask = tail_mask;
                        out.batch_transfer.tail_shift = static_cast<uint8_t>(tail_shift);
                    } else {
                        bt_reject_reason = (vec_idx == 0xFFu || fill_idx == 0xFFu || vec_idx == fill_idx)
                                               ? "bad_evidence"
                                               : "bad_load_or_write_cnt";
                    }
                } else if (bt_ok) {
                    bt_reject_reason = "bad_src_or_bits";
                }
#ifndef MARIACHII_PUBLIC_BUILD
                if (!out.batch_transfer.valid) {
                    static std::atomic<uint32_t> s_bt_reject_logs{0};
                    if (s_bt_reject_logs.fetch_add(1u, std::memory_order_relaxed) < 16u) {
                        platform::Log(
                            "batch_transfer: rejected cs=0x%llx reason=%s base_cb=%u ovf_cb=%u ovf_wg=%u "
                            "stride=%u dst=0x%x src=0x%x cnt=0x%x op=0x%x bits=0x%x tail=0x%x "
                            "w128=%u w64=%u w32=%u ld=%u ev_w128=%u/%u ev_w32=%u/%u ev_fill=%u/%u ev_copy=%u/%u",
                            static_cast<unsigned long long>(shader_gpu_va),
                            bt_reject_reason ? bt_reject_reason : "unknown",
                            base_cb, ovf_cb, ovf_wg, bt_stride, dst_off, src_off, count_off, op_off,
                            single_bits_mask, tail_mask, write_128_cnt, write_64_cnt, write_32_cnt, load_cnt,
                            ev_w128[0], ev_w128[1], ev_w32[0], ev_w32[1],
                            ev_fill[0], ev_fill[1], ev_copy[0], ev_copy[1]);
                    }
                }
#endif
            }
        }

        if (out_frag_color_mask != nullptr && stage == 5u) {
            uint32_t fmask = 0u;
            for (uint32_t rt = 0; rt < 8u; ++rt) {
                fmask |= (static_cast<uint32_t>(program.info.frag_color_components[rt]) & 0xFu) << (rt * 4u);
            }
            *out_frag_color_mask = fmask;
        }

        const Shader::Profile profile = MakePs5RadvProfile(stage);
        Shader::RuntimeInfo runtime_info{};
        runtime_info.convert_depth_mode = is_last_pre_raster && (stage == 1u || stage == 3u || stage == 4u) &&
                                          !(env_ctx && env_ctx->depth_zero_to_one);
        runtime_info.y_negate = (env_ctx != nullptr && env_ctx->y_negate);
        if (stage == 3u) {
            const uint32_t tp = env_ctx ? env_ctx->tess_params : 0u;
            const uint32_t dom = tp & 3u;
            const uint32_t spc = (tp >> 4) & 3u;
            const uint32_t oprim = (tp >> 8) & 3u;
            runtime_info.tess_primitive = (dom == 0u) ? Shader::TessPrimitive::Isolines
                                        : ((dom == 2u) ? Shader::TessPrimitive::Quads
                                                       : Shader::TessPrimitive::Triangles);
            runtime_info.tess_spacing = (spc == 1u) ? Shader::TessSpacing::FractionalOdd
                                      : ((spc == 2u) ? Shader::TessSpacing::FractionalEven
                                                     : Shader::TessSpacing::Equal);
            runtime_info.tess_clockwise = (oprim == 2u);
        }
        if (override_input_topo != nullptr) {
            runtime_info.input_topology = *override_input_topo;
        } else if (env_ctx != nullptr) {
            runtime_info.input_topology = DecodeInputTopology(env_ctx->topology);
        }
        if (env_ctx != nullptr) {
            // Lichii vk_pipeline_cache.cpp: VertexB without geometry on a point list gets the fixed point size.
            if (stage == 1u && is_last_pre_raster && env_ctx->topology == 0u) {
                runtime_info.fixed_state_point_size = env_ctx->point_size;
            }
            if (is_last_pre_raster && (stage == 1u || stage == 3u || stage == 4u) && env_ctx->has_xfb) {
                static constexpr uint32_t kXfbVectors[] = {
                    28u, 32u, 36u, 40u, 44u, 48u, 52u, 56u, 60u, 64u, 68u, 72u, 76u, 80u, 84u, 88u,
                    92u, 96u, 100u, 104u, 108u, 112u, 116u, 120u, 124u, 128u, 132u, 136u, 140u,
                    144u, 148u, 152u, 156u, 160u, 164u, 192u, 196u, 200u, 204u, 208u, 212u, 216u, 220u,
                };
                auto is_xfb_vector = [](uint32_t aligned_attr) -> bool {
                    for (uint32_t v : kXfbVectors) {
                        if (v == aligned_attr) return true;
                    }
                    return false;
                };
                uint32_t max_attr = 0u;
                bool any_attr = false;
                for (uint32_t buf = 0u; buf < 4u; ++buf) {
                    const uint32_t vc = (env_ctx->xfb_varying_count[buf] <= 128u)
                                            ? env_ctx->xfb_varying_count[buf] : 128u;
                    const uint32_t stride = env_ctx->xfb_stride[buf];
                    if (vc == 0u || stride == 0u) continue;
                    auto get_attr = [&](uint32_t idx) -> uint32_t {
                        return (env_ctx->xfb_layout[buf][idx / 4u] >> ((idx % 4u) * 8u)) & 0xFFu;
                    };
                    for (uint32_t off = 0u; off < vc; ++off) {
                        const uint32_t base_off = off;
                        const uint32_t attr = get_attr(off);
                        Shader::TransformFeedbackVarying v{};
                        v.buffer = buf;
                        v.stride = stride;
                        v.offset = base_off * 4u;
                        v.components = 1u;
                        v.stream = env_ctx->xfb_stream[buf];
                        if ((attr & 3u) == 0u && is_xfb_vector(attr & ~3u)) {
                            const uint32_t base_idx = attr / 4u;
                            while (off + 1u < vc && (get_attr(off + 1u) / 4u) == base_idx &&
                                   v.components < 4u) {
                                ++off;
                                ++v.components;
                            }
                        }
                        if (attr < runtime_info.xfb_varyings.size()) {
                            runtime_info.xfb_varyings[attr] = v;
                            if (attr > max_attr) max_attr = attr;
                            any_attr = true;
                        }
                    }
                }
                if (any_attr) {
                    runtime_info.xfb_count = max_attr + 1u;
                }
            }
        }
        if (stage == 1u && env_ctx != nullptr && env_ctx->has_vtx_attribs) {
            for (uint32_t a = 0; a < 32u; ++a) {
                const uint32_t reg = env_ctx->vtx_attrib_regs[a];
                if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
                const uint32_t vtype = (reg >> 27) & 7u;
                if (vtype == 3u) runtime_info.generic_input_types[a] = Shader::AttributeType::SignedInt;
                else if (vtype == 4u) runtime_info.generic_input_types[a] = Shader::AttributeType::UnsignedInt;
                else if (vtype == 5u) runtime_info.generic_input_types[a] = Shader::AttributeType::UnsignedScaled;
                else if (vtype == 6u) runtime_info.generic_input_types[a] = Shader::AttributeType::SignedScaled;
                else runtime_info.generic_input_types[a] = Shader::AttributeType::Float;
            }
        }
        if (prev_stores != nullptr) {
            runtime_info.previous_stage_stores = *prev_stores;
        } else if (stage == 0u || stage == 1u) {
            // Vertex fetch provides all generic attributes to VertexA/VertexB!
            runtime_info.previous_stage_stores.mask.set();
        }
        if (prev_legacy_map != nullptr) {
            runtime_info.previous_stage_legacy_stores_mapping = *prev_legacy_map;
        }
        Shader::Maxwell::ConvertLegacyToGeneric(program, runtime_info);
        if (out_stores != nullptr) {
            *out_stores = program.info.stores;
        }
        if (out_legacy_map != nullptr) {
            *out_legacy_map = program.info.legacy_stores_mapping;
        }
        // NVIDIA Maxwell/Ampere threads address local memory inside a 16 MiB (0x01000000) window:
        // positive allocations live at [0 .. local_memory_size), while stack/ABI allocations
        // (e.g. c[0][0x28] = 0x00FFFDC0 -> R1 - 16 = 0x00FFFDB0) grow down from 0x01000000.
        // Without remapping and clamping, dynamic top-of-window word offsets (~0x3FFF6C) index
        // millions of elements past the Private local_memory array, which on AMD RADV MUBUF
        // scratch (NUM_RECORDS=0xFFFFFFFF) writes +512 MiB past compute_scratch_bo and triggers
        // an immediate GPU page fault across all active wavefronts.
        if (program.local_memory_size > 0u && program.local_memory_size < 0x01000000u) {
            const uint32_t orig_size = program.local_memory_size;
            const uint32_t num_words = (orig_size + 3u) / 4u;
            const uint32_t sink_word = num_words;
            const uint32_t win_base = 0x00400000u - num_words;
            bool touched_local = false;
            std::unordered_map<const Shader::IR::Inst*, Shader::IR::U1> load_in_bounds;
            for (Shader::IR::Block* blk : program.blocks) {
                auto& list = blk->Instructions();
                for (auto it = list.begin(); it != list.end(); ++it) {
                    auto& inst = *it;
                    const auto op = inst.GetOpcode();
                    if (op != Shader::IR::Opcode::LoadLocal && op != Shader::IR::Opcode::WriteLocal) {
                        continue;
                    }
                    const Shader::IR::Value wval = inst.Arg(0);
                    if (wval.IsImmediate()) {
                        const uint32_t wi = wval.U32();
                        if (wi < num_words) continue;
                        touched_local = true;
                        const uint32_t rel = wi - win_base;
                        const uint32_t mapped = (rel < num_words) ? rel : sink_word;
                        inst.SetArg(0, Shader::IR::Value{mapped});
                        if (op == Shader::IR::Opcode::LoadLocal) {
                            load_in_bounds.emplace(&inst, Shader::IR::U1{Shader::IR::Value{rel < num_words}});
                        }
                        continue;
                    }
                    touched_local = true;
                    Shader::IR::IREmitter ir(*blk, it);
                    const Shader::IR::U32 w{wval};
                    const Shader::IR::U32 rel_top{ir.ISub(w, ir.Imm32(win_base))};
                    const Shader::IR::U1 in_pos{ir.ILessThan(w, ir.Imm32(num_words), false)};
                    const Shader::IR::U1 in_top{ir.ILessThan(rel_top, ir.Imm32(num_words), false)};
                    const Shader::IR::U32 top_or_sink{ir.Select(in_top, rel_top, ir.Imm32(sink_word))};
                    const Shader::IR::U32 mapped{ir.Select(in_pos, w, top_or_sink)};
                    inst.SetArg(0, mapped);
                    if (op == Shader::IR::Opcode::LoadLocal) {
                        load_in_bounds.emplace(&inst, ir.LogicalOr(in_pos, in_top));
                    }
                }
            }
            if (touched_local) {
                program.local_memory_size = (num_words + 1u) * 4u;
                if (!load_in_bounds.empty()) {
                    for (Shader::IR::Block* blk : program.blocks) {
                        for (auto& inst : blk->Instructions()) {
                            if (inst.GetOpcode() != Shader::IR::Opcode::SelectU32) continue;
                            const auto tv = inst.Arg(1);
                            const auto fv = inst.Arg(2);
                            if (tv.IsImmediate() || !fv.IsImmediate() || fv.U32() != 0u) continue;
                            auto lit = load_in_bounds.find(tv.InstRecursive());
                            if (lit == load_in_bounds.end()) continue;
                            const auto cv = inst.Arg(0);
                            if (!cv.IsImmediate() &&
                                cv.InstRecursive()->GetOpcode() == Shader::IR::Opcode::ULessThan &&
                                cv.InstRecursive()->Arg(1).IsImmediate() &&
                                cv.InstRecursive()->Arg(1).U32() == orig_size) {
                                inst.SetArg(0, lit->second);
                            }
                        }
                    }
                }
                Shader::Optimization::VerificationPass(program);
            }
        }
        const auto footprint = stage == 6 ? ConstantFootprint{} : AnalyzeConstantRanges(program);
        const uint32_t base_binding = bindings.unified;
        out.invocations = program.invocations;
        out.spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, runtime_info, program, bindings);
        if (stage == 3u && env_ctx != nullptr && (((env_ctx->tess_params >> 8) & 3u) == 0u)) {
            InjectTessPointMode(out.spirv);
        }
        if (pack_inputs || pack_outputs) {
            geometry::Pack(out.spirv, pack_inputs ? prev_stores : nullptr, pack_outputs ? out_stores : nullptr);
        }
#ifdef MARIACHII_HOST_BUILD
        if (const char* dump_dir = std::getenv("MARIACHII_DUMP_SPIRV")) {
            if (dump_dir[0] != '\0' && !out.spirv.empty()) {
                char spv_path[512];
                std::snprintf(spv_path, sizeof(spv_path), "%s/s%u_%010llx.spv",
                              dump_dir, stage, static_cast<unsigned long long>(shader_gpu_va));
                if (FILE* fp = std::fopen(spv_path, "wb")) {
                    std::fwrite(out.spirv.data(), sizeof(uint32_t), out.spirv.size(), fp);
                    std::fclose(fp);
                }
            }
        }
#endif

        out.handle_programs = program.info.handle_programs;
        const uint32_t stage_bit = (stage == 5u) ? 2u
                                 : ((stage == 6u) ? 4u
                                 : ((stage == 4u) ? 8u
                                 : ((stage == 2u) ? 16u
                                 : ((stage == 3u) ? 32u : 1u))));
        uint32_t cur_b = base_binding;
        for (uint32_t cb = 0; cb < 18; ++cb) {
            if ((program.info.constant_buffer_mask & (1u << cb)) != 0) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 0u; sp.stage_mask = stage_bit; sp.count = 1u; sp.cbuf_index = cb;
                out.bindings.push_back(sp);
            }
        }
        for (const auto& sd : program.info.storage_buffers_descriptors) {
            DescriptorBindingSpec sp{};
            sp.binding = cur_b++; sp.type = 1u; sp.stage_mask = stage_bit; sp.count = 1u;
            sp.cbuf_index = sd.cbuf_index; sp.cbuf_offset = sd.cbuf_offset;
            sp.indirect_offset = sd.indirect_offset; sp.is_written = sd.is_written;
            out.bindings.push_back(sp);
        }
        for (const auto& tbd : program.info.texture_buffer_descriptors) {
            DescriptorBindingSpec sp{};
            sp.binding = cur_b++; sp.type = 4u; sp.stage_mask = stage_bit; sp.count = 1u;
            sp.cbuf_index = tbd.cbuf_index; sp.cbuf_offset = tbd.cbuf_offset;
            sp.tex_type = tbd.is_integer ? 1u : 0u;
            sp.handle_program = tbd.handle_program; sp.shift_left = tbd.shift_left;
            sp.has_secondary = tbd.has_secondary; sp.sec_cbuf_index = tbd.secondary_cbuf_index;
            sp.sec_cbuf_offset = tbd.secondary_cbuf_offset; sp.sec_shift_left = tbd.secondary_shift_left;
            out.bindings.push_back(sp);
        }
        for (const auto& ibd : program.info.image_buffer_descriptors) {
            DescriptorBindingSpec sp{};
            sp.binding = cur_b++; sp.type = 5u; sp.stage_mask = stage_bit; sp.count = 1u;
            sp.cbuf_index = ibd.cbuf_index; sp.cbuf_offset = ibd.cbuf_offset;
            sp.is_written = ibd.is_written; sp.img_format = static_cast<uint8_t>(ibd.format);
            sp.handle_program = ibd.handle_program;
            out.bindings.push_back(sp);
        }
        for (const auto& td : program.info.texture_descriptors) {
            DescriptorBindingSpec sp{};
            sp.binding = cur_b++; sp.type = 2u; sp.stage_mask = stage_bit; sp.count = td.count;
            sp.cbuf_index = td.cbuf_index; sp.cbuf_offset = td.cbuf_offset;
            sp.tex_type = static_cast<uint8_t>(td.type);
            sp.size_shift = static_cast<uint8_t>(td.size_shift);
            sp.handle_program = td.handle_program; sp.shift_left = td.shift_left;
            sp.has_secondary = td.has_secondary; sp.sec_cbuf_index = td.secondary_cbuf_index;
            sp.sec_cbuf_offset = td.secondary_cbuf_offset; sp.sec_shift_left = td.secondary_shift_left;
            out.bindings.push_back(sp);
        }
        for (const auto& id : program.info.image_descriptors) {
            DescriptorBindingSpec sp{};
            sp.binding = cur_b++; sp.type = 3u; sp.stage_mask = stage_bit; sp.count = id.count;
            sp.cbuf_index = id.cbuf_index; sp.cbuf_offset = id.cbuf_offset;
            sp.size_shift = static_cast<uint8_t>(id.size_shift);
            sp.is_written = id.is_written; sp.is_read = id.is_read; sp.handle_program = id.handle_program;
            out.bindings.push_back(sp);
        }

        out.cbuf_mask = program.info.constant_buffer_mask;
        for (uint32_t cb = 0; cb < 18u; ++cb) {
            if ((program.info.constant_buffer_mask & (1u << cb)) != 0) {
                uint32_t sz = program.info.constant_buffer_used_sizes[cb];
                if (sz == 0) sz = 256u;
                out.cbuf_used_sizes[cb] = footprint.Narrow(cb, sz);
            }
        }
        auto bump_cb = [&](uint32_t cb, uint32_t end_off) {
            if (cb < 18u) {
                out.cbuf_mask |= (1u << cb);
                if (end_off > out.cbuf_used_sizes[cb]) out.cbuf_used_sizes[cb] = end_off;
            }
        };
        for (const auto& b : out.bindings) {
            if (b.type == 1u) {
                bump_cb(b.cbuf_index, b.cbuf_offset + 16u);
            } else if (b.type == 2u || b.type == 3u || b.type == 4u || b.type == 5u) {
                if (b.handle_program == 0xFFFFFFFFu) {
                    bump_cb(b.cbuf_index, b.cbuf_offset + DescriptorBindingCbufSpanBytes(b));
                    if (b.has_secondary) bump_cb(b.sec_cbuf_index, b.sec_cbuf_offset + 4u);
                }
            }
        }
        // Retain the shader and descriptor footprints above. Only dynamically
        // indexed handle reads need an entire additional constant bank.
        for (const auto& code : out.handle_programs)
            ScanSwitch2HandleProgramCbufs(code, &out.cbuf_mask, out.cbuf_used_sizes);
        // Retain constant banks read at compile time via env.ReadCbufValue() (such as
        // compiler constant bank c[0x1] folded by FoldDriverConstBuffer) so Stage1 cbuf
        // hints do not strip them for later PipelineKey variants, probe checks, or captures.
        uint32_t env_cm = ready->env_cbuf_mask;
        while (env_cm != 0u) {
            const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(env_cm));
            env_cm &= env_cm - 1u;
            if (cb < 18u) {
                bump_cb(cb, ready->env_cbuf_end[cb] > 0u ? ready->env_cbuf_end[cb] : 256u);
            }
        }
        out.ssbo_count = static_cast<uint32_t>(program.info.storage_buffers_descriptors.size());
        out.texture_count = static_cast<uint32_t>(program.info.texture_descriptors.size());
        out.image_count = static_cast<uint32_t>(program.info.image_descriptors.size());
        out.uses_render_area = program.info.uses_render_area;
        out.uses_rescaling = program.info.uses_rescaling_uniform;
        out.ok = !out.spirv.empty();
        return out;
    } catch (const std::exception& e) {
        std::snprintf(out.error, sizeof(out.error), "exception: %.100s", e.what());
        return out;
    } catch (...) {
        std::snprintf(out.error, sizeof(out.error), "unknown exception");
        return out;
    }
}

namespace {

struct SpirvTelemetryCounters {
    std::atomic<uint64_t> gfx_sass_compiles{0};
    std::atomic<uint64_t> gfx_sass_ns{0};
    std::atomic<uint64_t> vs_stage_hits{0};
    std::atomic<uint64_t> fs_stage_hits{0};
    std::atomic<uint64_t> cs_sass_compiles{0};
    std::atomic<uint64_t> cs_sass_ns{0};
    std::atomic<uint64_t> mesh_sass_compiles{0};
    std::atomic<uint64_t> mesh_sass_ns{0};
    std::atomic<uint64_t> disk_hits{0};
    std::atomic<uint64_t> disk_misses{0};
};
SpirvTelemetryCounters g_spirv_telemetry{};

struct Hash128 {
    uint64_t k0 = 0xCBF29CE484222325ull;
    uint64_t k1 = 0x9E3779B97F4A7C15ull;

    void MixBytes(const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t i = 0;
        while (i + 8u <= len) {
            uint64_t w = 0;
            std::memcpy(&w, p + i, 8);
            k0 = (k0 ^ w) * 0x100000001B3ull;
            k1 = (k1 ^ (w * 0xBF58476D1CE4E5B9ull)) * 0x94D049BB133111EBull;
            k1 ^= k1 >> 31;
            i += 8u;
        }
        while (i < len) {
            k0 = (k0 ^ p[i]) * 0x100000001B3ull;
            k1 = (k1 ^ (static_cast<uint64_t>(p[i]) + 0x9E3779B9ull)) * 0x94D049BB133111EBull;
            ++i;
        }
    }
    template <typename T>
    void MixPod(const T& v) { MixBytes(&v, sizeof(T)); }
};

struct SpirvKey128 {
    uint64_t k0;
    uint64_t k1;
    bool operator==(const SpirvKey128& o) const { return k0 == o.k0 && k1 == o.k1; }
};
struct SpirvKey128Hash {
    size_t operator()(const SpirvKey128& k) const noexcept {
        return static_cast<size_t>(k.k0 ^ (k.k1 * 0x9E3779B97F4A7C15ull));
    }
};

// Per-stage in-RAM cache for split-set VS and FS translations so a VS shared across N fragment shaders
// or an FS shared across M vertex shaders is never re-translated from SM86 SASS on cold installs.
class StageRamCache {
public:
    static StageRamCache& Instance() {
        static StageRamCache inst;
        return inst;
    }

    struct VsEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
        Shader::VaryingState stores{};
        std::map<Shader::IR::Attribute, Shader::IR::Attribute> legacy_stores_mapping{};
    };

    struct FsVariant {
        Shader::VaryingState eff_mask{};
        std::map<Shader::IR::Attribute, Shader::IR::Attribute> legacy_map{};
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
        uint32_t frag_color_mask = 0xFFFFFFFFu;
    };

    struct FsBucket {
        Shader::VaryingState loads{};
        bool loads_indexed = false;
        bool loads_legacy = false;
        std::vector<FsVariant> variants;
    };

    bool LookupVs(const SpirvKey128& key, const ShaderEnvContext* env_ctx,
                  Switch2SpirvOutput* out, Shader::VaryingState* out_stores,
                  std::vector<CachedEnvProbe>* out_probes,
                  std::map<Shader::IR::Attribute, Shader::IR::Attribute>* out_legacy_map = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = vs_map_.find(key);
        if (it == vs_map_.end()) return false;
        for (const auto& e : it->second) {
            if (VerifyCachedProbes(e.probes, env_ctx, false)) {
                *out = e.out;
                if (out_stores) *out_stores = e.stores;
                if (out_probes) *out_probes = e.probes;
                if (out_legacy_map) *out_legacy_map = e.legacy_stores_mapping;
                g_spirv_telemetry.vs_stage_hits.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    void StoreVs(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                 const Switch2SpirvOutput& out, const Shader::VaryingState& stores,
                 const std::map<Shader::IR::Attribute, Shader::IR::Attribute>& legacy_map) {
        const size_t bytes = out.spirv.size() * sizeof(uint32_t);
        if (bytes > (1024u * 1024u)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (vs_count_ >= 2048u || vs_bytes_ + bytes > (64u * 1024u * 1024u)) {
            vs_map_.clear();
            vs_count_ = 0;
            vs_bytes_ = 0;
        }
        auto& vec = vs_map_[key];
        if (vec.size() < 4u) {
            vec.push_back({probes, out, stores, legacy_map});
            ++vs_count_;
            vs_bytes_ += bytes;
        }
    }

    bool LookupFs(const SpirvKey128& key, const Shader::VaryingState& vs_stores,
                  const std::map<Shader::IR::Attribute, Shader::IR::Attribute>& prev_legacy_map,
                  const ShaderEnvContext* env_ctx, Switch2SpirvOutput* out,
                  uint32_t* out_fmask, std::vector<CachedEnvProbe>* out_probes) {
        std::lock_guard<std::mutex> lk(mtx_);
        auto it = fs_map_.find(key);
        if (it == fs_map_.end()) return false;
        const auto& b = it->second;
        Shader::VaryingState want{};
        want.mask = b.loads_indexed ? vs_stores.mask : (vs_stores.mask & b.loads.mask);
        for (const auto& v : b.variants) {
            if (v.eff_mask.mask == want.mask &&
                (!b.loads_legacy || v.legacy_map == prev_legacy_map) &&
                VerifyCachedProbes(v.probes, env_ctx, false)) {
                *out = v.out;
                if (out_fmask) *out_fmask = v.frag_color_mask;
                if (out_probes) *out_probes = v.probes;
                g_spirv_telemetry.fs_stage_hits.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
        return false;
    }

    void StoreFs(const SpirvKey128& key, const Shader::VaryingState& fs_loads, bool loads_indexed,
                 bool loads_legacy, const Shader::VaryingState& vs_stores,
                 const std::map<Shader::IR::Attribute, Shader::IR::Attribute>& prev_legacy_map,
                 const std::vector<CachedEnvProbe>& probes,
                 const Switch2SpirvOutput& out, uint32_t fmask) {
        const size_t bytes = out.spirv.size() * sizeof(uint32_t);
        if (bytes > (1024u * 1024u)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        if (fs_count_ >= 2048u || fs_bytes_ + bytes > (64u * 1024u * 1024u)) {
            fs_map_.clear();
            fs_count_ = 0;
            fs_bytes_ = 0;
        }
        auto& b = fs_map_[key];
        if (b.variants.empty()) {
            b.loads = fs_loads;
            b.loads_indexed = loads_indexed;
            b.loads_legacy = loads_legacy;
        }
        Shader::VaryingState eff{};
        eff.mask = b.loads_indexed ? vs_stores.mask : (vs_stores.mask & b.loads.mask);
        if (b.variants.size() < 8u) {
            b.variants.push_back({eff, loads_legacy ? prev_legacy_map : std::map<Shader::IR::Attribute, Shader::IR::Attribute>{}, probes, out, fmask});
            ++fs_count_;
            fs_bytes_ += bytes;
        }
    }

    void Clear() {
        std::lock_guard<std::mutex> lk(mtx_);
        vs_map_.clear();
        fs_map_.clear();
        vs_count_ = 0;
        vs_bytes_ = 0;
        fs_count_ = 0;
        fs_bytes_ = 0;
    }

private:
    std::mutex mtx_;
    std::unordered_map<SpirvKey128, std::vector<VsEntry>, SpirvKey128Hash> vs_map_;
    std::unordered_map<SpirvKey128, FsBucket, SpirvKey128Hash> fs_map_;
    size_t vs_count_ = 0;
    size_t vs_bytes_ = 0;
    size_t fs_count_ = 0;
    size_t fs_bytes_ = 0;
};

#ifndef MARIACHII_HOST_BUILD
constexpr uint32_t kSpirvDiskMagic = 0x53505632u; // "SPV2"
constexpr uint32_t kSpirvDiskVersion = 5u;
// Rebuild older graphics entries only if they could contain oversized
// constant ranges. Mesh bundles now serialize the sizes. Compute is unchanged.
constexpr uint8_t kGfxSplitDescriptorSets = 4u;
constexpr uint8_t kBoundedGraphicsFootprint = 8u;
constexpr uint8_t kHasDescriptorArrayStride = 16u;
constexpr uint8_t kHasTextureTypes = 32u;
constexpr uint8_t kHasImageReadWrite = 64u;
constexpr uint8_t kHasTessStages = 128u;

inline bool SpirvUses2dArrayImage(const std::vector<uint32_t>& words) {
    size_t i = 5u; // skip SPIR-V header
    while (i < words.size()) {
        const uint32_t w0 = words[i];
        const uint32_t wc = w0 >> 16;
        const uint32_t op = w0 & 0xFFFFu;
        if (wc == 0u || i + wc > words.size()) break;
        if (op == 54u) break; // OpFunction — all OpTypeImage declarations precede functions
        if (op == 25u && wc >= 9u && words[i + 3u] == 1u && words[i + 5u] == 1u) {
            return true; // OpTypeImage Dim=2D Arrayed=1
        }
        i += wc;
    }
    return false;
}

struct DiskRecHdr {
    uint32_t magic;
    uint32_t version;
    uint32_t kind;          // 1 = graphics pair, 2 = compute
    uint32_t payload_bytes;
    uint64_t checksum;
    uint64_t k0;
    uint64_t k1;
};

struct DiskIdxRec {
    uint32_t kind;
    uint32_t payload_bytes;
    uint64_t payload_off;
    uint64_t checksum;
    uint64_t k0;
    uint64_t k1;
};
static_assert(sizeof(DiskIdxRec) == 40);

using DiskIndexLoc = SpirvPrewarm::Location;

class SpirvDiskCache {
public:
    static SpirvDiskCache& Instance() {
        static SpirvDiskCache inst;
        return inst;
    }

    // Retain immutable compressed records within a bounded session budget.
    // Failed appends can be retried at the same offset without duplicating records.
    void Flush() {
        std::lock_guard<std::mutex> lk(mtx_);
        FinishWarmupLocked();
        if (pending_.empty()) return;
        auto append = [](int fd, const void* ptr, size_t bytes, uint64_t offset) {
            const uint8_t* data = static_cast<const uint8_t*>(ptr);
            for (size_t sent = 0; sent < bytes;) {
                const ssize_t n = ::pwrite(fd, data + sent, bytes - sent, static_cast<off_t>(offset + sent));
                if (n <= 0) return false;
                sent += static_cast<size_t>(n);
            }
            return true;
        };
        if (!pending_.WriteTo([&](const uint8_t* src, size_t n, size_t off) {
                return append(rw_fd_, src, n, write_end_ + off);
            })) {
            platform::Log("spirv_cache: shutdown append failed");
            return;
        }
        write_end_ += pending_.size();
        const size_t idx_bytes = pending_index_.size() * sizeof(DiskIdxRec);
        if (idx_fd_ >= 0 && append(idx_fd_, pending_index_.data(), idx_bytes, idx_end_)) {
            idx_end_ += idx_bytes;
        } else if (idx_fd_ >= 0) {
            // The data file is authoritative. Startup scans an unindexed tail.
            (void)::close(idx_fd_);
            idx_fd_ = -1;
        }
        platform::Log("spirv_cache: saved %zu records (%zu KiB) at shutdown, deferred by cap=%u",
                      pending_index_.size(), pending_.size() / 1024, overflow_);
        pending_.Clear();
        std::vector<DiskIdxRec>().swap(pending_index_);
        overflow_ = 0;
    }

    void Preload() {
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
    }

    void StartWarmup(uint64_t program_id) {
        std::lock_guard<std::mutex> lk(mtx_);
        if (!program_id || warm_ || !HOT_PARAM(spirv_prewarm)) return;
        EnsureLoadedLocked();
        if (rw_fd_ < 0) return;
        warm_.reset(new (std::nothrow) SpirvPrewarm);
        std::snprintf(warm_path_, sizeof(warm_path_),
                      "/data/mariachii/spirv_cache/reads_%016llx_v6.idx",
                      static_cast<unsigned long long>(program_id));
        if (!warm_ || !warm_->Load(warm_path_)) return;
        const auto bind = [&](const auto& index) {
            for (const auto& bucket : index)
                for (const auto& loc : bucket.second) warm_->Validate(loc, write_end_);
        };
        bind(gfx_idx_);
        bind(comp_idx_);
        bind(mesh_idx_);
        warm_running_ = pthread_create(&warm_thread_, nullptr, [](void* opaque) -> void* {
            auto& self = *static_cast<SpirvDiskCache*>(opaque);
            (void)scePthreadSetaffinity(pthread_self(), sched::kBgAcoCpuMasks[1]);
            (void)scePthreadSetprio(pthread_self(), sched::kPrioBgAco + 8);
            const uint64_t start = platform::NowNs();
            auto can_warm = [&] {
                uint64_t avail = 0;
                return HOT_PARAM(spirv_prewarm) && platform::NowNs() - start < 90'000'000'000ull &&
                       (!platform::GetCachedDmStats(&avail) || avail >= (2048ull << 20));
            };
            self.warm_->Follow([&](const DiskIndexLoc& loc, std::vector<uint8_t>& buf, size_t limit) {
                if (!can_warm()) {
                    self.warm_->Stop();
                    return false;
                }
                return ReadPayload(loc, buf, self.rw_fd_, nullptr, limit);
            }, [&] {
                // No wakeups or extra locks on the renderer's demand path.
                if (!can_warm()) return false;
                usleep(25'000);
                return true;
            });
            platform::Log("spirv_cache: preloaded %zu validated records over %.1f ms",
                          self.warm_->Prepared(), static_cast<double>(platform::NowNs() - start) / 1e6);
            return nullptr;
        }, this) == 0;
    }

    bool LookupGfx(const SpirvKey128& key, const ShaderEnvContext* env_ctx, Switch2GraphicsSpirvPair* out,
                   bool count_miss = true) {
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        auto it = gfx_idx_.find(key);
        if (it == gfx_idx_.end() || rw_fd_ < 0) {
            if (count_miss) RecordStatLocked(false);
            return false;
        }
        std::vector<uint8_t> buf;
        for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
            const auto& loc = *where;
            if (!ReadPayloadLocked(loc, buf)) continue;
            Reader rd{buf.data(), buf.size()};
            std::vector<CachedEnvProbe> probes;
            if (!rd.ReadVec(probes, 1024u)) continue;
            if (!VerifyCachedProbes(probes, env_ctx, false)) continue;
            Switch2GraphicsSpirvPair pair{};
            if (DecodeGfxRest(rd, pair)) {
                for (const auto& pr : probes) {
                    if ((pr.kind == 0u || pr.kind == 6u || pr.kind == 7u || pr.kind == 8u) && pr.cbuf_idx < 18u) {
                        const uint32_t need = pr.arg1 + 4u;
                        const uint32_t bit = 1u << pr.cbuf_idx;
                        if (pr.st_idx == 0u) {
                            pair.vs_cbuf_mask |= bit;
                            if (need > pair.vs_cbuf_sizes[pr.cbuf_idx]) pair.vs_cbuf_sizes[pr.cbuf_idx] = need;
                        } else if (pr.st_idx == 1u) {
                            pair.fs_cbuf_mask |= bit;
                            if (need > pair.fs_cbuf_sizes[pr.cbuf_idx]) pair.fs_cbuf_sizes[pr.cbuf_idx] = need;
                        } else if (pr.st_idx == 2u) {
                            pair.gs_cbuf_mask |= bit;
                            if (need > pair.gs_cbuf_sizes[pr.cbuf_idx]) pair.gs_cbuf_sizes[pr.cbuf_idx] = need;
                        } else if (pr.st_idx == 3u) {
                            pair.tcs_cbuf_mask |= bit;
                            if (need > pair.tcs_cbuf_sizes[pr.cbuf_idx]) pair.tcs_cbuf_sizes[pr.cbuf_idx] = need;
                        } else if (pr.st_idx == 4u) {
                            pair.tes_cbuf_mask |= bit;
                            if (need > pair.tes_cbuf_sizes[pr.cbuf_idx]) pair.tes_cbuf_sizes[pr.cbuf_idx] = need;
                        }
                    }
                }
                *out = std::move(pair);
                RecordStatLocked(true);
                return true;
            }
        }
        if (count_miss) RecordStatLocked(false);
        return false;
    }

    void StoreGfx(const SpirvKey128& key, std::vector<CachedEnvProbe> probes, const Switch2GraphicsSpirvPair& pair) {
        std::vector<uint8_t> compressed;
        uint64_t csum = 0;
        if (!CompressRecord(SerializeGfxPayload(probes, pair), compressed, csum)) return;
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        StageCompressedLocked(1u, key, compressed, csum);
    }

    bool LookupComp(const SpirvKey128& key, const ShaderEnvContext* env_ctx, Switch2SpirvOutput* out,
                    bool count_miss = true, bool* out_from_ram = nullptr) {
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        if (auto rit = comp_ram_.find(key); rit != comp_ram_.end()) {
            for (const auto& entry : rit->second) {
                if (VerifyCachedProbes(entry.probes, env_ctx, true)) {
                    *out = entry.out;
                    if (out_from_ram) *out_from_ram = true;
                    RecordStatLocked(true);
                    return true;
                }
            }
        }
        auto it = comp_idx_.find(key);
        if (it == comp_idx_.end() || rw_fd_ < 0) {
            if (count_miss) RecordStatLocked(false);
            return false;
        }
        std::vector<uint8_t> buf;
        for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
            const auto& loc = *where;
            if (!ReadPayloadLocked(loc, buf)) continue;
            Reader rd{buf.data(), buf.size()};
            std::vector<CachedEnvProbe> probes;
            if (!rd.ReadVec(probes, 1024u)) continue;
            if (!VerifyCachedProbes(probes, env_ctx, true)) continue;
            Switch2SpirvOutput res{};
            if (DecodeCompRest(rd, res)) {
                PopulateSsboProbeMetadata(probes, res);
                const size_t spv_bytes = res.spirv.size() * sizeof(uint32_t);
                if (comp_ram_count_ < 256u && spv_bytes <= 256u * 1024u &&
                    comp_ram_bytes_ + spv_bytes <= 4u * 1024u * 1024u) {
                    comp_ram_[key].push_back({std::move(probes), res});
                    ++comp_ram_count_;
                    comp_ram_bytes_ += spv_bytes;
                }
                *out = std::move(res);
                if (out_from_ram) *out_from_ram = false;
                RecordStatLocked(true);
                return true;
            }
        }
        if (count_miss) RecordStatLocked(false);
        return false;
    }

    void StoreComp(const SpirvKey128& key, std::vector<CachedEnvProbe> probes, const Switch2SpirvOutput& out) {
        std::vector<uint8_t> compressed;
        uint64_t csum = 0;
        const bool have_c = CompressRecord(SerializeCompPayload(probes, out), compressed, csum);
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        if (have_c) StageCompressedLocked(2u, key, compressed, csum);
        const size_t spv_bytes = out.spirv.size() * sizeof(uint32_t);
        if (comp_ram_count_ < 256u && spv_bytes <= 256u * 1024u &&
            comp_ram_bytes_ + spv_bytes <= 4u * 1024u * 1024u) {
            comp_ram_[key].push_back({std::move(probes), out});
            ++comp_ram_count_;
            comp_ram_bytes_ += spv_bytes;
        }
    }

    bool LookupMesh(const SpirvKey128& key, const ShaderEnvContext* env_ctx, Switch2MeshSpirvBundle* out) {
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        auto it = mesh_idx_.find(key);
        if (it == mesh_idx_.end() || rw_fd_ < 0) {
            RecordStatLocked(false);
            return false;
        }
        std::vector<uint8_t> buf;
        for (auto where = it->second.rbegin(); where != it->second.rend(); ++where) {
            const auto& loc = *where;
            if (!ReadPayloadLocked(loc, buf)) continue;
            Reader rd{buf.data(), buf.size()};
            std::vector<CachedEnvProbe> probes;
            if (!rd.ReadVec(probes, 1024u)) continue;
            if (!VerifyCachedProbes(probes, env_ctx, false)) continue;
            Switch2MeshSpirvBundle res{};
            if (DecodeMeshRest(rd, res)) {
                *out = std::move(res);
                RecordStatLocked(true);
                return true;
            }
        }
        RecordStatLocked(false);
        return false;
    }

    void StoreMesh(const SpirvKey128& key, std::vector<CachedEnvProbe> probes, const Switch2MeshSpirvBundle& out) {
        std::lock_guard<std::mutex> lk(mtx_);
        EnsureLoadedLocked();
        AppendMeshLocked(key, probes, out);
    }

private:
    static constexpr const char* kCachePath = "/data/mariachii/spirv_cache/sw2_spirv_v6.bin";
    static constexpr const char* kIndexPath = "/data/mariachii/spirv_cache/sw2_spirv_v6.idx";

    static void WriteRaw(std::vector<uint8_t>& buf, const void* p, size_t n) {
        if (n == 0) return;
        const size_t pos = buf.size();
        buf.resize(pos + n);
        std::memcpy(buf.data() + pos, p, n);
    }
    template <typename T>
    static void WritePod(std::vector<uint8_t>& buf, const T& v) { WriteRaw(buf, &v, sizeof(T)); }
    template <typename T>
    static void WriteVec(std::vector<uint8_t>& buf, const std::vector<T>& v) {
        const uint32_t cnt = static_cast<uint32_t>(v.size());
        WritePod(buf, cnt);
        if (cnt > 0) WriteRaw(buf, v.data(), static_cast<size_t>(cnt) * sizeof(T));
    }

    struct Reader {
        const uint8_t* p;
        size_t rem;
        bool ReadRaw(void* dst, size_t n) {
            if (n > rem) return false;
            if (n > 0) std::memcpy(dst, p, n);
            p += n;
            rem -= n;
            return true;
        }
        template <typename T>
        bool ReadPod(T& v) { return ReadRaw(&v, sizeof(T)); }
        template <typename T>
        bool ReadVec(std::vector<T>& v, uint32_t max_cnt = 16u << 20) {
            uint32_t cnt = 0;
            if (!ReadPod(cnt) || cnt > max_cnt) return false;
            if (static_cast<size_t>(cnt) * sizeof(T) > rem) return false;
            v.resize(cnt);
            return cnt == 0 || ReadRaw(v.data(), static_cast<size_t>(cnt) * sizeof(T));
        }
    };

    static bool DecodeGfxRest(Reader& rd, Switch2GraphicsSpirvPair& pair) {
        uint32_t hp_cnt = 0;
        bool ok = rd.ReadVec(pair.vs_spirv) &&
                  rd.ReadVec(pair.gs_spirv) &&
                  rd.ReadVec(pair.fs_spirv) &&
                  rd.ReadVec(pair.bindings, 1024u) &&
                  rd.ReadPod(hp_cnt) && hp_cnt <= 256u;
        if (ok) {
            pair.handle_programs.resize(hp_cnt);
            for (uint32_t i = 0; i < hp_cnt && ok; ++i) ok = rd.ReadVec(pair.handle_programs[i], 4096u);
        }
        uint8_t flags = 0;
        ok = ok && rd.ReadPod(pair.vs_cbuf_mask) && rd.ReadPod(pair.gs_cbuf_mask) &&
             rd.ReadPod(pair.fs_cbuf_mask) &&
             rd.ReadRaw(pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes)) &&
             rd.ReadRaw(pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes)) &&
             rd.ReadRaw(pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes)) &&
             rd.ReadPod(pair.frag_color_mask) && rd.ReadPod(flags) &&
             rd.ReadPod(pair.ptr_list_fill);
        if (ok && (flags & kHasTessStages) != 0u) {
            ok = rd.ReadVec(pair.tcs_spirv) &&
                 rd.ReadVec(pair.tes_spirv) &&
                 rd.ReadPod(pair.tcs_invocations) &&
                 rd.ReadPod(pair.tcs_cbuf_mask) &&
                 rd.ReadPod(pair.tes_cbuf_mask) &&
                 rd.ReadRaw(pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes)) &&
                 rd.ReadRaw(pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
        }
        if (!ok) return false;
        if (!(flags & kBoundedGraphicsFootprint)) {
            if (hp_cnt) return false;
            for (uint32_t i = 0; i < 18u; ++i) {
                if (pair.vs_cbuf_sizes[i] == ConstantFootprint::kFull ||
                    pair.gs_cbuf_sizes[i] == ConstantFootprint::kFull ||
                    pair.fs_cbuf_sizes[i] == ConstantFootprint::kFull) return false;
            }
        }
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : pair.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) &&
            (SpirvUses2dArrayImage(pair.vs_spirv) || SpirvUses2dArrayImage(pair.gs_spirv) ||
             SpirvUses2dArrayImage(pair.fs_spirv))) {
            return false;
        }
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : pair.bindings) {
                if (b.type == 3u) return false;
            }
        }
        pair.uses_render_area = (flags & 1u) != 0;
        pair.uses_rescaling = (flags & 2u) != 0;
        pair.split_descriptor_sets = (flags & kGfxSplitDescriptorSets) != 0;
        pair.ok = !pair.vs_spirv.empty();
        return pair.ok;
    }

    static bool DecodeCompRest(Reader& rd, Switch2SpirvOutput& out) {
        uint32_t hp_cnt = 0;
        bool ok = rd.ReadVec(out.spirv) &&
                  rd.ReadVec(out.bindings, 1024u) &&
                  rd.ReadPod(hp_cnt) && hp_cnt <= 256u;
        if (ok) {
            out.handle_programs.resize(hp_cnt);
            for (uint32_t i = 0; i < hp_cnt && ok; ++i) ok = rd.ReadVec(out.handle_programs[i], 4096u);
        }
        uint8_t flags = 0;
        ok = ok && rd.ReadPod(out.cbuf_mask) &&
             rd.ReadRaw(out.cbuf_used_sizes, sizeof(out.cbuf_used_sizes)) &&
             rd.ReadPod(out.ssbo_count) && rd.ReadPod(out.texture_count) &&
             rd.ReadPod(out.image_count) && rd.ReadPod(out.native_insns) &&
             rd.ReadPod(out.lowered_insns) && rd.ReadPod(flags) &&
             rd.ReadPod(out.ptr_list_fill);
        if (ok && (flags & kHasTessStages) != 0u) {
            ok = rd.ReadPod(out.batch_transfer);
        }
        if (!ok) return false;
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : out.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) && SpirvUses2dArrayImage(out.spirv)) {
            return false;
        }
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : out.bindings) {
                if (b.type == 3u) return false;
            }
        }
        out.uses_render_area = (flags & 1u) != 0;
        out.uses_rescaling = (flags & 2u) != 0;
        out.uses_hmma = (flags & 4u) != 0;
        if (out.uses_hmma && !(flags & kBoundedGraphicsFootprint)) {
            return false; // Recompile legacy scalar-f32 software HMMA entries into packed f16x2
        }
        out.ok = !out.spirv.empty();
        return out.ok;
    }

    static uint64_t ChecksumPayload(const uint8_t* data, size_t len) {
        Hash128 h{};
        h.MixBytes(data, len);
        return h.k0 ^ h.k1;
    }

    void FinishWarmupLocked() {
        if (!warm_) return;
        warm_->Stop();
        if (warm_running_) {
            pthread_join(warm_thread_, nullptr);
            warm_running_ = false;
        }
        platform::Log("spirv_cache: used %zu preloaded records, observed %zu cache locations",
                      warm_->Used(), warm_->Observed());
        warm_->Save(warm_path_);
        warm_.reset();
    }

    bool ReadPayloadLocked(const DiskIndexLoc& loc, std::vector<uint8_t>& buf) {
        if (warm_) {
            warm_->Remember(loc);
            if (warm_->Take(loc, buf)) return true;
        }
        return ReadPayload(loc, buf, rw_fd_, this, 64ull << 20);
    }

    // Background reads cover only committed offsets from the immutable
    // index. Only the foreground may touch uncommitted session data.
    static bool ReadPayload(const DiskIndexLoc& loc, std::vector<uint8_t>& buf, int fd,
                            SpirvDiskCache* foreground, size_t limit) {
        if (loc.payload_bytes == 0u || loc.payload_bytes > limit) return false;
        try {
            buf.resize(loc.payload_bytes);
            size_t got = 0;
            if (foreground && loc.payload_off >= foreground->write_end_) {
                const uint64_t delta = loc.payload_off - foreground->write_end_;
                if (!foreground->pending_.Read(delta, buf.data(), loc.payload_bytes)) return false;
                got = loc.payload_bytes;
            }
            while (got < loc.payload_bytes) {
                const ssize_t n = ::pread(fd, buf.data() + got, loc.payload_bytes - got,
                                          static_cast<off_t>(loc.payload_off + got));
                if (n <= 0) return false;
                got += static_cast<size_t>(n);
            }
            if (ChecksumPayload(buf.data(), buf.size()) != loc.checksum) return false;
            if (buf.size() >= 4u) {
                uint32_t magic = 0;
                std::memcpy(&magic, buf.data(), 4);
                if (magic == 0xFD2FB528u) {
                    const unsigned long long raw_sz = ZSTD_getFrameContentSize(buf.data(), buf.size());
                    if (raw_sz == ZSTD_CONTENTSIZE_ERROR || raw_sz == ZSTD_CONTENTSIZE_UNKNOWN ||
                        raw_sz > limit) {
                        return false;
                    }
                    std::vector<uint8_t> raw(static_cast<size_t>(raw_sz));
                    const size_t dsz = ZSTD_decompress(raw.data(), raw.size(), buf.data(), buf.size());
                    if (ZSTD_isError(dsz) || dsz != raw.size()) return false;
                    buf.swap(raw);
                }
            }
            return true;
        } catch (const std::bad_alloc&) {
            return false;
        }
    }

    void RecordStatLocked(bool hit) {
        if (hit) {
            ++hits_;
            g_spirv_telemetry.disk_hits.fetch_add(1u, std::memory_order_relaxed);
        } else {
            ++misses_;
            g_spirv_telemetry.disk_misses.fetch_add(1u, std::memory_order_relaxed);
        }
        const uint64_t tot = hits_ + misses_;
        if ((tot & 255u) == 0u) {
            platform::Log("spirv_cache: stats hits=%llu misses=%llu (%.1f%% hit)",
                          static_cast<unsigned long long>(hits_),
                          static_cast<unsigned long long>(misses_),
                          100.0 * static_cast<double>(hits_) / static_cast<double>(tot));
        }
    }

    void EnsureLoadedLocked() {
        if (loaded_) return;
        loaded_ = true;
        ::mkdir("/data/mariachii", 0777);
        ::mkdir("/data/mariachii/spirv_cache", 0777);
        const uint64_t t0 = platform::NowNs();
        rw_fd_ = ::open(kCachePath, O_RDWR | O_CREAT, 0666);
        idx_fd_ = ::open(kIndexPath, O_RDWR | O_CREAT, 0666);
        size_t total_bytes = 0;
        size_t gfx_cnt = 0;
        size_t comp_cnt = 0;
        if (rw_fd_ >= 0) {
            static constexpr off_t kSpirvDiskCap = 2048ll * 1024 * 1024;
            struct stat st {};
            if (::fstat(rw_fd_, &st) == 0 && st.st_size > kSpirvDiskCap) {
                platform::Log("spirv_cache: file %.1f MiB > 2048 MiB cap; resetting clean",
                              static_cast<double>(st.st_size) / (1024.0 * 1024.0));
                (void)::ftruncate(rw_fd_, 0);
                if (idx_fd_ >= 0) (void)::ftruncate(idx_fd_, 0);
                st.st_size = 0;
            }
            if (::fstat(rw_fd_, &st) == 0 && st.st_size > 0 && st.st_size <= kSpirvDiskCap) {
                total_bytes = static_cast<size_t>(st.st_size);
                bool used_idx = false;
                uint64_t scanned_end = 0;
                if (idx_fd_ >= 0) {
                    struct stat ist {};
                    if (::fstat(idx_fd_, &ist) == 0 && ist.st_size >= static_cast<off_t>(sizeof(DiskIdxRec))) {
                        const size_t nrec = static_cast<size_t>(ist.st_size) / sizeof(DiskIdxRec);
                        std::vector<DiskIdxRec> recs(nrec);
                        size_t got = 0;
                        const size_t want = nrec * sizeof(DiskIdxRec);
                        while (got < want) {
                            const ssize_t n = ::pread(idx_fd_, reinterpret_cast<uint8_t*>(recs.data()) + got,
                                                      want - got, static_cast<off_t>(got));
                            if (n <= 0) break;
                            got += static_cast<size_t>(n);
                        }
                        if (got == want) {
                            for (const auto& r : recs) {
                                if (r.kind < 1 || r.kind > 3 || !r.payload_bytes ||
                                    r.payload_off != scanned_end + sizeof(DiskRecHdr) ||
                                    r.payload_off > total_bytes || r.payload_bytes > total_bytes - r.payload_off) break;
                                const SpirvKey128 key{r.k0, r.k1};
                                const DiskIndexLoc loc{r.payload_off, r.payload_bytes, r.checksum};
                                if (r.kind == 1u) { gfx_idx_[key].push_back(loc); ++gfx_cnt; }
                                else if (r.kind == 2u) { comp_idx_[key].push_back(loc); ++comp_cnt; }
                                else if (r.kind == 3u) { mesh_idx_[key].push_back(loc); ++gfx_cnt; }
                                const uint64_t end = r.payload_off + r.payload_bytes;
                                scanned_end = end;
                                idx_end_ += sizeof(DiskIdxRec);
                            }
                            used_idx = true;
                        }
                    }
                }
                uint64_t off = used_idx ? scanned_end : 0ull;
                while (off + sizeof(DiskRecHdr) <= total_bytes) {
                    DiskRecHdr hdr{};
                    if (::pread(rw_fd_, &hdr, sizeof(hdr), static_cast<off_t>(off)) != static_cast<ssize_t>(sizeof(hdr))) {
                        break;
                    }
                    if (hdr.magic != kSpirvDiskMagic || hdr.version != kSpirvDiskVersion ||
                        hdr.payload_bytes > (64u * 1024u * 1024u) ||
                        off + sizeof(DiskRecHdr) + hdr.payload_bytes > total_bytes) {
                        break;
                    }
                    const SpirvKey128 key{hdr.k0, hdr.k1};
                    const DiskIndexLoc loc{off + sizeof(DiskRecHdr), hdr.payload_bytes, hdr.checksum};
                    if (hdr.kind == 1u) { gfx_idx_[key].push_back(loc); ++gfx_cnt; }
                    else if (hdr.kind == 2u) { comp_idx_[key].push_back(loc); ++comp_cnt; }
                    else if (hdr.kind == 3u) { mesh_idx_[key].push_back(loc); ++gfx_cnt; }
                    if (idx_fd_ >= 0) {
                        DiskIdxRec ir{hdr.kind, hdr.payload_bytes, loc.payload_off, hdr.checksum, hdr.k0, hdr.k1};
                        if (::pwrite(idx_fd_, &ir, sizeof(ir), static_cast<off_t>(idx_end_)) == static_cast<ssize_t>(sizeof(ir))) {
                            idx_end_ += sizeof(ir);
                        }
                    }
                    off += sizeof(DiskRecHdr) + hdr.payload_bytes;
                }
                write_end_ = off;
            }
        }
        const double ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
        platform::Log("spirv_cache: indexed %zu graphics + %zu compute shaders in %.1f ms (%.1f MiB on disk, ~%zu KiB RAM)",
                      gfx_cnt, comp_cnt, ms, static_cast<double>(total_bytes) / (1024.0 * 1024.0),
                      ((gfx_cnt + comp_cnt) * 48u) / 1024u);
    }

    static bool CompressRecord(const std::vector<uint8_t>& payload,
                               std::vector<uint8_t>& out_buf, uint64_t& out_csum) {
        if (payload.empty()) return false;
        const size_t bound = ZSTD_compressBound(payload.size());
        if (bound > 0 && bound <= (64u * 1024u * 1024u)) {
            out_buf.resize(bound);
            const size_t csz = ZSTD_compress(out_buf.data(), out_buf.size(), payload.data(), payload.size(), 1);
            if (!ZSTD_isError(csz) && csz > 0 && csz < payload.size()) {
                out_buf.resize(csz);
                out_csum = ChecksumPayload(out_buf.data(), out_buf.size());
                return true;
            }
        }
        out_buf = payload;
        out_csum = ChecksumPayload(out_buf.data(), out_buf.size());
        return true;
    }

    void StageCompressedLocked(uint32_t kind, const SpirvKey128& key,
                               const std::vector<uint8_t>& store_buf, uint64_t csum) {
        if (rw_fd_ < 0 || store_buf.empty()) return;
        const size_t store_sz = store_buf.size();
        DiskRecHdr hdr{};
        hdr.magic = kSpirvDiskMagic;
        hdr.version = kSpirvDiskVersion;
        hdr.kind = kind;
        hdr.payload_bytes = static_cast<uint32_t>(store_sz);
        hdr.checksum = csum;
        hdr.k0 = key.k0;
        hdr.k1 = key.k1;
        const uint64_t payload_off = write_end_ + pending_.size() + sizeof(hdr);
        if (pending_index_.size() >= 32768u || payload_off + store_sz > (2048ull << 20) ||
            !pending_.Append(&hdr, sizeof(hdr), store_buf.data(), store_sz)) {
            // Keep using the compiled pipeline. Only persistence is optional.
            ++overflow_;
            return;
        }
        const DiskIndexLoc loc{payload_off, hdr.payload_bytes, hdr.checksum};
        if (warm_) warm_->Remember(loc);
        pending_index_.push_back({kind, hdr.payload_bytes, payload_off, hdr.checksum, key.k0, key.k1});
        if (kind == 1u) gfx_idx_[key].push_back(loc);
        else if (kind == 2u) comp_idx_[key].push_back(loc);
        else if (kind == 3u) mesh_idx_[key].push_back(loc);
    }

    void StageRecordLocked(uint32_t kind, const SpirvKey128& key, const std::vector<uint8_t>& payload) {
        std::vector<uint8_t> compressed;
        uint64_t csum = 0;
        if (!CompressRecord(payload, compressed, csum)) return;
        StageCompressedLocked(kind, key, compressed, csum);
    }

    static std::vector<uint8_t> SerializeGfxPayload(const std::vector<CachedEnvProbe>& probes,
                                                    const Switch2GraphicsSpirvPair& pair) {
        std::vector<uint8_t> pay;
        pay.reserve(4096);
        WriteVec(pay, probes);
        WriteVec(pay, pair.vs_spirv);
        WriteVec(pay, pair.gs_spirv);
        WriteVec(pay, pair.fs_spirv);
        WriteVec(pay, pair.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(pair.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : pair.handle_programs) WriteVec(pay, hp);
        WritePod(pay, pair.vs_cbuf_mask);
        WritePod(pay, pair.gs_cbuf_mask);
        WritePod(pay, pair.fs_cbuf_mask);
        WriteRaw(pay, pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
        WriteRaw(pay, pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
        WriteRaw(pay, pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
        WritePod(pay, pair.frag_color_mask);
        const bool has_tess = !pair.tcs_spirv.empty() || !pair.tes_spirv.empty();
        const uint8_t flags = (pair.uses_render_area ? 1u : 0u) | (pair.uses_rescaling ? 2u : 0u) |
                              (pair.split_descriptor_sets ? kGfxSplitDescriptorSets : 0u) |
                              kBoundedGraphicsFootprint | kHasDescriptorArrayStride | kHasTextureTypes |
                              kHasImageReadWrite | (has_tess ? kHasTessStages : 0u);
        WritePod(pay, flags);
        WritePod(pay, pair.ptr_list_fill);
        if (has_tess) {
            WriteVec(pay, pair.tcs_spirv);
            WriteVec(pay, pair.tes_spirv);
            WritePod(pay, pair.tcs_invocations);
            WritePod(pay, pair.tcs_cbuf_mask);
            WritePod(pay, pair.tes_cbuf_mask);
            WriteRaw(pay, pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes));
            WriteRaw(pay, pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
        }
        return pay;
    }

    static std::vector<uint8_t> SerializeCompPayload(const std::vector<CachedEnvProbe>& probes,
                                                     const Switch2SpirvOutput& out) {
        std::vector<uint8_t> pay;
        pay.reserve(4096);
        WriteVec(pay, probes);
        WriteVec(pay, out.spirv);
        WriteVec(pay, out.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(out.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : out.handle_programs) WriteVec(pay, hp);
        WritePod(pay, out.cbuf_mask);
        WriteRaw(pay, out.cbuf_used_sizes, sizeof(out.cbuf_used_sizes));
        WritePod(pay, out.ssbo_count);
        WritePod(pay, out.texture_count);
        WritePod(pay, out.image_count);
        WritePod(pay, out.native_insns);
        WritePod(pay, out.lowered_insns);
        const uint8_t flags = (out.uses_render_area ? 1u : 0u) | (out.uses_rescaling ? 2u : 0u) |
                              (out.uses_hmma ? (4u | kBoundedGraphicsFootprint) : 0u) |
                              kHasDescriptorArrayStride | kHasTextureTypes |
                              kHasImageReadWrite | (out.batch_transfer.valid ? kHasTessStages : 0u);
        WritePod(pay, flags);
        WritePod(pay, out.ptr_list_fill);
        if (out.batch_transfer.valid) {
            WritePod(pay, out.batch_transfer);
        }
        return pay;
    }

    static bool DecodeMeshRest(Reader& rd, Switch2MeshSpirvBundle& out) {
        uint8_t flags = 0;
        if (!rd.ReadPod(flags) || !(flags & kBoundedGraphicsFootprint)) return false;
        out.has_task = (flags & 1u) != 0;
        out.uses_render_area = (flags & 2u) != 0;
        out.uses_rescaling = (flags & 4u) != 0;
        if (!rd.ReadVec(out.task_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.dist_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.mesh_cs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.emul_vs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.fs_spirv, 4u * 1024u * 1024u)) return false;
        if (!rd.ReadVec(out.bindings, 2048u)) return false;
        if (!(flags & kHasDescriptorArrayStride)) {
            for (const auto& b : out.bindings) {
                if (b.count > 1u) return false;
            }
        }
        if (!(flags & kHasTextureTypes) &&
            (SpirvUses2dArrayImage(out.task_cs_spirv) || SpirvUses2dArrayImage(out.mesh_cs_spirv) ||
             SpirvUses2dArrayImage(out.fs_spirv))) {
            return false;
        }
        if (!(flags & kHasImageReadWrite)) {
            for (const auto& b : out.bindings) {
                if (b.type == 3u) return false;
            }
        }
        uint32_t hp_cnt = 0;
        if (!rd.ReadPod(hp_cnt) || hp_cnt > 2048u) return false;
        out.handle_programs.resize(hp_cnt);
        for (uint32_t i = 0; i < hp_cnt; ++i) {
            if (!rd.ReadVec(out.handle_programs[i], 4096u)) return false;
        }
        if (!rd.ReadPod(out.output_binding) || !rd.ReadPod(out.block_words) ||
            !rd.ReadPod(out.max_primitives) || !rd.ReadPod(out.primitive_vertices) ||
            !rd.ReadPod(out.topology) || !rd.ReadPod(out.payload_stride) ||
            !rd.ReadPod(out.frag_color_mask) ||
            !rd.ReadRaw(out.cbuf_sizes, sizeof(out.cbuf_sizes))) {
            return false;
        }
        out.ok = !out.mesh_cs_spirv.empty() && !out.emul_vs_spirv.empty() && !out.fs_spirv.empty() &&
                 (!out.has_task || (!out.task_cs_spirv.empty() && !out.dist_cs_spirv.empty()));
        return out.ok;
    }

    void AppendMeshLocked(const SpirvKey128& key, const std::vector<CachedEnvProbe>& probes,
                          const Switch2MeshSpirvBundle& out) {
        std::vector<uint8_t> pay;
        pay.reserve(8192);
        WriteVec(pay, probes);
        const uint8_t flags = (out.has_task ? 1u : 0u) | (out.uses_render_area ? 2u : 0u) |
                              (out.uses_rescaling ? 4u : 0u) | kBoundedGraphicsFootprint |
                              kHasDescriptorArrayStride | kHasTextureTypes | kHasImageReadWrite;
        WritePod(pay, flags);
        WriteVec(pay, out.task_cs_spirv);
        WriteVec(pay, out.dist_cs_spirv);
        WriteVec(pay, out.mesh_cs_spirv);
        WriteVec(pay, out.emul_vs_spirv);
        WriteVec(pay, out.fs_spirv);
        WriteVec(pay, out.bindings);
        const uint32_t hp_cnt = static_cast<uint32_t>(out.handle_programs.size());
        WritePod(pay, hp_cnt);
        for (const auto& hp : out.handle_programs) WriteVec(pay, hp);
        WritePod(pay, out.output_binding);
        WritePod(pay, out.block_words);
        WritePod(pay, out.max_primitives);
        WritePod(pay, out.primitive_vertices);
        WritePod(pay, out.topology);
        WritePod(pay, out.payload_stride);
        WritePod(pay, out.frag_color_mask);
        WriteRaw(pay, out.cbuf_sizes, sizeof(out.cbuf_sizes));
        StageRecordLocked(3u, key, pay);
    }

    std::mutex mtx_;
    bool loaded_ = false;
    int rw_fd_ = -1;
    int idx_fd_ = -1;
    PendingRecords<1u << 20, 96> pending_;
    std::unique_ptr<SpirvPrewarm> warm_;
    pthread_t warm_thread_{};
    bool warm_running_ = false;
    char warm_path_[128]{};
    std::vector<DiskIdxRec> pending_index_;
    uint32_t overflow_ = 0;
    uint64_t write_end_ = 0;
    uint64_t idx_end_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> gfx_idx_;
    struct CompRamEntry {
        std::vector<CachedEnvProbe> probes;
        Switch2SpirvOutput out;
    };
    std::unordered_map<SpirvKey128, std::vector<CompRamEntry>, SpirvKey128Hash> comp_ram_;
    size_t comp_ram_count_ = 0;
    size_t comp_ram_bytes_ = 0;
    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> comp_idx_;
    std::unordered_map<SpirvKey128, std::vector<DiskIndexLoc>, SpirvKey128Hash> mesh_idx_;
};
#endif

} // namespace

SpirvCompileStats GetSpirvCompileStats() {
    SpirvCompileStats s{};
    s.gfx_sass_compiles = g_spirv_telemetry.gfx_sass_compiles.load(std::memory_order_relaxed);
    s.gfx_sass_ns = g_spirv_telemetry.gfx_sass_ns.load(std::memory_order_relaxed);
    s.vs_stage_hits = g_spirv_telemetry.vs_stage_hits.load(std::memory_order_relaxed);
    s.fs_stage_hits = g_spirv_telemetry.fs_stage_hits.load(std::memory_order_relaxed);
    s.cs_sass_compiles = g_spirv_telemetry.cs_sass_compiles.load(std::memory_order_relaxed);
    s.cs_sass_ns = g_spirv_telemetry.cs_sass_ns.load(std::memory_order_relaxed);
    s.mesh_sass_compiles = g_spirv_telemetry.mesh_sass_compiles.load(std::memory_order_relaxed);
    s.mesh_sass_ns = g_spirv_telemetry.mesh_sass_ns.load(std::memory_order_relaxed);
    s.disk_hits = g_spirv_telemetry.disk_hits.load(std::memory_order_relaxed);
    s.disk_misses = g_spirv_telemetry.disk_misses.load(std::memory_order_relaxed);
    return s;
}

void RewriteSpirvDescriptorSet(std::vector<uint32_t>& spv, uint32_t new_set) {
    if (spv.size() < 6u || spv[0] != 0x07230203u) return;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t w = spv[i];
        const uint32_t wc = w >> 16;
        const uint32_t op = w & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == 54u /*OpFunction*/) break;
        if (op == 71u /*OpDecorate*/ && wc >= 4u && spv[i + 2u] == 34u /*DecorationDescriptorSet*/) {
            spv[i + 3u] = new_set;
        }
        i += wc;
    }
}

void FlushSpirvDiskCache() {
#ifndef MARIACHII_HOST_BUILD
    SpirvDiskCache::Instance().Flush();
#endif
}

void PreloadSpirvDiskCache() {
#ifndef MARIACHII_HOST_BUILD
    SpirvDiskCache::Instance().Preload();
#endif
}

void PrewarmSpirvDiskCache(uint64_t program_id) {
#ifndef MARIACHII_HOST_BUILD
    SpirvDiskCache::Instance().StartWarmup(program_id);
#else
    (void)program_id;
#endif
}

void ClearStageRamCache() {
    StageRamCache::Instance().Clear();
}

Switch2SpirvOutput CompileSwitch2ShaderToSpirv(const uint8_t* fastmem_base, uint64_t shader_cpu_va,
                                               uint64_t shader_gpu_va, uint32_t stage) {
    Shader::Backend::Bindings bindings{};
    return CompileSwitch2StageInternal(fastmem_base, shader_cpu_va, shader_gpu_va, stage, bindings);
}

Switch2GraphicsSpirvPair CompileSwitch2GraphicsPairToSpirv(const uint8_t* fastmem_base,
                                                           uint64_t vs_cpu_va, uint64_t vs_gpu_va,
                                                           uint64_t fs_cpu_va, uint64_t fs_gpu_va,
                                                           const ShaderEnvContext* env_ctx,
                                                           uint64_t gs_cpu_va, uint64_t gs_gpu_va,
                                                           uint64_t tcs_cpu_va, uint64_t tcs_gpu_va,
                                                           uint64_t tes_cpu_va, uint64_t tes_gpu_va) {
    Switch2GraphicsSpirvPair pair{};
    pair.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
    pair.xfb_layout_hash = (env_ctx && env_ctx->has_xfb) ? env_ctx->xfb_layout_hash : 0ull;
    pair.xfb_raster_discard = (env_ctx && env_ctx->has_xfb && env_ctx->xfb_raster_discard);
    const bool is_maxwell = (env_ctx != nullptr && env_ctx->is_maxwell_sass);
    const bool has_tcs = (tcs_gpu_va != 0ull && tcs_cpu_va >= 0x100000ULL && tcs_cpu_va < 0x4000000000ULL);
    const bool has_tes = (tes_gpu_va != 0ull && tes_cpu_va >= 0x100000ULL && tes_cpu_va < 0x4000000000ULL);
    const bool has_tess = has_tcs && has_tes;
    const bool has_gs = (gs_gpu_va != 0ull && gs_cpu_va >= 0x100000ULL && gs_cpu_va < 0x4000000000ULL);
    const bool has_fs = (fs_gpu_va != 0ull);
    const bool split_sets = (env_ctx != nullptr && env_ctx->split_descriptor_sets &&
                             !has_gs && !has_tess && !env_ctx->has_xfb && !is_maxwell);
    CapturedAmpereStage vs_cap{};
    CapturedAmpereStage tcs_cap{};
    CapturedAmpereStage tes_cap{};
    CapturedAmpereStage gs_cap{};
    CapturedAmpereStage fs_cap{};
    if (!is_maxwell) {
        vs_cap = CaptureAmpereStage(fastmem_base, vs_cpu_va, false, env_ctx);
        if (!vs_cap.ok) {
            std::snprintf(pair.error, sizeof(pair.error), "VS: %.110s", vs_cap.error);
            return pair;
        }
        if (has_tess) {
            tcs_cap = CaptureAmpereStage(fastmem_base, tcs_cpu_va, false, env_ctx);
            if (!tcs_cap.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "TCS: %.110s", tcs_cap.error);
                return pair;
            }
            tes_cap = CaptureAmpereStage(fastmem_base, tes_cpu_va, false, env_ctx);
            if (!tes_cap.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "TES: %.110s", tes_cap.error);
                return pair;
            }
        }
        if (has_gs) {
            gs_cap = CaptureAmpereStage(fastmem_base, gs_cpu_va, false, env_ctx);
            if (!gs_cap.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "GS: %.110s", gs_cap.error);
                return pair;
            }
        }
        if (has_fs) {
            fs_cap = CaptureAmpereStage(fastmem_base, fs_cpu_va, false, env_ctx);
            if (!fs_cap.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "FS: %.110s", fs_cap.error);
                return pair;
            }
        }
    }

#ifndef MARIACHII_HOST_BUILD
    // VS and FS are position-independent (opcode 0x34e is GS-only): omit vs_gpu_va/fs_gpu_va from the
    // canonical key so streamed world-chunk shader duplicates reuse cached SPIR-V across guest VAs.
    auto build_gfx_key = [&](bool include_vas) -> SpirvKey128 {
        Hash128 kh{};
        const uint32_t kind_tag = 1u;
        kh.MixPod(kind_tag);
        kh.MixPod(g_host_max_subgroup);
        const uint8_t prof_bits = 8u | (g_host_is_radv ? 1u : 0u) | (has_gs ? 2u : 0u) | (has_fs ? 4u : 0u) |
                                  (split_sets ? 16u : 0u) | (has_tess ? 32u : 0u);
        kh.MixPod(prof_bits);
        if (include_vas) {
            kh.MixPod(vs_gpu_va);
            if (has_tess) {
                kh.MixPod(tcs_gpu_va);
                kh.MixPod(tes_gpu_va);
            }
            kh.MixPod(gs_gpu_va);
            kh.MixPod(fs_gpu_va);
        } else if (has_gs) {
            kh.MixPod(gs_gpu_va);
        }
        const uint8_t env_bits = (env_ctx && env_ctx->depth_zero_to_one ? 1u : 0u) |
                                 (env_ctx && env_ctx->y_negate ? 2u : 0u) |
                                 (env_ctx && env_ctx->has_hle_draw_params ? 4u : 0u) |
                                 (env_ctx && env_ctx->has_vtx_attribs ? 8u : 0u) |
                                 ((env_ctx && !env_ctx->is_proprietary_driver) ? 16u : 0u) |
                                 (env_ctx && env_ctx->f2i_nan_indefinite ? 32u : 0u) |
                                 (env_ctx && !env_ctx->viewport_scale_offset_enabled ? 64u : 0u);
        kh.MixPod(env_bits);
        if (env_ctx && env_ctx->has_tex_cb_slot && env_ctx->tex_cb_slot != 2u) {
            kh.MixPod(env_ctx->tex_cb_slot);
        }
        const uint32_t topo_dec = env_ctx ? static_cast<uint32_t>(DecodeInputTopology(env_ctx->topology)) : 0u;
        kh.MixPod(topo_dec);
        if (env_ctx && env_ctx->topology == 0u) kh.MixPod(env_ctx->point_size); // baked into the vertex shader
        if (env_ctx && env_ctx->has_hle_draw_params) {
            kh.MixPod(env_ctx->hle_cb_bank);
            kh.MixPod(env_ctx->hle_bv_off);
            kh.MixPod(env_ctx->hle_bi_off);
        }
        if (env_ctx && env_ctx->has_vtx_attribs) {
            uint8_t vtypes[32]{};
            for (uint32_t a = 0; a < 32u; ++a) {
                const uint32_t reg = env_ctx->vtx_attrib_regs[a];
                if (reg != 0 && ((reg >> 6) & 1u) == 0) {
                    vtypes[a] = static_cast<uint8_t>(((reg >> 27) & 7u) + 1u);
                }
            }
            kh.MixBytes(vtypes, sizeof(vtypes));
        }
        kh.MixPod(vs_cap.sph);
        kh.MixBytes(vs_cap.native_code.data(), vs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
        if (env_ctx != nullptr && env_ctx->has_xfb) {
            kh.MixPod(0x58464231u);
            kh.MixPod(env_ctx->xfb_layout_hash);
        }
        if (has_tess) {
            const uint32_t tp = env_ctx ? env_ctx->tess_params : 0u;
            kh.MixPod(tp);
            kh.MixPod(tcs_cap.sph);
            kh.MixBytes(tcs_cap.native_code.data(), tcs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
            kh.MixPod(tes_cap.sph);
            kh.MixBytes(tes_cap.native_code.data(), tes_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
        }
        if (has_gs) {
            const uint32_t gs_sg_tag = (g_host_is_radv && (g_host_sg32_stages & 0x08u) == 0u) ? 64u : g_host_max_subgroup;
            kh.MixPod(gs_sg_tag);
            kh.MixPod(2u); // linked generic interface layout + passthrough trim & unread GS output prune
            kh.MixPod(gs_cap.sph);
            kh.MixBytes(gs_cap.native_code.data(), gs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
        }
        if (has_fs) {
            kh.MixPod(fs_cap.sph);
            kh.MixBytes(fs_cap.native_code.data(), fs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
        }
        return {kh.k0, kh.k1};
    };
    const SpirvKey128 dkey = is_maxwell ? SpirvKey128{} : build_gfx_key(false);
    if (!is_maxwell &&
        (SpirvDiskCache::Instance().LookupGfx(dkey, env_ctx, &pair, /*count_miss=*/false) ||
         SpirvDiskCache::Instance().LookupGfx(build_gfx_key(true), env_ctx, &pair, /*count_miss=*/true))) {
        pair.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
        pair.xfb_layout_hash = (env_ctx && env_ctx->has_xfb) ? env_ctx->xfb_layout_hash : 0ull;
        pair.xfb_raster_discard = (env_ctx && env_ctx->has_xfb && env_ctx->xfb_raster_discard);
        return pair;
    }
    std::vector<CachedEnvProbe> probe_log;
    probe_log.reserve(16);
    std::vector<CachedEnvProbe>* probe_ptr = &probe_log;
#else
    std::vector<CachedEnvProbe> probe_log;
    probe_log.reserve(16);
    std::vector<CachedEnvProbe>* probe_ptr = split_sets ? &probe_log : nullptr;
#endif

    const uint64_t t_sass_gfx0 = platform::NowNs();
    const CapturedAmpereStage* vs_cap_p = is_maxwell ? nullptr : &vs_cap;
    const CapturedAmpereStage* tcs_cap_p = is_maxwell ? nullptr : &tcs_cap;
    const CapturedAmpereStage* tes_cap_p = is_maxwell ? nullptr : &tes_cap;
    const CapturedAmpereStage* gs_cap_p = is_maxwell ? nullptr : &gs_cap;
    const CapturedAmpereStage* fs_cap_p = is_maxwell ? nullptr : &fs_cap;

    if (split_sets) {
        auto build_vs_stage_key = [&]() -> SpirvKey128 {
            Hash128 kh{};
            kh.MixPod(uint32_t{0x56533131u});
            kh.MixPod(g_host_max_subgroup);
            kh.MixPod(uint8_t(g_host_is_radv ? 1u : 0u));
            const uint8_t env_bits = (env_ctx->depth_zero_to_one ? 1u : 0u) |
                                     (env_ctx->y_negate ? 2u : 0u) |
                                     (env_ctx->has_hle_draw_params ? 4u : 0u) |
                                     (env_ctx->has_vtx_attribs ? 8u : 0u) |
                                     ((!env_ctx->is_proprietary_driver) ? 16u : 0u) |
                                     (env_ctx->f2i_nan_indefinite ? 32u : 0u) |
                                     (!env_ctx->viewport_scale_offset_enabled ? 64u : 0u);
            kh.MixPod(env_bits);
            if (env_ctx->has_tex_cb_slot && env_ctx->tex_cb_slot != 2u) kh.MixPod(env_ctx->tex_cb_slot);
            const uint32_t topo_dec = static_cast<uint32_t>(DecodeInputTopology(env_ctx->topology));
            kh.MixPod(topo_dec);
            if (env_ctx->topology == 0u) kh.MixPod(env_ctx->point_size);
            if (env_ctx->has_hle_draw_params) {
                kh.MixPod(env_ctx->hle_cb_bank);
                kh.MixPod(env_ctx->hle_bv_off);
                kh.MixPod(env_ctx->hle_bi_off);
            }
            if (env_ctx->has_vtx_attribs) {
                uint8_t vtypes[32]{};
                for (uint32_t a = 0; a < 32u; ++a) {
                    const uint32_t reg = env_ctx->vtx_attrib_regs[a];
                    if (reg != 0 && ((reg >> 6) & 1u) == 0) {
                        vtypes[a] = static_cast<uint8_t>(((reg >> 27) & 7u) + 1u);
                    }
                }
                kh.MixBytes(vtypes, sizeof(vtypes));
            }
            kh.MixPod(vs_cap.sph);
            kh.MixBytes(vs_cap.native_code.data(), vs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
            return {kh.k0, kh.k1};
        };
        auto build_fs_stage_key = [&]() -> SpirvKey128 {
            Hash128 kh{};
            kh.MixPod(uint32_t{0x46533131u});
            kh.MixPod(g_host_max_subgroup);
            kh.MixPod(uint8_t(g_host_is_radv ? 1u : 0u));
            const uint8_t env_bits = (env_ctx->y_negate ? 2u : 0u) |
                                     ((!env_ctx->is_proprietary_driver) ? 16u : 0u) |
                                     (env_ctx->f2i_nan_indefinite ? 32u : 0u);
            kh.MixPod(env_bits);
            if (env_ctx->has_tex_cb_slot && env_ctx->tex_cb_slot != 2u) kh.MixPod(env_ctx->tex_cb_slot);
            kh.MixPod(fs_cap.sph);
            kh.MixBytes(fs_cap.native_code.data(), fs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
            return {kh.k0, kh.k1};
        };

        bool did_sass = false;
        const SpirvKey128 vs_key = build_vs_stage_key();
        Switch2SpirvOutput vs{};
        Shader::VaryingState vs_stores{};
        std::map<Shader::IR::Attribute, Shader::IR::Attribute> vs_legacy_map{};
        std::vector<CachedEnvProbe> vs_probes;
        if (!StageRamCache::Instance().LookupVs(vs_key, env_ctx, &vs, &vs_stores, &vs_probes,
                                                &vs_legacy_map)) {
            did_sass = true;
            vs_probes.reserve(8);
            Shader::Backend::Bindings vs_bindings{};
            vs = CompileSwitch2StageInternal(fastmem_base, vs_cpu_va, vs_gpu_va, 1u, vs_bindings,
                                             nullptr, &vs_stores, env_ctx, nullptr, true, &vs_probes,
                                             vs_cap_p, nullptr, nullptr, false, false, nullptr,
                                             nullptr, &vs_legacy_map);
            if (!vs.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "VS: %.110s", vs.error);
                return pair;
            }
            StageRamCache::Instance().StoreVs(vs_key, vs_probes, vs, vs_stores, vs_legacy_map);
        }
        probe_log.insert(probe_log.end(), vs_probes.begin(), vs_probes.end());

        pair.vs_spirv = std::move(vs.spirv);
        pair.handle_programs = std::move(vs.handle_programs);
        pair.bindings = std::move(vs.bindings);
        pair.vs_cbuf_mask = vs.cbuf_mask;
        std::memcpy(pair.vs_cbuf_sizes, vs.cbuf_used_sizes, sizeof(pair.vs_cbuf_sizes));
        pair.uses_render_area = vs.uses_render_area;
        pair.uses_rescaling = vs.uses_rescaling;
        pair.ptr_list_fill = vs.ptr_list_fill;
        pair.split_descriptor_sets = true;

        if (!has_fs) {
            pair.frag_color_mask = 0u;
            pair.ok = true;
            if (did_sass) {
                g_spirv_telemetry.gfx_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
                g_spirv_telemetry.gfx_sass_ns.fetch_add(platform::NowNs() - t_sass_gfx0, std::memory_order_relaxed);
            }
#ifndef MARIACHII_HOST_BUILD
            SpirvDiskCache::Instance().StoreGfx(dkey, std::move(probe_log), pair);
#endif
            return pair;
        }

        const SpirvKey128 fs_key = build_fs_stage_key();
        Switch2SpirvOutput fs{};
        uint32_t fmask = 0xFFFFFFFFu;
        std::vector<CachedEnvProbe> fs_probes;
        if (!StageRamCache::Instance().LookupFs(fs_key, vs_stores, vs_legacy_map, env_ctx, &fs,
                                                &fmask, &fs_probes)) {
            did_sass = true;
            fs_probes.reserve(8);
            std::optional<TranslatedStage> fs_ir;
            Switch2SpirvOutput link_error{};
            if (!TranslateStage(fs_ir, link_error, fastmem_base, fs_cpu_va, fs_gpu_va, 5u,
                                env_ctx, &fs_probes, fs_cap_p)) {
                std::snprintf(pair.error, sizeof(pair.error), "FS: %.110s", link_error.error);
                return pair;
            }
            const Shader::VaryingState fs_loads = fs_ir->program.info.loads;
            const bool fs_loads_idx = fs_ir->program.info.loads_indexed_attributes;
            const bool fs_loads_legacy = fs_ir->program.info.loads.Legacy();
            Shader::Backend::Bindings fs_bindings{};
            fs = CompileSwitch2StageInternal(fastmem_base, fs_cpu_va, fs_gpu_va, 5u, fs_bindings,
                                             &vs_stores, nullptr, env_ctx, &fmask, false, &fs_probes,
                                             fs_cap_p, &*fs_ir, nullptr, false, false, nullptr,
                                             &vs_legacy_map, nullptr);
            if (!fs.ok) {
                std::snprintf(pair.error, sizeof(pair.error), "FS: %.110s", fs.error);
                return pair;
            }
            RewriteSpirvDescriptorSet(fs.spirv, 1u);
            StageRamCache::Instance().StoreFs(fs_key, fs_loads, fs_loads_idx, fs_loads_legacy,
                                              vs_stores, vs_legacy_map, fs_probes, fs, fmask);
        }
        probe_log.insert(probe_log.end(), fs_probes.begin(), fs_probes.end());

        pair.fs_spirv = std::move(fs.spirv);
        const uint32_t fs_hp_base = static_cast<uint32_t>(pair.handle_programs.size());
        for (auto& hp : fs.handle_programs) pair.handle_programs.push_back(std::move(hp));
        for (auto& b : fs.bindings) {
            if (b.handle_program != 0xFFFFFFFFu) b.handle_program += fs_hp_base;
        }
        pair.bindings.insert(pair.bindings.end(), fs.bindings.begin(), fs.bindings.end());
        pair.fs_cbuf_mask = fs.cbuf_mask;
        std::memcpy(pair.fs_cbuf_sizes, fs.cbuf_used_sizes, sizeof(pair.fs_cbuf_sizes));
        pair.frag_color_mask = fmask;
        pair.uses_render_area = pair.uses_render_area || fs.uses_render_area;
        pair.uses_rescaling = pair.uses_rescaling || fs.uses_rescaling;
        pair.ok = true;
        if (did_sass) {
            g_spirv_telemetry.gfx_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
            g_spirv_telemetry.gfx_sass_ns.fetch_add(platform::NowNs() - t_sass_gfx0, std::memory_order_relaxed);
        }
#ifndef MARIACHII_HOST_BUILD
        SpirvDiskCache::Instance().StoreGfx(dkey, std::move(probe_log), pair);
#endif
        return pair;
    }

    Shader::Backend::Bindings bindings{};
    // Translate the next stage before emitting its producer when linking with GS.
    // Descriptor bindings advance in VS -> [TCS -> TES] -> [GS] -> [FS] order.
    std::optional<TranslatedStage> gs_ir, fs_ir;
    Switch2SpirvOutput link_error{};
    if (has_gs && !TranslateStage(gs_ir, link_error, fastmem_base, gs_cpu_va, gs_gpu_va, 4u,
                                  env_ctx, probe_ptr, gs_cap_p)) {
        std::snprintf(pair.error, sizeof(pair.error), "GS: %.110s", link_error.error);
        return pair;
    }
    Shader::VaryingState vs_stores{};
    std::map<Shader::IR::Attribute, Shader::IR::Attribute> vs_legacy_map{};
    const bool vs_feeds_gs = has_gs && !has_tess;
    auto vs = CompileSwitch2StageInternal(fastmem_base, vs_cpu_va, vs_gpu_va, 1u, bindings,
                                          nullptr, &vs_stores, env_ctx, nullptr, !has_tess && !has_gs,
                                          probe_ptr, vs_cap_p, nullptr,
                                          (vs_feeds_gs && gs_ir) ? &gs_ir->program.info : nullptr,
                                          /*pack_inputs=*/false, /*pack_outputs=*/vs_feeds_gs,
                                          nullptr, nullptr, &vs_legacy_map);
    if (!vs.ok) {
        std::snprintf(pair.error, sizeof(pair.error), "VS: %.110s", vs.error);
        return pair;
    }
    Shader::VaryingState tcs_stores{};
    Shader::VaryingState tes_stores{};
    std::map<Shader::IR::Attribute, Shader::IR::Attribute> tcs_legacy_map{};
    std::map<Shader::IR::Attribute, Shader::IR::Attribute> tes_legacy_map{};
    Switch2SpirvOutput tcs{};
    Switch2SpirvOutput tes{};
    if (has_tess) {
        tcs = CompileSwitch2StageInternal(fastmem_base, tcs_cpu_va, tcs_gpu_va, 2u, bindings,
                                          &vs_stores, &tcs_stores, env_ctx, nullptr, false,
                                          probe_ptr, tcs_cap_p, nullptr, nullptr, false, false,
                                          nullptr, &vs_legacy_map, &tcs_legacy_map);
        if (!tcs.ok) {
            std::snprintf(pair.error, sizeof(pair.error), "TCS: %.110s", tcs.error);
            return pair;
        }
        tes = CompileSwitch2StageInternal(fastmem_base, tes_cpu_va, tes_gpu_va, 3u, bindings,
                                          &tcs_stores, &tes_stores, env_ctx, nullptr, !has_gs,
                                          probe_ptr, tes_cap_p, nullptr,
                                          (has_gs && gs_ir) ? &gs_ir->program.info : nullptr,
                                          /*pack_inputs=*/false, /*pack_outputs=*/has_gs,
                                          nullptr, &tcs_legacy_map, &tes_legacy_map);
        if (!tes.ok) {
            std::snprintf(pair.error, sizeof(pair.error), "TES: %.110s", tes.error);
            return pair;
        }
    }
    const Shader::VaryingState* gs_prev = has_tess ? &tes_stores : &vs_stores;
    const auto* gs_prev_legacy = has_tess ? &tes_legacy_map : &vs_legacy_map;
    Shader::VaryingState gs_stores{};
    std::map<Shader::IR::Attribute, Shader::IR::Attribute> gs_legacy_map{};
    Switch2SpirvOutput gs{};
    if (has_gs) {
        if (has_fs && !TranslateStage(fs_ir, link_error, fastmem_base, fs_cpu_va, fs_gpu_va, 5u,
                                      env_ctx, probe_ptr, fs_cap_p)) {
            std::snprintf(pair.error, sizeof(pair.error), "FS: %.110s", link_error.error);
            return pair;
        }
        // Emulated passthrough geometry shaders copy every generic in their mask; drop generics
        // the preceding stage never writes so RADV stays within AMD's 128 output-component limit,
        // and prune any geometry outputs the fragment shader never reads.
        Shader::Maxwell::TrimGeometryPassthrough(gs_ir->program, *gs_prev);
        if (fs_ir && !fs_ir->program.info.loads_indexed_attributes &&
            !fs_ir->program.info.loads.Legacy() && !gs_ir->program.info.stores.Legacy()) {
            auto& gstores = gs_ir->program.info.stores;
            for (size_t idx = 0; idx < Shader::IR::NUM_GENERICS; ++idx) {
                if (!fs_ir->program.info.loads.Generic(idx)) {
                    for (size_t el = 0; el < 4; ++el) {
                        gstores.Set(Shader::IR::Attribute::Generic0X + idx * 4 + el, false);
                    }
                }
            }
        }
        Shader::InputTopology gs_tess_topo = Shader::InputTopology::Triangles;
        if (has_tess) {
            const uint32_t tp = env_ctx ? env_ctx->tess_params : 0u;
            const uint32_t dom = tp & 3u;
            const uint32_t oprim = (tp >> 8) & 3u;
            if (oprim == 0u) gs_tess_topo = Shader::InputTopology::Points;
            else if (oprim == 1u || dom == 0u) gs_tess_topo = Shader::InputTopology::Lines;
            else gs_tess_topo = Shader::InputTopology::Triangles;
        }
        gs = CompileSwitch2StageInternal(fastmem_base, gs_cpu_va, gs_gpu_va, 4u, bindings,
                                         gs_prev, &gs_stores, env_ctx, nullptr, true, probe_ptr, gs_cap_p,
                                         &*gs_ir, fs_ir ? &fs_ir->program.info : nullptr,
                                         /*pack_inputs=*/true, /*pack_outputs=*/true,
                                         has_tess ? &gs_tess_topo : nullptr,
                                         gs_prev_legacy, &gs_legacy_map);
        gs_ir.reset();
        if (!gs.ok) {
            std::snprintf(pair.error, sizeof(pair.error), "GS: %.110s", gs.error);
            return pair;
        }
    }
    const Shader::VaryingState* fs_prev = has_gs ? &gs_stores : (has_tess ? &tes_stores : &vs_stores);
    const auto* fs_prev_legacy = has_gs ? &gs_legacy_map : (has_tess ? &tes_legacy_map : &vs_legacy_map);
    pair.vs_spirv = std::move(vs.spirv);
    pair.handle_programs = std::move(vs.handle_programs);
    pair.bindings = std::move(vs.bindings);
    pair.vs_cbuf_mask = vs.cbuf_mask;
    std::memcpy(pair.vs_cbuf_sizes, vs.cbuf_used_sizes, sizeof(pair.vs_cbuf_sizes));
    pair.uses_render_area = vs.uses_render_area;
    pair.uses_rescaling = vs.uses_rescaling;
    pair.ptr_list_fill = vs.ptr_list_fill;
    if (has_tess) {
        pair.tcs_spirv = std::move(tcs.spirv);
        pair.tcs_invocations = tcs.invocations;
        const uint32_t tcs_hp_base = static_cast<uint32_t>(pair.handle_programs.size());
        for (auto& hp : tcs.handle_programs) pair.handle_programs.push_back(std::move(hp));
        for (auto& b : tcs.bindings) {
            if (b.handle_program != 0xFFFFFFFFu) b.handle_program += tcs_hp_base;
        }
        pair.bindings.insert(pair.bindings.end(), tcs.bindings.begin(), tcs.bindings.end());
        pair.tcs_cbuf_mask = tcs.cbuf_mask;
        std::memcpy(pair.tcs_cbuf_sizes, tcs.cbuf_used_sizes, sizeof(pair.tcs_cbuf_sizes));
        pair.uses_render_area = pair.uses_render_area || tcs.uses_render_area;
        pair.uses_rescaling = pair.uses_rescaling || tcs.uses_rescaling;

        pair.tes_spirv = std::move(tes.spirv);
        const uint32_t tes_hp_base = static_cast<uint32_t>(pair.handle_programs.size());
        for (auto& hp : tes.handle_programs) pair.handle_programs.push_back(std::move(hp));
        for (auto& b : tes.bindings) {
            if (b.handle_program != 0xFFFFFFFFu) b.handle_program += tes_hp_base;
        }
        pair.bindings.insert(pair.bindings.end(), tes.bindings.begin(), tes.bindings.end());
        pair.tes_cbuf_mask = tes.cbuf_mask;
        std::memcpy(pair.tes_cbuf_sizes, tes.cbuf_used_sizes, sizeof(pair.tes_cbuf_sizes));
        pair.uses_render_area = pair.uses_render_area || tes.uses_render_area;
        pair.uses_rescaling = pair.uses_rescaling || tes.uses_rescaling;
    }
    if (has_gs) {
        pair.gs_spirv = std::move(gs.spirv);
        const uint32_t gs_hp_base = static_cast<uint32_t>(pair.handle_programs.size());
        for (auto& hp : gs.handle_programs) pair.handle_programs.push_back(std::move(hp));
        for (auto& b : gs.bindings) {
            if (b.handle_program != 0xFFFFFFFFu) b.handle_program += gs_hp_base;
        }
        pair.bindings.insert(pair.bindings.end(), gs.bindings.begin(), gs.bindings.end());
        pair.gs_cbuf_mask = gs.cbuf_mask;
        std::memcpy(pair.gs_cbuf_sizes, gs.cbuf_used_sizes, sizeof(pair.gs_cbuf_sizes));
        pair.uses_render_area = pair.uses_render_area || gs.uses_render_area;
        pair.uses_rescaling = pair.uses_rescaling || gs.uses_rescaling;
    }
    if (!has_fs) {
        pair.frag_color_mask = 0u;
        pair.ok = true;
        g_spirv_telemetry.gfx_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
        g_spirv_telemetry.gfx_sass_ns.fetch_add(platform::NowNs() - t_sass_gfx0, std::memory_order_relaxed);
#ifndef MARIACHII_HOST_BUILD
        if (!is_maxwell) SpirvDiskCache::Instance().StoreGfx(dkey, std::move(probe_log), pair);
#endif
        return pair;
    }
    uint32_t fmask = 0xFFFFFFFFu;
    auto fs = CompileSwitch2StageInternal(fastmem_base, fs_cpu_va, fs_gpu_va, 5u, bindings,
                                          fs_prev, nullptr, env_ctx, &fmask, false, probe_ptr, fs_cap_p,
                                          fs_ir ? &*fs_ir : nullptr, nullptr, /*pack_inputs=*/has_gs,
                                          /*pack_outputs=*/false, nullptr, fs_prev_legacy, nullptr);
    if (!fs.ok) {
        std::snprintf(pair.error, sizeof(pair.error), "FS: %.110s", fs.error);
        return pair;
    }
    pair.fs_spirv = std::move(fs.spirv);
    const uint32_t fs_hp_base = static_cast<uint32_t>(pair.handle_programs.size());
    for (auto& hp : fs.handle_programs) pair.handle_programs.push_back(std::move(hp));
    for (auto& b : fs.bindings) {
        if (b.handle_program != 0xFFFFFFFFu) b.handle_program += fs_hp_base;
    }
    pair.bindings.insert(pair.bindings.end(), fs.bindings.begin(), fs.bindings.end());
    pair.fs_cbuf_mask = fs.cbuf_mask;
    std::memcpy(pair.fs_cbuf_sizes, fs.cbuf_used_sizes, sizeof(pair.fs_cbuf_sizes));
    pair.frag_color_mask = fmask;
    pair.uses_render_area = pair.uses_render_area || fs.uses_render_area;
    pair.uses_rescaling = pair.uses_rescaling || fs.uses_rescaling;
    pair.ok = true;
    g_spirv_telemetry.gfx_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
    g_spirv_telemetry.gfx_sass_ns.fetch_add(platform::NowNs() - t_sass_gfx0, std::memory_order_relaxed);
#ifndef MARIACHII_HOST_BUILD
    if (!is_maxwell) SpirvDiskCache::Instance().StoreGfx(dkey, std::move(probe_log), pair);
#endif
    return pair;
}

uint32_t EvalSwitch2HandleProgram(const std::vector<uint32_t>& code,
                                  uint32_t (*read_cbuf)(uint32_t cbuf_idx, uint32_t off, void* user),
                                  uint32_t (*read_ssbo)(uint32_t ssbo_idx, uint32_t off, void* user),
                                  void* user, uint32_t element) {
    if (code.empty() || !read_cbuf || !read_ssbo) return 0u;
    return Shader::EvaluateHandleProgram(
               code,
               [&](u32 idx, u32 off) -> u32 { return read_cbuf(idx, off, user); },
               [&](u32 b, u32 off) -> u32 { return read_ssbo(b, off, user); },
               element)
        .value_or(0u);
}

void ScanSwitch2HandleProgramCbufs(const std::vector<uint32_t>& code,
                                   uint32_t* io_cbuf_mask,
                                   uint32_t io_cbuf_sizes[18],
                                   bool* out_uses_ssbo) {
    if (code.empty() || io_cbuf_mask == nullptr) return;
    const auto all_banks = [&] {
        *io_cbuf_mask |= (1u << 18) - 1u;
        if (io_cbuf_sizes) std::fill_n(io_cbuf_sizes, 18, 65536u);
        if (out_uses_ssbo) *out_uses_ssbo = true;
    };
    using Op = Shader::HandleOp;
    for (size_t pc = 0; pc < code.size();) {
        const auto op = static_cast<Op>(code[pc++]);
        if (op > Op::Index) return all_banks();
        if (op == Op::Storage && out_uses_ssbo) *out_uses_ssbo = true;
        if (op == Op::Immediate || op == Op::Storage || op == Op::Tee || op == Op::Load) {
            if (pc == code.size()) return all_banks();
            ++pc;
            continue;
        }
        if (op != Op::Cbuf && op != Op::CbufDynamic) continue;
        if (pc == code.size()) return all_banks();
        const uint32_t idx = code[pc++];
        if (idx >= 18u) return all_banks();
        uint32_t need = 65536u;
        if (op == Op::Cbuf) {
            if (pc == code.size()) return all_banks();
            const uint32_t off = code[pc++];
            if (off <= 65532u) need = off + 4u;
        }
        *io_cbuf_mask |= 1u << idx;
        if (io_cbuf_sizes && need > io_cbuf_sizes[idx]) io_cbuf_sizes[idx] = need;
    }
}

void Switch2MeshSpirvBundle::ResolveConstantRanges(uint32_t (&masks)[5], uint32_t (&sizes)[5][18]) const {
    // Replace the all-banks defaults for unreflected pipelines.
    std::fill_n(masks, 5, 0u);
    for (auto& row : sizes) std::fill_n(row, 18, 0u);
    for (const auto& b : bindings) {
        const uint32_t st = StageMaskToCbufStage(b.stage_mask);
        if (st >= 3u) continue;
        auto mark = [&](uint32_t bank, uint32_t offset, uint32_t bytes) {
            if (bank >= 18u) return;
            masks[st] |= 1u << bank;
            constexpr uint32_t full = ConstantFootprint::kFull;
            const uint32_t end = bytes && offset < full && bytes <= full - offset ? offset + bytes : full;
            sizes[st][bank] = std::max(sizes[st][bank], end);
        };
        if (b.type == 0u) {
            if (b.cbuf_index < 18u) mark(b.cbuf_index, 0u, cbuf_sizes[st][b.cbuf_index]);
        } else if (b.handle_program < handle_programs.size()) {
            ScanSwitch2HandleProgramCbufs(handle_programs[b.handle_program], &masks[st], sizes[st]);
        } else {
            mark(b.cbuf_index, b.cbuf_offset, DescriptorBindingCbufSpanBytes(b));
            if (b.has_secondary) mark(b.sec_cbuf_index, b.sec_cbuf_offset, 4u);
        }
    }
}

Switch2MeshSpirvBundle CompileSwitch2MeshBundleToSpirv(const uint8_t* fastmem_base,
                                                       uint64_t task_cpu_va, uint64_t task_gpu_va,
                                                       uint64_t mesh_cpu_va, uint64_t mesh_gpu_va,
                                                       uint64_t fs_cpu_va, uint64_t fs_gpu_va,
                                                       const ShaderEnvContext* env_ctx) {
    Switch2MeshSpirvBundle out{};
    out.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
    if (!fastmem_base || mesh_cpu_va < 0x100000ULL || mesh_cpu_va >= 0x4000000000ULL ||
        fs_cpu_va < 0x100000ULL || fs_cpu_va >= 0x4000000000ULL) {
        std::snprintf(out.error, sizeof(out.error), "invalid mesh/fs cpu_va");
        return out;
    }
    const bool has_task = (task_gpu_va != 0 && task_cpu_va >= 0x100000ULL && task_cpu_va < 0x4000000000ULL);
    out.has_task = has_task;

    CapturedAmpereStage task_cap{};
    if (has_task) {
        task_cap = CaptureAmpereStage(fastmem_base, task_cpu_va, false, env_ctx);
        if (!task_cap.ok) {
            std::snprintf(out.error, sizeof(out.error), "TASK: %.110s", task_cap.error);
            return out;
        }
    }
    CapturedAmpereStage mesh_cap = CaptureAmpereStage(fastmem_base, mesh_cpu_va, false, env_ctx);
    if (!mesh_cap.ok) {
        std::snprintf(out.error, sizeof(out.error), "MESH: %.110s", mesh_cap.error);
        return out;
    }
    CapturedAmpereStage fs_cap = CaptureAmpereStage(fastmem_base, fs_cpu_va, false, env_ctx);
    if (!fs_cap.ok) {
        std::snprintf(out.error, sizeof(out.error), "FS: %.110s", fs_cap.error);
        return out;
    }

#ifndef MARIACHII_HOST_BUILD
    Hash128 kh{};
    kh.MixPod(static_cast<uint32_t>(3u)); // mesh bundle kind
    kh.MixPod(has_task ? 1u : 0u);
    if (has_task) {
        kh.MixPod(task_cap.sph);
        kh.MixPod(static_cast<uint32_t>(task_cap.native_code.size()));
        kh.MixBytes(task_cap.native_code.data(), task_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
    }
    kh.MixPod(mesh_cap.sph);
    kh.MixPod(static_cast<uint32_t>(mesh_cap.native_code.size()));
    kh.MixBytes(mesh_cap.native_code.data(), mesh_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
    kh.MixPod(fs_cap.sph);
    kh.MixPod(static_cast<uint32_t>(fs_cap.native_code.size()));
    kh.MixBytes(fs_cap.native_code.data(), fs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
    const uint32_t env_bits = (env_ctx && env_ctx->y_negate ? 1u : 0u) |
                              (env_ctx && env_ctx->depth_zero_to_one ? 2u : 0u) |
                              (env_ctx && env_ctx->f2i_nan_indefinite ? 4u : 0u);
    kh.MixPod(env_bits);
    if (env_ctx) {
        kh.MixPod(env_ctx->mesh_regs[0]);
        kh.MixPod(env_ctx->mesh_regs[1]);
        kh.MixPod(env_ctx->mesh_regs[2]);
        if (env_ctx->point_size > 0.0f && env_ctx->point_size != 1.0f) {
            uint32_t ps_bits = 0;
            std::memcpy(&ps_bits, &env_ctx->point_size, sizeof(ps_bits));
            kh.MixPod(ps_bits);
        }
    }
    const SpirvKey128 dkey{kh.k0, kh.k1};
    if (SpirvDiskCache::Instance().LookupMesh(dkey, env_ctx, &out)) {
        out.f2i_nan_indefinite = env_ctx && env_ctx->f2i_nan_indefinite;
        return out;
    }
    std::vector<CachedEnvProbe> probe_log;
    probe_log.reserve(16);
    std::vector<CachedEnvProbe>* probe_ptr = &probe_log;
#else
    std::vector<CachedEnvProbe>* probe_ptr = nullptr;
#endif

    try {
        Shader::HostTranslateInfo host_info{};
        host_info.support_float64 = true;
        host_info.support_float16 = true;
        host_info.support_int64 = true;
        host_info.needs_demote_reorder = false;
        host_info.support_snorm_render_buffer = true;
        host_info.support_viewport_index_layer = true;
        host_info.min_ssbo_alignment = 16;
        host_info.max_compute_shared_memory_size = g_host_max_shared_mem;
        host_info.support_geometry_shader_passthrough = false;
        host_info.support_conditional_barrier = true;
        host_info.support_byte_addressed_r16 = true;

        auto translate_stage = [&](const CapturedAmpereStage& cap, uint64_t gpu_va, Shader::Stage st, u32 cbuf_st,
                                   Shader::ObjectPool<Shader::IR::Inst>& ip,
                                   Shader::ObjectPool<Shader::IR::Block>& bp,
                                   Shader::ObjectPool<Shader::Maxwell::Flow::Block>& fp,
                                   Shader::IR::Program& prog_out, const char* tag) -> bool {
            const std::vector<u32> verified_traps = CollectNativeTrapOffsets(cap.native_code);
            Shader::Ampere::LoweringOptions opts{};
            opts.tensor = false;
            opts.native_code_address = gpu_va + 128U;
            opts.verified_traps = verified_traps;
            auto lowered = Shader::Ampere::LowerToMaxwell(cap.native_code, opts);
            if (!lowered) {
                std::snprintf(out.error, sizeof(out.error), "%s: lower failed: %.80s", tag, lowered.error.data());
                return false;
            }
            std::vector<u64> lowered_code(sizeof(cap.sph) / sizeof(u64), 0ULL);
            std::memcpy(lowered_code.data(), &cap.sph, sizeof(cap.sph));
            for (const u64 insn : lowered.instructions) {
                if ((lowered_code.size() * sizeof(u64)) % 32 == 0) lowered_code.push_back(0ULL);
                lowered_code.push_back(insn);
            }
            lowered_code.push_back(0ULL);
            Shader::Ampere::AppendNativeAddressMap(lowered_code, lowered.source_instruction_offsets);
            const u32 tex_buf = (lowered.required_texture_buffer != ~0U) ? lowered.required_texture_buffer : ((env_ctx && env_ctx->has_tex_cb_slot) ? env_ctx->tex_cb_slot : 2U);
            MariachiiShaderEnv env(std::move(lowered_code), cap.sph, st, 0x50U, tex_buf, env_ctx, cbuf_st, probe_ptr);
            Shader::Maxwell::Flow::CFG cfg(env, fp, Shader::Maxwell::Location{env.StartAddress()});
            prog_out = Shader::Maxwell::TranslateProgram(ip, bp, env, cfg, host_info);
            uint32_t env_ends[18]{};
            env.CopyReadCbufEnds(env_ends);
            uint32_t env_cm = env.ReadCbufMask();
            while (env_cm != 0u) {
                const uint32_t cb = static_cast<uint32_t>(__builtin_ctz(env_cm));
                env_cm &= env_cm - 1u;
                if (cb < 18u && cbuf_st < 3u) {
                    const uint32_t need = env_ends[cb] > 0u ? env_ends[cb] : 256u;
                    if (need > out.cbuf_sizes[cbuf_st][cb]) out.cbuf_sizes[cbuf_st][cb] = need;
                }
            }
            Shader::Optimization::VerificationPass(prog_out);
            return true;
        };

        Shader::ObjectPool<Shader::IR::Inst> task_ip{8192}, mesh_ip{8192}, fs_ip{8192};
        Shader::ObjectPool<Shader::IR::Block> task_bp{256}, mesh_bp{256}, fs_bp{256};
        Shader::ObjectPool<Shader::Maxwell::Flow::Block> task_fp{256}, mesh_fp{256}, fs_fp{256};
        Shader::IR::Program task_prog{}, mesh_prog{}, fs_prog{};

        if (has_task) {
            if (!translate_stage(task_cap, task_gpu_va, Shader::Stage::Task, 0u,
                                 task_ip, task_bp, task_fp, task_prog, "TASK")) {
                return out;
            }
        }
        const u32 mesh_cbuf_st = has_task ? 2u : 0u;
        if (!translate_stage(mesh_cap, mesh_gpu_va, Shader::Stage::Mesh, mesh_cbuf_st,
                             mesh_ip, mesh_bp, mesh_fp, mesh_prog, "MESH")) {
            return out;
        }
        if (!translate_stage(fs_cap, fs_gpu_va, Shader::Stage::Fragment, 1u,
                             fs_ip, fs_bp, fs_fp, fs_prog, "FS")) {
            return out;
        }

        // Capture before EmitSPIRV rewrites the IR. Descriptor and texture
        // handle ranges are merged separately in the pipeline cache.
        auto record_ranges = [&](const Shader::IR::Program& prog, uint32_t stage) {
            const auto footprint = AnalyzeConstantRanges(prog);
            for (uint32_t cb = 0; cb < 18u; ++cb) {
                const uint32_t narrowed = footprint.Narrow(cb, prog.info.constant_buffer_used_sizes[cb]);
                if (narrowed > out.cbuf_sizes[stage][cb]) out.cbuf_sizes[stage][cb] = narrowed;
            }
        };
        if (has_task) record_ranges(task_prog, 0u);
        record_ranges(mesh_prog, mesh_cbuf_st);
        record_ranges(fs_prog, 1u);

        const u32 topo = mesh_prog.mesh.topology;
        if ((topo != 0 && topo != 1 && topo != 4) || mesh_prog.mesh.vertex_lines.empty() ||
            mesh_prog.mesh.max_vertices == 0 || mesh_prog.mesh.max_primitives == 0) {
            std::snprintf(out.error, sizeof(out.error), "ineligible mesh topo=%u v=%u p=%u vl=%zu",
                          topo, mesh_prog.mesh.max_vertices, mesh_prog.mesh.max_primitives,
                          mesh_prog.mesh.vertex_lines.size());
            return out;
        }

        // Count total user descriptor bindings across Task + Mesh + Fragment so auxiliary buffers sit right after them.
        auto count_stage_bindings = [](const Shader::Info& info) -> u32 {
            u32 n = 0;
            for (u32 cb = 0; cb < 18; ++cb) {
                if ((info.constant_buffer_mask & (1u << cb)) != 0) ++n;
            }
            n += static_cast<u32>(info.storage_buffers_descriptors.size());
            n += static_cast<u32>(info.texture_buffer_descriptors.size());
            n += static_cast<u32>(info.image_buffer_descriptors.size());
            n += static_cast<u32>(info.texture_descriptors.size());
            n += static_cast<u32>(info.image_descriptors.size());
            return n;
        };
        const u32 output_binding = (has_task ? count_stage_bindings(task_prog.info) : 0u) +
                                   count_stage_bindings(mesh_prog.info) +
                                   count_stage_bindings(fs_prog.info);
        const u32 payload_binding = output_binding + 1u;
        const u32 offsets_binding = output_binding + 2u;
        const u32 args_binding = output_binding + 3u;
        const u32 payload_stride = has_task ? ((task_prog.mesh.payload_words > 2u) ? task_prog.mesh.payload_words : 2u) : 2u;

        // Per-primitive outputs & optional PrimitiveId location
        std::bitset<Shader::IR::NUM_GENERICS> vertex_generics, primitive_generics;
        for (const u32 line : mesh_prog.mesh.vertex_lines) {
            const auto attr = static_cast<Shader::IR::Attribute>(line);
            if (Shader::IR::IsGeneric(attr)) vertex_generics.set(Shader::IR::GenericAttributeIndex(attr));
        }
        bool writes_prim_id = false;
        for (const u32 line : mesh_prog.mesh.primitive_lines) {
            const auto attr = static_cast<Shader::IR::Attribute>(line);
            if (Shader::IR::IsGeneric(attr)) primitive_generics.set(Shader::IR::GenericAttributeIndex(attr));
            else if (attr == Shader::IR::Attribute::PrimitiveId) writes_prim_id = true;
        }
        u32 prim_id_loc = ~0U;
        if (writes_prim_id && fs_prog.info.loads[Shader::IR::Attribute::PrimitiveId]) {
            const auto used = vertex_generics | primitive_generics;
            for (u32 idx = 0; idx < Shader::IR::NUM_GENERICS && !fs_prog.info.loads.Legacy(); ++idx) {
                if (!used[idx] && !fs_prog.info.loads.Generic(idx)) {
                    prim_id_loc = idx;
                    break;
                }
            }
        }

        const Shader::Profile profile = MakePs5RadvProfile(6u);
        const bool convert_depth = !(env_ctx && env_ctx->depth_zero_to_one);
        Shader::Backend::Bindings bindings{};

        auto append_bindings = [&](const Shader::Info& info, uint32_t base_b, uint32_t stage_bit) {
            const uint32_t hp_base = static_cast<uint32_t>(out.handle_programs.size());
            for (const auto& hp : info.handle_programs) out.handle_programs.push_back(hp);
            auto adj_hp = [&](u32 hp) -> uint32_t { return hp != ~0U ? (hp + hp_base) : 0xFFFFFFFFu; };
            uint32_t cur_b = base_b;
            for (uint32_t cb = 0; cb < 18; ++cb) {
                if ((info.constant_buffer_mask & (1u << cb)) != 0) {
                    DescriptorBindingSpec sp{};
                    sp.binding = cur_b++; sp.type = 0u; sp.stage_mask = stage_bit; sp.count = 1u; sp.cbuf_index = cb;
                    out.bindings.push_back(sp);
                }
            }
            for (const auto& sd : info.storage_buffers_descriptors) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 1u; sp.stage_mask = stage_bit; sp.count = 1u;
                sp.cbuf_index = sd.cbuf_index; sp.cbuf_offset = sd.cbuf_offset;
                sp.indirect_offset = sd.indirect_offset; sp.is_written = sd.is_written;
                out.bindings.push_back(sp);
            }
            for (const auto& tbd : info.texture_buffer_descriptors) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 4u; sp.stage_mask = stage_bit; sp.count = 1u;
                sp.cbuf_index = tbd.cbuf_index; sp.cbuf_offset = tbd.cbuf_offset;
                sp.tex_type = tbd.is_integer ? 1u : 0u;
                sp.handle_program = adj_hp(tbd.handle_program); sp.shift_left = tbd.shift_left;
                sp.has_secondary = tbd.has_secondary; sp.sec_cbuf_index = tbd.secondary_cbuf_index;
                sp.sec_cbuf_offset = tbd.secondary_cbuf_offset; sp.sec_shift_left = tbd.secondary_shift_left;
                out.bindings.push_back(sp);
            }
            for (const auto& ibd : info.image_buffer_descriptors) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 5u; sp.stage_mask = stage_bit; sp.count = 1u;
                sp.cbuf_index = ibd.cbuf_index; sp.cbuf_offset = ibd.cbuf_offset;
                sp.is_written = ibd.is_written; sp.img_format = static_cast<uint8_t>(ibd.format);
                sp.handle_program = adj_hp(ibd.handle_program);
                out.bindings.push_back(sp);
            }
            for (const auto& td : info.texture_descriptors) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 2u; sp.stage_mask = stage_bit; sp.count = td.count;
                sp.cbuf_index = td.cbuf_index; sp.cbuf_offset = td.cbuf_offset;
                sp.tex_type = static_cast<uint8_t>(td.type);
                sp.size_shift = static_cast<uint8_t>(td.size_shift);
                sp.handle_program = adj_hp(td.handle_program); sp.shift_left = td.shift_left;
                sp.has_secondary = td.has_secondary; sp.sec_cbuf_index = td.secondary_cbuf_index;
                sp.sec_cbuf_offset = td.secondary_cbuf_offset; sp.sec_shift_left = td.secondary_shift_left;
                out.bindings.push_back(sp);
            }
            for (const auto& id : info.image_descriptors) {
                DescriptorBindingSpec sp{};
                sp.binding = cur_b++; sp.type = 3u; sp.stage_mask = stage_bit; sp.count = id.count;
                sp.cbuf_index = id.cbuf_index; sp.cbuf_offset = id.cbuf_offset;
                sp.size_shift = static_cast<uint8_t>(id.size_shift);
                sp.is_written = id.is_written; sp.is_read = id.is_read; sp.handle_program = adj_hp(id.handle_program);
                out.bindings.push_back(sp);
            }
        };

        if (has_task) {
            Shader::RuntimeInfo tri{};
            tri.mesh_as_compute = true;
            tri.mesh_output_binding = output_binding;
            tri.mesh_task_payload_binding = payload_binding;
            tri.mesh_task_offsets_binding = offsets_binding;
            tri.mesh_task_args_binding = args_binding;
            tri.mesh_task_payload_stride = payload_stride;
            const uint32_t base_b = bindings.unified;
            out.task_cs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, tri, task_prog, bindings);
            append_bindings(task_prog.info, base_b, 1u); // stage 0 (VS/Task cbufs)
            out.dist_cs_spirv = Shader::Backend::SPIRV::EmitMeshEmulationDistribution(profile);
        }

        {
            Shader::RuntimeInfo mri{};
            mri.convert_depth_mode = convert_depth;
            mri.mesh_as_compute = true;
            mri.mesh_output_binding = output_binding;
            if (has_task) {
                mri.mesh_task_payload_binding = payload_binding;
                mri.mesh_task_offsets_binding = offsets_binding;
                mri.mesh_task_args_binding = args_binding;
                mri.mesh_task_payload_stride = payload_stride;
            }
            const uint32_t base_b = bindings.unified;
            out.mesh_cs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, mri, mesh_prog, bindings);
            append_bindings(mesh_prog.info, base_b, has_task ? 8u : 1u);
            const float mesh_point_size = (env_ctx != nullptr && env_ctx->point_size > 0.0f) ? env_ctx->point_size : 1.0f;
            out.emul_vs_spirv = Shader::Backend::SPIRV::EmitMeshEmulationVertex(
                profile, mesh_prog.mesh, output_binding, has_task ? args_binding : ~0U,
                convert_depth, mesh_point_size, prim_id_loc);
        }

        {
            Shader::RuntimeInfo fri{};
            fri.y_negate = (env_ctx != nullptr && env_ctx->y_negate);
            fri.previous_stage_stores = mesh_prog.info.stores;
            fri.previous_stage_legacy_stores_mapping = mesh_prog.info.legacy_stores_mapping;
            fri.per_primitive_generics = primitive_generics;
            fri.per_primitive_flat = true;
            fri.primitive_id_location = prim_id_loc;
            const uint32_t base_b = bindings.unified;
            out.fs_spirv = Shader::Backend::SPIRV::EmitSPIRV(profile, fri, fs_prog, bindings);
            append_bindings(fs_prog.info, base_b, 2u);
        }

        uint32_t fmask = 0u;
        for (uint32_t rt = 0; rt < 8u; ++rt) {
            fmask |= (static_cast<uint32_t>(fs_prog.info.frag_color_components[rt]) & 0xFu) << (rt * 4u);
        }
        out.frag_color_mask = fmask;
        out.uses_render_area = (has_task && task_prog.info.uses_render_area) ||
                               mesh_prog.info.uses_render_area || fs_prog.info.uses_render_area;
        out.uses_rescaling = (has_task && task_prog.info.uses_rescaling_uniform) ||
                             mesh_prog.info.uses_rescaling_uniform || fs_prog.info.uses_rescaling_uniform;
        out.output_binding = output_binding;
        out.block_words = Shader::Backend::SPIRV::MeshEmulationBlockWords(mesh_prog.mesh);
        out.max_primitives = mesh_prog.mesh.max_primitives;
        out.primitive_vertices = mesh_prog.mesh.PrimitiveVertices();
        out.topology = topo;
        out.payload_stride = payload_stride;
        out.ok = !out.mesh_cs_spirv.empty() && !out.emul_vs_spirv.empty() && !out.fs_spirv.empty() &&
                 (!has_task || (!out.task_cs_spirv.empty() && !out.dist_cs_spirv.empty()));
        if (!out.ok) {
            std::snprintf(out.error, sizeof(out.error), "empty mesh emulation spirv");
        } else {
#ifndef MARIACHII_HOST_BUILD
            SpirvDiskCache::Instance().StoreMesh(dkey, std::move(probe_log), out);
#endif
        }
        return out;
    } catch (const std::exception& e) {
        std::snprintf(out.error, sizeof(out.error), "mesh exception: %.100s", e.what());
        return out;
    } catch (...) {
        std::snprintf(out.error, sizeof(out.error), "mesh unknown exception");
        return out;
    }
}

Switch2SpirvOutput CompileSwitch2ComputeToSpirv(const uint8_t* fastmem_base,
                                                uint64_t cs_cpu_va, uint64_t cs_gpu_va,
                                                const ShaderEnvContext* env_ctx) {
    Switch2SpirvOutput out{};
    const bool is_maxwell = (env_ctx != nullptr && env_ctx->is_maxwell_sass);
    CapturedAmpereStage cs_cap{};
    if (!is_maxwell) {
        cs_cap = CaptureAmpereStage(fastmem_base, cs_cpu_va, true, env_ctx);
        if (!cs_cap.ok) {
            std::snprintf(out.error, sizeof(out.error), "%s", cs_cap.error);
            return out;
        }
    }
#ifndef MARIACHII_HOST_BUILD
    // Compute shaders are 100% position-independent (opcode 0x34e is GS-only): key by content so
    // streamed world-chunk duplicates at new guest VAs hit RAM/disk in microseconds instead of recompiling!
    auto build_comp_key = [&](uint64_t va_or_zero) -> SpirvKey128 {
        Hash128 kh{};
        const uint32_t kind_tag = 2u;
        kh.MixPod(kind_tag);
        kh.MixPod(g_host_max_subgroup);
        const uint8_t prof_bits = (g_host_is_radv ? 1u : 0u) |
                                  (g_host_coop_hmma_16x8x16 ? 4u : 0u) |
                                  (g_host_coop_hmma_16x16x16 ? 8u : 0u) |
                                  ((env_ctx && !env_ctx->is_proprietary_driver) ? 16u : 0u);
        kh.MixPod(prof_bits);
        if (va_or_zero != 0ull) kh.MixPod(va_or_zero);
        const uint32_t lm = env_ctx ? env_ctx->local_mem_size : 0u;
        const uint32_t sm = env_ctx ? env_ctx->shared_mem_size : 0xC000u;
        const uint32_t wg0 = (env_ctx && env_ctx->workgroup_size[0] > 0) ? env_ctx->workgroup_size[0] : 64u;
        const uint32_t wg1 = (env_ctx && env_ctx->workgroup_size[1] > 0) ? env_ctx->workgroup_size[1] : 1u;
        const uint32_t wg2 = (env_ctx && env_ctx->workgroup_size[2] > 0) ? env_ctx->workgroup_size[2] : 1u;
        kh.MixPod(lm);
        if (lm > 0u) {
            constexpr uint32_t kLocalMemSanitizeVer = 0x4C4D454Du; // "LMEM" v1
            kh.MixPod(kLocalMemSanitizeVer);
        }
        kh.MixPod(sm);
        kh.MixPod(wg0);
        kh.MixPod(wg1);
        kh.MixPod(wg2);
        kh.MixBytes(cs_cap.native_code.data(), cs_cap.native_code.size() * sizeof(Shader::Ampere::Instruction));
        return {kh.k0, kh.k1};
    };
    const SpirvKey128 dkey = is_maxwell ? SpirvKey128{} : build_comp_key(0ull);
    if (!is_maxwell &&
        (SpirvDiskCache::Instance().LookupComp(dkey, env_ctx, &out, /*count_miss=*/false) ||
         SpirvDiskCache::Instance().LookupComp(build_comp_key(cs_gpu_va), env_ctx, &out, /*count_miss=*/true))) {
        for (const auto& ni : cs_cap.native_code) {
            if (ni.Bits(0, 12) == 0x23cu) {
                out.uses_hmma = true;
                break;
            }
        }
        return out;
    }
#endif
    const uint64_t t_sass_cs0 = platform::NowNs();
    std::vector<CachedEnvProbe> probe_log;
    probe_log.reserve(16);
    Shader::Backend::Bindings bindings{};
    out = CompileSwitch2StageInternal(fastmem_base, cs_cpu_va, cs_gpu_va, 6u, bindings,
                                      nullptr, nullptr, env_ctx, nullptr, true, &probe_log,
                                      is_maxwell ? nullptr : &cs_cap);
    if (out.ok) {
        g_spirv_telemetry.cs_sass_compiles.fetch_add(1u, std::memory_order_relaxed);
        g_spirv_telemetry.cs_sass_ns.fetch_add(platform::NowNs() - t_sass_cs0, std::memory_order_relaxed);
        PopulateSsboProbeMetadata(probe_log, out);
#ifndef MARIACHII_HOST_BUILD
        if (!is_maxwell) SpirvDiskCache::Instance().StoreComp(dkey, std::move(probe_log), out);
#endif
    }
    return out;
}

} // namespace mariachii::shader
