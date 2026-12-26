// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <vector>

namespace mariachii::shader {

struct DescriptorBindingSpec {
    uint32_t binding = 0;
    uint32_t type = 0; // 0=UBO, 1=SSBO, 2=SampledImage, 3=StorageImage, 4=UniformTexelBuf, 5=StorageTexelBuf
    uint32_t stage_mask = 0; // 1=VS/Task, 2=FS, 4=CS, 8=GS/Mesh(TE), 16=TCS, 32=TES
    uint32_t count = 1;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t indirect_offset = 0xFFFFFFFFu; // ~0u = direct cbuf ptr, else deref *(u64*)(ptr + indirect_offset)
    bool is_written = false;
    uint8_t img_format = 0; // Shader::ImageFormat for type 3/5
    uint8_t size_shift = 0; // Byte-offset stride shift for descriptor arrays (cbuf_offset + (index << size_shift))
    bool is_bare_pointer = false; // Compute SSBO without an NVN 16-byte {ptr, size} slot (bare 64-bit pointer)
    uint32_t handle_program = 0xFFFFFFFFu;  // index into handle_programs (~0u = direct cbuf word)
    uint32_t shift_left = 0;
    bool has_secondary = false;
    uint8_t tex_type = 0;   // Shader::TextureType for type 2 (2=Color2D, 3=ColorArray2D, ...)
    bool is_read = false;   // Shader::ImageDescriptor::is_read for type 3 (StorageImage)
    bool has_adj_cbuf_binding = false; // Precomputed: another direct binding sits at cbuf_offset +4/+8
    uint32_t sec_cbuf_index = 0;
    uint32_t sec_cbuf_offset = 0;
    uint32_t sec_shift_left = 0;
};
static_assert(sizeof(DescriptorBindingSpec) == 56);

inline constexpr uint32_t StageMaskToCbufStage(uint32_t stage_mask) {
    if (stage_mask & 32u) return 4u; // TES
    if (stage_mask & 16u) return 3u; // TCS
    if (stage_mask & 8u) return 2u;  // GS / Mesh(TE)
    if (stage_mask & 2u) return 1u;  // FS
    return 0u;                       // VS / Task
}

inline constexpr uint32_t DescriptorArrayElementOffset(uint32_t cbuf_offset, uint32_t element, uint8_t size_shift) {
    return cbuf_offset + (element << (size_shift & 31u));
}

inline constexpr uint32_t DescriptorBindingCbufSpanBytes(const DescriptorBindingSpec& b) {
    if (b.type == 1u) return 16u;
    if (b.count > 1u) return ((b.count - 1u) << (b.size_shift & 31u)) + 4u;
    return 4u;
}

// Marks direct compute SSBO bindings that carry bare 64-bit pointers rather than NVN 16-byte
// {u64 addr, u32 size, u32 pad} descriptors: non-16-byte-aligned cbuf offsets, slots whose +8..+15
// bytes belong to another descriptor binding, or sibling direct compute SSBOs sharing the same
// bare-pointer constant bank. Note: NVN compute shaders can use HMMA with standard 16-byte
// {addr, size} slots (e.g. cb0+0x50, tex at +0x60, img at +0x70), so HMMA alone does not imply bare.
inline void MarkBareComputeSsboBindings(std::vector<DescriptorBindingSpec>& bindings) {
    uint32_t bare_cbuf_mask = 0u;
    for (size_t i = 0; i < bindings.size(); ++i) {
        auto& b = bindings[i];
        if (b.type != 1u || (b.stage_mask & 4u) == 0u || b.indirect_offset != 0xFFFFFFFFu) continue;
        bool bare = ((b.cbuf_offset & 0xFu) != 0u);
        if (!bare) {
            for (size_t j = 0; j < bindings.size(); ++j) {
                if (j == i) continue;
                const auto& o = bindings[j];
                if (o.type == 0u) continue;
                if (o.handle_program == 0xFFFFFFFFu && o.cbuf_index == b.cbuf_index &&
                    o.cbuf_offset >= b.cbuf_offset + 8u && o.cbuf_offset < b.cbuf_offset + 16u) {
                    bare = true;
                    break;
                }
                if (o.has_secondary && o.sec_cbuf_index == b.cbuf_index &&
                    o.sec_cbuf_offset >= b.cbuf_offset + 8u && o.sec_cbuf_offset < b.cbuf_offset + 16u) {
                    bare = true;
                    break;
                }
            }
        }
        if (bare) {
            b.is_bare_pointer = true;
            if (b.cbuf_index < 32u) bare_cbuf_mask |= (1u << b.cbuf_index);
        }
    }
    if (bare_cbuf_mask != 0u) {
        for (auto& b : bindings) {
            if (b.type == 1u && (b.stage_mask & 4u) != 0u && b.indirect_offset == 0xFFFFFFFFu &&
                b.cbuf_index < 32u && (bare_cbuf_mask & (1u << b.cbuf_index)) != 0u) {
                b.is_bare_pointer = true;
            }
        }
    }
}

struct PtrListFillDesc {
    bool valid = false;
    uint32_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t stride = 8;
    uint32_t word_count = 0;
    uint32_t words[16]{};
};

// Generic IR-detected compute descriptor-table batch copy/fill kernel:
// Each workgroup `wg` reads a fixed-stride descriptor from c[base_cbuf][wg * stride_bytes]
// (optionally overflowing to c[overflow_cbuf][(wg - overflow_wg) * stride_bytes] when
// wg >= overflow_wg): dst_va (u64), src_va_or_fill_u32 (u64), count (u32), op (u32).
struct BatchTransferSpec {
    bool valid = false;
    uint8_t base_cbuf = 0;
    uint8_t overflow_cbuf = 0xFFu;
    uint8_t stride_bytes = 32u;
    uint16_t overflow_wg = 0u;
    uint8_t dst_offset = 0u;
    uint8_t src_offset = 8u;
    uint8_t count_offset = 16u;
    uint8_t op_offset = 20u;
    uint8_t vec_bit = 0u;
    uint8_t fill_bit = 1u;
    uint8_t tail_shift = 0u;
    uint32_t tail_mask = 0u;
};

struct UnboundSsboSlot {
    uint16_t cbuf_index = 0;
    uint32_t cbuf_offset = 0;
    uint32_t indirect_offset = 0xFFFFFFFFu; // ~0u = direct cbuf ptr
};

struct Switch2SpirvOutput {
    bool ok = false;
    std::vector<uint32_t> spirv;
    std::vector<DescriptorBindingSpec> bindings;
    std::vector<std::vector<uint32_t>> handle_programs;
    std::vector<UnboundSsboSlot> unbound_ssbo_slots;
    std::vector<uint64_t> mapped_ssbo_keys;
    uint32_t cbuf_mask = 0;
    uint32_t cbuf_used_sizes[18]{};
    uint32_t ssbo_count = 0;
    uint32_t texture_count = 0;
    uint32_t image_count = 0;
    uint32_t native_insns = 0;
    uint32_t lowered_insns = 0;
    uint32_t invocations = 0;
    bool uses_render_area = false;
    bool uses_rescaling = false;
    bool uses_hmma = false;
    PtrListFillDesc ptr_list_fill{};
    BatchTransferSpec batch_transfer{};
    char error[128]{};
};

struct Switch2GraphicsSpirvPair {
    bool ok = false;
    bool f2i_nan_indefinite = false;
    std::vector<uint32_t> vs_spirv;
    std::vector<uint32_t> tcs_spirv;
    std::vector<uint32_t> tes_spirv;
    std::vector<uint32_t> gs_spirv;
    std::vector<uint32_t> fs_spirv;
    std::vector<DescriptorBindingSpec> bindings;
    std::vector<std::vector<uint32_t>> handle_programs;
    uint32_t tcs_invocations = 0;
    uint32_t vs_cbuf_mask = 0;
    uint32_t tcs_cbuf_mask = 0;
    uint32_t tes_cbuf_mask = 0;
    uint32_t gs_cbuf_mask = 0;
    uint32_t fs_cbuf_mask = 0;
    uint32_t vs_cbuf_sizes[18]{};
    uint32_t tcs_cbuf_sizes[18]{};
    uint32_t tes_cbuf_sizes[18]{};
    uint32_t gs_cbuf_sizes[18]{};
    uint32_t fs_cbuf_sizes[18]{};
    uint32_t frag_color_mask = 0xFFFFFFFFu; // 4-bit RGBA written mask per RT0..RT7
    bool uses_render_area = false;
    bool uses_rescaling = false;
    bool split_descriptor_sets = false;
    bool xfb_raster_discard = false;
    uint64_t xfb_layout_hash = 0ull;
    PtrListFillDesc ptr_list_fill{};
    char error[128]{};
};

struct Switch2MeshSpirvBundle {
    bool ok = false;
    bool f2i_nan_indefinite = false;
    bool has_task = false;
    std::vector<uint32_t> task_cs_spirv;
    std::vector<uint32_t> dist_cs_spirv;
    std::vector<uint32_t> mesh_cs_spirv;
    std::vector<uint32_t> emul_vs_spirv;
    std::vector<uint32_t> fs_spirv;
    std::vector<DescriptorBindingSpec> bindings;
    std::vector<std::vector<uint32_t>> handle_programs;
    uint32_t output_binding = 0;
    uint32_t block_words = 0;
    uint32_t max_primitives = 0;
    uint32_t primitive_vertices = 3;
    uint32_t topology = 4; // 0=Points, 1=Lines, 4=Triangles
    uint32_t payload_stride = 2;
    uint32_t cbuf_sizes[3][18]{}; // Task or standalone mesh, fragment, mesh after task
    void ResolveConstantRanges(uint32_t (&masks)[5], uint32_t (&sizes)[5][18]) const;
    uint32_t frag_color_mask = 0xFFFFFFFFu;
    bool uses_render_area = false;
    bool uses_rescaling = false;
    char error[128]{};
};

// Optional host override for Linux offline replay (defaults to PS5 RDNA2 wave64 RADV profile).
struct HostFloatControls {
    bool separate_denorm = true;
    bool separate_rounding = true;
    bool fp16_shared_with_fp64 = true;
    bool fp16_independent_of_fp32 = true;
    bool fp16_denorm_preserve = true;
    bool fp32_denorm_preserve = true;
    bool fp64_denorm_preserve = true;
    bool fp16_denorm_flush = true;
    bool fp32_denorm_flush = true;
    bool fp16_rounding_rte = true;
    bool fp64_rounding_rte = true;
    bool fp16_signed_zero_nan_preserve = true;
    bool fp32_signed_zero_nan_preserve = true;
    bool fp64_signed_zero_nan_preserve = true;
};

void SetHostShaderProfile(uint32_t max_subgroup_size, bool is_radv, uint32_t sg32_stages = 0xFFFFFFFFu,
                          bool coop_hmma_16x8x16 = false, bool coop_hmma_16x16x16 = false,
                          bool maximal_reconvergence = false,
                          uint32_t max_compute_shared_memory_size = 65536u);
void SetHostFloatControls(const HostFloatControls& fc);

struct SpirvCompileStats {
    uint64_t gfx_sass_compiles = 0;
    uint64_t gfx_sass_ns = 0;
    uint64_t vs_stage_hits = 0;
    uint64_t fs_stage_hits = 0;
    uint64_t cs_sass_compiles = 0;
    uint64_t cs_sass_ns = 0;
    uint64_t mesh_sass_compiles = 0;
    uint64_t mesh_sass_ns = 0;
    uint64_t disk_hits = 0;
    uint64_t disk_misses = 0;
};
SpirvCompileStats GetSpirvCompileStats();

struct PsoCompileStats {
    uint64_t gfx_monolithic_n = 0;
    uint64_t gfx_monolithic_ns = 0;
    uint64_t gpl_vs_lib_n = 0;
    uint64_t gpl_vs_lib_ns = 0;
    uint64_t gpl_fs_lib_n = 0;
    uint64_t gpl_fs_lib_ns = 0;
    uint64_t gpl_foi_lib_n = 0;
    uint64_t gpl_link_n = 0;
    uint64_t gpl_link_ns = 0;
    uint64_t cs_aco_n = 0;
    uint64_t cs_aco_ns = 0;
    uint64_t mesh_aco_n = 0;
    uint64_t mesh_aco_ns = 0;
    uint64_t async_deferred_draws = 0;
    uint64_t async_completed_n = 0;
};

struct PsoTelemetryCounters {
    std::atomic<uint64_t> gfx_monolithic_n{0};
    std::atomic<uint64_t> gfx_monolithic_ns{0};
    std::atomic<uint64_t> gpl_vs_lib_n{0};
    std::atomic<uint64_t> gpl_vs_lib_ns{0};
    std::atomic<uint64_t> gpl_fs_lib_n{0};
    std::atomic<uint64_t> gpl_fs_lib_ns{0};
    std::atomic<uint64_t> gpl_foi_lib_n{0};
    std::atomic<uint64_t> gpl_link_n{0};
    std::atomic<uint64_t> gpl_link_ns{0};
    std::atomic<uint64_t> cs_aco_n{0};
    std::atomic<uint64_t> cs_aco_ns{0};
    std::atomic<uint64_t> mesh_aco_n{0};
    std::atomic<uint64_t> mesh_aco_ns{0};
    std::atomic<uint64_t> async_deferred_draws{0};
    std::atomic<uint64_t> async_completed_n{0};
};

inline PsoTelemetryCounters& GlobalPsoTelemetry() {
    static PsoTelemetryCounters s{};
    return s;
}

inline PsoCompileStats GetGlobalPsoCompileStats() {
    const auto& g = GlobalPsoTelemetry();
    PsoCompileStats s{};
    s.gfx_monolithic_n = g.gfx_monolithic_n.load(std::memory_order_relaxed);
    s.gfx_monolithic_ns = g.gfx_monolithic_ns.load(std::memory_order_relaxed);
    s.gpl_vs_lib_n = g.gpl_vs_lib_n.load(std::memory_order_relaxed);
    s.gpl_vs_lib_ns = g.gpl_vs_lib_ns.load(std::memory_order_relaxed);
    s.gpl_fs_lib_n = g.gpl_fs_lib_n.load(std::memory_order_relaxed);
    s.gpl_fs_lib_ns = g.gpl_fs_lib_ns.load(std::memory_order_relaxed);
    s.gpl_foi_lib_n = g.gpl_foi_lib_n.load(std::memory_order_relaxed);
    s.gpl_link_n = g.gpl_link_n.load(std::memory_order_relaxed);
    s.gpl_link_ns = g.gpl_link_ns.load(std::memory_order_relaxed);
    s.cs_aco_n = g.cs_aco_n.load(std::memory_order_relaxed);
    s.cs_aco_ns = g.cs_aco_ns.load(std::memory_order_relaxed);
    s.mesh_aco_n = g.mesh_aco_n.load(std::memory_order_relaxed);
    s.mesh_aco_ns = g.mesh_aco_ns.load(std::memory_order_relaxed);
    s.async_deferred_draws = g.async_deferred_draws.load(std::memory_order_relaxed);
    s.async_completed_n = g.async_completed_n.load(std::memory_order_relaxed);
    return s;
}

inline void RecordAsyncDeferredDraw(uint64_t count = 1u) {
    GlobalPsoTelemetry().async_deferred_draws.fetch_add(count, std::memory_order_relaxed);
}

inline void RecordAsyncCompletedPso(uint64_t count = 1u) {
    GlobalPsoTelemetry().async_completed_n.fetch_add(count, std::memory_order_relaxed);
}

// Rewrites all OpDecorate <id> DescriptorSet <old> instructions in a SPIR-V module to new_set.
void RewriteSpirvDescriptorSet(std::vector<uint32_t>& spv, uint32_t new_set);

// Preloads the on-disk SPIR-V translation cache at startup (avoids UFS latency on first shader compile).
void PreloadSpirvDiskCache();
using ComputePrewarm = std::function<bool(const Switch2SpirvOutput&)>;
void PrewarmSpirvDiskCache(uint64_t program_id, const ComputePrewarm& compile = {});
void FlushSpirvDiskCache();
// Releases per-stage in-RAM SPIR-V caches across scene transitions (disk cache retains entries).
void ClearStageRamCache();

// Evaluates a Switch 2 Shader::Info::handle_programs bytecode program to produce a 32-bit TIC/TSC handle.
uint32_t EvalSwitch2HandleProgram(const std::vector<uint32_t>& code,
                                  uint32_t (*read_cbuf)(uint32_t cbuf_idx, uint32_t off, void* user),
                                  uint32_t (*read_ssbo)(uint32_t ssbo_idx, uint32_t off, void* user),
                                  void* user, uint32_t element = 0);

// Scans a handle_programs bytecode stream and accumulates exact referenced cbuf slots & byte sizes.
void ScanSwitch2HandleProgramCbufs(const std::vector<uint32_t>& code,
                                   uint32_t* io_cbuf_mask,
                                   uint32_t io_cbuf_sizes[18],
                                   bool* out_uses_ssbo = nullptr);

// Compile-time only bridge to Lichii's prebuilt Switch 2 Ampere/Ada SASS -> SPIR-V 1.5 recompiler.
// Reads SPH (80 bytes for graphics) + 128-bit SM86 SASS directly from Mariachii's 256 GiB fastmem.
// stage: 0=VertexA, 1=VertexB, 2=TessCtrl, 3=TessEval, 4=Geom, 5=Fragment, 6=Compute, 7=Task, 8=Mesh.
Switch2SpirvOutput CompileSwitch2ShaderToSpirv(const uint8_t* fastmem_base, uint64_t shader_cpu_va,
                                               uint64_t shader_gpu_va, uint32_t stage);

struct ShaderEnvContext {
    const uint8_t* fastmem_base = nullptr;
    uint64_t (*translate_va)(uint64_t gpu_va, void* user) = nullptr;
    void* translate_user = nullptr;
    const uint8_t* tic_pool_ptr = nullptr;
    uint64_t tic_pool_gpu_va = 0;
    const uint8_t* cbuf_ptrs[5][18]{}; // [0=VS/Task, 1=FS, 2=GS/Mesh(TE), 3=TCS, 4=TES]
    uint32_t cbuf_sizes[5][18]{};
    uint32_t tess_params = 0u;         // Maxwell3D method 0x0C8: Domain[1:0], Spacing[5:4], OutputPrim[9:8]
    uint32_t patch_vertices = 0u;      // Maxwell3D method 0x373: input patch control points
    uint32_t workgroup_size[3]{64, 1, 1};
    uint32_t shared_mem_size = 0xC000;
    uint32_t local_mem_size = 0;
    uint32_t mesh_regs[3]{};           // SET_MESH_SHADER_A, _B, SET_MESH_INIT_SHADER
    const uint8_t* mesh_prim_hdr_ptr = nullptr; // 80-byte SPH of geometry passthrough header
    bool depth_zero_to_one = false;
    bool y_negate = false;
    bool viewport_scale_offset_enabled = true;
    bool has_vtx_attribs = false;
    bool has_hle_draw_params = false;
    uint32_t hle_cb_bank = 0u;
    uint32_t hle_bv_off = UINT32_MAX;
    uint32_t hle_bi_off = UINT32_MAX;
    uint32_t topology = 4u;
    float point_size = 1.0f;
    uint32_t vtx_attrib_regs[32]{};
    const uint64_t* keep_ssbo_keys = nullptr;
    uint32_t keep_ssbo_count = 0;
    bool is_proprietary_driver = true;
    uint8_t tex_cb_slot = 2u;
    bool has_tex_cb_slot = false;
    bool f2i_nan_indefinite = false; // Graphics SET_SHADER_CONTROL.FP32_F2I_NAN_BEHAVIOR
    bool is_maxwell_sass = false;    // Switch 1 native 64-bit Maxwell SM53 SASS (skip Ampere lowering)
    bool split_descriptor_sets = false; // Place VS in DescriptorSet 0 and FS in DescriptorSet 1 for GPL fast-link
    bool has_xfb = false;
    bool xfb_raster_discard = false;
    uint64_t xfb_layout_hash = 0ull;
    uint32_t xfb_stream[4]{};
    uint32_t xfb_varying_count[4]{};
    uint32_t xfb_stride[4]{};
    uint32_t xfb_layout[4][32]{};
};

// Compiles a Switch 2 (VS, [TCS, TES], [GS], [FS]) graphics pipeline with unified non-overlapping descriptor bindings.
Switch2GraphicsSpirvPair CompileSwitch2GraphicsPairToSpirv(const uint8_t* fastmem_base,
                                                           uint64_t vs_cpu_va, uint64_t vs_gpu_va,
                                                           uint64_t fs_cpu_va, uint64_t fs_gpu_va,
                                                           const ShaderEnvContext* env_ctx = nullptr,
                                                           uint64_t gs_cpu_va = 0, uint64_t gs_gpu_va = 0,
                                                           uint64_t tcs_cpu_va = 0, uint64_t tcs_gpu_va = 0,
                                                           uint64_t tes_cpu_va = 0, uint64_t tes_gpu_va = 0);

// Compiles a Switch 2 ([Task], Mesh, Fragment) pipeline using Compute-Mesh Emulation (RDNA2-safe!).
Switch2MeshSpirvBundle CompileSwitch2MeshBundleToSpirv(const uint8_t* fastmem_base,
                                                       uint64_t task_cpu_va, uint64_t task_gpu_va,
                                                       uint64_t mesh_cpu_va, uint64_t mesh_gpu_va,
                                                       uint64_t fs_cpu_va, uint64_t fs_gpu_va,
                                                       const ShaderEnvContext* env_ctx = nullptr);

// Compiles a Switch 2 KeplerCompute shader (no SPH header) to SPIR-V 1.5 with unified set 0 bindings.
Switch2SpirvOutput CompileSwitch2ComputeToSpirv(const uint8_t* fastmem_base,
                                                uint64_t cs_cpu_va, uint64_t cs_gpu_va,
                                                const ShaderEnvContext* env_ctx = nullptr);

} // namespace mariachii::shader
