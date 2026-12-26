// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "gpu/vk_context.h"
#include "shader/lichii_sass_bridge.h"
#include "shader/nx2_sass_compiler.h"

#include <atomic>
#include <cstdint>
#include <pthread.h>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace mariachii::shader {

struct CompiledPipeline {
    uint64_t key = 0;
    uint64_t vs_gpu_va = 0;
    uint64_t tcs_gpu_va = 0;
    uint64_t tes_gpu_va = 0;
    uint64_t gs_gpu_va = 0;
    uint64_t fs_gpu_va = 0;
    uint64_t cs_gpu_va = 0;
    bool has_tess = false;
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout desc_layout_fs = VK_NULL_HANDLE;
    bool owns_layouts = false;
    bool owns_mesh_cs_pipes = true;
    bool uses_split_sets = false;
    size_t desc_set_size_vs = 0;
    size_t desc_set_size_fs = 0;
    uint32_t frag_color_mask = 0xFFFFFFFFu;
    bool has_fs = true;
    double sass_compile_us = 0.0;
    double radv_aco_us = 0.0;
    size_t vs_spirv_bytes = 0;
    size_t fs_spirv_bytes = 0;
    uint32_t pipeline_id = 0;
    size_t desc_set_size = 0;
    std::vector<DescriptorBindingSpec> bindings;
    std::vector<size_t> binding_offsets;
    std::vector<uint8_t> resolve_binding_indices; // indices into bindings[] where type != 0 (SSBO/Tex/BufImg)
    std::vector<uint8_t> ubo_binding_indices;     // subset of bindings where type == 0 (UBO)
    std::vector<uint8_t> ssbo_binding_indices;    // subset of resolve_binding_indices where type == 1 (SSBO)
    std::vector<uint8_t> tex_binding_indices;     // subset of resolve_binding_indices where type in {2,4,5}
    uint16_t extra_array_slot_count = 0;          // extra DrawBoundSlot entries for type 2/3 bindings with count > 1
    std::vector<uint16_t> binding_array_base;     // empty if extra_array_slot_count == 0; else base slot for elements 1..count-1
    uint32_t binding_cbuf_mask[5]{0u, 0u, 0u, 0u, 0u};    // cbuf banks read to resolve all type != 0 bindings
    uint32_t ssbo_cbuf_mask[5]{0u, 0u, 0u, 0u, 0u};       // cbuf banks read to resolve type == 1 SSBO bindings
    uint32_t tex_cbuf_mask[5]{0u, 0u, 0u, 0u, 0u};        // cbuf banks read to resolve type in {2,4,5} texture bindings
    bool has_ssbo_handle_program = false;                 // true if any tex handle program reads Op::Storage
    std::vector<std::vector<uint32_t>> handle_programs;
    uint32_t cbuf_need_mask[5]{0x3FFFFu, 0x3FFFFu, 0x3FFFFu, 0x3FFFFu, 0x3FFFFu};
    uint32_t cbuf_need_sizes[5][18]{};
    bool uses_render_area = false;
    bool uses_rescaling = false;
    bool has_ssbo_write = false;
    bool has_wr_ssbo = false;
    bool uses_vertex_id = false;
    PtrListFillDesc ptr_list_fill{};
    BatchTransferSpec batch_transfer{};
    // Switch 2 Compute-Mesh Emulation (RDNA2-safe Task/Mesh path)
    bool is_compute = false;
    bool uses_hmma = false;
    bool aco_deferred_hmma = false;
    bool is_mesh_emul = false;
    bool mesh_has_task = false;
    VkPipeline mesh_cs_pipeline = VK_NULL_HANDLE;
    VkPipeline task_cs_pipeline = VK_NULL_HANDLE;
    VkPipeline dist_cs_pipeline = VK_NULL_HANDLE;
    VkPipelineLayout dist_layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout dist_desc_layout = VK_NULL_HANDLE;
    size_t dist_desc_set_size = 0;
    size_t dist_binding_offsets[4]{};
    uint32_t mesh_block_words = 0;
    uint32_t mesh_max_primitives = 0;
    uint32_t mesh_prim_verts = 3;
    uint32_t mesh_payload_stride = 2;
    size_t mesh_aux_offsets[4]{}; // output, payload, offsets, args inside main descriptor set
};

// Compiles Switch 2 SM86 SASS vertex/fragment pairs -> SPIR-V 1.5 -> PS5 RADV ACO VkPipelines
// configured for VK_EXT_descriptor_buffer + VK_KHR_dynamic_rendering.
class PipelineCache {
public:
    bool Init(gpu::VkContext* ctx, VkPipelineLayout pipe_layout, VkFormat color_format,
              uint64_t program_id = 0, bool compute_prewarm = false);
    void Shutdown();

    const CompiledPipeline* GetOrCompile(const Sm86Insn* vs_sass, size_t vs_count,
                                         const Sm86Insn* fs_sass, size_t fs_count);
    const CompiledPipeline* GetOrCompileCompute(const Sm86Insn* cs_sass, size_t cs_count,
                                                VkPipelineLayout compute_layout);
    const CompiledPipeline* GetOrCompileSwitch2(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                                const Switch2GraphicsSpirvPair& pair,
                                                const uint32_t* vtx_attrib_regs = nullptr,
                                                const uint32_t* vb_stride = nullptr,
                                                uint32_t topology = 4u,
                                                uint32_t draw_flags = 0u,
                                                VkFormat color_fmt = VK_FORMAT_UNDEFINED,
                                                uint32_t color_att_count = 1u,
                                                uint16_t vb_instanced_mask = 0u,
                                                uint32_t color_mask_packed = 0xFFFFFFFFu,
                                                const VkFormat* color_fmts = nullptr,
                                                const uint32_t* rt_blend = nullptr,
                                                uint32_t stencil_state = 0u,
                                                VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT,
                                                uint64_t gs_gpu_va = 0ull, bool* out_transient_oom = nullptr,
                                                uint64_t tcs_gpu_va = 0ull, uint64_t tes_gpu_va = 0ull,
                                                uint32_t tess_params = 0u, uint32_t patch_vertices = 0u);
    const CompiledPipeline* GetOrCompileSwitch2Compute(uint64_t cs_gpu_va,
                                                       const Switch2SpirvOutput& cs_out,
                                                       const uint32_t workgroup[3]);
    const CompiledPipeline* GetOrCompileSwitch2Mesh(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                                    uint64_t fs_gpu_va,
                                                    const Switch2MeshSpirvBundle& bundle,
                                                    uint32_t draw_flags,
                                                    VkFormat color_fmt,
                                                    uint32_t color_att_count,
                                                    uint32_t color_mask_packed,
                                                    const VkFormat* color_fmts = nullptr,
                                                    const uint32_t* rt_blend = nullptr,
                                                    uint32_t stencil_state = 0u,
                                                    VkFormat depth_fmt = VK_FORMAT_D32_SFLOAT_S8_UINT, bool* out_transient_oom = nullptr);
    const CompiledPipeline* FindById(uint32_t pipeline_id) const;
    size_t EntryCount() const { return entries_.size(); }
    uint64_t CollectCompileTime() { return compile_ns_.exchange(0, std::memory_order_relaxed); }
    bool HasAnyPtrListFill() const { return has_ptr_list_fill_; }
    bool HasAnyBatchTransfer() const { return has_batch_transfer_; }
    bool HasAnyGraphicsSsboWrite() const { return has_any_gfx_ssbo_write_.load(std::memory_order_acquire); }

    enum class PendingAcoKind : uint8_t { Graphics = 0, Mesh = 1, Compute = 2 };
    struct PendingAcoJob {
        PendingAcoKind kind = PendingAcoKind::Graphics;
        uint32_t pipeline_id = 0;
        uint64_t vs_gpu_va = 0;
        uint64_t tcs_gpu_va = 0;
        uint64_t tes_gpu_va = 0;
        uint64_t gs_gpu_va = 0;
        uint64_t fs_gpu_va = 0;
        uint32_t tess_params = 0;
        uint32_t patch_vertices = 0;
        bool async_tag = false;
        bool is_swapchain = false;
        Switch2GraphicsSpirvPair gfx_pair{};
        Switch2MeshSpirvBundle mesh_bundle{};
        Switch2SpirvOutput cs_out{};
        uint32_t vtx_attrib_regs[32]{};
        uint32_t vb_stride[16]{};
        bool has_vtx_attribs = false;
        bool has_vb_stride = false;
        uint32_t topology = 0;
        uint32_t draw_flags = 0;
        VkFormat color_fmt = VK_FORMAT_UNDEFINED;
        uint32_t color_att_count = 1;
        uint16_t vb_instanced_mask = 0;
        uint32_t color_mask_packed = 0xFFFFFFFFu;
        VkFormat color_fmts[8]{};
        bool has_color_fmts = false;
        uint32_t rt_blend[8]{};
        bool has_rt_blend = false;
        uint32_t stencil_state = 0;
        VkFormat depth_fmt = VK_FORMAT_UNDEFINED;
        uint32_t workgroup[3]{1, 1, 1};

        // Publication only needs identity, layout and timing information.
        // A transient failure retains the full program for a later retry.
        void ReleaseCompiledInputs() {
            if (kind == PendingAcoKind::Graphics) gfx_pair = {};
            else if (kind == PendingAcoKind::Mesh) mesh_bundle = {};
            else cs_out = {};
        }
    };

    // Stage A (pre-wake, zero Vulkan/ACO): pure SPIR-V reflection into CompiledPipeline + PendingAcoJob.
    bool ReflectSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                Switch2GraphicsSpirvPair&& pair,
                                const uint32_t* vtx_attrib_regs,
                                const uint32_t* vb_stride,
                                uint32_t topology,
                                uint32_t draw_flags,
                                VkFormat color_fmt,
                                uint32_t color_att_count,
                                uint16_t vb_instanced_mask,
                                uint32_t color_mask_packed,
                                const VkFormat* color_fmts,
                                const uint32_t* rt_blend,
                                uint32_t stencil_state,
                                VkFormat depth_fmt,
                                uint64_t gs_gpu_va,
                                bool async_tag,
                                CompiledPipeline* out_cp,
                                PendingAcoJob* out_job,
                                uint64_t tcs_gpu_va = 0ull,
                                uint64_t tes_gpu_va = 0ull,
                                uint32_t tess_params = 0u,
                                uint32_t patch_vertices = 0u) const;
    bool ReflectSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                    uint64_t fs_gpu_va,
                                    Switch2MeshSpirvBundle&& bundle,
                                    uint32_t draw_flags,
                                    VkFormat color_fmt,
                                    uint32_t color_att_count,
                                    uint32_t color_mask_packed,
                                    const VkFormat* color_fmts,
                                    const uint32_t* rt_blend,
                                    uint32_t stencil_state,
                                    VkFormat depth_fmt,
                                    bool async_tag,
                                    CompiledPipeline* out_cp,
                                    PendingAcoJob* out_job) const;
    const CompiledPipeline* ReflectAndEnqueueSwitch2Compute(uint64_t cs_gpu_va,
                                                            Switch2SpirvOutput&& cs_out,
                                                            const uint32_t workgroup[3]);
    bool BuildSwitch2ComputePipeline(uint64_t cs_gpu_va,
                                     const Switch2SpirvOutput& cs_out,
                                     const uint32_t workgroup[3],
                                     CompiledPipeline* out_cp,
                                     bool* out_transient_oom = nullptr) const;
    void EnqueuePendingAco(PendingAcoJob&& job) { pending_aco_.push_back(std::move(job)); }
    bool HasPendingAco() const { return !pending_aco_.empty(); }
    // Only the render thread can mutate the pending list. Move an early
    // prefix out in place so the remaining jobs need no second allocation.
    std::vector<PendingAcoJob>& EarlyAcoQueue() { return pending_aco_; }
    size_t PendingAcoCount() const { return pending_aco_.size(); }
    std::vector<PendingAcoJob> TakePendingAcoJobs() {
        std::vector<PendingAcoJob> out;
        out.swap(pending_aco_);
        return out;
    }
    bool CancelPendingAcoForPipeline(uint32_t pipeline_id);
    // Stage B (post-wake, thread-safe across 4 CCX-1 workers): compile PendingAcoJob via RADV ACO.
    bool CompilePendingAco(const PendingAcoJob& job, CompiledPipeline* out_vk,
                           bool* out_transient_oom = nullptr) const;
    // Returns true if a GPL graphics PendingAcoJob already has BOTH VS and FS libraries cached
    // in RAM (so fast-link finishes in ~0.03 ms with zero ACO compile and should never be deferred).
    bool IsGplFastLinkReady(const PendingAcoJob& job) const;
    // Main-thread commit of Stage B Vulkan handles into entries_[job.pipeline_id - 1].
    void CommitPendingAco(PendingAcoJob&& job, CompiledPipeline&& built, bool ok, bool transient_oom);

    // Thread-safe build-only helpers for background async pipeline compilation (never touch entries_).
    bool BuildSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                              const Switch2GraphicsSpirvPair& pair,
                              const uint32_t* vtx_attrib_regs,
                              const uint32_t* vb_stride,
                              uint32_t topology,
                              uint32_t draw_flags,
                              VkFormat color_fmt,
                              uint32_t color_att_count,
                              uint16_t vb_instanced_mask,
                              uint32_t color_mask_packed,
                              const VkFormat* color_fmts,
                              const uint32_t* rt_blend,
                              uint32_t stencil_state,
                              VkFormat depth_fmt,
                              uint64_t gs_gpu_va,
                              CompiledPipeline* out_cp,
                              bool* out_transient_oom = nullptr,
                              uint64_t tcs_gpu_va = 0ull,
                              uint64_t tes_gpu_va = 0ull,
                              uint32_t tess_params = 0u,
                              uint32_t patch_vertices = 0u) const;
    bool BuildSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                  uint64_t fs_gpu_va,
                                  const Switch2MeshSpirvBundle& bundle,
                                  uint32_t draw_flags,
                                  VkFormat color_fmt,
                                  uint32_t color_att_count,
                                  uint32_t color_mask_packed,
                                  const VkFormat* color_fmts,
                                  const uint32_t* rt_blend,
                                  uint32_t stencil_state,
                                  VkFormat depth_fmt,
                                  CompiledPipeline* out_cp,
                                  bool* out_transient_oom = nullptr) const;
    // Main-thread publish & cleanup helpers for async compiled pipelines.
    const CompiledPipeline* PublishCompiledPipeline(CompiledPipeline&& cp, uint64_t vs_gpu_va = 0,
                                                    uint64_t gs_gpu_va = 0, uint64_t fs_gpu_va = 0,
                                                    bool async_tag = false, bool* out_is_new = nullptr,
                                                    uint64_t tcs_gpu_va = 0ull, uint64_t tes_gpu_va = 0ull);
    void DestroyCompiledPipeline(CompiledPipeline& e) const;
    // Invalidates cached pipelines matching `gpu_va` (or all pipelines if `gpu_va == UINT64_MAX`).
    // Caller must drain in-flight GPU fences and background ACO workers before calling.
    uint32_t InvalidateShaderByVa(uint64_t gpu_va);

private:
    mutable std::atomic<uint64_t> compile_ns_{0};
    static uint64_t HashSass(const Sm86Insn* insns, size_t count);
    uint64_t ComputeSwitch2Key(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                               const Switch2GraphicsSpirvPair& pair,
                               const uint32_t* vtx_attrib_regs,
                               const uint32_t* vb_stride,
                               uint32_t topology,
                               uint32_t draw_flags,
                               VkFormat color_fmt,
                               uint32_t color_att_count,
                               uint16_t vb_instanced_mask,
                               uint32_t color_mask_packed,
                               const VkFormat* color_fmts,
                               const uint32_t* rt_blend,
                               uint32_t stencil_state,
                               VkFormat depth_fmt,
                               uint64_t gs_gpu_va,
                               uint64_t tcs_gpu_va = 0ull,
                               uint64_t tes_gpu_va = 0ull,
                               uint32_t tess_params = 0u,
                               uint32_t patch_vertices = 0u) const;
    uint64_t ComputeSwitch2MeshKey(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                   uint64_t fs_gpu_va,
                                   uint32_t draw_flags,
                                   VkFormat color_fmt,
                                   uint32_t color_att_count,
                                   uint32_t color_mask_packed,
                                   const VkFormat* color_fmts,
                                   const uint32_t* rt_blend,
                                   uint32_t stencil_state,
                                   VkFormat depth_fmt, bool f2i_nan_indefinite) const;
    void SaveDiskCache();
    bool CreateComputeObjects(uint64_t cs_gpu_va, const Switch2SpirvOutput& cs_out,
                              CompiledPipeline& cp, bool* out_transient_oom, bool prewarm) const;

    struct GplKey128 {
        uint64_t k0 = 0;
        uint64_t k1 = 0;
        bool operator==(const GplKey128& o) const { return k0 == o.k0 && k1 == o.k1; }
    };
    struct GplKey128Hash {
        size_t operator()(const GplKey128& k) const noexcept {
            return static_cast<size_t>(k.k0 ^ (k.k1 * 0x9E3779B97F4A7C15ull));
        }
    };
    struct LayoutPairKey {
        VkDescriptorSetLayout dsl0 = VK_NULL_HANDLE;
        VkDescriptorSetLayout dsl1 = VK_NULL_HANDLE;
        bool operator==(const LayoutPairKey& o) const { return dsl0 == o.dsl0 && dsl1 == o.dsl1; }
    };
    struct LayoutPairKeyHash {
        size_t operator()(const LayoutPairKey& k) const noexcept {
            const uint64_t a = reinterpret_cast<uint64_t>(k.dsl0);
            const uint64_t b = reinterpret_cast<uint64_t>(k.dsl1);
            return static_cast<size_t>((a * 0x9E3779B97F4A7C15ull) ^ (b * 0xBF58476D1CE4E5B9ull));
        }
    };

    VkDescriptorSetLayout GetOrCreateCachedDsl(const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                                               uint32_t stage_tag) const;
    VkPipelineLayout GetOrCreateIndependentLayout(VkDescriptorSetLayout dsl0, VkDescriptorSetLayout dsl1) const;
    VkPipelineLayout GetOrCreateSingleSetLayout(VkDescriptorSetLayout dsl, uint32_t push_bytes,
                                                VkShaderStageFlags push_stages) const;
    VkPipeline GetOrCreateCachedMeshCompute(const std::vector<uint32_t>& spv, VkPipelineLayout layout,
                                            bool* out_transient_oom) const;
    VkPipeline GetOrCreateGplViLib(uint32_t topo_class, VkPrimitiveTopology vk_topo, bool* out_transient_oom) const;
    VkPipeline GetOrCreateGplVsLib(const std::vector<uint32_t>& vs_spirv, VkDescriptorSetLayout vs_dsl,
                                   VkPipelineLayout vs_layout, bool* out_transient_oom) const;
    VkPipeline GetOrCreateGplFsLib(const std::vector<uint32_t>& fs_spirv, bool has_fs, bool use_sg32,
                                   VkDescriptorSetLayout fs_dsl, VkPipelineLayout fs_layout,
                                   bool* out_transient_oom) const;
    VkPipeline GetOrCreateGplFoiLib(uint32_t att_cnt, const VkFormat* att_fmts, VkFormat eff_depth_fmt,
                                    bool* out_transient_oom) const;
    bool BuildSwitch2GplPipeline(uint64_t key, uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                 const Switch2GraphicsSpirvPair& pair, uint32_t topology,
                                 uint32_t att_cnt, const VkFormat* att_fmts, VkFormat eff_depth_fmt,
                                 CompiledPipeline* out_cp, bool* out_transient_oom) const;
    void DestroyGplCaches();

    gpu::VkContext* ctx_ = nullptr;
    VkPipelineLayout pipe_layout_ = VK_NULL_HANDLE;
    VkFormat color_format_ = VK_FORMAT_R8G8B8A8_UNORM;
    VkPipelineCache vk_pipe_cache_ = VK_NULL_HANDLE;
    size_t last_saved_cache_bytes_ = 0;
    std::string pso_cache_path_;
    std::string pso_cache_tmp_path_;
    std::vector<CompiledPipeline> entries_;
    std::vector<PendingAcoJob> pending_aco_;
    bool has_ptr_list_fill_ = false;
    bool has_batch_transfer_ = false;
    std::atomic<bool> has_any_gfx_ssbo_write_{false};

    mutable pthread_mutex_t gpl_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable pthread_cond_t gpl_cv_ = PTHREAD_COND_INITIALIZER;
    mutable std::unordered_map<GplKey128, VkDescriptorSetLayout, GplKey128Hash> gpl_dsl_cache_;
    mutable std::unordered_map<LayoutPairKey, VkPipelineLayout, LayoutPairKeyHash> gpl_layout_cache_;
    mutable std::unordered_map<uint32_t, VkPipeline> gpl_vi_libs_;
    mutable std::unordered_map<GplKey128, VkPipeline, GplKey128Hash> gpl_vs_libs_;
    mutable std::unordered_map<GplKey128, VkPipeline, GplKey128Hash> gpl_fs_libs_;
    mutable std::unordered_map<GplKey128, VkPipeline, GplKey128Hash> gpl_foi_libs_;
    mutable std::unordered_map<GplKey128, VkPipelineLayout, GplKey128Hash> gpl_single_layout_cache_;
    mutable std::unordered_map<GplKey128, VkPipeline, GplKey128Hash> gpl_mesh_cs_cache_;
    mutable std::unordered_set<GplKey128, GplKey128Hash> gpl_inflight_vs_;
    mutable std::unordered_set<GplKey128, GplKey128Hash> gpl_inflight_fs_;
    mutable std::unordered_set<GplKey128, GplKey128Hash> gpl_inflight_cs_;
};

} // namespace mariachii::shader
