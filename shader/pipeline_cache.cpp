// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "shader/pipeline_cache.h"
#include "shader/spirv_builder.h"
#include "gpu/tegra_regs.h"
#include "platform/ps5/log.h"
#include "platform/shader_reserve.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/kernel.h>
#include <pthread.h>
#endif

namespace mariachii::shader {

namespace {
void PopulateBindingResolveMeta(CompiledPipeline& cp) {
    if (cp.is_compute) {
        MarkBareComputeSsboBindings(cp.bindings);
    }
    for (size_t bi = 0; bi < cp.bindings.size(); ++bi) {
        auto& b = cp.bindings[bi];
        b.has_adj_cbuf_binding = false;
        if (b.type == 1u && b.indirect_offset == 0xFFFFFFFFu) {
            for (size_t oj = 0; oj < cp.bindings.size(); ++oj) {
                if (oj == bi) continue;
                const auto& ob = cp.bindings[oj];
                if (ob.cbuf_index == b.cbuf_index && ob.indirect_offset == 0xFFFFFFFFu &&
                    (ob.cbuf_offset == b.cbuf_offset + 4u || ob.cbuf_offset == b.cbuf_offset + 8u)) {
                    b.has_adj_cbuf_binding = true;
                    break;
                }
            }
        }
    }
    cp.ubo_binding_indices.clear();
    cp.ssbo_binding_indices.clear();
    cp.tex_binding_indices.clear();
    cp.extra_array_slot_count = 0u;
    cp.binding_array_base.clear();
    const size_t nb_base = cp.bindings.size() < 128u ? cp.bindings.size() : 128u;
    uint32_t extra_slots = 0u;
    for (size_t bi = 0; bi < nb_base; ++bi) {
        const auto& b = cp.bindings[bi];
        if ((b.type == 2u || b.type == 3u) && b.count > 1u) {
            const uint32_t eff = (b.count <= 256u) ? b.count : 256u;
            if (extra_slots + (eff - 1u) <= 4096u) {
                if (cp.binding_array_base.empty()) cp.binding_array_base.assign(nb_base, 0u);
                cp.binding_array_base[bi] = static_cast<uint16_t>(nb_base + extra_slots);
                extra_slots += (eff - 1u);
            }
        }
    }
    cp.extra_array_slot_count = static_cast<uint16_t>(extra_slots);
    for (size_t bi = 0; bi < cp.bindings.size() && bi < 256u; ++bi) {
        if (cp.bindings[bi].type == 0u) {
            cp.ubo_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    std::memset(cp.binding_cbuf_mask, 0, sizeof(cp.binding_cbuf_mask));
    std::memset(cp.ssbo_cbuf_mask, 0, sizeof(cp.ssbo_cbuf_mask));
    std::memset(cp.tex_cbuf_mask, 0, sizeof(cp.tex_cbuf_mask));
    cp.has_ssbo_handle_program = false;
    cp.has_wr_ssbo = false;
    for (uint8_t bi_u8 : cp.resolve_binding_indices) {
        const auto& b = cp.bindings[bi_u8];
        const uint32_t st = StageMaskToCbufStage(b.stage_mask);
        if (b.type == 1u) {
            cp.ssbo_binding_indices.push_back(bi_u8);
            if (b.is_written) cp.has_wr_ssbo = true;
            if (b.cbuf_index < 18u) {
                const uint32_t bit = 1u << b.cbuf_index;
                cp.ssbo_cbuf_mask[st] |= bit;
                cp.binding_cbuf_mask[st] |= bit;
            }
        } else if (b.type == 2u || b.type == 4u || b.type == 5u) {
            cp.tex_binding_indices.push_back(bi_u8);
            if (b.cbuf_index >= 18u) continue;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp.handle_programs.size()) {
                bool uses_ssbo = false;
                uint32_t hmask = 0u;
                ScanSwitch2HandleProgramCbufs(cp.handle_programs[b.handle_program],
                                              &hmask, nullptr, &uses_ssbo);
                cp.tex_cbuf_mask[st] |= hmask;
                cp.binding_cbuf_mask[st] |= hmask;
                if (uses_ssbo) cp.has_ssbo_handle_program = true;
            } else {
                const uint32_t bit = 1u << b.cbuf_index;
                cp.tex_cbuf_mask[st] |= bit;
                cp.binding_cbuf_mask[st] |= bit;
                if (b.has_secondary && b.sec_cbuf_index < 18u) {
                    const uint32_t sbit = 1u << b.sec_cbuf_index;
                    cp.tex_cbuf_mask[st] |= sbit;
                    cp.binding_cbuf_mask[st] |= sbit;
                }
            }
        }
    }
}

#ifndef MARIACHII_HOST_BUILD
constexpr const char* kPsoCachePath = "/data/mariachii/spirv_cache/radv_pso_v4.bin";
constexpr const char* kPsoCacheTmpPath = "/data/mariachii/spirv_cache/radv_pso_v4.tmp";

void ReleaseReserve(int64_t base, size_t bytes) {
    if (sceKernelReleaseDirectMemory(base, bytes) != 0)
        platform::Log("pipe_cache: could not return unused shader arena memory");
}
#endif

// Bind the fallback to the compiler thread for one Vulkan call. A cache hit
// leaves the reservation intact even if every free kernel extent is tiny.
class ShaderArenaGuard {
public:
    ShaderArenaGuard() {
#ifndef MARIACHII_HOST_BUILD
        slot_ = platform::shader_dm_reserve.Claim((uintptr_t)pthread_self());
        if (slot_ == platform::ShaderReserve::kNone) {
            int64_t start = -1;
            size_t available = 0;
            ready_ = sceKernelAvailableDirectMemorySize(0, sceKernelGetDirectMemorySize(),
                platform::ShaderReserve::kAlignment, &start, &available) == 0 &&
                available >= platform::ShaderReserve::kArena;
        }
#endif
    }
    ShaderArenaGuard(const ShaderArenaGuard&) = delete;
    ShaderArenaGuard& operator=(const ShaderArenaGuard&) = delete;
    ~ShaderArenaGuard() { Finish(); }
    explicit operator bool() const { return ready_; }
    void Finish() {
#ifndef MARIACHII_HOST_BUILD
        platform::shader_dm_reserve.Return(slot_, ReleaseReserve);
        slot_ = platform::ShaderReserve::kNone;
#endif
    }

private:
    bool ready_ = true;
#ifndef MARIACHII_HOST_BUILD
    size_t slot_ = platform::ShaderReserve::kNone;
#endif
};

bool TransientAllocationFailure(VkResult result) {
    return result == VK_ERROR_OUT_OF_DEVICE_MEMORY || result == VK_ERROR_OUT_OF_HOST_MEMORY;
}
} // namespace

bool PipelineCache::Init(gpu::VkContext* ctx, VkPipelineLayout pipe_layout, VkFormat color_format,
                         uint64_t program_id) {
    ctx_ = ctx;
    pipe_layout_ = pipe_layout;
    color_format_ = color_format;
    entries_.clear();
    entries_.reserve(64);
    has_ptr_list_fill_ = false;
    has_batch_transfer_ = false;
    has_any_gfx_ssbo_write_.store(false, std::memory_order_relaxed);
    last_saved_cache_bytes_ = 0;
    vk_pipe_cache_ = VK_NULL_HANDLE;
#ifndef MARIACHII_HOST_BUILD
    if (program_id != 0ull) {
        char pbuf[128], tbuf[128];
        std::snprintf(pbuf, sizeof(pbuf), "/data/mariachii/spirv_cache/radv_pso_%016llx_v4.bin",
                      static_cast<unsigned long long>(program_id));
        std::snprintf(tbuf, sizeof(tbuf), "/data/mariachii/spirv_cache/radv_pso_%016llx_v4.tmp",
                      static_cast<unsigned long long>(program_id));
        pso_cache_path_ = pbuf;
        pso_cache_tmp_path_ = tbuf;
    } else {
        pso_cache_path_ = kPsoCachePath;
        pso_cache_tmp_path_ = kPsoCacheTmpPath;
    }
    platform::shader_dm_reserve.Shutdown(ReleaseReserve);
    const int64_t dm_size = sceKernelGetDirectMemorySize();
    const size_t count = platform::shader_dm_reserve.Init([dm_size](int64_t& base) {
        return dm_size > 0 && sceKernelAllocateDirectMemory(0, dm_size, platform::ShaderReserve::kArena,
            platform::ShaderReserve::kAlignment, PS5_KERNEL_DIRECT_TYPE_CPU, &base) == 0;
    });
    platform::Log("pipe_cache: reserved %zu x 8 MiB for shader arena allocation failures", count);
#endif
    if (ctx_ != nullptr && ctx_->device != VK_NULL_HANDLE && ctx_->CreatePipelineCache != nullptr) {
        uint8_t* blob_ptr = nullptr;
        size_t blob_sz = 0;
#ifndef MARIACHII_HOST_BUILD
        size_t blob_map_sz = 0;
        bool blob_is_flex = false;
        const uint64_t t0 = platform::NowNs();
        const int fd = ::open(pso_cache_path_.c_str(), O_RDONLY);
        if (fd >= 0) {
            struct stat st {};
            if (::fstat(fd, &st) == 0 && st.st_size > 0 && st.st_size <= (512ll * 1024 * 1024)) {
                const size_t file_sz = static_cast<size_t>(st.st_size);
                blob_map_sz = (file_sz + 0xFFFFull) & ~0xFFFFull;
                size_t flex_avail = 0;
                (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
                if (flex_avail >= blob_map_sz + (32ull * 1024 * 1024)) {
                    void* faddr = ::mmap(nullptr, blob_map_sz, PROT_READ | PROT_WRITE,
                                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
                    if (faddr != MAP_FAILED && faddr != nullptr) {
                        blob_ptr = static_cast<uint8_t*>(faddr);
                        blob_is_flex = true;
                    }
                }
                if (!blob_ptr) {
                    blob_ptr = static_cast<uint8_t*>(std::malloc(file_sz));
                }
                if (blob_ptr) {
                    size_t got = 0;
                    while (got < file_sz) {
                        const ssize_t n = ::read(fd, blob_ptr + got, file_sz - got);
                        if (n <= 0) break;
                        got += static_cast<size_t>(n);
                    }
                    if (got == file_sz) {
                        blob_sz = file_sz;
                    }
                }
            }
            ::close(fd);
        }
#endif
        VkPipelineCacheCreateInfo pcci{};
        pcci.sType = VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO;
        pcci.initialDataSize = blob_sz;
        pcci.pInitialData = (blob_sz > 0) ? blob_ptr : nullptr;
        if (ctx_->CreatePipelineCache(ctx_->device, &pcci, nullptr, &vk_pipe_cache_) != VK_SUCCESS) {
            pcci.initialDataSize = 0;
            pcci.pInitialData = nullptr;
            (void)ctx_->CreatePipelineCache(ctx_->device, &pcci, nullptr, &vk_pipe_cache_);
        }
#ifndef MARIACHII_HOST_BUILD
        if (blob_ptr) {
            if (blob_is_flex) ::munmap(blob_ptr, blob_map_sz);
            else std::free(blob_ptr);
            blob_ptr = nullptr;
        }
        if (vk_pipe_cache_ != VK_NULL_HANDLE) {
            if (ctx_->GetPipelineCacheData != nullptr) {
                size_t cur_sz = 0;
                if (ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &cur_sz, nullptr) == VK_SUCCESS) {
                    last_saved_cache_bytes_ = cur_sz;
                }
            }
            const double load_ms = static_cast<double>(platform::NowNs() - t0) / 1e6;
            platform::Log("pipe_cache: VkPipelineCache ready (loaded %.2f MiB from %s in %.1f ms)",
                          static_cast<double>(blob_sz) / (1024.0 * 1024.0),
                          pso_cache_path_.c_str(), load_ms);
        }
#endif
    }
    const bool ok = ctx_ != nullptr && pipe_layout_ != VK_NULL_HANDLE;
    if (ok) PrewarmSpirvDiskCache(program_id);
    return ok;
}

// Issued once, after all compiler and recording threads have stopped. Even
// a background rename stalls unrelated /data reads on the console.
void PipelineCache::SaveDiskCache() {
#ifndef MARIACHII_HOST_BUILD
    if (!ctx_ || !ctx_->device || !vk_pipe_cache_ || !ctx_->GetPipelineCacheData) return;
    size_t sz = 0;
    if (ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &sz, nullptr) != VK_SUCCESS ||
        !sz || sz == last_saved_cache_bytes_) return;
    size_t flex_avail = 0;
    (void)sceKernelAvailableFlexibleMemorySize(&flex_avail);
    const size_t buf_cap = (sz + (2ull * 1024 * 1024) + 0xFFFFull) & ~0xFFFFull;
    uint8_t* blob = nullptr;
    bool blob_is_flex = false;
    if (flex_avail >= buf_cap + (32ull * 1024 * 1024)) {
        void* faddr = ::mmap(nullptr, buf_cap, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (faddr != MAP_FAILED && faddr != nullptr) {
            blob = static_cast<uint8_t*>(faddr);
            blob_is_flex = true;
        }
    }
    if (!blob) {
        blob = static_cast<uint8_t*>(std::malloc(buf_cap));
    }
    auto free_blob = [&]() {
        if (!blob) return;
        if (blob_is_flex) ::munmap(blob, buf_cap);
        else std::free(blob);
        blob = nullptr;
    };
    if (!blob) {
        platform::Log("pipe_cache: skip VkPipelineCache save (alloc %.2f MiB failed, flex_free=%.1f MiB)",
                      static_cast<double>(buf_cap) / (1024.0 * 1024.0),
                      static_cast<double>(flex_avail) / (1024.0 * 1024.0));
        return;
    }
    size_t out_sz = buf_cap;
    const VkResult gr = ctx_->GetPipelineCacheData(ctx_->device, vk_pipe_cache_, &out_sz, blob);
    if (gr != VK_SUCCESS || !out_sz || out_sz > buf_cap) {
        free_blob();
        return;
    }
    sz = out_sz;
    ::mkdir("/data/mariachii", 0777);
    ::mkdir("/data/mariachii/spirv_cache", 0777);
    const uint64_t t0 = platform::NowNs();
    const int fd = ::open(pso_cache_tmp_path_.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0666);
    if (fd >= 0) {
        size_t sent = 0;
        while (sent < sz) {
            const ssize_t n = ::write(fd, blob + sent, sz - sent);
            if (n <= 0) break;
            sent += static_cast<size_t>(n);
        }
        const bool closed = ::close(fd) == 0;
        if (closed && sent == sz && ::rename(pso_cache_tmp_path_.c_str(), pso_cache_path_.c_str()) == 0) {
            last_saved_cache_bytes_ = sz;
            platform::Log("pipe_cache: saved VkPipelineCache %.2f MiB to %s at shutdown in %.1f ms",
                          static_cast<double>(sz) / (1024.0 * 1024.0), pso_cache_path_.c_str(),
                          static_cast<double>(platform::NowNs() - t0) / 1e6);
        } else {
            (void)::unlink(pso_cache_tmp_path_.c_str());
            platform::Log("pipe_cache: shutdown save failed, retained previous cache");
        }
    }
    free_blob();
#endif
}

void PipelineCache::DestroyCompiledPipeline(CompiledPipeline& e) const {
    if (!ctx_ || !ctx_->device) return;
    if (e.pipeline) { ctx_->DestroyPipeline(ctx_->device, e.pipeline, nullptr); e.pipeline = VK_NULL_HANDLE; }
    if (e.owns_mesh_cs_pipes) {
        if (e.mesh_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.mesh_cs_pipeline, nullptr); }
        if (e.task_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.task_cs_pipeline, nullptr); }
        if (e.dist_cs_pipeline) { ctx_->DestroyPipeline(ctx_->device, e.dist_cs_pipeline, nullptr); }
    }
    e.mesh_cs_pipeline = VK_NULL_HANDLE;
    e.task_cs_pipeline = VK_NULL_HANDLE;
    e.dist_cs_pipeline = VK_NULL_HANDLE;
    if (e.owns_layouts) {
        if (e.dist_layout) { ctx_->DestroyPipelineLayout(ctx_->device, e.dist_layout, nullptr); }
        if (e.dist_desc_layout) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.dist_desc_layout, nullptr); }
        if (e.layout) { ctx_->DestroyPipelineLayout(ctx_->device, e.layout, nullptr); }
        if (e.desc_layout) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.desc_layout, nullptr); }
        if (e.desc_layout_fs) { ctx_->DestroyDescriptorSetLayout(ctx_->device, e.desc_layout_fs, nullptr); }
    }
    e.dist_layout = VK_NULL_HANDLE;
    e.dist_desc_layout = VK_NULL_HANDLE;
    e.layout = VK_NULL_HANDLE;
    e.desc_layout = VK_NULL_HANDLE;
    e.desc_layout_fs = VK_NULL_HANDLE;
}

void PipelineCache::Shutdown() {
    {
        const auto spv = GetSpirvCompileStats();
        const auto pso = GetGlobalPsoCompileStats();
        platform::Log("cold_compile: entries=%zu | sass gfx=%llu(%.1fms) cs=%llu(%.1fms) mesh=%llu(%.1fms) stage_hits(vs=%llu fs=%llu) disk(h=%llu m=%llu) | "
                      "aco mono=%llu(%.1fms) gpl(vs=%llu/%.1fms fs=%llu/%.1fms foi=%llu link=%llu/%.1fms) cs=%llu(%.1fms) mesh=%llu(%.1fms) async(def=%llu done=%llu)",
                      entries_.size(),
                      static_cast<unsigned long long>(spv.gfx_sass_compiles), static_cast<double>(spv.gfx_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.cs_sass_compiles), static_cast<double>(spv.cs_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.mesh_sass_compiles), static_cast<double>(spv.mesh_sass_ns) / 1e6,
                      static_cast<unsigned long long>(spv.vs_stage_hits), static_cast<unsigned long long>(spv.fs_stage_hits),
                      static_cast<unsigned long long>(spv.disk_hits), static_cast<unsigned long long>(spv.disk_misses),
                      static_cast<unsigned long long>(pso.gfx_monolithic_n), static_cast<double>(pso.gfx_monolithic_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_vs_lib_n), static_cast<double>(pso.gpl_vs_lib_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_fs_lib_n), static_cast<double>(pso.gpl_fs_lib_ns) / 1e6,
                      static_cast<unsigned long long>(pso.gpl_foi_lib_n),
                      static_cast<unsigned long long>(pso.gpl_link_n), static_cast<double>(pso.gpl_link_ns) / 1e6,
                      static_cast<unsigned long long>(pso.cs_aco_n), static_cast<double>(pso.cs_aco_ns) / 1e6,
                      static_cast<unsigned long long>(pso.mesh_aco_n), static_cast<double>(pso.mesh_aco_ns) / 1e6,
                      static_cast<unsigned long long>(pso.async_deferred_draws),
                      static_cast<unsigned long long>(pso.async_completed_n));
    }
    FlushSpirvDiskCache();
    SaveDiskCache();
    if (ctx_ && ctx_->device) {
        for (auto& e : entries_) {
            DestroyCompiledPipeline(e);
        }
        DestroyGplCaches();
        if (vk_pipe_cache_ != VK_NULL_HANDLE && ctx_->DestroyPipelineCache != nullptr) {
            ctx_->DestroyPipelineCache(ctx_->device, vk_pipe_cache_, nullptr);
            vk_pipe_cache_ = VK_NULL_HANDLE;
        }
    }
    entries_.clear();
    pending_aco_.clear();
    has_any_gfx_ssbo_write_.store(false, std::memory_order_relaxed);
#ifndef MARIACHII_HOST_BUILD
    platform::shader_dm_reserve.Shutdown(ReleaseReserve);
#endif
}

uint64_t PipelineCache::HashSass(const Sm86Insn* insns, size_t count) {
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < count; ++i) {
        h = (h ^ insns[i].lo) * 1099511628211ull;
        h = (h ^ insns[i].hi) * 1099511628211ull;
    }
    return h;
}

const CompiledPipeline* PipelineCache::GetOrCompile(const Sm86Insn* vs_sass, size_t vs_count,
                                                    const Sm86Insn* fs_sass, size_t fs_count) {
    const uint64_t key = HashSass(vs_sass, vs_count) ^ (HashSass(fs_sass, fs_count) * 0x9e3779b97f4a7c15ull);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }

    const auto vs_res = Nx2SassCompiler::Compile(ShaderStage::Vertex, vs_sass, vs_count);
    const auto fs_res = Nx2SassCompiler::Compile(ShaderStage::Fragment, fs_sass, fs_count);
    if (!vs_res.ok || !fs_res.ok) {
        platform::Log("pipe_cache: SASS->SPIR-V compile failed");
        return nullptr;
    }

    const uint64_t t0 = platform::NowNs();
    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = vs_res.spirv.size() * sizeof(uint32_t);
    vsci.pCode = vs_res.spirv.data();
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) {
        return nullptr;
    }

    VkShaderModuleCreateInfo fsci{};
    fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    fsci.codeSize = fs_res.spirv.size() * sizeof(uint32_t);
    fsci.pCode = fs_res.spirv.data();
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return nullptr;
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = VK_CULL_MODE_NONE;
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    VkPipelineColorBlendAttachmentState cba{};
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = 1;
    cb.pAttachments = &cba;

    VkDynamicState dyn_states[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 2;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = 1;
    rend_ci.pColorAttachmentFormats = &color_format_;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pipe_layout_;

    ShaderArenaGuard arena;
    if (!arena) {
        ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return nullptr;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &pipe);
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        platform::Log("pipe_cache: vkCreateGraphicsPipelines (RADV ACO) failed: %d", vr);
        return nullptr;
    }

    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pipe_layout_;
    cp.sass_compile_us = vs_res.compile_us + fs_res.compile_us;
    cp.radv_aco_us = aco_us;
    cp.vs_spirv_bytes = vs_res.spirv.size() * 4;
    cp.fs_spirv_bytes = fs_res.spirv.size() * 4;
    cp.pipeline_id = pid;
    entries_.push_back(std::move(cp));
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::GetOrCompileCompute(const Sm86Insn* cs_sass, size_t cs_count,
                                                           VkPipelineLayout compute_layout) {
    const uint64_t key = HashSass(cs_sass, cs_count) ^ 0xC0FFEE4242424242ull;
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }

    const auto cs_res = Nx2SassCompiler::Compile(ShaderStage::Compute, cs_sass, cs_count);
    if (!cs_res.ok) {
        platform::Log("pipe_cache: compute SASS->SPIR-V compile failed");
        return nullptr;
    }

    const uint64_t t0 = platform::NowNs();
    VkShaderModuleCreateInfo csci{};
    csci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    csci.codeSize = cs_res.spirv.size() * sizeof(uint32_t);
    csci.pCode = cs_res.spirv.data();
    VkShaderModule cs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &csci, nullptr, &cs_mod) != VK_SUCCESS) {
        return nullptr;
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = cs_mod;
    cpci.stage.pName = "main";
    cpci.layout = compute_layout;

    ShaderArenaGuard arena;
    if (!arena) {
        ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
        return nullptr;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &cpci, nullptr, &pipe);
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, cs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        platform::Log("pipe_cache: vkCreateComputePipelines (RADV ACO) failed: %d", vr);
        return nullptr;
    }

    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = compute_layout;
    cp.sass_compile_us = cs_res.compile_us;
    cp.radv_aco_us = aco_us;
    cp.is_compute = true;
    cp.vs_spirv_bytes = cs_res.spirv.size() * 4;
    cp.pipeline_id = pid;
    entries_.push_back(std::move(cp));
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::PublishCompiledPipeline(CompiledPipeline&& cp, uint64_t vs_gpu_va,
                                                               uint64_t gs_gpu_va, uint64_t fs_gpu_va,
                                                               bool async_tag, bool* out_is_new,
                                                               uint64_t tcs_gpu_va, uint64_t tes_gpu_va) {
    if (out_is_new) *out_is_new = false;
    for (const auto& e : entries_) {
        if (e.key == cp.key && e.is_compute == cp.is_compute) {
            DestroyCompiledPipeline(cp);
            return &e;
        }
    }
    if (out_is_new) *out_is_new = true;
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    cp.pipeline_id = pid;
    cp.vs_gpu_va = vs_gpu_va;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.gs_gpu_va = gs_gpu_va;
    cp.fs_gpu_va = fs_gpu_va;
    if (cp.ptr_list_fill.valid) {
        has_ptr_list_fill_ = true;
        platform::Log("pipe_cache: IR pointer-list scatter-fill id=%u vs=0x%llx cb%u[0x%x] stride=%u words=%u [%u %u %u %u %u]",
                      pid, static_cast<unsigned long long>(vs_gpu_va),
                      cp.ptr_list_fill.cbuf_index, cp.ptr_list_fill.cbuf_offset,
                      cp.ptr_list_fill.stride, cp.ptr_list_fill.word_count,
                      cp.ptr_list_fill.words[0], cp.ptr_list_fill.words[1], cp.ptr_list_fill.words[2],
                      cp.ptr_list_fill.words[3], cp.ptr_list_fill.words[4]);
    }
    const bool has_vk_pipe = (cp.pipeline != VK_NULL_HANDLE);
    const double aco_us = cp.radv_aco_us;
    const bool is_mesh = cp.is_mesh_emul;
    const size_t vs_b = cp.vs_spirv_bytes;
    const size_t fs_b = cp.fs_spirv_bytes;
    const size_t bind_n = cp.bindings.size();
    const size_t dsize = cp.desc_set_size;
    const uint32_t blk_w = cp.mesh_block_words;
    const uint32_t max_p = cp.mesh_max_primitives;
    const uint32_t p_v = cp.mesh_prim_verts;
    if (!cp.is_compute && cp.has_wr_ssbo) {
        has_any_gfx_ssbo_write_.store(true, std::memory_order_release);
    }
    entries_.push_back(std::move(cp));
    if (has_vk_pipe) {
        if (is_mesh) {
            platform::Log("pipe_cache: RADV ACO MESH-EMUL%s PASS id=%u task=0x%llx mesh=0x%llx fs=0x%llx | blk=%uW prims=%u*%u bindings=%zu dsize=%zuB aco=%.2f ms",
                          async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(gs_gpu_va),
                          static_cast<unsigned long long>(vs_gpu_va),
                          static_cast<unsigned long long>(fs_gpu_va),
                          blk_w, max_p, p_v, bind_n, dsize, aco_us / 1000.0);
        } else if (pid <= 16u || gs_gpu_va != 0 || aco_us >= 5000.0) {
            if (gs_gpu_va != 0) {
                platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx gs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                              async_tag ? "(ASYNC)" : "", pid,
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(gs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              vs_b, fs_b, bind_n, dsize, aco_us / 1000.0);
            } else {
                platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                              async_tag ? "(ASYNC)" : "", pid,
                              static_cast<unsigned long long>(vs_gpu_va),
                              static_cast<unsigned long long>(fs_gpu_va),
                              vs_b, fs_b, bind_n, dsize, aco_us / 1000.0);
            }
        }
    }
    return &entries_.back();
}

uint64_t PipelineCache::ComputeSwitch2Key(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                          const Switch2GraphicsSpirvPair& pair,
                                          const uint32_t* vtx_attrib_regs,
                                          const uint32_t* vb_stride,
                                          uint32_t topology,
                                          uint32_t draw_flags,
                                          VkFormat color_fmt,
                                          uint32_t color_att_count,
                                          uint16_t vb_instanced_mask,
                                          uint32_t color_mask_packed,
                                          const VkFormat* color_fmts_in,
                                          const uint32_t* rt_blend,
                                          uint32_t stencil_state,
                                          VkFormat depth_fmt,
                                          uint64_t gs_gpu_va,
                                          uint64_t tcs_gpu_va,
                                          uint64_t tes_gpu_va,
                                          uint32_t tess_params,
                                          uint32_t patch_vertices) const {
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool has_tess = !pair.tcs_spirv.empty() && !pair.tes_spirv.empty() &&
                          (ctx_ != nullptr && ctx_->has_tessellation_shader);
    const bool has_gs = !pair.gs_spirv.empty();
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool dyn_topo = (dyn13 && !has_gs && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((rt_blend != nullptr || eds3_blend) ? (draw_flags & 0x80000400u)
                                                                                 : (draw_flags & 0xFFFFF408u))
                                          : (draw_flags & 0xFFFFFFFEu);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u);
    const uint32_t key_stencil = dyn13 ? (stencil_state & stencil_static_mask) : stencil_state;
    const uint32_t key_cmask = eds3_cmask ? 0u : color_mask_packed;
    auto topo_class_key = [](uint32_t t) -> uint32_t {
        if (t == 0u) return 0xFu;
        if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
        return 0u; // PATCH_LIST (14) without tessellation clamps to TRIANGLE_LIST (0)
    };
    const uint32_t eff_topo = has_tess ? 14u : ((topology == 14u) ? 4u : topology);
    const uint32_t key_topo = dyn_topo ? topo_class_key(eff_topo) : eff_topo;
    uint32_t used_streams = 0u;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf < 16u) used_streams |= (1u << buf);
        }
    }
    const uint16_t eff_inst_mask = dyn_vi ? 0u : static_cast<uint16_t>(vb_instanced_mask & used_streams);
    uint64_t key = (vs_gpu_va * 0x9e3779b97f4a7c15ull) ^ (fs_gpu_va * 0xbf58476d1ce4e5b9ull) ^
                   (static_cast<uint64_t>(key_topo) << 48) ^
                   (static_cast<uint64_t>(att_cnt) << 52) ^
                   (static_cast<uint64_t>(eff_color_fmt) << 56) ^
                   (static_cast<uint64_t>(eff_inst_mask) * 0x94d049bb133111ebull) ^
                   (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
                   (static_cast<uint64_t>(key_draw_flags) * 0x517cc1b727220a95ull) ^
                   (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull) ^ 0x52563200ull;
    if (pair.f2i_nan_indefinite) key ^= 0x5c8eb2a66c68abe3ull;
    if (pair.xfb_layout_hash != 0ull) {
        key ^= pair.xfb_layout_hash * 0x94d049bb133111ebull ^ (pair.xfb_raster_discard ? 0x58464252ull : 0x58464231ull);
    }
    if (has_tess) {
        const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
        const uint32_t eff_pv = std::clamp(patch_vertices, 1u, max_patch);
        key ^= (tcs_gpu_va * 0x94d049bb133111ebull) ^
               (tes_gpu_va * 0x2545f4914f6cdd1dull) ^
               (static_cast<uint64_t>(tess_params) << 20) ^
               (static_cast<uint64_t>(eff_pv) << 40) ^ 0x54455353ull;
    }
    if (gs_gpu_va != 0) {
        key ^= gs_gpu_va * 0x517cc1b727220a95ull;
    }
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        key ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    if (topology == 0u) {
        for (const uint32_t w : pair.vs_spirv) key = (key * 1315423911ull) ^ w;
    }
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        key = (key * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (rt_blend != nullptr && !eds3_blend) {
            key = (key * 1315423911ull) ^ static_cast<uint64_t>(rt_blend[ai]);
        }
    }
    if (dyn_vi) {
        key ^= gpu::tegra::PackVtxAttribTypeKey(vtx_attrib_regs) * 0x9e3779b97f4a7c15ull;
    } else if (vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        for (uint32_t s = 0; s < 16u; ++s) {
            if ((used_streams & (1u << s)) != 0u) {
                key ^= static_cast<uint64_t>(vb_stride[s]) * (0x100000001b3ull + s);
            }
        }
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg != 0 && ((reg >> 6) & 1u) == 0 && (reg & 0x1Fu) < 16u) {
                key ^= (static_cast<uint64_t>(reg) + a) * 0x9e3779b97f4a7c15ull;
            }
        }
    }
    return key;
}

bool PipelineCache::BuildSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                         const Switch2GraphicsSpirvPair& pair,
                                         const uint32_t* vtx_attrib_regs,
                                         const uint32_t* vb_stride,
                                         uint32_t topology,
                                         uint32_t draw_flags,
                                         VkFormat color_fmt,
                                         uint32_t color_att_count,
                                         uint16_t vb_instanced_mask,
                                         uint32_t color_mask_packed,
                                         const VkFormat* color_fmts_in,
                                         const uint32_t* rt_blend,
                                         uint32_t stencil_state,
                                         VkFormat depth_fmt,
                                         uint64_t gs_gpu_va,
                                         CompiledPipeline* out_cp,
                                         bool* out_transient_oom,
                                         uint64_t tcs_gpu_va,
                                         uint64_t tes_gpu_va,
                                         uint32_t tess_params,
                                         uint32_t patch_vertices) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp) return false;
    if (!ctx_ || !ctx_->device || !pair.ok || pair.vs_spirv.empty()) {
        return false;
    }
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool has_tcs = !pair.tcs_spirv.empty();
    const bool has_tes = !pair.tes_spirv.empty();
    if (has_tcs != has_tes || (has_tcs && !ctx_->has_tessellation_shader)) {
        platform::Log("pipe_cache: WARN rejected incomplete/unsupported tess pipeline (tcs=%d tes=%d feat=%d)",
                      has_tcs ? 1 : 0, has_tes ? 1 : 0, ctx_->has_tessellation_shader ? 1 : 0);
        return false;
    }
    const bool has_tess = has_tcs && has_tes && ctx_->has_tessellation_shader;
    const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
    if (has_tess && (pair.tcs_invocations == 0u || pair.tcs_invocations > max_patch)) {
        platform::Log("pipe_cache: WARN rejected tess pipeline tcs_invocations=%u max=%u (tcs=0x%llx tes=0x%llx)",
                      pair.tcs_invocations, max_patch,
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va));
        return false;
    }
    const bool has_gs = !pair.gs_spirv.empty();
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool dyn_topo = (dyn13 && !has_gs && !has_tess);
    const bool dyn_vi = (ctx_ != nullptr && ctx_->has_vertex_input_dynamic_state);
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices);
    const bool has_fs = !pair.fs_spirv.empty();
    auto spv_has_exec_model = [](const std::vector<uint32_t>& spv, uint32_t want_model) -> bool {
        if (spv.size() < 8u || spv[0] != 0x07230203u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 15u && wc >= 3u) return spv[i + 1u] == want_model; // OpEntryPoint
            if (op != 17u && op != 10u && op != 11u && op != 14u) break;
            i += wc;
        }
        return false;
    };
    if (!spv_has_exec_model(pair.vs_spirv, 0u) ||
        (has_tess && (!spv_has_exec_model(pair.tcs_spirv, 1u) || !spv_has_exec_model(pair.tes_spirv, 2u))) ||
        (has_gs && !spv_has_exec_model(pair.gs_spirv, 3u)) ||
        (has_fs && !spv_has_exec_model(pair.fs_spirv, 4u))) {
        platform::Log("pipe_cache: WARN rejected invalid SPIR-V entry model (vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx)",
                      static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va),
                      static_cast<unsigned long long>(gs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }

    const uint64_t t0 = platform::NowNs();
    const bool use_gpl = pair.split_descriptor_sets && !has_gs && !has_tess && !pair.xfb_raster_discard &&
                         pair.xfb_layout_hash == 0ull && ctx_->has_gpl_fast_link && dyn13 &&
                         dyn_vi && dyn_topo &&
                         (att_cnt == 0u || (ctx_->has_eds3_blend && ctx_->has_eds3_color_write_mask)) &&
                         ctx_->has_eds3_depth_clamp_enable && ctx_->has_eds3_alpha_to_coverage;
    if (use_gpl) {
        if (BuildSwitch2GplPipeline(key, vs_gpu_va, fs_gpu_va, pair, topology,
                                    att_cnt, att_fmts, eff_depth_fmt, out_cp, out_transient_oom)) {
            return true;
        }
        if (out_transient_oom && *out_transient_oom) return false;
    }

    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(pair.bindings.size());
    for (const auto& b : pair.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = ((b.stage_mask & 1u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_VERTEX_BIT) : 0u) |
                        ((b.stage_mask & 2u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_FRAGMENT_BIT) : 0u) |
                        ((b.stage_mask & 8u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_GEOMETRY_BIT) : 0u) |
                        ((b.stage_mask & 16u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT) : 0u) |
                        ((b.stage_mask & 32u) ? static_cast<VkShaderStageFlags>(VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT) : 0u);
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        vk_bindings.push_back(vb);
    }

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = static_cast<uint32_t>(vk_bindings.size());
    dslci.pBindings = vk_bindings.empty() ? nullptr : vk_bindings.data();
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &dsl) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{};
    pcr.stageFlags = VK_SHADER_STAGE_ALL_GRAPHICS;
    pcr.offset = 0;
    pcr.size = 48u;
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &pcr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) != VK_SUCCESS) {
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = pair.vs_spirv.size() * sizeof(uint32_t);
    vsci.pCode = pair.vs_spirv.data();
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS) {
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkShaderModule tcs_mod = VK_NULL_HANDLE;
    VkShaderModule tes_mod = VK_NULL_HANDLE;
    if (has_tess) {
        VkShaderModuleCreateInfo tcsci{};
        tcsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        tcsci.codeSize = pair.tcs_spirv.size() * sizeof(uint32_t);
        tcsci.pCode = pair.tcs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &tcsci, nullptr, &tcs_mod) != VK_SUCCESS) {
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
        VkShaderModuleCreateInfo tesci{};
        tesci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        tesci.codeSize = pair.tes_spirv.size() * sizeof(uint32_t);
        tesci.pCode = pair.tes_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &tesci, nullptr, &tes_mod) != VK_SUCCESS) {
            ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkShaderModule gs_mod = VK_NULL_HANDLE;
    if (has_gs) {
        VkShaderModuleCreateInfo gsci{};
        gsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        gsci.codeSize = pair.gs_spirv.size() * sizeof(uint32_t);
        gsci.pCode = pair.gs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &gsci, nullptr, &gs_mod) != VK_SUCCESS) {
            if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
            if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkShaderModule fs_mod = VK_NULL_HANDLE;
    if (has_fs) {
        VkShaderModuleCreateInfo fsci{};
        fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        fsci.codeSize = pair.fs_spirv.size() * sizeof(uint32_t);
        fsci.pCode = pair.fs_spirv.data();
        if (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
            if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
            if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
            if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
            ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
            ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
            ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
            return false;
        }
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
    fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    fs_sg32.requiredSubgroupSize = 32u;
    auto spv_uses_subgroup = [](const std::vector<uint32_t>& spv) -> bool {
        if (spv.size() < 6u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = spv[i + 1u];
                if (cap >= 61u && cap <= 69u) return true;
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
        return false;
    };

    VkPipelineShaderStageCreateInfo stages[5]{};
    uint32_t stage_cnt = 0;
    stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[stage_cnt].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[stage_cnt].module = vs_mod;
    stages[stage_cnt].pName = "main";
    ++stage_cnt;
    if (has_tess) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_TESSELLATION_CONTROL_BIT;
        stages[stage_cnt].module = tcs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_TESSELLATION_EVALUATION_BIT;
        stages[stage_cnt].module = tes_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }
    if (has_gs) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stages[stage_cnt].stage = VK_SHADER_STAGE_GEOMETRY_BIT;
        stages[stage_cnt].module = gs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }
    if (has_fs) {
        stages[stage_cnt].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
            spv_uses_subgroup(pair.fs_spirv)) {
            stages[stage_cnt].pNext = &fs_sg32;
        }
        stages[stage_cnt].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stages[stage_cnt].module = fs_mod;
        stages[stage_cnt].pName = "main";
        ++stage_cnt;
    }

    std::vector<VkVertexInputBindingDescription> v_bindings;
    std::vector<VkVertexInputAttributeDescription> v_attribs;
    if (!dyn_vi && vtx_attrib_regs != nullptr && vb_stride != nullptr) {
        uint32_t used_s = 0;
        for (uint32_t a = 0; a < 32u; ++a) {
            const uint32_t reg = vtx_attrib_regs[a];
            if (reg == 0 || ((reg >> 6) & 1u) != 0) continue;
            const uint32_t buf = reg & 0x1Fu;
            if (buf >= 16u) continue;
            const uint32_t offset = (reg >> 7) & 0x3FFFu;
            const uint32_t size = (reg >> 21) & 0x3Fu;
            const uint32_t type = (reg >> 27) & 7u;
            const VkFormat fmt = gpu::tegra::DecodeMaxwellVertexFormat(size, type);
            if (fmt == VK_FORMAT_UNDEFINED) continue;
            VkVertexInputAttributeDescription ad{};
            ad.location = a;
            ad.binding = buf;
            ad.format = fmt;
            ad.offset = offset;
            v_attribs.push_back(ad);
            used_s |= (1u << buf);
        }
        for (uint32_t s = 0; s < 16u; ++s) {
            if ((used_s & (1u << s)) != 0) {
                VkVertexInputBindingDescription bd{};
                bd.binding = s;
                bd.stride = vb_stride[s];
                bd.inputRate = ((vb_instanced_mask & (1u << s)) != 0)
                                   ? VK_VERTEX_INPUT_RATE_INSTANCE
                                   : VK_VERTEX_INPUT_RATE_VERTEX;
                v_bindings.push_back(bd);
            }
        }
    }

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    vi.vertexBindingDescriptionCount = static_cast<uint32_t>(v_bindings.size());
    vi.pVertexBindingDescriptions = v_bindings.empty() ? nullptr : v_bindings.data();
    vi.vertexAttributeDescriptionCount = static_cast<uint32_t>(v_attribs.size());
    vi.pVertexAttributeDescriptions = v_attribs.empty() ? nullptr : v_attribs.data();

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    if (has_tess) {
        ia.topology = VK_PRIMITIVE_TOPOLOGY_PATCH_LIST;
        ia.primitiveRestartEnable = VK_FALSE;
    } else {
        const VkPrimitiveTopology req_topo = (topology == 14u)
                                                 ? VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST
                                                 : gpu::tegra::DecodeMaxwellTopology(topology);
        const bool is_line_topo =
            (topology == 1u || topology == 3u || topology == 10u || topology == 11u);
        ia.topology = (!dyn_topo || topology == 0u || is_line_topo)
                          ? (dyn_topo && is_line_topo ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST : req_topo)
                          : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;
        ia.primitiveRestartEnable = (!dyn_topo && (ia.topology == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                                                   ia.topology == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP))
                                        ? VK_TRUE
                                        : VK_FALSE;
    }
    VkPipelineTessellationStateCreateInfo tess_ci{};
    tess_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_TESSELLATION_STATE_CREATE_INFO;
    tess_ci.patchControlPoints = std::clamp(patch_vertices, 1u, max_patch);
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend && att_cnt > 0u);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask && att_cnt > 0u);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const bool eds3_pmode = (ctx_ != nullptr && ctx_->has_eds3_polygon_mode);
    const bool eds3_logic = (ctx_ != nullptr && ctx_->has_eds3_logic_op_enable);
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.rasterizerDiscardEnable = (pair.xfb_raster_discard && !has_fs) ? VK_TRUE : VK_FALSE;
    rs.depthClampEnable = eds3_dclamp ? VK_FALSE : (((stencil_state >> 25) & 1u) ? VK_TRUE : VK_FALSE);
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = dyn13 ? static_cast<VkCullModeFlags>(VK_CULL_MODE_NONE)
                        : static_cast<VkCullModeFlags>((draw_flags >> 7) & 3u);
    rs.frontFace = dyn13 ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                         : (((draw_flags >> 9) & 1u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
    rs.depthBiasEnable = dyn13 ? VK_FALSE : (((draw_flags >> 11) & 1u) ? VK_TRUE : VK_FALSE);
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    ms.alphaToCoverageEnable = eds3_a2c
                                   ? VK_FALSE
                                   : ((((stencil_state >> 26) & 1u) && has_fs && (pair.frag_color_mask & 0x8u) != 0u)
                                          ? VK_TRUE : VK_FALSE);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (dyn13) {
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = VK_FALSE;
    } else {
        ds.depthTestEnable = ((draw_flags & 2u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = ((draw_flags & 4u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = static_cast<VkCompareOp>((draw_flags >> 4) & 7u);
        gpu::tegra::UnpackStencilState(stencil_state, ds);
    }
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = ((draw_flags & 8u) != 0) ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 12) & 0xFu);
    cba.dstColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 16) & 0xFu);
    cba.colorBlendOp = static_cast<VkBlendOp>((draw_flags >> 20) & 0x7u);
    cba.srcAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 23) & 0xFu);
    cba.dstAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 27) & 0xFu);
    cba.alphaBlendOp = cba.colorBlendOp;
    cba.colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                         VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    VkPipelineColorBlendAttachmentState cbas[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        if (eds3_blend) {
            cbas[ai].blendEnable = VK_FALSE;
            cbas[ai].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].colorBlendOp = VK_BLEND_OP_ADD;
            cbas[ai].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (rt_blend != nullptr) {
            gpu::tegra::UnpackRtBlend(rt_blend[ai], cbas[ai]);
        } else {
            cbas[ai] = cba;
        }
        if (gpu::tegra::IsIntegerVkFormat(att_fmts[ai])) {
            cbas[ai].blendEnable = VK_FALSE;
        }
        if (eds3_cmask) {
            cbas[ai].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        } else {
            const uint32_t guest_mask = (color_mask_packed >> (ai * 4u)) & 0xFu;
            const uint32_t shader_mask = (pair.frag_color_mask >> (ai * 4u)) & 0xFu;
            cbas[ai].colorWriteMask = static_cast<VkColorComponentFlags>(guest_mask & shader_mask);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;

    VkDynamicState dyn_states[32]{VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                  VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                  VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                                  VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                  VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    uint32_t dyn_cnt = 7u;
    if (dyn13) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_CULL_MODE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_FRONT_FACE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_OP;
    }
    if (dyn_topo) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE;
    }
    if (dyn_vi) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_VERTEX_INPUT_EXT;
    }
    if (eds3_blend) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    }
    if (eds3_cmask) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    }
    if (eds3_dclamp) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    }
    if (eds3_a2c) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    }
    if (eds3_pmode) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    }
    if (eds3_logic) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
    }
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = att_cnt;
    rend_ci.pColorAttachmentFormats = att_cnt > 0u ? att_fmts : nullptr;
    rend_ci.depthAttachmentFormat = eff_depth_fmt;
    rend_ci.stencilAttachmentFormat =
        (eff_depth_fmt == VK_FORMAT_D16_UNORM || eff_depth_fmt == VK_FORMAT_D32_SFLOAT)
            ? VK_FORMAT_UNDEFINED : eff_depth_fmt;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = stage_cnt;
    gpci.pStages = stages;
    gpci.pVertexInputState = dyn_vi ? nullptr : &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pTessellationState = has_tess ? &tess_ci : nullptr;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pl;

    ShaderArenaGuard arena;
    if (!arena) {
        if (out_transient_oom) *out_transient_oom = true;
        if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
        if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
        if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &pipe);
    arena.Finish();
    if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    if (gs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, gs_mod, nullptr);
    if (tes_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tes_mod, nullptr);
    if (tcs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, tcs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gfx_monolithic_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        platform::Log("pipe_cache: Switch2 RADV ACO failed: %d (vs=0x%llx gs=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(gs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = true;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.has_tess = has_tess;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.radv_aco_us = aco_us;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
    cp.pipeline_id = 0;
    cp.bindings = pair.bindings;
    cp.handle_programs = pair.handle_programs;
    cp.cbuf_need_mask[0] = pair.vs_cbuf_mask;
    cp.cbuf_need_mask[1] = pair.fs_cbuf_mask;
    cp.cbuf_need_mask[2] = pair.gs_cbuf_mask;
    cp.cbuf_need_mask[3] = pair.tcs_cbuf_mask;
    cp.cbuf_need_mask[4] = pair.tes_cbuf_mask;
    std::memcpy(cp.cbuf_need_sizes[0], pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[1], pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[2], pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[3], pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[4], pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
    cp.uses_render_area = pair.uses_render_area;
    cp.uses_rescaling = pair.uses_rescaling;
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = has_gs;
    cp.uses_vertex_id = false;
    {
        // Scan VS SPIR-V header decorations for BuiltIn VertexId(5), VertexIndex(42), or BaseVertex(4424).
        // When absent, per-draw vertex-buffer dead-prefix slicing via vertexOffset is 100% bit-exact.
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u /*OpFunction*/) break;
            if (op == 71u /*OpDecorate*/ && wc >= 4u && spv[i + 2u] == 11u /*BuiltIn*/) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) {
                    cp.uses_vertex_id = true;
                    break;
                }
            } else if (op == 72u /*OpMemberDecorate*/ && wc >= 5u && spv[i + 3u] == 11u /*BuiltIn*/) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) {
                    cp.uses_vertex_id = true;
                    break;
                }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written) {
            cp.has_ssbo_write = true;
            break;
        }
    }
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(pair.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, pair.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                                           const Switch2GraphicsSpirvPair& pair,
                                                           const uint32_t* vtx_attrib_regs,
                                                           const uint32_t* vb_stride,
                                                           uint32_t topology,
                                                           uint32_t draw_flags,
                                                           VkFormat color_fmt,
                                                           uint32_t color_att_count,
                                                           uint16_t vb_instanced_mask,
                                                           uint32_t color_mask_packed,
                                                           const VkFormat* color_fmts_in,
                                                           const uint32_t* rt_blend,
                                                           uint32_t stencil_state,
                                                           VkFormat depth_fmt,
                                                           uint64_t gs_gpu_va, bool* out_transient_oom,
                                                           uint64_t tcs_gpu_va, uint64_t tes_gpu_va,
                                                           uint32_t tess_params, uint32_t patch_vertices) {
    if (out_transient_oom) *out_transient_oom = false;
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2Pipeline(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride, topology,
                              draw_flags, color_fmt, color_att_count, vb_instanced_mask,
                              color_mask_packed, color_fmts_in, rt_blend, stencil_state,
                              depth_fmt, gs_gpu_va, &cp, out_transient_oom,
                              tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices)) {
        return nullptr;
    }
    return PublishCompiledPipeline(std::move(cp), vs_gpu_va, gs_gpu_va, fs_gpu_va, false, nullptr,
                                   tcs_gpu_va, tes_gpu_va);
}

bool PipelineCache::BuildSwitch2ComputePipeline(uint64_t cs_gpu_va,
                                                const Switch2SpirvOutput& cs_out,
                                                const uint32_t workgroup[3],
                                                CompiledPipeline* out_cp,
                                                bool* out_transient_oom) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp || !ctx_ || !ctx_->device || !cs_out.ok || cs_out.spirv.empty()) {
        return false;
    }
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    const uint64_t t0 = platform::NowNs();

    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(cs_out.bindings.size());
    for (const auto& b : cs_out.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        vk_bindings.push_back(vb);
    }

    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = static_cast<uint32_t>(vk_bindings.size());
    dslci.pBindings = vk_bindings.empty() ? nullptr : vk_bindings.data();
    VkResult vr = ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &dsl);
    if (vr != VK_SUCCESS) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        return false;
    }
    VkPushConstantRange cpcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, 48u};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = 1;
    plci.pPushConstantRanges = &cpcr;
    vr = ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl);
    if (vr != VK_SUCCESS) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo cs_sg32{};
    cs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    cs_sg32.requiredSubgroupSize = 32u;
    bool cs_uses_sg = false;
    bool cs_uses_coop = false;
    if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
        cs_out.spirv.size() >= 6u) {
        size_t i = 5u;
        while (i < cs_out.spirv.size()) {
            const uint32_t wc = cs_out.spirv[i] >> 16;
            const uint32_t op = cs_out.spirv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > cs_out.spirv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = cs_out.spirv[i + 1u];
                if (cap >= 61u && cap <= 69u) cs_uses_sg = true;
                else if (cap == 6022u) { cs_uses_sg = true; cs_uses_coop = true; }
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
    }

    VkComputePipelineCreateInfo cpci{};
    cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    cpci.stage.flags = (cs_uses_coop && ctx_->has_compute_full_subgroups)
                           ? static_cast<VkPipelineShaderStageCreateFlags>(
                                 VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT)
                           : 0u;
    cpci.stage.pNext = cs_uses_sg ? &cs_sg32 : nullptr;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.pName = "main";
    cpci.layout = pl;

    ShaderArenaGuard arena;
    if (!arena) {
        if (out_transient_oom) *out_transient_oom = true;
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        return false;
    }
    VkPipeline pipe = VK_NULL_HANDLE;
    auto create = [&](const std::vector<uint32_t>& code, VkPipelineCreateFlags flags) {
        VkShaderModuleCreateInfo smci{};
        smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        smci.codeSize = code.size() * sizeof(uint32_t);
        smci.pCode = code.data();
        VkResult result = ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &cpci.stage.module);
        if (result != VK_SUCCESS) return result;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT | flags;
        result = ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &cpci, nullptr, &pipe);
        ctx_->DestroyShaderModule(ctx_->device, cpci.stage.module, nullptr);
        return result;
    };
    // Preserve native hits from previous releases. Only rewrite large cold
    // modules, where thousands of empty blocks can dominate driver time.
    constexpr size_t kLargeComputeBytes = 256u << 10;
    const bool large = cs_out.spirv.size() * sizeof(uint32_t) >= kLargeComputeBytes;
    const bool probe = large && ctx_->has_pipeline_cache_control && vk_pipe_cache_;
    constexpr auto kProbe = VK_PIPELINE_CREATE_FAIL_ON_PIPELINE_COMPILE_REQUIRED_BIT;
    vr = probe ? create(cs_out.spirv, kProbe) : VK_PIPELINE_COMPILE_REQUIRED;
    if (vr == VK_PIPELINE_COMPILE_REQUIRED) {
        std::vector<uint32_t> folded;
        if (large) folded = FoldEmptySelections(cs_out.spirv);
        const auto& code = folded.empty() ? cs_out.spirv : folded;
        // RADV keys optimized and reduced-optimization pipelines separately.
        // Prefer either form of the optimized shader before requesting a fast build.
        const bool fast = probe && fast_compute_compile_;
        if (fast && !folded.empty()) vr = create(code, kProbe);
        if (vr == VK_PIPELINE_COMPILE_REQUIRED) {
            vr = create(code, fast ? VkPipelineCreateFlags{VK_PIPELINE_CREATE_DISABLE_OPTIMIZATION_BIT} : 0u);
        }
        if ((fast || !folded.empty()) && vr != VK_SUCCESS &&
            !TransientAllocationFailure(vr) && vr != VK_ERROR_DEVICE_LOST) {
            vr = create(cs_out.spirv, 0);
        }
    }
    arena.Finish();
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().cs_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;

    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        ctx_->DestroyPipelineLayout(ctx_->device, pl, nullptr);
        ctx_->DestroyDescriptorSetLayout(ctx_->device, dsl, nullptr);
        platform::Log("pipe_cache: Switch2 Compute RADV ACO failed: %d (cs=0x%llx)",
                      vr, static_cast<unsigned long long>(cs_gpu_va));
        return false;
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = true;
    cp.radv_aco_us = aco_us;
    cp.is_compute = true;
    cp.uses_hmma = cs_out.uses_hmma;
    cp.batch_transfer = cs_out.batch_transfer;
    cp.vs_spirv_bytes = cs_out.spirv.size() * 4;
    cp.bindings = cs_out.bindings;
    cp.handle_programs = cs_out.handle_programs;
    cp.uses_render_area = cs_out.uses_render_area;
    cp.uses_rescaling = cs_out.uses_rescaling;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(cs_out.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(cs_out.bindings.size());
    for (size_t bi = 0; bi < cs_out.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, cs_out.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (cs_out.bindings[bi].type != 0u && bi < 128u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2Compute(uint64_t cs_gpu_va,
                                                                  const Switch2SpirvOutput& cs_out,
                                                                  const uint32_t workgroup[3]) {
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    for (const auto& e : entries_) {
        if (e.key == key && e.is_compute) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2ComputePipeline(cs_gpu_va, cs_out, workgroup, &cp, nullptr)) {
        return nullptr;
    }
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    cp.pipeline_id = pid;
    cp.cs_gpu_va = cs_gpu_va;
    if (cp.batch_transfer.valid) {
        has_batch_transfer_ = true;
    }
    const double aco_us = cp.radv_aco_us;
    entries_.push_back(std::move(cp));
    platform::Log("pipe_cache: RADV ACO COMPUTE PASS id=%u cs=0x%llx wg=(%u,%u,%u) | cs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                  pid, static_cast<unsigned long long>(cs_gpu_va),
                  workgroup[0], workgroup[1], workgroup[2],
                  cs_out.spirv.size() * 4, cs_out.bindings.size(),
                  entries_.back().desc_set_size, aco_us / 1000.0);
    return &entries_.back();
}

const CompiledPipeline* PipelineCache::ReflectAndEnqueueSwitch2Compute(uint64_t cs_gpu_va,
                                                                       Switch2SpirvOutput&& cs_out,
                                                                       const uint32_t workgroup[3]) {
    if (!ctx_ || !ctx_->device || !cs_out.ok || cs_out.spirv.empty()) {
        return nullptr;
    }
    const uint64_t wg_key = static_cast<uint64_t>(workgroup[0]) |
                            (static_cast<uint64_t>(workgroup[1]) << 16) |
                            (static_cast<uint64_t>(workgroup[2]) << 32);
    uint64_t ssbo_sig = static_cast<uint64_t>(cs_out.bindings.size()) ^
                        (static_cast<uint64_t>(cs_out.spirv.size()) << 20);
    for (const uint64_t k : cs_out.mapped_ssbo_keys) {
        ssbo_sig ^= k + 0x9e3779b97f4a7c15ull + (ssbo_sig << 6) + (ssbo_sig >> 2);
    }
    uint64_t spv_h = 0xcbf29ce484222325ull;
    for (const uint32_t w : cs_out.spirv) {
        spv_h = (spv_h ^ w) * 0x100000001b3ull;
    }
    for (const auto& b : cs_out.bindings) {
        const uint64_t bw = static_cast<uint64_t>(b.binding) |
                            (static_cast<uint64_t>(b.type) << 16) |
                            (static_cast<uint64_t>(b.count) << 24) |
                            (static_cast<uint64_t>(b.cbuf_index) << 40) |
                            (static_cast<uint64_t>(b.cbuf_offset) << 48);
        spv_h = (spv_h ^ bw) * 0x100000001b3ull;
    }
    const uint64_t key = (spv_h * 0x9e3779b97f4a7c15ull) ^ (wg_key * 0xbf58476d1ce4e5b9ull) ^
                         (ssbo_sig * 0x94d049bb133111ebull) ^ 0x43533200ull;
    for (auto& e : entries_) {
        if (e.key == key && e.is_compute) {
            if (e.aco_deferred_hmma && e.pipeline == VK_NULL_HANDLE) {
                e.aco_deferred_hmma = false;
                PendingAcoJob job{};
                job.kind = PendingAcoKind::Compute;
                job.pipeline_id = e.pipeline_id;
                job.vs_gpu_va = cs_gpu_va;
                job.cs_out = std::move(cs_out);
                job.workgroup[0] = workgroup[0];
                job.workgroup[1] = workgroup[1];
                job.workgroup[2] = workgroup[2];
                pending_aco_.push_back(std::move(job));
            }
            return &e;
        }
    }
    const uint32_t pid = static_cast<uint32_t>(entries_.size() + 1);
    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline_id = pid;
    cp.cs_gpu_va = cs_gpu_va;
    cp.is_compute = true;
    cp.uses_hmma = cs_out.uses_hmma;
    cp.batch_transfer = cs_out.batch_transfer;
    cp.vs_spirv_bytes = cs_out.spirv.size() * 4;
    cp.bindings = cs_out.bindings;
    cp.handle_programs = cs_out.handle_programs;
    cp.uses_render_area = cs_out.uses_render_area;
    cp.uses_rescaling = cs_out.uses_rescaling;
    cp.resolve_binding_indices.reserve(cs_out.bindings.size());
    for (size_t bi = 0; bi < cs_out.bindings.size(); ++bi) {
        if (cs_out.bindings[bi].type != 0u && bi < 128u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    if (cp.batch_transfer.valid) {
        has_batch_transfer_ = true;
        const auto& bt = cp.batch_transfer;
        platform::Log("pipe_cache: IR batch copy/fill id=%u cs=0x%llx cb%u(+cb%u@%u) stride=%u dst=0x%x src=0x%x cnt=0x%x op=0x%x vec=%u fill=%u tail=0x%x",
                      pid, static_cast<unsigned long long>(cs_gpu_va),
                      bt.base_cbuf, bt.overflow_cbuf, bt.overflow_wg, bt.stride_bytes,
                      bt.dst_offset, bt.src_offset, bt.count_offset, bt.op_offset,
                      bt.vec_bit, bt.fill_bit, bt.tail_mask);
        entries_.push_back(std::move(cp));
        return &entries_.back();
    }
    entries_.push_back(std::move(cp));

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Compute;
    job.pipeline_id = pid;
    job.vs_gpu_va = cs_gpu_va;
    job.cs_out = std::move(cs_out);
    job.workgroup[0] = workgroup[0];
    job.workgroup[1] = workgroup[1];
    job.workgroup[2] = workgroup[2];
    pending_aco_.push_back(std::move(job));
    return &entries_.back();
}

uint64_t PipelineCache::ComputeSwitch2MeshKey(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                              uint64_t fs_gpu_va,
                                              uint32_t draw_flags,
                                              VkFormat color_fmt,
                                              uint32_t color_att_count,
                                              uint32_t color_mask_packed,
                                              const VkFormat* color_fmts_in,
                                              const uint32_t* rt_blend,
                                              uint32_t stencil_state,
                                              VkFormat depth_fmt, bool f2i_nan_indefinite) const {
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const uint32_t key_draw_flags = dyn13 ? ((rt_blend != nullptr || eds3_blend) ? (draw_flags & 0x00000400u)
                                                                                 : (draw_flags & 0x7FFFF408u))
                                          : (draw_flags & 0x7FFFFFFEu);
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u);
    const uint32_t key_stencil = dyn13 ? (stencil_state & stencil_static_mask) : stencil_state;
    const uint32_t key_cmask = eds3_cmask ? 0u : color_mask_packed;
    uint64_t key = (f2i_nan_indefinite ? 0x5c8eb2a66c68abe3ull : 0ull) ^
                   (task_gpu_va * 0x94d049bb133111ebull) ^ (mesh_gpu_va * 0x9e3779b97f4a7c15ull) ^
                   (fs_gpu_va * 0xbf58476d1ce4e5b9ull) ^
                   (static_cast<uint64_t>(att_cnt) << 52) ^
                   (static_cast<uint64_t>(eff_color_fmt) << 56) ^
                   (static_cast<uint64_t>(key_cmask) * 0x2545f4914f6cdd1dull) ^
                   (static_cast<uint64_t>(key_draw_flags) * 0x517cc1b727220a95ull) ^
                   (static_cast<uint64_t>(key_stencil) * 0x369dea0f31a53f85ull) ^ 0x4D455348ull;
    if (eff_depth_fmt != VK_FORMAT_D32_SFLOAT_S8_UINT) {
        key ^= (static_cast<uint64_t>(eff_depth_fmt) + 1ull) * 0x9e3779b97f4a7c15ull;
    }
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        key = (key * 1315423911ull) ^ static_cast<uint64_t>(att_fmts[ai]);
        if (rt_blend != nullptr && !eds3_blend) {
            key = (key * 1315423911ull) ^ static_cast<uint64_t>(rt_blend[ai]);
        }
    }
    return key;
}

bool PipelineCache::BuildSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                             uint64_t fs_gpu_va,
                                             const Switch2MeshSpirvBundle& bundle,
                                             uint32_t draw_flags,
                                             VkFormat color_fmt,
                                             uint32_t color_att_count,
                                             uint32_t color_mask_packed,
                                             const VkFormat* color_fmts_in,
                                             const uint32_t* rt_blend,
                                             uint32_t stencil_state,
                                             VkFormat depth_fmt,
                                             CompiledPipeline* out_cp,
                                             bool* out_transient_oom) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_cp) return false;
    const uint32_t att_cnt = (color_att_count <= 8u) ? color_att_count : 1u;
    const VkFormat eff_color_fmt = (color_fmt != VK_FORMAT_UNDEFINED) ? color_fmt : color_format_;
    const VkFormat eff_depth_fmt = depth_fmt;
    VkFormat att_fmts[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        att_fmts[ai] = (color_fmts_in != nullptr && color_fmts_in[ai] != VK_FORMAT_UNDEFINED)
                           ? color_fmts_in[ai] : eff_color_fmt;
    }
    const bool dyn13 = (ctx_ != nullptr && ctx_->has_vk13_dyn_state);
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite);
    if (!ctx_ || !ctx_->device || !bundle.ok) return false;

    const uint64_t t0 = platform::NowNs();

    const uint32_t aux_cnt = bundle.has_task ? 4u : 1u;
    std::vector<VkDescriptorSetLayoutBinding> vk_bindings;
    vk_bindings.reserve(bundle.bindings.size() + aux_cnt);
    for (const auto& b : bundle.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        vk_bindings.push_back(vb);
    }
    for (uint32_t a = 0; a < aux_cnt; ++a) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = bundle.output_binding + a;
        vb.descriptorCount = 1u;
        vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        vb.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT | VK_SHADER_STAGE_VERTEX_BIT;
        vk_bindings.push_back(vb);
    }

    const VkDescriptorSetLayout dsl = GetOrCreateCachedDsl(vk_bindings, 3u);
    if (dsl == VK_NULL_HANDLE) return false;
    const VkPipelineLayout pl =
        GetOrCreateSingleSetLayout(dsl, 48u, VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT);
    if (pl == VK_NULL_HANDLE) return false;

    const VkPipeline mesh_cs_pipe = GetOrCreateCachedMeshCompute(bundle.mesh_cs_spirv, pl, out_transient_oom);
    VkPipeline task_cs_pipe = VK_NULL_HANDLE;
    VkPipeline dist_cs_pipe = VK_NULL_HANDLE;
    VkPipelineLayout dist_pl = VK_NULL_HANDLE;
    VkDescriptorSetLayout dist_dsl = VK_NULL_HANDLE;
    if (mesh_cs_pipe != VK_NULL_HANDLE && bundle.has_task) {
        task_cs_pipe = GetOrCreateCachedMeshCompute(bundle.task_cs_spirv, pl, out_transient_oom);
        std::vector<VkDescriptorSetLayoutBinding> db(4u);
        for (uint32_t i = 0; i < 4u; ++i) {
            db[i].binding = i;
            db[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
            db[i].descriptorCount = 1u;
            db[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        }
        dist_dsl = GetOrCreateCachedDsl(db, 4u);
        if (dist_dsl != VK_NULL_HANDLE) {
            dist_pl = GetOrCreateSingleSetLayout(dist_dsl, 24u, VK_SHADER_STAGE_COMPUTE_BIT);
            if (dist_pl != VK_NULL_HANDLE) {
                dist_cs_pipe = GetOrCreateCachedMeshCompute(bundle.dist_cs_spirv, dist_pl, out_transient_oom);
            }
        }
    }

    auto cleanup_fail = [&]() -> bool {
        // Cached DSLs, PipelineLayouts, and Mesh/Task/Dist compute sub-pipelines are owned by
        // PipelineCache's shared tables and destroyed cleanly in DestroyGplCaches().
        return false;
    };
    if (mesh_cs_pipe == VK_NULL_HANDLE || (bundle.has_task && (task_cs_pipe == VK_NULL_HANDLE || dist_cs_pipe == VK_NULL_HANDLE))) {
        platform::Log("pipe_cache: Switch2 Mesh compute ACO failed mesh=0x%llx task=0x%llx",
                      static_cast<unsigned long long>(mesh_gpu_va), static_cast<unsigned long long>(task_gpu_va));
        return cleanup_fail();
    }

    VkShaderModule vs_mod = VK_NULL_HANDLE, fs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  bundle.emul_vs_spirv.size() * sizeof(uint32_t), bundle.emul_vs_spirv.data()};
    VkShaderModuleCreateInfo fsci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                  bundle.fs_spirv.size() * sizeof(uint32_t), bundle.fs_spirv.data()};
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) != VK_SUCCESS ||
        ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) != VK_SUCCESS) {
        if (vs_mod) ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        if (fs_mod) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        return cleanup_fail();
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
    fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    fs_sg32.requiredSubgroupSize = 32u;
    bool fs_use_sg32 = false;
    if (ctx_->has_subgroup_size_control && (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
        bundle.fs_spirv.size() >= 6u) {
        size_t i = 5u;
        while (i < bundle.fs_spirv.size()) {
            const uint32_t wc = bundle.fs_spirv[i] >> 16;
            const uint32_t op = bundle.fs_spirv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > bundle.fs_spirv.size()) break;
            if (op == 17u && wc >= 2u) {
                const uint32_t cap = bundle.fs_spirv[i + 1u];
                if (cap >= 61u && cap <= 69u) { fs_use_sg32 = true; break; }
            } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
                break;
            }
            i += wc;
        }
    }

    VkPipelineShaderStageCreateInfo stages[2]{};
    stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
    stages[0].module = vs_mod;
    stages[0].pName = "main";
    stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stages[1].pNext = fs_use_sg32 ? &fs_sg32 : nullptr;
    stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
    stages[1].module = fs_mod;
    stages[1].pName = "main";

    VkPipelineVertexInputStateCreateInfo vi{};
    vi.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = (bundle.topology == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                                          : ((bundle.topology == 1u) ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                                                     : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
    VkPipelineViewportStateCreateInfo vp{};
    vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
    vp.viewportCount = 1;
    vp.scissorCount = 1;
    const bool eds3_blend = (ctx_ != nullptr && ctx_->has_eds3_blend && att_cnt > 0u);
    const bool eds3_cmask = (ctx_ != nullptr && ctx_->has_eds3_color_write_mask && att_cnt > 0u);
    const bool eds3_dclamp = (ctx_ != nullptr && ctx_->has_eds3_depth_clamp_enable);
    const bool eds3_a2c = (ctx_ != nullptr && ctx_->has_eds3_alpha_to_coverage);
    const bool eds3_pmode = (ctx_ != nullptr && ctx_->has_eds3_polygon_mode);
    const bool eds3_logic = (ctx_ != nullptr && ctx_->has_eds3_logic_op_enable);
    VkPipelineRasterizationStateCreateInfo rs{};
    rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
    rs.depthClampEnable = eds3_dclamp ? VK_FALSE : (((stencil_state >> 25) & 1u) ? VK_TRUE : VK_FALSE);
    rs.polygonMode = VK_POLYGON_MODE_FILL;
    rs.cullMode = dyn13 ? static_cast<VkCullModeFlags>(VK_CULL_MODE_NONE)
                        : static_cast<VkCullModeFlags>((draw_flags >> 7) & 3u);
    rs.frontFace = dyn13 ? VK_FRONT_FACE_COUNTER_CLOCKWISE
                         : (((draw_flags >> 9) & 1u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
    rs.depthBiasEnable = dyn13 ? VK_FALSE : (((draw_flags >> 11) & 1u) ? VK_TRUE : VK_FALSE);
    rs.lineWidth = 1.0f;
    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    ms.alphaToCoverageEnable = eds3_a2c
                                   ? VK_FALSE
                                   : ((((stencil_state >> 26) & 1u) && (bundle.frag_color_mask & 0x8u) != 0u)
                                          ? VK_TRUE : VK_FALSE);
    VkPipelineDepthStencilStateCreateInfo ds{};
    ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
    if (dyn13) {
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = VK_FALSE;
    } else {
        ds.depthTestEnable = ((draw_flags & 2u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthWriteEnable = ((draw_flags & 4u) != 0) ? VK_TRUE : VK_FALSE;
        ds.depthCompareOp = static_cast<VkCompareOp>((draw_flags >> 4) & 7u);
        gpu::tegra::UnpackStencilState(stencil_state, ds);
    }
    VkPipelineColorBlendAttachmentState cba{};
    cba.blendEnable = ((draw_flags & 8u) != 0) ? VK_TRUE : VK_FALSE;
    cba.srcColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 12) & 0xFu);
    cba.dstColorBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 16) & 0xFu);
    cba.colorBlendOp = static_cast<VkBlendOp>((draw_flags >> 20) & 0x7u);
    cba.srcAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 23) & 0xFu);
    cba.dstAlphaBlendFactor = static_cast<VkBlendFactor>((draw_flags >> 27) & 0xFu);
    cba.alphaBlendOp = cba.colorBlendOp;
    VkPipelineColorBlendAttachmentState cbas[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        if (eds3_blend) {
            cbas[ai].blendEnable = VK_FALSE;
            cbas[ai].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].colorBlendOp = VK_BLEND_OP_ADD;
            cbas[ai].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
            cbas[ai].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
            cbas[ai].alphaBlendOp = VK_BLEND_OP_ADD;
        } else if (rt_blend != nullptr) {
            gpu::tegra::UnpackRtBlend(rt_blend[ai], cbas[ai]);
        } else {
            cbas[ai] = cba;
        }
        if (gpu::tegra::IsIntegerVkFormat(att_fmts[ai])) {
            cbas[ai].blendEnable = VK_FALSE;
        }
        if (eds3_cmask) {
            cbas[ai].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                      VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
        } else {
            const uint32_t gmask = (color_mask_packed >> (ai * 4u)) & 0xFu;
            const uint32_t smask = (bundle.frag_color_mask >> (ai * 4u)) & 0xFu;
            cbas[ai].colorWriteMask = static_cast<VkColorComponentFlags>(gmask & smask);
        }
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;
    VkDynamicState dyn_states[32] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR,
                                     VK_DYNAMIC_STATE_BLEND_CONSTANTS, VK_DYNAMIC_STATE_DEPTH_BIAS,
                                     VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
                                     VK_DYNAMIC_STATE_STENCIL_REFERENCE};
    uint32_t dyn_cnt = 7u;
    if (dyn13) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_CULL_MODE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_FRONT_FACE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_COMPARE_OP;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_STENCIL_OP;
    }
    if (eds3_blend) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
    }
    if (eds3_cmask) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    if (eds3_dclamp) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT;
    if (eds3_a2c) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    if (eds3_pmode) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
    if (eds3_logic) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;
    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = att_cnt;
    rend_ci.pColorAttachmentFormats = att_cnt > 0u ? att_fmts : nullptr;
    rend_ci.depthAttachmentFormat = eff_depth_fmt;
    rend_ci.stencilAttachmentFormat =
        (eff_depth_fmt == VK_FORMAT_D16_UNORM || eff_depth_fmt == VK_FORMAT_D32_SFLOAT)
            ? VK_FORMAT_UNDEFINED : eff_depth_fmt;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &rend_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.stageCount = 2;
    gpci.pStages = stages;
    gpci.pVertexInputState = &vi;
    gpci.pInputAssemblyState = &ia;
    gpci.pViewportState = &vp;
    gpci.pRasterizationState = &rs;
    gpci.pMultisampleState = &ms;
    gpci.pDepthStencilState = &ds;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = pl;

    ShaderArenaGuard arena;
    if (!arena) {
        if (out_transient_oom) *out_transient_oom = true;
        ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
        return cleanup_fail();
    }
    VkPipeline gfx_pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &gfx_pipe);
    arena.Finish();
    ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    GlobalPsoTelemetry().mesh_aco_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().mesh_aco_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    const double aco_us = static_cast<double>(elapsed_ns) / 1000.0;
    if (vr != VK_SUCCESS || gfx_pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        platform::Log("pipe_cache: Switch2 Mesh GFX ACO failed: %d (mesh=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(mesh_gpu_va), static_cast<unsigned long long>(fs_gpu_va));
        return cleanup_fail();
    }

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = gfx_pipe;
    cp.layout = pl;
    cp.desc_layout = dsl;
    cp.owns_layouts = false;
    cp.owns_mesh_cs_pipes = false;
    cp.frag_color_mask = bundle.frag_color_mask;
    cp.has_fs = true;
    cp.radv_aco_us = aco_us;
    cp.pipeline_id = 0;
    cp.bindings = bundle.bindings;
    cp.handle_programs = bundle.handle_programs;
    bundle.ResolveConstantRanges(cp.cbuf_need_mask, cp.cbuf_need_sizes);
    cp.uses_render_area = bundle.uses_render_area;
    cp.uses_rescaling = bundle.uses_rescaling;
    for (const auto& b : bundle.bindings) {
        if (b.is_written) { cp.has_ssbo_write = true; break; }
    }
    cp.is_mesh_emul = true;
    cp.mesh_has_task = bundle.has_task;
    cp.mesh_cs_pipeline = mesh_cs_pipe;
    cp.task_cs_pipeline = task_cs_pipe;
    cp.dist_cs_pipeline = dist_cs_pipe;
    cp.dist_layout = dist_pl;
    cp.dist_desc_layout = dist_dsl;
    cp.mesh_block_words = bundle.block_words;
    cp.mesh_max_primitives = bundle.max_primitives;
    cp.mesh_prim_verts = bundle.primitive_vertices;
    cp.mesh_payload_stride = bundle.payload_stride;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dsl, &cp.desc_set_size);
    cp.binding_offsets.resize(bundle.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(bundle.bindings.size());
    for (size_t bi = 0; bi < bundle.bindings.size(); ++bi) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, bundle.bindings[bi].binding,
                                                     &cp.binding_offsets[bi]);
        if (bi < 128u && bundle.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    for (uint32_t a = 0; a < aux_cnt; ++a) {
        ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dsl, bundle.output_binding + a,
                                                     &cp.mesh_aux_offsets[a]);
    }
    if (bundle.has_task && dist_dsl != VK_NULL_HANDLE) {
        ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, dist_dsl, &cp.dist_desc_set_size);
        for (uint32_t i = 0; i < 4u; ++i) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, dist_dsl, i, &cp.dist_binding_offsets[i]);
        }
    }
    *out_cp = std::move(cp);
    return true;
}

const CompiledPipeline* PipelineCache::GetOrCompileSwitch2Mesh(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                                               uint64_t fs_gpu_va,
                                                               const Switch2MeshSpirvBundle& bundle,
                                                               uint32_t draw_flags,
                                                               VkFormat color_fmt,
                                                               uint32_t color_att_count,
                                                               uint32_t color_mask_packed,
                                                               const VkFormat* color_fmts_in,
                                                               const uint32_t* rt_blend,
                                                               uint32_t stencil_state,
                                                               VkFormat depth_fmt, bool* out_transient_oom) {
    if (out_transient_oom) *out_transient_oom = false;
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite);
    for (const auto& e : entries_) {
        if (e.key == key) return &e;
    }
    CompiledPipeline cp{};
    if (!BuildSwitch2MeshPipeline(task_gpu_va, mesh_gpu_va, fs_gpu_va, bundle, draw_flags,
                                  color_fmt, color_att_count, color_mask_packed, color_fmts_in,
                                  rt_blend, stencil_state, depth_fmt, &cp, out_transient_oom)) {
        return nullptr;
    }
    return PublishCompiledPipeline(std::move(cp), mesh_gpu_va, task_gpu_va, fs_gpu_va, false);
}

bool PipelineCache::ReflectSwitch2Pipeline(uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                           Switch2GraphicsSpirvPair&& pair,
                                           const uint32_t* vtx_attrib_regs,
                                           const uint32_t* vb_stride,
                                           uint32_t topology,
                                           uint32_t draw_flags,
                                           VkFormat color_fmt,
                                           uint32_t color_att_count,
                                           uint16_t vb_instanced_mask,
                                           uint32_t color_mask_packed,
                                           const VkFormat* color_fmts_in,
                                           const uint32_t* rt_blend,
                                           uint32_t stencil_state,
                                           VkFormat depth_fmt,
                                           uint64_t gs_gpu_va,
                                           bool async_tag,
                                           CompiledPipeline* out_cp,
                                           PendingAcoJob* out_job,
                                           uint64_t tcs_gpu_va,
                                           uint64_t tes_gpu_va,
                                           uint32_t tess_params,
                                           uint32_t patch_vertices) const {
    if (!out_cp || !out_job || !ctx_ || !ctx_->device || !pair.ok || pair.vs_spirv.empty()) {
        return false;
    }
    const bool has_tcs = !pair.tcs_spirv.empty();
    const bool has_tes = !pair.tes_spirv.empty();
    if (has_tcs != has_tes || (has_tcs && !ctx_->has_tessellation_shader)) {
        platform::Log("pipe_cache: WARN rejected incomplete/unsupported tess pipeline (tcs=%d tes=%d feat=%d)",
                      has_tcs ? 1 : 0, has_tes ? 1 : 0, ctx_->has_tessellation_shader ? 1 : 0);
        return false;
    }
    const bool has_tess = has_tcs && has_tes && ctx_->has_tessellation_shader;
    const uint32_t max_patch = (ctx_->max_tessellation_patch_size > 0u) ? ctx_->max_tessellation_patch_size : 32u;
    if (has_tess && (pair.tcs_invocations == 0u || pair.tcs_invocations > max_patch)) {
        platform::Log("pipe_cache: WARN rejected tess pipeline tcs_invocations=%u max=%u (tcs=0x%llx tes=0x%llx)",
                      pair.tcs_invocations, max_patch,
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va));
        return false;
    }
    const bool has_gs = !pair.gs_spirv.empty();
    const bool has_fs = !pair.fs_spirv.empty();
    auto spv_has_exec_model = [](const std::vector<uint32_t>& spv, uint32_t want_model) -> bool {
        if (spv.size() < 8u || spv[0] != 0x07230203u) return false;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 15u && wc >= 3u) return spv[i + 1u] == want_model;
            if (op != 17u && op != 10u && op != 11u && op != 14u) break;
            i += wc;
        }
        return false;
    };
    if (!spv_has_exec_model(pair.vs_spirv, 0u) ||
        (has_tess && (!spv_has_exec_model(pair.tcs_spirv, 1u) || !spv_has_exec_model(pair.tes_spirv, 2u))) ||
        (has_gs && !spv_has_exec_model(pair.gs_spirv, 3u)) ||
        (has_fs && !spv_has_exec_model(pair.fs_spirv, 4u))) {
        platform::Log("pipe_cache: WARN rejected invalid SPIR-V entry model (vs=0x%llx tcs=0x%llx tes=0x%llx gs=0x%llx fs=0x%llx)",
                      static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(tcs_gpu_va),
                      static_cast<unsigned long long>(tes_gpu_va),
                      static_cast<unsigned long long>(gs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }
    const uint64_t key = ComputeSwitch2Key(vs_gpu_va, fs_gpu_va, pair, vtx_attrib_regs, vb_stride,
                                           topology, draw_flags, color_fmt, color_att_count,
                                           vb_instanced_mask, color_mask_packed, color_fmts_in,
                                           rt_blend, stencil_state, depth_fmt, gs_gpu_va,
                                           tcs_gpu_va, tes_gpu_va, tess_params, patch_vertices);

    CompiledPipeline cp{};
    cp.key = key;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.has_tess = has_tess;
    cp.tcs_gpu_va = tcs_gpu_va;
    cp.tes_gpu_va = tes_gpu_va;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
    cp.bindings = pair.bindings;
    cp.handle_programs = pair.handle_programs;
    cp.cbuf_need_mask[0] = pair.vs_cbuf_mask;
    cp.cbuf_need_mask[1] = pair.fs_cbuf_mask;
    cp.cbuf_need_mask[2] = pair.gs_cbuf_mask;
    cp.cbuf_need_mask[3] = pair.tcs_cbuf_mask;
    cp.cbuf_need_mask[4] = pair.tes_cbuf_mask;
    std::memcpy(cp.cbuf_need_sizes[0], pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[1], pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[2], pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[3], pair.tcs_cbuf_sizes, sizeof(pair.tcs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[4], pair.tes_cbuf_sizes, sizeof(pair.tes_cbuf_sizes));
    cp.uses_render_area = pair.uses_render_area;
    cp.uses_rescaling = pair.uses_rescaling;
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = has_gs;
    cp.uses_vertex_id = false;
    {
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u) break;
            if (op == 71u && wc >= 4u && spv[i + 2u] == 11u) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            } else if (op == 72u && wc >= 5u && spv[i + 3u] == 11u) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written) { cp.has_ssbo_write = true; break; }
    }
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Graphics;
    job.vs_gpu_va = vs_gpu_va;
    job.tcs_gpu_va = tcs_gpu_va;
    job.tes_gpu_va = tes_gpu_va;
    job.gs_gpu_va = gs_gpu_va;
    job.fs_gpu_va = fs_gpu_va;
    job.tess_params = tess_params;
    job.patch_vertices = patch_vertices;
    job.async_tag = async_tag;
    job.gfx_pair = std::move(pair);
    if (vtx_attrib_regs != nullptr) {
        job.has_vtx_attribs = true;
        std::memcpy(job.vtx_attrib_regs, vtx_attrib_regs, sizeof(job.vtx_attrib_regs));
    }
    if (vb_stride != nullptr) {
        job.has_vb_stride = true;
        std::memcpy(job.vb_stride, vb_stride, sizeof(job.vb_stride));
    }
    job.topology = topology;
    job.draw_flags = draw_flags;
    job.color_fmt = color_fmt;
    job.color_att_count = color_att_count;
    job.vb_instanced_mask = vb_instanced_mask;
    job.color_mask_packed = color_mask_packed;
    if (color_fmts_in != nullptr) {
        job.has_color_fmts = true;
        const uint32_t cnt = (color_att_count <= 8u) ? color_att_count : 8u;
        for (uint32_t ai = 0; ai < cnt; ++ai) job.color_fmts[ai] = color_fmts_in[ai];
    }
    if (rt_blend != nullptr) {
        job.has_rt_blend = true;
        std::memcpy(job.rt_blend, rt_blend, sizeof(job.rt_blend));
    }
    job.stencil_state = stencil_state;
    job.depth_fmt = depth_fmt;

    *out_cp = std::move(cp);
    *out_job = std::move(job);
    return true;
}

bool PipelineCache::ReflectSwitch2MeshPipeline(uint64_t task_gpu_va, uint64_t mesh_gpu_va,
                                               uint64_t fs_gpu_va,
                                               Switch2MeshSpirvBundle&& bundle,
                                               uint32_t draw_flags,
                                               VkFormat color_fmt,
                                               uint32_t color_att_count,
                                               uint32_t color_mask_packed,
                                               const VkFormat* color_fmts_in,
                                               const uint32_t* rt_blend,
                                               uint32_t stencil_state,
                                               VkFormat depth_fmt,
                                               bool async_tag,
                                               CompiledPipeline* out_cp,
                                               PendingAcoJob* out_job) const {
    if (!out_cp || !out_job || !ctx_ || !ctx_->device || !bundle.ok) return false;
    const uint64_t key = ComputeSwitch2MeshKey(task_gpu_va, mesh_gpu_va, fs_gpu_va, draw_flags,
                                               color_fmt, color_att_count, color_mask_packed,
                                               color_fmts_in, rt_blend, stencil_state, depth_fmt,
                                               bundle.f2i_nan_indefinite);
    CompiledPipeline cp{};
    cp.key = key;
    cp.frag_color_mask = bundle.frag_color_mask;
    cp.has_fs = true;
    cp.bindings = bundle.bindings;
    cp.handle_programs = bundle.handle_programs;
    bundle.ResolveConstantRanges(cp.cbuf_need_mask, cp.cbuf_need_sizes);
    cp.uses_render_area = bundle.uses_render_area;
    cp.uses_rescaling = bundle.uses_rescaling;
    for (const auto& b : bundle.bindings) {
        if (b.is_written) { cp.has_ssbo_write = true; break; }
    }
    cp.is_mesh_emul = true;
    cp.mesh_has_task = bundle.has_task;
    cp.mesh_block_words = bundle.block_words;
    cp.mesh_max_primitives = bundle.max_primitives;
    cp.mesh_prim_verts = bundle.primitive_vertices;
    cp.mesh_payload_stride = bundle.payload_stride;
    cp.resolve_binding_indices.reserve(bundle.bindings.size());
    for (size_t bi = 0; bi < bundle.bindings.size(); ++bi) {
        if (bi < 128u && bundle.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);

    PendingAcoJob job{};
    job.kind = PendingAcoKind::Mesh;
    job.vs_gpu_va = mesh_gpu_va;
    job.gs_gpu_va = task_gpu_va;
    job.fs_gpu_va = fs_gpu_va;
    job.async_tag = async_tag;
    job.mesh_bundle = std::move(bundle);
    job.draw_flags = draw_flags;
    job.color_fmt = color_fmt;
    job.color_att_count = color_att_count;
    job.color_mask_packed = color_mask_packed;
    if (color_fmts_in != nullptr) {
        job.has_color_fmts = true;
        const uint32_t cnt = (color_att_count <= 8u) ? color_att_count : 8u;
        for (uint32_t ai = 0; ai < cnt; ++ai) job.color_fmts[ai] = color_fmts_in[ai];
    }
    if (rt_blend != nullptr) {
        job.has_rt_blend = true;
        std::memcpy(job.rt_blend, rt_blend, sizeof(job.rt_blend));
    }
    job.stencil_state = stencil_state;
    job.depth_fmt = depth_fmt;

    *out_cp = std::move(cp);
    *out_job = std::move(job);
    return true;
}

bool PipelineCache::CompilePendingAco(const PendingAcoJob& job, CompiledPipeline* out_vk,
                                      bool* out_transient_oom) const {
    if (out_transient_oom) *out_transient_oom = false;
    if (!out_vk) return false;
    if (job.kind == PendingAcoKind::Graphics) {
        return BuildSwitch2Pipeline(
            job.vs_gpu_va, job.fs_gpu_va, job.gfx_pair,
            job.has_vtx_attribs ? job.vtx_attrib_regs : nullptr,
            job.has_vb_stride ? job.vb_stride : nullptr,
            job.topology, job.draw_flags, job.color_fmt, job.color_att_count,
            job.vb_instanced_mask, job.color_mask_packed,
            job.has_color_fmts ? job.color_fmts : nullptr,
            job.has_rt_blend ? job.rt_blend : nullptr,
            job.stencil_state, job.depth_fmt, job.gs_gpu_va, out_vk, out_transient_oom,
            job.tcs_gpu_va, job.tes_gpu_va, job.tess_params, job.patch_vertices);
    }
    if (job.kind == PendingAcoKind::Mesh) {
        return BuildSwitch2MeshPipeline(
            job.gs_gpu_va, job.vs_gpu_va, job.fs_gpu_va, job.mesh_bundle,
            job.draw_flags, job.color_fmt, job.color_att_count, job.color_mask_packed,
            job.has_color_fmts ? job.color_fmts : nullptr,
            job.has_rt_blend ? job.rt_blend : nullptr,
            job.stencil_state, job.depth_fmt, out_vk, out_transient_oom);
    }
    return BuildSwitch2ComputePipeline(job.vs_gpu_va, job.cs_out, job.workgroup, out_vk, out_transient_oom);
}

bool PipelineCache::CancelPendingAcoForPipeline(uint32_t pipeline_id) {
    if (pipeline_id == 0u || pipeline_id > entries_.size()) return false;
    auto& dst = entries_[pipeline_id - 1u];
    if (!dst.is_compute || dst.pipeline != VK_NULL_HANDLE) return false;
    const size_t before = pending_aco_.size();
    pending_aco_.erase(
        std::remove_if(pending_aco_.begin(), pending_aco_.end(),
                       [pipeline_id](const PendingAcoJob& j) {
                           return j.kind == PendingAcoKind::Compute && j.pipeline_id == pipeline_id;
                       }),
        pending_aco_.end());
    if (pending_aco_.size() == before) return false;
    dst.aco_deferred_hmma = true;
    return true;
}

void PipelineCache::CommitPendingAco(PendingAcoJob&& job, CompiledPipeline&& built,
                                     bool ok, bool transient_oom) {
    if (!ok) {
        DestroyCompiledPipeline(built);
        if (transient_oom && job.pipeline_id > 0u && job.pipeline_id <= entries_.size()) {
            pending_aco_.push_back(std::move(job));
        }
        return;
    }
    if (job.pipeline_id == 0u || job.pipeline_id > entries_.size()) {
        DestroyCompiledPipeline(built);
        return;
    }
    auto& dst = entries_[job.pipeline_id - 1u];
    if (dst.pipeline != VK_NULL_HANDLE) {
        DestroyCompiledPipeline(built);
        return;
    }
    dst.aco_deferred_hmma = false;
    dst.pipeline = built.pipeline;
    dst.layout = built.layout;
    dst.desc_layout = built.desc_layout;
    dst.desc_layout_fs = built.desc_layout_fs;
    dst.owns_layouts = built.owns_layouts;
    dst.owns_mesh_cs_pipes = built.owns_mesh_cs_pipes;
    dst.uses_split_sets = built.uses_split_sets;
    dst.desc_set_size_vs = built.desc_set_size_vs;
    dst.desc_set_size_fs = built.desc_set_size_fs;
    dst.radv_aco_us = built.radv_aco_us;
    dst.desc_set_size = built.desc_set_size;
    dst.binding_offsets = std::move(built.binding_offsets);
    dst.mesh_cs_pipeline = built.mesh_cs_pipeline;
    dst.task_cs_pipeline = built.task_cs_pipeline;
    dst.dist_cs_pipeline = built.dist_cs_pipeline;
    dst.dist_layout = built.dist_layout;
    dst.dist_desc_layout = built.dist_desc_layout;
    std::memcpy(dst.mesh_aux_offsets, built.mesh_aux_offsets, sizeof(dst.mesh_aux_offsets));
    std::memcpy(dst.dist_binding_offsets, built.dist_binding_offsets, sizeof(dst.dist_binding_offsets));
    dst.dist_desc_set_size = built.dist_desc_set_size;

    const uint32_t pid = job.pipeline_id;
    const double aco_us = dst.radv_aco_us;
    if (job.kind == PendingAcoKind::Compute) {
        platform::Log("pipe_cache: RADV ACO COMPUTE PASS id=%u cs=0x%llx wg=(%u,%u,%u) | cs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                      pid, static_cast<unsigned long long>(job.vs_gpu_va),
                      job.workgroup[0], job.workgroup[1], job.workgroup[2],
                      dst.vs_spirv_bytes, dst.bindings.size(), dst.desc_set_size, aco_us / 1000.0);
    } else if (job.kind == PendingAcoKind::Mesh) {
        platform::Log("pipe_cache: RADV ACO MESH-EMUL%s PASS id=%u task=0x%llx mesh=0x%llx fs=0x%llx | blk=%uW prims=%u*%u bindings=%zu dsize=%zuB aco=%.2f ms",
                      job.async_tag ? "(ASYNC)" : "", pid,
                      static_cast<unsigned long long>(job.gs_gpu_va),
                      static_cast<unsigned long long>(job.vs_gpu_va),
                      static_cast<unsigned long long>(job.fs_gpu_va),
                      dst.mesh_block_words, dst.mesh_max_primitives, dst.mesh_prim_verts,
                      dst.bindings.size(), dst.desc_set_size, aco_us / 1000.0);
    } else if (pid <= 16u || job.gs_gpu_va != 0 || aco_us >= 5000.0) {
        if (job.gs_gpu_va != 0) {
            platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx gs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                          job.async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(job.vs_gpu_va),
                          static_cast<unsigned long long>(job.gs_gpu_va),
                          static_cast<unsigned long long>(job.fs_gpu_va),
                          dst.vs_spirv_bytes, dst.fs_spirv_bytes, dst.bindings.size(), dst.desc_set_size,
                          aco_us / 1000.0);
        } else {
            platform::Log("pipe_cache: RADV ACO%s PASS id=%u vs=0x%llx fs=0x%llx | vs=%zuB fs=%zuB bindings=%zu dsize=%zuB aco=%.2f ms",
                          job.async_tag ? "(ASYNC)" : "", pid,
                          static_cast<unsigned long long>(job.vs_gpu_va),
                          static_cast<unsigned long long>(job.fs_gpu_va),
                          dst.vs_spirv_bytes, dst.fs_spirv_bytes, dst.bindings.size(), dst.desc_set_size,
                          aco_us / 1000.0);
        }
    }
}

const CompiledPipeline* PipelineCache::FindById(uint32_t pipeline_id) const {
    if (pipeline_id == 0 || pipeline_id > entries_.size()) return nullptr;
    return &entries_[pipeline_id - 1];
}

uint32_t PipelineCache::InvalidateShaderByVa(uint64_t gpu_va) {
    if (gpu_va == 0ull) return 0u;
    const bool all = (gpu_va == UINT64_MAX);
    uint32_t evicted = 0u;
    for (auto& e : entries_) {
        const bool match = all || (e.vs_gpu_va == gpu_va) || (e.tcs_gpu_va == gpu_va) ||
                           (e.tes_gpu_va == gpu_va) || (e.gs_gpu_va == gpu_va) ||
                           (e.fs_gpu_va == gpu_va) || (e.cs_gpu_va == gpu_va);
        if (!match) continue;
        if (e.key == 0ull && e.pipeline == VK_NULL_HANDLE &&
            e.mesh_cs_pipeline == VK_NULL_HANDLE && e.task_cs_pipeline == VK_NULL_HANDLE &&
            e.dist_cs_pipeline == VK_NULL_HANDLE) {
            continue;
        }
        DestroyCompiledPipeline(e);
        e.key = 0ull;
        e.vs_gpu_va = 0ull;
        e.tcs_gpu_va = 0ull;
        e.tes_gpu_va = 0ull;
        e.gs_gpu_va = 0ull;
        e.fs_gpu_va = 0ull;
        e.cs_gpu_va = 0ull;
        e.has_tess = false;
        e.aco_deferred_hmma = false;
        e.has_wr_ssbo = false;
        ++evicted;
    }
    bool any_gfx_wr = false;
    for (const auto& e : entries_) {
        if (e.key != 0ull && !e.is_compute && e.has_wr_ssbo) {
            any_gfx_wr = true;
            break;
        }
    }
    has_any_gfx_ssbo_write_.store(any_gfx_wr, std::memory_order_release);
    if (!pending_aco_.empty()) {
        pending_aco_.erase(
            std::remove_if(pending_aco_.begin(), pending_aco_.end(), [&](const PendingAcoJob& j) {
                return all || (j.vs_gpu_va == gpu_va) || (j.tcs_gpu_va == gpu_va) ||
                       (j.tes_gpu_va == gpu_va) || (j.gs_gpu_va == gpu_va) ||
                       (j.fs_gpu_va == gpu_va);
            }),
            pending_aco_.end());
    }
    return evicted;
}

namespace {
struct GplHash128 {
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

bool GplSpirvUsesSubgroup(const std::vector<uint32_t>& spv) {
    if (spv.size() < 6u) return false;
    size_t i = 5u;
    while (i < spv.size()) {
        const uint32_t wc = spv[i] >> 16;
        const uint32_t op = spv[i] & 0xFFFFu;
        if (wc == 0u || i + wc > spv.size()) break;
        if (op == 17u && wc >= 2u) {
            const uint32_t cap = spv[i + 1u];
            if (cap >= 61u && cap <= 69u) return true;
        } else if (op != 10u && op != 11u && op != 12u && op != 14u && op != 15u && op != 16u) {
            break;
        }
        i += wc;
    }
    return false;
}
} // namespace

void PipelineCache::DestroyGplCaches() {
    pthread_mutex_lock(&gpl_mtx_);
    if (ctx_ && ctx_->device) {
        for (auto& kv : gpl_vi_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_vs_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_fs_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_foi_libs_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_mesh_cs_cache_) {
            if (kv.second) ctx_->DestroyPipeline(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_layout_cache_) {
            if (kv.second) ctx_->DestroyPipelineLayout(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_single_layout_cache_) {
            if (kv.second) ctx_->DestroyPipelineLayout(ctx_->device, kv.second, nullptr);
        }
        for (auto& kv : gpl_dsl_cache_) {
            if (kv.second) ctx_->DestroyDescriptorSetLayout(ctx_->device, kv.second, nullptr);
        }
    }
    gpl_vi_libs_.clear();
    gpl_vs_libs_.clear();
    gpl_fs_libs_.clear();
    gpl_foi_libs_.clear();
    gpl_mesh_cs_cache_.clear();
    gpl_layout_cache_.clear();
    gpl_single_layout_cache_.clear();
    gpl_dsl_cache_.clear();
    gpl_inflight_vs_.clear();
    gpl_inflight_fs_.clear();
    gpl_inflight_cs_.clear();
    pthread_mutex_unlock(&gpl_mtx_);
}

VkDescriptorSetLayout PipelineCache::GetOrCreateCachedDsl(
    const std::vector<VkDescriptorSetLayoutBinding>& bindings, uint32_t stage_tag) const {
    GplHash128 h{};
    h.MixPod(stage_tag);
    const uint32_t cnt = static_cast<uint32_t>(bindings.size());
    h.MixPod(cnt);
    for (const auto& b : bindings) {
        h.MixPod(b.binding);
        h.MixPod(b.descriptorType);
        h.MixPod(b.descriptorCount);
        h.MixPod(b.stageFlags);
    }
    const GplKey128 key{h.k0, h.k1};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_dsl_cache_.find(key); it != gpl_dsl_cache_.end()) {
        const VkDescriptorSetLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    VkDescriptorSetLayoutCreateInfo dslci{};
    dslci.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dslci.flags = VK_DESCRIPTOR_SET_LAYOUT_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    dslci.bindingCount = cnt;
    dslci.pBindings = bindings.empty() ? nullptr : bindings.data();
    if (ctx_->CreateDescriptorSetLayout(ctx_->device, &dslci, nullptr, &dsl) == VK_SUCCESS && dsl != VK_NULL_HANDLE) {
        gpl_dsl_cache_.emplace(key, dsl);
    } else {
        dsl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return dsl;
}

VkPipelineLayout PipelineCache::GetOrCreateIndependentLayout(
    VkDescriptorSetLayout dsl0, VkDescriptorSetLayout dsl1) const {
    const LayoutPairKey key{dsl0, dsl1};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_layout_cache_.find(key); it != gpl_layout_cache_.end()) {
        const VkPipelineLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkDescriptorSetLayout sets[2]{dsl0, dsl1};
    VkPushConstantRange pcr{VK_SHADER_STAGE_ALL_GRAPHICS, 0, 48u};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.flags = VK_PIPELINE_LAYOUT_CREATE_INDEPENDENT_SETS_BIT_EXT;
    plci.setLayoutCount = 2u;
    plci.pSetLayouts = sets;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) == VK_SUCCESS && pl != VK_NULL_HANDLE) {
        gpl_layout_cache_.emplace(key, pl);
    } else {
        pl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return pl;
}

VkPipelineLayout PipelineCache::GetOrCreateSingleSetLayout(
    VkDescriptorSetLayout dsl, uint32_t push_bytes, VkShaderStageFlags push_stages) const {
    GplHash128 h{};
    h.MixPod(uint32_t{0x534C4159u});
    const uint64_t dsl_u = reinterpret_cast<uint64_t>(dsl);
    h.MixPod(dsl_u);
    h.MixPod(push_bytes);
    h.MixPod(push_stages);
    const GplKey128 key{h.k0, h.k1};
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_single_layout_cache_.find(key); it != gpl_single_layout_cache_.end()) {
        const VkPipelineLayout out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkPushConstantRange pcr{push_stages, 0u, push_bytes};
    VkPipelineLayout pl = VK_NULL_HANDLE;
    VkPipelineLayoutCreateInfo plci{};
    plci.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &dsl;
    plci.pushConstantRangeCount = push_bytes > 0u ? 1u : 0u;
    plci.pPushConstantRanges = push_bytes > 0u ? &pcr : nullptr;
    if (ctx_->CreatePipelineLayout(ctx_->device, &plci, nullptr, &pl) == VK_SUCCESS && pl != VK_NULL_HANDLE) {
        gpl_single_layout_cache_.emplace(key, pl);
    } else {
        pl = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return pl;
}

VkPipeline PipelineCache::GetOrCreateCachedMeshCompute(
    const std::vector<uint32_t>& spv, VkPipelineLayout layout, bool* out_transient_oom) const {
    if (spv.empty() || layout == VK_NULL_HANDLE) return VK_NULL_HANDLE;
    const bool use_sg32 = ctx_->has_subgroup_size_control &&
                          (ctx_->subgroup_size_stages & VK_SHADER_STAGE_COMPUTE_BIT) != 0u &&
                          GplSpirvUsesSubgroup(spv);
    GplHash128 h{};
    h.MixPod(uint32_t{0x4D435350u});
    const uint64_t pl_u = reinterpret_cast<uint64_t>(layout);
    h.MixPod(pl_u);
    h.MixPod(static_cast<uint8_t>(use_sg32 ? 1u : 0u));
    h.MixPod(static_cast<uint32_t>(spv.size()));
    h.MixBytes(spv.data(), spv.size() * sizeof(uint32_t));
    const GplKey128 key{h.k0, h.k1};

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_mesh_cs_cache_.find(key); it != gpl_mesh_cs_cache_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (gpl_inflight_cs_.count(key) == 0u) {
            gpl_inflight_cs_.insert(key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    VkPipeline pipe = VK_NULL_HANDLE;
    VkShaderModule mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo smci{};
    smci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    smci.codeSize = spv.size() * sizeof(uint32_t);
    smci.pCode = spv.data();
    if (ctx_->CreateShaderModule(ctx_->device, &smci, nullptr, &mod) == VK_SUCCESS && mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo m_sg32{};
        m_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        m_sg32.requiredSubgroupSize = 32u;
        VkComputePipelineCreateInfo cpci{};
        cpci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        cpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        cpci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        cpci.stage.pNext = use_sg32 ? &m_sg32 : nullptr;
        cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        cpci.stage.module = mod;
        cpci.stage.pName = "main";
        cpci.layout = layout;
        ShaderArenaGuard arena;
        if (arena) {
            const VkResult r = ctx_->CreateComputePipelines(ctx_->device, vk_pipe_cache_, 1, &cpci, nullptr, &pipe);
            arena.Finish();
            if (r != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(r)) *out_transient_oom = true;
                pipe = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        ctx_->DestroyShaderModule(ctx_->device, mod, nullptr);
    }

    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_cs_.erase(key);
    if (pipe != VK_NULL_HANDLE) gpl_mesh_cs_cache_.emplace(key, pipe);
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    return pipe;
}

VkPipeline PipelineCache::GetOrCreateGplViLib(uint32_t topo_class, VkPrimitiveTopology vk_topo,
                                              bool* out_transient_oom) const {
    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_vi_libs_.find(topo_class); it != gpl_vi_libs_.end()) {
        const VkPipeline out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }
    VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
    lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
    lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_VERTEX_INPUT_INTERFACE_BIT_EXT;

    VkPipelineInputAssemblyStateCreateInfo ia{};
    ia.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
    ia.topology = vk_topo;
    ia.primitiveRestartEnable = VK_FALSE;

    VkDynamicState dyn_states[3]{
        VK_DYNAMIC_STATE_VERTEX_INPUT_EXT,
        VK_DYNAMIC_STATE_PRIMITIVE_TOPOLOGY,
        VK_DYNAMIC_STATE_PRIMITIVE_RESTART_ENABLE,
    };
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = 3u;
    dyn.pDynamicStates = dyn_states;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &lib_ci;
    gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.pVertexInputState = nullptr;
    gpci.pInputAssemblyState = &ia;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline lib = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
    if (vr == VK_SUCCESS && lib != VK_NULL_HANDLE) {
        gpl_vi_libs_.emplace(topo_class, lib);
    } else {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        lib = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

VkPipeline PipelineCache::GetOrCreateGplVsLib(const std::vector<uint32_t>& vs_spirv,
                                              VkDescriptorSetLayout vs_dsl,
                                              VkPipelineLayout vs_layout,
                                              bool* out_transient_oom) const {
    GplHash128 h{};
    h.MixPod(uint32_t{0x56534C49u});
    const uint64_t dsl_u = reinterpret_cast<uint64_t>(vs_dsl);
    h.MixPod(dsl_u);
    h.MixPod(static_cast<uint32_t>(vs_spirv.size()));
    h.MixBytes(vs_spirv.data(), vs_spirv.size() * sizeof(uint32_t));
    const GplKey128 key{h.k0, h.k1};

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_vs_libs_.find(key); it != gpl_vs_libs_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (gpl_inflight_vs_.count(key) == 0u) {
            gpl_inflight_vs_.insert(key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    const uint64_t t0 = platform::NowNs();
    VkPipeline lib = VK_NULL_HANDLE;
    VkShaderModule vs_mod = VK_NULL_HANDLE;
    VkShaderModuleCreateInfo vsci{};
    vsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    vsci.codeSize = vs_spirv.size() * sizeof(uint32_t);
    vsci.pCode = vs_spirv.data();
    if (ctx_->CreateShaderModule(ctx_->device, &vsci, nullptr, &vs_mod) == VK_SUCCESS && vs_mod != VK_NULL_HANDLE) {
        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
        stage.module = vs_mod;
        stage.pName = "main";

        VkPipelineViewportStateCreateInfo vp{};
        vp.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
        vp.viewportCount = 1u;
        vp.scissorCount = 1u;

        VkPipelineRasterizationStateCreateInfo rs{};
        rs.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
        rs.rasterizerDiscardEnable = VK_FALSE;
        rs.depthClampEnable = VK_FALSE;
        rs.polygonMode = VK_POLYGON_MODE_FILL;
        rs.cullMode = VK_CULL_MODE_NONE;
        rs.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
        rs.depthBiasEnable = VK_FALSE;
        rs.lineWidth = 1.0f;

        VkDynamicState dyn_states[12]{
            VK_DYNAMIC_STATE_VIEWPORT,
            VK_DYNAMIC_STATE_SCISSOR,
            VK_DYNAMIC_STATE_CULL_MODE,
            VK_DYNAMIC_STATE_FRONT_FACE,
            VK_DYNAMIC_STATE_DEPTH_BIAS,
            VK_DYNAMIC_STATE_DEPTH_BIAS_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_CLAMP_ENABLE_EXT,
        };
        uint32_t dyn_cnt = 7u;
        if (ctx_->has_eds3_polygon_mode) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_POLYGON_MODE_EXT;
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = dyn_cnt;
        dyn.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rend_pr{};
        rend_pr.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
        lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
        lib_ci.pNext = &rend_pr;
        lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_PRE_RASTERIZATION_SHADERS_BIT_EXT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &lib_ci;
        gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        gpci.stageCount = 1u;
        gpci.pStages = &stage;
        gpci.pViewportState = &vp;
        gpci.pRasterizationState = &rs;
        gpci.pDynamicState = &dyn;
        gpci.layout = vs_layout;

        ShaderArenaGuard arena;
        if (arena) {
            const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
            arena.Finish();
            if (vr != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
                lib = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        ctx_->DestroyShaderModule(ctx_->device, vs_mod, nullptr);
    }
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    if (lib != VK_NULL_HANDLE) {
        GlobalPsoTelemetry().gpl_vs_lib_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().gpl_vs_lib_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    }

    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_vs_.erase(key);
    if (lib != VK_NULL_HANDLE) gpl_vs_libs_.emplace(key, lib);
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

VkPipeline PipelineCache::GetOrCreateGplFsLib(const std::vector<uint32_t>& fs_spirv,
                                              bool has_fs, bool use_sg32,
                                              VkDescriptorSetLayout fs_dsl,
                                              VkPipelineLayout fs_layout,
                                              bool* out_transient_oom) const {
    GplHash128 h{};
    h.MixPod(uint32_t{0x46534C49u});
    const uint64_t dsl_u = reinterpret_cast<uint64_t>(fs_dsl);
    h.MixPod(dsl_u);
    const uint8_t flags = (has_fs ? 1u : 0u) | (use_sg32 ? 2u : 0u);
    h.MixPod(flags);
    if (has_fs) {
        h.MixPod(static_cast<uint32_t>(fs_spirv.size()));
        h.MixBytes(fs_spirv.data(), fs_spirv.size() * sizeof(uint32_t));
    }
    const GplKey128 key{h.k0, h.k1};

    pthread_mutex_lock(&gpl_mtx_);
    for (;;) {
        if (auto it = gpl_fs_libs_.find(key); it != gpl_fs_libs_.end()) {
            const VkPipeline out = it->second;
            pthread_mutex_unlock(&gpl_mtx_);
            return out;
        }
        if (gpl_inflight_fs_.count(key) == 0u) {
            gpl_inflight_fs_.insert(key);
            break;
        }
        pthread_cond_wait(&gpl_cv_, &gpl_mtx_);
    }
    pthread_mutex_unlock(&gpl_mtx_);

    const uint64_t t0 = platform::NowNs();
    VkPipeline lib = VK_NULL_HANDLE;
    VkShaderModule fs_mod = VK_NULL_HANDLE;
    bool mod_ok = true;
    if (has_fs) {
        VkShaderModuleCreateInfo fsci{};
        fsci.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        fsci.codeSize = fs_spirv.size() * sizeof(uint32_t);
        fsci.pCode = fs_spirv.data();
        mod_ok = (ctx_->CreateShaderModule(ctx_->device, &fsci, nullptr, &fs_mod) == VK_SUCCESS &&
                  fs_mod != VK_NULL_HANDLE);
    }
    if (mod_ok) {
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo fs_sg32{};
        fs_sg32.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        fs_sg32.requiredSubgroupSize = 32u;

        VkPipelineShaderStageCreateInfo stage{};
        stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        if (use_sg32) stage.pNext = &fs_sg32;
        stage.stage = VK_SHADER_STAGE_FRAGMENT_BIT;
        stage.module = fs_mod;
        stage.pName = "main";

        VkPipelineDepthStencilStateCreateInfo ds{};
        ds.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
        ds.depthTestEnable = VK_FALSE;
        ds.depthWriteEnable = VK_FALSE;
        ds.depthCompareOp = VK_COMPARE_OP_ALWAYS;
        ds.stencilTestEnable = VK_FALSE;

        VkPipelineMultisampleStateCreateInfo ms{};
        ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
        ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
        ms.alphaToCoverageEnable = VK_FALSE;

        VkDynamicState dyn_states[8]{
            VK_DYNAMIC_STATE_DEPTH_TEST_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_WRITE_ENABLE,
            VK_DYNAMIC_STATE_DEPTH_COMPARE_OP,
            VK_DYNAMIC_STATE_STENCIL_TEST_ENABLE,
            VK_DYNAMIC_STATE_STENCIL_OP,
            VK_DYNAMIC_STATE_STENCIL_COMPARE_MASK,
            VK_DYNAMIC_STATE_STENCIL_WRITE_MASK,
            VK_DYNAMIC_STATE_STENCIL_REFERENCE,
        };
        VkPipelineDynamicStateCreateInfo dyn{};
        dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
        dyn.dynamicStateCount = 8u;
        dyn.pDynamicStates = dyn_states;

        VkPipelineRenderingCreateInfo rend_fs{};
        rend_fs.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
        VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
        lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
        lib_ci.pNext = &rend_fs;
        lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_SHADER_BIT_EXT;

        VkGraphicsPipelineCreateInfo gpci{};
        gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
        gpci.pNext = &lib_ci;
        gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
        gpci.stageCount = has_fs ? 1u : 0u;
        gpci.pStages = has_fs ? &stage : nullptr;
        gpci.pDepthStencilState = &ds;
        gpci.pMultisampleState = &ms;
        gpci.pDynamicState = &dyn;
        gpci.layout = fs_layout;

        ShaderArenaGuard arena;
        if (arena) {
            const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
            arena.Finish();
            if (vr != VK_SUCCESS) {
                if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
                lib = VK_NULL_HANDLE;
            }
        } else if (out_transient_oom) {
            *out_transient_oom = true;
        }
        if (fs_mod != VK_NULL_HANDLE) ctx_->DestroyShaderModule(ctx_->device, fs_mod, nullptr);
    }
    const uint64_t elapsed_ns = platform::NowNs() - t0;
    compile_ns_.fetch_add(elapsed_ns, std::memory_order_relaxed);
    if (lib != VK_NULL_HANDLE) {
        GlobalPsoTelemetry().gpl_fs_lib_n.fetch_add(1u, std::memory_order_relaxed);
        GlobalPsoTelemetry().gpl_fs_lib_ns.fetch_add(elapsed_ns, std::memory_order_relaxed);
    }

    pthread_mutex_lock(&gpl_mtx_);
    gpl_inflight_fs_.erase(key);
    if (lib != VK_NULL_HANDLE) gpl_fs_libs_.emplace(key, lib);
    pthread_cond_broadcast(&gpl_cv_);
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

VkPipeline PipelineCache::GetOrCreateGplFoiLib(uint32_t att_cnt, const VkFormat* att_fmts,
                                               VkFormat eff_depth_fmt, bool* out_transient_oom) const {
    GplHash128 h{};
    h.MixPod(uint32_t{0x464F494Cu});
    h.MixPod(att_cnt);
    h.MixPod(eff_depth_fmt);
    for (uint32_t ai = 0; ai < att_cnt; ++ai) h.MixPod(att_fmts[ai]);
    const GplKey128 key{h.k0, h.k1};

    pthread_mutex_lock(&gpl_mtx_);
    if (auto it = gpl_foi_libs_.find(key); it != gpl_foi_libs_.end()) {
        const VkPipeline out = it->second;
        pthread_mutex_unlock(&gpl_mtx_);
        return out;
    }

    VkPipelineMultisampleStateCreateInfo ms{};
    ms.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
    ms.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;
    ms.alphaToCoverageEnable = VK_FALSE;

    VkPipelineColorBlendAttachmentState cbas[8]{};
    for (uint32_t ai = 0; ai < att_cnt; ++ai) {
        cbas[ai].blendEnable = VK_FALSE;
        cbas[ai].srcColorBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[ai].dstColorBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[ai].colorBlendOp = VK_BLEND_OP_ADD;
        cbas[ai].srcAlphaBlendFactor = VK_BLEND_FACTOR_ONE;
        cbas[ai].dstAlphaBlendFactor = VK_BLEND_FACTOR_ZERO;
        cbas[ai].alphaBlendOp = VK_BLEND_OP_ADD;
        cbas[ai].colorWriteMask = VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
                                  VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;
    }
    VkPipelineColorBlendStateCreateInfo cb{};
    cb.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
    cb.attachmentCount = att_cnt;
    cb.pAttachments = att_cnt > 0u ? cbas : nullptr;

    VkDynamicState dyn_states[8]{VK_DYNAMIC_STATE_BLEND_CONSTANTS};
    uint32_t dyn_cnt = 1u;
    if (att_cnt > 0u) {
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_ENABLE_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_BLEND_EQUATION_EXT;
        dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_COLOR_WRITE_MASK_EXT;
    }
    dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_ALPHA_TO_COVERAGE_ENABLE_EXT;
    if (ctx_->has_eds3_logic_op_enable) dyn_states[dyn_cnt++] = VK_DYNAMIC_STATE_LOGIC_OP_ENABLE_EXT;
    VkPipelineDynamicStateCreateInfo dyn{};
    dyn.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
    dyn.dynamicStateCount = dyn_cnt;
    dyn.pDynamicStates = dyn_states;

    VkPipelineRenderingCreateInfo rend_ci{};
    rend_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    rend_ci.colorAttachmentCount = att_cnt;
    rend_ci.pColorAttachmentFormats = att_cnt > 0u ? att_fmts : nullptr;
    rend_ci.depthAttachmentFormat = eff_depth_fmt;
    rend_ci.stencilAttachmentFormat =
        (eff_depth_fmt == VK_FORMAT_D16_UNORM || eff_depth_fmt == VK_FORMAT_D32_SFLOAT)
            ? VK_FORMAT_UNDEFINED : eff_depth_fmt;

    VkGraphicsPipelineLibraryCreateInfoEXT lib_ci{};
    lib_ci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_LIBRARY_CREATE_INFO_EXT;
    lib_ci.pNext = &rend_ci;
    lib_ci.flags = VK_GRAPHICS_PIPELINE_LIBRARY_FRAGMENT_OUTPUT_INTERFACE_BIT_EXT;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &lib_ci;
    gpci.flags = VK_PIPELINE_CREATE_LIBRARY_BIT_KHR | VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.pMultisampleState = &ms;
    gpci.pColorBlendState = &cb;
    gpci.pDynamicState = &dyn;
    gpci.layout = VK_NULL_HANDLE;

    VkPipeline lib = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, vk_pipe_cache_, 1, &gpci, nullptr, &lib);
    if (vr == VK_SUCCESS && lib != VK_NULL_HANDLE) {
        gpl_foi_libs_.emplace(key, lib);
        GlobalPsoTelemetry().gpl_foi_lib_n.fetch_add(1u, std::memory_order_relaxed);
    } else {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        lib = VK_NULL_HANDLE;
    }
    pthread_mutex_unlock(&gpl_mtx_);
    return lib;
}

bool PipelineCache::BuildSwitch2GplPipeline(uint64_t key, uint64_t vs_gpu_va, uint64_t fs_gpu_va,
                                            const Switch2GraphicsSpirvPair& pair, uint32_t topology,
                                            uint32_t att_cnt, const VkFormat* att_fmts, VkFormat eff_depth_fmt,
                                            CompiledPipeline* out_cp, bool* out_transient_oom) const {
    const bool has_fs = !pair.fs_spirv.empty();
    std::vector<VkDescriptorSetLayoutBinding> vs_vk_b;
    std::vector<VkDescriptorSetLayoutBinding> fs_vk_b;
    vs_vk_b.reserve(pair.bindings.size());
    fs_vk_b.reserve(pair.bindings.size());
    for (const auto& b : pair.bindings) {
        VkDescriptorSetLayoutBinding vb{};
        vb.binding = b.binding;
        vb.descriptorCount = b.count > 0 ? b.count : 1u;
        if (b.type == 0u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) vb.descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) vb.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        else vb.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if ((b.stage_mask & 2u) != 0u) {
            vb.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
            fs_vk_b.push_back(vb);
        } else {
            vb.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
            vs_vk_b.push_back(vb);
        }
    }
    const VkDescriptorSetLayout vs_dsl = GetOrCreateCachedDsl(vs_vk_b, 1u);
    const VkDescriptorSetLayout fs_dsl = GetOrCreateCachedDsl(fs_vk_b, 2u);
    if (vs_dsl == VK_NULL_HANDLE || fs_dsl == VK_NULL_HANDLE) return false;

    const VkPipelineLayout vs_layout = GetOrCreateIndependentLayout(vs_dsl, VK_NULL_HANDLE);
    const VkPipelineLayout fs_layout = GetOrCreateIndependentLayout(VK_NULL_HANDLE, fs_dsl);
    const VkPipelineLayout comb_layout = GetOrCreateIndependentLayout(vs_dsl, fs_dsl);
    if (vs_layout == VK_NULL_HANDLE || fs_layout == VK_NULL_HANDLE || comb_layout == VK_NULL_HANDLE) return false;

    const bool is_line = (topology == 1u || topology == 3u || topology == 10u || topology == 11u);
    // GPL is only used when !has_tess: clamp PATCH_LIST (14) to TRIANGLE_LIST (VUID 00430/08889).
    const uint32_t topo_class = (topology == 0u) ? 2u : (is_line ? 1u : 0u);
    const VkPrimitiveTopology vk_topo =
        (topology == 0u) ? VK_PRIMITIVE_TOPOLOGY_POINT_LIST
                         : (is_line ? VK_PRIMITIVE_TOPOLOGY_LINE_LIST
                                    : VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);

    const VkPipeline vi_lib = GetOrCreateGplViLib(topo_class, vk_topo, out_transient_oom);
    if (vi_lib == VK_NULL_HANDLE) return false;

    const VkPipeline vs_lib = GetOrCreateGplVsLib(pair.vs_spirv, vs_dsl, vs_layout, out_transient_oom);
    if (vs_lib == VK_NULL_HANDLE) return false;

    const bool fs_use_sg32 = has_fs && ctx_->has_subgroup_size_control &&
                             (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                             GplSpirvUsesSubgroup(pair.fs_spirv);
    const VkPipeline fs_lib = GetOrCreateGplFsLib(pair.fs_spirv, has_fs, fs_use_sg32, fs_dsl, fs_layout, out_transient_oom);
    if (fs_lib == VK_NULL_HANDLE) return false;

    const VkPipeline foi_lib = GetOrCreateGplFoiLib(att_cnt, att_fmts, eff_depth_fmt, out_transient_oom);
    if (foi_lib == VK_NULL_HANDLE) return false;

    const uint64_t t_link0 = platform::NowNs();
    VkPipeline libs[4]{vi_lib, vs_lib, fs_lib, foi_lib};
    VkPipelineLibraryCreateInfoKHR link_ci{};
    link_ci.sType = VK_STRUCTURE_TYPE_PIPELINE_LIBRARY_CREATE_INFO_KHR;
    link_ci.libraryCount = 4u;
    link_ci.pLibraries = libs;

    VkGraphicsPipelineCreateInfo gpci{};
    gpci.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
    gpci.pNext = &link_ci;
    gpci.flags = VK_PIPELINE_CREATE_DESCRIPTOR_BUFFER_BIT_EXT;
    gpci.layout = comb_layout;

    VkPipeline pipe = VK_NULL_HANDLE;
    const VkResult vr = ctx_->CreateGraphicsPipelines(ctx_->device, VK_NULL_HANDLE, 1, &gpci, nullptr, &pipe);
    const uint64_t link_ns = platform::NowNs() - t_link0;
    compile_ns_.fetch_add(link_ns, std::memory_order_relaxed);
    if (vr != VK_SUCCESS || pipe == VK_NULL_HANDLE) {
        if (out_transient_oom && TransientAllocationFailure(vr)) *out_transient_oom = true;
        platform::Log("pipe_cache: GPL fast-link failed: %d (vs=0x%llx fs=0x%llx)",
                      vr, static_cast<unsigned long long>(vs_gpu_va),
                      static_cast<unsigned long long>(fs_gpu_va));
        return false;
    }
    GlobalPsoTelemetry().gpl_link_n.fetch_add(1u, std::memory_order_relaxed);
    GlobalPsoTelemetry().gpl_link_ns.fetch_add(link_ns, std::memory_order_relaxed);

    CompiledPipeline cp{};
    cp.key = key;
    cp.pipeline = pipe;
    cp.layout = comb_layout;
    cp.desc_layout = vs_dsl;
    cp.desc_layout_fs = fs_dsl;
    cp.owns_layouts = false;
    cp.uses_split_sets = true;
    cp.frag_color_mask = pair.frag_color_mask;
    cp.has_fs = has_fs;
    cp.radv_aco_us = static_cast<double>(link_ns) / 1000.0;
    cp.vs_spirv_bytes = pair.vs_spirv.size() * 4;
    cp.fs_spirv_bytes = pair.fs_spirv.size() * 4;
    cp.pipeline_id = 0;
    cp.bindings = pair.bindings;
    cp.handle_programs = pair.handle_programs;
    cp.cbuf_need_mask[0] = pair.vs_cbuf_mask;
    cp.cbuf_need_mask[1] = pair.fs_cbuf_mask;
    cp.cbuf_need_mask[2] = pair.gs_cbuf_mask;
    cp.cbuf_need_mask[3] = 0u;
    cp.cbuf_need_mask[4] = 0u;
    std::memcpy(cp.cbuf_need_sizes[0], pair.vs_cbuf_sizes, sizeof(pair.vs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[1], pair.fs_cbuf_sizes, sizeof(pair.fs_cbuf_sizes));
    std::memcpy(cp.cbuf_need_sizes[2], pair.gs_cbuf_sizes, sizeof(pair.gs_cbuf_sizes));
    std::memset(cp.cbuf_need_sizes[3], 0, sizeof(cp.cbuf_need_sizes[3]));
    std::memset(cp.cbuf_need_sizes[4], 0, sizeof(cp.cbuf_need_sizes[4]));
    cp.uses_render_area = pair.uses_render_area;
    cp.uses_rescaling = pair.uses_rescaling;
    cp.ptr_list_fill = pair.ptr_list_fill;
    cp.has_ssbo_write = false;
    cp.uses_vertex_id = false;
    {
        const auto& spv = pair.vs_spirv;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t w = spv[i];
            const uint32_t wc = w >> 16;
            const uint32_t op = w & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 54u) break;
            if (op == 71u && wc >= 4u && spv[i + 2u] == 11u) {
                const uint32_t bi = spv[i + 3u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            } else if (op == 72u && wc >= 5u && spv[i + 3u] == 11u) {
                const uint32_t bi = spv[i + 4u];
                if (bi == 5u || bi == 42u || bi == 4424u) { cp.uses_vertex_id = true; break; }
            }
            i += wc;
        }
    }
    for (const auto& b : pair.bindings) {
        if (b.is_written) { cp.has_ssbo_write = true; break; }
    }
    size_t vs_sz = 0, fs_sz = 0;
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, vs_dsl, &vs_sz);
    ctx_->GetDescriptorSetLayoutSizeEXT(ctx_->device, fs_dsl, &fs_sz);
    const size_t align = (ctx_->desc_buf_props.descriptorBufferOffsetAlignment >= 16u)
                             ? static_cast<size_t>(ctx_->desc_buf_props.descriptorBufferOffsetAlignment)
                             : 64u;
    const size_t vs_sz_aligned = (vs_sz + align - 1u) & ~(align - 1u);
    cp.desc_set_size_vs = vs_sz_aligned;
    cp.desc_set_size_fs = fs_sz;
    cp.desc_set_size = vs_sz_aligned + fs_sz;
    cp.binding_offsets.resize(pair.bindings.size(), 0);
    cp.resolve_binding_indices.reserve(pair.bindings.size());
    for (size_t bi = 0; bi < pair.bindings.size(); ++bi) {
        size_t boff = 0;
        if ((pair.bindings[bi].stage_mask & 2u) != 0u) {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, fs_dsl, pair.bindings[bi].binding, &boff);
            cp.binding_offsets[bi] = vs_sz_aligned + boff;
        } else {
            ctx_->GetDescriptorSetLayoutBindingOffsetEXT(ctx_->device, vs_dsl, pair.bindings[bi].binding, &boff);
            cp.binding_offsets[bi] = boff;
        }
        if (bi < 128u && pair.bindings[bi].type != 0u) {
            cp.resolve_binding_indices.push_back(static_cast<uint8_t>(bi));
        }
    }
    PopulateBindingResolveMeta(cp);
    *out_cp = std::move(cp);
    return true;
}

bool PipelineCache::IsGplFastLinkReady(const PendingAcoJob& job) const {
    if (job.kind != PendingAcoKind::Graphics || !job.gfx_pair.split_descriptor_sets ||
        ctx_ == nullptr || !ctx_->has_gpl_fast_link) {
        return false;
    }
    const auto& pair = job.gfx_pair;
    const bool has_fs = !pair.fs_spirv.empty();
    GplHash128 h_vs_dsl{};
    GplHash128 h_fs_dsl{};
    uint32_t vs_cnt = 0u, fs_cnt = 0u;
    for (const auto& b : pair.bindings) {
        if ((b.stage_mask & 2u) != 0u) ++fs_cnt;
        else ++vs_cnt;
    }
    h_vs_dsl.MixPod(uint32_t{1u});
    h_vs_dsl.MixPod(vs_cnt);
    h_fs_dsl.MixPod(uint32_t{2u});
    h_fs_dsl.MixPod(fs_cnt);
    for (const auto& b : pair.bindings) {
        VkDescriptorType dtype = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
        if (b.type == 0u) dtype = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        else if (b.type == 1u) dtype = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        else if (b.type == 2u) dtype = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
        else if (b.type == 4u) dtype = VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER;
        else if (b.type == 5u) dtype = VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
        const uint32_t dcnt = b.count > 0 ? b.count : 1u;
        if ((b.stage_mask & 2u) != 0u) {
            const VkShaderStageFlags sf = VK_SHADER_STAGE_FRAGMENT_BIT;
            h_fs_dsl.MixPod(b.binding);
            h_fs_dsl.MixPod(dtype);
            h_fs_dsl.MixPod(dcnt);
            h_fs_dsl.MixPod(sf);
        } else {
            const VkShaderStageFlags sf = VK_SHADER_STAGE_VERTEX_BIT;
            h_vs_dsl.MixPod(b.binding);
            h_vs_dsl.MixPod(dtype);
            h_vs_dsl.MixPod(dcnt);
            h_vs_dsl.MixPod(sf);
        }
    }
    const GplKey128 vs_dsl_key{h_vs_dsl.k0, h_vs_dsl.k1};
    const GplKey128 fs_dsl_key{h_fs_dsl.k0, h_fs_dsl.k1};
    const bool fs_use_sg32 = has_fs && ctx_->has_subgroup_size_control &&
                             (ctx_->subgroup_size_stages & VK_SHADER_STAGE_FRAGMENT_BIT) != 0u &&
                             GplSpirvUsesSubgroup(pair.fs_spirv);

    pthread_mutex_lock(&gpl_mtx_);
    auto it_vd = gpl_dsl_cache_.find(vs_dsl_key);
    auto it_fd = gpl_dsl_cache_.find(fs_dsl_key);
    if (it_vd == gpl_dsl_cache_.end() || it_fd == gpl_dsl_cache_.end()) {
        pthread_mutex_unlock(&gpl_mtx_);
        return false;
    }
    const uint64_t vs_dsl_u = reinterpret_cast<uint64_t>(it_vd->second);
    const uint64_t fs_dsl_u = reinterpret_cast<uint64_t>(it_fd->second);
    GplHash128 hv{};
    hv.MixPod(uint32_t{0x56534C49u});
    hv.MixPod(vs_dsl_u);
    hv.MixPod(static_cast<uint32_t>(pair.vs_spirv.size()));
    hv.MixBytes(pair.vs_spirv.data(), pair.vs_spirv.size() * sizeof(uint32_t));
    const GplKey128 vs_key{hv.k0, hv.k1};

    GplHash128 hf{};
    hf.MixPod(uint32_t{0x46534C49u});
    hf.MixPod(fs_dsl_u);
    const uint8_t flags = (has_fs ? 1u : 0u) | (fs_use_sg32 ? 2u : 0u);
    hf.MixPod(flags);
    if (has_fs) {
        hf.MixPod(static_cast<uint32_t>(pair.fs_spirv.size()));
        hf.MixBytes(pair.fs_spirv.data(), pair.fs_spirv.size() * sizeof(uint32_t));
    }
    const GplKey128 fs_key{hf.k0, hf.k1};

    const bool ready = (gpl_vs_libs_.find(vs_key) != gpl_vs_libs_.end()) &&
                       (gpl_fs_libs_.find(fs_key) != gpl_fs_libs_.end());
    pthread_mutex_unlock(&gpl_mtx_);
    return ready;
}

} // namespace mariachii::shader
