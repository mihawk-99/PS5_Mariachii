// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#include "kernel/ipc_hle.h"
#include "platform/ps5/log.h"

#include <cstring>

namespace mariachii::kernel {

// Only read fields fixed by the first draw. The producer can still grow
// this pass, and the seal can still reclassify the swap or color aliases.
VertexPreflight::PassFmtCache VertexPreflight::DescribePass(
    const gpu::PassBatch& fp, const gpu::ParallelRecorder& recorder, uint64_t swap) {
    PassFmtCache pc{};
    pc.is_depth_only = (!fp.HasAnyColorRt() && fp.zeta_va != 0);
    pc.is_swap = (fp.rt_va == swap);
    pc.rt_cnt = pc.is_depth_only ? 0u : static_cast<uint8_t>(fp.rt_count >= 1u && fp.rt_count <= 8u ? fp.rt_count : 1u);
    pc.dfmt = recorder.ResolvePassDepthFormat(fp);
    uint64_t sig = ((static_cast<uint64_t>(pc.rt_cnt) << 56) |
                    (pc.is_swap ? (1ull << 62) : 0ull) |
                    (pc.is_depth_only ? (1ull << 61) : 0ull)) ^
                   (static_cast<uint64_t>(pc.dfmt) * 0x9e3779b97f4a7c15ull);
    for (uint32_t r = 0; r < pc.rt_cnt && r < 8u; ++r) {
        const uint64_t rva = (r == 0 && fp.rt_vas[0] == 0) ? fp.rt_va : fp.rt_vas[r];
        pc.att[r] = (rva == 0ull) ? VK_FORMAT_UNDEFINED : recorder.ResolvePassRtFormat(fp, r, rva == swap);
        sig = (sig * 1315423911ull) ^ static_cast<uint64_t>(pc.att[r]);
    }
    pc.fmt_sig = sig;
    return pc;
}

void IpcHle::ValidateIndices(uint32_t, uint32_t, uint32_t wid, void* u) {
    auto& ctx = *static_cast<VertexPreflight::Context*>(u);
    auto& queue = ctx.plan->index_plan;
    auto& stats = ctx.counts[wid & 3u];
    auto clean = [&](uint64_t addr, uint64_t bytes) {
        auto* rec = ctx.ipc->recorder_;
        return rec->HasDirtyPageTracking() && !rec->IsDirtyPageRange(addr, bytes);
    };
    // Index lengths vary by orders of magnitude. Dynamically distribute
    // small groups rather than assigning a whole depth pass to one core.
    constexpr uint32_t chunk = 16u;
    for (;;) {
        const auto first = ctx.next_index.fetch_add(chunk, std::memory_order_relaxed);
        if (first >= queue.count) return;
        const auto end = std::min(first + chunk, queue.count);
        for (auto i = first; i < end; ++i) {
            const auto id = queue.work[i];
            const auto& b = queue.slots[id].bounds;
            const bool hit = queue.Validate(id, ctx.fastmem + b.address, ctx.sequence, ctx.mapping, clean);
            (hit ? stats.reused : stats.scanned) += static_cast<uint64_t>(b.count) * b.width;
        }
    }
}

template<bool Early>
void IpcHle::PrepareVertices(uint32_t begin, uint32_t end, uint32_t wid, void* u) {
    auto* ctx = static_cast<VertexPreflight::Context*>(u);
    using PipeL1Entry = VertexPreflight::PipeL1Entry;
    auto& plan = *ctx->plan;
    const auto& s_pipe_l1 = plan.pipelines;
    const uint32_t tlb_lane = Early ? kPrefixLane : wid;
    const uint32_t w = wid & 3u;
    auto* ib_cache = plan.indices[w];
    uint64_t last_vb_span_gva = 0, last_vb_span_end = 0, last_vb_span_cpu = 0;
    uint64_t last_ib_span_gva = 0, last_ib_span_end = 0, last_ib_span_cpu = 0;
    uint64_t dummy_c = 0;
    const bool dyn13 = ctx->dyn13;
    const bool dyn_vi_cap = ctx->dyn_vi;
    const uint32_t eds3_mask = ctx->eds3_mask;
    const bool eds3_blend = (eds3_mask & gpu::VkContext::kEds3Blend) != 0u;
    const bool eds3_cmask = (eds3_mask & gpu::VkContext::kEds3ColorWriteMask) != 0u;
    const bool eds3_dclamp = (eds3_mask & gpu::VkContext::kEds3DepthClamp) != 0u;
    const bool eds3_a2c = (eds3_mask & gpu::VkContext::kEds3AlphaToCoverage) != 0u;
    const uint32_t stencil_static_mask = (eds3_dclamp ? 0u : 0x02000000u) | (eds3_a2c ? 0u : 0x04000000u);
    auto topo_class_key = [](uint32_t t) -> uint32_t {
        if (t == 0u) return 0xFu;
        if (t == 1u || t == 3u || t == 10u || t == 11u) return 0xEu;
        if (t == 14u) return 0xDu;
        return 0u;
    };
    // Adjacent draws often share an identical pipeline.
    const PipeL1Entry* prev_pe = nullptr;
    auto match_pipe = [&](const PipeL1Entry& pe, const gpu::DrawPacket& d, const gpu::DrawResources& dr,
                          const gpu::DrawRenderState& st,
                          uint64_t vs_key, uint64_t gs_va, uint64_t fmt_sig, uint32_t rt_cnt,
                          uint32_t k_flags, uint32_t k_topo, uint32_t k_cmask, uint32_t k_stencil, uint32_t ps_bits,
                          uint32_t hle_bank, uint16_t k_inst, uint64_t vi_key, bool dyn_vi_eff) -> bool {
        if (pe.pid == 0 || vs_key != pe.vs_va || gs_va != pe.gs_va || d.fs_gpu_va != pe.fs_va ||
            fmt_sig != pe.fmt_sig || k_flags != pe.draw_flags || k_topo != pe.topo ||
            k_cmask != pe.cmask || k_stencil != pe.stencil ||
            ps_bits != pe.point_size_bits || hle_bank != pe.hle_cb_bank ||
            dr.hle_bv_off != pe.hle_bv_off || dr.hle_bi_off != pe.hle_bi_off ||
            k_inst != pe.inst_mask) {
            return false;
        }
        if (!eds3_blend) {
            for (uint32_t r = 0; r < rt_cnt && r < 8u; ++r) {
                if (st.rt_blend[r] != pe.rt_blend[r]) return false;
            }
        }
        if (dr.is_mesh_draw) {
            const auto& mi = dr.Mesh();
            return mi.mesh_regs[0] == pe.vstr[0] &&
                   mi.mesh_regs[1] == pe.vstr[1] &&
                   mi.mesh_regs[2] == pe.vstr[2];
        }
        if (dyn_vi_eff) {
            return vi_key == pe.vi_key;
        }
        if (dr.vb_valid_mask != pe.vbm) return false;
        for (uint32_t s = 0; s < gpu::kMaxVbStreams; ++s) {
            if (st.vb_stride[s] != pe.vstr[s]) return false;
        }
        for (uint32_t a = 0; a < gpu::kMaxVtxAttribs; ++a) {
            if (st.vtx_attrib_regs[a] != pe.vattr[a]) return false;
        }
        return true;
    };
    auto process_range = [&](uint32_t r_begin, uint32_t r_end) {
    for (uint32_t di = r_begin; di < r_end; ++di) {
        const auto& d = ctx->input.draws[di];
        if (di >= ctx->input.count) {
            ctx->out[di].vb_mask = 0;
            ctx->out[di].vb_split_mask = 0;
            ctx->out[di].vb_presnap_mask = 0;
            ctx->out[di].ib_presnap = 0;
            ctx->out[di].ib_in_span = 0;
            ctx->out[di].ib_u8_widen = 0;
            ctx->out[di].needs_serial = 0;
            ctx->out[di].ib_bytes = 0;
            ctx->out[di].vb_vertex_bias = 0;
            continue;
        }
        const auto& dr = ctx->input.resources[di];
        if constexpr (!Early) {
            if (dr.vb_snap == nullptr && ctx->translations_valid && di < ctx->prepared &&
                d.pass_index < plan.pass_count && plan.matching[d.pass_index]) {
                const auto& cand = plan.candidates[di];
                if (cand.pid != 0 && cand.geometry) {
                    const auto* rng = (cand.index != gpu::IndexPlan::kNone)
                                          ? &plan.index_plan.slots[cand.index] : nullptr;
                    if (!rng || rng->unchanged) {
                        ctx->output[di].pipeline_id = cand.pid;
                        ++ctx->counts[w].pipelines;
                        ++ctx->counts[w].geometry;
                        continue;
                    }
                }
            }
        }
        const auto& st = dr.State();
        if constexpr (Early) {
            if (d.pass_index != plan.last_pass && d.pass_index < ctx->input.pass_count &&
                d.pass_index < std::size(plan.formats)) {
                plan.last_pass = d.pass_index;
                plan.formats[d.pass_index] = VertexPreflight::DescribePass(
                    ctx->input.passes[d.pass_index], *ctx->ipc->recorder_, plan.swap_va);
                if (d.pass_index >= plan.pass_count) plan.pass_count = d.pass_index + 1u;
            }
        }
        const bool have_pc = (d.pass_index < plan.pass_count);
        const bool is_depth_only = have_pc ? plan.formats[d.pass_index].is_depth_only : false;
        const bool can_l1 = dr.is_mesh_draw
                                ? (dr.mesh != nullptr && dr.mesh->mesh_gpu_va != 0 && (d.fs_gpu_va != 0 || is_depth_only))
                                : (d.vs_gpu_va != 0);
        bool vs_uses_vid = true;
        auto& candidate = plan.candidates[di];
        uint32_t pid = d.pipeline_id;
        const bool use_pipeline = !Early && di < ctx->prepared && have_pc &&
                                  plan.matching[d.pass_index] && candidate.pid != 0;
        if (use_pipeline) {
            pid = candidate.pid;
            vs_uses_vid = candidate.uses_vertex_id;
            ++ctx->counts[w].pipelines;
        } else if (can_l1) {
            const bool is_mesh = dr.is_mesh_draw && dr.mesh != nullptr && dr.mesh->mesh_gpu_va != 0;
            const uint64_t vs_key = is_mesh ? (dr.mesh->mesh_gpu_va | 1ull) : d.vs_gpu_va;
            const uint64_t gs_va = is_mesh ? dr.mesh->task_gpu_va : dr.gs_gpu_va;
            const uint64_t fmt_sig = have_pc ? plan.formats[d.pass_index].fmt_sig : 0ull;
            const uint32_t rt_cnt = have_pc ? plan.formats[d.pass_index].rt_cnt : 1u;
            const bool dyn_topo = dyn13 && !is_mesh && gs_va == 0;
            const bool dyn_vi_eff = dyn_vi_cap && !is_mesh;
            const uint32_t k_flags = (d.draw_flags & (dyn13 ? 0x80000400u : 0xFFFFFFFEu)) |
                                     dr.f2i_nan_indefinite;
            const uint32_t k_stencil = dyn13 ? (st.stencil_state & stencil_static_mask) : st.stencil_state;
            const uint32_t k_cmask = eds3_cmask ? 0u : st.color_mask_packed;
            const uint32_t k_topo = dyn_topo ? topo_class_key(d.topology) : d.topology;
            uint32_t ps_bits = 0u;
            if (d.topology == 0u) std::memcpy(&ps_bits, &st.point_size, 4);
            const uint32_t hle_bank = (dr.hle_bv_off != UINT32_MAX || dr.hle_bi_off != UINT32_MAX) ? dr.hle_cb_bank : 0u;
            const uint16_t k_inst = dyn_vi_eff ? 0u : st.vb_instanced_mask;
            const uint64_t vi_key = dyn_vi_eff ? (st.vi_gen ? st.vi_type_key : gpu::tegra::PackVtxAttribTypeKey(st.vtx_attrib_regs)) : 0ull;
            if (prev_pe != nullptr &&
                match_pipe(*prev_pe, d, dr, st, vs_key, gs_va, fmt_sig, rt_cnt,
                           k_flags, k_topo, k_cmask, k_stencil, ps_bits, hle_bank, k_inst, vi_key, dyn_vi_eff)) {
                pid = prev_pe->pid;
                vs_uses_vid = prev_pe->uses_vertex_id;
            } else {
                const uint32_t extra_h = k_cmask ^ k_stencil ^ (eds3_blend ? 0u : st.rt_blend[0]) ^
                                         static_cast<uint32_t>(gs_va >> 8) ^
                                         static_cast<uint32_t>(fmt_sig ^ (fmt_sig >> 32)) ^
                                         static_cast<uint32_t>(vi_key ^ (vi_key >> 32)) ^
                                         ps_bits ^
                                         (dr.hle_bi_off != UINT32_MAX ? (dr.hle_bi_off * 31u + hle_bank + 1u) : 0u) ^
                                         (static_cast<uint32_t>(k_inst) << 11) ^
                                         (is_mesh ? (dr.mesh->mesh_regs[0] ^ dr.mesh->mesh_regs[1] ^ 0x5Au) : 0u);
                const uint32_t l1_slot = static_cast<uint32_t>(
                    ((vs_key >> 8) ^ (d.fs_gpu_va >> 8) ^ k_flags ^ k_topo ^ extra_h) & 2047u);
                uint32_t hit_pid = 0;
                for (uint32_t way = 0; way < 2u; ++way) {
                    const auto& pe = s_pipe_l1[l1_slot][way];
                    if (match_pipe(pe, d, dr, st, vs_key, gs_va, fmt_sig, rt_cnt,
                                   k_flags, k_topo, k_cmask, k_stencil, ps_bits, hle_bank, k_inst, vi_key, dyn_vi_eff)) {
                        hit_pid = pe.pid;
                        prev_pe = &pe;
                        vs_uses_vid = pe.uses_vertex_id;
                        break;
                    }
                }
                pid = hit_pid;
            }
        }
        if constexpr (Early) {
            candidate = {pid, gpu::IndexPlan::kNone, vs_uses_vid, false};
            plan.constants.Append(di, dr, pid, ctx->ipc->recorder_->FindPipelineById(pid),
                                  [&](uint64_t gva, uint32_t bytes) -> uint64_t {
                uint64_t span = 0;
                const auto cpu = ctx->ipc->TranslateGpuVaSpanTS(gva, &span, kPrefixLane);
                return span >= bytes && cpu >= 0x100000ull && cpu <= 0x4000000000ull - bytes ? cpu : 0;
            });
            if (!pid || !have_pc) continue;
        } else {
            ctx->output[di].pipeline_id = pid;
        }
        const bool prepared = !Early && ctx->translations_valid && di < ctx->prepared;
        const auto* range = prepared && candidate.index != gpu::IndexPlan::kNone
                                ? &plan.index_plan.slots[candidate.index] : nullptr;
        if (use_pipeline && prepared && candidate.geometry && (!range || range->unchanged)) {
            ++ctx->counts[w].geometry;
            continue;
        }
        uint64_t mv = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
        uint32_t ib_mn = UINT32_MAX;
        bool ib_has_minmax = false;
        uint64_t ib_gva = 0;
        uint64_t ib_cpu = 0;
        uint32_t ib_bytes = 0;
        bool ib_in_span = false;
        if (dr.indexed && dr.ib_gpu_va != 0) {
            const uint32_t ib_esz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
            // The first index can be in a different mapping from the buffer base.
            ib_gva = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * ib_esz;
            const uint64_t ib_size = static_cast<uint64_t>(d.vertex_count) * ib_esz;
            uint64_t m = 0;
            if (ib_gva >= last_ib_span_gva && ib_gva < last_ib_span_end) {
                const uint64_t delta = ib_gva - last_ib_span_gva;
                m = last_ib_span_cpu + delta;
                dummy_c = last_ib_span_end - ib_gva;
            } else {
                m = ctx->ipc->TranslateGpuVaSpanTS(ib_gva, &dummy_c, tlb_lane);
                if (m >= 0x100000ull && m < 0x4000000000ull && dummy_c > 0) {
                    last_ib_span_gva = ib_gva;
                    last_ib_span_end = ib_gva + dummy_c;
                    last_ib_span_cpu = m;
                }
            }
            ib_cpu = m;
            ib_in_span = m >= 0x100000ull && m < 0x4000000000ull &&
                         ib_size <= std::min<uint64_t>(dummy_c, 0x4000000000ull - m);
            if (d.vertex_count > 0 && d.vertex_count <= 2097152u &&
                ib_cpu >= 0x100000ull && ib_cpu < 0x4000000000ull) {
                const auto cpu = ib_cpu;
                gpu::IndexBounds split_bounds{};
                const gpu::IndexBounds* bounds = nullptr;
                if constexpr (Early) {
                    if (!ib_in_span) continue;
                    const auto id = plan.index_plan.Append(cpu, d.vertex_count, ib_esz);
                    if (id == gpu::IndexPlan::kNone) continue;
                    candidate.index = id;
                    bounds = &plan.index_plan.slots[id].bounds;
                    if (!bounds->frame) continue;
                } else if (ib_in_span && range && range->bounds.Matches(cpu, d.vertex_count, ib_esz)) {
                    bounds = &range->bounds;
                } else if (ib_in_span) {
                    // Unpublished tail or a full plan.
                    auto& cache = ib_cache[gpu::IndexBounds::Hash(cpu, d.vertex_count, ib_esz) >> 22];
                    auto clean = [&](uint64_t addr, uint64_t bytes) {
                        auto* rec = ctx->ipc->recorder_;
                        return rec->HasDirtyPageTracking() && !rec->IsDirtyPageRange(addr, bytes);
                    };
                    const bool reused = cache.Check(ctx->fastmem + cpu, cpu, d.vertex_count, ib_esz,
                                                    ctx->sequence, ctx->mapping, clean);
                    auto& stats = ctx->counts[w];
                    (reused ? stats.reused : stats.scanned) += static_cast<uint64_t>(d.vertex_count) * ib_esz;
                    bounds = &cache;
                } else {
                    auto translate = [&](uint64_t gva, uint64_t* span) -> const uint8_t* {
                        const auto address = ctx->ipc->TranslateGpuVaSpanTS(gva, span, tlb_lane);
                        if (address < 0x100000ull || address >= 0x4000000000ull) return nullptr;
                        *span = std::min<uint64_t>(*span, 0x4000000000ull - address);
                        return ctx->fastmem + address;
                    };
                    const bool scanned = ib_esz == 1u ? split_bounds.ScanMapped<uint8_t>(ib_gva, d.vertex_count, translate)
                        : ib_esz == 2u ? split_bounds.ScanMapped<uint16_t>(ib_gva, d.vertex_count, translate)
                                       : split_bounds.ScanMapped<uint32_t>(ib_gva, d.vertex_count, translate);
                    if (scanned) {
                        ctx->counts[w].scanned += ib_size;
                        bounds = &split_bounds;
                    }
                }
                if (bounds) {
                    const uint32_t mn = bounds->minimum, mx = bounds->maximum;
                    if (mn <= mx) {
                        ib_mn = mn;
                        ib_has_minmax = true;
                    }
                    const uint64_t bv = dr.base_vertex > 0 ? static_cast<uint64_t>(dr.base_vertex) : 0ull;
                    mv = bv + static_cast<uint64_t>(mx) + 1ull;
                }
            }
            // Indirect IBs are resolved directly in ResolveDrawTextures. Both direct
            // upload paths can now cover the same range, even across GMMU mappings.
            if (dr.ib_format != 0u && !dr.indirect_gpu_va && ib_cpu >= 0x100000ull && ib_cpu < 0x4000000000ull) {
                constexpr uint64_t ib_cap = 8ull * 1024ull * 1024ull;
                if (ib_size > ib_cap) {
                    static std::atomic<uint32_t> s_ib_clamp_log{0};
                    if (!Early && s_ib_clamp_log.fetch_add(1, std::memory_order_relaxed) < 8u) {
                        platform::Log("vtx_ring: IB clamped %llu -> %llu (vcnt=%u fmt=%u span=%llu)",
                                      static_cast<unsigned long long>(ib_size),
                                      static_cast<unsigned long long>(ib_cap),
                                      d.vertex_count, dr.ib_format,
                                      static_cast<unsigned long long>(dummy_c));
                    }
                }
                ib_bytes = static_cast<uint32_t>(std::min(ib_size, ib_cap));
            }
        }
        ctx->out[di].ib_gva = ib_gva;
        ctx->out[di].ib_cpu_off = ib_cpu;
        ctx->out[di].ib_bytes = ib_bytes;
        ctx->out[di].ib_in_span = ib_in_span ? 1u : 0u;
        ctx->out[di].ib_u8_widen =
            (ib_bytes == 0u && dr.indexed && dr.ib_gpu_va != 0 &&
             (dr.indirect_gpu_va == 0 || d.vertex_count > 0u) &&
             dr.ib_format == 0u && d.vertex_count > 0u)
                ? 1u
                : 0u;
        ctx->out[di].needs_serial = 0u;
        ctx->out[di].ib_has_minmax = ib_has_minmax ? 1u : 0u;
        if (pid == 0 && d.vs_gpu_va != 0) {
            ctx->cold_pipe_cnt->fetch_add(1u, std::memory_order_relaxed);
        }
        // Per-draw dead-prefix slicing for shared mesh-pool VBs when the VS does not read VertexIndex/BaseVertex:
        // shrinks typical multi-MiB shared VBs down to just the drawn submesh [min_v .. max_v] (3x+ less VRAM/copy!).
        int32_t vb_bias = 0;
        int32_t cand_bias = 0;
        uint64_t bias_cpu[gpu::kMaxVbStreams]{};
        uint64_t bias_span[gpu::kMaxVbStreams]{};
        uint16_t bias_cached_mask = 0u;
        if ((!vs_uses_vid || pid == 0) && dr.indexed && dr.indirect_gpu_va == 0 &&
            dr.hle_bv_off == UINT32_MAX && ib_has_minmax && dr.vb_valid_mask != 0 &&
            (dr.vb_snap == nullptr || (dr.vb_snap->vb_mask & static_cast<uint16_t>(~st.vb_instanced_mask)) == 0u)) {
            const int64_t smin = static_cast<int64_t>(dr.base_vertex) + static_cast<int64_t>(ib_mn);
            if (smin >= 256 && smin <= 0x3FFFFFFFll && static_cast<uint64_t>(smin) < mv) {
                bool bias_ok = true;
                uint32_t vm_chk = dr.vb_valid_mask & static_cast<uint16_t>(~st.vb_instanced_mask);
                while (vm_chk != 0) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm_chk));
                    vm_chk &= vm_chk - 1u;
                    const uint64_t boff = static_cast<uint64_t>(smin) * st.vb_stride[s];
                    const uint64_t qgva = dr.vb_gpu_va[s] + boff;
                    if (qgva >= last_vb_span_gva && qgva < last_vb_span_end) {
                        bias_cpu[s] = last_vb_span_cpu + (qgva - last_vb_span_gva);
                        bias_span[s] = last_vb_span_end - qgva;
                        bias_cached_mask |= static_cast<uint16_t>(1u << s);
                        continue;
                    }
                    uint64_t sp = 0;
                    const uint64_t c = ctx->ipc->TranslateGpuVaSpanTS(qgva, &sp, tlb_lane);
                    if (c < 0x100000ull || c >= 0x4000000000ull) {
                        bias_ok = false;
                        break;
                    }
                    bias_cpu[s] = c;
                    bias_span[s] = sp;
                    bias_cached_mask |= static_cast<uint16_t>(1u << s);
                    if (sp > 0) {
                        last_vb_span_gva = qgva;
                        last_vb_span_end = qgva + sp;
                        last_vb_span_cpu = c;
                    }
                }
                if (bias_ok) {
                    if (!vs_uses_vid) vb_bias = static_cast<int32_t>(smin);
                    else cand_bias = static_cast<int32_t>(smin);
                }
            }
        }
        ctx->out[di].mv = mv;
        ctx->out[di].vb_vertex_bias = vb_bias;
        ctx->out[di].cand_vb_bias = cand_bias;
        uint16_t valid_m = 0u;
        uint16_t split_m = 0u;
        uint32_t vm = dr.vb_valid_mask;
        while (vm != 0) {
            const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
            vm &= vm - 1u;
            const bool is_inst = (st.vb_instanced_mask & (1u << s)) != 0u;
            const uint64_t bias_elems = (!is_inst && vb_bias > 0) ? static_cast<uint64_t>(vb_bias) : 0ull;
            const uint64_t vgva = dr.vb_gpu_va[s] + bias_elems * st.vb_stride[s];
            uint64_t cpu_va;
            uint64_t vb_contig;
            if (!is_inst && vb_bias > 0 && (bias_cached_mask & (1u << s)) != 0u) {
                cpu_va = bias_cpu[s];
                vb_contig = bias_span[s];
            } else if (vgva >= last_vb_span_gva && vgva < last_vb_span_end) {
                cpu_va = last_vb_span_cpu + (vgva - last_vb_span_gva);
                vb_contig = last_vb_span_end - vgva;
            } else {
                uint64_t cspan = 0;
                const uint64_t m = ctx->ipc->TranslateGpuVaSpanTS(vgva, &cspan, tlb_lane);
                cpu_va = m;
                vb_contig = cspan;
                if (m >= 0x100000ull && m < 0x4000000000ull && cspan > 0) {
                    last_vb_span_gva = vgva;
                    last_vb_span_end = vgva + cspan;
                    last_vb_span_cpu = m;
                }
            }
            if (cpu_va >= 0x100000ull && cpu_va < 0x4000000000ull) {
                uint64_t elem_cnt = mv - bias_elems;
                const uint32_t vblim = dr.has_vb_limits ? dr.vb_limit_bytes[s] : 0u;
                const uint64_t bias_bytes = bias_elems * st.vb_stride[s];
                const uint64_t vblim_eff = (vblim > bias_bytes) ? (static_cast<uint64_t>(vblim) - bias_bytes) : 0ull;
                if (is_inst) {
                    uint64_t inst_cnt = static_cast<uint64_t>(d.first_instance) + d.instance_count;
                    if (dr.indirect_gpu_va != 0 && vblim == 0u) {
                        const uint64_t min_ind_inst = static_cast<uint64_t>(d.first_instance) + 2048ull;
                        if (min_ind_inst > inst_cnt) inst_cnt = min_ind_inst;
                    }
                    if (inst_cnt > elem_cnt) elem_cnt = inst_cnt;
                }
                uint64_t vbytes = 0ull;
                if (st.vb_stride[s] == 0u) {
                    vbytes = gpu::tegra::ZeroStrideStreamBytes(st.vtx_attrib_regs, s, gpu::kMaxVtxAttribs);
                    if (vblim_eff > 0u && vbytes > vblim_eff) vbytes = vblim_eff;
                } else {
                    vbytes = static_cast<uint64_t>(st.vb_stride[s]) * elem_cnt;
                    if (dr.indirect_gpu_va != 0) {
                        if (vblim > 0u) {
                            // Maxwell3D VB limit is the exact hardware bound for GPU-indirect draws;
                            // never let stale CPU-side indirect params inflate vbytes past vblim_eff!
                            vbytes = vblim_eff;
                        } else {
                            if (d.vertex_count == 0) vbytes = 0ull;
                            if (!is_inst && vbytes < 65536ull) vbytes = 65536ull;
                            if (is_inst && vbytes > 262144ull) vbytes = 262144ull;
                        }
                    } else {
                        if (vblim > 0u && vbytes > vblim_eff) {
                            vbytes = vblim_eff;
                        }
                        if (vbytes == 0) {
                            vbytes = st.vb_stride[s] * 64ull;
                        }
                    }
                }
                if (vbytes > 33554432ull) {
                    static std::atomic<uint32_t> s_vb_clamp_log{0};
                    if (s_vb_clamp_log.fetch_add(1, std::memory_order_relaxed) < 8u) {
                        platform::Log("vtx_ring: VB clamped %llu -> 33554432 (s=%u stride=%u elem=%llu)",
                                      static_cast<unsigned long long>(vbytes), s, st.vb_stride[s],
                                      static_cast<unsigned long long>(elem_cnt));
                    }
                    vbytes = 33554432ull;
                }
                // If a VB approaches the end of its GMMU mapping and the next address is unmapped
                // (e.g. guard gap past end of 256 KiB indirect pool), clamp to vb_contig so we never
                // zero-pad megabytes of unmapped tail and can promote the VB to the static bank!
                bool is_split = false;
                if (vb_contig < vbytes) {
                    uint64_t next_span = 0;
                    const uint64_t next_m = ctx->ipc->TranslateGpuVaSpanTS(vgva + vb_contig, &next_span, tlb_lane);
                    if (next_m < 0x100000ull || next_span == 0) {
                        vbytes = vb_contig;
                    } else {
                        is_split = true;
                    }
                }
                uint16_t sub_off16 = 0u;
                if (dr.indirect_gpu_va != 0 && !is_split && vblim == 0u &&
                    vbytes > 0ull && vbytes <= 65536ull) {
                    const uint64_t gva_blk = vgva & ~0xFFFFull;
                    const uint64_t sub_off = vgva - gva_blk;
                    uint64_t blk_span = 0;
                    uint64_t blk_cpu = 0;
                    if (sub_off == 0ull) {
                        blk_cpu = cpu_va;
                        blk_span = vb_contig;
                    } else if (gva_blk >= last_vb_span_gva && gva_blk < last_vb_span_end) {
                        blk_cpu = last_vb_span_cpu + (gva_blk - last_vb_span_gva);
                        blk_span = last_vb_span_end - gva_blk;
                    } else {
                        blk_cpu = ctx->ipc->TranslateGpuVaSpanTS(gva_blk, &blk_span, tlb_lane);
                        if (blk_cpu >= 0x100000ull && blk_cpu < 0x4000000000ull && blk_span > 0) {
                            last_vb_span_gva = gva_blk;
                            last_vb_span_end = gva_blk + blk_span;
                            last_vb_span_cpu = blk_cpu;
                        }
                    }
                    if (blk_cpu >= 0x100000ull && blk_cpu + sub_off == cpu_va &&
                        blk_span >= sub_off + vbytes) {
                        uint64_t blk_sz = (sub_off + vbytes + 65535ull) & ~65535ull;
                        if (blk_sz > blk_span) blk_sz = blk_span;
                        cpu_va = blk_cpu;
                        vbytes = blk_sz;
                        sub_off16 = static_cast<uint16_t>(sub_off);
                    }
                }
                ctx->out[di].vb_cpu[s] = cpu_va;
                ctx->out[di].vb_bytes[s] = static_cast<uint32_t>(vbytes);
                ctx->out[di].vb_sub_off[s] = sub_off16;
                valid_m |= static_cast<uint16_t>(1u << s);
                if (is_split) split_m |= static_cast<uint16_t>(1u << s);
            }
        }
        ctx->out[di].vb_mask = valid_m;
        ctx->out[di].vb_split_mask = split_m;
        ctx->out[di].vb_presnap_mask = (dr.vb_snap != nullptr) ? dr.vb_snap->vb_mask : 0u;
        ctx->out[di].ib_presnap = (dr.vb_snap != nullptr) ? dr.vb_snap->ib_snap : 0u;
        if constexpr (Early) {
            candidate.geometry = (dr.vb_snap == nullptr);
        }
    }
    };
    if constexpr (Early) {
        process_range(begin, end);
    } else {
        // Prefix planning often completes draws 0..prepared before seal, so static quarter
        // splits starve workers 0..1 while workers 2..3 shoulder the unprepared tail.
        // Dynamically steal 128-draw chunks to balance all 4 workers while keeping adjacent-draw locality.
        const uint32_t total = ctx->draw_count ? ctx->draw_count : end;
        constexpr uint32_t kDrawChunk = 128u;
        for (;;) {
            const uint32_t first = ctx->next_draw.fetch_add(kDrawChunk, std::memory_order_relaxed);
            if (first >= total) break;
            const uint32_t last = (first + kDrawChunk < total) ? (first + kDrawChunk) : total;
            process_range(first, last);
        }
    }
}

template void IpcHle::PrepareVertices<true>(uint32_t, uint32_t, uint32_t, void*);
template void IpcHle::PrepareVertices<false>(uint32_t, uint32_t, uint32_t, void*);

} // namespace mariachii::kernel
