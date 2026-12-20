#include "gpu/parallel_recorder_internal.h"
#include "gpu/attachment_plan.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#include <time.h>

namespace mariachii::gpu {

static inline uint64_t TexProfNowNs() {
    struct timespec ts{};
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return static_cast<uint64_t>(ts.tv_sec) * 1'000'000'000ull + static_cast<uint64_t>(ts.tv_nsec);
}

void ParallelRecorder::ResolveDrawTextures(const uint8_t* fastmem_base,
                                           std::vector<PassBatch>& passes,
                                           const std::vector<DrawPacket>& draws,
                                           std::vector<DrawResources>& draw_res,
                                           uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                           void* user,
                                           std::vector<ComputeDispatchPacket>* computes,
                                           TranslateSpanFn translate_span,
                                           TranslateSpanWorkerFn translate_span_ts,
                                           GuestSnapDoneFn on_guest_snap_done,
                                           const std::vector<GpuCopyPacket>* gpu_copies,
                                           const std::vector<std::pair<uint64_t, uint64_t>>* dma_invals,
                                           void (*publish_geometry)(void*),
                                           ConstantPlan* constants) {
    if (!initialized_ || !fastmem_base || !translate_va) return;
    BeginDirtyPageSnapshot();
    const bool prof_tex = dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    const uint64_t t_tex0 = TexProfNowNs();
    const size_t n = draws.size() < draw_res.size() ? draws.size() : draw_res.size();
    const uint64_t cur_rt_frame = wsi_frames_presented_ + 1ull;
    const uint32_t cur_frame32 = static_cast<uint32_t>(cur_rt_frame);
    // Three disjoint writers until the gather barrier: compact geometry on
    // the front-end helper, per-draw UBO/SSBO workers on CCX-1, and render
    // targets / compute dispatch resolution on this thread.
    const bool constants_ready = publish_geometry && translate_span_ts && n >= 64u;
    const bool has_computes = (computes != nullptr && !computes->empty());
    const bool overlap_const_with_compute = constants_ready && has_computes;
    ssbo_copy_bytes_ = 0;
    ssbo_skip_bytes_ = 0;
    pending_bc_copies_.clear();
    ClearStagedSsboDeltas();
    ReapRetiredSsboSlices(cur_frame32);
    ssbo_pool_.SetCurrentFrame(cur_rt_frame);
    desc_buf_.SetCurrentFrame(cur_rt_frame);
    ubo_ring_.SetCurrentFrame(cur_rt_frame);
    vtx_ring_.SetCurrentFrame(cur_rt_frame);
    mesh_arena_.SetCurrentFrame(cur_rt_frame);
    // Overflow-only SSBO guard stays pre-resolve; periodic idle trims & cold evictions run post-wake
    // after on_guest_snap_done so they never block Guest CPU inside PresentClientBuffer!
    if (ssbo_alloc_.UsedBytes() > (ssbo_pool_.Capacity() * 7u) / 8u ||
        (ssbo_entries_.size() - free_ssbo_entry_slots_.size()) * 2u >= kSsboCacheBuckets - 256u) {
        EvictColdRoSsbos(cur_frame32, 64u * 1024u * 1024u);
    }
    ssbo_refresh_indices_.clear();
    large_ssbo_count_ = 0;
    if (overlap_const_with_compute) {
        size_t rw = 0;
        for (size_t k = 0; k < ro_ssbo_indices_.size(); ++k) {
            const uint32_t i = ro_ssbo_indices_[k];
            if (i >= ssbo_entries_.size() || ssbo_entries_[i].gpu_written) continue;
            auto& e = ssbo_entries_[i];
            if (e.last_used_frame + 30u < cur_frame32) {
                e.in_active_ro = false;
                continue;
            }
            ro_ssbo_indices_[rw++] = i;
            if (e.last_checked_frame != cur_frame32 && e.last_used_frame + 15u >= cur_frame32) {
                if (e.size >= 262144u && large_ssbo_count_ < kMaxLargeSsbos) {
                    large_ssbo_changed_[large_ssbo_count_].store(0, std::memory_order_relaxed);
                    large_ssbo_indices_[large_ssbo_count_++] = i;
                } else {
                    ssbo_refresh_indices_.push_back(i);
                }
            }
        }
        ro_ssbo_indices_.resize(rw);
        BeginBgSsboRefresh(fastmem_base, translate_span_ts, user, cur_frame32, &draws, &draw_res, constants);
    } else if (constants_ready) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    draw_bound_off_.resize(n);
    draw_bound_cnt_.resize(n);
    {
        uint32_t total_bound_slots = 0;
        uint32_t last_pid_b = 0;
        uint16_t last_nb = 0;
        for (size_t di = 0; di < n; ++di) {
            const uint32_t pid = draws[di].pipeline_id;
            uint16_t nb = 0;
            if (pid != 0u) {
                if (pid == last_pid_b) {
                    nb = last_nb;
                } else {
                    const auto* cp_b = pipe_cache_.FindById(pid);
                    const uint16_t base_nb = cp_b ? static_cast<uint16_t>(cp_b->bindings.size() < kMaxShaderBindings
                                                                              ? cp_b->bindings.size()
                                                                              : kMaxShaderBindings)
                                                  : 0u;
                    nb = cp_b ? static_cast<uint16_t>(base_nb + cp_b->extra_array_slot_count) : 0u;
                    last_pid_b = pid;
                    last_nb = nb;
                }
            }
            draw_bound_off_[di] = total_bound_slots;
            draw_bound_cnt_[di] = nb;
            total_bound_slots += nb;
        }
        if (draw_bound_arena_.size() < total_bound_slots) {
            draw_bound_arena_.resize(total_bound_slots);
        }
    }
    bool cb_open = false;
    auto ensure_cb = [&]() {
        if (cb_open) return;
        ctx_->ResetCommandPool(ctx_->device, upload_pool_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ctx_->BeginCommandBuffer(upload_cb_, &bi);
        cb_open = true;
    };
    last_any_matched_rt_ = false;
    tex_cache_.ResetStagingForSlot(cur_slot_);

    // Assign each distinct offscreen RT VA in this frame to its own slot in rt_pool_[0..kMaxRtSlots-2]
    // Slot (kMaxRtSlots - 1) is reserved as an overflow scratch RT so offscreen passes NEVER clobber swapchain!
    const uint64_t prev_swapchain_rt_va = swapchain_rt_va_;
    swapchain_rt_va_ = 0;
    if (present_rt_va_ != 0) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].rt_va == present_rt_va_ || passes[i].rt_vas[0] == present_rt_va_) {
                swapchain_rt_va_ = present_rt_va_;
                break;
            }
        }
        if (swapchain_rt_va_ == 0) {
            for (uint32_t s = 0; s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_va == present_rt_va_ && rt_pool_[s].image != VK_NULL_HANDLE &&
                    rt_pool_[s].layout != VK_IMAGE_LAYOUT_UNDEFINED) {
                    swapchain_rt_va_ = present_rt_va_;
                    break;
                }
            }
        }
        static uint64_t s_last_pres_va_log = 0;
        if (swapchain_rt_va_ != 0 && s_last_pres_va_log == 0) {
            s_last_pres_va_log = swapchain_rt_va_;
            platform::Log("gpu_rec: F9 exact present surface VA=0x%llx",
                          static_cast<unsigned long long>(swapchain_rt_va_));
        }
    }
    if (swapchain_rt_va_ == 0) {
        for (int i = static_cast<int>(passes.size()) - 1; i >= 0; --i) {
            if (passes[i].draw_count > 0 && (passes[i].width >= 1280u || passes[i].height >= 720u) &&
                passes[i].rt_va != 0) {
                swapchain_rt_va_ = passes[i].rt_va;
                break;
            }
        }
    }
    if (swapchain_rt_va_ == 0) {
        if (prev_swapchain_rt_va != 0) swapchain_rt_va_ = prev_swapchain_rt_va;
        else if (!passes.empty()) swapchain_rt_va_ = passes.back().rt_va;
    }
    // Clear used_this_frame every frame before RT pass allocation; deferred RT/depth/vol
    // reaping and stale-slot retirement run AFTER on_guest_snap_done so they never block Guest CPU!
    for (uint32_t s = 0u; s < rt_pool_active_; ++s) {
        rt_pool_[s].used_this_frame = false;
    }
    const uint64_t t_rt_reap = prof_tex ? TexProfNowNs() : 0ull;

    // Pre-allocate vol_pool_ slots for:
    //  (a) Generalized Tegra Block-Linear 3D RTs rendered via MRT-N or sequential slices (e.g. 8x8x8 B10G11R11
    //      menu LUTs, 256x32x16 RGBA16F Bruneton atmosphere LUTs, 32x32x32 RGBA16F color-grading LUTs)
    //  (b) Layered 3D / 2D-Array / Cubemap RTs (rt_depth >= 2)
    auto vk_fmt_bpp = [](VkFormat f) -> uint32_t {
        switch (f) {
        case VK_FORMAT_R32G32B32A32_SFLOAT:
        case VK_FORMAT_R32G32B32A32_UINT:
        case VK_FORMAT_R32G32B32A32_SINT:
            return 16u;
        case VK_FORMAT_R16G16B16A16_SFLOAT:
        case VK_FORMAT_R16G16B16A16_UNORM:
        case VK_FORMAT_R16G16B16A16_SNORM:
        case VK_FORMAT_R16G16B16A16_UINT:
        case VK_FORMAT_R16G16B16A16_SINT:
        case VK_FORMAT_R32G32_SFLOAT:
        case VK_FORMAT_R32G32_UINT:
            return 8u;
        case VK_FORMAT_R16_SFLOAT:
        case VK_FORMAT_R16_UNORM:
        case VK_FORMAT_R8G8_UNORM:
            return 2u;
        case VK_FORMAT_R8_UNORM:
            return 1u;
        default:
            return 4u;
        }
    };
    auto logical_rt_dims = [&](const PassBatch& pb, uint32_t bpp, uint32_t* out_w, uint32_t* out_h) {
        uint32_t lw = pb.width;
        uint32_t lh = pb.height;
        if (pb.draw_count > 0 && pb.first_draw < draw_res.size() && draw_res[pb.first_draw].State().has_viewport) {
            const auto& st0 = draw_res[pb.first_draw].State();
            const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
            const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
            const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
            const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
            const uint32_t gob_px = (bpp > 0u && bpp <= 64u) ? (64u / bpp) : 16u;
            const uint32_t align_px = (lh == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : gob_px;
            const uint32_t vw_gob = ((vw + align_px - 1u) / align_px) * align_px;
            const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
            const bool origin_vp = (st0.vp_x <= 0.5f &&
                                    (st0.vp_y <= 0.5f || (st0.vp_h < 0.0f && st0.vp_y <= fvh + 0.5f)));
            if ((vw >= 4u || (vw >= 1u && origin_vp)) && vw < lw && lw <= vw_gob) lw = vw;
            if ((vh >= 4u || (vh >= 1u && origin_vp)) && vh < lh && lh <= vh_gob) lh = vh;
        }
        *out_w = lw;
        *out_h = lh;
    };
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        const auto& p = passes[pi];
        if (p.rt_va == 0 || p.rt_va == swapchain_rt_va_ || p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        // (a1) Generalized MRT-N (N=4 or 8) Tegra 3D Block-Linear slices: rt_vas[r] = base + r * dz
        if ((p.rt_count == 8u || p.rt_count == 4u) && p.width <= 512u && p.height <= 512u &&
            p.rt_vas[0] >= 0x100000ull && p.rt_vas[1] > p.rt_vas[0]) {
            const uint64_t base = p.rt_vas[0];
            const uint64_t dz = p.rt_vas[1] - base;
            bool linear_z = (dz >= 0x200ull && dz <= 0x4000ull && (dz & (dz - 1ull)) == 0ull);
            for (uint32_t r = 2u; linear_z && r < p.rt_count; ++r) {
                if (p.rt_vas[r] != base + static_cast<uint64_t>(r) * dz) linear_z = false;
            }
            if (linear_z) {
                const VkFormat fmt = ResolvePassRtFormat(p, 0u, false);
                const uint32_t bpp = vk_fmt_bpp(fmt);
                uint32_t lw = p.width, lh = p.height;
                logical_rt_dims(p, bpp, &lw, &lh);
                // Skip if base already belongs to an existing 3D vol_pool_ slot (e.g. pass 2/3/4 of a 16/32-slice LUT)
                bool already_vol = false;
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    const auto& vl = vol_pool_[vs];
                    if (vl.tex_type == 2u && vl.width == lw && vl.height == lh &&
                        vl.layer_stride == dz && base >= vl.gpu_va &&
                        base < vl.gpu_va + ((vl.z_slab_stride > 0) ? (vl.z_slab_stride * ((vl.depth + vl.z_block_depth - 1u) / vl.z_block_depth))
                                                                   : (static_cast<uint64_t>(vl.depth) * dz))) {
                        already_vol = true;
                        break;
                    }
                }
                if (!already_vol) {
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint64_t slab16 = gobs_x * blocks_y * 16ull * dz;
                    const uint64_t slab8 = gobs_x * blocks_y * 8ull * dz;
                    bool has_z8 = false, has_z16 = false, has_z24 = false;
                    for (size_t pj = pi + 1u; pj < passes.size() && pj <= pi + 12u; ++pj) {
                        const auto& q = passes[pj];
                        if (q.width != p.width || q.height != p.height || q.rt_count != p.rt_count) continue;
                        if (q.rt_vas[0] == base + 8ull * dz) has_z8 = true;
                        if (q.rt_vas[0] == base + slab16) has_z16 = true;
                        if (q.rt_vas[0] == base + slab16 + 8ull * dz) has_z24 = true;
                    }
                    uint32_t depth = p.rt_count;
                    uint32_t bd = (p.rt_count == 8u) ? 8u : 4u;
                    uint64_t slab = slab8;
                    if (has_z16 || has_z24) {
                        depth = 32u; bd = 16u; slab = slab16;
                    } else if (has_z8) {
                        depth = 16u; bd = 16u; slab = slab16;
                    }
                    const int vs = FindOrAllocVolSlot(base, lw, lh, depth, 2u, fmt);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = slab;
                    }
                }
                continue;
            }
        }
        // (a2) Sequential slice Tegra 3D Block-Linear passes (rt_count 1..8, e.g. 16 passes writing Rayleigh+Mie MRT-2 or single 3D LUT)
        if (p.rt_count >= 1u && p.rt_count <= 8u && p.width <= 512u && p.height <= 512u &&
            pi + 7u < passes.size() &&
            passes[pi + 1u].rt_count == p.rt_count && passes[pi + 1u].width == p.width &&
            passes[pi + 1u].height == p.height) {
            uint32_t max_run = 0u;
            for (uint32_t r = 0u; r < p.rt_count; ++r) {
                const uint64_t base = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                const uint64_t next_va = (r == 0u && passes[pi + 1u].rt_vas[0] == 0)
                                             ? passes[pi + 1u].rt_va
                                             : passes[pi + 1u].rt_vas[r];
                if (base < 0x100000ull || next_va <= base) continue;
                const uint64_t dz = next_va - base;
                if (dz < 0x200ull || dz > 0x4000ull || (dz & (dz - 1ull)) != 0ull) continue;
                uint32_t run = 1u;
                while (pi + run < passes.size() && run < 32u &&
                       passes[pi + run].rt_count == p.rt_count &&
                       passes[pi + run].width == p.width && passes[pi + run].height == p.height) {
                    const uint64_t rva_z = (r == 0u && passes[pi + run].rt_vas[0] == 0)
                                               ? passes[pi + run].rt_va
                                               : passes[pi + run].rt_vas[r];
                    if (rva_z != base + static_cast<uint64_t>(run) * dz) break;
                    ++run;
                }
                if (run == 8u || run == 16u || run == 32u) {
                    const VkFormat fmt = ResolvePassRtFormat(p, r, false);
                    const uint32_t bpp = vk_fmt_bpp(fmt);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, bpp, &lw, &lh);
                    const uint32_t bh = static_cast<uint32_t>(dz >> 9);
                    const uint64_t gobs_x = (static_cast<uint64_t>(lw) * bpp + 63ull) / 64ull;
                    const uint64_t blocks_y = (static_cast<uint64_t>(lh) + 8ull * bh - 1ull) / (8ull * bh);
                    const uint32_t bd = (run <= 8u) ? 8u : 16u;
                    const int vs = FindOrAllocVolSlot(base, lw, lh, run, 2u, fmt);
                    if (vs >= 0) {
                        vol_pool_[vs].layer_stride = dz;
                        vol_pool_[vs].z_block_depth = bd;
                        vol_pool_[vs].z_slab_stride = gobs_x * blocks_y * bd * dz;
                    }
                    if (run > max_run) max_run = run;
                }
            }
            if (max_run >= 8u) {
                pi += (max_run - 1u);
                continue;
            }
        }
        if (p.width == 128u && p.height == 128u && p.rt_count == 1u && p.rt_depth == 6u &&
            pi + 1u < passes.size() &&
            passes[pi + 1u].width == 128u && passes[pi + 1u].height == 128u &&
            passes[pi + 1u].rt_count == 1u && passes[pi + 1u].rt_depth == 6u &&
            passes[pi + 1u].rt_va == p.rt_va + 0x84000ull) {
            const int vs = FindOrAllocVolSlot(p.rt_va, 128u, 128u, 2u, 8u, ResolvePassRtFormat(p, 0u, false));
            if (vs >= 0) vol_pool_[vs].layer_stride = 0x16000ull;
            ++pi;
            continue;
        }
        auto va_in_existing_cube = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u);
        };
        auto va_in_existing_vol = [&](uint64_t va) -> bool {
            const auto t = FindVolumeTarget(va, p, 0);
            return t.slot >= 0 && (vol_pool_[t.slot].tex_type == 3u || vol_pool_[t.slot].tex_type == 8u ||
                                   vol_pool_[t.slot].tex_type == 5u);
        };
        auto retire_sub_cubes = [&](int parent_vs, uint64_t base_va, uint32_t parent_w, uint64_t stride) {
            if (stride == 0ull) return;
            const uint64_t cube_end = base_va + 6ull * stride;
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                if (static_cast<int>(ovs) == parent_vs) continue;
                const auto& ovl = vol_pool_[ovs];
                if (ovl.image != VK_NULL_HANDLE && ovl.gpu_va > base_va && ovl.gpu_va < cube_end &&
                    ovl.width < parent_w && (ovl.tex_type == 3u || ovl.tex_type == 8u)) {
                    RetireVolSlot(ovs, cur_rt_frame);
                }
            }
        };
        auto try_promote_parent_cube = [&](uint64_t sub_va, uint32_t sub_w, VkFormat pfmt) -> bool {
            if (sub_w > 256u) return false;
            const uint32_t pw = sub_w * 2u;
            const uint32_t pbpp = SurfaceFormatBpp(pfmt);
            const uint64_t mip0_b = ComputeBlockLinearSurfaceBytes(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u);
            if (mip0_b == 0ull || sub_va <= mip0_b) return false;
            const uint64_t parent_va = sub_va - mip0_b;
            uint32_t nm = 1u;
            for (uint32_t d = pw; d > 1u && nm < 8u; d >>= 1) ++nm;
            TegraMipLevelInfo tmi[16]{};
            size_t pstride_sz = 0u;
            ComputeTegraMipLayout(pw, pw, 1u, 1u, 1u, pbpp, 16u, 1u, 0u, nm, false, tmi, &pstride_sz);
            if (!pstride_sz || (p.rt_layer_stride && p.rt_layer_stride != pstride_sz)) return false;
            const uint64_t pstride = static_cast<uint64_t>(pstride_sz);
            const uint64_t pend = parent_va + 6ull * pstride;
            bool found_parent = false;
            VkFormat parent_fmt = pfmt;
            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                const auto& rts = rt_pool_[rs];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= pend) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % pstride) != 0ull) continue;
                if (SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, pfmt, 0u, false,
                                         rts.view_r32_uint != VK_NULL_HANDLE,
                                         rts.view_e5b9g9r9 != VK_NULL_HANDLE)) {
                    parent_fmt = rts.vk_fmt;
                    found_parent = true;
                    break;
                }
            }
            if (!found_parent) {
                for (const auto& q : passes) {
                    if (q.width != pw || q.height != pw ||
                        (q.rt_layer_stride && q.rt_layer_stride != pstride)) continue;
                    const uint64_t qva = (q.rt_vas[0] != 0) ? q.rt_vas[0] : q.rt_va;
                    if (qva < parent_va || qva >= pend || ((qva - parent_va) % pstride) != 0ull) continue;
                    const VkFormat qfmt = ResolvePassRtFormat(q, 0u, false);
                    if (SurfaceFmtCompatible(qfmt, false, pfmt, 0u, false, false, false)) {
                        parent_fmt = qfmt;
                        found_parent = true;
                        break;
                    }
                }
            }
            if (!found_parent) return false;
            const int vs = FindOrAllocVolSlot(parent_va, pw, pw, 1u, 3u, parent_fmt, pstride);
            if (vs < 0) return false;
            auto& vl = vol_pool_[vs];
            if (vl.layer_stride == 0ull) vl.layer_stride = pstride;
            const uint64_t eff_ps = vl.layer_stride;
            const uint64_t eff_end = parent_va + 6ull * eff_ps;
            retire_sub_cubes(vs, parent_va, pw, eff_ps);
            bool migrated_any = false;
            for (uint32_t k = 1u; k < rt_pool_active_; ++k) {
                auto& rts = rt_pool_[k];
                if (rts.image == VK_NULL_HANDLE || rts.rt_va < parent_va || rts.rt_va >= eff_end) continue;
                if (rts.width != pw || rts.height != pw) continue;
                if (((rts.rt_va - parent_va) % eff_ps) != 0ull) continue;
                const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - parent_va) / eff_ps);
                if (face_idx < vl.array_layers && rts.ever_rendered &&
                    rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                    ensure_cb();
                    if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                        const VkImageSubresourceRange vrng = vl.FullRange();
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vrng;
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        if (ctx_->CmdClearColorImage != nullptr) {
                            VkClearColorValue cv{};
                            if (!tegra::IsIntegerVkFormat(vl.format)) {
                                cv.float32[0] = 0.0f; cv.float32[1] = 0.0f; cv.float32[2] = 0.0f; cv.float32[3] = 1.0f;
                            }
                            ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                        }
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                        VkImageMemoryBarrier to_dst{};
                        to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                        to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                        to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                        to_dst.oldLayout = vl.layout;
                        to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                        to_dst.image = vl.image;
                        to_dst.subresourceRange = vl.FullRange();
                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                 VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                        vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                    }
                    VkImageMemoryBarrier src_b{};
                    src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                    src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_b.oldLayout = rts.layout;
                    src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_b.image = rts.image;
                    src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                    VkImageCopy ic{};
                    ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                    ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face_idx, 1u};
                    ic.extent = {vl.width, vl.height, 1u};
                    ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                    VkImageMemoryBarrier src_ro{};
                    src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                    src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                    src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                    src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                    src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    src_ro.image = rts.image;
                    src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                             VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                             0, 0, nullptr, 0, nullptr, 1, &src_ro);
                    rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                    migrated_any = true;
                }
                rts.rt_va = 0ull;
                rts.last_used_frame = cur_rt_frame;
            }
            if (migrated_any && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                VkImageMemoryBarrier to_ro{};
                to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                to_ro.image = vl.image;
                to_ro.subresourceRange = vl.FullRange();
                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                         0, 0, nullptr, 0, nullptr, 1, &to_ro);
                vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
            }
            const std::pair<uint64_t, uint64_t> prng{parent_va, eff_end > parent_va ? (eff_end - parent_va) : 0ull};
            if (tex_cache_.InvalidateRanges(&prng, 1u) > 0u) {
                if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
            }
            return true;
        };
        const VkFormat p0_fmt = ResolvePassRtFormat(p, 0u, false);
        const auto side = CubeSide(p.width, p.height, VkFormatTexelBpp(p0_fmt));
        // Proactively promote MRT-6 cubemap passes (e.g. IBL env maps baked on earlier frames before sampling)
        if (p.rt_count == 6u && side >= 4u && side <= 512u) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 >= 0x100000ull && !va_in_existing_cube(rva0) && p.rt_vas[1] > rva0) {
                const uint64_t stride = p.rt_vas[1] - rva0;
                if (stride >= 0x2000ull && stride <= 0x400000ull) {
                    bool uniform = true;
                    for (uint32_t f = 2u; f < 6u; ++f) {
                        if (p.rt_vas[f] != rva0 + static_cast<uint64_t>(f) * stride) {
                            uniform = false;
                            break;
                        }
                    }
                    if (uniform) {
                        const int vs = FindOrAllocVolSlot(rva0, side, side, 1u, 3u, p0_fmt, stride);
                        if (vs >= 0 && vol_pool_[vs].layer_stride == 0) {
                            vol_pool_[vs].layer_stride = stride;
                        }
                        continue;
                    }
                }
            }
        }
        // A run of independent square targets can have uniform spacing. The
        // face delta must also agree with Maxwell's array pitch on each pass,
        // and there must be exactly 6 slices (no predecessor slice and no slice >= 6)
        // so 8+ layer 2D arrays or their sub-mips are never misclassified as cubemaps.
        if (p.rt_count == 1u && p.rt_depth <= 1u && !p.rt_is_volume &&
            side && side <= 512u && (side >= 16u || p.rt_layer_stride) && pi + 5u < passes.size()) {
            const uint64_t base = p.rt_vas[0] ? p.rt_vas[0] : p.rt_va;
            if (base >= 0x100000ull && !va_in_existing_vol(base)) {
                const VkFormat fmt = p0_fmt;
                const uint64_t mip0_bytes = ComputeBlockLinearSurfaceBytes(
                    side, side, 1u, 1u, 1u, SurfaceFormatBpp(fmt), 16u, 1u);
                const uint64_t max_cube_stride = std::max<uint64_t>(0x40000ull, 6ull * mip0_bytes + 0x40000ull);
                uint64_t stride = p.rt_layer_stride;
                if (stride > max_cube_stride) stride = 0ull;
                uint32_t faces = 1u;
                bool reject_cube = (p.rt_layer_stride > max_cube_stride);
                if (!reject_cube) {
                    // First discover stride from forward passes if not provided by Maxwell array pitch.
                    if (!stride) {
                        for (size_t pj = pi + 1u; pj < passes.size(); ++pj) {
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va <= base) continue;
                            const uint64_t delta = va - base;
                            if (delta >= 0x2000ull && delta <= max_cube_stride) {
                                stride = delta;
                                break;
                            }
                        }
                    }
                    if (stride >= 0x2000ull && stride <= max_cube_stride) {
                        for (size_t pj = 0u; pj < passes.size(); ++pj) {
                            if (pj == pi) continue;
                            const auto& q = passes[pj];
                            if (q.rt_count != 1u || q.rt_depth > 1u || q.rt_is_volume ||
                                q.width != p.width || q.height != p.height ||
                                ResolvePassRtFormat(q, 0u, false) != fmt) continue;
                            const uint64_t va = q.rt_vas[0] ? q.rt_vas[0] : q.rt_va;
                            if (va < 0x100000ull) continue;
                            if (q.rt_layer_stride && q.rt_layer_stride != stride) continue;
                            if (va < base) {
                                const uint64_t back = base - va;
                                if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                    reject_cube = true;
                                    break;
                                }
                                continue;
                            }
                            const uint64_t delta = va - base;
                            if ((delta % stride) != 0ull) continue;
                            const uint64_t slice = delta / stride;
                            if (slice >= 6ull && slice < 32ull) {
                                reject_cube = true;
                                break;
                            }
                            if (slice < 6ull) faces |= (1u << slice);
                        }
                        if (!reject_cube && faces == 0x3fu) {
                            // Also verify rt_pool_ holds no predecessor slice or slice >= 6.
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                const auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < 0x100000ull ||
                                    rts.width != p.width || rts.height != p.height ||
                                    rts.vk_fmt != fmt) continue;
                                if (rts.rt_va < base) {
                                    const uint64_t back = base - rts.rt_va;
                                    if ((back % stride) == 0ull && (back / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                } else {
                                    const uint64_t delta = rts.rt_va - base;
                                    if ((delta % stride) == 0ull && (delta / stride) >= 6ull && (delta / stride) < 32ull) {
                                        reject_cube = true;
                                        break;
                                    }
                                }
                            }
                        }
                    }
                }
                if (!reject_cube && faces == 0x3fu) {
                    if (side < 16u || !try_promote_parent_cube(base, side, fmt)) {
                        const int vs = FindOrAllocVolSlot(base, side, side, 1u, 3u, fmt, stride);
                        if (vs >= 0 && !vol_pool_[vs].layer_stride) vol_pool_[vs].layer_stride = stride;
                    }
                    continue;
                }
            }
        }
        uint32_t active_rt_cnt = 0u;
        const uint32_t rcnt_lim = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        for (uint32_t r = 0u; r < rcnt_lim; ++r) {
            const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            if (rva != 0ull) ++active_rt_cnt;
        }
        if (p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 64u) {
            (void)FindOrAllocVolSlot(p.rt_va, p.width, p.height, p.rt_depth, 2u, p0_fmt);
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth == 6u &&
                   side >= 4u && side <= 512u) {
            // Keep the existing-cube check inside this branch so an already-allocated cubemap
            // never falls through to the generic rt_depth>=2 (tex_type=5) branch and shadows itself.
            if (!va_in_existing_cube(p.rt_va)) {
                const VkFormat pfmt = p0_fmt;
                if (side < 16u || !try_promote_parent_cube(p.rt_va, side, pfmt)) {
                    const int vs = FindOrAllocVolSlot(p.rt_va, side, side, 1u, 3u, pfmt, p.rt_layer_stride);
                    if (vs >= 0) {
                        if (p.rt_layer_stride) vol_pool_[vs].layer_stride = p.rt_layer_stride;
                        if (vol_pool_[vs].layer_stride == 0ull) {
                            uint32_t nm = 1u;
                            if (side >= 16u) {
                                for (uint32_t d = side; d > 1u && nm < 8u; d >>= 1) ++nm;
                            }
                            TegraMipLevelInfo tmi[16]{};
                            size_t pstride_sz = 0u;
                            ComputeTegraMipLayout(side, side, 1u, 1u, 1u, SurfaceFormatBpp(pfmt),
                                                  16u, 1u, 0u, nm, false, tmi, &pstride_sz);
                            if (pstride_sz > 0u) {
                                vol_pool_[vs].layer_stride = static_cast<uint64_t>(pstride_sz);
                            } else if (side == 128u) {
                                vol_pool_[vs].layer_stride = 0x16000ull;
                            }
                        }
                        if (side >= 16u) {
                            retire_sub_cubes(vs, p.rt_va, side, vol_pool_[vs].layer_stride);
                        }
                    }
                }
            }
        } else if (!p.rt_is_volume && active_rt_cnt == 1u && p.rt_depth >= 2u && p.rt_depth <= 64u &&
                   p.width <= 1024u && p.height <= 1024u) {
            if (!va_in_existing_vol(p.rt_va)) {
                (void)FindOrAllocVolSlot(p.rt_va, p.width, p.height, p.rt_depth, 5u, p0_fmt);
            }
        }
    }

    // Discover per-layer VA stride for compute/IBL/MRT 2D-Array & Cubemap volumes rendered by graphics passes
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        auto& vl = vol_pool_[vs];
        vl.layer_used_mask = 0;
        vl.mip_written_mask = 0;
        if (vl.tex_type != 5u || vl.depth < 2u || vl.layer_views[0] == VK_NULL_HANDLE || vl.layer_stride != 0) continue;
        for (size_t pi = 0; pi < passes.size(); ++pi) {
            const auto& p = passes[pi];
            if (p.width != vl.width || p.height != vl.height) continue;
            const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
            bool found_stride = false;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
                if (rva != vl.gpu_va) continue;
                if (r == 0u && p.rt_layer_stride >= 0x1000u && p.rt_layer_stride <= 32u * 1024u * 1024u) {
                    vl.layer_stride = p.rt_layer_stride;
                    found_stride = true;
                    break;
                }
                if (r + 1u < rcnt && p.rt_vas[r + 1u] > rva &&
                    (p.rt_vas[r + 1u] - rva) <= 32ull * 1024 * 1024 &&
                    ResolvePassRtFormat(p, r + 1u, false) == vl.format) {
                    vl.layer_stride = p.rt_vas[r + 1u] - rva;
                    found_stride = true;
                    break;
                }
                if (r == 0u && pi + 1u < passes.size()) {
                    const auto& pn = passes[pi + 1u];
                    const uint64_t nva = (pn.rt_vas[0] != 0) ? pn.rt_vas[0] : pn.rt_va;
                    if (pn.width == vl.width && pn.height == vl.height &&
                        nva > vl.gpu_va && (nva - vl.gpu_va) <= 32ull * 1024 * 1024) {
                        vl.layer_stride = nva - vl.gpu_va;
                        found_stride = true;
                        break;
                    }
                }
            }
            if (found_stride) break;
        }
        if (vl.layer_stride == 0 && vl.width == 128u && vl.height == 128u && vl.array_layers == 6u) {
            vl.layer_stride = 0x16000ull;
        }
    }
    auto matches_vol_layer = [&](uint64_t rva, const PassBatch& pass, uint32_t attachment) {
        const auto target = FindVolumeTarget(rva, pass, attachment);
        if (target.slot < 0) return false;
        vol_pool_[target.slot].last_used_frame = cur_rt_frame;
        return true;
    };

    auto norm_rt_dim = [](uint32_t& w, uint32_t& h) {
        if (w == 0u) w = kRtWidth;
        if (h == 0u) h = kRtHeight;
        if (w > kMaxRtDimW) w = kMaxRtDimW;
        if (h > kMaxRtDimH) h = kMaxRtDimH;
    };
    const bool blit_wsi = BlitsPresent();
    // Per-frame 512-bucket chained hash index over rt_pool_[0..rt_pool_active_-1] so find_or_alloc_rt
    // avoids O(903) linear scans per pass (~135k iterations/frame) while staying 100% in sync.
    int16_t rt_ht_head[512];
    int16_t rt_ht_next[kMaxRtSlots];
    auto rt_ht_bucket = [](uint64_t va) -> uint32_t {
        return static_cast<uint32_t>(((va >> 12) ^ (va >> 21)) & 511u);
    };
    auto rt_ht_rebuild = [&]() {
        std::memset(rt_ht_head, -1, sizeof(rt_ht_head));
        for (int32_t si = static_cast<int32_t>(rt_pool_active_) - 1; si >= 0; --si) {
            const uint64_t rva_i = rt_pool_[si].rt_va;
            if (rva_i != 0 && rt_pool_[si].image != VK_NULL_HANDLE) {
                const uint32_t b = rt_ht_bucket(rva_i);
                rt_ht_next[si] = rt_ht_head[b];
                rt_ht_head[b] = static_cast<int16_t>(si);
            } else {
                rt_ht_next[si] = -1;
            }
        }
    };
    rt_ht_rebuild();
    uint32_t rt_free_hint = 1u;
    auto find_or_alloc_rt = [&](uint64_t rva, uint32_t w, uint32_t h, VkFormat want_fmt) -> int {
        if (rva == 0 || (!blit_wsi && rva == swapchain_rt_va_)) return -1;
        norm_rt_dim(w, h);
        if (want_fmt == VK_FORMAT_UNDEFINED) want_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const uint64_t est_bytes = static_cast<uint64_t>(w) * h * vk_fmt_bpp(want_fmt);
        for (int16_t hs = rt_ht_head[rt_ht_bucket(rva)]; hs >= 0; hs = rt_ht_next[hs]) {
            const uint32_t s = static_cast<uint32_t>(hs);
            if (rt_pool_[s].rt_va == rva && rt_pool_[s].image != VK_NULL_HANDLE &&
                rt_pool_[s].width == w && rt_pool_[s].height == h) {
                if (RtVkFmtCompatible(rt_pool_[s].vk_fmt, rt_pool_[s].is_srgb, want_fmt)) {
                    if (tegra::IsVkFormatSrgb(want_fmt) && !rt_pool_[s].is_srgb && s >= 1u) {
                        if (!EnsureRtSlotSize(s, w, h, want_fmt)) {
                            return static_cast<int>(kMaxRtSlots - 1u);
                        }
                        rt_pool_[s].rt_va = rva;
                        rt_pool_[s].tex.gpu_va = rva;
                        rt_pool_[s].tex_unorm.gpu_va = rva;
                        rt_pool_[s].tex_srgb.gpu_va = rva;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                        rt_pool_[s].tex_r32_uint.gpu_va = rva;
                    }
                    rt_pool_[s].last_used_frame = cur_rt_frame;
                    rt_pool_[s].cpu_seeded_storage = false;
                    rt_pool_[s].cpu_seed_dirty = false;
                    return static_cast<int>(s);
                }
            }
        }
        int free_slot = -1;
        for (uint32_t s = rt_free_hint; s < rt_pool_active_; ++s) {
            if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                free_slot = static_cast<int>(s);
                rt_free_hint = s + 1u;
                break;
            }
        }
        if (free_slot < 0 && rt_free_hint > 1u) {
            for (uint32_t s = 1u; s < rt_free_hint && s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_va == 0 && rt_pool_[s].image == VK_NULL_HANDLE) {
                    free_slot = static_cast<int>(s);
                    rt_free_hint = s + 1u;
                    break;
                }
            }
        }
        uint32_t s = kMaxRtSlots;
        if (free_slot >= 0) {
            s = static_cast<uint32_t>(free_slot);
        } else if (rt_pool_active_ < kMaxRtSlots - 11u) {
            s = rt_pool_active_++;
        } else {
            // Prefer quiescent transients when every slot has an owner.
            uint64_t oldest = UINT64_MAX;
            uint64_t oldest_compact = UINT64_MAX;
            uint32_t compact = kMaxRtSlots;
            for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                const auto& prior = rt_pool_[cand];
                if (prior.last_used_frame + kFramesInFlight >= cur_rt_frame) continue;
                if (prior.CompactGpuResult()) {
                    if (prior.last_used_frame < oldest_compact) {
                        oldest_compact = prior.last_used_frame;
                        compact = cand;
                    }
                } else if (prior.last_used_frame < oldest) {
                    oldest = prior.last_used_frame;
                    s = cand;
                }
            }
            if (s == kMaxRtSlots) s = compact;
            if (s < kMaxRtSlots) RetireRtSlot(s, rt_pool_[s].last_used_frame);
        }
        if (s < kMaxRtSlots - 11u) {
            // Retire superseded dynamic-resolution copies matching or VA-overlapping this large RT
            // (unused since F-2, preserving F-1 temporal history while draining shifted DRS allocations).
            const bool new_large = (w > 256u || h > 256u);
            const uint64_t new_end = rva + est_bytes;
            for (uint32_t old = 1u; old < rt_pool_active_; ++old) {
                if (old == s) continue;
                const auto& osl = rt_pool_[old];
                if (osl.image == VK_NULL_HANDLE || osl.rt_va == 0 || osl.last_used_frame + 1ull >= cur_rt_frame) continue;
                const bool same_va_diff_sz =
                    (osl.rt_va == rva &&
                     (osl.width != w || osl.height != h || !RtVkFmtCompatible(osl.vk_fmt, osl.is_srgb, want_fmt)));
                bool va_overlap = false;
                if (!same_va_diff_sz && new_large && (osl.width > 256u || osl.height > 256u) &&
                    osl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_end = osl.rt_va + static_cast<uint64_t>(osl.width) * osl.height * vk_fmt_bpp(osl.vk_fmt);
                    va_overlap = (osl.rt_va < new_end && old_end > rva);
                }
                if (same_va_diff_sz || va_overlap) {
                    RetireRtSlot(old, osl.last_used_frame);
                }
            }
            // Unlink any stale non-matching vol_pool_ slot (e.g. a recycled 64x64 cubemap) sitting at this 2D RT VA.
            for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                auto& ovl = vol_pool_[ovs];
                if (ovl.image == VK_NULL_HANDLE || ovl.gpu_va != rva || ovl.last_used_frame + 1ull >= cur_rt_frame) continue;
                ovl.gpu_va = 0ull;
            }
            if (EnsureRtSlotSize(s, w, h, want_fmt)) {
                rt_pool_[s].rt_va = rva;
                rt_pool_[s].ever_rendered = false;
                rt_pool_[s].used_this_frame = false;
                rt_pool_[s].cpu_seeded_storage = false;
                rt_pool_[s].cpu_seed_dirty = false;
                rt_pool_[s].cpu_seed_frame = 0;
                rt_pool_[s].cpu_seed_bytes = 0;
                rt_pool_[s].last_used_frame = cur_rt_frame;
                rt_pool_[s].last_render_frame = 0;
                rt_pool_[s].tex.gpu_va = rva;
                rt_pool_[s].tex_unorm.gpu_va = rva;
                rt_pool_[s].tex_srgb.gpu_va = rva;
                rt_pool_[s].tex_e5b9g9r9.gpu_va = rva;
                rt_pool_[s].tex_r32_uint.gpu_va = rva;
                rt_ht_rebuild();
                return static_cast<int>(s);
            }
        }
        return static_cast<int>(kMaxRtSlots - 1u);
    };
    swapchain_drawn_w_ = 0;
    swapchain_drawn_h_ = 0;
    uint32_t max_pass_w = 0;
    uint32_t max_pass_h = 0;
    for (int pi = static_cast<int>(passes.size()) - 1; pi >= 0; --pi) {
        auto& p = passes[pi];
        if (p.width < 1u || p.height < 1u) continue;
        if (p.draw_count == 0 && !p.clear_on_load && p.rt_clear_mask == 0 && p.clear_rect_count == 0u) continue;
        if (p.width <= 4096u && p.height <= 4096u) {
            if (p.width > max_pass_w) max_pass_w = p.width;
            if (p.height > max_pass_h) max_pass_h = p.height;
        }
        const uint32_t rcnt = (p.rt_count >= 1u && p.rt_count <= 8u) ? p.rt_count : 1u;
        // Track actual drawn viewport extent on swapchain_rt_va_ so titles that draw a smaller
        // resolution (e.g. 2560x1440 or 2880x1620) into a 3840x2160 RT blit the exact drawn area
        // even if PresentClientBuffer omits shown_size.
        if (swapchain_rt_va_ != 0 && p.draw_count > 0) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 == swapchain_rt_va_) {
                for (uint32_t di = p.first_draw; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                    const auto& st = draw_res[di].State();
                    if (!st.has_viewport) continue;
                    const float x1_f = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                    const float y0_f = st.vp_y;
                    const float y1_f = st.vp_y + st.vp_h;
                    const float ymax_f = (y0_f > y1_f) ? y0_f : y1_f;
                    const uint32_t ex_w = (x1_f > 0.5f) ? static_cast<uint32_t>(x1_f + 0.5f) : 0u;
                    const uint32_t ex_h = (ymax_f > 0.5f) ? static_cast<uint32_t>(ymax_f + 0.5f) : 0u;
                    if (ex_w > swapchain_drawn_w_) swapchain_drawn_w_ = ex_w;
                    if (ex_h > swapchain_drawn_h_) swapchain_drawn_h_ = ex_h;
                }
            }
        }
        // Unpad 2D RTs whose Maxwell3D width/height were rounded up to a Tegra 64B GOB
        // (e.g. 32x32 R8_UNORM auto-exposure RT arriving as 64x32, or dynamic-res 2095x1179
        // scene RTs arriving as 2096x1179 across both multi-draw MRT and single-draw passes).
        // Applying this consistently across single-draw, multi-draw, and MRT passes prevents
        // splitting one guest RT VA into two mismatched Vulkan images (e.g. 2096x1179 vs 2095x1179).
        if (p.draw_count >= 1u && !p.rt_is_volume && p.rt_depth <= 1u &&
            p.first_draw < draw_res.size() && draw_res[p.first_draw].State().has_viewport) {
            const uint64_t rva0 = (p.rt_vas[0] != 0) ? p.rt_vas[0] : p.rt_va;
            if (rva0 != 0 && rva0 != swapchain_rt_va_ && !matches_vol_layer(rva0, p, 0u)) {
                const auto& st0 = draw_res[p.first_draw].State();
                const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
                const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                          ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                           (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
                if (vp_at_origin) {
                    const VkFormat want_fmt0 = ResolvePassRtFormat(p, 0u, false);
                    uint32_t lw = p.width, lh = p.height;
                    logical_rt_dims(p, vk_fmt_bpp(want_fmt0), &lw, &lh);
                    if (lw != p.width || lh != p.height) {
                        bool all_fit = true;
                        const DrawRenderState* prev_st = draw_res[p.first_draw].state;
                        uint32_t prev_dgen = st0.dyn_state_gen;
                        for (uint32_t di = p.first_draw + 1u; di < p.first_draw + p.draw_count && di < draw_res.size(); ++di) {
                            const auto& dr = draw_res[di];
                            if (dr.state != nullptr && dr.state == prev_st) continue;
                            prev_st = dr.state;
                            const auto& st = dr.State();
                            if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                            prev_dgen = st.dyn_state_gen;
                            if (!st.has_viewport) continue;
                            const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                            const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                            if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                                all_fit = false;
                                break;
                            }
                        }
                        if (all_fit) {
                            const uint32_t orig_w = p.width;
                            const uint32_t orig_h = p.height;
                            p.width = lw;
                            p.height = lh;
                            for (int pj = pi - 1; pj >= 0; --pj) {
                                auto& prev = passes[pj];
                                const uint64_t prva0 = (prev.rt_vas[0] != 0) ? prev.rt_vas[0] : prev.rt_va;
                                if (prva0 != rva0) continue;
                                if (prev.draw_count != 0) break;
                                if (prev.width == orig_w && prev.height == orig_h &&
                                    !prev.rt_is_volume && prev.rt_depth <= 1u &&
                                    (prev.clear_on_load || prev.rt_clear_mask != 0 || prev.clear_rect_count > 0u)) {
                                    prev.width = lw;
                                    prev.height = lh;
                                }
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t r = 0; r < rcnt; ++r) {
            const uint64_t rva = (r == 0 && p.rt_vas[0] == 0) ? p.rt_va : p.rt_vas[r];
            const VkFormat want_fmt = ResolvePassRtFormat(p, r, rva == swapchain_rt_va_);
            if (rva != 0 && (blit_wsi || rva != swapchain_rt_va_) && !matches_vol_layer(rva, p, r)) {
                (void)find_or_alloc_rt(rva, p.width, p.height, want_fmt);
            }
        }
    }
    // Pre-register RT destinations of GPU-to-GPU image copies (e.g. Fermi2D blit from a 4x1
    // auto-exposure reduction RT into a 1x1 sampled texture that is never itself a 3D RT).
    if (gpu_copies != nullptr) {
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w == 0u || gp.dst_h == 0u) continue;
            int src_s = -1;
            VkFormat src_vk_fmt = VK_FORMAT_UNDEFINED;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                if (rt_pool_[s].rt_va == gp.src_va && rt_pool_[s].image != VK_NULL_HANDLE) {
                    src_s = static_cast<int>(s);
                    src_vk_fmt = rt_pool_[s].vk_fmt;
                    break;
                }
            }
            if (src_s < 0) {
                for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].gpu_va == gp.src_va && vol_pool_[vs].image != VK_NULL_HANDLE) {
                        src_s = static_cast<int>(vs);
                        src_vk_fmt = vol_pool_[vs].format;
                        break;
                    }
                }
            }
            if (src_s < 0) {
                // If src is not a GPU RT/volume/depth (e.g. CPU-written decoded video surface,
                // including 1920x1080 BGRA8 where DMA dst_w is in bytes = 7680 > kMaxRtDimW)
                // and Stage 1 performed the copy on CPU into guest RAM at dst_va, unlink any
                // stale RT/volume slot at dst_va that was not rendered this frame so tex_cache_
                // uploads the fresh CPU-copied pixels instead of sampling a stale RT.
                bool src_is_depth = false;
                for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                    if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.src_va) {
                        src_is_depth = true;
                        break;
                    }
                }
                if (!src_is_depth && gp.dst_va != swapchain_rt_va_) {
                    bool unlinked_dst = false;
                    for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                        auto& sl = rt_pool_[s];
                        if (sl.image != VK_NULL_HANDLE && sl.rt_va == gp.dst_va &&
                            sl.last_render_frame < cur_rt_frame) {
                            sl.rt_va = 0;
                            sl.ever_rendered = false;
                            sl.tex.gpu_va = 0;
                            sl.tex_unorm.gpu_va = 0;
                            sl.tex_srgb.gpu_va = 0;
                            sl.tex_e5b9g9r9.gpu_va = 0;
                            sl.tex_r32_uint.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image != VK_NULL_HANDLE && vl.gpu_va == gp.dst_va &&
                            vl.last_used_frame < cur_rt_frame) {
                            vl.gpu_va = 0;
                            vl.tex.gpu_va = 0;
                            unlinked_dst = true;
                        }
                    }
                    if (unlinked_dst) {
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        const uint64_t approx_sz = std::max<uint64_t>(
                            static_cast<uint64_t>(gp.dst_w) * gp.dst_h * 4ull, 4096ull);
                        const std::pair<uint64_t, uint64_t> dst_rng{gp.dst_va, approx_sz};
                        tex_cache_.InvalidateRanges(&dst_rng, 1u);
                    }
                }
                continue;
            }
            if (gp.dst_w > kMaxRtDimW || gp.dst_h > kMaxRtDimH) continue;
            VkFormat dst_fmt = (gp.dst_rt_fmt != 0u) ? tegra::RenderTargetFormatToVk(gp.dst_rt_fmt) : VK_FORMAT_UNDEFINED;
            if (dst_fmt == VK_FORMAT_UNDEFINED) dst_fmt = src_vk_fmt;
            (void)find_or_alloc_rt(gp.dst_va, gp.dst_w, gp.dst_h, dst_fmt);
        }
    }
    if (max_pass_w > depth_width_ || max_pass_h > depth_height_) {
        EnsureDefaultDepthSize(max_pass_w, max_pass_h);
    }
    const uint64_t t_rt_alloc = prof_tex ? TexProfNowNs() : 0ull;
    // Unpad GOB-padded non-square dynamic-resolution depth buffers (e.g. 864x480 -> 854x480, 432x240 -> 427x240)
    // to match their logical draw viewports so normalized-UV depth sampling in deferred/sky/AO passes aligns 1:1
    // with unpadded color RTs instead of sampling cleared padding texels along the right/bottom edge.
    for (size_t pi = 0; pi < passes.size(); ++pi) {
        auto& p = passes[pi];
        if (p.zeta_va == 0 || p.zeta_layers > 1u || p.draw_count == 0u ||
            p.first_draw >= draw_res.size() || !draw_res[p.first_draw].State().has_viewport) {
            continue;
        }
        const uint32_t zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        const uint32_t zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 64u || zh < 64u || (zw == zh && zw >= 512u)) continue;
        const auto& st0 = draw_res[p.first_draw].State();
        const float fvw = (st0.vp_w < 0.0f) ? -st0.vp_w : st0.vp_w;
        const float fvh = (st0.vp_h < 0.0f) ? -st0.vp_h : st0.vp_h;
        const bool vp_at_origin = (st0.vp_x >= -0.5f && st0.vp_x <= 0.5f) &&
                                  ((st0.vp_y >= -0.5f && st0.vp_y <= 0.5f) ||
                                   (st0.vp_y >= fvh - 0.5f && st0.vp_y <= fvh + 0.5f));
        if (!vp_at_origin) continue;
        const uint32_t vw = static_cast<uint32_t>(fvw + 0.5f);
        const uint32_t vh = static_cast<uint32_t>(fvh + 0.5f);
        const uint32_t vw_gob = ((vw + 15u) / 16u) * 16u;
        const uint32_t vh_gob = ((vh + 7u) / 8u) * 8u;
        const uint32_t lw = (vw >= 4u && vw < zw && zw <= vw_gob) ? vw : zw;
        const uint32_t lh = (vh >= 4u && vh < zh && zh <= vh_gob) ? vh : zh;
        if (lw == zw && lh == zh) continue;
        bool all_fit = true;
        for (size_t pj = 0; pj < passes.size() && all_fit; ++pj) {
            const auto& q = passes[pj];
            if (q.zeta_va != p.zeta_va) continue;
            const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
            const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
            if (qzw != zw || qzh != zh) continue;
            const DrawRenderState* prev_st = nullptr;
            uint32_t prev_dgen = 0u;
            for (uint32_t di = q.first_draw; di < q.first_draw + q.draw_count && di < draw_res.size(); ++di) {
                const auto& dr = draw_res[di];
                if (dr.state != nullptr && dr.state == prev_st) continue;
                prev_st = dr.state;
                const auto& st = dr.State();
                if (st.dyn_state_gen != 0u && st.dyn_state_gen == prev_dgen) continue;
                prev_dgen = st.dyn_state_gen;
                if (!st.has_viewport) continue;
                const float x1 = st.vp_x + ((st.vp_w < 0.0f) ? -st.vp_w : st.vp_w);
                const float y1 = (st.vp_y > st.vp_y + st.vp_h) ? st.vp_y : (st.vp_y + st.vp_h);
                if (x1 > static_cast<float>(lw) + 0.5f || y1 > static_cast<float>(lh) + 0.5f) {
                    all_fit = false;
                    break;
                }
            }
        }
        if (all_fit) {
            for (auto& q : passes) {
                if (q.zeta_va != p.zeta_va) continue;
                const uint32_t qzw = q.zeta_width >= 16u ? q.zeta_width : q.width;
                const uint32_t qzh = q.zeta_height >= 16u ? q.zeta_height : q.height;
                if (qzw == zw && qzh == zh) {
                    q.zeta_width = static_cast<uint16_t>(lw);
                    q.zeta_height = static_cast<uint16_t>(lh);
                }
            }
        }
    }
    if (gpu_copies != nullptr) {
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.src_va == gp.dst_va) continue;
            uint32_t sw = 0, sh = 0, dw = 0, dh = 0;
            for (const auto& q : passes) {
                if (q.zeta_va == gp.src_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    sw = q.zeta_width;
                    sh = q.zeta_height;
                }
                if (q.zeta_va == gp.dst_va && q.zeta_width >= 16u && q.zeta_height >= 16u) {
                    dw = q.zeta_width;
                    dh = q.zeta_height;
                }
            }
            if (sw > 0u && dw > 0u && (sw != dw || sh != dh)) {
                const uint32_t sc = GobPaddedDimScore(sw, sh, dw, dh, 4u);
                if (sc < 256u) {
                    const uint32_t tw = sw < dw ? sw : dw;
                    const uint32_t th = sh < dh ? sh : dh;
                    for (auto& q : passes) {
                        if ((q.zeta_va == gp.src_va && q.zeta_width == sw && q.zeta_height == sh) ||
                            (q.zeta_va == gp.dst_va && q.zeta_width == dw && q.zeta_height == dh)) {
                            q.zeta_width = static_cast<uint16_t>(tw);
                            q.zeta_height = static_cast<uint16_t>(th);
                        }
                    }
                }
            }
        }
    }
    // Persist depth_pool_ slots across frames (by zeta_va) so the 38 MiB 3072x3072x3 sun shadow array
    // is NEVER destroyed and re-allocated when pass order shifts!
    for (uint32_t s = 0; s < depth_pool_active_; ++s) {
        depth_pool_[s].layer_used_mask = 0;
    }
    DepthPlan<kMaxDepthSlots> depth_plan;
    for (auto& p : passes) {
        if (p.zeta_va == 0) continue;
        uint32_t zw = p.zeta_width >= 16u ? p.zeta_width : p.width;
        uint32_t zh = p.zeta_height >= 16u ? p.zeta_height : p.height;
        if (zw < 16u) zw = kDefaultRtDimW;
        if (zh < 16u) zh = kDefaultRtDimH;
        if (zw > 4096u) zw = 4096u;
        if (zh > 4096u) zh = 4096u;
        uint32_t zl = p.zeta_layers >= 1u ? p.zeta_layers : 1u;
        if (static_cast<uint32_t>(p.zeta_layer) + 1u > zl) zl = static_cast<uint32_t>(p.zeta_layer) + 1u;
        if (!p.rt_is_volume && p.rt_depth >= 2u && p.rt_depth <= 8u && p.rt_depth > zl) zl = p.rt_depth;
        int found = -1;
        // 0. Match any pre-registered GPU multi-layer / multi-mip depth array (e.g. 512x512x101 4-mip Z16 static world shadows
        //    or 1600x1600x3 D16 CSM cascades)
        for (uint32_t s = 0; s < depth_pool_active_; ++s) {
            const auto& dl = depth_pool_[s];
            if ((dl.vk_fmt == VK_FORMAT_D16_UNORM || dl.layers > 8u || dl.mip_levels > 1u) && dl.layer_stride > 0 &&
                p.zeta_va >= dl.zeta_va &&
                p.zeta_va < dl.zeta_va + static_cast<uint64_t>(dl.layers) * dl.layer_stride) {
                const uint64_t diff = p.zeta_va - dl.zeta_va;
                const uint32_t lyr = static_cast<uint32_t>(diff / dl.layer_stride);
                const uint32_t rem = static_cast<uint32_t>(diff % dl.layer_stride);
                for (uint32_t m = 0; m < dl.mip_levels && m < 8u; ++m) {
                    const uint32_t mw = (dl.width >> m) > 0u ? (dl.width >> m) : 1u;
                    const uint32_t mh = (dl.height >> m) > 0u ? (dl.height >> m) : 1u;
                    if (rem == dl.mip_offsets[m] && zw == mw && zh == mh) {
                        p.zeta_va = dl.zeta_va;
                        p.zeta_layer = static_cast<uint16_t>(lyr);
                        p.zeta_mip = static_cast<uint8_t>(m);
                        found = static_cast<int>(s);
                        break;
                    }
                }
                if (found >= 0) break;
            }
        }
        const VkFormat want_dfmt = (p.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
        // First merge square depth-only sub-layer VAs (e.g. CSM cascades 1 & 2 bound at base + 0x1200000) into
        // an already-active parent shadow array slot on this frame before matching any stale standalone slot.
        // Require zw == zh so non-square screen depth copy targets (e.g. 1920x1080) are never merged as layers.
        if (found < 0 && !p.HasAnyColorRt() && zw >= 1024u && zh >= 1024u && zw == zh) {
            for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                if (depth_pool_[s].last_used_frame == cur_rt_frame &&
                    depth_pool_[s].width == zw && depth_pool_[s].height == zh &&
                    depth_pool_[s].vk_fmt == want_dfmt &&
                    p.zeta_va > depth_pool_[s].zeta_va) {
                    const uint64_t diff = p.zeta_va - depth_pool_[s].zeta_va;
                    if (diff < 0x100000ull || diff > 64ull * 1024 * 1024) continue;
                    if (depth_pool_[s].layer_stride == 0 && diff <= 32ull * 1024 * 1024) {
                        depth_pool_[s].layer_stride = diff;
                    }
                    if (depth_pool_[s].layer_stride != 0 && (diff % depth_pool_[s].layer_stride) == 0) {
                        const uint64_t lyr = (diff / depth_pool_[s].layer_stride) + p.zeta_layer;
                        if (lyr < 8ull) {
                            p.zeta_va = depth_pool_[s].zeta_va;
                            p.zeta_layer = static_cast<uint16_t>(lyr);
                            if (static_cast<uint32_t>(lyr) + 1u > zl) zl = static_cast<uint32_t>(lyr) + 1u;
                            found = static_cast<int>(s);
                            break;
                        }
                    }
                }
            }
        }
        for (uint32_t s = 0; found < 0 && s < depth_pool_active_; ++s) {
            if (depth_pool_[s].zeta_va == p.zeta_va &&
                depth_pool_[s].width == zw && depth_pool_[s].height == zh &&
                depth_pool_[s].vk_fmt == want_dfmt) {
                found = static_cast<int>(s);
                break;
            }
            if (!p.HasAnyColorRt() && zw >= 1024u && zh >= 1024u && zw == zh &&
                depth_pool_[s].width == zw && depth_pool_[s].height == zh &&
                depth_pool_[s].vk_fmt == want_dfmt &&
                p.zeta_va > depth_pool_[s].zeta_va) {
                const uint64_t diff = p.zeta_va - depth_pool_[s].zeta_va;
                if (depth_pool_[s].layer_stride == 0 && diff >= 0x100000ull && diff <= 32ull * 1024 * 1024) {
                    depth_pool_[s].layer_stride = diff;
                }
                if (depth_pool_[s].layer_stride != 0 && (diff % depth_pool_[s].layer_stride) == 0) {
                    const uint64_t lyr = (diff / depth_pool_[s].layer_stride) + p.zeta_layer;
                    if (lyr < 8ull) {
                        p.zeta_va = depth_pool_[s].zeta_va;
                        p.zeta_layer = static_cast<uint16_t>(lyr);
                        if (static_cast<uint32_t>(lyr) + 1u > zl) zl = static_cast<uint32_t>(lyr) + 1u;
                        found = static_cast<int>(s);
                        break;
                    }
                }
            }
        }
        if (found >= 0) {
            auto& dl = depth_pool_[found];
            dl.last_used_frame = cur_rt_frame;
            if (dl.mip_levels == 1u && dl.layers <= 8u && dl.layer_mip_views.empty()) {
                const uint32_t nl = zl > dl.layers ? zl : dl.layers;
                if (!dl.image || dl.layers < nl)
                    depth_plan.Request(static_cast<uint32_t>(found), nl);
            }
        } else {
            // Retire superseded dynamic-resolution transient depths matching or VA-overlapping this depth
            const bool new_dp_large = (zw > 256u || zh > 256u);
            const uint64_t new_dp_bpp = (want_dfmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
            const uint64_t new_dp_end = p.zeta_va + static_cast<uint64_t>(zw) * zh * new_dp_bpp * zl;
            for (uint32_t old = 0u; old < depth_pool_active_; ++old) {
                const auto& odl = depth_pool_[old];
                if (odl.image == VK_NULL_HANDLE || odl.zeta_va == 0 ||
                    odl.mip_levels > 1u || !odl.layer_mip_views.empty() ||
                    (odl.vk_fmt == VK_FORMAT_D16_UNORM && (odl.layers > 1u || odl.layer_stride > 0ull)) ||
                    odl.last_used_frame >= cur_rt_frame) continue;
                const bool same_va_diff_shape =
                    (odl.zeta_va == p.zeta_va &&
                     (odl.width != zw || odl.height != zh || odl.vk_fmt != want_dfmt));
                bool va_overlap = false;
                if (!same_va_diff_shape && new_dp_large && (odl.width > 256u || odl.height > 256u) &&
                    odl.last_used_frame + 2ull < cur_rt_frame) {
                    const uint64_t old_bpp = (odl.vk_fmt == VK_FORMAT_D16_UNORM) ? 2ull : 4ull;
                    const uint64_t old_dp_end = odl.zeta_va + static_cast<uint64_t>(odl.width) * odl.height * old_bpp * odl.layers;
                    va_overlap = (odl.zeta_va < new_dp_end && old_dp_end > p.zeta_va);
                }
                if (same_va_diff_shape || va_overlap) {
                    RetireDepthSlot(old, odl.last_used_frame);
                }
            }
            constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                depth_pool_[s].zeta_va = p.zeta_va;
                depth_pool_[s].layer_stride = 0;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                // Publish only the guest identity while discovering layers.
                // No image binding can escape until Apply below.
                depth_pool_[s].width = zw;
                depth_pool_[s].height = zh;
                depth_pool_[s].vk_fmt = want_dfmt;
                depth_plan.Request(s, zl);
            }
        }
    }
    depth_plan.Apply([&](uint32_t s) {
        return depth_pool_[s].width * depth_pool_[s].height;
    }, [&](uint32_t s, uint32_t layers) {
        auto& dl = depth_pool_[s];
        if (!EnsureDepthSlot(s, dl.width, dl.height, layers, dl.vk_fmt)) {
            // Do not leave a slot with a guest identity but no backing.
            RetireDepthSlot(s, cur_rt_frame);
        }
    });
    // Pre-register depth_pool_ destinations of GPU-to-GPU depth copies/downsamples (e.g. 2095x1179 -> 368x202
    // Hi-Z occlusion depth target sampled by compute shaders without ever being bound as a 3D pass zeta_va).
    if (gpu_copies != nullptr) {
        constexpr uint32_t kMaxNormalDepthSlots = kMaxDepthSlots - 1u;
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::Fermi2DBlit && gp.kind != GpuCopyKind::DmaImageCopy) continue;
            if (gp.src_va == 0 || gp.dst_va == 0 || gp.dst_va == gp.src_va) continue;
            if (gp.dst_w < 16u || gp.dst_h < 16u || gp.dst_w > 4096u || gp.dst_h > 4096u) continue;
            int src_d = -1;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.src_va &&
                    depth_pool_[ds].vk_fmt == VK_FORMAT_D32_SFLOAT_S8_UINT) {
                    src_d = static_cast<int>(ds);
                    break;
                }
            }
            if (src_d < 0) continue;
            int dst_d = -1;
            for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
                if (depth_pool_[ds].image != VK_NULL_HANDLE && depth_pool_[ds].zeta_va == gp.dst_va &&
                    depth_pool_[ds].width == gp.dst_w && depth_pool_[ds].height == gp.dst_h) {
                    dst_d = static_cast<int>(ds);
                    depth_pool_[ds].last_used_frame = cur_rt_frame;
                    break;
                }
            }
            if (dst_d >= 0) continue;
            const uint32_t s = AcquireDepthSlot();
            if (s < kMaxNormalDepthSlots) {
                depth_pool_[s].zeta_va = gp.dst_va;
                depth_pool_[s].layer_stride = 0;
                depth_pool_[s].last_used_frame = cur_rt_frame;
                if (EnsureDepthSlot(s, gp.dst_w, gp.dst_h, 1u)) {
                    depth_pool_[s].tex.gpu_va = gp.dst_va;
                    depth_pool_[s].tex_array.gpu_va = gp.dst_va;
                }
            }
        }
    }

    auto flush_cb = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &upload_cb_;
        ctx_->LockQueue();
        const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
        ctx_->WaitFence(fence_);
        cb_open = false;
        tex_cache_.ResetStagingForSlot(cur_slot_);
    };
    auto flush_cb_async = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        // Defer submission into RecordAndSubmit's single vkQueueSubmit ({upload_cb_, primary_cb_}):
        // zero extra AGC submissions and zero CPU fence stalls!
        has_pending_upload_cb_ = true;
        cb_open = false;
    };

    // Per-frame direct-mapped TIC cache (4096 slots): epoch-stamped for zero memset cost
    struct TicFrameSlot {
        uint64_t pool_va;
        uint32_t tic_idx;
        uint32_t epoch;
        const CachedTexture* tex;
    };
    static TicFrameSlot s_tic_cache[4096];
    static uint32_t s_frame_cache_epoch = 0;
    struct TscFrameSlot {
        uint64_t pool_va;
        uint32_t tsc_idx;
        uint32_t epoch;
        uint64_t sampler;
    };
    static TscFrameSlot s_tsc_cache[1024];
    // SsboArena reaping and LRU trimming ran at the top of ResolveDrawTextures.

    struct SsboFrameSlot {
        uint64_t gva;
        uint64_t hva;
        uint32_t want_sz;
        uint32_t hsz;
        uint32_t epoch;
        uint32_t pool_epoch;
        uint8_t is_written;
        uint8_t probed;
    };
    static SsboFrameSlot s_ssbo_cache[1024];
    if (++s_frame_cache_epoch == 0) {
        std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
        std::memset(s_tsc_cache, 0, sizeof(s_tsc_cache));
        std::memset(s_ssbo_cache, 0, sizeof(s_ssbo_cache));
        s_frame_cache_epoch = 1;
    }

    const uint64_t t_rt_dep = prof_tex ? TexProfNowNs() : 0ull;
    const uint32_t prev_tex_gen = tex_cache_.Generation();
    tex_cache_.SetFrame(static_cast<uint32_t>(wsi_frames_presented_));
    if (tex_cache_.VramBytes() > tex_cache_.SoftVramBudgetBytes()) {
        tex_cache_.EvictIfNeeded();
    }
    if (tex_cache_.Generation() != prev_tex_gen) {
        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
    }
    const uint64_t t_evicted = TexProfNowNs();
    uint64_t const_join_ns = 0;
    if (overlap_const_with_compute) {
        JoinBgSsboRefresh();
    } else if (constants_ready) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        const_join_ns = TexProfNowNs() - cj0;
    }
    const uint64_t t_tex_rt = TexProfNowNs();
    deferred_cbufs_.clear();
    const bool parallel_def_cb = (translate_span_ts != nullptr && n >= 64u);
    job_parallel_def_cb_ = parallel_def_cb && !constants_ready;
    if (parallel_def_cb) {
        if (!constants_ready) PrepareDeferredConstants(draws, draw_res);
    } else {
        struct DefCbHashSlot {
            uint64_t gva;
            uint64_t host_va;
            uint32_t sz;
            uint32_t epoch;
        };
        static constexpr uint32_t kDefCbHashSlots = 4096u;
        static DefCbHashSlot s_def_cb_hash[kDefCbHashSlots];
        static uint32_t s_def_cb_epoch = 0;
        if (++s_def_cb_epoch == 0) {
            std::memset(s_def_cb_hash, 0, sizeof(s_def_cb_hash));
            s_def_cb_epoch = 1;
        }
        uint32_t def_last_pid = 0;
        const shader::CompiledPipeline* def_last_cp = nullptr;
        uint64_t def_last_gva[3][18]{};
        uint64_t def_last_hva[3][18]{};
        uint32_t def_last_sz[3][18]{};
        uint32_t ind_cnt = 0;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (dr.indirect_gpu_va != 0 && ind_cnt < kMaxIndirectDraws) {
                indirect_draw_buf_[ind_cnt++] = static_cast<uint32_t>(di);
            }
            if (d.pipeline_id == 0 || dr.cbufs == nullptr || dr.cbufs->owner_draw != di) continue;
            DrawCbufBlock* blk = dr.cbufs;
            const uint32_t pend0 = blk->guest_mask[0] & ~blk->valid_mask[0];
            const uint32_t pend1 = blk->guest_mask[1] & ~blk->valid_mask[1];
            const uint32_t pend2 = blk->guest_mask[2] & ~blk->valid_mask[2];
            if ((pend0 | pend1 | pend2) == 0u) continue;
            const shader::CompiledPipeline* cp = (d.pipeline_id == def_last_pid)
                                                     ? def_last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            def_last_pid = d.pipeline_id;
            def_last_cp = cp;
            if (cp == nullptr) continue;
            const uint32_t st_end = (pend2 != 0u) ? 3u : 2u;
            for (uint32_t st = 0; st < st_end; ++st) {
                uint32_t dm = (blk->guest_mask[st] & ~blk->valid_mask[st]) & cp->cbuf_need_mask[st];
                while (dm != 0) {
                    const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(dm));
                    dm &= dm - 1u;
                    auto& ce = blk->Entry(st, sl);
                    const uint64_t gva = ce.guest_va;
                    if (gva < 0x100000ull) continue;
                    uint32_t sz = ce.size ? ce.size : 256u;
                    const uint32_t need = cp->cbuf_need_sizes[st][sl];
                    if (need > 0 && need < sz) {
                        uint32_t al = (need + 255u) & ~255u;
                        if (al < 256u) al = 256u;
                        if (al < sz) sz = al;
                    }
                    if (gva == def_last_gva[st][sl] && sz <= def_last_sz[st][sl] && def_last_hva[st][sl] != 0) {
                        ce.host_va = def_last_hva[st][sl];
                        ce.size = def_last_sz[st][sl];
                        blk->valid_mask[st] |= (1u << sl);
                        continue;
                    }
                    const uint32_t hslot = static_cast<uint32_t>(((gva >> 8) * 0x9e3779b9u) >> 20) & (kDefCbHashSlots - 1u);
                    uint64_t hva = 0;
                    uint32_t hsz = sz;
                    bool hit = false;
                    for (uint32_t pr = 0; pr < 16u; ++pr) {
                        const uint32_t s = (hslot + pr) & (kDefCbHashSlots - 1u);
                        auto& he = s_def_cb_hash[s];
                        if (he.epoch == s_def_cb_epoch && he.gva == gva) {
                            if (he.sz >= sz) {
                                hva = he.host_va;
                                hsz = he.sz;
                            } else {
                                void* dcpu = nullptr;
                                if (ubo_ring_.AllocateSlot(cur_slot_, sz, 256u, &dcpu, &hva)) {
                                    deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                    he.host_va = hva;
                                    he.sz = sz;
                                    hsz = sz;
                                }
                            }
                            hit = true;
                            break;
                        }
                        if (he.epoch != s_def_cb_epoch) {
                            void* dcpu = nullptr;
                            if (ubo_ring_.AllocateSlot(cur_slot_, sz, 256u, &dcpu, &hva)) {
                                deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                                he = {gva, hva, sz, s_def_cb_epoch};
                                hsz = sz;
                            }
                            hit = true;
                            break;
                        }
                    }
                    if (!hit) {
                        void* dcpu = nullptr;
                        if (ubo_ring_.AllocateSlot(cur_slot_, sz, 256u, &dcpu, &hva)) {
                            deferred_cbufs_.push_back({gva, sz, static_cast<uint8_t*>(dcpu), hva});
                            hsz = sz;
                        }
                    }
                    if (hva != 0) {
                        ce.host_va = hva;
                        ce.size = hsz;
                        blk->valid_mask[st] |= (1u << sl);
                        def_last_gva[st][sl] = gva;
                        def_last_hva[st][sl] = hva;
                        def_last_sz[st][sl] = hsz;
                    }
                }
            }
        }
        indirect_draw_count_.store(ind_cnt, std::memory_order_relaxed);
    }

    if (!overlap_const_with_compute && translate_span_ts != nullptr) {
        size_t rw = 0;
        for (size_t k = 0; k < ro_ssbo_indices_.size(); ++k) {
            const uint32_t i = ro_ssbo_indices_[k];
            if (i >= ssbo_entries_.size() || ssbo_entries_[i].gpu_written) continue;
            auto& e = ssbo_entries_[i];
            if (e.last_used_frame + 30u < cur_frame32) {
                e.in_active_ro = false;
                continue;
            }
            ro_ssbo_indices_[rw++] = i;
            if (e.last_checked_frame != cur_frame32 && e.last_used_frame + 15u >= cur_frame32) {
                if (e.size >= 262144u && large_ssbo_count_ < kMaxLargeSsbos) {
                    large_ssbo_changed_[large_ssbo_count_].store(0, std::memory_order_relaxed);
                    large_ssbo_indices_[large_ssbo_count_++] = i;
                } else {
                    ssbo_refresh_indices_.push_back(i);
                }
            }
        }
        ro_ssbo_indices_.resize(rw);
    }
    dirty_pitch_count_ = 0;
    if (tex_cache_.HasDirtyPitchTracked()) {
        if (translate_span_ts != nullptr) {
            dirty_pitch_count_ = tex_cache_.CollectActiveDirtyPitchR8(
                dirty_pitch_jobs_, kMaxDirtyPitchJobs, fastmem_base, translate_va, user,
                HasDirtyPageTracking());
            for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                dirty_pitch_min_y_[fi].store(UINT32_MAX, std::memory_order_relaxed);
                dirty_pitch_max_y_[fi].store(0u, std::memory_order_relaxed);
            }
        } else {
            struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
            auto get_cb = [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<LazyCbCtx*>(u);
                (*c->fn)();
                return c->cb;
            };
            bool st_full = false;
            tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full);
            if (st_full && cb_open) {
                flush_cb();
                tex_cache_.RefreshAllDirtyPitchR8(get_cb, &lctx, fastmem_base, translate_va, user, &st_full);
            }
        }
    }
    // The serial resolver must finish all transfers in this dispatch.
    if (publish_geometry && !constants_ready) publish_geometry(user);
    const uint64_t t_tex_cb_col = prof_tex ? TexProfNowNs() : 0ull;
    const size_t prof_ro_cnt = ssbo_refresh_indices_.size();
    const uint32_t prof_lrg_cnt = large_ssbo_count_;
    uint32_t prof_ro_lt4k = 0u;
    size_t prof_vtx_n = pending_vtx_copies_.size();
    uint64_t prof_vtx_bytes = 0u;
    if (prof_tex) {
        for (const auto& vc : pending_vtx_copies_) prof_vtx_bytes += vc.sz;
        for (uint32_t ri : ssbo_refresh_indices_) {
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].size < 4096u) ++prof_ro_lt4k;
        }
        std::memset(job_prof_w0_ns_, 0, sizeof(job_prof_w0_ns_));
    }
    if (overlap_const_with_compute) {
        ssbo_refresh_indices_.clear();
        large_ssbo_count_ = 0;
    }
    bool constants_already_joined = false;
    job_prof_tex_ = prof_tex;
    if (job_parallel_def_cb_ || !pending_vtx_copies_.empty() || !deferred_cbufs_.empty() ||
        !ssbo_refresh_indices_.empty() || large_ssbo_count_ > 0 || dirty_pitch_count_ > 0) {
        if (constant_snapshot_active_) {
            const uint64_t cj0 = TexProfNowNs();
            FinishConstantSnapshot();
            const_join_ns += TexProfNowNs() - cj0;
            constants_already_joined = true;
        }
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        if (translate_span_ts != nullptr) {
            next_vtx_cp_.store(0, std::memory_order_relaxed);
            next_def_cb_.store(0, std::memory_order_relaxed);
            next_ssbo_ref_.store(0, std::memory_order_relaxed);
            large_copy_done_.store(0, std::memory_order_relaxed);
            job_ssbo_copy_bytes_.store(0, std::memory_order_relaxed);
            job_ssbo_skip_bytes_.store(0, std::memory_order_relaxed);
            DispatchWorkers(WorkerJobKind::CopyCbufsAndRefreshSsbos, kMaxWorkers);
            ssbo_copy_bytes_ += job_ssbo_copy_bytes_.load(std::memory_order_relaxed);
            ssbo_skip_bytes_ += job_ssbo_skip_bytes_.load(std::memory_order_relaxed);
            if (dirty_pitch_count_ > 0) {
                struct LazyCbCtx { decltype(ensure_cb)* fn; VkCommandBuffer cb; } lctx{&ensure_cb, upload_cb_};
                auto get_cb = [](void* u) -> VkCommandBuffer {
                    auto* c = static_cast<LazyCbCtx*>(u);
                    (*c->fn)();
                    return c->cb;
                };
                for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
                    const uint32_t mn = dirty_pitch_min_y_[fi].load(std::memory_order_relaxed);
                    const uint32_t mx = dirty_pitch_max_y_[fi].load(std::memory_order_relaxed);
                    bool st_full = false;
                    tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                  mn, mx, get_cb, &lctx, &st_full);
                    if (st_full && cb_open) {
                        flush_cb();
                        tex_cache_.FinishDirtyPitchR8(dirty_pitch_jobs_[fi].entry_idx, dirty_pitch_jobs_[fi].src,
                                                      mn, mx, get_cb, &lctx, &st_full);
                    }
                }
                dirty_pitch_count_ = 0;
            }
        } else {
            for (const auto& vc : pending_vtx_copies_) {
                if (vc.dst && vc.src && vc.sz > 0) std::memcpy(vc.dst, vc.src, vc.sz);
            }
            for (const auto& dc : deferred_cbufs_) {
                if (!dc.dst) continue;
                uint32_t done = 0;
                while (done < dc.sz) {
                    uint64_t contig = 0;
                    const uint64_t cpu = translate_span ? translate_span(dc.gva + done, &contig, user)
                                                        : translate_va(dc.gva + done, user);
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull) break;
                    const uint32_t rem = dc.sz - done;
                    const uint32_t take = (translate_span && contig > 0)
                                              ? (rem < contig ? rem : static_cast<uint32_t>(contig))
                                              : (rem < (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu))
                                                     ? rem
                                                     : (0x1000u - static_cast<uint32_t>((dc.gva + done) & 0xFFFu)));
                    std::memcpy(dc.dst + done, fastmem_base + cpu, take);
                    done += take;
                }
                if (done < dc.sz) std::memset(dc.dst + done, 0, dc.sz - done);
            }
        }
        pending_vtx_copies_.clear();
    }
    (void)gpu_copies;
    (void)dma_invals;
    // Build L1-resident bloom filters & compact active RT slot list BEFORE ResolveComputeDispatches
    // so both compute resolution and parallel graphics texture workers skip 95%+ of vol/rt/depth scans in 2 ns!
    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
    std::memset(vol_va_bloom_, 0, sizeof(vol_va_bloom_));
    std::memset(depth_va_bloom_, 0, sizeof(depth_va_bloom_));
    rt_live_count_ = 0;
    for (uint32_t s = 0; s < rt_pool_active_; ++s) {
        if (rt_pool_[s].rt_va != 0) {
            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
            BloomInsert(rt_va_bloom_, rt_pool_[s].rt_va);
        }
    }
    for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
        if (vol_pool_[vs].gpu_va != 0) {
            BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va);
            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                BloomInsert(vol_va_bloom_, vol_pool_[vs].gpu_va + 0x84000ull);
            }
        }
    }
    for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
        if (depth_pool_[ds].zeta_va != 0 && depth_pool_[ds].view != VK_NULL_HANDLE) {
            BloomInsert(depth_va_bloom_, depth_pool_[ds].zeta_va);
        }
    }
    RebuildImageRegistry();

    // Wait for Frame F-1 (prev_slot) before mutating ssbo_pool_ or diffing GPU-written SSBOs for Frame F:
    // Guest CPU is blocked inside PresentClientBuffer here, so committing staged single-buffered RO SSBO
    // deltas and draining Frame F-1 GPU readbacks is free of both GPU and CPU races, and guarantees
    // ResolveComputeDispatches / PreSyncActiveGpuWrittenSsbos diff against Frame F-1's exact shadow state.
    // Note: CompleteSlotFence(prev_slot) + CommitStagedSsboDeltas() + DrainCompletedSsboReadbacksForSlot(prev_slot)
    // run right after ResolveDrawTextures (in ExecutePresentOnGpuThread::on_snapped, while Guest CPU is blocked in
    // PresentClientBuffer), so PreSyncActiveGpuWrittenSsbos sees the guest's Frame F CPU writes before Frame F-1
    // GPU readbacks land in guest RAM for Frame F+1.

    ssbo_relocs_.clear();
    if (overlap_const_with_compute && !constant_snapshot_active_ && !constants_already_joined) {
        job_constant_plan_ = constants;
        BeginConstantSnapshot(draws, draw_res, fastmem_base, translate_span_ts, user);
    }
    const uint64_t t_tex_cbuf = TexProfNowNs();
    if (has_computes) {
        ResolveComputeDispatches(fastmem_base, *computes, translate_va, user, &cb_open, translate_span,
                                 /*defer_gw_sync=*/(ctx_->CmdUpdateBuffer != nullptr), translate_span_ts);
    }
    const uint64_t t_tex_comp = TexProfNowNs();
    if (constant_snapshot_active_) {
        const uint64_t cj0 = TexProfNowNs();
        FinishConstantSnapshot();
        const_join_ns += TexProfNowNs() - cj0;
    }
    const uint64_t t_after_cjoin = prof_tex ? TexProfNowNs() : 0ull;
    // Now that all 4 CCX-1 workers are idle (constants overlapped cleanly with compute), run
    // MarkCpuDirtyEntries 4-way parallel (~40 us vs ~240 us serial) before graphics texture resolve.
    if (HasDirtyPageTracking() && (translate_span != nullptr || translate_va != nullptr)) {
        struct VaSpanWrap {
            uint64_t (*fn)(uint64_t, void*);
            void* u;
        } va_wrap{translate_va, user};
        auto fallback_span = [](uint64_t gva, uint64_t* out_contig, void* u) -> uint64_t {
            const auto* w = static_cast<const VaSpanWrap*>(u);
            if (out_contig) *out_contig = 0x1000ull - (gva & 0xFFFull);
            return w->fn(gva, w->u);
        };
        auto dirty_cb = [](uint64_t cpu_va, uint64_t sz, bool cur_only, void* u) -> bool {
            const auto* rec = static_cast<const ParallelRecorder*>(u);
            return cur_only ? rec->IsDirtyPageRangeCurFrame(cpu_va, sz)
                            : rec->IsDirtyPageRange(cpu_va, sz);
        };
        auto par_for_cb = [](uint32_t count,
                             void (*body)(uint32_t begin, uint32_t end, uint32_t wid, void* u),
                             void* body_u, void* par_u) {
            static_cast<ParallelRecorder*>(par_u)->RunParallelExact(count, kMaxWorkers, body, body_u);
        };
        if (tex_cache_.MarkCpuDirtyEntries(
                cur_tlb_epoch_,
                translate_span ? translate_span : +fallback_span,
                translate_span ? user : static_cast<void*>(&va_wrap),
                dirty_cb, this, fastmem_base,
                translate_span ? translate_va : nullptr,
                translate_span_ts,
                (translate_span_ts != nullptr) ? +par_for_cb : nullptr,
                this)) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
    const uint64_t t_after_mcd = prof_tex ? TexProfNowNs() : 0ull;

    // Pre-sync active GPU-written SSBOs in parallel before texture/SSBO resolution so graphics draws
    // writing SSBOs (even when no compute dispatch touched them this frame) stay 100% parallel!
    PreSyncActiveGpuWrittenSsbos(fastmem_base, translate_va, user, translate_span, translate_span_ts);
    const uint64_t t_after_psync_only = prof_tex ? TexProfNowNs() : 0ull;
    // Refresh the compact pre-sorted active GPU-written SSBO range table once, then alias
    // unique DrawCbufBlocks in parallel so RunWorkerResolveTextures reads 100% immutable cbuf blocks!
    RefreshGpuWrittenRanges();
    if (!gpu_written_ranges_.empty() && n > 0u) {
        struct GwCbCtx {
            ParallelRecorder* self;
            const DrawPacket* draws;
            DrawResources* draw_res;
            uint32_t cur_frame;
        } gw_ctx{this, draws.data(), draw_res.data(), cur_frame32};
        RunParallelFor(
            static_cast<uint32_t>(n),
            [](uint32_t begin, uint32_t end, uint32_t, void* u) {
                auto* c = static_cast<GwCbCtx*>(u);
                auto* self = c->self;
                const uint64_t min_g = self->gpu_written_min_g_;
                const uint64_t max_e = self->gpu_written_max_e_;
                const bool bloom_all = self->gpu_written_bloom_all_;
                uint64_t last_gva[3][18]{};
                const GpuSsboRange* last_r[3][18]{};
                uint32_t last_pid = 0;
                const shader::CompiledPipeline* last_cp = nullptr;
                for (uint32_t di = begin; di < end; ++di) {
                    DrawCbufBlock* blk = c->draw_res[di].cbufs;
                    if (blk == nullptr || blk->owner_draw != di) continue;
                    const uint32_t pid = c->draws[di].pipeline_id;
                    const shader::CompiledPipeline* cp =
                        (pid == 0u) ? nullptr : ((pid == last_pid) ? last_cp : self->pipe_cache_.FindById(pid));
                    last_pid = pid;
                    last_cp = cp;
                    const uint32_t st_end = (blk->guest_mask[2] != 0u) ? 3u : 2u;
                    for (uint32_t st = 0; st < st_end; ++st) {
                        uint32_t m = blk->guest_mask[st];
                        if (cp != nullptr) m &= cp->cbuf_need_mask[st];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            auto& ce = blk->Entry(st, sl);
                            const uint64_t cg = ce.guest_va;
                            const GpuSsboRange* r = nullptr;
                            if (cg == last_gva[st][sl]) {
                                r = last_r[st][sl];
                            } else {
                                if (cg >= min_g && cg < max_e &&
                                    (bloom_all || GwBloomMayContain(self->gpu_written_bloom_, cg & ~0xFFFFull))) {
                                    r = self->FindCoveringGpuWrittenRange(cg, 1u);
                                }
                                last_gva[st][sl] = cg;
                                last_r[st][sl] = r;
                            }
                            if (r != nullptr && !r->xfb_only) {
                                const uint64_t off = cg - r->gva;
                                const uint64_t ubo_align =
                                    (self->ctx_ && self->ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                                        ? static_cast<uint64_t>(self->ctx_->props.limits.minUniformBufferOffsetAlignment)
                                        : 256ull;
                                if (((r->hva + off) & (ubo_align - 1ull)) == 0ull) {
                                    self->ssbo_entries_[r->entry_idx].TouchFromWorker(c->cur_frame);
                                    const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                                    ce.host_va = r->hva + off;
                                    if (ce.size == 0u || ce.size > avail) ce.size = avail;
                                    blk->valid_mask[st] |= (1u << sl);
                                }
                            }
                        }
                    }
                }
            },
            &gw_ctx);
    }
    const uint64_t t_tex_psync = TexProfNowNs();

    // Graphics aliases are the first consumer of geometry. Let the planner
    // run through compute and SSBO presync. Publish offsets only after those
    // worker jobs finish, then fold the transfers into texture resolution.
    if (constants_ready) {
        publish_geometry(user);
        next_vtx_cp_.store(0, std::memory_order_relaxed);
        prof_vtx_n = pending_vtx_copies_.size();
        if (prof_tex)
            for (const auto& vc : pending_vtx_copies_) prof_vtx_bytes += vc.sz;
    }

    // 2. Parallel read-only texture/SSBO resolution across 4 workers!
    //    Any draw with a cache miss, new sampler/SSBO, self-sample RT, or dirty font atlas sets tex_needs_serial_[di] = 1.
    bool used_parallel_tex = false;
    if (translate_span_ts != nullptr && n >= 64u) {
        if (!shared_tic_) {
            shared_tic_ = std::make_unique<SharedTicSlot[]>(kSharedTicSlots);
        }
        if (++worker_tex_epoch_ >= 0x3FFFFFFFu) {
            for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
                if (!worker_tic_[wi].empty()) std::memset(worker_tic_[wi].data(), 0, worker_tic_[wi].size() * sizeof(WorkerTicSlot));
                if (!worker_tsc_[wi].empty()) std::memset(worker_tsc_[wi].data(), 0, worker_tsc_[wi].size() * sizeof(WorkerTscSlot));
                if (!worker_ssbo_[wi].empty()) std::memset(worker_ssbo_[wi].data(), 0, worker_ssbo_[wi].size() * sizeof(WorkerSsboSlot));
            }
            for (uint32_t si = 0; si < kSharedTicSlots; ++si) {
                shared_tic_[si].state.store(0u, std::memory_order_relaxed);
            }
            std::memset(worker_bset_, 0, sizeof(worker_bset_));
            std::memset(worker_ssbo_bset_, 0, sizeof(worker_ssbo_bset_));
            std::memset(worker_tex_bset_, 0, sizeof(worker_tex_bset_));
            worker_tex_epoch_ = 1u;
        }
        for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
            if (worker_tic_[wi].size() != kWorkerTicSlots) worker_tic_[wi].assign(kWorkerTicSlots, WorkerTicSlot{});
            if (worker_tsc_[wi].size() != 512u) worker_tsc_[wi].assign(512u, WorkerTscSlot{});
            if (worker_ssbo_[wi].size() != kWorkerSsboSlots) worker_ssbo_[wi].assign(kWorkerSsboSlots, WorkerSsboSlot{});
        }
        tex_needs_serial_.assign(n, 0);
        std::memset(frame_mrt_promote_bloom_, 0, sizeof(frame_mrt_promote_bloom_));
        for (const auto& pb_m : passes) {
            const uint32_t rcnt = (pb_m.rt_count >= 1u && pb_m.rt_count <= 8u) ? pb_m.rt_count : 1u;
            for (uint32_t r = 0u; r < rcnt; ++r) {
                const uint64_t rva = (r == 0u && pb_m.rt_vas[0] == 0) ? pb_m.rt_va : pb_m.rt_vas[r];
                if (rva != 0ull) {
                    BloomInsert(frame_mrt_promote_bloom_, rva);
                }
            }
        }
        pass_self_sample_depth_.assign(passes.size(), 0u);
        pass_has_depth_sample_.assign(passes.size(), 0u);
        pass_self_sample_rt_.assign(passes.size(), 0u);
        pass_self_scratch_slots_.assign(passes.size() * 8u, 0u);
        cur_passes_ = &passes;
        cur_draws_ = &draws;
        cur_draw_res_mut_ = &draw_res;
        job_fastmem_ = fastmem_base;
        job_translate_span_ts_ = translate_span_ts;
        job_translate_user_ = user;
        job_cur_frame_ = cur_frame32;
        next_tex_draw_.store(0, std::memory_order_relaxed);
        DispatchWorkers(WorkerJobKind::ResolveTextures, kMaxWorkers);
        for (size_t pi = 0; pi < passes.size() && pi < pass_self_sample_depth_.size(); ++pi) {
            if (pass_self_sample_depth_[pi] != 0u) {
                passes[pi].self_sample_depth = true;
                depth_pool_[kMaxDepthSlots - 1u].last_used_frame = cur_rt_frame;
                depth_pool_[kMaxDepthSlots - 1u].tex.gpu_va = passes[pi].zeta_va;
            }
            const uint8_t rmask = pass_self_sample_rt_[pi];
            if (rmask != 0u) {
                auto& pb_s = passes[pi];
                for (uint32_t rti = 0u; rti < 8u; ++rti) {
                    if ((rmask & (1u << rti)) == 0u) continue;
                    const uint16_t ss = pass_self_scratch_slots_[pi * 8u + rti];
                    if (ss >= kMaxRtSlots - 11u && ss <= kMaxRtSlots - 2u) {
                        pb_s.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                        pb_s.self_scratch_slots[rti] = ss;
                        if (rti == 0u) {
                            pb_s.self_sample_rt = true;
                            pb_s.self_scratch_slot = ss;
                        }
                        const uint64_t rva = (rti == 0u && pb_s.rt_vas[0] == 0u) ? pb_s.rt_va : pb_s.rt_vas[rti];
                        rt_pool_[ss].last_used_frame = cur_rt_frame;
                        rt_pool_[ss].tex.gpu_va = rva;
                        rt_pool_[ss].tex_unorm.gpu_va = rva;
                        rt_pool_[ss].tex_srgb.gpu_va = rva;
                        rt_pool_[ss].tex_e5b9g9r9.gpu_va = rva;
                    }
                }
            }
        }
        pending_vtx_copies_.clear();
        pending_vb_assign_fn_ = nullptr;
        pending_vb_assign_user_ = nullptr;
        used_parallel_tex = true;
    } else {
        pass_has_depth_sample_.assign(passes.size(), 1u);
        if (pending_vb_assign_fn_ != nullptr) {
            pending_vb_assign_fn_(0u, static_cast<uint32_t>(n), pending_vb_assign_user_);
            pending_vb_assign_fn_ = nullptr;
            pending_vb_assign_user_ = nullptr;
        }
    }
    const uint64_t t_tex_par = TexProfNowNs();
    uint32_t serial_draws = 0;

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            const auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) {
                return e.probed_compute_span ? e.size : 0u;
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            const auto& e = ssbo_entries_[ridx];
            if (!e.gpu_written && e.size >= 4u * 1024u * 1024u &&
                gva >= e.guest_va && gva < e.guest_va + e.size) {
                return static_cast<uint32_t>((e.guest_va + e.size) - gva);
            }
        }
        return 0u;
    };
    auto mark_probed_ssbo = [&](uint64_t gva) {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };
    uint64_t last_tic_pool_va = 0;
    uint64_t last_tic_pool_cpu = 0;
    uint64_t last_tic_pool_contig = 0;
    uint64_t last_tsc_pool_va = 0;
    uint64_t last_tsc_pool_cpu = 0;
    uint64_t last_tsc_pool_contig = 0;
    uint32_t last_pipe_id = 0;
    const shader::CompiledPipeline* last_cp = nullptr;
    for (size_t di = 0; di < n; ++di) {
        if (used_parallel_tex && !tex_needs_serial_[di]) {
            continue;
        }
        ++serial_draws;
        const auto& d = draws[di];
        auto& dr = draw_res[di];
        uint32_t db_cnt = 0u;
        DrawBoundSlot* const db = MutableDrawBoundsFor(static_cast<uint32_t>(di), &db_cnt);
        if (d.pipeline_id == 0) continue;
        const shader::CompiledPipeline* cp = (d.pipeline_id == last_pipe_id)
                                                 ? last_cp
                                                 : pipe_cache_.FindById(d.pipeline_id);
        last_pipe_id = d.pipeline_id;
        last_cp = cp;
        if (cp == nullptr) continue;

        if (dr.tic_pool_va != last_tic_pool_va) {
            last_tic_pool_va = dr.tic_pool_va;
            last_tic_pool_contig = 0;
            if (dr.tic_pool_va != 0) {
                last_tic_pool_cpu = translate_span ? translate_span(dr.tic_pool_va, &last_tic_pool_contig, user)
                                                   : translate_va(dr.tic_pool_va, user);
            } else {
                last_tic_pool_cpu = 0ull;
            }
        }
        if (dr.tsc_pool_va != last_tsc_pool_va) {
            last_tsc_pool_va = dr.tsc_pool_va;
            last_tsc_pool_contig = 0;
            if (dr.tsc_pool_va != 0) {
                last_tsc_pool_cpu = translate_span ? translate_span(dr.tsc_pool_va, &last_tsc_pool_contig, user)
                                                   : translate_va(dr.tsc_pool_va, user);
            } else {
                last_tsc_pool_cpu = 0ull;
            }
        }
        const uint64_t tic_pool_cpu = last_tic_pool_cpu;
        const bool has_tic_pool = (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
        const bool has_tsc_pool = (last_tsc_pool_cpu >= 0x100000ull && last_tsc_pool_cpu < 0x4000000000ull);
        auto read_tic_entry = [&](uint32_t tidx, uint32_t out_tic[8], uint64_t* out_cpu = nullptr) -> bool {
            const uint64_t off = static_cast<uint64_t>(tidx) * 32ull;
            const uint64_t ecpu = (off + 32ull <= last_tic_pool_contig)
                                      ? (tic_pool_cpu + off)
                                      : ((dr.tic_pool_va != 0) ? translate_va(dr.tic_pool_va + off, user) : 0ull);
            if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
            if (capture_reads_) capture_reads_->Observe(ecpu, 32);
            std::memcpy(out_tic, fastmem_base + ecpu, 32);
            if (out_cpu) *out_cpu = ecpu;
            return true;
        };
        auto read_tsc_entry = [&](uint32_t sidx, uint32_t out_tsc[8]) -> bool {
            const uint64_t off = static_cast<uint64_t>(sidx) * 32ull;
            const uint64_t ecpu = (off + 32ull <= last_tsc_pool_contig)
                                      ? (last_tsc_pool_cpu + off)
                                      : ((dr.tsc_pool_va != 0) ? translate_va(dr.tsc_pool_va + off, user) : 0ull);
            if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
            std::memcpy(out_tsc, fastmem_base + ecpu, 32);
            return true;
        };
        const uint64_t cur_pass_rt = (d.pass_index < passes.size()) ? passes[d.pass_index].rt_va : 0ull;
        const bool draw_writes_depth = ((d.draw_flags & 2u) != 0u) && ((d.draw_flags & 4u) != 0u);
        if (!draw_writes_depth && d.pass_index < pass_has_depth_sample_.size()) {
            pass_has_depth_sample_[d.pass_index] = 1u;
        }
        const uint64_t cur_pass_zeta = (draw_writes_depth && d.pass_index < passes.size())
                                           ? passes[d.pass_index].zeta_va
                                           : 0ull;

        const bool dbg_f600 = false;
        if (dbg_f600) {
            platform::Log("gpu_dbg: BIND_HDR f%llu p[%u] di=%zu vs=0x%llx fs=0x%llx nb=%zu flg=0x%x rt=0x%llx %ux%u",
                          static_cast<unsigned long long>(wsi_frames_presented_ + 1ull), d.pass_index, di,
                          static_cast<unsigned long long>(d.vs_gpu_va), static_cast<unsigned long long>(d.fs_gpu_va),
                          cp->bindings.size(), d.draw_flags, static_cast<unsigned long long>(cur_pass_rt),
                          passes[d.pass_index].width, passes[d.pass_index].height);
        }
        uint64_t stage_ssbo_gva[3][kMaxShaderBindings];
        uint32_t stage_ssbo_cnt[3]{};
        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
            const size_t bi = bi_u8;
            if (bi >= db_cnt) continue;
            const auto& b = cp->bindings[bi];
            if (b.type == 1u) {
                db[bi] = {0ull, 0ull};
                if (b.cbuf_index >= 18u) continue;
                const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                const uint32_t cb_bit = 1u << b.cbuf_index;
                const DrawCbufBlock* const dr_cb = dr.cbufs;
                if (dr_cb != nullptr && (dr_cb->present_mask[st_idx] & cb_bit) != 0u) {
                    const auto& ce = dr_cb->Entry(st_idx, b.cbuf_index);
                    if ((dr_cb->valid_mask[st_idx] & cb_bit) != 0u &&
                        ce.host_va >= ubo_ring_.GpuBase() && b.cbuf_offset + 8u <= ce.size) {
                        const uint64_t ring_off = ce.host_va - ubo_ring_.GpuBase();
                        std::memcpy(&ssbo_gva, ubo_ring_.MappedBase() + ring_off + b.cbuf_offset, 8);
                        if (b.cbuf_offset + 16u <= ce.size) {
                            std::memcpy(&ssbo_sz_raw, ubo_ring_.MappedBase() + ring_off + b.cbuf_offset + 8u, 8);
                        }
                    } else if ((dr_cb->guest_mask[st_idx] & cb_bit) != 0u && ce.guest_va != 0ull) {
                        const uint64_t cb_cpu = translate_va(ce.guest_va, user);
                        if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                            std::memcpy(&ssbo_gva, fastmem_base + cb_cpu + b.cbuf_offset, 8);
                            std::memcpy(&ssbo_sz_raw, fastmem_base + cb_cpu + b.cbuf_offset + 8u, 8);
                        }
                    }
                }
                ssbo_gva &= 0xFFFFFFFFFFull; // 40-bit Switch 2 GPU VA
                if (ssbo_gva >= 0x100000ull && b.indirect_offset != 0xFFFFFFFFu) {
                    const uint64_t h_cpu = translate_va(ssbo_gva + b.indirect_offset, user);
                    if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                        std::memcpy(&ssbo_gva, fastmem_base + h_cpu, 8);
                        ssbo_gva &= 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else {
                        ssbo_gva = 0;
                    }
                }
                ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
                if (stage_ssbo_cnt[st_idx] < kMaxShaderBindings) {
                    stage_ssbo_gva[st_idx][stage_ssbo_cnt[st_idx]++] = ssbo_gva;
                }
                if (ssbo_gva >= 0x100000ull) {
                    uint32_t want_sz = 65536u;
                    bool need_indirect_probe = false;
                    if (ssbo_sz_raw >= 16u && ssbo_sz_raw <= 64u * 1024u * 1024u) {
                        want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                    } else if (ssbo_sz_raw > 64u * 1024u * 1024u && ssbo_sz_raw <= 256ull * 1024u * 1024u) {
                        want_sz = 64u * 1024u * 1024u;
                    } else if (b.indirect_offset != 0xFFFFFFFFu && !b.is_written && translate_span != nullptr) {
                        need_indirect_probe = true;
                    }
                    const uint32_t sslot = static_cast<uint32_t>(((ssbo_gva >> 4) ^ (ssbo_gva >> 16)) & 1023u);
                    const auto& sc = s_ssbo_cache[sslot];
                    if (sc.epoch == s_frame_cache_epoch && sc.pool_epoch == ssbo_pool_epoch_ &&
                        sc.gva == ssbo_gva &&
                        sc.is_written >= (b.is_written ? 1u : 0u) &&
                        sc.probed >= (need_indirect_probe ? 1u : 0u) &&
                        sc.hsz >= want_sz) {
                        db[bi] = {sc.hva, sc.hsz};
                    } else {
                        bool did_probe = false;
                        uint64_t resolve_gva = ssbo_gva;
                        uint64_t anchor_off = 0;
                        if (need_indirect_probe) {
                            const uint32_t cached_sz = find_probed_ssbo_sz(ssbo_gva);
                            if (cached_sz > 0u) {
                                if (cached_sz > want_sz) want_sz = cached_sz;
                            } else {
                                // Bounded pools (< 256 MiB) keep exact full size; unbounded general-heap pointers
                                // (>= 256 MiB) anchor down to a 4 MiB boundary with a 48 MiB window so nearby
                                // dynamic pointers coalesce into one entry instead of thrashing ssbo_pool_.
                                uint64_t total_c = 0;
                                constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                                constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                                while (total_c < kMaxProbe) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(ssbo_gva + total_c, &cg, user);
                                    if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
                                    total_c += cg;
                                }
                                if (total_c >= kMaxProbe) {
                                    const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                                    bool anchor_ok = (cand_anchor >= 0x100000ull);
                                    uint64_t pos = cand_anchor;
                                    while (anchor_ok && pos < ssbo_gva) {
                                        uint64_t cg = 0;
                                        const uint64_t cva = translate_span(pos, &cg, user);
                                        if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                            anchor_ok = false;
                                            break;
                                        }
                                        pos += cg;
                                    }
                                    if (anchor_ok) {
                                        resolve_gva = cand_anchor;
                                        anchor_off = ssbo_gva - cand_anchor;
                                    }
                                    want_sz = kUnboundedWindow;
                                } else if (total_c > want_sz) {
                                    want_sz = static_cast<uint32_t>(total_c);
                                }
                                did_probe = true;
                            }
                        }
                        uint32_t hsz = 0;
                        const uint64_t raw_hva = ResolvePersistentSsbo(
                            fastmem_base, resolve_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span);
                        const uint64_t hva = (raw_hva != 0 && hsz > anchor_off) ? (raw_hva + anchor_off) : 0ull;
                        if (hva != 0) {
                            hsz -= static_cast<uint32_t>(anchor_off);
                            if (did_probe && hsz + anchor_off >= want_sz) mark_probed_ssbo(resolve_gva);
                            db[bi] = {hva, hsz};
                            s_ssbo_cache[sslot] = {ssbo_gva, hva, want_sz, hsz, s_frame_cache_epoch,
                                                   ssbo_pool_epoch_,
                                                   static_cast<uint8_t>(b.is_written ? 1u : 0u),
                                                   static_cast<uint8_t>(need_indirect_probe ? 1u : 0u)};
                        }
                    }
                }
                if (dbg_f600) {
                    platform::Log("gpu_dbg:   SSBO p[%u] bi=%zu st=%u cb=%u off=0x%x ind=0x%x wr=%d gva=0x%llx hva=0x%llx sz=%u raw_sz=%llu",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.indirect_offset,
                                  b.is_written ? 1 : 0, static_cast<unsigned long long>(ssbo_gva),
                                  static_cast<unsigned long long>(db[bi].a), static_cast<uint32_t>(db[bi].b),
                                  static_cast<unsigned long long>(ssbo_sz_raw));
                }
                continue;
            }
            const uint32_t arr_cnt =
                (b.type == 2u && b.count > 1u && bi < cp->binding_array_base.size() && cp->binding_array_base[bi] != 0u)
                    ? ((b.count <= 256u) ? b.count : 256u)
                    : 1u;
            const uint32_t arr_base = (arr_cnt > 1u) ? cp->binding_array_base[bi] : 0u;
            if (b.type == 2u || b.type == 4u || b.type == 5u) {
                db[bi] = {0ull, 0ull};
                for (uint32_t ai = 1u; ai < arr_cnt; ++ai) {
                    if (arr_base + (ai - 1u) < db_cnt) db[arr_base + (ai - 1u)] = {0ull, 0ull};
                }
            }
            if (!has_tic_pool || (b.type != 2u && b.type != 4u && b.type != 5u) || b.cbuf_index >= 18u) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 SKIP p[%u] bi=%zu type=%u cb=%u off=0x%x",
                                  d.pass_index, bi, b.type, b.cbuf_index, b.cbuf_offset);
                }
                continue;
            }
            const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
            auto read_draw_cbuf_u32 = [&](uint32_t cidx, uint32_t coff, bool* ok_out) -> uint32_t {
                uint32_t v = 0;
                const DrawCbufBlock* const dr_cb = dr.cbufs;
                if (dr_cb != nullptr && cidx < 18u) {
                    const uint32_t cbit = 1u << cidx;
                    if ((dr_cb->present_mask[st_idx] & cbit) != 0u) {
                        const auto& ce = dr_cb->Entry(st_idx, cidx);
                        if ((dr_cb->valid_mask[st_idx] & cbit) != 0u &&
                            ce.host_va >= ubo_ring_.GpuBase() && coff + 4u <= ce.size) {
                            const uint64_t ring_off = ce.host_va - ubo_ring_.GpuBase();
                            std::memcpy(&v, ubo_ring_.MappedBase() + ring_off + coff, 4);
                            if (ok_out) *ok_out = true;
                        } else if ((dr_cb->guest_mask[st_idx] & cbit) != 0u && ce.guest_va != 0ull) {
                            const uint64_t cb_cpu = translate_va(ce.guest_va + coff, user);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                std::memcpy(&v, fastmem_base + cb_cpu, 4);
                                if (ok_out) *ok_out = true;
                            }
                        }
                    }
                }
                return v;
            };
            for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
            if (ai > 0u && arr_base + (ai - 1u) >= db_cnt) break;
            DrawBoundSlot& out_slot = (ai == 0u) ? db[bi] : db[arr_base + (ai - 1u)];
            uint32_t handle = 0;
            bool got_handle = false;
            if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                struct HpCtx {
                    const decltype(read_draw_cbuf_u32)* rc;
                    const uint64_t* ssbos;
                    uint32_t ssbo_cnt;
                    const uint8_t* fastmem;
                    uint64_t (*tva)(uint64_t, void*);
                    void* tuser;
                } hctx{&read_draw_cbuf_u32, stage_ssbo_gva[st_idx], stage_ssbo_cnt[st_idx],
                       fastmem_base, translate_va, user};
                handle = shader::EvalSwitch2HandleProgram(
                    cp->handle_programs[b.handle_program],
                    [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                        return (*static_cast<HpCtx*>(u)->rc)(ci, co, nullptr);
                    },
                    [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                        const auto* c = static_cast<HpCtx*>(u);
                        if (sb >= c->ssbo_cnt || c->ssbos[sb] < 0x100000ull) return 0u;
                        const uint64_t cpu = c->tva(c->ssbos[sb] + off, c->tuser);
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                        uint32_t v = 0;
                        std::memcpy(&v, c->fastmem + cpu, 4);
                        return v;
                    },
                    &hctx, ai);
                got_handle = (handle != 0u);
            } else {
                const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                const uint32_t prim = read_draw_cbuf_u32(b.cbuf_index, elem_off, &got_handle);
                handle = prim << b.shift_left;
                if (b.has_secondary) {
                    const uint32_t sec = read_draw_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset, nullptr);
                    handle |= (sec << b.sec_shift_left);
                }
            }
            if (!got_handle) {
                if (dbg_f600) {
                    platform::Log("gpu_dbg: f600 NO_HANDLE p[%u] bi=%zu st=%u cb=%u off=0x%x ring_va=0x%llx sz=%u guest_va=0x%llx",
                                  d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset,
                                  static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)),
                                  dr.CbufSize(st_idx, b.cbuf_index),
                                  static_cast<unsigned long long>(dr.GuestCbufVa(st_idx, b.cbuf_index)));
                }
                continue;
            }
            const uint32_t tic_idx = handle & 0xFFFFFu;
            if (tic_idx == 0 || tic_idx >= 1048576u) continue;
            const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
            if (b.type == 4u || b.type == 5u) {
                uint32_t tic[8]{};
                if (!read_tic_entry(tic_idx, tic)) continue;
                const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u);
                uint32_t hsz = 0;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span);
                if (hva != 0) {
                    const uint32_t eff_sz = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    out_slot = {hva, (static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt)) << 32) |
                                     static_cast<uint64_t>(eff_sz)};
                } else {
                    out_slot = {0ull, 0ull};
                }
                continue;
            }
            if (tsc_idx > 0 && has_tsc_pool) {
                const uint32_t sslot = tsc_idx & 1023u;
                if (s_tsc_cache[sslot].epoch == s_frame_cache_epoch &&
                    s_tsc_cache[sslot].pool_va == dr.tsc_pool_va &&
                    s_tsc_cache[sslot].tsc_idx == tsc_idx) {
                    out_slot.b = s_tsc_cache[sslot].sampler;
                } else {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc)) {
                        const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                        out_slot.b = sh;
                        s_tsc_cache[sslot] = {dr.tsc_pool_va, tsc_idx, s_frame_cache_epoch, sh};
                    }
                }
            }
            auto match_cur_pass_mrt = [&](uint64_t gva) -> int {
                if (gva == 0ull || d.pass_index >= passes.size()) return -1;
                const auto& pb_chk = passes[d.pass_index];
                if (gva == cur_pass_rt) return 0;
                const uint32_t rc = (pb_chk.rt_count <= 8u) ? pb_chk.rt_count : 8u;
                for (uint32_t ri = 0u; ri < rc; ++ri) {
                    if (pb_chk.rt_vas[ri] == gva) return static_cast<int>(ri);
                }
                return -1;
            };
            auto apply_min_lod_clamp = [&](const CachedTexture* eff) {
                if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                VkSampler cs = VK_NULL_HANDLE;
                if (tsc_idx > 0 && has_tsc_pool) {
                    uint32_t tsc[8]{};
                    if (read_tsc_entry(tsc_idx, tsc)) {
                        cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                    } else {
                        cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                    }
                } else {
                    cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                }
                out_slot.b = reinterpret_cast<uint64_t>(cs);
            };
            const uint32_t tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u);
            const uint32_t tslot = (tic_idx ^ ((b.tex_type == 3u) ? 2048u : 0u)) & 4095u;
            if (!dbg_f600 && s_tic_cache[tslot].epoch == s_frame_cache_epoch &&
                s_tic_cache[tslot].pool_va == dr.tic_pool_va && s_tic_cache[tslot].tic_idx == tic_key &&
                s_tic_cache[tslot].tex != nullptr &&
                match_cur_pass_mrt(s_tic_cache[tslot].tex->gpu_va) < 0 &&
                (cur_pass_zeta == 0ull || s_tic_cache[tslot].tex->gpu_va != cur_pass_zeta)) {
                if (capture_reads_) {
                    uint32_t dummy_tic[8]{};
                    (void)read_tic_entry(tic_idx, dummy_tic);
                }
                if (b.tex_type == 3u && s_tic_cache[tslot].tex->view_is_2d &&
                    s_tic_cache[tslot].tex->view_2d_array == VK_NULL_HANDLE) {
                    tex_cache_.Ensure2dArrayView(s_tic_cache[tslot].tex);
                }
                apply_min_lod_clamp(s_tic_cache[tslot].tex);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(s_tic_cache[tslot].tex));
                continue;
            }

            uint32_t tic[8]{};
            if (!read_tic_entry(tic_idx, tic)) continue;
            const uint32_t tic_fmt = tic[0] & 0x7Fu;
            const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
            const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
            const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
            const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
            const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
            const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
            const bool srgb = ((tic[4] >> 22) & 1u) != 0;
            if (dbg_f600) {
                platform::Log("gpu_dbg:   TEX p[%u] bi=%zu st=%u cb=%u off=0x%x hp=0x%x h=0x%08x gva=0x%llx %ux%ux%u type=%u fmt=0x%02x srgb=%u swiz=0x%03x",
                              d.pass_index, bi, st_idx, b.cbuf_index, b.cbuf_offset, b.handle_program, handle,
                              static_cast<unsigned long long>(tex_gva),
                              width, height, depth, tex_type, tic_fmt, srgb ? 1u : 0u, (tic[0] >> 19) & 0xFFFu);
            }
            const uint32_t max_dim = 16384u;
            if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > max_dim || height > max_dim) continue;
            // If this texture matches the current pass's own RT VA, copy it to a per-dimension scratch slot in [kMaxRtSlots-6 .. kMaxRtSlots-2]
            // so passes of different sizes (e.g. 640x360 bloom vs 2560x1440 tonemap) NEVER destroy or clobber each other's scratch image!
            const int self_mrt = match_cur_pass_mrt(tex_gva);
            if (self_mrt >= 0 && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                const uint32_t rti = static_cast<uint32_t>(self_mrt);
                uint32_t sw = pb.width, sh = pb.height;
                norm_rt_dim(sw, sh);
                constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
                constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
                uint32_t scratch_s = kScratchLast;
                if ((pb.self_sample_rt_mask & (1u << rti)) != 0u &&
                    pb.self_scratch_slots[rti] >= kScratchFirst &&
                    pb.self_scratch_slots[rti] <= kScratchLast) {
                    scratch_s = pb.self_scratch_slots[rti];
                } else {
                    auto used_by_other_mrt = [&](uint32_t cand_ss) -> bool {
                        for (uint32_t o = 0u; o < 8u; ++o) {
                            if (o != rti && (pb.self_sample_rt_mask & (1u << o)) != 0u &&
                                pb.self_scratch_slots[o] == cand_ss) {
                                return true;
                            }
                        }
                        return false;
                    };
                    bool found_s = false;
                    const VkFormat scratch_fmt = ResolvePassRtFormat(pb, rti, false);
                    for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                        if (used_by_other_mrt(ss)) continue;
                        if (rt_pool_[ss].image != VK_NULL_HANDLE && rt_pool_[ss].width == sw &&
                            rt_pool_[ss].height == sh &&
                            (rt_pool_[ss].vk_fmt == scratch_fmt ||
                             (rt_pool_[ss].is_srgb && tegra::SrgbToUnormAlias(rt_pool_[ss].vk_fmt) == scratch_fmt))) {
                            scratch_s = ss;
                            found_s = true;
                            break;
                        }
                    }
                    if (!found_s) {
                        uint32_t avail_s = kMaxRtSlots;
                        for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                            if (used_by_other_mrt(ss)) continue;
                            if (rt_pool_[ss].image == VK_NULL_HANDLE || rt_pool_[ss].last_used_frame < cur_rt_frame) {
                                avail_s = ss;
                                break;
                            }
                        }
                        if (avail_s > kScratchLast ||
                            !EnsureRtSlotSize(avail_s, sw, sh, scratch_fmt, /*allow_pool_evict=*/false)) {
                            continue;
                        }
                        scratch_s = avail_s;
                    }
                    pb.self_sample_rt_mask |= static_cast<uint8_t>(1u << rti);
                    pb.self_scratch_slots[rti] = static_cast<uint16_t>(scratch_s);
                    if (rti == 0u) {
                        pb.self_sample_rt = true;
                        pb.self_scratch_slot = static_cast<uint16_t>(scratch_s);
                    }
                }
                rt_pool_[scratch_s].last_used_frame = cur_rt_frame;
                rt_pool_[scratch_s].tex.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_unorm.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_srgb.gpu_va = tex_gva;
                rt_pool_[scratch_s].tex_e5b9g9r9.gpu_va = tex_gva;
                const uint32_t scratch_swiz = (tic[0] >> 19) & 0xFFFu;
                const SurfaceViewVariant scratch_var =
                    (rt_pool_[scratch_s].is_srgb && !srgb && rt_pool_[scratch_s].view_unorm != VK_NULL_HANDLE)
                        ? SurfaceViewVariant::Unorm
                        : SurfaceViewVariant::Default;
                const CachedTexture* stex = GetRtSwizzledView(
                    rt_pool_[scratch_s], scratch_var, scratch_swiz, tic_fmt, /*allow_create=*/true, tex_gva,
                    b.tex_type == 3u);
                if (stex == nullptr) stex = &rt_pool_[scratch_s].tex;
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stex));
                continue; // never poison s_tic_cache for a self-referencing RT!
            }
            // If this draw BOTH writes depth and samples the active depth buffer, snapshot depth to the
            // reserved scratch depth slot (kMaxDepthSlots - 1) before the pass so sampling stays hazard-free.
            if (cur_pass_zeta != 0ull && tex_gva == cur_pass_zeta && d.pass_index < passes.size()) {
                auto& pb = passes[d.pass_index];
                constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
                const uint32_t dsw = (pb.zeta_width >= 16u) ? pb.zeta_width : ((pb.width >= 16u) ? pb.width : width);
                const uint32_t dsh = (pb.zeta_height >= 16u) ? pb.zeta_height : ((pb.height >= 16u) ? pb.height : height);
                const VkFormat scratch_dfmt = (pb.zeta_fmt == 0x13u) ? VK_FORMAT_D16_UNORM : VK_FORMAT_D32_SFLOAT_S8_UINT;
                bool got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw, dsh, 1u, scratch_dfmt);
                if (!got_scratch_dp && (dsw > 1920u || dsh > 1080u)) {
                    got_scratch_dp = EnsureDepthSlot(kScratchDepthSlot, dsw >> 1, dsh >> 1, 1u, scratch_dfmt);
                }
                if (got_scratch_dp) {
                    pb.self_sample_depth = true;
                    depth_pool_[kScratchDepthSlot].last_used_frame = cur_rt_frame;
                    depth_pool_[kScratchDepthSlot].tex.gpu_va = tex_gva;
                    const uint32_t d_swiz = (tic[0] >> 19) & 0xFFFu;
                    const uint32_t d_ct = tegra::TicSampledCompType(tic[0]);
                    const CachedTexture* dtex = GetDepthSwizzledView(
                        depth_pool_[kScratchDepthSlot], tex_type == 5u, d_swiz, tic_fmt, d_ct,
                        /*allow_create=*/true, tex_gva);
                    if (dtex == nullptr) dtex = &depth_pool_[kScratchDepthSlot].tex;
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                    continue;
                }
                // Never fall through to tex_cache_.Resolve(cur_pass_zeta): cur_pass_zeta is GPU-only
                // depth memory whose unallocated guest pages would trigger page-fault stalls and depth=0 fog.
                if (fallback_tex_ != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(fallback_tex_));
                    continue;
                }
            }
            if (tex_type == 3u) {
                if (const auto* view = ResolveSingleCubeMip(tic, cur_rt_frame)) {
                    out_slot.a = reinterpret_cast<uintptr_t>(view);
                    s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, view};
                    continue;
                }
            }
            const uint32_t comp_type = (tic[0] >> 7) & 7u;
            const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
            bool matched_rt = false;
            // Unified VA-interval lookup across vol_pool_, rt_pool_, and depth_pool_ (exact + GOB-padded + sub-mip/layer).
            {
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
                sq.srgb = srgb;
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                const SurfaceMatch sm = image_registry_.Find(sq);
                if (sm.matched) {
                    // Preserve MRT 2D-Array / Cubemap promotion when a single-layer RT matches a multi-layer TIC.
                    const bool skip_rt_for_mrt_promote =
                        (sm.kind == SurfaceKind::Rt) &&
                        ((tex_type == 5u && depth >= 2u && depth <= 24u) ||
                         ((tex_type == 8u || tex_type == 3u) && width == height && width >= 16u && width <= 512u && depth >= 1u && depth <= 4u));
                    if (!skip_rt_for_mrt_promote) {
                        const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                    ? tegra::TicSampledCompType(tic[0]) : comp_type;
                        const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                            sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/true,
                            b.tex_type == 3u);
                        if (reg_tex != nullptr) {
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                            s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, reg_tex};
                            if (sm.kind == SurfaceKind::Rt) last_any_matched_rt_ = true;
                            matched_rt = true;
                        }
                    }
                }
            }
            if (matched_rt) continue;
            // Reinterpret GPU-rendered 64-bit / 128-bit uncompressed RTs (e.g. R16G16B16A16_UINT
            // or R32G32B32A32_UINT mip chains baked on GPU) when sampled as BC1..BC7 textures.
            {
                const uint32_t bc_bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t bc_tws = (tic[3] >> 10) & 7u;
                const uint32_t bc_max_mip = (tic[3] >> 28) & 0xFu;
                const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                    tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                    bc_bh_gobs, bc_tws, bc_max_mip, cur_rt_frame, d.pass_index);
                if (bc_tex != nullptr) {
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(bc_tex));
                    s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, bc_tex};
                    continue;
                }
            }
            // Promote a layered 2D-Array vol_pool_ target to a true 3D vol_pool_ target when a shader
            // samples it as a 3D texture (e.g. 32x32x32 color-grading LUT rendered via gl_Layer with
            // DefineArraySize or legacy capture metadata). A 3D image with 2D_ARRAY_COMPATIBLE_BIT
            // serves both layered rendering (layered_view) and 3D sampling (view).
            if (tex_type == 2u && depth >= 2u && depth <= 64u && width <= 1024u && height <= 1024u) {
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    auto& vl = vol_pool_[vs];
                    if (vl.image != VK_NULL_HANDLE && vl.gpu_va == tex_gva &&
                        vl.tex_type == 5u && vl.width == width && vl.height == height &&
                        vl.array_layers == depth) {
                        const VkFormat vfmt = vl.format;
                        RetireVolSlot(vs, cur_rt_frame);
                        const int nvs = FindOrAllocVolSlot(tex_gva, width, height, depth, 2u, vfmt);
                        if (nvs >= 0) {
                            BloomInsert(vol_va_bloom_, tex_gva);
                            RebuildImageRegistry();
                            const CachedTexture* vtex = &vol_pool_[nvs].tex;
                            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
                            if (++s_frame_cache_epoch == 0) {
                                std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                                s_frame_cache_epoch = 1;
                            }
                            s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, vtex};
                            matched_rt = true;
                        }
                        break;
                    }
                }
                if (matched_rt) continue;
            }
            // Promote graphics-written MRT / multi-pass 2D-Array (single or mipmapped) and Cubemap / Cubemap-Array into vol_pool_!
            if (tex_type == 5u && depth >= 2u && depth <= 24u && width <= 2048u && height <= 2048u) {
                const uint32_t bh_a = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t tws_a = (tic[3] >> 10) & 7u;
                const uint32_t nmip_a = ((tic[3] >> 28) & 0xFu) + 1u;
                const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb);
                const uint32_t bpp_a = (tic_vk_fmt != VK_FORMAT_UNDEFINED) ? SurfaceFormatBpp(tic_vk_fmt) : 0u;
                TegraMipLevelInfo tmi_a[16]{};
                size_t tic_stride_a = 0u;
                if (tic_vk_fmt != VK_FORMAT_UNDEFINED && nmip_a >= 1u && nmip_a <= 8u && bpp_a > 0u) {
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_a, bh_a, 1u, tws_a, nmip_a, false, tmi_a, &tic_stride_a);
                }
                uint64_t eff_stride = static_cast<uint64_t>(tic_stride_a);
                VkFormat arr_fmt = tic_vk_fmt;
                bool found_arr = false;
                uint32_t hit_layer_mask = 0u;
                auto match_slice = [&](uint64_t rva, uint32_t rw, uint32_t rh, uint64_t stride,
                                       uint32_t* out_lyr, uint32_t* out_mip) -> bool {
                    if (stride == 0ull || rva < tex_gva) return false;
                    const uint64_t rel = rva - tex_gva;
                    const uint64_t lyr = rel / stride;
                    if (lyr >= depth) return false;
                    const uint64_t in_layer = rel % stride;
                    const uint32_t nm = (nmip_a <= 8u) ? nmip_a : 1u;
                    for (uint32_t m = 0u; m < nm; ++m) {
                        const uint64_t moff = (m == 0u) ? 0ull : static_cast<uint64_t>(tmi_a[m].src_offset);
                        if (in_layer != moff) continue;
                        const uint32_t mw = std::max(1u, width >> m);
                        const uint32_t mh = std::max(1u, height >> m);
                        if (GobPaddedDimScore(rw, rh, mw, mh, bpp_a) < 256u) {
                            if (out_lyr) *out_lyr = static_cast<uint32_t>(lyr);
                            if (out_mip) *out_mip = m;
                            return true;
                        }
                    }
                    return false;
                };
                if (tic_vk_fmt != VK_FORMAT_UNDEFINED && nmip_a <= 8u) {
                    for (const auto& pb : passes) {
                        const uint32_t rcnt = (pb.rt_count >= 1u && pb.rt_count <= 8u) ? pb.rt_count : 1u;
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            const uint64_t rva = (r == 0u && pb.rt_vas[0] == 0) ? pb.rt_va : pb.rt_vas[r];
                            if (rva < tex_gva) continue;
                            const VkFormat rfmt = ResolvePassRtFormat(pb, r, false);
                            if (rfmt == VK_FORMAT_UNDEFINED) continue;
                            const bool r_srgb = tegra::IsSrgbRtFormat(pb.rt_fmts[r]);
                            if (!SurfaceFmtCompatible(rfmt, r_srgb, tic_vk_fmt, tic_fmt, srgb, false, false)) continue;
                            uint64_t cand_stride = eff_stride;
                            if (rva == tex_gva && pb.width == width && pb.height == height) {
                                if (r == 0u && rcnt >= 2u && pb.rt_vas[1] > rva &&
                                    (pb.rt_vas[1] - rva) <= 32ull * 1024 * 1024 &&
                                    ResolvePassRtFormat(pb, 1u, false) == rfmt) {
                                    const uint64_t d01 = pb.rt_vas[1] - rva;
                                    if (cand_stride == 0ull || d01 == cand_stride) cand_stride = d01;
                                }
                                if (cand_stride == 0ull && r == 0u && pb.rt_layer_stride >= 0x1000u) {
                                    cand_stride = pb.rt_layer_stride;
                                }
                                if (cand_stride > 0ull) {
                                    eff_stride = cand_stride;
                                    arr_fmt = rfmt;
                                    found_arr = true;
                                    break;
                                }
                            } else if (cand_stride > 0ull) {
                                uint32_t ml = 0u, mm = 0u;
                                if (match_slice(rva, pb.width, pb.height, cand_stride, &ml, &mm)) {
                                    arr_fmt = rfmt;
                                    hit_layer_mask |= (1u << ml);
                                    if (__builtin_popcount(hit_layer_mask) >= 2) {
                                        found_arr = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (found_arr) break;
                    }
                    if (!found_arr && eff_stride > 0ull) {
                        const uint64_t cand_end = tex_gva + static_cast<uint64_t>(depth) * eff_stride;
                        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                            const auto& rts = rt_pool_[rs];
                            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cand_end) continue;
                            if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, srgb,
                                                      rts.view_r32_uint != VK_NULL_HANDLE,
                                                      rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                            uint32_t ml = 0u, mm = 0u;
                            if (match_slice(rts.rt_va, rts.width, rts.height, eff_stride, &ml, &mm)) {
                                arr_fmt = rts.vk_fmt;
                                hit_layer_mask |= (1u << ml);
                                if ((ml == 0u && mm == 0u) || __builtin_popcount(hit_layer_mask) >= 2) {
                                    found_arr = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (found_arr && eff_stride > 0ull) {
                    const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, 5u, arr_fmt, eff_stride, nmip_a);
                    if (vs >= 0) {
                        auto& vl = vol_pool_[vs];
                        vl.layer_stride = eff_stride;
                        if (nmip_a > 1u && tic_stride_a > 0u) {
                            const uint32_t nm_copy = std::min({vl.mip_levels, nmip_a, 8u});
                            for (uint32_t m = 0u; m < nm_copy; ++m) {
                                vl.cube_offsets[m] = static_cast<uint32_t>(tmi_a[m].src_offset);
                            }
                            vl.face_bytes = std::min<uint64_t>(
                                eff_stride, tmi_a[nm_copy - 1u].src_offset + tmi_a[nm_copy - 1u].src_bytes);
                        } else {
                            vl.face_bytes = eff_stride;
                        }
                        const uint64_t arr_end = tex_gva + static_cast<uint64_t>(depth) * eff_stride;
                        for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                            if (static_cast<int>(ovs) == vs) continue;
                            const auto& ovl = vol_pool_[ovs];
                            if (ovl.image != VK_NULL_HANDLE && ovl.gpu_va > tex_gva && ovl.gpu_va < arr_end &&
                                ovl.width < width) {
                                RetireVolSlot(ovs, cur_rt_frame);
                            }
                        }
                        bool migrated_any = false;
                        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                            auto& rts = rt_pool_[rs];
                            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= arr_end) continue;
                            if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, arr_fmt, tic_fmt, srgb,
                                                      rts.view_r32_uint != VK_NULL_HANDLE,
                                                      rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                            uint32_t lyr = 0u, mip = 0u;
                            if (!match_slice(rts.rt_va, rts.width, rts.height, eff_stride, &lyr, &mip)) continue;
                            if (lyr < vl.array_layers && mip < vl.mip_levels && rts.ever_rendered &&
                                rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                                ensure_cb();
                                if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                                    const VkImageSubresourceRange vrng = vl.FullRange();
                                    VkImageMemoryBarrier to_dst{};
                                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                    to_dst.image = vl.image;
                                    to_dst.subresourceRange = vrng;
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                    if (ctx_->CmdClearColorImage != nullptr) {
                                        VkClearColorValue cv{};
                                        if (!tegra::IsIntegerVkFormat(vl.format)) {
                                            cv.float32[0] = 0.0f; cv.float32[1] = 0.0f; cv.float32[2] = 0.0f; cv.float32[3] = 1.0f;
                                        }
                                        ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                                    }
                                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                                    VkImageMemoryBarrier to_dst{};
                                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                    to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                    to_dst.oldLayout = vl.layout;
                                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                    to_dst.image = vl.image;
                                    to_dst.subresourceRange = vl.FullRange();
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                }
                                VkImageMemoryBarrier src_b{};
                                src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                                src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                src_b.oldLayout = rts.layout;
                                src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                src_b.image = rts.image;
                                src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                                const uint32_t mw = std::max(1u, vl.width >> mip);
                                const uint32_t mh = std::max(1u, vl.height >> mip);
                                VkImageCopy ic{};
                                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, mip, lyr, 1u};
                                ic.extent = {std::min(rts.width, mw), std::min(rts.height, mh), 1u};
                                ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                                VkImageMemoryBarrier src_ro{};
                                src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                src_ro.image = rts.image;
                                src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                         0, 0, nullptr, 0, nullptr, 1, &src_ro);
                                rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                migrated_any = true;
                            }
                            rts.rt_va = 0ull;
                            rts.last_used_frame = cur_rt_frame;
                        }
                        if (migrated_any && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                            VkImageMemoryBarrier to_ro{};
                            to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                            to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            to_ro.image = vl.image;
                            to_ro.subresourceRange = vl.FullRange();
                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     0, 0, nullptr, 0, nullptr, 1, &to_ro);
                            vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        }
                        const std::pair<uint64_t, uint64_t> arng{tex_gva, arr_end > tex_gva ? (arr_end - tex_gva) : 0ull};
                        if (tex_cache_.InvalidateRanges(&arng, 1u) > 0u) {
                            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        }
                        if (++s_frame_cache_epoch == 0u) {
                            std::memset(s_tic_cache, 0, sizeof(s_tic_cache));
                            s_frame_cache_epoch = 1u;
                        }
                        BloomInsert(vol_va_bloom_, tex_gva);
                        RebuildImageRegistry();
                        const CachedTexture* vtex = GetVolSwizzledView(
                            vl, SurfaceViewVariant::Default, 0u, false, swizzle_bits, tic_fmt, true);
                        if (vtex == nullptr) vtex = &vl.tex;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
                        s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, vtex};
                        matched_rt = true;
                    }
                }
            } else if ((tex_type == 8u || tex_type == 3u) && width == height &&
                       width >= 16u && width <= 512u && depth >= 1u && depth <= 4u) {
                bool covered_by_existing_cube = false;
                for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                    const auto& ovl = vol_pool_[ovs];
                    if (ovl.gpu_va != 0ull && ovl.image != VK_NULL_HANDLE &&
                        (ovl.tex_type == 3u || ovl.tex_type == 8u) && ovl.layer_stride != 0ull &&
                        ovl.CubeCovers(tex_gva)) {
                        covered_by_existing_cube = true;
                        break;
                    }
                }
                const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                const uint32_t tws_g = (tic[3] >> 10) & 7u;
                const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, (tic[0] >> 7) & 7u, srgb);
                const uint32_t bpp_g = SurfaceFormatBpp(tic_vk_fmt);
                TegraMipLevelInfo tmi[16]{};
                size_t tic_stride = 0u;
                if (!covered_by_existing_cube) {
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
                }
                bool found_cube = false;
                uint64_t eff_stride = tic_stride;
                VkFormat cube_fmt = tic_vk_fmt;
                if (!covered_by_existing_cube) {
                    for (const auto& pb : passes) {
                        const uint64_t rva0 = (pb.rt_vas[0] != 0) ? pb.rt_vas[0] : pb.rt_va;
                        if (pb.width != width || pb.height != height) continue;
                        const VkFormat pb_fmt = ResolvePassRtFormat(pb, 0u, false);
                        if (!SurfaceFmtCompatible(pb_fmt, false, tic_vk_fmt, tic_fmt, false, false, false)) continue;
                        const bool exact_mrt6 = (rva0 == tex_gva && pb.rt_count == 6u && pb.rt_vas[1] > rva0);
                        const bool face_stride_hit =
                            (tic_stride > 0u && rva0 >= tex_gva &&
                             rva0 < tex_gva + static_cast<uint64_t>(total_faces) * tic_stride &&
                             ((rva0 - tex_gva) % tic_stride) == 0ull);
                        if (exact_mrt6 || face_stride_hit) {
                            eff_stride = exact_mrt6 ? (pb.rt_vas[1] - rva0) : static_cast<uint64_t>(tic_stride);
                            cube_fmt = pb_fmt;
                            found_cube = true;
                            break;
                        }
                    }
                }
                // Multi-frame rendered cubemaps (e.g. 1 face/frame across a triple-buffered ring) may have
                // all 6 faces already in rt_pool_ when a consumer pass switches to sampling this cubemap.
                if (!covered_by_existing_cube && !found_cube && tic_stride > 0u) {
                    const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
                    for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                        const auto& rts = rt_pool_[rs];
                        if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                        if (rts.width != width || rts.height != height) continue;
                        if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                                  rts.view_r32_uint != VK_NULL_HANDLE,
                                                  rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                        if (((rts.rt_va - tex_gva) % tic_stride) == 0ull) {
                            eff_stride = static_cast<uint64_t>(tic_stride);
                            cube_fmt = rts.vk_fmt;
                            found_cube = true;
                            break;
                        }
                    }
                }
                if (found_cube && eff_stride > 0ull) {
                    const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, cube_fmt);
                    if (vs >= 0) {
                        auto& vl = vol_pool_[vs];
                        vl.layer_stride = eff_stride;
                        const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * eff_stride;
                        // Deactivate any premature smaller sub-mip cubemap slot inside (tex_gva, cube_end)
                        // so future mip-chain renders route into this full parent cubemap.
                        for (uint32_t ovs = 0u; ovs < vol_pool_active_; ++ovs) {
                            if (static_cast<int>(ovs) == vs) continue;
                            auto& ovl = vol_pool_[ovs];
                            if (ovl.gpu_va > tex_gva && ovl.gpu_va < cube_end &&
                                ovl.width < width && (ovl.tex_type == 3u || ovl.tex_type == 8u)) {
                                ovl.gpu_va = 0ull;
                                ovl.last_used_frame = cur_rt_frame;
                            }
                        }
                        bool migrated_any = false;
                        bool retired_any = false;
                        for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                            auto& rts = rt_pool_[rs];
                            if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                            if (rts.width != width || rts.height != height) continue;
                            if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, cube_fmt, tic_fmt, false,
                                                      rts.view_r32_uint != VK_NULL_HANDLE,
                                                      rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                            if (((rts.rt_va - tex_gva) % eff_stride) != 0ull) continue;
                            const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - tex_gva) / eff_stride);
                            if (face_idx < vl.array_layers && rts.ever_rendered &&
                                rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                                ensure_cb();
                                if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                                    const VkImageSubresourceRange vrng = vl.FullRange();
                                    VkImageMemoryBarrier to_dst{};
                                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                    to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                    to_dst.image = vl.image;
                                    to_dst.subresourceRange = vrng;
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                    if (ctx_->CmdClearColorImage != nullptr) {
                                        VkClearColorValue cv{};
                                        if (!tegra::IsIntegerVkFormat(vl.format)) {
                                            cv.float32[0] = 0.0f; cv.float32[1] = 0.0f; cv.float32[2] = 0.0f; cv.float32[3] = 1.0f;
                                        }
                                        ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                                    }
                                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                } else if (vl.layout != VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                                    VkImageMemoryBarrier to_dst{};
                                    to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                    to_dst.srcAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT;
                                    to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                    to_dst.oldLayout = vl.layout;
                                    to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                    to_dst.image = vl.image;
                                    to_dst.subresourceRange = vl.FullRange();
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                    vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                }
                                VkImageMemoryBarrier src_b{};
                                src_b.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                src_b.srcAccessMask = VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
                                src_b.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                src_b.oldLayout = rts.layout;
                                src_b.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                src_b.image = rts.image;
                                src_b.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &src_b);
                                VkImageCopy ic{};
                                ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1u};
                                ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, face_idx, 1u};
                                ic.extent = {vl.width, vl.height, 1u};
                                ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                   vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ic);
                                VkImageMemoryBarrier src_ro{};
                                src_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                src_ro.srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                src_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                src_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                src_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                src_ro.image = rts.image;
                                src_ro.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 1u, 0, 1u};
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                         0, 0, nullptr, 0, nullptr, 1, &src_ro);
                                rts.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                migrated_any = true;
                            }
                            // Unlink VA so RebuildImageRegistry() hides this face immediately, while keeping
                            // rts.tex valid for any earlier pass in this frame; RetireStaleRtSlots frees it safely.
                            rts.rt_va = 0ull;
                            rts.last_used_frame = cur_rt_frame;
                            retired_any = true;
                        }
                        if (migrated_any && vl.layout == VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL) {
                            if (vl.mip_levels > 1u && ctx_->CmdBlitImage != nullptr) {
                                for (uint32_t m = 1u; m < vl.mip_levels; ++m) {
                                    const int32_t sw = static_cast<int32_t>((vl.width >> (m - 1u)) > 0u ? (vl.width >> (m - 1u)) : 1u);
                                    const int32_t sh = static_cast<int32_t>((vl.height >> (m - 1u)) > 0u ? (vl.height >> (m - 1u)) : 1u);
                                    const int32_t dw = static_cast<int32_t>((vl.width >> m) > 0u ? (vl.width >> m) : 1u);
                                    const int32_t dh = static_cast<int32_t>((vl.height >> m) > 0u ? (vl.height >> m) : 1u);
                                    VkImageMemoryBarrier to_src{};
                                    to_src.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                    to_src.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                    to_src.dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                    to_src.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                    to_src.newLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                    to_src.image = vl.image;
                                    to_src.subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 1u, 0, vl.array_layers};
                                    ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                             VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                                    VkImageBlit ib{};
                                    ib.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m - 1u, 0, vl.array_layers};
                                    ib.srcOffsets[1] = {sw, sh, 1};
                                    ib.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, m, 0, vl.array_layers};
                                    ib.dstOffsets[1] = {dw, dh, 1};
                                    ctx_->CmdBlitImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                       vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &ib, VK_FILTER_LINEAR);
                                }
                                VkImageMemoryBarrier to_ro[2]{};
                                to_ro[0].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                to_ro[0].srcAccessMask = VK_ACCESS_TRANSFER_READ_BIT;
                                to_ro[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                to_ro[0].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                to_ro[0].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                to_ro[0].image = vl.image;
                                to_ro[0].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, 0, vl.mip_levels - 1u, 0, vl.array_layers};
                                to_ro[1].sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                to_ro[1].srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                to_ro[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                to_ro[1].oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                to_ro[1].newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                to_ro[1].image = vl.image;
                                to_ro[1].subresourceRange = {VK_IMAGE_ASPECT_COLOR_BIT, vl.mip_levels - 1u, 1u, 0, vl.array_layers};
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                         0, 0, nullptr, 0, nullptr, 2, to_ro);
                            } else {
                                VkImageMemoryBarrier to_ro{};
                                to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                                to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                                to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                                to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                to_ro.image = vl.image;
                                to_ro.subresourceRange = vl.FullRange();
                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                         VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                         0, 0, nullptr, 0, nullptr, 1, &to_ro);
                            }
                            vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        } else if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                            ensure_cb();
                            const VkImageSubresourceRange vrng = vl.FullRange();
                            VkImageMemoryBarrier to_dst{};
                            to_dst.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            to_dst.dstAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            to_dst.oldLayout = VK_IMAGE_LAYOUT_UNDEFINED;
                            to_dst.newLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            to_dst.image = vl.image;
                            to_dst.subresourceRange = vrng;
                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                     VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                            if (ctx_->CmdClearColorImage != nullptr) {
                                VkClearColorValue cv{};
                                if (!tegra::IsIntegerVkFormat(vl.format)) {
                                    cv.float32[0] = 0.0f; cv.float32[1] = 0.0f; cv.float32[2] = 0.0f; cv.float32[3] = 1.0f;
                                }
                                ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                            }
                            VkImageMemoryBarrier to_ro{};
                            to_ro.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
                            to_ro.srcAccessMask = VK_ACCESS_TRANSFER_WRITE_BIT;
                            to_ro.dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
                            to_ro.oldLayout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                            to_ro.newLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                            to_ro.image = vl.image;
                            to_ro.subresourceRange = vrng;
                            ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                     VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT |
                                                         VK_PIPELINE_STAGE_VERTEX_SHADER_BIT |
                                                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                                                     0, 0, nullptr, 0, nullptr, 1, &to_ro);
                            vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                        }
                        const std::pair<uint64_t, uint64_t> cube_rng{tex_gva, cube_end > tex_gva ? (cube_end - tex_gva) : 0ull};
                        if (tex_cache_.InvalidateRanges(&cube_rng, 1u) > 0u || retired_any) {
                            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                        }
                        RebuildImageRegistry();
                        const SurfaceViewVariant cv_var =
                            (tex_type == 8u && vl.cube_array_view != VK_NULL_HANDLE)
                                ? SurfaceViewVariant::CubeArray
                                : ((vl.cube_view != VK_NULL_HANDLE)
                                       ? SurfaceViewVariant::Cube
                                       : SurfaceViewVariant::Default);
                        const CachedTexture* vtex = GetVolSwizzledView(
                            vl, cv_var, 0u, false, swizzle_bits, tic_fmt, true);
                        if (vtex == nullptr) vtex = &vl.tex;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(vtex));
                        s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, vtex};
                        matched_rt = true;
                    }
                }
            }
            if (matched_rt) continue;
            // Fallback RT match if MRT promotion did not apply to a single-layer RT with 2D-Array TIC.
            if (tex_type == 5u && depth >= 2u && depth <= 16u) {
                SurfaceQuery sq{};
                sq.gpu_va = tex_gva;
                sq.width = width;
                sq.height = height;
                sq.depth = depth;
                sq.tex_type = tex_type;
                sq.tic_fmt = tic_fmt;
                sq.want_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, srgb);
                sq.srgb = srgb;
                {
                    const uint32_t q_min_lod = tic[7] & 0xFu;
                    const uint32_t q_max_lod = (tic[7] >> 4) & 0xFu;
                    if (q_min_lod == q_max_lod && ((tic[3] >> 28) & 0xFu) > 0u) {
                        sq.single_mip = static_cast<int8_t>(q_min_lod);
                    }
                }
                sq.exclude_depth_va = cur_pass_zeta;
                const SurfaceMatch sm = image_registry_.Find(sq);
                if (sm.matched && sm.kind == SurfaceKind::Rt) {
                    const CachedTexture* reg_tex = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, comp_type, cur_rt_frame, /*allow_create=*/true,
                        b.tex_type == 3u);
                    if (reg_tex != nullptr) {
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(reg_tex));
                        s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, reg_tex};
                        last_any_matched_rt_ = true;
                        continue;
                    }
                }
            }

            const uint32_t min_mip = tic[7] & 0xFu;
            const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
            const bool maxwell_gob =
                (dr.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
            const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                  ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                  ((srgb ? 1ull : 0ull) << 10) |
                                  ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                  ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                  ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                  ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                  ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                  ((maxwell_gob ? 1ull : 0ull) << 52);
            const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
            const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
            const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
            const uint32_t tws = (tic[3] >> 10) & 7u;
            const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                       ? ((tic[3] & 0xFFFFu) << 5)
                                       : 0u;
            const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
            const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                          (width > 4096u || height > 4096u ||
                                           static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
            if (tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
                // Check if layer 0 in guest RAM is all zeros -> GPU-rendered static world shadow depth array!
                uint64_t z0_contig = 0;
                const uint64_t z0_cpu = translate_span(tex_gva, &z0_contig, user);
                bool z0_zero = true;
                if (z0_cpu >= 0x100000ull && z0_cpu < 0x4000000000ull && z0_contig >= 256u) {
                    const uint8_t* zp = fastmem_base + z0_cpu;
                    const size_t chk = z0_contig < 4096u ? static_cast<size_t>(z0_contig) : 4096u;
                    for (size_t k = 0; k < chk; ++k) {
                        if (zp[k] != 0u) { z0_zero = false; break; }
                    }
                }
                if (z0_zero) {
                    const uint32_t gm = (max_mip + 1u <= 8u) ? (max_mip + 1u) : 8u;
                    uint32_t moffs[8]{};
                    uint64_t cur_off = 0;
                    for (uint32_t m = 0; m < gm; ++m) {
                        moffs[m] = static_cast<uint32_t>(cur_off);
                        const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                        const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                        uint32_t mbh = bh_gobs;
                        while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
                        const uint64_t gx = (static_cast<uint64_t>(mw) * 2ull + 63ull) / 64ull;
                        const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
                        cur_off += gx * by * mbh * 512ull;
                    }
                    const uint64_t aln = 512ull * bh_gobs * (1ull << (tws & 7u));
                    const uint64_t lstride = (cur_off + aln - 1ull) & ~(aln - 1ull);
                    ensure_cb();
                    const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                    if (gds >= 0) {
                        RebuildImageRegistry();
                        const CachedTexture* dtex = &depth_pool_[gds].tex_array;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                        s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, dtex};
                        continue;
                    }
                }
            }
            if (is_sparse_array && translate_span != nullptr) {
                const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                const CachedTexture* up = existing;
                if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                    ensure_cb();
                    bool staging_full = false;
                    bool retried = false;
                    for (;;) {
                        const auto before = tex_cache_.GetFrameUploadStats().uploads;
                        up = tex_cache_.UploadSparseArrayFromTic(
                            upload_cb_, tex_gva, fastmem_base, translate_span, user,
                            width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                            comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                        if (!staging_full || !cb_open) break;
                        if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                            platform::Log("tex_cache: array layer exceeds staging capacity");
                            break;
                        }
                        flush_cb();
                        ensure_cb();
                        retried = true;
                    }
                }
                const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                apply_min_lod_clamp(eff);
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, eff};
                continue;
            }
            if (const auto* cached = tex_cache_.Find(tex_gva, width, height, vkey)) {
                bool keep_cached = true;
                if (cached->track_cpu_dirty) {
                    const uint64_t fcpu = translate_va(tex_gva, user);
                    uint32_t dy0 = 0, dy1 = 0;
                    if (fcpu >= 0x100000ull && fcpu < 0x4000000000ull &&
                        tex_cache_.CheckDirtyPitchR8(*cached, fastmem_base + fcpu, &dy0, &dy1)) {
                        ensure_cb();
                        bool st_full = false;
                        if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, fastmem_base + fcpu, dy0, dy1, &st_full) &&
                            st_full && cb_open) {
                            flush_cb();
                            ensure_cb();
                            tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, fastmem_base + fcpu, dy0, dy1, &st_full);
                        }
                    }
                } else {
                    const uint32_t cur_tex_f = static_cast<uint32_t>(wsi_frames_presented_);
                    if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                        cached->created_frame != cur_tex_f &&
                        cached->last_dirty_check_frame != cur_tex_f) {
                        // Cold off-screen texture skipped by MarkCpuDirtyEntries just returned on-screen:
                        // verify content hash once and stamp last_dirty_check_frame.
                        cached->cpu_dirty_pending = 1u;
                    }
                    if (cached->cpu_dirty_pending) {
                        if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                            keep_cached = false;
                        } else {
                            cached->last_dirty_check_frame = cur_tex_f;
                        }
                    }
                }
                if (keep_cached) {
                    const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                    if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                        tex_cache_.Ensure2dArrayView(eff);
                    }
                    apply_min_lod_clamp(eff);
                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                    s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, eff};
                    continue;
                }
            }
            uint64_t tex_contig = 0;
            const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                    : translate_va(tex_gva, user);
            if (tex_cpu < 0x100000ull || tex_cpu >= 0x4000000000ull) continue;
            ensure_cb();
            bool staging_full = false;
            const CachedTexture* up = tex_cache_.UploadFromTic(
                upload_cb_, tex_gva, fastmem_base + tex_cpu,
                width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                {fastmem_base, translate_span, user, capture_reads_});
            if (up == nullptr && staging_full && cb_open) {
                flush_cb();
                ensure_cb();
                up = tex_cache_.UploadFromTic(
                    upload_cb_, tex_gva, fastmem_base + tex_cpu,
                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                    {fastmem_base, translate_span, user, capture_reads_});
            }
            const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                tex_cache_.Ensure2dArrayView(eff);
            }
            out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
            s_tic_cache[tslot] = {dr.tic_pool_va, tic_key, s_frame_cache_epoch, eff};
            } // end for (ai)
        }
        if (dbg_f600) {
            for (size_t bi = 0; bi < cp->bindings.size() && bi < db_cnt; ++bi) {
                const auto& b = cp->bindings[bi];
                const auto* bt = (b.type == 2u) ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a)) : nullptr;
                const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                const bool is_fb = (bt == nullptr || bt == fallback_tex_);
                const bool is_buf = (b.type == 1u || b.type == 4u || b.type == 5u);
                platform::Log("gpu_dbg:   RES p[%u] b[%zu] t=%u st=%u cb=%u off=0x%x tex=0x%llx(%ux%u,fb=%d) samp=%d ssbo=0x%llx(%u) ubo=0x%llx(%u)",
                              d.pass_index, bi, b.type, st_idx, b.cbuf_index, b.cbuf_offset,
                              bt ? static_cast<unsigned long long>(bt->gpu_va) : 0ull,
                              bt ? bt->width : 0u, bt ? bt->height : 0u, is_fb ? 1 : 0,
                              (b.type == 2u && db[bi].b != 0) ? 1 : 0,
                              is_buf ? static_cast<unsigned long long>(db[bi].a) : 0ull,
                              is_buf ? static_cast<uint32_t>(db[bi].b) : 0u,
                              (b.cbuf_index < 18u) ? static_cast<unsigned long long>(dr.CbufGpuVa(st_idx, b.cbuf_index)) : 0ull,
                              (b.cbuf_index < 18u) ? dr.CbufSize(st_idx, b.cbuf_index) : 0u);
            }
            if (d.fs_gpu_va == 0x14741a200ull) {
                for (uint32_t cb : {3u, 4u, 5u}) {
                    const uint64_t cb_va = dr.CbufGpuVa(1, cb);
                    const uint32_t cb_sz = dr.CbufSize(1, cb);
                    if (cb_va >= ubo_ring_.GpuBase() && cb_sz >= 64u) {
                        const uint64_t ro = cb_va - ubo_ring_.GpuBase();
                        float fv[16]{};
                        std::memcpy(fv, ubo_ring_.MappedBase() + ro, 64);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[0..7]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[0], fv[1], fv[2], fv[3], fv[4], fv[5], fv[6], fv[7]);
                        platform::Log("gpu_dbg: f701 TONEMAP cb%u[8..15]: %.4f %.4f %.4f %.4f | %.4f %.4f %.4f %.4f",
                                      cb, fv[8], fv[9], fv[10], fv[11], fv[12], fv[13], fv[14], fv[15]);
                    }
                }
            }
        }
    }
    const uint64_t t_tex_ser = TexProfNowNs();

    // Resolve Maxwell3D Transform Feedback target buffers into persistent GPU-written ssbo_pool_
    // slices BEFORE relocation and GW->VB aliasing so downstream passes read the skinned vertices.
    // Pre-coalesce overlapping/nearby XFB spans in this frame so tightly-packed sub-meshes never
    // fragment or trigger cascading mid-frame SSBO relocations.
    draw_xfb_res_.clear();
    if (ctx_ != nullptr && ctx_->has_transform_feedback) {
        struct XfbSpan { uint64_t va; uint64_t end; };
        std::vector<XfbSpan> xfb_spans;
        for (size_t di = 0; di < n; ++di) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u || xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + xi->buf_start_off[b];
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                xfb_spans.push_back({dst_va, dst_va + dst_sz});
            }
        }
        if (!xfb_spans.empty()) {
            std::sort(xfb_spans.begin(), xfb_spans.end(),
                      [](const XfbSpan& a, const XfbSpan& b) { return a.va < b.va; });
            constexpr uint64_t kXfbMaxSpan = 4ull * 1024ull * 1024ull;
            size_t wi = 0u;
            for (size_t ri = 1u; ri < xfb_spans.size(); ++ri) {
                const uint64_t merged_end = (xfb_spans[ri].end > xfb_spans[wi].end)
                                                ? xfb_spans[ri].end : xfb_spans[wi].end;
                // Merge overlapping or strictly touching XFB writes (0-byte gap) so non-XFB static
                // VB/IB/UBO slices sitting between distinct XFB sub-meshes are never swallowed.
                if (xfb_spans[ri].va <= xfb_spans[wi].end &&
                    merged_end - xfb_spans[wi].va <= kXfbMaxSpan) {
                    xfb_spans[wi].end = merged_end;
                } else {
                    xfb_spans[++wi] = xfb_spans[ri];
                }
            }
            xfb_spans.resize(wi + 1u);
            std::vector<uint64_t> xfb_vas(xfb_spans.size());
            std::vector<uint64_t> xfb_ends(xfb_spans.size());
            for (size_t i = 0; i < xfb_spans.size(); ++i) {
                xfb_vas[i] = xfb_spans[i].va;
                xfb_ends[i] = xfb_spans[i].end;
            }
            EvictStaleXfbSsbos(cur_frame32, xfb_vas.data(), xfb_ends.data(), xfb_spans.size());
            for (const auto& sp : xfb_spans) {
                const uint32_t ssz = static_cast<uint32_t>(sp.end - sp.va);
                uint32_t dummy_sz = 0u;
                (void)ResolvePersistentSsbo(
                    fastmem_base, sp.va, ssz, /*is_written=*/true,
                    translate_va, user, &dummy_sz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
            }
        } else {
            EvictStaleXfbSsbos(cur_frame32, nullptr, nullptr, 0u);
        }
        const uint64_t ssbo_base_xfb = ssbo_pool_.GpuBase();
        for (size_t di = 0; di < n; ++di) {
            const DrawXfbInfo* xi = draw_res[di].xfb;
            if (xi == nullptr || xi->buf_enable_mask == 0u) continue;
            if (draw_xfb_res_.empty()) draw_xfb_res_.resize(n);
            auto& xr = draw_xfb_res_[di];
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xi->buf_enable_mask & (1u << b)) == 0u) continue;
                const uint32_t soff = xi->buf_start_off[b];
                if (xi->buf_size[b] == 0u) continue;
                const uint64_t dst_va = xi->buf_va[b] + soff;
                uint32_t dst_sz = (xi->buf_size[b] + 3u) & ~3u;
                if (dst_sz > 32u * 1024u * 1024u) dst_sz = 32u * 1024u * 1024u;
                uint32_t hsz = 0u;
                const uint64_t hva = ResolvePersistentSsbo(
                    fastmem_base, dst_va, dst_sz, /*is_written=*/true,
                    translate_va, user, &hsz, translate_span,
                    /*defer_gw_sync=*/false, /*exact_size=*/true, /*is_xfb=*/true);
                if (hva >= ssbo_base_xfb && hsz >= 4u) {
                    const uint64_t hoff = (hva - ssbo_base_xfb) & ~3ull;
                    const uint32_t bsz = ((dst_sz <= hsz ? dst_sz : hsz) & ~3u);
                    if (hoff + bsz <= ssbo_pool_.Capacity() && bsz >= 4u) {
                        xr.host_off[b] = hoff;
                        xr.size[b] = bsz;
                        xr.mask |= static_cast<uint8_t>(1u << b);
                    }
                }
            }
        }
    }

    const auto moved = ssbo_relocs_.size();
    // If any graphics draw grew or absorbed a GPU-written SSBO mid-frame, patch earlier compute and
    // graphics bindings so every dispatch and draw on this transition frame sees the unified host slice.
    if (!ssbo_relocs_.empty()) {
        auto remap_va_sz = [&](uint64_t& va, uint32_t& sz) {
            for (const auto& rl : ssbo_relocs_) {
                if (va >= rl.old_hva && va < rl.old_hva + rl.old_sz) {
                    const uint64_t rel = va - rl.old_hva;
                    va = rl.new_hva + rel;
                    const uint32_t max_avail = (rel < rl.new_sz) ? static_cast<uint32_t>(rl.new_sz - rel) : 0u;
                    if (max_avail > sz) sz = max_avail;
                }
            }
        };
        if (computes != nullptr) {
            for (auto& c : *computes) {
                for (size_t bi = 0; bi < kMaxShaderBindings; ++bi) {
                    if (c.bound_ssbo_va[bi] != 0ull) {
                        remap_va_sz(c.bound_ssbo_va[bi], c.bound_ssbo_sz[bi]);
                    }
                }
                for (uint32_t sl = 0; sl < 8u; ++sl) {
                    if (c.cbuf_gpu_va[sl] != 0ull) {
                        remap_va_sz(c.cbuf_gpu_va[sl], c.cbuf_size[sl]);
                    }
                }
            }
        }
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        // Storage allocations and pipeline metadata are frozen at this join.
        // Workers own disjoint draw and descriptor ranges. Each draw observes
        // the full relocation chain in publication order.
        auto relocate = [&](uint32_t begin, uint32_t end) {
            uint32_t r_last_pid = 0;
            const shader::CompiledPipeline* r_last_cp = nullptr;
            for (size_t di = begin; di < end; ++di) {
                const auto& d = draws[di];
                auto& dr = draw_res[di];
                if (d.pipeline_id != 0) {
                    const shader::CompiledPipeline* cp = (d.pipeline_id == r_last_pid)
                                                             ? r_last_cp
                                                             : pipe_cache_.FindById(d.pipeline_id);
                    r_last_pid = d.pipeline_id;
                    r_last_cp = cp;
                    if (cp != nullptr) {
                        DrawBoundSlot* const db = MutableDrawBoundsFor(di);
                        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                            const uint8_t bt = cp->bindings[bi_u8].type;
                            if ((bt == 1u || bt == 4u || bt == 5u) && db[bi_u8].a != 0ull) {
                                uint32_t bsz = static_cast<uint32_t>(db[bi_u8].b);
                                remap_va_sz(db[bi_u8].a, bsz);
                                db[bi_u8].b = bsz;
                            }
                        }
                    }
                }
                if (dr.cbufs != nullptr && dr.cbufs->owner_draw == di) {
                    DrawCbufBlock* blk = dr.cbufs;
                    for (uint32_t st = 0; st < 3u; ++st) {
                        uint32_t m = blk->valid_mask[st];
                        while (m != 0u) {
                            const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                            m &= m - 1u;
                            auto& ce = blk->Entry(st, sl);
                            if (ce.host_va != 0ull) {
                                remap_va_sz(ce.host_va, ce.size);
                            }
                        }
                    }
                }
                uint32_t vm = dr.vb_in_ssbo_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    uint64_t hva = ssbo_base + dr.host_vb_off[s];
                    uint32_t dummy_sz = 0;
                    remap_va_sz(hva, dummy_sz);
                    if (hva >= ssbo_base) dr.host_vb_off[s] = hva - ssbo_base;
                }
                if (dr.ib_in_ssbo) {
                    uint64_t hva = ssbo_base + dr.host_ib_off;
                    uint32_t dummy_sz = 0;
                    remap_va_sz(hva, dummy_sz);
                    if (hva >= ssbo_base) dr.host_ib_off = hva - ssbo_base;
                }
                if (!draw_xfb_res_.empty() && di < draw_xfb_res_.size() && draw_xfb_res_[di].mask != 0u) {
                    auto& xr = draw_xfb_res_[di];
                    for (uint32_t b = 0u; b < 4u; ++b) {
                        if ((xr.mask & (1u << b)) == 0u) continue;
                        uint64_t hva = ssbo_base + xr.host_off[b];
                        uint32_t dummy_sz = 0;
                        remap_va_sz(hva, dummy_sz);
                        if (hva >= ssbo_base) xr.host_off[b] = hva - ssbo_base;
                    }
                }
            }
        };
        RunParallelFor(static_cast<uint32_t>(n),
            [](uint32_t begin, uint32_t end, uint32_t, void* ctx) {
                (*static_cast<decltype(relocate)*>(ctx))(begin, end);
            }, &relocate);
        ssbo_relocs_.clear();
    }

    // Refresh GPU-written SSBO ranges AFTER graphics draws (including Geometry Shaders!) have resolved their SSBOs,
    // then resolve GPU-written indirect draw buffers & compacted index buffers against ssbo_pool_.
    const uint64_t t_reloc = TexProfNowNs();
    uint64_t t_indirect = 0, t_fill = 0;
    const bool need_serial_vb_ib_alias =
        (!used_parallel_tex) || gpu_written_dirty_ || !draw_xfb_res_.empty() ||
        gw_small_reactivated_.load(std::memory_order_relaxed);
    RefreshGpuWrittenRanges();
    {
        const uint64_t ssbo_base = ssbo_pool_.GpuBase();
        const auto& gss = gpu_written_ranges_;
        const GpuSsboRange* last_gw_r = nullptr;
        auto touch_gw_range = [&](const GpuSsboRange* r) {
            if (r->entry_idx < ssbo_entries_.size() &&
                ssbo_entries_[r->entry_idx].last_used_frame != cur_frame32) {
                ssbo_entries_[r->entry_idx].last_used_frame = cur_frame32;
            }
        };
        auto find_ssbo_off = [&](uint64_t gva, uint32_t need_bytes, uint64_t* out_off,
                                 bool skip_xfb = false) -> bool {
            if (last_gw_r != nullptr && gva >= last_gw_r->gva && gva + need_bytes <= last_gw_r->end &&
                last_gw_r->hva >= ssbo_base && (!skip_xfb || !last_gw_r->xfb_only)) {
                *out_off = (last_gw_r->hva - ssbo_base) + (gva - last_gw_r->gva);
                return true;
            }
            if (const auto* r = FindCoveringGpuWrittenRange(gva, need_bytes)) {
                if (r->hva >= ssbo_base && (!skip_xfb || !r->xfb_only)) {
                    last_gw_r = r;
                    touch_gw_range(r);
                    *out_off = (r->hva - ssbo_base) + (gva - r->gva);
                    return true;
                }
            }
            return false;
        };
        if (need_serial_vb_ib_alias && !gss.empty()) {
            const uint64_t min_g = gpu_written_min_g_;
            const uint64_t max_e = gpu_written_max_e_;
            const bool gw_bloom_all = gpu_written_bloom_all_;
            uint32_t vb_ssbo_hits = 0u;
            uint32_t ib_ssbo_hits = 0u;
            for (size_t di = 0; di < n; ++di) {
                auto& dr = draw_res[di];
                const auto& st_vb = dr.State();
                uint32_t vm = dr.vb_valid_mask;
                while (vm != 0u) {
                    const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                    vm &= vm - 1u;
                    const uint64_t vb_bias_b =
                        ((st_vb.vb_instanced_mask & (1u << s)) == 0u && dr.vb_vertex_bias > 0)
                            ? (static_cast<uint64_t>(dr.vb_vertex_bias) * st_vb.vb_stride[s])
                            : 0ull;
                    const uint64_t vgva = dr.vb_gpu_va[s] + vb_bias_b;
                    if (vgva < min_g || vgva >= max_e) continue;
                    if (!gw_bloom_all && !GwBloomMayContain(gpu_written_bloom_, vgva & ~0xFFFFull)) continue;
                    uint64_t vb_off = 0;
                    if (find_ssbo_off(vgva, 4u, &vb_off)) {
                        dr.host_vb_off[s] = vb_off;
                        dr.vb_in_ssbo_mask |= static_cast<uint16_t>(1u << s);
                        ++vb_ssbo_hits;
                    }
                }
                if (dr.indexed && dr.indirect_gpu_va == 0 && dr.ib_gpu_va != 0) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    const uint64_t ib_va = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz;
                    if (ib_va >= min_g && ib_va < max_e &&
                        (gw_bloom_all || GwBloomMayContain(gpu_written_bloom_, ib_va & ~0xFFFFull))) {
                        uint64_t ib_off = 0;
                        if (find_ssbo_off(ib_va, 4u, &ib_off, /*skip_xfb=*/true)) {
                            dr.host_ib_off = ib_off;
                            dr.ib_in_ssbo = true;
                            ++ib_ssbo_hits;
                        }
                    }
                }
            }
            static uint32_t s_vb_ssbo_logs = 0u;
            if ((vb_ssbo_hits > 0u || ib_ssbo_hits > 0u) && s_vb_ssbo_logs < 8u) {
                ++s_vb_ssbo_logs;
                platform::Log("gpu_rec: aliased GPU-written vb_ssbo=%u ib_ssbo=%u (gw_ranges=%zu)",
                              vb_ssbo_hits, ib_ssbo_hits, gss.size());
            }
        }
        struct IbCacheSlot {
            uint64_t gva;
            uint64_t need;
            uint64_t hva;
            uint32_t epoch;
            uint32_t pool_epoch;
        };
        static constexpr uint32_t kIndIbCacheSlots = 4096u;
        static IbCacheSlot s_ib_cache[kIndIbCacheSlots];
        uint64_t last_ind_ib_span_gva = 0, last_ind_ib_span_end = 0;
        uint32_t ind_cnt = indirect_draw_count_.load(std::memory_order_relaxed);
        if (ind_cnt > kMaxIndirectDraws) ind_cnt = kMaxIndirectDraws;
        static std::vector<uint32_t> s_ind_ro_ib_draws;
        s_ind_ro_ib_draws.clear();
        if (ind_cnt >= 64u && !gss.empty()) {
            // Parallel 4-worker GPU-written indirect command & IB SSBO resolution (with per-worker 1-entry range cache).
            struct IndParCtx {
                ParallelRecorder* self;
                DrawResources* draw_res;
                const uint32_t* ind_buf;
                uint64_t ssbo_base;
                uint32_t cur_frame;
                std::vector<uint32_t> fallbacks[kMaxWorkers];
            } ictx{this, draw_res.data(), indirect_draw_buf_, ssbo_base, cur_frame32, {}};
            RunParallelFor(
                ind_cnt,
                [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                    auto* c = static_cast<IndParCtx*>(u);
                    const uint32_t w = wid & 3u;
                    auto& fb = c->fallbacks[w];
                    const GpuSsboRange* lr = nullptr;
                    auto match_gw = [&](uint64_t gva, uint32_t need_b, uint64_t* out_o) -> bool {
                        if (lr != nullptr && gva >= lr->gva && gva + need_b <= lr->end && lr->hva >= c->ssbo_base) {
                            *out_o = (lr->hva - c->ssbo_base) + (gva - lr->gva);
                            return true;
                        }
                        if (const auto* r = c->self->FindCoveringGpuWrittenRange(gva, need_b)) {
                            if (r->hva >= c->ssbo_base) {
                                lr = r;
                                c->self->ssbo_entries_[r->entry_idx].TouchFromWorker(c->cur_frame);
                                *out_o = (r->hva - c->ssbo_base) + (gva - r->gva);
                                return true;
                            }
                        }
                        return false;
                    };
                    for (uint32_t ii = begin; ii < end; ++ii) {
                        const uint32_t di = c->ind_buf[ii];
                        auto& dr = c->draw_res[di];
                        const uint32_t need = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                        bool need_serial = false;
                        uint64_t off = 0;
                        if (match_gw(dr.indirect_gpu_va, need, &off)) {
                            dr.host_indirect_off = off;
                            dr.indirect_in_ssbo = true;
                        } else {
                            need_serial = true;
                        }
                        if (dr.indexed && dr.ib_gpu_va != 0) {
                            uint64_t ib_off = 0;
                            if (match_gw(dr.ib_gpu_va, 4u, &ib_off)) {
                                dr.host_ib_off = ib_off;
                                dr.ib_in_ssbo = true;
                            } else {
                                need_serial = true;
                            }
                        }
                        if (need_serial) fb.push_back(di);
                    }
                },
                &ictx);
            for (uint32_t w = 0; w < kMaxWorkers; ++w) {
                s_ind_ro_ib_draws.insert(s_ind_ro_ib_draws.end(),
                                         ictx.fallbacks[w].begin(), ictx.fallbacks[w].end());
            }
            if (s_ind_ro_ib_draws.size() > 1u && parallel_def_cb) {
                std::sort(s_ind_ro_ib_draws.begin(), s_ind_ro_ib_draws.end());
            }
        } else {
            if (ind_cnt > 1u && parallel_def_cb) {
                std::sort(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
            }
            s_ind_ro_ib_draws.assign(indirect_draw_buf_, indirect_draw_buf_ + ind_cnt);
        }
        for (const uint32_t di : s_ind_ro_ib_draws) {
            auto& dr = draw_res[di];
            if (!dr.indirect_in_ssbo) {
                const uint32_t need = dr.is_mesh_draw ? 8u : (dr.indexed ? 20u : 16u);
                uint64_t off = 0;
                if (find_ssbo_off(dr.indirect_gpu_va, need, &off)) {
                    dr.host_indirect_off = off;
                    dr.indirect_in_ssbo = true;
                } else {
                    const uint64_t icpu = translate_va(dr.indirect_gpu_va, user);
                    uint64_t hva = 0;
                    if (icpu >= 0x100000ull && icpu < 0x4000000000ull &&
                        vtx_ring_.PushCopy(fastmem_base + icpu, need, 16, &hva)) {
                        dr.host_indirect_off = hva - vtx_ring_.GpuBase();
                        dr.indirect_in_ssbo = false;
                    }
                }
            }
            if (dr.indexed && dr.ib_gpu_va != 0 && !dr.ib_in_ssbo) {
                uint64_t ib_off = 0;
                if (find_ssbo_off(dr.ib_gpu_va, 4u, &ib_off)) {
                    dr.host_ib_off = ib_off;
                    dr.ib_in_ssbo = true;
                } else {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    uint64_t need_ib = dr.ib_limit_bytes;
                    const uint64_t cpu_end =
                        (static_cast<uint64_t>(dr.ib_first) + draws[di].vertex_count) * isz;
                    if (cpu_end > need_ib) need_ib = cpu_end;
                    uint32_t ind_w[5]{};
                    if (dr.indirect_in_ssbo && dr.host_indirect_off + 20u <= ssbo_pool_.Capacity()) {
                        std::memcpy(ind_w, ssbo_pool_.MappedBase() + dr.host_indirect_off, 20u);
                        if (ind_w[0] > 0u && ind_w[0] <= 16777216u && ind_w[2] <= 67108864u) {
                            const uint64_t gpu_end =
                                (static_cast<uint64_t>(ind_w[2]) + ind_w[0]) * isz;
                            if (gpu_end > need_ib) need_ib = gpu_end;
                        }
                    }
                    if (need_ib < 65536u) need_ib = 65536u;
                    if (need_ib > 16ull * 1024 * 1024) need_ib = 16ull * 1024 * 1024;
                    auto ind_ib_hash = [](uint64_t a) -> uint32_t {
                        return static_cast<uint32_t>((((a >> 12) ^ (a >> 16) ^ (a >> 28)) * 0x9e3779b9u) >> 20) &
                               (kIndIbCacheSlots - 1u);
                    };
                    uint64_t ib_req_gva = dr.ib_gpu_va;
                    uint64_t ib_sub_off = 0;
                    if (need_ib <= 65536u) {
                        const uint64_t ib_blk = dr.ib_gpu_va & ~0xFFFFull;
                        const uint64_t sub = dr.ib_gpu_va - ib_blk;
                        const uint64_t cand_need = (sub + need_ib + 65535ull) & ~65535ull;
                        const auto& bc = s_ib_cache[ind_ib_hash(ib_blk)];
                        if (bc.epoch == s_frame_cache_epoch && bc.pool_epoch == ssbo_pool_epoch_ &&
                            bc.gva == ib_blk && cand_need <= bc.need && bc.hva >= ssbo_base) {
                            dr.host_ib_off = (bc.hva - ssbo_base) + sub;
                            dr.ib_in_ssbo = true;
                            continue;
                        }
                        uint64_t span = 0;
                        bool span_ok = false;
                        if (ib_blk >= last_ind_ib_span_gva && ib_blk < last_ind_ib_span_end) {
                            span = last_ind_ib_span_end - ib_blk;
                            span_ok = true;
                        } else if (translate_span != nullptr) {
                            const uint64_t blk_cpu = translate_span(ib_blk, &span, user);
                            if (blk_cpu >= 0x100000ull && span > 0) {
                                last_ind_ib_span_gva = ib_blk;
                                last_ind_ib_span_end = ib_blk + span;
                                span_ok = true;
                            }
                        }
                        if (span_ok && span >= sub + need_ib) {
                            ib_req_gva = ib_blk;
                            ib_sub_off = sub;
                            need_ib = cand_need;
                            if (need_ib > span) need_ib = span;
                        }
                    }
                    need_ib = (need_ib + 4095ull) & ~4095ull;
                    auto& ibc = s_ib_cache[ind_ib_hash(ib_req_gva)];
                    uint64_t ib_hva = 0;
                    if (ibc.epoch == s_frame_cache_epoch && ibc.pool_epoch == ssbo_pool_epoch_ &&
                        ibc.gva == ib_req_gva &&
                        need_ib <= ibc.need && ibc.hva >= ssbo_base) {
                        ib_hva = ibc.hva;
                    } else {
                        ib_hva = ResolvePersistentSsbo(
                            fastmem_base, ib_req_gva, static_cast<uint32_t>(need_ib), false,
                            translate_va, user, nullptr, translate_span);
                        if (ib_hva >= ssbo_base) {
                            ibc = {ib_req_gva, need_ib, ib_hva, s_frame_cache_epoch, ssbo_pool_epoch_};
                        }
                    }
                    if (ib_hva >= ssbo_base) {
                        dr.host_ib_off = (ib_hva - ssbo_base) + ib_sub_off;
                        dr.ib_in_ssbo = true;
                    }
                }
            }
        }
        if (prof_tex) t_indirect = TexProfNowNs();
        // General GPU pointer-list constant scatter-fill (e.g. indirect draw record reset VS):
        // Batches all targets into a single host vkCmdCopyBuffer before the pass executes, keeping
        // full GPU timeline ordering (reset -> GS atomic compaction -> vkCmdDrawIndexedIndirect).
        ptr_list_fills_.clear();
        ptr_list_copy_regions_.clear();
        if (pipe_cache_.HasAnyPtrListFill()) {
        uint32_t pf_last_pid = 0;
        const shader::CompiledPipeline* pf_last_cp = nullptr;
        uint64_t pf_last_pg = UINT64_MAX, pf_last_pcpu = 0;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            if (d.pipeline_id == 0u || d.vertex_count == 0u || d.vertex_count > 262144u) continue;
            const auto* cp = (d.pipeline_id == pf_last_pid) ? pf_last_cp : pipe_cache_.FindById(d.pipeline_id);
            pf_last_pid = d.pipeline_id;
            pf_last_cp = cp;
            if (!cp || !cp->ptr_list_fill.valid) continue;
            const auto& fill = cp->ptr_list_fill;
            const auto& dr = draw_res[di];
            if (fill.cbuf_index >= 18u || fill.word_count == 0u || fill.word_count > 16u) continue;
            uint64_t list_gva = 0;
            uint32_t list_size = 0;
            const uint32_t cb_bit = 1u << fill.cbuf_index;
            const DrawCbufBlock* const dr_cb = dr.cbufs;
            if (dr_cb != nullptr && (dr_cb->present_mask[0] & cb_bit) != 0u) {
                const auto& ce = dr_cb->Entry(0, fill.cbuf_index);
                if ((dr_cb->valid_mask[0] & cb_bit) != 0u &&
                    ce.host_va >= ubo_ring_.GpuBase() && fill.cbuf_offset + 12u <= ce.size) {
                    const uint64_t ro = ce.host_va - ubo_ring_.GpuBase();
                    std::memcpy(&list_gva, ubo_ring_.MappedBase() + ro + fill.cbuf_offset, 8);
                    std::memcpy(&list_size, ubo_ring_.MappedBase() + ro + fill.cbuf_offset + 8u, 4);
                } else if ((dr_cb->guest_mask[0] & cb_bit) != 0u && ce.guest_va != 0ull) {
                    const uint64_t ccpu = translate_va(ce.guest_va + fill.cbuf_offset, user);
                    if (ccpu >= 0x100000ull && ccpu < 0x4000000000ull) {
                        std::memcpy(&list_gva, fastmem_base + ccpu, 8);
                        std::memcpy(&list_size, fastmem_base + ccpu + 8u, 4);
                    }
                }
            }
            list_gva &= 0xFFFFFFFFFFull;
            if (list_gva < 0x100000ull) continue;
            const uint64_t stride = fill.stride ? fill.stride : 8u;
            const uint64_t req_end = static_cast<uint64_t>(d.first_vertex) + d.vertex_count;
            if (list_size > 0 && req_end > static_cast<uint64_t>(list_size) / stride) continue;
            const uint32_t fill_bytes = fill.word_count * 4u;
            uint64_t tmpl_hva = 0;
            if (!vtx_ring_.PushCopy(fill.words, fill_bytes, 16u, &tmpl_hva)) continue;
            const uint64_t tmpl_off = tmpl_hva - vtx_ring_.GpuBase();
            const uint32_t first_reg = static_cast<uint32_t>(ptr_list_copy_regions_.size());
            uint64_t cur_va = list_gva + static_cast<uint64_t>(d.first_vertex) * stride;
            uint32_t rem = d.vertex_count;
            uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
            while (rem > 0u) {
                uint64_t contig = 0;
                const uint64_t lcpu = translate_span ? translate_span(cur_va, &contig, user)
                                                     : translate_va(cur_va, user);
                if (lcpu < 0x100000ull || lcpu >= 0x4000000000ull) break;
                if (!translate_span) contig = 0x1000u - (cur_va & 0xFFFu);
                uint32_t take = static_cast<uint32_t>(contig / stride);
                if (take == 0u) {
                    // Straddles a page boundary: read 8 bytes across page
                    uint64_t ptr = 0;
                    uint8_t pb[8]{};
                    for (uint32_t b = 0; b < 8u; ++b) {
                        const uint64_t bc = translate_va(cur_va + b, user);
                        if (bc >= 0x100000ull && bc < 0x4000000000ull) pb[b] = fastmem_base[bc];
                    }
                    std::memcpy(&ptr, pb, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr >= 0x100000ull) {
                        uint64_t soff = 0;
                        if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                            ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                        } else {
                            const uint64_t pcpu = translate_va(ptr, user);
                            if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                                (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                                std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                            }
                        }
                    }
                    cur_va += stride;
                    --rem;
                    continue;
                }
                if (take > rem) take = rem;
                const uint8_t* psrc = fastmem_base + lcpu;
                for (uint32_t k = 0; k < take; ++k) {
                    uint64_t ptr = 0;
                    std::memcpy(&ptr, psrc + static_cast<size_t>(k) * stride, 8);
                    ptr &= 0xFFFFFFFFFFull;
                    if (ptr < 0x100000ull) continue;
                    uint64_t soff = 0;
                    if (find_ssbo_off(ptr, fill_bytes, &soff)) {
                        ptr_list_copy_regions_.push_back(VkBufferCopy{tmpl_off, soff, fill_bytes});
                    } else {
                        const uint64_t pg = ptr & ~0xFFFull;
                        uint64_t pcpu = 0;
                        if (pg == pf_last_pg) {
                            pcpu = pf_last_pcpu + (ptr & 0xFFFu);
                        } else {
                            const uint64_t base_cpu = translate_va(pg, user);
                            if (base_cpu >= 0x100000ull && base_cpu < 0x4000000000ull) {
                                pf_last_pg = pg;
                                pf_last_pcpu = base_cpu;
                                pcpu = base_cpu + (ptr & 0xFFFu);
                            }
                        }
                        if (pcpu >= 0x100000ull && pcpu < 0x4000000000ull &&
                            (ptr & 0xFFFu) + fill_bytes <= 0x1000u) {
                            std::memcpy(fastmem_mut + pcpu, fill.words, fill_bytes);
                        }
                    }
                }
                cur_va += static_cast<uint64_t>(take) * stride;
                rem -= take;
            }
            const uint32_t reg_cnt = static_cast<uint32_t>(ptr_list_copy_regions_.size()) - first_reg;
            if (reg_cnt > 0u) {
                ptr_list_fills_.push_back(PtrListFillBatch{d.pass_index, first_reg, reg_cnt});
            }
        }
        } // HasAnyPtrListFill
        if (prof_tex) t_fill = TexProfNowNs();
    }

    // Lower Maxwell3D Quads (topo=7) and QuadStrip (topo=8) draws into host TRIANGLE_LIST index buffers
    // in vtx_ring_ using Lichii's exact quad triangulation swizzles (Vulkan has no native quad topology).
    {
        static constexpr uint32_t kQuadsSwizzle[6] = {0u, 1u, 2u, 0u, 2u, 3u};
        static constexpr uint32_t kQuadStripSwizzle[6] = {0u, 3u, 1u, 0u, 2u, 3u};
        bool expanded_any_quads = false;
        for (size_t di = 0; di < n; ++di) {
            const auto& d = draws[di];
            if (d.topology != 7u && d.topology != 8u) continue;
            auto& dr = draw_res[di];
            if (dr.is_mesh_draw || dr.indirect_gpu_va != 0ull) continue;
            const bool is_strip = (d.topology == 8u);
            const uint32_t num_quads = is_strip
                                           ? ((d.vertex_count >= 4u) ? ((d.vertex_count - 2u) / 2u) : 0u)
                                           : (d.vertex_count / 4u);
            if (num_quads == 0u || num_quads > (1u << 22)) {
                dr.quad_tri_count = UINT32_MAX; // skip degenerate <4-vertex quad draw
                continue;
            }
            const uint32_t new_vc = num_quads * 6u;
            const uint32_t* swiz = is_strip ? kQuadStripSwizzle : kQuadsSwizzle;
            const uint32_t stride = is_strip ? 2u : 4u;
            if (dr.indexed && dr.host_ib_off != UINT64_MAX) {
                const uint8_t* src_base = dr.ib_in_ssbo ? ssbo_pool_.MappedBase() : vtx_ring_.MappedBase();
                const uint64_t src_cap = dr.ib_in_ssbo ? ssbo_pool_.Capacity() : vtx_ring_.Capacity();
                if (src_base == nullptr) continue;
                const bool src_u32 = (dr.ib_format == 2u);
                const bool src_u8 = dr.ib_in_ssbo && (dr.ib_format == 0u || dr.ib_format == kIbWidenedFromU8);
                const uint32_t src_esz = src_u32 ? 4u : (src_u8 ? 1u : 2u);
                const uint64_t src_need = static_cast<uint64_t>(d.vertex_count) * src_esz;
                if (dr.host_ib_off + src_need > src_cap) continue;
                const uint8_t* sptr = src_base + dr.host_ib_off;
                if (src_u32) {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                    const auto* src = reinterpret_cast<const uint32_t*>(sptr);
                    for (uint32_t q = 0; q < num_quads; ++q) {
                        const uint32_t base = q * stride;
                        for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 2u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                } else {
                    const size_t out_bytes = static_cast<size_t>(new_vc) * 2u;
                    void* dst_raw = nullptr;
                    uint64_t dst_gpu = 0;
                    if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                    auto* dst = reinterpret_cast<uint16_t*>(dst_raw);
                    if (src_u8) {
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = static_cast<uint16_t>(sptr[base + swiz[k]]);
                        }
                    } else {
                        const auto* src = reinterpret_cast<const uint16_t*>(sptr);
                        for (uint32_t q = 0; q < num_quads; ++q) {
                            const uint32_t base = q * stride;
                            for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = src[base + swiz[k]];
                        }
                    }
                    dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                    dr.ib_in_ssbo = false;
                    dr.ib_format = 1u;
                    dr.quad_tri_count = new_vc;
                    expanded_any_quads = true;
                }
            } else if (!dr.indexed) {
                const size_t out_bytes = static_cast<size_t>(new_vc) * 4u;
                void* dst_raw = nullptr;
                uint64_t dst_gpu = 0;
                if (!vtx_ring_.Allocate(out_bytes, 4u, &dst_raw, &dst_gpu)) continue;
                auto* dst = reinterpret_cast<uint32_t*>(dst_raw);
                for (uint32_t q = 0; q < num_quads; ++q) {
                    const uint32_t base = d.first_vertex + q * stride;
                    for (uint32_t k = 0; k < 6u; ++k) dst[q * 6u + k] = base + swiz[k];
                }
                dr.host_ib_off = dst_gpu - vtx_ring_.GpuBase();
                dr.indexed = true;
                dr.ib_in_ssbo = false;
                dr.ib_format = 2u;
                dr.base_vertex = 0;
                dr.vb_vertex_bias = 0;
                dr.quad_tri_count = new_vc;
                expanded_any_quads = true;
            }
        }
        if (expanded_any_quads) {
            vtx_ring_.FlushWritten();
        }
    }

    // Deterministically advance any paced sparse texture arrays once per frame (so parallel Find() hits
    // never stall multi-frame streaming and sparse uploads stay smoothly budgeted per frame).
    if (translate_span != nullptr && tex_cache_.HasPendingSparseWork()) {
        struct SparseCbCtx {
            decltype(ensure_cb)* ensure;
            VkCommandBuffer cb;
        } sctx{&ensure_cb, upload_cb_};
        tex_cache_.RefreshPendingSparseArrays(
            [](void* cu) -> VkCommandBuffer {
                auto* sc = static_cast<SparseCbCtx*>(cu);
                (*sc->ensure)();
                return sc->cb;
            },
            &sctx, fastmem_base, translate_span, user);
    }

    // Mark GPU-written SSBOs touched by GPU-timeline DMA/Clear/InlineBufferWrite so Drain delivers
    // their final post-GPU values to guest RAM even if no shader bound them for write this frame.
    if (gpu_copies != nullptr && !gpu_copies->empty() && !gpu_written_ranges_.empty()) {
        RefreshGpuWrittenRanges();
        auto overlaps_gw = [&](uint64_t lo_va, uint64_t hi_va) -> bool {
            const auto& gss = gpu_written_ranges_;
            if (hi_va <= gpu_written_min_g_ || lo_va >= gpu_written_max_e_) return false;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= lo_va) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= hi_va) break;
                if (lo_va < r.end) return true;
            }
            return false;
        };
        auto read_guest_words = [&](uint64_t gva, uint32_t* dst_w, uint32_t word_cnt) {
            uint8_t* dst_b = reinterpret_cast<uint8_t*>(dst_w);
            const uint32_t total = word_cnt * 4u;
            uint32_t done = 0u;
            while (done < total) {
                uint64_t cpu = 0ull;
                uint64_t contig = 0ull;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva + done, &contig, user);
                } else {
                    cpu = translate_va(gva + done, user);
                    contig = 0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu);
                }
                const uint32_t rem = total - done;
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0ull) {
                    const uint32_t step = (rem < (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu)))
                                              ? rem
                                              : (0x1000u - static_cast<uint32_t>((gva + done) & 0xFFFu));
                    std::memset(dst_b + done, 0, step);
                    done += step;
                    continue;
                }
                const uint32_t take = (rem < contig) ? rem : static_cast<uint32_t>(contig);
                std::memcpy(dst_b + done, fastmem_base + cpu, take);
                done += take;
            }
        };
        // Pre-allocate & guest-seed GPU-written SSBO destinations for GPU->CPU DmaBufferCopy
        // readbacks up to 512 KiB before waking the guest CPU, so Drain sees exact pre-copy
        // guest RAM in shadow_words/gpu_words (even when the GPU copies zeros over stale RAM).
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::DmaBufferCopy || gp.copy_bytes < 4u || gp.copy_bytes > 2097152u) {
                continue;
            }
            if (gp.src_va < 0x100000ull || gp.dst_va < 0x100000ull) continue;
            if (!overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes)) continue;
            (void)ResolvePersistentSsbo(fastmem_base, gp.dst_va, gp.copy_bytes, /*is_written=*/true,
                                        translate_va, user, nullptr, translate_span,
                                        /*defer_gw_sync=*/false, /*exact_size=*/true);
            RefreshGpuWrittenRanges();
        }
        const auto& gss = gpu_written_ranges_;
        for (const auto& gp : *gpu_copies) {
            if (gp.kind != GpuCopyKind::DmaBufferClear && gp.kind != GpuCopyKind::DmaBufferCopy &&
                gp.kind != GpuCopyKind::InlineBufferWrite) {
                continue;
            }
            const bool is_dma_rb = (gp.kind == GpuCopyKind::DmaBufferCopy &&
                                    gp.copy_bytes >= 4u && gp.copy_bytes <= 2097152u &&
                                    gp.src_va >= 0x100000ull &&
                                    overlaps_gw(gp.src_va, gp.src_va + gp.copy_bytes));
            const uint64_t dl = gp.dst_va;
            const uint64_t dh = gp.dst_va + gp.copy_bytes;
            if (dh <= gpu_written_min_g_ || dl >= gpu_written_max_e_) continue;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= dl) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva >= dh) break;
                if (dl < r.end && r.entry_idx < ssbo_entries_.size()) {
                    auto& e = ssbo_entries_[r.entry_idx];
                    e.last_gpu_write_frame = cur_frame32;
                    if (is_dma_rb && e.host_va[0] != 0 && e.size >= 4u &&
                        fastmem_base != nullptr && translate_va != nullptr) {
                        const uint64_t ov_lo = (dl > e.guest_va) ? dl : e.guest_va;
                        const uint64_t ov_hi = (dh < e.guest_va + e.size) ? dh : (e.guest_va + e.size);
                        const uint32_t w0 = static_cast<uint32_t>((ov_lo - e.guest_va) / 4ull);
                        const uint32_t w1 = static_cast<uint32_t>((ov_hi - e.guest_va) / 4ull);
                        if (e.UsesLargeShadow()) {
                            if (w1 > w0 && w1 <= e.size / 4u) {
                                const uint8_t* entry_pool = ssbo_pool_.MappedBase() + e.host_off[0];
                                e.EnsureLargeShadowRange(ov_lo - e.guest_va, static_cast<uint32_t>(ov_hi - ov_lo), entry_pool);
                                std::vector<uint32_t> guest_tmp(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 guest_tmp.data(), w1 - w0);
                                for (uint32_t wi = w0; wi < w1; ++wi) {
                                    auto* pg = e.large_shadow ? e.large_shadow->FindPage(wi >> kSsboHashBlockShift) : nullptr;
                                    if (!pg) continue;
                                    const uint32_t lw = wi & (kLargeSsboPageWords - 1u);
                                    if (lw >= pg->word_count) continue;
                                    const uint32_t gw = guest_tmp[wi - w0];
                                    pg->shadow_words[lw] = gw;
                                    pg->gpu_words[lw] = gw;
                                    pg->shadow_flags[lw] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    pg->block_hash.valid = false;
                                }
                            }
                        } else if (e.size <= 524288u) {
                            const uint32_t nw = e.size / 4u;
                            const bool newly_seeded = (e.shadow_words.size() != nw);
                            if (newly_seeded) {
                                e.shadow_words.resize(nw);
                                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                                e.gpu_words = e.shadow_words;
                                e.shadow_flags.assign(nw, 0u);
                            } else if (e.gpu_words.size() != nw) {
                                e.gpu_words = e.shadow_words;
                            }
                            if (e.shadow_flags.size() < nw) e.shadow_flags.resize(nw, 0u);
                            if (w1 > w0 && w1 <= nw) {
                                std::vector<uint32_t> guest_tmp(w1 - w0);
                                read_guest_words(e.guest_va + static_cast<uint64_t>(w0) * 4ull,
                                                 guest_tmp.data(), w1 - w0);
                                for (uint32_t wi = w0; wi < w1; ++wi) {
                                    const uint32_t gw = guest_tmp[wi - w0];
                                    bool dirty_blk = false;
                                    if (newly_seeded || e.shadow_words[wi] != gw || e.gpu_words[wi] != gw) {
                                        e.shadow_words[wi] = gw;
                                        e.gpu_words[wi] = gw;
                                        dirty_blk = true;
                                    }
                                    if ((e.shadow_flags[wi] & (kSsboWordCpuWrote | kSsboWordCpuZeroReset)) != 0u) {
                                        e.shadow_flags[wi] &= static_cast<uint8_t>(~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                        dirty_blk = true;
                                    }
                                    if (dirty_blk) {
                                        const uint32_t blk = wi >> kSsboHashBlockShift;
                                        if (blk < e.block_hashes.size()) e.block_hashes[blk].valid = false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }
    // Enqueue only GPU-written SSBOs actually written on this frame into pending_ssbo_readback_[fslot].
    {
        const uint32_t fslot = cur_slot_ & 1u;
        pending_ssbo_readback_[fslot].clear();
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[gidx];
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            if (__atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED) != cur_frame32) continue;
            if (e.UsesLargeShadow()) {
                e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
            } else if (e.shadow_words.empty()) {
                const uint32_t nw = e.size / 4u;
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else if (e.gpu_words.size() != e.shadow_words.size()) {
                e.gpu_words = e.shadow_words;
            }
            pending_ssbo_readback_[fslot].push_back(gidx);
        }
    }
    // Clear promoted dirty pages (CAS 2 -> 0) BEFORE waking Guest CPU so concurrent Frame F+1 writes stay 1.
    FinishDirtyPageSnapshot();

    // All per-frame guest RAM reads (VBs, IBs, UBOs, SSBOs, TIC/TSC descriptors, newly uploaded
    // textures, sparse array updates, and pointer-list fill tables) are now snapshotted into host
    // staging/ring buffers — wake PresentClientBuffer BEFORE vkQueueSubmit(upload_cb_) so Frame N+1
    // overlaps cleanly with upload submission + Stage 2 recording + PS5 Pro GPU execution with zero races (F3).
    const uint64_t t_snap = TexProfNowNs();
    if (on_guest_snap_done != nullptr) {
        on_guest_snap_done(user);
    }
    resolve_timing_ = {const_join_ns, t_tex_comp - t_tex_cbuf, t_tex_par - t_tex_psync,
                       t_tex_ser - t_tex_par, t_reloc - t_tex_ser, TexProfNowNs() - t_snap, moved};
    // Scrub Frame F-2's retired dirty-page ring table after waking Guest CPU (idle throughout Frame F+1).
    ScrubRetiredDirtyRingTable();
    // Ensure Frame F-1 has finished reading single-buffered RO SSBOs before committing staged page deltas.
    CompleteSlotFence(cur_slot_ ^ 1u);
    CommitStagedSsboDeltas();
    // Run paced GPU-copy sparse-slab defrag AFTER waking Guest CPU (and after Frame F-1 completes):
    // copies old_img -> new_img on upload_cb_ before flush_cb_async(), restores old_img to
    // SHADER_READ_ONLY_OPTIMAL for any already-captured compute views, updates CachedTexture::view
    // in place before Stage 2 runs, and bumps desc_cache_epoch_ so descriptors pick up new_view.
    if (wsi_frames_presented_ >= 30ull && (wsi_frames_presented_ & 7ull) == 0ull) {
        struct DefragCbCtx {
            ParallelRecorder* self;
            bool* cb_open;
        } defrag_ctx{this, &cb_open};
        const uint32_t defrag_moved = tex_cache_.DefragSparseSlabs(
            [](void* u) -> VkCommandBuffer {
                auto* c = static_cast<DefragCbCtx*>(u);
                if (!*c->cb_open) {
                    c->self->ctx_->ResetCommandPool(c->self->ctx_->device, c->self->upload_pool_, 0);
                    VkCommandBufferBeginInfo bi{};
                    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                    c->self->ctx_->BeginCommandBuffer(c->self->upload_cb_, &bi);
                    *c->cb_open = true;
                }
                return c->self->upload_cb_;
            },
            &defrag_ctx);
        if (defrag_moved > 0u) {
            if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        }
    }
    flush_cb_async();
    // Run periodic memory trims, RT/depth/vol deferred reaping & stale retirement, cold RO SSBO
    // evictions, and non-emergency texture cache maintenance AFTER waking Guest CPU (and while
    // gpu_thread is still quiescent in FramePhase::Resolving).
    {
        if (!retired_rts_.empty()) {
            const uint32_t kMaxRtReaps = (retired_rts_.size() > 16u) ? 24u : 8u;
            const uint64_t rt_reap_delay = (retired_rts_.size() > 8u) ? 3ull : 4ull;
            uint32_t reaped = 0u;
            size_t w = 0;
            for (size_t i = 0; i < retired_rts_.size(); ++i) {
                auto& rr = retired_rts_[i];
                const bool can_reap = (rr.arena_id >= 0) || (reaped < kMaxRtReaps);
                if (can_reap && rr.retire_frame + rt_reap_delay <= cur_rt_frame) {
                    DestroyRetiredRt(rr);
                    ++reaped;
                } else {
                    retired_rts_[w++] = rr;
                }
            }
            if (reaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_rts_.resize(w);
        }
        if (!retired_depths_.empty()) {
            const uint32_t kMaxDepthReaps = (retired_depths_.size() > 8u) ? 8u : 4u;
            const uint64_t dp_reap_delay = (retired_depths_.size() > 4u) ? 3ull : 4ull;
            uint32_t dreaped = 0u;
            size_t dw = 0;
            for (size_t i = 0; i < retired_depths_.size(); ++i) {
                auto& rd = retired_depths_[i];
                const bool can_dreap = (rd.arena_id >= 0) || (dreaped < kMaxDepthReaps);
                if (can_dreap && rd.retire_frame + dp_reap_delay <= cur_rt_frame) {
                    DestroyRetiredDepth(rd);
                    ++dreaped;
                } else {
                    if (dw != i) retired_depths_[dw] = std::move(rd);
                    ++dw;
                }
            }
            if (dreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_depths_.resize(dw);
        }
        if (!retired_vols_.empty()) {
            uint32_t vreaped = 0u;
            size_t vw = 0;
            for (size_t i = 0; i < retired_vols_.size(); ++i) {
                auto& rv = retired_vols_[i];
                if (vreaped < 4u && rv.retire_frame + 4ull <= cur_rt_frame) {
                    DestroyRetiredVol(rv);
                    ++vreaped;
                } else {
                    retired_vols_[vw++] = rv;
                }
            }
            if (vreaped > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            retired_vols_.resize(vw);
        }
        if ((cur_rt_frame & 7u) == 0u) {
            uint64_t rt_dm_free = UINT64_MAX, rt_dm_largest = UINT64_MAX;
            const bool have_rt_dm = platform::GetCachedDmStats(&rt_dm_free, &rt_dm_largest);
            const bool rt_overflow_pressure =
                (rt_arena_count_ > 2u) && have_rt_dm &&
                (rt_dm_free < (6144ull << 20) || rt_dm_largest < (32ull << 20));
            const bool rt_high_pressure =
                (rt_arena_count_ > 2u) && have_rt_dm &&
                (rt_dm_free < (512ull << 20) || rt_dm_largest < (16ull << 20));
            uint32_t live_transient_depths = 0u;
            for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                const auto& dl = depth_pool_[s];
                if (dl.zeta_va != 0 && dl.image != VK_NULL_HANDLE && dl.mip_levels <= 1u &&
                    dl.layer_mip_views.empty() &&
                    !(dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull))) {
                    ++live_transient_depths;
                }
            }
            if (live_transient_depths > 24u || depth_pool_active_ > 48u || rt_overflow_pressure) {
                const uint64_t dp_retire_age = (depth_pool_active_ > 96u) ? 90ull : 120ull;
                uint32_t dp_evicted = 0;
                for (uint32_t s = 0; s < depth_pool_active_; ++s) {
                    const auto& dl = depth_pool_[s];
                    if (dl.zeta_va == 0 || dl.image == VK_NULL_HANDLE) continue;
                    const bool is_static_shadow =
                        (dl.mip_levels > 1u || !dl.layer_mip_views.empty() ||
                         (dl.vk_fmt == VK_FORMAT_D16_UNORM && (dl.layers > 1u || dl.layer_stride > 0ull)));
                    uint64_t base_age = dp_retire_age;
                    if (rt_overflow_pressure && dl.arena_id >= 2) {
                        base_age = rt_high_pressure ? 16ull : 45ull;
                    }
                    const uint64_t eff_age = is_static_shadow ? std::max<uint64_t>(base_age, 240ull) : base_age;
                    if (dl.last_used_frame + eff_age < cur_rt_frame) {
                        RetireDepthSlot(s, dl.last_used_frame);
                        ++dp_evicted;
                    }
                }
                if (dp_evicted > 0u) {
                    if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                }
                while (depth_pool_active_ > 0 && depth_pool_[depth_pool_active_ - 1u].zeta_va == 0 &&
                       depth_pool_[depth_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                    --depth_pool_active_;
                }
                if (dp_evicted >= 2u) {
                    platform::Log("gpu_rec: retired %u stale depth_pool slots (active=%u)", dp_evicted, depth_pool_active_);
                }
            }
            uint32_t rt_evicted = 0;
            for (uint32_t s = 1u; s < rt_pool_active_; ++s) {
                auto& sl = rt_pool_[s];
                if (!sl.rt_va && !sl.image) continue;
                uint64_t grace = sl.rt_va ? 600ull : 4ull;
                if (rt_overflow_pressure && sl.rt_va != 0ull && sl.arena_id >= 2 &&
                    (sl.width > 256u || sl.height > 256u)) {
                    grace = rt_high_pressure ? 30ull : (rt_arena_count_ >= 7u ? 45ull : 90ull);
                }
                if (sl.CanReclaim(cur_rt_frame, grace)) {
                    RetireRtSlot(s, rt_pool_[s].last_used_frame);
                    ++rt_evicted;
                }
            }
            if (rt_evicted > 0u) {
                if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
            }
            ReapQuiescentRtArenaImages(cur_rt_frame);
            while (rt_pool_active_ > 1u && rt_pool_[rt_pool_active_ - 1u].rt_va == 0 &&
                   rt_pool_[rt_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --rt_pool_active_;
            }
            if (rt_evicted >= 8u) {
                platform::Log("gpu_rec: retired %u stale rt_pool slots (active=%u)", rt_evicted, rt_pool_active_);
            }
            for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                if (vol_pool_[vs].image != VK_NULL_HANDLE && vol_pool_[vs].gpu_va == 0ull &&
                    vol_pool_[vs].last_used_frame + 4ull < cur_rt_frame) {
                    RetireVolSlot(vs, cur_rt_frame);
                }
            }
            while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                --vol_pool_active_;
            }
            if ((cur_rt_frame & 15u) == 0u && vol_pool_active_ > 0u) {
                uint32_t live_transient = 0u;
                for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                    if (vol_pool_[vs].IsTransientLarge()) ++live_transient;
                }
                uint64_t vol_dm_free = UINT64_MAX;
                const bool vol_dm_press =
                    platform::GetCachedDmStats(&vol_dm_free) && vol_dm_free < (5632ull << 20);
                if (live_transient > 12u || (vol_dm_press && live_transient > 0u)) {
                    const uint64_t vol_age = (live_transient > 24u) ? 90ull
                                           : (live_transient > 12u) ? 180ull
                                                                    : 600ull;
                    uint32_t vol_evicted = 0u;
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        if (vol_pool_[vs].IsTransientLarge() &&
                            vol_pool_[vs].last_used_frame + vol_age < cur_rt_frame) {
                            RetireVolSlot(vs, cur_rt_frame);
                            ++vol_evicted;
                        }
                    }
                    if (vol_evicted > 0u) {
                        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                        while (vol_pool_active_ > 0u && vol_pool_[vol_pool_active_ - 1u].image == VK_NULL_HANDLE) {
                            --vol_pool_active_;
                        }
                        platform::Log("gpu_rec: retired %u stale transient vol_pool slots (active=%u)", vol_evicted, vol_pool_active_);
                    }
                }
            }
        }
        const uint32_t post_tex_gen = tex_cache_.Generation();
        tex_cache_.EvictIfNeeded();
        if (tex_cache_.Generation() != post_tex_gen) {
            if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
        }
        if ((cur_rt_frame % 120ull) == 0ull && ssbo_alloc_.UsedBytes() > 64ull * 1024 * 1024) {
            uint64_t ssbo_dm_free = UINT64_MAX;
            if (platform::GetCachedDmStats(&ssbo_dm_free) && ssbo_dm_free < (6144ull << 20)) {
                EvictColdRoSsbos(cur_frame32, 32u * 1024u * 1024u, /*top_down=*/true, /*min_ro_age=*/300u,
                                 /*allow_gw_evict=*/false);
            }
        }
        if (wsi_frames_presented_ >= 8ull) {
            uint64_t trim_dm_free = UINT64_MAX, trim_dm_largest = UINT64_MAX;
            const bool have_dm_trim = platform::GetCachedDmStats(&trim_dm_free, &trim_dm_largest);
            const bool dm_pressure = have_dm_trim &&
                                     (trim_dm_free < (6144ull << 20) || trim_dm_largest < (32ull << 20));
            const bool trim_tick = dm_pressure ? ((cur_rt_frame & 15u) == 0u) : ((cur_rt_frame % 60ull) == 0ull);
            if (trim_tick) {
                const uint64_t idle_ms = (have_dm_trim && trim_dm_free < (1024ull << 20)) ? 1000ull : (dm_pressure ? 1500ull : 3000ull);
                (void)tex_cache_.TrimIdleStaging(wsi_frames_presented_, idle_ms);
                (void)desc_buf_.TrimIdleChunks(wsi_frames_presented_, idle_ms, 0u);
                (void)mesh_arena_.TrimIdleChunks(wsi_frames_presented_, idle_ms, 0u);
                const size_t ubo_half = ubo_ring_.Capacity() / 2u;
                auto can_reclaim_ubo = [](size_t off, size_t sz, void* user) -> bool {
                    const size_t half = *static_cast<const size_t*>(user);
                    return !(half >= off && half < off + sz);
                };
                (void)ubo_ring_.TrimIdleChunks(wsi_frames_presented_, idle_ms, 1u,
                                               can_reclaim_ubo, const_cast<size_t*>(&ubo_half));
                struct VtxReclaimCtx {
                    size_t bank_size;
                    size_t used0;
                    size_t used1;
                } vtx_ctx{
                    static_vtx_bank_size_.load(std::memory_order_relaxed),
                    static_vtx_bank_used_[0].load(std::memory_order_relaxed),
                    static_vtx_bank_used_[1].load(std::memory_order_relaxed),
                };
                auto can_reclaim_vtx = [](size_t off, size_t sz, void* user) -> bool {
                    const auto* vc = static_cast<const VtxReclaimCtx*>(user);
                    if (vc->bank_size == 0u) return false;
                    const size_t end = off + sz;
                    if (off >= vc->bank_size * 2u) return true;
                    if (off < vc->bank_size && vc->used0 > 0u && off < vc->used0) return false;
                    if (end > vc->bank_size && vc->used1 > 0u &&
                        off < vc->bank_size + vc->used1 && end > vc->bank_size) {
                        return false;
                    }
                    return true;
                };
                (void)vtx_ring_.TrimIdleChunks(wsi_frames_presented_, idle_ms, 1u, can_reclaim_vtx, &vtx_ctx);
                auto can_reclaim_ssbo = [](size_t off, size_t sz, void* user) -> bool {
                    return static_cast<const FreeListAllocator*>(user)->IsRangeCompletelyFree(off, sz);
                };
                (void)ssbo_pool_.TrimIdleChunks(wsi_frames_presented_, idle_ms, 0u,
                                                can_reclaim_ssbo, &ssbo_alloc_);
            }
            if ((cur_rt_frame % 900ull) == 0ull) {
                platform::Log("gpu_sparse: vtx=%zu ssbo=%zu(used=%zu) ubo=%zu desc=%zu stage=%zu mesh=%zu MiB",
                              vtx_ring_.CommittedBytes() >> 20, ssbo_pool_.CommittedBytes() >> 20,
                              static_cast<size_t>(ssbo_alloc_.UsedBytes() >> 20),
                              ubo_ring_.CommittedBytes() >> 20, desc_buf_.CommittedBytes() >> 20,
                              tex_cache_.StagingBoundBytes() >> 20, mesh_arena_.CommittedBytes() >> 20);
            }
        }
    }

    if (prof_tex) {
        uint32_t ser_r[16]{};
        if (used_parallel_tex) {
            for (size_t di = 0; di < tex_needs_serial_.size(); ++di) {
                const uint8_t code = tex_needs_serial_[di];
                if (code > 0u && code < 16u) ++ser_r[code];
            }
        }
        const uint32_t srt_tot = ser_r[5] + ser_r[8] + ser_r[9] + ser_r[10] + ser_r[11] + ser_r[12];
        const uint64_t t_tex_end = TexProfNowNs();
        platform::Log("PROF_LIVE_TAIL: reloc=%.3f aliases+indirect=%.3f ptr=%.3f(%zu) prep=%.3f snap+flush=%.3f srt_brk=(rt=%u dep=%u cm=%u pr=%u sw=%u ov=%u)",
                      (t_reloc - t_tex_ser) / 1e6, (t_indirect - t_reloc) / 1e6, (t_fill - t_indirect) / 1e6,
                      ptr_list_copy_regions_.size(), (t_snap - t_fill) / 1e6, (t_tex_end - t_snap) / 1e6,
                      ser_r[5], ser_r[8], ser_r[9], ser_r[10], ser_r[11], ser_r[12]);
        const double w0_vtx = (job_prof_w0_ns_[1] >= job_prof_w0_ns_[0]) ? (static_cast<double>(job_prof_w0_ns_[1] - job_prof_w0_ns_[0]) / 1e6) : 0.0;
        const double w0_dcb = (job_prof_w0_ns_[2] >= job_prof_w0_ns_[1]) ? (static_cast<double>(job_prof_w0_ns_[2] - job_prof_w0_ns_[1]) / 1e6) : 0.0;
        const double w0_ro  = (job_prof_w0_ns_[3] >= job_prof_w0_ns_[2]) ? (static_cast<double>(job_prof_w0_ns_[3] - job_prof_w0_ns_[2]) / 1e6) : 0.0;
        const double w0_lrg = (job_prof_w0_ns_[4] >= job_prof_w0_ns_[3]) ? (static_cast<double>(job_prof_w0_ns_[4] - job_prof_w0_ns_[3]) / 1e6) : 0.0;
        const double w0_dp  = (job_prof_w0_ns_[5] >= job_prof_w0_ns_[4]) ? (static_cast<double>(job_prof_w0_ns_[5] - job_prof_w0_ns_[4]) / 1e6) : 0.0;
        platform::Log("PROF_LIVE_TEX: total=%.2f ms | rt=%.2f(reap=%.2f alloc=%.2f dep=%.2f ev=%.2f const_join=%.2f) cbuf=%.2f(col=%.2f wrk=%.2f[vtx=%.2f dcb=%.2f ro=%.2f lrg=%.2f dp=%.2f]) comp=%.2f psync=%.2f[mcd=%.2f ssbo=%.2f gwcb=%.2f](%u/%uKB d=%u) par=%.2f ser=%.2f(draws=%u/%zu ssbo=%u tsc=%u buf=%u srt=%u tex=%u dty=%u) tail=%.2f | vtx=%zu(%.1fMB) ro=%zu(<4k=%u) lrg=%u def_cb=%zu rt_act=%u vol=%u dep=%u",
                      static_cast<double>(t_tex_end - t_tex0) / 1e6,
                      static_cast<double>(t_tex_rt - t_tex0) / 1e6,
                      static_cast<double>(t_rt_reap - t_tex0) / 1e6,
                      static_cast<double>(t_rt_alloc - t_rt_reap) / 1e6,
                      static_cast<double>(t_rt_dep - t_rt_alloc) / 1e6,
                      static_cast<double>(t_evicted - t_rt_dep) / 1e6,
                      static_cast<double>(const_join_ns) / 1e6,
                      static_cast<double>(t_tex_cbuf - t_tex_rt) / 1e6,
                      static_cast<double>(t_tex_cb_col - t_tex_rt) / 1e6,
                      static_cast<double>(t_tex_cbuf - t_tex_cb_col) / 1e6,
                      w0_vtx, w0_dcb, w0_ro, w0_lrg, w0_dp,
                      static_cast<double>(t_tex_comp - t_tex_cbuf) / 1e6,
                      static_cast<double>(t_tex_psync - t_after_cjoin) / 1e6,
                      static_cast<double>(t_after_mcd - t_after_cjoin) / 1e6,
                      static_cast<double>(t_after_psync_only - t_after_mcd) / 1e6,
                      static_cast<double>(t_tex_psync - t_after_psync_only) / 1e6,
                      prof_presync_cnt_, prof_presync_kb_, prof_presync_dirty_,
                      static_cast<double>(t_tex_par - t_tex_psync) / 1e6,
                      static_cast<double>(t_tex_ser - t_tex_par) / 1e6,
                      serial_draws, n, ser_r[2], ser_r[3], ser_r[4], srt_tot, ser_r[6], ser_r[7],
                      static_cast<double>(t_tex_end - t_tex_ser) / 1e6,
                      prof_vtx_n, static_cast<double>(prof_vtx_bytes) / (1024.0 * 1024.0),
                      prof_ro_cnt, prof_ro_lt4k, prof_lrg_cnt,
                      parallel_def_cb ? static_cast<size_t>(job_def_cb_cnt_.load(std::memory_order_relaxed)) : deferred_cbufs_.size(),
                      rt_pool_active_, vol_pool_active_, depth_pool_active_);
    }
}

void ParallelRecorder::ResolveComputeDispatches(const uint8_t* fastmem_base,
                                                std::vector<ComputeDispatchPacket>& computes,
                                                uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                void* user,
                                                bool* io_cb_open,
                                                TranslateSpanFn translate_span,
                                                bool defer_gw_sync,
                                                TranslateSpanWorkerFn translate_span_ts) {
    cs_array_elems_.clear();
    cs_array_spans_.clear();
    if (!initialized_ || fastmem_base == nullptr || translate_va == nullptr || computes.empty()) return;
    bool local_cb_open = false;
    bool& cb_open = io_cb_open ? *io_cb_open : local_cb_open;
    auto ensure_cb = [&]() {
        if (cb_open) return;
        ctx_->ResetCommandPool(ctx_->device, upload_pool_, 0);
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        ctx_->BeginCommandBuffer(upload_cb_, &bi);
        cb_open = true;
    };
    auto flush_cb = [&]() {
        if (!cb_open) return;
        tex_cache_.FlushAstcBatch(upload_cb_);
        tex_cache_.FlushStaging();
        const auto end_upload = ctx_->EndCommandBuffer(upload_cb_);
        if (end_upload != VK_SUCCESS) VkContext::StopOnGpuError("end texture upload", end_upload);
        ctx_->ResetFence(fence_);
        VkSubmitInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        si.commandBufferCount = 1;
        si.pCommandBuffers = &upload_cb_;
        ctx_->LockQueue();
        const VkResult up_qr = ctx_->QueueSubmit(ctx_->graphics_queue, 1, &si, fence_);
        ctx_->UnlockQueue();
        if (up_qr != VK_SUCCESS) VkContext::StopOnGpuError("submit texture upload", up_qr);
        ctx_->WaitFence(fence_);
        cb_open = false;
        tex_cache_.ResetStagingForSlot(cur_slot_);
    };

    auto find_probed_ssbo_sz = [&](uint64_t gva) -> uint32_t {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return 0u;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            const auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) {
                return e.probed_compute_span ? e.size : 0u;
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            const auto& e = ssbo_entries_[ridx];
            if (!e.gpu_written && e.size >= 4u * 1024u * 1024u &&
                gva >= e.guest_va && gva < e.guest_va + e.size) {
                return static_cast<uint32_t>((e.guest_va + e.size) - gva);
            }
        }
        return 0u;
    };
    auto mark_probed_ssbo = [&](uint64_t gva) {
        if (ssbo_hash_.empty() || gva < 0x100000ull) return;
        uint64_t h = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) return;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == gva) { e.probed_compute_span = true; return; }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
    };
    uint64_t last_cs_tic_va = 0, last_cs_tic_cpu = 0, last_cs_tic_contig = 0;
    uint64_t last_cs_tsc_va = 0, last_cs_tsc_cpu = 0, last_cs_tsc_contig = 0;
    const uint64_t ring_base = ubo_ring_.GpuBase();
    const uint64_t ring_end = ring_base + ubo_ring_.Capacity();
    const uint8_t* ring_cpu = ubo_ring_.MappedBase();
    uint32_t last_cs_pid = 0;
    const shader::CompiledPipeline* last_cs_cp = nullptr;
    struct CsTscSlot { uint64_t pool_va; uint32_t idx; uint32_t epoch; uint64_t sampler; };
    struct CsSsboSlot { uint64_t gva; uint64_t hva; uint32_t hsz; uint32_t epoch; uint32_t pool_epoch; uint8_t wr; };
    struct CsTicSlot { uint64_t pool_va; uint32_t idx; uint32_t epoch; const CachedTexture* tex; int16_t rt_slot; int16_t vol_slot; };
    static CsTscSlot s_cs_tsc[512];
    static constexpr uint32_t kCsSsboSlots = 8192u;
    static CsSsboSlot s_cs_ssbo[kCsSsboSlots];
    static CsTicSlot s_cs_tic[512];
    static uint32_t s_cs_epoch = 0;
    static uint32_t s_cs_tic_epoch = 0;
    if (++s_cs_epoch == 0u) {
        std::memset(s_cs_tsc, 0, sizeof(s_cs_tsc));
        std::memset(s_cs_ssbo, 0, sizeof(s_cs_ssbo));
        s_cs_epoch = 1u;
    }
    if (++s_cs_tic_epoch == 0u) {
        std::memset(s_cs_tic, 0, sizeof(s_cs_tic));
        s_cs_tic_epoch = 1u;
    }

    struct CsSpanProbeSlot {
        uint64_t gva;
        uint64_t tlb_ep;
        const uint8_t* fastmem;
        uint64_t total_c;
        uint8_t is_wr;
    };
    static constexpr uint32_t kCsSpanProbeSlots = 4096u;
    static CsSpanProbeSlot s_cs_span_probe[kCsSpanProbeSlots];
    const uint64_t cs_tlb_ep = cur_tlb_epoch_;
    auto probe_cs_span_cached = [&](uint64_t base_gva, uint64_t max_probe, bool is_wr) -> uint64_t {
        const uint32_t slot = static_cast<uint32_t>((((base_gva >> 6) * 0x9e3779b9u) >> 20) & (kCsSpanProbeSlots - 1u));
        if (cs_tlb_ep != 0ull) {
            const auto& sp = s_cs_span_probe[slot];
            if (sp.gva == base_gva && sp.tlb_ep == cs_tlb_ep && sp.fastmem == fastmem_base &&
                sp.is_wr == (is_wr ? 1u : 0u)) {
                return sp.total_c;
            }
        }
        uint64_t total_c = 0;
        while (total_c < max_probe) {
            uint64_t cg = 0;
            const uint64_t cva = translate_span(base_gva + total_c, &cg, user);
            if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) break;
            total_c += cg;
        }
        if (cs_tlb_ep != 0ull) {
            s_cs_span_probe[slot] = {base_gva, cs_tlb_ep, fastmem_base, total_c, static_cast<uint8_t>(is_wr ? 1u : 0u)};
        }
        return total_c;
    };
    const bool prof_comp = dbg_state_ && (dbg_state_->flag_profile_once.load(std::memory_order_acquire) == 2u);
    const uint32_t cur_cs_frame32 = static_cast<uint32_t>(wsi_frames_presented_ + 1ull);
    RefreshAllGwRanges();
    // Layer 3A: Pre-scan cold unique compute shaders and translate SM86 SASS -> SPIR-V in parallel
    // across CCX-1 workers whenever >= 2 cold compute shaders arrive in the same frame.
    struct PrecompiledCs {
        uint64_t code_va = 0;
        uint64_t wg_key = 0;
        uint32_t shared_mem = 0;
        uint64_t cs_cpu = 0;
        shader::ShaderEnvContext env_ctx{};
        shader::Switch2SpirvOutput out{};
        bool consumed = false;
    };
    std::vector<PrecompiledCs> precompiled_cs;
    if (translate_span_ts != nullptr && computes.size() >= 2u) {
        if (sw2_compute_pipe_hash_.empty()) {
            sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        }
        for (const auto& c : computes) {
            if (c.code_va < 0x100000ull || c.grid[0] == 0 || c.grid[1] == 0 || c.grid[2] == 0) continue;
            const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                    (static_cast<uint64_t>(c.block[1]) << 16) |
                                    (static_cast<uint64_t>(c.block[2]) << 32);
            uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
            ch ^= ch >> 33;
            ch *= 0xff51afd7ed558ccdull;
            ch ^= ch >> 33;
            size_t cslot = static_cast<size_t>(ch) & (kSw2ComputePipeHashBuckets - 1u);
            bool cached = false;
            for (size_t pr = 0; pr < 64u; ++pr) {
                const int32_t ei = sw2_compute_pipe_hash_[cslot];
                if (ei < 0) break;
                const auto& e = sw2_compute_pipes_[static_cast<size_t>(ei)];
                if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) {
                    cached = true;
                    break;
                }
                cslot = (cslot + 1u) & (kSw2ComputePipeHashBuckets - 1u);
            }
            if (cached) continue;
            bool dup = false;
            for (const auto& p : precompiled_cs) {
                if (p.code_va == c.code_va && p.wg_key == wg_key && p.shared_mem == c.shared_mem) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            PrecompiledCs pc{};
            pc.code_va = c.code_va;
            pc.wg_key = wg_key;
            pc.shared_mem = c.shared_mem;
            pc.cs_cpu = translate_va(c.code_va, user);
            const uint64_t tic_cpu = (c.tic_pool_va != 0) ? translate_va(c.tic_pool_va, user) : 0ull;
            pc.env_ctx.fastmem_base = fastmem_base;
            pc.env_ctx.tic_pool_ptr = (tic_cpu >= 0x100000ull && tic_cpu < 0x4000000000ull)
                                          ? (fastmem_base + tic_cpu) : nullptr;
            pc.env_ctx.tic_pool_gpu_va = c.tic_pool_va;
            pc.env_ctx.workgroup_size[0] = c.block[0];
            pc.env_ctx.workgroup_size[1] = c.block[1];
            pc.env_ctx.workgroup_size[2] = c.block[2];
            pc.env_ctx.shared_mem_size = c.shared_mem;
            pc.env_ctx.local_mem_size = c.local_mem;
            for (uint32_t cb = 0; cb < 8u; ++cb) {
                if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0 &&
                    (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                    pc.env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                    pc.env_ctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                } else if (c.guest_cbuf_va[cb] != 0) {
                    const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                    if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                        pc.env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                        pc.env_ctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0) ? c.cbuf_size[cb] : 0x10000u;
                    }
                }
            }
            pc.env_ctx.is_proprietary_driver = (c.qmd_major < 3u);
            pc.env_ctx.is_maxwell_sass = c.is_maxwell_sass;
            if (c.is_maxwell_sass && c.tex_cb_slot < 18u) {
                pc.env_ctx.tex_cb_slot = c.tex_cb_slot;
                pc.env_ctx.has_tex_cb_slot = true;
            }
            precompiled_cs.push_back(std::move(pc));
        }
        if (precompiled_cs.size() >= 2u) {
            if (constant_snapshot_active_) FinishConstantSnapshot();
            struct CsParCtx {
                const uint8_t* fastmem_base;
                TranslateSpanWorkerFn translate_span_ts;
                void* user;
                PrecompiledCs* items;
                uint32_t count;
                std::atomic<uint32_t> next{0u};
            } pctx{fastmem_base, translate_span_ts, user, precompiled_cs.data(),
                   static_cast<uint32_t>(precompiled_cs.size()), {0u}};
            uint32_t max_w = kMaxWorkers;
#ifndef MARIACHII_HOST_BUILD
            uint64_t free_dm = 0, largest = 0;
            if (platform::GetCachedDmStats(&free_dm, &largest)) {
                if (free_dm < (160ull << 20)) max_w = 1u;
                else if (free_dm < (224ull << 20)) max_w = 2u;
            } else {
                max_w = 2u;
            }
#endif
            RunParallelExact(
                pctx.count, max_w,
                [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                    auto* ctx = static_cast<CsParCtx*>(u);
                    struct LocalTrans {
                        TranslateSpanWorkerFn fn;
                        void* user;
                        uint32_t wid;
                    } lt{ctx->translate_span_ts, ctx->user, wid};
                    auto ts_cb = [](uint64_t gva, void* lu) -> uint64_t {
                        const auto* l = static_cast<const LocalTrans*>(lu);
                        return l->fn(gva, nullptr, l->wid, l->user);
                    };
                    for (;;) {
                        const uint32_t ji = ctx->next.fetch_add(1u, std::memory_order_relaxed);
                        if (ji >= ctx->count) break;
                        auto& it = ctx->items[ji];
                        it.env_ctx.translate_va = ts_cb;
                        it.env_ctx.translate_user = &lt;
                        it.out = shader::CompileSwitch2ComputeToSpirv(ctx->fastmem_base, it.cs_cpu, it.code_va, &it.env_ctx);
                    }
                },
                &pctx);
        } else {
            precompiled_cs.clear();
        }
    }
    uint64_t pc_pipe = 0, pc_ssbo_hit = 0, pc_ssbo_probe = 0, pc_ssbo_res = 0, pc_tex_cache = 0, pc_post = 0;
    uint32_t pn_ssbo_hit = 0, pn_ssbo_probe = 0, pn_ssbo_res = 0, pn_tex_cache = 0, pn_tex_sparse = 0;
    for (size_t ci_idx = 0; ci_idx < computes.size(); ++ci_idx) {
        auto& c = computes[ci_idx];
        const uint32_t ci = static_cast<uint32_t>(ci_idx);
        const uint64_t t_c0 = prof_comp ? TexProfNowNs() : 0ull;
        c.pipeline_id = 0;
        if (c.code_va < 0x100000ull || c.grid[0] == 0 || c.grid[1] == 0 || c.grid[2] == 0) continue;

        const uint64_t wg_key = static_cast<uint64_t>(c.block[0]) |
                                (static_cast<uint64_t>(c.block[1]) << 16) |
                                (static_cast<uint64_t>(c.block[2]) << 32);
        auto read_cs_cbuf_u64 = [&](uint32_t cidx, uint32_t coff, uint64_t* out_v) -> bool {
            if (cidx >= 8u) return false;
            if (c.cbuf_gpu_va[cidx] >= ring_base && c.cbuf_gpu_va[cidx] < ring_end &&
                coff + 8u <= c.cbuf_size[cidx] &&
                (c.cbuf_gpu_va[cidx] - ring_base) + coff + 8u <= ubo_ring_.Capacity()) {
                std::memcpy(out_v, ring_cpu + (c.cbuf_gpu_va[cidx] - ring_base) + coff, 8);
                return true;
            }
            if (c.guest_cbuf_va[cidx] != 0 && (c.cbuf_size[cidx] == 0 || coff + 8u <= c.cbuf_size[cidx])) {
                const uint64_t cpu = translate_va(c.guest_cbuf_va[cidx] + coff, user);
                if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                    std::memcpy(out_v, fastmem_base + cpu, 8);
                    return true;
                }
            }
            return false;
        };

        int32_t found_idx = -1;
        bool need_rebuild = false;
        if (sw2_compute_pipe_hash_.empty()) {
            sw2_compute_pipe_hash_.assign(kSw2ComputePipeHashBuckets, -1);
        }
        uint64_t ch = (c.code_va >> 4) ^ (wg_key * 0x9e3779b97f4a7c15ull) ^ c.shared_mem;
        ch ^= ch >> 33;
        ch *= 0xff51afd7ed558ccdull;
        ch ^= ch >> 33;
        size_t cslot = static_cast<size_t>(ch) & (kSw2ComputePipeHashBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t ei = sw2_compute_pipe_hash_[cslot];
            if (ei < 0) break;
            const auto& e = sw2_compute_pipes_[static_cast<size_t>(ei)];
            if (e.cs_va == c.code_va && e.wg_key == wg_key && e.shared_mem == c.shared_mem) {
                found_idx = ei;
                c.pipeline_id = e.pipe_id;
                for (const auto& us : e.unbound_slots) {
                    uint64_t ptr = 0;
                    if (!read_cs_cbuf_u64(us.cbuf_index, us.cbuf_offset, &ptr)) continue;
                    if (ptr < 0x100000ull || (ptr >> 40) != 0ull) continue;
                    if (us.indirect_offset == 0xFFFFFFFFu) {
                        const uint64_t cpu = translate_va(ptr, user);
                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull) {
                            need_rebuild = true;
                            break;
                        }
                    } else {
                        const uint64_t h_cpu = translate_va(ptr + us.indirect_offset, user);
                        if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                            uint64_t addr = 0;
                            std::memcpy(&addr, fastmem_base + h_cpu, 8);
                            if (addr >= 0x100000ull && (addr >> 40) == 0ull) {
                                const uint64_t a_cpu = translate_va(addr, user);
                                if (a_cpu >= 0x100000ull && a_cpu < 0x4000000000ull) {
                                    need_rebuild = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                break;
            }
            cslot = (cslot + 1u) & (kSw2ComputePipeHashBuckets - 1u);
        }
        if (c.tic_pool_va != last_cs_tic_va) {
            last_cs_tic_va = c.tic_pool_va;
            last_cs_tic_contig = 0;
            last_cs_tic_cpu = (c.tic_pool_va != 0)
                                  ? (translate_span ? translate_span(c.tic_pool_va, &last_cs_tic_contig, user)
                                                    : translate_va(c.tic_pool_va, user))
                                  : 0ull;
        }
        if (c.tsc_pool_va != last_cs_tsc_va) {
            last_cs_tsc_va = c.tsc_pool_va;
            last_cs_tsc_contig = 0;
            last_cs_tsc_cpu = (c.tsc_pool_va != 0)
                                  ? (translate_span ? translate_span(c.tsc_pool_va, &last_cs_tsc_contig, user)
                                                    : translate_va(c.tsc_pool_va, user))
                                  : 0ull;
        }
        const uint64_t tic_pool_cpu = last_cs_tic_cpu;
        const uint64_t tsc_pool_cpu = last_cs_tsc_cpu;
        const bool has_tic = (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
        const bool has_tsc = (tsc_pool_cpu >= 0x100000ull && tsc_pool_cpu < 0x4000000000ull);

        if (found_idx < 0 || need_rebuild) {
            if (constant_snapshot_active_) FinishConstantSnapshot();
            shader::Switch2SpirvOutput cs_out{};
            bool used_precompiled = false;
            if (found_idx < 0 && !precompiled_cs.empty()) {
                for (auto& pc : precompiled_cs) {
                    if (!pc.consumed && pc.code_va == c.code_va && pc.wg_key == wg_key &&
                        pc.shared_mem == c.shared_mem) {
                        cs_out = std::move(pc.out);
                        pc.consumed = true;
                        used_precompiled = true;
                        break;
                    }
                }
            }
            if (!used_precompiled) {
                const uint64_t cs_cpu = translate_va(c.code_va, user);
                shader::ShaderEnvContext env_ctx{};
                env_ctx.fastmem_base = fastmem_base;
                env_ctx.translate_va = translate_va;
                env_ctx.translate_user = user;
                env_ctx.tic_pool_ptr = has_tic ? (fastmem_base + tic_pool_cpu) : nullptr;
                env_ctx.tic_pool_gpu_va = c.tic_pool_va;
                env_ctx.workgroup_size[0] = c.block[0];
                env_ctx.workgroup_size[1] = c.block[1];
                env_ctx.workgroup_size[2] = c.block[2];
                env_ctx.shared_mem_size = c.shared_mem;
                env_ctx.local_mem_size = c.local_mem;
                for (uint32_t cb = 0; cb < 8u; ++cb) {
                    if (c.cbuf_gpu_va[cb] >= ring_base && c.cbuf_gpu_va[cb] < ring_end && c.cbuf_size[cb] > 0 &&
                        (c.cbuf_gpu_va[cb] - ring_base) + c.cbuf_size[cb] <= ubo_ring_.Capacity()) {
                        env_ctx.cbuf_ptrs[0][cb] = ring_cpu + (c.cbuf_gpu_va[cb] - ring_base);
                        env_ctx.cbuf_sizes[0][cb] = c.cbuf_size[cb];
                    } else if (c.guest_cbuf_va[cb] != 0) {
                        const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cb], user);
                        if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                            env_ctx.cbuf_ptrs[0][cb] = fastmem_base + cb_cpu;
                            env_ctx.cbuf_sizes[0][cb] = (c.cbuf_size[cb] > 0) ? c.cbuf_size[cb] : 0x10000u;
                        }
                    }
                }
                if (found_idx >= 0 && !sw2_compute_pipes_[static_cast<size_t>(found_idx)].keep_ssbo_keys.empty()) {
                    const auto& prev = sw2_compute_pipes_[static_cast<size_t>(found_idx)].keep_ssbo_keys;
                    env_ctx.keep_ssbo_keys = prev.data();
                    env_ctx.keep_ssbo_count = static_cast<uint32_t>(prev.size());
                }
                env_ctx.is_proprietary_driver = (c.qmd_major < 3u);
                env_ctx.is_maxwell_sass = c.is_maxwell_sass;
                if (c.is_maxwell_sass && c.tex_cb_slot < 18u) {
                    env_ctx.tex_cb_slot = c.tex_cb_slot;
                    env_ctx.has_tex_cb_slot = true;
                }
                cs_out = shader::CompileSwitch2ComputeToSpirv(fastmem_base, cs_cpu, c.code_va, &env_ctx);
            }
            auto unbound_slots = cs_out.unbound_ssbo_slots;
            auto mapped_keys = cs_out.mapped_ssbo_keys;
            uint32_t pid = 0;
            if (cs_out.ok) {
                const auto* cp = pipe_cache_.ReflectAndEnqueueSwitch2Compute(c.code_va, std::move(cs_out), c.block);
                if (cp != nullptr) pid = cp->pipeline_id;
            } else {
                static uint32_t s_cs_fail_logs = 0;
                if (s_cs_fail_logs < 16u) {
                    ++s_cs_fail_logs;
                    platform::Log("pipe_cache: Switch2 Compute SPIR-V fail cs=0x%llx | %s",
                                  static_cast<unsigned long long>(c.code_va), cs_out.error);
                }
            }
            if (found_idx >= 0) {
                auto& e = sw2_compute_pipes_[static_cast<size_t>(found_idx)];
                if (pid != 0) {
                    platform::Log("pipe_cache: rebuilt compute cs=0x%llx id=%u->%u (unbound=%zu mapped=%zu)",
                                  static_cast<unsigned long long>(c.code_va), e.pipe_id, pid,
                                  unbound_slots.size(), mapped_keys.size());
                    e.pipe_id = pid;
                    e.unbound_slots = std::move(unbound_slots);
                    e.keep_ssbo_keys = std::move(mapped_keys);
                } else {
                    e.unbound_slots.clear();
                }
                c.pipeline_id = e.pipe_id;
            } else {
                Sw2ComputePipeEntry ne{};
                ne.cs_va = c.code_va;
                ne.wg_key = wg_key;
                ne.shared_mem = c.shared_mem;
                ne.pipe_id = pid;
                if (pid != 0) {
                    ne.unbound_slots = std::move(unbound_slots);
                    ne.keep_ssbo_keys = std::move(mapped_keys);
                }
                const int32_t new_ei = static_cast<int32_t>(sw2_compute_pipes_.size());
                sw2_compute_pipes_.push_back(std::move(ne));
                if (sw2_compute_pipes_.size() * 2u < kSw2ComputePipeHashBuckets) {
                    size_t ins = static_cast<size_t>(ch) & (kSw2ComputePipeHashBuckets - 1u);
                    while (sw2_compute_pipe_hash_[ins] >= 0) {
                        ins = (ins + 1u) & (kSw2ComputePipeHashBuckets - 1u);
                    }
                    sw2_compute_pipe_hash_[ins] = new_ei;
                }
                c.pipeline_id = pid;
            }
        }
        if (c.pipeline_id == 0) continue;
        const auto* cp = (c.pipeline_id == last_cs_pid) ? last_cs_cp : pipe_cache_.FindById(c.pipeline_id);
        last_cs_pid = c.pipeline_id;
        last_cs_cp = cp;
        if (cp == nullptr) continue;
        const size_t nb_init = cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings;
        for (size_t i = 0; i < nb_init; ++i) {
            c.bound_rt_slot[i] = -1;
            c.bound_vol_slot[i] = -1;
            c.bound_sampler[i] = 0;
        }

        uint64_t cs_ssbo_gva[kMaxShaderBindings]{};
        uint32_t cs_ssbo_cnt = 0;
        if (prof_comp) pc_pipe += TexProfNowNs() - t_c0;
        for (uint8_t bi_u8 : cp->resolve_binding_indices) {
            const uint64_t t_b0 = prof_comp ? TexProfNowNs() : 0ull;
            const size_t bi = bi_u8;
            const auto& b = cp->bindings[bi];
            if (b.type == 1u && b.cbuf_index < 8u) { // SSBO
                uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                if (c.cbuf_gpu_va[b.cbuf_index] >= ring_base && c.cbuf_gpu_va[b.cbuf_index] < ring_end &&
                    b.cbuf_offset + 8u <= c.cbuf_size[b.cbuf_index] &&
                    (c.cbuf_gpu_va[b.cbuf_index] - ring_base) + b.cbuf_offset + 8u <= ubo_ring_.Capacity()) {
                    const uint64_t roff = c.cbuf_gpu_va[b.cbuf_index] - ring_base;
                    std::memcpy(&ssbo_gva, ring_cpu + roff + b.cbuf_offset, 8);
                    if (b.cbuf_offset + 16u <= c.cbuf_size[b.cbuf_index] &&
                        roff + b.cbuf_offset + 16u <= ubo_ring_.Capacity()) {
                        std::memcpy(&ssbo_sz_raw, ring_cpu + roff + b.cbuf_offset + 8u, 8);
                    }
                } else if (c.guest_cbuf_va[b.cbuf_index] != 0) {
                    const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[b.cbuf_index] + b.cbuf_offset, user);
                    if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                        std::memcpy(&ssbo_gva, fastmem_base + cb_cpu, 8);
                        std::memcpy(&ssbo_sz_raw, fastmem_base + cb_cpu + 8u, 8);
                    }
                }
                ssbo_gva &= 0xFFFFFFFFFFull;
                if (ssbo_gva >= 0x100000ull && b.indirect_offset != 0xFFFFFFFFu) {
                    const uint64_t h_cpu = translate_va(ssbo_gva + b.indirect_offset, user);
                    if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                        std::memcpy(&ssbo_gva, fastmem_base + h_cpu, 8);
                        ssbo_gva &= 0xFFFFFFFFFFull;
                        ssbo_sz_raw = 0;
                    } else {
                        ssbo_gva = 0;
                    }
                }
                ssbo_gva &= ~15ull; // match profile.min_ssbo_alignment = 16!
                if (cs_ssbo_cnt < kMaxShaderBindings) cs_ssbo_gva[cs_ssbo_cnt++] = ssbo_gva;
                if (ssbo_gva >= 0x100000ull) {
                    const uint32_t cs_ss = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b9u) >> 20) & (kCsSsboSlots - 1u));
                    // Bare native compute pointers (e.g. CUDA/DLSS kernels) have no NVN size word at +8:
                    // the qword after them is another parameter (texture handle, dimension, or pointer).
                    // Never shrink a bare pointer using ssbo_sz_raw; only allow a read-only 32-bit size
                    // word larger than bare_cap to extend past it. NVN 16-byte {ptr, size} descriptors
                    // keep their exact declared size so small adjacent indirect/state buffers stay tight.
                    const bool is_bare_cs = (b.indirect_offset == 0xFFFFFFFFu && b.is_bare_pointer);
                    const bool is_scalar_wr =
                        (b.is_written && c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u &&
                         c.grid[2] == 1u && c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                    const uint32_t bare_cap = is_scalar_wr ? (64u * 1024u) : (32u * 1024u * 1024u);
                    const bool has_valid_sz_word =
                        (b.indirect_offset == 0xFFFFFFFFu && (ssbo_sz_raw >> 32) == 0ull &&
                         ssbo_sz_raw >= 16ull && ssbo_sz_raw <= 256ull * 1024u * 1024u);
                    // Check fast s_cs_ssbo hit cache BEFORE the O(bindings) bare-pointer adj_binding scan!
                    const bool quick_sz_ok =
                        !has_valid_sz_word ||
                        s_cs_ssbo[cs_ss].hsz >=
                            static_cast<uint32_t>(ssbo_sz_raw > (64u * 1024u * 1024u) ? (64u * 1024u * 1024u)
                                                                                      : ssbo_sz_raw);
                    if (s_cs_ssbo[cs_ss].epoch == s_cs_epoch && s_cs_ssbo[cs_ss].pool_epoch == ssbo_pool_epoch_ &&
                        s_cs_ssbo[cs_ss].gva == ssbo_gva &&
                        s_cs_ssbo[cs_ss].wr >= (b.is_written ? 1u : 0u) && quick_sz_ok) {
                        c.bound_ssbo_va[bi] = s_cs_ssbo[cs_ss].hva;
                        c.bound_ssbo_sz[bi] = s_cs_ssbo[cs_ss].hsz;
                        if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                        continue;
                    }
                    bool bare_has_nvn_size = false;
                    if (is_bare_cs && has_valid_sz_word && ssbo_sz_raw >= 0x10000ull &&
                        (ssbo_sz_raw & 0xFFFu) == 0ull) {
                        // NVN 16-byte {ptr, size} descriptors accessed via raw LDG/STG without a bounds
                        // check are flagged is_bare_pointer by the recompiler, yet still carry a valid
                        // page-aligned byte size at +8 (with no adjacent pointer binding at +4/+8).
                        // Honoring that size prevents 32 MiB span probes from swallowing sibling CPU
                        // vertex/index/Slate buffers in the same contiguous heap.
                        bool adj_binding = false;
                        for (size_t oj = 0; oj < cp->bindings.size(); ++oj) {
                            if (oj == bi) continue;
                            const auto& ob = cp->bindings[oj];
                            if (ob.cbuf_index == b.cbuf_index && ob.indirect_offset == 0xFFFFFFFFu &&
                                (ob.cbuf_offset == b.cbuf_offset + 4u || ob.cbuf_offset == b.cbuf_offset + 8u)) {
                                adj_binding = true;
                                break;
                            }
                        }
                        bare_has_nvn_size = !adj_binding;
                    }
                    const uint32_t explicit_sz =
                        (has_valid_sz_word && (!is_bare_cs || bare_has_nvn_size ||
                                               (!b.is_written && ssbo_sz_raw > bare_cap)))
                            ? static_cast<uint32_t>(ssbo_sz_raw > (64u * 1024u * 1024u) ? (64u * 1024u * 1024u)
                                                                                        : ssbo_sz_raw)
                            : 0u;
                    if (s_cs_ssbo[cs_ss].epoch == s_cs_epoch && s_cs_ssbo[cs_ss].pool_epoch == ssbo_pool_epoch_ &&
                        s_cs_ssbo[cs_ss].gva == ssbo_gva &&
                        s_cs_ssbo[cs_ss].wr >= (b.is_written ? 1u : 0u) &&
                        (explicit_sz == 0u || s_cs_ssbo[cs_ss].hsz >= explicit_sz)) {
                        c.bound_ssbo_va[bi] = s_cs_ssbo[cs_ss].hva;
                        c.bound_ssbo_sz[bi] = s_cs_ssbo[cs_ss].hsz;
                        if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                        continue;
                    }
                    // O(log N) fast-path for compute SSBOs hitting an already-resident GPU-written range
                    // or an already-checked large RO pool (avoids per-frame 32-256 MiB GMMU span walks!).
                    {
                        const uint32_t min_req = (explicit_sz != 0u) ? explicit_sz : 65536u;
                        bool fast_resolved = false;
                        if (defer_gw_sync && !gpu_written_ssbo_indices_.empty()) {
                            RefreshAllGwRanges();
                            if (!all_gw_ranges_.empty() &&
                                ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_) {
                                size_t lo = 0, hi = all_gw_ranges_.size();
                                while (lo < hi) {
                                    const size_t mid = (lo + hi) >> 1;
                                    if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                    else hi = mid;
                                }
                                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                    const auto& r = all_gw_ranges_[ri];
                                    if (r.gva > ssbo_gva) break;
                                    if (ssbo_gva < r.end && r.entry_idx < ssbo_entries_.size()) {
                                        auto& ge = ssbo_entries_[r.entry_idx];
                                        if (!ge.gpu_written || ge.host_va[0] == 0) continue;
                                        const uint64_t off = ssbo_gva - r.gva;
                                        const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                                        const bool bare_ok = (b.indirect_offset != 0xFFFFFFFFu) || (explicit_sz != 0u) ||
                                                             ge.probed_compute_span;
                                        if (bare_ok &&
                                            (avail >= min_req || (explicit_sz == 0u && off < 4096u && avail >= 256u))) {
                                            ge.last_used_frame = cur_cs_frame32;
                                            if (!ge.in_gw_range && ge.size < 4096u) gpu_written_dirty_ = true;
                                            if (ge.UsesLargeShadow()) {
                                                const uint8_t* pbase = ssbo_pool_.MappedBase() + ge.host_off[0];
                                                if (min_req <= 524288u) {
                                                    ge.EnsureLargeShadowRange(off, (min_req < avail) ? min_req : avail, pbase);
                                                } else {
                                                    ge.EnsureLargeShadowPage(static_cast<uint32_t>(off >> kLargeSsboPageShift), pbase);
                                                }
                                            }
                                            if (b.is_written) ge.last_gpu_write_frame = cur_cs_frame32;
                                            const uint64_t fhva = r.hva + off;
                                            c.bound_ssbo_va[bi] = fhva;
                                            c.bound_ssbo_sz[bi] = avail;
                                            s_cs_ssbo[cs_ss] = {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_pool_epoch_,
                                                                static_cast<uint8_t>(b.is_written ? 1u : 0u)};
                                            fast_resolved = true;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        if (!fast_resolved && !b.is_written) {
                            uint64_t hh = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
                            hh ^= hh >> 33;
                            size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
                            for (size_t pr = 0; pr < 16u; ++pr) {
                                const int32_t idx = ssbo_hash_[sl];
                                if (idx < 0) break;
                                auto& re = ssbo_entries_[static_cast<size_t>(idx)];
                                if (re.guest_va == ssbo_gva) {
                                    const bool bare_ok = (b.indirect_offset != 0xFFFFFFFFu) || (explicit_sz != 0u) ||
                                                         re.probed_compute_span;
                                    if (!re.gpu_written && bare_ok &&
                                        re.last_checked_frame == cur_cs_frame32 && re.size >= min_req) {
                                        re.last_used_frame = cur_cs_frame32;
                                        const uint32_t ret_s = (re.host_va[re.active_slot] != 0) ? re.active_slot : 0u;
                                        const uint64_t fhva = re.host_va[ret_s];
                                        if (fhva != 0) {
                                            c.bound_ssbo_va[bi] = fhva;
                                            c.bound_ssbo_sz[bi] = re.size;
                                            s_cs_ssbo[cs_ss] = {ssbo_gva, fhva, re.size, s_cs_epoch, ssbo_pool_epoch_, 0u};
                                            fast_resolved = true;
                                        }
                                    }
                                    break;
                                }
                                sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
                            }
                        }
                        if (!fast_resolved && !b.is_written &&
                            (b.indirect_offset != 0xFFFFFFFFu || explicit_sz != 0u)) {
                            for (const uint32_t ridx : large_ro_ssbo_indices_) {
                                auto& le = ssbo_entries_[ridx];
                                if (le.gpu_written || le.size < 4u * 1024u * 1024u) continue;
                                if (ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size &&
                                    le.last_checked_frame == cur_cs_frame32) {
                                    const uint64_t off = ssbo_gva - le.guest_va;
                                    const uint32_t avail = static_cast<uint32_t>(le.size - off);
                                    if (avail >= min_req) {
                                        le.last_used_frame = cur_cs_frame32;
                                        const uint32_t ret_s = (le.host_va[le.active_slot] != 0) ? le.active_slot : 0u;
                                        const uint64_t fhva = le.host_va[ret_s] + off;
                                        c.bound_ssbo_va[bi] = fhva;
                                        c.bound_ssbo_sz[bi] = avail;
                                        s_cs_ssbo[cs_ss] = {ssbo_gva, fhva, avail, s_cs_epoch, ssbo_pool_epoch_, 0u};
                                        fast_resolved = true;
                                        break;
                                    }
                                }
                            }
                        }
                        if (fast_resolved) {
                            if (prof_comp) { pc_ssbo_hit += TexProfNowNs() - t_b0; ++pn_ssbo_hit; }
                            continue;
                        }
                    }
                    uint32_t want_sz = 65536u;
                    bool did_span_probe = false;
                    const uint32_t existing_sz = (explicit_sz != 0u) ? 0u : find_probed_ssbo_sz(ssbo_gva);
                    if (explicit_sz != 0u) {
                        want_sz = explicit_sz;
                    } else if (existing_sz != 0u) {
                        // Steady-state already-probed hit in ssbo_hash_: skip 16-256 MiB GMMU span probe!
                        want_sz = existing_sz;
                    } else if (b.indirect_offset != 0xFFFFFFFFu && !b.is_written && translate_span != nullptr) {
                        uint32_t covered_ro_avail = 0u;
                        for (const uint32_t ridx : large_ro_ssbo_indices_) {
                            const auto& le = ssbo_entries_[ridx];
                            if (!le.gpu_written && le.size >= 4u * 1024u * 1024u &&
                                ssbo_gva >= le.guest_va && ssbo_gva < le.guest_va + le.size) {
                                covered_ro_avail = static_cast<uint32_t>((le.guest_va + le.size) - ssbo_gva);
                                break;
                            }
                        }
                        if (covered_ro_avail >= 65536u) {
                            want_sz = covered_ro_avail;
                        } else {
                        did_span_probe = true;
                        // Bounded pools (< 256 MiB) keep exact full size; unbounded general heaps (>= 256 MiB)
                        // anchor down to a 4 MiB boundary with a 48 MiB window so dynamic pointers coalesce.
                        constexpr uint64_t kMaxProbe = 256ull * 1024 * 1024;
                        constexpr uint32_t kUnboundedWindow = 48u * 1024u * 1024u;
                        const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxProbe, false);
                        if (total_c >= kMaxProbe) {
                            uint64_t anchor_gva = ssbo_gva;
                            const uint64_t cand_anchor = ssbo_gva & ~0x3FFFFFull;
                            bool anchor_ok = (cand_anchor >= 0x100000ull);
                            uint64_t pos = cand_anchor;
                            while (anchor_ok && pos < ssbo_gva) {
                                uint64_t cg = 0;
                                const uint64_t cva = translate_span(pos, &cg, user);
                                if (cva < 0x100000ull || cva >= 0x4000000000ull || cg == 0) {
                                    anchor_ok = false;
                                    break;
                                }
                                pos += cg;
                            }
                            if (anchor_ok) anchor_gva = cand_anchor;
                            const uint64_t aoff = ssbo_gva - anchor_gva;
                            uint32_t ahsz = 0;
                            const uint64_t ahva = ResolvePersistentSsbo(
                                fastmem_base, anchor_gva, kUnboundedWindow, false, translate_va, user, &ahsz, translate_span);
                            if (ahva != 0 && ahsz > aoff) {
                                mark_probed_ssbo(anchor_gva);
                                const uint64_t bhva = ahva + aoff;
                                const uint32_t bhsz = static_cast<uint32_t>(ahsz - aoff);
                                c.bound_ssbo_va[bi] = bhva;
                                c.bound_ssbo_sz[bi] = bhsz;
                                s_cs_ssbo[cs_ss] = {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_pool_epoch_, 0u};
                            }
                            continue;
                        }
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c);
                        }
                        }
                    } else if (b.indirect_offset != 0xFFFFFFFFu && b.is_written && translate_span != nullptr) {
                        // GPU-written table pointer with no size word. The 64 KiB default truncates it, so the
                        // writer spills into the next ssbo_pool_ slice (e.g. ~1.4 MiB vegetation instance tables).
                        // A pointer into an existing GPU-written entry keeps the default so it still aliases it.
                        // If a payload shader binds a small intra-page offset (e.g. +0x40 past the indirect header
                        // at +0x00) before the header is bound, include the page base so header and payload stay
                        // unified in one coherent ssbo_pool_ entry across both even and odd double-buffered frames.
                        bool covered = false;
                        RefreshAllGwRanges();
                        if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_) {
                            size_t lo = 0, hi = all_gw_ranges_.size();
                            while (lo < hi) {
                                const size_t mid = (lo + hi) >> 1;
                                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                                else hi = mid;
                            }
                            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                const auto& r = all_gw_ranges_[ri];
                                if (r.gva > ssbo_gva) break;
                                if (ssbo_gva < r.end) { covered = true; break; }
                            }
                        }
                        uint64_t alloc_gva = ssbo_gva;
                        uint64_t sub_off = 0;
                        if (!covered && (ssbo_gva & 0xFFFu) != 0 && (ssbo_gva & 0xFFFu) <= 0x200u) {
                            const uint64_t base_gva = ssbo_gva & ~0xFFFull;
                            uint64_t base_cg = 0;
                            const uint64_t base_cva = translate_span(base_gva, &base_cg, user);
                            if (base_cva >= 0x100000ull && base_cva < 0x4000000000ull &&
                                base_cg >= (ssbo_gva - base_gva)) {
                                bool base_overlap = false;
                                if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && base_gva < all_gw_max_e_) {
                                    size_t lo = 0, hi = all_gw_ranges_.size();
                                    while (lo < hi) {
                                        const size_t mid = (lo + hi) >> 1;
                                        if (all_gw_ranges_[mid].prefix_max_end <= base_gva) lo = mid + 1u;
                                        else hi = mid;
                                    }
                                    for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                                        const auto& r = all_gw_ranges_[ri];
                                        if (r.gva > ssbo_gva) break;
                                        if (base_gva < r.end) { base_overlap = true; break; }
                                    }
                                }
                                if (!base_overlap) {
                                    alloc_gva = base_gva;
                                    sub_off = ssbo_gva - base_gva;
                                }
                            }
                        }
                        const bool is_scalar_dispatch =
                            (c.indirect_gpu_va == 0ull && c.grid[0] == 1u && c.grid[1] == 1u && c.grid[2] == 1u &&
                             c.block[0] == 1u && c.block[1] == 1u && c.block[2] == 1u);
                        const uint64_t kMaxWr = is_scalar_dispatch ? (64ull * 1024) : (32ull * 1024 * 1024);
                        const uint64_t total_c = covered ? 0ull : probe_cs_span_cached(alloc_gva, kMaxWr, true);
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c > kMaxWr ? kMaxWr : total_c);
                        }
                        if (sub_off != 0) {
                            uint32_t hsz = 0;
                            const uint64_t hva = ResolvePersistentSsbo(
                                fastmem_base, alloc_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span, defer_gw_sync);
                            if (hva != 0 && hsz > sub_off) {
                                mark_probed_ssbo(alloc_gva);
                                const uint64_t bhva = hva + sub_off;
                                const uint32_t bhsz = static_cast<uint32_t>(hsz - sub_off);
                                c.bound_ssbo_va[bi] = bhva;
                                c.bound_ssbo_sz[bi] = bhsz;
                                s_cs_ssbo[cs_ss] = {ssbo_gva, bhva, bhsz, s_cs_epoch, ssbo_pool_epoch_,
                                                    static_cast<uint8_t>(b.is_written ? 1u : 0u)};
                            }
                            continue;
                        }
                        if (!covered) did_span_probe = true;
                    } else if (b.indirect_offset == 0xFFFFFFFFu && translate_span != nullptr) {
                        did_span_probe = true;
                        // Bare compute pointer: probe contiguous mapping up to 32 MiB
                        // (capped to 64 KiB for 1x1x1/1x1x1 scalar GPU->CPU feedback writes so they never swallow
                        // neighboring CPU dynamic UBO heaps into gpu_written aliasing!).
                        const uint64_t kMaxBare = static_cast<uint64_t>(bare_cap);
                        const uint64_t total_c = probe_cs_span_cached(ssbo_gva, kMaxBare, b.is_written);
                        if (total_c > want_sz) {
                            want_sz = static_cast<uint32_t>(total_c > kMaxBare ? kMaxBare : total_c);
                        }
                    }
                    const uint64_t t_sr0 = prof_comp ? TexProfNowNs() : 0ull;
                    if (prof_comp) { pc_ssbo_probe += t_sr0 - t_b0; ++pn_ssbo_probe; }
                    uint32_t hsz = 0;
                    const uint64_t hva = ResolvePersistentSsbo(
                        fastmem_base, ssbo_gva, want_sz, b.is_written, translate_va, user, &hsz, translate_span, defer_gw_sync);
                    if (prof_comp) { pc_ssbo_res += TexProfNowNs() - t_sr0; ++pn_ssbo_res; }
                    if (hva != 0) {
                        if (did_span_probe && hsz >= want_sz) mark_probed_ssbo(ssbo_gva);
                        c.bound_ssbo_va[bi] = hva;
                        c.bound_ssbo_sz[bi] = hsz;
                        s_cs_ssbo[cs_ss] = {ssbo_gva, hva, hsz, s_cs_epoch, ssbo_pool_epoch_,
                                            static_cast<uint8_t>(b.is_written ? 1u : 0u)};
                    }
                }
            } else if ((b.type == 2u || b.type == 3u || b.type == 4u || b.type == 5u) && has_tic) {
                auto read_cs_cbuf_u32 = [&](uint32_t cidx, uint32_t coff) -> uint32_t {
                    uint32_t v = 0;
                    if (cidx < 8u && c.cbuf_gpu_va[cidx] >= ubo_ring_.GpuBase() &&
                        coff + 4u <= c.cbuf_size[cidx]) {
                        const uint64_t roff = c.cbuf_gpu_va[cidx] - ubo_ring_.GpuBase();
                        std::memcpy(&v, ubo_ring_.MappedBase() + roff + coff, 4);
                    } else if (cidx < 8u && c.guest_cbuf_va[cidx] != 0) {
                        const uint64_t cb_cpu = translate_va(c.guest_cbuf_va[cidx] + coff, user);
                        if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                            std::memcpy(&v, fastmem_base + cb_cpu, 4);
                        }
                    }
                    return v;
                };
                const uint32_t arr_cnt =
                    ((b.type == 2u || b.type == 3u) && b.count > 1u)
                        ? ((b.count <= 256u) ? b.count : 256u)
                        : 1u;
                uint32_t arr_base_off = 0u;
                if (arr_cnt > 1u) {
                    arr_base_off = static_cast<uint32_t>(cs_array_elems_.size());
                    cs_array_elems_.resize(arr_base_off + (arr_cnt - 1u));
                    cs_array_spans_.push_back(
                        {ci, static_cast<uint16_t>(bi), static_cast<uint16_t>(arr_cnt - 1u), arr_base_off});
                }
                for (uint32_t ai = 0u; ai < arr_cnt; ++ai) {
                const void*& out_tex = (ai == 0u) ? c.bound_tex[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].tex;
                uint64_t& out_sampler = (ai == 0u) ? c.bound_sampler[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].sampler;
                int16_t& out_rt_slot = (ai == 0u) ? c.bound_rt_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].rt_slot;
                int16_t& out_vol_slot = (ai == 0u) ? c.bound_vol_slot[bi] : cs_array_elems_[arr_base_off + (ai - 1u)].vol_slot;
                uint32_t handle = 0;
                if (b.handle_program != 0xFFFFFFFFu && b.handle_program < cp->handle_programs.size()) {
                    struct CsHpCtx {
                        const decltype(read_cs_cbuf_u32)* rc;
                        const uint64_t* ssbos;
                        uint32_t ssbo_cnt;
                        const uint8_t* fastmem;
                        uint64_t (*tva)(uint64_t, void*);
                        void* tuser;
                    } hctx{&read_cs_cbuf_u32, cs_ssbo_gva, cs_ssbo_cnt, fastmem_base, translate_va, user};
                    handle = shader::EvalSwitch2HandleProgram(
                        cp->handle_programs[b.handle_program],
                        [](uint32_t ci_hp, uint32_t co_hp, void* u) -> uint32_t {
                            return (*static_cast<CsHpCtx*>(u)->rc)(ci_hp, co_hp);
                        },
                        [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                            const auto* cx = static_cast<CsHpCtx*>(u);
                            if (sb >= cx->ssbo_cnt || cx->ssbos[sb] < 0x100000ull) return 0u;
                            const uint64_t cpu = cx->tva(cx->ssbos[sb] + off, cx->tuser);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                            uint32_t v = 0;
                            std::memcpy(&v, cx->fastmem + cpu, 4);
                            return v;
                        },
                        &hctx, ai);
                } else if (b.cbuf_index < 8u) {
                    const uint32_t elem_off = shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift);
                    handle = read_cs_cbuf_u32(b.cbuf_index, elem_off) << b.shift_left;
                    if (b.has_secondary) {
                        handle |= (read_cs_cbuf_u32(b.sec_cbuf_index, b.sec_cbuf_offset) << b.sec_shift_left);
                    }
                }
                const uint32_t tic_idx = handle & 0xFFFFFu;
                if (tic_idx == 0 || tic_idx >= 1048576u) continue;
                const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
                if (tsc_idx > 0 && has_tsc) {
                    const uint32_t tslot = tsc_idx & 511u;
                    if (s_cs_tsc[tslot].epoch == s_cs_epoch && s_cs_tsc[tslot].pool_va == c.tsc_pool_va &&
                        s_cs_tsc[tslot].idx == tsc_idx) {
                        out_sampler = s_cs_tsc[tslot].sampler;
                    } else {
                        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                        const uint64_t tsc_entry_cpu =
                            (tsc_off + 32ull <= last_cs_tsc_contig)
                                ? (tsc_pool_cpu + tsc_off)
                                : translate_va(c.tsc_pool_va + tsc_off, user);
                        if (tsc_entry_cpu >= 0x100000ull && tsc_entry_cpu < 0x4000000000ull) {
                            uint32_t tsc[8]{};
                            std::memcpy(tsc, fastmem_base + tsc_entry_cpu, 32);
                            const uint64_t sh = reinterpret_cast<uint64_t>(tex_cache_.GetOrCreateSampler(tsc));
                            out_sampler = sh;
                            s_cs_tsc[tslot] = {c.tsc_pool_va, tsc_idx, s_cs_epoch, sh};
                        }
                    }
                }
                auto apply_cs_min_lod_clamp = [&](const CachedTexture* eff) {
                    if (!eff || __builtin_expect(eff->min_lod_clamp == 0u, 1)) return;
                    VkSampler cs = VK_NULL_HANDLE;
                    if (tsc_idx > 0 && has_tsc) {
                        const uint64_t tsc_off = static_cast<uint64_t>(tsc_idx) * 32ull;
                        const uint64_t tsc_entry_cpu =
                            (tsc_off + 32ull <= last_cs_tsc_contig)
                                ? (tsc_pool_cpu + tsc_off)
                                : translate_va(c.tsc_pool_va + tsc_off, user);
                        if (tsc_entry_cpu >= 0x100000ull && tsc_entry_cpu < 0x4000000000ull) {
                            uint32_t tsc[8]{};
                            std::memcpy(tsc, fastmem_base + tsc_entry_cpu, 32);
                            cs = tex_cache_.GetOrCreateSampler(tsc, eff->min_lod_clamp);
                        }
                    }
                    if (cs == VK_NULL_HANDLE) {
                        cs = tex_cache_.GetOrCreateClampedDefaultSampler(eff->min_lod_clamp);
                    }
                    out_sampler = reinterpret_cast<uint64_t>(cs);
                };
                const uint32_t cs_tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u);
                const uint32_t cs_tslot = (tic_idx ^ ((b.tex_type == 3u) ? 256u : 0u)) & 511u;
                if (b.type == 2u &&
                    s_cs_tic[cs_tslot].epoch == s_cs_tic_epoch &&
                    s_cs_tic[cs_tslot].pool_va == c.tic_pool_va &&
                    s_cs_tic[cs_tslot].idx == cs_tic_key &&
                    s_cs_tic[cs_tslot].tex != nullptr) {
                    const auto& ct = s_cs_tic[cs_tslot];
                    if (b.tex_type == 3u && ct.tex->view_is_2d && ct.tex->view_2d_array == VK_NULL_HANDLE) {
                        tex_cache_.Ensure2dArrayView(ct.tex);
                    }
                    apply_cs_min_lod_clamp(ct.tex);
                    out_tex = ct.tex;
                    out_rt_slot = ct.rt_slot;
                    out_vol_slot = ct.vol_slot;
                    if (ct.vol_slot >= 0 && static_cast<uint32_t>(ct.vol_slot) < vol_pool_active_) {
                        vol_pool_[ct.vol_slot].last_used_frame = wsi_frames_presented_ + 1ull;
                    } else if (ct.rt_slot >= 0 && static_cast<uint32_t>(ct.rt_slot) < rt_pool_active_) {
                        rt_pool_[ct.rt_slot].last_used_frame = wsi_frames_presented_ + 1ull;
                    }
                    continue;
                }
                const uint64_t tic_off = static_cast<uint64_t>(tic_idx) * 32ull;
                const uint64_t tic_entry_cpu =
                    (tic_off + 32ull <= last_cs_tic_contig)
                        ? (tic_pool_cpu + tic_off)
                        : translate_va(c.tic_pool_va + tic_off, user);
                if (tic_entry_cpu < 0x100000ull || tic_entry_cpu >= 0x4000000000ull) continue;
                uint32_t tic[8]{};
                if (capture_reads_) capture_reads_->Observe(tic_entry_cpu, 32);
                std::memcpy(tic, fastmem_base + tic_entry_cpu, 32);
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
                const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
                const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
                if (b.type == 4u || b.type == 5u) {
                    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u);
                    uint32_t hsz = 0;
                    const uint64_t hva = ResolvePersistentSsbo(
                        fastmem_base, tb.gva, tb.want_sz, b.type == 5u, translate_va, user, &hsz, translate_span, defer_gw_sync);
                    if (hva != 0) {
                        c.bound_ssbo_va[bi] = hva;
                        c.bound_ssbo_sz[bi] = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                        c.bound_sampler[bi] = static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt));
                    }
                    continue;
                }
                if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > kMaxRtDimW || height > kMaxRtDimH) continue;

                bool matched = false;
                const uint32_t tic_fmt = tic[0] & 0x7Fu;
                const uint32_t comp_type = (tic[0] >> 7) & 7u;
                const uint32_t cs_swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                auto pick_storage_fmt = [&]() -> VkFormat {
                    const VkFormat mapped = TicFormatToRtVk(tic_fmt, comp_type, false);
                    return (mapped != VK_FORMAT_UNDEFINED) ? mapped : VK_FORMAT_R16G16B16A16_SFLOAT;
                };
                const bool is_2d_storage = (tex_type == 1u || tex_type == 7u);
                const VkFormat want_storage_fmt = pick_storage_fmt();
                const uint32_t cs_hdr_ver = (tic[2] >> 21) & 7u;
                const bool cs_block_linear = (cs_hdr_ver == 3u || cs_hdr_ver == 4u);
                // 2D face+mip views into a compute-generated cubemap (Tegra encodes tt=1, depth=6,
                // gva = cube_base + face * face_stride, min_mip = max_mip = mip) must route directly
                // into vol_pool_'s 6-layer cubemap cube_face_mip_views[face][mip], not disconnected 2D RTs.
                if (tex_type == 1u && cs_block_linear && width == height && width >= 16u && width <= 512u &&
                    (depth == 6u || depth == 12u || vol_pool_active_ > 0u)) {
                    const uint32_t base_mip = tic[7] & 0xFu;
                    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_g = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_g = SurfaceFormatBpp(want_storage_fmt);
                    TegraMipLevelInfo cmi[16]{};
                    size_t tic_stride = 0u;
                    if (bpp_g > 0u) {
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, cmi, &tic_stride);
                    }
                    auto bind_cube_face_mip = [&](uint32_t vs, uint32_t face, uint32_t mip) -> bool {
                        auto& vl = vol_pool_[vs];
                        if (face >= 24u || face >= vl.array_layers || mip >= 8u || mip >= vl.mip_levels ||
                            vl.cube_face_mip_table == nullptr || vl.cube_face_mip_views[face][mip] == VK_NULL_HANDLE) {
                            return false;
                        }
                        out_tex = &vl.cube_face_mip_table->tex[face][mip];
                        out_vol_slot = static_cast<int16_t>(vs);
                        vl.last_used_frame = wsi_frames_presented_ + 1ull;
                        if (b.type == 3u) {
                            vl.layer_used_mask |= static_cast<uint16_t>(1u << (face < 16u ? face : 15u));
                            vl.mip_written_mask |= static_cast<uint8_t>(1u << mip);
                        } else {
                            s_cs_tic[cs_tslot] = {c.tic_pool_va, cs_tic_key, s_cs_tic_epoch,
                                                  static_cast<const CachedTexture*>(out_tex),
                                                  out_rt_slot, out_vol_slot};
                        }
                        matched = true;
                        return true;
                    };
                    for (uint32_t vs = 0u; vs < vol_pool_active_; ++vs) {
                        auto& vl = vol_pool_[vs];
                        if (vl.image == VK_NULL_HANDLE || vl.gpu_va == 0ull || vl.cube_face_mip_table == nullptr) continue;
                        if (vl.tex_type != 3u && vl.tex_type != 8u) continue;
                        if (vl.width != width || vl.height != height || vl.format != want_storage_fmt) continue;
                        if (vl.layer_stride == 0ull && tex_gva == vl.gpu_va && tic_stride > 0u) {
                            vl.layer_stride = tic_stride;
                        }
                        const uint64_t eff_stride = (vl.layer_stride != 0ull) ? vl.layer_stride : static_cast<uint64_t>(tic_stride);
                        if (eff_stride == 0ull || tex_gva < vl.gpu_va) continue;
                        const uint64_t rel = tex_gva - vl.gpu_va;
                        if (rel >= static_cast<uint64_t>(vl.array_layers) * eff_stride) continue;
                        if ((rel % eff_stride) != 0ull) continue;
                        const uint32_t face = static_cast<uint32_t>(rel / eff_stride);
                        if (bind_cube_face_mip(vs, face, base_mip)) {
                            if (vl.layer_stride == 0ull) vl.layer_stride = eff_stride;
                            break;
                        }
                    }
                    if (!matched && b.type == 3u && (depth == 6u || depth == 12u) && tic_stride > 0u) {
                        const uint32_t cube_tt = (depth == 12u) ? 8u : 3u;
                        const uint32_t cube_d = (depth == 12u) ? 2u : 1u;
                        const int vs = FindOrAllocVolSlot(tex_gva, width, height, cube_d, cube_tt, want_storage_fmt, tic_stride);
                        if (vs >= 0) {
                            auto& vl = vol_pool_[vs];
                            vl.layer_stride = tic_stride;
                            BloomInsert(vol_va_bloom_, tex_gva);
                            const uint64_t cube_end = tex_gva + static_cast<uint64_t>(vl.array_layers) * tic_stride;
                            bool retired_rt = false;
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                if (rts.width != width || rts.height != height) continue;
                                if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                                RetireRtSlot(rs, wsi_frames_presented_ + 1ull);
                                retired_rt = true;
                            }
                            if (retired_rt) {
                                std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                rt_live_count_ = 0;
                                for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                    if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                        BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                        if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                    }
                                }
                            }
                            RebuildImageRegistry();
                            bind_cube_face_mip(static_cast<uint32_t>(vs), 0u, base_mip);
                        }
                    }
                    if (matched) continue;
                }
                const uint32_t cs_max_mip = (tic[3] >> 28) & 0xFu;
                const uint32_t cs_max_lod = (tic[7] >> 4) & 0xFu;
                const bool is_2d_mip_vol =
                    (tex_type == 1u || tex_type == 7u) && cs_max_mip > 0u &&
                    width >= 2u && height >= 2u && width <= 4096u && height <= 4096u;
                const bool use_vol_pool =
                    (tex_type == 2u || tex_type == 3u || tex_type == 5u || tex_type == 8u) ||
                    (is_2d_mip_vol && (b.type == 3u || BloomMayContain(vol_va_bloom_, tex_gva))) ||
                    ((tex_type == 1u || tex_type == 7u) && b.type == 2u && BloomMayContain(vol_va_bloom_, tex_gva));
                (void)is_2d_storage;
                if (use_vol_pool) {
                    const uint32_t base_mip = tic[7] & 0xFu;
                    auto bind_vol = [&](uint32_t vs) {
                        if (b.type == 3u) {
                            const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                                vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE)
                                                   ? base_mip : 0u;
                            out_tex = (vol_pool_[vs].mip_views[m] != VK_NULL_HANDLE)
                                          ? &vol_pool_[vs].mip_tex[m] : &vol_pool_[vs].tex;
                        } else {
                            const bool single_mip_2d =
                                (tex_type == 1u || tex_type == 7u) && vol_pool_[vs].mip_levels > 1u &&
                                base_mip == cs_max_lod && base_mip < vol_pool_[vs].mip_levels &&
                                base_mip < 8u && vol_pool_[vs].mip_views[base_mip] != VK_NULL_HANDLE;
                            const SurfaceViewVariant vv =
                                single_mip_2d
                                    ? SurfaceViewVariant::VolMip
                                    : ((tex_type == 8u && vol_pool_[vs].cube_array_view != VK_NULL_HANDLE)
                                           ? SurfaceViewVariant::CubeArray
                                           : ((tex_type == 3u && vol_pool_[vs].cube_view != VK_NULL_HANDLE)
                                                  ? SurfaceViewVariant::Cube
                                                  : SurfaceViewVariant::Default));
                            const uint32_t vmip = single_mip_2d ? base_mip : 0u;
                            const CachedTexture* vtex = GetVolSwizzledView(
                                vol_pool_[vs], vv, vmip, false, cs_swizzle_bits, tic_fmt, true);
                            out_tex = (vtex != nullptr) ? vtex : &vol_pool_[vs].tex;
                        }
                        vol_pool_[vs].last_used_frame = wsi_frames_presented_ + 1ull;
                        out_vol_slot = static_cast<int16_t>(vs);
                        matched = true;
                    };
                    if (b.type == 2u && tex_type == 3u) {
                        out_tex = ResolveSingleCubeMip(tic, wsi_frames_presented_ + 1ull, &out_vol_slot);
                        matched = out_tex != nullptr;
                    }
                    if (!matched && BloomMayContain(vol_va_bloom_, tex_gva)) {
                        for (uint32_t vs = 0; vs < vol_pool_active_; ++vs) {
                            if (vol_pool_[vs].gpu_va == tex_gva &&
                                ImageRegistry::VolSlotMatchesComputeTic(
                                    vol_pool_[vs].tex_type, vol_pool_[vs].width, vol_pool_[vs].height,
                                    vol_pool_[vs].depth, tex_type, width, height, depth)) {
                                bind_vol(vs);
                                break;
                            }
                            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u &&
                                vol_pool_[vs].width == 128u && vol_pool_[vs].height == 128u &&
                                tex_gva == vol_pool_[vs].gpu_va + 0x84000ull && b.type == 3u) {
                                const uint32_t m = (base_mip < vol_pool_[vs].mip_levels && base_mip < 8u &&
                                                    vol_pool_[vs].mip_views_hi[base_mip] != VK_NULL_HANDLE)
                                                       ? base_mip : 0u;
                                if (vol_pool_[vs].mip_views_hi[m] != VK_NULL_HANDLE) {
                                    vol_pool_[vs].last_used_frame = wsi_frames_presented_ + 1ull;
                                    out_tex = &vol_pool_[vs].mip_tex_hi[m];
                                    out_vol_slot = static_cast<int16_t>(vs);
                                    matched = true;
                                    break;
                                }
                            }
                        }
                    }
                    // Promote multi-face cubemaps whose 2D faces live in rt_pool_ (e.g. restored history
                    // or prior render-target faces) into a vol_pool_ cubemap when sampled by compute.
                    if (!matched && b.type == 2u && (tex_type == 3u || tex_type == 8u) &&
                        width == height && width >= 16u && width <= 512u && depth >= 1u && depth <= 4u) {
                        const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                        const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                        const uint32_t tws_g = (tic[3] >> 10) & 7u;
                        const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                        const bool cs_cube_srgb = ((tic[4] >> 22) & 1u) != 0;
                        const VkFormat tic_vk_fmt = TicFormatToRtVk(tic_fmt, comp_type, cs_cube_srgb);
                        const uint32_t bpp_g = SurfaceFormatBpp(tic_vk_fmt);
                        TegraMipLevelInfo tmi[16]{};
                        size_t tic_stride = 0u;
                        if (bpp_g > 0u) {
                            ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &tic_stride);
                        }
                        if (tic_stride > 0u) {
                            const uint64_t cube_end = tex_gva + static_cast<uint64_t>(total_faces) * tic_stride;
                            VkFormat cube_fmt = tic_vk_fmt;
                            bool found_rt_cube = false;
                            for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                const auto& rts = rt_pool_[rs];
                                if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                if (rts.width != width || rts.height != height) continue;
                                if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, tic_vk_fmt, tic_fmt, false,
                                                          rts.view_r32_uint != VK_NULL_HANDLE,
                                                          rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                                if (((rts.rt_va - tex_gva) % tic_stride) == 0ull) {
                                    cube_fmt = rts.vk_fmt;
                                    found_rt_cube = true;
                                    break;
                                }
                            }
                            if (found_rt_cube) {
                                const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, cube_fmt, tic_stride);
                                if (vs >= 0) {
                                    auto& vl = vol_pool_[vs];
                                    vl.layer_stride = tic_stride;
                                    bool migrated_any = false;
                                    bool retired_any = false;
                                    for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                        auto& rts = rt_pool_[rs];
                                        if (rts.image == VK_NULL_HANDLE || rts.rt_va < tex_gva || rts.rt_va >= cube_end) continue;
                                        if (rts.width != width || rts.height != height) continue;
                                        if (!SurfaceFmtCompatible(rts.vk_fmt, rts.is_srgb, cube_fmt, tic_fmt, false,
                                                                  rts.view_r32_uint != VK_NULL_HANDLE,
                                                                  rts.view_e5b9g9r9 != VK_NULL_HANDLE)) continue;
                                        if (((rts.rt_va - tex_gva) % tic_stride) != 0ull) continue;
                                        const uint32_t face_idx = static_cast<uint32_t>((rts.rt_va - tex_gva) / tic_stride);
                                        if (face_idx < vl.array_layers && rts.ever_rendered &&
                                            rts.vk_fmt == vl.format && ctx_->CmdCopyImage != nullptr) {
                                            ensure_cb();
                                            if (vl.layout == VK_IMAGE_LAYOUT_UNDEFINED) {
                                                const VkImageSubresourceRange vrng = vl.FullRange();
                                                VkImageMemoryBarrier to_dst{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                            0u, VK_ACCESS_TRANSFER_WRITE_BIT,
                                                                            VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT,
                                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_dst);
                                                if (ctx_->CmdClearColorImage != nullptr) {
                                                    VkClearColorValue cv{};
                                                    if (!tegra::IsIntegerVkFormat(vl.format)) cv.float32[3] = 1.0f;
                                                    ctx_->CmdClearColorImage(upload_cb_, vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, &cv, 1, &vrng);
                                                }
                                                vl.layout = VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL;
                                            }
                                            if (rts.layout != VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL) {
                                                const VkImageSubresourceRange rrng{VK_IMAGE_ASPECT_COLOR_BIT, 0u, 1u, 0u, 1u};
                                                VkImageMemoryBarrier to_src{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                            VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_SHADER_READ_BIT,
                                                                            VK_ACCESS_TRANSFER_READ_BIT, rts.layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                                            VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, rts.image, rrng};
                                                ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT,
                                                                         VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, nullptr, 0, nullptr, 1, &to_src);
                                                rts.layout = VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL;
                                            }
                                            VkImageCopy ic{};
                                            ic.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, 0u, 1u};
                                            ic.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0u, face_idx, 1u};
                                            ic.extent = {width, height, 1u};
                                            ctx_->CmdCopyImage(upload_cb_, rts.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                                               vl.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1u, &ic);
                                            migrated_any = true;
                                        }
                                        RetireRtSlot(rs, wsi_frames_presented_ + 1ull);
                                        retired_any = true;
                                    }
                                    if (migrated_any) {
                                        const VkImageSubresourceRange vrng = vl.FullRange();
                                        VkImageMemoryBarrier to_ro{VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER, nullptr,
                                                                   VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT,
                                                                   VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                                                   VK_QUEUE_FAMILY_IGNORED, VK_QUEUE_FAMILY_IGNORED, vl.image, vrng};
                                        ctx_->CmdPipelineBarrier(upload_cb_, VK_PIPELINE_STAGE_TRANSFER_BIT,
                                                                 VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                                                                 0, 0, nullptr, 0, nullptr, 1, &to_ro);
                                        vl.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
                                    }
                                    if (retired_any) {
                                        std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                        rt_live_count_ = 0;
                                        for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                            if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                                BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                                if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                            }
                                        }
                                    }
                                    BloomInsert(vol_va_bloom_, tex_gva);
                                    RebuildImageRegistry();
                                    bind_vol(static_cast<uint32_t>(vs));
                                }
                            }
                        }
                    }
                    if (!matched && b.type == 3u) {
                        const VkFormat vfmt = pick_storage_fmt();
                        size_t arr_stride = 0u;
                        if (tex_type == 5u && cs_block_linear) {
                            const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                            const uint32_t tws_g = (tic[3] >> 10) & 7u;
                            const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                            const uint32_t bpp_g = SurfaceFormatBpp(vfmt);
                            TegraMipLevelInfo ami[16]{};
                            if (bpp_g > 0u) {
                                ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, ami, &arr_stride);
                            }
                        }
                        const uint32_t req_mips = is_2d_mip_vol ? (cs_max_mip + 1u) : 1u;
                        const int vs = FindOrAllocVolSlot(tex_gva, width, height, depth, tex_type, vfmt, arr_stride, req_mips);
                        if (vs >= 0) {
                            if (is_2d_mip_vol && BloomMayContain(rt_va_bloom_, tex_gva)) {
                                bool unlinked_rt = false;
                                for (uint32_t rs = 1u; rs < rt_pool_active_; ++rs) {
                                    if (rt_pool_[rs].image != VK_NULL_HANDLE && rt_pool_[rs].rt_va == tex_gva) {
                                        rt_pool_[rs].rt_va = 0ull;
                                        rt_pool_[rs].tex.gpu_va = 0ull;
                                        rt_pool_[rs].tex_unorm.gpu_va = 0ull;
                                        rt_pool_[rs].tex_srgb.gpu_va = 0ull;
                                        rt_pool_[rs].tex_e5b9g9r9.gpu_va = 0ull;
                                        rt_pool_[rs].tex_r32_uint.gpu_va = 0ull;
                                        unlinked_rt = true;
                                    }
                                }
                                if (unlinked_rt) {
                                    std::memset(rt_va_bloom_, 0, sizeof(rt_va_bloom_));
                                    rt_live_count_ = 0;
                                    for (uint32_t r = 1u; r < rt_pool_active_; ++r) {
                                        if (rt_pool_[r].image != VK_NULL_HANDLE && rt_pool_[r].rt_va != 0) {
                                            BloomInsert(rt_va_bloom_, rt_pool_[r].rt_va);
                                            if (rt_live_count_ < kMaxRtSlots) rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(r);
                                        }
                                    }
                                }
                            }
                            if (arr_stride > 0u && vol_pool_[vs].layer_stride == 0ull) {
                                vol_pool_[vs].layer_stride = static_cast<uint64_t>(arr_stride);
                            }
                            BloomInsert(vol_va_bloom_, tex_gva);
                            if (vol_pool_[vs].tex_type == 8u && vol_pool_[vs].array_layers == 12u) {
                                BloomInsert(vol_va_bloom_, tex_gva + 0x84000ull);
                            }
                            RebuildImageRegistry();
                            if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                            bind_vol(static_cast<uint32_t>(vs));
                        }
                    }
                    if (matched) {
                        if (b.type == 2u && out_tex != nullptr) {
                            s_cs_tic[cs_tslot] = {c.tic_pool_va, cs_tic_key, s_cs_tic_epoch,
                                                  static_cast<const CachedTexture*>(out_tex),
                                                  out_rt_slot, out_vol_slot};
                        }
                        continue;
                    }
                }
                if (b.type == 3u && tex_type != 1u && tex_type != 7u) continue;
                const bool cs_srgb = ((tic[4] >> 22) & 1u) != 0;
                const VkFormat want_cs_vk = (b.type == 3u) ? want_storage_fmt
                                                           : TicFormatToRtVk(tic_fmt, comp_type, cs_srgb);
                const bool cs_img_wr = (b.type == 3u) && (b.is_written || !b.is_read);
                const bool cs_img_ro = (b.type == 3u) && b.is_read && !b.is_written;
                auto upload_guest_storage_rt = [&](uint32_t s, uint64_t* out_src_bytes) -> bool {
                    if (s >= rt_pool_active_ || rt_pool_[s].image == VK_NULL_HANDLE || fastmem_base == nullptr) {
                        return false;
                    }
                    struct SpanWrap {
                        uint64_t (*fn)(uint64_t, void*);
                        void* u;
                    } wrap{translate_va, user};
                    auto fb_span = [](uint64_t gva, uint64_t* out_c, void* u) -> uint64_t {
                        const auto* w = static_cast<const SpanWrap*>(u);
                        if (out_c) *out_c = 0x1000ull - (gva & 0xFFFull);
                        return w->fn(gva, w->u);
                    };
                    const TextureMapping tmap{
                        fastmem_base,
                        translate_span ? translate_span : +fb_span,
                        translate_span ? user : static_cast<void*>(&wrap),
                        capture_reads_
                    };
                    const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws = (tic[3] >> 10) & 7u;
                    const uint32_t lin_pitch = (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u))
                                                   ? ((tic[3] & 0xFFFFu) << 5)
                                                   : 0u;
                    const bool maxwell_gob =
                        (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                    ensure_cb();
                    bool st_full = false;
                    bool ok = tex_cache_.UploadGuest2DToImage(
                        upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                        VK_IMAGE_LAYOUT_GENERAL,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                        VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                        tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                        cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                        tmap, &st_full, out_src_bytes);
                    if (!ok && st_full && cb_open) {
                        flush_cb();
                        ensure_cb();
                        st_full = false;
                        ok = tex_cache_.UploadGuest2DToImage(
                            upload_cb_, rt_pool_[s].image, &rt_pool_[s].layout,
                            VK_IMAGE_LAYOUT_GENERAL,
                            VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                            tex_gva, rt_pool_[s].width, rt_pool_[s].height, rt_pool_[s].vk_fmt,
                            cs_block_linear, bh_gobs, lin_pitch, tws, maxwell_gob,
                            tmap, &st_full, out_src_bytes);
                    }
                    return ok;
                };
                auto guest_range_dirty = [&](uint64_t gva, uint64_t span_bytes) -> bool {
                    if (!HasDirtyPageTracking() || span_bytes == 0ull) return true;
                    uint64_t done = 0ull;
                    while (done < span_bytes) {
                        uint64_t contig = 0ull;
                        const uint64_t cpu = translate_span
                                                 ? translate_span(gva + done, &contig, user)
                                                 : translate_va(gva + done, user);
                        if (!translate_span) contig = 0x1000ull - ((gva + done) & 0xFFFull);
                        if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                            const uint64_t take = (span_bytes - done < contig) ? (span_bytes - done) : contig;
                            if (IsDirtyPageRange(cpu, take)) return true;
                            done += take;
                        } else {
                            const uint64_t step = 0x1000ull - ((gva + done) & 0xFFFull);
                            done += (span_bytes - done < step) ? (span_bytes - done) : step;
                        }
                    }
                    return false;
                };
                {
                    SurfaceQuery sq{};
                    sq.gpu_va = tex_gva;
                    sq.width = width;
                    sq.height = height;
                    sq.depth = depth;
                    sq.tex_type = tex_type;
                    sq.tic_fmt = tic_fmt;
                    sq.want_vk_fmt = want_cs_vk;
                    sq.srgb = cs_srgb;
                    sq.for_storage = (b.type == 3u);
                    sq.skip_vol = true;
                    const SurfaceMatch sm = image_registry_.Find(sq);
                    if (sm.matched && (b.type != 3u || sm.kind == SurfaceKind::Rt)) {
                        if (b.type == 3u && sm.kind == SurfaceKind::Rt && sm.slot < rt_pool_active_) {
                            auto& rts = rt_pool_[sm.slot];
                            const uint32_t bpp = VkFormatTexelBpp(rts.vk_fmt);
                            const uint32_t align_px = (height == 1u && bpp > 0u && bpp <= 256u) ? (256u / bpp) : 16u;
                            const uint32_t w_gob = ((width + align_px - 1u) / align_px) * align_px;
                            if (height == 1u && width >= 1u && width < rts.width && rts.height == 1u &&
                                rts.width <= w_gob &&
                                EnsureRtSlotSize(sm.slot, width, height, rts.vk_fmt, /*allow_pool_evict=*/false)) {
                                rts.last_used_frame = wsi_frames_presented_ + 1ull;
                                rts.last_render_frame = wsi_frames_presented_ + 1ull;
                                rts.ever_rendered = true;
                                RebuildImageRegistry();
                                if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                            }
                            if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                                const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                                const uint32_t min_row = rts.width * VkFormatTexelBpp(rts.vk_fmt);
                                if (lin_pitch >= min_row && min_row > 0u) {
                                    rts.linear_pitch = lin_pitch;
                                }
                            }
                            const uint64_t cur_cs_frame = wsi_frames_presented_ + 1ull;
                            if (cs_img_wr) {
                                rts.cpu_seeded_storage = false;
                                rts.cpu_seed_dirty = false;
                            } else if (cs_img_ro && rts.cpu_seeded_storage && rts.cpu_seed_frame != cur_cs_frame) {
                                const uint64_t check_bytes = (rts.cpu_seed_bytes > 0ull)
                                                                 ? rts.cpu_seed_bytes
                                                                 : rts.PayloadBytes();
                                if (rts.cpu_seed_dirty || guest_range_dirty(tex_gva, check_bytes)) {
                                    uint64_t src_bytes = rts.cpu_seed_bytes;
                                    if (upload_guest_storage_rt(sm.slot, &src_bytes)) {
                                        rts.cpu_seed_bytes = src_bytes;
                                        rts.cpu_seed_frame = cur_cs_frame;
                                        rts.cpu_seed_dirty = false;
                                    }
                                }
                            }
                        }
                        const uint32_t cs_reg_ct = (sm.kind == SurfaceKind::Depth)
                                                       ? tegra::TicSampledCompType(tic[0]) : comp_type;
                        const CachedTexture* reg_tex =
                            (b.type == 2u)
                                ? ResolveRegistryMatchSwizzled(sm, cs_swizzle_bits, tic_fmt, cs_reg_ct,
                                                               wsi_frames_presented_ + 1ull, /*allow_create=*/true,
                                                               b.tex_type == 3u)
                                : ResolveRegistryMatch(sm, wsi_frames_presented_ + 1ull);
                        if (reg_tex != nullptr) {
                            out_tex = reg_tex;
                            if (sm.kind == SurfaceKind::Rt) out_rt_slot = static_cast<int16_t>(sm.slot);
                            else if (sm.kind == SurfaceKind::Vol) out_vol_slot = static_cast<int16_t>(sm.slot);
                            if (b.type == 2u) {
                                s_cs_tic[cs_tslot] = {c.tic_pool_va, cs_tic_key, s_cs_tic_epoch,
                                                      reg_tex, out_rt_slot, out_vol_slot};
                            }
                            matched = true;
                        }
                    }
                }
                if (!matched && b.type == 3u) {
                    uint32_t s = kMaxRtSlots;
                    for (uint32_t cand = 1u; cand < rt_pool_active_; ++cand) {
                        if (rt_pool_[cand].rt_va == 0 && rt_pool_[cand].image == VK_NULL_HANDLE) {
                            s = cand;
                            break;
                        }
                    }
                    if (s == kMaxRtSlots && rt_pool_active_ < kMaxRtSlots - 11u) {
                        s = rt_pool_active_++;
                    }
                    if (s < kMaxRtSlots - 11u &&
                        EnsureRtSlotSize(s, width, height, want_storage_fmt, /*allow_pool_evict=*/false)) {
                        const uint64_t cur_cs_frame = wsi_frames_presented_ + 1ull;
                        rt_pool_[s].rt_va = tex_gva;
                        rt_pool_[s].last_used_frame = cur_cs_frame;
                        rt_pool_[s].last_render_frame = cur_cs_frame;
                        rt_pool_[s].ever_rendered = true;
                        rt_pool_[s].cpu_seeded_storage = false;
                        rt_pool_[s].cpu_seed_dirty = false;
                        rt_pool_[s].cpu_seed_frame = 0;
                        rt_pool_[s].cpu_seed_bytes = 0;
                        if (!cs_block_linear && (cs_hdr_ver == 1u || cs_hdr_ver == 2u)) {
                            const uint32_t lin_pitch = (tic[3] & 0xFFFFu) << 5;
                            const uint32_t min_row = width * VkFormatTexelBpp(want_storage_fmt);
                            if (lin_pitch >= min_row && min_row > 0u) {
                                rt_pool_[s].linear_pitch = lin_pitch;
                            }
                        }
                        bool want_seed = b.is_read;
                        if (!want_seed && fastmem_base != nullptr) {
                            const uint64_t payload_b = rt_pool_[s].PayloadBytes();
                            const uint64_t probe_lim = (payload_b < 4096ull) ? payload_b : 4096ull;
                            uint64_t done = 0ull;
                            while (done < probe_lim) {
                                uint64_t contig = 0ull;
                                const uint64_t cpu = translate_span
                                                         ? translate_span(tex_gva + done, &contig, user)
                                                         : translate_va(tex_gva + done, user);
                                if (!translate_span) contig = 0x1000ull - ((tex_gva + done) & 0xFFFull);
                                if (cpu >= 0x100000ull && cpu < 0x4000000000ull && contig > 0ull) {
                                    const uint32_t take = static_cast<uint32_t>(
                                        (probe_lim - done < contig) ? (probe_lim - done) : contig);
                                    if (AnyNonZeroBytes(fastmem_base + cpu, take)) {
                                        want_seed = true;
                                        break;
                                    }
                                    done += take;
                                } else {
                                    const uint64_t step = 0x1000ull - ((tex_gva + done) & 0xFFFull);
                                    done += (probe_lim - done < step) ? (probe_lim - done) : step;
                                }
                            }
                        }
                        if (want_seed) {
                            uint64_t src_bytes = 0ull;
                            if (upload_guest_storage_rt(s, &src_bytes) && cs_img_ro) {
                                rt_pool_[s].cpu_seeded_storage = true;
                                rt_pool_[s].cpu_seed_frame = cur_cs_frame;
                                rt_pool_[s].cpu_seed_bytes = src_bytes;
                            }
                        }
                        rt_pool_[s].tex.gpu_va = tex_gva;
                        rt_pool_[s].tex_unorm.gpu_va = tex_gva;
                        rt_pool_[s].tex_srgb.gpu_va = tex_gva;
                        rt_pool_[s].tex_e5b9g9r9.gpu_va = tex_gva;
                        rt_pool_[s].tex_r32_uint.gpu_va = tex_gva;
                        out_tex = &rt_pool_[s].tex;
                        out_rt_slot = static_cast<int16_t>(s);
                        BloomInsert(rt_va_bloom_, tex_gva);
                        if (rt_live_count_ < kMaxRtSlots) {
                            rt_live_slots_[rt_live_count_++] = static_cast<uint16_t>(s);
                        }
                        RebuildImageRegistry();
                        if (++s_cs_tic_epoch == 0u) { std::memset(s_cs_tic, 0, sizeof(s_cs_tic)); s_cs_tic_epoch = 1u; }
                        matched = true;
                    }
                }
                if (!matched && b.type == 2u) {
                    const bool srgb = ((tic[4] >> 22) & 1u) != 0;
                    const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
                    const uint32_t min_mip = tic[7] & 0xFu;
                    const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
                    const bool maxwell_gob =
                        (c.is_maxwell_sass || (((tic[2] >> 24) & 1u) != 0u)) && !IsNativeOrderRange(tex_gva, 1u);
                    const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                          ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                          ((srgb ? 1ull : 0ull) << 10) |
                                          ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                          ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                          ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                          ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                          ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                          ((maxwell_gob ? 1ull : 0ull) << 52);
                    const uint32_t hdr_ver = (tic[2] >> 21) & 7u;
                    const bool block_linear = (hdr_ver == 3u || hdr_ver == 4u);
                    const uint32_t bh_gobs = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t bd_gobs = 1u << ((tic[3] >> 6) & 7u);
                    const uint32_t tws = (tic[3] >> 10) & 7u;
                    const uint32_t pitch = (!block_linear && (hdr_ver == 1u || hdr_ver == 2u))
                                               ? ((tic[3] & 0xFFFFu) << 5)
                                               : 0u;
                    const uint32_t max_mip = (tic[3] >> 28) & 0xFu;
                    bool promoted_gpu_bc = false;
                    if (const CachedTexture* bc_tex = TryResolveGpuBakedBcTexture(
                            tex_gva, width, height, tic_fmt, comp_type, srgb, swizzle_bits, tex_type,
                            bh_gobs, tws, max_mip, wsi_frames_presented_ + 1ull, c.before_pass_index)) {
                        out_tex = bc_tex;
                        promoted_gpu_bc = true;
                    }
                    const bool is_sparse_array = (tex_type == 5u && depth >= 2u && depth <= 2048u && block_linear &&
                                                  (width > 4096u || height > 4096u ||
                                                   static_cast<uint64_t>(width) * height * depth > 8ull * 1024 * 1024));
                    bool promoted_gpu_z16 = false;
                    if (!promoted_gpu_bc && tic_fmt == 0x3Au && tex_type == 5u && depth >= 2u && depth <= 256u && block_linear &&
                        width >= 64u && width <= 2048u && height >= 64u && height <= 2048u && translate_span != nullptr) {
                        uint64_t z0_contig = 0;
                        const uint64_t z0_cpu = translate_span(tex_gva, &z0_contig, user);
                        bool z0_zero = true;
                        if (z0_cpu >= 0x100000ull && z0_cpu < 0x4000000000ull && z0_contig >= 256u) {
                            const uint8_t* zp = fastmem_base + z0_cpu;
                            const size_t chk = z0_contig < 4096u ? static_cast<size_t>(z0_contig) : 4096u;
                            for (size_t k = 0; k < chk; ++k) {
                                if (zp[k] != 0u) { z0_zero = false; break; }
                            }
                        }
                        if (z0_zero) {
                            const uint32_t gm = (max_mip + 1u <= 8u) ? (max_mip + 1u) : 8u;
                            uint32_t moffs[8]{};
                            uint64_t cur_off = 0;
                            for (uint32_t m = 0; m < gm; ++m) {
                                moffs[m] = static_cast<uint32_t>(cur_off);
                                const uint32_t mw = (width >> m) > 0u ? (width >> m) : 1u;
                                const uint32_t mh = (height >> m) > 0u ? (height >> m) : 1u;
                                uint32_t mbh = bh_gobs;
                                while (mbh > 1u && mh <= (mbh >> 1) * 8u) mbh >>= 1;
                                const uint64_t gx = (static_cast<uint64_t>(mw) * 2ull + 63ull) / 64ull;
                                const uint64_t by = (static_cast<uint64_t>(mh) + 8ull * mbh - 1ull) / (8ull * mbh);
                                cur_off += gx * by * mbh * 512ull;
                            }
                            const uint64_t aln = 512ull * bh_gobs * (1ull << (tws & 7u));
                            const uint64_t lstride = (cur_off + aln - 1ull) & ~(aln - 1ull);
                            ensure_cb();
                            const int gds = EnsureGpuDepthArraySlot(tex_gva, width, height, depth, gm, lstride, moffs, upload_cb_);
                            if (gds >= 0) {
                                depth_pool_[gds].last_used_frame = wsi_frames_presented_ + 1ull;
                                out_tex = &depth_pool_[gds].tex_array;
                                promoted_gpu_z16 = true;
                            }
                        }
                    }
                    const uint64_t t_tc0 = prof_comp ? TexProfNowNs() : 0ull;
                    if (promoted_gpu_bc || promoted_gpu_z16) {
                    } else if (is_sparse_array && translate_span != nullptr) {
                        if (prof_comp) ++pn_tex_sparse;
                        const CachedTexture* existing = tex_cache_.Find(tex_gva, width, height, vkey);
                        const CachedTexture* up = existing;
                        if (existing == nullptr || tex_cache_.NeedsSparseRefresh(existing)) {
                            ensure_cb();
                            bool staging_full = false;
                            bool retried = false;
                            for (;;) {
                                const auto before = tex_cache_.GetFrameUploadStats().uploads;
                                up = tex_cache_.UploadSparseArrayFromTic(
                                    upload_cb_, tex_gva, fastmem_base, translate_span, user,
                                    width, height, depth, tic_fmt, srgb, block_linear, bh_gobs, swizzle_bits,
                                    comp_type, max_mip, min_mip, tws, res_max_mip, &staging_full, maxwell_gob);
                                if (!staging_full || !cb_open) break;
                                if (retried && tex_cache_.GetFrameUploadStats().uploads == before) {
                                    platform::Log("tex_cache: array layer exceeds staging capacity");
                                    break;
                                }
                                flush_cb();
                                ensure_cb();
                                retried = true;
                            }
                        }
                        const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                        const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                        if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                            tex_cache_.Ensure2dArrayView(eff);
                        }
                        apply_cs_min_lod_clamp(eff);
                        out_tex = eff;
                    } else {
                        const CachedTexture* cached = tex_cache_.Find(tex_gva, width, height, vkey);
                        if (cached != nullptr) {
                            if (cached->track_cpu_dirty) {
                                const uint64_t fcpu = translate_va(tex_gva, user);
                                uint32_t dy0 = 0, dy1 = 0;
                                if (fcpu >= 0x100000ull && fcpu < 0x4000000000ull &&
                                    tex_cache_.CheckDirtyPitchR8(*cached, fastmem_base + fcpu, &dy0, &dy1)) {
                                    ensure_cb();
                                    bool st_full = false;
                                    if (!tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, fastmem_base + fcpu, dy0, dy1, &st_full) &&
                                        st_full && cb_open) {
                                        flush_cb();
                                        ensure_cb();
                                        tex_cache_.UploadDirtyPitchR8(upload_cb_, *cached, fastmem_base + fcpu, dy0, dy1, &st_full);
                                    }
                                }
                            } else {
                                const uint32_t cur_cs_f = static_cast<uint32_t>(wsi_frames_presented_);
                                if (!cached->cpu_dirty_pending && cached->has_content_hash &&
                                    cached->created_frame != cur_cs_f) {
                                    // ResolveComputeDispatches runs BEFORE MarkCpuDirtyEntries for cur_cs_f,
                                    // so warm textures legitimately have last_dirty_check_frame == cur_cs_f - 1.
                                    // Only cold textures skipped by MarkCpuDirtyEntries have +1 < cur_cs_f.
                                    if (cached->last_dirty_check_frame == UINT32_MAX ||
                                        cached->last_dirty_check_frame + 1u < cur_cs_f) {
                                        cached->cpu_dirty_pending = 1u;
                                    } else if (HasDirtyPageTracking() &&
                                               cached->hash_bytes > 0u && cached->hash_bytes <= 32u * 1024u * 1024u) {
                                        uint64_t c_contig = 0ull;
                                        const uint64_t c_cpu = translate_span ? translate_span(tex_gva, &c_contig, user)
                                                                              : translate_va(tex_gva, user);
                                        if (c_cpu >= 0x100000ull && c_cpu < 0x4000000000ull &&
                                            IsDirtyPageRange(c_cpu, (c_contig > 0ull && c_contig < cached->hash_bytes)
                                                                        ? c_contig
                                                                        : static_cast<uint64_t>(cached->hash_bytes))) {
                                            cached->cpu_dirty_pending = 1u;
                                        }
                                    }
                                }
                                if (cached->cpu_dirty_pending) {
                                    if (!tex_cache_.VerifyOrInvalidateCpuDirty(cached, fastmem_base, translate_span, translate_va, user)) {
                                        if (++desc_cache_epoch_ == 0) desc_cache_epoch_ = 1;
                                        cached = nullptr;
                                    } else {
                                        cached->last_dirty_check_frame = cur_cs_f;
                                    }
                                }
                            }
                        }
                        if (cached != nullptr) {
                            const CachedTexture* eff = (cached->view != VK_NULL_HANDLE) ? cached : fallback_tex_;
                            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                                tex_cache_.Ensure2dArrayView(eff);
                            }
                            apply_cs_min_lod_clamp(eff);
                            out_tex = eff;
                            if (b.type == 2u) {
                                s_cs_tic[cs_tslot] = {c.tic_pool_va, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                            }
                        } else {
                        uint64_t tex_contig = 0;
                        const uint64_t tex_cpu = translate_span ? translate_span(tex_gva, &tex_contig, user)
                                                                : translate_va(tex_gva, user);
                        if (tex_cpu >= 0x100000ull && tex_cpu < 0x4000000000ull) {
                            ensure_cb();
                            bool staging_full = false;
                            const CachedTexture* up = tex_cache_.UploadFromTic(
                                upload_cb_, tex_gva, fastmem_base + tex_cpu,
                                width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                {fastmem_base, translate_span, user, capture_reads_});
                            if (up == nullptr && staging_full && cb_open) {
                                flush_cb();
                                ensure_cb();
                                up = tex_cache_.UploadFromTic(
                                    upload_cb_, tex_gva, fastmem_base + tex_cpu,
                                    width, height, tic_fmt, srgb, block_linear, bh_gobs, pitch, swizzle_bits,
                                    &staging_full, depth, bd_gobs, tex_type, comp_type, max_mip, min_mip,
                                    tws, res_max_mip, static_cast<size_t>(tex_contig), maxwell_gob,
                                    {fastmem_base, translate_span, user, capture_reads_});
                            }
                            const CachedTexture* fail_fb = (neutral_chroma_tex_ != nullptr) ? neutral_chroma_tex_ : fallback_tex_;
                            const CachedTexture* eff = (up != nullptr && up->view != VK_NULL_HANDLE) ? up : fail_fb;
                            if (b.tex_type == 3u && eff && eff->view_is_2d && eff->view_2d_array == VK_NULL_HANDLE) {
                                tex_cache_.Ensure2dArrayView(eff);
                            }
                            out_tex = eff;
                            if (b.type == 2u && up != nullptr && up->view != VK_NULL_HANDLE) {
                                s_cs_tic[cs_tslot] = {c.tic_pool_va, cs_tic_key, s_cs_tic_epoch, eff, -1, -1};
                            }
                        }
                        }
                    }
                    if (prof_comp) { pc_tex_cache += TexProfNowNs() - t_tc0; ++pn_tex_cache; }
                }
                } // end for (ai)
            }
        }
    }
    const uint64_t t_post0 = prof_comp ? TexProfNowNs() : 0ull;
    // Patch earlier compute dispatches if a later compute binding grew or absorbed a GPU-written SSBO.
    if (!ssbo_relocs_.empty()) {
        for (auto& c : computes) {
            for (size_t bi = 0; bi < kMaxShaderBindings; ++bi) {
                uint64_t va = c.bound_ssbo_va[bi];
                if (va == 0ull) continue;
                uint32_t sz = c.bound_ssbo_sz[bi];
                for (const auto& rl : ssbo_relocs_) {
                    if (va >= rl.old_hva && va < rl.old_hva + rl.old_sz) {
                        const uint64_t rel = va - rl.old_hva;
                        va = rl.new_hva + rel;
                        const uint32_t max_avail = (rel < rl.new_sz) ? static_cast<uint32_t>(rl.new_sz - rel) : 0u;
                        if (max_avail > sz) sz = max_avail;
                    }
                }
                c.bound_ssbo_va[bi] = va;
                c.bound_ssbo_sz[bi] = sz;
            }
        }
        ssbo_relocs_.clear();
    }
    // On host GPUs without hardware cooperative matrix cores (e.g. RDNA2), detect pure multi-layer
    // HMMA image-enhancement/upscale compute chains (2D RT -> internal HMMA tensor SSBOs -> 2D RT)
    // with zero external side effects and replace the slow software-shuffled HMMA chain with a
    // direct hardware GPU linear blit so video super-resolution runs at locked 60 FPS.
    if (ctx_ != nullptr && !ctx_->has_cooperative_hmma_16x8x16 && !ctx_->has_cooperative_hmma_16x16x16 &&
        computes.size() >= 2u) {
        size_t ci = 0;
        while (ci < computes.size()) {
            const auto* cp0 = computes[ci].pipeline_id ? pipe_cache_.FindById(computes[ci].pipeline_id) : nullptr;
            if (cp0 == nullptr || !cp0->uses_hmma) {
                ++ci;
                continue;
            }
            const uint32_t bp = computes[ci].before_pass_index;
            size_t end = ci;
            while (end + 1u < computes.size() && computes[end + 1u].before_pass_index == bp) {
                const auto* cpn = computes[end + 1u].pipeline_id
                                      ? pipe_cache_.FindById(computes[end + 1u].pipeline_id)
                                      : nullptr;
                if (cpn == nullptr || !cpn->uses_hmma) break;
                ++end;
            }
            if (end >= ci + 1u) {
                int16_t src_rt = -1;
                int16_t dst_rt = -1;
                const auto* cpe = pipe_cache_.FindById(computes[end].pipeline_id);
                for (size_t bi = 0; bi < cp0->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                    const int16_t rs = computes[ci].bound_rt_slot[bi];
                    if (cp0->bindings[bi].type == 2u && rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_ &&
                        rt_pool_[rs].image != VK_NULL_HANDLE &&
                        rt_pool_[rs].width >= 640u && rt_pool_[rs].height >= 360u &&
                        !tegra::IsIntegerVkFormat(rt_pool_[rs].vk_fmt)) {
                        src_rt = rs;
                        break;
                    }
                }
                bool end_writes_ssbo = false;
                if (cpe != nullptr) {
                    for (size_t bi = 0; bi < cpe->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                        if (cpe->bindings[bi].type == 1u && cpe->bindings[bi].is_written) {
                            end_writes_ssbo = true;
                            break;
                        }
                        const int16_t rs = computes[end].bound_rt_slot[bi];
                        if (cpe->bindings[bi].type == 3u && rs >= 0 && static_cast<uint32_t>(rs) < rt_pool_active_ &&
                            rt_pool_[rs].image != VK_NULL_HANDLE &&
                            !tegra::IsIntegerVkFormat(rt_pool_[rs].vk_fmt)) {
                            dst_rt = rs;
                        }
                    }
                }
                if (src_rt >= 0 && dst_rt >= 0 && src_rt != dst_rt && !end_writes_ssbo &&
                    rt_pool_[dst_rt].width >= rt_pool_[src_rt].width &&
                    rt_pool_[dst_rt].height >= rt_pool_[src_rt].height &&
                    rt_pool_[dst_rt].width <= rt_pool_[src_rt].width * 4u &&
                    rt_pool_[dst_rt].height <= rt_pool_[src_rt].height * 4u) {
                    bool safe = true;
                    uint64_t chain_wr_ssbos[64]{};
                    uint32_t chain_wr_cnt = 0;
                    for (size_t k = ci; k <= end && safe; ++k) {
                        const auto* cpk = pipe_cache_.FindById(computes[k].pipeline_id);
                        if (cpk == nullptr) { safe = false; break; }
                        for (size_t bi = 0; bi < cpk->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                            const auto& b = cpk->bindings[bi];
                            if (b.type == 3u && computes[k].bound_vol_slot[bi] >= 0) {
                                safe = false;
                                break;
                            }
                            if (b.type == 1u && b.is_written && computes[k].bound_ssbo_va[bi] != 0) {
                                const uint64_t hva = computes[k].bound_ssbo_va[bi];
                                bool dup = false;
                                for (uint32_t j = 0; j < chain_wr_cnt; ++j) {
                                    if (chain_wr_ssbos[j] == hva) { dup = true; break; }
                                }
                                if (!dup) {
                                    if (chain_wr_cnt < 64u) chain_wr_ssbos[chain_wr_cnt++] = hva;
                                    else { safe = false; break; }
                                }
                            }
                        }
                    }
                    // Verify no compute dispatch outside [ci..end] references any SSBO written by the chain.
                    for (size_t o = 0; o < computes.size() && safe; ++o) {
                        if (o >= ci && o <= end) continue;
                        const auto* cpo = computes[o].pipeline_id ? pipe_cache_.FindById(computes[o].pipeline_id) : nullptr;
                        if (cpo == nullptr) continue;
                        for (size_t bi = 0; bi < cpo->bindings.size() && bi < kMaxShaderBindings; ++bi) {
                            if (cpo->bindings[bi].type != 1u || computes[o].bound_ssbo_va[bi] == 0) continue;
                            const uint64_t hva = computes[o].bound_ssbo_va[bi];
                            for (uint32_t j = 0; j < chain_wr_cnt; ++j) {
                                if (chain_wr_ssbos[j] == hva) { safe = false; break; }
                            }
                        }
                    }
                    if (safe) {
                        for (size_t k = ci; k < end; ++k) {
                            computes[k].hmma_chain_skip = true;
                        }
                        computes[end].hmma_blit_src_rt = src_rt;
                        computes[end].hmma_blit_dst_rt = dst_rt;
                        static bool s_logged_hmma_blit = false;
                        if (!s_logged_hmma_blit) {
                            s_logged_hmma_blit = true;
                            platform::Log("gpu_rec: HMMA image-enhance chain [%zu..%zu] (%zu passes, %ux%u -> %ux%u) -> GPU linear blit",
                                          ci, end, end - ci + 1u,
                                          rt_pool_[src_rt].width, rt_pool_[src_rt].height,
                                          rt_pool_[dst_rt].width, rt_pool_[dst_rt].height);
                        }
                    }
                }
            }
            ci = end + 1u;
        }
    }
    // Alias any compute UBO (e.g. SH light probe solver cb4 = 0x12f2272000!) whose guest VA overlaps
    // a GPU-written SSBO directly to ssbo_pool_ using the pre-sorted gpu_written_ranges_ cache.
    RefreshGpuWrittenRanges();
    if (!gpu_written_ranges_.empty()) {
        const uint64_t min_g = gpu_written_min_g_;
        const uint64_t max_e = gpu_written_max_e_;
        for (auto& c : computes) {
            for (uint32_t sl = 0; sl < 8u; ++sl) {
                const uint64_t cg = c.guest_cbuf_va[sl];
                if (cg < min_g || cg >= max_e) continue;
                if (const auto* r = FindCoveringGpuWrittenRange(cg, 1u)) {
                    if (!r->xfb_only) {
                        const uint64_t off = cg - r->gva;
                        const uint64_t ubo_align =
                            (ctx_ && ctx_->props.limits.minUniformBufferOffsetAlignment > 0u)
                                ? static_cast<uint64_t>(ctx_->props.limits.minUniformBufferOffsetAlignment)
                                : 256ull;
                        if (((r->hva + off) & (ubo_align - 1ull)) == 0ull) {
                            const uint32_t avail = static_cast<uint32_t>(r->end - cg);
                            c.cbuf_gpu_va[sl] = r->hva + off;
                            if (c.cbuf_size[sl] == 0u || c.cbuf_size[sl] > avail) {
                                c.cbuf_size[sl] = avail;
                            }
                        }
                    }
                }
            }
        }
    }
    if (prof_comp) {
        pc_post = TexProfNowNs() - t_post0;
        platform::Log("PROF_LIVE_COMP: n=%zu pipe=%.2f ssbo_hit=%.2f(%u) ssbo_probe=%.2f(%u) ssbo_res=%.2f(%u) tex_cache=%.2f(%u,sp=%u) post=%.2f",
                      computes.size(), pc_pipe/1e6, pc_ssbo_hit/1e6, pn_ssbo_hit, pc_ssbo_probe/1e6, pn_ssbo_probe,
                      pc_ssbo_res/1e6, pn_ssbo_res, pc_tex_cache/1e6, pn_tex_cache, pn_tex_sparse, pc_post/1e6);
    }
    if (io_cb_open == nullptr) {
        flush_cb();
    }
}

} // namespace mariachii::gpu
