#include "kernel/frame_timeline.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/constant_plan.h"
#include "platform/ps5/log.h"

#ifndef MARIACHII_HOST_BUILD
#include <ps5platform/kernel.h>
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#endif
#include <cstring>
#include <immintrin.h>

namespace mariachii::gpu {

void ParallelRecorder::WakeWorkers() {
    // An excluded worker can wake after the next job is set up. Taking the count from the epoch it saw
    // keeps it out of that job, which it would otherwise run twice and complete early.
    const uint64_t job = (job_epoch_.load(std::memory_order_relaxed) >> kJobCountBits) + 1u;
    job_epoch_.store((job << kJobCountBits) | active_workers_.load(std::memory_order_relaxed),
                     std::memory_order_seq_cst);
    if (workers_sleeping_.load(std::memory_order_seq_cst) > 0) {
        pthread_mutex_lock(&worker_mtx_);
        pthread_cond_broadcast(&worker_cv_);
        pthread_mutex_unlock(&worker_mtx_);
    }
}

void ParallelRecorder::RecordPassDraws(VkCommandBuffer cb, const PassBatch& pass,
                                       const DrawPacket* draws, const DrawResources* draw_res,
                                       uint32_t draw_count, bool is_secondary, Worker* worker,
                                       uint32_t global_first_draw,
                                       const ChunkOccSubSpan* occ_subspans,
                                       uint32_t occ_subspan_cnt) {
    (void)is_secondary;
    const size_t desc_half_cap = desc_buf_.Capacity() / kFramesInFlight;
    const size_t desc_slot_off = static_cast<size_t>(cur_slot_) * desc_half_cap;
    VkDescriptorBufferBindingInfoEXT dbbi{};
    dbbi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_BUFFER_BINDING_INFO_EXT;
    dbbi.address = desc_buf_.GpuBase() + desc_slot_off;
    dbbi.usage = VK_BUFFER_USAGE_RESOURCE_DESCRIPTOR_BUFFER_BIT_EXT |
                 VK_BUFFER_USAGE_SAMPLER_DESCRIPTOR_BUFFER_BIT_EXT;
    ctx_->CmdBindDescriptorBuffersEXT(cb, 1, &dbbi);
    VkPipeline bound_pipe = VK_NULL_HANDLE;
    uint32_t bound_desc_off = UINT32_MAX;
    VkPipelineLayout bound_desc_layout = VK_NULL_HANDLE;
    uint32_t last_ds_pipe = 0u;
    uint32_t last_ds_draw_idx = UINT32_MAX;
    uint32_t last_ds_off = UINT32_MAX;
    const uint32_t dset_epoch = worker_desc_epoch_;

    const bool blit_wsi_vp = BlitsPresent();
    const bool scale_direct_swap = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.width > kRtWidth);
    const uint32_t vp_w = scale_direct_swap ? kRtWidth : pass.width;
    const uint32_t vp_h = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.height > kRtHeight) ? kRtHeight : pass.height;
    const float swap_sx = scale_direct_swap ? (static_cast<float>(kRtWidth) / static_cast<float>(pass.width)) : 1.0f;
    const float swap_sy = (!blit_wsi_vp && pass.rt_va == swapchain_rt_va_ && pass.height > kRtHeight)
                              ? (static_cast<float>(kRtHeight) / static_cast<float>(pass.height)) : 1.0f;
    VkViewport cur_vp{0.0f, static_cast<float>(vp_h),
                      static_cast<float>(vp_w), -static_cast<float>(vp_h), 0.0f, 1.0f};
    VkRect2D cur_sc{{0, 0}, {vp_w, vp_h}};
    bool cur_sc_is_full = true;
    bool vp_set = false;
    bool sc_set = false;
    if (draw_res == nullptr) {
        ctx_->CmdSetViewport(cb, 0, 1, &cur_vp);
        ctx_->CmdSetScissor(cb, 0, 1, &cur_sc);
        vp_set = true;
        sc_set = true;
    }
    float cur_bc[4]{0.0f, 0.0f, 0.0f, 0.0f};
    if (ctx_->CmdSetBlendConstants != nullptr) {
        ctx_->CmdSetBlendConstants(cb, cur_bc);
    }
    float cur_db[3]{0.0f, 0.0f, 0.0f};
    if (ctx_->CmdSetDepthBias != nullptr) {
        ctx_->CmdSetDepthBias(cb, 0.0f, 0.0f, 0.0f);
    }
    uint8_t cur_s_fcmp = 0xFFu, cur_s_bcmp = 0xFFu;
    uint8_t cur_s_fwr = 0xFFu, cur_s_bwr = 0xFFu;
    uint8_t cur_s_fref = 0u, cur_s_bref = 0u;
    if (ctx_->CmdSetStencilCompareMask != nullptr) {
        ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
    }
    if (ctx_->CmdSetStencilWriteMask != nullptr) {
        ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0xFFu);
    }
    if (ctx_->CmdSetStencilReference != nullptr) {
        ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_AND_BACK, 0u);
    }
    const bool dyn13 = ctx_->has_vk13_dyn_state;
    const bool dyn_vi = ctx_->has_vertex_input_dynamic_state;
    const bool pass_is_depth_only = (!pass.HasAnyColorRt() && pass.zeta_va != 0);
    const uint32_t pass_att_cnt = pass_is_depth_only ? 0u : ((pass.rt_count >= 1u && pass.rt_count <= 8u) ? pass.rt_count : 1u);
    uint8_t pass_int_rt_mask = 0u;
    if (draw_res != nullptr && pass_att_cnt > 0u) {
        for (uint32_t r = 0; r < pass_att_cnt; ++r) {
            const uint64_t rva = (r == 0 && pass.rt_vas[0] == 0) ? pass.rt_va : pass.rt_vas[r];
            const VkFormat rfmt = (rva == 0ull) ? VK_FORMAT_UNDEFINED : ResolvePassRtFormat(pass, r, rva == swapchain_rt_va_);
            if (tegra::IsIntegerVkFormat(rfmt)) pass_int_rt_mask |= static_cast<uint8_t>(1u << r);
        }
    }
    const bool eds3_blend = (ctx_->has_eds3_blend && pass_att_cnt > 0u);
    const bool eds3_cmask = (ctx_->has_eds3_color_write_mask && pass_att_cnt > 0u);
    const bool eds3_dclamp = ctx_->has_eds3_depth_clamp_enable;
    const bool eds3_a2c = ctx_->has_eds3_alpha_to_coverage;
    const bool eds3_pmode = ctx_->has_eds3_polygon_mode;
    const bool eds3_logic = ctx_->has_eds3_logic_op_enable;
    bool eds3_pass_inited = false;
    bool cur_eds3_blend_valid = false;
    uint32_t cur_eds3_rt_blend[8]{};
    bool cur_eds3_cmask_valid = false;
    uint32_t cur_eds3_eff_cmask = 0u;
    int cur_eds3_dclamp = -1;
    int cur_eds3_a2c = -1;
    uint32_t cur_dyn_df = UINT32_MAX;
    uint32_t cur_dyn_st = UINT32_MAX;
    uint32_t cur_dyn_topo = UINT32_MAX;
    uint32_t cur_vi_regs[kMaxVtxAttribs]{};
    uint32_t cur_vi_stride[kMaxVbStreams]{};
    uint32_t cur_vi_div[kMaxVbStreams]{};
    uint16_t cur_vi_inst = 0xFFFFu;
    uint16_t cur_vi_en = 0xFFFFu;
    uint32_t cur_vi_gen = 0u;
    uint32_t cur_dyn_state_gen = 0u;
    const DrawRenderState* cur_state_ptr = nullptr;
    bool cur_vi_valid = false;
    const bool has_rejected = (dbg_state_ != nullptr && dbg_state_->HasRejectedShaders());
    if (dyn13 && draw_res == nullptr) {
        ctx_->CmdSetCullMode(cb, VK_CULL_MODE_NONE);
        ctx_->CmdSetFrontFace(cb, VK_FRONT_FACE_COUNTER_CLOCKWISE);
        ctx_->CmdSetDepthTestEnable(cb, VK_FALSE);
        ctx_->CmdSetDepthWriteEnable(cb, VK_FALSE);
        ctx_->CmdSetDepthCompareOp(cb, VK_COMPARE_OP_ALWAYS);
        ctx_->CmdSetDepthBiasEnable(cb, VK_FALSE);
        ctx_->CmdSetStencilTestEnable(cb, VK_FALSE);
        ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                              VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
        ctx_->CmdSetPrimitiveTopology(cb, VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST);
        ctx_->CmdSetPrimitiveRestartEnable(cb, VK_FALSE);
        cur_dyn_df = 0x00000070u; // cull=0, ff=CCW, dt=0, dw=0, cmp=ALWAYS(7), bias=0
        cur_dyn_st = 0u;
        cur_dyn_topo = 4u;
    }

    uint8_t* desc_cpu = desc_buf_.MappedBase() + desc_slot_off;
    const uint32_t buf_idx = 0;
    const size_t ubo_dsz = ctx_->desc_buf_props.uniformBufferDescriptorSize;
    const size_t ssbo_dsz = ctx_->desc_buf_props.storageBufferDescriptorSize;
    const size_t cis_dsz = ctx_->desc_buf_props.combinedImageSamplerDescriptorSize;
    const bool use_buf_cache = (worker != nullptr && ubo_dsz <= 32u && ssbo_dsz <= 32u);
    const bool use_cis_cache = (worker != nullptr && cis_dsz <= 96u);
    const uint32_t cis_epoch = (desc_cache_epoch_ ^ (tex_cache_.ViewDestroyEpoch() * 2654435761u)) | 1u;
    const VkSampler def_sampler = tex_cache_.DefaultSampler();

    uint32_t prev_pipe_id = 0;
    const shader::CompiledPipeline* prev_cp = nullptr;
    uint64_t bound_vb_off[kMaxVbStreams]{};
    uint16_t bound_vb_ssbo_mask = 0u;
    uint32_t bound_vb_cnt = 0;
    uint64_t bound_ib_off = UINT64_MAX;
    VkBuffer bound_ib_buf = VK_NULL_HANDLE;
    VkIndexType bound_ib_type = VK_INDEX_TYPE_MAX_ENUM;
    const VkBuffer vtx_handle = vtx_ring_.Handle();
    const VkBuffer ssbo_handle = ssbo_pool_.Handle();
    const VkBuffer vbs_const[kMaxVbStreams]{
        vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle,
        vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle, vtx_handle};
    if (ctx_->CmdBindVertexBuffers != nullptr && vtx_handle != VK_NULL_HANDLE) {
        const VkDeviceSize zero_offs[kMaxVbStreams]{};
        ctx_->CmdBindVertexBuffers(cb, 0, kMaxVbStreams, vbs_const, zero_offs);
        bound_vb_cnt = kMaxVbStreams;
    }

    const bool use_occ = (occ_subspans != nullptr && occ_subspan_cnt > 0u &&
                          occ_query_pool_ != VK_NULL_HANDLE &&
                          ctx_->CmdBeginQuery != nullptr && ctx_->CmdEndQuery != nullptr);
    uint32_t occ_i = 0u;
    bool occ_open = false;
    auto mark_occ_skip = [&]() {
        if (__builtin_expect(occ_open, 0)) {
            const uint32_t qs = occ_subspans[occ_i].qslot;
            if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(2u, std::memory_order_relaxed);
        }
    };
    for (uint32_t i = 0; i < draw_count; ++i) {
        if (__builtin_expect(use_occ, 0)) {
            const uint32_t gdi = global_first_draw + i;
            if (occ_open && gdi >= occ_subspans[occ_i].end_draw) {
                const uint32_t qs = occ_subspans[occ_i].qslot;
                ctx_->CmdEndQuery(cb, occ_query_pool_, qs);
                if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(1u, std::memory_order_release);
                occ_open = false;
                ++occ_i;
            }
            while (occ_i < occ_subspan_cnt && gdi >= occ_subspans[occ_i].end_draw) ++occ_i;
            if (!occ_open && occ_i < occ_subspan_cnt && gdi >= occ_subspans[occ_i].start_draw) {
                const VkQueryControlFlags qflags = ctx_->has_occlusion_query_precise
                                                       ? static_cast<VkQueryControlFlags>(VK_QUERY_CONTROL_PRECISE_BIT) : 0u;
                ctx_->CmdBeginQuery(cb, occ_query_pool_, occ_subspans[occ_i].qslot, qflags);
                occ_open = true;
            }
        }
        const DrawPacket& d = draws[i];
        if (__builtin_expect(has_rejected, 0) && dbg_state_->IsShaderRejected(d.vs_gpu_va, d.fs_gpu_va)) { mark_occ_skip(); continue; }
        const DrawResources* dr = (draw_res != nullptr) ? &draw_res[i] : nullptr;
        VkPipeline want_pipe = pipeline_;
        VkPipelineLayout want_layout = pipe_layout_;
        const shader::CompiledPipeline* cp = nullptr;
        if (d.pipeline_id > 0) {
            if (d.pipeline_id == prev_pipe_id) {
                cp = prev_cp;
            } else {
                cp = pipe_cache_.FindById(d.pipeline_id);
                prev_pipe_id = d.pipeline_id;
                prev_cp = cp;
            }
            if (cp != nullptr) {
                if (cp->ptr_list_fill.valid || cp->is_compute || cp->pipeline == VK_NULL_HANDLE) {
                    if (cp->is_compute) {
                        platform::Log("gpu_rec: WARN skipped compute pipeline id=%u in graphics draw", d.pipeline_id);
                    } else if (cp->pipeline == VK_NULL_HANDLE && !cp->ptr_list_fill.valid) {
                        shader::RecordAsyncDeferredDraw();
                    }
                    mark_occ_skip();
                    continue;
                }
                want_pipe = cp->pipeline;
                want_layout = cp->layout;
            }
        } else if (d.vs_gpu_va != 0 || d.fs_gpu_va != 0) {
            // Skip Switch 2 draws whose shader failed to compile instead of drawing a fallback test triangle.
            mark_occ_skip();
            continue;
        }
        const uint32_t global_di = (global_first_draw != 0 ? global_first_draw : pass.first_draw) + i;
        const bool use_packed_desc = !draw_desc_off_.empty();
        const uint32_t d_desc_off = use_packed_desc
                                        ? ((global_di < draw_desc_off_.size()) ? draw_desc_off_[global_di] : UINT32_MAX)
                                        : d.descriptor_offset;
        const size_t d_need_sz = (cp != nullptr) ? cp->desc_set_size : desc_set_size_;
        if (d_desc_off == UINT32_MAX || static_cast<size_t>(d_desc_off) + d_need_sz > desc_half_cap) {
            desc_skip_draws_.fetch_add(1, std::memory_order_relaxed);
            mark_occ_skip();
            continue;
        }
        if (!use_packed_desc && cp != nullptr && cp->desc_set_size > desc_stride_) {
            mark_occ_skip();
            continue;
        }
        if (!use_packed_desc && !desc_buf_.EnsureRangeCommitted(desc_slot_off + d_desc_off, d_need_sz)) {
            desc_skip_draws_.fetch_add(1, std::memory_order_relaxed);
            mark_occ_skip();
            continue;
        }
        if (dr != nullptr) {
            const DrawRenderState& st = dr->State();
            const bool state_changed = (dr->state == nullptr || dr->state != cur_state_ptr);
            if (__builtin_expect(state_changed, 0)) {
                if (!vp_set || !sc_set || st.dyn_state_gen == 0u || st.dyn_state_gen != cur_dyn_state_gen) {
                    cur_dyn_state_gen = st.dyn_state_gen;
                    if (st.has_viewport) {
                        VkViewport want_vp{st.vp_x * swap_sx, st.vp_y * swap_sy,
                                           st.vp_w * swap_sx, st.vp_h * swap_sy,
                                           st.vp_min_z, st.vp_max_z};
                        if (!vp_set || std::memcmp(&want_vp, &cur_vp, sizeof(VkViewport)) != 0) {
                            ctx_->CmdSetViewport(cb, 0, 1, &want_vp);
                            cur_vp = want_vp;
                            vp_set = true;
                        }
                    } else if (!vp_set) {
                        ctx_->CmdSetViewport(cb, 0, 1, &cur_vp);
                        vp_set = true;
                    }
                    if (st.has_scissor) {
                        VkRect2D want_sc{
                            {static_cast<int32_t>(st.sc_x * swap_sx), static_cast<int32_t>(st.sc_y * swap_sy)},
                            {static_cast<uint32_t>(st.sc_w * swap_sx + 0.5f), static_cast<uint32_t>(st.sc_h * swap_sy + 0.5f)}};
                        if (want_sc.offset.x < 0) want_sc.offset.x = 0;
                        if (want_sc.offset.y < 0) want_sc.offset.y = 0;
                        if (!sc_set || want_sc.offset.x != cur_sc.offset.x || want_sc.offset.y != cur_sc.offset.y ||
                            want_sc.extent.width != cur_sc.extent.width || want_sc.extent.height != cur_sc.extent.height) {
                            ctx_->CmdSetScissor(cb, 0, 1, &want_sc);
                            cur_sc = want_sc;
                            cur_sc_is_full = (want_sc.offset.x == 0 && want_sc.offset.y == 0 &&
                                              want_sc.extent.width == vp_w && want_sc.extent.height == vp_h);
                            sc_set = true;
                        }
                    } else if (!sc_set || !cur_sc_is_full) {
                        VkRect2D full_sc{{0, 0}, {vp_w, vp_h}};
                        ctx_->CmdSetScissor(cb, 0, 1, &full_sc);
                        cur_sc = full_sc;
                        cur_sc_is_full = true;
                        sc_set = true;
                    }
                    if (ctx_->CmdSetBlendConstants != nullptr &&
                        (st.blend_const[0] != cur_bc[0] || st.blend_const[1] != cur_bc[1] ||
                         st.blend_const[2] != cur_bc[2] || st.blend_const[3] != cur_bc[3])) {
                        ctx_->CmdSetBlendConstants(cb, st.blend_const);
                        cur_bc[0] = st.blend_const[0];
                        cur_bc[1] = st.blend_const[1];
                        cur_bc[2] = st.blend_const[2];
                        cur_bc[3] = st.blend_const[3];
                    }
                    if (ctx_->CmdSetDepthBias != nullptr &&
                        (st.depth_bias_const != cur_db[0] || st.depth_bias_clamp != cur_db[1] ||
                         st.depth_bias_slope != cur_db[2])) {
                        ctx_->CmdSetDepthBias(cb, st.depth_bias_const, st.depth_bias_clamp, st.depth_bias_slope);
                        cur_db[0] = st.depth_bias_const;
                        cur_db[1] = st.depth_bias_clamp;
                        cur_db[2] = st.depth_bias_slope;
                    }
                }
                if ((st.stencil_state & 1u) != 0u) {
                    if (ctx_->CmdSetStencilCompareMask != nullptr) {
                        if (st.stencil_front_cmp_mask != cur_s_fcmp) {
                            ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_cmp_mask);
                            cur_s_fcmp = st.stencil_front_cmp_mask;
                        }
                        if (st.stencil_back_cmp_mask != cur_s_bcmp) {
                            ctx_->CmdSetStencilCompareMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_cmp_mask);
                            cur_s_bcmp = st.stencil_back_cmp_mask;
                        }
                    }
                    if (ctx_->CmdSetStencilWriteMask != nullptr) {
                        if (st.stencil_front_write_mask != cur_s_fwr) {
                            ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_write_mask);
                            cur_s_fwr = st.stencil_front_write_mask;
                        }
                        if (st.stencil_back_write_mask != cur_s_bwr) {
                            ctx_->CmdSetStencilWriteMask(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_write_mask);
                            cur_s_bwr = st.stencil_back_write_mask;
                        }
                    }
                    if (ctx_->CmdSetStencilReference != nullptr) {
                        if (st.stencil_front_ref != cur_s_fref) {
                            ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_FRONT_BIT, st.stencil_front_ref);
                            cur_s_fref = st.stencil_front_ref;
                        }
                        if (st.stencil_back_ref != cur_s_bref) {
                            ctx_->CmdSetStencilReference(cb, VK_STENCIL_FACE_BACK_BIT, st.stencil_back_ref);
                            cur_s_bref = st.stencil_back_ref;
                        }
                    }
                }
                if (dyn13) {
                    const uint32_t want_st = st.stencil_state & 0x01FFFFFFu;
                    if (want_st != cur_dyn_st) {
                        const bool first_st = (cur_dyn_st == UINT32_MAX);
                        if (first_st || ((want_st ^ cur_dyn_st) & 1u)) {
                            ctx_->CmdSetStencilTestEnable(cb, (want_st & 1u) ? VK_TRUE : VK_FALSE);
                        }
                        if ((want_st & 1u) != 0u) {
                            const uint32_t f = (want_st >> 1) & 0xFFFu;
                            const uint32_t b = (want_st >> 13) & 0xFFFu;
                            const uint32_t pf = (cur_dyn_st >> 1) & 0xFFFu;
                            const uint32_t pb = (cur_dyn_st >> 13) & 0xFFFu;
                            if (first_st || !(cur_dyn_st & 1u) || f != pf) {
                                ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_BIT,
                                                      static_cast<VkStencilOp>(f & 7u),
                                                      static_cast<VkStencilOp>((f >> 6) & 7u),
                                                      static_cast<VkStencilOp>((f >> 3) & 7u),
                                                      static_cast<VkCompareOp>((f >> 9) & 7u));
                            }
                            if (first_st || !(cur_dyn_st & 1u) || b != pb) {
                                ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_BACK_BIT,
                                                      static_cast<VkStencilOp>(b & 7u),
                                                      static_cast<VkStencilOp>((b >> 6) & 7u),
                                                      static_cast<VkStencilOp>((b >> 3) & 7u),
                                                      static_cast<VkCompareOp>((b >> 9) & 7u));
                            }
                        } else if (first_st) {
                            ctx_->CmdSetStencilOp(cb, VK_STENCIL_FACE_FRONT_AND_BACK,
                                                  VK_STENCIL_OP_KEEP, VK_STENCIL_OP_KEEP,
                                                  VK_STENCIL_OP_KEEP, VK_COMPARE_OP_ALWAYS);
                        }
                        cur_dyn_st = want_st;
                    }
                }
                if (dyn_vi && cp != nullptr) {
                    if (cp->is_mesh_emul) {
                        cur_vi_valid = false;
                        cur_vi_gen = 0u;
                    } else if (!(cur_vi_valid && st.vi_gen != 0u && st.vi_gen == cur_vi_gen) &&
                               (!cur_vi_valid || st.vb_instanced_mask != cur_vi_inst ||
                                st.vb_enabled_mask != cur_vi_en ||
                                std::memcmp(st.vtx_attrib_regs, cur_vi_regs, sizeof(cur_vi_regs)) != 0 ||
                                std::memcmp(st.vb_stride, cur_vi_stride, sizeof(cur_vi_stride)) != 0 ||
                                std::memcmp(st.vb_divisor, cur_vi_div, sizeof(cur_vi_div)) != 0)) {
                        VkVertexInputBindingDescription2EXT v_bindings[kMaxVbStreams];
                        VkVertexInputAttributeDescription2EXT v_attribs[kMaxVtxAttribs];
                        uint32_t bind_cnt = 0;
                        uint32_t attr_cnt = 0;
                        uint32_t used_streams = 0;
                        const uint16_t en_mask = st.vb_enabled_mask;
                        for (uint32_t a = 0; a < kMaxVtxAttribs; ++a) {
                            const uint32_t reg = st.vtx_attrib_regs[a];
                            if (reg == 0u || ((reg >> 6) & 1u) != 0u) continue;
                            const uint32_t buf = reg & 0x1Fu;
                            if (buf >= kMaxVbStreams || (en_mask & (1u << buf)) == 0u) continue;
                            const VkFormat fmt = tegra::DecodeMaxwellVertexFormat((reg >> 21) & 0x3Fu, (reg >> 27) & 7u);
                            if (fmt == VK_FORMAT_UNDEFINED) continue;
                            auto& ad = v_attribs[attr_cnt++];
                            ad.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_ATTRIBUTE_DESCRIPTION_2_EXT;
                            ad.pNext = nullptr;
                            ad.location = a;
                            ad.binding = buf;
                            ad.format = fmt;
                            ad.offset = (reg >> 7) & 0x3FFFu;
                            used_streams |= (1u << buf);
                        }
                        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
                            if ((used_streams & (1u << s)) != 0u) {
                                auto& bd = v_bindings[bind_cnt++];
                                bd.sType = VK_STRUCTURE_TYPE_VERTEX_INPUT_BINDING_DESCRIPTION_2_EXT;
                                bd.pNext = nullptr;
                                bd.binding = s;
                                const bool inst = ((st.vb_instanced_mask & (1u << s)) != 0u);
                                uint32_t eff_stride = st.vb_stride[s];
                                uint32_t eff_div = inst ? st.vb_divisor[s] : 1u;
                                if (inst && eff_div == 0u) {
                                    if (!ctx_->has_vertex_attribute_zero_divisor) {
                                        eff_stride = 0u;
                                        eff_div = 1u;
                                    }
                                } else if (inst && eff_div > 1u && !ctx_->has_vertex_attribute_divisor) {
                                    eff_div = 1u;
                                }
                                bd.stride = eff_stride;
                                bd.inputRate = inst ? VK_VERTEX_INPUT_RATE_INSTANCE : VK_VERTEX_INPUT_RATE_VERTEX;
                                bd.divisor = eff_div;
                            }
                        }
                        ctx_->CmdSetVertexInputEXT(cb, bind_cnt, bind_cnt > 0u ? v_bindings : nullptr,
                                                   attr_cnt, attr_cnt > 0u ? v_attribs : nullptr);
                        std::memcpy(cur_vi_regs, st.vtx_attrib_regs, sizeof(cur_vi_regs));
                        std::memcpy(cur_vi_stride, st.vb_stride, sizeof(cur_vi_stride));
                        std::memcpy(cur_vi_div, st.vb_divisor, sizeof(cur_vi_div));
                        cur_vi_inst = st.vb_instanced_mask;
                        cur_vi_en = st.vb_enabled_mask;
                        cur_vi_gen = st.vi_gen;
                        cur_vi_valid = true;
                    }
                }
                cur_state_ptr = (cp != nullptr && cp->is_mesh_emul) ? nullptr : dr->state;
            } else if (__builtin_expect(dyn_vi && cp != nullptr && cp->is_mesh_emul, 0)) {
                cur_vi_valid = false;
                cur_vi_gen = 0u;
                cur_state_ptr = nullptr;
            }
            if (dyn13) {
                const uint32_t want_df = d.draw_flags & 0x00000BF6u;
                if (want_df != cur_dyn_df) {
                    const uint32_t diff = (cur_dyn_df == UINT32_MAX) ? 0xFFFFFFFFu : (want_df ^ cur_dyn_df);
                    if (diff & 0x180u) ctx_->CmdSetCullMode(cb, static_cast<VkCullModeFlags>((want_df >> 7) & 3u));
                    if (diff & 0x200u) ctx_->CmdSetFrontFace(cb, ((want_df >> 9) & 1u) ? VK_FRONT_FACE_CLOCKWISE : VK_FRONT_FACE_COUNTER_CLOCKWISE);
                    if (diff & 0x002u) ctx_->CmdSetDepthTestEnable(cb, (want_df & 2u) ? VK_TRUE : VK_FALSE);
                    if (diff & 0x004u) ctx_->CmdSetDepthWriteEnable(cb, (want_df & 4u) ? VK_TRUE : VK_FALSE);
                    if (diff & 0x070u) ctx_->CmdSetDepthCompareOp(cb, static_cast<VkCompareOp>((want_df >> 4) & 7u));
                    if (diff & 0x800u) ctx_->CmdSetDepthBiasEnable(cb, (want_df & 0x800u) ? VK_TRUE : VK_FALSE);
                    cur_dyn_df = want_df;
                }
                if ((cp == nullptr || !cp->is_mesh_emul) && dr->gs_gpu_va == 0) {
                    if (d.topology != cur_dyn_topo) {
                        const VkPrimitiveTopology vtopo = tegra::DecodeMaxwellTopology(d.topology);
                        ctx_->CmdSetPrimitiveTopology(cb, vtopo);
                        ctx_->CmdSetPrimitiveRestartEnable(
                            cb, (vtopo == VK_PRIMITIVE_TOPOLOGY_TRIANGLE_STRIP ||
                                 vtopo == VK_PRIMITIVE_TOPOLOGY_LINE_STRIP)
                                    ? VK_TRUE
                                    : VK_FALSE);
                        cur_dyn_topo = d.topology;
                    }
                } else {
                    cur_dyn_topo = UINT32_MAX;
                }
            }
            if (cp != nullptr) {
                if (__builtin_expect(!eds3_pass_inited, 0)) {
                    eds3_pass_inited = true;
                    if (eds3_pmode) ctx_->CmdSetPolygonModeEXT(cb, VK_POLYGON_MODE_FILL);
                    if (eds3_logic) ctx_->CmdSetLogicOpEnableEXT(cb, VK_FALSE);
                }
                if (eds3_dclamp) {
                    const int want_dc = ((st.stencil_state >> 25) & 1u) ? 1 : 0;
                    if (want_dc != cur_eds3_dclamp) {
                        ctx_->CmdSetDepthClampEnableEXT(cb, want_dc ? VK_TRUE : VK_FALSE);
                        cur_eds3_dclamp = want_dc;
                    }
                }
                if (eds3_a2c) {
                    const int want_a2c = (((st.stencil_state >> 26) & 1u) && cp->has_fs &&
                                          (cp->frag_color_mask & 0x8u) != 0u) ? 1 : 0;
                    if (want_a2c != cur_eds3_a2c) {
                        ctx_->CmdSetAlphaToCoverageEnableEXT(cb, want_a2c ? VK_TRUE : VK_FALSE);
                        cur_eds3_a2c = want_a2c;
                    }
                }
                if (eds3_blend && (!cur_eds3_blend_valid || state_changed)) {
                    bool diff = !cur_eds3_blend_valid;
                    if (!diff) {
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            if (st.rt_blend[ai] != cur_eds3_rt_blend[ai]) { diff = true; break; }
                        }
                    }
                    if (diff) {
                        VkBool32 enables[8]{};
                        VkColorBlendEquationEXT eqs[8]{};
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            VkPipelineColorBlendAttachmentState tmp{};
                            tegra::UnpackRtBlend(st.rt_blend[ai], tmp);
                            const bool is_int = ((pass_int_rt_mask & (1u << ai)) != 0u);
                            enables[ai] = is_int ? VK_FALSE : tmp.blendEnable;
                            eqs[ai].srcColorBlendFactor = tmp.srcColorBlendFactor;
                            eqs[ai].dstColorBlendFactor = tmp.dstColorBlendFactor;
                            eqs[ai].colorBlendOp = tmp.colorBlendOp;
                            eqs[ai].srcAlphaBlendFactor = tmp.srcAlphaBlendFactor;
                            eqs[ai].dstAlphaBlendFactor = tmp.dstAlphaBlendFactor;
                            eqs[ai].alphaBlendOp = tmp.alphaBlendOp;
                            cur_eds3_rt_blend[ai] = st.rt_blend[ai];
                        }
                        ctx_->CmdSetColorBlendEnableEXT(cb, 0, pass_att_cnt, enables);
                        ctx_->CmdSetColorBlendEquationEXT(cb, 0, pass_att_cnt, eqs);
                        cur_eds3_blend_valid = true;
                    }
                }
                if (eds3_cmask) {
                    const uint32_t want_cm = st.color_mask_packed & cp->frag_color_mask;
                    if (!cur_eds3_cmask_valid || want_cm != cur_eds3_eff_cmask) {
                        VkColorComponentFlags masks[8]{};
                        for (uint32_t ai = 0; ai < pass_att_cnt; ++ai) {
                            masks[ai] = static_cast<VkColorComponentFlags>((want_cm >> (ai * 4u)) & 0xFu);
                        }
                        ctx_->CmdSetColorWriteMaskEXT(cb, 0, pass_att_cnt, masks);
                        cur_eds3_eff_cmask = want_cm;
                        cur_eds3_cmask_valid = true;
                    }
                }
            }
        }
        if (want_pipe == VK_NULL_HANDLE) continue;
        if (want_pipe != bound_pipe) {
            ctx_->CmdBindPipeline(cb, VK_PIPELINE_BIND_POINT_GRAPHICS, want_pipe);
            bound_pipe = want_pipe;
            if (cp != nullptr && ctx_->CmdPushConstants != nullptr) {
                const VkShaderStageFlags pstages = cp->is_mesh_emul
                                                       ? (VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT)
                                                       : VK_SHADER_STAGE_ALL_GRAPHICS;
                if (cp->uses_rescaling) {
                    struct { uint32_t w[6]; float down; } rc{{0, 0, 0, 0, 0, 0}, 1.0f};
                    ctx_->CmdPushConstants(cb, want_layout, pstages, 0, sizeof(rc), &rc);
                }
                if (cp->uses_render_area) {
                    const float ra[4] = {
                        static_cast<float>(pass.width > 0 ? pass.width : kRtWidth),
                        static_cast<float>(pass.height > 0 ? pass.height : kRtHeight),
                        0.0f, 0.0f,
                    };
                    ctx_->CmdPushConstants(cb, want_layout, pstages, 0, sizeof(ra), ra);
                }
            }
        }
        if (cp != nullptr && cp->is_mesh_emul) {
            const VkDeviceSize offset = d_desc_off;
            ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                   want_layout, 0, 1, &buf_idx, &offset);
            bound_desc_off = d_desc_off;
            bound_desc_layout = want_layout;
            if (cp->mesh_has_task || (dr != nullptr && dr->indirect_gpu_va != 0 && dr->host_indirect_off != UINT64_MAX)) {
                if (global_di < mesh_args_off_.size() && mesh_args_off_[global_di] != UINT64_MAX &&
                    ctx_->CmdDrawIndirect != nullptr) {
                    ctx_->CmdDrawIndirect(cb, mesh_arena_.Handle(), mesh_args_off_[global_di] + 16u, 1u, 0u);
                }
            } else {
                const uint32_t groups = d.vertex_count <= 65535u ? d.vertex_count : 65535u;
                const uint32_t verts = groups * cp->mesh_max_primitives * cp->mesh_prim_verts;
                if (global_di < mesh_args_off_.size() && mesh_args_off_[global_di] != UINT64_MAX && verts > 0u) {
                    ctx_->CmdDraw(cb, verts, 1u, 0u, 0u);
                }
            }
            continue;
        }
        const uint64_t safe_va = d.ubo_gpu_va != 0 ? d.ubo_gpu_va : DefaultUboVa();
        const uint32_t safe_sz = d.ubo_size >= 128u ? d.ubo_size : 128u;
        const uint32_t global_di_b = (global_first_draw != 0 ? global_first_draw : pass.first_draw) + i;
        uint32_t db_cnt = 0u;
        const DrawBoundSlot* db = (dr != nullptr) ? DrawBoundsFor(global_di_b, &db_cnt) : nullptr;
        uint32_t eff_desc_off = d_desc_off;
        bool reused_desc = false;
        uint64_t dset_hash = 0ull;
        const bool can_reuse_desc = (worker != nullptr && cp != nullptr && dr != nullptr && use_packed_desc &&
                                     cur_draws_ != nullptr && cur_draw_res_ != nullptr);
        const DrawCbufBlock* const dr_cb = (dr != nullptr) ? dr->cbufs : nullptr;
        if (can_reuse_desc) {
            auto match_desc = [&](uint32_t cdi) -> bool {
                const auto& cd = (*cur_draws_)[cdi];
                if (cd.pipeline_id != d.pipeline_id) return false;
                const auto& cdr = (*cur_draw_res_)[cdi];
                const uint64_t csafe_va = cd.ubo_gpu_va != 0 ? cd.ubo_gpu_va : DefaultUboVa();
                const uint32_t csafe_sz = cd.ubo_size >= 128u ? cd.ubo_size : 128u;
                const DrawCbufBlock* const cdr_cb = cdr.cbufs;
                if (!(dr_cb != nullptr && dr_cb == cdr_cb && safe_va == csafe_va && safe_sz == csafe_sz)) {
                    for (uint8_t bi_u8 : cp->ubo_binding_indices) {
                        const auto& b = cp->bindings[bi_u8];
                        uint64_t uva = safe_va, cuva = csafe_va;
                        uint32_t usz = safe_sz, cusz = csafe_sz;
                        if (b.cbuf_index < 18u) {
                            const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                            const uint32_t bit = 1u << b.cbuf_index;
                            if (dr_cb != nullptr && (dr_cb->valid_mask[st_idx] & bit) != 0u) {
                                const auto& ce = dr_cb->Entry(st_idx, b.cbuf_index);
                                if (ce.host_va != 0ull) { uva = ce.host_va; usz = ce.size; }
                            }
                            if (cdr_cb != nullptr && (cdr_cb->valid_mask[st_idx] & bit) != 0u) {
                                const auto& cce = cdr_cb->Entry(st_idx, b.cbuf_index);
                                if (cce.host_va != 0ull) { cuva = cce.host_va; cusz = cce.size; }
                            }
                        }
                        if (uva != cuva || usz != cusz) return false;
                    }
                }
                uint32_t cdb_cnt = 0u;
                const DrawBoundSlot* cdb = DrawBoundsFor(cdi, &cdb_cnt);
                for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                    const size_t bi = bi_u8;
                    const uint64_t a0 = (db != nullptr && bi < db_cnt) ? db[bi].a : 0ull;
                    const uint64_t b0 = (db != nullptr && bi < db_cnt) ? db[bi].b : 0ull;
                    const uint64_t a1 = (cdb != nullptr && bi < cdb_cnt) ? cdb[bi].a : 0ull;
                    const uint64_t b1 = (cdb != nullptr && bi < cdb_cnt) ? cdb[bi].b : 0ull;
                    if (a0 != a1 || b0 != b1) return false;
                    if (a0 == 0ull && (safe_va != csafe_va || safe_sz != csafe_sz)) {
                        const uint8_t bt = cp->bindings[bi].type;
                        if (bt == 1u || bt == 4u || bt == 5u) return false;
                    }
                }
                if (__builtin_expect(cp->extra_array_slot_count > 0u, 0)) {
                    const uint32_t nb_base = static_cast<uint32_t>(
                        cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings);
                    if (db_cnt != cdb_cnt) return false;
                    for (uint32_t ei = nb_base; ei < db_cnt; ++ei) {
                        if (db[ei].a != cdb[ei].a || db[ei].b != cdb[ei].b) return false;
                    }
                }
                return true;
            };
            if (last_ds_pipe == d.pipeline_id && last_ds_draw_idx != UINT32_MAX && match_desc(last_ds_draw_idx)) {
                eff_desc_off = last_ds_off;
                reused_desc = true;
            } else {
                uint64_t h = static_cast<uint64_t>(d.pipeline_id) * 0x9e3779b97f4a7c15ull;
                for (uint8_t bi_u8 : cp->ubo_binding_indices) {
                    const auto& b = cp->bindings[bi_u8];
                    uint64_t uva = safe_va;
                    uint32_t usz = safe_sz;
                    if (dr_cb != nullptr && b.cbuf_index < 18u) {
                        const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                        if ((dr_cb->valid_mask[st_idx] & (1u << b.cbuf_index)) != 0u) {
                            const auto& ce = dr_cb->Entry(st_idx, b.cbuf_index);
                            if (ce.host_va != 0ull) { uva = ce.host_va; usz = ce.size; }
                        }
                    }
                    h ^= (uva ^ (static_cast<uint64_t>(usz) << 40));
                    h *= 0x9e3779b97f4a7c15ull;
                }
                for (uint8_t bi_u8 : cp->resolve_binding_indices) {
                    const size_t bi = bi_u8;
                    if (db != nullptr && bi < db_cnt) {
                        h ^= db[bi].a ^ (db[bi].b * 0x517cc1b727220a95ull);
                        h *= 0x9e3779b97f4a7c15ull;
                    }
                }
                if (__builtin_expect(cp->extra_array_slot_count > 0u && db != nullptr, 0)) {
                    const uint32_t nb_base = static_cast<uint32_t>(
                        cp->bindings.size() < kMaxShaderBindings ? cp->bindings.size() : kMaxShaderBindings);
                    for (uint32_t ei = nb_base; ei < db_cnt; ++ei) {
                        h ^= db[ei].a ^ (db[ei].b * 0x517cc1b727220a95ull);
                        h *= 0x9e3779b97f4a7c15ull;
                    }
                }
                h ^= h >> 33;
                dset_hash = h;
                const auto& ce = worker->desc_set_cache[h & (Worker::kDescSetCacheSize - 1u)];
                if (ce.epoch == dset_epoch && ce.hash == h && ce.pipe_id == d.pipeline_id &&
                    match_desc(ce.src_draw_idx)) {
                    eff_desc_off = ce.desc_off;
                    reused_desc = true;
                    last_ds_pipe = d.pipeline_id;
                    last_ds_draw_idx = ce.src_draw_idx;
                    last_ds_off = ce.desc_off;
                }
            }
        }
        if (reused_desc) {
            // Descriptor set bytes already populated in desc_buf_ by this worker in this frame.
        } else if (cp == nullptr) {
            VkDescriptorAddressInfoEXT addr_info{};
            addr_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
            addr_info.address = safe_va;
            addr_info.range = safe_sz;
            addr_info.format = VK_FORMAT_UNDEFINED;

            VkDescriptorGetInfoEXT get_info{};
            get_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
            get_info.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
            get_info.data.pUniformBuffer = &addr_info;

            ctx_->GetDescriptorEXT(ctx_->device, &get_info, ubo_dsz,
                                   desc_cpu + d_desc_off + desc_binding0_off_);
        } else {
            uint8_t* set_dst = desc_cpu + d_desc_off;
            for (size_t bi = 0; bi < cp->bindings.size(); ++bi) {
                const auto& b = cp->bindings[bi];
                uint8_t* dst = set_dst + cp->binding_offsets[bi];
                if (b.type == 0) {
                    uint64_t uva = safe_va;
                    uint32_t usz = safe_sz;
                    if (dr_cb != nullptr && b.cbuf_index < 18u) {
                        const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                        if ((dr_cb->valid_mask[st_idx] & (1u << b.cbuf_index)) != 0u) {
                            const auto& ce = dr_cb->Entry(st_idx, b.cbuf_index);
                            if (ce.host_va != 0ull) { uva = ce.host_va; usz = ce.size; }
                        }
                    }
                    if (use_buf_cache) {
                        const size_t bs = static_cast<size_t>(((uva >> 8) ^ (uva >> 19) ^ usz) & (Worker::kBufCacheSize - 1u));
                        auto& be = worker->buf_cache[bs];
                        if (be.type == 1u && be.va == uva && be.range == usz) {
                            if (ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                            else std::memcpy(dst, be.bytes, ubo_dsz);
                            continue;
                        }
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, uva, usz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        gi.data.pUniformBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ubo_dsz, be.bytes);
                        be.va = uva;
                        be.range = usz;
                        be.type = 1u;
                        if (ubo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                        else std::memcpy(dst, be.bytes, ubo_dsz);
                    } else {
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, uva, usz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
                        gi.data.pUniformBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ubo_dsz, dst);
                    }
                } else if (b.type == 1) {
                    const uint64_t sva = (db != nullptr && bi < db_cnt && db[bi].a != 0) ? db[bi].a : safe_va;
                    const uint32_t ssz = (db != nullptr && bi < db_cnt && db[bi].a != 0) ? static_cast<uint32_t>(db[bi].b) : safe_sz;
                    if (use_buf_cache) {
                        const size_t bs = static_cast<size_t>((((sva >> 8) ^ (sva >> 19) ^ ssz) + 17u) & (Worker::kBufCacheSize - 1u));
                        auto& be = worker->buf_cache[bs];
                        if (be.type == 2u && be.va == sva && be.range == ssz) {
                            if (ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                            else std::memcpy(dst, be.bytes, ssbo_dsz);
                            continue;
                        }
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, sva, ssz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        gi.data.pStorageBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ssbo_dsz, be.bytes);
                        be.va = sva;
                        be.range = ssz;
                        be.type = 2u;
                        if (ssbo_dsz == 16u) std::memcpy(dst, be.bytes, 16u);
                        else std::memcpy(dst, be.bytes, ssbo_dsz);
                    } else {
                        VkDescriptorAddressInfoEXT ai{VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT, nullptr, sva, ssz, VK_FORMAT_UNDEFINED};
                        VkDescriptorGetInfoEXT gi{};
                        gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                        gi.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
                        gi.data.pStorageBuffer = &ai;
                        ctx_->GetDescriptorEXT(ctx_->device, &gi, ssbo_dsz, dst);
                    }
                } else if (b.type == 2) {
                    const CachedTexture* tex = (db != nullptr && bi < db_cnt && db[bi].a != 0)
                                                   ? reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(db[bi].a))
                                                   : fallback_tex_;
                    if (tex == nullptr || tex->view == VK_NULL_HANDLE) tex = fallback_tex_;
                    if (tex != nullptr && tex->view != VK_NULL_HANDLE) {
                        const bool want_arr = (b.tex_type == 3u);
                        const VkImageView iv = (want_arr && tex->view_2d_array != VK_NULL_HANDLE) ? tex->view_2d_array : tex->view;
                        const VkSampler samp = (db != nullptr && bi < db_cnt && db[bi].b != 0)
                                                   ? reinterpret_cast<VkSampler>(db[bi].b)
                                                   : def_sampler;
                        if (use_cis_cache) {
                            const uint64_t vk = reinterpret_cast<uint64_t>(iv);
                            const uint64_t sk = reinterpret_cast<uint64_t>(samp);
                            const size_t cs = static_cast<size_t>((((vk >> 4) ^ (vk >> 14)) * 31ull + (sk >> 4)) &
                                                                  (Worker::kCisCacheSize - 1u));
                            auto& ce = worker->cis_cache[cs];
                            if (ce.epoch == cis_epoch && ce.view == iv && ce.sampler == samp) {
                                if (cis_dsz == 96u) std::memcpy(dst, ce.bytes, 96u);
                                else std::memcpy(dst, ce.bytes, cis_dsz);
                            } else {
                                VkDescriptorImageInfo dii{samp, iv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                VkDescriptorGetInfoEXT dgi{};
                                dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                dgi.data.pCombinedImageSampler = &dii;
                                ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, ce.bytes);
                                ce.view = iv;
                                ce.sampler = samp;
                                ce.epoch = cis_epoch;
                                if (cis_dsz == 96u) std::memcpy(dst, ce.bytes, 96u);
                                else std::memcpy(dst, ce.bytes, cis_dsz);
                            }
                        } else {
                            tex_cache_.WriteDescriptor(*tex, dst, samp, want_arr);
                        }
                        if (b.count > 1u) {
                            const uint32_t arr_base =
                                (bi < cp->binding_array_base.size()) ? cp->binding_array_base[bi] : 0u;
                            for (uint32_t ai = 1u; ai < b.count; ++ai) {
                                uint8_t* adst = dst + static_cast<size_t>(ai) * cis_dsz;
                                const CachedTexture* atex = nullptr;
                                VkSampler asamp = def_sampler;
                                if (arr_base != 0u && db != nullptr && arr_base + (ai - 1u) < db_cnt) {
                                    const DrawBoundSlot& aslot = db[arr_base + (ai - 1u)];
                                    if (aslot.a != 0ull) {
                                        atex = reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(aslot.a));
                                    }
                                    if (aslot.b != 0ull) {
                                        asamp = reinterpret_cast<VkSampler>(aslot.b);
                                    }
                                }
                                if (atex == nullptr || atex->view == VK_NULL_HANDLE) {
                                    atex = fallback_tex_;
                                }
                                if (atex != nullptr && atex->view != VK_NULL_HANDLE) {
                                    const VkImageView aiv = (want_arr && atex->view_2d_array != VK_NULL_HANDLE)
                                                                ? atex->view_2d_array
                                                                : atex->view;
                                    if (use_cis_cache) {
                                        const uint64_t vk = reinterpret_cast<uint64_t>(aiv);
                                        const uint64_t sk = reinterpret_cast<uint64_t>(asamp);
                                        const size_t cs = static_cast<size_t>((((vk >> 4) ^ (vk >> 14)) * 31ull + (sk >> 4)) &
                                                                              (Worker::kCisCacheSize - 1u));
                                        auto& ce = worker->cis_cache[cs];
                                        if (ce.epoch == cis_epoch && ce.view == aiv && ce.sampler == asamp) {
                                            if (cis_dsz == 96u) std::memcpy(adst, ce.bytes, 96u);
                                            else std::memcpy(adst, ce.bytes, cis_dsz);
                                        } else {
                                            VkDescriptorImageInfo dii{asamp, aiv, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
                                            VkDescriptorGetInfoEXT dgi{};
                                            dgi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                                            dgi.type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
                                            dgi.data.pCombinedImageSampler = &dii;
                                            ctx_->GetDescriptorEXT(ctx_->device, &dgi, cis_dsz, ce.bytes);
                                            ce.view = aiv;
                                            ce.sampler = asamp;
                                            ce.epoch = cis_epoch;
                                            if (cis_dsz == 96u) std::memcpy(adst, ce.bytes, 96u);
                                            else std::memcpy(adst, ce.bytes, cis_dsz);
                                        }
                                    } else {
                                        tex_cache_.WriteDescriptor(*atex, adst, asamp, want_arr);
                                    }
                                } else {
                                    std::memcpy(adst, dst, cis_dsz);
                                }
                            }
                        }
                    }
                } else if (b.type == 4u || b.type == 5u) {
                    VkDescriptorAddressInfoEXT ai{};
                    ai.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_ADDRESS_INFO_EXT;
                    const bool has_tb = (db != nullptr && bi < db_cnt && db[bi].a != 0);
                    const uint32_t tb_sz = has_tb ? static_cast<uint32_t>(db[bi].b) : 0u;
                    const VkFormat tb_fmt = has_tb ? static_cast<VkFormat>(db[bi].b >> 32) : VK_FORMAT_UNDEFINED;
                    ai.address = has_tb ? db[bi].a : safe_va;
                    ai.range = tb_sz > 0u ? tb_sz : 256u;
                    ai.format = (tb_fmt != VK_FORMAT_UNDEFINED) ? tb_fmt : MapImgFormatToVk(b.img_format);
                    VkDescriptorGetInfoEXT gi{};
                    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi.type = (b.type == 4u) ? VK_DESCRIPTOR_TYPE_UNIFORM_TEXEL_BUFFER
                                             : VK_DESCRIPTOR_TYPE_STORAGE_TEXEL_BUFFER;
                    if (b.type == 4u) gi.data.pUniformTexelBuffer = &ai;
                    else gi.data.pStorageTexelBuffer = &ai;
                    const size_t dsz = (b.type == 4u) ? ctx_->desc_buf_props.uniformTexelBufferDescriptorSize
                                                      : ctx_->desc_buf_props.storageTexelBufferDescriptorSize;
                    ctx_->GetDescriptorEXT(ctx_->device, &gi, dsz, dst);
                } else if (b.type == 3 && fallback_tex_ != nullptr) {
                    VkDescriptorImageInfo ii{};
                    ii.imageView = fallback_tex_->view;
                    ii.imageLayout = VK_IMAGE_LAYOUT_GENERAL;
                    VkDescriptorGetInfoEXT gi{};
                    gi.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_GET_INFO_EXT;
                    gi.type = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
                    gi.data.pStorageImage = &ii;
                    const size_t sdsz = ctx_->desc_buf_props.storageImageDescriptorSize;
                    ctx_->GetDescriptorEXT(ctx_->device, &gi, sdsz, dst);
                    if (b.count > 1u) {
                        for (uint32_t ai = 1u; ai < b.count; ++ai) {
                            std::memcpy(dst + static_cast<size_t>(ai) * sdsz, dst, sdsz);
                        }
                    }
                }
            }
            if (can_reuse_desc) {
                worker->desc_set_cache[dset_hash & (Worker::kDescSetCacheSize - 1u)] = {
                    dset_hash, d.pipeline_id, global_di_b, d_desc_off, dset_epoch};
                last_ds_pipe = d.pipeline_id;
                last_ds_draw_idx = global_di_b;
                last_ds_off = d_desc_off;
            }
        }
        if (eff_desc_off != bound_desc_off || want_layout != bound_desc_layout) {
            if (cp != nullptr && cp->uses_split_sets) {
                const uint32_t bidxs[2] = {buf_idx, buf_idx};
                const VkDeviceSize offs[2] = {
                    static_cast<VkDeviceSize>(eff_desc_off),
                    static_cast<VkDeviceSize>(eff_desc_off) + cp->desc_set_size_vs,
                };
                ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                       want_layout, 0, 2, bidxs, offs);
            } else {
                const VkDeviceSize offset = eff_desc_off;
                ctx_->CmdSetDescriptorBufferOffsetsEXT(cb, VK_PIPELINE_BIND_POINT_GRAPHICS,
                                                       want_layout, 0, 1, &buf_idx, &offset);
            }
            bound_desc_off = eff_desc_off;
            bound_desc_layout = want_layout;
        }

        bool missing_vb = false;
        if (dr != nullptr && dr->vb_valid_mask != 0 && ctx_->CmdBindVertexBuffers != nullptr) {
            const uint32_t max_s = 32u - static_cast<uint32_t>(__builtin_clz(static_cast<uint32_t>(dr->vb_valid_mask)));
            const uint16_t want_ssbo_mask = static_cast<uint16_t>(dr->vb_in_ssbo_mask & dr->vb_valid_mask);
            const uint16_t low_mask = (max_s >= kMaxVbStreams) ? 0xFFFFu : static_cast<uint16_t>((1u << max_s) - 1u);
            VkDeviceSize offs[kMaxVbStreams];
            bool changed = (max_s > bound_vb_cnt) || ((bound_vb_ssbo_mask & low_mask) != want_ssbo_mask);
            for (uint32_t s = 0; s < max_s; ++s) {
                if ((dr->vb_valid_mask & (1u << s)) != 0u && dr->host_vb_off[s] == UINT64_MAX - 1ull) {
                    missing_vb = true;
                }
                const uint64_t o = (dr->host_vb_off[s] < UINT64_MAX - 1ull) ? dr->host_vb_off[s] : 0ull;
                offs[s] = o;
                if (o != bound_vb_off[s]) changed = true;
            }
            if (!missing_vb && changed) {
                if (want_ssbo_mask == 0u) {
                    ctx_->CmdBindVertexBuffers(cb, 0, max_s, vbs_const, offs);
                } else {
                    VkBuffer vbs[kMaxVbStreams];
                    for (uint32_t s = 0; s < max_s; ++s) {
                        vbs[s] = ((want_ssbo_mask & (1u << s)) != 0u) ? ssbo_handle : vtx_handle;
                    }
                    ctx_->CmdBindVertexBuffers(cb, 0, max_s, vbs, offs);
                }
                for (uint32_t s = 0; s < max_s; ++s) bound_vb_off[s] = offs[s];
                bound_vb_ssbo_mask = static_cast<uint16_t>((bound_vb_ssbo_mask & ~low_mask) | want_ssbo_mask);
                if (max_s > bound_vb_cnt) bound_vb_cnt = max_s;
            }
        }
        if (__builtin_expect(missing_vb, 0)) {
            mark_occ_skip();
            continue;
        }

        bool xfb_active = false;
        if (__builtin_expect(!draw_xfb_res_.empty() && ctx_->has_transform_feedback &&
                             global_di < draw_xfb_res_.size() && draw_xfb_res_[global_di].mask != 0u, 0)) {
            const auto& xr = draw_xfb_res_[global_di];
            VkBuffer xbufs[4]{ssbo_handle, ssbo_handle, ssbo_handle, ssbo_handle};
            VkDeviceSize xoffs[4]{0u, 0u, 0u, 0u};
            VkDeviceSize xsizes[4]{4u, 4u, 4u, 4u};
            uint32_t xcnt = 0u;
            for (uint32_t b = 0u; b < 4u; ++b) {
                if ((xr.mask & (1u << b)) != 0u) {
                    xoffs[b] = xr.host_off[b];
                    xsizes[b] = xr.size[b];
                    xcnt = b + 1u;
                }
            }
            if (xcnt > 0u) {
                ctx_->CmdBindTransformFeedbackBuffersEXT(cb, 0u, xcnt, xbufs, xoffs, xsizes);
                ctx_->CmdBeginTransformFeedbackEXT(cb, 0u, 0u, nullptr, nullptr);
                xfb_active = true;
            }
        }

        if (dr != nullptr && dr->indirect_gpu_va != 0) {
            if (dr->host_indirect_off != UINT64_MAX) {
                VkBuffer ind_buf = dr->indirect_in_ssbo ? ssbo_handle : vtx_handle;
                VkDeviceSize ind_off = dr->host_indirect_off;
                if (global_di < ind_draw_off_.size() && ind_draw_off_[global_di] != UINT32_MAX &&
                    ind_clamp_buf_.Handle() != VK_NULL_HANDLE) {
                    ind_buf = ind_clamp_buf_.Handle();
                    ind_off = static_cast<VkDeviceSize>(cur_slot_) * kIndClampSlotBytes +
                              ind_draw_off_[global_di];
                }
                if (dr->indexed && dr->host_ib_off != UINT64_MAX &&
                    ctx_->CmdBindIndexBuffer != nullptr && ctx_->CmdDrawIndexedIndirect != nullptr) {
                    const VkIndexType itype = (dr->ib_format == 2u) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
                    const VkBuffer ib_buf = dr->ib_in_ssbo ? ssbo_handle : vtx_handle;
                    if (dr->host_ib_off != bound_ib_off || ib_buf != bound_ib_buf || itype != bound_ib_type) {
                        ctx_->CmdBindIndexBuffer(cb, ib_buf, dr->host_ib_off, itype);
                        bound_ib_off = dr->host_ib_off;
                        bound_ib_buf = ib_buf;
                        bound_ib_type = itype;
                    }
                    ctx_->CmdDrawIndexedIndirect(cb, ind_buf, ind_off, 1u, 20u);
                } else if (!dr->indexed && ctx_->CmdDrawIndirect != nullptr) {
                    ctx_->CmdDrawIndirect(cb, ind_buf, ind_off, 1u, 16u);
                }
            }
        } else if (dr != nullptr && dr->quad_tri_count == UINT32_MAX) {
            mark_occ_skip();
        } else if (dr != nullptr && dr->indexed && dr->host_ib_off != UINT64_MAX &&
            ctx_->CmdBindIndexBuffer != nullptr && ctx_->CmdDrawIndexed != nullptr) {
            const VkIndexType itype = (dr->ib_format == 2u) ? VK_INDEX_TYPE_UINT32 : VK_INDEX_TYPE_UINT16;
            const VkBuffer ib_buf = dr->ib_in_ssbo ? ssbo_handle : vtx_handle;
            if (dr->host_ib_off != bound_ib_off || ib_buf != bound_ib_buf || itype != bound_ib_type) {
                ctx_->CmdBindIndexBuffer(cb, ib_buf, dr->host_ib_off, itype);
                bound_ib_off = dr->host_ib_off;
                bound_ib_buf = ib_buf;
                bound_ib_type = itype;
            }
            const uint32_t draw_vc = (dr->quad_tri_count > 0u) ? dr->quad_tri_count : d.vertex_count;
            ctx_->CmdDrawIndexed(cb, draw_vc, d.instance_count, 0,
                                 dr->base_vertex - dr->vb_vertex_bias, d.first_instance);
        } else if (dr == nullptr || !dr->indexed) {
            ctx_->CmdDraw(cb, d.vertex_count, d.instance_count, d.first_vertex, d.first_instance);
        } else {
            mark_occ_skip();
        }
        if (__builtin_expect(xfb_active, 0)) {
            ctx_->CmdEndTransformFeedbackEXT(cb, 0u, 0u, nullptr, nullptr);
        }
    }
    if (__builtin_expect(occ_open, 0)) {
        const uint32_t qs = occ_subspans[occ_i].qslot;
        ctx_->CmdEndQuery(cb, occ_query_pool_, qs);
        if (qs < kMaxOccQueries) occ_qslot_state_[qs].fetch_or(1u, std::memory_order_release);
    }
}

void* ParallelRecorder::WorkerEntry(void* arg) {
    auto* w = static_cast<Worker*>(arg);
#ifndef MARIACHII_HOST_BUILD
    // Worker 0 runs inline on the renderer. Only workers 1..3 enter here.
    // Avoid CPU 5 where PresentThreadLoop (prio 355) & WSI flip thread (prio 350) preempt prio 384!
    static constexpr uint32_t kWorkerCpus[4] = {12u, 1u, 3u, 7u};
    const uint64_t mask = 1ull << kWorkerCpus[w->id & 3u];
    scePthreadSetaffinity(pthread_self(), mask);
    scePthreadSetprio(pthread_self(), 384);
#endif
    w->owner->WorkerLoop(*w);
    return nullptr;
}

void ParallelRecorder::RunParallelFor(uint32_t count, ParallelForFn fn, void* user) {
    if (fn == nullptr || count == 0u) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    if (!initialized_ || count < 16u) {
        fn(0u, count, 0u, user);
        return;
    }
    pfor_count_ = count;
    pfor_fn_ = fn;
    pfor_user_ = user;
    DispatchWorkers(WorkerJobKind::CustomFor, kMaxWorkers);
}

void ParallelRecorder::RunParallelExact(uint32_t count, uint32_t max_workers, ParallelForFn fn, void* user) {
    if (fn == nullptr || count == 0u) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    uint32_t nw = (max_workers < kMaxWorkers) ? max_workers : kMaxWorkers;
    if (nw > count) nw = count;
    if (!initialized_ || nw <= 1u) {
        fn(0u, count, 0u, user);
        return;
    }
    pfor_count_ = count;
    pfor_fn_ = fn;
    pfor_user_ = user;
    DispatchWorkers(WorkerJobKind::CustomFor, nw);
}

void ParallelRecorder::DispatchWorkers(WorkerJobKind kind, uint32_t worker_count) {
    if (worker_count == 0) worker_count = 1;
    if (worker_count > kMaxWorkers) worker_count = kMaxWorkers;
    BeginWorkerJob(kind, worker_count);
    // Worker 0 uses the calling thread while the other three execute in parallel.
    if (kind == WorkerJobKind::CopyCbufsAndRefreshSsbos) {
        RunWorkerCopyAndRefresh(workers_[0]);
    } else if (kind == WorkerJobKind::ResolveTextures) {
        RunWorkerResolveTextures(workers_[0]);
    } else if (kind == WorkerJobKind::CustomFor) {
        const uint32_t b1 = pfor_count_ / worker_count;
        if (b1 > 0u) pfor_fn_(0u, b1, 0u, pfor_user_);
    }
    JoinWorkerJob(worker_count);
}

void ParallelRecorder::BeginWorkerJob(WorkerJobKind kind, uint32_t worker_count) {
    job_kind_.store(static_cast<uint32_t>(kind), std::memory_order_relaxed);
    active_workers_.store(worker_count, std::memory_order_relaxed);
    completed_workers_.store(0, std::memory_order_relaxed);
    if (worker_count > 1u) {
        WakeWorkers();
    }
}

void ParallelRecorder::JoinWorkerJob(uint32_t worker_count) {
    completed_workers_.fetch_add(1, std::memory_order_release);
    while (completed_workers_.load(std::memory_order_acquire) < worker_count) {
        _mm_pause();
    }
}

void ParallelRecorder::PrepareDeferredConstants(const std::vector<DrawPacket>& draws,
                                                 std::vector<DrawResources>& resources) {
    if (++shared_def_cb_epoch_ >= 0x3FFFFFFFu) {
        for (auto& entry : shared_def_cb_) entry.state.store(0u, std::memory_order_relaxed);
        shared_def_cb_epoch_ = 1u;
    }
    cur_draws_ = &draws;
    cur_draw_res_mut_ = &resources;
    indirect_draw_count_.store(0u, std::memory_order_relaxed);
    job_def_cb_cnt_.store(0u, std::memory_order_relaxed);
    next_def_cb_.store(0u, std::memory_order_relaxed);
}

void ParallelRecorder::BeginConstantSnapshot(const std::vector<DrawPacket>& draws,
                                             std::vector<DrawResources>& resources,
                                             const uint8_t* fastmem, TranslateSpanWorkerFn translate, void* user) {
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    PrepareDeferredConstants(draws, resources);
    job_fastmem_ = fastmem;
    job_translate_span_ts_ = translate;
    job_translate_user_ = user;
    constant_snapshot_active_ = true;
    BeginWorkerJob(WorkerJobKind::SnapshotConstants, kMaxWorkers);
}

void ParallelRecorder::FinishConstantSnapshot() {
    if (bg_ssbo_refresh_active_) JoinBgSsboRefresh();
    if (!constant_snapshot_active_) return;
    constant_snapshot_active_ = false;
    bg_chain_constants_ = false;
    CopyDeferredConstants(0);
    JoinWorkerJob(kMaxWorkers);
    job_constant_plan_ = nullptr;
}

void ParallelRecorder::BeginBgSsboRefresh(const uint8_t* fastmem, TranslateSpanWorkerFn translate,
                                          void* user, uint32_t cur_frame,
                                          const std::vector<DrawPacket>* chain_draws,
                                          std::vector<DrawResources>* chain_resources,
                                          ConstantPlan* chain_constants) {
    if (bg_ssbo_refresh_active_) return;
    if (constant_snapshot_active_) FinishConstantSnapshot();
    if (translate == nullptr) return;
    if (ssbo_refresh_indices_.empty() && large_ssbo_count_ == 0u) {
        if (chain_draws != nullptr && chain_resources != nullptr) {
            job_constant_plan_ = chain_constants;
            BeginConstantSnapshot(*chain_draws, *chain_resources, fastmem, translate, user);
        }
        return;
    }
    job_fastmem_ = fastmem;
    job_translate_span_ts_ = translate;
    job_translate_user_ = user;
    job_cur_frame_ = cur_frame;
    next_ssbo_ref_.store(0u, std::memory_order_relaxed);
    job_ssbo_copy_bytes_.store(0ull, std::memory_order_relaxed);
    job_ssbo_skip_bytes_.store(0ull, std::memory_order_relaxed);
    bg_ssbo_workers_done_.store(0u, std::memory_order_relaxed);
    if (chain_draws != nullptr && chain_resources != nullptr) {
        PrepareDeferredConstants(*chain_draws, *chain_resources);
        job_constant_plan_ = chain_constants;
        bg_chain_constants_ = true;
        constant_snapshot_active_ = true;
    } else {
        bg_chain_constants_ = false;
    }
    bg_ssbo_refresh_active_ = true;
    BeginWorkerJob(WorkerJobKind::BgRefreshSsbos, kMaxWorkers);
}

void ParallelRecorder::RunWorkerBgRefreshSsbos(Worker& w) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint32_t n_ssbo = static_cast<uint32_t>(ssbo_refresh_indices_.size());
    const bool has_dp = (guest_dirty_pages_ != nullptr);
    const bool no_hw_aliases = frame_hw_aliases_.empty();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    uint64_t local_copy = 0;
    uint64_t local_skip = 0;
    for (;;) {
        const uint32_t base_si = next_ssbo_ref_.fetch_add(8u, std::memory_order_relaxed);
        if (base_si >= n_ssbo) break;
        const uint32_t end_si = (base_si + 8u < n_ssbo) ? (base_si + 8u) : n_ssbo;
        for (uint32_t si = base_si; si < end_si; ++si) {
            auto& e = ssbo_entries_[ssbo_refresh_indices_[si]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            uint32_t copied_b = 0;
            uint32_t done = 0;
            while (done < e.size) {
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (done == 0 && tlb_ep != 0 && e.cached_tlb_epoch == tlb_ep) {
                    cpu = e.cached_cpu_va;
                    contig = e.cached_contig;
                } else {
                    cpu = tspan(e.guest_va + done, &contig, wid, user);
                    if (done == 0 && tlb_ep != 0) {
                        e.cached_cpu_va = cpu;
                        e.cached_contig = contig;
                        e.cached_tlb_epoch = tlb_ep;
                    }
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                    done += step;
                    continue;
                }
                const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
                if (use_dp && !IsDirtyPageRange(cpu, take)) {
                    done += take;
                    continue;
                }
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        const uint32_t dp_rem =
                            cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                        const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                        off += (skip < take - off) ? skip : (take - off);
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + done + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + done + off, fastmem + caddr, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        }
                        copied_b += pg;
                    }
                    off += pg;
                }
                done += take;
            }
            if (copied_b > 0u) {
                local_copy += copied_b;
                e.active_slot = static_cast<uint8_t>(next_s);
                e.last_upload_frame[next_s] = cur_frame;
                if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                e.clean_streak = 0;
            } else {
                local_skip += e.size;
                if (e.clean_streak < 1000u) ++e.clean_streak;
            }
            e.last_checked_frame = cur_frame;
        }
    }
    const uint32_t n_large = large_ssbo_count_;
    constexpr uint32_t kBgWorkers = kMaxWorkers - 1u;
    if (n_large > 0u && wid >= 1u && wid <= kBgWorkers) {
        const uint32_t sub = wid - 1u;
        for (uint32_t li = 0; li < n_large; ++li) {
            const auto& e = ssbo_entries_[large_ssbo_indices_[li]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            const uint32_t q0 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * sub) / kBgWorkers);
            const uint32_t q1 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * (sub + 1u)) / kBgWorkers);
            uint32_t pos = q0;
            bool slice_changed = false;
            while (pos < q1) {
                uint64_t contig = 0;
                const uint64_t cpu = tspan(e.guest_va + pos, &contig, wid, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (q1 - pos < 4096u) ? (q1 - pos) : 4096u;
                    pos += step;
                    continue;
                }
                const uint32_t take = (q1 - pos < contig) ? (q1 - pos) : static_cast<uint32_t>(contig);
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    constexpr uint32_t kDpSkip = 32u * cpu::kDirtyPageSize;
                    if (use_dp && (caddr & (cpu::kDirtyPageSize - 1u)) == 0u && (take - off) >= kDpSkip) {
                        const uint32_t slot = static_cast<uint32_t>((caddr >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                        if (slot + 32u <= cpu::kDirtyPageMask + 1u &&
                            (no_hw_aliases || (caddr + kDpSkip <= frame_hw_alias_min_) ||
                             (caddr >= frame_hw_alias_max_))) {
#ifdef __AVX2__
                            const __m256i v0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>((use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot));
                            const __m256i v = use_dirty_ring_
                                                  ? _mm256_or_si256(v0, _mm256_loadu_si256(
                                                                            reinterpret_cast<const __m256i*>(dp_prev_ + slot)))
                                                  : v0;
                            if (_mm256_testz_si256(v, v)) {
                                off += kDpSkip;
                                continue;
                            }
#else
                            uint64_t w0[4], w1[4]{};
                            std::memcpy(w0, (use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot, 32);
                            if (use_dirty_ring_) std::memcpy(w1, dp_prev_ + slot, 32);
                            if (((w0[0] | w1[0]) | (w0[1] | w1[1]) | (w0[2] | w1[2]) | (w0[3] | w1[3])) == 0ull) {
                                off += kDpSkip;
                                continue;
                            }
#endif
                        }
                    }
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        off += pg;
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + pos + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + pos + off, fastmem + caddr, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        }
                        local_copy += pg;
                        slice_changed = true;
                    }
                    off += pg;
                }
                pos += take;
            }
            if (slice_changed) {
                large_ssbo_changed_[li].store(1u, std::memory_order_relaxed);
            }
        }
    }
    if (local_copy) job_ssbo_copy_bytes_.fetch_add(local_copy, std::memory_order_relaxed);
    if (local_skip) job_ssbo_skip_bytes_.fetch_add(local_skip, std::memory_order_relaxed);
}

void ParallelRecorder::JoinBgSsboRefresh() {
    if (!bg_ssbo_refresh_active_) return;
    bg_ssbo_refresh_active_ = false;
    // Worker 0 helps drain any remaining small/medium RO SSBOs before joining workers 1..3.
    if (next_ssbo_ref_.load(std::memory_order_relaxed) < ssbo_refresh_indices_.size()) {
        RunWorkerBgRefreshSsbos(workers_[0]);
    }
    if (bg_chain_constants_) {
        // Workers 1..3 continue directly into CopyDeferredConstants without sleeping/waking.
        while (bg_ssbo_workers_done_.load(std::memory_order_acquire) < (kMaxWorkers - 1u)) {
            _mm_pause();
        }
    } else {
        JoinWorkerJob(kMaxWorkers);
    }
    const uint32_t cur_frame = job_cur_frame_;
    uint64_t local_skip = 0;
    for (uint32_t li = 0; li < large_ssbo_count_; ++li) {
        auto& e = ssbo_entries_[large_ssbo_indices_[li]];
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        if (large_ssbo_changed_[li].load(std::memory_order_relaxed) != 0u) {
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            e.active_slot = static_cast<uint8_t>(next_s);
            e.last_upload_frame[next_s] = cur_frame;
            if (dbl) e.last_upload_frame[cur_s] = cur_frame;
            e.clean_streak = 0;
            e.last_checked_frame = cur_frame;
        } else {
            if (e.clean_streak < 1000u) ++e.clean_streak;
            e.last_checked_frame = cur_frame;
            local_skip += e.size;
        }
    }
    ssbo_copy_bytes_ += job_ssbo_copy_bytes_.load(std::memory_order_relaxed);
    ssbo_skip_bytes_ += job_ssbo_skip_bytes_.load(std::memory_order_relaxed) + local_skip;
}

void ParallelRecorder::CopyDeferredConstants(uint32_t wid) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const auto& draws = *cur_draws_;
    auto& draw_res = *cur_draw_res_mut_;
    const uint32_t n_draws = static_cast<uint32_t>(
        draws.size() < draw_res.size() ? draws.size() : draw_res.size());
    const uint32_t dcb_epoch = shared_def_cb_epoch_;
    const uint32_t want_claim = (dcb_epoch << 2) | 1u;
    const uint32_t want_ready = (dcb_epoch << 2) | 2u;
    uint32_t def_last_pid = 0;
    const shader::CompiledPipeline* def_last_cp = nullptr;
    uint64_t def_last_gva[3][18]{};
    uint64_t def_last_hva[3][18]{};
    uint32_t def_last_sz[3][18]{};
    uint32_t local_dcb_cnt = 0;
    struct WorkerSpanSlot {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t cpu = 0;
    };
    WorkerSpanSlot dcb_spans[4]{};
    uint32_t dcb_span_rr = 0u;
    auto copy_def_cb = [&](uint64_t gva, uint32_t sz, uint8_t* dst) {
        for (uint32_t k = 0; k < 4u; ++k) {
            const auto& sp = dcb_spans[k];
            if (gva >= sp.gva && gva + sz <= sp.end) {
                std::memcpy(dst, fastmem + sp.cpu + (gva - sp.gva), sz);
                return;
            }
        }
        uint32_t done = 0;
        while (done < sz) {
            uint64_t contig = 0;
            const uint64_t qgva = gva + done;
            const uint64_t cpu = tspan(qgva, &contig, wid, user);
            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) break;
            if (contig >= 65536ull) {
                dcb_spans[dcb_span_rr++ & 3u] = {qgva, qgva + contig, cpu};
            }
            const uint32_t take = (sz - done < contig) ? (sz - done) : static_cast<uint32_t>(contig);
            std::memcpy(dst + done, fastmem + cpu, take);
            done += take;
        }
        if (done < sz) std::memset(dst + done, 0, sz - done);
    };
    // Per-worker 64 KiB local ubo_ring_ bump chunk (turns 2700+ atomics into ~30) + 64-entry L1 def_cb cache!
    uint8_t* loc_ubo_cpu = nullptr;
    uint64_t loc_ubo_gpu = 0;
    uint32_t loc_ubo_rem = 0;
    auto alloc_def_cb = [&](uint32_t sz, void** out_cpu, uint64_t* out_gpu) -> bool {
        const uint32_t al = (sz + 255u) & ~255u;
        if (al <= loc_ubo_rem) {
            *out_cpu = loc_ubo_cpu;
            *out_gpu = loc_ubo_gpu;
            loc_ubo_cpu += al;
            loc_ubo_gpu += al;
            loc_ubo_rem -= al;
            return true;
        }
        constexpr uint32_t kChunk = 65536u;
        // Keep the existing remainder available for small constants.
        if (al >= kChunk / 2) return ubo_ring_.AllocateAtomicSlot(cur_slot_, al, 256u, out_cpu, out_gpu);
        const uint32_t req = kChunk;
        void* c = nullptr;
        uint64_t g = 0;
        if (ubo_ring_.AllocateAtomicSlot(cur_slot_, req, 256u, &c, &g)) {
            *out_cpu = c;
            *out_gpu = g;
            loc_ubo_cpu = static_cast<uint8_t*>(c) + al;
            loc_ubo_gpu = g + al;
            loc_ubo_rem = req - al;
            return true;
        }
        if (req != al && ubo_ring_.AllocateAtomicSlot(cur_slot_, al, 256u, &c, &g)) {
            *out_cpu = c;
            *out_gpu = g;
            return true;
        }
        return false;
    };
    struct LocalDefCb { uint64_t gva; uint64_t hva; uint32_t sz; };
    LocalDefCb loc_dcb[256]{};
    for (;;) {
        const uint32_t base = next_def_cb_.fetch_add(128u, std::memory_order_relaxed);
        if (base >= n_draws) break;
        const uint32_t end = (base + 128u < n_draws) ? (base + 128u) : n_draws;
        uint32_t indirect[128];
        uint32_t count = 0;
        for (uint32_t di = base; di < end; ++di) {
            if (di + 2u < end) {
                __builtin_prefetch(&draw_res[di + 2u], 0, 1);
            }
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            if (dr.indirect_gpu_va != 0) {
                indirect[count++] = di;
            }
            if (d.pipeline_id == 0 || dr.cbufs == nullptr || dr.cbufs->owner_draw != di) continue;
            if (job_constant_plan_ && job_constant_plan_->Apply(di, d.pipeline_id, dr, alloc_def_cb,
                    [&](const ConstantPlan::Slot& slot, uint8_t* dst) {
                        if (slot.cpu) std::memcpy(dst, fastmem + slot.cpu, slot.bytes);
                        else copy_def_cb(slot.gva, slot.bytes, dst);
                        ++local_dcb_cnt;
                    })) continue;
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
                    const uint32_t sz = ConstantExtent(ce.size, cp->cbuf_need_sizes[st][sl]);
                    if (gva == def_last_gva[st][sl] && sz <= def_last_sz[st][sl] && def_last_hva[st][sl] != 0) {
                        ce.host_va = def_last_hva[st][sl];
                        ce.size = def_last_sz[st][sl];
                        blk->valid_mask[st] |= (1u << sl);
                        continue;
                    }
                    const uint32_t lslot = static_cast<uint32_t>(((gva >> 8) ^ (gva >> 16)) & 255u);
                    if (loc_dcb[lslot].gva == gva && loc_dcb[lslot].sz >= sz && loc_dcb[lslot].hva != 0) {
                        ce.host_va = loc_dcb[lslot].hva;
                        ce.size = loc_dcb[lslot].sz;
                        blk->valid_mask[st] |= (1u << sl);
                        def_last_gva[st][sl] = gva;
                        def_last_hva[st][sl] = loc_dcb[lslot].hva;
                        def_last_sz[st][sl] = loc_dcb[lslot].sz;
                        continue;
                    }
                    const uint64_t h64 = ((gva >> 8) ^ (gva >> 22)) * 0x9e3779b97f4a7c15ull;
                    const uint32_t hslot = static_cast<uint32_t>(h64 >> 50) & (kSharedDefCbSlots - 1u);
                    uint64_t hva = 0;
                    uint32_t hsz = sz;
                    bool hit = false;
                    for (uint32_t pr = 0; pr < 16u; ++pr) {
                        const uint32_t s = (hslot + pr) & (kSharedDefCbSlots - 1u);
                        auto& he = shared_def_cb_[s];
                        uint32_t cur_st = he.state.load(std::memory_order_acquire);
                        if ((cur_st >> 2) != dcb_epoch) {
                            if (he.state.compare_exchange_strong(cur_st, want_claim,
                                                                 std::memory_order_acq_rel,
                                                                 std::memory_order_acquire)) {
                                void* dcpu = nullptr;
                                if (alloc_def_cb(sz, &dcpu, &hva)) {
                                    copy_def_cb(gva, sz, static_cast<uint8_t*>(dcpu));
                                    ++local_dcb_cnt;
                                } else {
                                    static std::atomic<uint32_t> s_ubo_ovf{0};
                                    if (s_ubo_ovf.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                                        platform::Log("ubo_ring: OVERFLOW need=%u used=%zu/%zu gva=0x%llx",
                                                      sz, ubo_ring_.UsedBytesSlot(cur_slot_), ubo_ring_.Capacity(),
                                                      static_cast<unsigned long long>(gva));
                                    }
                                }
                                he.gva = gva;
                                he.host_va = hva;
                                he.sz = hva ? sz : 0u;
                                he.state.store(want_ready, std::memory_order_release);
                                hsz = he.sz;
                                hit = true;
                                break;
                            }
                        }
                        while (cur_st == want_claim) {
                            _mm_pause();
                            cur_st = he.state.load(std::memory_order_acquire);
                        }
                        if (cur_st == want_ready && he.gva == gva) {
                            if (he.sz >= sz && he.host_va != 0) {
                                hva = he.host_va;
                                hsz = he.sz;
                                hit = true;
                                break;
                            }
                            // Existing slot holds a smaller prefix slice; keep probing to insert (gva, sz)
                            // so subsequent draws needing >= sz share one snapshot instead of re-copying.
                        }
                    }
                    if (!hit) {
                        void* dcpu = nullptr;
                        if (alloc_def_cb(sz, &dcpu, &hva)) {
                            copy_def_cb(gva, sz, static_cast<uint8_t*>(dcpu));
                            ++local_dcb_cnt;
                            hsz = sz;
                        } else {
                            static std::atomic<uint32_t> s_ubo_ovf2{0};
                            if (s_ubo_ovf2.fetch_add(1u, std::memory_order_relaxed) < 8u) {
                                platform::Log("ubo_ring: OVERFLOW(miss) need=%u used=%zu/%zu gva=0x%llx",
                                              sz, ubo_ring_.UsedBytesSlot(cur_slot_), ubo_ring_.Capacity(),
                                              static_cast<unsigned long long>(gva));
                            }
                        }
                    }
                    if (hva != 0) {
                        ce.host_va = hva;
                        ce.size = hsz;
                        blk->valid_mask[st] |= (1u << sl);
                        def_last_gva[st][sl] = gva;
                        def_last_hva[st][sl] = hva;
                        def_last_sz[st][sl] = hsz;
                        loc_dcb[lslot] = {gva, hva, hsz};
                    }
                }
            }
        }
        if (count) {
            const uint32_t first = indirect_draw_count_.fetch_add(count, std::memory_order_relaxed);
            if (first < kMaxIndirectDraws) {
                std::memcpy(indirect_draw_buf_ + first, indirect,
                            std::min(count, kMaxIndirectDraws - first) * sizeof(uint32_t));
            }
        }
    }
    if (local_dcb_cnt) job_def_cb_cnt_.fetch_add(local_dcb_cnt, std::memory_order_relaxed);
}

void ParallelRecorder::CopyVertexTransfers() {
    // 0. Copy dynamic vertex/index buffers (and async zero-fills) into vtx_ring_ in parallel across all 4 CCX-1 workers
    const uint32_t n_vtx = static_cast<uint32_t>(pending_vtx_copies_.size());
    bool did_nt_stream = false;
    for (;;) {
        const uint32_t base = next_vtx_cp_.fetch_add(8u, std::memory_order_relaxed);
        if (base >= n_vtx) break;
        const uint32_t end = (base + 8u < n_vtx) ? (base + 8u) : n_vtx;
        for (uint32_t idx = base; idx < end; ++idx) {
            const auto& vc = pending_vtx_copies_[idx];
            if (!vc.dst || vc.sz == 0) continue;
            if (vc.src == nullptr) {
                std::memset(vc.dst, 0, vc.sz);
                continue;
            }
#ifdef __AVX2__
            if (vc.sz >= 32768u) {
                // Non-temporal AVX2 streaming write avoids RFO write-allocates that evict Zen 2's 4 MiB L3
                uint8_t* dst = vc.dst;
                const uint8_t* src = vc.src;
                size_t rem = vc.sz;
                const uintptr_t mis = reinterpret_cast<uintptr_t>(dst) & 31u;
                if (mis != 0u) {
                    const size_t head = 32u - mis;
                    std::memcpy(dst, src, head);
                    dst += head;
                    src += head;
                    rem -= head;
                }
                while (rem >= 128u) {
                    __m256i v0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
                    __m256i v1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 32));
                    __m256i v2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 64));
                    __m256i v3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + 96));
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst), v0);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 32), v1);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 64), v2);
                    _mm256_stream_si256(reinterpret_cast<__m256i*>(dst + 96), v3);
                    src += 128;
                    dst += 128;
                    rem -= 128;
                }
                if (rem > 0u) std::memcpy(dst, src, rem);
                did_nt_stream = true;
                continue;
            }
#endif
            std::memcpy(vc.dst, vc.src, vc.sz);
        }
    }
    if (did_nt_stream) {
        _mm_sfence();
    }
}

void ParallelRecorder::RunWorkerCopyAndRefresh(Worker& w) {
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint32_t n_workers = active_workers_.load(std::memory_order_relaxed);
    const bool prof_w0 = job_prof_tex_ && (wid == 0u);
    if (prof_w0) job_prof_w0_ns_[0] = platform::NowNs();

    if (!pending_vtx_copies_.empty()) CopyVertexTransfers();
    if (prof_w0) job_prof_w0_ns_[1] = platform::NowNs();

    if (job_parallel_def_cb_) {
        CopyDeferredConstants(wid);
    } else {
        const uint32_t n_cb = static_cast<uint32_t>(deferred_cbufs_.size());
        for (;;) {
            const uint32_t base = next_def_cb_.fetch_add(16u, std::memory_order_relaxed);
            if (base >= n_cb) break;
            const uint32_t end = (base + 16u < n_cb) ? (base + 16u) : n_cb;
            for (uint32_t idx = base; idx < end; ++idx) {
                const auto& dc = deferred_cbufs_[idx];
                if (!dc.dst || dc.sz == 0) continue;
                uint32_t done = 0;
                while (done < dc.sz) {
                    uint64_t contig = 0;
                    const uint64_t cpu = tspan(dc.gva + done, &contig, wid, user);
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) break;
                    const uint32_t take = (dc.sz - done < contig) ? (dc.sz - done) : static_cast<uint32_t>(contig);
                    std::memcpy(dc.dst + done, fastmem + cpu, take);
                    done += take;
                }
                if (done < dc.sz) std::memset(dc.dst + done, 0, dc.sz - done);
            }
        }
    }
    if (prof_w0) job_prof_w0_ns_[2] = platform::NowNs();

    // 2. Refresh live small/medium read-only SSBOs in parallel using exact 4 KiB dirty-page tracking
    const uint32_t n_ssbo = static_cast<uint32_t>(ssbo_refresh_indices_.size());
    const bool has_dp = (guest_dirty_pages_ != nullptr);
    const bool no_hw_aliases = frame_hw_aliases_.empty();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    uint64_t local_copy = 0;
    uint64_t local_skip = 0;
    for (;;) {
        const uint32_t base_si = next_ssbo_ref_.fetch_add(8u, std::memory_order_relaxed);
        if (base_si >= n_ssbo) break;
        const uint32_t end_si = (base_si + 8u < n_ssbo) ? (base_si + 8u) : n_ssbo;
        for (uint32_t si = base_si; si < end_si; ++si) {
            auto& e = ssbo_entries_[ssbo_refresh_indices_[si]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            uint32_t copied_b = 0;
            uint32_t done = 0;
            while (done < e.size) {
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (done == 0 && tlb_ep != 0 && e.cached_tlb_epoch == tlb_ep) {
                    cpu = e.cached_cpu_va;
                    contig = e.cached_contig;
                } else {
                    cpu = tspan(e.guest_va + done, &contig, wid, user);
                    if (done == 0 && tlb_ep != 0) {
                        e.cached_cpu_va = cpu;
                        e.cached_contig = contig;
                        e.cached_tlb_epoch = tlb_ep;
                    }
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (e.size - done < 4096u) ? (e.size - done) : 4096u;
                    done += step;
                    continue;
                }
                const uint32_t take = (e.size - done < contig) ? (e.size - done) : static_cast<uint32_t>(contig);
                if (use_dp && !IsDirtyPageRange(cpu, take)) {
                    done += take;
                    continue;
                }
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        const uint32_t dp_rem =
                            cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                        const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                        off += (skip < take - off) ? skip : (take - off);
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + done + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + done + off, fastmem + caddr, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + done + off, fastmem + caddr, pg);
                        }
                        copied_b += pg;
                    }
                    off += pg;
                }
                done += take;
            }
            if (copied_b > 0u) {
                local_copy += copied_b;
                e.active_slot = static_cast<uint8_t>(next_s);
                e.last_upload_frame[next_s] = cur_frame;
                if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                e.clean_streak = 0;
            } else {
                local_skip += e.size;
                if (e.clean_streak < 1000u) ++e.clean_streak;
            }
            e.last_checked_frame = cur_frame;
        }
    }
    if (prof_w0) job_prof_w0_ns_[3] = platform::NowNs();

    // 3. 4-way parallel single-pass page-level dirty check + delta stage for large live RO SSBOs (>= 256 KiB)
    const uint32_t n_large = large_ssbo_count_;
    if (n_large > 0 && n_workers > 0) {
        for (uint32_t li = 0; li < n_large; ++li) {
            const auto& e = ssbo_entries_[large_ssbo_indices_[li]];
            const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
            const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
            const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
            const bool use_dp = has_dp && (e.last_checked_frame + 1u == cur_frame) &&
                                (e.last_upload_frame[cur_s] != 0u);
            const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
            uint8_t* next_ptr = pool_base + e.host_off[next_s];
            const uint32_t q0 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * wid) / n_workers);
            const uint32_t q1 = static_cast<uint32_t>((static_cast<uint64_t>(e.size) * (wid + 1u)) / n_workers);
            uint32_t pos = q0;
            bool slice_changed = false;
            while (pos < q1) {
                uint64_t contig = 0;
                const uint64_t cpu = tspan(e.guest_va + pos, &contig, wid, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
                    const uint32_t step = (q1 - pos < 4096u) ? (q1 - pos) : 4096u;
                    pos += step;
                    continue;
                }
                const uint32_t take = (q1 - pos < contig) ? (q1 - pos) : static_cast<uint32_t>(contig);
                uint32_t off = 0;
                while (off < take) {
                    const uint64_t caddr = cpu + off;
                    constexpr uint32_t kDpSkip = 32u * cpu::kDirtyPageSize;
                    if (use_dp && (caddr & (cpu::kDirtyPageSize - 1u)) == 0u && (take - off) >= kDpSkip) {
                        const uint32_t slot = static_cast<uint32_t>((caddr >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask);
                        if (slot + 32u <= cpu::kDirtyPageMask + 1u &&
                            (no_hw_aliases || (caddr + kDpSkip <= frame_hw_alias_min_) ||
                             (caddr >= frame_hw_alias_max_))) {
#ifdef __AVX2__
                            const __m256i v0 = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>((use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot));
                            const __m256i v = use_dirty_ring_
                                                  ? _mm256_or_si256(v0, _mm256_loadu_si256(
                                                                            reinterpret_cast<const __m256i*>(dp_prev_ + slot)))
                                                  : v0;
                            if (_mm256_testz_si256(v, v)) {
                                off += kDpSkip;
                                continue;
                            }
#else
                            uint64_t w0[4], w1[4]{};
                            std::memcpy(w0, (use_dirty_ring_ ? dp_cur_ : guest_dirty_pages_) + slot, 32);
                            if (use_dirty_ring_) std::memcpy(w1, dp_prev_ + slot, 32);
                            if (((w0[0] | w1[0]) | (w0[1] | w1[1]) | (w0[2] | w1[2]) | (w0[3] | w1[3])) == 0ull) {
                                off += kDpSkip;
                                continue;
                            }
#endif
                        }
                    }
                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                    if (use_dp && !IsDirtyPage(caddr)) {
                        off += pg;
                        continue;
                    }
                    if (e.last_upload_frame[cur_s] == 0u ||
                        std::memcmp(cur_ptr + pos + off, fastmem + caddr, pg) != 0) {
                        if (dbl) {
                            std::memcpy(next_ptr + pos + off, fastmem + caddr, pg);
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        } else {
                            StageSsboDelta(wid, e.host_off[cur_s] + pos + off, fastmem + caddr, pg);
                        }
                        local_copy += pg;
                        slice_changed = true;
                    }
                    off += pg;
                }
                pos += take;
            }
            if (slice_changed) {
                large_ssbo_changed_[li].store(1u, std::memory_order_relaxed);
            }
        }
        large_copy_done_.fetch_add(1u, std::memory_order_acq_rel);
        while (large_copy_done_.load(std::memory_order_acquire) < n_workers) {
            _mm_pause();
        }
        if (wid == 0u) {
            for (uint32_t li = 0; li < n_large; ++li) {
                auto& e = ssbo_entries_[large_ssbo_indices_[li]];
                const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
                if (large_ssbo_changed_[li].load(std::memory_order_relaxed) != 0u) {
                    const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
                    e.active_slot = static_cast<uint8_t>(next_s);
                    e.last_upload_frame[next_s] = cur_frame;
                    if (dbl) e.last_upload_frame[cur_s] = cur_frame;
                    e.clean_streak = 0;
                    e.last_checked_frame = cur_frame;
                } else {
                    if (e.clean_streak < 1000u) ++e.clean_streak;
                    e.last_checked_frame = cur_frame;
                    local_skip += e.size;
                }
            }
        }
    }
    if (local_copy) job_ssbo_copy_bytes_.fetch_add(local_copy, std::memory_order_relaxed);
    if (local_skip) job_ssbo_skip_bytes_.fetch_add(local_skip, std::memory_order_relaxed);
    if (prof_w0) job_prof_w0_ns_[4] = platform::NowNs();

    // 4. 4-way parallel dirty-row memcmp for active pitch-R8 HUD font atlases!
    if (dirty_pitch_count_ > 0 && n_workers > 0) {
        for (uint32_t fi = 0; fi < dirty_pitch_count_; ++fi) {
            const auto& job = dirty_pitch_jobs_[fi];
            const uint32_t y0 = (job.height * wid) / n_workers;
            const uint32_t y1 = (job.height * (wid + 1u)) / n_workers;
            uint32_t lmin = UINT32_MAX, lmax = 0u;
            TextureCache::CheckDirtyPitchR8Slice(job, y0, y1, &lmin, &lmax);
            if (lmin < lmax) {
                uint32_t cur_min = dirty_pitch_min_y_[fi].load(std::memory_order_relaxed);
                while (lmin < cur_min && !dirty_pitch_min_y_[fi].compare_exchange_weak(cur_min, lmin, std::memory_order_relaxed)) {}
                uint32_t cur_max = dirty_pitch_max_y_[fi].load(std::memory_order_relaxed);
                while (lmax > cur_max && !dirty_pitch_max_y_[fi].compare_exchange_weak(cur_max, lmax, std::memory_order_relaxed)) {}
            }
        }
    }
    if (prof_w0) job_prof_w0_ns_[5] = platform::NowNs();
}

void ParallelRecorder::RunWorkerResolveTextures(Worker& w) {
    // Aliasing consults the published offsets, never the ring bytes. Workers
    // can start descriptor resolution as soon as all transfers are claimed.
    // The dispatch join covers the final streaming stores and their sfences.
    if (!pending_vtx_copies_.empty()) CopyVertexTransfers();
    const uint8_t* fastmem = job_fastmem_;
    const auto tspan = job_translate_span_ts_;
    void* user = job_translate_user_;
    const uint32_t wid = w.id;
    const uint32_t cur_frame = job_cur_frame_;
    const uint64_t cur_rt_frame = static_cast<uint64_t>(cur_frame);
    const auto& passes = *cur_passes_;
    const auto& draws = *cur_draws_;
    auto& draw_res = *cur_draw_res_mut_;
    const uint32_t n = static_cast<uint32_t>(draws.size() < draw_res.size() ? draws.size() : draw_res.size());
    const uint64_t ubo_base = ubo_ring_.GpuBase();
    const uint8_t* ubo_cpu = ubo_ring_.MappedBase();
    const bool has_ssbo_hash = !ssbo_hash_.empty();

    auto translate_ro = [&](uint64_t gva) -> uint64_t {
        uint64_t dummy = 0;
        return tspan(gva, &dummy, wid, user);
    };
    auto find_ssbo_ro = [&](uint64_t ssbo_gva, uint32_t want_sz, bool is_written, uint32_t* out_sz) -> uint64_t {
        if (!has_ssbo_hash || ssbo_gva < 0x100000ull) return 0ull;
        if (want_sz < 256u) want_sz = 256u;
        if (want_sz > 32u * 1024u * 1024u) want_sz = 32u * 1024u * 1024u;
        uint64_t h = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
        h ^= h >> 33;
        size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        for (size_t pr = 0; pr < 64u; ++pr) {
            const int32_t idx = ssbo_hash_[slot];
            if (idx < 0) break;
            auto& e = ssbo_entries_[static_cast<size_t>(idx)];
            if (e.guest_va == ssbo_gva) {
                if (is_written && (!e.gpu_written || e.last_presync_frame != cur_frame)) return 0ull;
                if (!e.gpu_written && (want_sz > e.size || e.last_checked_frame != cur_frame)) return 0ull;
                e.TouchFromWorker(cur_frame);
                if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                    gw_small_reactivated_.store(true, std::memory_order_relaxed);
                }
                if (is_written && e.gpu_written &&
                    __atomic_load_n(&e.last_gpu_write_frame, __ATOMIC_RELAXED) != cur_frame) {
                    __atomic_store_n(&e.last_gpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                }
                const uint32_t ret_s = e.gpu_written ? 0u : ((e.host_va[e.active_slot] != 0) ? e.active_slot : 0u);
                if (out_sz) *out_sz = e.size;
                return e.host_va[ret_s];
            }
            slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        }
        // Sub-range aliasing into immutable GPU-written ranges (both RO and pre-synced RW!)
        // and large RO pools (eliminates hundreds of serial-fallback draws per frame with zero mutations!)
        if (!gpu_written_ranges_.empty() && ssbo_gva >= gpu_written_min_g_ && ssbo_gva < gpu_written_max_e_) {
            const auto& gss = gpu_written_ranges_;
            size_t lo = 0, hi = gss.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (gss[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t idx = lo; idx < gss.size(); ++idx) {
                const auto& r = gss[idx];
                if (r.gva > ssbo_gva) break;
                // The range index may have been built before this frame's PreSync.
                if (r.entry_idx >= ssbo_entries_.size()) continue;
                auto& re = ssbo_entries_[r.entry_idx];
                if (ssbo_gva < r.end && (!is_written || re.last_presync_frame == cur_frame)) {
                    const uint64_t off = ssbo_gva - r.gva;
                    const uint32_t avail = static_cast<uint32_t>(r.end - ssbo_gva);
                    if (avail >= want_sz || (want_sz == 65536u && off < 4096u && avail >= 256u)) {
                        if (re.UsesLargeShadow()) {
                            const uint32_t chk_sz = (want_sz <= 524288u) ? ((want_sz < avail) ? want_sz : avail) : 4096u;
                            if (!re.large_shadow || !re.large_shadow->HasRange(off, chk_sz, re.size)) {
                                return 0ull; // one-time serial fallback to seed sparse 4 KiB shadow pages
                            }
                        }
                        re.TouchFromWorker(cur_frame);
                        if (is_written &&
                            __atomic_load_n(&re.last_gpu_write_frame, __ATOMIC_RELAXED) != cur_frame) {
                            __atomic_store_n(&re.last_gpu_write_frame, cur_frame, __ATOMIC_RELAXED);
                        }
                        if (out_sz) *out_sz = avail;
                        return r.hva + off;
                    }
                }
            }
        }
        if (!is_written) {
            for (const uint32_t ridx : large_ro_ssbo_indices_) {
                auto& e = ssbo_entries_[ridx];
                if (e.gpu_written || e.size < 4u * 1024u * 1024u) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    if (avail >= want_sz) {
                        if (e.last_checked_frame != cur_frame) return 0ull;
                        e.TouchFromWorker(cur_frame);
                if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                    gw_small_reactivated_.store(true, std::memory_order_relaxed);
                }
                        const uint32_t ret_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                        if (out_sz) *out_sz = avail;
                        return e.host_va[ret_s] + off;
                    }
                }
            }
        }
        return 0ull;
    };

    WorkerTicSlot* const l_tic = worker_tic_[wid].data();
    SharedTicSlot* const s_tic = shared_tic_.get();
    WorkerTscSlot* const l_tsc = worker_tsc_[wid].data();
    WorkerSsboSlot* const l_ssbo = worker_ssbo_[wid].data();
    WorkerBindSetSlot* const l_bset = worker_bset_[wid];
    WorkerBindSetSlot* const l_sbset = worker_ssbo_bset_[wid];
    WorkerBindSetSlot* const l_tbset = worker_tex_bset_[wid];
    const uint32_t epoch = worker_tex_epoch_;
    const uint32_t s_tic_claim = (epoch << 2) | 1u;
    const uint32_t s_tic_ready = (epoch << 2) | 2u;
    uint64_t l_tic_pool_va = 0ull;
    const bool gw_bloom_all = gpu_written_bloom_all_;
    const bool allow_bset_cache = (capture_reads_ == nullptr);

    auto match_cbufs = [&](const DrawResources& a, const DrawResources& b, const uint32_t mask[3]) -> bool {
        const DrawCbufBlock* ab = a.cbufs;
        const DrawCbufBlock* bb = b.cbufs;
        if (ab == bb) return true;
        if (ab == nullptr || bb == nullptr) {
            const DrawCbufBlock* nb = ab ? ab : bb;
            for (uint32_t st = 0; st < 3u; ++st) {
                if ((nb->present_mask[st] & mask[st]) != 0u) return false;
            }
            return true;
        }
        for (uint32_t st = 0; st < 3u; ++st) {
            uint32_t m = mask[st];
            if (m == 0u) continue;
            if (((ab->guest_mask[st] ^ bb->guest_mask[st]) & m) != 0u) return false;
            const uint32_t am = ab->present_mask[st] & m;
            const uint32_t bm = bb->present_mask[st] & m;
            if (am != bm) return false;
            m = am;
            while (m != 0u) {
                const uint32_t sl = static_cast<uint32_t>(__builtin_ctz(m));
                m &= m - 1u;
                const uint32_t bit = 1u << sl;
                const auto& ace = ab->Entry(st, sl);
                const auto& bce = bb->Entry(st, sl);
                const bool a_ring = ((ab->valid_mask[st] & bit) != 0u) && (ace.host_va >= ubo_base);
                const bool b_ring = ((bb->valid_mask[st] & bit) != 0u) && (bce.host_va >= ubo_base);
                if (a_ring != b_ring) return false;
                if (a_ring) {
                    if (ace.host_va != bce.host_va || ace.size != bce.size) return false;
                }
                if ((ab->guest_mask[st] & bit) != 0u && ace.guest_va != bce.guest_va) {
                    return false;
                }
            }
        }
        return true;
    };

    uint64_t last_tic_pool_va = 0, last_tic_pool_cpu = 0, last_tic_pool_contig = 0;
    uint64_t last_tsc_pool_va = 0, last_tsc_pool_cpu = 0, last_tsc_pool_contig = 0;
    uint32_t last_pid = 0;
    const shader::CompiledPipeline* last_cp = nullptr;
    uint64_t last_gw_vb_va[kMaxVbStreams]{};
    const GpuSsboRange* last_gw_vb_r[kMaxVbStreams]{};
    uint64_t last_gw_ib_va = 0;
    const GpuSsboRange* last_gw_ib_r = nullptr;
    uint32_t prev_ok_di = UINT32_MAX;
    uint32_t prev_ok_pid = 0;
    uint32_t prev_ok_pass = UINT32_MAX;
    bool prev_ok_wd = false;
    uint32_t prev_ok_live_flags = 0;
    auto is_depth_pool_tex = [&](const CachedTexture* t) -> bool {
        return t != nullptr && t >= &depth_pool_[0].tex && t <= &depth_pool_[kMaxDepthSlots - 2u].tex_array;
    };

    static const CachedTexture* const kUnmappedTexSentinel =
        reinterpret_cast<const CachedTexture*>(static_cast<uintptr_t>(1u));

    const uint32_t tex_chunk = (n >= 512u) ? 64u : 32u;
    for (;;) {
        const uint32_t base = next_tex_draw_.fetch_add(tex_chunk, std::memory_order_relaxed);
        if (base >= n) break;
        const uint32_t end = (base + tex_chunk < n) ? (base + tex_chunk) : n;
        if (pending_vb_assign_fn_ != nullptr) {
            pending_vb_assign_fn_(base, end, pending_vb_assign_user_);
        }
        for (uint32_t di = base; di < end; ++di) {
            const auto& d = draws[di];
            auto& dr = draw_res[di];
            uint32_t db_cnt = 0u;
            DrawBoundSlot* const db = MutableDrawBoundsFor(di, &db_cnt);
            if (d.pipeline_id == 0) continue;
            const shader::CompiledPipeline* cp = (d.pipeline_id == last_pid)
                                                     ? last_cp
                                                     : pipe_cache_.FindById(d.pipeline_id);
            last_pid = d.pipeline_id;
            last_cp = cp;
            if (cp == nullptr) continue;

            // Parallel per-draw VB/IB aliasing to GPU-written SSBOs (cbuf GW-aliasing runs once per unique DrawCbufBlock!)
            if (!gpu_written_ranges_.empty()) {
                const uint64_t min_g = gpu_written_min_g_;
                const uint64_t max_e = gpu_written_max_e_;
                const uint64_t ssbo_base = ssbo_pool_.GpuBase();
                uint32_t vm = dr.vb_valid_mask;
                if (vm != 0u) {
                    const bool has_bias = (dr.vb_vertex_bias > 0);
                    const DrawRenderState* st_vb = has_bias ? &dr.State() : nullptr;
                    while (vm != 0u) {
                        const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                        vm &= vm - 1u;
                        const uint64_t vb_bias_b =
                            (has_bias && (st_vb->vb_instanced_mask & (1u << s)) == 0u)
                                ? (static_cast<uint64_t>(dr.vb_vertex_bias) * st_vb->vb_stride[s])
                                : 0ull;
                        const uint64_t vgva = dr.vb_gpu_va[s] + vb_bias_b;
                        const GpuSsboRange* r = nullptr;
                        if (vgva == last_gw_vb_va[s]) {
                            r = last_gw_vb_r[s];
                        } else {
                            if (vgva >= min_g && vgva < max_e &&
                                (gw_bloom_all || GwBloomMayContain(gpu_written_bloom_, vgva & ~0xFFFFull))) {
                                r = FindCoveringGpuWrittenRange(vgva, 4u);
                            }
                            last_gw_vb_va[s] = vgva;
                            last_gw_vb_r[s] = r;
                        }
                        if (r != nullptr && r->hva >= ssbo_base) {
                            ssbo_entries_[r->entry_idx].TouchFromWorker(cur_frame);
                            dr.host_vb_off[s] = (r->hva - ssbo_base) + (vgva - r->gva);
                            dr.vb_in_ssbo_mask |= static_cast<uint16_t>(1u << s);
                        }
                    }
                }
                if (dr.indexed && dr.indirect_gpu_va == 0 && dr.ib_gpu_va != 0) {
                    const uint32_t isz = (dr.ib_format == 2u) ? 4u : ((dr.ib_format == 0u) ? 1u : 2u);
                    const uint64_t ib_va = dr.ib_gpu_va + static_cast<uint64_t>(dr.ib_first) * isz;
                    const GpuSsboRange* r = nullptr;
                    if (ib_va == last_gw_ib_va) {
                        r = last_gw_ib_r;
                    } else {
                        if (ib_va >= min_g && ib_va < max_e &&
                            (gw_bloom_all || GwBloomMayContain(gpu_written_bloom_, ib_va & ~0xFFFFull))) {
                            r = FindCoveringGpuWrittenRange(ib_va, 4u);
                        }
                        last_gw_ib_va = ib_va;
                        last_gw_ib_r = r;
                    }
                    if (r != nullptr && !r->xfb_only && r->hva >= ssbo_base) {
                        ssbo_entries_[r->entry_idx].TouchFromWorker(cur_frame);
                        dr.host_ib_off = (r->hva - ssbo_base) + (ib_va - r->gva);
                        dr.ib_in_ssbo = true;
                    }
                }
            }
            if (dr.tic_pool_va != last_tic_pool_va) {
                last_tic_pool_va = dr.tic_pool_va;
                last_tic_pool_contig = 0;
                last_tic_pool_cpu = (dr.tic_pool_va != 0)
                                        ? tspan(dr.tic_pool_va, &last_tic_pool_contig, wid, user)
                                        : 0ull;
            }
            if (dr.tsc_pool_va != last_tsc_pool_va) {
                last_tsc_pool_va = dr.tsc_pool_va;
                last_tsc_pool_contig = 0;
                last_tsc_pool_cpu = (dr.tsc_pool_va != 0)
                                        ? tspan(dr.tsc_pool_va, &last_tsc_pool_contig, wid, user)
                                        : 0ull;
            }
            const uint64_t tic_pool_cpu = last_tic_pool_cpu;
            const bool has_tic_pool = (tic_pool_cpu >= 0x100000ull && tic_pool_cpu < 0x4000000000ull);
            const bool has_tsc_pool = (last_tsc_pool_cpu >= 0x100000ull && last_tsc_pool_cpu < 0x4000000000ull);
            auto read_tic_w = [&](uint32_t tidx, uint32_t out_tic[8]) -> bool {
                const uint64_t off = static_cast<uint64_t>(tidx) * 32ull;
                const uint64_t ecpu = (off + 32ull <= last_tic_pool_contig)
                                          ? (tic_pool_cpu + off)
                                          : ((dr.tic_pool_va != 0) ? translate_ro(dr.tic_pool_va + off) : 0ull);
                if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
                if (capture_reads_) capture_reads_->Observe(ecpu, 32);
                std::memcpy(out_tic, fastmem + ecpu, 32);
                return true;
            };
            auto read_tsc_w = [&](uint32_t sidx, uint32_t out_tsc[8]) -> bool {
                const uint64_t off = static_cast<uint64_t>(sidx) * 32ull;
                const uint64_t ecpu = (off + 32ull <= last_tsc_pool_contig)
                                          ? (last_tsc_pool_cpu + off)
                                          : ((dr.tsc_pool_va != 0) ? translate_ro(dr.tsc_pool_va + off) : 0ull);
                if (ecpu < 0x100000ull || ecpu >= 0x4000000000ull) return false;
                std::memcpy(out_tsc, fastmem + ecpu, 32);
                return true;
            };
            const uint64_t cur_pass_rt = (d.pass_index < passes.size()) ? passes[d.pass_index].rt_va : 0ull;
            const bool draw_writes_depth = ((d.draw_flags & 2u) != 0u) && ((d.draw_flags & 4u) != 0u);
            const uint64_t cur_pass_zeta = (draw_writes_depth && d.pass_index < passes.size())
                                               ? passes[d.pass_index].zeta_va
                                               : 0ull;
            auto is_cur_pass_rt = [&](uint64_t gva) -> bool {
                if (gva == 0ull || d.pass_index >= passes.size()) return false;
                if (gva == cur_pass_rt) return true;
                const auto& pb_chk = passes[d.pass_index];
                const uint32_t rc = (pb_chk.rt_count <= 8u) ? pb_chk.rt_count : 8u;
                for (uint32_t ri = 0u; ri < rc; ++ri) {
                    if (pb_chk.rt_vas[ri] == gva) return true;
                }
                return false;
            };

            if (db == nullptr || (cp->ssbo_binding_indices.empty() && cp->tex_binding_indices.empty())) {
                continue;
            }
            uint64_t ssbo_bset_h = 0;
            uint64_t tex_bset_h = 0;
            uint64_t all_bset_h = 0;
            bool ssbo_cached = false;
            bool tex_cached = false;
            uint32_t draw_live_flags = 0u; // bit 0 = live surf, bit 1 = depth_pool tex
            const bool can_ssbo_cache = allow_bset_cache && !cp->ssbo_binding_indices.empty() && !cp->has_ssbo_handle_program;
            const bool can_tex_cache = allow_bset_cache && !cp->tex_binding_indices.empty() &&
                                       !cp->ssbo_binding_indices.empty() && !cp->has_ssbo_handle_program;
            auto copy_tex_slots = [&](const DrawBoundSlot* cdb) {
                for (uint8_t bi_u8 : cp->tex_binding_indices) db[bi_u8] = cdb[bi_u8];
                if (__builtin_expect(cp->extra_array_slot_count > 0u, 0)) {
                    const size_t base_nb = (cp->bindings.size() < 128u) ? cp->bindings.size() : 128u;
                    const size_t extra = (db_cnt > base_nb)
                                             ? std::min<size_t>(cp->extra_array_slot_count, db_cnt - base_nb)
                                             : 0u;
                    if (extra > 0u) std::memcpy(db + base_nb, cdb + base_nb, extra * sizeof(DrawBoundSlot));
                }
            };
            if (allow_bset_cache && prev_ok_di != UINT32_MAX && d.pipeline_id == prev_ok_pid &&
                ((prev_ok_live_flags & 1u) == 0u || (prev_ok_pass == d.pass_index && prev_ok_wd == draw_writes_depth))) {
                const auto& cdr = draw_res[prev_ok_di];
                if (cdr.tic_pool_va == dr.tic_pool_va && cdr.tsc_pool_va == dr.tsc_pool_va &&
                    match_cbufs(dr, cdr, cp->binding_cbuf_mask)) {
                    const DrawBoundSlot* const cdb = DrawBoundsFor(prev_ok_di);
                    for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                    copy_tex_slots(cdb);
                    if (!draw_writes_depth && (prev_ok_live_flags & 2u) != 0u &&
                        d.pass_index < pass_has_depth_sample_.size()) {
                        __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                    }
                    continue;
                }
            }
            if (allow_bset_cache) {
                const uint64_t pid_h = static_cast<uint64_t>(d.pipeline_id) * 0x9e3779b97f4a7c15ull;
                const uint64_t pool_h = (dr.tic_pool_va * 0x517cc1b727220a95ull) ^
                                        (dr.tsc_pool_va * 0x2545f4914f6cdd1dull);
                all_bset_h = pid_h ^ pool_h;
                if (const DrawCbufBlock* blk = dr.cbufs) {
                    const DrawCbufEntry* entries = blk->Entries();
                    const uint32_t cnt = blk->count;
                    for (uint32_t ei = 0; ei < cnt; ++ei) {
                        const auto& ce = entries[ei];
                        const uint32_t st = ce.stage;
                        const uint32_t bit = 1u << ce.slot;
                        if ((cp->binding_cbuf_mask[st] & bit) == 0u) continue;
                        const bool ring = ((blk->valid_mask[st] & bit) != 0u) && (ce.host_va >= ubo_base);
                        const uint64_t v = ring ? (ce.host_va ^ (static_cast<uint64_t>(ce.size) << 40))
                                                : (((blk->guest_mask[st] & bit) != 0u) ? ce.guest_va : 0ull);
                        const uint64_t term = v + (static_cast<uint64_t>((st << 5) | ce.slot) << 56);
                        all_bset_h = (all_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                    }
                }
                all_bset_h ^= all_bset_h >> 33;
                const auto& bs = l_bset[all_bset_h & (kWorkerBindSetSlots - 1u)];
                if ((bs.epoch_flags >> 2) == epoch && bs.hash == all_bset_h) {
                    const uint32_t cdi = bs.draw_idx;
                    const uint8_t bs_live = static_cast<uint8_t>(bs.epoch_flags & 3u);
                    const auto& cd = draws[cdi];
                    const auto& cdr = draw_res[cdi];
                    const bool cd_wd = ((cd.draw_flags & 2u) != 0u) && ((cd.draw_flags & 4u) != 0u);
                    if (cd.pipeline_id == d.pipeline_id &&
                        ((bs_live & 1u) == 0u || (cd.pass_index == d.pass_index && cd_wd == draw_writes_depth)) &&
                        cdr.tic_pool_va == dr.tic_pool_va &&
                        cdr.tsc_pool_va == dr.tsc_pool_va &&
                        match_cbufs(dr, cdr, cp->binding_cbuf_mask)) {
                        const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                        for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                        copy_tex_slots(cdb);
                        if (!draw_writes_depth && (bs_live & 2u) != 0u &&
                            d.pass_index < pass_has_depth_sample_.size()) {
                            __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                        }
                        prev_ok_di = cdi;
                        prev_ok_pid = d.pipeline_id;
                        prev_ok_pass = d.pass_index;
                        prev_ok_wd = draw_writes_depth;
                        prev_ok_live_flags = bs_live;
                        continue;
                    }
                }
                if (can_ssbo_cache || can_tex_cache) {
                    ssbo_bset_h = pid_h;
                    tex_bset_h = pid_h ^ pool_h;
                    if (const DrawCbufBlock* blk = dr.cbufs) {
                        const DrawCbufEntry* entries = blk->Entries();
                        const uint32_t cnt = blk->count;
                        for (uint32_t ei = 0; ei < cnt; ++ei) {
                            const auto& ce = entries[ei];
                            const uint32_t st = ce.stage;
                            const uint32_t bit = 1u << ce.slot;
                            if ((cp->binding_cbuf_mask[st] & bit) == 0u) continue;
                            const bool ring = ((blk->valid_mask[st] & bit) != 0u) && (ce.host_va >= ubo_base);
                            const uint64_t v = ring ? (ce.host_va ^ (static_cast<uint64_t>(ce.size) << 40))
                                                    : (((blk->guest_mask[st] & bit) != 0u) ? ce.guest_va : 0ull);
                            const uint64_t term = v + (static_cast<uint64_t>((st << 5) | ce.slot) << 56);
                            if (can_ssbo_cache && (cp->ssbo_cbuf_mask[st] & bit) != 0u) {
                                ssbo_bset_h = (ssbo_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                            }
                            if (can_tex_cache && (cp->tex_cbuf_mask[st] & bit) != 0u) {
                                tex_bset_h = (tex_bset_h ^ term) * 0x9e3779b97f4a7c15ull;
                            }
                        }
                    }
                    ssbo_bset_h ^= ssbo_bset_h >> 33;
                    tex_bset_h ^= tex_bset_h >> 33;
                }
                if (can_ssbo_cache) {
                    const auto& sbs = l_sbset[ssbo_bset_h & (kWorkerBindSetSlots - 1u)];
                    if ((sbs.epoch_flags >> 2) == epoch && sbs.hash == ssbo_bset_h) {
                        const uint32_t cdi = sbs.draw_idx;
                        const auto& cd = draws[cdi];
                        const auto& cdr = draw_res[cdi];
                        if (cd.pipeline_id == d.pipeline_id && match_cbufs(dr, cdr, cp->ssbo_cbuf_mask)) {
                            const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                            for (uint8_t bi_u8 : cp->ssbo_binding_indices) db[bi_u8] = cdb[bi_u8];
                            ssbo_cached = true;
                        }
                    }
                }
                if (can_tex_cache) {
                    const auto& tbs = l_tbset[tex_bset_h & (kWorkerBindSetSlots - 1u)];
                    if ((tbs.epoch_flags >> 2) == epoch && tbs.hash == tex_bset_h) {
                        const uint32_t cdi = tbs.draw_idx;
                        const uint8_t tbs_live = static_cast<uint8_t>(tbs.epoch_flags & 3u);
                        const auto& cd = draws[cdi];
                        const auto& cdr = draw_res[cdi];
                        const bool cd_wd = ((cd.draw_flags & 2u) != 0u) && ((cd.draw_flags & 4u) != 0u);
                        if (cd.pipeline_id == d.pipeline_id &&
                            ((tbs_live & 1u) == 0u || (cd.pass_index == d.pass_index && cd_wd == draw_writes_depth)) &&
                            cdr.tic_pool_va == dr.tic_pool_va &&
                            cdr.tsc_pool_va == dr.tsc_pool_va &&
                            match_cbufs(dr, cdr, cp->tex_cbuf_mask)) {
                            const DrawBoundSlot* const cdb = DrawBoundsFor(cdi);
                            copy_tex_slots(cdb);
                            tex_cached = true;
                            draw_live_flags |= tbs_live;
                        }
                    }
                }
            }

            uint64_t stage_ssbo_gva[3][kMaxShaderBindings];
            uint32_t stage_ssbo_cnt[3]{};
            uint8_t need_serial = 0u;
            uint32_t cached_cb_key = UINT32_MAX;
            const uint8_t* cached_cb_ptr = nullptr;
            uint32_t cached_cb_sz = 0;

            const DrawCbufBlock* const dr_cb = dr.cbufs;
            if (!ssbo_cached) {
                for (uint8_t bi_u8 : cp->ssbo_binding_indices) {
                    const size_t bi = bi_u8;
                    const auto& b = cp->bindings[bi];
                    db[bi] = {0ull, 0ull};
                    if (dr_cb == nullptr || b.cbuf_index >= 18u) continue;
                    const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                    uint64_t ssbo_gva = 0, ssbo_sz_raw = 0;
                    const uint32_t cb_bit = 1u << b.cbuf_index;
                    if ((dr_cb->present_mask[st_idx] & cb_bit) != 0u) {
                        const auto& ce = dr_cb->Entry(st_idx, b.cbuf_index);
                        if ((dr_cb->valid_mask[st_idx] & cb_bit) != 0u &&
                            ce.host_va >= ubo_base && b.cbuf_offset + 8u <= ce.size) {
                            const uint64_t roff = ce.host_va - ubo_base;
                            std::memcpy(&ssbo_gva, ubo_cpu + roff + b.cbuf_offset, 8);
                            if (b.cbuf_offset + 16u <= ce.size) {
                                std::memcpy(&ssbo_sz_raw, ubo_cpu + roff + b.cbuf_offset + 8u, 8);
                            }
                        } else if ((dr_cb->guest_mask[st_idx] & cb_bit) != 0u && ce.guest_va != 0ull) {
                            const uint64_t cb_cpu = translate_ro(ce.guest_va);
                            if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                std::memcpy(&ssbo_gva, fastmem + cb_cpu + b.cbuf_offset, 8);
                                std::memcpy(&ssbo_sz_raw, fastmem + cb_cpu + b.cbuf_offset + 8u, 8);
                            }
                        }
                    }
                    ssbo_gva &= 0xFFFFFFFFFFull;
                    if (ssbo_gva >= 0x100000ull && b.indirect_offset != 0xFFFFFFFFu) {
                        const uint64_t h_cpu = translate_ro(ssbo_gva + b.indirect_offset);
                        if (h_cpu >= 0x100000ull && h_cpu < 0x4000000000ull) {
                            std::memcpy(&ssbo_gva, fastmem + h_cpu, 8);
                            ssbo_gva &= 0xFFFFFFFFFFull;
                            ssbo_sz_raw = 0;
                        } else {
                            ssbo_gva = 0;
                        }
                    }
                    ssbo_gva &= ~15ull;
                    if (stage_ssbo_cnt[st_idx] < kMaxShaderBindings) stage_ssbo_gva[st_idx][stage_ssbo_cnt[st_idx]++] = ssbo_gva;
                    if (ssbo_gva >= 0x100000ull) {
                        uint32_t want_sz = 65536u;
                        if (ssbo_sz_raw >= 16u && ssbo_sz_raw <= 32u * 1024u * 1024u) {
                            want_sz = static_cast<uint32_t>(ssbo_sz_raw);
                        } else if (ssbo_sz_raw > 32u * 1024u * 1024u && ssbo_sz_raw <= 256ull * 1024u * 1024u) {
                            want_sz = 32u * 1024u * 1024u;
                        }
                        const uint32_t ss = static_cast<uint32_t>((((ssbo_gva >> 4) * 0x9e3779b9u) >> 21) & (kWorkerSsboSlots - 1u));
                        if (l_ssbo[ss].epoch == epoch && l_ssbo[ss].gva == ssbo_gva &&
                            l_ssbo[ss].wr >= (b.is_written ? 1u : 0u) && l_ssbo[ss].hsz >= want_sz) {
                            db[bi] = {l_ssbo[ss].hva, l_ssbo[ss].hsz};
                        } else {
                            uint32_t hsz = 0;
                            const uint64_t hva = find_ssbo_ro(ssbo_gva, want_sz, b.is_written, &hsz);
                            if (hva == 0ull) {
                                if (!b.is_written) {
                                    const uint64_t scpu = translate_ro(ssbo_gva);
                                    if (scpu < 0x100000ull || scpu >= 0x4000000000ull) continue;
                                }
                                need_serial = 2u;
                                break;
                            }
                            db[bi] = {hva, hsz};
                            l_ssbo[ss] = {ssbo_gva, hva, hsz, epoch, static_cast<uint8_t>(b.is_written ? 1u : 0u)};
                        }
                    }
                }
                if (need_serial == 0u && can_ssbo_cache) {
                    l_sbset[ssbo_bset_h & (kWorkerBindSetSlots - 1u)] = {ssbo_bset_h, di, epoch << 2};
                }
            }

            if (need_serial == 0u && !tex_cached) for (uint8_t bi_u8 : cp->tex_binding_indices) {
                const size_t bi = bi_u8;
                const auto& b = cp->bindings[bi];
                const uint32_t arr_cnt =
                    (b.type == 2u && b.count > 1u && bi < cp->binding_array_base.size() && cp->binding_array_base[bi] != 0u)
                        ? ((b.count <= 256u) ? b.count : 256u)
                        : 1u;
                const uint32_t arr_base = (arr_cnt > 1u) ? cp->binding_array_base[bi] : 0u;
                db[bi] = {0ull, 0ull};
                for (uint32_t ai = 1u; ai < arr_cnt; ++ai) {
                    if (arr_base + (ai - 1u) < db_cnt) db[arr_base + (ai - 1u)] = {0ull, 0ull};
                }
                if (!has_tic_pool || b.cbuf_index >= 18u) continue;
                const uint32_t st_idx = (b.stage_mask & 8u) ? 2u : ((b.stage_mask & 2u) ? 1u : 0u);
                auto read_cb_u32 = [&](uint32_t cidx, uint32_t coff, bool* ok_out) -> uint32_t {
                    uint32_t v = 0;
                    if (cidx < 18u) {
                        const uint32_t cb_key = (st_idx << 5) | cidx;
                        if (cb_key == cached_cb_key && cached_cb_ptr != nullptr && coff + 4u <= cached_cb_sz) {
                            std::memcpy(&v, cached_cb_ptr + coff, 4);
                            if (ok_out) *ok_out = true;
                            return v;
                        }
                        const uint32_t cbit = 1u << cidx;
                        if (dr_cb != nullptr && (dr_cb->present_mask[st_idx] & cbit) != 0u) {
                            const auto& ce = dr_cb->Entry(st_idx, cidx);
                            if ((dr_cb->valid_mask[st_idx] & cbit) != 0u &&
                                ce.host_va >= ubo_base && coff + 4u <= ce.size) {
                                const uint8_t* ptr = ubo_cpu + (ce.host_va - ubo_base);
                                cached_cb_key = cb_key;
                                cached_cb_ptr = ptr;
                                cached_cb_sz = ce.size;
                                std::memcpy(&v, ptr + coff, 4);
                                if (ok_out) *ok_out = true;
                            } else if ((dr_cb->guest_mask[st_idx] & cbit) != 0u && ce.guest_va != 0ull) {
                                const uint64_t cb_cpu = translate_ro(ce.guest_va + coff);
                                if (cb_cpu >= 0x100000ull && cb_cpu < 0x4000000000ull) {
                                    std::memcpy(&v, fastmem + cb_cpu, 4);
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
                    struct HpCtxW {
                        const decltype(read_cb_u32)* rc;
                        const uint64_t* ssbos;
                        uint32_t ssbo_cnt;
                        const uint8_t* fm;
                        TranslateSpanWorkerFn ts;
                        uint32_t w;
                        void* u;
                    } hctx{&read_cb_u32, stage_ssbo_gva[st_idx], stage_ssbo_cnt[st_idx], fastmem, tspan, wid, user};
                    handle = shader::EvalSwitch2HandleProgram(
                        cp->handle_programs[b.handle_program],
                        [](uint32_t ci, uint32_t co, void* u) -> uint32_t {
                            return (*static_cast<HpCtxW*>(u)->rc)(ci, co, nullptr);
                        },
                        [](uint32_t sb, uint32_t off, void* u) -> uint32_t {
                            const auto* c = static_cast<HpCtxW*>(u);
                            if (sb >= c->ssbo_cnt || c->ssbos[sb] < 0x100000ull) return 0u;
                            uint64_t dummy = 0;
                            const uint64_t cpu = c->ts(c->ssbos[sb] + off, &dummy, c->w, c->u);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull) return 0u;
                            uint32_t v = 0;
                            std::memcpy(&v, c->fm + cpu, 4);
                            return v;
                        },
                        &hctx, ai);
                    got_handle = (handle != 0u);
                } else {
                    const uint32_t elem_off = (arr_cnt > 1u)
                                                  ? shader::DescriptorArrayElementOffset(b.cbuf_offset, ai, b.size_shift)
                                                  : b.cbuf_offset;
                    const uint32_t prim = read_cb_u32(b.cbuf_index, elem_off, &got_handle);
                    handle = prim << b.shift_left;
                    if (b.has_secondary) {
                        const uint32_t sec = read_cb_u32(b.sec_cbuf_index, b.sec_cbuf_offset, nullptr);
                        handle |= (sec << b.sec_shift_left);
                    }
                }
                if (!got_handle) continue;
                const uint32_t tic_idx = handle & 0xFFFFFu;
                if (tic_idx == 0 || tic_idx >= 1048576u) continue;
                if (b.type == 4u || b.type == 5u) {
                    uint32_t tic[8]{};
                    if (!read_tic_w(tic_idx, tic)) continue;
                    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, b.img_format, b.type == 5u);
                    uint32_t hsz = 0;
                    const uint64_t hva = find_ssbo_ro(tb.gva, tb.want_sz, b.type == 5u, &hsz);
                    if (hva == 0ull) { need_serial = 4u; break; }
                    const uint32_t eff_sz = ClampTexelBufferRange(hsz, tb.byte_size, tb.bpp);
                    out_slot = {hva, (static_cast<uint64_t>(static_cast<uint32_t>(tb.vk_fmt)) << 32) |
                                     static_cast<uint64_t>(eff_sz)};
                    continue;
                }
                const uint32_t tsc_idx = (handle >> 20) & 0xFFFu;
                if (tsc_idx > 0 && has_tsc_pool) {
                    const uint32_t ss = tsc_idx & 511u;
                    if (l_tsc[ss].epoch == epoch && l_tsc[ss].pool_va == dr.tsc_pool_va && l_tsc[ss].tsc_idx == tsc_idx) {
                        out_slot.b = l_tsc[ss].sampler;
                    } else {
                        uint32_t tsc[8]{};
                        if (read_tsc_w(tsc_idx, tsc)) {
                            const VkSampler s = tex_cache_.FindSampler(tsc);
                            if (s == VK_NULL_HANDLE) { need_serial = 3u; break; }
                            const uint64_t sh = reinterpret_cast<uint64_t>(s);
                            out_slot.b = sh;
                            l_tsc[ss] = {dr.tsc_pool_va, tsc_idx, epoch, sh};
                        }
                    }
                }
                if (l_tic_pool_va == 0ull) l_tic_pool_va = dr.tic_pool_va;
                const bool use_l_tic = (dr.tic_pool_va == l_tic_pool_va);
                const uint32_t tic_key = tic_idx | ((b.tex_type == 3u) ? (1u << 20) : 0u);
                const uint32_t ts = (tic_idx ^ ((b.tex_type == 3u) ? (kWorkerTicSlots >> 1) : 0u)) & (kWorkerTicSlots - 1u);
                const uint32_t shs = (tic_idx ^ ((b.tex_type == 3u) ? (kSharedTicSlots >> 1) : 0u)) & (kSharedTicSlots - 1u);
                auto publish_tic = [&](const CachedTexture* tex_p, uint8_t live_f) {
                    if (use_l_tic) l_tic[ts] = {tic_key, (epoch << 1) | (live_f & 1u), tex_p};
                    if (s_tic != nullptr) {
                        auto& sh = s_tic[shs];
                        uint32_t cur_st = sh.state.load(std::memory_order_relaxed);
                        if ((cur_st >> 2) != epoch &&
                            sh.state.compare_exchange_strong(cur_st, s_tic_claim, std::memory_order_acq_rel,
                                                             std::memory_order_relaxed)) {
                            sh.tic_idx_live = (tic_key << 1) | (live_f & 1u);
                            sh.pool_va = dr.tic_pool_va;
                            sh.tex = tex_p;
                            sh.state.store(s_tic_ready, std::memory_order_release);
                        }
                    }
                };
                const CachedTexture* hit_tex = nullptr;
                uint8_t hit_live = 0u;
                if (use_l_tic && (l_tic[ts].epoch_live >> 1) == epoch && l_tic[ts].tic_idx == tic_key &&
                    l_tic[ts].tex != nullptr) {
                    hit_tex = l_tic[ts].tex;
                    hit_live = static_cast<uint8_t>(l_tic[ts].epoch_live & 1u);
                } else if (s_tic != nullptr) {
                    const auto& sh = s_tic[shs];
                    if (sh.state.load(std::memory_order_acquire) == s_tic_ready &&
                        (sh.tic_idx_live >> 1) == tic_key && sh.pool_va == dr.tic_pool_va &&
                        sh.tex != nullptr) {
                        hit_tex = sh.tex;
                        hit_live = static_cast<uint8_t>(sh.tic_idx_live & 1u);
                        if (use_l_tic) l_tic[ts] = {tic_key, (epoch << 1) | hit_live, hit_tex};
                    }
                }
                if (hit_tex != nullptr) {
                    if (hit_tex == kUnmappedTexSentinel) continue;
                    if (!hit_live ||
                        (!is_cur_pass_rt(hit_tex->gpu_va) &&
                         (cur_pass_zeta == 0ull || hit_tex->gpu_va != cur_pass_zeta))) {
                        if (__builtin_expect(b.tex_type == 3u && hit_tex->view_is_2d &&
                                                 hit_tex->view_2d_array == VK_NULL_HANDLE, 0)) {
                            need_serial = 7u;
                            break;
                        }
                        if (__builtin_expect(hit_tex->min_lod_clamp != 0u, 0)) {
                            VkSampler cs = VK_NULL_HANDLE;
                            if (tsc_idx > 0 && has_tsc_pool) {
                                uint32_t tsc[8]{};
                                if (read_tsc_w(tsc_idx, tsc)) {
                                    cs = tex_cache_.FindSampler(tsc, hit_tex->min_lod_clamp);
                                } else {
                                    cs = tex_cache_.FindClampedDefaultSampler(hit_tex->min_lod_clamp);
                                }
                            } else {
                                cs = tex_cache_.FindClampedDefaultSampler(hit_tex->min_lod_clamp);
                            }
                            if (cs == VK_NULL_HANDLE) { need_serial = 3u; break; }
                            out_slot.b = reinterpret_cast<uint64_t>(cs);
                        }
                        if (capture_reads_) {
                            uint32_t dummy_tic[8]{};
                            (void)read_tic_w(tic_idx, dummy_tic);
                        }
                        if (hit_live) {
                            draw_live_flags |= 1u;
                            if (is_depth_pool_tex(hit_tex) || BloomMayContain(depth_va_bloom_, hit_tex->gpu_va)) {
                                draw_live_flags |= 2u;
                            }
                        }
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(hit_tex));
                        continue;
                    }
                }
                uint32_t tic[8]{};
                if (!read_tic_w(tic_idx, tic)) continue;
                const uint32_t tic_fmt = tic[0] & 0x7Fu;
                const uint64_t tex_gva = (static_cast<uint64_t>(tic[2] & 0xFFFFu) << 32) | tic[1];
                const uint32_t width = (tic[4] & 0xFFFFu) + 1u;
                const uint32_t height = (tic[5] & 0xFFFFu) + 1u;
                const uint32_t depth = ((tic[5] >> 16) & 0x3FFFu) + 1u;
                const uint32_t tex_type = (tic[4] >> 23) & 0xFu;
                const bool srgb = ((tic[4] >> 22) & 1u) != 0;
                const uint32_t max_dim = 16384u;
                if (tex_gva < 0x100000ull || width == 0 || height == 0 || width > max_dim || height > max_dim) continue;
                if (is_cur_pass_rt(tex_gva)) {
                    int self_rti = -1;
                    if (d.pass_index < passes.size() && d.pass_index < pass_self_sample_rt_.size()) {
                        const auto& pb_r = passes[d.pass_index];
                        if (tex_gva == cur_pass_rt) {
                            self_rti = 0;
                        } else {
                            const uint32_t rc = (pb_r.rt_count <= 8u) ? pb_r.rt_count : 8u;
                            for (uint32_t ri = 0u; ri < rc; ++ri) {
                                if (pb_r.rt_vas[ri] == tex_gva) { self_rti = static_cast<int>(ri); break; }
                            }
                        }
                        if (self_rti >= 0) {
                            const uint32_t rti = static_cast<uint32_t>(self_rti);
                            uint32_t sw = pb_r.width, sh = pb_r.height;
                            if (sw == 0u || sh == 0u) { sw = kRtWidth; sh = kRtHeight; }
                            if (sw > kMaxRtDimW) sw = kMaxRtDimW;
                            if (sh > kMaxRtDimH) sh = kMaxRtDimH;
                            constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
                            constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
                            uint16_t picked[8]{};
                            for (uint32_t k = 0u; k <= rti; ++k) {
                                const VkFormat kfmt = ResolvePassRtFormat(pb_r, k, false);
                                uint16_t chosen = 0u;
                                for (uint32_t ss = kScratchFirst; ss <= kScratchLast; ++ss) {
                                    bool clash = false;
                                    for (uint32_t p = 0u; p < k; ++p) {
                                        if (picked[p] == ss) { clash = true; break; }
                                    }
                                    if (clash) continue;
                                    const auto& sl = rt_pool_[ss];
                                    if (sl.image != VK_NULL_HANDLE && sl.width == sw && sl.height == sh &&
                                        (sl.vk_fmt == kfmt ||
                                         (sl.is_srgb && tegra::SrgbToUnormAlias(sl.vk_fmt) == kfmt))) {
                                        chosen = static_cast<uint16_t>(ss);
                                        break;
                                    }
                                }
                                picked[k] = chosen;
                            }
                            const uint32_t scratch_s = picked[rti];
                            if (scratch_s >= kScratchFirst && scratch_s <= kScratchLast) {
                                auto& sr = rt_pool_[scratch_s];
                                const uint32_t swiz_r = (tic[0] >> 19) & 0xFFFu;
                                const SurfaceViewVariant svar =
                                    (sr.is_srgb && !srgb && sr.view_unorm != VK_NULL_HANDLE)
                                        ? SurfaceViewVariant::Unorm
                                        : SurfaceViewVariant::Default;
                                const CachedTexture* stex = GetRtSwizzledView(
                                    sr, svar, swiz_r, tic_fmt, /*allow_create=*/false, tex_gva, b.tex_type == 3u);
                                if (stex != nullptr) {
                                    __atomic_store_n(&pass_self_scratch_slots_[d.pass_index * 8u + rti],
                                                     static_cast<uint16_t>(scratch_s), __ATOMIC_RELAXED);
                                    __atomic_fetch_or(&pass_self_sample_rt_[d.pass_index],
                                                      static_cast<uint8_t>(1u << rti), __ATOMIC_RELAXED);
                                    draw_live_flags |= 1u;
                                    out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(stex));
                                    continue;
                                }
                            }
                        }
                    }
                    need_serial = 5u;
                    break;
                }
                if (cur_pass_zeta != 0ull && tex_gva == cur_pass_zeta) {
                    const uint32_t comp_type_d = tegra::TicSampledCompType(tic[0]);
                    const uint32_t swiz_d = (tic[0] >> 19) & 0xFFFu;
                    constexpr uint32_t kScratchDepthSlot = kMaxDepthSlots - 1u;
                    if (d.pass_index < passes.size() && d.pass_index < pass_self_sample_depth_.size()) {
                        const auto& pb_d = passes[d.pass_index];
                        const uint32_t dsw = (pb_d.zeta_width >= 16u) ? pb_d.zeta_width
                                           : ((pb_d.width >= 16u) ? pb_d.width : width);
                        const uint32_t dsh = (pb_d.zeta_height >= 16u) ? pb_d.zeta_height
                                           : ((pb_d.height >= 16u) ? pb_d.height : height);
                        auto& sd = depth_pool_[kScratchDepthSlot];
                        if (sd.image != VK_NULL_HANDLE && sd.view != VK_NULL_HANDLE &&
                            sd.width == dsw && sd.height == dsh) {
                            const CachedTexture* dtex = GetDepthSwizzledView(
                                sd, tex_type == 5u, swiz_d, tic_fmt, comp_type_d,
                                /*allow_create=*/false, tex_gva);
                            if (dtex != nullptr) {
                                __atomic_store_n(&pass_self_sample_depth_[d.pass_index], 1u, __ATOMIC_RELAXED);
                                draw_live_flags |= 3u;
                                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(dtex));
                                continue;
                            }
                        }
                    }
                    need_serial = 8u;
                    break;
                }

                if (tex_type == 3u) {
                    bool cube_need_serial = false;
                    if (const auto* view = ResolveSingleCubeMip(tic, cur_rt_frame, nullptr,
                                                                /*allow_create=*/false, &cube_need_serial)) {
                        draw_live_flags |= 1u;
                        out_slot.a = reinterpret_cast<uintptr_t>(view);
                        publish_tic(view, 1u);
                        continue;
                    }
                    if (cube_need_serial) {
                        need_serial = 9u;
                        break;
                    }
                }
                const uint32_t comp_type = (tic[0] >> 7) & 7u;
                const uint32_t swizzle_bits = (tic[0] >> 19) & 0xFFFu;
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
                    if (sm.kind == SurfaceKind::Rt &&
                        ((tex_type == 5u && depth >= 2u && depth <= 24u) ||
                         ((tex_type == 3u || tex_type == 8u) && width == height &&
                          width >= 16u && width <= 512u && depth >= 1u && depth <= 4u))) {
                        need_serial = 10u;
                        break;
                    }
                    const uint32_t reg_ct = (sm.kind == SurfaceKind::Depth)
                                                ? tegra::TicSampledCompType(tic[0]) : comp_type;
                    const CachedTexture* found = ResolveRegistryMatchSwizzled(
                        sm, swizzle_bits, tic_fmt, reg_ct, cur_rt_frame, /*allow_create=*/false,
                        b.tex_type == 3u);
                    if (found != nullptr) {
                        draw_live_flags |= (sm.kind == SurfaceKind::Depth || is_depth_pool_tex(found)) ? 3u : 1u;
                        out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(found));
                        publish_tic(found, 1u);
                        continue;
                    }
                    need_serial = 11u;
                    break;
                } else if (HasGpuBakedBcCandidate(tex_gva, width, height, tic_fmt, tex_type)) {
                    need_serial = 13u;
                    break;
                } else if (tex_type == 5u && depth >= 2u && depth <= 24u &&
                           width <= 2048u && height <= 2048u && sq.want_vk_fmt != VK_FORMAT_UNDEFINED) {
                    const uint32_t bh_a = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_a = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_a = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_a = SurfaceFormatBpp(sq.want_vk_fmt);
                    if (nmip_a <= 8u && bpp_a > 0u) {
                        TegraMipLevelInfo tmi[16]{};
                        size_t lyr_stride = 0u;
                        ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_a, bh_a, 1u, tws_a, nmip_a, false, tmi, &lyr_stride);
                        if (lyr_stride > 0u &&
                            image_registry_.HasOverlappingRt(tex_gva,
                                                             tex_gva + static_cast<uint64_t>(depth) * lyr_stride,
                                                             0u, 0u, sq.want_vk_fmt, tic_fmt)) {
                            need_serial = 12u;
                            break;
                        }
                    }
                } else if ((tex_type == 3u || tex_type == 8u) && width == height &&
                           width >= 16u && width <= 512u && depth >= 1u && depth <= 4u) {
                    const uint32_t total_faces = (tex_type == 8u) ? (depth * 6u) : 6u;
                    const uint32_t bh_g = 1u << ((tic[3] >> 3) & 7u);
                    const uint32_t tws_g = (tic[3] >> 10) & 7u;
                    const uint32_t nmip_g = ((tic[3] >> 28) & 0xFu) + 1u;
                    const uint32_t bpp_g = SurfaceFormatBpp(sq.want_vk_fmt);
                    TegraMipLevelInfo tmi[16]{};
                    size_t face_stride = 0u;
                    ComputeTegraMipLayout(width, height, 1u, 1u, 1u, bpp_g, bh_g, 1u, tws_g, nmip_g, false, tmi, &face_stride);
                    if (face_stride > 0u &&
                        image_registry_.HasOverlappingRt(tex_gva,
                                                         tex_gva + static_cast<uint64_t>(total_faces) * face_stride,
                                                         width, height, sq.want_vk_fmt, tic_fmt)) {
                        need_serial = 12u;
                        break;
                    }
                }
                const uint32_t min_mip = tic[7] & 0xFu;
                const uint32_t res_max_mip = (tic[7] >> 4) & 0xFu;
                const uint64_t vkey = (static_cast<uint64_t>(tic_fmt) & 0x7Full) |
                                      ((static_cast<uint64_t>(comp_type) & 7ull) << 7) |
                                      ((srgb ? 1ull : 0ull) << 10) |
                                      ((static_cast<uint64_t>(tex_type) & 0xFull) << 11) |
                                      ((static_cast<uint64_t>(swizzle_bits) & 0xFFFull) << 16) |
                                      ((static_cast<uint64_t>(depth) & 0xFFFFull) << 28) |
                                      ((static_cast<uint64_t>(min_mip) & 0xFull) << 44) |
                                      ((static_cast<uint64_t>(res_max_mip) & 0xFull) << 48) |
                                      ((static_cast<uint64_t>((tic[2] >> 24) & 1u)) << 52);
                const auto* cached = tex_cache_.Find(tex_gva, width, height, vkey);
                if (cached == nullptr) {
                    if (!(tex_type == 5u && depth >= 2u)) {
                        const uint64_t tcpu = translate_ro(tex_gva);
                        if (tcpu < 0x100000ull || tcpu >= 0x4000000000ull) {
                            publish_tic(kUnmappedTexSentinel, 0u);
                            continue;
                        }
                    }
                    need_serial = 6u;
                    break;
                }
                if (cached->cpu_dirty_pending ||
                    ((cached->track_cpu_dirty || cached->has_content_hash) &&
                     cached->created_frame != static_cast<uint32_t>(wsi_frames_presented_) &&
                     cached->last_dirty_check_frame != static_cast<uint32_t>(wsi_frames_presented_))) {
                    need_serial = 7u;
                    break;
                }
                const CachedTexture* eff = (cached->view != VK_NULL_HANDLE)
                                               ? cached
                                               : ((tex_type == 2u && neutral_fog_tex_ != nullptr) ? neutral_fog_tex_ : fallback_tex_);
                if (__builtin_expect(b.tex_type == 3u && eff->view_is_2d &&
                                         eff->view_2d_array == VK_NULL_HANDLE, 0)) {
                    need_serial = 7u;
                    break;
                }
                if (__builtin_expect(eff->min_lod_clamp != 0u, 0)) {
                    VkSampler cs = VK_NULL_HANDLE;
                    if (tsc_idx > 0 && has_tsc_pool) {
                        uint32_t tsc[8]{};
                        if (read_tsc_w(tsc_idx, tsc)) {
                            cs = tex_cache_.FindSampler(tsc, eff->min_lod_clamp);
                        } else {
                            cs = tex_cache_.FindClampedDefaultSampler(eff->min_lod_clamp);
                        }
                    } else {
                        cs = tex_cache_.FindClampedDefaultSampler(eff->min_lod_clamp);
                    }
                    if (cs == VK_NULL_HANDLE) { need_serial = 3u; break; }
                    out_slot.b = reinterpret_cast<uint64_t>(cs);
                }
                const uint8_t live_flag =
                    (BloomMayContain(rt_va_bloom_, tex_gva) || BloomMayContain(vol_va_bloom_, tex_gva) ||
                     BloomMayContain(depth_va_bloom_, tex_gva))
                        ? 1u
                        : 0u;
                if (live_flag) draw_live_flags |= 1u;
                out_slot.a = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(eff));
                publish_tic(eff, live_flag);
                }
                if (need_serial != 0u) break;
            }
            if (need_serial != 0u) {
                tex_needs_serial_[di] = need_serial;
            } else {
                if (!draw_writes_depth && (draw_live_flags & 2u) != 0u &&
                    d.pass_index < pass_has_depth_sample_.size()) {
                    __atomic_store_n(&pass_has_depth_sample_[d.pass_index], 1u, __ATOMIC_RELAXED);
                }
                if (allow_bset_cache) {
                    const uint32_t ef = (epoch << 2) | (draw_live_flags & 3u);
                    l_bset[all_bset_h & (kWorkerBindSetSlots - 1u)] = {all_bset_h, di, ef};
                    if (can_tex_cache && !tex_cached) {
                        l_tbset[tex_bset_h & (kWorkerBindSetSlots - 1u)] = {tex_bset_h, di, ef};
                    }
                    prev_ok_di = di;
                    prev_ok_pid = d.pipeline_id;
                    prev_ok_pass = d.pass_index;
                    prev_ok_wd = draw_writes_depth;
                    prev_ok_live_flags = draw_live_flags;
                }
            }
        }
    }
}

void ParallelRecorder::RecordSecondaryChunk(Worker& w, uint32_t ci, uint32_t& local_cb, uint32_t fslot, bool pool_ok,
                                            const std::vector<PassBatch>& passes, const std::vector<DrawPacket>& draws,
                                            const DrawResources* res_base) {
    if (!pool_ok || local_cb >= kMaxSecCbsPerWorker) {
        pass_sec_cbs_[ci] = VK_NULL_HANDLE;
        pass_chunk_ready_[ci].store(2u, std::memory_order_release);
        return;
    }
    VkFormat color_fmts[8]{};
    VkCommandBufferInheritanceRenderingInfo inh_rend{};
    inh_rend.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_RENDERING_INFO;
    inh_rend.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

    VkCommandBufferInheritanceInfo inh{};
    inh.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_INHERITANCE_INFO;
    inh.pNext = &inh_rend;

    VkCommandBufferBeginInfo bi{};
    bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT |
               VK_COMMAND_BUFFER_USAGE_RENDER_PASS_CONTINUE_BIT;
    bi.pInheritanceInfo = &inh;

    const auto& ch = pass_chunks_[ci];
    const uint32_t p = ch.pass_idx;
    const bool depth_only = (!passes[p].HasAnyColorRt() && passes[p].zeta_va != 0);
    const uint32_t att_cnt = depth_only
                                 ? 0u
                                 : ((passes[p].rt_count >= 1u && passes[p].rt_count <= 8u)
                                        ? passes[p].rt_count : 1u);
    uint32_t ri_layer_count = 1u;
    if (!depth_only && passes[p].rt_depth >= 2u) {
        for (uint32_t r = 0; r < att_cnt; ++r) {
            const uint64_t rva = (r == 0 && passes[p].rt_vas[0] == 0) ? passes[p].rt_va : passes[p].rt_vas[r];
            const auto vt = FindVolumeTarget(rva, passes[p], r);
            if (vt.slot >= 0 && vt.layered && vol_pool_[vt.slot].layered_view != VK_NULL_HANDLE) {
                const auto& vl = vol_pool_[vt.slot];
                const uint32_t total_layers = (vl.tex_type == 2u) ? vl.depth : vl.array_layers;
                const uint32_t want_layers = (passes[p].rt_depth >= 2u && passes[p].rt_depth <= total_layers)
                                                 ? passes[p].rt_depth : total_layers;
                if (want_layers > ri_layer_count) ri_layer_count = want_layers;
            }
        }
    }
    const VkFormat dfmt = ResolvePassDepthFormat(passes[p]);
    int dslot = -1;
    if (passes[p].zeta_va != 0) {
        const uint32_t pzw = (passes[p].zeta_width >= 16u ? passes[p].zeta_width : passes[p].width) << passes[p].zeta_mip;
        const uint32_t pzh = (passes[p].zeta_height >= 16u ? passes[p].zeta_height : passes[p].height) << passes[p].zeta_mip;
        for (uint32_t ds = 0; ds < depth_pool_active_; ++ds) {
            if (depth_pool_[ds].zeta_va == passes[p].zeta_va && depth_pool_[ds].image != VK_NULL_HANDLE) {
                if (depth_pool_[ds].width == pzw && depth_pool_[ds].height == pzh &&
                    (dfmt == VK_FORMAT_UNDEFINED || depth_pool_[ds].vk_fmt == dfmt)) {
                    dslot = static_cast<int>(ds);
                    break;
                }
                if (dslot < 0) dslot = static_cast<int>(ds);
            }
        }
    }
    const bool has_depth = !(ri_layer_count > 1u && (dslot < 0 || depth_pool_[dslot].layers < ri_layer_count));
    const bool depth_has_stencil = (dslot < 0 || depth_pool_[dslot].vk_fmt != VK_FORMAT_D16_UNORM) &&
                                   (dfmt != VK_FORMAT_D16_UNORM && dfmt != VK_FORMAT_D32_SFLOAT);
    inh_rend.depthAttachmentFormat = has_depth ? dfmt : VK_FORMAT_UNDEFINED;
    inh_rend.stencilAttachmentFormat = (has_depth && depth_has_stencil) ? dfmt : VK_FORMAT_UNDEFINED;
    inh_rend.colorAttachmentCount = att_cnt;
    inh_rend.pColorAttachmentFormats = (att_cnt > 0u) ? color_fmts : nullptr;
    for (uint32_t r = 0; r < att_cnt; ++r) {
        const uint64_t rva = (r == 0 && passes[p].rt_vas[0] == 0) ? passes[p].rt_va : passes[p].rt_vas[r];
        color_fmts[r] = (rva == 0ull) ? VK_FORMAT_UNDEFINED
                                      : ResolvePassRtFormat(passes[p], r, rva == swapchain_rt_va_);
    }
    if (local_cb >= w.sec_cb_allocated[fslot]) {
        const uint32_t cur_alloc = w.sec_cb_allocated[fslot];
        const uint32_t rem = (kMaxSecCbsPerWorker > cur_alloc) ? (kMaxSecCbsPerWorker - cur_alloc) : 0u;
        const uint32_t add = (rem < kSecCbAllocBatch) ? rem : kSecCbAllocBatch;
        if (add == 0u) {
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
            pass_chunk_ready_[ci].store(2u, std::memory_order_release);
            return;
        }
        VkCommandBufferAllocateInfo sec_ai{};
        sec_ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        sec_ai.commandPool = w.pools[fslot];
        sec_ai.level = VK_COMMAND_BUFFER_LEVEL_SECONDARY;
        sec_ai.commandBufferCount = add;
        if (ctx_->AllocateCommandBuffers(ctx_->device, &sec_ai, &w.sec_cbs[fslot][cur_alloc]) != VK_SUCCESS) {
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
            pass_chunk_ready_[ci].store(2u, std::memory_order_release);
            return;
        }
        w.sec_cb_allocated[fslot] = cur_alloc + add;
    }
    VkCommandBuffer cb = w.sec_cbs[fslot][local_cb++];
    const VkResult beg_res = ctx_->BeginCommandBuffer(cb, &bi);
    if (beg_res != VK_SUCCESS) {
        if (beg_res != VK_ERROR_OUT_OF_HOST_MEMORY && beg_res != VK_ERROR_OUT_OF_DEVICE_MEMORY)
            VkContext::StopOnGpuError("begin secondary command buffer", beg_res);
        platform::Log("gpu_rec: secondary CB begin retry inline (%d) on pass=%u chunk=%u", static_cast<int>(beg_res), p, ci);
        pass_sec_cbs_[ci] = VK_NULL_HANDLE;
    } else {
        if (passes[p].width >= 1u && passes[p].height >= 1u && ch.draw_count > 0u) {
            const uint32_t ocnt = chunk_occ_cnt_[ci];
            const ChunkOccSubSpan* osp = (ocnt > 0u) ? (chunk_occ_spans_.data() + chunk_occ_first_[ci]) : nullptr;
            RecordPassDraws(cb, passes[p], draws.data() + ch.first_draw,
                            res_base ? (res_base + ch.first_draw) : nullptr,
                            ch.draw_count, true, &w, ch.first_draw, osp, ocnt);
        }
        const VkResult end_res = ctx_->EndCommandBuffer(cb);
        if (end_res != VK_SUCCESS) {
            if (end_res != VK_ERROR_OUT_OF_HOST_MEMORY && end_res != VK_ERROR_OUT_OF_DEVICE_MEMORY)
                VkContext::StopOnGpuError("end secondary command buffer", end_res);
            platform::Log("gpu_rec: secondary CB end retry inline (%d) on pass=%u chunk=%u", static_cast<int>(end_res), p, ci);
            pass_sec_cbs_[ci] = VK_NULL_HANDLE;
        } else {
            pass_sec_cbs_[ci] = cb;
        }
    }
    // State 2 records the whole chunk on the primary, including query boundaries.
    // An empty secondary must never acknowledge a successfully recorded chunk.
    pass_chunk_ready_[ci].store(pass_sec_cbs_[ci] ? 1u : 2u, std::memory_order_release);
}

void ParallelRecorder::WorkerLoop(Worker& w) {
    uint64_t seen_epoch = 0;
    for (;;) {
        uint64_t ep = job_epoch_.load(std::memory_order_acquire);
        if (ep == seen_epoch) {
            // Very short spin (~8 us) keeps intra-frame dispatches low-latency while yielding SMT cycles to guest cores 2..5
            for (int spin = 0; spin < 512 && ep == seen_epoch; ++spin) {
                _mm_pause();
                ep = job_epoch_.load(std::memory_order_acquire);
            }
            if (ep == seen_epoch) {
                pthread_mutex_lock(&worker_mtx_);
                workers_sleeping_.fetch_add(1, std::memory_order_seq_cst);
                while ((ep = job_epoch_.load(std::memory_order_seq_cst)) == seen_epoch) {
                    pthread_cond_wait(&worker_cv_, &worker_mtx_);
                }
                workers_sleeping_.fetch_sub(1, std::memory_order_relaxed);
                pthread_mutex_unlock(&worker_mtx_);
            }
        }
        seen_epoch = ep;
        if (stop_workers_.load(std::memory_order_acquire)) {
            return;
        }

        const uint32_t job_workers = static_cast<uint32_t>(ep & ((1u << kJobCountBits) - 1u));
        if (w.id < job_workers) {
            const auto kind = static_cast<WorkerJobKind>(job_kind_.load(std::memory_order_relaxed));
            if (kind == WorkerJobKind::SnapshotConstants) {
                CopyDeferredConstants(w.id);
                completed_workers_.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (kind == WorkerJobKind::BgRefreshSsbos) {
                RunWorkerBgRefreshSsbos(w);
                const bool chain = bg_chain_constants_;
                bg_ssbo_workers_done_.fetch_add(1u, std::memory_order_release);
                if (chain) {
                    CopyDeferredConstants(w.id);
                }
                completed_workers_.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (kind == WorkerJobKind::CopyCbufsAndRefreshSsbos) {
                RunWorkerCopyAndRefresh(w);
                completed_workers_.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (kind == WorkerJobKind::ResolveTextures) {
                RunWorkerResolveTextures(w);
                completed_workers_.fetch_add(1, std::memory_order_release);
                continue;
            }
            if (kind == WorkerJobKind::CustomFor) {
                const uint32_t b0 = (pfor_count_ * w.id) / job_workers;
                const uint32_t b1 = (pfor_count_ * (w.id + 1u)) / job_workers;
                if (b0 < b1) pfor_fn_(b0, b1, w.id, pfor_user_);
                completed_workers_.fetch_add(1, std::memory_order_release);
                continue;
            }
            const uint32_t fslot = cur_slot_;
            const uint64_t recording_start = platform::NowNs();
            const VkResult reset = ctx_->ResetCommandPool(ctx_->device, w.pools[fslot], 0);
            if (reset != VK_SUCCESS && reset != VK_ERROR_OUT_OF_HOST_MEMORY && reset != VK_ERROR_OUT_OF_DEVICE_MEMORY)
                VkContext::StopOnGpuError("reset worker command pool", reset);
            const auto& passes = *cur_passes_;
            const auto& draws = *cur_draws_;
            const uint32_t total_chunks = pass_chunk_count_;

            const DrawResources* res_base =
                (cur_draw_res_ != nullptr && cur_draw_res_->size() == draws.size())
                    ? cur_draw_res_->data()
                    : nullptr;
            const bool pool_ok = (reset == VK_SUCCESS);
            uint32_t local_cb = 0u;
            for (;;) {
                const uint32_t ci = next_pass_.fetch_add(1, std::memory_order_relaxed);
                if (ci >= total_chunks) break;
                RecordSecondaryChunk(w, ci, local_cb, fslot, pool_ok, passes, draws, res_base);
            }
            timeline::Worker(next_present_seq_, w.id, recording_start, platform::NowNs());
            completed_workers_.fetch_add(1, std::memory_order_release);
        }
    }
}

} // namespace mariachii::gpu
