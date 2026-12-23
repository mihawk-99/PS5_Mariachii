// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "gpu/parallel_recorder_internal.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/mframe.h"
#include "gpu/binding_source.h"
#include "gpu/storage_span.h"
#include "gpu/word_diff.h"
#include "kernel/sync_trace.h"
#include "platform/ps5/log.h"

#include <algorithm>
#include <cstring>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace mariachii::gpu {

// The caller owns the recorder between the previous fence and the current submit.
// References are valid only until ResolveDrawTextures resumes.
void ParallelRecorder::CollectCaptureInputs(MframeCaptureInput& input) {
    tex_cache_.CollectCaptureRanges(input.texture_ranges);
    const uint32_t frame = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    for (const auto& entry : ssbo_entries_) {
        // Indirect and GPU-copy consumers can reference an earlier producer without
        // visiting ResolvePersistentSsbo again. Retain all live writers.
        if (!entry.gpu_written && entry.last_used_frame != frame) continue;
        const uint32_t slot = entry.gpu_written ? 0u : entry.active_slot;
        if (!entry.host_va[slot] || !entry.size || !entry.guest_va ||
            entry.host_off[slot] + entry.size > ssbo_pool_.Capacity()) continue;
        const uint32_t flags = (entry.gpu_written ? kStorageWritten : 0u) |
                               (entry.probed_compute_span ? kStorageProbed : 0u);
        input.buffers.push_back({entry.guest_va, entry.size, ssbo_pool_.MappedBase() + entry.host_off[slot],
                                 entry.host_off[slot], flags});
    }
    // Match the CPU delta commands at the beginning of the primary command buffer.
    for (const auto& p : pending_cpu_ssbo_patches_) {
        if (p.entry_idx >= ssbo_entries_.size()) continue;
        const auto& e = ssbo_entries_[p.entry_idx];
        if (e.guest_va && p.word_idx < e.size / 4) {
            input.buffers.push_back({e.guest_va + 4ull * p.word_idx, 4,
                                     reinterpret_cast<const uint8_t*>(&p.value), p.host_off, kStorageCpuPatch});
        }
    }
}

void ParallelRecorder::CollectBindings(const std::vector<DrawPacket>& draws,
                                       const std::vector<ComputeDispatchPacket>& computes,
                                       std::vector<MframeBinding>& out,
                                       const std::vector<PassBatch>* passes) const {
    out.clear();
    const uint64_t pool = ssbo_pool_.GpuBase();
    constexpr uint32_t kScratchFirst = kMaxRtSlots - 11u;
    constexpr uint32_t kScratchLast = kMaxRtSlots - 2u;
    auto logical_scratch_va = [&](uint32_t draw_idx, const CachedTexture* texture) -> uint64_t {
        if (!texture) return 0ull;
        if (!passes || draw_idx >= draws.size()) return texture->gpu_va;
        const uint32_t pi = draws[draw_idx].pass_index;
        if (pi >= passes->size()) return texture->gpu_va;
        const auto& pb = (*passes)[pi];
        const uint8_t eff_mask = static_cast<uint8_t>(pb.self_sample_rt_mask | (pb.self_sample_rt ? 1u : 0u));
        if (eff_mask == 0u) return texture->gpu_va;
        for (uint32_t rti = 0u; rti < 8u; ++rti) {
            if ((eff_mask & (1u << rti)) == 0u) continue;
            const uint32_t ss = (pb.self_scratch_slots[rti] >= kScratchFirst && pb.self_scratch_slots[rti] <= kScratchLast)
                                    ? pb.self_scratch_slots[rti]
                                    : pb.self_scratch_slot;
            if (ss < kScratchFirst || ss > kScratchLast) continue;
            const auto& sl = rt_pool_[ss];
            if (texture == &sl.tex || texture == &sl.tex_unorm || texture == &sl.tex_e5b9g9r9 ||
                (sl.image != VK_NULL_HANDLE && texture->image == sl.image)) {
                const uint64_t rva = (rti == 0u && pb.rt_vas[0] == 0ull) ? pb.rt_va : pb.rt_vas[rti];
                if (rva != 0ull) return rva;
            }
        }
        return texture->gpu_va;
    };
    auto append = [&](uint32_t index, bool compute, uint16_t bi, const shader::CompiledPipeline& cp,
                      uint64_t a, uint64_t b) {
        const auto type = cp.bindings[bi].type;
        if (type == 0u) return; // UBO slices and offsets are already in the packet.
        MframeBinding item{};
        item.index = index;
        item.binding = bi;
        item.type = type;
        item.compute = compute;
        item.source = BindingSource(cp.bindings[bi], cp.handle_programs);
        if (type == 2 || type == 3) {
            const auto* texture = reinterpret_cast<const CachedTexture*>(a);
            if (!texture || !texture->view) texture = fallback_tex_;
            item.fallback = !texture || texture == fallback_tex_ ? 1u :
                texture == neutral_fog_tex_ ? 2u : texture == neutral_chroma_tex_ ? 3u : 0u;
            if (texture) {
                item.gpu_va = compute ? texture->gpu_va : logical_scratch_va(index, texture);
                item.key = texture->view_key;
            }
        } else if (a >= pool && a - pool < ssbo_pool_.Capacity()) {
            item.key = a - pool;
            item.size = static_cast<uint32_t>(b);
        } else {
            item.fallback = a ? 4u : 1u;
        }
        out.push_back(item);
    };
    for (uint32_t di = 0; di < draws.size(); ++di) {
        const auto* cp = draws[di].pipeline_id ? pipe_cache_.FindById(draws[di].pipeline_id) : nullptr;
        if (!cp) continue;
        uint32_t cnt = 0;
        const DrawBoundSlot* db = DrawBoundsFor(di, &cnt);
        for (uint16_t bi = 0; bi < cp->bindings.size(); ++bi) {
            const DrawBoundSlot slot = db && bi < cnt && cp->bindings[bi].type != 3 ? db[bi] : DrawBoundSlot{};
            append(di, false, bi, *cp, slot.a, slot.b);
        }
    }
    for (uint32_t ci = 0; ci < computes.size(); ++ci) {
        const auto& c = computes[ci];
        const auto* cp = c.pipeline_id ? pipe_cache_.FindById(c.pipeline_id) : nullptr;
        if (!cp) continue;
        for (uint16_t bi = 0; bi < cp->bindings.size() && bi < kMaxShaderBindings; ++bi) {
            const uint8_t type = cp->bindings[bi].type;
            const uint64_t a = type == 2 || type == 3 ? reinterpret_cast<uint64_t>(c.bound_tex[bi])
                                                       : c.bound_ssbo_va[bi];
            append(ci, true, bi, *cp, a, c.bound_ssbo_sz[bi]);
        }
    }
}

#ifdef MARIACHII_HOST_BUILD
bool ParallelRecorder::RestoreStorage(const MframeData& frame) {
    if (!ssbo_entries_.empty() || !ssbo_pool_.MappedBase()) return false;
    const uint32_t current = static_cast<uint32_t>(gpu_submit_seq_ + 1u);
    std::vector<const MframeData::SsboPatch*> ranges;
    for (const auto& b : frame.ssbo_patches) {
        if (b.flags & kStorageCpuPatch) continue;
        if (!b.gpu_va || b.data.empty() || (b.flags & ~(kStorageWritten | kStorageProbed)) ||
            b.data.size() > ssbo_pool_.Capacity() || (b.info.offset & 255u) ||
            ssbo_entries_.size() + 1 >= kSsboCacheBuckets) return false;
        const size_t bytes = (b.data.size() + 255u) & ~size_t{255};
        const size_t off = b.info.offset;
        if (off > ssbo_pool_.Capacity() - bytes || !ssbo_alloc_.ReserveAt(off, bytes) ||
            !ssbo_pool_.EnsureRangeCommitted(off, bytes)) return false;
        uint8_t* ptr = ssbo_pool_.MappedBase() + off;
        std::memcpy(ptr, b.data.data(), b.data.size());
        if (MframeChecksum(ptr, b.data.size()) != b.info.checksum) return false;
        std::memset(ptr + b.data.size(), 0, bytes - b.data.size());
        PersistentSsboEntry e{};
        e.guest_va = b.gpu_va;
        e.host_off[0] = off;
        e.host_va[0] = ssbo_pool_.GpuBase() + off;
        e.size = static_cast<uint32_t>(b.data.size());
        e.pool_sz = static_cast<uint32_t>(bytes);
        e.last_used_frame = e.last_checked_frame = e.last_upload_frame[0] = e.last_presync_frame = current;
        e.gpu_written = (b.flags & kStorageWritten) != 0;
        e.probed_compute_span = (b.flags & kStorageProbed) != 0;
        e.in_active_ro = !e.gpu_written;
        const uint32_t index = static_cast<uint32_t>(ssbo_entries_.size());
        if (e.gpu_written) {
            MarkGpuWrittenDirty();
            e.last_gpu_write_frame = current;
            gpu_written_ssbo_indices_.push_back(index);
        } else {
            ro_ssbo_indices_.push_back(index);
            if (bytes >= 4u * 1024u * 1024u) large_ro_ssbo_indices_.push_back(index);
        }
        ssbo_entries_.push_back(std::move(e));
        ranges.push_back(&b);
    }
    std::sort(ranges.begin(), ranges.end(), [](auto* a, auto* b) { return a->info.offset < b->info.offset; });
    // A guest page may alias several live views. Address the intended one by pool
    // offset. CPU address translation cannot represent GPU-only tail padding.
    for (const auto& p : frame.ssbo_patches) {
        if (!(p.flags & kStorageCpuPatch)) continue;
        auto it = std::upper_bound(ranges.begin(), ranges.end(), p.info.offset,
            [](uint64_t off, const auto* v) { return off < v->info.offset; });
        if (it == ranges.begin() || p.flags != kStorageCpuPatch || p.data.size() != 4) return false;
        const auto& owner = **--it;
        const uint64_t delta = p.info.offset - owner.info.offset;
        if (!(owner.flags & kStorageWritten) || (delta & 3u) || delta > owner.data.size() ||
            owner.data.size() - delta < 4 || p.gpu_va != owner.gpu_va + delta) return false;
        std::memcpy(ssbo_pool_.MappedBase() + p.info.offset, p.data.data(), 4);
    }
    RebuildSsboHash();
    ssbo_pool_.FlushWritten();
    replay_restored_storage_ = true;
    return true;
}
#endif

void ParallelRecorder::AbsorbSsboShadowInto(PersistentSsboEntry& dst, uint64_t rel_off,
                                            const PersistentSsboEntry& src, const uint8_t* dst_pool_base) {
    if ((rel_off & 3ull) != 0ull || rel_off >= dst.size) return;
    const uint32_t dst_total_w = dst.size / 4u;
    const uint32_t base_dw = static_cast<uint32_t>(rel_off >> 2);
    auto write_word = [&](uint32_t dw, uint32_t sw, uint32_t gw, uint8_t fl) {
        if (dw >= dst_total_w) return;
        if (dst.UsesLargeShadow()) {
            auto* pg = dst.EnsureLargeShadowPage(dw >> kSsboHashBlockShift, dst_pool_base);
            if (!pg) return;
            const uint32_t lw = dw & (kLargeSsboPageWords - 1u);
            if (lw < pg->word_count) {
                pg->shadow_words[lw] = sw;
                pg->gpu_words[lw] = gw;
                pg->shadow_flags[lw] = fl;
                pg->block_hash.valid = false;
            }
        } else if (dw < dst.shadow_words.size()) {
            dst.shadow_words[dw] = sw;
            if (dw < dst.gpu_words.size()) dst.gpu_words[dw] = gw;
            if (dw < dst.shadow_flags.size()) dst.shadow_flags[dw] = fl;
            dst.InvalidateBlockHash(dw);
        }
    };
    if (src.UsesLargeShadow()) {
        if (!src.large_shadow) return;
        for (const auto& spg : src.large_shadow->pages) {
            if (!spg || spg->word_count == 0u) continue;
            const uint32_t src_base_w = spg->page_idx << kSsboHashBlockShift;
            if (dst.UsesLargeShadow()) {
                dst.EnsureLargeShadowRange(rel_off + static_cast<uint64_t>(src_base_w) * 4ull,
                                           spg->word_count * 4u, dst_pool_base);
            }
            for (uint32_t lw = 0u; lw < spg->word_count; ++lw) {
                write_word(base_dw + src_base_w + lw, spg->shadow_words[lw], spg->gpu_words[lw], spg->shadow_flags[lw]);
            }
        }
        return;
    }
    const uint32_t snw = static_cast<uint32_t>(src.shadow_words.size());
    if (snw == 0u) {
        if (dst.UsesLargeShadow() && src.size > 0u) {
            const uint32_t seed_b = (src.size <= 524288u) ? src.size : 4096u;
            dst.EnsureLargeShadowRange(rel_off, seed_b, dst_pool_base);
        }
        return;
    }
    if (dst.UsesLargeShadow()) {
        dst.EnsureLargeShadowRange(rel_off, snw * 4u, dst_pool_base);
    }
    for (uint32_t swi = 0u; swi < snw; ++swi) {
        const uint32_t gw = (swi < src.gpu_words.size()) ? src.gpu_words[swi] : src.shadow_words[swi];
        const uint8_t fl = (swi < src.shadow_flags.size()) ? src.shadow_flags[swi] : 0u;
        write_word(base_dw + swi, src.shadow_words[swi], gw, fl);
    }
}

void ParallelRecorder::EvictContainedRoSsbos(uint64_t gw_gva, uint32_t gw_sz, uint64_t gw_hva,
                                             uint32_t cur_frame, uint32_t exclude_idx) {
    if (gw_sz == 0u || gw_hva == 0ull || ro_ssbo_indices_.empty()) return;
    const uint64_t gw_end = gw_gva + gw_sz;
    uint32_t evicted = 0u;
    for (const uint32_t ridx : ro_ssbo_indices_) {
        if (ridx == exclude_idx || ridx >= ssbo_entries_.size()) continue;
        auto& ro = ssbo_entries_[ridx];
        if (ro.gpu_written || ro.guest_va == 0ull || ro.host_va[0] == 0ull || ro.size == 0u) continue;
        if (ro.guest_va < gw_gva || ro.guest_va + ro.size > gw_end) continue;
        const uint64_t rel = ro.guest_va - gw_gva;
        const uint32_t avail = static_cast<uint32_t>(gw_sz - rel);
        ssbo_relocs_.push_back({ro.host_va[0], ro.size, gw_hva + rel, avail});
        if (ro.host_va[1] != 0ull) {
            ssbo_relocs_.push_back({ro.host_va[1], ro.size, gw_hva + rel, avail});
        }
        if (ro.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({ro.host_off[0], ro.pool_sz, cur_frame});
            if (ro.host_va[1] != 0ull) retired_ssbo_slices_.push_back({ro.host_off[1], ro.pool_sz, cur_frame});
        }
        ro = {};
        free_ssbo_entry_slots_.push_back(ridx);
        ++evicted;
    }
    if (evicted == 0u) return;
    {
        size_t w = 0;
        for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                ro_ssbo_indices_[w++] = ri;
            }
        }
        ro_ssbo_indices_.resize(w);
    }
    {
        size_t w = 0;
        for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = large_ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                large_ro_ssbo_indices_[w++] = ri;
            }
        }
        large_ro_ssbo_indices_.resize(w);
    }
    RebuildSsboHash();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

bool ParallelRecorder::IsActiveXfbRangeCovered(uint64_t gva, uint32_t need_bytes,
                                               uint32_t reader_draw_idx) const {
    if (active_xfb_ranges_.empty() || need_bytes == 0u) return false;
    const uint64_t req_end = gva + static_cast<uint64_t>(need_bytes);
    size_t lo = 0u, hi = active_xfb_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (active_xfb_ranges_[mid].prefix_max_end <= gva) lo = mid + 1u;
        else hi = mid;
    }
    uint64_t cov = gva;
    for (size_t i = lo; i < active_xfb_ranges_.size(); ++i) {
        const auto& ax = active_xfb_ranges_[i];
        if (ax.gva > cov) break;
        if (ax.end > cov &&
            (ax.write_draw_idx == UINT32_MAX || ax.write_draw_idx < reader_draw_idx)) {
            cov = ax.end;
            if (cov >= req_end) return true;
        }
    }
    return false;
}

void ParallelRecorder::EvictStaleXfbSsbos(uint32_t cur_frame, const uint64_t* new_va,
                                          const uint64_t* new_end, size_t new_cnt) {
    if (!any_xfb_ssbo_ || gpu_written_ssbo_indices_.empty()) return;
    uint32_t evicted = 0u;
    uint32_t remaining_xfb = 0u;
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx >= ssbo_entries_.size()) continue;
        auto& e = ssbo_entries_[gidx];
        if (!e.gpu_written || !e.xfb_only || e.guest_va == 0ull || e.host_va[0] == 0ull || e.size == 0u) continue;
        // 1. Expire cold XFB-only entries neither written nor read as VBs for > 8 frames.
        bool evict = (e.last_used_frame + 8u < cur_frame) && (e.last_gpu_write_frame + 8u < cur_frame);
        // 2. Evict XFB-only entries whose tracked active XFB sub-spans have all expired or been
        //    overwritten by CPU (and are not rewritten in cur_frame), preventing dead slabs from
        //    lingering over reused CPU heap memory.
        if (!evict && e.last_gpu_write_frame < cur_frame) {
            const uint64_t e_end = e.guest_va + e.size;
            bool has_live_xfb = false;
            for (const auto& ax : active_xfb_ranges_) {
                if (ax.gva >= e_end) break;
                if (ax.end > e.guest_va) { has_live_xfb = true; break; }
            }
            if (!has_live_xfb && new_cnt > 0u) {
                for (size_t i = 0; i < new_cnt; ++i) {
                    if (new_va[i] < e_end && new_end[i] > e.guest_va) {
                        has_live_xfb = true;
                        break;
                    }
                }
            }
            if (!has_live_xfb) evict = true;
        }
        // 3. When a new XFB write overlaps an older XFB entry not written in the last 2 frames
        //    (dynamic heap freed & reused for a new mesh), evict instead of snowball-merging.
        if (!evict && e.last_gpu_write_frame + 2u < cur_frame && new_cnt > 0u) {
            const uint64_t e_end = e.guest_va + e.size;
            for (size_t i = 0; i < new_cnt; ++i) {
                if (new_va[i] < e_end && new_end[i] > e.guest_va) {
                    evict = true;
                    break;
                }
            }
        }
        if (!evict) {
            ++remaining_xfb;
            continue;
        }
        bool has_rb = false;
        for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
            for (const uint32_t rbi : pending_ssbo_readback_[sl]) {
                if (rbi == gidx) { has_rb = true; break; }
            }
            if (has_rb) break;
        }
        if (has_rb) {
            ++remaining_xfb;
            continue;
        }
        if (e.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
            if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
        }
        e = {};
        free_ssbo_entry_slots_.push_back(gidx);
        ++evicted;
    }
    any_xfb_ssbo_ = (remaining_xfb > 0u);
    if (evicted == 0u) return;
    size_t w = 0;
    for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
        const uint32_t gi = gpu_written_ssbo_indices_[i];
        if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
            gpu_written_ssbo_indices_[w++] = gi;
        }
    }
    gpu_written_ssbo_indices_.resize(w);
    RebuildSsboHash();
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

bool ParallelRecorder::EvictRemappedSsbos(const std::pair<uint64_t, uint64_t>* ranges, size_t count) {
    if (!ranges || count == 0u || ssbo_entries_.empty()) return false;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    uint32_t evicted_ro = 0u;
    uint32_t evicted_gw = 0u;
    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ssbo_entries_.size()); ++idx) {
        auto& e = ssbo_entries_[idx];
        if (e.guest_va == 0ull || e.host_va[0] == 0ull || e.size == 0u) continue;
        const uint64_t e_lo = e.guest_va;
        const uint64_t e_sz = e.size;
        bool hit = false;
        for (size_t i = 0; i < count; ++i) {
            const auto [lo, sz] = ranges[i];
            if (sz && (e_lo >= lo ? e_lo - lo < sz : lo - e_lo < e_sz)) {
                hit = true;
                break;
            }
        }
        if (!hit) continue;
        if (e.gpu_written) {
            ++evicted_gw;
            for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                for (uint32_t& rbi : pending_ssbo_readback_[sl]) {
                    if (rbi == idx) rbi = UINT32_MAX;
                }
            }
            if (!deferred_gw_growths_.empty()) {
                deferred_gw_growths_.erase(
                    std::remove_if(deferred_gw_growths_.begin(), deferred_gw_growths_.end(),
                                   [idx](const DeferredGwGrowth& g) { return g.entry_idx == idx; }),
                    deferred_gw_growths_.end());
            }
        } else {
            ++evicted_ro;
        }
        if (e.pool_sz > 0u) {
            retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
            if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
        }
        e = {};
        free_ssbo_entry_slots_.push_back(idx);
    }
    if (evicted_ro == 0u && evicted_gw == 0u) return false;
    if (evicted_ro > 0u) {
        size_t w = 0u;
        for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                ro_ssbo_indices_[w++] = ri;
            }
        }
        ro_ssbo_indices_.resize(w);
        size_t lw = 0u;
        for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
            const uint32_t ri = large_ro_ssbo_indices_[i];
            if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0ull &&
                !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                large_ro_ssbo_indices_[lw++] = ri;
            }
        }
        large_ro_ssbo_indices_.resize(lw);
    }
    if (evicted_gw > 0u) {
        size_t w = 0u;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        MarkGpuWrittenDirty();
    }
    RebuildSsboHash();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (evicted_ro > 0u) {
        if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    }
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    return true;
}

void ParallelRecorder::SyncGpuWrittenEntry(uint32_t eidx, const uint8_t* fastmem_base,
                                           uint64_t (*translate_va)(uint64_t, void*), void* user,
                                           TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    if (e.cpu_no_access) {
        e.last_presync_frame = cur_frame;
        return;
    }
    const uint8_t* pool_entry_base = ssbo_pool_.MappedBase() + e.host_off[0];
    const bool is_large = e.UsesLargeShadow();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const bool use_dp = HasDirtyPageTracking() && (e.last_presync_frame != 0u) &&
                        (e.last_presync_frame + dp_win >= cur_frame);
    const bool can_gpu_patch = (ctx_->CmdUpdateBuffer != nullptr);
    uint32_t* host_w = reinterpret_cast<uint32_t*>(ssbo_pool_.MappedBase() + e.host_off[0]);

    if (is_large) {
        e.EnsureLargeShadowPage(0u, pool_entry_base);
        if (e.last_presync_frame == cur_frame || !e.large_shadow) return;
        const uint32_t total_words = e.size / 4u;
        auto emit_large_patch = [&](LargeSsboPageShadow* pg, uint32_t lw, uint32_t wi, uint32_t val) {
            if (can_gpu_patch) {
                if (pending_cpu_ssbo_patches_.size() < 262144u) {
                    pending_cpu_ssbo_patches_.push_back(
                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, val, eidx, wi});
                }
            } else {
                host_w[wi] = val;
                pg->gpu_words[lw] = val;
                pg->block_hash.valid = false;
            }
        };
        if (use_dp) {
            uint32_t last_clean_page = UINT32_MAX;
            auto read_span_sync = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                if (translate_span != nullptr) return translate_span(g, out_c, user);
                *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
                return translate_va(g, user);
            };
            uint32_t w = 0;
            while (w < total_words) {
                const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (translate_span != nullptr) {
                    cpu = translate_span(gva, &contig, user);
                } else {
                    cpu = translate_va(gva, user);
                    contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                if (!IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                uint32_t k = 0;
                while (k < run_w) {
                    const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                    const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    uint32_t pg_w = pg_rem_b >> 2;
                    if (pg_w == 0u) pg_w = 1u;
                    if (pg_w > run_w - k) pg_w = run_w - k;
                    const bool cpu_touched =
                        IsCpuDirtyPage(caddr) || (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull));
                    if (!cpu_touched) {
                        const uint32_t dp_rem_w =
                            (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                        const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                        k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                        continue;
                    }
                    const uint32_t wi_base = w + k;
                    const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                    const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                    const uint32_t lrem = kLargeSsboPageWords - lw0;
                    const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                    if (page_idx == last_clean_page) {
                        k += chunk_w;
                        continue;
                    }
                    const uint32_t cur_f_guard = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
                    bool pg_created = false;
                    LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                    bool has_init_hash = false;
                    uint64_t cur_page_hash = 0ull;
                    if (!pg && e.large_shadow->HasInitPageHash(page_idx)) {
                        has_init_hash = true;
                        cur_page_hash = HashGuestLargeSsboPageImpl(
                            e.guest_va, e.size, page_idx, fastmem_base, read_span_sync, nullptr);
                        if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                            last_clean_page = page_idx;
                            k += chunk_w;
                            continue;
                        }
                    }
                    if (!pg) {
                        pg = e.large_shadow->EnsurePage(page_idx, total_words, pool_entry_base,
                                                        &pg_created, cur_f_guard);
                    }
                    const bool cpu_touched_cur =
                        IsCpuDirtyPageCurFrame(caddr) || (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull));
                    const uint8_t* pptr = fastmem_base + caddr;
                    if (!pg) {
                        // kMaxLargeShadowPages cap hit: still propagate verified CPU writes into ssbo_pool_
                        // so writes past 16 MiB of dirty shadow pages are never silently dropped.
                        const uint32_t* epw = reinterpret_cast<const uint32_t*>(pool_entry_base) + wi_base;
                        for (uint32_t j = 0; j < chunk_w; ++j) {
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            const uint32_t pv = epw[j];
                            if (gv != pv && (gv != 0u || cpu_touched_cur)) {
                                const uint32_t wi = wi_base + j;
                                if (ctx_->CmdUpdateBuffer != nullptr && pending_cpu_ssbo_patches_.size() < 262144u) {
                                    pending_cpu_ssbo_patches_.push_back(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                                } else {
                                    std::memcpy(ssbo_pool_.MappedBase() + e.host_off[0] + static_cast<size_t>(wi) * 4u,
                                                &gv, 4);
                                }
                            }
                        }
                        const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                        const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                        const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                        if (has_init_hash && lw0 + chunk_w >= page_wc) {
                            e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                        }
                        k += chunk_w;
                        continue;
                    }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == cur_f_guard) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= cur_f_guard);
                            for (uint32_t j = 0; j < chunk_w; ++j) {
                                const uint32_t lw = lw0 + j;
                                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t wi = wi_base + j;
                                if (gv != pg->shadow_words[lw]) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                        continue;
                                    }
                                    pg->shadow_words[lw] = gv;
                                    if (gv != 0u) {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                    } else {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    }
                                    emit_large_patch(pg, lw, wi, gv);
                                } else if (cpu_touched &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != gv) {
                                    if (gv != 0u) {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                    } else {
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    }
                                    emit_large_patch(pg, lw, wi, gv);
                                }
                            }
                    k += chunk_w;
                }
                w += run_w;
            }
        } else {
            for (const auto& pg_ptr : e.large_shadow->pages) {
                LargeSsboPageShadow* pg = pg_ptr.get();
                if (!pg || pg->word_count == 0u) continue;
                const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                uint32_t lw = 0;
                while (lw < pg->word_count) {
                    const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                    uint64_t contig = 0;
                    uint64_t cpu = 0;
                    if (translate_span != nullptr) {
                        cpu = translate_span(gva, &contig, user);
                    } else {
                        cpu = translate_va(gva, user);
                        contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
                    }
                    if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                        const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                        lw += (skip_w > 0u) ? skip_w : 1u;
                        continue;
                    }
                    const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                    const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                    const uint8_t* pptr = fastmem_base + cpu;
                    if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                        for (uint32_t j = 0; j < run_w; ++j) {
                            const uint32_t cur_lw = lw + j;
                            if ((pg->shadow_flags[cur_lw] & kSsboWordForceDmaReadback) != 0u) continue;
                            uint32_t gv = 0;
                            std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                            if (gv != pg->shadow_words[cur_lw]) {
                                pg->shadow_words[cur_lw] = gv;
                                if (gv != 0u) {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                } else {
                                    pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                        (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                }
                                emit_large_patch(pg, cur_lw, page_base_w + cur_lw, gv);
                            }
                        }
                    }
                    lw += run_w;
                }
            }
        }
        e.last_presync_frame = cur_frame;
        return;
    }

    const uint32_t shad_bytes = e.size;
    if (e.shadow_words.empty()) {
        const uint32_t nw = shad_bytes / 4u;
        e.shadow_words.resize(nw);
        std::memcpy(e.shadow_words.data(), pool_entry_base, nw * 4u);
        e.gpu_words = e.shadow_words;
        e.shadow_flags.assign(nw, 0u);
    } else if (e.gpu_words.size() != e.shadow_words.size()) {
        e.gpu_words = e.shadow_words;
    }
    if (e.last_presync_frame == cur_frame) return;
    const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
    if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
    uint32_t* shad_w = e.shadow_words.data();
    uint8_t* flags_w = e.shadow_flags.data();
    auto emit_patch = [&](uint32_t word_idx, uint32_t val) {
        if (can_gpu_patch) {
            if (pending_cpu_ssbo_patches_.size() < 262144u) {
                pending_cpu_ssbo_patches_.push_back(
                    {e.host_off[0] + static_cast<size_t>(word_idx) * 4u, val, eidx, word_idx});
            }
        } else {
            host_w[word_idx] = val;
            if (word_idx < e.gpu_words.size()) {
                e.gpu_words[word_idx] = val;
                e.InvalidateBlockHash(word_idx);
            }
        }
    };

    uint32_t w = 0;
    while (w < nwords) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (nwords - w < avail_w) ? (nwords - w) : avail_w;
        if (use_dp && !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        uint32_t k = 0;
        while (k < run_w) {
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
            uint32_t pg_w = pg_rem_b >> 2;
            if (pg_w == 0u) pg_w = 1u;
            if (pg_w > run_w - k) pg_w = run_w - k;
            const bool cpu_touched = HasDirtyPageTracking() &&
                (IsCpuDirtyPage(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPage(caddr + 3ull)));
            const bool cpu_touched_cur = HasDirtyPageTracking() &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (pg_rem_b < 4u && IsCpuDirtyPageCurFrame(caddr + 3ull)));
            if (use_dp && !cpu_touched) {
                const uint32_t dp_rem_w = (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                continue;
            }
            const uint8_t* pptr = fastmem_base + caddr;
            if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                k += pg_w;
                continue;
            }
            for (uint32_t j = 0; j < pg_w; ++j) {
                const uint32_t wi = w + k + j;
                if ((flags_w[wi] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                if (gv != shad_w[wi]) {
                    shad_w[wi] = gv;
                    if (gv != 0u) {
                        flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                    } else {
                        flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    }
                    emit_patch(wi, gv);
                } else if (cpu_touched && (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                           (wi >= e.gpu_words.size() || e.gpu_words[wi] != gv)) {
                    if (gv != 0u) {
                        flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                        emit_patch(wi, gv);
                    } else if (cpu_touched_cur) {
                        flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                        emit_patch(wi, gv);
                    }
                }
            }
            k += pg_w;
        }
        w += run_w;
    }
    e.last_presync_frame = cur_frame;
}

void ParallelRecorder::PreSyncActiveGpuWrittenSsbos(const uint8_t* fastmem_base,
                                                    uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                    TranslateSpanFn translate_span,
                                                    TranslateSpanWorkerFn translate_span_ts) {
    prof_presync_cnt_ = 0;
    prof_presync_kb_ = 0;
    prof_presync_dirty_ = 0;
    if (!fastmem_base || !translate_va || gpu_written_ssbo_indices_.empty()) return;
    const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const uint32_t n_gw = static_cast<uint32_t>(gpu_written_ssbo_indices_.size());

    if (translate_span_ts == nullptr || ctx_->CmdUpdateBuffer == nullptr) {
        uint64_t total_shad_bytes = 0;
        uint32_t active_cnt = 0;
        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
            if (gidx >= ssbo_entries_.size()) continue;
            auto& e = ssbo_entries_[gidx];
            if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
            if (e.last_presync_frame == cf) continue;
            if (e.last_used_frame + 16u >= cf) {
                const uint64_t shad_bytes = e.UsesLargeShadow()
                    ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                    : static_cast<uint64_t>(e.size);
                total_shad_bytes += shad_bytes;
                ++active_cnt;
                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
            }
        }
        prof_presync_cnt_ = active_cnt;
        prof_presync_kb_ = static_cast<uint32_t>(total_shad_bytes >> 10);
        return;
    }

    const bool has_dp = HasDirtyPageTracking();
    const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const uint64_t tlb_ep = cur_tlb_epoch_;
    psync_chunks_.clear();
    uint32_t active_cnt = 0;
    uint64_t active_bytes = 0;
    size_t large_insert_pos = 0;
    constexpr uint32_t kPreSyncChunkWords = 16384u; // 64 KiB chunks -> zero multi-MiB worker stragglers

    uint32_t evicted_dormant = 0u;
    std::vector<uint32_t> par_need_idx[kMaxWorkers];
    bool used_par_prescan = false;
    if (n_gw >= 64u) {
        struct PreScanCtx {
            ParallelRecorder* self;
            const uint32_t* gw_indices;
            TranslateSpanWorkerFn tspan_ts;
            void* user;
            uint64_t tlb_ep;
            uint32_t cf;
            uint32_t dp_win;
            bool has_dp;
            std::vector<uint32_t>* need;
            uint32_t active_cnt[kMaxWorkers]{};
            uint64_t active_bytes[kMaxWorkers]{};
        } sctx{this, gpu_written_ssbo_indices_.data(), translate_span_ts, user, tlb_ep, cf, dp_win, has_dp,
               par_need_idx};
        RunParallelExact(
            n_gw, kMaxWorkers,
            [](uint32_t begin, uint32_t end, uint32_t wid, void* u) {
                auto* sc = static_cast<PreScanCtx*>(u);
                const uint32_t widx = wid & 3u;
                auto& need = sc->need[widx];
                auto* self = sc->self;
                const uint32_t cf = sc->cf;
                const uint64_t tlb_ep = sc->tlb_ep;
                const uint32_t dp_win = sc->dp_win;
                const bool has_dp = sc->has_dp;
                uint32_t loc_act = 0u;
                uint64_t loc_bytes = 0ull;
                for (uint32_t i = begin; i < end; ++i) {
                    const uint32_t gidx = sc->gw_indices[i];
                    if (gidx >= self->ssbo_entries_.size()) continue;
                    auto& e = self->ssbo_entries_[gidx];
                    if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) continue;
                    if (e.cpu_no_access) {
                        e.last_presync_frame = cf;
                        continue;
                    }
                    if (e.last_presync_frame == cf) continue;
                    if (e.last_used_frame + 16u < cf) {
                        if (e.last_gpu_write_frame + 16u < cf) {
                            if (has_dp) {
                                if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                                    uint64_t contig = 0ull;
                                    e.cached_cpu_va = sc->tspan_ts(e.guest_va, &contig, widx, sc->user);
                                    e.cached_contig = contig;
                                    e.cached_tlb_epoch = tlb_ep;
                                }
                                if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                                    e.cached_contig >= e.size &&
                                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                                    !self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                                    continue;
                                }
                            }
                            need.push_back(i);
                        }
                        continue;
                    }
                    const bool is_large = e.UsesLargeShadow();
                    const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                                        (e.last_presync_frame + dp_win >= cf);
                    if (use_dp && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty())) {
                        if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                            uint64_t contig = 0ull;
                            e.cached_cpu_va = sc->tspan_ts(e.guest_va, &contig, widx, sc->user);
                            e.cached_contig = contig;
                            e.cached_tlb_epoch = tlb_ep;
                        }
                        if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                            e.cached_contig >= e.size &&
                            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                            !self->IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                            e.last_presync_frame = cf;
                            ++loc_act;
                            loc_bytes += is_large
                                ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
                                : static_cast<uint64_t>(e.size);
                            continue;
                        }
                    }
                    need.push_back(i);
                }
                sc->active_cnt[widx] = loc_act;
                sc->active_bytes[widx] = loc_bytes;
            },
            &sctx);
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            active_cnt += sctx.active_cnt[w];
            active_bytes += sctx.active_bytes[w];
        }
        used_par_prescan = true;
    }

    auto process_presync_idx = [&](uint32_t i) {
        const uint32_t gidx = gpu_written_ssbo_indices_[i];
        if (gidx >= ssbo_entries_.size()) return;
        auto& e = ssbo_entries_[gidx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.size < 4u) return;
        if (e.cpu_no_access) {
            e.last_presync_frame = cf;
            return;
        }
        if (e.last_presync_frame == cf) return;
        if (e.last_used_frame + 16u < cf) {
            if (e.last_gpu_write_frame + 16u < cf) {
                bool cpu_dirty_dormant = !has_dp;
                if (has_dp) {
                    if (tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
                        e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull) {
                        cpu_dirty_dormant = IsCpuDirtyPageRange(e.cached_cpu_va, e.size);
                    } else {
                        uint64_t off = 0ull;
                        while (off < e.size) {
                            uint64_t contig = 0ull;
                            const uint64_t cva = translate_span_ts(e.guest_va + off, &contig, 0u, user);
                            if (off == 0ull && tlb_ep != 0ull) {
                                e.cached_cpu_va = cva;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = tlb_ep;
                            }
                            const uint64_t step = (contig > 0ull)
                                ? ((e.size - off < contig) ? (e.size - off) : contig)
                                : (0x1000ull - ((e.guest_va + off) & 0xFFFull));
                            if (cva >= 0x100000ull && cva < 0x4000000000ull && contig > 0ull &&
                                IsCpuDirtyPageRange(cva, step)) {
                                cpu_dirty_dormant = true;
                                break;
                            }
                            off += (step > 0ull) ? step : 0x1000ull;
                        }
                    }
                }
                if (cpu_dirty_dormant) {
                    bool has_rb = false;
                    for (uint32_t sl = 0u; sl < kFramesInFlight; ++sl) {
                        for (const uint32_t rbi : pending_ssbo_readback_[sl]) {
                            if (rbi == gidx) { has_rb = true; break; }
                        }
                        if (has_rb) break;
                    }
                    if (!has_rb) {
                        // Verify guest RAM inside this dormant buffer actually changed (never evict a live
                        // GPU-written scene/terrain buffer due to a coarse 16 KiB shared-page dirty hit).
                        bool actually_modified = false;
                        auto read_span_d = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                            return translate_span_ts(g, out_c, 0u, user);
                        };
                        if (e.UsesLargeShadow() && e.large_shadow) {
                            const uint32_t num_pages = (e.size + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
                            for (uint32_t p = 0u; p < num_pages && !actually_modified; ++p) {
                                const uint64_t poff = static_cast<uint64_t>(p) << kLargeSsboPageShift;
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + poff, &cg, 0u, user);
                                const uint32_t rem_b = e.size - static_cast<uint32_t>(poff);
                                const uint32_t len_b = ((rem_b < kLargeSsboPageBytes) ? rem_b : kLargeSsboPageBytes) & ~3u;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) continue;
                                if (has_dp && !IsCpuDirtyPageRange(c, (len_b < cg) ? len_b : cg)) continue;
                                if (auto* pg = e.large_shadow->FindPage(p)) {
                                    alignas(16) uint8_t tmp[kLargeSsboPageBytes];
                                    (void)HashGuestLargeSsboPageImpl(e.guest_va, e.size, p, fastmem_base, read_span_d, tmp);
                                    if (std::memcmp(tmp, pg->shadow_words, static_cast<size_t>(pg->word_count) * 4u) != 0) {
                                        actually_modified = true;
                                    }
                                } else if (e.large_shadow->HasInitPageHash(p)) {
                                    const uint64_t cur_h = HashGuestLargeSsboPageImpl(
                                        e.guest_va, e.size, p, fastmem_base, read_span_d, nullptr);
                                    if (cur_h != e.large_shadow->init_page_hashes[p]) {
                                        actually_modified = true;
                                    }
                                } else {
                                    actually_modified = true;
                                }
                            }
                        } else if (!e.shadow_words.empty()) {
                            const uint32_t total_b = static_cast<uint32_t>(e.shadow_words.size()) * 4u;
                            uint32_t off_b = 0u;
                            while (off_b < total_b && !actually_modified) {
                                uint64_t cg = 0ull;
                                const uint64_t c = translate_span_ts(e.guest_va + off_b, &cg, 0u, user);
                                const uint32_t need = total_b - off_b;
                                if (c < 0x100000ull || c >= 0x4000000000ull || cg == 0ull) {
                                    const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>((e.guest_va + off_b) & 0xFFFu);
                                    off_b += (need < pg_rem) ? need : pg_rem;
                                    continue;
                                }
                                const uint32_t take = (need < cg) ? need : static_cast<uint32_t>(cg);
                                if ((!has_dp || IsCpuDirtyPageRange(c, take)) &&
                                    std::memcmp(fastmem_base + c,
                                                reinterpret_cast<const uint8_t*>(e.shadow_words.data()) + off_b,
                                                take) != 0) {
                                    actually_modified = true;
                                }
                                off_b += take;
                            }
                        } else {
                            actually_modified = true;
                        }
                        if (actually_modified) {
                            if (e.pool_sz > 0u) {
                                retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cf});
                                if (e.host_va[1] != 0ull) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cf});
                            }
                            e = {};
                            free_ssbo_entry_slots_.push_back(gidx);
                            ++evicted_dormant;
                        }
                    }
                }
            }
            return;
        }
        const bool is_large = e.UsesLargeShadow();
        ++active_cnt;
        active_bytes += is_large
            ? (e.large_shadow ? static_cast<uint64_t>(e.large_shadow->pages.size()) * kLargeSsboPageBytes : kLargeSsboPageBytes)
            : static_cast<uint64_t>(e.size);
        const bool use_dp = has_dp && (e.last_presync_frame != 0u) &&
                            (e.last_presync_frame + dp_win >= cf);
        if (use_dp && (is_large ? (e.large_shadow != nullptr) : !e.shadow_words.empty()) &&
            tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep && e.cached_contig >= e.size &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
            e.last_presync_frame = cf;
            return;
        }
        e.last_presync_frame = cf;
        if (is_large) {
            e.EnsureLargeShadowPage(0u, pool_base + e.host_off[0]);
            if (!e.large_shadow) return;
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            // Place large entries first so workers begin long scans immediately.
            psync_chunks_.insert(psync_chunks_.begin() + static_cast<ptrdiff_t>(large_insert_pos++),
                                 PreSyncChunk{gidx, 0u, e.size / 4u, 1u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
        } else {
            const uint32_t nw = e.size / 4u;
            if (e.shadow_words.empty()) {
                e.shadow_words.resize(nw);
                std::memcpy(e.shadow_words.data(), pool_base + e.host_off[0], nw * 4u);
                e.gpu_words = e.shadow_words;
                e.shadow_flags.assign(nw, 0u);
            } else {
                if (e.gpu_words.size() != e.shadow_words.size()) e.gpu_words = e.shadow_words;
                if (e.shadow_flags.size() < e.shadow_words.size()) e.shadow_flags.resize(e.shadow_words.size(), 0u);
            }
            if (tlb_ep != 0ull && e.cached_tlb_epoch != tlb_ep) {
                uint64_t contig = 0ull;
                e.cached_cpu_va = translate_span_ts(e.guest_va, &contig, 0u, user);
                e.cached_contig = contig;
                e.cached_tlb_epoch = tlb_ep;
            }
            if (use_dp && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep &&
                e.cached_contig >= e.size &&
                e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                !IsCpuDirtyPageRange(e.cached_cpu_va, e.size)) {
                return;
            }
            const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
            if (nwords <= kPreSyncChunkWords) {
                psync_chunks_.push_back(PreSyncChunk{gidx, 0u, nwords, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
            } else {
                for (uint32_t w0 = 0u; w0 < nwords; w0 += kPreSyncChunkWords) {
                    const uint32_t w1 = (w0 + kPreSyncChunkWords < nwords) ? (w0 + kPreSyncChunkWords) : nwords;
                    psync_chunks_.push_back(PreSyncChunk{gidx, w0, w1, 0u, static_cast<uint8_t>(use_dp ? 1u : 0u)});
                }
            }
        }
    };
    if (used_par_prescan) {
        for (uint32_t w = 0u; w < kMaxWorkers; ++w) {
            for (const uint32_t i : par_need_idx[w]) process_presync_idx(i);
        }
    } else {
        for (uint32_t i = 0; i < n_gw; ++i) process_presync_idx(i);
    }

    if (evicted_dormant > 0u) {
        size_t gw_w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0ull && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[gw_w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(gw_w);
        RebuildSsboHash();
        MarkGpuWrittenDirty();
        RefreshGpuWrittenRanges();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    }

    prof_presync_cnt_ = active_cnt;
    prof_presync_kb_ = static_cast<uint32_t>(active_bytes >> 10);
    if (psync_chunks_.empty()) return;

    for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) psync_patches_[wi].clear();

    struct PreSyncCtx {
        ParallelRecorder* self;
        const PreSyncChunk* chunks;
        uint32_t n_chunks;
        uint32_t large_count;
        const uint8_t* fastmem;
        TranslateSpanWorkerFn tspan_ts;
        void* user;
        uint64_t tlb_ep;
        uint32_t cur_frame;
        std::atomic<uint32_t> next_chunk{0};
        std::atomic<uint32_t> dirty_cnt{0};
    } pctx{this, psync_chunks_.data(), static_cast<uint32_t>(psync_chunks_.size()),
           static_cast<uint32_t>(large_insert_pos),
           fastmem_base, translate_span_ts, user, tlb_ep, cf, {0}, {0}};

    auto worker_body = [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
        auto* c = static_cast<PreSyncCtx*>(u);
        const uint32_t widx = wid & 3u;
        auto& out_patches = c->self->psync_patches_[widx];
        const bool has_dp_loc = c->self->HasDirtyPageTracking();
        const uint8_t* pool = c->self->ssbo_pool_.MappedBase();
        const uint64_t ep = c->tlb_ep;
        uint32_t local_dirty = 0;
        uint32_t batch_cur = 0u;
        uint32_t batch_end = 0u;
        for (;;) {
            uint32_t ci;
            if (batch_cur < batch_end) {
                ci = batch_cur++;
            } else {
                const uint32_t peek = c->next_chunk.load(std::memory_order_relaxed);
                if (peek >= c->n_chunks) break;
                const uint32_t step = (peek < c->large_count) ? 1u : 2u;
                const uint32_t base = c->next_chunk.fetch_add(step, std::memory_order_relaxed);
                if (base >= c->n_chunks) break;
                ci = base;
                batch_cur = base + 1u;
                batch_end = (base + step < c->n_chunks) ? (base + step) : c->n_chunks;
            }
            const auto& ch = c->chunks[ci];
            const uint32_t gidx = ch.gidx;
            auto& e = c->self->ssbo_entries_[gidx];
            const bool use_dp = (ch.use_dp != 0u);
            if (ch.is_large != 0u) {
                const uint8_t* entry_pool = pool + e.host_off[0];
                const uint32_t total_words = ch.w_end;
                bool entry_dirty = false;
                if (!use_dp) {
                    for (const auto& pg_ptr : e.large_shadow->pages) {
                        LargeSsboPageShadow* pg = pg_ptr.get();
                        if (!pg || pg->word_count == 0u) continue;
                        const uint32_t page_base_w = pg->page_idx << kSsboHashBlockShift;
                        uint32_t lw = 0;
                        while (lw < pg->word_count) {
                            const uint64_t gva = e.guest_va + static_cast<uint64_t>(page_base_w + lw) * 4ull;
                            uint64_t contig = 0;
                            const uint64_t cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                                const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                                lw += (skip_w > 0u) ? skip_w : 1u;
                                continue;
                            }
                            const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                            const uint32_t run_w = (pg->word_count - lw < avail_w) ? (pg->word_count - lw) : avail_w;
                            const uint8_t* pptr = c->fastmem + cpu;
                            const bool guard_untracked_gpu =
                                (pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            if (std::memcmp(pptr, pg->shadow_words + lw, static_cast<size_t>(run_w) * 4u) != 0) {
                                for (uint32_t j = 0; j < run_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    const uint32_t cur_lw = lw + j;
                                    const uint32_t wi = page_base_w + cur_lw;
                                    const uint32_t pv = pg->shadow_words[cur_lw];
                                    if (gv != pv && out_patches.size() < 262144u) {
                                        const uint64_t caddr_j = cpu + static_cast<uint64_t>(j) * 4ull;
                                        const bool cpu_touched_j = !has_dp_loc || c->self->IsCpuDirtyPage(caddr_j);
                                        const bool cpu_touched_cur_j =
                                            !has_dp_loc || c->self->IsCpuDirtyPageCurFrame(caddr_j);
                                        if (!cpu_touched_j &&
                                            ((pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u ||
                                             guard_untracked_gpu)) {
                                            continue;
                                        }
                                        if ((guard_untracked_gpu ||
                                             (pg->shadow_flags[cur_lw] & kSsboWordGpuWrote) != 0u) &&
                                            pv != 0u && gv == 0u && !cpu_touched_cur_j) {
                                            pg->shadow_words[cur_lw] = gv;
                                            pg->gpu_words[cur_lw] = pv;
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordGpuWrote) &
                                                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                            continue;
                                        }
                                        pg->shadow_words[cur_lw] = gv;
                                        if (gv != 0u) {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[cur_lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[cur_lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                        }
                                        out_patches.push_back(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                            }
                            lw += run_w;
                        }
                    }
                }
                if (use_dp || has_dp_loc) {
                    uint32_t last_clean_page = UINT32_MAX;
                    auto read_span_w = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
                        return c->tspan_ts(g, out_c, widx, c->user);
                    };
                    uint32_t w = 0;
                    while (w < total_words) {
                        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
                        uint64_t contig = 0;
                        uint64_t cpu = 0;
                        if (w == 0u && ep != 0ull && e.cached_tlb_epoch == ep) {
                            cpu = e.cached_cpu_va;
                            contig = e.cached_contig;
                        } else {
                            cpu = c->tspan_ts(gva, &contig, widx, c->user);
                            if (w == 0u && ep != 0ull) {
                                e.cached_cpu_va = cpu;
                                e.cached_contig = contig;
                                e.cached_tlb_epoch = ep;
                            }
                        }
                        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                            w += (skip_w > 0u) ? skip_w : 1u;
                            continue;
                        }
                        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                        const uint32_t run_w = (total_words - w < avail_w) ? (total_words - w) : avail_w;
                        if (!c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                            w += run_w;
                            continue;
                        }
                        uint32_t k = 0;
                        while (k < run_w) {
                            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                            const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                            uint32_t pg_w = pg_rem_b >> 2;
                            if (pg_w == 0u) pg_w = 1u;
                            if (pg_w > run_w - k) pg_w = run_w - k;
                            const bool cpu_touched =
                                c->self->IsCpuDirtyPage(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull));
                            if (!cpu_touched) {
                                const uint32_t dp_rem_w =
                                    (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                                const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                                k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                                continue;
                            }
                            const uint32_t wi_base = w + k;
                            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
                            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
                            const uint32_t lrem = kLargeSsboPageWords - lw0;
                            const uint32_t chunk_w = (pg_w < lrem) ? pg_w : lrem;
                            if (page_idx == last_clean_page) {
                                k += chunk_w;
                                continue;
                            }
                            bool pg_created = false;
                            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
                            bool has_init_hash = false;
                            uint64_t cur_page_hash = 0ull;
                            if (!pg && e.large_shadow->HasInitPageHash(page_idx)) {
                                has_init_hash = true;
                                cur_page_hash = HashGuestLargeSsboPageImpl(
                                    e.guest_va, e.size, page_idx, c->fastmem, read_span_w, nullptr);
                                if (cur_page_hash == e.large_shadow->init_page_hashes[page_idx]) {
                                    last_clean_page = page_idx;
                                    k += chunk_w;
                                    continue;
                                }
                            }
                            if (!pg) {
                                pg = e.large_shadow->EnsurePage(page_idx, total_words, entry_pool,
                                                                &pg_created, c->cur_frame);
                            }
                            const bool cpu_touched_cur =
                                c->self->IsCpuDirtyPageCurFrame(caddr) ||
                                (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull));
                            const uint8_t* pptr = c->fastmem + caddr;
                            if (!pg) {
                                const uint32_t* epw = reinterpret_cast<const uint32_t*>(entry_pool) + wi_base;
                                for (uint32_t j = 0; j < chunk_w; ++j) {
                                    uint32_t gv = 0;
                                    std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                    if (gv != epw[j] && (gv != 0u || cpu_touched_cur) && out_patches.size() < 262144u) {
                                        const uint32_t wi = wi_base + j;
                                        out_patches.push_back(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                }
                                const uint32_t page_base_w = page_idx << kSsboHashBlockShift;
                                const uint32_t rem_pw = (total_words > page_base_w) ? (total_words - page_base_w) : 0u;
                                const uint32_t page_wc = (rem_pw < kLargeSsboPageWords) ? rem_pw : kLargeSsboPageWords;
                                if (has_init_hash && lw0 + chunk_w >= page_wc) {
                                    e.large_shadow->init_page_hashes[page_idx] = cur_page_hash;
                                }
                                k += chunk_w;
                                continue;
                            }
                            if (!cpu_touched &&
                                std::memcmp(pptr, pg->shadow_words + lw0, static_cast<size_t>(chunk_w) * 4u) == 0) {
                                k += chunk_w;
                                continue;
                            }
                            const bool guard_untracked_gpu =
                                (pg_created || pg->created_frame == c->cur_frame) &&
                                (e.last_gpu_write_frame != 0u) &&
                                (e.last_gpu_write_frame + 4u >= c->cur_frame);
                            for (uint32_t j = 0; j < chunk_w;) {
                                if (j + 8u <= chunk_w) {
#ifdef __AVX2__
                                    const __m256i vg = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                                    const __m256i vs = _mm256_loadu_si256(
                                        reinterpret_cast<const __m256i*>(pg->shadow_words + lw0 + j));
                                    if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                        if (!cpu_touched) {
                                            j += 8u;
                                            continue;
                                        }
                                        const __m256i vgpu = _mm256_loadu_si256(
                                            reinterpret_cast<const __m256i*>(pg->gpu_words + lw0 + j));
                                        if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                            j += 8u;
                                            continue;
                                        }
                                        uint64_t f8 = 0;
                                        std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                        if ((f8 & 0x0101010101010101ull) == 0ull) {
                                            j += 8u;
                                            continue;
                                        }
                                    }
#else
                                    uint64_t f8 = 0;
                                    if (cpu_touched) std::memcpy(&f8, pg->shadow_flags + lw0 + j, 8);
                                    if ((!cpu_touched || (f8 & 0x0101010101010101ull) == 0ull) &&
                                        std::memcmp(pptr + static_cast<size_t>(j) * 4u, pg->shadow_words + lw0 + j, 32u) == 0) {
                                        j += 8u;
                                        continue;
                                    }
#endif
                                }
                                uint32_t gv = 0;
                                std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                                const uint32_t lw = lw0 + j;
                                const uint32_t wi = wi_base + j;
                                if (gv != pg->shadow_words[lw]) {
                                    const uint32_t pv = pg->shadow_words[lw];
                                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                                        pg->shadow_words[lw] = gv;
                                        pg->gpu_words[lw] = pv;
                                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                                    } else if (out_patches.size() < 262144u) {
                                        pg->shadow_words[lw] = gv;
                                        if (gv != 0u) {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                        } else {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                        }
                                        out_patches.push_back(
                                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                        entry_dirty = true;
                                    }
                                } else if (cpu_touched &&
                                           (pg->shadow_flags[lw] & kSsboWordGpuWrote) != 0u &&
                                           pg->gpu_words[lw] != gv) {
                                    if (out_patches.size() < 262144u) {
                                        if (gv != 0u) {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                            out_patches.push_back(
                                                {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                            entry_dirty = true;
                                        } else if (cpu_touched_cur) {
                                            pg->shadow_flags[lw] = static_cast<uint8_t>(
                                                (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                            out_patches.push_back(
                                                {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                            entry_dirty = true;
                                        }
                                    }
                                }
                                ++j;
                            }
                            k += chunk_w;
                        }
                        w += run_w;
                    }
                }
                if (entry_dirty) ++local_dirty;
                continue;
            }

            uint32_t* shad_w = e.shadow_words.data();
            const uint32_t* gpu_w = e.gpu_words.data();
            uint8_t* flags_w = e.shadow_flags.data();
            bool chunk_dirty = false;
            uint32_t w = ch.w_begin;
            const uint32_t w_end = ch.w_end;
            while (w < w_end) {
                const uint64_t byte_off = static_cast<uint64_t>(w) * 4ull;
                const uint64_t gva = e.guest_va + byte_off;
                uint64_t contig = 0;
                uint64_t cpu = 0;
                if (w == ch.w_begin && ep != 0ull && e.cached_tlb_epoch == ep &&
                    e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
                    byte_off + 4ull <= e.cached_contig) {
                    cpu = e.cached_cpu_va + byte_off;
                    contig = e.cached_contig - byte_off;
                } else {
                    cpu = c->tspan_ts(gva, &contig, widx, c->user);
                }
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
                    const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
                    w += (skip_w > 0u) ? skip_w : 1u;
                    continue;
                }
                const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
                const uint32_t run_w = (w_end - w < avail_w) ? (w_end - w) : avail_w;
                if (use_dp && !c->self->IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
                    w += run_w;
                    continue;
                }
                uint32_t k = 0;
                while (k < run_w) {
                    const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
                    const uint32_t pg_rem_b = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                    uint32_t pg_w = pg_rem_b >> 2;
                    if (pg_w == 0u) pg_w = 1u;
                    if (pg_w > run_w - k) pg_w = run_w - k;
                    const bool cpu_touched = has_dp_loc &&
                        (c->self->IsCpuDirtyPage(caddr) ||
                         (pg_rem_b < 4u && c->self->IsCpuDirtyPage(caddr + 3ull)));
                    const bool cpu_touched_cur = has_dp_loc &&
                        (c->self->IsCpuDirtyPageCurFrame(caddr) ||
                         (pg_rem_b < 4u && c->self->IsCpuDirtyPageCurFrame(caddr + 3ull)));
                    if (use_dp && !cpu_touched) {
                        const uint32_t dp_rem_w =
                            (cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u))) >> 2;
                        const uint32_t skip_w = (dp_rem_w > pg_w) ? dp_rem_w : pg_w;
                        k += (skip_w < run_w - k) ? skip_w : (run_w - k);
                        continue;
                    }
                    const uint8_t* pptr = c->fastmem + caddr;
                    if (!cpu_touched && std::memcmp(pptr, shad_w + w + k, static_cast<size_t>(pg_w) * 4u) == 0) {
                        k += pg_w;
                        continue;
                    }
                    for (uint32_t j = 0; j < pg_w;) {
                        if (j + 8u <= pg_w) {
#ifdef __AVX2__
                            const __m256i vg = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(pptr + static_cast<size_t>(j) * 4u));
                            const __m256i vs = _mm256_loadu_si256(
                                reinterpret_cast<const __m256i*>(shad_w + w + k + j));
                            if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vs)) == -1) {
                                if (!cpu_touched) {
                                    j += 8u;
                                    continue;
                                }
                                const __m256i vgpu = _mm256_loadu_si256(
                                    reinterpret_cast<const __m256i*>(gpu_w + w + k + j));
                                if (_mm256_movemask_epi8(_mm256_cmpeq_epi32(vg, vgpu)) == -1) {
                                    j += 8u;
                                    continue;
                                }
                                uint64_t f8 = 0;
                                std::memcpy(&f8, flags_w + w + k + j, 8);
                                if ((f8 & 0x0101010101010101ull) == 0ull) {
                                    j += 8u;
                                    continue;
                                }
                            }
#else
                            uint64_t f8 = 0;
                            if (cpu_touched) std::memcpy(&f8, flags_w + w + k + j, 8);
                            if ((!cpu_touched || (f8 & 0x0101010101010101ull) == 0ull) &&
                                std::memcmp(pptr + static_cast<size_t>(j) * 4u, shad_w + w + k + j, 32u) == 0) {
                                j += 8u;
                                continue;
                            }
#endif
                        }
                        uint32_t gv = 0;
                        std::memcpy(&gv, pptr + static_cast<size_t>(j) * 4u, 4);
                        const uint32_t wi = w + k + j;
                        if (gv != shad_w[wi]) {
                            if (out_patches.size() < 262144u) {
                                shad_w[wi] = gv;
                                if (gv != 0u) {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                } else {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                }
                                out_patches.push_back(
                                    {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                chunk_dirty = true;
                            }
                        } else if (cpu_touched && (flags_w[wi] & kSsboWordGpuWrote) != 0u &&
                                   gpu_w[wi] != gv) {
                            if (out_patches.size() < 262144u) {
                                if (gv != 0u) {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                                    out_patches.push_back(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                    chunk_dirty = true;
                                } else if (cpu_touched_cur) {
                                    flags_w[wi] = static_cast<uint8_t>((flags_w[wi] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                                    out_patches.push_back(
                                        {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, gidx, wi});
                                    chunk_dirty = true;
                                }
                            }
                        }
                        ++j;
                    }
                    k += pg_w;
                }
                w += run_w;
            }
            if (chunk_dirty) ++local_dirty;
        }
        if (local_dirty) c->dirty_cnt.fetch_add(local_dirty, std::memory_order_relaxed);
    };

    if (pctx.n_chunks >= 8u) {
        RunParallelFor(pctx.n_chunks, worker_body, &pctx);
    } else {
        worker_body(0u, 1u, 0u, &pctx);
    }

    prof_presync_dirty_ = pctx.dirty_cnt.load(std::memory_order_relaxed);
    bool direct_flushed_overflow = false;
    uint8_t* pool_mut = ssbo_pool_.MappedBase();
    for (uint32_t wi = 0; wi < kMaxWorkers; ++wi) {
        for (const auto& p : psync_patches_[wi]) {
            if (pending_cpu_ssbo_patches_.size() < 262144u) {
                pending_cpu_ssbo_patches_.push_back(p);
            } else {
                // Overflow beyond CmdUpdateBuffer budget: synchronize prev_slot fence once and
                // apply directly to ssbo_pool_ so CPU writes are NEVER silently dropped.
                if (!direct_flushed_overflow) {
                    CompleteSlotFence(cur_slot_ ^ 1u);
                    direct_flushed_overflow = true;
                }
                std::memcpy(pool_mut + p.host_off, &p.value, 4u);
                if (p.entry_idx < ssbo_entries_.size()) {
                    auto& se = ssbo_entries_[p.entry_idx];
                    if (se.UsesLargeShadow()) {
                        if (se.large_shadow) {
                            if (auto* pg = se.large_shadow->FindPage(p.word_idx >> kSsboHashBlockShift)) {
                                const uint32_t lw = p.word_idx & (kLargeSsboPageWords - 1u);
                                if (lw < pg->word_count) {
                                    pg->gpu_words[lw] = p.value;
                                    pg->block_hash.valid = false;
                                }
                            }
                        }
                    } else if (p.word_idx < se.gpu_words.size()) {
                        se.gpu_words[p.word_idx] = p.value;
                        se.InvalidateBlockHash(p.word_idx);
                    }
                }
            }
        }
    }
}

void ParallelRecorder::RebuildSsboHash() {
    const auto begin = platform::NowNs();
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const uint64_t gva = ssbo_entries_[i].guest_va;
        if (gva == 0) continue;
        uint64_t hh = (gva >> 4) * 0x9e3779b97f4a7c15ull;
        hh ^= hh >> 33;
        size_t sl = static_cast<size_t>(hh) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[sl] >= 0) sl = (sl + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[sl] = static_cast<int32_t>(i);
    }
    storage_timing_.hash_ns += platform::NowNs() - begin;
}

uint32_t ParallelRecorder::ComputeGeometricGwGrowSize(uint32_t eidx, uint32_t min_need,
                                                      bool exact_size,
                                                      TranslateSpanFn translate_span, void* user) {
    if (exact_size || eidx >= ssbo_entries_.size() || min_need >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const auto& e = ssbo_entries_[eidx];
    if (e.guest_va == 0ull || e.size >= StorageSpan::kMaxShadow) {
        return min_need;
    }
    const uint32_t doubled = e.size * 2u;
    uint32_t target = (doubled > min_need) ? doubled : min_need;
    if (target < 4096u) target = 4096u;
    uint32_t geo = 4096u;
    while (geo < target && geo < StorageSpan::kMaxShadow) geo <<= 1;
    if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
    if (geo <= min_need) return min_need;

    uint32_t cap = geo;
    RefreshAllGwRanges();
    if (!all_gw_ranges_.empty()) {
        auto it = std::upper_bound(
            all_gw_ranges_.begin(), all_gw_ranges_.end(), e.guest_va,
            [](uint64_t g, const GpuSsboRange& r) { return g < r.gva; });
        while (it != all_gw_ranges_.end() && it->entry_idx == eidx) ++it;
        if (it != all_gw_ranges_.end() && it->gva > e.guest_va) {
            const uint64_t gap = it->gva - e.guest_va;
            if (gap < cap) cap = static_cast<uint32_t>(gap);
        }
    }
    if (cap > min_need && translate_span != nullptr) {
        uint64_t cg = 0ull;
        const uint64_t cva = translate_span(e.guest_va, &cg, user);
        if (cva >= 0x100000ull && cva < 0x4000000000ull) {
            if (cg < cap) cap = static_cast<uint32_t>(cg);
        } else {
            cap = min_need;
        }
    }
    return (cap > min_need) ? cap : min_need;
}

bool ParallelRecorder::GrowGpuWrittenSsbo(uint32_t eidx, uint32_t new_sz, uint32_t cur_frame,
                                          const uint8_t* fastmem_base,
                                          uint64_t (*translate_va)(uint64_t, void*), void* user,
                                          TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va) return false;
    auto& e0 = ssbo_entries_[eidx];
    if (!e0.gpu_written || e0.host_va[0] == 0 || new_sz <= e0.size) return false;
    constexpr uint32_t kMaxGwSz = 64u * 1024u * 1024u;
    if (new_sz > kMaxGwSz) new_sz = kMaxGwSz;
    if (new_sz <= e0.size) return false;

    const uint64_t base_gva = e0.guest_va;
    const auto grow_begin = platform::NowNs();
    ++storage_timing_.growths;
    RefreshAllGwRanges();
    StorageSpan span{base_gva, new_sz};
    const size_t pos = span.IsolatedGrowthIndex(all_gw_ranges_, eidx, e0.size);
    const bool isolated = pos < all_gw_ranges_.size();
    if (!isolated) {
        if (span.Expand(gpu_written_ssbo_indices_, ssbo_entries_)) new_sz = span.bytes;
        // Also expand past any tail-overlapping GW entries when growing beyond kMaxShadow (up to kMaxGwSz)
        // so split-brain overlapping GPU-written slices never coexist.
        for (;;) {
            uint32_t prev_sz = new_sz;
            for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
                const uint64_t req = (o.guest_va - base_gva) + o.size;
                if (req > new_sz && req <= kMaxGwSz) {
                    new_sz = static_cast<uint32_t>(req);
                }
            }
            if (new_sz == prev_sz) break;
        }
    }

    const uint32_t prev_slot = cur_slot_ ^ 1u;
    const bool prev_slot_active = IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot);
    bool already_deferred = false;
    for (const auto& dg : deferred_gw_growths_) {
        if (dg.entry_idx == eidx) {
            already_deferred = true;
            break;
        }
    }
    const bool prev_slot_may_touch =
        !isolated || already_deferred ||
        (e0.last_used_frame + 1u >= cur_frame && e0.last_used_frame < cur_frame) ||
        (e0.last_gpu_write_frame + 1u >= cur_frame && e0.last_gpu_write_frame < cur_frame) ||
        (e0.last_rb_enqueued_frame + 1u >= cur_frame && e0.last_rb_enqueued_frame < cur_frame);
    const bool was_large0 = e0.UsesLargeShadow();
    const bool now_large0 = (new_sz > 524288u);
    const bool word_aligned_sizes = ((e0.size & 3u) == 0u) && ((new_sz & 3u) == 0u);
    // Small appends can stay in the already committed 256-byte allocation with zero fence wait.
    // Isolated <=512 KiB relocating growths while prev_slot is in flight allocate a fresh slice,
    // populate [old_sz, new_sz) from guest RAM, retire old_off on cur_frame, and defer copying
    // [0, old_sz) from old_off -> new_off to CommitStagedSsboDeltas() after post-wake drain.
    const bool in_place =
        isolated && !e0.host_va[1] && new_sz <= e0.pool_sz && !already_deferred &&
        (!prev_slot_active || !prev_slot_may_touch || !e0.shadow_words.empty() || e0.cpu_no_access || was_large0) &&
        (!prev_slot_active || (e0.size & 63u) == 0u || (!now_large0 && word_aligned_sizes));
    const bool defer_reloc =
        !in_place && isolated && !e0.host_va[1] && !was_large0 && !now_large0 && !already_deferred &&
        prev_slot_may_touch && prev_slot_active && word_aligned_sizes &&
        (!e0.shadow_words.empty() || e0.cpu_no_access) &&
        ctx_ != nullptr && ctx_->CmdUpdateBuffer != nullptr;
    const bool use_staged_tail = in_place && prev_slot_active && ((e0.size & 63u) != 0u);

    if (!in_place && !defer_reloc) {
        if ((prev_slot_may_touch || !deferred_gw_growths_.empty()) &&
            (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
            ++prof_ssbo_fence_waits_[0];
            CompleteSlotFence(prev_slot);
            DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                               cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                               /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                               /*priority_only=*/false,
                                               /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
        }
        if (!deferred_gw_growths_.empty() &&
            !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
            CommitDeferredGwGrowths();
        }
    }

    void* ncpu0 = nullptr;
    uint64_t nhva0 = 0;
    size_t noff0 = 0;
    uint32_t npsz = 0;
    if (in_place) {
        noff0 = e0.host_off[0];
        nhva0 = e0.host_va[0];
        ncpu0 = ssbo_pool_.MappedBase() + noff0;
        npsz = e0.pool_sz;
    } else if (!AllocSsboSlice(new_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, /*top_down=*/false)) {
        return false;
    }

    auto& e = ssbo_entries_[eidx];
    const uint64_t old_hva = e.host_va[0];
    const size_t old_off = e.host_off[0];
    const uint64_t old_hva1 = e.host_va[1];
    const size_t old_off1 = e.host_off[1];
    const uint32_t old_sz = e.size;
    const uint32_t old_psz = e.pool_sz;
    uint8_t* dst_base = static_cast<uint8_t*>(ncpu0);
    uint8_t* pool_base = ssbo_pool_.MappedBase();

    // Preserve existing live GPU-written bytes in [0, old_sz) (deferred to CommitStagedSsboDeltas on defer_reloc).
    if (!in_place && !defer_reloc) std::memcpy(dst_base, pool_base + old_off, old_sz);

    // Populate newly extended tail [old_sz, new_sz) from guest RAM.
    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    const uint32_t tail_need = new_sz - old_sz;
    std::vector<uint8_t> staged_tail;
    uint8_t* tail_dst = dst_base + old_sz;
    if (use_staged_tail) {
        staged_tail.resize(tail_need);
        tail_dst = staged_tail.data();
    }
    uint32_t tail_done = 0;
    while (tail_done < tail_need) {
        const uint64_t gva = base_gva + old_sz + tail_done;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) {
            const uint32_t page_rem = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
            const uint32_t skip = (tail_need - tail_done < page_rem) ? (tail_need - tail_done) : page_rem;
            std::memset(tail_dst + tail_done, 0, skip);
            tail_done += skip;
            continue;
        }
        const uint32_t take = (tail_need - tail_done < contig) ? (tail_need - tail_done) : static_cast<uint32_t>(contig);
        uint8_t* dp = tail_dst + tail_done;
        if (take >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu, take, dp, take,
                (take >= 262144u) ? static_cast<platform::GuestParallelForFn>(pfor_ssbo) : nullptr, (take >= 262144u) ? this : nullptr);
            if (rp != dp) std::memcpy(dp, rp, take);
        } else {
            std::memcpy(dp, fastmem_base + cpu, take);
        }
        tail_done += take;
    }
    if (tail_done < tail_need) {
        std::memset(tail_dst + tail_done, 0, tail_need - tail_done);
    }
    ssbo_copy_bytes_ += tail_done;

    ssbo_relocs_.push_back({old_hva, old_sz, nhva0, new_sz});
    for (auto& p : pending_cpu_ssbo_patches_) {
        if (p.host_off >= old_off && p.host_off < old_off + old_sz) {
            const size_t rel = p.host_off - old_off;
            p.host_off = noff0 + rel;
            p.entry_idx = eidx;
            p.word_idx = static_cast<uint32_t>(rel >> 2);
        }
    }

    // Transition/extend e's own shadow state BEFORE absorbing sub-entries so absorbed
    // shadow_words/gpu_words/shadow_flags merge cleanly into e's final representation.
    const bool was_large = e.UsesLargeShadow();
    const bool now_large = (new_sz > 524288u);
    e.host_va[0] = nhva0;
    e.host_off[0] = noff0;
    e.host_va[1] = 0;
    e.host_off[1] = 0;
    e.size = new_sz;
    e.pool_sz = npsz;
    e.active_slot = 0u;
    e.cached_vidx = UINT32_MAX;
    e.block_hashes.clear();

    if (now_large) {
        if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
        if (!was_large && !e.shadow_words.empty()) {
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            e.EnsureLargeShadowRange(0ull, old_nw * 4u, dst_base);
            for (uint32_t wi = 0u; wi < old_nw; ++wi) {
                auto* pg = e.large_shadow->FindPage(wi >> kSsboHashBlockShift);
                if (!pg) continue;
                const uint32_t lw = wi & (kLargeSsboPageWords - 1u);
                if (lw < pg->word_count) {
                    pg->shadow_words[lw] = e.shadow_words[wi];
                    pg->gpu_words[lw] = (wi < e.gpu_words.size()) ? e.gpu_words[wi] : e.shadow_words[wi];
                    pg->shadow_flags[lw] = (wi < e.shadow_flags.size()) ? e.shadow_flags[wi] : 0u;
                    pg->block_hash.valid = false;
                }
            }
        } else if (was_large && e.large_shadow && !e.large_shadow->pages.empty()) {
            // If old tail page was shorter than 1024 words, extend it with freshly copied tail bytes.
            const uint32_t old_tail_pg = (old_sz > 0u) ? ((old_sz - 1u) >> kLargeSsboPageShift) : 0u;
            if (auto* tpg = e.large_shadow->FindPage(old_tail_pg)) {
                const uint32_t new_total_w = new_sz / 4u;
                const uint32_t base_w = tpg->page_idx << kSsboHashBlockShift;
                const uint32_t rem = (new_total_w > base_w) ? (new_total_w - base_w) : 0u;
                const uint32_t target_wc = (rem < kLargeSsboPageWords) ? rem : kLargeSsboPageWords;
                if (target_wc > tpg->word_count) {
                    const uint32_t add_w = target_wc - tpg->word_count;
                    std::memcpy(tpg->shadow_words + tpg->word_count,
                                dst_base + static_cast<size_t>(base_w + tpg->word_count) * 4u,
                                static_cast<size_t>(add_w) * 4u);
                    std::memcpy(tpg->gpu_words + tpg->word_count, tpg->shadow_words + tpg->word_count,
                                static_cast<size_t>(add_w) * 4u);
                    std::memset(tpg->shadow_flags + tpg->word_count, 0, add_w);
                    tpg->word_count = target_wc;
                    tpg->block_hash.valid = false;
                }
            }
        }
        std::vector<uint32_t>().swap(e.shadow_words);
        std::vector<uint32_t>().swap(e.gpu_words);
        std::vector<uint8_t>().swap(e.shadow_flags);
        e.EnsureLargeShadowPage(0u, dst_base);
        if (e.large_shadow) {
            e.large_shadow->ExtendInitPageHashes(was_large ? old_sz : 0u, new_sz, dst_base);
        }
    } else {
        if (!e.cpu_no_access || !e.shadow_words.empty()) {
            const uint32_t new_nw = new_sz / 4u;
            const uint32_t old_nw = static_cast<uint32_t>(e.shadow_words.size());
            if (new_nw != old_nw) {
                e.shadow_words.resize(new_nw);
                e.gpu_words.resize(new_nw);
                e.shadow_flags.resize(new_nw, 0u);
                if (new_nw > old_nw) {
                    if (use_staged_tail && old_nw == old_sz / 4u) {
                        std::memcpy(e.shadow_words.data() + old_nw, staged_tail.data(),
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    } else {
                        std::memcpy(e.shadow_words.data() + old_nw, dst_base + static_cast<size_t>(old_nw) * 4u,
                                    static_cast<size_t>(new_nw - old_nw) * 4u);
                    }
                    std::memcpy(e.gpu_words.data() + old_nw, e.shadow_words.data() + old_nw,
                                static_cast<size_t>(new_nw - old_nw) * 4u);
                    e.last_presync_frame = 0u;
                }
            }
        } else if (defer_reloc || use_staged_tail) {
            e.last_presync_frame = cur_frame;
        }
    }
    if (defer_reloc || (in_place && prev_slot_active)) {
        deferred_gw_growths_.push_back(
            {eidx, old_off, noff0, old_sz, old_sz / 4u, defer_reloc, std::move(staged_tail)});
    }

    // Absorb any other GPU-written entries strictly inside (base_gva, base_gva + new_sz) so split-brain
    // overlapping ranges unify into a single coherent GPU buffer.
    uint32_t absorbed = 0;
    if (!isolated) {
        for (const uint32_t oidx : gpu_written_ssbo_indices_) {
            if (oidx == eidx || oidx >= ssbo_entries_.size()) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            if (o.guest_va <= base_gva || o.guest_va >= base_gva + new_sz) continue;
            if ((o.guest_va - base_gva) + o.size > new_sz && o.size > 65536u) continue;
            const uint64_t rel_off = o.guest_va - base_gva;
            const uint32_t copy_len = (rel_off + o.size <= new_sz) ? o.size : static_cast<uint32_t>(new_sz - rel_off);
            if (o.guest_va >= base_gva + old_sz || o.last_gpu_write_frame >= e.last_gpu_write_frame) {
                std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                AbsorbSsboShadowInto(e, rel_off, o, dst_base);
            }
            ssbo_relocs_.push_back({o.host_va[0], o.size, nhva0 + rel_off, static_cast<uint32_t>(new_sz - rel_off)});
            for (auto& p : pending_cpu_ssbo_patches_) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = noff0 + rel;
                    p.entry_idx = eidx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            if (!o.xfb_only) e.xfb_only = false;
            e.cpu_read_tier |= o.cpu_read_tier;
            e.feedback_osc_locked |= o.feedback_osc_locked;
            if (o.gpu_dirty_min_off < o.gpu_dirty_max_off) {
                const uint64_t o_min = rel_off + o.gpu_dirty_min_off;
                const uint64_t o_max = std::min<uint64_t>(rel_off + o.gpu_dirty_max_off, new_sz);
                if (o_min < e.gpu_dirty_min_off) e.gpu_dirty_min_off = static_cast<uint32_t>(o_min);
                if (o_max > e.gpu_dirty_max_off) e.gpu_dirty_max_off = static_cast<uint32_t>(o_max);
            }
            if (o.last_gpu_write_frame > e.last_gpu_write_frame) {
                e.last_gpu_write_frame = o.last_gpu_write_frame;
                e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
            } else if (o.last_gpu_write_frame == e.last_gpu_write_frame &&
                       o.last_gpu_write_cs_idx != UINT32_MAX &&
                       (e.last_gpu_write_cs_idx == UINT32_MAX || o.last_gpu_write_cs_idx > e.last_gpu_write_cs_idx)) {
                e.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
            }
            if (e.last_gpu_write_frame == cur_frame) {
                MarkGwWrittenThisFrame(eidx, cur_frame);
            }
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
            ++absorbed;
        }
    }

    if (!in_place && old_psz > 0u) {
        retired_ssbo_slices_.push_back({old_off, old_psz, cur_frame});
        if (old_hva1 != 0) retired_ssbo_slices_.push_back({old_off1, old_psz, cur_frame});
    }

    if (absorbed > 0u) {
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
    }
    EvictContainedRoSsbos(base_gva, new_sz, nhva0, cur_frame, eidx);

    // The allocator may have evicted owners while reserving the new slice.
    if (isolated && !all_gw_ranges_dirty_ && pos < all_gw_ranges_.size() &&
        all_gw_ranges_[pos].entry_idx == eidx) {
        auto& r = all_gw_ranges_[pos];
        const uint64_t first_new_page = (r.end + 0xffffull) & ~0xffffull;
        r.hva = nhva0;
        r.end = r.prefix_max_end = base_gva + new_sz;
        r.xfb_only = e.xfb_only;
        all_gw_max_e_ = std::max(all_gw_max_e_, r.end);
        AddGwBloomPages(first_new_page, r.end);
        gpu_written_dirty_ = true;
        gpu_written_valid_until_ = 0u;
    } else {
        MarkGpuWrittenDirty();
    }
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    BumpSsboGwAddEpoch(ssbo_entries_[eidx].guest_va, ssbo_entries_[eidx].guest_va + ssbo_entries_[eidx].size);
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    ssbo_entries_[eidx].entry_gen = NextSsboEntryGen();
    static uint32_t s_grow_gw_logs = 0;
    storage_timing_.grows_ns += platform::NowNs() - grow_begin;
    if (s_grow_gw_logs < 16u) {
        ++s_grow_gw_logs;
        platform::Log("ssbo_pool: grew gw gva=0x%llx %u->%u bytes (absorbed=%u)",
                      static_cast<unsigned long long>(base_gva), old_sz, new_sz, absorbed);
    }
    return true;
}

uint64_t ParallelRecorder::ResolvePersistentSsbo(const uint8_t* fastmem_base, uint64_t ssbo_gva,
                                                 uint32_t want_sz, bool is_written,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 uint32_t* out_sz, TranslateSpanFn translate_span,
                                                 bool defer_gw_sync, bool exact_size, bool is_xfb,
                                                 bool small_nvn, bool mark_clamped_ro) {
    if (ssbo_gva < 0x100000ull || !fastmem_base || !translate_va) return 0ull;
    const uint32_t min_sz = (exact_size || small_nvn) ? 4u : 256u;
    if (want_sz < min_sz) want_sz = min_sz;
    const uint32_t max_ssbo_sz = is_written ? (64u * 1024u * 1024u) : (256u * 1024u * 1024u);
    if (want_sz > max_ssbo_sz) want_sz = max_ssbo_sz;
    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);

    auto pfor_ssbo = [](uint32_t count, void (*fn)(uint32_t, uint32_t, uint32_t, void*), void* fuser, void* pctx) {
        static_cast<ParallelRecorder*>(pctx)->RunParallelFor(count, fn, fuser);
    };
    auto copy_span_no_unpack = [&](uint8_t* dst_p, uint64_t cpu_off, uint32_t n) {
        if (n >= 4096u) {
            const uint8_t* rp = platform::ReadGuestRangeNoUnpack(
                fastmem_base + cpu_off, n, dst_p, n,
                (n >= 262144u) ? static_cast<platform::GuestParallelForFn>(pfor_ssbo) : nullptr, (n >= 262144u) ? this : nullptr);
            if (rp != dst_p) std::memcpy(dst_p, rp, n);
        } else {
            std::memcpy(dst_p, fastmem_base + cpu_off, n);
        }
    };
    auto copy_guest_pages = [&](uint8_t* dst, uint64_t gva, uint32_t sz) -> uint32_t {
        uint32_t done = 0;
        if (translate_span != nullptr) {
            while (done < sz) {
                uint64_t contig = 0;
                const uint64_t cpu = translate_span(gva + done, &contig, user);
                if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig == 0) break;
                const uint32_t take = (sz - done < contig) ? (sz - done) : static_cast<uint32_t>(contig);
                copy_span_no_unpack(dst + done, cpu, take);
                done += take;
            }
            return done;
        }
        while (done < sz) {
            const uint64_t pg_gva = gva + done;
            const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(pg_gva & 0xFFFu);
            const uint32_t chunk0 = (sz - done < pg_rem) ? (sz - done) : pg_rem;
            const uint64_t run_cpu = translate_va(pg_gva, user);
            if (run_cpu < 0x100000ull || run_cpu >= 0x4000000000ull) break;
            uint32_t run_len = chunk0;
            while (done + run_len < sz) {
                const uint64_t next_gva = gva + done + run_len;
                const uint32_t rem = sz - done - run_len;
                const uint32_t nchunk = (rem < 0x1000u) ? rem : 0x1000u;
                const uint64_t next_cpu = translate_va(next_gva, user);
                if (next_cpu != run_cpu + run_len) break;
                run_len += nchunk;
            }
            copy_span_no_unpack(dst + done, run_cpu, run_len);
            done += run_len;
        }
        return done;
    };

    const uint32_t fslot = cur_slot_ & 1u;
    auto refresh_ro_entry = [&](PersistentSsboEntry& e, size_t /*idx*/) {
        const uint32_t cur_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
        if (e.host_va[1] == 0 && e.size < 2u * 1024u * 1024u && e.pool_sz > 0u) {
            uint64_t off1 = 0;
            if (ssbo_alloc_.Alloc(e.pool_sz, 256u, &off1)) {
                if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off1), e.pool_sz)) {
                    e.host_va[1] = ssbo_pool_.GpuBase() + off1;
                    e.host_off[1] = static_cast<size_t>(off1);
                    std::memcpy(ssbo_pool_.MappedBase() + off1, ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    e.last_upload_frame[1] = e.last_upload_frame[0];
                } else {
                    ssbo_alloc_.Free(off1, e.pool_sz);
                }
            }
        }
        const bool dbl = (e.host_va[cur_s ^ 1u] != 0);
        const uint32_t next_s = dbl ? (cur_s ^ 1u) : cur_s;
        const uint32_t dp_win = use_dirty_ring_ ? 2u : 1u;
        const bool use_dp = HasDirtyPageTracking() &&
                            (e.last_checked_frame != 0u) &&
                            (e.last_checked_frame + dp_win >= cur_frame) &&
                            (e.last_upload_frame[cur_s] != 0u);
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        const uint8_t* cur_ptr = pool_base + e.host_off[cur_s];
        uint8_t* next_ptr = pool_base + e.host_off[next_s];
        // Bounded COW for small single-buffered RO SSBOs (<= 256 KiB) when prev_slot is in flight.
        // Larger single-buffered RO SSBOs use parallel dirty-page StageSsboDelta to avoid multi-MiB
        // single-threaded memcpy stalls and full-frame ssbo_relocs_ scans on render_thread.
        bool cow_direct = false;
        if (!dbl && e.pool_sz > 0u && e.pool_sz <= 262144u &&
            !PollSlotFence(fslot ^ 1u) && e.last_used_frame + 1u >= cur_frame) {
            uint64_t check_contig = 0ull;
            const uint64_t check_cpu = translate_span ? translate_span(e.guest_va, &check_contig, user)
                                                      : translate_va(e.guest_va, user);
            const bool likely_dirty =
                (check_cpu >= 0x100000ull && check_cpu < 0x4000000000ull) &&
                (!use_dp || IsDirtyPageRange(check_cpu, std::min<uint64_t>(e.size, check_contig ? check_contig : e.size)));
            if (likely_dirty) {
                const BackingKey bkey{check_cpu, static_cast<uint32_t>(cur_tlb_epoch_), e.size,
                                      translate_span != nullptr && check_contig < e.size};
                const uint32_t vidx = mem_versions_.RegisterOrUpdate(
                    e.guest_va, e.size, bkey, e.host_off[cur_s], e.pool_sz, VisibilityClass::GpuOnly);
                uint64_t cow_off = 0ull;
                if (vidx != UINT32_MAX && ssbo_alloc_.Alloc(e.pool_sz, 256u, &cow_off)) {
                    if (ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(cow_off), e.pool_sz) &&
                        mem_versions_.TryReserveCow(vidx, e.host_off[cur_s], e.pool_sz,
                                                    cow_off, e.pool_sz, fslot ^ 1u, slot_gen_[fslot ^ 1u])) {
                        const uint64_t old_hva = e.host_va[cur_s];
                        const uint64_t new_hva = ssbo_pool_.GpuBase() + cow_off;
                        std::memcpy(pool_base + cow_off, cur_ptr, e.size);
                        e.host_off[cur_s] = static_cast<size_t>(cow_off);
                        e.host_va[cur_s] = new_hva;
                        cur_ptr = pool_base + cow_off;
                        next_ptr = pool_base + cow_off;
                        ssbo_relocs_.push_back({old_hva, e.size, new_hva, e.size});
                        cow_direct = true;
                    } else {
                        ssbo_alloc_.Free(cow_off, e.pool_sz);
                    }
                }
            }
        }
        uint32_t copied_b = 0;
        uint32_t done = 0;
        const uint64_t tlb_ep = cur_tlb_epoch_;
        while (done < e.size) {
            uint64_t contig = 0;
            uint64_t cpu = 0;
            if (done == 0u && tlb_ep != 0ull && e.cached_tlb_epoch == tlb_ep) {
                cpu = e.cached_cpu_va;
                contig = e.cached_contig;
            } else if (translate_span != nullptr) {
                cpu = translate_span(e.guest_va + done, &contig, user);
                if (done == 0u && tlb_ep != 0ull) {
                    e.cached_cpu_va = cpu;
                    e.cached_contig = contig;
                    e.cached_tlb_epoch = tlb_ep;
                }
            } else {
                cpu = translate_va(e.guest_va + done, user);
                contig = 0x1000u - static_cast<uint32_t>((e.guest_va + done) & 0xFFFu);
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
            if (!use_dp && take >= 262144u) {
                constexpr uint32_t kParChunk = 65536u;
                const uint32_t nchunks = (take + kParChunk - 1u) / kParChunk;
                struct RoRefCtx {
                    ParallelRecorder* self;
                    const uint8_t* fastmem;
                    const uint8_t* cur_ptr;
                    uint8_t* next_ptr;
                    size_t host_off_cur;
                    uint64_t cpu;
                    uint32_t done;
                    uint32_t take;
                    bool dbl;
                    bool cow_direct;
                    bool force_copy;
                    std::atomic<uint32_t> copied{0};
                } rctx{this, fastmem_base, cur_ptr, next_ptr, e.host_off[cur_s], cpu, done, take, dbl, cow_direct,
                       (e.last_upload_frame[cur_s] == 0u), {0}};
                RunParallelFor(
                    nchunks,
                    [](uint32_t c0, uint32_t c1, uint32_t wid, void* u) {
                        auto* rc = static_cast<RoRefCtx*>(u);
                        const uint32_t widx = wid & (kMaxWorkers - 1u);
                        uint32_t local_cp = 0;
                        for (uint32_t ci = c0; ci < c1; ++ci) {
                            const uint32_t off0 = ci * kParChunk;
                            const uint32_t off1 = (off0 + kParChunk < rc->take) ? (off0 + kParChunk) : rc->take;
                            uint32_t off = off0;
                            while (off < off1) {
                                const uint64_t caddr = rc->cpu + off;
                                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                                const uint32_t pg = (off1 - off < pg_rem) ? (off1 - off) : pg_rem;
                                if (rc->force_copy ||
                                    std::memcmp(rc->cur_ptr + rc->done + off, rc->fastmem + caddr, pg) != 0) {
                                    if (rc->cow_direct) {
                                        std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                    } else {
                                        if (rc->dbl) {
                                            std::memcpy(rc->next_ptr + rc->done + off, rc->fastmem + caddr, pg);
                                        }
                                        rc->self->StageSsboDelta(widx, rc->host_off_cur + rc->done + off,
                                                                 rc->fastmem + caddr, pg);
                                    }
                                    local_cp += pg;
                                }
                                off += pg;
                            }
                        }
                        if (local_cp) rc->copied.fetch_add(local_cp, std::memory_order_relaxed);
                    },
                    &rctx);
                copied_b += rctx.copied.load(std::memory_order_relaxed);
                done += take;
                continue;
            }
            uint32_t off = 0;
            while (off < take) {
                const uint64_t caddr = cpu + off;
                const uint32_t pg_rem = 0x1000u - static_cast<uint32_t>(caddr & 0xFFFu);
                const uint32_t pg = (take - off < pg_rem) ? (take - off) : pg_rem;
                if (use_dp && !IsDirtyPage(caddr)) {
                    const uint32_t dp_rem = cpu::kDirtyPageSize - static_cast<uint32_t>(caddr & (cpu::kDirtyPageSize - 1u));
                    const uint32_t skip = (dp_rem > pg) ? dp_rem : pg;
                    off += (skip < take - off) ? skip : (take - off);
                    continue;
                }
                if (e.last_upload_frame[cur_s] == 0u ||
                    std::memcmp(cur_ptr + done + off, fastmem_base + caddr, pg) != 0) {
                    if (cow_direct) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                    } else if (dbl) {
                        std::memcpy(next_ptr + done + off, fastmem_base + caddr, pg);
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    } else {
                        StageSsboDelta(0u, e.host_off[cur_s] + done + off, fastmem_base + caddr, pg);
                    }
                    copied_b += pg;
                }
                off += pg;
            }
            done += take;
        }
        if (copied_b > 0u) {
            ssbo_copy_bytes_ += copied_b;
            e.active_slot = static_cast<uint8_t>(next_s);
            e.last_upload_frame[next_s] = cur_frame;
            if (dbl) e.last_upload_frame[cur_s] = cur_frame;
            e.clean_streak = 0;
        } else {
            ssbo_skip_bytes_ += e.size;
            if (e.clean_streak < 1000u) ++e.clean_streak;
        }
        e.last_checked_frame = cur_frame;
    };

    if (ssbo_hash_.empty()) ssbo_hash_.assign(kSsboCacheBuckets, -1);
    uint64_t h = (ssbo_gva >> 4) * 0x9e3779b97f4a7c15ull;
    h ^= h >> 33;
    size_t slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
    for (size_t pr = 0; pr < 64u; ++pr) {
        const int32_t idx = ssbo_hash_[slot];
        if (idx < 0) break;
        auto& e = ssbo_entries_[static_cast<size_t>(idx)];
        if (e.guest_va == ssbo_gva) {
            e.last_used_frame = cur_frame;
            if (e.gpu_written && !e.in_gw_range && e.size < 4096u) {
                gpu_written_dirty_ = true;
            }
            if (is_written && !e.gpu_written) {
                const uint32_t uidx = static_cast<uint32_t>(idx);
                const uint32_t orig_ro_sz = e.size;
                const uint32_t need_sz = (want_sz > orig_ro_sz) ? want_sz : orig_ro_sz;
                // First check if an earlier GPU-written owner already covers ssbo_gva; if so,
                // unify into that owner instead of creating a duplicate overlapping GW entry.
                if (!gpu_written_ssbo_indices_.empty()) {
                    RefreshAllGwRanges();
                    if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
                        AllGwBloomMayContainPoint(ssbo_gva)) {
                        size_t lo = 0, hi = all_gw_ranges_.size();
                        while (lo < hi) {
                            const size_t mid = (lo + hi) >> 1;
                            if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                            else hi = mid;
                        }
                        for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                            const auto& r = all_gw_ranges_[ri];
                            if (r.gva >= ssbo_gva) break;
                            if (ssbo_gva >= r.end) continue;
                            const uint32_t oidx = r.entry_idx;
                            if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                            auto& owner = ssbo_entries_[oidx];
                            if (!owner.gpu_written || owner.host_va[0] == 0) continue;
                            const uint64_t off = ssbo_gva - owner.guest_va;
                            const uint64_t req_end = off + need_sz;
                            if (req_end > owner.size && req_end <= max_ssbo_sz) {
                                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                                    oidx, static_cast<uint32_t>(req_end), exact_size, translate_span, user);
                                GrowGpuWrittenSsbo(oidx, grow_sz, cur_frame,
                                                   fastmem_base, translate_va, user, translate_span);
                            }
                            auto& owner2 = ssbo_entries_[oidx];
                            if (owner2.gpu_written && owner2.host_va[0] != 0 &&
                                ssbo_gva >= owner2.guest_va &&
                                (ssbo_gva - owner2.guest_va) + want_sz <= owner2.size) {
                                const uint64_t off2 = ssbo_gva - owner2.guest_va;
                                const uint32_t avail2 = static_cast<uint32_t>(owner2.size - off2);
                                // Retire the old RO entry if GrowGpuWrittenSsbo did not already evict it.
                                if (uidx < ssbo_entries_.size() && ssbo_entries_[uidx].guest_va == ssbo_gva &&
                                    !ssbo_entries_[uidx].gpu_written) {
                                    auto& ro = ssbo_entries_[uidx];
                                    ssbo_relocs_.push_back({ro.host_va[0], ro.size, owner2.host_va[0] + off2, avail2});
                                    if (ro.host_va[1] != 0) {
                                        ssbo_relocs_.push_back({ro.host_va[1], ro.size, owner2.host_va[0] + off2, avail2});
                                    }
                                    if (ro.pool_sz > 0u) {
                                        retired_ssbo_slices_.push_back({ro.host_off[0], ro.pool_sz, cur_frame});
                                        if (ro.host_va[1] != 0) retired_ssbo_slices_.push_back({ro.host_off[1], ro.pool_sz, cur_frame});
                                    }
                                    ro = {};
                                    free_ssbo_entry_slots_.push_back(uidx);
                                    size_t rw = 0;
                                    for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].in_active_ro) {
                                            ro_ssbo_indices_[rw++] = ri2;
                                        }
                                    }
                                    ro_ssbo_indices_.resize(rw);
                                    size_t lw = 0;
                                    for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
                                        const uint32_t ri2 = large_ro_ssbo_indices_[i];
                                        if (ri2 < ssbo_entries_.size() && ssbo_entries_[ri2].guest_va != 0 &&
                                            !ssbo_entries_[ri2].gpu_written && ssbo_entries_[ri2].size >= 4u * 1024u * 1024u) {
                                            large_ro_ssbo_indices_[lw++] = ri2;
                                        }
                                    }
                                    large_ro_ssbo_indices_.resize(lw);
                                    RebuildSsboHash();
                                    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                                    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
                                    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                                }
                                owner2.last_gpu_write_cs_idx = UINT32_MAX;
                                owner2.last_used_frame = cur_frame;
                                MarkGwWrittenThisFrame(oidx, cur_frame);
                                if (owner2.UsesLargeShadow()) {
                                    const uint8_t* pbase = ssbo_pool_.MappedBase() + owner2.host_off[0];
                                    if (want_sz <= 524288u) {
                                        owner2.EnsureLargeShadowRange(off2, (want_sz < avail2) ? want_sz : avail2, pbase);
                                    } else {
                                        owner2.EnsureLargeShadowPage(static_cast<uint32_t>(off2 >> kLargeSsboPageShift), pbase);
                                    }
                                }
                                if (!defer_gw_sync) {
                                    SyncGpuWrittenEntry(oidx, fastmem_base, translate_va, user, translate_span);
                                }
                                if (out_sz) *out_sz = avail2;
                                return owner2.host_va[0] + off2;
                            }
                            break;
                        }
                    }
                }
                // Preserve latest CPU-uploaded data when promoting a read-only SSBO from slot 1 to slot 0
                // without stalling the overlapped prev_slot fence: swap the active slice into slot 0 and
                // retire the unused slice for reclamation after in-flight GPU work completes.
                if (e.host_va[1] != 0 && e.host_va[0] != 0) {
                    if (e.active_slot != 0u) {
                        std::swap(e.host_va[0], e.host_va[1]);
                        std::swap(e.host_off[0], e.host_off[1]);
                    }
                    if (e.pool_sz > 0u) {
                        retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    e.host_va[1] = 0;
                    e.host_off[1] = 0;
                    e.active_slot = 0u;
                    e.entry_gen = NextSsboEntryGen();
                }
                e.gpu_written = true;
                e.xfb_only = is_xfb;
                e.in_active_ro = false;
                e.block_hashes.clear();
                gpu_written_ssbo_indices_.push_back(uidx);
                if (e.UsesLargeShadow()) {
                    std::vector<uint32_t>().swap(e.shadow_words);
                    std::vector<uint32_t>().swap(e.gpu_words);
                    std::vector<uint8_t>().swap(e.shadow_flags);
                    e.EnsureLargeShadowPage(0u, ssbo_pool_.MappedBase() + e.host_off[0]);
                    if (e.large_shadow) {
                        e.large_shadow->InitPageHashes(ssbo_pool_.MappedBase() + e.host_off[0], e.size);
                    }
                } else if (e.shadow_words.empty() && e.size >= 4u) {
                    const uint32_t nw = e.size / 4u;
                    e.shadow_words.resize(nw);
                    std::memcpy(e.shadow_words.data(), ssbo_pool_.MappedBase() + e.host_off[0], nw * 4u);
                    e.gpu_words = e.shadow_words;
                    e.shadow_flags.assign(nw, 0u);
                }
                // Find any existing GW entries overlapped by this promoted entry and absorb them so
                // split-brain overlapping GW entries never coexist.
                uint32_t promo_target_sz = (want_sz > e.size) ? want_sz : e.size;
                bool has_inner_gw = false;
                for (;;) {
                    uint32_t prev_sz = promo_target_sz;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0 || o.size == 0u) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + promo_target_sz) continue;
                        has_inner_gw = true;
                        const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                        if (req > promo_target_sz && req <= max_ssbo_sz) {
                            promo_target_sz = static_cast<uint32_t>(req);
                        }
                    }
                    if (promo_target_sz == prev_sz) break;
                }
                if (promo_target_sz > e.size) {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    }
                    const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                        uidx, promo_target_sz, exact_size || has_inner_gw, translate_span, user);
                    GrowGpuWrittenSsbo(uidx, grow_sz, cur_frame,
                                       fastmem_base, translate_va, user, translate_span);
                } else if (has_inner_gw) {
                    bool inner_prev_slot = false;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        const auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + ssbo_entries_[uidx].size) continue;
                        if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                            (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                            (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                            inner_prev_slot = true;
                            break;
                        }
                    }
                    const uint32_t prev_slot = cur_slot_ ^ 1u;
                    if ((inner_prev_slot || !deferred_gw_growths_.empty()) &&
                        (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                        ++prof_ssbo_fence_waits_[1];
                        CompleteSlotFence(prev_slot);
                        DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                           cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                           /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                           /*priority_only=*/false,
                                                           /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
                    }
                    if (!deferred_gw_growths_.empty() &&
                        !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                        CommitDeferredGwGrowths();
                    }
                    uint8_t* pool_base = ssbo_pool_.MappedBase();
                    auto& pe = ssbo_entries_[uidx];
                    uint8_t* dst_base = pool_base + pe.host_off[0];
                    uint32_t absorbed_p = 0u;
                    for (const uint32_t oidx : gpu_written_ssbo_indices_) {
                        if (oidx == uidx || oidx >= ssbo_entries_.size()) continue;
                        auto& o = ssbo_entries_[oidx];
                        if (!o.gpu_written || o.host_va[0] == 0) continue;
                        if (o.guest_va <= ssbo_gva || o.guest_va >= ssbo_gva + pe.size) continue;
                        const uint64_t rel_off = o.guest_va - ssbo_gva;
                        const uint32_t copy_len = (rel_off + o.size <= pe.size)
                            ? o.size : static_cast<uint32_t>(pe.size - rel_off);
                        std::memcpy(dst_base + rel_off, pool_base + o.host_off[0], copy_len);
                        AbsorbSsboShadowInto(pe, rel_off, o, dst_base);
                        ssbo_relocs_.push_back({o.host_va[0], o.size, pe.host_va[0] + rel_off,
                                                static_cast<uint32_t>(pe.size - rel_off)});
                        for (auto& p : pending_cpu_ssbo_patches_) {
                            if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                                const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                                p.host_off = pe.host_off[0] + rel;
                                p.entry_idx = uidx;
                                p.word_idx = static_cast<uint32_t>(rel >> 2);
                            }
                        }
                        if (o.pool_sz > 0u) {
                            retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                            if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
                        }
                        if (o.last_gpu_write_frame > pe.last_gpu_write_frame) {
                            pe.last_gpu_write_frame = o.last_gpu_write_frame;
                            pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                        } else if (o.last_gpu_write_frame == pe.last_gpu_write_frame &&
                                   o.last_gpu_write_cs_idx != UINT32_MAX &&
                                   (pe.last_gpu_write_cs_idx == UINT32_MAX ||
                                    o.last_gpu_write_cs_idx > pe.last_gpu_write_cs_idx)) {
                            pe.last_gpu_write_cs_idx = o.last_gpu_write_cs_idx;
                        }
                        if (pe.last_gpu_write_frame == cur_frame) {
                            MarkGwWrittenThisFrame(uidx, cur_frame);
                        }
                        o = {};
                        free_ssbo_entry_slots_.push_back(oidx);
                        ++absorbed_p;
                    }
                    if (absorbed_p > 0u) {
                        size_t w = 0;
                        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                            const uint32_t gi = gpu_written_ssbo_indices_[i];
                            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                                ssbo_entries_[gi].gpu_written) {
                                gpu_written_ssbo_indices_[w++] = gi;
                            }
                        }
                        gpu_written_ssbo_indices_.resize(w);
                        RebuildSsboHash();
                        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
                        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
                    }
                    MarkGpuWrittenDirty();
                    EvictContainedRoSsbos(ssbo_gva, pe.size, pe.host_va[0], cur_frame, uidx);
                } else {
                    if (!all_gw_ranges_dirty_) {
                        InsertGwRangeIncremental(uidx);
                        gpu_written_dirty_ = true;
                    } else {
                        MarkGpuWrittenDirty();
                    }
                    BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + e.size);
                    EvictContainedRoSsbos(ssbo_gva, e.size, e.host_va[0], cur_frame, uidx);
                }
            }
            if (!e.gpu_written && !e.in_active_ro) {
                e.in_active_ro = true;
                ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
            }
            if (!e.gpu_written && mark_clamped_ro) {
                e.clamped_ro = true;
            }
            if (e.gpu_written && want_sz > e.size &&
                (is_written || want_sz <= 32u * 1024u * 1024u)) {
                const uint32_t grow_sz = ComputeGeometricGwGrowSize(
                    static_cast<uint32_t>(idx), want_sz, exact_size, translate_span, user);
                GrowGpuWrittenSsbo(static_cast<uint32_t>(idx), grow_sz, cur_frame,
                                   fastmem_base, translate_va, user, translate_span);
            }
            if (e.gpu_written && e.UsesLargeShadow()) {
                const uint32_t chk_sz = (want_sz < e.size) ? want_sz : e.size;
                bool any_created = false;
                if (want_sz <= 524288u) {
                    if (!e.large_shadow || !e.large_shadow->HasRange(0ull, chk_sz, e.size)) {
                        any_created = EnsureLargeShadowRangeSafe(
                            static_cast<uint32_t>(idx), 0ull, chk_sz, cur_frame,
                            fastmem_base, translate_va, user, translate_span);
                    }
                } else if (!e.large_shadow || !e.large_shadow->FindPage(0u)) {
                    any_created = EnsureLargeShadowPageSafe(
                        static_cast<uint32_t>(idx), 0u, cur_frame,
                        fastmem_base, translate_va, user, translate_span);
                }
                if (!is_written && any_created && chk_sz <= 65536u &&
                    e.last_presync_frame != cur_frame) {
                    SyncLargeShadowSubRange(static_cast<uint32_t>(idx), 0ull, chk_sz,
                                            fastmem_base, translate_va, user,
                                            translate_span, cur_frame);
                }
            }
            if (is_written && e.gpu_written) {
                if (!is_xfb && e.xfb_only) {
                    e.xfb_only = false;
                    MarkGpuWrittenDirty();
                }
                e.last_gpu_write_cs_idx = UINT32_MAX;
                MarkGwWrittenThisFrame(static_cast<uint32_t>(idx), cur_frame);
                if (!defer_gw_sync) {
                    SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
                }
            } else if (e.gpu_written && !defer_gw_sync && e.last_presync_frame != cur_frame) {
                SyncGpuWrittenEntry(static_cast<uint32_t>(idx), fastmem_base, translate_va, user, translate_span);
            }
            const bool grow_dbl = (want_sz < 2u * 1024u * 1024u);
            if (!e.gpu_written && want_sz > e.size) {
                const bool grow_top = (want_sz >= 32u * 1024u * 1024u);
                void* ncpu0 = nullptr; uint64_t nhva0 = 0; size_t noff0 = 0; uint32_t npsz = 0;
                void* ncpu1 = nullptr; uint64_t nhva1 = 0; size_t noff1 = 0; uint32_t npsz1 = 0;
                const bool ok0 = AllocSsboSlice(want_sz, cur_frame, &ncpu0, &nhva0, &noff0, &npsz, grow_top);
                const bool ok1 = ok0 && (!grow_dbl || AllocSsboSlice(want_sz, cur_frame, &ncpu1, &nhva1, &noff1, &npsz1, false));
                if (ok0 && ok1) {
                    if (e.pool_sz > 0u) {
                        if (e.host_va[0] != 0) retired_ssbo_slices_.push_back({e.host_off[0], e.pool_sz, cur_frame});
                        if (e.host_va[1] != 0) retired_ssbo_slices_.push_back({e.host_off[1], e.pool_sz, cur_frame});
                    }
                    const uint32_t gslot = grow_dbl ? fslot : 0u;
                    void* dst_cpu = (gslot == 0u) ? ncpu0 : ncpu1;
                    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(dst_cpu), ssbo_gva, want_sz);
                    if (copied < want_sz) {
                        std::memset(static_cast<uint8_t*>(dst_cpu) + copied, 0, want_sz - copied);
                    }
                    if (grow_dbl) {
                        std::memcpy(gslot == 0u ? ncpu1 : ncpu0, dst_cpu, want_sz);
                    }
                    ssbo_copy_bytes_ += copied;
                    e.host_va[0] = nhva0; e.host_off[0] = noff0;
                    if (grow_dbl) {
                        e.host_va[1] = nhva1; e.host_off[1] = noff1;
                    } else {
                        e.host_va[1] = 0; e.host_off[1] = 0;
                    }
                    const uint32_t prev_sz = e.size;
                    e.size = want_sz;
                    e.pool_sz = npsz;
                    if (prev_sz < 4u * 1024u * 1024u && want_sz >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_.push_back(static_cast<uint32_t>(idx));
                    }
                    e.active_slot = static_cast<uint8_t>(gslot);
                    e.last_upload_frame[gslot] = cur_frame;
                    e.last_upload_frame[gslot ^ 1u] = grow_dbl ? cur_frame : 0u;
                    e.clean_streak = 0;
                    e.last_checked_frame = cur_frame;
                } else if (ok0 && !ok1) {
                    ssbo_alloc_.Free(noff0, npsz);
                }
            } else if (!e.gpu_written && e.last_checked_frame != cur_frame) {
                refresh_ro_entry(e, static_cast<size_t>(idx));
            }
            const uint32_t ret_s = e.gpu_written ? 0u : ((e.host_va[e.active_slot] != 0) ? e.active_slot : 0u);
            if (out_sz) *out_sz = e.size;
            return e.host_va[ret_s];
        }
        slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
    }

    // Sub-range aliasing for GPU-written SSBOs: when multiple bindings address nearby offsets inside
    // the same GPU-written buffer (e.g. indirect-args table at +0x00, +0xC0, +0x100, +0x140 with
    // unsized default 64 KiB), alias into the covering GPU-written slot so writers & readers stay coherent.
    // Keep adjacent non-overlapping ranges independent.
    if (!gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva >= all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayContainPoint(ssbo_gva)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva > ssbo_gva) break;
                if (ssbo_gva >= r.end) continue;
                const uint32_t gidx = r.entry_idx;
                auto& e = ssbo_entries_[gidx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                    const uint64_t off = ssbo_gva - e.guest_va;
                    const uint32_t avail = static_cast<uint32_t>(e.size - off);
                    if (avail >= want_sz || (want_sz == 65536u && off < 4096u && avail >= 256u)) {
                        e.last_used_frame = cur_frame;
                        if (!e.in_gw_range && e.size < 4096u) {
                            gpu_written_dirty_ = true;
                        }
                        if (e.UsesLargeShadow()) {
                            bool any_created = false;
                            const uint32_t chk_sz = (want_sz < avail) ? want_sz : avail;
                            if (want_sz <= 524288u) {
                                any_created = EnsureLargeShadowRangeSafe(
                                    gidx, off, chk_sz, cur_frame, fastmem_base, translate_va, user, translate_span);
                            } else {
                                any_created = EnsureLargeShadowPageSafe(
                                    gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                    fastmem_base, translate_va, user, translate_span);
                            }
                            if (!is_written && any_created && chk_sz <= 65536u &&
                                e.last_presync_frame != cur_frame) {
                                SyncLargeShadowSubRange(gidx, off, chk_sz, fastmem_base, translate_va, user,
                                                        translate_span, cur_frame);
                            }
                        }
                        if (is_written) {
                            if (!is_xfb && e.xfb_only) {
                                e.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (e.last_gpu_write_frame != cur_frame) {
                                e.last_gpu_write_cs_idx = UINT32_MAX;
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                        } else if (!defer_gw_sync && e.last_presync_frame != cur_frame) {
                            SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                        }
                        if (out_sz) *out_sz = avail;
                        return e.host_va[0] + off;
                    }
                    // A straddling writer would split the previous owner, forcing
                    // repeated relocation and readback on subsequent wider views.
                    // Grow with geometric headroom (capped by kMaxShadow, next GW neighbor,
                    // and mapped contiguous guest span) so incremental appends relocate O(log N) times,
                    // while still allowing growth up to max_ssbo_sz to avoid split-brain duplicates.
                    const uint64_t grow_limit = static_cast<uint64_t>(max_ssbo_sz);
                    if (is_written && off + want_sz <= grow_limit) {
                        const uint32_t min_need = static_cast<uint32_t>(off) + want_sz;
                        uint32_t target_sz = min_need;
                        if (!exact_size && min_need < StorageSpan::kMaxShadow) {
                            uint32_t geo = (e.size < 2048u) ? 4096u : (e.size * 2u);
                            if (geo > StorageSpan::kMaxShadow) geo = StorageSpan::kMaxShadow;
                            if (geo > target_sz) {
                                uint32_t cap = geo;
                                if (ri + 1u < all_gw_ranges_.size() && all_gw_ranges_[ri + 1u].gva > e.guest_va) {
                                    const uint64_t gap = all_gw_ranges_[ri + 1u].gva - e.guest_va;
                                    if (gap < cap) cap = static_cast<uint32_t>(gap);
                                }
                                if (cap > target_sz && translate_span != nullptr) {
                                    uint64_t cg = 0;
                                    const uint64_t cva = translate_span(e.guest_va, &cg, user);
                                    if (cva >= 0x100000ull && cva < 0x4000000000ull && cg < cap) {
                                        cap = static_cast<uint32_t>(cg);
                                    }
                                }
                                if (cap > target_sz) target_sz = cap;
                            }
                        }
                        uint32_t grow_sz = target_sz;
                        StorageSpan joined{e.guest_va, target_sz};
                        if (ExpandStorageSpanFast(joined)) {
                            grow_sz = joined.bytes;
                        }
                        if (GrowGpuWrittenSsbo(gidx, grow_sz, cur_frame, fastmem_base,
                                               translate_va, user, translate_span)) {
                            auto& owner = ssbo_entries_[gidx];
                            if (!is_xfb && owner.xfb_only) {
                                owner.xfb_only = false;
                                MarkGpuWrittenDirty();
                            }
                            if (owner.last_gpu_write_frame != cur_frame) {
                                owner.last_gpu_write_cs_idx = UINT32_MAX;
                            }
                            owner.last_used_frame = cur_frame;
                            if (owner.UsesLargeShadow()) {
                                const uint32_t avail_g = static_cast<uint32_t>(owner.size - off);
                                const uint32_t chk_sz = (want_sz < avail_g) ? want_sz : avail_g;
                                if (want_sz <= 524288u) {
                                    if (!owner.large_shadow || !owner.large_shadow->HasRange(off, chk_sz, owner.size)) {
                                        EnsureLargeShadowRangeSafe(
                                            gidx, off, chk_sz, cur_frame,
                                            fastmem_base, translate_va, user, translate_span);
                                    }
                                } else if (!owner.large_shadow ||
                                           !owner.large_shadow->FindPage(static_cast<uint32_t>(off >> kLargeSsboPageShift))) {
                                    EnsureLargeShadowPageSafe(
                                        gidx, static_cast<uint32_t>(off >> kLargeSsboPageShift), cur_frame,
                                        fastmem_base, translate_va, user, translate_span);
                                }
                            }
                            MarkGwWrittenThisFrame(gidx, cur_frame);
                            if (!defer_gw_sync) {
                                SyncGpuWrittenEntry(gidx, fastmem_base, translate_va, user, translate_span);
                            }
                            if (out_sz) *out_sz = static_cast<uint32_t>(owner.size - off);
                            return owner.host_va[0] + off;
                        }
                    }
                }
            }
        }
    }

    // Sub-range aliasing for read-only pools (e.g. multiple table pointers inside one 200+ MiB guest pool):
    // reuse the covering large RO entry at +offset instead of duplicating hundreds of MiB in ssbo_pool_.
    if (!is_written) {
        for (const uint32_t ridx : large_ro_ssbo_indices_) {
            auto& e = ssbo_entries_[ridx];
            if (e.gpu_written || e.size < 4u * 1024u * 1024u) continue;
            if (ssbo_gva >= e.guest_va && ssbo_gva < e.guest_va + e.size) {
                const uint64_t off = ssbo_gva - e.guest_va;
                const uint32_t avail = static_cast<uint32_t>(e.size - off);
                const uint32_t min_accept = (e.clamped_ro || mark_clamped_ro || want_sz >= 64u * 1024u * 1024u)
                                                ? std::min<uint32_t>(want_sz, 16u * 1024u * 1024u)
                                                : want_sz;
                if (avail >= min_accept ||
                    (want_sz >= 256u * 1024u * 1024u && avail >= 64u * 1024u * 1024u)) {
                    e.last_used_frame = cur_frame;
                    if (mark_clamped_ro) e.clamped_ro = true;
                    if (!e.in_active_ro) {
                        e.in_active_ro = true;
                        ro_ssbo_indices_.push_back(ridx);
                    }
                    if (e.last_checked_frame != cur_frame) {
                        refresh_ro_entry(e, ridx);
                    }
                    const uint32_t ret_s = (e.host_va[e.active_slot] != 0) ? e.active_slot : 0u;
                    if (out_sz) *out_sz = avail;
                    return e.host_va[ret_s] + off;
                }
            }
        }
    }

    // Keep adjacent <= 64 KiB unsized GPU-written SSBOs (including tightly packed 0x40/0xC0 indirect-draw
    // entries) strictly disjoint so gpu_written_ranges_ and shadow_words readbacks never cross-write.
    // Explicitly sized GPU writes (e.g. Maxwell3D Transform Feedback target buffers) must never be truncated
    // below their hardware-specified byte size; they unify overlapping sub-entries via contained_gw below.
    if (is_written && !exact_size && !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (!all_gw_ranges_.empty() && ssbo_gva + want_sz > all_gw_min_g_ && ssbo_gva < all_gw_max_e_ &&
            AllGwBloomMayOverlap(ssbo_gva, want_sz)) {
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].prefix_max_end <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva >= ssbo_gva + want_sz) break;
                if (r.end <= ssbo_gva) continue;
                auto& e = ssbo_entries_[r.entry_idx];
                if (!e.gpu_written || e.host_va[0] == 0) continue;
                if (e.size <= 65536u && e.guest_va < ssbo_gva && ssbo_gva < e.guest_va + e.size) {
                    const uint32_t new_sz = static_cast<uint32_t>(ssbo_gva - e.guest_va) & ~3u;
                    if (new_sz >= 16u) {
                        e.size = new_sz;
                        if (e.shadow_words.size() > new_sz / 4u) {
                            e.shadow_words.resize(new_sz / 4u);
                            if (e.gpu_words.size() > new_sz / 4u) {
                                e.gpu_words.resize(new_sz / 4u);
                            }
                            if (e.shadow_flags.size() > new_sz / 4u) {
                                e.shadow_flags.resize(new_sz / 4u);
                            }
                        }
                        MarkGpuWrittenDirty();
                    }
                } else if (want_sz <= 65536u && e.guest_va > ssbo_gva && e.guest_va < ssbo_gva + want_sz) {
                    const uint32_t clamped = static_cast<uint32_t>(e.guest_va - ssbo_gva) & ~3u;
                    if (clamped >= 16u) {
                        want_sz = clamped;
                    }
                }
            }
        }
    }

    // When allocating a large (> 64 KiB) or explicitly sized GPU-written buffer that encloses existing
    // smaller GPU-written entries, absorb them into the new unified slice (expanding exact_size spans to
    // cover any overlapping entry tail so zero live GPU-written bytes are truncated).
    std::vector<uint32_t> contained_gw;
    if (is_written && (want_sz > 65536u || exact_size) && !gpu_written_ssbo_indices_.empty()) {
        RefreshAllGwRanges();
        if (OverlapsAllGwRanges(ssbo_gva, want_sz)) {
            if (exact_size) {
                StorageSpan span{ssbo_gva, want_sz};
                if (ExpandStorageSpanFast(span) && span.bytes > want_sz) {
                    want_sz = (span.bytes <= max_ssbo_sz) ? span.bytes : max_ssbo_sz;
                }
            }
            // Expand want_sz across any tail-overlapping GW entries up to max_ssbo_sz (or clamp
            // non-exact probed spans at the neighbor boundary if unifying would exceed max_ssbo_sz)
            // so two GPU-written entries never overlap in guest VA space.
            for (;;) {
                const uint32_t prev_want = want_sz;
                size_t lo = 0, hi = all_gw_ranges_.size();
                while (lo < hi) {
                    const size_t mid = (lo + hi) >> 1;
                    if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                    else hi = mid;
                }
                for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                    const auto& r = all_gw_ranges_[ri];
                    if (r.gva >= ssbo_gva + want_sz) break;
                    const auto& o = ssbo_entries_[r.entry_idx];
                    if (!o.gpu_written || o.host_va[0] == 0) continue;
                    const uint64_t req = (o.guest_va - ssbo_gva) + o.size;
                    if (req > want_sz) {
                        if (req <= max_ssbo_sz) {
                            want_sz = static_cast<uint32_t>(req);
                        } else if (!exact_size && o.guest_va > ssbo_gva) {
                            const uint32_t clamped = static_cast<uint32_t>(o.guest_va - ssbo_gva) & ~3u;
                            if (clamped >= 256u) want_sz = clamped;
                            break;
                        }
                    }
                }
                if (want_sz == prev_want) break;
            }
            size_t lo = 0, hi = all_gw_ranges_.size();
            while (lo < hi) {
                const size_t mid = (lo + hi) >> 1;
                if (all_gw_ranges_[mid].gva <= ssbo_gva) lo = mid + 1u;
                else hi = mid;
            }
            for (size_t ri = lo; ri < all_gw_ranges_.size(); ++ri) {
                const auto& r = all_gw_ranges_[ri];
                if (r.gva >= ssbo_gva + want_sz) break;
                const uint32_t gidx = r.entry_idx;
                const auto& o = ssbo_entries_[gidx];
                if (!o.gpu_written || o.host_va[0] == 0) continue;
                if (o.guest_va > ssbo_gva && o.guest_va < ssbo_gva + want_sz &&
                    (exact_size || o.size <= 65536u || (o.guest_va - ssbo_gva) + o.size <= want_sz)) {
                    contained_gw.push_back(gidx);
                }
            }
        }
        if (!contained_gw.empty()) {
            bool contained_prev_slot = false;
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if ((o.last_used_frame + 1u >= cur_frame && o.last_used_frame < cur_frame) ||
                    (o.last_gpu_write_frame + 1u >= cur_frame && o.last_gpu_write_frame < cur_frame) ||
                    (o.last_rb_enqueued_frame + 1u >= cur_frame && o.last_rb_enqueued_frame < cur_frame)) {
                    contained_prev_slot = true;
                    break;
                }
            }
            const uint32_t prev_slot = cur_slot_ ^ 1u;
            if ((contained_prev_slot || !deferred_gw_growths_.empty()) &&
                (IsSlotFenceSubmitted(prev_slot) || HasPendingSsboReadbacks(prev_slot))) {
                ++prof_ssbo_fence_waits_[2];
                CompleteSlotFence(prev_slot);
                DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                                   cur_frame_translate_span_ts_, false, 0.0, 0ull,
                                                   /*drain_ssbos=*/true, /*concurrent_guest=*/true,
                                                   /*priority_only=*/false,
                                                   /*allow_parallel=*/(cur_frame_translate_span_ts_ != nullptr));
            }
            if (!deferred_gw_growths_.empty() &&
                !IsSlotFenceSubmitted(prev_slot) && !HasPendingSsboReadbacks(prev_slot)) {
                CommitDeferredGwGrowths();
            }
        }
    }

    // Not found: allocate persistent slice from coalescing free-list + LRU SsboArena.
    if (!is_written) {
        const uint64_t check_cpu = translate_va(ssbo_gva, user);
        if (check_cpu < 0x100000ull || check_cpu >= 0x4000000000ull) {
            return 0ull;
        }
    }
    const uint32_t alloc_sz = (want_sz < 256u) ? 256u : want_sz;
    const bool dbl_buf = (!is_written && want_sz < 2u * 1024u * 1024u);
    const bool top_down = (!is_written && alloc_sz >= 32u * 1024u * 1024u);
    const size_t live_entries = ssbo_entries_.size() - free_ssbo_entry_slots_.size();
    // Byte pressure is handled at frame start and on allocation failure.
    if (live_entries * 2u >= kSsboCacheBuckets - 128u) {
        EvictColdRoSsbos(cur_frame, 16u * 1024u * 1024u);
    }
    void* cpu_ptr0 = nullptr; uint64_t hva0 = 0; size_t off0 = 0; uint32_t psz = 0;
    if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down)) {
        const size_t need_bytes = dbl_buf ? (static_cast<size_t>(alloc_sz) * 2u + 512u)
                                          : (static_cast<size_t>(alloc_sz) + 256u);
        platform::Log("ssbo_pool: RESET used=%.1f MiB need=%.1f MiB cap=%.1f MiB entries=%zu (gva=0x%llx sz=%u)",
                      static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                      static_cast<double>(need_bytes) / (1024.0 * 1024.0),
                      static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0),
                      ssbo_entries_.size() - free_ssbo_entry_slots_.size(),
                      static_cast<unsigned long long>(ssbo_gva), want_sz);
        ResetSsboPoolSafe(fastmem_base, translate_va, user);
        contained_gw.clear();
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr0, &hva0, &off0, &psz, top_down)) {
            return 0ull;
        }
    }
    void* cpu_ptr1 = cpu_ptr0; uint64_t hva1 = hva0; size_t off1 = off0; uint32_t psz1 = 0;
    if (dbl_buf) {
        if (!AllocSsboSlice(alloc_sz, cur_frame, &cpu_ptr1, &hva1, &off1, &psz1)) {
            cpu_ptr1 = cpu_ptr0;
            hva1 = hva0;
            off1 = off0;
        }
    }
    if (want_sz >= 2u * 1024u * 1024u) {
        static uint32_t s_big_ssbo_logs = 0;
        if (s_big_ssbo_logs < 16u) {
            ++s_big_ssbo_logs;
            platform::Log("ssbo_pool: alloc big gva=0x%llx sz=%.2f MiB wr=%d dbl=%d used=%.1f/%.1f MiB",
                          static_cast<unsigned long long>(ssbo_gva),
                          static_cast<double>(want_sz) / (1024.0 * 1024.0),
                          is_written ? 1 : 0, (hva1 != hva0) ? 1 : 0,
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    const uint32_t init_s = (hva1 != hva0) ? fslot : 0u;
    void* active_cpu = (init_s == 0u) ? cpu_ptr0 : cpu_ptr1;
    const uint32_t copied = copy_guest_pages(static_cast<uint8_t*>(active_cpu), ssbo_gva, want_sz);
    if (copied < alloc_sz) {
        std::memset(static_cast<uint8_t*>(active_cpu) + copied, 0, alloc_sz - copied);
    }
    if (cpu_ptr1 != cpu_ptr0) {
        std::memcpy(init_s == 0u ? cpu_ptr1 : cpu_ptr0, active_cpu, alloc_sz);
    }
    ssbo_copy_bytes_ += copied;
    if (copied == 0 && !is_written) {
        ssbo_alloc_.Free(off0, psz);
        if (hva1 != hva0) ssbo_alloc_.Free(off1, psz1);
        return 0ull;
    }
    std::vector<uint64_t> init_large_hashes;
    if (is_written && want_sz > 524288u) {
        const uint32_t num_pages = (want_sz + kLargeSsboPageBytes - 1u) >> kLargeSsboPageShift;
        init_large_hashes.resize(num_pages);
        const auto* init_b = static_cast<const uint8_t*>(active_cpu);
        for (uint32_t p = 0u; p < num_pages; ++p) {
            const uint32_t off_b = p << kLargeSsboPageShift;
            const uint32_t rem = want_sz - off_b;
            const uint32_t len_b = ((rem < kLargeSsboPageBytes) ? rem : kLargeSsboPageBytes) & ~3u;
            init_large_hashes[p] = HashLargeSsboPageBytes(init_b + off_b, len_b);
        }
    }
    if (!contained_gw.empty()) {
        uint8_t* pool_base = ssbo_pool_.MappedBase();
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size()) continue;
            const auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            const uint32_t copy_len = (rel_off + o.size <= want_sz) ? o.size : static_cast<uint32_t>(want_sz - rel_off);
            std::memcpy(static_cast<uint8_t*>(active_cpu) + rel_off, pool_base + o.host_off[0], copy_len);
            ssbo_relocs_.push_back({o.host_va[0], o.size, hva0 + rel_off, static_cast<uint32_t>(want_sz - rel_off)});
        }
    }
    PersistentSsboEntry ne{};
    ne.guest_va = ssbo_gva;
    ne.host_va[0] = hva0; ne.host_off[0] = off0;
    if (hva1 != hva0) {
        ne.host_va[1] = hva1; ne.host_off[1] = off1;
    }
    ne.size = want_sz;
    ne.pool_sz = psz;
    ne.entry_gen = NextSsboEntryGen();
    ne.last_upload_frame[init_s] = cur_frame;
    if (hva1 != hva0) ne.last_upload_frame[init_s ^ 1u] = cur_frame;
    ne.last_checked_frame = cur_frame;
    ne.last_used_frame = cur_frame;
    ne.active_slot = static_cast<uint8_t>(init_s);
    ne.gpu_written = is_written;
    ne.xfb_only = (is_written && is_xfb);
    if (ne.xfb_only) any_xfb_ssbo_ = true;
    ne.in_active_ro = !is_written;
    ne.clamped_ro = (!is_written && (mark_clamped_ro || want_sz >= 64u * 1024u * 1024u));
    if (is_written) {
        ne.last_gpu_write_frame = cur_frame;
        ne.last_presync_frame = cur_frame;
    }
    if (is_written && want_sz >= 4u) {
        if (ne.UsesLargeShadow()) {
            ne.EnsureLargeShadowPage(0u, static_cast<const uint8_t*>(active_cpu));
            if (ne.large_shadow && !init_large_hashes.empty()) {
                ne.large_shadow->init_page_hashes = std::move(init_large_hashes);
            }
        } else if (copied >= 4u) {
            const uint32_t nw = ((copied < want_sz) ? copied : want_sz) / 4u;
            ne.shadow_words.resize(nw);
            std::memcpy(ne.shadow_words.data(), active_cpu, nw * 4u);
            ne.gpu_words = ne.shadow_words;
            ne.shadow_flags.assign(nw, 0u);
        }
        if (!contained_gw.empty()) {
            for (const uint32_t oidx : contained_gw) {
                if (oidx >= ssbo_entries_.size()) continue;
                const auto& o = ssbo_entries_[oidx];
                if (!o.gpu_written || o.host_va[0] == 0) continue;
                if (!o.xfb_only) ne.xfb_only = false;
                const uint64_t rel_off = o.guest_va - ssbo_gva;
                AbsorbSsboShadowInto(ne, rel_off, o, static_cast<const uint8_t*>(active_cpu));
            }
        }
    }
    const uint32_t new_idx = AllocSsboEntrySlot(std::move(ne));
    if (!is_written) {
        ro_ssbo_indices_.push_back(new_idx);
        if (want_sz >= 4u * 1024u * 1024u) {
            large_ro_ssbo_indices_.push_back(new_idx);
        }
    } else {
        gpu_written_ssbo_indices_.push_back(new_idx);
        MarkGwWrittenThisFrame(new_idx, cur_frame);
        if (contained_gw.empty() && !all_gw_ranges_dirty_) {
            InsertGwRangeIncremental(new_idx);
            gpu_written_dirty_ = true;
        } else {
            MarkGpuWrittenDirty();
        }
    }
    if (!contained_gw.empty()) {
        for (const uint32_t oidx : contained_gw) {
            if (oidx >= ssbo_entries_.size() || oidx == new_idx) continue;
            auto& o = ssbo_entries_[oidx];
            if (!o.gpu_written || o.host_va[0] == 0) continue;
            const uint64_t rel_off = o.guest_va - ssbo_gva;
            for (auto& p : pending_cpu_ssbo_patches_) {
                if (p.host_off >= o.host_off[0] && p.host_off < o.host_off[0] + o.size) {
                    const size_t rel = static_cast<size_t>(rel_off) + (p.host_off - o.host_off[0]);
                    p.host_off = off0 + rel;
                    p.entry_idx = new_idx;
                    p.word_idx = static_cast<uint32_t>(rel >> 2);
                }
            }
            if (o.pool_sz > 0u) {
                retired_ssbo_slices_.push_back({o.host_off[0], o.pool_sz, cur_frame});
                if (o.host_va[1] != 0) retired_ssbo_slices_.push_back({o.host_off[1], o.pool_sz, cur_frame});
            }
            o = {};
            free_ssbo_entry_slots_.push_back(oidx);
        }
        size_t w = 0;
        for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
            const uint32_t gi = gpu_written_ssbo_indices_[i];
            if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 && ssbo_entries_[gi].gpu_written) {
                gpu_written_ssbo_indices_[w++] = gi;
            }
        }
        gpu_written_ssbo_indices_.resize(w);
        RebuildSsboHash();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        static uint32_t s_abs_gw_logs = 0;
        if (s_abs_gw_logs < 16u) {
            ++s_abs_gw_logs;
            platform::Log("ssbo_pool: new gw gva=0x%llx sz=%u absorbed %zu sub-entries",
                          static_cast<unsigned long long>(ssbo_gva), want_sz, contained_gw.size());
        }
    } else {
        slot = static_cast<size_t>(h) & (kSsboCacheBuckets - 1u);
        while (ssbo_hash_[slot] >= 0) slot = (slot + 1u) & (kSsboCacheBuckets - 1u);
        ssbo_hash_[slot] = static_cast<int32_t>(new_idx);
    }
    if (is_written) {
        BumpSsboGwAddEpoch(ssbo_gva, ssbo_gva + want_sz);
        EvictContainedRoSsbos(ssbo_gva, want_sz, hva0, cur_frame, new_idx);
    }
    if (out_sz) *out_sz = want_sz;
    return ssbo_entries_[new_idx].host_va[init_s];
}

bool ParallelRecorder::EnsureLargeShadowPageSafe(uint32_t eidx, uint32_t page_idx, uint32_t cur_frame,
                                                 const uint8_t* fastmem_base,
                                                 uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                 TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size()) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0) return false;
    if (!e.large_shadow) e.large_shadow = std::make_unique<LargeSsboShadowTable>();
    if (e.large_shadow->FindPage(page_idx) != nullptr) return false;
    const uint8_t* pbase = ssbo_pool_.MappedBase() + e.host_off[0];
    bool created = false;
    if (fastmem_base != nullptr && translate_va != nullptr && e.large_shadow->HasInitPageHash(page_idx)) {
        auto read_span = [&](uint64_t g, uint64_t* out_c) -> uint64_t {
            if (translate_span != nullptr) return translate_span(g, out_c, user);
            *out_c = 0x1000u - static_cast<uint32_t>(g & 0xFFFu);
            return translate_va(g, user);
        };
        alignas(16) uint8_t tmp[kLargeSsboPageBytes];
        const uint64_t cur_h = HashGuestLargeSsboPageImpl(e.guest_va, e.size, page_idx, fastmem_base, read_span, tmp);
        if (cur_h == e.large_shadow->init_page_hashes[page_idx]) {
            // Guest RAM on this page has never changed since entry creation: seed shadow_words from
            // unmodified guest RAM while keeping gpu_words = live ssbo_pool_ so PreSync/SyncSubRange
            // never overwrite GPU-written data with stale pre-existing guest RAM!
            e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame, tmp);
            return created;
        }
    }
    e.large_shadow->EnsurePage(page_idx, e.size / 4u, pbase, &created, cur_frame);
    return created;
}

bool ParallelRecorder::EnsureLargeShadowRangeSafe(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                                  uint32_t cur_frame, const uint8_t* fastmem_base,
                                                  uint64_t (*translate_va)(uint64_t, void*), void* user,
                                                  TranslateSpanFn translate_span) {
    if (eidx >= ssbo_entries_.size() || byte_len == 0u) return false;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || e.host_va[0] == 0 || byte_off >= e.size) return false;
    const uint64_t end = std::min<uint64_t>(e.size, byte_off + byte_len);
    if (end - byte_off > 2097152u) return false;
    const uint32_t p0 = static_cast<uint32_t>(byte_off >> kLargeSsboPageShift);
    const uint32_t p1 = static_cast<uint32_t>((end - 1ull) >> kLargeSsboPageShift);
    bool any_created = false;
    for (uint32_t p = p0; p <= p1; ++p) {
        if (e.large_shadow && e.large_shadow->pages.size() >= kMaxLargeShadowPages) break;
        if (EnsureLargeShadowPageSafe(eidx, p, cur_frame, fastmem_base, translate_va, user, translate_span)) {
            any_created = true;
        }
    }
    return any_created;
}

void ParallelRecorder::SyncLargeShadowSubRange(uint32_t eidx, uint64_t byte_off, uint32_t byte_len,
                                               const uint8_t* fastmem_base,
                                               uint64_t (*translate_va)(uint64_t, void*), void* user,
                                               TranslateSpanFn translate_span, uint32_t cur_frame) {
    if (eidx >= ssbo_entries_.size() || !fastmem_base || !translate_va || byte_len < 4u) return;
    auto& e = ssbo_entries_[eidx];
    if (!e.UsesLargeShadow() || !e.large_shadow || e.host_va[0] == 0 || byte_off >= e.size) return;
    if (e.last_presync_frame == cur_frame) return;
    const bool use_dp = HasDirtyPageTracking();
    const uint64_t end_b = std::min<uint64_t>(e.size, byte_off + byte_len);
    const uint32_t w0 = static_cast<uint32_t>(byte_off >> 2);
    const uint32_t w1 = static_cast<uint32_t>(end_b >> 2);
    uint32_t w = w0;
    while (w < w1) {
        const uint64_t gva = e.guest_va + static_cast<uint64_t>(w) * 4ull;
        uint64_t contig = 0;
        uint64_t cpu = 0;
        if (translate_span != nullptr) {
            cpu = translate_span(gva, &contig, user);
        } else {
            cpu = translate_va(gva, user);
            contig = 0x1000u - static_cast<uint32_t>(gva & 0xFFFu);
        }
        if (cpu < 0x100000ull || cpu >= 0x4000000000ull || contig < 4u) {
            const uint32_t skip_w = (0x1000u - static_cast<uint32_t>(gva & 0xFFFu)) / 4u;
            w += (skip_w > 0u) ? skip_w : 1u;
            continue;
        }
        const uint32_t avail_w = static_cast<uint32_t>(contig >> 2);
        const uint32_t run_w = (w1 - w < avail_w) ? (w1 - w) : avail_w;
        if (use_dp && !IsCpuDirtyPageRange(cpu, static_cast<uint64_t>(run_w) * 4ull)) {
            w += run_w;
            continue;
        }
        const uint8_t* pptr = fastmem_base + cpu;
        uint32_t k = 0;
        while (k < run_w) {
            const uint32_t wi_base = w + k;
            const uint32_t page_idx = wi_base >> kSsboHashBlockShift;
            const uint32_t lw0 = wi_base & (kLargeSsboPageWords - 1u);
            const uint32_t lrem = kLargeSsboPageWords - lw0;
            const uint32_t chunk_w = (run_w - k < lrem) ? (run_w - k) : lrem;
            LargeSsboPageShadow* pg = e.large_shadow->FindPage(page_idx);
            if (!pg) {
                k += chunk_w;
                continue;
            }
            const uint64_t caddr = cpu + static_cast<uint64_t>(k) * 4ull;
            const bool cpu_touched = use_dp &&
                (IsCpuDirtyPage(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPage(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            if (use_dp && !cpu_touched) {
                k += chunk_w;
                continue;
            }
            // Without dirty-page tracking (e.g. host .mframe replay or post-grow), a freshly seeded
            // sparse shadow page without init_page_hashes holds live ssbo_pool_ bytes; never clobber
            // it with stale/uncaptured guest RAM.
            if (!use_dp && pg->created_frame == cur_frame && !e.large_shadow->HasInitPageHash(page_idx)) {
                k += chunk_w;
                continue;
            }
            const bool cpu_touched_cur = use_dp &&
                (IsCpuDirtyPageCurFrame(caddr) ||
                 (chunk_w > 1u && IsCpuDirtyPageCurFrame(caddr + static_cast<uint64_t>(chunk_w) * 4ull - 1ull)));
            const bool guard_untracked_gpu =
                (pg->created_frame == cur_frame) &&
                (e.last_gpu_write_frame != 0u) &&
                (e.last_gpu_write_frame + 4u >= cur_frame);
            for (uint32_t j = 0; j < chunk_w; ++j) {
                const uint32_t lw = lw0 + j;
                if (lw >= pg->word_count) break;
                if ((pg->shadow_flags[lw] & kSsboWordForceDmaReadback) != 0u) continue;
                uint32_t gv = 0;
                std::memcpy(&gv, pptr + static_cast<size_t>(k + j) * 4u, 4);
                if (gv != pg->shadow_words[lw]) {
                    const uint32_t pv = pg->shadow_words[lw];
                    if (guard_untracked_gpu && pv != 0u && gv == 0u && !cpu_touched_cur) {
                        pg->shadow_words[lw] = gv;
                        pg->gpu_words[lw] = pv;
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordGpuWrote) &
                            ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset));
                        continue;
                    }
                    const uint32_t wi = wi_base + j;
                    pg->shadow_words[lw] = gv;
                    if (gv != 0u) {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuWrote) & ~kSsboWordCpuZeroReset);
                    } else {
                        pg->shadow_flags[lw] = static_cast<uint8_t>(
                            (pg->shadow_flags[lw] | kSsboWordCpuZeroReset) & ~kSsboWordCpuWrote);
                    }
                    if (ctx_ && ctx_->CmdUpdateBuffer != nullptr && pending_cpu_ssbo_patches_.size() < 262144u) {
                        pending_cpu_ssbo_patches_.push_back(
                            {e.host_off[0] + static_cast<size_t>(wi) * 4u, gv, eidx, wi});
                    } else {
                        std::memcpy(ssbo_pool_.MappedBase() + e.host_off[0] + static_cast<size_t>(wi) * 4u, &gv, 4);
                        pg->gpu_words[lw] = gv;
                        pg->block_hash.valid = false;
                    }
                }
            }
            k += chunk_w;
        }
        w += run_w;
    }
}

bool ParallelRecorder::ExpandStorageSpanFast(StorageSpan& span) const {
    if (!span.bytes || span.bytes > StorageSpan::kMaxShadow) return false;
    if (all_gw_ranges_.empty()) return true;
    const uint64_t base = span.base;
    uint32_t end = span.bytes;
    if (base >= all_gw_max_e_ || base + end <= all_gw_min_g_) return true;
    size_t lo = 0u, hi = all_gw_ranges_.size();
    while (lo < hi) {
        const size_t mid = (lo + hi) >> 1;
        if (all_gw_ranges_[mid].prefix_max_end <= base) lo = mid + 1u;
        else hi = mid;
    }
    size_t i = lo;
    for (; i < all_gw_ranges_.size() && all_gw_ranges_[i].gva < base; ++i) {
        if (all_gw_ranges_[i].end > base) return false;
    }
    for (; i < all_gw_ranges_.size(); ++i) {
        const auto& r = all_gw_ranges_[i];
        const uint64_t off = r.gva - base;
        if (off >= end) break;
        const uint64_t rsz = r.end - r.gva;
        if (rsz > static_cast<uint64_t>(StorageSpan::kMaxShadow) - off) return false;
        const uint32_t next = static_cast<uint32_t>(off + rsz);
        if (end < next) end = next;
    }
    span.bytes = end;
    return true;
}

void ParallelRecorder::AddGwBloomPages(uint64_t first_page, uint64_t end) {
    if (all_gw_bloom_all_) return;
    for (uint64_t pg = first_page; pg < end; pg += 0x10000ull) {
        GwBloomInsert(all_gw_bloom_, pg);
        if (++all_gw_bloom_pages_ > 32768u) {
            all_gw_bloom_all_ = true;
            break;
        }
    }
}

void ParallelRecorder::InsertGwRangeIncremental(uint32_t gidx) {
    if (all_gw_ranges_dirty_ || gidx >= ssbo_entries_.size()) return;
    const auto& se = ssbo_entries_[gidx];
    if (!se.gpu_written || se.host_va[0] == 0 || se.size == 0) return;
    const auto begin = platform::NowNs();
    const GpuSsboRange nr{se.guest_va, se.guest_va + se.size, se.host_va[0], gidx, 0ull, se.xfb_only};
    auto it = std::lower_bound(all_gw_ranges_.begin(), all_gw_ranges_.end(), nr.gva,
                               [](const GpuSsboRange& r, uint64_t g) { return r.gva < g; });
    const size_t pos = static_cast<size_t>(it - all_gw_ranges_.begin());
    storage_timing_.shifted_bytes += (all_gw_ranges_.size() - pos) * sizeof(nr);
    all_gw_ranges_.insert(it, nr);
    all_gw_min_g_ = all_gw_ranges_.front().gva;
    uint64_t run_max = (pos > 0u) ? all_gw_ranges_[pos - 1u].prefix_max_end : 0ull;
    for (size_t i = pos; i < all_gw_ranges_.size(); ++i) {
        if (all_gw_ranges_[i].end > run_max) run_max = all_gw_ranges_[i].end;
        if (all_gw_ranges_[i].prefix_max_end == run_max && i > pos) break;
        all_gw_ranges_[i].prefix_max_end = run_max;
    }
    if (nr.end > all_gw_max_e_) all_gw_max_e_ = nr.end;
    AddGwBloomPages(nr.gva & ~0xffffull, nr.end);
    ++storage_timing_.inserts;
    storage_timing_.insert_ns += platform::NowNs() - begin;
}

void ParallelRecorder::RefreshAllGwRanges() {
    if (!all_gw_ranges_dirty_) return;
    const auto begin = platform::NowNs();
    all_gw_ranges_.clear();
    all_gw_ranges_.reserve(gpu_written_ssbo_indices_.size());
    for (const uint32_t gidx : gpu_written_ssbo_indices_) {
        if (gidx >= ssbo_entries_.size()) continue;
        const auto& se = ssbo_entries_[gidx];
        if (se.gpu_written && se.host_va[0] != 0 && se.size > 0) {
            all_gw_ranges_.push_back({se.guest_va, se.guest_va + se.size, se.host_va[0], gidx, 0ull, se.xfb_only});
        }
    }
    std::sort(all_gw_ranges_.begin(), all_gw_ranges_.end(),
              [](const GpuSsboRange& a, const GpuSsboRange& b) { return a.gva < b.gva; });
    all_gw_min_g_ = all_gw_ranges_.empty() ? 0ull : all_gw_ranges_.front().gva;
    all_gw_max_e_ = 0ull;
    std::memset(all_gw_bloom_, 0, sizeof(all_gw_bloom_));
    all_gw_bloom_all_ = false;
    all_gw_bloom_pages_ = 0u;
    for (auto& r : all_gw_ranges_) {
        if (r.end > all_gw_max_e_) all_gw_max_e_ = r.end;
        r.prefix_max_end = all_gw_max_e_;
        AddGwBloomPages(r.gva & ~0xffffull, r.end);
    }
    all_gw_ranges_dirty_ = false;
    ++storage_timing_.rebuilds;
    storage_timing_.rebuild_ns += platform::NowNs() - begin;
}

void ParallelRecorder::RefreshGpuWrittenRanges() {
    const uint32_t cf = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const bool reactivated = gw_small_reactivated_.exchange(false, std::memory_order_relaxed);
    if (!gpu_written_dirty_ && !reactivated &&
        (gpu_written_frame_ == cf || cf <= gpu_written_valid_until_)) {
        gpu_written_frame_ = cf;
        return;
    }
    RefreshAllGwRanges();
    const auto begin = platform::NowNs();
    gpu_written_ranges_.clear();
    gpu_written_ranges_.reserve(all_gw_ranges_.size());
    uint32_t min_valid_until = UINT32_MAX;
    for (const auto& r : all_gw_ranges_) {
        auto& se = ssbo_entries_[r.entry_idx];
        const bool keep = (se.size >= 4096u) || (se.last_used_frame + 16u >= cf);
        se.in_gw_range = keep;
        if (keep) {
            gpu_written_ranges_.push_back(r);
            if (se.size < 4096u) {
                const uint32_t exp_frame = (se.last_used_frame <= UINT32_MAX - 16u)
                                               ? (se.last_used_frame + 16u)
                                               : UINT32_MAX;
                if (exp_frame < min_valid_until) min_valid_until = exp_frame;
            }
        }
    }
    gpu_written_min_g_ = gpu_written_ranges_.empty() ? 0ull : gpu_written_ranges_.front().gva;
    gpu_written_max_e_ = 0ull;
    std::memset(gpu_written_bloom_, 0, sizeof(gpu_written_bloom_));
    gpu_written_bloom_all_ = false;
    uint32_t bloom_pages = 0;
    bool has_ovl = false;
    for (size_t i = 0; i < gpu_written_ranges_.size(); ++i) {
        auto& r = gpu_written_ranges_[i];
        if (i > 0u && r.gva < gpu_written_max_e_) has_ovl = true;
        if (r.end > gpu_written_max_e_) gpu_written_max_e_ = r.end;
        r.prefix_max_end = gpu_written_max_e_;
        if (!gpu_written_bloom_all_) {
            for (uint64_t pg = r.gva & ~0xFFFFull; pg < r.end; pg += 0x10000ull) {
                GwBloomInsert(gpu_written_bloom_, pg);
                if (++bloom_pages > 32768u) {
                    gpu_written_bloom_all_ = true;
                    break;
                }
            }
        }
    }
    gpu_written_has_overlaps_ = has_ovl;
    gpu_written_disjoint_.clear();
    gpu_written_overlap_ranges_.clear();
    if (has_ovl) {
        gpu_written_disjoint_.reserve(gpu_written_ranges_.size());
        uint64_t min_next_gva = UINT64_MAX;
        for (size_t i = gpu_written_ranges_.size(); i > 0u; --i) {
            const auto& r = gpu_written_ranges_[i - 1u];
            if (r.end > min_next_gva) {
                gpu_written_overlap_ranges_.push_back(r);
            } else {
                gpu_written_disjoint_.push_back(r);
                min_next_gva = r.gva;
            }
        }
        std::reverse(gpu_written_disjoint_.begin(), gpu_written_disjoint_.end());
        std::reverse(gpu_written_overlap_ranges_.begin(), gpu_written_overlap_ranges_.end());
        uint64_t ovl_max_e = 0ull;
        for (auto& r : gpu_written_overlap_ranges_) {
            if (r.end > ovl_max_e) ovl_max_e = r.end;
            r.prefix_max_end = ovl_max_e;
        }
    }
    gpu_written_frame_ = cf;
    gpu_written_valid_until_ = min_valid_until;
    gpu_written_dirty_ = false;
    storage_timing_.active_ns += platform::NowNs() - begin;
}

void ParallelRecorder::DrainCompletedSsboReadbacksForSlot(uint32_t slot,
                                                          const uint8_t* fastmem_base,
                                                          uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                          void* user,
                                                          TranslateSpanWorkerFn translate_span_ts,
                                                          bool prof_log,
                                                          double fence_ms,
                                                          uint64_t guest_now_ns,
                                                          bool drain_ssbos,
                                                          bool concurrent_guest,
                                                          bool priority_only,
                                                          bool allow_parallel) {
    if (!initialized_ || !fastmem_base || !translate_va || slot >= kFramesInFlight) return;
    std::lock_guard<std::mutex> drain_lk(ssbo_drain_mtx_);
    // A storage enlargement can drain the previous slot during compute
    // resolution. Invalidate provisional geometry reads before mutating RAM.
    readback_revision_.fetch_add(1, std::memory_order_release);
    const uint64_t trb0 = prof_log ? platform::NowNs() : 0ull;
    uint8_t* fastmem_mut = const_cast<uint8_t*>(fastmem_base);
    // A completed writeback changes the guest's next index/vertex view.
    // The sealed dirty table remains visible as the next frame's predecessor; under concurrent_guest
    // Guest CPU Frame F+1 writes into live_dp = dirty_ring_[(cur_didx + 1) & 3].
    // Only treat CPU dirty bits from tables strictly AFTER `slot`'s own frame as newer post-slot
    // CPU writes: when async fence polling drains `slot` before the next frame seals, `cur_didx`
    // still equals `slot_dirty_ring_idx_[slot]` (which holds `slot`'s pre-dispatch CPU clears/inits).
    const uint32_t cur_didx = cur_dirty_ring_idx_.load(std::memory_order_acquire) & 3u;
    const uint32_t slot_didx = slot_dirty_ring_idx_[slot].load(std::memory_order_acquire);
    auto* written = use_dirty_ring_ ? dirty_ring_[cur_didx] : guest_dirty_pages_;
    const bool same_slot_dp = use_dirty_ring_ && (slot_didx == cur_didx);
    const uint8_t* post_dp0 = use_dirty_ring_
        ? (same_slot_dp ? nullptr : dirty_ring_[cur_didx])
        : guest_dirty_pages_;
    const uint8_t* post_dp1 = use_dirty_ring_
        ? dirty_ring_[(cur_didx + 1u) & 3u]
        : nullptr;
    auto is_page_cpu_dirty_post_prev = [&](uint64_t page) -> bool {
        const size_t idx_p = static_cast<size_t>(page & cpu::kDirtyPageMask);
        if (post_dp0 != nullptr &&
            (__atomic_load_n(&post_dp0[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        if (post_dp1 != nullptr && post_dp1 != post_dp0 &&
            (__atomic_load_n(&post_dp1[idx_p], __ATOMIC_RELAXED) & cpu::kDirtyPageCpuBit) != 0u) {
            return true;
        }
        return false;
    };
    const bool full_gpu_rb_ready = !priority_only || PollSlotReadbacks(slot);
    if (full_gpu_rb_ready) {
        if (copy_readback_.MappedBase() != nullptr && !pending_copy_readback_[slot].empty()) {
            size_t cr_min_off = SIZE_MAX;
            size_t cr_max_end = 0u;
            for (const auto& cr : pending_copy_readback_[slot]) {
                const size_t cr_sz = static_cast<size_t>(cr.rows) * static_cast<size_t>(cr.row_bytes);
                if (cr.buf_off < cr_min_off) cr_min_off = cr.buf_off;
                if (static_cast<size_t>(cr.buf_off) + cr_sz > cr_max_end) {
                    cr_max_end = static_cast<size_t>(cr.buf_off) + cr_sz;
                }
            }
            if (cr_max_end > cr_min_off) {
                copy_readback_.InvalidateCpuRange(cr_min_off, cr_max_end - cr_min_off);
            }
            for (const auto& cr : pending_copy_readback_[slot]) {
                const uint8_t* src = copy_readback_.MappedBase() + cr.buf_off;
                auto mark_rb_pages = [&](uint64_t cpu_va, uint32_t bytes) {
                    if (cr.gpu_rb_mark_only != 0u) {
                        cpu::MarkGuestGpuReadbackPages(written, cpu_va, bytes);
                    } else {
                        cpu::MarkGuestDirtyPages(written, cpu_va, bytes);
                    }
                };
                if (cr.block_height > 0u) {
                    // Swizzle linear GPU readback pixels into Tegra/Switch 2 block-linear layout in guest RAM
                    // (writes only valid 16B texel sectors for y < cr.rows, preserving any tail/padding bytes).
                    const uint32_t bh = cr.block_height;
                    const uint32_t gobs_x = (cr.row_bytes + 63u) >> 6;
                    const size_t block_stride = static_cast<size_t>(bh) * 512u;
                    const bool mw_gob = (cr.maxwell_gob != 0u);
                    uint64_t cache_gva = 0ull, cache_end = 0ull, cache_cva = 0ull;
                    auto write_bl_bytes = [&](uint64_t dst_gva, const uint8_t* data, uint32_t len) {
                        uint32_t done = 0u;
                        while (done < len) {
                            const uint64_t cur_gva = dst_gva + done;
                            if (cur_gva < cache_gva || cur_gva >= cache_end) {
                                uint64_t contig = 0ull;
                                uint64_t c = 0ull;
                                if (translate_span_ts != nullptr) {
                                    c = translate_span_ts(cur_gva, &contig, 0u, user);
                                } else {
                                    c = translate_va(cur_gva, user);
                                    contig = 0x1000ull - (cur_gva & 0xFFFull);
                                }
                                if (c >= 0x100000ull && c < 0x4000000000ull && contig > 0ull) {
                                    const uint64_t max_c = 0x4000000000ull - c;
                                    cache_gva = cur_gva;
                                    cache_end = cur_gva + ((contig < max_c) ? contig : max_c);
                                    cache_cva = c;
                                } else {
                                    cache_gva = cur_gva;
                                    cache_end = (cur_gva & ~0xFFFull) + 0x1000ull;
                                    cache_cva = 0ull;
                                }
                            }
                            const uint64_t avail = cache_end - cur_gva;
                            const uint32_t rem = len - done;
                            const uint32_t chunk = (avail > 0ull && avail < rem) ? static_cast<uint32_t>(avail) : rem;
                            if (cache_cva != 0ull) {
                                const uint64_t c = cache_cva + (cur_gva - cache_gva);
                                std::memcpy(fastmem_mut + c, data + done, chunk);
                                mark_rb_pages(c, chunk);
                            }
                            done += (chunk > 0u) ? chunk : rem;
                        }
                    };
                    for (uint32_t y = 0u; y < cr.rows; ++y, src += cr.row_bytes) {
                        const uint32_t gob_y = y >> 3;
                        const uint32_t in_gob_y = y & 7u;
                        const uint32_t block_y = gob_y / bh;
                        const uint32_t in_block_y = gob_y % bh;
                        const size_t row_block_base =
                            static_cast<size_t>(block_y) * gobs_x * block_stride +
                            static_cast<size_t>(in_block_y) * 512u;
                        for (uint32_t x = 0u; x < cr.row_bytes; x += 16u) {
                            const uint32_t gob_x = x >> 6;
                            const uint32_t in_gob_x = x & 63u;
                            const size_t dst_off =
                                row_block_base + static_cast<size_t>(gob_x) * block_stride +
                                TegraIntraGobOffset(in_gob_x, in_gob_y, mw_gob);
                            const uint32_t take = (cr.row_bytes - x < 16u) ? (cr.row_bytes - x) : 16u;
                            write_bl_bytes(cr.guest_va + dst_off, src + x, take);
                        }
                    }
                    continue;
                }
                for (uint32_t y = 0; y < cr.rows; ++y, src += cr.row_bytes) {
                    const int64_t row_delta = static_cast<int64_t>(y) * static_cast<int64_t>(cr.pitch);
                    uint64_t row_gva = cr.guest_va;
                    if (row_delta >= 0) {
                        if (UINT64_MAX - row_gva < static_cast<uint64_t>(row_delta)) continue;
                        row_gva += static_cast<uint64_t>(row_delta);
                    } else {
                        const uint64_t mag = static_cast<uint64_t>(-(row_delta + 1)) + 1ull;
                        if (row_gva < mag || row_gva - mag < 0x100000ull) continue;
                        row_gva -= mag;
                    }
                    uint32_t done = 0u;
                    while (done < cr.row_bytes) {
                        uint64_t contig = 0ull;
                        uint64_t c = 0ull;
                        if (translate_span_ts != nullptr) {
                            c = translate_span_ts(row_gva + done, &contig, 0u, user);
                        } else {
                            c = translate_va(row_gva + done, user);
                            contig = 0x1000ull - ((row_gva + done) & 0xFFFull);
                        }
                        const uint32_t rem = cr.row_bytes - done;
                        const uint32_t chunk = (contig > 0ull && contig < rem) ? static_cast<uint32_t>(contig) : rem;
                        if (c >= 0x100000ull && c < 0x4000000000ull &&
                            static_cast<uint64_t>(chunk) <= 0x4000000000ull - c) {
                            std::memcpy(fastmem_mut + c, src + done, chunk);
                            mark_rb_pages(c, chunk);
                        }
                        done += (chunk > 0u) ? chunk : rem;
                    }
                }
            }
        }
        pending_copy_readback_[slot].clear();
    }
    const bool drain_occ = full_gpu_rb_ready || slot_occ_ready_at_mid_rb_[slot].load(std::memory_order_acquire);
    if (drain_occ) {
        if (!pending_occ_queries_[slot].empty()) {
            const uint32_t inv_qslots = (slot_occ_qslots_[slot] > 0u) ? slot_occ_qslots_[slot] : kMaxOccQueries;
            occ_readback_buf_.InvalidateCpuRange(
                static_cast<size_t>(slot) * kOccReadbackSlotBytes,
                static_cast<size_t>(inv_qslots) * 16u);
            const uint64_t ts_ns = (guest_now_ns != 0ull) ? guest_now_ns : platform::NowNs();
            const uint8_t* occ_base = occ_readback_buf_.MappedBase();
            const uint64_t* occ_pairs = (occ_base != nullptr)
                ? reinterpret_cast<const uint64_t*>(occ_base + static_cast<size_t>(slot) * kOccReadbackSlotBytes)
                : nullptr;
            uint32_t occ_nz = 0u, occ_z = 0u, occ_qslots = 0u, occ_fb = 0u;
#ifdef MARIACHII_HOST_BUILD
            const char* dump_occ_str = std::getenv("MARIACHII_DUMP_OCC");
            const bool dump_occ_env = (dump_occ_str != nullptr);
            const bool dump_occ_all = (dump_occ_str != nullptr && dump_occ_str[0] == 'a');
            uint32_t dump_occ_idx = 0u;
#endif
            for (const auto& q : pending_occ_queries_[slot]) {
                uint64_t total = 0ull;
                if (q.overflow) {
                    total = q.span_count;
                    ++occ_fb;
                } else if (q.slot_count > 0u && occ_pairs != nullptr) {
                    occ_qslots += q.slot_count;
                    bool any_unavail = false;
                    for (uint32_t k = 0u; k < q.slot_count; ++k) {
                        const uint32_t qs = q.first_slot + k;
                        if (qs >= kMaxOccQueries || occ_qslot_valid_[slot][qs] == 0u ||
                            occ_pairs[qs * 2u + 1u] == 0ull) {
                            any_unavail = true;
                            total += 1ull;
                        } else {
                            total += occ_pairs[qs * 2u];
                        }
                    }
                    if (any_unavail) {
                        ++occ_fb;
                    }
                }
                if (total > 0ull) ++occ_nz;
                else ++occ_z;
#ifdef MARIACHII_HOST_BUILD
                if (dump_occ_env && (dump_occ_all || dump_occ_idx < 48u || (total == 0ull && q.slot_count > 0u && dump_occ_idx < 120u))) {
                    const uint64_t raw_c = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u] : 0ull;
                    const uint64_t raw_a = (q.slot_count > 0u && occ_pairs && q.first_slot < kMaxOccQueries)
                                               ? occ_pairs[q.first_slot * 2u + 1u] : 0ull;
                    platform::Log("DUMP_OCC q[%u] va=0x%llx qslot=%u+%u sp=%u ovf=%u raw=(%llu,a=%llu) total=%llu",
                                  dump_occ_idx, static_cast<unsigned long long>(q.guest_va),
                                  q.first_slot, q.slot_count, q.span_count, q.overflow ? 1u : 0u,
                                  static_cast<unsigned long long>(raw_c),
                                  static_cast<unsigned long long>(raw_a),
                                  static_cast<unsigned long long>(total));
                }
                ++dump_occ_idx;
#endif
                const uint64_t c = translate_va(q.guest_va, user);
                if (c >= 0x100000ull && c < 0x4000000000ull) {
                    cpu::MarkGuestDirtyPages(written, c, q.long_report ? 16u : 4u);
                    if (q.long_report) {
                        const uint64_t rep[2] = {total, ts_ns};
                        std::memcpy(fastmem_mut + c, rep, sizeof(rep));
                    } else {
                        const uint32_t v32 = static_cast<uint32_t>(total);
                        std::memcpy(fastmem_mut + c, &v32, sizeof(v32));
                    }
                }
            }
            if (prof_log
#ifdef MARIACHII_HOST_BUILD
                || dump_occ_env
#endif
            ) {
                platform::Log("PROF_LIVE_OCC f=%llu: queries=%zu qslots=%u nonzero=%u zero=%u fallback=%u",
                              static_cast<unsigned long long>(wsi_frames_presented_),
                              pending_occ_queries_[slot].size(), occ_qslots, occ_nz, occ_z, occ_fb);
            }
            pending_occ_queries_[slot].clear();
        }
        slot_occ_qslots_[slot] = 0u;
        slot_occ_ready_at_mid_rb_[slot].store(false, std::memory_order_release);
    }
    if (!drain_ssbos) {
        return;
    }
    if (!priority_only) {
        ReclaimCompletedSlotMemory(slot);
    }
    auto& rb_list = pending_ssbo_readback_[slot];
    if (rb_list.empty()) {
        pending_ssbo_has_cpu_visible_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
        if (priority_only) {
            ReclaimCompletedSlotMemory(slot);
        }
        last_rb_hash_skipped_blocks_ = 0u;
        last_rb_hash_checked_blocks_ = 0u;
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (n=0 kb=0 dirty_e=0 dirty_w=0) gw_ranges=%zu bloom_all=%d",
                          fence_ms, gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    if (priority_only && !pending_ssbo_has_cpu_visible_[slot]) {
        if (prof_log) {
            platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=0.00 ms (priority_skip n=%zu) gw_ranges=%zu bloom_all=%d",
                          fence_ms, rb_list.size(), gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
        }
        return;
    }
    const bool map_epoch_changed =
        (pending_rb_map_epoch_[slot] != 0u &&
         pending_rb_map_epoch_[slot] != static_cast<uint32_t>(cur_tlb_epoch_));
    const uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t n_rb = rb_list.size();
    // Mid-frame priority_only drains run before end-of-frame ssbo_hash_pipe_ completes.
    const bool use_gpu_hash = (!priority_only &&
                               ssbo_hash_job_count_[slot] > 0u &&
                               ssbo_hash_meta_[slot].size() == n_rb &&
                               ssbo_hash_buf_.MappedBase() != nullptr);
    if (use_gpu_hash) {
        ssbo_hash_buf_.InvalidateCpuRange(
            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase,
            static_cast<size_t>(ssbo_hash_job_count_[slot]) * 16u);
    }
    const uint32_t* hash_digests = use_gpu_hash
        ? reinterpret_cast<const uint32_t*>(ssbo_hash_buf_.MappedBase() +
                                            static_cast<size_t>(slot) * kSsboHashSlotBytes + kSsboHashOutBase)
        : nullptr;
    auto is_cpu_visible_entry = [&](const PersistentSsboEntry& e) -> bool {
        return e.gpu_written && e.host_va[0] != 0 && !e.cpu_no_access && e.last_eff_vis_cpu_visible;
    };
    const uint32_t mid_max_cs =
        (priority_only && slot_has_mid_frame_cpu_rb_[slot].load(std::memory_order_acquire))
            ? slot_mid_rb_max_cs_[slot]
            : UINT32_MAX;
    auto is_priority_entry = [&](uint32_t idx) -> bool {
        if (idx >= ssbo_entries_.size()) return false;
        const auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0 || e.cpu_no_access || e.UsesLargeShadow()) return false;
        if (e.size <= 65536u && e.last_eff_vis_cpu_visible) return true;
        // When a mid-frame CPU-visible readback cut is active, also drain all small (<= 16 KiB)
        // compute-written SSBOs whose last GPU write already completed before the mid-frame event cut.
        if (mid_max_cs != UINT32_MAX && e.size <= 16384u && !e.xfb_only &&
            e.last_gpu_write_cs_idx != UINT32_MAX && e.last_gpu_write_cs_idx <= mid_max_cs) {
            return true;
        }
        return false;
    };
    auto resolve_deferred_rb = [&](uint32_t idx, size_t cur_off, uint32_t cur_nw,
                                   size_t* out_off, uint32_t* out_nw) {
        *out_off = cur_off;
        *out_nw = cur_nw;
        if (deferred_gw_growths_.empty()) return;
        for (const auto& dg : deferred_gw_growths_) {
            if (dg.entry_idx == idx) {
                *out_off = dg.old_off;
                if (dg.old_words < cur_nw) *out_nw = dg.old_words;
                return;
            }
        }
    };
    uint64_t total_words = 0;
    uint64_t dirty_chunk_words = 0;
    uint64_t checked_blocks = 0;
    uint64_t skipped_blocks = 0;
    rb_chunks_.clear();
    constexpr uint32_t kRbChunkWords = 8192u; // 32 KiB chunks aligned to 64B shadow_flags lines
    for (uint32_t rpos = 0; rpos < static_cast<uint32_t>(n_rb); ++rpos) {
        const uint32_t idx = rb_list[rpos];
        if (idx >= ssbo_entries_.size()) continue;
        if (priority_only && !is_priority_entry(idx)) continue;
        auto& e = ssbo_entries_[idx];
        if (!e.gpu_written || e.host_va[0] == 0) continue;
        // Guard copy-back against guest VA remap/unmap since submission: never overwrite newly mapped memory!
        if (map_epoch_changed && translate_va != nullptr && e.cached_cpu_va != 0ull) {
            const uint64_t now_cpu = translate_va(e.guest_va, user);
            if (now_cpu != e.cached_cpu_va) {
                continue;
            }
        }
        if (e.UsesLargeShadow()) {
            if (!e.large_shadow || e.large_shadow->pages.empty()) continue;
            const auto& pages = e.large_shadow->pages;
            const uint32_t npages = static_cast<uint32_t>(pages.size());
            bool hash_ok = false;
            uint32_t first_job = 0u;
            if (use_gpu_hash) {
                const auto& hm = ssbo_hash_meta_[slot][rpos];
                if (hm.entry_idx == idx && hm.host_off == e.host_off[0] &&
                    hm.word_count == UINT32_MAX && hm.block_count == npages &&
                    hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                    hash_ok = true;
                    first_job = hm.first_job;
                }
            }
            for (uint32_t pi = 0u; pi < npages; ++pi) {
                const auto* pg = pages[pi].get();
                if (!pg || pg->word_count == 0u) continue;
                total_words += pg->word_count;
                uint32_t job_i = UINT32_MAX;
                if (hash_ok) {
                    job_i = first_job + pi;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = pg->block_hash;
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                }
                rb_chunks_.push_back({idx, rpos, pg->page_idx << kSsboHashBlockShift, pg->word_count, job_i, e.host_off[0]});
                dirty_chunk_words += pg->word_count;
            }
            continue;
        }
        if (e.shadow_words.empty()) continue;
        const uint32_t nwords = static_cast<uint32_t>(e.shadow_words.size());
        if (e.gpu_words.size() != nwords) {
            e.gpu_words = e.shadow_words;
            e.block_hashes.clear();
        }
        if (e.shadow_flags.size() < nwords) e.shadow_flags.resize(nwords, 0u);
        size_t rb_host_off = e.host_off[0];
        uint32_t rb_nwords = nwords;
        resolve_deferred_rb(idx, e.host_off[0], nwords, &rb_host_off, &rb_nwords);
        total_words += rb_nwords;
        if (use_gpu_hash) {
            const auto& hm = ssbo_hash_meta_[slot][rpos];
            if (hm.entry_idx == idx && hm.host_off == rb_host_off &&
                hm.word_count == rb_nwords && hm.block_count > 0u &&
                hm.first_job + hm.block_count <= ssbo_hash_job_count_[slot]) {
                if (e.block_hashes.size() != hm.block_count) {
                    e.block_hashes.assign(hm.block_count, SsboBlockDigest{});
                }
                for (uint32_t b = 0u; b < hm.block_count; ++b) {
                    const uint32_t job_i = hm.first_job + b;
                    const uint32_t* gh = hash_digests + static_cast<size_t>(job_i) * 4u;
                    ++checked_blocks;
                    const auto& bh = e.block_hashes[b];
                    if (bh.valid && bh.h[0] == gh[0] && bh.h[1] == gh[1] &&
                        bh.h[2] == gh[2] && bh.h[3] == gh[3]) {
                        ++skipped_blocks;
                        continue;
                    }
                    const uint32_t off = b << kSsboHashBlockShift;
                    const uint32_t cnt = (rb_nwords - off < kSsboHashBlockWords) ? (rb_nwords - off) : kSsboHashBlockWords;
                    rb_chunks_.push_back({idx, rpos, off, cnt, job_i, rb_host_off});
                    dirty_chunk_words += cnt;
                }
                continue;
            }
        }
        if (!e.block_hashes.empty()) e.block_hashes.clear();
        for (uint32_t off = 0; off < rb_nwords; off += kRbChunkWords) {
            const uint32_t cnt = (rb_nwords - off < kRbChunkWords) ? (rb_nwords - off) : kRbChunkWords;
            rb_chunks_.push_back({idx, rpos, off, cnt, UINT32_MAX, rb_host_off});
            dirty_chunk_words += cnt;
        }
    }
    last_rb_hash_checked_blocks_ = checked_blocks;
    last_rb_hash_skipped_blocks_ = skipped_blocks;
    const bool trace_rb = sync_trace::Active();
    const bool track_rb_stats = prof_log || trace_rb;
    std::vector<uint8_t> prof_dirty_flags;
    if (track_rb_stats) prof_dirty_flags.assign(n_rb, 0u);
    std::atomic<uint32_t> prof_dirty_w{0};

    const uint32_t cur_frame = static_cast<uint32_t>(gpu_submit_seq_ + 1ull);
    const uint64_t tlb_ep_rb = cur_tlb_epoch_;
    auto process_chunk = [&](const RbChunk& ch, uint32_t wid, bool use_ts) {
        auto& e = ssbo_entries_[ch.entry_idx];
        const uint32_t* host_w = reinterpret_cast<const uint32_t*>(pool_base + ch.host_off) + ch.word_off;
        uint32_t* gpu_w = nullptr;
        uint32_t* shad_w = nullptr;
        uint8_t* flags_w = nullptr;
        LargeSsboPageShadow* lpg = nullptr;
        if (e.UsesLargeShadow()) {
            lpg = e.large_shadow ? e.large_shadow->FindPage(ch.word_off >> kSsboHashBlockShift) : nullptr;
            if (!lpg || ch.word_cnt > lpg->word_count) return;
            gpu_w = lpg->gpu_words;
            shad_w = lpg->shadow_words;
            flags_w = lpg->shadow_flags;
        } else {
            gpu_w = e.gpu_words.data() + ch.word_off;
            shad_w = e.shadow_words.data() + ch.word_off;
            flags_w = e.shadow_flags.data() + ch.word_off;
        }
        const uint64_t chunk_base_gva = e.guest_va + static_cast<uint64_t>(ch.word_off) * 4ull;
        // Recognize both single-buffered (period 1) and N-buffered (double/triple/quad-slot)
        // recurring GPU->CPU readback rings so coarse 16 KiB page false-sharing with adjacent
        // buffers does not drop active readbacks, while keeping one-shot / transient buffers
        // (prev == 0 or period > 4) under full post-slot CPU ABA overwrite protection.
        const bool recurring_gw =
            (e.prev_rb_enqueued_frame > 0u &&
             e.last_rb_enqueued_frame > e.prev_rb_enqueued_frame &&
             (e.last_rb_enqueued_frame - e.prev_rb_enqueued_frame) <= 4u);
        const bool active_this_frame = (e.last_used_frame >= cur_frame) || recurring_gw;
        const bool gpu_active_this_frame = (e.last_gpu_write_frame >= cur_frame) || recurring_gw;
        const bool is_dma_copy_rb =
            (e.last_dma_copy_rb_frame != 0u && e.last_dma_copy_rb_frame + 1u >= cur_frame);
        uint64_t span_gva = 0;
        uint64_t span_end = 0;
        uint64_t span_cpu = 0;
        if (tlb_ep_rb != 0ull && e.cached_tlb_epoch == tlb_ep_rb &&
            e.cached_cpu_va >= 0x100000ull && e.cached_cpu_va < 0x4000000000ull &&
            e.cached_contig >= 4ull) {
            span_gva = e.guest_va;
            span_end = e.guest_va + e.cached_contig;
            span_cpu = e.cached_cpu_va;
        }
        uint32_t dirty_w_local = 0;
        uint32_t chunk_gpu_min_w = UINT32_MAX;
        uint32_t chunk_gpu_max_w = 0u;
        uint64_t marked_page = UINT64_MAX;
        auto ensure_span = [&](uint64_t gva, uint32_t len) {
            if (gva >= span_gva && gva + len <= span_end) return;
            if (use_ts) {
                uint64_t contig = 0;
                const uint64_t c = translate_span_ts(gva, &contig, wid, user);
                if (c >= 0x100000ull && c < 0x4000000000ull && contig >= 4ull) {
                    span_gva = gva;
                    span_end = gva + contig;
                    span_cpu = c;
                } else {
                    span_gva = gva;
                    span_end = (gva & ~0xFFFull) + 0x1000ull;
                    span_cpu = 0ull;
                }
            } else {
                const uint64_t pg_gva = gva & ~0xFFFull;
                const uint64_t c = translate_va(pg_gva, user);
                span_gva = pg_gva;
                span_end = pg_gva + 0x1000ull;
                span_cpu = (c >= 0x100000ull && c < 0x4000000000ull) ? (c & ~0xFFFull) : 0ull;
            }
        };
        auto process_word = [&](uint32_t lw) {
            if (lw < chunk_gpu_min_w) chunk_gpu_min_w = lw;
            if (lw + 1u > chunk_gpu_max_w) chunk_gpu_max_w = lw + 1u;
            const uint32_t val = host_w[lw];
            const bool force_dma = (flags_w[lw] & kSsboWordForceDmaReadback) != 0u;
            flags_w[lw] |= kSsboWordGpuWrote;
            gpu_w[lw] = val;
            const bool cpu_wrote = (flags_w[lw] & kSsboWordCpuWrote) != 0u;
            const bool cpu_zero = (flags_w[lw] & kSsboWordCpuZeroReset) != 0u;
            flags_w[lw] &= static_cast<uint8_t>(
                ~(kSsboWordCpuWrote | kSsboWordCpuZeroReset | kSsboWordForceDmaReadback));
            if (force_dma || (!cpu_wrote && (!cpu_zero || active_this_frame))) {
                const uint64_t gva = chunk_base_gva + static_cast<uint64_t>(lw) * 4ull;
                ensure_span(gva, 4u);
                if (span_cpu != 0ull) {
                    const uint64_t address = span_cpu + (gva - span_gva);
                    if (force_dma || is_dma_copy_rb) {
                        ++dirty_w_local;
                        shad_w[lw] = val;
                        std::memcpy(fastmem_mut + address, &val, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        if (page != marked_page) {
                            cpu::MarkGuestGpuReadbackPages(written, address, 4);
                            marked_page = page;
                        }
                    } else if (concurrent_guest && (address & 3ull) == 0ull) {
                        // Never overwrite a Guest CPU Frame F/F+1 write (including 0-resets or transient
                        // buffer reuse such as 1.0f -> GPU 0.0f -> CPU 1.0f) on a page dirtied after
                        // prev_s when the GPU is no longer writing this entry in Frame F; keep
                        // gpu_active_this_frame buffers draining normally so every-frame GPU readbacks
                        // (e.g. luminance/exposure) never lose updates.
                        uint32_t expected = shad_w[lw];
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        const bool cpu_dirty_new =
                            (!gpu_active_this_frame && is_page_cpu_dirty_post_prev(page));
                        if (!cpu_dirty_new &&
                            __atomic_compare_exchange_n(reinterpret_cast<uint32_t*>(fastmem_mut + address),
                                                        &expected, val, false,
                                                        __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (expected == val) {
                            // Mid-frame inline marker drain already wrote `val` into guest RAM; keep shadow synced.
                            shad_w[lw] = val;
                        }
                    } else {
                        uint32_t cur_guest = 0;
                        std::memcpy(&cur_guest, fastmem_mut + address, 4);
                        const uint64_t page = address >> cpu::kDirtyPageShift;
                        const bool cpu_dirty_new =
                            (!gpu_active_this_frame && is_page_cpu_dirty_post_prev(page));
                        if (!cpu_dirty_new && cur_guest == shad_w[lw]) {
                            ++dirty_w_local;
                            shad_w[lw] = val;
                            std::memcpy(fastmem_mut + address, &val, 4);
                            if (page != marked_page) {
                                cpu::MarkGuestGpuReadbackPages(written, address, 4);
                                marked_page = page;
                            }
                        } else if (cur_guest == val) {
                            shad_w[lw] = val;
                        }
                    }
                }
            }
        };
        // Diff post-GPU ssbo_pool_ against exact pre-GPU state (gpu_words): only words actually modified
        // by this completed frame's GPU work are candidates for readback, and Guest CPU non-zero writes
        // or freed/reused VA regions are never clobbered.
        uint32_t wi = 0;
#ifdef __AVX2__
        auto process_vec8 = [&](uint32_t base, __m256i hv, unsigned diff_mask) {
            if (diff_mask == 0xFFu) {
                if (base < chunk_gpu_min_w) chunk_gpu_min_w = base;
                if (base + 8u > chunk_gpu_max_w) chunk_gpu_max_w = base + 8u;
                uint64_t f8 = 0;
                std::memcpy(&f8, flags_w + base, 8);
                const bool all_force = ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull);
                const bool any_force = ((f8 & 0x0808080808080808ull) != 0ull);
                if (all_force || (!any_force && (f8 & 0x0606060606060606ull) == 0ull)) {
                    const bool force_vec = all_force || is_dma_copy_rb;
                    const uint64_t gva0 = chunk_base_gva + static_cast<uint64_t>(base) * 4ull;
                    ensure_span(gva0, 32u);
                    if (span_cpu != 0ull && gva0 >= span_gva && gva0 + 32ull <= span_end) {
                        const uint64_t addr0 = span_cpu + (gva0 - span_gva);
                        const uint64_t p0_chk = addr0 >> cpu::kDirtyPageShift;
                        const uint64_t p1_chk = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                        const bool page_cpu_dirty = !force_vec && !gpu_active_this_frame &&
                            (is_page_cpu_dirty_post_prev(p0_chk) ||
                             (p1_chk != p0_chk && is_page_cpu_dirty_post_prev(p1_chk)));
                        if (page_cpu_dirty) {
                            // Fall through to scalar process_word so cpu_dirty_new guards 0-resets!
                        } else if (!concurrent_guest || force_vec) {
                            bool ok_write = force_vec;
                            if (!ok_write) {
                                const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                                const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                                const unsigned eq = static_cast<unsigned>(
                                    _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                                ok_write = (eq == 0xFFu);
                            }
                            if (ok_write) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(shad_w + base), hv);
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(fastmem_mut + addr0), hv);
                                f8 = (f8 & ~0x0E0E0E0E0E0E0E0Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                dirty_w_local += 8u;
                                const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                if (p0 != marked_page || p1 != marked_page) {
                                    cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                    marked_page = p1;
                                }
                                return;
                            }
                        } else if ((addr0 & 7ull) == 0ull) {
                            // AVX2 pre-filter + 4x 64-bit CAS avoids scalar 32-bit LOCK traffic
                            // while remaining 100% race-safe against concurrent Guest CPU writes.
                            const __m256i gv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(fastmem_mut + addr0));
                            const __m256i sv = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(shad_w + base));
                            const unsigned eq = static_cast<unsigned>(
                                _mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(gv, sv))));
                            if (eq == 0u) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x0E0E0E0E0E0E0E0Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                return;
                            }
                            if (eq == 0xFFu) {
                                _mm256_storeu_si256(reinterpret_cast<__m256i*>(gpu_w + base), hv);
                                f8 = (f8 & ~0x0E0E0E0E0E0E0E0Eull) | 0x0101010101010101ull;
                                std::memcpy(flags_w + base, &f8, 8);
                                uint64_t hq[4], sq[4];
                                std::memcpy(hq, host_w + base, 32u);
                                std::memcpy(sq, shad_w + base, 32u);
                                auto* dst64 = reinterpret_cast<uint64_t*>(fastmem_mut + addr0);
                                uint32_t ok_words = 0u;
                                for (uint32_t qi = 0u; qi < 4u; ++qi) {
                                    uint64_t exp64 = sq[qi];
                                    if (__atomic_compare_exchange_n(dst64 + qi, &exp64, hq[qi], false,
                                                                    __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                        std::memcpy(shad_w + base + qi * 2u, &hq[qi], 8u);
                                        ok_words += 2u;
                                    } else {
                                        // Partial 64-bit contention: fall back to 32-bit CAS for these 2 words.
                                        auto* dst32 = reinterpret_cast<uint32_t*>(dst64 + qi);
                                        for (uint32_t sub = 0u; sub < 2u; ++sub) {
                                            const uint32_t lw = base + qi * 2u + sub;
                                            uint32_t exp32 = shad_w[lw];
                                            if (__atomic_compare_exchange_n(dst32 + sub, &exp32, host_w[lw], false,
                                                                            __ATOMIC_RELEASE, __ATOMIC_RELAXED)) {
                                                shad_w[lw] = host_w[lw];
                                                ++ok_words;
                                            }
                                        }
                                    }
                                }
                                if (ok_words > 0u) {
                                    dirty_w_local += ok_words;
                                    const uint64_t p0 = addr0 >> cpu::kDirtyPageShift;
                                    const uint64_t p1 = (addr0 + 31ull) >> cpu::kDirtyPageShift;
                                    if (p0 != marked_page || p1 != marked_page) {
                                        cpu::MarkGuestGpuReadbackPages(written, addr0, 32u);
                                        marked_page = p1;
                                    }
                                }
                                return;
                            }
                        }
                    }
                }
            }
            for (unsigned m = diff_mask; m; m &= m - 1u) {
                process_word(base + static_cast<uint32_t>(__builtin_ctz(m)));
            }
        };
        auto flags8_force_mask = [](uint64_t f8) -> unsigned {
            if ((f8 & 0x0808080808080808ull) == 0ull) return 0u;
            if ((f8 & 0x0808080808080808ull) == 0x0808080808080808ull) return 0xFFu;
            unsigned m = 0u;
            for (unsigned b = 0; b < 8u; ++b) {
                if (((f8 >> (b * 8u)) & kSsboWordForceDmaReadback) != 0u) m |= (1u << b);
            }
            return m;
        };
        for (; ch.word_cnt - wi >= 16u; wi += 16u) {
            if (wi + 64u < ch.word_cnt) {
                _mm_prefetch(reinterpret_cast<const char*>(host_w + wi + 64u), _MM_HINT_T0);
                _mm_prefetch(reinterpret_cast<const char*>(gpu_w + wi + 64u), _MM_HINT_T0);
            }
            uint64_t f0 = 0, f1 = 0;
            std::memcpy(&f0, flags_w + wi, 8);
            std::memcpy(&f1, flags_w + wi + 8u, 8);
            const bool any_force = (((f0 | f1) & 0x0808080808080808ull) != 0ull);
            const __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi));
            const __m256i b0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi));
            const __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(host_w + wi + 8u));
            const __m256i b1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(gpu_w + wi + 8u));
            const __m256i x01 = _mm256_or_si256(_mm256_xor_si256(a0, b0), _mm256_xor_si256(a1, b1));
            if (!any_force && _mm256_testz_si256(x01, x01)) continue;
            const unsigned d0 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a0, b0))))) |
                                (any_force ? flags8_force_mask(f0) : 0u);
            const unsigned d1 = (255u ^ static_cast<unsigned>(_mm256_movemask_ps(_mm256_castsi256_ps(_mm256_cmpeq_epi32(a1, b1))))) |
                                (any_force ? flags8_force_mask(f1) : 0u);
            if (d0 != 0u) process_vec8(wi, a0, d0);
            if (d1 != 0u) process_vec8(wi + 8u, a1, d1);
        }
#endif
        for (; wi < ch.word_cnt; ++wi) {
            if (host_w[wi] != gpu_w[wi] || (flags_w[wi] & kSsboWordForceDmaReadback) != 0u) {
                process_word(wi);
            }
        }
        if (ch.hash_job_idx != UINT32_MAX && hash_digests != nullptr) {
            const uint32_t* gh = hash_digests + static_cast<size_t>(ch.hash_job_idx) * 4u;
            if (lpg != nullptr) {
                lpg->block_hash.h[0] = gh[0];
                lpg->block_hash.h[1] = gh[1];
                lpg->block_hash.h[2] = gh[2];
                lpg->block_hash.h[3] = gh[3];
                lpg->block_hash.valid = true;
            } else {
                const uint32_t blk = ch.word_off >> kSsboHashBlockShift;
                if (blk < e.block_hashes.size()) {
                    auto& bh = e.block_hashes[blk];
                    bh.h[0] = gh[0];
                    bh.h[1] = gh[1];
                    bh.h[2] = gh[2];
                    bh.h[3] = gh[3];
                    bh.valid = true;
                }
            }
        }
        if (chunk_gpu_min_w < chunk_gpu_max_w) {
            const uint32_t min_b = (ch.word_off + chunk_gpu_min_w) * 4u;
            const uint32_t max_b = (ch.word_off + chunk_gpu_max_w) * 4u;
            uint32_t cur_min = __atomic_load_n(&e.gpu_dirty_min_off, __ATOMIC_RELAXED);
            while (min_b < cur_min &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_min_off, &cur_min, min_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
            uint32_t cur_max = __atomic_load_n(&e.gpu_dirty_max_off, __ATOMIC_RELAXED);
            while (max_b > cur_max &&
                   !__atomic_compare_exchange_n(&e.gpu_dirty_max_off, &cur_max, max_b, false,
                                                __ATOMIC_RELAXED, __ATOMIC_RELAXED)) {}
        }
        if (track_rb_stats && dirty_w_local > 0u) {
            __atomic_store_n(&prof_dirty_flags[ch.rb_pos], 1u, __ATOMIC_RELAXED);
            prof_dirty_w.fetch_add(dirty_w_local, std::memory_order_relaxed);
        }
    };

    const uint32_t n_chunks = static_cast<uint32_t>(rb_chunks_.size());
    if (allow_parallel && dirty_chunk_words >= 4096ull && n_chunks >= 2u && translate_span_ts != nullptr) {
        struct RbCtx {
            const RbChunk* chunks;
            uint32_t count;
            uint32_t batch;
            std::atomic<uint32_t> next{0};
            decltype(&process_chunk) fn;
        } rctx{rb_chunks_.data(), n_chunks, (n_chunks >= 64u) ? 16u : 1u, {0}, &process_chunk};
        RunParallelFor(
            16u,
            [](uint32_t /*begin*/, uint32_t /*end*/, uint32_t wid, void* u) {
                auto* c = static_cast<RbCtx*>(u);
                const uint32_t w = wid & 3u;
                const uint32_t bsz = c->batch;
                for (;;) {
                    const uint32_t c0 = c->next.fetch_add(bsz, std::memory_order_relaxed);
                    if (c0 >= c->count) break;
                    const uint32_t c1 = (c0 + bsz < c->count) ? (c0 + bsz) : c->count;
                    for (uint32_t ci = c0; ci < c1; ++ci) {
                        (*c->fn)(c->chunks[ci], w, true);
                    }
                }
            },
            &rctx);
    } else {
        for (const auto& ch : rb_chunks_) {
            process_chunk(ch, 0u, false);
        }
    }
    uint32_t dirty_e = 0u;
    if (track_rb_stats) {
        for (uint8_t f : prof_dirty_flags) dirty_e += f;
    }
    if (prof_log) {
        const double rb_ms = static_cast<double>(platform::NowNs() - trb0) / 1e6;
        platform::Log("PROF_LIVE_SLOT: fence=%.2f ms rb=%.2f ms (n=%zu kb=%llu dirty_e=%u dirty_w=%u hash_skip=%llu/%llu) gw_ranges=%zu bloom_all=%d",
                      fence_ms, rb_ms, n_rb,
                      static_cast<unsigned long long>((total_words * 4ull) >> 10),
                      dirty_e,
                      prof_dirty_w.load(std::memory_order_relaxed),
                      static_cast<unsigned long long>(skipped_blocks),
                      static_cast<unsigned long long>(checked_blocks),
                      gpu_written_ranges_.size(), gpu_written_bloom_all_ ? 1 : 0);
    }
    if (trace_rb) {
        sync_trace::Record(
            sync_trace::Kind::ReadbackPublished, gpu_submit_seq_, 0ull, static_cast<uint32_t>(n_rb),
            static_cast<uint32_t>(slot_gen_[slot]), slot,
            sync_trace::PackSpScope(0u, static_cast<uint8_t>(concurrent_guest ? 1u : 0u), 0u, 0u),
            static_cast<uint32_t>((total_words * 4ull) >> 10),
            prof_dirty_w.load(std::memory_order_relaxed),
            dirty_e,
            static_cast<uint32_t>((skipped_blocks & 0xFFFFu) | ((checked_blocks & 0xFFFFu) << 16)));
    }
    auto check_feedback_osc = [&](uint32_t idx, PersistentSsboEntry& pe) {
        if (!passive_overlap_active_) return;
        if (pe.feedback_osc_locked || pe.UsesLargeShadow() || pe.size > 16384u || pe.host_va[0] == 0) return;
        const uint32_t df = pe.last_rb_enqueued_frame - pe.prev_rb_enqueued_frame;
        if (pe.last_rb_enqueued_frame == 0u || df == 0u || df > 4u) return;
        size_t osc_off = pe.host_off[0];
        uint32_t osc_nw = pe.size / 4u;
        resolve_deferred_rb(idx, pe.host_off[0], osc_nw, &osc_off, &osc_nw);
        const uint32_t osc_bytes = osc_nw * 4u;
        const uint32_t g_min = __atomic_load_n(&pe.gpu_dirty_min_off, __ATOMIC_RELAXED);
        const uint32_t g_max = __atomic_load_n(&pe.gpu_dirty_max_off, __ATOMIC_RELAXED);
        if (g_min >= g_max || g_max > osc_bytes) return;
        const uint32_t w0 = g_min >> 2;
        const uint32_t w1 = std::min<uint32_t>(g_max >> 2, w0 + 4u);
        const uint32_t* hw = reinterpret_cast<const uint32_t*>(pool_base + osc_off);
        double cur_sig = 0.0;
        uint32_t n_floats = 0u;
        for (uint32_t w = w0; w < w1; ++w) {
            float fv = 0.0f;
            std::memcpy(&fv, &hw[w], 4);
            if (std::isfinite(fv)) {
                if (fv < -1e-4f) {
                    pe.osc_streak = 0u;
                    pe.prev_drain_dir = 0;
                    return;
                }
                if (fv >= 1e-4f && fv <= 1e5f) {
                    cur_sig += static_cast<double>(fv);
                    ++n_floats;
                }
            }
        }
        if (n_floats == 0u) return;
        const double delta = cur_sig - pe.prev_drain_sig;
        const double scale = std::max(pe.prev_drain_sig, cur_sig);
        if (pe.prev_drain_sig > 0.5 && cur_sig > 0.5 && std::fabs(delta) > scale * 0.20) {
            const int8_t dir = (delta > 0.0) ? 1 : -1;
            const bool ret_ok = (pe.osc_streak == 0u) ||
                                (std::fabs(cur_sig - pe.prev2_drain_sig) <= std::fabs(delta) * 0.55);
            if (pe.prev_drain_dir != 0 && dir == -pe.prev_drain_dir && ret_ok) {
                if (++pe.osc_streak >= 4u) {
                    const uint64_t wcs = pe.last_writer_cs_va;
                    if (wcs != 0ull) {
                        uint32_t total_writer_entries = 0u;
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            const auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.UsesLargeShadow() &&
                                sib.size <= 16384u && sib.last_writer_cs_va == wcs) {
                                ++total_writer_entries;
                            }
                        }
                        if (total_writer_entries > 16u) {
                            pe.osc_streak = 0u;
                            pe.prev_drain_dir = dir;
                            pe.prev2_drain_sig = pe.prev_drain_sig;
                            pe.prev_drain_sig = cur_sig;
                            return;
                        }
                    }
                    pe.feedback_osc_locked = true;
                    uint32_t siblings = 0u;
                    if (wcs != 0ull) {
                        if (!IsFeedbackOscCsVa(wcs, pe.size) && feedback_osc_cs_cnt_ < 16u) {
                            feedback_osc_cs_vas_[feedback_osc_cs_cnt_] = wcs;
                            feedback_osc_cs_sz_[feedback_osc_cs_cnt_] = pe.size;
                            ++feedback_osc_cs_cnt_;
                        }
                        for (const uint32_t gidx : gpu_written_ssbo_indices_) {
                            if (gidx >= ssbo_entries_.size()) continue;
                            auto& sib = ssbo_entries_[gidx];
                            if (sib.gpu_written && sib.host_va[0] != 0 && !sib.feedback_osc_locked &&
                                !sib.UsesLargeShadow() && sib.size == pe.size &&
                                sib.last_writer_cs_va == wcs) {
                                sib.feedback_osc_locked = true;
                                ++siblings;
                            }
                        }
                    }
                    platform::Log("gpu_read_watch: LOCKED period-2 feedback SSBO gva=0x%llx cs=0x%llx (+%u siblings, streak=%u sig=%.4f->%.4f)",
                                  static_cast<unsigned long long>(pe.guest_va),
                                  static_cast<unsigned long long>(wcs),
                                  siblings,
                                  static_cast<unsigned>(pe.osc_streak), pe.prev_drain_sig, cur_sig);
                }
            } else {
                pe.osc_streak = 0u;
            }
            pe.prev_drain_dir = dir;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        } else {
            pe.osc_streak = 0u;
            pe.prev_drain_dir = 0;
            pe.prev2_drain_sig = pe.prev_drain_sig;
            pe.prev_drain_sig = cur_sig;
        }
    };
    if (priority_only) {
        size_t keep_w = 0u;
        const bool compact_hash = (ssbo_hash_meta_[slot].size() == n_rb);
        const bool had_cpu_vis = pending_ssbo_has_cpu_visible_[slot];
        bool any_cpu_vis_remaining = false;
        for (size_t rpos = 0u; rpos < n_rb; ++rpos) {
            const uint32_t idx = rb_list[rpos];
            if (idx >= ssbo_entries_.size()) continue;
            if (is_priority_entry(idx)) {
                auto& pe = ssbo_entries_[idx];
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                check_feedback_osc(idx, pe);
                continue;
            }
            rb_list[keep_w] = idx;
            if (compact_hash) {
                ssbo_hash_meta_[slot][keep_w] = ssbo_hash_meta_[slot][rpos];
            }
            if (had_cpu_vis && is_cpu_visible_entry(ssbo_entries_[idx])) {
                any_cpu_vis_remaining = true;
            }
            ++keep_w;
        }
        rb_list.resize(keep_w);
        if (compact_hash) {
            ssbo_hash_meta_[slot].resize(keep_w);
        }
        pending_ssbo_has_cpu_visible_[slot] = had_cpu_vis && any_cpu_vis_remaining;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        if (keep_w == 0u) {
            ssbo_hash_meta_[slot].clear();
            ssbo_hash_job_count_[slot] = 0u;
            // Never reclaim slot GPU allocations during mid-frame priority_only drain;
            // the full-frame fence completion will safely call ReclaimCompletedSlotMemory(slot).
        }
    } else {
        for (const uint32_t idx : rb_list) {
            if (idx < ssbo_entries_.size()) {
                auto& pe = ssbo_entries_[idx];
                if (pe.gw_drain_count < 1000u) ++pe.gw_drain_count;
                check_feedback_osc(idx, pe);
            }
        }
        pending_ssbo_readback_[slot].clear();
        pending_ssbo_has_cpu_visible_[slot] = false;
        pending_ssbo_has_prev_frame_read_[slot] = false;
        ssbo_hash_meta_[slot].clear();
        ssbo_hash_job_count_[slot] = 0u;
    }
}

void ParallelRecorder::DrainCompletedSsboReadbacks(const uint8_t* fastmem_base,
                                                   uint64_t (*translate_va)(uint64_t gpu_va, void* user),
                                                   void* user,
                                                   TranslateSpanWorkerFn translate_span_ts,
                                                   bool prof_log,
                                                   double fence_ms,
                                                   uint64_t guest_now_ns) {
    DrainCompletedSsboReadbacksForSlot(cur_slot_, fastmem_base, translate_va, user,
                                       translate_span_ts, prof_log, fence_ms, guest_now_ns);
}

void ParallelRecorder::ReapRetiredSsboSlices(uint32_t cur_frame) {
    if (retired_ssbo_slices_.empty()) return;
    size_t w = 0;
    for (size_t i = 0; i < retired_ssbo_slices_.size(); ++i) {
        const auto& r = retired_ssbo_slices_[i];
        if (r.retire_frame + 4u <= cur_frame) {
            ssbo_alloc_.Free(r.off, r.size);
        } else {
            retired_ssbo_slices_[w++] = r;
        }
    }
    retired_ssbo_slices_.resize(w);
}

uint32_t ParallelRecorder::EvictColdRoSsbos(uint32_t cur_frame, size_t need_bytes, bool top_down,
                                            uint32_t min_ro_age, bool allow_gw_evict) {
    ReapRetiredSsboSlices(cur_frame);
    std::vector<uint32_t> ro_cands;
    std::vector<uint32_t> gw_cands;
    ro_cands.reserve(ro_ssbo_indices_.size());
    if (allow_gw_evict) gw_cands.reserve(gpu_written_ssbo_indices_.size());
    const size_t pool_used = ssbo_alloc_.UsedBytes();
    const size_t pool_cap = ssbo_pool_.Capacity();
    const uint32_t gw_age = (pool_used > (pool_cap * 7u) / 8u) ? 600u
                          : ((pool_used > (pool_cap * 13u) / 16u) ? 900u : 1800u);
    for (uint32_t i = 0; i < static_cast<uint32_t>(ssbo_entries_.size()); ++i) {
        const auto& e = ssbo_entries_[i];
        if (e.guest_va == 0 || e.host_va[0] == 0 || e.pool_sz == 0) continue;
        if (!e.gpu_written) {
            if (e.last_used_frame + min_ro_age < cur_frame) {
                ro_cands.push_back(i);
            }
        } else if (allow_gw_evict && e.last_used_frame + gw_age < cur_frame) {
            // Reclaim abandoned GPU-written SSBOs from unloaded areas/saves completely unreferenced.
            gw_cands.push_back(i);
        }
    }
    if (ro_cands.empty() && gw_cands.empty()) return 0u;
    auto sort_cands = [&](std::vector<uint32_t>& vec) {
        std::sort(vec.begin(), vec.end(), [&](uint32_t a, uint32_t b) {
            if (top_down) {
                const bool la = ssbo_entries_[a].pool_sz >= 32u * 1024u * 1024u;
                const bool lb = ssbo_entries_[b].pool_sz >= 32u * 1024u * 1024u;
                if (la != lb) return la;
            }
            return ssbo_entries_[a].last_used_frame < ssbo_entries_[b].last_used_frame;
        });
    };
    sort_cands(ro_cands);
    sort_cands(gw_cands);

    uint32_t evicted_ro = 0u;
    uint32_t evicted_gw = 0u;
    uint64_t freed_bytes = 0u;
    const uint64_t target_need = (need_bytes < 256u) ? 256ull : ((need_bytes + 255ull) & ~255ull);
    auto probe_fits = [&]() -> bool {
        if (freed_bytes < target_need) return false;
        uint64_t probe_off = 0;
        const bool fits = top_down ? ssbo_alloc_.AllocTop(target_need, 256u, &probe_off)
                                   : ssbo_alloc_.Alloc(target_need, 256u, &probe_off);
        if (fits) {
            ssbo_alloc_.Free(probe_off, target_need);
            return true;
        }
        return false;
    };
    auto free_entry = [&](uint32_t idx) {
        auto& e = ssbo_entries_[idx];
        const bool was_gw = e.gpu_written;
        ssbo_alloc_.Free(e.host_off[0], e.pool_sz);
        freed_bytes += e.pool_sz;
        if (e.host_va[1] != 0) {
            ssbo_alloc_.Free(e.host_off[1], e.pool_sz);
            freed_bytes += e.pool_sz;
        }
        e = {};
        free_ssbo_entry_slots_.push_back(idx);
        if (was_gw) ++evicted_gw;
        else ++evicted_ro;
    };

    // Always reclaim cold RO entries first; only evict abandoned GPU-written entries if RO eviction
    // alone cannot satisfy the allocation (prevents dropping live auto-exposure/terrain GW SSBOs).
    uint64_t dm_free_ssbo = UINT64_MAX;
    const bool dm_tight = platform::GetCachedDmStats(&dm_free_ssbo, nullptr) && dm_free_ssbo < (2048ull << 20);
    const uint64_t ro_keep_floor = dm_tight ? (pool_cap / 4u) : ((pool_cap * 3u) / 4u);
    const uint64_t ro_batch_target =
        std::min<uint64_t>(pool_cap / 4u, std::max<uint64_t>(target_need, 32ull * 1024ull * 1024ull));
    if (!probe_fits() || (freed_bytes < ro_batch_target && ssbo_alloc_.UsedBytes() > ro_keep_floor)) {
        for (const uint32_t idx : ro_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            free_entry(idx);
            if (probe_fits() && (freed_bytes >= ro_batch_target || ssbo_alloc_.UsedBytes() <= ro_keep_floor)) break;
        }
    }
    if (!probe_fits() && !gw_cands.empty()) {
        for (const uint32_t idx : gw_cands) {
            if (ssbo_entries_[idx].guest_va == 0) continue;
            if (ssbo_entries_[idx].last_used_frame + gw_age >= cur_frame) continue;
            free_entry(idx);
            if (probe_fits()) break;
        }
    }

    const uint32_t evicted = evicted_ro + evicted_gw;
    if (evicted > 0u) {
        if (evicted_ro > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < ro_ssbo_indices_.size(); ++i) {
                    const uint32_t ri = ro_ssbo_indices_[i];
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
                        !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].in_active_ro) {
                        ro_ssbo_indices_[w++] = ri;
                    }
                }
                ro_ssbo_indices_.resize(w);
            }
            {
                size_t w = 0;
                for (size_t i = 0; i < large_ro_ssbo_indices_.size(); ++i) {
                    const uint32_t ri = large_ro_ssbo_indices_[i];
                    if (ri < ssbo_entries_.size() && ssbo_entries_[ri].guest_va != 0 &&
                        !ssbo_entries_[ri].gpu_written && ssbo_entries_[ri].size >= 4u * 1024u * 1024u) {
                        large_ro_ssbo_indices_[w++] = ri;
                    }
                }
                large_ro_ssbo_indices_.resize(w);
            }
        }
        if (evicted_gw > 0u) {
            {
                size_t w = 0;
                for (size_t i = 0; i < gpu_written_ssbo_indices_.size(); ++i) {
                    const uint32_t gi = gpu_written_ssbo_indices_[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        gpu_written_ssbo_indices_[w++] = gi;
                    }
                }
                gpu_written_ssbo_indices_.resize(w);
            }
            for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
                auto& rb = pending_ssbo_readback_[f];
                size_t w = 0;
                for (size_t i = 0; i < rb.size(); ++i) {
                    const uint32_t gi = rb[i];
                    if (gi < ssbo_entries_.size() && ssbo_entries_[gi].guest_va != 0 &&
                        ssbo_entries_[gi].gpu_written) {
                        rb[w++] = gi;
                    }
                }
                rb.resize(w);
                ssbo_hash_meta_[f].clear();
                ssbo_hash_job_count_[f] = 0u;
            }
            {
                size_t w = 0;
                for (size_t i = 0; i < pending_cpu_ssbo_patches_.size(); ++i) {
                    const uint32_t ei = pending_cpu_ssbo_patches_[i].entry_idx;
                    if (ei < ssbo_entries_.size() && ssbo_entries_[ei].guest_va != 0 &&
                        ssbo_entries_[ei].gpu_written) {
                        pending_cpu_ssbo_patches_[w++] = pending_cpu_ssbo_patches_[i];
                    }
                }
                pending_cpu_ssbo_patches_.resize(w);
            }
            if (!deferred_gw_growths_.empty()) {
                deferred_gw_growths_.erase(
                    std::remove_if(deferred_gw_growths_.begin(), deferred_gw_growths_.end(),
                                   [this](const DeferredGwGrowth& g) {
                                       return g.entry_idx >= ssbo_entries_.size() ||
                                              ssbo_entries_[g.entry_idx].guest_va == 0ull ||
                                              !ssbo_entries_[g.entry_idx].gpu_written;
                                   }),
                    deferred_gw_growths_.end());
            }
            MarkGpuWrittenDirty();
        }
        RebuildSsboHash();
        if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
        if (evicted_ro > 0u) {
            if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
        }
        if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
        if (evicted_gw > 0u || freed_bytes >= 512ull * 1024ull) {
            platform::Log("ssbo_pool: LRU evicted %u RO + %u GW cold entries (freed %.1f MiB, used=%.1f/%.1f MiB)",
                          evicted_ro, evicted_gw, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_alloc_.UsedBytes()) / (1024.0 * 1024.0),
                          static_cast<double>(ssbo_pool_.Capacity()) / (1024.0 * 1024.0));
        }
    }
    return evicted;
}

bool ParallelRecorder::AllocSsboSlice(uint32_t alloc_sz, uint32_t cur_frame, void** out_cpu,
                                      uint64_t* out_hva, size_t* out_off, uint32_t* out_pool_sz,
                                      bool top_down) {
    if (ssbo_pool_.MappedBase() == nullptr || ssbo_pool_.Capacity() == 0) return false;
    const uint32_t psz = ((alloc_sz < 256u ? 256u : alloc_sz) + 255u) & ~255u;
    uint64_t off = 0;
    auto try_alloc = [&](uint64_t* o) -> bool {
        return top_down ? ssbo_alloc_.AllocTop(psz, 256u, o) : ssbo_alloc_.Alloc(psz, 256u, o);
    };
    if (!try_alloc(&off)) {
        ReapRetiredSsboSlices(cur_frame);
        if (!try_alloc(&off)) {
            EvictColdRoSsbos(cur_frame, psz, top_down);
            if (!try_alloc(&off)) {
                return false;
            }
        }
    }
    if (!ssbo_pool_.EnsureRangeCommitted(static_cast<size_t>(off), psz)) {
        ssbo_alloc_.Free(off, psz);
        return false;
    }
    if (out_cpu) *out_cpu = ssbo_pool_.MappedBase() + off;
    if (out_hva) *out_hva = ssbo_pool_.GpuBase() + off;
    if (out_off) *out_off = static_cast<size_t>(off);
    if (out_pool_sz) *out_pool_sz = psz;
    return true;
}

uint32_t ParallelRecorder::AllocSsboEntrySlot(PersistentSsboEntry&& ne) {
    ++storage_timing_.allocated;
    if (!free_ssbo_entry_slots_.empty()) {
        const uint32_t idx = free_ssbo_entry_slots_.back();
        free_ssbo_entry_slots_.pop_back();
        ssbo_entries_[idx] = std::move(ne);
        return idx;
    }
    const uint32_t idx = static_cast<uint32_t>(ssbo_entries_.size());
    ssbo_entries_.push_back(std::move(ne));
    return idx;
}

void ParallelRecorder::ResetSsboPoolSafe(const uint8_t* fastmem_base,
                                         uint64_t (*translate_va)(uint64_t, void*), void* user) {
    if (!ctx_ || !ctx_->device) return;
    FlushPendingPresents();
    ctx_->LockQueue();
    ctx_->WaitDevice();
    ctx_->UnlockQueue();
    // Drain completed GPU->CPU readbacks from BOTH in-flight slots in chronological order BEFORE
    // wiping ssbo_pool_, and clear pending_ssbo_readback_ so pre-reset indices never alias.
    const uint32_t prev_slot = (cur_slot_ ^ 1u) & 1u;
    const uint32_t active_slot = cur_slot_ & 1u;
    DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    DrainCompletedSsboReadbacksForSlot(active_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
    }
    ClearStagedSsboDeltas();
    ResetGwWrittenTracking();
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    ssbo_pool_.Reset();
    ssbo_alloc_.Reset();
    retired_ssbo_slices_.clear();
    free_ssbo_entry_slots_.clear();
    ssbo_relocs_.clear();
    ssbo_entries_.clear();
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();
    gpu_written_ranges_.clear();
    gpu_written_disjoint_.clear();
    gpu_written_overlap_ranges_.clear();
    gpu_written_has_overlaps_ = false;
    pending_cpu_ssbo_patches_.clear();
    ssbo_hash_.assign(kSsboCacheBuckets, -1);
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
}

void ParallelRecorder::PurgeSsboPoolForSceneTransition(const uint8_t* fastmem_base,
                                                       uint64_t (*translate_va)(uint64_t, void*), void* user) {
    if (!ctx_ || !ctx_->device) return;
    FlushPendingPresents();
    ctx_->LockQueue();
    ctx_->WaitDevice();
    ctx_->UnlockQueue();
    const uint32_t prev_slot = (cur_slot_ ^ 1u) & 1u;
    const uint32_t active_slot = cur_slot_ & 1u;
    DrainCompletedSsboReadbacksForSlot(prev_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    DrainCompletedSsboReadbacksForSlot(active_slot, fastmem_base, translate_va, user,
                                       nullptr, false, 0.0, 0ull, /*drain_ssbos=*/true, /*concurrent_guest=*/true);
    for (uint32_t f = 0u; f < kFramesInFlight; ++f) {
        pending_ssbo_readback_[f].clear();
        ssbo_hash_meta_[f].clear();
        ssbo_hash_job_count_[f] = 0u;
    }
    ClearStagedSsboDeltas();
    ResetGwWrittenTracking();
    active_xfb_ranges_.clear();
    any_xfb_ssbo_ = false;
    deferred_prev_drain_slot_ = UINT32_MAX;
    deferred_prev_drain_cb_ = nullptr;
    deferred_prev_drain_user_ = nullptr;
    defer_patch_shadow_commit_ = false;
    pending_cpu_ssbo_patches_.clear();
    ssbo_relocs_.clear();
    for (const auto& r : retired_ssbo_slices_) {
        ssbo_alloc_.Free(r.off, r.size);
    }
    retired_ssbo_slices_.clear();

    uint32_t freed_ro = 0u;
    uint32_t freed_gw = 0u;
    uint32_t kept_gw = 0u;
    uint64_t freed_bytes = 0ull;
    uint64_t kept_bytes = 0ull;
    free_ssbo_entry_slots_.clear();
    ro_ssbo_indices_.clear();
    large_ro_ssbo_indices_.clear();
    gpu_written_ssbo_indices_.clear();

    for (uint32_t idx = 0u; idx < static_cast<uint32_t>(ssbo_entries_.size()); ++idx) {
        auto& e = ssbo_entries_[idx];
        if (e.guest_va == 0 || e.host_va[0] == 0) {
            e = {};
            free_ssbo_entry_slots_.push_back(idx);
            continue;
        }
        bool keep = false;
        if (e.gpu_written && translate_va != nullptr) {
            // Preserve GPU-written SSBOs whose guest VA is still mapped across the scene transition
            // (e.g., persistent GPU-generated terrain/mesh/LUT buffers whose GPU-only pages have no
            // CPU shadow copy); free unmapped old-map GW SSBOs and 100% of RO SSBOs.
            const uint64_t cva = translate_va(e.guest_va, user);
            if (cva >= 0x100000ull && cva < 0x4000000000ull) {
                keep = true;
            }
        }
        if (keep) {
            gpu_written_ssbo_indices_.push_back(idx);
            ++kept_gw;
            kept_bytes += e.pool_sz;
            if (e.host_va[1] != 0) kept_bytes += e.pool_sz;
        } else {
            const bool was_gw = e.gpu_written;
            if (e.pool_sz > 0u) {
                ssbo_alloc_.Free(e.host_off[0], e.pool_sz);
                freed_bytes += e.pool_sz;
                if (e.host_va[1] != 0) {
                    ssbo_alloc_.Free(e.host_off[1], e.pool_sz);
                    freed_bytes += e.pool_sz;
                }
            }
            e = {};
            free_ssbo_entry_slots_.push_back(idx);
            if (was_gw) ++freed_gw;
            else ++freed_ro;
        }
    }
    if (kept_gw == 0u) {
        ssbo_pool_.Reset();
        ssbo_alloc_.Reset();
        free_ssbo_entry_slots_.clear();
        ssbo_entries_.clear();
        gpu_written_ranges_.clear();
        gpu_written_disjoint_.clear();
        gpu_written_overlap_ranges_.clear();
        gpu_written_has_overlaps_ = false;
        ssbo_hash_.assign(kSsboCacheBuckets, -1);
    } else {
        RebuildSsboHash();
        auto can_reclaim_ssbo = [](size_t off, size_t sz, void* u) -> bool {
            return static_cast<const FreeListAllocator*>(u)->IsRangeCompletelyFree(off, sz);
        };
        (void)ssbo_pool_.TrimIdleChunks(UINT64_MAX, 0ull, 0u, can_reclaim_ssbo, &ssbo_alloc_);
    }
    MarkGpuWrittenDirty();
    if (++ssbo_pool_epoch_ == 0u) ssbo_pool_epoch_ = 1u;
    if (++ssbo_ro_evict_epoch_ == 0u) ssbo_ro_evict_epoch_ = 1u;
    if (++desc_cache_epoch_ == 0u) desc_cache_epoch_ = 1u;
    platform::Log("ssbo_pool: scene-transition purge freed %u RO + %u unmapped GW (%.1f MiB), kept %u mapped GW (%.1f MiB, committed=%zu MiB)",
                  freed_ro, freed_gw, static_cast<double>(freed_bytes) / (1024.0 * 1024.0),
                  kept_gw, static_cast<double>(kept_bytes) / (1024.0 * 1024.0),
                  ssbo_pool_.CommittedBytes() >> 20);
}

void ParallelRecorder::CommitDeferredGwGrowths() {
    if (deferred_gw_growths_.empty()) return;
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    if (pool_base != nullptr) {
        for (const auto& g : deferred_gw_growths_) {
            if (g.copy_old_prefix && g.old_bytes > 0u && g.old_off != g.new_off &&
                g.old_off + g.old_bytes <= cap && g.new_off + g.old_bytes <= cap) {
                std::memcpy(pool_base + g.new_off, pool_base + g.old_off, g.old_bytes);
            }
            if (!g.staged_tail.empty() && g.new_off + g.old_bytes + g.staged_tail.size() <= cap) {
                std::memcpy(pool_base + g.new_off + g.old_bytes, g.staged_tail.data(), g.staged_tail.size());
            }
        }
    }
    deferred_gw_growths_.clear();
}

void ParallelRecorder::CommitStagedSsboDeltas() {
    CommitDeferredGwGrowths();
    uint8_t* pool_base = ssbo_pool_.MappedBase();
    const size_t cap = ssbo_pool_.Capacity();
    for (uint32_t w = 0; w < kMaxWorkers; ++w) {
        auto& sc = worker_ssbo_scratch_[w];
        if (sc.entry_count > 0u && sc.bytes != nullptr && pool_base != nullptr) {
            for (uint32_t i = 0; i < sc.entry_count; ++i) {
                const auto& d = sc.entries[i];
                if (d.host_off + d.size <= cap) {
                    std::memcpy(pool_base + d.host_off, sc.bytes + d.data_off, d.size);
                }
            }
        }
        sc.entry_count = 0u;
        sc.byte_count = 0u;
    }
}

bool ParallelRecorder::EmitOccQueryResultsCopy() {
    if (total_occ_qslots_ == 0u || occ_query_pool_ == VK_NULL_HANDLE ||
        ctx_->CmdCopyQueryPoolResults == nullptr || occ_readback_buf_.Handle() == VK_NULL_HANDLE) {
        return false;
    }
    uint8_t qexec[kMaxOccQueries]{};
    uint32_t exec_cnt = 0u;
    for (uint32_t ci = 0u; ci < pass_chunk_count_; ++ci) {
        if (chunk_submitted_[ci] == 0u || chunk_occ_cnt_[ci] == 0u) continue;
        const uint32_t f0 = chunk_occ_first_[ci];
        const uint32_t cnt = chunk_occ_cnt_[ci];
        for (uint32_t k = 0u; k < cnt; ++k) {
            const uint32_t qs = chunk_occ_spans_[f0 + k].qslot;
            if (qs >= total_occ_qslots_) continue;
            const uint8_t st = occ_qslot_state_[qs].load(std::memory_order_acquire);
            if ((st & 1u) != 0u) {
                qexec[qs] = 1u;
                ++exec_cnt;
                // Mark valid for exact 0-pixel culling only when zero draws in the span were skipped.
                occ_qslot_valid_[cur_slot_][qs] = ((st & 2u) == 0u) ? 1u : 0u;
            }
        }
    }
    if (exec_cnt == 0u) return false;
    VkMemoryBarrier omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                        VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT | VK_ACCESS_COLOR_ATTACHMENT_WRITE_BIT,
                        VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT |
                            VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_, VK_PIPELINE_STAGE_ALL_GRAPHICS_BIT,
                             VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                             0, 1, &omb, 0, nullptr, 0, nullptr);
    const VkDeviceSize slot_off = static_cast<VkDeviceSize>(cur_slot_) * kOccReadbackSlotBytes;
    uint32_t qs = 0u;
    while (qs < total_occ_qslots_) {
        if (qexec[qs] == 0u) { ++qs; continue; }
        uint32_t qe = qs + 1u;
        while (qe < total_occ_qslots_ && qexec[qe] != 0u) ++qe;
        ctx_->CmdCopyQueryPoolResults(
            primary_cb_, occ_query_pool_, qs, qe - qs,
            occ_readback_buf_.Handle(),
            slot_off + static_cast<VkDeviceSize>(qs) * 16u,
            16u, VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT | VK_QUERY_RESULT_WITH_AVAILABILITY_BIT);
        qs = qe;
    }
    VkMemoryBarrier post_omb{VK_STRUCTURE_TYPE_MEMORY_BARRIER, nullptr,
                             VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_ACCESS_HOST_READ_BIT};
    ctx_->CmdPipelineBarrier(primary_cb_,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT,
                             0, 1, &post_omb, 0, nullptr, 0, nullptr);
    return true;
}

void ParallelRecorder::TrimIdleUboChunks() {
    ubo_ring_.ReapCompletedChunks();
    if (!deferred_ubo_trim_pending_) return;
    deferred_ubo_trim_pending_ = false;
    const size_t ubo_slice = UboSliceSize();
    auto can_reclaim_ubo = [](size_t off, size_t sz, void* u) -> bool {
        const size_t sl = *static_cast<const size_t*>(u);
        for (uint32_t k = 1u; k < kUboSlots; ++k) {
            const size_t base = static_cast<size_t>(k) * sl;
            if (base >= off && base < off + sz) return false;
        }
        return true;
    };
    (void)ubo_ring_.TrimIdleChunks(completed_submit_serial_, deferred_ubo_trim_idle_ms_, 1u,
                                   can_reclaim_ubo, const_cast<size_t*>(&ubo_slice));
}

} // namespace mariachii::gpu
