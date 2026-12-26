// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: MIT
#pragma once

#include "gpu/draw_packet.h"
#include <algorithm>
#include <cstdint>
#include <vector>

namespace mariachii::gpu {

// CPU-only side of one sealed frame. The planner consumes compact geometry
// records and final pipeline IDs. It never dereferences guest memory, the
// pipeline cache, or any host ring while the resource lane is resolving.
struct GeometryPlan {
    static constexpr uint16_t kNoParent = UINT16_MAX;
    struct VbDedupSlot {
        uint64_t cpu_va;
        uint64_t host_off;
        uint32_t sz;
        uint32_t parent_off;
        uint32_t epoch;
        uint16_t parent_slot;
        uint8_t copied;
        uint8_t static_hit;
    };
    static_assert(sizeof(VbDedupSlot) == 32);
    struct CachedDrawVb {
        uint64_t vb_cpu[16];
        uint32_t vb_bytes[16];
        uint16_t vb_sub_off[16];
        uint16_t vb_dedup_slot[16];
        uint64_t ib_gva;     // First index after applying ib_first, before GPU VA translation.
        uint64_t ib_cpu_off; // Only contiguous when ib_in_span is set.
        uint64_t mv;
        uint32_t ib_bytes;
        int32_t vb_vertex_bias;
        int32_t cand_vb_bias;
        uint16_t ib_dedup_slot;
        uint16_t vb_mask;
        uint16_t vb_split_mask;
        uint16_t vb_presnap_mask; // bit s = stream s has pre-snapshotted bytes (never dedup by cpu_va)
        uint8_t ib_in_span;
        uint8_t ib_u8_widen;
        uint8_t ib_presnap;       // 1 = IB has pre-snapshotted bytes (never dedup by ib_cpu_off)
        uint8_t needs_serial;
        uint8_t ib_has_minmax;
    };
    struct VbSpan {
        uint64_t cpu_va;
        uint32_t sz;
        uint32_t slot;
    };

    static constexpr uint32_t kSlots = 16384u;
    static constexpr uint32_t kMask = kSlots - 1u;
    static uint32_t Hash(uint64_t va) {
        return static_cast<uint32_t>((((va >> 4) * 0x9e3779b9u) >> 18) & kMask);
    }

    VbDedupSlot table[kSlots]{};
    uint32_t epoch = 0;
    uint32_t merged = 0;
    std::vector<CachedDrawVb> records;
    std::vector<uint32_t> unique, roots, serial;
    std::vector<VbSpan> spans, spans_tmp;

    GeometryPlan() {
        unique.reserve(kSlots);
        roots.reserve(kSlots);
        serial.reserve(kSlots);
        spans.reserve(kSlots);
        spans_tmp.reserve(kSlots);
        records.reserve(kSlots);
    }

    void Build(const std::vector<DrawPacket>& draws) {
        unique.clear();
        serial.clear();
        merged = 0;
        if (++epoch == 0) {
            for (auto& slot : table) slot.epoch = 0;
            epoch = 1;
        }
        uint64_t last_vb_va[kMaxVbStreams];
        uint16_t last_vb_sl[kMaxVbStreams];
        for (uint32_t s = 0; s < kMaxVbStreams; ++s) {
            last_vb_va[s] = UINT64_MAX;
            last_vb_sl[s] = UINT16_MAX;
        }
        uint64_t last_ib_va = UINT64_MAX;
        uint16_t last_ib_sl = UINT16_MAX;
        auto reserve_vb_max = [&](uint64_t cpu_va, uint32_t sz) -> uint16_t {
            if (cpu_va > UINT64_MAX - sz) return UINT16_MAX;
            const uint32_t slot = Hash(cpu_va);
            for (uint32_t p = 0; p < 16u; ++p) {
                const uint32_t i = (slot + p) & kMask;
                if (table[i].epoch == epoch && table[i].cpu_va == cpu_va) {
                    if (sz > table[i].sz) table[i].sz = sz;
                    return static_cast<uint16_t>(i);
                }
                if (table[i].epoch != epoch) {
                    table[i] = {cpu_va, 0ull, sz, 0u, epoch, kNoParent, 0u, 0u};
                    unique.push_back(i);
                    return static_cast<uint16_t>(i);
                }
            }
            return UINT16_MAX;
        };
        const size_t n_draws = draws.size();
        for (size_t di = 0; di < n_draws; ++di) {
            if (di + 4u < n_draws) {
                __builtin_prefetch(&records[di + 4u], 0, 1);
            }
            if (draws[di].pipeline_id == 0) continue;
            auto& cdv = records[di];
            bool needs_ser = (cdv.vb_split_mask != 0u || cdv.vb_presnap_mask != 0u || cdv.ib_presnap != 0u);
            uint32_t vm = cdv.vb_mask & static_cast<uint16_t>(~(cdv.vb_split_mask | cdv.vb_presnap_mask));
            uint32_t psm = cdv.vb_presnap_mask;
            while (psm != 0u) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(psm));
                psm &= psm - 1u;
                cdv.vb_dedup_slot[s] = UINT16_MAX;
            }
            while (vm != 0) {
                const uint32_t s = static_cast<uint32_t>(__builtin_ctz(vm));
                vm &= vm - 1u;
                const uint32_t vbytes = cdv.vb_bytes[s];
                if (vbytes > 0) {
                    const uint64_t cva = cdv.vb_cpu[s];
                    uint16_t sl;
                    if (cva == last_vb_va[s]) {
                        sl = last_vb_sl[s];
                        if (vbytes > table[sl].sz) table[sl].sz = vbytes;
                    } else {
                        sl = reserve_vb_max(cva, vbytes);
                        if (sl != UINT16_MAX) {
                            last_vb_va[s] = cva;
                            last_vb_sl[s] = sl;
                        }
                    }
                    cdv.vb_dedup_slot[s] = sl;
                    if (sl == UINT16_MAX) needs_ser = true;
                } else {
                    cdv.vb_dedup_slot[s] = UINT16_MAX;
                    needs_ser = true;
                }
            }
            if (cdv.ib_bytes > 0 && cdv.ib_in_span != 0u && cdv.ib_presnap == 0u) {
                uint16_t isl;
                if (cdv.ib_cpu_off == last_ib_va) {
                    isl = last_ib_sl;
                    if (cdv.ib_bytes > table[isl].sz) table[isl].sz = cdv.ib_bytes;
                } else {
                    isl = reserve_vb_max(cdv.ib_cpu_off, cdv.ib_bytes);
                    if (isl != UINT16_MAX) {
                        last_ib_va = cdv.ib_cpu_off;
                        last_ib_sl = isl;
                    }
                }
                cdv.ib_dedup_slot = isl;
                if (isl == UINT16_MAX) needs_ser = true;
            } else {
                cdv.ib_dedup_slot = UINT16_MAX;
                if (cdv.ib_bytes > 0u || cdv.ib_u8_widen != 0u || cdv.ib_presnap != 0u) needs_ser = true;
            }
            cdv.needs_serial = needs_ser ? 1u : 0u;
            if (needs_ser) serial.push_back(static_cast<uint32_t>(di));
        }
        // Merge only strictly overlapping spans. Adjacent mappings can have
        // different backing or lifetime, even when their addresses touch.
        spans.clear();
        roots.clear();
        if (unique.size() >= 2u) {
            uint64_t first_va = 0ull;
            uint64_t diff_bits = 0ull;
            for (uint32_t sl : unique) {
                const auto& ds = table[sl];
                if (ds.sz > 0u) {
                    if (spans.empty()) first_va = ds.cpu_va;
                    else diff_bits |= (ds.cpu_va ^ first_va);
                    spans.push_back({ds.cpu_va, ds.sz, sl});
                }
            }
            const size_t n_spans = spans.size();
            if (n_spans >= 64u) {
                // Every unique slot has a strictly distinct cpu_va: branchless adaptive 10-bit LSD radix sort
                // (4 KiB L1-resident histogram, ~8x faster than std::sort on 7,600+ spans on Zen 2).
                spans_tmp.resize(n_spans);
                VbSpan* src = spans.data();
                VbSpan* dst = spans_tmp.data();
                uint32_t passes_done = 0u;
                for (uint32_t shift = 0u; shift < 64u; shift += 10u) {
                    if (((diff_bits >> shift) & 1023ull) == 0ull) continue;
                    uint32_t counts[1024]{};
                    for (size_t k = 0; k < n_spans; ++k) {
                        ++counts[(src[k].cpu_va >> shift) & 1023u];
                    }
                    uint32_t sum = 0u;
                    for (uint32_t b = 0; b < 1024u; ++b) {
                        const uint32_t c = counts[b];
                        counts[b] = sum;
                        sum += c;
                    }
                    for (size_t k = 0; k < n_spans; ++k) {
                        const uint32_t b = static_cast<uint32_t>((src[k].cpu_va >> shift) & 1023u);
                        dst[counts[b]++] = src[k];
                    }
                    std::swap(src, dst);
                    ++passes_done;
                }
                if ((passes_done & 1u) != 0u) {
                    spans.swap(spans_tmp);
                }
            } else if (n_spans >= 2u) {
                std::sort(spans.begin(), spans.end(), [](const VbSpan& a, const VbSpan& b) {
                    return a.cpu_va < b.cpu_va;
                });
            }
            if (!spans.empty()) {
                uint64_t cur_lo = spans[0].cpu_va;
                uint64_t cur_hi = spans[0].cpu_va + spans[0].sz;
                uint32_t cur_root = spans[0].slot;
                for (size_t k = 1; k < n_spans; ++k) {
                    const auto& sp = spans[k];
                    const uint64_t sp_end = sp.cpu_va + sp.sz;
                    const uint64_t cand_hi = (sp_end > cur_hi) ? sp_end : cur_hi;
                    if (sp.cpu_va < cur_hi && (cand_hi - cur_lo) <= 33554432ull) {
                        cur_hi = cand_hi;
                        table[sp.slot].parent_slot = static_cast<uint16_t>(cur_root);
                        table[sp.slot].parent_off = static_cast<uint32_t>(sp.cpu_va - cur_lo);
                        ++merged;
                    } else {
                        table[cur_root].sz = static_cast<uint32_t>(cur_hi - cur_lo);
                        roots.push_back(cur_root);
                        cur_lo = sp.cpu_va;
                        cur_hi = sp_end;
                        cur_root = sp.slot;
                    }
                }
                table[cur_root].sz = static_cast<uint32_t>(cur_hi - cur_lo);
                roots.push_back(cur_root);
            }
        } else {
            roots = unique;
        }
    }
};

} // namespace mariachii::gpu
