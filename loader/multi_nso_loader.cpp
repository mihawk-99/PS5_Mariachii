// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "loader/multi_nso_loader.h"
#include "loader/nso_patch.h"
#include "loader/nup_archive.h"
#include "platform/ps5/log.h"

#include <cstdio>
#include <cstring>
#include <fstream>

namespace mariachii::loader {

namespace {

inline uint64_t AlignUp(uint64_t v, uint64_t a) {
    return (v + a - 1) & ~(a - 1);
}

struct Mod0Header {
    char magic[4]; // "MOD0"
    int32_t dynamic_offset;
    int32_t bss_start_offset;
    int32_t bss_end_offset;
    int32_t eh_frame_hdr_start;
    int32_t eh_frame_hdr_end;
    int32_t runtime_module_offset;
};

struct Elf64Dyn {
    int64_t d_tag;
    uint64_t d_val;
};

struct Elf64Rela {
    uint64_t r_offset;
    uint64_t r_info;
    int64_t r_addend;
};

uint32_t ApplyMod0Relocations(uint8_t* fastmem_base, uint64_t mod_base_va, uint64_t mod_size) {
    if (mod_size < 16) return 0;
    uint32_t mod0_rel = 0;
    std::memcpy(&mod0_rel, fastmem_base + mod_base_va + 4, 4);
    if (mod0_rel == 0 || mod0_rel + sizeof(Mod0Header) > mod_size) return 0;

    Mod0Header mh{};
    std::memcpy(&mh, fastmem_base + mod_base_va + mod0_rel, sizeof(mh));
    if (std::memcmp(mh.magic, "MOD0", 4) != 0) return 0;

    const uint64_t dyn_va = mod_base_va + mod0_rel + static_cast<int64_t>(mh.dynamic_offset);
    if (dyn_va < mod_base_va || dyn_va + sizeof(Elf64Dyn) > mod_base_va + mod_size) return 0;

    uint64_t rela_off = 0, rela_sz = 0;
    for (size_t i = 0; i < 256; ++i) {
        Elf64Dyn d{};
        std::memcpy(&d, fastmem_base + dyn_va + i * sizeof(Elf64Dyn), sizeof(d));
        if (d.d_tag == 0) break;       // DT_NULL
        if (d.d_tag == 7) rela_off = d.d_val; // DT_RELA
        if (d.d_tag == 8) rela_sz = d.d_val;  // DT_RELASZ
    }
    if (rela_off == 0 || rela_sz == 0) return 0;

    uint32_t applied = 0;
    const size_t n = static_cast<size_t>(rela_sz / sizeof(Elf64Rela));
    for (size_t i = 0; i < n && i < 4'000'000u; ++i) {
        if (rela_off + (i + 1) * sizeof(Elf64Rela) > mod_size) break;
        Elf64Rela r{};
        std::memcpy(&r, fastmem_base + mod_base_va + rela_off + i * sizeof(Elf64Rela), sizeof(r));
        const uint32_t rtype = static_cast<uint32_t>(r.r_info & 0xFFFFFFFFu);
        if (rtype == 1027u && r.r_offset + 8 <= mod_size) { // R_AARCH64_RELATIVE
            const uint64_t patched = mod_base_va + static_cast<uint64_t>(r.r_addend);
            std::memcpy(fastmem_base + mod_base_va + r.r_offset, &patched, 8);
            ++applied;
        }
    }
    return applied;
}

} // namespace

LoadedMultiNso MultiNsoLoader::LoadChain(memory::GuestMemory& mem,
                                         const std::vector<NsoModuleInput>& inputs,
                                         size_t first_backing_unit) {
    LoadedMultiNso out{};
    if (inputs.empty()) return out;

    uint64_t cur_va = kBaseVa;
    size_t cur_unit = first_backing_unit;

    for (const auto& mod : inputs) {
        if (!mod.data || mod.size < sizeof(NsoHeader)) return out;
        NsoHeader hdr{};
        std::memcpy(&hdr, mod.data, sizeof(hdr));
        if (std::memcmp(hdr.magic, "NSO0", 4) != 0) return out;

        const uint64_t seg_end_text = static_cast<uint64_t>(hdr.text.memory_offset) + hdr.text.decompressed_size;
        const uint64_t seg_end_ro = static_cast<uint64_t>(hdr.ro.memory_offset) + hdr.ro.decompressed_size;
        const uint64_t seg_end_data = static_cast<uint64_t>(hdr.data.memory_offset) + hdr.data.decompressed_size + hdr.bss_size;
        uint64_t total_sz = seg_end_text;
        if (seg_end_ro > total_sz) total_sz = seg_end_ro;
        if (seg_end_data > total_sz) total_sz = seg_end_data;
        const uint64_t mapped_sz = AlignUp(total_sz, memory::kUnitSize);
        const size_t n_units = static_cast<size_t>(mapped_sz / memory::kUnitSize);
        if (cur_va + mapped_sz < cur_va || cur_va + mapped_sz > kCodeRegionEndVa) {
            platform::Log("exefs: %s VA overflow/overlap cur=0x%llx sz=0x%llx limit=0x%llx",
                          mod.name.c_str(), static_cast<unsigned long long>(cur_va),
                          static_cast<unsigned long long>(mapped_sz),
                          static_cast<unsigned long long>(kCodeRegionEndVa));
            return out;
        }
        if (n_units > memory::kTotalUnits || cur_unit > memory::kTotalUnits - n_units) {
            platform::Log("exefs: %s backing unit overflow cur_unit=%zu n_units=%zu total=%zu",
                          mod.name.c_str(), cur_unit, n_units, memory::kTotalUnits);
            return out;
        }

        for (size_t u = 0; u < n_units; ++u) {
            if (!mem.EnsureWarm(cur_unit + u) ||
                !mem.MapFastmemUnit(cur_va + u * memory::kUnitSize, cur_unit + u)) {
                return out;
            }
        }
        uint8_t* dst = mem.FastmemBase() + cur_va;
        std::memset(dst, 0, mapped_sz);

        const bool is_zbic = (hdr.flags & 0x80u) != 0;
        auto load_seg = [&](const char* seg_name, const NsoSegmentHeader& s, uint32_t comp_sz, bool comp) -> bool {
            if (s.decompressed_size == 0) return true;
            if (comp) {
                if (static_cast<uint64_t>(s.file_offset) + comp_sz > mod.size) {
                    platform::Log("exefs: %s.%s out-of-bounds (fo=0x%x csz=0x%x mod=%zu)",
                                  mod.name.c_str(), seg_name, s.file_offset, comp_sz, mod.size);
                    return false;
                }
                const bool ok = is_zbic
                                    ? NsoLoader::DecompressZbicBlock(mod.data + s.file_offset, comp_sz,
                                                                     dst + s.memory_offset, s.decompressed_size)
                                    : NsoLoader::DecompressLz4Block(mod.data + s.file_offset, comp_sz,
                                                                    dst + s.memory_offset, s.decompressed_size);
                if (!ok) {
                    platform::Log("exefs: %s.%s %s decompress FAIL (csz=0x%x dsz=0x%x)",
                                  mod.name.c_str(), seg_name, is_zbic ? "ZBIC" : "LZ4",
                                  comp_sz, s.decompressed_size);
                }
                return ok;
            }
            if (static_cast<uint64_t>(s.file_offset) + s.decompressed_size > mod.size) {
                platform::Log("exefs: %s.%s raw out-of-bounds", mod.name.c_str(), seg_name);
                return false;
            }
            std::memcpy(dst + s.memory_offset, mod.data + s.file_offset, s.decompressed_size);
            return true;
        };

        if (!load_seg("text", hdr.text, hdr.text_compressed_size, (hdr.flags & 1u) != 0) ||
            !load_seg("ro", hdr.ro, hdr.ro_compressed_size, (hdr.flags & 2u) != 0) ||
            !load_seg("data", hdr.data, hdr.data_compressed_size, (hdr.flags & 4u) != 0)) {
            return out;
        }

        const std::string patch_name = NsoPatchName(hdr.build_id);
        if (std::ifstream patch("/data/mariachii/patches/" + patch_name); patch) {
            platform::Log("exefs: %s patches=%d (%s)", mod.name.c_str(), ApplyNsoPatch(patch, dst, total_sz),
                          patch_name.c_str());
        } else {
            platform::Log("exefs: %s patch file would be %s", mod.name.c_str(), patch_name.c_str());
        }

        out.relocations_applied += ApplyMod0Relocations(mem.FastmemBase(), cur_va, mapped_sz);

        // Register strictly-interior read-only .text units (>= 64 KiB past module start so _start/MOD0
        // stay resident, and strictly below .ro/.data) as lazy-reclaimable: once A64Jit compiles
        // guest code, cold ARM64 .text pages compress ~2.5x into zero-DM Flex RAM and fault back
        // transparently if A64Jit compiles new blocks later.
        const uint64_t text_lo = AlignUp(cur_va + static_cast<uint64_t>(hdr.text.memory_offset) + memory::kUnitSize,
                                         memory::kUnitSize);
        const uint64_t text_hi = (cur_va + static_cast<uint64_t>(hdr.text.memory_offset) + hdr.text.decompressed_size) &
                                 ~(static_cast<uint64_t>(memory::kUnitSize) - 1ull);
        const uint64_t ro_start = cur_va + static_cast<uint64_t>(hdr.ro.memory_offset);
        const uint64_t safe_hi = (hdr.ro.decompressed_size > 0u && ro_start < text_hi)
                                     ? (ro_start & ~(static_cast<uint64_t>(memory::kUnitSize) - 1ull))
                                     : text_hi;
        if (safe_hi > text_lo) {
            const size_t text_first_u = cur_unit + static_cast<size_t>((text_lo - cur_va) >> memory::kUnitShift);
            (void)mem.AddLazyFastmemRange(text_lo, safe_hi - text_lo, text_first_u);
        }

        LoadedNso ln{};
        ln.ok = true;
        ln.base_va = cur_va;
        ln.entry_pc = cur_va + hdr.text.memory_offset;
        ln.text_offset = hdr.text.memory_offset;
        ln.ro_offset = hdr.ro.memory_offset;
        ln.data_offset = hdr.data.memory_offset;
        ln.text_size = hdr.text.decompressed_size;
        ln.ro_size = hdr.ro.decompressed_size;
        ln.data_size = hdr.data.decompressed_size;
        ln.bss_size = hdr.bss_size;
        ln.was_lz4 = (hdr.flags & 7u) != 0;
        out.modules.push_back(ln);

        cur_va += mapped_sz;
        cur_unit += n_units;
    }

    const uint64_t max_module_end_va = cur_va;

    // Map shared stack + TLS page in the dedicated StackRegion (non-overlapping with code/BSS)
    const size_t stack_units = AlignUp(kStackSize, memory::kUnitSize) / memory::kUnitSize;
    if (stack_units + 1u > memory::kTotalUnits || cur_unit > memory::kTotalUnits - (stack_units + 1u)) {
        platform::Log("exefs: stack/TLS backing unit overflow cur_unit=%zu need=%zu total=%zu",
                      cur_unit, stack_units + 1u, memory::kTotalUnits);
        return out;
    }
    for (size_t u = 0; u < stack_units; ++u) {
        if (!mem.EnsureWarm(cur_unit + u) ||
            !mem.MapFastmemUnit(kStackVa + u * memory::kUnitSize, cur_unit + u)) {
            return out;
        }
    }
    cur_unit += stack_units;
    if (!mem.EnsureWarm(cur_unit) || !mem.MapFastmemUnit(kTlsVa, cur_unit)) {
        return out;
    }
    std::memset(mem.FastmemBase() + kTlsVa, 0, memory::kUnitSize);
    ++cur_unit;

    out.ok = true;
    out.entry_pc = out.modules[0].entry_pc;
    out.stack_top = kStackVa + kStackSize - 16;
    out.tls_va = kTlsVa;
    out.max_module_end_va = max_module_end_va;
    out.next_free_unit = cur_unit;
    return out;
}

LoadedMultiNso MultiNsoLoader::LoadFromExefsDir(memory::GuestMemory& mem, const char* exefs_dir,
                                                size_t first_backing_unit) {
    LoadedMultiNso out{};
    if (!exefs_dir) return out;

    static constexpr const char* kOrder[] = {
        "rtld", "main",
        "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
        "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
        "sdk",
    };

    std::vector<std::vector<uint8_t>> file_bufs;
    std::vector<std::string> names;
    for (const char* name : kOrder) {
        std::string full = std::string(exefs_dir) + "/" + name;
        FILE* fp = std::fopen(full.c_str(), "rb");
        if (!fp) continue;
        std::fseek(fp, 0, SEEK_END);
        const long sz = std::ftell(fp);
        std::fseek(fp, 0, SEEK_SET);
        if (sz > static_cast<long>(sizeof(NsoHeader)) && sz < 256 * 1024 * 1024) {
            std::vector<uint8_t> buf(static_cast<size_t>(sz));
            if (std::fread(buf.data(), 1, buf.size(), fp) == buf.size()) {
                names.emplace_back(name);
                file_bufs.push_back(std::move(buf));
            }
        }
        std::fclose(fp);
    }

    if (file_bufs.empty()) return out;

    std::vector<NsoModuleInput> inputs;
    inputs.reserve(file_bufs.size());
    for (size_t i = 0; i < file_bufs.size(); ++i) {
        inputs.push_back({names[i], file_bufs[i].data(), file_bufs[i].size()});
    }
    out = LoadChain(mem, inputs, first_backing_unit);
    if (out.ok) {
        for (size_t i = 0; i < out.modules.size(); ++i) {
            const auto& m = out.modules[i];
            platform::Log("exefs: [%zu] %-7s base=0x%llx text=%u ro=%u data=%u bss=%u lz4=%d",
                          i, names[i].c_str(), static_cast<unsigned long long>(m.base_va),
                          m.text_size, m.ro_size, m.data_size, m.bss_size, m.was_lz4 ? 1 : 0);
        }
    }
    return out;
}

LoadedMultiNso MultiNsoLoader::LoadFromNup(memory::GuestMemory& mem, const NupArchive& nup,
                                           size_t first_backing_unit) {
    LoadedMultiNso out{};
    if (!nup.IsOpen() || nup.Selected().exefs_dir == NupArchive::kNoDir) return out;

    static constexpr const char* kOrder[] = {
        "rtld", "main",
        "subsdk0", "subsdk1", "subsdk2", "subsdk3", "subsdk4",
        "subsdk5", "subsdk6", "subsdk7", "subsdk8", "subsdk9",
        "sdk",
    };

    std::vector<std::vector<uint8_t>> file_bufs;
    std::vector<std::string> names;
    const uint32_t exefs_dir = nup.Selected().exefs_dir;
    for (const char* name : kOrder) {
        const uint32_t fidx = nup.FindChildFile(exefs_dir, name);
        if (fidx == UINT32_MAX) continue;
        std::vector<uint8_t> buf;
        if (nup.ReadFileAll(fidx, buf) && buf.size() > sizeof(NsoHeader) && buf.size() < 256u * 1024u * 1024u) {
            names.emplace_back(name);
            file_bufs.push_back(std::move(buf));
        }
    }

    if (file_bufs.empty()) return out;

    std::vector<NsoModuleInput> inputs;
    inputs.reserve(file_bufs.size());
    for (size_t i = 0; i < file_bufs.size(); ++i) {
        inputs.push_back({names[i], file_bufs[i].data(), file_bufs[i].size()});
    }
    out = LoadChain(mem, inputs, first_backing_unit);
    if (out.ok) {
        for (size_t i = 0; i < out.modules.size(); ++i) {
            const auto& m = out.modules[i];
            platform::Log("exefs(nup): [%zu] %-7s base=0x%llx text=%u ro=%u data=%u bss=%u lz4=%d",
                          i, names[i].c_str(), static_cast<unsigned long long>(m.base_va),
                          m.text_size, m.ro_size, m.data_size, m.bss_size, m.was_lz4 ? 1 : 0);
        }
    }
    return out;
}

} // namespace mariachii::loader
