// Native Linux Host Unit & Shader Validation Harness for PS5_Mariachii.
// Tests:
//   1. GmmuTable lock-free 2 MiB bucket index vs linear scan (overlap, remap, big-map, multi-thread)
//   2. MME64 Interpreter vs native x86-64 Mme64Jit parity
//   3. Tegra block-linear swizzle / deswizzle round-trips (1/2/4/8/16 BPP + subrect)
//   4. SpirvBuilder & Lichii SASS -> SPIR-V 1.5 validation via in-process SPIRV-Tools (spirv-val)
//   5. Optional `.mframe` shader sweep: compiles & validates every unique VS/FS/CS in a captured frame!

#include "cpu/a64_jit.h"
#include "cpu/cpu_state.h"
#include "cpu/jit_memory.h"
#include "gpu/arena_allocator.h"
#include "gpu/attachment.hpp"
#include "gpu/debug_server.h"
#include "gpu/framegen/adaptive_scheduler.h"
#include "gpu/framegen/dxbc_to_spirv.h"
#include "gpu/framegen/lsfg4_loader.h"
#include "gpu/gmmu_table.h"
#include "gpu/geometry_plan.h"
#include "gpu/image_history.h"
#include "gpu/indirect_governor_spv.h"
#include "gpu/ssbo_block_hash_spv.h"
#include "gpu/mframe.h"
#include "gpu/capture_reads.h"
#include "gpu/binding_source.h"
#include "gpu/storage_span.h"
#include "gpu/mesh_budget.h"
#include "gpu/word_diff.h"
#include "gpu/mme64.h"
#include "gpu/mme64_jit.h"
#include "gpu/image_registry.h"
#include "gpu/pending_views.h"
#include "gpu/parallel_recorder_internal.h"
#include "gpu/sync_classifier.h"
#include "gpu/tegra_regs.h"
#include "gpu/tegra_swizzle.h"
#include "gpu/test_shaders.h"
#include "gpu/texture_cache.h"
#include "loader/control_titles.h"
#include "loader/npdm.h"
#include "loader/nup_archive.h"
#include "loader/display_images.h"
#include "loader/virtual_romfs.h"
#include "platform/memory_account.h"
#include "platform/shader_reserve.h"
#include "shader/lichii_sass_bridge.h"
#include "shader/pending_records.h"
#include "shader/spirv_prewarm.h"
#include "shader/spirv_builder.h"
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmissing-field-initializers"
#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#pragma GCC diagnostic pop
#include "ui/config.h"
#include "video/nx2_vdec.h"
#include "platform/ps5/log.h"

#include <spirv-tools/libspirv.hpp>
#include <sys/mman.h>
#include <unistd.h>
#include <zstd.h>

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <memory>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

using namespace mariachii;

namespace {

int g_failures = 0;

#define CHECK(cond, msg, ...)                                                               \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__, ##__VA_ARGS__); \
            ++g_failures;                                                                   \
        }                                                                                   \
    } while (0)

void TestTranslationPlan() {
    using Plan = cpu::TranslationPlan;
    constexpr size_t base = 0x08000000, bytes = 64u << 10, entries = 1024;
    char directory[] = "/tmp/mariachii-jit-XXXXXX";
    if (!mkdtemp(directory)) { CHECK(false, "temporary directory for translation plan"); return; }
    const std::string file = std::string(directory) + "/plan.idx";
    auto* mem = static_cast<uint8_t*>(mmap(nullptr, base + bytes, PROT_READ | PROT_WRITE,
                                             MAP_PRIVATE | MAP_ANONYMOUS, -1, 0));
    if (mem == MAP_FAILED) { CHECK(false, "map translation plan test text"); rmdir(directory); return; }
    auto* code = reinterpret_cast<uint32_t*>(mem + base);
    for (size_t i = 0; i < entries; ++i) {
        code[i * 2] = 0xd2800000u | (static_cast<uint32_t>(i) << 5); // MOVZ X0, #i
        code[i * 2 + 1] = 0xd4000001u; // SVC #0
    }
    const Plan::Text text{base, bytes};
    platform::UpdateCachedDmStats(8ull << 30, 4ull << 30, 3ull << 30);
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20), "initialize cold translator");
        CHECK(jit.StartTranslationPlan(&text, 1, file.c_str()) && !jit.Warming(), "new plan records demand");
        for (size_t i = 0; i < entries; ++i)
            CHECK(jit.GetOrCompile(base + 8*i) != nullptr, "cold translation");
        CHECK(jit.SaveTranslationPlan(), "save measured execution order");
    }
    {
        Plan p;
        CHECK(p.Init(mem, base, 256u << 20, &text, 1) && p.Load(file.c_str()), "load validated offsets");
        CHECK(p.Size() == entries && p.Pc(1) == base + 8, "retains only observed entry points");
        CHECK(!p.Eligible(base - 4) && !p.Eligible(base + 1) &&
              p.Eligible(base + bytes - Plan::kDecodeBytes) &&
              !p.Eligible(base + bytes - Plan::kDecodeBytes + 4), "bounded instruction window");
        p.Note(base);
        CHECK(!p.Save(file.c_str()), "a short session preserves the longer plan");
    }
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()), "start warm translator");
        for (unsigned i = 0; i < 1000 && jit.Warming(); ++i) usleep(1000);
        jit.StopWarmup();
        CHECK(jit.GetStats().compiles == entries, "all observed blocks rebuilt from guest text");
        cpu::CpuState s{};
        jit.InitState(s, 0, base + 8*99, base + bytes);
        CHECK(jit.RunUntilHalt(s) == cpu::HaltReason::Svc && s.x[0] == 99 &&
              jit.GetStats().compiles == entries, "prebuilt block executes without another compile");
        (void)jit.InvalidateCache(0);
        CHECK(!jit.SaveTranslationPlan(), "invalidated epoch cannot replace saved hints");
    }
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()), "concurrent warmup");
        for (size_t i = entries; i > 0; --i)
            CHECK(jit.GetOrCompile(base + 8*(i - 1)) != nullptr, "foreground overtakes warmup");
        jit.StopWarmup();
        CHECK(jit.GetStats().compiles == entries, "exactly one publication per PC");
    }
    code[0] ^= 32u;
    {
        cpu::A64Jit jit;
        CHECK(jit.Init(mem, 8u << 20) && jit.StartTranslationPlan(&text, 1, file.c_str()) &&
              !jit.Warming() && !jit.GetStats().compiles, "changed executable invalidates plan");
        cpu::CpuState s{};
        jit.InitState(s, 0, base, base + bytes);
        CHECK(jit.RunUntilHalt(s) == cpu::HaltReason::Svc && s.x[0] == 1, "changed code executes");
    }
    code[0] ^= 32u;
    {
        Plan p;
        CHECK(p.Init(mem, base, 256u << 20, &text, 1), "initialize corrupt-file checks");
        if (FILE* f = std::fopen(file.c_str(), "ab")) {
            std::fputc(1, f);
            std::fclose(f);
        }
        CHECK(!p.Load(file.c_str()) && !p.Size(), "reject appended records");
        CHECK(!truncate(file.c_str(), 16) && !p.Load(file.c_str()) && !p.Size(), "reject truncated header");
    }
    std::remove(file.c_str());
    rmdir(directory);
    munmap(mem, base + bytes);
}

void TestGeometryPlan() {
    auto g = std::make_unique<gpu::GeometryPlan>();
    std::vector<gpu::DrawPacket> draws(7);
    g->records.resize(draws.size());
    auto add = [&](size_t i, uint64_t va, uint32_t n) {
        draws[i].pipeline_id = 1;
        auto& r = g->records[i];
        r.vb_mask = 1;
        r.vb_cpu[0] = va;
        r.vb_bytes[0] = n;
    };
    add(0, 0x100040, 64);
    add(1, 0x100000, 96);
    add(2, 0x100040, 128);
    add(3, 0x1000c0, 32);
    add(4, 0x200000, 24);
    g->records[4].vb_split_mask = 1;
    add(5, 0x300000, 0);
    add(6, 0x400000, 48);
    draws[6].pipeline_id = 0;
    g->records[1].ib_cpu_off = 0x100080;
    g->records[1].ib_bytes = 32;
    g->Build(draws);
    CHECK(g->unique.size() == 4 && g->roots.size() == 2 && g->merged == 2, "geometry coverage");
    CHECK(g->serial == std::vector<uint32_t>({4, 5}), "split/unknown ranges need mapped fallback");
    const auto root = g->records[1].vb_dedup_slot[0];
    const auto dup = g->records[2].vb_dedup_slot[0];
    CHECK(root < g->kSlots && g->table[root].sz == 192, "maximum size per address");
    CHECK(dup < g->kSlots && g->records[0].vb_dedup_slot[0] == dup &&
          g->table[dup].parent_slot == root && g->table[dup].parent_off == 64, "VB parent");
    CHECK(g->records[1].ib_dedup_slot < g->kSlots &&
          g->table[g->records[1].ib_dedup_slot].parent_off == 128, "IB parent");
    // The epoch wraps to the first generation. A stale parent must not survive.
    g->epoch = UINT32_MAX;
    draws.resize(1);
    add(0, 0x100040, 8);
    g->Build(draws);
    CHECK(g->roots.size() == 1 && g->table[g->roots.front()].sz == 8 &&
          g->table[g->roots.front()].parent_slot == gpu::GeometryPlan::kNoParent && g->serial.empty(), "geometry epoch");
    draws.resize(17);
    g->records.assign(17, {});
    for (unsigned i = 0; i < draws.size(); ++i) add(i, 0x100000ull + (uint64_t(i) << 36), 128);
    g->Build(draws);
    CHECK(g->roots.size() == 16 && g->serial == std::vector<uint32_t>({16}), "hash collision fallback");
    // Exercise adaptive 10-bit LSD radix sort & interval merge across 4096 pseudo-random 40-bit spans.
    constexpr uint32_t kN = 4096u;
    draws.resize(kN);
    g->records.assign(kN, {});
    uint64_t rng = 0x9e3779b97f4a7c15ull;
    for (uint32_t i = 0; i < kN; ++i) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const uint64_t base = 0x100000ull + (((rng >> 20) & 0xFFFFFFFull) << 6);
        const uint32_t sz = 64u + static_cast<uint32_t>((rng >> 48) & 0x3FFu);
        add(i, base, sz);
    }
    g->Build(draws);
    for (size_t k = 1; k < g->spans.size(); ++k) {
        CHECK(g->spans[k - 1].cpu_va < g->spans[k].cpu_va, "radix sort strictly ascending");
    }
    for (size_t k = 1; k < g->roots.size(); ++k) {
        const auto& a = g->table[g->roots[k - 1]];
        const auto& b = g->table[g->roots[k]];
        CHECK(a.cpu_va + a.sz <= b.cpu_va, "merged roots strictly disjoint and sorted");
    }
}

bool ValidateSpirv(const std::vector<uint32_t>& words, std::string* err_out = nullptr) {
    spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
    tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* m) {
        if (err_out) {
            *err_out += "line " + std::to_string(pos.line) + ": " + (m ? m : "") + "\n";
        }
    });
    spvtools::ValidatorOptions opts;
    opts.SetUniformBufferStandardLayout(true);
    opts.SetScalarBlockLayout(true);
    return tools.Validate(words.data(), words.size(), opts);
}

void TestGmmuTable() {
    std::printf("[TEST] GmmuTable lock-free 2 MiB bucket index...\n");
    gpu::GmmuTable tbl;
    std::mt19937_64 rng(0x5A17C0DE12345678ull);

    // Insert 4000 small/medium maps + overlapping remaps + 8 big maps (>256 MiB)
    for (uint32_t i = 0; i < 4000u; ++i) {
        const uint64_t gva = (0x10000000ull + (rng() % 0x200000000ull)) & ~0xFFFull;
        const uint64_t sz = (((rng() % 256u) + 1u) << 12);
        const uint64_t cva = 0x20000000ull + static_cast<uint64_t>(i) * 0x100000ull;
        tbl.AddMap({gva, cva, sz, i + 1u, 0ull}, false);
    }
    for (uint32_t i = 0; i < 8u; ++i) {
        const uint64_t gva = 0x8000000000ull + static_cast<uint64_t>(i) * 0x20000000ull;
        const uint64_t sz = 512ull * 1024 * 1024; // > 128 buckets -> big_maps_
        const uint64_t cva = 0x100000000ull + static_cast<uint64_t>(i) * 0x20000000ull;
        tbl.AddMap({gva, cva, sz, 9000u + i, 0ull}, false);
    }
    // Override an inner slice inside big map #0 with a newer small map
    tbl.AddMap({0x8001000000ull, 0x33333000ull, 0x200000ull, 9999u, 0ull}, true);

    // Verify 100% parity against linear scan across 20,000 queries
    uint32_t mismatches = 0;
    for (uint32_t q = 0; q < 20000u; ++q) {
        uint64_t probe = 0;
        if (q < 10000u) {
            const auto& m = tbl.Data()[rng() % tbl.Count()];
            probe = m.gpu_va + (rng() % m.size);
        } else if (q < 15000u) {
            probe = 0x8000000000ull + (rng() % (2ull * 1024 * 1024 * 1024));
        } else {
            probe = rng() & 0xFFFFFFFFFFull;
        }
        const auto* lf = tbl.FindLockFree(probe);
        const auto* lin = tbl.FindLinear(probe);
        if (lf != lin) ++mismatches;
        uint64_t span = 0;
        const uint64_t cva = tbl.TranslateSpanTS(probe, &span, q & 3u);
        if (lin) {
            if (cva != lin->cpu_va + (probe - lin->gpu_va) || span == 0 || span > (lin->gpu_va + lin->size) - probe) {
                ++mismatches;
            }
        } else {
            if (cva != 0 || span != 0) ++mismatches;
        }
    }
    CHECK(mismatches == 0u, "GmmuTable lock-free vs linear had %u mismatches", mismatches);

    // Verify override precedence on the inner slice of big map #0
    const uint64_t ovr = tbl.TranslateMapped(0x8001005000ull);
    CHECK(ovr == 0x33338000ull, "Expected inner remap 0x33338000, got 0x%llx",
          static_cast<unsigned long long>(ovr));

    // Concurrent multi-worker stress test (4 reader threads + 1 writer)
    std::atomic<uint32_t> conc_err{0};
    std::vector<std::thread> readers;
    for (uint32_t w = 0; w < 4u; ++w) {
        readers.emplace_back([&, w]() {
            for (uint32_t k = 0; k < 5000u; ++k) {
                uint64_t sp = 0;
                const uint64_t r = tbl.TranslateSpanTS(0x8001005000ull, &sp, w);
                if (r != 0x33338000ull) conc_err.fetch_add(1u);
            }
        });
    }
    for (uint32_t i = 0; i < 200u; ++i) {
        tbl.AddMap({0x9000000000ull + static_cast<uint64_t>(i) * 0x10000ull,
                    0x50000000ull + static_cast<uint64_t>(i) * 0x10000ull, 0x10000ull, 10000u + i, 0ull},
                   true);
    }
    for (auto& t : readers) t.join();
    CHECK(conc_err.load() == 0u, "GmmuTable concurrent errors=%u", conc_err.load());
    std::printf("  PASS (maps=%zu, 20000 parity queries + 4-thread stress)\n", tbl.Count());
}

void TestMme64JitParity() {
    std::printf("[TEST] MME64 Interpreter vs native x86-64 JIT parity...\n");
    gpu::Mme64Interpreter interp;
    gpu::Mme64Jit jit;
    CHECK(jit.Init(1024 * 1024), "Mme64Jit::Init failed on Linux host");

    // Build a 2-instruction MME64 macro (MME64 always executes 1 delay slot after end=true!):
    // insn 0 (end=true): ADD r1 = Load0(28) + Load1(29); emit method = Imm0(5) = 0x200 (inc=1), data = Alu0(1)
    // insn 1 (delay):    ADD r2 = r1 + Imm0(25, val=7); emit method = None(0 -> auto-inc 0x201), data = Alu0(1)
    uint32_t le_words[6]{};
    gpu::Mme64Interpreter::EncodeInsn(le_words + 0, true, 0, 1, 28, 29, (1u << 12) | 0x200u, 5, 1);
    gpu::Mme64Interpreter::EncodeInsn(le_words + 3, false, 0, 2, 1, 25, 7u, 0, 1);
    // LoadSharedMacroBank expects Turing/Ampere big-endian 96-bit word order {w[2], w[1], w[0]}
    uint32_t be_words[6]{
        le_words[2], le_words[1], le_words[0],
        le_words[5], le_words[4], le_words[3],
    };
    uint32_t positions[16]{};
    for (auto& p : positions) p = 0xFFFFu;
    positions[5] = 0u;

    struct EmitRec {
        std::vector<std::pair<uint32_t, uint32_t>> log;
    };
    auto read_fn = [](uint32_t, void*) -> uint32_t { return 0u; };
    auto emit_fn = [](uint32_t m, uint32_t v, void* u) {
        static_cast<EmitRec*>(u)->log.push_back({m, v});
    };

    const uint32_t params[2] = {100u, 23u};
    EmitRec rec_interp{}, rec_jit{};
    interp.AttachJit(nullptr);
    CHECK(interp.LoadSharedMacroBank(be_words, 6, positions, 16) == 1u, "LoadSharedMacroBank failed");
    CHECK(interp.Execute(5u, params, 2, read_fn, emit_fn, &rec_interp), "Interpreter execute failed");

    // Reload with native x86-64 JIT attached to trigger compilation & execution
    interp.Reset();
    interp.AttachJit(&jit);
    CHECK(interp.LoadSharedMacroBank(be_words, 6, positions, 16) == 1u, "LoadSharedMacroBank with JIT failed");
    CHECK(jit.GetSlot(5u) != nullptr, "Mme64Jit failed to compile slot 5");
    CHECK(interp.Execute(5u, params, 2, read_fn, emit_fn, &rec_jit), "JIT execute failed");

    CHECK(rec_interp.log == rec_jit.log, "MME64 JIT vs Interpreter mismatch (interp=%zu jit=%zu)",
          rec_interp.log.size(), rec_jit.log.size());
    CHECK(rec_jit.log.size() == 2u && rec_jit.log[0].first == 0x200u && rec_jit.log[0].second == 123u &&
              rec_jit.log[1].first == 0x201u && rec_jit.log[1].second == 130u,
          "Unexpected MME64 emit results (got %zu: [%x=%u, %x=%u])", rec_jit.log.size(),
          rec_jit.log.size() > 0 ? rec_jit.log[0].first : 0u, rec_jit.log.size() > 0 ? rec_jit.log[0].second : 0u,
          rec_jit.log.size() > 1 ? rec_jit.log[1].first : 0u, rec_jit.log.size() > 1 ? rec_jit.log[1].second : 0u);
    // Vary predication, callback boundaries, FIFO exhaustion and both output lanes.
    for (uint32_t mode = 0; mode < 16; ++mode) {
        for (uint32_t variant = 0; variant < 4; ++variant) {
            gpu::Mme64Interpreter::EncodeInsn(le_words, true, variant == 3 ? 22 : 0, 1, 28, 29,
                                              0x1200, 5, variant == 2 ? 3 : 1);
            le_words[0] |= mode << 1;
            if (variant == 1) le_words[2] |= 4u << 28;
            for (size_t i = 0; i < 3; ++i) be_words[i] = le_words[2 - i];
            interp.AttachJit(nullptr);
            interp.Reset();
            rec_interp.log.clear();
            rec_jit.log.clear();
            const size_t count = (mode + variant) % 3;
            interp.LoadSharedMacroBank(be_words, 6, positions, 16);
            CHECK(interp.Execute(5, params, count, read_fn, emit_fn, &rec_interp), "MME interpreter");
            interp.AttachJit(&jit);
            interp.Reset();
            interp.LoadSharedMacroBank(be_words, 6, positions, 16);
            CHECK(jit.GetSlot(5) && interp.Execute(5, params, count, read_fn, emit_fn, &rec_jit) &&
                  rec_jit.log == rec_interp.log, "MME parity mode=%u variant=%u", mode, variant);
        }
    }
    std::printf("  PASS (JIT compiled %zu bytes, exact parity)\n", jit.CodeBytesUsed());
}

// A captured frame must load back identical (the capture streams into zstd with a pledged size).
void TestMframeRoundTrip() {
    {
        shader::DescriptorBindingSpec spec{};
        spec.type = 2;
        spec.handle_program = 0;
        const auto key = gpu::BindingSource(spec, {{3, 4, 5}});
        spec.binding = 27;
        spec.handle_program = 1;
        CHECK(key && key == gpu::BindingSource(spec, {{8}, {3, 4, 5}}), "compiler numbering leaked into lookup");
        CHECK(key != gpu::BindingSource(spec, {{8}, {3, 4, 6}}), "lookup bytecode change missed");
        CHECK(!gpu::BindingSource(spec, {{8}}), "invalid handle program accepted");
        spec.has_secondary = true;
        spec.sec_cbuf_offset = 8;
        CHECK(key != gpu::BindingSource(spec, {{8}, {3, 4, 5}}), "secondary lookup change missed");
    }
    constexpr uint64_t kVbCpu = 0x100000ull;
    std::vector<uint8_t> fastmem(kVbCpu + (1u << 20));
    for (size_t i = kVbCpu; i < fastmem.size(); ++i) fastmem[i] = static_cast<uint8_t>(i * 131u >> 3);
    std::vector<uint8_t> ubo(3u << 20);
    for (size_t i = 0; i < ubo.size(); ++i) ubo[i] = static_cast<uint8_t>(i * 7u);
    std::vector<gpu::PassBatch> passes(2);
    std::vector<gpu::DrawPacket> draws(3);
    std::vector<gpu::DrawResources> dres(3);
    std::vector<gpu::ComputeDispatchPacket> comps(1);
    for (auto& dr : dres) std::memset(static_cast<void*>(&dr), 0, sizeof(dr));
    dres[1].vb_valid_mask = 1u;
    dres[1].vb_gpu_va[0] = kVbCpu;
    dres[1].vb_limit_bytes[0] = 3u * 4096u;
    dres[1].has_vb_limits = true;
    draws[2].vertex_count = 77u;
    gpu::MframeCaptureInput in{};
    const std::vector<uint8_t> payload{42, 43, 44, 45};
    const std::vector<gpu::OccSpan> spans{{0, 3}};
    const std::vector<gpu::OcclusionQueryOp> queries{{0, 1, kVbCpu, false}};
    in.inline_data = &payload;
    in.occ = {&spans, &queries};
    in.texture_ranges.emplace_back(kVbCpu + 16384, 4096);
    gpu::CaptureReads observed;
    observed.MissingTexture(kVbCpu + 20480, 4097);
    observed.MissingTexture(kVbCpu + 20480, 16);
    in.reads = &observed;
    in.buffers.push_back({kVbCpu + 4094, 4, payload.data()});
    in.frame_num = 9;
    in.fastmem_base = fastmem.data();
    in.passes = &passes;
    in.draws = &draws;
    in.draw_res = &dres;
    in.computes = &comps;
    in.ubo_mapped = ubo.data();
    in.ubo_slot_start = 4096;
    in.ubo_slice_bytes = ubo.size() - 4096;
    in.translate_span = [](uint64_t gva, uint64_t* contig, void*) -> uint64_t {
        *contig = (gva >= kVbCpu && gva < kVbCpu + (1u << 20)) ? kVbCpu + (1u << 20) - gva : 0;
        return *contig ? gva : 0;
    };
    std::vector<uint8_t> blob;
    gpu::MframeData out;
    CHECK(gpu::CaptureMframeToBuffer(in, &blob) && !blob.empty(), "mframe capture failed");
    CHECK(gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out), "mframe load failed");
    CHECK(out.passes.size() == 2 && out.draws.size() == 3 && out.computes.size() == 1 && out.draws[2].vertex_count == 77u,
          "mframe arenas differ");
    CHECK(out.ubo_slice.size() == in.ubo_slice_bytes &&
              std::memcmp(out.ubo_slice.data(), ubo.data() + 4096, out.ubo_slice.size()) == 0,
          "mframe ubo slice differs");
    CHECK(out.ssbo_patches.size() == 1 && out.ssbo_patches[0].gpu_va == kVbCpu + 4094 &&
          out.ssbo_patches[0].data == payload && out.inline_data == payload &&
          out.spans.size() == 1 && out.spans[0].draw_count == 3 &&
          out.queries.size() == 1 && out.queries[0].guest_va == kVbCpu, "mframe extension lost");
    CHECK(out.pages.size() == 6 && out.pages[3].cpu_va == kVbCpu + 16384 && out.pages[0].cpu_va == kVbCpu &&
              out.pages[5].cpu_va == kVbCpu + 24576 &&
              std::memcmp(out.pages[5].data, fastmem.data() + kVbCpu + 24576, 4096) == 0 &&
              std::memcmp(out.pages[2].data, fastmem.data() + kVbCpu + 8192, 4096) == 0,
          "mframe pages differ (%zu)", out.pages.size());
    CHECK(gpu::CaptureMframeToBuffer(in, &blob, 4096) && gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out) &&
          out.pages.size() == 1 && (out.hdr.flags & gpu::kMframePageLimit), "mframe truncation not reported");
    CHECK(!gpu::LoadMframeFromBuffer(blob.data(), blob.size() - 1, &out), "truncated stream accepted");

    // Cross two chunk boundaries with incompressible recorded vertex data.
    std::vector<uint8_t> vertices((2u << 20) + 256u);
    uint32_t seed = 12345;
    for (auto& v : vertices) {
        seed ^= seed << 13;
        seed ^= seed >> 17;
        seed ^= seed << 5;
        v = static_cast<uint8_t>(seed);
    }
    in.vertex_slices.push_back({64, static_cast<uint32_t>(vertices.size()), vertices.data()});
    in.request = 7;
    blob.clear();
    in.chunk_user = &blob;
    in.send_chunk = [](void* ctx, uint32_t request, const uint8_t* data, size_t n) {
        if (request != 7 || n > (1u << 20)) return false;
        auto& dest = *static_cast<std::vector<uint8_t>*>(ctx);
        dest.insert(dest.end(), data, data + n);
        return true;
    };
    std::vector<std::vector<uint8_t>> chunks;
    CHECK(gpu::CaptureMframeChunks(in, &chunks, 4096) && chunks.empty() && blob.size() > (2u << 20) &&
          gpu::LoadMframeFromBuffer(blob.data(), blob.size(), &out) && out.hdr.version == 3 &&
          out.vertex_slices.size() == 1 && out.vertex_slices.front().data == vertices, "streamed vertices differ");
    in.request = 8;
    CHECK(!gpu::CaptureMframeChunks(in, &chunks, 4096) && chunks.empty(), "cancelled stream continued");
}

void TestTegraSwizzle() {
    std::printf("[TEST] Tegra block-linear swizzle/deswizzle round-trips...\n");
    const uint32_t bpps[] = {1, 2, 4, 8, 16};
    const uint32_t bhs[] = {1, 2, 4, 8, 16};
    const uint32_t dims[][2] = {{16, 16}, {37, 29}, {128, 64}, {256, 144}};
    uint32_t cases = 0;
    for (uint32_t bpp : bpps) {
        for (uint32_t bh : bhs) {
            for (const auto& d : dims) {
                const uint32_t w = d[0], h = d[1];
                const size_t lin_sz = static_cast<size_t>(w) * h * bpp;
                const size_t swz_sz = gpu::BlockLinearSize(w, h, bpp, bh);
                std::vector<uint8_t> src(lin_sz), swz(swz_sz, 0), dst(lin_sz, 0);
                for (size_t i = 0; i < lin_sz; ++i) {
                    src[i] = static_cast<uint8_t>((i * 131u + bpp * 17u + bh) & 0xFFu);
                }
                gpu::SwizzleBlockLinear(swz.data(), src.data(), w, h, bpp, bh);
                gpu::DeswizzleBlockLinear(dst.data(), swz.data(), w, h, bpp, bh);
                CHECK(dst == src, "Swizzle round-trip failed for %ux%u bpp=%u bh=%u", w, h, bpp, bh);
                ++cases;
            }
        }
    }
    // Subrect transfer test
    const uint32_t w = 128, h = 64, bpp = 4, bh = 8;
    const size_t swz_sz = gpu::BlockLinearSize(w, h, bpp, bh);
    std::vector<uint8_t> swz(swz_sz, 0);
    std::vector<uint8_t> patch(32 * 16 * bpp);
    for (size_t i = 0; i < patch.size(); ++i) patch[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    gpu::SwizzleSubrect(swz.data(), swz.size(), patch.data(), patch.size(), bpp, w, h, 24, 12, 32, 16, bh, 32 * bpp);
    std::vector<uint8_t> out_patch(patch.size(), 0);
    gpu::UnswizzleSubrect(out_patch.data(), out_patch.size(), swz.data(), swz.size(), bpp, w, h, 24, 12, 32, 16, bh, 32 * bpp);
    CHECK(out_patch == patch, "SwizzleSubrect/UnswizzleSubrect round-trip failed");

    // Verify GOB-sequential DeswizzleBlockLinearAligned bit-exact parity vs scalar reference
    // across both Switch 2 (maxwell_gob=false) and Maxwell (maxwell_gob=true), partial tiles & gobs_x_override.
    auto ref_deswizzle = [](uint8_t* dst, const uint8_t* src, uint32_t wb, uint32_t hb, uint32_t bpb,
                            uint32_t bh, uint32_t gx_ovr, bool maxwell) {
        const uint32_t rb = wb * bpb;
        const uint32_t min_gx = (rb + 63u) / 64u;
        const uint32_t gx = (gx_ovr >= min_gx) ? gx_ovr : min_gx;
        const size_t bs = static_cast<size_t>(bh) * 512u;
        for (uint32_t y = 0; y < hb; ++y) {
            const uint32_t gy = y >> 3, igy = y & 7u, by = gy / bh, iby = gy % bh;
            const size_t base = static_cast<size_t>(by) * gx * bs + static_cast<size_t>(iby) * 512u;
            for (uint32_t x = 0; x < rb; x += 16u) {
                const uint32_t gxi = x >> 6, igx = x & 63u;
                uint32_t off = ((igx & 32u) << 3) | ((igy & 6u) << 5) | ((igx & 16u) << 1) | ((igy & 1u) << 4) | (igx & 15u);
                if (!maxwell) {
                    const uint32_t d = ((off >> 5) ^ (off >> 6)) & 1u;
                    off ^= (d << 5) ^ (d << 6);
                }
                const uint32_t take = (rb - x) < 16u ? (rb - x) : 16u;
                std::memcpy(dst + static_cast<size_t>(y) * rb + x, src + base + static_cast<size_t>(gxi) * bs + off, take);
            }
        }
    };
    const uint32_t adims[][4] = {
        {512, 512, 16, 0},  // 2048x2048 BC6H/BC7 exact clipmap layer!
        {37, 29, 16, 0},    // partial X & Y GOBs
        {19, 13, 4, 4},     // gobs_x_override > min_gx
        {65, 17, 8, 12},    // odd widths + override
    };
    for (int maxwell = 0; maxwell < 2; ++maxwell) {
        for (uint32_t bh : {1u, 2u, 4u, 8u, 16u}) {
            for (const auto& ad : adims) {
                const uint32_t wb = ad[0], hb = ad[1], bpb = ad[2], gx_ovr = ad[3];
                const uint32_t rb = wb * bpb;
                const uint32_t min_gx = (rb + 63u) / 64u;
                const uint32_t gx = (gx_ovr >= min_gx) ? gx_ovr : min_gx;
                const uint32_t bys = (((hb + 7u) / 8u) + bh - 1u) / bh;
                std::vector<uint8_t> sbuf(static_cast<size_t>(gx) * bys * bh * 512u);
                for (size_t i = 0; i < sbuf.size(); ++i) sbuf[i] = static_cast<uint8_t>((i * 73u + maxwell * 29u + bh) & 0xFFu);
                std::vector<uint8_t> got(static_cast<size_t>(wb) * hb * bpb, 0xCC);
                std::vector<uint8_t> want(static_cast<size_t>(wb) * hb * bpb, 0xDD);
                gpu::DeswizzleBlockLinearAligned(got.data(), sbuf.data(), wb, hb, bpb, bh, gx_ovr, maxwell != 0);
                ref_deswizzle(want.data(), sbuf.data(), wb, hb, bpb, bh, gx_ovr, maxwell != 0);
                CHECK(got == want, "GOB-sequential DeswizzleBlockLinearAligned mismatch wb=%u hb=%u bpb=%u bh=%u max=%d",
                      wb, hb, bpb, bh, maxwell);
                ++cases;
            }
        }
    }
    std::printf("  PASS (%u block-linear + subrect + aligned cases)\n", cases + 1u);
}

void TestSpirvBuilderValidation() {
    std::printf("[TEST] SpirvBuilder + SPIRV-Tools validation...\n");
    shader::SpirvBuilder b;
    const uint32_t t_void = b.TypeVoid();
    const uint32_t t_fn = b.TypeFunction(t_void);
    const uint32_t fn = b.BeginMain(t_void, t_fn);
    b.SetEntryPoint(shader::SpirvBuilder::ExecFragment, fn, "main", {});
    b.SetOriginUpperLeft(fn);
    b.EndMain();
    const auto words = b.Finalize();
    std::string err;
    CHECK(ValidateSpirv(words, &err), "SpirvBuilder emitted invalid SPIR-V: %s", err.c_str());
    {
        std::vector<uint32_t> hash_spv(gpu::kSsboBlockHashSpv, gpu::kSsboBlockHashSpv + gpu::kSsboBlockHashSpvWordCount);
        std::string herr;
        CHECK(ValidateSpirv(hash_spv, &herr), "kSsboBlockHashSpv failed spirv-val: %s", herr.c_str());
    }

    // Regression test: NVN2 uniform-register base global load LDG.E.64.CONSTANT R4, [UR4 + 0x70]
    // (Ra == RZ == 0xff, words[2] = 0x0c1e8b00) must never be mis-canonicalized as desc[UR4][RZ.64].
    {
        constexpr size_t kMiniArena = 0x20000000ull; // 512 MiB sparse host slice
        void* fm_raw = mmap(nullptr, kMiniArena, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap 512 MiB test arena failed");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kCsVa = 0x10000000ull;
            const uint32_t cs_insns[3][4] = {
                {0xff047ab9u, (2u << 22), 0x00000a00u, 0x000fe200u},  // ULDC.64 UR4, c[0x2][0x0]
                {0xff047981u, 0x00007004u, 0x0c1e8b00u, 0x000ea800u}, // LDG.E.64.CONSTANT R4, [UR4 + 0x70]
                {0x0000794du, 0x00000000u, 0x03800000u, 0x000ea000u}, // EXIT
            };
            std::memcpy(fm + kCsVa, cs_insns, sizeof(cs_insns));
            uint64_t cbuf2[4] = {0x10100000ull, 0ull, 0ull, 0ull};
            auto trans = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            for (int mode = 0; mode < 2; ++mode) {
                shader::ShaderEnvContext env{};
                env.fastmem_base = fm;
                env.translate_va = trans;
                env.workgroup_size[0] = 32u;
                env.workgroup_size[1] = 1u;
                env.workgroup_size[2] = 1u;
                env.cbuf_ptrs[0][2] = reinterpret_cast<const uint8_t*>(cbuf2);
                env.cbuf_sizes[0][2] = sizeof(cbuf2);
                env.is_proprietary_driver = (mode == 0);
                const auto out = shader::CompileSwitch2ComputeToSpirv(fm, kCsVa, kCsVa, &env);
                CHECK(out.ok, "LDG [UR4+0x70] lower failed (prop=%d): %s", mode == 0 ? 1 : 0, out.error);
                std::string spv_err;
                if (out.ok) {
                    CHECK(ValidateSpirv(out.spirv, &spv_err),
                          "LDG [UR4+0x70] invalid SPIR-V (prop=%d): %s", mode == 0 ? 1 : 0, spv_err.c_str());
                }
            }
            munmap(fm_raw, kMiniArena);
        }
    }
    std::printf("  PASS (%zu SPIR-V words + SM86 LDG [UR4+0x70] regression validated cleanly)\n", words.size());
}

void TestMframeShaderSweep(const char* mframe_path) {
    std::printf("[TEST] .mframe shader sweep & spirv-val on %s...\n", mframe_path);
    gpu::MframeData mf;
    CHECK(gpu::LoadMframeFromFile(mframe_path, &mf), "Failed to load %s", mframe_path);
    CHECK(!mf.draws.empty(), "No draws to validate");
    if (mf.draws.empty()) return;

    // Sparse fastmem arena on Linux host (0 RAM touched for unmapped pages!)
    constexpr size_t kArenaSize = 0x4000000000ull; // 256 GiB virtual reservation
    void* fm_raw = mmap(nullptr, kArenaSize, PROT_READ | PROT_WRITE,
                        MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(fm_raw != MAP_FAILED, "mmap 256 GiB sparse arena failed");
    if (fm_raw == MAP_FAILED) return;
    auto* fastmem = static_cast<uint8_t*>(fm_raw);

    for (const auto& pg : mf.pages) {
        if (pg.cpu_va >= 0x100000ull && pg.cpu_va + 4096ull < kArenaSize) {
            std::memcpy(fastmem + pg.cpu_va, pg.data, 4096u);
        }
    }
    gpu::GmmuTable gmmu;
    for (const auto& m : mf.gmmu_maps) gmmu.AddMap(m, false);
    gmmu.BumpTlbEpoch();

    auto translate_cb = [](uint64_t gva, void* u) -> uint64_t {
        return static_cast<gpu::GmmuTable*>(u)->TranslateMapped(gva);
    };

    // Compile and SPIR-V validate unique (vs, fs) pairs from the captured frame!
    std::unordered_set<uint64_t> seen_pairs;
    uint32_t tested = 0, compiled_ok = 0, spv_ok = 0, spv_fail = 0;
    for (size_t di = 0; di < mf.draws.size() && tested < 64u; ++di) {
        const auto& d = mf.draws[di];
        if (d.vs_gpu_va == 0 || d.fs_gpu_va == 0) continue;
        const uint64_t key = (d.vs_gpu_va * 0x9e3779b97f4a7c15ull) ^ d.fs_gpu_va;
        if (!seen_pairs.insert(key).second) continue;

        const uint64_t vs_cpu = gmmu.TranslateMapped(d.vs_gpu_va);
        const uint64_t fs_cpu = gmmu.TranslateMapped(d.fs_gpu_va);
        if (vs_cpu < 0x100000ull || fs_cpu < 0x100000ull) continue;

        ++tested;
        shader::ShaderEnvContext env{};
        env.fastmem_base = fastmem;
        env.translate_va = translate_cb;
        env.translate_user = &gmmu;
        env.topology = d.topology;
        env.depth_zero_to_one = (d.draw_flags & (1u << 10)) != 0;
        env.y_negate = (d.draw_flags & (1u << 31)) != 0;
        uint64_t gs_va = 0;
        if (di < mf.draw_res.size()) {
            const auto& dr = mf.draw_res[di];
            env.f2i_nan_indefinite = dr.f2i_nan_indefinite;
            const uint64_t tic_cpu = dr.tic_pool_va ? gmmu.TranslateMapped(dr.tic_pool_va) : 0ull;
            if (tic_cpu >= 0x100000ull) env.tic_pool_ptr = fastmem + tic_cpu;
            env.has_vtx_attribs = true;
            std::memcpy(env.vtx_attrib_regs, dr.State().vtx_attrib_regs, sizeof(env.vtx_attrib_regs));
            if (dr.is_mesh_draw) {
                const auto& mi = dr.Mesh();
                std::memcpy(env.mesh_regs, mi.mesh_regs, sizeof(env.mesh_regs));
                const auto hdr = gmmu.TranslateMapped(mi.mesh_prim_hdr_va);
                if (hdr >= 0x100000ull && hdr <= kArenaSize - 80) env.mesh_prim_hdr_ptr = fastmem + hdr;
                const auto bundle = shader::CompileSwitch2MeshBundleToSpirv(
                    fastmem, dr.mesh_has_task ? gmmu.TranslateMapped(mi.task_gpu_va) : 0,
                    mi.task_gpu_va, gmmu.TranslateMapped(mi.mesh_gpu_va), mi.mesh_gpu_va,
                    fs_cpu, d.fs_gpu_va, &env);
                if (!bundle.ok) {
                    std::fprintf(stderr, "  mesh compile failed: %s\n", bundle.error);
                    continue;
                }
                ++compiled_ok;
                bool valid = true;
                for (auto* stage : {&bundle.task_cs_spirv, &bundle.dist_cs_spirv, &bundle.mesh_cs_spirv,
                                    &bundle.emul_vs_spirv, &bundle.fs_spirv}) {
                    std::string error;
                    if (!stage->empty() && !ValidateSpirv(*stage, &error)) {
                        std::fprintf(stderr, "  mesh validation failed: %s\n", error.c_str());
                        valid = false;
                    }
                }
                if (valid) ++spv_ok;
                else ++spv_fail;
                continue;
            }
            gs_va = dr.gs_gpu_va;
            if (dr.hle_bv_off != UINT32_MAX || dr.hle_bi_off != UINT32_MAX) {
                env.has_hle_draw_params = true;
                env.hle_cb_bank = dr.hle_cb_bank;
                env.hle_bv_off = dr.hle_bv_off;
                env.hle_bi_off = dr.hle_bi_off;
            }
        }

        const auto pair = shader::CompileSwitch2GraphicsPairToSpirv(
            fastmem, vs_cpu, d.vs_gpu_va, fs_cpu, d.fs_gpu_va, &env, gs_va ? gmmu.TranslateMapped(gs_va) : 0, gs_va);
        if (!pair.ok) {
            if (tested - compiled_ok <= 5u) std::fprintf(stderr, "  compile failed: %s\n", pair.error);
            continue;
        }
        ++compiled_ok;
        std::string verr, ferr;
        const bool vok = ValidateSpirv(pair.vs_spirv, &verr);
        const bool fok = ValidateSpirv(pair.fs_spirv, &ferr);
        if (vok && fok && (pair.gs_spirv.empty() || ValidateSpirv(pair.gs_spirv, &verr))) {
            ++spv_ok;
        } else {
            ++spv_fail;
            if (spv_fail <= 5u) {
                std::fprintf(stderr, "  spirv-val FAIL vs=0x%llx(ok=%d) fs=0x%llx(ok=%d): %s %s\n",
                             static_cast<unsigned long long>(d.vs_gpu_va), vok ? 1 : 0,
                             static_cast<unsigned long long>(d.fs_gpu_va), fok ? 1 : 0,
                             verr.c_str(), ferr.c_str());
            }
        }
    }
    munmap(fm_raw, kArenaSize);
    std::printf("  RESULT: %u unique pairs tested, %u compiled, %u spirv-val PASS, %u spirv-val FAIL\n",
                tested, compiled_ok, spv_ok, spv_fail);
    CHECK(spv_fail == 0u, "%u invalid shader pairs", spv_fail);
    CHECK(compiled_ok == tested, "%u shader pairs failed to compile", tested - compiled_ok);
    CHECK(compiled_ok > 0u, "Expected >0 shaders compiled from .mframe");
}

} // namespace

void TestNupArchiveAndRomFs() {
    std::printf("[TEST 5] NupArchive (raw + zstd) & VirtualRomFs::MountNup...\n");

    char tmp_path[96];
    std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_synth.nup", static_cast<long>(getpid()));
    // Build a valid minimal NUP v1 with 1 standalone update package:
    //   dir 0: "" (root), dir 1: "exefs", dir 2: "romfs", dir 3: "menu"
    //   file 0: "main" (raw, dummy bytes)
    //   file 1: "main.npdm" (zstd, valid META + ACI0 with synthetic program_id 0x0100000000010000)
    //   file 2: "Wheel.png" (raw, inside romfs/)
    //   file 3: "Banner.jpg" (zstd, inside romfs/menu/)
    std::vector<uint8_t> npdm(0x98, 0);
    std::memcpy(npdm.data(), "META", 4);
    npdm[0x0E] = 44;
    const uint32_t aci_off = 0x80, aci_sz = 0x18;
    std::memcpy(npdm.data() + 0x70, &aci_off, 4);
    std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
    std::memcpy(npdm.data() + 0x80, "ACI0", 4);
    const uint64_t tid = 0x0100000000010000ull;
    std::memcpy(npdm.data() + 0x90, &tid, 8);

    std::vector<uint8_t> f_main(256, 0x5Au);
    std::vector<uint8_t> f_raw(4096);
    for (size_t i = 0; i < f_raw.size(); ++i) f_raw[i] = static_cast<uint8_t>((i * 37u + 11u) & 0xFFu);
    std::vector<uint8_t> f_comp(8192);
    for (size_t i = 0; i < f_comp.size(); ++i) f_comp[i] = static_cast<uint8_t>((i / 17u) ^ (i & 7u));

    auto compress_zstd = [](const std::vector<uint8_t>& src) {
        std::vector<uint8_t> dst(ZSTD_compressBound(src.size()));
        const size_t n = ZSTD_compress(dst.data(), dst.size(), src.data(), src.size(), 1);
        dst.resize(ZSTD_isError(n) ? 0 : n);
        return dst;
    };
    const auto npdm_z = compress_zstd(npdm);
    const auto comp_z = compress_zstd(f_comp);
    CHECK(!npdm_z.empty() && !comp_z.empty(), "zstd compress for synth NUP failed");

    // String pool
    std::string pool;
    auto add_str = [&](const char* s) -> std::pair<uint32_t, uint32_t> {
        const uint32_t o = static_cast<uint32_t>(pool.size());
        const uint32_t l = static_cast<uint32_t>(std::strlen(s));
        pool.append(s, l);
        return {o, l};
    };
    const auto s_root = add_str("");
    const auto s_exefs = add_str("exefs");
    const auto s_romfs = add_str("romfs");
    const auto s_sub = add_str("menu");
    const auto s_main = add_str("main");
    const auto s_npdm = add_str("main.npdm");
    const auto s_raw = add_str("Wheel.png");
    const auto s_comp = add_str("Banner.jpg");

    // Children array (dir_count = 4, so file i is 4 + i):
    // dir 0 (""): [1, 2]
    // dir 1 ("exefs"): [4, 5]
    // dir 2 ("romfs"): [3, 6]
    // dir 3 ("menu"): [7]
    const uint32_t kids[] = {1, 2, 4, 5, 3, 6, 7};

    const uint64_t toc_off = 0x80;
    const uint64_t needed = 0x30 + 1 * 0x40 + 4 * 0x18 + 4 * 0x50;
    const uint64_t kids_bytes = sizeof(kids);
    const uint64_t pool_off = needed + kids_bytes;
    const uint64_t toc_size = pool_off + pool.size();
    const uint64_t blob_off = (toc_off + toc_size + 15u) & ~15ull;

    auto align16 = [](uint64_t v) { return (v + 15u) & ~15ull; };
    const uint64_t e0 = blob_off;
    const uint64_t e1 = align16(e0 + f_main.size());
    const uint64_t e2 = align16(e1 + npdm_z.size());
    const uint64_t e3 = align16(e2 + f_raw.size());
    const uint64_t meta_off = align16(e3 + comp_z.size());
    std::vector<uint8_t> meta_blk;
    auto push_tlv = [&](uint16_t tp, const void* dat, uint32_t sz) {
        const size_t base = meta_blk.size();
        meta_blk.resize(base + 8u + sz, 0);
        std::memcpy(meta_blk.data() + base, &tp, 2);
        std::memcpy(meta_blk.data() + base + 4, &sz, 4);
        if (sz > 0) std::memcpy(meta_blk.data() + base + 8, dat, sz);
    };
    const uint8_t fake_jpg[] = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x10, 'J', 'F', 'I', 'F', 0x00, 0x01};
    const char* meta_title = "Synthetic NX2 Title";
    const char* meta_pub = "Test Publisher";
    std::vector<uint8_t> control(0x4000);
    constexpr uint32_t language_flags = (1u << 9) | (1u << 17);
    std::memcpy(control.data() + 0x302c, &language_flags, 4);
    push_tlv(0x0002u, control.data(), static_cast<uint32_t>(control.size()));
    push_tlv(0x0003u, fake_jpg, sizeof(fake_jpg));
    push_tlv(0x0005u, meta_title, static_cast<uint32_t>(std::strlen(meta_title)));
    push_tlv(0x0006u, meta_pub, static_cast<uint32_t>(std::strlen(meta_pub)));
    const uint32_t meta_sz = static_cast<uint32_t>(meta_blk.size());
    const uint64_t total_sz = align16(meta_off + meta_sz);

    std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0);
    // Superblock
    std::memcpy(img.data() + 0x00, "NUP\x01", 4);
    const uint16_t hsz = 0x80, hver = 1;
    std::memcpy(img.data() + 0x04, &hsz, 2);
    std::memcpy(img.data() + 0x06, &hver, 2);
    std::memcpy(img.data() + 0x08, &toc_off, 8);
    std::memcpy(img.data() + 0x10, &toc_size, 8);
    std::memcpy(img.data() + 0x38, &blob_off, 8);
    std::memcpy(img.data() + 0x40, &total_sz, 8);
    const uint32_t pcnt = 1;
    std::memcpy(img.data() + 0x48, &pcnt, 4);

    // TOC
    uint8_t* t = img.data() + toc_off;
    const uint32_t tmagic = 0x01434F54u;
    const uint64_t dcnt = 4, fcnt = 4, psz = pool.size();
    std::memcpy(t + 0x00, &tmagic, 4);
    std::memcpy(t + 0x04, &pcnt, 4);
    std::memcpy(t + 0x08, &dcnt, 8);
    std::memcpy(t + 0x10, &fcnt, 8);
    std::memcpy(t + 0x18, &pool_off, 8);
    std::memcpy(t + 0x20, &psz, 8);

    size_t pos = 0x30;
    // Package 0 (standalone update)
    const uint32_t rdir = 0, edir = 1, rfdir = 2, pver = 0x20000;
    std::memcpy(t + pos + 0x00, &tid, 8);
    std::memcpy(t + pos + 0x08, &rdir, 4);
    std::memcpy(t + pos + 0x0C, &edir, 4);
    std::memcpy(t + pos + 0x10, &rfdir, 4);
    std::memcpy(t + pos + 0x14, &pver, 4);
    t[pos + 0x18] = loader::NupArchive::kPkgUpdate;
    t[pos + 0x19] = loader::NupArchive::kFlagStandaloneUpdate;
    std::memcpy(t + pos + 0x20, &meta_off, 8);
    std::memcpy(t + pos + 0x28, &meta_sz, 4);
    pos += 0x40;

    auto put_dir = [&](std::pair<uint32_t, uint32_t> nm, uint32_t fc, uint32_t cc) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &fc, 4);
        std::memcpy(t + pos + 0x0C, &cc, 4);
        pos += 0x18;
    };
    put_dir(s_root, 0, 2);
    put_dir(s_exefs, 2, 2);
    put_dir(s_romfs, 4, 2);
    put_dir(s_sub, 6, 1);

    auto put_file = [&](std::pair<uint32_t, uint32_t> nm, uint64_t sz, uint64_t eo, uint64_t esz, uint8_t codec) {
        std::memcpy(t + pos + 0x00, &nm.first, 4);
        std::memcpy(t + pos + 0x04, &nm.second, 4);
        std::memcpy(t + pos + 0x08, &sz, 8);
        std::memcpy(t + pos + 0x10, &eo, 8);
        std::memcpy(t + pos + 0x18, &esz, 8);
        t[pos + 0x40] = codec;
        pos += 0x50;
    };
    put_file(s_main, f_main.size(), e0, f_main.size(), 0);
    put_file(s_npdm, npdm.size(), e1, npdm_z.size(), 1);
    put_file(s_raw, f_raw.size(), e2, f_raw.size(), 0);
    put_file(s_comp, f_comp.size(), e3, comp_z.size(), 1);

    std::memcpy(t + pos, kids, sizeof(kids));
    std::memcpy(t + pool_off, pool.data(), pool.size());

    std::memcpy(img.data() + e0, f_main.data(), f_main.size());
    std::memcpy(img.data() + e1, npdm_z.data(), npdm_z.size());
    std::memcpy(img.data() + e2, f_raw.data(), f_raw.size());
    std::memcpy(img.data() + e3, comp_z.data(), comp_z.size());
    std::memcpy(img.data() + meta_off, meta_blk.data(), meta_blk.size());

    FILE* fp = std::fopen(tmp_path, "wb");
    CHECK(fp != nullptr, "fopen synth NUP failed");
    if (fp) {
        std::fwrite(img.data(), 1, img.size(), fp);
        std::fclose(fp);
    }

    uint64_t probed_tid = 0;
    CHECK(loader::NupArchive::ProbeQuick(tmp_path, &probed_tid), "NupArchive::ProbeQuick failed");
    CHECK(probed_tid == tid, "ProbeQuick tid mismatch");

    loader::NupArchive::NupMetadata nmeta{};
    loader::DisplayImages images;
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images), "NupArchive::ProbeMetadata failed");
    CHECK(images.Complete() && images.logo.offset == e2 && images.logo.size == f_raw.size() &&
          !images.logo.zstd && images.logo.stored == f_raw.size(), "embedded raw logo location");
    CHECK(images.background.offset == e3 && images.background.size == f_comp.size() &&
          images.background.zstd && images.background.stored == comp_z.size(), "embedded compressed banner location");
    CHECK(nmeta.program_id == tid, "ProbeMetadata program_id mismatch");
    CHECK(nmeta.title == meta_title, "ProbeMetadata title mismatch");
    CHECK(nmeta.publisher == meta_pub, "ProbeMetadata publisher mismatch");
    CHECK(nmeta.icon_bytes.size() == sizeof(fake_jpg) &&
              std::memcmp(nmeta.icon_bytes.data(), fake_jpg, sizeof(fake_jpg)) == 0,
          "ProbeMetadata icon_bytes mismatch");

    loader::NupArchive nup;
    CHECK(nup.Open(tmp_path), "NupArchive::Open failed");
    CHECK(nup.Selected().supported_languages == language_flags, "NUP control language mask at launch");
    CHECK(nup.Selected().program_id == tid, "Selected program_id mismatch");

    std::vector<uint8_t> got_npdm;
    const uint32_t npdm_idx = nup.FindChildFile(nup.Selected().exefs_dir, "main.npdm");
    CHECK(npdm_idx != UINT32_MAX && nup.ReadFileAll(npdm_idx, got_npdm) && got_npdm == npdm,
          "NupArchive ReadFileAll(main.npdm) mismatch");

    loader::VirtualRomFs vromfs;
    CHECK(vromfs.MountNup(&nup), "VirtualRomFs::MountNup failed");
    CHECK(vromfs.FileCount() == 2u && vromfs.DirCount() == 2u, "VirtualRomFs counts mismatch");

    // Read Wheel.png (at 0x200) and Banner.jpg (16B-aligned after Wheel.png) through VirtualRomFs!
    std::vector<uint8_t> got_raw(f_raw.size(), 0);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == f_raw.size() && got_raw == f_raw,
          "VirtualRomFs::Read(Wheel.png) mismatch");

    std::vector<uint8_t> got_comp(f_comp.size(), 0);
    const uint64_t comp_ofs = 0x200 + f_raw.size();
    CHECK(vromfs.Read(comp_ofs, got_comp.data(), got_comp.size()) == f_comp.size() && got_comp == f_comp,
          "VirtualRomFs::Read(Banner.jpg) mismatch");

    // Partial sub-range read across middle of zstd member
    std::vector<uint8_t> mid(500, 0);
    CHECK(vromfs.Read(comp_ofs + 1234, mid.data(), mid.size()) == mid.size() &&
              std::memcmp(mid.data(), f_comp.data() + 1234, mid.size()) == 0,
          "VirtualRomFs::Read(Banner.jpg subrange) mismatch");

    // A short/failed physical read is different from virtual alignment padding.
    // Leave the destination suffix intact so a staged guest write can preserve it.
    CHECK(::truncate(tmp_path, static_cast<off_t>(e2 + 123)) == 0, "truncate synthetic extent failed");
    CHECK(loader::NupArchive::ProbeMetadata(tmp_path, nmeta, &images) &&
          !images.logo && !images.background, "truncated images must be ignored");
    std::fill(got_raw.begin(), got_raw.end(), 0xe7);
    CHECK(vromfs.Read(0x200, got_raw.data(), got_raw.size()) == 123 &&
          std::memcmp(got_raw.data(), f_raw.data(), 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "short read changed unread suffix");
    CHECK(vromfs.Read(0x200 + 123, got_raw.data() + 123, got_raw.size() - 123) == 0 &&
          std::all_of(got_raw.begin() + 123, got_raw.end(), [](uint8_t v) { return v == 0xe7; }),
          "failed read changed destination");

    vromfs.Unmount();
    nup.Close();
    ::unlink(tmp_path);
}

void TestPhase2ShaderRecompilerPorts() {
    std::printf("[TEST] Phase 2 SM86 shader_recompiler ports (AL2P, TEX 5-op, SGXT, FSEL, FRND.F16, I2F, SHF.W.HI, F2I, const-prop)...\n");
    using Shader::Ampere::Instruction;
    using Shader::Ampere::LowerToMaxwell;

    constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
    constexpr Instruction kNop{{0x00007918u, 0u, 0u, 0u}};

    // #3340: AL2P R16, R7, 0xbc + ALD.PHYS + AST.PHYS
    {
        constexpr Instruction kAl2p{{0x07107920u, 0x0000bc00u, 0u, 0x000e3000u}};
        const auto lowered = LowerToMaxwell(std::array{kAl2p, kExit});
        CHECK(static_cast<bool>(lowered), "AL2P lower failed: %.*s", static_cast<int>(lowered.error.size()), lowered.error.data());
        if (lowered) {
            CHECK(lowered.instructions.size() == 2u &&
                      lowered.instructions[0] == (0xefa0000000070000ull | 16ull | (7ull << 8) | (0xbcull << 20)),
                  "AL2P lowered word mismatch: 0x%016llx",
                  static_cast<unsigned long long>(lowered.instructions[0]));
        }
        // ALD.PHYS R4, a[R16 + 0], RZ (4 components; AL2P already added offset into R16)
        constexpr Instruction kAldPhys{{0x7321u | (4u << 16) | (16u << 24), 0xffu,
                                        (3u << 10) | (1u << 13), 0u}};
        const auto ald_ok = LowerToMaxwell(std::array{kAl2p, kAldPhys, kExit});
        CHECK(static_cast<bool>(ald_ok), "ALD.PHYS lower failed: %.*s", static_cast<int>(ald_ok.error.size()), ald_ok.error.data());
    }

    // #3342: closing self-branch after predicated exit, uniform FSEL (0xc08), RED.E U32/U64,
    // 5-operand TEX.LL.DC.ARRAY_2D + uniform-bank guard, and register SGXT (0x21a)
    {
        constexpr Instruction kPredExit{{0x094du, 0u, 0x03800000u, 0u}};
        constexpr Instruction kLoopBack{{0x7947u, 0xffffffd0u, 0x0383ffffu, 0u}};
        constexpr Instruction kSelfBranch{{0x7947u, 0xfffffff0u, 0x0383ffffu, 0u}};
        const auto loop_ok = LowerToMaxwell(std::array{kNop, kPredExit, kLoopBack, kSelfBranch, kNop});
        CHECK(static_cast<bool>(loop_ok) && loop_ok.source_size == 4u * sizeof(Instruction),
              "closing self-branch capture failed: %.*s (sz=%u)", static_cast<int>(loop_ok.error.size()), loop_ok.error.data(), loop_ok.source_size);

        constexpr Instruction kFselUr{{0x20207c08u, 0x00000005u, 0x08800000u, 0x000fca00u}};
        const auto fsel_ok = LowerToMaxwell(std::array{kFselUr, kExit});
        CHECK(static_cast<bool>(fsel_ok), "FSEL uniform 0xc08 failed: %.*s", static_cast<int>(fsel_ok.error.size()), fsel_ok.error.data());

        constexpr Instruction kRedU32Rz{{0x0cff798eu, 0x000000ffu, 0x0190e100u, 0x000fea00u}};
        constexpr Instruction kRedU64Rz{{0x0cff798eu, 0x000000ffu, 0x0010e500u, 0x000fea00u}};
        CHECK(static_cast<bool>(LowerToMaxwell(std::array{kRedU32Rz, kExit})), "RED.E.U32 RZ failed");
        CHECK(!static_cast<bool>(LowerToMaxwell(std::array{kRedU64Rz, kExit})), "RED.E.U64 RZ must reject");

        auto make_tex5 = [](uint32_t rb) {
            return Instruction{{0x04007b60u, 0xa0000000u | rb, 0x010e41ffu, 0x000fea00u}};
        };
        CHECK(static_cast<bool>(LowerToMaxwell(std::array{kFselUr, make_tex5(214u), kExit})),
              "5-operand TEX.LL.DC.ARRAY_2D (Rb=214) failed");
        CHECK(!static_cast<bool>(LowerToMaxwell(std::array{kFselUr, make_tex5(215u), kExit})),
              "5-operand TEX.LL.DC.ARRAY_2D (Rb=215 colliding with UR0) must reject");

        constexpr Instruction kSgxt{{0x1510721au, 16u, 0u, 0u}};
        CHECK(static_cast<bool>(LowerToMaxwell(std::array{kSgxt, kExit})), "SGXT 0x21a failed");
    }

    // #3362: FRND.F16 floor/ceil
    {
        constexpr Instruction kFloorF16{{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}};
        constexpr Instruction kCeilF16{{0x000e7307u, 0x00000006u, 0x00108800u, 0x001e3000u}};
        CHECK(static_cast<bool>(LowerToMaxwell(std::array{kFloorF16, kCeilF16, kExit})),
              "FRND.F16 RM/RP lowering failed");
    }

    // #3376: I2F.F16.U16 (.H0 and .H1)
    {
        constexpr Instruction kI2fH0{{0x00287306u, 0x00000028u, 0x00100800u, 0x000fe200u}};
        constexpr Instruction kI2fH1{{0x00287306u, 0x10000028u, 0x00100800u, 0x000fe200u}};
        const auto l0 = LowerToMaxwell(std::array{kI2fH0, kExit});
        const auto l1 = LowerToMaxwell(std::array{kI2fH1, kExit});
        CHECK(static_cast<bool>(l0) && l0.instructions[0] == 0x5cb8000002870528ull, "I2F.F16.U16 .H0 mismatch");
        CHECK(static_cast<bool>(l1) && l1.instructions[0] == 0x5cb8040002870528ull, "I2F.F16.U16 .H1 mismatch");
    }

    // #3484: SHF.R.U32.W.HI wrap & clamp + end-to-end SPIR-V validation (also hits #2991 & #3468)
    {
        constexpr Instruction kShfWrap{{0xff0c7819u, 33u, 0x00011e0cu, 0x008fc800u}};
        constexpr Instruction kShfClamp{{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}};
        const auto lw = LowerToMaxwell(std::array{kShfWrap, kExit});
        const auto lc = LowerToMaxwell(std::array{kShfClamp, kExit});
        CHECK(static_cast<bool>(lw) && lw.instructions[0] == 0x3828000000170c0cull, "SHF.R.U32.W.HI wrap mismatch");
        CHECK(static_cast<bool>(lc) && lc.instructions[0] == 0x3828000002070c0cull, "SHF.R.U32.W.HI clamp mismatch");

        // Compile an SM86 compute shader exercising SHF.R.S32 by >=32 (#2991) + FRND.F16 + I2F + EXIT -> spirv-val!
        constexpr size_t kArenaSz = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap SM86 test arena failed");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kCsVa = 0x10000000ull;
            // MOV R12, 0x80000001; SHF.R.U32.C.HI R12, RZ, 32, R12 (#3484+#2991 const prop >=32);
            // I2F.F16.U16 R6, R12; FRND.F16.RM R14, R6; EXIT
            const Instruction prog[] = {
                {{0x000c7802u, 0x80000001u, 0x00000f00u, 0x000fe200u}},
                {{0xff0c7819u, 32u, 0x0001160cu, 0x008fc800u}},
                {{0x00067306u, 0x0000000cu, 0x00100800u, 0x000fe200u}},
                {{0x000e7307u, 0x00000006u, 0x00104800u, 0x001e3000u}},
                kExit,
            };
            std::memcpy(fm + kCsVa, prog, sizeof(prog));
            shader::ShaderEnvContext env{};
            env.fastmem_base = fm;
            env.translate_va = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            env.workgroup_size[0] = 32u;
            env.workgroup_size[1] = 1u;
            env.workgroup_size[2] = 1u;
            const auto out = shader::CompileSwitch2ComputeToSpirv(fm, kCsVa, kCsVa, &env);
            CHECK(out.ok, "SM86 Phase 2 SPIR-V compile failed: %s", out.error);
            if (out.ok) {
                std::string serr;
                CHECK(ValidateSpirv(out.spirv, &serr), "SM86 Phase 2 SPIR-V invalid: %s", serr.c_str());
            }
            munmap(fm_raw, kArenaSz);
        }
    }
    std::printf("  PASS (Phase 2 SM86 lowering + SPIR-V validation OK)\n");
}

void TestPhase2NupVdecAndNativeOrder() {
    std::printf("[TEST] Phase 2 NPDM S2 ACID, Switch 2 Edition NUP layering, and VDEC clock re-anchor...\n");

    auto make_npdm = [](uint64_t tid, bool is_s2) {
        std::vector<uint8_t> npdm(is_s2 ? 0x420u : 0x320u, 0u);
        std::memcpy(npdm.data(), "META", 4);
        npdm[0x0Eu] = 44u;
        const uint32_t aci_off = 0x80u, aci_sz = 0x18u;
        std::memcpy(npdm.data() + 0x70, &aci_off, 4);
        std::memcpy(npdm.data() + 0x74, &aci_sz, 4);
        std::memcpy(npdm.data() + 0x80, "ACI0", 4);
        std::memcpy(npdm.data() + 0x90, &tid, 8);
        if (is_s2) {
            const uint32_t acid_off = 0x100u, acid_sz = 0x320u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x300, "ACID", 4);
        } else {
            const uint32_t acid_off = 0x100u, acid_sz = 0x220u;
            std::memcpy(npdm.data() + 0x78, &acid_off, 4);
            std::memcpy(npdm.data() + 0x7C, &acid_sz, 4);
            std::memcpy(npdm.data() + 0x100 + 0x200, "ACID", 4);
        }
        return npdm;
    };

    // 1. NPDM Switch 1 vs Switch 2 ACID detection (#3157)
    {
        const auto n1 = make_npdm(0x0100000000020000ull, false);
        const auto n2 = make_npdm(0x0400000000020001ull, true);
        const auto i1 = loader::ParseNpdmBuffer(n1.data(), n1.size());
        const auto i2 = loader::ParseNpdmBuffer(n2.data(), n2.size());
        CHECK(i1.ok && !i1.is_switch2 && i1.program_id == 0x0100000000020000ull,
              "Switch 1 NPDM parse mismatch");
        CHECK(i2.ok && i2.is_switch2 && i2.program_id == 0x0400000000020001ull,
              "Switch 2 NPDM parse mismatch");
    }

    // 2. Switch 2 Edition NUP: Base (S1) + Update with exefs_dir -> program/1/exefs & romfs_dir=UINT32_MAX (#3272a)
    //    + Upgrade Pack kPkgAddon (#3157) -> 3-layer merged VirtualRomFs!
    {
        char tmp_path[96];
        std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_s2e.nup", static_cast<long>(getpid()));
        constexpr uint64_t kBaseTid = 0x0100000000020000ull;
        constexpr uint64_t kEdTid = 0x0400000000020001ull;
        constexpr uint64_t kUpgTid = 0x0100000000021001ull;
        const auto npdm_s1 = make_npdm(kBaseTid, false);
        const auto npdm_s2 = make_npdm(kEdTid, true);
        const std::vector<uint8_t> f_main(64, 0x42u);
        const std::string s_base_only = "BASE_ONLY_DATA";
        const std::string s_shared_base = "SHARED_V1";
        const std::string s_shared_ed = "SHARED_V2";
        const std::string s_shared_upg = "SHARED_V3_UPGRADE";
        const std::string s_ed_only = "EDITION_ONLY";
        const std::string s_upg_only = "UPGRADE_ONLY";

        struct FileRec { std::string name; std::vector<uint8_t> data; };
        struct DirRec { std::string name; std::vector<uint32_t> kids; };
        struct PkgRec { uint64_t tid; uint32_t rdir, edir, rfdir, ver; uint8_t kind, flags; };

        std::vector<DirRec> dirs;
        std::vector<FileRec> files;
        auto add_dir = [&](const char* nm) -> uint32_t {
            dirs.push_back({nm, {}});
            return static_cast<uint32_t>(dirs.size() - 1u);
        };
        auto add_file_s = [&](const char* nm, const std::string& s) -> uint32_t {
            files.push_back({nm, std::vector<uint8_t>(s.begin(), s.end())});
            return static_cast<uint32_t>(files.size() - 1u);
        };
        auto add_file_v = [&](const char* nm, const std::vector<uint8_t>& v) -> uint32_t {
            files.push_back({nm, v});
            return static_cast<uint32_t>(files.size() - 1u);
        };

        // Pkg 0 (Base): root(0) -> exefs(1), romfs(2)
        const uint32_t d_p0_root = add_dir("");
        const uint32_t d_p0_exefs = add_dir("exefs");
        const uint32_t d_p0_romfs = add_dir("romfs");
        // Pkg 1 (Update): root(3) -> program(4) -> 1(5) -> exefs(6), romfs(7)
        const uint32_t d_p1_root = add_dir("");
        const uint32_t d_p1_prog = add_dir("program");
        const uint32_t d_p1_one = add_dir("1");
        const uint32_t d_p1_exefs = add_dir("exefs");
        const uint32_t d_p1_romfs = add_dir("romfs");
        // Pkg 2 (Upgrade Pack Addon): root(8) -> romfs(9)
        const uint32_t d_p2_root = add_dir("");
        const uint32_t d_p2_romfs = add_dir("romfs");

        const uint32_t f0 = add_file_v("main", f_main);
        const uint32_t f1 = add_file_v("main.npdm", npdm_s1);
        const uint32_t f2 = add_file_s("base.txt", s_base_only);
        const uint32_t f3 = add_file_s("shared.txt", s_shared_base);
        const uint32_t f4 = add_file_v("main", f_main);
        const uint32_t f5 = add_file_v("main.npdm", npdm_s2);
        const uint32_t f6 = add_file_s("shared.txt", s_shared_ed);
        const uint32_t f7 = add_file_s("ed.txt", s_ed_only);
        const uint32_t f8 = add_file_s("shared.txt", s_shared_upg);
        const uint32_t f9 = add_file_s("pack.Nin_Ounce.bin", s_upg_only);

        const uint32_t dc = static_cast<uint32_t>(dirs.size());
        dirs[d_p0_root].kids = {d_p0_exefs, d_p0_romfs};
        dirs[d_p0_exefs].kids = {dc + f0, dc + f1};
        dirs[d_p0_romfs].kids = {dc + f2, dc + f3};
        dirs[d_p1_root].kids = {d_p1_prog};
        dirs[d_p1_prog].kids = {d_p1_one};
        dirs[d_p1_one].kids = {d_p1_exefs, d_p1_romfs};
        dirs[d_p1_exefs].kids = {dc + f4, dc + f5};
        dirs[d_p1_romfs].kids = {dc + f6, dc + f7};
        dirs[d_p2_root].kids = {d_p2_romfs};
        dirs[d_p2_romfs].kids = {dc + f8, dc + f9};

        const std::vector<PkgRec> pkgs = {
            {kBaseTid, d_p0_root, d_p0_exefs, d_p0_romfs, 0u, loader::NupArchive::kPkgBase, 0u},
            // #3272a: exefs_dir points directly to program/1/exefs while romfs_dir is UINT32_MAX!
            {kEdTid, d_p1_root, d_p1_exefs, UINT32_MAX, 0x10000u, loader::NupArchive::kPkgUpdate, 0u},
            {kUpgTid, d_p2_root, UINT32_MAX, d_p2_romfs, 0x10000u, loader::NupArchive::kPkgAddon, 0u},
        };

        std::string pool;
        auto add_str = [&](const std::string& s) -> std::pair<uint32_t, uint32_t> {
            const uint32_t o = static_cast<uint32_t>(pool.size());
            pool.append(s);
            return {o, static_cast<uint32_t>(s.size())};
        };
        std::vector<std::pair<uint32_t, uint32_t>> dnames, fnames;
        for (const auto& d : dirs) dnames.push_back(add_str(d.name));
        for (const auto& f : files) fnames.push_back(add_str(f.name));
        std::vector<uint32_t> kids_flat;
        std::vector<std::pair<uint32_t, uint32_t>> dir_kid_spans;
        for (const auto& d : dirs) {
            dir_kid_spans.push_back({static_cast<uint32_t>(kids_flat.size()), static_cast<uint32_t>(d.kids.size())});
            kids_flat.insert(kids_flat.end(), d.kids.begin(), d.kids.end());
        }
        auto align16 = [](uint64_t v) { return (v + 15ull) & ~15ull; };
        const uint64_t toc_off = 0x80ull;
        const uint64_t fixed_sz = 0x30ull + pkgs.size() * 0x40ull + dirs.size() * 0x18ull + files.size() * 0x50ull;
        const uint64_t pool_off = fixed_sz + kids_flat.size() * 4ull;
        const uint64_t toc_size = pool_off + pool.size();
        const uint64_t blob_off = align16(toc_off + toc_size);
        std::vector<uint64_t> foffs;
        uint64_t cur = blob_off;
        for (const auto& f : files) {
            foffs.push_back(cur);
            cur = align16(cur + f.data.size());
        }
        const uint64_t total_sz = cur;
        std::vector<uint8_t> img(static_cast<size_t>(total_sz), 0u);
        std::memcpy(img.data(), "NUP\x01", 4);
        const uint16_t hsz = 0x80u, hver = 1u;
        const uint32_t pcnt = static_cast<uint32_t>(pkgs.size());
        std::memcpy(img.data() + 0x04, &hsz, 2);
        std::memcpy(img.data() + 0x06, &hver, 2);
        std::memcpy(img.data() + 0x08, &toc_off, 8);
        std::memcpy(img.data() + 0x10, &toc_size, 8);
        std::memcpy(img.data() + 0x38, &blob_off, 8);
        std::memcpy(img.data() + 0x40, &total_sz, 8);
        std::memcpy(img.data() + 0x48, &pcnt, 4);

        uint8_t* t = img.data() + toc_off;
        const uint32_t tmagic = 0x01434F54u;
        const uint64_t dcnt64 = dirs.size(), fcnt64 = files.size(), psz64 = pool.size();
        std::memcpy(t + 0x00, &tmagic, 4);
        std::memcpy(t + 0x04, &pcnt, 4);
        std::memcpy(t + 0x08, &dcnt64, 8);
        std::memcpy(t + 0x10, &fcnt64, 8);
        std::memcpy(t + 0x18, &pool_off, 8);
        std::memcpy(t + 0x20, &psz64, 8);
        size_t pos = 0x30u;
        for (const auto& p : pkgs) {
            std::memcpy(t + pos + 0x00, &p.tid, 8);
            std::memcpy(t + pos + 0x08, &p.rdir, 4);
            std::memcpy(t + pos + 0x0C, &p.edir, 4);
            std::memcpy(t + pos + 0x10, &p.rfdir, 4);
            std::memcpy(t + pos + 0x14, &p.ver, 4);
            t[pos + 0x18] = p.kind;
            t[pos + 0x19] = p.flags;
            pos += 0x40u;
        }
        for (size_t i = 0; i < dirs.size(); ++i) {
            std::memcpy(t + pos + 0x00, &dnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &dnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &dir_kid_spans[i].first, 4);
            std::memcpy(t + pos + 0x0C, &dir_kid_spans[i].second, 4);
            pos += 0x18u;
        }
        for (size_t i = 0; i < files.size(); ++i) {
            const uint64_t sz = files[i].data.size();
            std::memcpy(t + pos + 0x00, &fnames[i].first, 4);
            std::memcpy(t + pos + 0x04, &fnames[i].second, 4);
            std::memcpy(t + pos + 0x08, &sz, 8);
            std::memcpy(t + pos + 0x10, &foffs[i], 8);
            std::memcpy(t + pos + 0x18, &sz, 8);
            t[pos + 0x40] = 0u;
            pos += 0x50u;
            std::memcpy(img.data() + foffs[i], files[i].data.data(), files[i].data.size());
        }
        std::memcpy(t + pos, kids_flat.data(), kids_flat.size() * 4u);
        std::memcpy(t + pool_off, pool.data(), pool.size());

        FILE* fp = std::fopen(tmp_path, "wb");
        CHECK(fp != nullptr, "fopen S2E synth NUP failed");
        if (fp) {
            std::fwrite(img.data(), 1, img.size(), fp);
            std::fclose(fp);
        }
        loader::NupArchive nup;
        CHECK(nup.Open(tmp_path), "S2E NupArchive::Open failed");
        CHECK(nup.Selected().program_id == kEdTid, "S2E program_id mismatch: 0x%016llx",
              static_cast<unsigned long long>(nup.Selected().program_id));
        CHECK(nup.Selected().romfs_layers.size() == 3u, "S2E expected 3 RomFS layers, got %zu",
              nup.Selected().romfs_layers.size());
        loader::VirtualRomFs vrom;
        CHECK(vrom.MountNup(&nup), "S2E VirtualRomFs::MountNup failed");
        // Expect 4 unique files: base.txt, ed.txt, shared.txt (upgraded), upg.txt!
        CHECK(vrom.FileCount() == 4u, "S2E merged FileCount mismatch: %zu", vrom.FileCount());
        // Read entire virtual image and verify the upgraded shared.txt payload won over base/ed!
        std::vector<uint8_t> all_rom(static_cast<size_t>(vrom.TotalSize()), 0u);
        CHECK(vrom.Read(0u, all_rom.data(), all_rom.size()) == all_rom.size(), "S2E VirtualRomFs full read failed");
        const std::string blob_str(reinterpret_cast<const char*>(all_rom.data()), all_rom.size());
        CHECK(blob_str.find(s_base_only) != std::string::npos, "S2E missing base.txt");
        CHECK(blob_str.find(s_ed_only) != std::string::npos, "S2E missing program/1/romfs/ed.txt");
        CHECK(blob_str.find(s_upg_only) != std::string::npos, "S2E missing addon pack.Nin_Ounce.bin");
        // Layer order: Base -> Upgrade Pack -> Embedded Edition program/1/romfs (highest precedence)
        CHECK(blob_str.find(s_shared_ed) != std::string::npos, "S2E embedded program/1/romfs should override shared.txt");
        CHECK(blob_str.find(s_shared_base) == std::string::npos && blob_str.find(s_shared_upg) == std::string::npos,
              "S2E older shared.txt should be shadowed by embedded edition romfs");
        vrom.Unmount();
        nup.Close();
        ::unlink(tmp_path);
    }

    // 3. #3134 + #3355b: Nx2VideoEngine held-release clock re-anchor (must not drop next frame after pause)
    {
        video::Nx2VideoEngine vdec;
        vdec.Init(
            [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
                out->image_id = id;
                out->width = 64u;
                out->height = 64u;
                out->pitch = 64u;
                out->size = 64u * 64u;
                return true;
            },
            nullptr, nullptr, nullptr);
        const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
        vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
        vdec.Start();
        vdec.RegisterOrReleaseBuffer(1u, false, 1u);
        uint64_t sid = 0u;
        const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 0ull, false, &sid), "vdec submit 0");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 33333ull, false, &sid), "vdec submit 1");
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), 66666ull, false, &sid), "vdec submit 2");

        video::VdecOutputInfo o0{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o0, 1u); ++i) usleep(2000);
        CHECK(o0.image == 1u && o0.pts_us == 0ull, "vdec frame 0 mismatch (img=%u pts=%llu)",
              o0.image, static_cast<unsigned long long>(o0.pts_us));
        // Hold buffer 1 for 70 ms (> 1.5 * 33.3 ms) and > 2 presents, then release at present 10 -> re-anchors clock!
        usleep(70000);
        vdec.RegisterOrReleaseBuffer(1u, true, 10u);
        video::VdecOutputInfo o1{};
        for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o1, 11u); ++i) usleep(2000);
        CHECK(o1.image == 1u && o1.pts_us == 33333ull,
              "vdec held-release clock re-anchor failed: got pts=%llu (want 33333, not dropped to 66666)",
              static_cast<unsigned long long>(o1.pts_us));
        // Flush() after a decoded output is already queued must preserve outputs_ so GetOutputInfo()
        // stays in step with completed syncpoints (prevents EOS Flush+GetOutputInfo asserts).
        vdec.RegisterOrReleaseBuffer(1u, true, 12u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < 103u; ++i) usleep(2000);
        vdec.Flush();
        video::VdecOutputInfo o2{};
        CHECK(vdec.GetOutputInfo(&o2, 13u) && o2.image == 1u && o2.pts_us == 66666ull,
              "vdec Flush() must preserve already-completed output ring entry (img=%u pts=%llu)",
              o2.image, static_cast<unsigned long long>(o2.pts_us));
        // Post-EOS ReleaseBuffer must NOT eagerly synthesize EOS outputs (keeps Flush+loop rings valid),
        // while a client actively waiting past the 250 ms post-EOS grace window DOES drain cleanly.
        CHECK(vdec.SubmitInput(nullptr, 0u, 99999ull, true, &sid), "vdec submit EOS");
        const uint32_t eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 14u);
        for (int i = 0; i < 100 && vdec.CompletedSyncpt() < eos_fence; ++i) usleep(2000);
        video::VdecOutputInfo o_eos{};
        CHECK(vdec.GetOutputInfo(&o_eos, 15u) && o_eos.end, "vdec EOS output received");
        const uint32_t post_eos_fence = vdec.RegisterOrReleaseBuffer(1u, true, 16u);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS ReleaseBuffer must not eagerly advance syncpt before Wait/Flush");
        vdec.NotifySyncptWaiter();
        // Immediately (within 20 ms) it must NOT have drained yet (gives looping clients time to Flush).
        usleep(20000);
        CHECK(vdec.CompletedSyncpt() < post_eos_fence,
              "post-EOS waiter must respect grace window before synthesizing EOS");
        // After the 250 ms grace window without Flush/Submit, WorkerLoop drains the waiting fence.
        for (int i = 0; i < 40 && vdec.CompletedSyncpt() < post_eos_fence; ++i) usleep(10000);
        CHECK(vdec.CompletedSyncpt() >= post_eos_fence,
              "post-EOS waiter must drain cleanly after grace window");
        video::VdecOutputInfo o_drain{};
        CHECK(vdec.GetOutputInfo(&o_drain, 17u) && o_drain.end, "drained synthetic EOS output available");
        vdec.Shutdown();
    }

    std::printf("  PASS (NPDM S2 ACID, 3-layer Switch 2 Edition NUP, VDEC held-release re-anchor OK)\n");
}

void TestVdecDecodesAheadWhileWaiting() {
    std::printf("[TEST] VDEC decodes ahead while the next frame waits for its time...\n");
    video::Nx2VideoEngine vdec;
    vdec.Init(
        [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
            out->image_id = id;
            out->width = 64u;
            out->height = 64u;
            out->pitch = 64u;
            out->size = 64u * 64u;
            return true;
        },
        nullptr, nullptr, nullptr);
    const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
    vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
    vdec.Start();
    vdec.RegisterOrReleaseBuffer(1u, false, 1u);
    vdec.RegisterOrReleaseBuffer(2u, false, 1u);
    // Six packets 100 ms apart: after frame 0, frame 1 waits 100 ms with image 2 free.
    constexpr uint64_t kPackets = 6u;
    uint64_t sid = 0u;
    const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
    for (uint64_t i = 0; i < kPackets; ++i) {
        CHECK(vdec.SubmitInput(pkt, sizeof(pkt), i * 100000ull, false, &sid), "vdec submit %llu",
              static_cast<unsigned long long>(i));
    }
    video::VdecOutputInfo o0{};
    for (int i = 0; i < 100 && !vdec.GetOutputInfo(&o0, 1u); ++i) usleep(2000);
    CHECK(o0.pts_us == 0ull, "vdec frame 0 mismatch (img=%u pts=%llu)", o0.image,
          static_cast<unsigned long long>(o0.pts_us));
    // While frame 1 waits, the decoder thread decodes every queued packet.
    for (int i = 0; i < 25 && vdec.DecodedFrames() < kPackets; ++i) usleep(2000);
    CHECK(vdec.DecodedFrames() == kPackets, "vdec decoded %llu of %llu packets while frame 1 waited",
          static_cast<unsigned long long>(vdec.DecodedFrames()), static_cast<unsigned long long>(kPackets));
    // Decoding ahead keeps the pacing: frame 1 is not handed out before its time.
    CHECK(vdec.CompletedSyncpt() == 101u, "vdec handed frame 1 early (syncpt %u, want 101)",
          vdec.CompletedSyncpt());
    video::VdecOutputInfo o1{};
    for (int i = 0; i < 150 && !vdec.GetOutputInfo(&o1, 2u); ++i) usleep(2000);
    CHECK(o1.pts_us == 100000ull, "vdec frame 1 dropped or out of order (pts=%llu, want 100000)",
          static_cast<unsigned long long>(o1.pts_us));
    vdec.Shutdown();
    std::printf("  PASS (%llu packets decoded while frame 1 waited, frame 1 on time)\n",
                static_cast<unsigned long long>(kPackets));
}

void TestVdecProgressNeverStepsBack() {
    std::printf("[TEST] VDEC progress reports never step the guest syncpoint back...\n");
    // Stands in for the guest syncpoint the progress callback stores into. Every other report is
    // held for 200 us before its store, as a report preempted between reading the value and
    // storing it would be; a report that read an older value must not land after a newer one.
    struct Probe {
        std::atomic<uint32_t> stored{0u};
        std::atomic<uint32_t> reports{0u};
        std::atomic<uint32_t> steps_back{0u};
        std::atomic<uint32_t> worst_prev{0u};
        std::atomic<uint32_t> worst_sp{0u};
    } probe;
    video::Nx2VideoEngine vdec;
    vdec.Init(
        [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
            out->image_id = id;
            out->width = 64u;
            out->height = 64u;
            out->pitch = 64u;
            out->size = 64u * 64u;
            return true;
        },
        nullptr,
        [](uint32_t sp, bool, void* u) {
            auto* pr = static_cast<Probe*>(u);
            if ((pr->reports.fetch_add(1u, std::memory_order_relaxed) & 1u) != 0u) usleep(200);
            const uint32_t prev = pr->stored.exchange(sp, std::memory_order_acq_rel);
            if (sp < prev) {
                pr->steps_back.fetch_add(1u, std::memory_order_relaxed);
                pr->worst_prev.store(prev, std::memory_order_relaxed);
                pr->worst_sp.store(sp, std::memory_order_relaxed);
            }
        },
        &probe);
    const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
    vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
    vdec.Start();
    vdec.RegisterOrReleaseBuffer(1u, false, 1u);
    vdec.RegisterOrReleaseBuffer(2u, false, 1u);
    // A player: keeps the input queue full, takes each output and releases it at once. Frames are
    // 1 ms apart, so the decoder thread fills ahead while the worker hands frames out.
    constexpr uint32_t kFrames = 400u;
    const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
    uint32_t submitted = 0u;
    uint32_t received = 0u;
    uint64_t presents = 1u;
    uint64_t sid = 0u;
    for (int spin = 0; spin < 50000 && received < kFrames; ++spin) {
        while (submitted < kFrames &&
               vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(submitted) * 1000ull, false, &sid)) {
            ++submitted;
        }
        video::VdecOutputInfo o{};
        if (vdec.GetOutputInfo(&o, presents)) {
            ++received;
            ++presents;
            vdec.RegisterOrReleaseBuffer(o.image, true, presents);
        } else {
            usleep(100);
        }
    }
    vdec.Shutdown();
    CHECK(received >= kFrames / 2u, "vdec handed out only %u of %u frames", received, kFrames);
    CHECK(probe.steps_back.load() == 0u, "vdec syncpoint stepped back %u times (%u after %u) in %u reports",
          probe.steps_back.load(), probe.worst_sp.load(), probe.worst_prev.load(), probe.reports.load());
    std::printf("  PASS (%u frames, %u progress reports, syncpoint never stepped back)\n", received,
                probe.reports.load());
}

void TestVdecClockFollowsStalledPlayer() {
    std::printf("[TEST] VDEC clock moves on after the player stalls instead of skipping frames...\n");
    video::Nx2VideoEngine vdec;
    vdec.Init(
        [](uint32_t id, video::VdecImageTarget* out, void*) -> bool {
            out->image_id = id;
            out->width = 64u;
            out->height = 64u;
            out->pitch = 64u;
            out->size = 64u * 64u;
            return true;
        },
        nullptr, nullptr, nullptr);
    const uint8_t annexb_cfg[] = {0u, 0u, 0u, 1u, 0x67u, 0x42u, 0x00u, 0x1Eu};
    vdec.Configure("video/avc", 64u, 64u, 100u, annexb_cfg, sizeof(annexb_cfg));
    vdec.Start();
    vdec.RegisterOrReleaseBuffer(1u, false, 1u);
    vdec.RegisterOrReleaseBuffer(2u, false, 1u);
    // 60 fps packets; the queue is kept fed so the decoder thread stays ahead.
    constexpr uint32_t kPackets = 30u;
    constexpr uint64_t kStepUs = 16667u;
    const uint8_t pkt[8] = {0u, 0u, 0u, 1u, 0x65u, 0x88u, 0x84u, 0x00u};
    uint32_t submitted = 0u;
    uint64_t sid = 0u;
    auto feed = [&]() {
        while (submitted < kPackets &&
               vdec.SubmitInput(pkt, sizeof(pkt), static_cast<uint64_t>(submitted) * kStepUs, false, &sid)) {
            ++submitted;
        }
    };
    auto take = [&](video::VdecOutputInfo* o, uint64_t presents) {
        for (int i = 0; i < 100; ++i) {
            feed();
            if (vdec.GetOutputInfo(o, presents)) return true;
            usleep(1000);
        }
        return false;
    };
    feed();
    uint64_t presents = 1u;
    // The player takes frames 0 and 1 as soon as they are ready, one per image.
    video::VdecOutputInfo older{}, newer{};
    CHECK(take(&older, presents) && older.pts_us == 0ull, "vdec frame 0 mismatch (pts=%llu)",
          static_cast<unsigned long long>(older.pts_us));
    CHECK(take(&newer, presents) && newer.pts_us == kStepUs, "vdec frame 1 mismatch (pts=%llu)",
          static_cast<unsigned long long>(newer.pts_us));
    // Then it stalls for 200 ms on a slow frame of its own, keeping both images.
    usleep(200000);
    // It goes on releasing the older image and taking the next frame, one per present.
    uint64_t prev_pts = newer.pts_us;
    uint32_t skipped = 0u;
    uint64_t first_gap_from = 0u, first_gap_to = 0u;
    for (uint32_t n = 0; n < 10u; ++n) {
        ++presents;
        vdec.RegisterOrReleaseBuffer(older.image, true, presents);
        video::VdecOutputInfo o{};
        CHECK(take(&o, presents), "vdec frame after the stall %u not ready", n);
        if (o.pts_us != prev_pts + kStepUs && skipped++ == 0u) {
            first_gap_from = prev_pts;
            first_gap_to = o.pts_us;
        }
        older = newer;
        newer = o;
        prev_pts = o.pts_us;
    }
    vdec.Shutdown();
    CHECK(skipped == 0u, "vdec skipped frames after the player stalled (pts %llu -> %llu)",
          static_cast<unsigned long long>(first_gap_from), static_cast<unsigned long long>(first_gap_to));
    std::printf("  PASS (10 frames in a row after a 200 ms stall, none skipped)\n");
}

uint32_t RunA64JitTests(); // a64_jit_tests.cpp

void TestImageRegistryAndGob() {
    std::printf("[TEST] ImageRegistry + Tegra GOB Layout\n");
    using namespace mariachii::gpu;

    {
        constexpr auto fresh = VK_IMAGE_LAYOUT_UNDEFINED;
        ColorFirstUse use{4};
        use.Sample(8, fresh);
        use.Sample(4, fresh);
        CHECK(!use.NeedsInitialLoad(fresh), "ordinary writes and self-feedback have separate load paths");
        use.Sample(3, fresh);
        use.Sample(9, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "an early history read survives later samples");
        CHECK(!use.NeedsInitialLoad(VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL), "preserve a later upload");
        use = {};
        use.Sample(0, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL);
        CHECK(!use.NeedsInitialLoad(fresh), "preserve defined previous frames");
        use.Sample(0, fresh);
        CHECK(use.NeedsInitialLoad(fresh), "a sampled target without a producer needs defined contents");
    }

    {
        const auto a = feedback_slice(1280, 720, 1, 3, false, 640, 360);
        CHECK(a.srcSubresource.mipLevel == 1 && a.srcSubresource.baseArrayLayer == 3 &&
              a.srcOffset.z == 0 && a.dstSubresource.baseArrayLayer == 0 &&
              a.dstSubresource.mipLevel == 0 && a.extent.width == 640 && a.extent.height == 360 &&
              a.extent.depth == 1, "mip feedback must copy the attached array layer into a flat scratch");
        const auto b = feedback_slice(33, 3, 2, 3, true, 32, 8);
        CHECK(b.srcSubresource.baseArrayLayer == 0 && b.srcSubresource.layerCount == 1 &&
              b.srcOffset.z == 3 && b.dstOffset.z == 0 && b.extent.width == 8 &&
              b.extent.height == 1 && b.extent.depth == 1, "3D feedback must select one Z slice");
        const auto c = feedback_slice(800, 608, 0, 0, false, 800, 600);
        CHECK(c.srcSubresource.mipLevel == 0 && c.srcOffset.z == 0 && c.extent.width == 800 &&
              c.extent.height == 600, "2D feedback must fit the scratch even with padded source rows");
    }

    // A failed draw discards its outstanding requests without poisoning the
    // following draw or writing an invalid lane into a shared bind-set cache.
    {
        PendingViews<3> pending;
        PendingView a{};
        a.draw = 7;
        CHECK(!pending.Append(a), "a null image cannot own a pending view");
        a.owner = (VkImage)(uintptr_t)0x10;
        a.match.matched = true;
        a.binding = 3;
        CHECK(pending.Append(a), "missing first view");
        a.binding = 6;
        CHECK(pending.Append(a), "missing second view");
        const auto mark = pending.Size();
        a.draw = 8;
        CHECK(pending.Append(a) && !pending.Append(a), "bounded view fallback");
        pending.CancelDraw(mark);
        a.draw = 9;
        a.array = true;
        CHECK(pending.Append(a), "rollback did not free the cancelled draw");
        unsigned calls = 0;
        CHECK(!pending.FinishDraw(7, [&](const PendingView& v) {
            ++calls;
            return v.binding != 3;
        }) && calls == 1, "a failed view must discard the remainder of that draw");
        CHECK(pending.FinishDraw(9, [](const PendingView& v) { return v.array && v.binding == 6; }),
              "the next draw lost its binding");
        pending.Reset();
        CHECK(!pending.FinishDraw(9, [](const PendingView&) { return true; }), "stale view after reset");
    }

    // 1. Format byte-per-pixel table
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8_UNORM) == 1u, "R8 bpp != 1");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8_UNORM) == 2u, "R8G8 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D16_UNORM) == 2u, "D16 bpp != 2");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R8G8B8A8_UNORM) == 4u, "RGBA8 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_B10G11R11_UFLOAT_PACK32) == 4u, "B10G11R11 bpp != 4");
    CHECK(SurfaceFormatBpp(VK_FORMAT_D32_SFLOAT_S8_UINT) == 8u, "D32S8 bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R16G16B16A16_SFLOAT) == 8u, "RGBA16F bpp != 8");
    CHECK(SurfaceFormatBpp(VK_FORMAT_R32G32B32A32_SFLOAT) == 16u, "RGBA32F bpp != 16");

    // 2. Exact Tegra Block-Linear cubemap mip chain & GOB padding
    {
        const uint64_t mip0 = ComputeBlockLinearSurfaceBytes(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u);
        CHECK(mip0 == 0x10000ull, "128x128 4bpp mip0 != 0x10000");
        TegraMipLevelInfo tmi[16]{};
        size_t cube_stride = 0u;
        ComputeTegraMipLayout(128u, 128u, 1u, 1u, 1u, 4u, 16u, 1u, 0u, 8u, false, tmi, &cube_stride);
        CHECK(cube_stride == 0x16000u, "128x128 8-mip B10G11R11 cubemap stride != 0x16000");
        CHECK(tmi[1].src_offset == 0x10000u, "128x128 mip1 offset != 0x10000");

        // Switch 2 native GOB vs Maxwell GOB swizzle parity check on a non-trivial 64x32 RGBA8 surface
        const uint32_t sw_w = 64u, sw_h = 32u;
        std::vector<uint8_t> bl_buf(static_cast<size_t>(sw_w) * sw_h * 4u, 0u);
        for (size_t i = 0; i < bl_buf.size(); ++i) bl_buf[i] = static_cast<uint8_t>((i * 37u + 13u) & 0xFFu);
        std::vector<uint8_t> lin_sw2(bl_buf.size(), 0u), lin_max(bl_buf.size(), 0u);
        DeswizzleBlockLinear(lin_sw2.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, false);
        DeswizzleBlockLinear(lin_max.data(), bl_buf.data(), sw_w, sw_h, 4u, 4u, true);
        CHECK(std::memcmp(lin_sw2.data(), lin_max.data(), bl_buf.size()) != 0,
              "Switch 2 vs Maxwell GOB deswizzle should differ on 64x32 surface");
    }

    // 3. GobPaddedDimScore exact / GOB-padded / mismatch bands
    CHECK(GobPaddedDimScore(1280u, 720u, 1280u, 720u, 4u) == 0u, "exact dim score != 0");
    const uint32_t gob_sc = GobPaddedDimScore(1280u, 768u, 1280u, 720u, 4u);
    CHECK(gob_sc >= 1u && gob_sc < 192u, "GOB-padded dim score out of range");
    CHECK(GobPaddedDimScore(1920u, 1080u, 640u, 360u, 4u) >= 256u, "non-GOB mismatch score < 256");

    // 4. Unified ImageRegistry lookup across Rt, Depth, Vol + all SurfaceViewVariant + HasOverlappingRt
    ImageRegistry reg;
    reg.Clear();
    reg.Reserve(16);
    // Slot 1: sRGB RT with UNORM alias
    reg.AddRt(1u, 0x10000000ull, 1920u, 1080u, VK_FORMAT_R8G8B8A8_SRGB, true, 100ull, true, false, false, false);
    // Slot 2: B10G11R11 RT with E5B9G9R9 + R32_UINT + storage support
    reg.AddRt(2u, 0x20000000ull, 1280u, 720u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, true, true, true);
    // Slot 3: 128x128 B10G11R11 face RT (candidate for HasOverlappingRt cubemap check)
    reg.AddRt(3u, 0x30016000ull, 128u, 128u, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false, 100ull, false, false, false, true);
    // Depth slot 0: D16 1600x1600x3 cascade array
    const uint32_t d_moffs[8] = {0u};
    reg.AddDepth(0u, 0x40000000ull, 1600u, 1600u, 3u, 1u, 0x514000ull, d_moffs, VK_FORMAT_D16_UNORM, 100ull, true);
    // Vol slot 0: 128x128 Cubemap with 8 mips (mip 0..7 views)
    reg.AddVol(0u, 0x50000000ull, 128u, 128u, 1u, 6u, 8u, 3u, 0x16000ull, 0x10000ull,
               VK_FORMAT_B10G11R11_UFLOAT_PACK32, 100ull, true, false, 0xFFu);
    // Vol slot 1: 128x128x2 CubeArray
    reg.AddVol(1u, 0x60000000ull, 128u, 128u, 2u, 12u, 8u, 8u, 0x16000ull, 0x10000ull,
               VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, true, 0xFFu);
    reg.Finalize();
    CHECK(reg.Size() == 6u, "ImageRegistry::Size mismatch");

    // sRGB vs UNORM alias
    {
        SurfaceQuery q{};
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u; q.tex_type = 1u;
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.srgb = false;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Rt && m.slot == 1u && m.view == SurfaceViewVariant::Unorm,
              "ImageRegistry UNORM alias failed");
        q.want_vk_fmt = VK_FORMAT_R8G8B8A8_SRGB; q.srgb = true;
        const SurfaceMatch ms = reg.Find(q);
        CHECK(ms.matched && ms.slot == 1u && ms.view == SurfaceViewVariant::Default,
              "ImageRegistry sRGB default view failed");
    }
    // B10G11R11 -> E5B9G9R9, R32_UINT, and storage query
    {
        SurfaceQuery q{};
        q.gpu_va = 0x20000000ull; q.width = 1280u; q.height = 720u; q.tex_type = 1u;
        q.tic_fmt = 0x20u; q.want_vk_fmt = VK_FORMAT_E5B9G9R9_UFLOAT_PACK32;
        const SurfaceMatch me = reg.Find(q);
        CHECK(me.matched && me.slot == 2u && me.view == SurfaceViewVariant::E5B9G9R9, "E5B9G9R9 alias failed");
        q.tic_fmt = 0x0Eu; q.want_vk_fmt = VK_FORMAT_R32_UINT; q.for_storage = true;
        const SurfaceMatch mr = reg.Find(q);
        CHECK(mr.matched && mr.slot == 2u && mr.view == SurfaceViewVariant::R32Uint, "R32Uint storage alias failed");
        // Slot 1 does NOT support storage -> must not match when for_storage=true
        q.gpu_va = 0x10000000ull; q.width = 1920u; q.height = 1080u;
        q.tic_fmt = 0x08u; q.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; q.for_storage = true;
        CHECK(!reg.Find(q).matched, "non-storage RT matched for_storage=true");
    }
    // DepthArray + exclude_depth_va
    {
        SurfaceQuery q{};
        q.gpu_va = 0x40000000ull; q.width = 1600u; q.height = 1600u; q.depth = 3u; q.tex_type = 5u;
        q.want_vk_fmt = VK_FORMAT_D16_UNORM;
        const SurfaceMatch md = reg.Find(q);
        CHECK(md.matched && md.kind == SurfaceKind::Depth && md.view == SurfaceViewVariant::DepthArray,
              "DepthArray lookup failed");
        q.exclude_depth_va = 0x40000000ull;
        CHECK(!reg.Find(q).matched, "exclude_depth_va did not exclude active depth surface");
    }
    // Cube, CubeArray, VolMip, and skip_vol
    {
        SurfaceQuery q{};
        q.gpu_va = 0x50000000ull; q.width = 128u; q.height = 128u; q.depth = 1u; q.tex_type = 3u;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        const SurfaceMatch mc = reg.Find(q);
        CHECK(mc.matched && mc.kind == SurfaceKind::Vol && mc.slot == 0u && mc.view == SurfaceViewVariant::Cube,
              "Cube lookup failed");
        q.skip_vol = true;
        CHECK(!reg.Find(q).matched, "skip_vol did not skip Vol surface");
        q.skip_vol = false;
        q.gpu_va = 0x50010000ull; q.width = 64u; q.height = 64u; q.tex_type = 5u; // mip 1 2D-Array view of cube slot 0
        const SurfaceMatch mm = reg.Find(q);
        CHECK(mm.matched && mm.kind == SurfaceKind::Vol && mm.slot == 0u &&
                  mm.view == SurfaceViewVariant::VolMip && mm.sub_mip == 1u,
              "VolMip sub-mip lookup failed");
        q.gpu_va = 0x60000000ull; q.width = 128u; q.height = 128u; q.depth = 2u; q.tex_type = 8u;
        q.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT;
        const SurfaceMatch mca = reg.Find(q);
        CHECK(mca.matched && mca.kind == SurfaceKind::Vol && mca.slot == 1u &&
                  mca.view == SurfaceViewVariant::CubeArray,
              "CubeArray lookup failed");
    }
    // Different packed cubes reuse the same GOB-aligned base address.
    {
        ImageRegistry cubes;
        cubes.Clear();
        for (const uint16_t side : {8, 4, 2}) {
            cubes.AddVol(side, 0x70000000, side, side, 1, 6, 1, 3, 512, 512,
                         VK_FORMAT_B10G11R11_UFLOAT_PACK32, 1, true, true, 1);
        }
        cubes.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x70000000;
        q.tex_type = 3;
        q.depth = 1;
        q.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32;
        for (const uint32_t side : {2u, 4u, 8u}) {
            q.width = q.height = side;
            const auto m = cubes.Find(q);
            CHECK(m.matched && m.slot == side && m.view == SurfaceViewVariant::Cube,
                  "Overlapping cube lookup selected a padded alias");
        }
    }
    // FindOverlapping + HasOverlappingRt format check
    {
        std::vector<const ImageRegistry::Entry*> hits;
        reg.FindOverlapping(0x30000000ull, 0x30084000ull, hits);
        CHECK(hits.size() == 1u && hits[0]->slot == 3u, "FindOverlapping failed on RT slot 3");
        CHECK(reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                   VK_FORMAT_B10G11R11_UFLOAT_PACK32, 0x21u),
              "HasOverlappingRt missed format-compatible face");
        CHECK(!reg.HasOverlappingRt(0x30000000ull, 0x30084000ull, 128u, 128u,
                                    VK_FORMAT_R8G8_UNORM, 0x18u),
              "HasOverlappingRt matched format-incompatible face");
    }

    // 5. GOB-padded R32_UINT storage alias, int-vs-float sampler guard, and stale-size rejection
    {
        ImageRegistry reg2;
        reg2.Clear();
        reg2.Reserve(8);
        // Slot 10: 864x480 RGBA8_UNORM RT (GOB-padded from 854x480) with R32_UINT alias + storage
        reg2.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        // Slot 11: stray exact-size 854x480 R32_UINT RT at the same VA
        reg2.AddRt(11u, 0x70000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 101ull, false, false, false, true);
        // Slot 12: stale 656x113 R8_UNORM UI RT at video Y-plane VA
        reg2.AddRt(12u, 0x71000000ull, 656u, 113u, VK_FORMAT_R8_UNORM, false, 100ull, false, false, false, true);
        // Slot 13: integer-only R32_UINT RT at a distinct VA
        reg2.AddRt(13u, 0x72000000ull, 854u, 480u, VK_FORMAT_R32_UINT, false, 100ull, false, false, false, true);
        reg2.Finalize();

        // Storage R32_UINT on 854x480 matches GOB-padded RGBA8_UNORM with R32Uint view when alone,
        // and when both exist prefers exact R32_UINT or GOB-padded R32_UINT alias cleanly.
        SurfaceQuery qs{};
        qs.gpu_va = 0x70000000ull; qs.width = 854u; qs.height = 480u; qs.tex_type = 1u;
        qs.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qs.for_storage = false;
        const SurfaceMatch mf = reg2.Find(qs);
        CHECK(mf.matched && mf.kind == SurfaceKind::Rt && mf.slot == 10u && mf.view == SurfaceViewVariant::Default,
              "Float sampler failed to prefer GOB-padded RGBA8_UNORM over exact-size R32_UINT");

        // Float sampler must never bind an integer-only R32_UINT RT
        SurfaceQuery qi{};
        qi.gpu_va = 0x72000000ull; qi.width = 854u; qi.height = 480u; qi.tex_type = 1u;
        qi.want_vk_fmt = VK_FORMAT_R8G8B8A8_UNORM; qi.for_storage = false;
        CHECK(!reg2.Find(qi).matched, "Float sampler matched integer-only R32_UINT RT");

        // Non-GOB-padded stale UI RT (656x113) must never hijack 1920x1080 video plane
        SurfaceQuery qv{};
        qv.gpu_va = 0x71000000ull; qv.width = 1920u; qv.height = 1080u; qv.tex_type = 1u;
        qv.want_vk_fmt = VK_FORMAT_R8_UNORM; qv.for_storage = false;
        CHECK(!reg2.Find(qv).matched, "1920x1080 query matched non-GOB-padded 656x113 stale RT");

        // Storage R32_UINT on 854x480 against GOB-padded 864x480 RGBA8_UNORM alone -> R32Uint view
        ImageRegistry reg3;
        reg3.Clear();
        reg3.AddRt(10u, 0x70000000ull, 864u, 480u, VK_FORMAT_R8G8B8A8_UNORM, false, 100ull, false, false, true, true);
        reg3.Finalize();
        SurfaceQuery qst{};
        qst.gpu_va = 0x70000000ull; qst.width = 854u; qst.height = 480u; qst.tex_type = 1u;
        qst.want_vk_fmt = VK_FORMAT_R32_UINT; qst.for_storage = true;
        const SurfaceMatch mst = reg3.Find(qst);
        CHECK(mst.matched && mst.kind == SurfaceKind::Rt && mst.slot == 10u && mst.view == SurfaceViewVariant::R32Uint,
              "R32_UINT storage query failed to alias GOB-padded 864x480 RGBA8_UNORM RT");

        // Transient GPU VA reused between a 3D fog volume (32x24x64, type=2) and a 2D main color RT
        // (1920x1080, type=1): compute 2D sampler must NEVER bind the 3D volume, and must resolve the 2D RT.
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC falsely matched aliased 3D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 64u, 32u, 64u),
              "3D compute TIC falsely matched differently-sized 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(2u, 32u, 24u, 64u, 2u, 32u, 24u, 64u),
              "3D compute TIC failed to match exact 3D vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(1u, 1920u, 1080u, 1u, 1u, 1920u, 1080u, 1u),
              "2D compute TIC failed to match exact 2D vol_pool_ slot");
        CHECK(!ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 1u, 128u, 128u, 1u),
              "2D compute TIC falsely matched cubemap vol_pool_ slot");
        CHECK(ImageRegistry::VolSlotMatchesComputeTic(3u, 128u, 128u, 1u, 5u, 128u, 128u, 6u),
              "2D-array compute TIC failed to match cubemap vol_pool_ slot");
        ImageRegistry reg4;
        reg4.Clear();
        reg4.AddVol(32u, 0x8114487000ull, 32u, 24u, 64u, 1u, 1u, 2u, 0ull, 0ull,
                    VK_FORMAT_R16G16B16A16_SFLOAT, 100ull, false, false, 0u);
        reg4.AddRt(323u, 0x8114487000ull, 1920u, 1080u, VK_FORMAT_B10G11R11_UFLOAT_PACK32,
                   false, 100ull, false, false, false, true);
        reg4.Finalize();
        SurfaceQuery q2d{};
        q2d.gpu_va = 0x8114487000ull; q2d.width = 1920u; q2d.height = 1080u; q2d.tex_type = 1u;
        q2d.want_vk_fmt = VK_FORMAT_B10G11R11_UFLOAT_PACK32; q2d.for_storage = false;
        const SurfaceMatch m2d = reg4.Find(q2d);
        CHECK(m2d.matched && m2d.kind == SurfaceKind::Rt && m2d.slot == 323u,
              "2D RT query at aliased 3D vol VA failed to resolve 2D RT");
        SurfaceQuery q3d{};
        q3d.gpu_va = 0x8114487000ull; q3d.width = 32u; q3d.height = 24u; q3d.depth = 64u; q3d.tex_type = 2u;
        q3d.want_vk_fmt = VK_FORMAT_R16G16B16A16_SFLOAT; q3d.for_storage = false;
        const SurfaceMatch m3d = reg4.Find(q3d);
        CHECK(m3d.matched && m3d.kind == SurfaceKind::Vol && m3d.slot == 32u,
              "3D volume query at aliased 2D RT VA failed to resolve 3D volume");

        // Independent X/Y GOB padding: Maxwell3D 1-bpp R8_UINT RT with GOB-padded width (384) and
        // viewport-clamped height (333) must match a 336x336 sampling TIC instead of falling through
        // to stale CPU guest memory, while rejecting genuinely mismatched dimensions (512x333).
        CHECK(GobPaddedDimScore(384u, 333u, 336u, 336u, 1u) < 255u,
              "1-bpp 384x333 RT failed to match 336x336 GOB-padded TIC");
        CHECK(GobPaddedDimScore(512u, 333u, 336u, 336u, 1u) >= 256u,
              "1-bpp 512x333 RT falsely matched 336x336 TIC beyond 64-px GOB width");
        ImageRegistry reg5;
        reg5.Clear();
        reg5.AddRt(132u, 0x8112c60000ull, 384u, 333u, VK_FORMAT_R8_UINT, false, 100ull, false, false, false, true);
        reg5.Finalize();
        SurfaceQuery qr8{};
        qr8.gpu_va = 0x8112c60000ull; qr8.width = 336u; qr8.height = 336u; qr8.tex_type = 1u;
        qr8.want_vk_fmt = VK_FORMAT_R8_UINT; qr8.for_storage = false;
        const SurfaceMatch mr8 = reg5.Find(qr8);
        CHECK(mr8.matched && mr8.kind == SurfaceKind::Rt && mr8.slot == 132u,
              "336x336 R8_UINT TIC failed to match 384x333 GOB-padded RT");

        // NACP SupportedLanguages offset 0x302C parsing + bounds safety
        std::vector<uint8_t> nacp(0x4000u, 0u);
        const uint32_t eu_mask = (1u << 1) | (1u << 2) | (1u << 3); // en-GB, ja, fr (no en-US)
        std::memcpy(nacp.data() + 0x302Cu, &eu_mask, sizeof(eu_mask));
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), nacp.size()) == eu_mask,
              "ControlTitles::SupportedLanguages 0x302C decode mismatch");
        CHECK(loader::ControlTitles::SupportedLanguages(nacp.data(), 0x302Eu) == 0u,
              "ControlTitles::SupportedLanguages short buffer must return 0");
    }
}

void TestFreeListAllocatorTopDown() {
    std::printf("[TEST] FreeListAllocator bottom-up + AllocTop coalescing...\n");
    constexpr uint64_t kCap = 544ull * 1024 * 1024;
    gpu::FreeListAllocator alloc;
    alloc.Init(kCap);

    // Simulate persistent bottom-up GPU-written allocations interleaved with a 246 MiB RO pool at top.
    uint64_t a0 = 0, a1 = 0, a2 = 0, big_field = 0, big_town = 0;
    CHECK(alloc.Alloc(100ull * 1024 * 1024, 256u, &a0) && a0 == 0ull, "Alloc a0 failed");
    CHECK(alloc.AllocTop(246ull * 1024 * 1024, 256u, &big_field) &&
              big_field == kCap - 246ull * 1024 * 1024,
          "AllocTop big_field failed");
    CHECK(alloc.Alloc(60ull * 1024 * 1024, 256u, &a1) && a1 == 100ull * 1024 * 1024, "Alloc a1 failed");
    CHECK(alloc.Alloc(42ull * 1024 * 1024, 256u, &a2) && a2 == 160ull * 1024 * 1024, "Alloc a2 failed");

    // Evict Field's 246 MiB RO pool; top must coalesce with middle free space -> 342 MiB contiguous!
    alloc.Free(big_field, 246ull * 1024 * 1024);
    CHECK(alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == 342ull * 1024 * 1024,
          "Free did not coalesce into single 342 MiB block");
    CHECK(alloc.AllocTop(214ull * 1024 * 1024, 256u, &big_town) &&
              big_town == kCap - 214ull * 1024 * 1024,
          "AllocTop big_town failed after area swap");

    // Verify non-aligned tail handling on AllocTop.
    uint64_t unal = 0, al = 0;
    CHECK(alloc.AllocTop(100u, 1u, &unal), "AllocTop unaligned tail failed");
    CHECK(alloc.AllocTop(1024u, 256u, &al) && (al & 255ull) == 0ull && al + 1024ull <= unal,
          "AllocTop alignment failed");
    alloc.Free(al, 1024u);
    alloc.Free(unal, 100u);
    alloc.Free(big_town, 214ull * 1024 * 1024);
    alloc.Free(a2, 42ull * 1024 * 1024);
    alloc.Free(a1, 60ull * 1024 * 1024);
    alloc.Free(a0, 100ull * 1024 * 1024);
    CHECK(alloc.UsedBytes() == 0ull && alloc.FreeBlockCount() == 1u && alloc.FreeBytes() == kCap,
          "FreeListAllocator leaked or failed full coalesce");

    // Verify 128 MiB RT arena reserve ceiling (44 MiB bottom ceiling vs 84 MiB top reserve):
    // when [0..44 MiB) has 24 MiB occupied and jumbo reserve is relaxed on tight DM, 42 MiB and 59 MiB
    // depth surfaces must fit cleanly in the top 104 MiB free span without OOM.
    gpu::FreeListAllocator rt_ar;
    constexpr uint64_t kRtCap = 128ull * 1024 * 1024;
    constexpr uint64_t kSmallCeil = 44ull * 1024 * 1024;
    rt_ar.Init(kRtCap);
    uint64_t s0 = 0, d_fail = 0, d_ok1 = 0, d_ok2 = 0;
    CHECK(rt_ar.AllocBelow(24ull * 1024 * 1024, 65536u, kSmallCeil, &s0) && s0 == 0ull,
          "AllocBelow small RT failed");
    CHECK(!rt_ar.AllocBelow(42ull * 1024 * 1024, 65536u, kSmallCeil, &d_fail),
          "AllocBelow unexpectedly exceeded 44 MiB ceiling");
    CHECK(rt_ar.AllocTop(59ull * 1024 * 1024, 65536u, &d_ok1) &&
              d_ok1 == kRtCap - 59ull * 1024 * 1024,
          "Relaxed reserve AllocTop 59 MiB depth failed");
    CHECK(rt_ar.AllocTop(42ull * 1024 * 1024, 65536u, &d_ok2) &&
              d_ok2 + 42ull * 1024 * 1024 <= d_ok1,
          "Relaxed reserve AllocTop 42 MiB depth failed");
    rt_ar.Free(d_ok2, 42ull * 1024 * 1024);
    rt_ar.Free(d_ok1, 59ull * 1024 * 1024);
    CHECK(!rt_ar.IsRangeCompletelyFree(0ull, 4ull * 1024 * 1024), "Occupied chunk must not report free");
    CHECK(rt_ar.IsRangeCompletelyFree(24ull * 1024 * 1024, 16ull * 1024 * 1024), "Free middle chunk must report free");
    rt_ar.Free(s0, 24ull * 1024 * 1024);
    CHECK(rt_ar.IsRangeCompletelyFree(0ull, kRtCap), "Fully freed arena must report free");
    CHECK(rt_ar.UsedBytes() == 0ull && rt_ar.FreeBytes() == kRtCap, "rt_ar coalesce failed");

    // Verify JitMemory optional PC lookup table omission (saves 32 MiB/instance for MME64 JITs).
    cpu::JitMemory jm_no_tbl;
    CHECK(jm_no_tbl.Init(1024u * 1024u, /*allocate_lookup_table=*/false), "JitMemory(no_table) init failed");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup on table-less JitMemory must return nullptr");
    const auto sl = jm_no_tbl.Reserve(64u);
    CHECK(sl.rw != nullptr && sl.rx != nullptr, "Reserve on table-less JitMemory must succeed");
    CHECK(!jm_no_tbl.Publish(0x1000ull, sl.rx), "Publish on table-less JitMemory must return false");
    CHECK(jm_no_tbl.Lookup(0x1000ull) == nullptr, "Lookup after Publish on table-less JitMemory must return nullptr");
    jm_no_tbl.Commit(sl, 64u);
    jm_no_tbl.Shutdown();
    std::printf("  PASS (bottom-up + top-down coalescing, IsRangeCompletelyFree & JitMemory no-table verified)\n");
}

void TestConfigQuitHotkey() {
    std::printf("[TEST] MariachiiConfig quit_hotkey masks & INI round-trip...\n");
    using ui::MariachiiConfig;
    MariachiiConfig def{};
    CHECK(def.overlay_mode == ui::OverlayMode::Full, "Default overlay_mode must be Full (3)");
    CHECK(def.quit_hotkey == 0u, "Default quit_hotkey must be 0 (Touchpad + L1)");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(0u) == (0x00100000u | 0x00000400u),
          "Mode 0 mask must be Touchpad | L1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(1u) == (0x00100000u | 0x00000800u),
          "Mode 1 mask must be Touchpad | R1");
    CHECK(MariachiiConfig::QuitHotkeyButtonMask(5u) == 0u, "Disabled mask must be 0");

    char tmp_ini[96];
    std::snprintf(tmp_ini, sizeof(tmp_ini), "/tmp/mariachii_%ld_config.ini", static_cast<long>(getpid()));
    def.quit_hotkey = 3u;
    CHECK(def.Save(tmp_ini), "MariachiiConfig::Save failed");
    MariachiiConfig loaded{};
    CHECK(loaded.Load(tmp_ini), "MariachiiConfig::Load failed");
    CHECK(loaded.quit_hotkey == 3u, "quit_hotkey round-trip mismatch");
    ::unlink(tmp_ini);
    std::printf("  PASS (quit_hotkey defaults, masks, and INI persistence verified)\n");
}

void TestUnifiedMemoryAndGovernor() {
    std::printf("[TEST] Unified Memory Scoreboard, Sub-64K Slabs, Sparse Range Free, StallWatchdog & IndClamp SPIR-V...\n");

    // 1. FreeListAllocator::IsRangeCompletelyFree for 4 MiB demand-sparse chunk reclaim
    {
        constexpr uint64_t kChunk = 4ull * 1024 * 1024;
        gpu::FreeListAllocator alloc;
        alloc.Init(16ull * 1024 * 1024);
        CHECK(alloc.IsRangeCompletelyFree(0, kChunk), "Initial chunk 0 should be free");
        uint64_t off0 = 0, off1 = 0;
        CHECK(alloc.Alloc(65536u, 256u, &off0) && off0 == 0ull, "Alloc off0 failed");
        CHECK(!alloc.IsRangeCompletelyFree(0, kChunk), "Chunk 0 with live 64K slice must not report free");
        CHECK(alloc.IsRangeCompletelyFree(kChunk, kChunk), "Chunk 1 should still report completely free");
        CHECK(alloc.AllocTop(65536u, 256u, &off1), "AllocTop off1 failed");
        CHECK(!alloc.IsRangeCompletelyFree(3u * kChunk, kChunk), "Chunk 3 with top slice must not report free");
        alloc.Free(off0, 65536u);
        alloc.Free(off1, 65536u);
        CHECK(alloc.IsRangeCompletelyFree(0, 4u * kChunk), "Full coalesced 16 MiB should report free");
    }

    // 2. Sub-64 KiB TextureCache slab classes (4 KiB, 16 KiB, 32 KiB, 64 KiB .. 16 MiB)
    {
        using gpu::TextureCache;
        CHECK(TextureCache::SlabClassForReq(1024u, 4096u) == 0u, "1K/4K align must map to class 0 (4 KiB)");
        CHECK(TextureCache::SlabBlockBytes(0u) == 4096ull && TextureCache::SlabTotalBytes(0u) == 512ull * 1024,
              "Class 0 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(8192u, 4096u) == 1u, "8K must map to class 1 (16 KiB)");
        CHECK(TextureCache::SlabBlockBytes(1u) == 16384ull && TextureCache::SlabTotalBytes(1u) == 2ull * 1024 * 1024,
              "Class 1 geometry mismatch");
        CHECK(TextureCache::SlabClassForReq(24576u, 16384u) == 2u, "24K must map to class 2 (32 KiB)");
        CHECK(TextureCache::SlabClassForReq(65536u, 65536u) == 3u, "64K must map to class 3 (64 KiB)");
        CHECK(TextureCache::SlabClassForReq(16ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses - 1u, "16M must map to largest bin");
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            const auto slab = TextureCache::SlabTotalBytes(c);
            CHECK(slab % block == 0 && slab / block <= 128u, "bin %u exceeds free mask", c);
            for (uint64_t align = 4096; align <= 2097152; align *= 2) {
                const auto bin = TextureCache::SlabClassForReq(block, align);
                CHECK(TextureCache::SlabBlockBytes(bin) >= block && TextureCache::SlabBlockBytes(bin) % align == 0,
                      "bin %u has misaligned subsequent offsets", bin);
            }
        }
        CHECK(TextureCache::SlabBlockBytes(TextureCache::SlabClassForReq(350u * 1024, 65536)) == 384u * 1024,
              "mip chain wasted a half-megabyte bin");
        CHECK(TextureCache::SlabClassForReq(17ull * 1024 * 1024, 65536u) == TextureCache::kSlabClasses,
              ">16M must bypass slabs");
        // Tier-1 EffectiveSlabBytes: high DM headroom matches SlabTotalBytes; < 10 GiB uses 1x slabs for
        // >= 1.5 MiB classes (0 partial-slab tail waste) and <= 2 MiB slabs for <= 1 MiB classes.
        for (uint32_t c = 0; c < TextureCache::kSlabClasses; ++c) {
            const auto block = TextureCache::SlabBlockBytes(c);
            CHECK(TextureCache::EffectiveSlabBytes(c, 12ull << 30) == TextureCache::SlabTotalBytes(c),
                  "EffectiveSlabBytes must match SlabTotalBytes at high DM free (bin %u)", c);
            const auto tight = TextureCache::EffectiveSlabBytes(c, 4ull << 30);
            CHECK(tight % block == 0 && tight >= block && tight / block <= 128u,
                  "EffectiveSlabBytes tight geometry invalid (bin %u)", c);
            if (block >= 1536ull * 1024u) {
                CHECK(tight == block, "bin %u (>=1.5M) must use 1x exact-fit slab under pressure", c);
            } else {
                CHECK(tight <= 2ull * 1024 * 1024, "bin %u (<=1M) must cap slab at <= 2 MiB under pressure", c);
            }
        }
    }

    // 3. MemoryAccount scoreboard, untracked DM residual, and frame-held DmBudgetFigures + placed delta
    {
        using namespace platform;
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
        StallWatchdog::TickCoarseClock(1000ull);
        const uint64_t kTotalDm = 8000ull * 1024 * 1024;
        const uint64_t kFreeDm = 2000ull * 1024 * 1024; // used = 6000 MiB
        MemoryAccount::SetBudgetOverrideMiB(0ull);
        MemoryAccount::SetPoolBytes(MemPool::GuestWarm, 3500ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 900ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 100ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::RtArenasUsed, 256ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::FlexPack, 400ull * 1024 * 1024); // non-DM pool!
        MemoryAccount::OnDmStatsRefreshed(kTotalDm, kFreeDm, 512ull * 1024 * 1024);

        const MemoryScoreboardSnapshot snap = MemoryAccount::Snapshot(10ull);
        CHECK(snap.budget.valid, "DmBudgetFigures must be valid after OnDmStatsRefreshed");
        CHECK(snap.tracked_dm_bytes == (3500ull + 900ull + 100ull + 256ull) * 1024 * 1024,
              "tracked_dm_bytes must exclude non-DM FlexPack");
        CHECK(snap.untracked_dm_bytes == (6000ull - 4756ull) * 1024 * 1024,
              "untracked_dm_bytes residual mismatch");

        // Establish frame-10 hold window, then verify suballocating inside an existing slab
        // (TexSlabsFree -> TexSlabsUsed) adds ZERO fake Direct Memory usage!
        const DmBudgetFigures base_held = MemoryAccount::QueryDmBudget(10ull);
        const uint64_t u0 = base_held.usage_bytes;
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsUsed, 964ull * 1024 * 1024);
        MemoryAccount::SetPoolBytes(MemPool::TexSlabsFree, 36ull * 1024 * 1024);
        CHECK(MemoryAccount::QueryDmBudget(10ull).usage_bytes == u0,
              "Internal slab suballocation must not inflate held DM usage");

        // Adding 128 MiB of new placed DM within the same held frame window must advance usage_bytes immediately.
        MemoryAccount::AddPoolBytes(MemPool::TexDedicated, 128ull * 1024 * 1024);
        const DmBudgetFigures held = MemoryAccount::QueryDmBudget(10ull);
        CHECK(held.usage_bytes == u0 + 128ull * 1024 * 1024,
              "QueryDmBudget failed to fold intra-window placed DM delta");
        for (uint32_t i = 0; i < static_cast<uint32_t>(MemPool::Count); ++i) {
            MemoryAccount::SetPoolBytes(static_cast<MemPool>(i), 0ull);
        }
    }

    // 4. StallWatchdog thread-local slot + nested ScopedStallNote / ScopedSignalSafeStallNote
    {
        using namespace platform;
        StallWatchdog::SetCurrentThreadName("host-unit-test");
        StallWatchdog::TickCoarseClock(2500ull);
        const uint32_t base_active = StallWatchdog::ActiveWaitCount();
        {
            ScopedStallNote outer(StallWaitKind::VkFenceWait, 0x42ull);
            CHECK(StallWatchdog::ActiveWaitCount() == base_active + 1u, "Outer stall note not active");
            {
                ScopedSignalSafeStallNote inner(StallWaitKind::DmFallbackWait, 0x99ull);
                StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
                CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::DmFallbackWait) &&
                          sl->depth.load() == 2u,
                      "Nested signal-safe stall note mismatch");
            }
            StallSlot* sl = StallWatchdog::TryGetInitializedThreadSlot();
            CHECK(sl != nullptr && sl->kind.load() == static_cast<uint32_t>(StallWaitKind::VkFenceWait) &&
                      sl->arg.load() == 0x42ull && sl->depth.load() == 1u,
                  "Outer stall note failed to restore after inner exit");
        }
        CHECK(StallWatchdog::ActiveWaitCount() == base_active, "Stall note leaked after scope exit");
    }

    // 5. Validate GPU indirect draw/dispatch governor SPIR-V 1.5 shader via SPIRV-Tools (Vulkan 1.3)
    {
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        std::string spv_err;
        tools.SetMessageConsumer([&](spv_message_level_t, const char*, const spv_position_t& pos, const char* msg) {
            spv_err += "line " + std::to_string(pos.index) + ": " + (msg ? msg : "") + "\n";
        });
        const bool ok = tools.Validate(gpu::kIndClampSpv, sizeof(gpu::kIndClampSpv) / sizeof(uint32_t));
        CHECK(ok, "kIndClampSpv failed Vulkan 1.3 SPIR-V validation: %s", spv_err.c_str());
    }
    std::printf("  PASS (Unified memory ledger, slabs, sparse reclaim, stall watchdog & governor SPIR-V verified)\n");
}

static void TestShaderPrewarm() {
    using Cache = shader::SpirvPrewarm;
    char directory[] = "/tmp/mariachii-prewarm-XXXXXX";
    if (!mkdtemp(directory)) { CHECK(false, "temporary directory for prewarm"); return; }
    const auto file = std::string(directory) + "/order.idx";
    constexpr Cache::Location a{24, 16, 101}, b{64, 16, 102}, c{128, 16, 103};
    auto plan = std::make_unique<Cache>();
    for (auto loc : {a, b, c, b, a}) plan->Remember(loc);
    CHECK(plan->Observed() == 3 && plan->Save(file.c_str()), "deduplicated shader offsets");
    auto load = [&] {
        auto p = std::make_unique<Cache>();
        CHECK(p->Load(file.c_str()), "load shader access order");
        for (auto loc : {a, b, c}) p->Validate(loc, 132);
        return p;
    };
    auto loaded = load();
    size_t reads = 0;
    auto read = [&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
        ++reads;
        if (loc.payload_bytes > limit) return false;
        out.resize(loc.payload_bytes, static_cast<uint8_t>(loc.checksum));
        return true;
    };
    loaded->Fill(read);
    CHECK(reads == 2 && loaded->Prepared() == 2, "never read past committed end");
    std::vector<uint8_t> bytes;
    CHECK(!loaded->Take(c, bytes) && !loaded->Take({24, 16, 777}, bytes) &&
          !loaded->Take({24, 15, 101}, bytes), "match complete record identity");
    CHECK(loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101 &&
          !loaded->Take(a, bytes), "payload consumed exactly once");
    loaded = load();
    loaded->Fill(read, 16);
    CHECK(loaded->Prepared() == 1 && !loaded->Take(b, bytes), "respect bounded cache budget");
    loaded = load();
    size_t waits = 0;
    loaded->Follow(read, [&] {
        ++waits;
        return waits == 1 && loaded->Take(a, bytes) && bytes.size() == 16 && bytes[0] == 101;
    }, 16);
    CHECK(waits == 1 && loaded->Prepared() == 2 && loaded->Take(b, bytes) &&
          bytes.size() == 16 && bytes[0] == 102, "reuse only released prefetch bytes");
    loaded = load();
    std::atomic<unsigned> stage{0};
    std::thread worker([&] {
        loaded->Fill([&](Cache::Location loc, std::vector<uint8_t>& out, size_t limit) {
            stage.store(1);
            while (stage.load() == 1) std::this_thread::yield();
            return read(loc, out, limit);
        });
    });
    while (!stage.load()) std::this_thread::yield();
    CHECK(!loaded->Take(a, bytes), "foreground never waits for in-flight prefetch");
    loaded->Stop();
    stage.store(2);
    worker.join();
    CHECK(!loaded->Take(a, bytes) && !loaded->Prepared(), "no late publication after foreground miss");
    CHECK(!truncate(file.c_str(), 19) && !std::make_unique<Cache>()->Load(file.c_str()),
          "truncated offset list ignored");
    unlink(file.c_str());
    rmdir(directory);
}

static void TestPendingRecords() {
    shader::PendingRecords<7, 4> log;
    uint8_t input[28]{}, output[28]{};
    for (unsigned i = 0; i < 28; ++i) input[i] = static_cast<uint8_t>(i + 1);
    CHECK(log.Append(input, 3, input + 3, 3), "first shader");
    CHECK(log.Append(input + 6, 3, input + 9, 19), "split header and payload");
    CHECK(!log.Append(input, 1, input, 1) && log.size() == 28, "staging capacity");
    CHECK(!log.Read(27, output, 2) && !log.Read(SIZE_MAX, output, 2), "read bounds");
    CHECK(log.Read(9, output, 19) && !std::memcmp(input + 9, output, 19), "cross-chunk read");
    CHECK(!log.WriteTo([](const uint8_t*, size_t, size_t off) { return off < 7; }), "short write");
    CHECK(log.WriteTo([&](const uint8_t* src, size_t n, size_t off) {
        std::memcpy(output + off, src, n);
        return true;
    }) && !std::memcmp(input, output, 28), "retry ordered output");
    log.Clear();
    CHECK(log.empty() && log.Append(input, 4, input + 4, 1), "session reset");
}

static void TestMeshBudget() {
    struct Item { uint32_t groups; bool is_indirect, is_task; size_t per_g; };
    const std::vector<Item> plan{{800, true, false, 4096}, {300, true, false, 8192},
                                 {80, false, false, 4096}, {256, true, true, 128}};
    constexpr size_t fixed = 400000, estimated = 800 * 4096 + 300 * 8192 + 256 * 128;
    for (size_t spare : {0u, 4095u, 256000u, 1000000u, 16000000u}) {
        auto v = plan;
        gpu::ExpandMeshLists(v, fixed, estimated, fixed + estimated + spare);
        CHECK(v[2].groups == 80 && v[3].groups == 256, "changed fixed or task allocation");
        CHECK(v[0].groups >= 800 && v[1].groups >= 300, "reduced an existing mesh reservation");
        CHECK((v[0].groups - 800) * 4096u + (v[1].groups - 300) * 8192u <= spare, "mesh budget exceeded");
        if (spare == 16000000u)
            CHECK(v[0].groups == 1024 && v[1].groups == 1024, "available capacity left unusable");
    }
}

static void TestStorageSpan() {
    struct View {
        uint64_t guest_va;
        uint32_t size;
        bool gpu_written = true;
        uint64_t host_va[1]{1};
    };
    constexpr uint64_t base = 0x8000000000ull;
    struct Move { uint64_t old_hva; uint32_t old_sz; uint64_t new_hva; uint32_t new_sz; };
    std::vector<Move> moves{
        {base + 4092, 12, base + 8192, 16},
        {base + 8192, 16, base + 8192, 32},
        {base + 8200, 24, base + 16384, 24}
    };
    for (unsigned pass = 0; pass != 2; ++pass) {
        const gpu::StorageRelocations apply(moves);
        for (uint64_t off = 0; off <= 0x400000; off += (off < 0x8000 ? 1 : 253)) {
            uint64_t expected = base + off, actual = expected;
            uint32_t sz = 4, got = sz;
            for (const auto& m : moves) {
                if (expected < m.old_hva || expected >= m.old_hva + m.old_sz) continue;
                const uint64_t delta = expected - m.old_hva;
                expected = m.new_hva + delta;
                if (delta < m.new_sz) sz = std::max(sz, m.new_sz - static_cast<uint32_t>(delta));
            }
            apply(actual, got);
            CHECK(actual == expected && sz == got, "ordered storage relocation across page boundaries");
        }
        moves.push_back({base, 0x300000, base + 0x800000, 0x1000});
    }
    const std::vector<uint32_t> indices{99, 0, 1, 2, 3, 4, 5};
    std::vector<View> views{{base + 0x12000, 0x6000}, {base + 0xc000, 0x6000},
                            {base + 0x6000, 0x8000}, {base, 0x6000},
                            {base + 0x4000, 0x90000, false}, {base + 0x5000, 0x90000, true, {0}}};
    gpu::StorageSpan span{base, 0x10000};
    CHECK(span.Expand(indices, views) && span.bytes == 0x12000, "transitive storage span stops at adjacent view");
    views[1].size += 4;
    CHECK(span.Expand(indices, views) && span.bytes == 0x18000, "include whole intersecting tail");
    views[0].size = 0x80000;
    span.bytes = 0x10000;
    CHECK(!span.Expand(indices, views) && span.bytes == 0x10000, "untracked tail leaves plan unchanged");
    views[0] = {base - 4, 8};
    CHECK(!span.Expand(indices, views), "do not slide base past an owner");

    struct Owner { uint64_t gva, end, prefix_max_end; uint32_t entry_idx; };
    std::vector<Owner> owners;
    auto isolated = [&](uint64_t start, uint32_t size, uint32_t id, uint32_t old_size) {
        return gpu::StorageSpan{start, size}.IsolatedGrowthIndex(owners, id, old_size);
    };
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "empty index");
    owners = {{base - 80, base, base, 3}, {base - 24, base - 16, base, 4},
              {base, base + 32, base + 32, 1}, {base + 64, base + 80, base + 80, 2}};
    CHECK(isolated(base, 64, 1, 32) == 2, "adjacent owners permit growth");
    CHECK(isolated(base, 65, 1, 32) == owners.size(), "tail overlaps following owner");
    CHECK(isolated(base, 64, 1, 16) == owners.size(), "stale owner size");
    CHECK(isolated(base, 64, 2, 32) == owners.size(), "wrong owner");
    CHECK(isolated(base + 64, 4096, 2, 16) == 3, "last owner");
    owners[1].prefix_max_end = owners[0].end = owners[0].prefix_max_end = base + 1;
    CHECK(isolated(base, 64, 1, 32) == owners.size(), "earlier owner extends past predecessor");
    // Compare with a full scan, including duplicate starts, gaps and nested ranges.
    uint32_t seed = 7;
    auto random_word = [&]() { return seed = seed * 1664525u + 1013904223u; };
    for (unsigned trial = 0; trial < 1000; ++trial) {
        owners.clear();
        uint64_t start = base, prefix = 0;
        for (uint32_t i = 0; i < 32; ++i) {
            start += random_word() >> 25;
            const uint64_t end = start + 1 + (random_word() >> 26);
            prefix = std::max(prefix, end);
            owners.push_back({start, end, prefix, i});
        }
        for (const auto& r : owners) {
            const uint32_t size = static_cast<uint32_t>(r.end - r.gva);
            const uint32_t next = size + 1 + (random_word() >> 26);
            size_t expected = r.entry_idx;
            for (const auto& other : owners) {
                if (other.entry_idx != r.entry_idx && other.gva < r.gva + next && other.end > r.gva)
                    expected = owners.size();
            }
            CHECK(isolated(r.gva, next, r.entry_idx, size) == expected, "isolated owner scan mismatch");
        }
    }
}

static void TestBatch07Invariants() {
    std::printf("[TEST] TIC swizzle, vertex key, 2-bit GPU readback dirty pages, sparse history...\n");
    using namespace mariachii::gpu;

    // 1. Live surface TIC swizzle normalization, default detection & VkComponentMapping
    const uint32_t rgba_id = (2u << 0) | (3u << 3) | (4u << 6) | (5u << 9);
    const uint32_t bgra_id = (4u << 0) | (3u << 3) | (2u << 6) | (5u << 9);
    const uint32_t rrr1_int = (2u << 0) | (2u << 3) | (2u << 6) | (6u << 9);
    const uint32_t rrr1_flt = (2u << 0) | (2u << 3) | (2u << 6) | (7u << 9);
    CHECK(tegra::NormalizeTicSwizzleForFormat(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false) == rgba_id,
          "RGBA identity swizzle changed");
    CHECK(tegra::IsDefaultTicSwizzle(rgba_id, VK_FORMAT_R8G8B8A8_UNORM, false),
          "RGBA identity should be default");
    // BGRA swaps R<->B so TIC (B,G,R,A) normalizes back to identity (R,G,B,A)
    const uint32_t bgra_norm = tegra::NormalizeTicSwizzleForFormat(bgra_id, VK_FORMAT_B8G8R8A8_UNORM, false);
    CHECK(bgra_norm == rgba_id && tegra::IsDefaultTicSwizzle(bgra_norm, VK_FORMAT_B8G8R8A8_UNORM, false),
          "BGRA swap normalization failed");
    // Non-default R-broadcast swizzle (e.g. R8 font mask sampled as (1,1,1,R) or (R,R,R,1))
    const uint32_t n_int = tegra::NormalizeTicSwizzleForFormat(rrr1_int, VK_FORMAT_R8_UNORM, false);
    const uint32_t n_flt = tegra::NormalizeTicSwizzleForFormat(rrr1_flt, VK_FORMAT_R8_UNORM, false);
    CHECK(n_int == n_flt && !tegra::IsDefaultTicSwizzle(n_int, VK_FORMAT_R8_UNORM, false),
          "OneInt/OneFloat canonicalization or RRR1 non-default detection failed");
    const VkComponentMapping cm = tegra::MapTicSwizzle(n_int);
    CHECK(cm.r == VK_COMPONENT_SWIZZLE_R && cm.g == VK_COMPONENT_SWIZZLE_R &&
              cm.b == VK_COMPONENT_SWIZZLE_R && cm.a == VK_COMPONENT_SWIZZLE_ONE,
          "MapTicSwizzle(RRR1) mismatch");
    // S8Z24 depth (0x28): G maps to Vulkan depth R
    const uint32_t g001 = (3u << 0) | (0u << 3) | (0u << 6) | (7u << 9);
    const uint32_t s8z24_norm = tegra::NormalizeTicSwizzleForFormat(g001, VK_FORMAT_D32_SFLOAT_S8_UINT, true, 0x28u, false);
    CHECK(tegra::IsDefaultTicSwizzle(s8z24_norm, VK_FORMAT_D32_SFLOAT_S8_UINT, true),
          "S8Z24 G->R depth normalization failed");
    // B10G11R11 with alpha=OneFloat is default
    const uint32_t rgb1 = (2u << 0) | (3u << 3) | (4u << 6) | (7u << 9);
    CHECK(tegra::IsDefaultTicSwizzle(rgb1, VK_FORMAT_B10G11R11_UFLOAT_PACK32, false),
          "B10G11R11 RGB1 should be default");

    // 2. PackVtxAttribTypeKey bit-shift equivalence across all 8 Maxwell types & disabled/const bits (0..31)
    static constexpr uint8_t kExpectedVtxCls[8] = {0u, 0u, 0u, 1u, 2u, 3u, 4u, 0u};
    uint32_t regs[32]{};
    uint64_t expected_key = 0ull;
    for (uint32_t a = 0; a < 16u; ++a) {
        const uint32_t t = a & 7u;
        const bool is_const = (a == 11u);
        const bool is_zero = (a == 12u);
        regs[a] = is_zero ? 0u : ((t << 27) | (is_const ? 0x40u : 0u) | 0x100u);
        if (!is_zero && !is_const) {
            expected_key |= (static_cast<uint64_t>(kExpectedVtxCls[t]) << (a * 3u));
        }
    }
    CHECK(tegra::PackVtxAttribTypeKey(regs) == expected_key, "PackVtxAttribTypeKey mismatch");
    // Attribute 16 (UInt, non-constant) must perturb the 32-attribute key and compute ZeroStrideStreamBytes cleanly.
    regs[16] = (4u << 27) | (0x12u << 21) | (32u << 7) | 1u;
    CHECK(tegra::PackVtxAttribTypeKey(regs) != expected_key, "PackVtxAttribTypeKey must include attribs 16..31");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 1u) == 48u, "ZeroStrideStreamBytes must cover offset+16 rounded up");
    CHECK(tegra::ZeroStrideStreamBytes(regs, 7u) == 16u, "ZeroStrideStreamBytes unused stream min 16B");

    // 3. 2-bit GPU-readback dirty page isolation (bit 2 vs CPU bit 0)
    std::vector<uint8_t> dpages(cpu::kDirtyPageEntries, 0u);
    const uint64_t va_rb = 0x12340000ull;
    const uint64_t va_cpu = 0x12350000ull;
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_rb, 32768u);
    const uint64_t p_rb0 = (va_rb >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    const uint64_t p_rb1 = ((va_rb + 16384u) >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_rb0] == cpu::kDirtyPageGpuReadbackBit &&
              dpages[p_rb1] == cpu::kDirtyPageGpuReadbackBit,
          "GPU readback must set only bit 2");
    CHECK((dpages[p_rb0] & 3u) == 0u, "GPU readback must not set CPU dirty bits");
    // Prior CPU write must be preserved when GPU readback ORs bit 2 on the same page
    cpu::MarkGuestDirtyPages(dpages.data(), va_cpu, 16384u);
    cpu::MarkGuestGpuReadbackPages(dpages.data(), va_cpu, 16384u);
    const uint64_t p_cpu = (va_cpu >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
    CHECK(dpages[p_cpu] == (cpu::kDirtyPageCpuBit | cpu::kDirtyPageGpuReadbackBit),
          "GPU readback clobbered prior CPU dirty bit");

    // 4. True-extent sparse ImageHistory min_res_mip encoding & chunk filtering
    ImageHistory ih{};
    ih.kind = ImageHistory::Texture;
    ih.layout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
    ih.format = VK_FORMAT_BC3_UNORM_BLOCK;
    ih.aspect = VK_IMAGE_ASPECT_COLOR_BIT;
    ih.width = 8192u;
    ih.height = 8192u;
    ih.depth = 1u;
    ih.layers = 68u;
    ih.mips = 12u;
    ih.tex_type = 0u;
    ih.flags = (3u << 8); // min_res_mip = 3
    ih.mip_written_mask = 0xFF8u;
    CHECK(TextureHistoryMinMip(ih) == 3u, "TextureHistoryMinMip decode mismatch");
    CHECK(ValidateTextureHistoryShape(ih), "Valid sparse TextureHistory rejected");
    ih.mip = 2u;
    CHECK(!HasTextureHistoryChunk(ih, nullptr), "Unbacked mip < min_res_mip must be skipped");
    ih.mip = 3u;
    CHECK(HasTextureHistoryChunk(ih, nullptr), "Backed mip >= min_res_mip must be included");
    ih.flags = (12u << 8); // invalid: min_res_mip >= mips
    CHECK(!ValidateTextureHistoryShape(ih), "Invalid min_res_mip >= mips accepted");

    // 5. PackStencilOp fast-path equivalence across all GL & D3D opcodes
    CHECK(tegra::PackStencilOp(0x1E00u) == 0u && tegra::PackStencilOp(1u) == 0u, "StencilOp KEEP");
    CHECK(tegra::PackStencilOp(0u) == 1u && tegra::PackStencilOp(2u) == 1u, "StencilOp ZERO");
    CHECK(tegra::PackStencilOp(0x1E01u) == 2u && tegra::PackStencilOp(3u) == 2u, "StencilOp REPLACE");
    CHECK(tegra::PackStencilOp(0x1E02u) == 3u && tegra::PackStencilOp(4u) == 3u, "StencilOp INC_CLAMP");
    CHECK(tegra::PackStencilOp(0x1E03u) == 4u && tegra::PackStencilOp(5u) == 4u, "StencilOp DEC_CLAMP");
    CHECK(tegra::PackStencilOp(0x150Au) == 5u && tegra::PackStencilOp(6u) == 5u, "StencilOp INVERT");
    CHECK(tegra::PackStencilOp(0x8507u) == 6u && tegra::PackStencilOp(7u) == 6u, "StencilOp INC_WRAP");
    CHECK(tegra::PackStencilOp(0x8508u) == 7u && tegra::PackStencilOp(8u) == 7u, "StencilOp DEC_WRAP");
    std::printf("  PASS\n");
}

static void TestPackRtBlendAndTexelBufferTic() {
    std::printf("[TEST] PackRtBlend separate_alpha & DecodeTexelBufferTic...\n");
    using namespace mariachii::gpu;

    // 1. Separate alpha factors must be honored even when separate_alpha=0 (NVN IBLEND(r) +4 updates)
    // Color: ZERO * SRC + ONE * DST; Alpha: ZERO * SRC + ZERO * DST
    const uint32_t packed = tegra::PackRtBlend(true, 0u, 1u, 1u, 2u, 1u, 1u, 1u);
    VkPipelineColorBlendAttachmentState st{};
    tegra::UnpackRtBlend(packed, st);
    CHECK(st.blendEnable == VK_TRUE, "blend enabled");
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_ZERO, "color src ZERO");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE, "color dst ONE");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha src ZERO");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ZERO, "alpha dst ZERO (not copied from color dst ONE)");

    // 2. Legacy zeroed alpha args with separate_alpha=0 fall back to color factors
    const uint32_t legacy = tegra::PackRtBlend(true, 0u, 1u, 5u, 6u, 0u, 0u, 0u);
    tegra::UnpackRtBlend(legacy, st);
    CHECK(st.srcColorBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy color src SRC_ALPHA");
    CHECK(st.dstColorBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy color dst 1-SRC_ALPHA");
    CHECK(st.srcAlphaBlendFactor == VK_BLEND_FACTOR_SRC_ALPHA, "legacy alpha src follows color");
    CHECK(st.dstAlphaBlendFactor == VK_BLEND_FACTOR_ONE_MINUS_SRC_ALPHA, "legacy alpha dst follows color");

    // 3. OneDBuffer TIC (hdr_ver == 0) 32-bit element width = ((tic[3] & 0xFFFF) << 16) | (tic[4] & 0xFFFF) + 1
    // R32_UINT (fmt=0x0f, comp_type=4), 1,016,320 elements (high16=15, low16=33279 -> 15*65536 + 33279 + 1 = 1016320)
    // and non-16B-aligned address (0x1330665284)
    uint32_t tic[8]{};
    tic[0] = 0x0Fu | (4u << 7);
    tic[1] = 0x30665284u;
    tic[2] = 0x00000013u; // hdr_ver = 0 (OneDBuffer), addr_hi = 0x13
    tic[3] = 15u;
    tic[4] = 33279u;
    const TexelBufferInfo tb = DecodeTexelBufferTic(tic, 0u, false);
    CHECK(tb.gva == 0x1330665284ull, "OneDBuffer exact 4B alignment preserved");
    CHECK(tb.elems == 1016320u, "OneDBuffer 32-bit width decoded");
    CHECK(tb.vk_fmt == VK_FORMAT_R32_SFLOAT, "OneDBuffer sampled R32_UINT remapped to R32_SFLOAT for F32 OpTypeImage");
    CHECK(tb.bpp == 4u, "OneDBuffer R32_SFLOAT bpp=4");
    CHECK(tb.byte_size == 4065280u, "OneDBuffer byte_size=elems*4");
    const TexelBufferInfo tb_st = DecodeTexelBufferTic(tic, 0u, true);
    CHECK(tb_st.vk_fmt == VK_FORMAT_R32_UINT && tb_st.bpp == 4u, "OneDBuffer storage R32_UINT preserved");
    CHECK(ClampTexelBufferRange(8388608u, tb.byte_size, tb.bpp) == 4065280u, "Clamp to exact byte_size");
    CHECK(ClampTexelBufferRange(1027u, tb.byte_size, tb.bpp) == 1024u, "Clamp rounds down to bpp");

    // 4. RGBA32_FLOAT OneDBuffer (fmt=0x01, comp_type=7) -> 16 bpp
    uint32_t tic_f[8]{};
    tic_f[0] = 0x01u | (7u << 7);
    tic_f[1] = 0x2f2928e0u;
    tic_f[2] = 0x00000013u;
    tic_f[3] = 0u;
    tic_f[4] = 1023u; // 1024 elems
    const TexelBufferInfo tbf = DecodeTexelBufferTic(tic_f, 0u, false);
    CHECK(tbf.elems == 1024u && tbf.vk_fmt == VK_FORMAT_R32G32B32A32_SFLOAT && tbf.bpp == 16u &&
              tbf.byte_size == 16384u,
          "OneDBuffer RGBA32F decoded");
    std::printf("  PASS\n");
}

void TestBareComputeSsbosAndDescriptorArrays() {
    std::printf("[Test] Bare compute SSBO classification & descriptor array stride...\n");
    using shader::DescriptorBindingSpec;

    // 1. Preserve PS5 SPIR-V disk-cache binary layout for DescriptorBindingSpec.
    static_assert(offsetof(DescriptorBindingSpec, is_written) == 28u);
    static_assert(offsetof(DescriptorBindingSpec, img_format) == 29u);
    static_assert(offsetof(DescriptorBindingSpec, size_shift) == 30u);
    static_assert(offsetof(DescriptorBindingSpec, is_bare_pointer) == 31u);
    static_assert(offsetof(DescriptorBindingSpec, handle_program) == 32u);

    // 2. NVN 16-byte {ptr, size} compute SSBOs remain non-bare.
    {
        std::vector<DescriptorBindingSpec> bs;
        for (uint32_t off : {0x070u, 0x080u, 0x0a0u, 0x160u}) {
            DescriptorBindingSpec s{};
            s.type = 1u; s.stage_mask = 4u; s.cbuf_index = 0u; s.cbuf_offset = off;
            bs.push_back(s);
        }
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x0f0u;
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        for (size_t i = 0; i < 4u; ++i) {
            CHECK(!bs[i].is_bare_pointer, "NVN 16B-aligned compute SSBO %zu must not be bare", i);
        }
    }

    // 3. Bare compute pointer at non-16B offset with adjacent storage image at +8 (e.g. cb0+0x2d8 / cb0+0x2e0).
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.stage_mask = 4u; ssbo.cbuf_index = 0u; ssbo.cbuf_offset = 0x2d8u; ssbo.is_written = true;
        DescriptorBindingSpec img{};
        img.type = 3u; img.stage_mask = 4u; img.cbuf_index = 0u; img.cbuf_offset = 0x2e0u;
        bs.push_back(ssbo);
        bs.push_back(img);
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer, "Unaligned bare compute SSBO with adjacent image must be bare");
    }

    // 4. 16B-aligned SSBO with another descriptor at +8 marks its cbuf bank bare, but not other banks or indirects.
    {
        std::vector<DescriptorBindingSpec> bs;
        DescriptorBindingSpec s0{}; // 16B-aligned, has s1 at +8
        s0.type = 1u; s0.stage_mask = 4u; s0.cbuf_index = 0u; s0.cbuf_offset = 0x160u;
        DescriptorBindingSpec s1{}; // +8 sibling
        s1.type = 1u; s1.stage_mask = 4u; s1.cbuf_index = 0u; s1.cbuf_offset = 0x168u;
        DescriptorBindingSpec s2{}; // 16B-aligned later param in same bare bank
        s2.type = 1u; s2.stage_mask = 4u; s2.cbuf_index = 0u; s2.cbuf_offset = 0x260u;
        DescriptorBindingSpec s3{}; // separate bank stays NVN-sized
        s3.type = 1u; s3.stage_mask = 4u; s3.cbuf_index = 1u; s3.cbuf_offset = 0x010u;
        DescriptorBindingSpec s4{}; // table-indirect pointer stays non-bare
        s4.type = 1u; s4.stage_mask = 4u; s4.cbuf_index = 0u; s4.cbuf_offset = 0x270u; s4.indirect_offset = 0x20u;
        bs = {s0, s1, s2, s3, s4};
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(bs[0].is_bare_pointer && bs[1].is_bare_pointer && bs[2].is_bare_pointer,
              "Packed bare bank must mark all direct compute SSBOs in bank bare");
        CHECK(!bs[3].is_bare_pointer, "Unrelated cbuf bank must remain NVN-sized");
        CHECK(!bs[4].is_bare_pointer, "Indirect table SSBO must not be marked direct bare");
    }

    // 5. NVN 16-byte {ptr, size} compute layout (even in HMMA upscalers: ssbo at +0x50, tex at +0x60, img at +0x70)
    //    must stay NVN-sized so its declared size is preserved.
    {
        std::vector<DescriptorBindingSpec> bs(3);
        bs[0].type = 1u; bs[0].stage_mask = 4u; bs[0].cbuf_index = 0u; bs[0].cbuf_offset = 0x50u;
        bs[1].type = 2u; bs[1].stage_mask = 4u; bs[1].cbuf_index = 0u; bs[1].cbuf_offset = 0x60u;
        bs[2].type = 3u; bs[2].stage_mask = 4u; bs[2].cbuf_index = 0u; bs[2].cbuf_offset = 0x70u;
        shader::MarkBareComputeSsboBindings(bs);
        CHECK(!bs[0].is_bare_pointer, "NVN 16B-aligned SSBO with next binding at +16 must stay NVN-sized");
    }

    // 6. Descriptor array element stride and constant-buffer span calculation.
    {
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 0u, 3u) == 0x340u, "arr elem 0");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 1u, 3u) == 0x348u, "arr elem 1 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x340u, 31u, 3u) == 0x438u, "arr elem 31 (8B stride)");
        CHECK(shader::DescriptorArrayElementOffset(0x100u, 5u, 2u) == 0x114u, "arr elem 5 (4B stride)");

        DescriptorBindingSpec arr{};
        arr.type = 2u; arr.count = 32u; arr.cbuf_offset = 0x340u; arr.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(arr) == ((31u << 3u) + 4u), "x32 8B-stride span");
        DescriptorBindingSpec single{};
        single.type = 2u; single.count = 1u; single.cbuf_offset = 0x200u; single.size_shift = 3u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(single) == 4u, "scalar texture span=4");
        DescriptorBindingSpec ssbo{};
        ssbo.type = 1u; ssbo.count = 1u; ssbo.cbuf_offset = 0x100u;
        CHECK(shader::DescriptorBindingCbufSpanBytes(ssbo) == 16u, "SSBO span=16");
    }
    std::printf("  PASS\n");
}

void TestPhase3MemoryInvariants() {
    std::printf("[Test] Phase 3 Direct Memory invariants (ShaderReserve, JitMemory, TextureCache)...\n");
    // 1. ShaderReserve stays trimmed to 4 x 8 MiB = 32 MiB (1 arena per CCX-1 worker, never 64 MiB bloat).
    CHECK(platform::ShaderReserve::kCount == 4u, "ShaderReserve::kCount == 4 (32 MiB)");
    CHECK(platform::ShaderReserve::kCount * platform::ShaderReserve::kArena == 32u * 1024u * 1024u,
          "ShaderReserve total == 32 MiB");

    // 2. JitMemory demand-paged anonymous mmap hash table supports Lookup/Publish cleanly.
    {
        cpu::JitMemory jm;
        CHECK(jm.Init(4u * 1024u * 1024u), "JitMemory::Init(4 MiB)");
        CHECK(jm.Lookup(0x08001000ull) == nullptr, "empty JitMemory lookup returns null");
        const cpu::JitSlice sl = jm.Reserve(64u);
        CHECK(sl.rx != nullptr && sl.rw != nullptr, "JitMemory::Reserve(64)");
        jm.Commit(sl, 16u);
        CHECK(jm.Publish(0x08001000ull, sl.rx), "JitMemory::Publish");
        CHECK(jm.Lookup(0x08001000ull) == sl.rx, "JitMemory::Lookup returns published block");
        CHECK(jm.Publish(0x10002000ull, sl.rx), "JitMemory::Publish above flat window");
        CHECK(jm.Lookup(0x10002000ull) == sl.rx, "JitMemory::Lookup above flat window via mmap table_");
        jm.Shutdown();
    }

    // 3. TextureCache slab class sizes and total slab bytes stay bounded to avoid trapped fragmentation.
    CHECK(gpu::TextureCache::SlabTotalBytes(0u) <= 4u * 1024u * 1024u, "small slab <= 4 MiB");
    CHECK(gpu::TextureCache::SlabClassForReq(64u * 1024u, 4096u) < gpu::TextureCache::kSlabClasses,
          "64 KiB texture maps to a slab class");
    CHECK(gpu::TextureCache::SlabClassForReq(4u * 1024u * 1024u, 65536u) < gpu::TextureCache::kSlabClasses,
          "4 MiB texture maps to a slab class");

    // 4. Tier-2 Lever 2: TextureCache adaptive off-camera stale age feedback controller.
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        CHECK(ctrl.stale_age == 300u, "adaptive_stale_age starts at 300f");
        // Quiet frames stay at 300f floor.
        for (uint32_t f = 1u; f <= 125u; ++f) ctrl.OnFrameEnd(f, (f == 50u) ? 2u : 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames keep adaptive_stale_age at 300f floor");
        // Post-transition grace ignores entrance-walk bursts without ratcheting stale_age.
        ctrl.OnFrameEnd(126u, 16u, /*in_transition_grace=*/true);
        CHECK(ctrl.stale_age == 300u, "transition grace suppresses stale_age ratchet");
        // Real burst (>= 6/frame) outside grace -> immediate +120f backoff and 120f cooldown.
        ctrl.OnFrameEnd(127u, 6u);
        CHECK(ctrl.stale_age == 420u, "reupload burst >=6/f backs off to 420f");
        CHECK(ctrl.backoff_until == 127u + 120u, "reupload burst arms 120f cooldown");
        // Heavy sustained reuploads (>48/64f) cap cleanly at 720f.
        for (uint32_t i = 0; i < 64u; ++i) ctrl.OnFrameEnd(128u + i, 2u);
        CHECK(ctrl.stale_age == 720u, "heavy sustained reuploads cap backoff at 720f");
    }
    {
        using Cache = gpu::TextureCache;
        constexpr uint64_t m = 1ull << 20;
        CHECK(Cache::ReuseAge(150, 150) == 0 && Cache::ReuseAge(2100, 180) == 0 &&
              Cache::ReuseAge(401, 1) == 900 && Cache::ReuseAge(681, 1) == 1360 &&
              Cache::ReuseAge(1020, 1) == 1800, "only recent refaults get bounded protection");
        gpu::CachedTexture e{};
        e.last_frame = 50;
        CHECK(!Cache::KeepReused(e, 400), "one-shot texture remains reclaimable");
        e.reuse_age = Cache::ReuseAge(50, UINT32_MAX - 449u);
        CHECK(Cache::KeepReused(e, 1050) && !Cache::KeepReused(e, 1051),
              "reuse window expires across frame wrap");
        e.sparse_idx = 0;
        CHECK(!Cache::KeepReused(e, 400), "sparse residency stays independent");
        auto eligible = [](bool playing, uint64_t free, uint64_t largest, uint64_t slack,
                           uint64_t total, size_t slots) {
            return Cache::AllowReuse(playing, free*m, largest*m, slack*m, total*m, 2750*m, slots);
        };
        CHECK(eligible(true, 1024, 512, 60, 1550, 1024) &&
              !eligible(false, 1024, 512, 60, 1550, 1024) &&
              !eligible(true, 895, 512, 60, 1550, 1024) &&
              !eligible(true, 1024, 64, 60, 1550, 1024) &&
              !eligible(true, 1024, 512, 161, 1550, 1024) &&
              !eligible(true, 1024, 512, 60, 2750, 1024) &&
              !eligible(true, 1024, 512, 60, 1550, 16384),
              "load, pressure, fragmentation and slot limits take precedence");
        CHECK(Cache::AllowReuse(true, 640*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 639*m, 256*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 191*m, 32*m, 1600*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, 256*m, 32*m, 2500*m, 2750*m, 1024, true) &&
              !Cache::AllowReuse(true, 800*m, UINT64_MAX, 32*m, 1600*m, 2750*m, 1024, true),
              "retention in the soft-pressure band needs verified spare capacity");
        CHECK(Cache::CameraReturnAge(360, true, true, 704*m, 192*m, 1600*m, 2750*m) == 900 &&
              Cache::CameraReturnAge(360, true, true, 703*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(360, false, true, 900*m, 192*m, 1600*m, 2750*m) == 360 &&
              Cache::CameraReturnAge(1100, true, true, 900*m, 192*m, 1600*m, 2750*m) == 1100,
              "protect the initial return without extending pressure or shortening learned lifetimes");
    }

    // 5. Tier-2 Lever 3: Quiesced-epoch A64Jit cold cache reclamation under 4 concurrent threads.
    {
        constexpr uint64_t mib = 1ull << 20;
        CHECK(!cpu::A64Jit::ShouldReclaimCode(1106 * mib, 284 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(320 * mib, 448 * mib, false),
              "retain hot code during gameplay with sufficient free memory");
        CHECK(cpu::A64Jit::ShouldReclaimCode(319 * mib, 192 * mib, false) &&
              !cpu::A64Jit::ShouldReclaimCode(319 * mib, 191 * mib, false),
              "only reset a substantial cache under sustained pressure");
        CHECK(cpu::A64Jit::ShouldReclaimCode(1106 * mib, 160 * mib, true) &&
              !cpu::A64Jit::ShouldReclaimCode(8192 * mib, 160 * mib, true),
              "preserve transition reclamation and ample-memory exemption");
        constexpr uint64_t kFlatVa = 0x08000000ull;
        constexpr size_t kMapSz = 4u << 20;
        void* raw = mmap(nullptr, kMapSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap guest window for JIT reclaim test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kFlatVa;
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 8u << 20), "A64Jit::Init for reclaim test");
            // Helper at kFlatVa + 0x100: add x0, x0, #3; ret
            const uint32_t helper[] = {
                0x91000C00u, // add x0, x0, #3
                0xD65F03C0u, // ret
            };
            // Indirect helper at kFlatVa + 0x140: add x0, x0, #5; ret
            const uint32_t ind_helper[] = {
                0x91001400u, // add x0, x0, #5
                0xD65F03C0u, // ret
            };
            // Loop at kFlatVa + 0x000:
            //   x19 = count, x20 = &ind_helper, x0 = acc
            // loop:
            //   bl +0x100 (helper: acc += 3)
            //   blr x20   (ind_helper: acc += 5, exercises icache + RSB!)
            //   subs x19, x19, #1
            //   b.ne loop
            //   svc #0
            const uint32_t main_prog[] = {
                0x94000040u, // bl +0x100 -> 0x08000100
                0xD63F0280u, // blr x20   -> 0x08000140
                0xF1000673u, // subs x19, x19, #1
                0x54FFFFA1u, // b.ne -12 (back to bl)
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kFlatVa, main_prog, sizeof(main_prog));
            std::memcpy(fastmem + kFlatVa + 0x100u, helper, sizeof(helper));
            std::memcpy(fastmem + kFlatVa + 0x140u, ind_helper, sizeof(ind_helper));

            constexpr uint64_t kIters = 120000ull;
            struct WorkerArg {
                cpu::A64Jit* jit;
                uint32_t core;
                uint64_t sp;
                uint64_t acc_out;
                cpu::HaltReason halt;
                std::atomic<bool>* done;
            };
            std::atomic<bool> done_flags[4]{};
            WorkerArg args[4]{};
            pthread_t tids[4]{};
            for (uint32_t c = 0; c < 4u; ++c) {
                args[c] = {&jit, c, kFlatVa + (1u << 20) + c * 0x10000u, 0, cpu::HaltReason::None, &done_flags[c]};
                pthread_create(
                    &tids[c], nullptr,
                    [](void* p) -> void* {
                        auto* a = static_cast<WorkerArg*>(p);
                        cpu::CpuState st{};
                        a->jit->InitState(st, a->core, kFlatVa, a->sp);
                        st.x[0] = 0;
                        st.x[19] = kIters;
                        st.x[20] = kFlatVa + 0x140u;
                        a->halt = a->jit->RunUntilHalt(st);
                        a->acc_out = st.x[0];
                        a->done->store(true, std::memory_order_release);
                        return nullptr;
                    },
                    &args[c]);
            }
            uint32_t reclaims = 0u;
            size_t total_freed = 0u;
            for (int r = 0; r < 12; ++r) {
                usleep(3000);
                const size_t f = jit.ReclaimColdCacheNow();
                if (f > 0u) {
                    ++reclaims;
                    total_freed += f;
                }
                if (done_flags[0].load() && done_flags[1].load() &&
                    done_flags[2].load() && done_flags[3].load()) {
                    break;
                }
            }
            for (uint32_t c = 0; c < 4u; ++c) pthread_join(tids[c], nullptr);
            CHECK(reclaims >= 1u && total_freed > 0u, "JIT cold cache reclaim freed bytes (reclaims=%u freed=%zu)",
                  reclaims, total_freed);
            CHECK(jit.JitEpoch() >= 1u, "JIT epoch advanced after reclaim");
            for (uint32_t c = 0; c < 4u; ++c) {
                CHECK(args[c].halt == cpu::HaltReason::Svc && args[c].acc_out == kIters * 8ull,
                      "JIT reclaim core %u exact result (halt=%u acc=%llu want=%llu)",
                      c, static_cast<unsigned>(args[c].halt),
                      static_cast<unsigned long long>(args[c].acc_out),
                      static_cast<unsigned long long>(kIters * 8ull));
            }
            jit.Shutdown();
            munmap(raw, kMapSz);
        }
    }
    std::printf("  PASS\n");
}

static void TestFrameStatsCollector() {
    std::printf("[Test] FrameStatsCollector percentiles, top-5 spikes & ring wrap...\n");
    gpu::FrameStatsCollector fs{};
    // Empty dump must produce valid JSON with frames=0
    const std::string empty_json = fs.FormatJson();
    CHECK(empty_json.find("\"frames\":0") != std::string::npos, "empty frames=0");
    CHECK(empty_json.find("\"top5\":[]") != std::string::npos, "empty top5=[]");

    // Record 1000 frames: 988 at 16.67 ms, 10 at 20.00 ms, 1 at 35.00 ms, 1 huge spike at 42.50 ms
    for (uint32_t i = 0; i < 1000u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 100u + i;
        s.dt_ms = (i == 777u) ? 42.50f : ((i == 555u) ? 35.00f : ((i >= 990u) ? 20.00f : 16.67f));
        s.gc_ms = 8.0f;
        s.ps_ms = 5.0f;
        s.parse_ms = 4.0f;
        s.vb_ms = 0.5f;
        s.tex_ms = 2.0f;
        s.rec_ms = 1.5f;
        s.gpu_ms = 10.0f;
        s.overlap_eligible = true;
        s.overlap_active = ((i & 1u) == 0u);
        s.overlap_ms = s.overlap_active ? 1.0f : 0.0f;
        if (i == 777u) {
            s.faults = 14u;
            s.fault_ms = 6.25f;
            s.swap_reads = 3u;
            s.swap_read_ms = 4.10f;
            s.pso_compiles = 2u;
            s.pso_compile_ms = 12.00f;
            s.jit_compiles = 45u;
            s.jit_reclaims = 1u;
            s.spw_ms = 1.5f;
            s.spg_ms = 0.5f;
        }
        fs.Record(s);
    }
    const std::string j = fs.FormatJson();
    CHECK(fs.count == 1000u, "count=1000");
    CHECK(fs.drops == 12u, "drops=12 (got %u)", fs.drops);
    CHECK(fs.top5_count == 5u, "top5_count=5");
    CHECK(fs.top5[0].present_num == 877u && fs.top5[0].dt_ms == 42.50f, "top5[0] is 42.50ms spike");
    CHECK(fs.top5[1].present_num == 655u && fs.top5[1].dt_ms == 35.00f, "top5[1] is 35.00ms spike");
    CHECK(fs.top5[0].faults == 14u && fs.top5[0].swap_reads == 3u && fs.top5[0].pso_compiles == 2u,
          "top5[0] preserved spike counters");
    CHECK(j.find("\"frames\":1000") != std::string::npos, "json frames=1000");
    CHECK(j.find("\"p99_ms\":20.000") != std::string::npos, "json p99_ms=20.000");
    CHECK(j.find("\"p999_ms\":35.000") != std::string::npos, "json p999_ms=35.000");
    CHECK(j.find("\"max_ms\":42.500") != std::string::npos, "json max_ms=42.500");
    CHECK(j.find("\"overlap_pct\":50.00") != std::string::npos, "json overlap_pct=50.00");
    CHECK(j.find("\"syncpt_wait_ms\":2.00") != std::string::npos, "json syncpt_wait_ms=2.00");

    // Reset + wrap past 4096 entries
    fs.Reset();
    CHECK(fs.count == 0u && fs.drops == 0u && fs.top5_count == 0u, "Reset cleared state");
    for (uint32_t i = 0; i < 4200u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 2000u + i;
        s.dt_ms = 16.66f;
        fs.Record(s);
    }
    const std::string jw = fs.FormatJson();
    CHECK(jw.find("\"frames\":4200,\"ring_n\":4096") != std::string::npos, "ring wrap caps ring_n=4096");

    // Cold-cache hitch histogram (>33/>50/>100/>250ms) + compile_stall_ms + cold_compile JSON deltas
    fs.Reset();
    const auto before_def = shader::GetGlobalPsoCompileStats().async_deferred_draws;
    const auto before_done = shader::GetGlobalPsoCompileStats().async_completed_n;
    const float hitch_dts[] = {16.67f, 35.0f, 55.0f, 120.0f, 300.0f};
    for (uint32_t i = 0; i < 5u; ++i) {
        gpu::FrameStatsSample s{};
        s.present_num = 9000u + i;
        s.dt_ms = hitch_dts[i];
        s.pso_compile_ms = (i >= 1u) ? (hitch_dts[i] - 16.0f) : 0.0f;
        fs.Record(s);
    }
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncDeferredDraw();
    shader::RecordAsyncCompletedPso();
    CHECK(fs.hitch_gt33 == 4u && fs.hitch_gt50 == 3u && fs.hitch_gt100 == 2u && fs.hitch_gt250 == 1u,
          "hitch histogram (%u,%u,%u,%u)", fs.hitch_gt33, fs.hitch_gt50, fs.hitch_gt100, fs.hitch_gt250);
    const std::string jh = fs.FormatJson();
    CHECK(jh.find("\"hitch_gt33\":4,\"hitch_gt50\":3,\"hitch_gt100\":2,\"hitch_gt250\":1") != std::string::npos,
          "json hitch histogram");
    CHECK(jh.find("\"async_deferred_draws\":2,\"async_completed_n\":1") != std::string::npos,
          "json cold_compile async deltas");
    CHECK(shader::GetGlobalPsoCompileStats().async_deferred_draws == before_def + 2u &&
          shader::GetGlobalPsoCompileStats().async_completed_n == before_done + 1u,
          "GlobalPsoTelemetry async counters incremented");
    std::printf("  PASS\n");
}

static void TestColdCacheInvariants() {
    std::printf("[TEST] Cold-Cache SPIR-V Set Rewrite & PendingAco Invariants...\n");
    // 1. RewriteSpirvDescriptorSet: OpDecorate <id> DescriptorSet 0 -> 1 preserves validity & bindings
    {
        std::vector<uint32_t> spv(std::begin(gpu::kTestVertSpv), std::end(gpu::kTestVertSpv));
        uint32_t ds_before = 0u, bind_before = 0u;
        size_t i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds_before;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_before;
            }
            i += wc;
        }
        CHECK(ds_before == 1u && bind_before == 1u, "kTestVertSpv has 1 DescriptorSet=0 and 1 Binding=0");
        shader::RewriteSpirvDescriptorSet(spv, 1u);
        uint32_t ds0_after = 0u, ds1_after = 0u, bind_after = 0u;
        i = 5u;
        while (i < spv.size()) {
            const uint32_t wc = spv[i] >> 16;
            const uint32_t op = spv[i] & 0xFFFFu;
            if (wc == 0u || i + wc > spv.size()) break;
            if (op == 71u && wc == 4u) {
                if (spv[i + 2u] == 34u && spv[i + 3u] == 0u) ++ds0_after;
                if (spv[i + 2u] == 34u && spv[i + 3u] == 1u) ++ds1_after;
                if (spv[i + 2u] == 33u && spv[i + 3u] == 0u) ++bind_after;
            }
            i += wc;
        }
        CHECK(ds0_after == 0u && ds1_after == 1u && bind_after == 1u,
              "RewriteSpirvDescriptorSet rewrote only DescriptorSet 0->1");
        spvtools::SpirvTools tools(SPV_ENV_VULKAN_1_3);
        CHECK(tools.Validate(spv), "Rewritten SPIR-V passes spirv-val");
    }
    // 2. PendingAcoJob preserves is_swapchain flag for Layer 3B critical-pass protection
    {
        shader::PipelineCache pc;
        shader::PipelineCache::PendingAcoJob j{};
        j.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j.pipeline_id = 7u;
        j.is_swapchain = true;
        pc.EnqueuePendingAco(std::move(j));
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 1u && taken[0].is_swapchain, "PendingAcoJob preserves is_swapchain");
    }
    // 3. Split-set non-GS VS+FS with sparse varyings (Generic0 + Generic2, skipping Generic1)
    //    must preserve Location 2 in BOTH VS output and FS input (guards against accidental
    //    geometry::Pack running on pre-translated non-GS FS IR) AND survive StageRamCache reuse.
    {
        using Shader::Ampere::Instruction;
        constexpr size_t kArenaSz = 0x20000000ull;
        void* fm_raw = mmap(nullptr, kArenaSz, PROT_READ | PROT_WRITE,
                            MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
        CHECK(fm_raw != MAP_FAILED, "mmap sparse-varying test arena");
        if (fm_raw != MAP_FAILED) {
            auto* fm = static_cast<uint8_t*>(fm_raw);
            constexpr uint64_t kVsVa = 0x10000000ull;
            constexpr uint64_t kFsVa = 0x10001000ull;
            constexpr Instruction kExit{{0x0000794du, 0u, 0x03800000u, 0u}};
            auto make_mov_f = [](uint32_t rd, uint32_t bits) -> Instruction {
                return Instruction{{0x00007802u | ((rd & 0xFFu) << 16), bits, 0x00000f00u, 0x000fe200u}};
            };
            auto make_ast = [](uint32_t addr, uint32_t reg, uint32_t comps) -> Instruction {
                return Instruction{{0xff007322u, (reg & 0xFFu) | ((addr & 0x3FFu) << 8),
                                    0x000000ffu | (((comps - 1u) & 3u) << 10), 0u}};
            };
            auto make_ipa = [](uint32_t rd, uint32_t addr) -> Instruction {
                return Instruction{{0x00007326u | ((rd & 0xFFu) << 16), 0x000000ffu,
                                    ((addr >> 2) & 0xFFu) | (7u << 17), 0u}};
            };

            // VS SPH (128B): sph_type=1, version=3, shader_type=1 (VertexB), omap Position + Generic0 + Generic2
            uint8_t vs_hdr[128]{};
            const uint32_t vs_c0 = 1u | (3u << 5) | (1u << 10);
            std::memcpy(vs_hdr + 0x00, &vs_c0, 4);
            vs_hdr[0x37] = 0xF0u; // omap_systemb position xyzw
            vs_hdr[0x38] = 0x0Fu; // omap_generic_vector[0] low nibble = Generic0 xyzw
            vs_hdr[0x39] = 0x0Fu; // omap_generic_vector[1] low nibble = Generic2 xyzw (Generic1 skipped!)
            std::memcpy(fm + kVsVa, vs_hdr, sizeof(vs_hdr));
            const Instruction vs_prog[] = {
                make_mov_f(0u, 0x3f800000u),
                make_mov_f(1u, 0x3f800000u),
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                make_ast(0x70u, 0u, 4u), // Position
                make_ast(0x80u, 0u, 1u), // Generic0.x
                make_ast(0xA0u, 1u, 1u), // Generic2.x (skipping Generic1 = 0x90)
                kExit,
            };
            std::memcpy(fm + kVsVa + 128u, vs_prog, sizeof(vs_prog));

            // FS SPH (128B): sph_type=2, version=3, shader_type=5 (Fragment), imap Generic0 & Generic2, omap RT0 RGBA
            uint8_t fs_hdr[128]{};
            const uint32_t fs_c0 = 2u | (3u << 5) | (5u << 10);
            std::memcpy(fs_hdr + 0x00, &fs_c0, 4);
            fs_hdr[0x18 + 0u] = 0x55u; // imap_generic_vector[0] Perspective
            fs_hdr[0x18 + 2u] = 0x55u; // imap_generic_vector[2] Perspective (Generic1 unused!)
            const uint32_t fs_omap_target = 0xFu;
            std::memcpy(fs_hdr + 0x48, &fs_omap_target, 4);
            std::memcpy(fm + kFsVa, fs_hdr, sizeof(fs_hdr));
            const Instruction fs_prog[] = {
                make_ipa(0u, 0x80u), // R0 = Generic0.x (Location 0)
                make_ipa(1u, 0xA0u), // R1 = Generic2.x (Location 2)
                make_mov_f(2u, 0x3f800000u),
                make_mov_f(3u, 0x3f800000u),
                kExit,
            };
            std::memcpy(fm + kFsVa + 128u, fs_prog, sizeof(fs_prog));

            shader::ShaderEnvContext env{};
            env.fastmem_base = fm;
            env.translate_va = [](uint64_t gva, void*) -> uint64_t {
                return (gva >= 0x10000000ull && gva < 0x18000000ull) ? gva : 0ull;
            };
            env.split_descriptor_sets = true;
            shader::ClearStageRamCache();
            const auto pair1 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
            CHECK(pair1.ok, "Sparse-varying split-set VS+FS compile failed: %s", pair1.error);
            if (pair1.ok) {
                std::string vs_err, fs_err;
                CHECK(ValidateSpirv(pair1.vs_spirv, &vs_err), "Sparse-varying VS SPIR-V invalid: %s", vs_err.c_str());
                CHECK(ValidateSpirv(pair1.fs_spirv, &fs_err), "Sparse-varying FS SPIR-V invalid: %s", fs_err.c_str());
                auto collect_var_locations = [](const std::vector<uint32_t>& spv, uint32_t storage_cls) {
                    std::unordered_map<uint32_t, uint32_t> var_sc;
                    std::vector<uint32_t> locs;
                    size_t i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 59u && wc >= 4u) var_sc[spv[i + 2u]] = spv[i + 3u]; // OpVariable
                        i += wc;
                    }
                    i = 5u;
                    while (i < spv.size()) {
                        const uint32_t wc = spv[i] >> 16;
                        const uint32_t op = spv[i] & 0xFFFFu;
                        if (wc == 0u || i + wc > spv.size()) break;
                        if (op == 71u && wc == 4u && spv[i + 2u] == 30u) { // OpDecorate Location
                            auto it = var_sc.find(spv[i + 1u]);
                            if (it != var_sc.end() && it->second == storage_cls) locs.push_back(spv[i + 3u]);
                        }
                        i += wc;
                    }
                    std::sort(locs.begin(), locs.end());
                    return locs;
                };
                // StorageClass Input = 1, Output = 3
                const auto vs_out_locs = collect_var_locations(pair1.vs_spirv, 3u);
                const auto fs_in_locs = collect_var_locations(pair1.fs_spirv, 1u);
                const bool vs_has_loc2 = std::binary_search(vs_out_locs.begin(), vs_out_locs.end(), 2u);
                const bool fs_has_loc2 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 2u);
                const bool fs_has_loc1 = std::binary_search(fs_in_locs.begin(), fs_in_locs.end(), 1u);
                CHECK(vs_has_loc2 && fs_has_loc2 && !fs_has_loc1,
                      "Non-GS split-set FS must preserve Location 2 (not pack to Location 1): vs_has2=%d fs_has2=%d fs_has1=%d",
                      vs_has_loc2, fs_has_loc2, fs_has_loc1);
                // Compile a second time to exercise StageRamCache hit + ClearStageRamCache
                const auto pair2 = shader::CompileSwitch2GraphicsPairToSpirv(fm, kVsVa, kVsVa, kFsVa, kFsVa, &env);
                CHECK(pair2.ok && pair2.vs_spirv == pair1.vs_spirv && pair2.fs_spirv == pair1.fs_spirv,
                      "StageRamCache hit returned identical VS+FS SPIR-V");
                shader::ClearStageRamCache();
            }
            munmap(fm_raw, kArenaSz);
        }
    }
    std::printf("  PASS\n");
}

void TestWave4And5PerformanceInvariants() {
    std::printf("[TEST] Wave 4/5 Performance & Pipeline Invariants...\n");

    // 1. DeswizzleBlockLinearAlignedTiles multi-worker tile-range parity vs DeswizzleBlockLinearAligned
    {
        struct Case { uint32_t wb; uint32_t hb; uint32_t bpb; uint32_t bh; uint32_t gx_ov; bool maxwell; };
        const Case cases[] = {
            {64u, 64u, 4u, 1u, 0u, false},
            {143u, 382u, 16u, 4u, 0u, false}, // 1144x3056 ASTC/BCn-like non-pow2 tile geometry
            {96u, 72u, 8u, 2u, 16u, false},
            {48u, 40u, 16u, 8u, 0u, true},
        };
        for (const auto& c : cases) {
            const uint32_t min_gx = (c.wb * c.bpb + 63u) / 64u;
            const uint32_t gx = (c.gx_ov > min_gx) ? c.gx_ov : min_gx;
            const uint32_t bh_eff = c.bh > 0u ? c.bh : 1u;
            const uint32_t gobs_y = (c.hb + 7u) / 8u;
            const uint32_t by = (gobs_y + bh_eff - 1u) / bh_eff;
            const size_t src_sz = static_cast<size_t>(gx) * by * bh_eff * 512u;
            const size_t dst_sz = static_cast<size_t>(c.wb) * c.hb * c.bpb;
            std::vector<uint8_t> src(src_sz);
            for (size_t i = 0; i < src_sz; ++i) src[i] = static_cast<uint8_t>((i * 131u + 17u) ^ (i >> 7));
            std::vector<uint8_t> ref_dst(dst_sz, 0xCCu);
            std::vector<uint8_t> par_dst(dst_sz, 0xCCu);
            gpu::DeswizzleBlockLinearAligned(ref_dst.data(), src.data(), c.wb, c.hb, c.bpb, c.bh, c.gx_ov, c.maxwell);
            const uint32_t tiles = gpu::BlockLinearTileCount(c.wb, c.hb, c.bpb, c.bh);
            CHECK(tiles == by * min_gx && tiles > 0u, "BlockLinearTileCount matches by*min_gx");
            for (uint32_t w = 0; w < 4u; ++w) {
                const uint32_t t0 = (tiles * w) / 4u;
                const uint32_t t1 = (tiles * (w + 1u)) / 4u;
                gpu::DeswizzleBlockLinearAlignedTiles(par_dst.data(), src.data(), c.wb, c.hb, c.bpb,
                                                      c.bh, c.gx_ov, t0, t1, c.maxwell);
            }
            CHECK(ref_dst == par_dst,
                  "DeswizzleBlockLinearAlignedTiles 4-slice parity failed (%ux%u bpb=%u bh=%u)",
                  c.wb, c.hb, c.bpb, c.bh);
        }
    }

    // 2. Two-Stage Cold PSO Split queue & CommitPendingAco OOM/out-of-range safety
    {
        shader::PipelineCache pc;
        CHECK(!pc.HasPendingAco() && pc.PendingAcoCount() == 0u, "PipelineCache starts with 0 pending ACO jobs");
        shader::PipelineCache::PendingAcoJob j1{};
        j1.kind = shader::PipelineCache::PendingAcoKind::Graphics;
        j1.pipeline_id = 1u;
        j1.vs_gpu_va = 0x10000000ull;
        shader::PipelineCache::PendingAcoJob j2{};
        j2.kind = shader::PipelineCache::PendingAcoKind::Compute;
        j2.pipeline_id = 2u;
        j2.vs_gpu_va = 0x20000000ull;
        pc.EnqueuePendingAco(std::move(j1));
        pc.EnqueuePendingAco(std::move(j2));
        CHECK(pc.HasPendingAco() && pc.PendingAcoCount() == 2u, "EnqueuePendingAco queued 2 jobs");
        auto taken = pc.TakePendingAcoJobs();
        CHECK(taken.size() == 2u && !pc.HasPendingAco(), "TakePendingAcoJobs drains queue");
        CHECK(taken[0].kind == shader::PipelineCache::PendingAcoKind::Graphics &&
              taken[1].kind == shader::PipelineCache::PendingAcoKind::Compute,
              "TakePendingAcoJobs preserves FIFO order and kind");
    }

    // 3. ImageRegistry::Find: 1-layer RT must not shadow 8-layer 2D_ARRAY or mismatched BPP
    {
        using namespace mariachii::gpu;
        ImageRegistry reg;
        reg.Clear();
        reg.AddRt(1u, 0x80000000ull, 1024u, 1024u, VK_FORMAT_R16_UNORM, 100ull, false, false, false, false, false);
        reg.AddVol(0u, 0x80000000ull, 1024u, 1024u, 1u, 8u, 4u, 5u, 0x2A8000ull, 0x200000ull,
                   VK_FORMAT_R16_UNORM, 100ull, false, false, 0x0Fu);
        reg.Finalize();
        SurfaceQuery q{};
        q.gpu_va = 0x80000000ull;
        q.width = 1024u;
        q.height = 1024u;
        q.depth = 8u;
        q.tex_type = 5u; // 2D_ARRAY
        q.want_vk_fmt = VK_FORMAT_R16_UNORM;
        const SurfaceMatch m = reg.Find(q);
        CHECK(m.matched && m.kind == SurfaceKind::Vol && m.slot == 0u,
              "8-layer 2D_ARRAY lookup must match Vol slot, not 1-layer Rt");
        // Mismatched BPP query (RGBA32F=16B vs R16_UNORM=2B) must reject
        SurfaceQuery qb{};
        qb.gpu_va = 0x80000000ull;
        qb.width = 1024u;
        qb.height = 1024u;
        qb.depth = 1u;
        qb.tex_type = 1u;
        qb.want_vk_fmt = VK_FORMAT_R32G32B32A32_SFLOAT;
        CHECK(!reg.Find(qb).matched, "Mismatched BPP RT lookup must not falsely match");
    }

    // 4. Mme64Jit dynamic register compare-before-dirty (unchanged write must NOT re-dirty state_dirty_mask)
    {
        gpu::Mme64Interpreter interp;
        gpu::Mme64Jit jit;
        CHECK(jit.Init(512 * 1024), "Mme64Jit::Init for compare-before-dirty test");
        uint32_t le_words[6]{};
        // insn 0 (end=true): r1 = Load0(28) + Zero(0), emit method=Alu0(1) (dynamic R12), data=None(0)
        // insn 1 (delay):    r2 = Load1(29) + Zero(0), emit method=None(0 -> R12), data=Alu0(1)
        gpu::Mme64Interpreter::EncodeInsn(le_words + 0, true, 0, 1, 28, 0, 0u, 1, 0);
        gpu::Mme64Interpreter::EncodeInsn(le_words + 3, false, 0, 2, 29, 0, 0u, 0, 1);
        uint32_t be_words[6]{le_words[2], le_words[1], le_words[0], le_words[5], le_words[4], le_words[3]};
        uint32_t positions[16]{};
        for (auto& p : positions) p = 0xFFFFu;
        positions[3] = 0u;
        uint32_t regs[0x1000]{};
        uint8_t fast_action[0x1000]{};
        uint16_t fast_dirty[0x1000]{};
        fast_dirty[0x200] = 0x0040u;
        jit.SetFastActionTable(fast_action, 0x1000u);
        jit.SetFastDirtyTable(fast_dirty);
        interp.AttachJit(&jit);
        CHECK(interp.LoadSharedMacroBank(be_words, 6u, positions, 16u) == 1u, "LoadSharedMacroBank compare-before-dirty");
        auto fn = jit.GetSlot(3u);
        CHECK(fn != nullptr, "Mme64Jit compiled dynamic-method slot 3");
        if (fn != nullptr) {
            gpu::Mme64JitCtx ctx{};
            ctx.fast_regs = regs;
            ctx.fast_action = fast_action;
            ctx.fast_dirty = fast_dirty;
            ctx.fast_reg_count = 0x1000u;
            ctx.step_budget = 64u;
            ctx.read_fn = [](uint32_t m, void* u) -> uint32_t {
                return static_cast<uint32_t*>(u)[m & 0xFFFu];
            };
            ctx.emit_fn = [](uint32_t m, uint32_t v, void* u) {
                static_cast<uint32_t*>(u)[m & 0xFFFu] = v;
            };
            ctx.user = regs;
            const uint32_t params[2] = {0x200u, 0x12345678u};
            ctx.params = params;
            ctx.param_count = 2u;
            ctx.param_pos = 0u;
            // First write: 0 -> 0x12345678 MUST store and set state_dirty_mask bit 0x40
            fn(&ctx);
            CHECK(regs[0x200] == 0x12345678u, "dynamic write stored value");
            CHECK((ctx.state_dirty_mask & 0x0040u) == 0x0040u, "changed dynamic write dirtied mask");
            // Second identical write: 0x12345678 -> 0x12345678 MUST NOT falsely re-dirty state_dirty_mask!
            ctx.param_pos = 0u;
            ctx.end_next = 0u;
            ctx.stopped = 0u;
            ctx.step_budget = 64u;
            ctx.state_dirty_mask = 0u;
            fn(&ctx);
            CHECK(ctx.state_dirty_mask == 0u, "unchanged dynamic write skipped false dirtying");
        }
    }

    // 5. AdaptiveStaleController camera-spin thrash guard + steady quiet recovery (300f floor)
    {
        gpu::TextureCache::AdaptiveStaleController ctrl{};
        ctrl.OnFrameEnd(1u, 6u);
        CHECK(ctrl.stale_age == 420u, "burst >=6/f raises stale_age from 300f to 420f");
        // Drain moving window past 64 frames, then 2*90 quiet frames drops 420 -> 300
        for (uint32_t f = 2u; f <= 250u; ++f) ctrl.OnFrameEnd(f, 0u);
        CHECK(ctrl.stale_age == 300u, "quiet frames recover stale_age back to 300f floor (got %u)", ctrl.stale_age);
    }

    // 6. A64Jit SP (rn==31) dirty-page skip on STLR / STLUR + reg-offset SIMD stores
    {
        constexpr uint64_t kCodeVa = 0x08000000ull;
        constexpr size_t kMemSz = 4u << 20;
        void* raw = mmap(nullptr, kMemSz, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        CHECK(raw != MAP_FAILED && raw != nullptr, "mmap for SP dirty-skip test");
        if (raw != MAP_FAILED && raw != nullptr) {
            uint8_t* fastmem = static_cast<uint8_t*>(raw) - kCodeVa;
            std::vector<uint8_t> dp(cpu::kDirtyPageEntries, 0u);
            cpu::A64Jit jit;
            CHECK(jit.Init(fastmem, 4u << 20), "A64Jit::Init for SP dirty-skip test");
            jit.SetDirtyPageTable(dp.data());
            // Code at kCodeVa:
            //   stlr x2, [sp]          (0xC89FFE00 | (31<<5) | 2 = 0xC89FFFE2)
            //   stlr x2, [x0]          (0xC89FFE00 | (0<<5)  | 2 = 0xC89FFC02)
            //   str  s1, [sp, x1]      (0xBC206800 | (1<<16) | (31<<5) | 1 = 0xBC216BE1)
            //   str  s1, [x3, x1]      (0xBC206800 | (1<<16) | (3<<5)  | 1 = 0xBC216861)
            //   svc  #0                (0xD4000001)
            const uint32_t code[] = {
                0xC89FFFE2u, // stlr x2, [sp]
                0xC89FFC02u, // stlr x2, [x0]
                0xBC216BE1u, // str s1, [sp, x1]
                0xBC216861u, // str s1, [x3, x1]
                0xD4000001u, // svc #0
            };
            std::memcpy(fastmem + kCodeVa, code, sizeof(code));
            cpu::CpuState st{};
            jit.InitState(st, /*core_id=*/0u, kCodeVa, kCodeVa + 0x10000ull);
            st.dirty_pages = dp.data();
            st.x[0] = kCodeVa + 0x20000ull; // page 2 (non-SP STLR)
            st.x[3] = kCodeVa + 0x30000ull; // page 3 (non-SP SIMD reg-off)
            st.x[1] = 0x10ull;
            st.x[2] = 0xCAFEBABE11223344ull;
            st.v[1][0] = 0x3F800000ull;
            const auto hr = jit.RunUntilHalt(st);
            CHECK(hr == cpu::HaltReason::Svc, "SP dirty-skip block exited via SVC");
            uint64_t v_sp = 0, v_x0 = 0;
            uint32_t f_sp = 0, f_x3 = 0;
            std::memcpy(&v_sp, fastmem + st.sp, 8);
            std::memcpy(&v_x0, fastmem + st.x[0], 8);
            std::memcpy(&f_sp, fastmem + st.sp + 0x10ull, 4);
            std::memcpy(&f_x3, fastmem + st.x[3] + 0x10ull, 4);
            CHECK(v_sp == 0xCAFEBABE11223344ull && v_x0 == 0xCAFEBABE11223344ull, "STLR wrote both SP and X0");
            CHECK(f_sp == 0x3F800000u && f_x3 == 0x3F800000u, "SIMD reg-off STR wrote both SP and X3");
            const uint64_t p_sp = (st.sp >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x0 = (st.x[0] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            const uint64_t p_x3 = (st.x[3] >> cpu::kDirtyPageShift) & cpu::kDirtyPageMask;
            CHECK(dp[p_sp] == 0u, "SP-based STLR and SIMD reg-off STR skipped dirty_pages mark");
            CHECK(dp[p_x0] == 1u && dp[p_x3] == 1u, "Non-SP STLR and SIMD reg-off STR marked dirty_pages");
            jit.Shutdown();
            munmap(raw, kMemSz);
        }
    }

    std::printf("  PASS\n");
}

void TestAdaptiveFrameGen() {
    std::printf("[TEST] Adaptive Frame Generation (Config, Pure Adaptive Scheduler, LSFG 4 Loader + DXBC->SPIR-V)...\n");

    // 1. Config defaults & INI round-trip (default = MihawkGen, target = 120 FPS; no x2/x3 multipliers).
    {
        ui::MariachiiConfig cfg{};
        CHECK(cfg.frame_gen_mode == ui::FrameGenMode::MihawkGen,
              "default frame_gen_mode must be MihawkGen (got %u)",
              static_cast<unsigned>(cfg.frame_gen_mode));
        CHECK(cfg.frame_gen_target_fps == 120u,
              "default frame_gen_target_fps must be 120 (got %u)", cfg.frame_gen_target_fps);

        char tmp_path[128];
        std::snprintf(tmp_path, sizeof(tmp_path), "/tmp/mariachii_%ld_fg_cfg.ini",
                      static_cast<long>(getpid()));

        // Save/load Lsfg4 + 90 FPS
        cfg.frame_gen_mode = ui::FrameGenMode::Lsfg4;
        cfg.frame_gen_target_fps = 90u;
        CHECK(cfg.Save(tmp_path), "MariachiiConfig::Save(Lsfg4/90) failed");
        ui::MariachiiConfig loaded{};
        CHECK(loaded.Load(tmp_path), "MariachiiConfig::Load(Lsfg4/90) failed");
        CHECK(loaded.frame_gen_mode == ui::FrameGenMode::Lsfg4 && loaded.frame_gen_target_fps == 90u,
              "FrameGen config round-trip Lsfg4/90 mismatch");

        // Save/load Off + 60 FPS
        cfg.frame_gen_mode = ui::FrameGenMode::Off;
        cfg.frame_gen_target_fps = 60u;
        CHECK(cfg.Save(tmp_path) && loaded.Load(tmp_path), "FrameGen config round-trip Off/60 failed");
        CHECK(loaded.frame_gen_mode == ui::FrameGenMode::Off && loaded.frame_gen_target_fps == 60u,
              "FrameGen config round-trip Off/60 mismatch");

        // Verify numeric & symbolic parsing + out-of-range sanitization
        if (FILE* f = std::fopen(tmp_path, "wb")) {
            std::fputs("frame_gen_mode=lsfg4\nframe_gen_target_fps=144\n", f);
            std::fclose(f);
        }
        CHECK(loaded.Load(tmp_path) && loaded.frame_gen_mode == ui::FrameGenMode::Lsfg4 &&
                  loaded.frame_gen_target_fps == 144u,
              "symbolic frame_gen_mode=lsfg4 and target=144 failed");

        if (FILE* f = std::fopen(tmp_path, "wb")) {
            std::fputs("frame_gen_mode=mihawkgen\nframe_gen_target_fps=999\n", f);
            std::fclose(f);
        }
        CHECK(loaded.Load(tmp_path) && loaded.frame_gen_mode == ui::FrameGenMode::MihawkGen &&
                  loaded.frame_gen_target_fps == 144u,
              "invalid high target_fps should sanitize to 144 (got %u)", loaded.frame_gen_target_fps);

        std::remove(tmp_path);
    }

    // 2. Pure Adaptive Frame Generation Scheduler math (timestamps, fractional t in (0,1), NO x2/x3 multipliers).
    {
        // 2a. 60 FPS source -> 120 FPS target on 120 Hz display: 1 generated (t ~ 0.50) + 1 real per interval.
        gpu::AdaptiveFrameGenScheduler sched;
        gpu::AdaptiveFrameGenScheduler::Config cfg{};
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 120000u && sched.WantsHighRefreshOutput(),
              "120 target on 120 Hz display must run at 120 Hz");

        const uint64_t step60 = 1000000000ull / 60ull; // 16.6667 ms
        uint64_t t_ns = 1000000000ull;
        const auto p0 = sched.OnRealFrame(t_ns);
        using SlotKind = gpu::AdaptiveFrameGenScheduler::SlotKind;
        CHECK(p0.slot_count == 1u && p0.slots[0].kind == SlotKind::PassthroughCurr && p0.slots[0].t == 1.0f,
              "first frame must be passthrough (no history yet)");

        uint32_t gen_count_60 = 0u;
        for (int f = 1; f <= 30; ++f) {
            t_ns += step60;
            const auto plan = sched.OnRealFrame(t_ns);
            CHECK(plan.slot_count == 2u, "60->120 frame %d expected 2 slots (got %u)", f, plan.slot_count);
            CHECK(plan.slots[0].kind == SlotKind::Generated && std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "60->120 slot 0 expected t~0.50 (got %.3f)", plan.slots[0].t);
            CHECK(plan.slots[1].kind == SlotKind::PassthroughCurr && plan.slots[1].t == 1.0f,
                  "60->120 slot 1 expected real frame");
            gen_count_60 += plan.generated_count;
        }
        CHECK(gen_count_60 == 30u, "60->120 over 30 frames expected 30 generated frames (got %u)", gen_count_60);
        const auto tel60 = sched.GetTelemetry();
        CHECK(tel60.output_fps > 115.0f && tel60.output_fps < 125.0f,
              "60->120 output FPS should be ~120 (got %.1f)", tel60.output_fps);

        // 2b. Non-integer 48 FPS source -> 120 FPS target (2.5x adaptive ratio! Proves NO fixed x2/x3 logic).
        sched.Reset();
        const uint64_t step48 = 1000000000ull / 48ull; // 20.8333 ms (2.5x of 8.3333 ms)
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        std::vector<float> all_ts;
        uint32_t total_slots_48 = 0u;
        for (int f = 1; f <= 20; ++f) {
            t_ns += step48;
            const auto plan = sched.OnRealFrame(t_ns);
            total_slots_48 += plan.slot_count;
            for (uint32_t s = 0; s < plan.slot_count; ++s) {
                CHECK(plan.slots[s].t > 0.0f && plan.slots[s].t <= 1.0f,
                      "adaptive t must lie in (0, 1] (got %.4f)", plan.slots[s].t);
                if (s > 0) {
                    CHECK(plan.slots[s].t > plan.slots[s - 1].t,
                          "adaptive t must be strictly increasing within frame interval");
                }
                all_ts.push_back(plan.slots[s].t);
            }
        }
        // Over 20 intervals at 48 Hz (416.67 ms), 120 Hz target should produce exactly 50 presentation slots!
        CHECK(total_slots_48 == 50u,
              "48->120 adaptive pacing over 20 frames must emit 50 total slots (2.5x), got %u",
              total_slots_48);
        // Verify fractional non-half t values (~0.4, ~0.8, ~0.2, ~0.6) actually appeared!
        bool saw_frac_04 = false, saw_frac_08 = false, saw_frac_02 = false, saw_frac_06 = false;
        for (float tv : all_ts) {
            if (std::fabs(tv - 0.4f) < 0.04f) saw_frac_04 = true;
            if (std::fabs(tv - 0.8f) < 0.04f) saw_frac_08 = true;
            if (std::fabs(tv - 0.2f) < 0.04f) saw_frac_02 = true;
            if (std::fabs(tv - 0.6f) < 0.04f) saw_frac_06 = true;
        }
        CHECK(saw_frac_04 && saw_frac_08 && saw_frac_02 && saw_frac_06,
              "48->120 adaptive scheduler must produce fractional t={0.4, 0.8, 0.2, 0.6} (not fixed x2)");

        // 2c. Variable / jittering source FPS (38..57 FPS) -> steady ~120 FPS output.
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t jitter_dt[8] = {
            26315789ull, 17543860ull, 22222222ull, 18518518ull,
            25000000ull, 19230769ull, 21739130ull, 17857143ull
        };
        uint64_t total_dt_ns = 0u;
        uint32_t total_jitter_slots = 0u;
        for (int f = 0; f < 40; ++f) {
            const uint64_t dt = jitter_dt[f & 7];
            t_ns += dt;
            total_dt_ns += dt;
            const auto plan = sched.OnRealFrame(t_ns);
            total_jitter_slots += plan.slot_count;
            CHECK(plan.slot_count >= 1u && plan.slot_count <= gpu::AdaptiveFrameGenScheduler::kMaxPlanSlots,
                  "jitter slot count out of bounds");
        }
        const double avg_out_fps = static_cast<double>(total_jitter_slots) * 1e9 / static_cast<double>(total_dt_ns);
        CHECK(avg_out_fps > 116.0 && avg_out_fps < 124.0,
              "variable source FPS -> 120 target should average ~120 FPS (got %.2f)", avg_out_fps);

        // 2d. Display refresh fallback: 120 FPS target on a 60 Hz display caps to 60 Hz.
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 60000u;
        cfg.cap_to_display = true;
        sched.Configure(cfg);
        CHECK(sched.EffectiveTargetMilliHz() == 60000u && !sched.WantsHighRefreshOutput(),
              "120 target on 60 Hz display must cap to 60 Hz");

        // 60 FPS source on 60 Hz display -> zero generated frames (clean passthrough).
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        uint32_t gen_at_cap = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step60;
            gen_at_cap += sched.OnRealFrame(t_ns).generated_count;
        }
        CHECK(gen_at_cap == 0u, "60 FPS source at 60 Hz cap must emit 0 generated frames (got %u)", gen_at_cap);

        // 30 FPS source on 60 Hz display -> still adaptively lifts to 60 FPS (1 generated t=0.5 per frame)!
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        const uint64_t step30 = 1000000000ull / 30ull;
        uint32_t gen_30_to_60 = 0u;
        for (int f = 1; f <= 15; ++f) {
            t_ns += step30;
            const auto plan = sched.OnRealFrame(t_ns);
            gen_30_to_60 += plan.generated_count;
            CHECK(plan.slot_count == 2u && plan.slots[0].kind == SlotKind::Generated &&
                      std::fabs(plan.slots[0].t - 0.5f) < 0.03f,
                  "30->60 on 60 Hz display should synthesize t=0.50");
        }
        CHECK(gen_30_to_60 == 15u, "30->60 expected 15 generated frames (got %u)", gen_30_to_60);

        // 2e. Discontinuity (>200 ms stall/scene load) must reset history cleanly with 0 generated frames.
        const uint64_t disc_before = sched.GetTelemetry().discontinuities;
        const auto p_disc = sched.OnRealFrame(t_ns + 350000000ull);
        CHECK(p_disc.passthrough_only && p_disc.generated_count == 0u && p_disc.slot_count == 1u &&
                  sched.GetTelemetry().discontinuities == disc_before + 1u,
              "350 ms gap must trigger discontinuity passthrough");

        // 2f. Disabled scheduler -> always passthrough.
        cfg.enabled = false;
        sched.Configure(cfg);
        const auto p_off = sched.OnRealFrame(t_ns + 366000000ull);
        CHECK(p_off.slot_count == 1u && p_off.slots[0].kind == SlotKind::PassthroughCurr &&
                  p_off.generated_count == 0u,
              "disabled scheduler must pass through untouched");

        // 2g. GPU-headroom dynamic cap (max_gen_override):
        //  - override=0 -> clean passthrough (heavy 60 FPS title with no GPU headroom).
        //  - override=1 on 30 FPS source @ 120 Hz target -> evenly paced t=0.50 @ +0ms,
        //    real @ +16.67ms (60 FPS) instead of 3x burst or bunched t=0.25.
        cfg.enabled = true;
        cfg.target_fps = 120u;
        cfg.display_refresh_mhz = 120000u;
        cfg.max_generated_per_pair = 3u;
        sched.Configure(cfg);
        sched.Reset();
        t_ns = 1000000000ull;
        sched.OnRealFrame(t_ns);
        t_ns += step60;
        const auto p_cap0 = sched.OnRealFrame(t_ns, 0u);
        CHECK(p_cap0.passthrough_only && p_cap0.slot_count == 1u && p_cap0.generated_count == 0u,
              "max_gen_override=0 must emit clean passthrough");
        sched.Reset();
        t_ns = 2000000000ull;
        sched.OnRealFrame(t_ns);
        for (int f = 1; f <= 8; ++f) {
            t_ns += step30;
            const auto p_cap1 = sched.OnRealFrame(t_ns, 1u);
            CHECK(p_cap1.slot_count == 2u && p_cap1.generated_count == 1u &&
                      p_cap1.slots[0].kind == SlotKind::Generated &&
                      std::fabs(p_cap1.slots[0].t - 0.5f) < 0.02f &&
                      p_cap1.slots[1].kind == SlotKind::PassthroughCurr &&
                      p_cap1.target_period_ns >= 16000000ull &&
                      p_cap1.target_period_ns <= 17000000ull,
                  "30 FPS capped to max_gen_override=1 must pace evenly at ~16.67 ms (t=0.50)");
        }
    }

    // 3. LSFG 4 User DLL Loader + SM 5.0 DXBC -> SPIR-V 1.5 Translator + spirv-val verification.
    {
        char tmp_dir[96];
        std::snprintf(tmp_dir, sizeof(tmp_dir), "/tmp/mariachii_%ld_lsfg4", static_cast<long>(getpid()));
        const std::string missing_path = std::string(tmp_dir) + "_missing.dll";
        const std::string bad_path = std::string(tmp_dir) + "_bad.dll";
        const std::string v3_path = std::string(tmp_dir) + "_v3.dll";
        const std::string partial_path = std::string(tmp_dir) + "_partial.dll";
        const std::string valid_path = std::string(tmp_dir) + "_v4.dll";

        // 3a. Missing file
        const auto probe_missing = gpu::InspectLsfg4DllFile(missing_path);
        CHECK(probe_missing.status == gpu::Lsfg4Status::Missing && !probe_missing.IsReady(),
              "missing DLL must report Lsfg4Status::Missing");

        // 3b. Invalid/corrupt non-PE file
        if (FILE* f = std::fopen(bad_path.c_str(), "wb")) {
            const char junk[] = "NOT_A_PE_FILE_1234567890";
            std::fwrite(junk, 1, sizeof(junk), f);
            std::fclose(f);
        }
        const auto probe_bad = gpu::InspectLsfg4DllFile(bad_path);
        CHECK(probe_bad.status == gpu::Lsfg4Status::InvalidPe && !probe_bad.IsReady(),
              "non-PE file must report Lsfg4Status::InvalidPe");

        // Helper: build a valid minimal SM 5.0 DXBC compute shader (cs_5_0) containing
        // cb0, t0, s0, u0, vThreadID, sample_indexable, mad, store_uav_typed, ret.
        auto make_synthetic_cs5_dxbc = []() -> std::vector<uint8_t> {
            std::vector<uint32_t> shex;
            shex.push_back(0x00050050u); // cs_5_0 (type=5, major=5, minor=0)
            shex.push_back(0u);          // token count patched below

            auto emit = [&](std::initializer_list<uint32_t> words) {
                for (uint32_t w : words) shex.push_back(w);
            };
            // dcl_globalFlags refactoringAllowed (op=106, len=1)
            emit({106u | (1u << 24) | (1u << 11)});
            // dcl_constantbuffer cb0[2], immediateIndexed (op=89, len=4)
            // operand cb0[2]: 4-comp(2), mask(0), 1-comp-sel, type=CB(8), 2D index(2), imm32/imm32
            emit({89u | (4u << 24), 0x00208002u, 0u, 2u});
            // dcl_sampler s0, mode_default (op=90, len=3)
            emit({90u | (3u << 24), 0x00103000u, 0u});
            // dcl_resource_texture2d (float,float,float,float) t0 (op=88, dim=2(2D) in bits 11..15, len=4)
            emit({88u | (4u << 24) | (2u << 11), 0x00107000u, 0u, 0x00005555u});
            // dcl_uav_typed_texture2d (float,float,float,float) u0 (op=156, dim=2(2D) in bits 11..15, len=4)
            emit({156u | (4u << 24) | (2u << 11), 0x0011E000u, 0u, 0x00005555u});
            // dcl_input vThreadID.xy (op=95, len=2, type=32 ThreadID, mask xy = 0x3)
            emit({95u | (2u << 24), 0x00020032u});
            // dcl_temps 2 (op=104, len=2)
            emit({104u | (2u << 24), 2u});
            // dcl_thread_group 8, 8, 1 (op=155, len=4)
            emit({155u | (4u << 24), 8u, 8u, 1u});
            // utof r0.xy, vThreadID.xyxx (op=86, len=4)
            emit({86u | (4u << 24), 0x00100032u, 0u, 0x00020046u});
            // mad r0.xy, r0.xyxx, cb0[0].xyxx, cb0[0].zwzz (op=50, len=11)
            emit({50u | (11u << 24),
                  0x00100032u, 0u,             // dst r0.xy
                  0x00100046u, 0u,             // src0 r0.xyxx
                  0x00208046u, 0u, 0u,         // src1 cb0[0].xyxx
                  0x00208AE6u, 0u, 0u});       // src2 cb0[0].zwzz (swizzle z=2,w=3,z=2,z=2 -> 0xAE)
            // sample_l r1.xyzw, r0.xyxx, t0.xyzw, s0, l(0.0) (op=72, len=11)
            emit({72u | (11u << 24),
                  0x001000F2u, 1u,             // dst r1.xyzw
                  0x00100046u, 0u,             // coord r0.xyxx
                  0x00107E46u, 0u,             // t0.xyzw
                  0x00103000u, 0u,             // s0
                  0x00004001u, 0u});           // l(0.0f) scalar imm32
            // store_uav_typed u0.xyzw, vThreadID.xyyy, r1.xyzw (op=164, len=6)
            emit({164u | (6u << 24),
                  0x0011E0F2u, 0u,             // dst u0.xyzw
                  0x00020546u,                 // addr vThreadID.xyyy
                  0x00100E46u, 1u});           // val r1.xyzw
            // ret (op=62, len=1)
            emit({62u | (1u << 24)});

            shex[1] = static_cast<uint32_t>(shex.size());

            // Wrap SHEX chunk in a valid DXBC container.
            const uint32_t shex_bytes = static_cast<uint32_t>(shex.size() * 4u);
            const uint32_t chunk_off = 36u;
            const uint32_t total_sz = chunk_off + 8u + shex_bytes;
            std::vector<uint8_t> dxbc(total_sz, 0u);
            std::memcpy(dxbc.data(), "DXBC", 4u);
            const uint32_t ver1 = 1u, nchunks = 1u;
            std::memcpy(dxbc.data() + 20u, &ver1, 4u);
            std::memcpy(dxbc.data() + 24u, &total_sz, 4u);
            std::memcpy(dxbc.data() + 28u, &nchunks, 4u);
            std::memcpy(dxbc.data() + 32u, &chunk_off, 4u);
            std::memcpy(dxbc.data() + chunk_off, "SHEX", 4u);
            std::memcpy(dxbc.data() + chunk_off + 4u, &shex_bytes, 4u);
            std::memcpy(dxbc.data() + chunk_off + 8u, shex.data(), shex_bytes);
            return dxbc;
        };

        // Helper: build a synthetic PE32+ image with an `.rsrc` section holding given RT_RCDATA IDs
        // plus an RT_VERSION resource containing UTF-16LE FileVersion="3.3.0.0".
        auto build_synthetic_pe = [](const std::vector<std::pair<uint32_t, std::vector<uint8_t>>>& rcdata,
                                     const char* version_str) -> std::vector<uint8_t> {
            // Build UTF-16LE version blob
            std::vector<uint8_t> ver_blob(64u, 0u);
            auto append_u16_str = [&](const char* s) {
                for (size_t i = 0; s[i]; ++i) {
                    ver_blob.push_back(static_cast<uint8_t>(s[i]));
                    ver_blob.push_back(0u);
                }
                ver_blob.push_back(0u);
                ver_blob.push_back(0u);
                while (ver_blob.size() & 3u) ver_blob.push_back(0u);
            };
            append_u16_str("FileVersion");
            append_u16_str(version_str);
            append_u16_str("ProductName");
            append_u16_str("SyntheticTestDLL");

            const uint32_t kPeOff = 0x80u;
            const uint32_t kRsrcRawOff = 0x400u;
            const uint32_t kRsrcRva = 0x1000u;

            // Build `.rsrc` section bytes:
            //  Root dir (2 types: RT_RCDATA=10, RT_VERSION=16)
            //  Type10 dir (rcdata.size() entries)
            //  Type16 dir (1 entry: ID=1)
            //  Lang dirs (rcdata.size() + 1, each 1 entry -> DataEntry)
            //  DataEntries (rcdata.size() + 1, 16 bytes each)
            //  Raw payloads
            std::vector<uint8_t> rsrc;
            auto put32 = [&](size_t off, uint32_t v) { std::memcpy(rsrc.data() + off, &v, 4u); };
            auto put16 = [&](size_t off, uint16_t v) { std::memcpy(rsrc.data() + off, &v, 2u); };

            const uint32_t n_rc = static_cast<uint32_t>(rcdata.size());
            const uint32_t root_sz = 16u + 2u * 8u;
            const uint32_t t10_off = root_sz;
            const uint32_t t10_sz = 16u + n_rc * 8u;
            const uint32_t t16_off = t10_off + t10_sz;
            const uint32_t t16_sz = 16u + 1u * 8u;
            const uint32_t lang_base = t16_off + t16_sz;
            const uint32_t n_leaves = n_rc + 1u;
            const uint32_t data_entry_base = lang_base + n_leaves * 24u;
            const uint32_t payload_base = (data_entry_base + n_leaves * 16u + 15u) & ~15u;
            rsrc.resize(payload_base, 0u);

            // Root dir
            put16(14u, 2u);
            put32(16u, 10u);
            put32(20u, 0x80000000u | t10_off);
            put32(24u, 16u);
            put32(28u, 0x80000000u | t16_off);

            // Type 10 dir
            put16(t10_off + 14u, static_cast<uint16_t>(n_rc));
            for (uint32_t i = 0; i < n_rc; ++i) {
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put32(t10_off + 16u + i * 8u, rcdata[i].first);
                put32(t10_off + 16u + i * 8u + 4u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), rcdata[i].second.begin(), rcdata[i].second.end());
                while (rsrc.size() & 3u) rsrc.push_back(0u);
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(rcdata[i].second.size()));
            }
            // Type 16 dir (version)
            {
                const uint32_t i = n_rc;
                const uint32_t l_off = lang_base + i * 24u;
                const uint32_t d_off = data_entry_base + i * 16u;
                put16(t16_off + 14u, 1u);
                put32(t16_off + 16u, 1u);
                put32(t16_off + 20u, 0x80000000u | l_off);
                put16(l_off + 14u, 1u);
                put32(l_off + 16u, 0x0409u);
                put32(l_off + 20u, d_off);
                const uint32_t p_off = static_cast<uint32_t>(rsrc.size());
                rsrc.insert(rsrc.end(), ver_blob.begin(), ver_blob.end());
                put32(d_off + 0u, kRsrcRva + p_off);
                put32(d_off + 4u, static_cast<uint32_t>(ver_blob.size()));
            }

            std::vector<uint8_t> pe(kRsrcRawOff + rsrc.size(), 0u);
            pe[0] = 'M'; pe[1] = 'Z';
            std::memcpy(pe.data() + 0x3cu, &kPeOff, 4u);
            std::memcpy(pe.data() + kPeOff, "PE\0\0", 4u);
            const uint16_t machine = 0x8664u, num_sec = 1u, opt_sz = 240u, opt_magic = 0x20bu;
            std::memcpy(pe.data() + kPeOff + 4u, &machine, 2u);
            std::memcpy(pe.data() + kPeOff + 6u, &num_sec, 2u);
            std::memcpy(pe.data() + kPeOff + 20u, &opt_sz, 2u);
            const uint32_t opt_off = kPeOff + 24u;
            std::memcpy(pe.data() + opt_off, &opt_magic, 2u);
            const uint32_t num_rva = 16u;
            std::memcpy(pe.data() + opt_off + 108u, &num_rva, 4u);
            const uint32_t rsrc_sz = static_cast<uint32_t>(rsrc.size());
            // Data directory entry #2 (Resource Table) at opt_off + 112 + 2*8
            std::memcpy(pe.data() + opt_off + 128u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + opt_off + 132u, &rsrc_sz, 4u);
            // Section header 0: `.rsrc`
            const uint32_t sec_off = opt_off + opt_sz;
            std::memcpy(pe.data() + sec_off, ".rsrc\0\0\0", 8u);
            std::memcpy(pe.data() + sec_off + 8u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 12u, &kRsrcRva, 4u);
            std::memcpy(pe.data() + sec_off + 16u, &rsrc_sz, 4u);
            std::memcpy(pe.data() + sec_off + 20u, &kRsrcRawOff, 4u);
            std::memcpy(pe.data() + kRsrcRawOff, rsrc.data(), rsrc.size());
            return pe;
        };

        const auto cs5 = make_synthetic_cs5_dxbc();
        auto write_bin = [](const std::string& p, const std::vector<uint8_t>& bytes) {
            if (FILE* f = std::fopen(p.c_str(), "wb")) {
                std::fwrite(bytes.data(), 1, bytes.size(), f);
                std::fclose(f);
            }
        };

        // 3c. Synthetic PE with only LSFG 3 resources (255..302) -> OlderVersionLsfg3Only
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 255u; id <= 276u; ++id) rc.emplace_back(id, cs5);
            write_bin(v3_path, build_synthetic_pe(rc, "3.1.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(v3_path);
            CHECK(p.status == gpu::Lsfg4Status::OlderVersionLsfg3Only && !p.IsReady() &&
                      p.file_version == "3.1.0.0",
                  "LSFG 3-only DLL must report OlderVersionLsfg3Only (got status=%u ver=%s)",
                  static_cast<unsigned>(p.status), p.file_version.c_str());
        }

        // 3d. Synthetic PE with incomplete LSFG 4 shaders (only 401..410) -> IncompleteShaders
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = 401u; id <= 410u; ++id) rc.emplace_back(id, cs5);
            write_bin(partial_path, build_synthetic_pe(rc, "3.3.0.0"));
            const auto p = gpu::InspectLsfg4DllFile(partial_path);
            CHECK(p.status == gpu::Lsfg4Status::IncompleteShaders && p.lsfg4_shader_count == 10u,
                  "partial LSFG 4 DLL must report IncompleteShaders with count=10 (got %u/%u)",
                  static_cast<unsigned>(p.status), p.lsfg4_shader_count);
        }

        // 3e. Complete synthetic LSFG 4 PE (all 32 cs_5_0 shaders 401..432) -> Ready + DXBC->SPIR-V + spirv-val!
        {
            std::vector<std::pair<uint32_t, std::vector<uint8_t>>> rc;
            for (uint32_t id = gpu::Lsfg4Inspection::kFirstShaderId;
                 id <= gpu::Lsfg4Inspection::kLastShaderId; ++id) {
                rc.emplace_back(id, cs5);
            }
            write_bin(valid_path, build_synthetic_pe(rc, "3.3.0.0"));
            gpu::Lsfg4ShaderBundle bundle;
            CHECK(gpu::LoadLsfg4ShadersFromFile(valid_path, bundle) && bundle.info.IsReady() &&
                      bundle.info.lsfg4_shader_count == gpu::Lsfg4Inspection::kExpectedShaderCount &&
                      bundle.info.file_version == "3.3.0.0",
                  "valid synthetic LSFG 4 DLL must load 32/32 shaders (status=%u)",
                  static_cast<unsigned>(bundle.info.status));

            // Translate synthetic DXBC shader -> SPIR-V 1.5 and validate with SPIRV-Tools!
            const auto& blob0 = bundle.ShaderById(gpu::Lsfg4Inspection::kFirstShaderId);
            const auto spv = gpu::TranslateDxbcComputeToSpirv(blob0.data(), blob0.size());
            CHECK(spv.ok && !spv.spirv.empty() && spv.local_size_x == 8u && spv.local_size_y == 8u &&
                      spv.local_size_z == 1u && spv.uses_cb0 && spv.srv_mask == 1u &&
                      spv.uav_mask == 1u && spv.sampler_mask == 1u,
                  "TranslateDxbcComputeToSpirv failed: %s", spv.error.c_str());
            if (spv.ok) {
                std::string verr;
                CHECK(ValidateSpirv(spv.spirv, &verr), "translated DXBC->SPIR-V failed spirv-val: %s",
                      verr.c_str());
            }
        }

        std::remove(bad_path.c_str());
        std::remove(v3_path.c_str());
        std::remove(partial_path.c_str());
        std::remove(valid_path.c_str());
    }

    std::printf("  PASS\n");
}

void TestTruthfulSyncClassifier() {
    std::printf("[TEST] Truthful sync_classifier (kProdCpuReadSsbo + 2-page mirror InputsConsumed)...\n");
    constexpr uint64_t kPage1Va = 0x20000040ull;
    constexpr uint64_t kPage2Va = 0x20001040ull;

    gpu::CrossPageSemaphoreOrder order;

    // 1. Completion with kProdCpuReadSsbo under sync_mode=1 must defer (DeferCpuReadSsbo).
    gpu::SemClassifyInput in1{};
    in1.cpu_va = kPage2Va;
    in1.mirror_va = 0ull; // page-1 word is a direct word, so page-2 release does not mirror to page-1
    in1.point = gpu::ReleasePoint::Completion;
    in1.producer_mask = static_cast<uint8_t>(gpu::kProdGpuSsboWrite | gpu::kProdCpuReadSsbo);
    in1.slot_has_any_ssbo_rb = true;
    in1.slot_has_cpu_ssbo_rb = true;
    in1.snapshot_ready = true;
    in1.sync_mode = 1u;
    const auto r1 = gpu::ClassifySemaphore(in1, order);
    CHECK(r1.defer && r1.verdict == gpu::SyncVerdict::DeferCpuReadSsbo,
          "Expected DeferCpuReadSsbo for Completion+kProdCpuReadSsbo (defer=%u verdict=%u)",
          r1.defer ? 1u : 0u, static_cast<unsigned>(r1.verdict));

    // 2. InputsConsumed on the opposite 2-page mirror (mirror_va != cpu_va) must NOT be falsely alias-blocked.
    gpu::SemClassifyInput in2{};
    in2.cpu_va = kPage1Va;
    in2.mirror_va = kPage2Va;
    in2.point = gpu::ReleasePoint::InputsConsumed;
    in2.producer_mask = gpu::kProdGpuSsboWrite;
    in2.slot_has_any_ssbo_rb = true;
    in2.slot_has_cpu_ssbo_rb = true;
    in2.snapshot_ready = true;
    in2.sync_mode = 1u;
    const auto r2 = gpu::ClassifySemaphore(in2, order);
    CHECK(!r2.defer && r2.verdict == gpu::SyncVerdict::ReleaseInputConsumed,
          "Expected ReleaseInputConsumed on opposite 2-page mirror (defer=%u verdict=%u)",
          r2.defer ? 1u : 0u, static_cast<unsigned>(r2.verdict));

    // 3. InputsConsumed on the SAME address as the earlier deferred release must STILL block (DeferAliasOrder).
    gpu::SemClassifyInput in3{};
    in3.cpu_va = kPage2Va;
    in3.mirror_va = kPage1Va;
    in3.point = gpu::ReleasePoint::InputsConsumed;
    in3.producer_mask = gpu::kProdNone;
    in3.slot_has_any_ssbo_rb = true;
    in3.slot_has_cpu_ssbo_rb = true;
    in3.snapshot_ready = true;
    in3.sync_mode = 1u;
    const auto r3 = gpu::ClassifySemaphore(in3, order);
    CHECK(r3.defer && r3.verdict == gpu::SyncVerdict::DeferAliasOrder,
          "Expected DeferAliasOrder for same-address InputsConsumed overlap (defer=%u verdict=%u)",
          r3.defer ? 1u : 0u, static_cast<unsigned>(r3.verdict));

    // 4. Completion with only passive kProdGpuSsboWrite (no kProdCpuReadSsbo, no DMA) releases at Snapshot.
    gpu::SemClassifyInput in4{};
    in4.cpu_va = 0x20002040ull;
    in4.point = gpu::ReleasePoint::Completion;
    in4.producer_mask = gpu::kProdGpuSsboWrite;
    in4.slot_has_any_ssbo_rb = true;
    in4.snapshot_ready = true;
    in4.sync_mode = 1u;
    const auto r4 = gpu::ClassifySemaphore(in4, order);
    CHECK(!r4.defer && r4.verdict == gpu::SyncVerdict::ReleaseNoCpuReadback,
          "Expected ReleaseNoCpuReadback for passive SSBO write (defer=%u verdict=%u)",
          r4.defer ? 1u : 0u, static_cast<unsigned>(r4.verdict));

    // 5. InputsConsumed with kProdDmaReadback on its own channel must still defer (DeferDma).
    gpu::SemClassifyInput in5{};
    in5.cpu_va = 0x20003040ull;
    in5.point = gpu::ReleasePoint::InputsConsumed;
    in5.producer_mask = gpu::kProdDmaReadback;
    in5.slot_has_dma_rb = true;
    in5.snapshot_ready = true;
    in5.sync_mode = 1u;
    const auto r5 = gpu::ClassifySemaphore(in5, order);
    CHECK(r5.defer && r5.verdict == gpu::SyncVerdict::DeferDma,
          "Expected DeferDma for InputsConsumed with own-channel kProdDmaReadback (defer=%u verdict=%u)",
          r5.defer ? 1u : 0u, static_cast<unsigned>(r5.verdict));

    std::printf("  PASS\n");
}

int main(int argc, char** argv) {
    TestTruthfulSyncClassifier();
    TestAdaptiveFrameGen();
    TestFrameStatsCollector();
    TestColdCacheInvariants();
    TestWave4And5PerformanceInvariants();
    TestPendingRecords();
    TestShaderPrewarm();
    TestStorageSpan();
    TestMeshBudget();
    TestBatch07Invariants();
    TestPackRtBlendAndTexelBufferTic();
    TestBareComputeSsbosAndDescriptorArrays();
    TestPhase3MemoryInvariants();
    TestGmmuTable();
    TestGeometryPlan();
    TestMme64JitParity();
    for (uint32_t n = 0; n < 66; ++n) {
        uint32_t source[68]{}, previous[68]{};
        for (uint32_t bit = 0; bit < 8; ++bit) {
            std::vector<uint32_t> expected, actual;
            for (uint32_t i = bit; i < n; i += 8) {
                source[i + 1] = 1;
                expected.push_back(i);
            }
            gpu::ForEachChangedWord(source + 1, previous + 1, n, [&](uint32_t i) {
                actual.push_back(i);
                previous[i + 1] = source[i + 1];
            });
            CHECK(expected == actual, "word diff n=%u bit=%u", n, bit);
        }
    }
    TestTegraSwizzle();
    TestImageRegistryAndGob();
    TestFreeListAllocatorTopDown();
    TestUnifiedMemoryAndGovernor();
    TestMframeRoundTrip();
    TestSpirvBuilderValidation();
    TestNupArchiveAndRomFs();
    TestPhase2ShaderRecompilerPorts();
    TestPhase2NupVdecAndNativeOrder();
    TestVdecDecodesAheadWhileWaiting();
    TestVdecProgressNeverStepsBack();
    TestVdecClockFollowsStalledPlayer();
    TestConfigQuitHotkey();
    g_failures += static_cast<int>(RunA64JitTests());
    TestTranslationPlan();
    if (argc >= 2) {
        TestMframeShaderSweep(argv[1]);
    }
    if (g_failures == 0) {
        std::printf("\nALL HOST TESTS PASSED!\n");
        return 0;
    }
    std::fprintf(stderr, "\nHOST TESTS FAILED (%d failures)\n", g_failures);
    return 1;
}
