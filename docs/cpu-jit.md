# CPU Execution: Shared-Cache Optimizing A64 -> x64 JIT / AOT

In `PS5_Lichii`, dynarmic's basic-block x64 JIT puts the guest game code at **9.3–9.8 ms/frame** on the critical path (~66 ms summed across 6 cores) with 87% of busy core time in translated code. Two structural limits cap dynarmic on PS5 Pro's Zen 2:
1. **Per-core code caches (~1.1 GiB RAM, 6× L3I duplication):** Six cores each hold their own 320 MiB copy of the exact same game functions, competing for Zen 2's 4 MiB per-CCX L3 cache.
2. **2–4 instruction basic blocks:** Guest register loads/stores to `[r15+...]` are 19.7% of hot instructions (30.3% of samples). Unconditional side-exits failed because code bloat hurt Zen 2 I-fetch (+64 dead bytes/block cost +15%).

**PS5_Mariachii** solves both from day one.

> **Live Implementation Status (`cpu/a64_jit.cpp`, `cpu/jit_memory.cpp`, `cpu/x64_emitter.cpp`):**
> - **Shared `512.0 MiB` dual-view RX/RW code cache** (`rx=0x400420000`, `rw=0x420420000`) shared across all 6 guest cores.
> - **6-register-pinned codegen + `CMP`/`B.cond` fusion + 24M flat zero-collision dispatch table** (~257K compiled blocks in live Workload A 3D sessions).
> - **Inline `CNTVCT_EL0` (`rdtsc`)** (`~10.5 ns`, 0 exits), full scalar FP/NEON, LSE atomics (`LDADDAL`/`CASAL`), and `TPIDRRO_EL0` TLS.
> - Tier-2 whole-function SSA + SSD AOT cache (below) is planned for **Phase 10** once Phase 9 zero-flicker graphics accuracy is complete.

## 1. Single Shared Code Cache Across All 6 Guest Cores

- **Memory savings:** Reclaims ~900 MiB–1.0 GiB of the 13.5 GiB shared pool (directly reducing texture churn and memory-packing faults).
- **L3 I-cache win:** All cores in a Zen 2 CCX execute the exact same physical x64 cachelines.
- **Race-free invalidation (`IC IVAU` / `IC IALLU`):**
  - Never patch live multi-byte code in place while another core executes it.
  - Use **epoch-based reclamation (QSBR)**: each core publishes its current epoch at block-dispatch / SVC / halt boundaries. Invalidated code pages are unlinked from the dispatch table via single aligned atomic pointer stores and recycled only once all 6 cores have passed the invalidation epoch.
  - Per-core state (`CoreState*`) lives strictly in `r15` (never baked as an absolute immediate into shared code); fastmem base lives in `r13` (identical across all cores); plain page-table pointer lives in `r14` (identical per process).

## 2. Two-Tier / AOT Function-Level Compilation

Instead of dynarmic's single-tier 2–4 instruction basic-block translator:

### Tier 1 — Fast Baseline JIT (Instant Boot)
- Compiles basic blocks on first execution with minimal latency (no compile hitches).
- Increments lightweight per-function execution counters (or samples hot PCs).

### Tier 2 — Optimizing Function-Level SSA Compiler + Disk AOT Cache
- Discovers guest function boundaries (via NSO `.eh_frame` / `BL` call targets / CFG discovery) and compiles **entire functions** (with internal loops and branches kept inside one native x64 CFG).
- **Cross-block host register allocation:** Keeps hot A64 `X0–X28` / `V0–V31` values in x86-64 GPRs and YMM/XMM registers across internal branches and loops, eliminating most `[r15+...]` load/store traffic **without** side-exit code duplication.
- **Zen 2 code-density rules** (from `PS5_Lichii`'s `jit-time.md` findings):
  - Never duplicate cold paths or emit dead padding; keep hot loops compact to fit Zen 2's 4K-uop op-cache and 32 KiB L1I.
  - Eliminate redundant `mov r32, r32`, redundant `movzx`, and dead NZCV materialization (`lahf`/`seto`) when flags are consumed directly by a branch or overwritten before read.
  - Keep fastmem fallback stubs in a **separate cold section** (never interleaved with hot loop bodies).
- **Persistent AOT Disk Cache (PPTC-style):**
  - Compiled Tier-2 functions are serialized to `/data/mariachii/aot/<title_id>-<build_id>.aot` at session end (never mid-gameplay!).
  - On subsequent launches, the AOT image is mapped directly into the shared code cache — near-zero boot compile time and immediate peak CPU speed.

## 3. Fastmem & Inline Counter

- **Direct fastmem:** Guest loads/stores emit a single `mov reg, [r13 + guest_reg]` (exact IEEE-754 and memory ordering preserved). Faults on unmapped/GPU-tracked pages recover via a compact side table mapping `rip -> (guest_pc, register_map)` and re-emit that single instruction through the plain page table (`r14`).
- **Inline `CNTPCT_EL0`:** Emits inline `rdtsc` + fixed-point scale (PS5 Pro TSC is invariant) — zero JIT exits for guest timer reads.
- **Inline exclusives (`LDXR`/`STXR`):** Executed inline via `cmpxchg` / `cmpxchg16b` (`-mcx16`) through fastmem or the plain page table, never falling back to a global monitor mutex.

### Guest time during pipeline compilation

Set `compile_timeout_guard=1` under `[Graphics]` in the active player's `config.ini` to limit how much a blocking pipeline batch advances the guest counter. The default is `0`.

Each blocking batch counts up to one second. The JIT counter instructions and GetSystemTick share the same adjustment. The real wait still occurs. Audio, wall clocks and host deadlines continue to advance, so software comparing different clocks can observe a discrepancy.
