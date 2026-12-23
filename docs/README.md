# PS5_Mariachii Documentation

Engineering guides and historical hardware measurements for **PS5_Mariachii**, an NX2 emulator for PS5 and PS5 Pro. A consistent 60 FPS and accurate rendering are engineering goals. Check the build, hardware, workload and duration before using any recorded figure.

## Document Map

| Document | Contents |
|---|---|
| [Component credits](../NOTICE.md) | Code lineage, asset credits, licenses and source access |
| [Component origins](component-origins.md) | Source locations, changes and release inventory checks |
| [Download and storage guide](../DOWNLOADS.md) | Default connections, offline controls and local copies in English and French |
| [Release guide](releasing.md) | Source selection, matching ZIPs, checksums and relinking |
| [Linux AppImage](linux-appimage.md) | Build, test and release the Linux version, its requirements and settings |
| [../AGENTS.md](../AGENTS.md) | **Start here for contributors & agents:** golden rules, "never do" list, build/deploy/capture workflows, debugging flags, and architectural boundaries |
| [platform-facts.md](platform-facts.md) | Measured PS5 / PS5 Pro hardware, kernel, RADV, and toolchain realities that every subsystem must obey |
| [architecture.md](architecture.md) | Live system architecture, actual directory layout, measured 60 fps frame budget, thread topology, and Lichii semantic reuse boundary |
| [memory-architecture.md](memory-architecture.md) | 256 GiB 16 KiB-aligned fastmem window, 16 GiB backing store, 64 KiB touch-backed units, per-unit locks, and lock-free write tracking |
| [cpu-jit.md](cpu-jit.md) | Shared-cache (`512 MiB` RX/RW) A64 → x64 recompiler (6-reg pinned, `CMP`/`B.cond` fusion, 24M flat dispatch) and Tier-2/AOT roadmap |
| [gpu-architecture.md](gpu-architecture.md) | Implemented 4-pillar batch-parallel GPU engine: Stage 1 MME64 JIT + UBO ring, 4-worker Stage 2 secondary CBs, `VK_EXT_descriptor_buffer`, Lichii SASS→SPIR-V bridge, GPU ASTC→BC3, hardware sparse 2D-arrays, and synchronization invariants |
| [kernel-and-threading.md](kernel-and-threading.md) | 6-core Switch 2 microkernel, lockless SVC fast paths, `rdtsc` clocks, Zen 2 priority bands, and `nx2:*` HLE services |
| [lessons-from-lichii.md](lessons-from-lichii.md) | Empirical measurements, proven dead ends from `PS5_Lichii`, hard-won `PS5_Mariachii` graphics fixes, and console benchmarking rules |
| [dev-tools.md](dev-tools.md) | **Hot-Swap Dev Loop + 6 Velocity Tools:** live `HotConfig` & native PS5 ELF64 `.o` hot-reloading (`tools/hot_lab.py`), in-process `hot_soft_restart`, live TCP debug server (`:6546`), `.mframe` capture + Linux host Vulkan replay, CTest unit/SPIR-V/`.nro` suite, 6-TU `ParallelRecorder` split, and overlapped console workflow |
| [roadmap.md](roadmap.md) | Milestones and open performance work |
| [performance-audit.md](performance-audit.md) | Workload B and C hardware evidence, memory accounting and tool limitations |

## Core Design Laws

1. **Map freely, unmap rarely, never `mprotect` on a hot path.**
2. **No single-threaded mutable global caches on the draw path.**
3. **No emulated `thread_local` on any hot path.** Pass explicit context pointers.
4. **No cross-thread heap allocations or per-draw synchronization.** Batch work into flat POD arenas.
5. **Measure and visually verify everything on real PS5 Pro hardware.** Desktop numbers do not transfer to PS5 Zen 2 + FreeBSD kernel + RADV, and 1-FPS captures alone do not prove zero 60 Hz flickering — use consecutive-frame burst captures when investigating flicker.
