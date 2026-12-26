# GPU Architecture

The GPU CPU thread was the **#1 barrier to native 60 fps on PS5 Pro**: in `PS5_Lichii`, the single GPU back thread burned ~21 ms/frame on Zen 2 while the host GPU sat at 8–12 ms.

**PS5_Mariachii** implements **Design B (Batch-Parallel Hardware-Register Engine)** enhanced with **Lichii's pure Tegra math, register rules, and SM86 SASS → SPIR-V 1.5 recompiler** ("4-Pillar Semantic Layer"), achieving **4.7–4.9 ms host GPU** and **~13–15.7 ms total frame time** in live Workload A 3D scenes (`128–134` passes, `2,400–3,200` draws) on PS5 Pro.

---

## Frame ownership and overlap

The producer on CPU 12 owns the submission queue and parses each channel in order. At present it seals frame F by exchanging packet vectors with a spare arena. The request, statistics, syncpoint ceiling, invalidations and query data travel with the packets. A single mailbox bounds outstanding frames. The renderer on CPU 9 or 11 owns that frame until retirement. A failed renderer thread launch keeps synchronous processing available.

| Phase | Producer | Renderer |
|---|---|---|
| Sealed | Wait for work on the sealed frame | Acquire the frame and its dirty bank |
| Resolving | Wait for compact geometry records and final pipeline IDs | Resolve formats and pipelines, collect vertex and index ranges |
| Geometry | Deduplicate and merge CPU address intervals without reading guest bytes | Prepare render targets, collect constants with three helpers, resolve compute and synchronize storage |
| Resolving after join | Wait for snapshot and slot checks | Publish ring offsets, resolve graphics aliases, copy dynamic inputs and finish deferred semaphore handling |
| Recording when eligible | Parse submissions for F+1 in order | Record F with four workers and submit it |
| Retiring | Finish the current submission, then wait | Join the producer before readbacks and return the mailbox to idle |

The first synchronous present temporarily moves the caller to CPU 5 for flip thread creation. Restore its incoming affinity so the renderer stays separate from the producer. If the mask cannot be read, skip that migration.

The geometry planner uses a per-frame generation and merges strictly overlapping intervals up to 32 MiB. Split mappings, bounded-probe misses and widened indices retain the serial path. Only the renderer assigns ring offsets. Constant workers and the planner write disjoint storage. Geometry publication waits for both. Every transfer must finish before the guest can reuse its bytes. Capture and small frames use synchronous planning.

Next-frame parsing requires a fenced alternate uniform slot, coherent memory, a new dirty bank and a copy of the GPU-written range filter. Parked channels, capture, frames of at most 256 draws, inline buffer writes and DMA buffer copies suppress this overlap. The producer never consumes a second present during recording. Shutdown must acknowledge a published geometry job even when no new guest work can start.

The timeline separates renderer queue delay, geometry planning, its intersection with resolve, join wait and publication. Compare the combined vertex and resolve time across versions because publication moved into resolve. The 300-present overlap counter measures next-frame parsing during recording separately from within-frame geometry work.

## Live 3-Stage Parallel Pipeline

```text
[Stage 1: Front-End & MME64 Zen 2 JIT (gpu/stage1_front.cpp, gpu/mme64_jit.cpp)]
   GPFIFO + 96-bit NX2 MME64 (65+ slots JIT-compiled into 4 MiB RX cache) + Maxwell3D::regs
   - Enforces exact Tegra fixed-function state (gpu/tegra_regs.h: RT formats, blend, depth,
     stencil, ClearRect 0x35B/0x35C, RenderEnable 0x556/0x651, cull, viewport/scissor)
   - Snapshots dirty UBOs into double-buffered 100 MiB ubo_ring_ (50 MiB/frame half)
   - Emits flat POD PassBatch / DrawPacket / ComputeDispatchPacket / GpuCopyPacket arenas
          │
          ▼
[Resolve Phase (gpu/parallel_recorder_resolve.cpp)]
   - Compiles missing SM86 graphics/compute/mesh pipelines via shader/lichii_sass_bridge.cpp -> RADV ACO
     (backed by persistent sw2_spirv_v2 + single-file Fossilize foz_cache.foz, VK 1.3 dynamic state,
     and VK_EXT_vertex_input_dynamic_state)
   - Uploads/caches VBs & IBs in parallel (4 workers) into 512 MiB vtx_ring_ (2x128 MiB static + 2x128 MiB dynamic)
   - Resolves TIC/TSC handles in parallel -> rt_pool_ (512 slots, 600-frame retention), vol_pool_ (3D/Cube/Array),
     depth_pool_, or TextureCache (2D-atlas 4128x4128 + 3D batched GPU compute ASTC->DEVICE_LOCAL BC3 + native RADV sparse 2D-arrays)
   - Resolves persistent SSBOs (448 MiB ssbo_pool_) and compute-emulated Task/Mesh dispatches
          │
          ├─── Chunk 0 ──► [CCX-1 Worker 0] ─► Secondary VkCommandBuffer 0
          ├─── Chunk 1 ──► [CCX-1 Worker 1] ─► Secondary VkCommandBuffer 1
          ├─── Chunk 2 ──► [CCX-1 Worker 2] ─► Secondary VkCommandBuffer 2
          └─── Chunk 3 ──► [CCX-1 Worker 3] ─► Secondary VkCommandBuffer 3
                                                      │
                                                      ▼
[Stage 3: Primary Submitter & Zero-Copy WSI (gpu/parallel_recorder_frame.cpp, gpu/vk_context.cpp)]
   - Executes ordered barriers, GPU copies, compute dispatches, and vkCmdExecuteCommands
   - Pushes RenderAreaLayout (offset 0, 16 B) & RescalingLayout (offset 0, 28 B) constants
   - Blits sampleable swapchain RT -> zero-copy VK_KHR_swapchain (1920x1080 B8G8R8A8_UNORM @ 59.94 Hz)
```

---

## Large compute pipelines

For compute modules of at least 256 KiB, the compiler folds empty conditional arms with a single unsigned 32-bit phi into a select. With pipeline cache control, it checks for the original optimized pipeline before rewriting the module.

Set `fast_compute_compile=1` under `[Graphics]` in the active player's `config.ini` to request reduced optimization on a cache miss. This requires pipeline cache control. Cached optimized variants take priority. Reduced optimization can shorten compilation and increase GPU execution time. Set the option back to `0` (the default) to request normal optimization.

## Hard Correctness Invariants

1. **In-place uniform overwrites:** Games overwrite UBO memory between draws before the host GPU runs Draw 1. Stage 1 snapshots dirty UBOs into the per-frame half of `ubo_ring_` (`100 MiB` total = `50 MiB`/frame) at draw-parse time.
2. **Guest CPU vs. `Present`-time read races (CRITICAL FOR ZERO FLICKERING!):**
   - `SubmitGpfifo` parses commands at submit time, while `ResolveVertexBuffers` / `ResolveDraws` currently execute at `Present` (`QueueBuffer`) time.
   - If guest CPU threads overwrite dynamic vertex buffers, `TIC` pool entries, or dynamic UBO/SSBO backing pages after `SubmitGpfifo` signals syncpoints and before `Present` finishes reading them, individual draws/UI icons flicker or swap textures for 1 frame!
   - **Rule:** Any guest-mutable per-frame data (UBOs, dynamic VBs, dynamic TIC entries, command buffers) must be snapshotted before the guest is allowed to recycle that memory, or gated on proper GPU/syncpoint retirement.
3. **`RenderArea` & `Rescaling` Push Constants (Lichii `BlitConstantsPass`):**
   - Lichii's `BlitConstantsPass` lowers Switch 2 fullscreen/SMAA bank-24/17 constants into push constants at **offset 0**:
     - `RescalingLayout`: `28 B` (`uint32_t w[6]; float down = 1.0f;`)
     - `RenderAreaLayout`: `16 B` (`float render_area[4] = {width, height, 0.0f, 0.0f};`)
   - Every graphics, compute, and mesh-emulation `VkPipelineLayout` MUST declare a 48 B `VkPushConstantRange` with matching `stageFlags` (`VK_SHADER_STAGE_ALL_GRAPHICS`, `VK_SHADER_STAGE_COMPUTE_BIT`, or `VK_SHADER_STAGE_ALL_GRAPHICS | VK_SHADER_STAGE_COMPUTE_BIT`), and every bind must push both when `uses_rescaling` / `uses_render_area` are set. Missing this causes SMAA and fullscreen blits to divide by zero/garbage and smear pixel `(0,0)` across the entire frame.
4. **UNORM WSI Swapchain (No Double-Gamma):**
   - Switch 2 tonemapping shaders output sRGB-encoded values to a `UNORM` swapchain. `vk_context.cpp` MUST select `VK_FORMAT_B8G8R8A8_UNORM` / `VK_FORMAT_R8G8B8A8_UNORM` (`fmt=44`), never `*_SRGB` (`fmt=50`), matching `PS5_Lichii/src/video_core/renderer_vulkan/vk_swapchain.cpp`.
5. **Maxwell3D `RenderEnable` & `ClearRect`:**
   - NVN2 suppresses `DiscardColor` / conditional clears by writing `render_enable.mode` (`0x556`) = `0` (`False`) before `ClearSurface` (`0x674`) and `1` (`True`) immediately after. `regs_[0x556]` MUST default to `1` at init, and `ClearSurface` MUST skip when `override == 2` (`NeverRender`) or `(override == 0 && mode == 0)`.
   - `ClearRect` lives at Maxwell3D method `0x35B`/`0x35C` (`0x0D6C`/`0x0D70`), NOT `0x360`/`0x361` (which is `CLEAR_COLOR_0`).
6. **PS5 Direct Memory Cache Coherency:**
   - Direct memory is CPU-cached (WB) and NOT automatically GPU-coherent. `PS5_Mesa` runs `clflushopt` + `mfence` (`radv_ps5_cpu_flush`) for CPU↔GPU visibility. Every host-written staging/ring buffer must call `FlushWritten()` before submission.
7. **No per-draw cross-thread hand-offs or heap allocations:** Stage 2 workers operate on pass/draw chunks over flat POD arenas and per-worker `VK_EXT_descriptor_buffer` slices (`32 MiB` ring, `4096 B` stride).

---

## Memory Rings & Pools (Current Sizing on PS5 Pro's 12.81 GiB Direct Memory)

| Resource | Size / Capacity | Purpose & Invariant |
|---|---|---|
| `ubo_ring_` | 100 MiB, 50 MiB per frame | Stage 1 snapshots and deferred worker constants |
| `vtx_ring_` | 512 MiB VA, two 128 MiB static banks and two 128 MiB dynamic slots | Demand-backed in 4 MiB chunks on supported PS5 devices |
| `ssbo_pool_` | 448 MiB | Persistent guest GPU storage buffers |
| `desc_buf_` | 48 MiB, 24 MiB per frame | Descriptor buffer with pipeline-dependent record sizes |
| `rt_pool_` | 768 slots | Size- and pressure-dependent retirement. See the [hardware audit](performance-audit.md). |
| `vol_pool_` | Persistent 3D / Cube / 2D-Array RTs | Sky/froxel 3D LUTs, IBL cubemaps, compute storage images |
| `depth_pool_` | Persistent Z/Stencil buffers | Sampleable depth/shadow buffers (D32_SFLOAT / D24_S8) |
| `tex_cache_` | 128 MiB staging ring and native sparse 2D arrays | Non-sparse slab and dedicated allocations compete with guest memory |
| `mesh_arena_` | 160 MiB | Lazily created sparse compute and graphics scratch space |
| Dynamic State | VK 1.3 core + `VK_EXT_vertex_input_dynamic_state` | Dynamic cull/front/depth/stencil/topology/prim-restart + `vkCmdSetVertexInputEXT` (`divisor=1`), reducing unique pipelines by ~44% with 100% `foz_cache.foz` hit rate |
| WSI sync | `wait_stage = TRANSFER \| COLOR_ATTACHMENT_OUTPUT`, `render_done_sems_[8]`, CPU-5 flip thread | `vkCmdBlitImage` waits on `img_avail_sem_`; per-swapchain-image present semaphores + dedicated CPU-5 `videoout_flip_thread` (`0.0 ms` acquire stalls) |
