// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

// Headless Linux Switch 2 (.nro) Runner (`mariachii-run-nro`)
// Executes real compiled AArch64 + SM86 Switch 2 homebrew .nro binaries end-to-end
// through GuestMemory, A64Jit, Microkernel, IpcHle, Stage1FrontEnd, and ParallelRecorder.

#include "cpu/a64_jit.h"
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/vk_context.h"
#include "kernel/microkernel.h"
#include "kernel/frame_timeline.h"
#include "keyboard_playback.h"
#include "loader/nro_loader.h"
#include "loader/pfs0_romfs.h"
#include "memory/guest_memory.h"
#include "platform/ps5/log.h"
#include "shader/lichii_sass_bridge.h"

#include <ps5platform/kernel.h>

#include <png.h>
#include <pthread.h>
#include <sys/stat.h>
#include <unistd.h>

#include <atomic>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace mariachii;

namespace {

struct RgbExpect {
    uint32_t x = 0;
    uint32_t y = 0;
    int r = 0;
    int g = 0;
    int b = 0;
    int tol = 8;
};

struct SdmcExpect {
    std::string rel_path;
    std::string needle;
};

bool WritePng(const char* path, const uint32_t* px, uint32_t w, uint32_t h, VkFormat fmt) {
    FILE* fp = std::fopen(path, "wb");
    if (!fp) return false;
    png_structp png = png_create_write_struct(PNG_LIBPNG_VER_STRING, nullptr, nullptr, nullptr);
    png_infop info = png ? png_create_info_struct(png) : nullptr;
    if (!png || !info) {
        if (png) png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    if (setjmp(png_jmpbuf(png))) {
        png_destroy_write_struct(&png, &info);
        std::fclose(fp);
        return false;
    }
    png_init_io(png, fp);
    png_set_IHDR(png, info, w, h, 8, PNG_COLOR_TYPE_RGB, PNG_INTERLACE_NONE,
                 PNG_COMPRESSION_TYPE_DEFAULT, PNG_FILTER_TYPE_DEFAULT);
    png_write_info(png, info);

    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    std::vector<uint8_t> row(static_cast<size_t>(w) * 3u);
    for (uint32_t y = 0; y < h; ++y) {
        const uint32_t* s = px + static_cast<size_t>(y) * w;
        for (uint32_t x = 0; x < w; ++x) {
            const uint32_t v = s[x];
            const uint8_t c0 = static_cast<uint8_t>(v & 0xFFu);
            const uint8_t c1 = static_cast<uint8_t>((v >> 8) & 0xFFu);
            const uint8_t c2 = static_cast<uint8_t>((v >> 16) & 0xFFu);
            row[x * 3u + 0u] = is_bgra ? c2 : c0;
            row[x * 3u + 1u] = c1;
            row[x * 3u + 2u] = is_bgra ? c0 : c2;
        }
        png_write_row(png, row.data());
    }
    png_write_end(png, nullptr);
    png_destroy_write_struct(&png, &info);
    std::fclose(fp);
    return true;
}

void UnpackRgb(uint32_t raw, VkFormat fmt, int* out_r, int* out_g, int* out_b) {
    const bool is_bgra = (fmt == VK_FORMAT_B8G8R8A8_UNORM || fmt == VK_FORMAT_B8G8R8A8_SRGB);
    const int c0 = static_cast<int>(raw & 0xFFu);
    const int c1 = static_cast<int>((raw >> 8) & 0xFFu);
    const int c2 = static_cast<int>((raw >> 16) & 0xFFu);
    *out_r = is_bgra ? c2 : c0;
    *out_g = c1;
    *out_b = is_bgra ? c0 : c2;
}

bool ParseRgbExpect(const char* spec, RgbExpect* out) {
    unsigned x = 0, y = 0;
    int r = 0, g = 0, b = 0, tol = 8;
    const int n = std::sscanf(spec, "%u,%u,%d,%d,%d,%d", &x, &y, &r, &g, &b, &tol);
    if (n < 5) return false;
    out->x = x;
    out->y = y;
    out->r = r;
    out->g = g;
    out->b = b;
    out->tol = (n >= 6) ? tol : 8;
    return true;
}

} // namespace

int RunCoreSchedSelfTest();
int RunMultiPadSelfTest();
int RunKeyboardSelfTest();
int RunLocalContentSelfTest();
int RunGameLanguageSelfTest();
int RunGpuUnmapSelfTest();

int main(int argc, char** argv) {
    if (argc >= 2 && std::strcmp(argv[1], "--core-sched-self-test") == 0) {
        return RunCoreSchedSelfTest();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--keyboard-self-test") == 0) {
        return RunKeyboardSelfTest();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--multipad-self-test") == 0) {
        return RunMultiPadSelfTest();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--local-content-self-test") == 0) {
        return RunLocalContentSelfTest();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--game-language-self-test") == 0) {
        return RunGameLanguageSelfTest();
    }
    if (argc >= 2 && std::strcmp(argv[1], "--gpu-unmap-self-test") == 0) {
        return RunGpuUnmapSelfTest();
    }
    if (argc < 2) {
        std::fprintf(stderr,
                     "Usage: %s <path.nro> [--frames N] [--out out.png] [--timeline path.bin] [--capture-first path.mframe [--capture-frame N]] [--capture-seq path.mseq N [--capture-frame F]] [--sdmc dir] [--heap-mib M]\n"
                     "       [--dm-mib M] [--shared-dm [--dm-reserve-mib M]] [--timeout-ms T] [--arg str] [--expect-nonblack]\n"
                     "       [--expect-varies] [--expect-rgb x,y,r,g,b[,tol]] [--expect-exit]\n"
                     "       [--expect-sdmc-file rel:needle] [--expect-scene-transition]\n"
                     "       [--expect-zero-swap] [--expect-min-compacted N] [--expect-min-unpacks N] [--pass-dump]\n",
                     argv[0]);
        return 2;
    }

    const char* nro_path = nullptr;
    const char* out_png = nullptr;
    const char* timeline_path = nullptr;
    const char* capture_path = nullptr;
    uint64_t capture_frame = 1;
    uint32_t capture_seq_frames = 1;
    std::string sdmc_dir;
    std::string custom_arg;
    uint64_t max_frames = 4;
    bool explicit_frames = false;
    bool temp_sdmc = false;
    uint64_t heap_mib = 512;
    uint64_t dm_mib = 4096;
    uint64_t dm_reserve_mib = 0;
    uint64_t timeout_ms = 20000;
    bool shared_dm = false;
    bool expect_nonblack = false;
    bool expect_varies = false;
    bool expect_exit = false;
    bool keyboard_playback = false;
    bool expect_transition = false;
    bool expect_zero_swap = false;
    uint64_t expect_min_compacted = 0;
    uint64_t expect_min_unpacks = 0;
    bool pass_dump = false;
    std::vector<RgbExpect> rgb_expects;
    std::vector<SdmcExpect> sdmc_expects;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--frames") == 0 && i + 1 < argc) {
            max_frames = std::strtoull(argv[++i], nullptr, 10);
            explicit_frames = true;
        } else if (std::strcmp(argv[i], "--capture-first") == 0 && i + 1 < argc) {
            capture_path = argv[++i];
            capture_seq_frames = 1;
        } else if (std::strcmp(argv[i], "--capture-seq") == 0 && i + 2 < argc) {
            capture_path = argv[++i];
            char* end = nullptr;
            const unsigned long n = std::strtoul(argv[++i], &end, 10);
            if (*end || n < 2 || n > 8) return 2;
            capture_seq_frames = static_cast<uint32_t>(n);
        } else if (std::strcmp(argv[i], "--capture-frame") == 0 && i + 1 < argc) {
            char* end = nullptr;
            capture_frame = std::strtoull(argv[++i], &end, 10);
            if (!capture_frame || *end || argv[i][0] == '-') return 2;
        } else if (std::strcmp(argv[i], "--timeline") == 0 && i + 1 < argc) {
            timeline_path = argv[++i];
        } else if (std::strcmp(argv[i], "--out") == 0 && i + 1 < argc) {
            out_png = argv[++i];
        } else if (std::strcmp(argv[i], "--sdmc") == 0 && i + 1 < argc) {
            sdmc_dir = argv[++i];
        } else if (std::strcmp(argv[i], "--heap-mib") == 0 && i + 1 < argc) {
            heap_mib = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--shared-dm") == 0) {
            shared_dm = true;
        } else if ((std::strcmp(argv[i], "--dm-mib") == 0 ||
                    std::strcmp(argv[i], "--dm-reserve-mib") == 0) && i + 1 < argc) {
            const bool reserve = std::strcmp(argv[i], "--dm-reserve-mib") == 0;
            const char* arg = argv[++i];
            const char* end = arg + std::strlen(arg);
            uint64_t mib = 0;
            const auto parsed = std::from_chars(arg, end, mib);
            if (parsed.ec != std::errc{} || parsed.ptr != end || mib > 16384 || mib < (reserve ? 1u : 256u)) {
                std::fprintf(stderr, "run-nro: invalid %s (expected %u..16384 MiB)\n", argv[i-1], reserve ? 1u : 256u);
                return 2;
            }
            (reserve ? dm_reserve_mib : dm_mib) = mib;
        } else if (std::strcmp(argv[i], "--timeout-ms") == 0 && i + 1 < argc) {
            timeout_ms = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--arg") == 0 && i + 1 < argc) {
            custom_arg = argv[++i];
        } else if (std::strcmp(argv[i], "--expect-nonblack") == 0) {
            expect_nonblack = true;
        } else if (std::strcmp(argv[i], "--expect-varies") == 0) {
            expect_varies = true;
        } else if (std::strcmp(argv[i], "--expect-exit") == 0) {
            expect_exit = true;
        } else if (std::strcmp(argv[i], "--keyboard-playback") == 0) {
            keyboard_playback = true;
        } else if (std::strcmp(argv[i], "--expect-scene-transition") == 0) {
            expect_transition = true;
        } else if (std::strcmp(argv[i], "--expect-zero-swap") == 0) {
            expect_zero_swap = true;
        } else if (std::strcmp(argv[i], "--expect-min-compacted") == 0 && i + 1 < argc) {
            expect_min_compacted = std::strtoull(argv[++i], nullptr, 10);
        } else if (std::strcmp(argv[i], "--expect-min-unpacks") == 0 && i + 1 < argc) {
            const char* arg = argv[++i];
            const char* end = arg + std::strlen(arg);
            const auto parsed = std::from_chars(arg, end, expect_min_unpacks);
            if (parsed.ec != std::errc{} || parsed.ptr != end || expect_min_unpacks == 0) {
                std::fprintf(stderr, "run-nro: expected a positive unpack count\n");
                return 2;
            }
        } else if (std::strcmp(argv[i], "--pass-dump") == 0) {
            pass_dump = true;
        } else if (std::strcmp(argv[i], "--expect-rgb") == 0 && i + 1 < argc) {
            RgbExpect ex{};
            if (!ParseRgbExpect(argv[++i], &ex)) {
                std::fprintf(stderr, "run-nro: bad --expect-rgb spec\n");
                return 2;
            }
            rgb_expects.push_back(ex);
        } else if (std::strcmp(argv[i], "--expect-sdmc-file") == 0 && i + 1 < argc) {
            const std::string sp = argv[++i];
            const size_t col = sp.find(':');
            if (col == std::string::npos) {
                std::fprintf(stderr, "run-nro: bad --expect-sdmc-file spec (expected rel:needle)\n");
                return 2;
            }
            sdmc_expects.push_back({sp.substr(0, col), sp.substr(col + 1)});
        } else if (argv[i][0] != '-' && nro_path == nullptr) {
            nro_path = argv[i];
        } else {
            std::fprintf(stderr, "run-nro: unknown argument '%s'\n", argv[i]);
            return 2;
        }
    }

    if (nro_path == nullptr) {
        std::fprintf(stderr, "run-nro: missing <path.nro>\n");
        return 2;
    }

    if (expect_exit && !explicit_frames) {
        max_frames = 0;
    }

    if (dm_reserve_mib && (!shared_dm || dm_reserve_mib >= dm_mib)) {
        std::fprintf(stderr, "run-nro: --dm-reserve-mib requires --shared-dm and must be smaller than --dm-mib\n");
        return 2;
    }
    mariachii_host_set_dm_pool_bytes(dm_mib << 20);
    // Model measured external commitments for the whole run. Guest pages and
    // Vulkan allocations still compete for, fragment and release the remainder.
    struct ExternalReservation {
        platform::MemoryAccount::HostDmExtent extent;
        ~ExternalReservation() { platform::MemoryAccount::ReleaseHostGpuDm(extent); }
    } external;
    if (dm_reserve_mib) {
        if (!platform::MemoryAccount::ReserveHostGpuDm(dm_reserve_mib << 20, external.extent)) {
            std::fprintf(stderr, "run-nro: failed to reserve simulated external Direct Memory\n");
            return 1;
        }
        std::printf("run-nro: simulated DM pool=%zu MiB external=%zu MiB remaining=%zu MiB\n",
                    static_cast<size_t>(dm_mib), external.extent.bytes >> 20,
                    static_cast<size_t>(dm_mib) - (external.extent.bytes >> 20));
    }

    if (sdmc_dir.empty()) {
        char tmp_tpl[] = "/tmp/mariachii_sdmc_XXXXXX";
        char* made = mkdtemp(tmp_tpl);
        sdmc_dir = made ? made : "/tmp/mariachii_sdmc_host";
        temp_sdmc = (made != nullptr);
    }
    (void)mkdir(sdmc_dir.c_str(), 0777);

    const uint64_t t_boot0 = platform::NowNs();
    auto mem_ptr = std::make_unique<memory::GuestMemory>();
    auto& mem = *mem_ptr;
    if (!mem.Init()) {
        std::fprintf(stderr, "run-nro: GuestMemory::Init failed\n");
        return 1;
    }

    const uint64_t heap_bytes = heap_mib * 1024ull * 1024ull;
    loader::NroEnvConfig env_cfg{};
    env_cfg.heap_override_va = kernel::Microkernel::HeapBaseVa();
    env_cfg.heap_override_size = heap_bytes;
    env_cfg.argv_str = custom_arg.empty() ? nro_path : custom_arg.c_str();

    const auto loaded = loader::NroLoader::LoadFromFile(mem, nro_path, 32768, &env_cfg);
    if (!loaded.ok) {
        std::fprintf(stderr, "run-nro: NroLoader::LoadFromFile(%s) failed\n", nro_path);
        mem.Shutdown();
        return 1;
    }

    auto jit = std::make_unique<cpu::A64Jit>();
    if (!jit->Init(mem.FastmemBase(), 128ull * 1024 * 1024)) {
        std::fprintf(stderr, "run-nro: A64Jit::Init failed\n");
        mem.Shutdown();
        return 1;
    }
    jit->SetGuestCounterHz(loaded.is_ounce ? cpu::A64Jit::kSwitch2CounterHz : cpu::A64Jit::kSwitch1CounterHz);

    auto vk = std::make_unique<gpu::VkContext>();
    vk->shared_dm = shared_dm;
    if (!vk->Init(/*enable_wsi_swapchain=*/false)) {
        std::fprintf(stderr, "run-nro: VkContext::Init failed\n");
        jit->Shutdown();
        mem.Shutdown();
        return 1;
    }
    const bool is_radv = (std::strstr(vk->props.deviceName, "AMD") != nullptr ||
                          std::strstr(vk->props.deviceName, "Radeon") != nullptr);
    const uint32_t sg = is_radv ? 64u : (std::strstr(vk->props.deviceName, "llvmpipe") ? 8u : 32u);
    shader::SetHostShaderProfile(sg, is_radv);

    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    if (!recorder->Init(vk.get())) {
        std::fprintf(stderr, "run-nro: ParallelRecorder::Init failed\n");
        vk->Shutdown();
        jit->Shutdown();
        mem.Shutdown();
        return 1;
    }
    const bool need_pixels = (out_png != nullptr) || expect_nonblack || expect_varies || !rgb_expects.empty();
    if (need_pixels) {
        recorder->SetForceReadback(true);
    }
    if (pass_dump) {
        recorder->SetForcePassDump(true);
    }

    auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
    stage1->Init(&recorder->UboRing(), recorder->DescriptorStride());
    if (capture_path) stage1->SetRawPushbufCapture(true);
    stage1->BeginFrame();

    auto kernel_ptr = std::make_unique<kernel::Microkernel>();
    auto& kernel = *kernel_ptr;
    auto& recorder_ref = *recorder;
    if (!kernel.Init(jit.get(), mem.FastmemBase(), nullptr, stage1.get(), recorder.get(), &mem)) {
        std::fprintf(stderr, "run-nro: Microkernel::Init failed\n");
        recorder->Shutdown();
        vk->Shutdown();
        jit->Shutdown();
        mem.Shutdown();
        return 1;
    }

    kernel.SetProgramId(loaded.meta.program_id);
    gpu::DebugControlState capture;
    if (keyboard_playback) {
        // Exercise a saved layout with A on Cross and B on Circle through both applet modes.
        kernel.Ipc().SetUiRuntimeConfig(ui::PadMap::Default(false), 10, 0, nullptr);
        kernel.Ipc().SetDebugState(&capture);
    }
    if (capture_path) {
        capture.capture_at = capture_frame;
        capture.capture_seq_frames = capture_seq_frames;
        capture.req_mframe.store(1u);
        kernel.Ipc().SetDebugState(&capture);
    }
    kernel.Ipc().SetSdmcDir(sdmc_dir.c_str());
    kernel.Ipc().SetHeadlessFastPresent(true);
    kernel.Ipc().SetOunceHomebrewMode(loaded.is_ounce);
    kernel.Ipc().SetSupportedLanguages(loaded.meta.supported_languages);
    (void)kernel.ConfigureHeapOverride(heap_bytes);

    loader::RomFsView nro_romfs;
    if (!loaded.romfs_bytes.empty() &&
        nro_romfs.Parse(loaded.romfs_bytes.data(), loaded.romfs_bytes.size())) {
        kernel.Ipc().MountRomFs(&nro_romfs);
    }

    auto align4k = [](uint64_t v) { return (v + 0xFFFull) & ~0xFFFull; };
    const uint64_t text_sz = align4k(loaded.text_size);
    const uint64_t ro_sz = align4k(loaded.ro_size);
    const uint64_t rw_sz = align4k(static_cast<uint64_t>(loaded.data_size) + loaded.bss_size);
    if (text_sz > 0) kernel.RegisterMemoryRegion(loaded.base_va + loaded.text_offset, text_sz, 3, 5);
    if (ro_sz > 0) kernel.RegisterMemoryRegion(loaded.base_va + loaded.ro_offset, ro_sz, 3, 1);
    if (rw_sz > 0) kernel.RegisterMemoryRegion(loaded.base_va + loaded.data_offset, rw_sz, 4, 3);
    kernel.RegisterMemoryRegion(loader::NroLoader::kDefaultTlsVa, memory::kUnitSize, 12, 3);
    kernel.RegisterMemoryRegion(loader::NroLoader::kDefaultEnvVa, memory::kUnitSize, 3, 5);
    kernel.RegisterMemoryRegion(loader::NroLoader::kDefaultStackVa, loader::NroLoader::kDefaultStackSize, 11, 3);

    struct WatchdogCtx {
        kernel::Microkernel* kern = nullptr;
        uint64_t stop_at_frames = 0;
        uint64_t deadline_ns = 0;
        std::atomic<bool> done{false};
        std::atomic<bool> timed_out{false};
        gpu::DebugControlState* keyboard_pad = nullptr;
        KeyboardPlayback typing{};
    } wd{&kernel, expect_exit ? 0ull : max_frames, platform::NowNs() + timeout_ms * 1'000'000ull, false, false};
    if (keyboard_playback) wd.keyboard_pad = &capture;

    pthread_t wd_thread{};
    const bool wd_started = (pthread_create(
        &wd_thread, nullptr,
        [](void* arg) -> void* {
            auto* c = static_cast<WatchdogCtx*>(arg);
            while (!c->done.load(std::memory_order_acquire)) {
                if (c->keyboard_pad) c->typing.Tick(c->kern->Ipc().Keyboard(), *c->keyboard_pad);
                c->kern->Ipc().TickVsync();
                if (c->stop_at_frames > 0 && c->kern->Ipc().PresentCount() >= c->stop_at_frames) {
                    c->kern->RequestStop();
                    break;
                }
                if (platform::NowNs() >= c->deadline_ns) {
                    c->timed_out.store(true, std::memory_order_release);
                    c->kern->RequestStop();
                    break;
                }
                usleep(2000);
            }
            return nullptr;
        },
        &wd) == 0);

    cpu::CpuState st{};
    jit->InitState(st, 0, loaded.entry_pc, loaded.stack_top);
    st.tpidrro_el0 = loaded.tls_va;
    st.x[0] = loaded.env_context_va;
    st.x[1] = UINT64_MAX;
    st.x[30] = loaded.exit_trampoline_va;

    const uint64_t t_run0 = platform::NowNs();
    const auto halt = kernel.RunGuestThread(st);
    const uint64_t t_run1 = platform::NowNs();

    wd.done.store(true, std::memory_order_release);
    if (wd_started) {
        pthread_join(wd_thread, nullptr);
    }

    const uint64_t presents = kernel.Ipc().PresentCount();
    const uint64_t submits = kernel.Ipc().GpfifoSubmits();
    const bool exited = kernel.GuestExitedProcess();
    const bool timed_out = wd.timed_out.load(std::memory_order_acquire);
    const uint32_t transitions = kernel.Ipc().SceneTransitionsDetected();

    // Shut down kernel/gpu_thread BEFORE reading ReadbackRgbaPtr() so the final enqueued present is drained.
    kernel.Shutdown();
    if (timeline_path) {
        const auto bytes = timeline::Export();
        std::ofstream output(timeline_path, std::ios::binary);
        output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
        output.close();
        if (!output || bytes.empty()) {
            std::fprintf(stderr, "run-nro: failed to export timeline\n");
            return 1;
        }
    }

    if (pass_dump) {
        for (uint32_t pid = 1u; pid <= 64u; ++pid) {
            const auto* cp = recorder->FindPipelineById(pid);
            if (!cp) continue;
            std::printf("run-nro: PIPE[%u] bindings=%zu uses_vid=%d uses_ra=%d\n",
                        pid, cp->bindings.size(), cp->uses_vertex_id ? 1 : 0, cp->uses_render_area ? 1 : 0);
            for (const auto& b : cp->bindings) {
                std::printf("  b=%u type=%u stage=0x%x cb=%u off=0x%x ind=0x%x wr=%d hp=%u\n",
                            b.binding, b.type, b.stage_mask, b.cbuf_index, b.cbuf_offset,
                            b.indirect_offset, b.is_written ? 1 : 0, b.handle_program);
            }
        }
    }

    int rc = 0;
    if (keyboard_playback && wd.typing.step != 13) {
        std::fprintf(stderr, "run-nro: FAIL | keyboard playback stopped at step %u\n", wd.typing.step);
        rc = 1;
    }
    if (capture_path) {
        if (!capture.mframe_ok || capture.mframe_chunks.empty()) {
            std::fprintf(stderr, "run-nro: requested capture failed or present not reached\n");
            return 1;
        }
        std::ofstream stream(capture_path, std::ios::binary);
        for (const auto& chunk : capture.mframe_chunks) {
            stream.write(reinterpret_cast<const char*>(chunk.data()), chunk.size());
        }
        if (!stream.flush()) {
            std::fprintf(stderr, "run-nro: failed writing capture\n");
            rc = 1;
        }
    }
    if (timed_out) {
        std::fprintf(stderr, "run-nro: FAIL | timed out after %llu ms (presents=%llu submits=%llu pc=0x%llx halt=%u)\n",
                     static_cast<unsigned long long>(timeout_ms),
                     static_cast<unsigned long long>(presents),
                     static_cast<unsigned long long>(submits),
                     static_cast<unsigned long long>(st.pc),
                     static_cast<unsigned>(halt));
        rc = 1;
    }
    if (max_frames > 0 && presents < max_frames) {
        std::fprintf(stderr, "run-nro: FAIL | presented %llu frames, expected >= %llu (exited=%d pc=0x%llx)\n",
                     static_cast<unsigned long long>(presents),
                     static_cast<unsigned long long>(max_frames),
                     exited ? 1 : 0,
                     static_cast<unsigned long long>(st.pc));
        rc = 1;
    }
    if (expect_exit && !exited) {
        std::fprintf(stderr, "run-nro: FAIL | expected clean svcExitProcess, got exited=0 pc=0x%llx\n",
                     static_cast<unsigned long long>(st.pc));
        rc = 1;
    }
    if (expect_transition && transitions == 0u) {
        std::fprintf(stderr, "run-nro: FAIL | expected >= 1 scene transition purge/reclaim, got 0\n");
        rc = 1;
    }

    const uint32_t* px = recorder_ref.ReadbackRgbaPtr();
    const VkFormat fmt = recorder_ref.ReadbackFormat();
    const uint32_t W = gpu::ParallelRecorder::kRtWidth;
    const uint32_t H = gpu::ParallelRecorder::kRtHeight;

    if (out_png != nullptr) {
        if (px == nullptr || !WritePng(out_png, px, W, H, fmt)) {
            std::fprintf(stderr, "run-nro: FAIL | could not write PNG to %s (px=%p)\n",
                         out_png, static_cast<const void*>(px));
            rc = 1;
        }
    }

    if (expect_nonblack || expect_varies || !rgb_expects.empty()) {
        if (px == nullptr) {
            std::fprintf(stderr, "run-nro: FAIL | ReadbackRgbaPtr() is null (presents=%llu)\n",
                         static_cast<unsigned long long>(presents));
            rc = 1;
        } else {
            size_t non_black = 0;
            uint32_t first_rgb = 0;
            bool saw_variation = false;
            for (size_t i = 0; i < static_cast<size_t>(W) * H; ++i) {
                int r = 0, g = 0, b = 0;
                UnpackRgb(px[i], fmt, &r, &g, &b);
                const uint32_t packed = (static_cast<uint32_t>(r) << 16) |
                                        (static_cast<uint32_t>(g) << 8) |
                                        static_cast<uint32_t>(b);
                if (r > 4 || g > 4 || b > 4) ++non_black;
                if (i == 0) first_rgb = packed;
                else if (packed != first_rgb) saw_variation = true;
            }
            if (expect_nonblack && non_black < 1000u) {
                std::fprintf(stderr, "run-nro: FAIL | expected non-black frame, only %zu non-black pixels\n",
                             non_black);
                rc = 1;
            }
            if (expect_varies && !saw_variation) {
                std::fprintf(stderr, "run-nro: FAIL | expected multi-color geometry variation, frame is uniform 0x%06x\n",
                             first_rgb);
                rc = 1;
            }
            for (const auto& ex : rgb_expects) {
                if (ex.x >= W || ex.y >= H) {
                    std::fprintf(stderr, "run-nro: FAIL | out-of-bounds sample (%u,%u)\n", ex.x, ex.y);
                    rc = 1;
                    continue;
                }
                int r = 0, g = 0, b = 0;
                UnpackRgb(px[static_cast<size_t>(ex.y) * W + ex.x], fmt, &r, &g, &b);
                if (std::abs(r - ex.r) > ex.tol || std::abs(g - ex.g) > ex.tol || std::abs(b - ex.b) > ex.tol) {
                    std::fprintf(stderr,
                                 "run-nro: FAIL | pixel (%u,%u) got RGB(%d,%d,%d), expected RGB(%d,%d,%d) +- %d\n",
                                 ex.x, ex.y, r, g, b, ex.r, ex.g, ex.b, ex.tol);
                    rc = 1;
                }
            }
        }
    }

    for (const auto& se : sdmc_expects) {
        const std::string full = sdmc_dir + "/" + se.rel_path;
        std::ifstream ifs(full);
        if (!ifs.good()) {
            std::fprintf(stderr, "run-nro: FAIL | expected sdmc file %s not found\n", full.c_str());
            rc = 1;
            continue;
        }
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string body = ss.str();
        if (body.find(se.needle) == std::string::npos) {
            std::fprintf(stderr, "run-nro: FAIL | sdmc file %s missing '%s' (got '%s')\n",
                         full.c_str(), se.needle.c_str(), body.c_str());
            rc = 1;
        }
    }

    const auto fstats = mem.GetFaultStats();
    if (expect_zero_swap && (fstats.packed_swap_units || fstats.swap_reads || fstats.swap_writes)) {
        std::fprintf(stderr, "run-nro: FAIL | expected no disk swap, got swap=%llu reads=%llu writes=%llu\n",
                     static_cast<unsigned long long>(fstats.packed_swap_units),
                     static_cast<unsigned long long>(fstats.swap_reads),
                     static_cast<unsigned long long>(fstats.swap_writes));
        rc = 1;
    }
    if (expect_min_unpacks && fstats.unpack_faults < expect_min_unpacks) {
        std::fprintf(stderr, "run-nro: FAIL | expected >= %llu unpack faults, got %llu\n",
                     static_cast<unsigned long long>(expect_min_unpacks),
                     static_cast<unsigned long long>(fstats.unpack_faults));
        rc = 1;
    }
    if (expect_min_compacted > 0u && fstats.compacted_blocks < expect_min_compacted) {
        std::fprintf(stderr, "run-nro: FAIL | expected >= %llu compacted 2 MiB DmBlocks, got comp=%llu (pool_subs=%u)\n",
                     static_cast<unsigned long long>(expect_min_compacted),
                     static_cast<unsigned long long>(fstats.compacted_blocks),
                     fstats.dm_free_subunits);
        rc = 1;
    }

    std::printf("run-nro: %s | %s | device='%s' | presents=%llu submits=%llu exited=%d transitions=%u comp=%llu swap=%llu | boot=%.1f ms run=%.1f ms\n",
                rc == 0 ? "PASS" : "FAIL",
                nro_path, vk->props.deviceName,
                static_cast<unsigned long long>(presents),
                static_cast<unsigned long long>(submits),
                exited ? 1 : 0, transitions,
                static_cast<unsigned long long>(fstats.compacted_blocks),
                static_cast<unsigned long long>(fstats.packed_swap_units),
                static_cast<double>(t_run0 - t_boot0) / 1e6,
                static_cast<double>(t_run1 - t_run0) / 1e6);

    recorder->Shutdown();
    if (shared_dm) {
        std::printf("run-nro: Vulkan DM peak=%zu KiB outstanding=%zu KiB\n", vk->dm_peak >> 10, vk->dm_live >> 10);
        if (!vk->dm_peak || vk->dm_live) rc = 1;
    }
    vk->Shutdown();
    jit->Shutdown();
    mem.Shutdown();
    if (temp_sdmc) {
        std::error_code ec;
        std::filesystem::remove_all(sdmc_dir, ec);
    }
    return rc;
}
