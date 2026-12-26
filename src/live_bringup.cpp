// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#include "src/live_bringup.h"
#include "platform/hot_config.h"
#include "platform/hot_loader.h"
#include "ui/play_diary.h"
#include "ui/save_store.h"

#include "cpu/a64_jit.h"
#include "gpu/debug_server.h"
#include "gpu/framegen/framegen_manager.h"
#include "gpu/parallel_recorder.h"
#include "gpu/stage1_front.h"
#include "gpu/vk_context.h"
#include "kernel/deadline_sched.h"
#include "kernel/microkernel.h"
#include "loader/control_titles.h"
#include "loader/multi_nso_loader.h"
#include "loader/nro_loader.h"
#include "loader/pfs0_romfs.h"
#include "loader/npdm.h"
#include "loader/nup_archive.h"
#include "loader/virtual_romfs.h"
#include "platform/memory_account.h"
#include "platform/ps5/flip_observer.h"
#include "platform/ps5/log.h"
#include "ui/perf_overlay.h"

#include <ps5platform/kernel.h>
#include <ps5platform/memory.h>

#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <immintrin.h>
#include <memory>
#include <pthread.h>
#include <string>

extern "C" int sceKernelUsleep(uint32_t microseconds);
extern "C" int scePthreadSetaffinity(pthread_t thread, uint64_t mask);
extern "C" int scePthreadSetprio(pthread_t thread, int prio);
#ifdef MARIACHII_PGO_GEN
extern "C" void __llvm_profile_set_filename(const char* name);
extern "C" int __llvm_profile_write_file(void);
#endif

namespace mariachii {

bool RunLiveTitleBringUp(memory::GuestMemory& mem, const char* title_name, const char* exefs_dir,
                         gpu::VkContext* shared_vk_ctx, ui::UiRenderer* ui_ren,
                         const ui::MariachiiConfig* ui_cfg, const ui::LaunchSelection* launch_sel,
                         bool* out_return_to_menu, uint64_t* out_played_id, ui::LibraryIssue* out_issue,
                         bool* out_soft_restart) {
    if (out_issue) *out_issue = ui::LibraryIssue::Startup;
    if (out_played_id) *out_played_id = 0;
    if (out_return_to_menu) *out_return_to_menu = false;
    if (out_soft_restart) *out_soft_restart = false;
    platform::Log("bringup: === Loading %s from %s ===", title_name, exefs_dir);
    const uint64_t load_t0 = platform::NowNs();
    ui::LaunchSelection fallback_sel{};
    const ui::LaunchSelection* active_sel = launch_sel;
    if (!active_sel) {
        fallback_sel.launch = true;
        fallback_sel.title = title_name ? title_name : "NX2 Title";
        fallback_sel.exefs_dir = exefs_dir ? exefs_dir : "";
        active_sel = &fallback_sel;
    }
    auto show_load = [&](const char* stage, float prog) {
        if (ui_ren && ui_ren->IsReady() && active_sel) {
            const float elapsed = static_cast<float>(platform::NowNs() - load_t0) / 1e9f;
            ui::MariachiiFrontend::PresentLoadingFrame(ui_ren, *active_sel, stage, prog, elapsed);
        }
    };

    if (ui_cfg) {
        mem.SetPackerMode(ui_cfg->packer_mode);
    }

    const bool is_nro = loader::NroLoader::IsNroPath(exefs_dir);
    const bool is_nup = !is_nro && loader::NupArchive::IsNupPath(exefs_dir);
    std::unique_ptr<loader::NupArchive> nup;
    if (is_nup) {
        show_load("Opening game", 0.12f);
        nup = std::make_unique<loader::NupArchive>();
        if (!nup->Open(exefs_dir)) {
            if (out_issue) *out_issue = ui::LibraryIssue::InvalidPackage;
            platform::Log("bringup: FAIL | could not open NUP archive %s", exefs_dir);
            return false;
        }
    }

    constexpr uint64_t kNroHeapOverrideBytes = 2048ull * 1024 * 1024; // 2 GiB lazy touch-on-demand heap
    loader::LoadedNro loaded_nro{};
    loader::LoadedMultiNso loaded{};
    const uint64_t t0 = platform::NowNs();
    if (is_nro) {
        show_load("Loading game", 0.16f);
        loader::NroEnvConfig nro_env{};
        nro_env.heap_override_va = kernel::Microkernel::HeapBaseVa();
        nro_env.heap_override_size = kNroHeapOverrideBytes;
        nro_env.argv_str = exefs_dir;
        loaded_nro = loader::NroLoader::LoadFromFile(mem, exefs_dir, 32768, &nro_env);
        const uint64_t t1 = platform::NowNs();
        if (!loaded_nro.ok) {
            if (out_issue) *out_issue = ui::LibraryIssue::InvalidHomebrew;
            platform::Log("bringup: FAIL | could not load NRO from %s", exefs_dir);
            return false;
        }
        platform::Log("bringup: loaded NRO in %.1f ms | entry=0x%llx stack=0x%llx tls=0x%llx env=0x%llx ounce=%d",
                      static_cast<double>(t1 - t0) / 1e6,
                      static_cast<unsigned long long>(loaded_nro.entry_pc),
                      static_cast<unsigned long long>(loaded_nro.stack_top),
                      static_cast<unsigned long long>(loaded_nro.tls_va),
                      static_cast<unsigned long long>(loaded_nro.env_context_va),
                      loaded_nro.is_ounce ? 1 : 0);
    } else {
        show_load("Loading game", 0.16f);
        loaded = is_nup
                     ? loader::MultiNsoLoader::LoadFromNup(mem, *nup, 32768)
                     : loader::MultiNsoLoader::LoadFromExefsDir(mem, exefs_dir, 32768);
        const uint64_t t1 = platform::NowNs();
        if (!loaded.ok) {
            if (out_issue) *out_issue = is_nup ? ui::LibraryIssue::InvalidPackage : ui::LibraryIssue::InvalidExecutable;
            platform::Log("bringup: FAIL | could not load ExeFS from %s", exefs_dir);
            return false;
        }
        platform::Log("bringup: loaded %zu NSOs in %.1f ms | entry=0x%llx end=0x%llx stack=0x%llx tls=0x%llx next_unit=%zu relocs=%u",
                      loaded.modules.size(), static_cast<double>(t1 - t0) / 1e6,
                      static_cast<unsigned long long>(loaded.entry_pc),
                      static_cast<unsigned long long>(loaded.max_module_end_va),
                      static_cast<unsigned long long>(loaded.stack_top),
                      static_cast<unsigned long long>(loaded.tls_va),
                      loaded.next_free_unit,
                      loaded.relocations_applied);
    }

    show_load("Getting ready", 0.36f);
    uint64_t max_code_va = 0;
    if (is_nro) {
        max_code_va = loaded_nro.base_va + loaded_nro.text_offset + loaded_nro.text_size;
    } else {
        for (const auto& mod : loaded.modules) {
            const uint64_t end_va = mod.base_va + mod.text_offset + mod.text_size;
            if (end_va > max_code_va) max_code_va = end_va;
        }
    }
    cpu::CompileClock compile_clock;
    auto jit = std::make_unique<cpu::A64Jit>();
    if (!jit->Init(mem.FastmemBase(), 1024ull * 1024 * 1024, max_code_va)) {
        platform::Log("bringup: FAIL | A64Jit::Init failed");
        return false;
    }
    jit->SetDmReclaimHook(
        [](void* ctx, bool begin) {
            auto* gm = static_cast<memory::GuestMemory*>(ctx);
            if (begin) gm->BeginExternalDmWait();
            else gm->EndExternalDmWait();
        },
        &mem);

    show_load("Preparing graphics", 0.56f);
    std::unique_ptr<gpu::VkContext> owned_vk_ctx;
    gpu::VkContext* vk_ctx = shared_vk_ctx;
    if (!vk_ctx) {
        owned_vk_ctx = std::make_unique<gpu::VkContext>();
        if (owned_vk_ctx->Init(/*enable_wsi_swapchain=*/true)) {
            vk_ctx = owned_vk_ctx.get();
        }
    }
    auto recorder = std::make_unique<gpu::ParallelRecorder>();
    auto framegen = std::make_unique<gpu::FrameGenManager>();
    auto stage1 = std::make_unique<gpu::Stage1FrontEnd>();
    auto perf_overlay = std::make_unique<ui::PerfOverlay>();
    auto debug_server = std::make_unique<gpu::DebugServer>();
#ifndef MARIACHII_PUBLIC_BUILD
    {
        auto* ds = debug_server->State();
        ds->hot_user = &hot::GlobalHotLoader();
        ds->hot_load_fn = [](void* u, const char* slot_name, const uint8_t* elf, size_t len, std::string* out_json) -> bool {
            hot::HotSlot slot{};
            if (!hot::ParseHotSlot(slot_name, &slot)) {
                if (out_json) *out_json = "{\"ok\":false,\"error\":\"unknown hot slot\"}";
                return false;
            }
            return static_cast<hot::HotLoader*>(u)->LoadModule(slot, elf, len, out_json);
        };
        ds->hot_unload_fn = [](void* u, const char* slot_name, std::string* out_json) -> bool {
            hot::HotSlot slot{};
            if (!hot::ParseHotSlot(slot_name, &slot)) {
                if (out_json) *out_json = "{\"ok\":false,\"error\":\"unknown hot slot\"}";
                return false;
            }
            return static_cast<hot::HotLoader*>(u)->UnloadSlot(slot, out_json);
        };
        ds->hot_rollback_fn = [](void* u, const char* slot_name, std::string* out_json) -> bool {
            auto* loader = static_cast<hot::HotLoader*>(u);
            if (!slot_name || slot_name[0] == '\0' || std::strcmp(slot_name, "all") == 0) {
                bool any_ok = false;
                for (uint32_t s = 0; s < hot::kHotSlotCount; ++s) {
                    std::string tmp;
                    if (loader->RollbackSlot(static_cast<hot::HotSlot>(s), &tmp)) any_ok = true;
                }
                if (out_json) {
                    *out_json = any_ok ? "{\"ok\":true,\"rolled_back\":\"all\"}"
                                       : "{\"ok\":true,\"rolled_back\":\"none\"}";
                }
                return true;
            }
            hot::HotSlot slot{};
            if (!hot::ParseHotSlot(slot_name, &slot)) {
                if (out_json) *out_json = "{\"ok\":false,\"error\":\"unknown hot slot\"}";
                return false;
            }
            return loader->RollbackSlot(slot, out_json);
        };
        ds->hot_restore_baseline_fn = [](void* u, std::string* out_json) -> bool {
            return static_cast<hot::HotLoader*>(u)->StageRestoreBaseline(out_json);
        };
        ds->hot_slot_state_fn = [](void* u, const char* slot_name, gpu::DebugControlState::HotSlotState* out) -> bool {
            if (!u || !out) return false;
            auto* loader = static_cast<hot::HotLoader*>(u);
            *out = {};
            out->applied_frame = loader->CurrentFrame();
            if (!slot_name || slot_name[0] == '\0' || std::strcmp(slot_name, "all") == 0) {
                for (uint32_t s = 0; s < hot::kHotSlotCount; ++s) {
                    const auto sl = static_cast<hot::HotSlot>(s);
                    if (loader->HasPending(sl)) out->has_pending = true;
                    const uint32_t ag = loader->ActiveGen(sl);
                    if (ag > out->active_gen) out->active_gen = ag;
                    out->invocations += loader->Invocations(sl);
                    if (loader->IsFaulted(sl)) out->faulted = true;
                }
                return true;
            }
            hot::HotSlot slot{};
            if (!hot::ParseHotSlot(slot_name, &slot)) return false;
            out->has_pending = loader->HasPending(slot);
            out->active_gen = loader->ActiveGen(slot);
            out->invocations = loader->Invocations(slot);
            out->faulted = loader->IsFaulted(slot);
            return true;
        };
        ds->hot_status_fn = [](void* u) -> std::string {
            return static_cast<hot::HotLoader*>(u)->FormatStatusJson();
        };
    }
    if (!ui_cfg || !ui_cfg->offline) debug_server->Start(6546);
#endif
    uint64_t pso_program_id = 0;
    if (is_nro) {
        pso_program_id = loaded_nro.meta.program_id;
    } else if (is_nup && nup) {
        pso_program_id = nup->Selected().program_id;
    } else if (launch_sel && launch_sel->program_id != 0) {
        pso_program_id = launch_sel->program_id;
    } else {
        const auto pre_npdm = loader::ParseNpdmFile((std::string(exefs_dir) + "/main.npdm").c_str());
        if (pre_npdm.ok) pso_program_id = pre_npdm.program_id;
    }
    bool gpu_ready = false;
    if (vk_ctx && vk_ctx->device) {
        if (recorder->Init(vk_ctx, pso_program_id)) {
            recorder->SetDebugState(debug_server->State());
            if (ui_cfg && ui_cfg->compile_timeout_guard) {
                // Allow one second of normal guest time for each blocking batch.
                compile_clock.grace_cycles = sceKernelGetTscFrequency();
                if (compile_clock.grace_cycles) {
                    jit->SetCompileClock(&compile_clock);
                    recorder->SetCompileClock(&compile_clock);
                }
            }
            if (ui_cfg) {
                recorder->SetTextureDetail(ui_cfg->anisotropy_mode);
                recorder->SetTextureVramBudgetMiB(ui_cfg->tex_cache_mib);
            }
            if (ui_ren && ui_ren->IsReady() && ui_cfg) {
                perf_overlay->Configure(ui_ren, *ui_cfg, title_name);
                recorder->SetPerfOverlay(perf_overlay.get());
            }
            if (vk_ctx->has_swapchain) {
                gpu::FrameGenManager::InitParams fg_params{};
                fg_params.ctx = vk_ctx;
                fg_params.mode = ui_cfg ? ui_cfg->frame_gen_mode : ui::FrameGenMode::MihawkGen;
                fg_params.target_fps = ui_cfg ? ui_cfg->frame_gen_target_fps : 120u;
                fg_params.vsync_enabled = !ui_cfg || ui_cfg->vsync_locked_60;
                fg_params.width = vk_ctx->swapchain_extent.width ? vk_ctx->swapchain_extent.width : 1920u;
                fg_params.height = vk_ctx->swapchain_extent.height ? vk_ctx->swapchain_extent.height : 1080u;
                fg_params.data_root = ui_cfg ? ui_cfg->data_root : std::string("/data/mariachii");
                std::string fg_err;
                if (framegen->Init(fg_params, &fg_err) && framegen->IsEnabled()) {
                    recorder->SetFrameGenManager(framegen.get());
                    if (perf_overlay) {
                        perf_overlay->SetFrameGenStatus(framegen->ActiveMode(), 0.0f, 0.0f,
                                                        framegen->TargetFps());
                    }
                } else if (fg_params.mode != ui::FrameGenMode::Off && !fg_err.empty()) {
                    platform::Log("bringup: framegen disabled (%s)", fg_err.c_str());
                }
            }
            stage1->Init(&recorder->UboRing(), recorder->DescriptorStride());
            stage1->SetDebugState(debug_server->State());
            stage1->BeginFrame();
            gpu_ready = true;
            platform::Log("bringup: RADV GPU ready (wsi_swapchain=%d, 4 CCX-1 workers, overlay=%u)",
                          vk_ctx->has_swapchain ? 1 : 0,
                          ui_cfg ? static_cast<unsigned>(ui_cfg->overlay_mode) : 0u);
        }
    }

    show_load("Getting ready", 0.72f);
    auto kernel = std::make_unique<kernel::Microkernel>();
    kernel->Init(jit.get(), mem.FastmemBase(), nullptr, gpu_ready ? stage1.get() : nullptr,
                 gpu_ready ? recorder.get() : nullptr, &mem);
    if (!is_nro && !kernel->ConfigureBackingLayout(loaded.next_free_unit)) {
        if (out_issue) *out_issue = ui::LibraryIssue::Startup;
        platform::Log("bringup: FAIL | ConfigureBackingLayout(next_free_unit=%zu) failed",
                      loaded.next_free_unit);
        debug_server->Stop();
        kernel->Shutdown();
        if (gpu_ready) recorder->Shutdown();
        if (owned_vk_ctx) owned_vk_ctx->Shutdown();
        jit->Shutdown();
        return false;
    }
    [&](auto& ipc_ref) {
        if constexpr (requires { ipc_ref.SetJit(jit.get()); }) {
            ipc_ref.SetJit(jit.get());
        }
        if constexpr (requires { ipc_ref.SetMicrokernel(kernel.get()); }) {
            ipc_ref.SetMicrokernel(kernel.get());
        }
    }(kernel->Ipc());
    kernel->Ipc().SetDebugState(debug_server->State());
    perf_overlay->SetKeyboard(&kernel->Ipc().Keyboard());
    debug_server->State()->mem_user = &mem;
    debug_server->State()->mem_peek = [](void* u, uint64_t gva, uint8_t* out, size_t len) {
        return static_cast<memory::GuestMemory*>(u)->DebugPeek(gva, out, len);
    };
    debug_server->State()->mem_poke = [](void* u, uint64_t gva, const uint8_t* src, size_t len) {
        return static_cast<memory::GuestMemory*>(u)->DebugPoke(gva, src, len);
    };
    debug_server->State()->mem_scan_f32 = [](void* u, float lo, float hi, float r1, float r2, uint64_t* out, size_t max_hits) {
        return static_cast<memory::GuestMemory*>(u)->DebugScanF32(lo, hi, r1, r2, out, max_hits);
    };
    kernel->Ipc().SetUiRuntimeConfig(
        ui_cfg ? ui_cfg->buttons : ui::PadMap{},
        ui_cfg ? ui_cfg->stick_deadzone_pct : 10u,
        ui_cfg ? ui_cfg->overlay_hotkey : 0u,
        perf_overlay.get(),
        ui_cfg ? ui_cfg->quit_hotkey : 0u,
        [](void* ctx) { static_cast<kernel::Microkernel*>(ctx)->RequestStop(); },
        kernel.get());
    if (is_nro) {
        kernel->SetProgramId(loaded_nro.meta.program_id);
        (void)kernel->ConfigureHeapOverride(kNroHeapOverrideBytes);
        const bool is_switch2 = loaded_nro.is_ounce;
        jit->SetGuestCounterHz(is_switch2 ? cpu::A64Jit::kSwitch2CounterHz : cpu::A64Jit::kSwitch1CounterHz);
        kernel->Ipc().SetOunceHomebrewMode(loaded_nro.is_ounce);
        platform::Log("bringup: NRO program_id=%016llX counter=%llu Hz (%s)",
                      static_cast<unsigned long long>(kernel->ProgramId()),
                      static_cast<unsigned long long>(jit->GuestCounterHz()),
                      is_switch2 ? "Switch 2" : "Switch 1");
    } else {
        kernel->Ipc().SetOunceHomebrewMode(false);
        loader::NpdmInfo npdm{};
        std::string npdm_src;
        if (is_nup && nup) {
            npdm_src = std::string(exefs_dir) + "!/exefs/main.npdm";
            const uint32_t npdm_idx = nup->FindChildFile(nup->Selected().exefs_dir, "main.npdm");
            if (npdm_idx != UINT32_MAX) {
                std::vector<uint8_t> npdm_buf;
                if (nup->ReadFileAll(npdm_idx, npdm_buf)) {
                    npdm = loader::ParseNpdmBuffer(npdm_buf.data(), npdm_buf.size());
                }
            }
            if (!npdm.ok && nup->Selected().program_id != 0) {
                npdm.ok = true;
                npdm.program_id = nup->Selected().program_id;
            }
        } else {
            npdm_src = std::string(exefs_dir) + "/main.npdm";
            npdm = loader::ParseNpdmFile(npdm_src.c_str());
        }
        if (npdm.ok) {
            kernel->SetProgramId(npdm.program_id);
            kernel->SetMainThreadPriority(npdm.main_thread_priority);
            kernel->SetSystemResourceSize(npdm.system_resource_size);
            platform::Log("bringup: npdm name=%s program_id=%016llX prio=%u core=%u stack=0x%x sys_res=0x%x sw2=%u",
                          npdm.name, static_cast<unsigned long long>(npdm.program_id),
                          npdm.main_thread_priority, npdm.main_thread_core, npdm.main_thread_stack_size,
                          npdm.system_resource_size, npdm.is_switch2 ? 1u : 0u);
            if (npdm.main_thread_stack_size > loader::MultiNsoLoader::kStackSize) {
                platform::Log("bringup: WARN | npdm main stack 0x%x > fixed 0x%zx", npdm.main_thread_stack_size,
                              loader::MultiNsoLoader::kStackSize);
            }
        } else {
            kernel->SetProgramId(kernel->ProgramId()); // default id; also sets the save dir
            platform::Log("bringup: no usable %s, keeping default program_id=%016llX", npdm_src.c_str(),
                          static_cast<unsigned long long>(kernel->ProgramId()));
        }
        const bool is_switch2 = npdm.ok
                                    ? npdm.is_switch2
                                    : (is_nup && nup ? nup->Selected().is_switch2
                                                     : (((kernel->ProgramId() >> 56) & 0xFFu) == 0x04u));
        jit->SetGuestCounterHz(is_switch2 ? cpu::A64Jit::kSwitch2CounterHz : cpu::A64Jit::kSwitch1CounterHz);
        platform::Log("bringup: guest counter frequency %llu Hz (%s)",
                      static_cast<unsigned long long>(jit->GuestCounterHz()),
                      is_switch2 ? "Switch 2" : "Switch 1");
    }

    // Apply the active profile once, before any guest language query. NUPs
    // supply their selected version's language mask when mounted below.
    if (ui_cfg) kernel->Ipc().SetSystemLanguage(ui_cfg->game_language);
    if (is_nro) kernel->Ipc().SetSupportedLanguages(loaded_nro.meta.supported_languages);
    else if (!is_nup) kernel->Ipc().SetSupportedLanguages(loader::ControlTitles::ExefsLanguages(exefs_dir));

    // Resolve the player only after the loader has selected the actual application.
    const auto save_id = kernel->ProgramId();
    if (ui_cfg) {
        const ui::SaveStore saves(ui_cfg->ProfileRoot(), save_id);
        const auto recovered = save_id ? saves.Recover() : ui::SaveStore::Result::Ok;
        if ((recovered != ui::SaveStore::Result::Ok && recovered != ui::SaveStore::Result::Recovered) ||
            !kernel->Ipc().SetSaveDirectory(saves.LivePath().c_str())) {
            if (out_issue) *out_issue = ui::LibraryIssue::Storage;
            platform::Log("save: cannot prepare local player directory");
            debug_server->Stop();
            kernel->Shutdown();
            if (gpu_ready) recorder->Shutdown();
            if (owned_vk_ctx) owned_vk_ctx->Shutdown();
            jit->Shutdown();
            return false;
        }
    }

    // Mount RomFS (NRO embedded ASET RomFS, NUP TOC, or sibling romfs/ directory)
    show_load("Loading game data", 0.86f);
    auto vromfs = std::make_unique<loader::VirtualRomFs>();
    auto nro_romfs = std::make_unique<loader::RomFsView>();
    if (is_nro && !loaded_nro.romfs_bytes.empty() &&
        nro_romfs->Parse(loaded_nro.romfs_bytes.data(), loaded_nro.romfs_bytes.size())) {
        kernel->Ipc().MountRomFs(nro_romfs.get());
        platform::Log("bringup: mounted embedded ASET RomFS (%zu bytes)", loaded_nro.romfs_bytes.size());
    } else if (is_nup && nup) {
        kernel->Ipc().MountNupArchive(nup.get());
        if (vromfs->MountNup(nup.get())) {
            kernel->Ipc().MountVirtualRomFs(vromfs.get());
        }
        struct PrewarmUiCtx {
            ui::UiRenderer* ui_ren;
            const ui::LaunchSelection* sel;
            uint64_t load_t0;
        } prewarm_ui{ui_ren, active_sel, load_t0};
        nup->PrewarmLargeZstd(
            [](void* user, uint64_t done_bytes, uint64_t total_bytes, double rate_mibs, const char*) {
                auto* ctx = static_cast<PrewarmUiCtx*>(user);
                if (!ctx || !ctx->ui_ren || !ctx->ui_ren->IsReady() || !ctx->sel || total_bytes == 0) return;
                const float frac = static_cast<float>(static_cast<double>(done_bytes) /
                                                      static_cast<double>(total_bytes));
                const float elapsed = static_cast<float>(platform::NowNs() - ctx->load_t0) / 1e9f;
                char detail[96]{};
                const double done_gb = static_cast<double>(done_bytes) / (1024.0 * 1024.0 * 1024.0);
                const double total_gb = static_cast<double>(total_bytes) / (1024.0 * 1024.0 * 1024.0);
                if (rate_mibs >= 0.5) {
                    std::snprintf(detail, sizeof(detail), "%.2f / %.2f GB  (%.0f MB/s)",
                                  done_gb, total_gb, rate_mibs);
                } else {
                    std::snprintf(detail, sizeof(detail), "%.2f / %.2f GB", done_gb, total_gb);
                }
                ui::MariachiiFrontend::PresentLoadingFrame(
                    ctx->ui_ren, *ctx->sel, "Decompressing game data", frac, elapsed, nullptr, detail);
            },
            &prewarm_ui);
    } else {
        std::string romfs_path(exefs_dir);
        const size_t slash = romfs_path.rfind('/');
        if (slash != std::string::npos) {
            romfs_path = romfs_path.substr(0, slash) + "/romfs";
        }
        if (vromfs->MountDirectory(romfs_path.c_str())) {
            kernel->Ipc().MountVirtualRomFs(vromfs.get());
        }
    }

    // Register exact Horizon OS segment memory map for SVC 0x06 QueryMemory
    auto align4k = [](uint64_t v) { return (v + 0xFFFull) & ~0xFFFull; };
    if (is_nro) {
        const uint64_t text_sz = align4k(loaded_nro.text_size);
        const uint64_t ro_sz = align4k(loaded_nro.ro_size);
        const uint64_t rw_sz = align4k(static_cast<uint64_t>(loaded_nro.data_size) + loaded_nro.bss_size);
        if (text_sz > 0) kernel->RegisterMemoryRegion(loaded_nro.base_va + loaded_nro.text_offset, text_sz, 3, 5);
        if (ro_sz > 0) kernel->RegisterMemoryRegion(loaded_nro.base_va + loaded_nro.ro_offset, ro_sz, 3, 1);
        if (rw_sz > 0) kernel->RegisterMemoryRegion(loaded_nro.base_va + loaded_nro.data_offset, rw_sz, 4, 3);
        kernel->RegisterMemoryRegion(loader::NroLoader::kDefaultTlsVa, memory::kUnitSize, 12, 3);
        kernel->RegisterMemoryRegion(loader::NroLoader::kDefaultEnvVa, memory::kUnitSize, 3, 5);
        kernel->RegisterMemoryRegion(loader::NroLoader::kDefaultStackVa, loader::NroLoader::kDefaultStackSize, 11, 3);
    } else {
        for (const auto& m : loaded.modules) {
            const uint64_t text_sz = align4k(m.text_size);
            const uint64_t ro_sz = align4k(m.ro_size);
            const uint64_t rw_sz = align4k(static_cast<uint64_t>(m.data_size) + m.bss_size);
            if (text_sz > 0) kernel->RegisterMemoryRegion(m.base_va + m.text_offset, text_sz, 3, 5); // CodeStatic RX
            if (ro_sz > 0) kernel->RegisterMemoryRegion(m.base_va + m.ro_offset, ro_sz, 3, 1);       // CodeStatic R
            if (rw_sz > 0) kernel->RegisterMemoryRegion(m.base_va + m.data_offset, rw_sz, 4, 3);     // CodeMutable RW
        }
        kernel->RegisterMemoryRegion(loader::MultiNsoLoader::kStackVa, loader::MultiNsoLoader::kStackSize, 11, 3);
        kernel->RegisterMemoryRegion(loader::MultiNsoLoader::kTlsVa, memory::kUnitSize, 12, 3);
    }
    // Guest memory size. Default keeps the Switch 2 value (9809 MiB). /data/mariachii/guest_mem.txt
    // overrides it: a number in MiB, or "auto" = direct memory free now minus a reserve for the
    // emulator's own later allocations (texture cache, render targets), capped at the default.
    // Without swap, a guest that grows past what the console can back faults mid-game; a smaller
    // reported size lets the title size its heaps to fit instead (base PS5 has less direct memory).
    {
        constexpr uint64_t kMiB = 1024ull * 1024;
        constexpr uint64_t kAutoReserve = 3072 * kMiB;
        ps5_memory_stats ms{};
        const bool has_ms = ps5_memory_query(&ms);
        uint64_t total = kernel::Microkernel::kDefaultGuestTotalMem;
        const char* mode = "default";
        if (FILE* fp = std::fopen("/data/mariachii/guest_mem.txt", "r")) {
            char line[64]{};
            if (std::fgets(line, sizeof(line), fp)) {
                if (std::strncmp(line, "auto", 4) == 0) {
                    if (has_ms && ms.free_bytes > kAutoReserve + 2048 * kMiB) {
                        const uint64_t fit = ((ms.free_bytes - kAutoReserve) / (64 * kMiB)) * (64 * kMiB);
                        total = fit < total ? fit : total;
                        mode = "auto";
                    } else {
                        mode = "auto-failed(default)";
                    }
                } else {
                    const unsigned long long mib = std::strtoull(line, nullptr, 10);
                    if (mib >= 2048 && mib <= 16384) {
                        total = mib * kMiB;
                        mode = "file";
                    } else {
                        mode = "bad-file(default)";
                    }
                }
            }
            std::fclose(fp);
        } else if (ui_cfg && ui_cfg->guest_mem_mode == 1u) {
            if (has_ms && ms.free_bytes > kAutoReserve + 2048 * kMiB) {
                const uint64_t fit = ((ms.free_bytes - kAutoReserve) / (64 * kMiB)) * (64 * kMiB);
                total = fit < total ? fit : total;
                mode = "cfg-auto";
            }
        } else if (ui_cfg && ui_cfg->guest_mem_mode == 2u) {
            total = 8192ull * kMiB;
            mode = "cfg-8GiB";
        }
        kernel->SetGuestTotalMemory(total);
        platform::Log("bringup: guest memory %llu MiB (%s) | dm_total=%llu MiB dm_free=%llu MiB largest=%llu MiB",
                      static_cast<unsigned long long>(total / kMiB), mode,
                      has_ms ? static_cast<unsigned long long>(ms.total_bytes / kMiB) : 0ull,
                      has_ms ? static_cast<unsigned long long>(ms.free_bytes / kMiB) : 0ull,
                      has_ms ? static_cast<unsigned long long>(ms.largest_bytes / kMiB) : 0ull);
        if (has_ms && total + kAutoReserve > ms.free_bytes) {
            platform::Log("bringup: WARN | reported guest memory + %llu MiB reserve exceeds free direct memory; "
                          "a heap-heavy scene may fault (try guest_mem.txt = auto)",
                          static_cast<unsigned long long>(kAutoReserve / kMiB));
        }
    }

    show_load("Starting game", 1.0f);
    if (ui_ren) {
        ui_ren->ClearDynamicTextures();
    }

    // The loader has completed relocation and registered the static RX regions.
    // Keep a local list of translation sites, never executable cache data.
    if (!is_nro && pso_program_id && !loaded.modules.empty() &&
        loaded.modules.size() <= cpu::TranslationPlan::kMaxRanges) {
        cpu::TranslationPlan::Text text[cpu::TranslationPlan::kMaxRanges]{};
        size_t n = 0;
        for (const auto& m : loaded.modules) text[n++] = {m.base_va + m.text_offset, m.text_size};
        char path[96];
        std::snprintf(path, sizeof(path), "/data/mariachii/jit_plan_%016llx.idx",
                      static_cast<unsigned long long>(pso_program_id));
        jit->StartTranslationPlan(text, n, path);
    }
    cpu::CpuState st{};
    if (is_nro) {
        jit->InitState(st, 0, loaded_nro.entry_pc, loaded_nro.stack_top);
        st.tpidrro_el0 = loaded_nro.tls_va;
        st.x[0] = loaded_nro.env_context_va;     // Homebrew ConfigEntry[] pointer
        st.x[1] = UINT64_MAX;                    // Homebrew ABI: main_thread = -1
        st.x[30] = loaded_nro.exit_trampoline_va; // Clean svcExitProcess return trampoline
    } else {
        jit->InitState(st, 0, loaded.entry_pc, loaded.stack_top);
        st.tpidrro_el0 = loaded.tls_va;
        st.x[0] = 0;          // Horizon rtld arg0: 0 (no homebrew config)
        st.x[1] = 0x00028001; // Horizon rtld arg1: real main thread handle (bit 30 MUST be 0 for mutex waiter mask!)
        const uint32_t main_h = 0x00028001u;
        std::memcpy(mem.FastmemBase() + loaded.tls_va + 0x110, &main_h, sizeof(main_h));
    }

    const uint64_t r0 = platform::NowNs();
    // Emulate a fixed ~60 Hz guest VSync cadence independent of 120 Hz / 50 Hz display modes (F18);
    // match 59.94 Hz when the host display is in the standard ~60 Hz range (59..61 Hz) to avoid beat jitter.
    const uint64_t guest_vsync_ns =
        (vk_ctx && vk_ctx->has_swapchain && vk_ctx->swapchain_refresh_mhz >= 59000u &&
         vk_ctx->swapchain_refresh_mhz <= 61000u)
            ? (1'000'000'000'000ull / vk_ctx->swapchain_refresh_mhz)
            : 16'666'667ull;
    kernel->Ipc().SetHostVblankNs(guest_vsync_ns);
    kernel->Ipc().SetPresentationVsync(!ui_cfg || ui_cfg->vsync_locked_60);
    struct TickerCtx {
        kernel::Microkernel* kern = nullptr;
        kernel::IpcHle* ipc = nullptr;
        cpu::A64Jit* jit = nullptr;
        const cpu::CpuState* main_st = nullptr;
        uint64_t frame_ns = 16'683'350ull;
        std::atomic<bool> stop{false};
        pthread_mutex_t diag_mtx{};
        pthread_cond_t diag_cv{};
        uint64_t diag_req_pres = 0;
        bool diag_req_pending = false;
    } ticker_ctx{
        kernel.get(), &kernel->Ipc(), jit.get(), &st, guest_vsync_ns, false};
    {
        pthread_mutexattr_t mattr;
        pthread_mutexattr_init(&mattr);
        pthread_mutexattr_setprotocol(&mattr, PTHREAD_PRIO_INHERIT);
        pthread_mutex_init(&ticker_ctx.diag_mtx, &mattr);
        pthread_mutexattr_destroy(&mattr);
        pthread_cond_init(&ticker_ctx.diag_cv, nullptr);
    }
    pthread_t mem_diag_thread{};
    const bool mem_diag_started = (pthread_create(
        &mem_diag_thread, nullptr,
        [](void* arg) -> void* {
            scePthreadSetaffinity(pthread_self(), sched::kSoloCpuMask);
            scePthreadSetprio(pthread_self(), sched::kPrioMemDiag);
            platform::StallWatchdog::SetCurrentThreadName("mem-diag");
            auto* ctx = static_cast<TickerCtx*>(arg);
            pthread_mutex_lock(&ctx->diag_mtx);
            while (!ctx->stop.load(std::memory_order_acquire)) {
                while (!ctx->diag_req_pending && !ctx->stop.load(std::memory_order_acquire)) {
                    pthread_cond_wait(&ctx->diag_cv, &ctx->diag_mtx);
                }
                if (ctx->stop.load(std::memory_order_acquire)) break;
                const uint64_t pres = ctx->diag_req_pres;
                ctx->diag_req_pending = false;
                pthread_mutex_unlock(&ctx->diag_mtx);
                platform::MemoryAccount::MaybeLogPeriodic(pres);
                if (pres > 0 && ctx->jit != nullptr) {
                    static uint32_t s_seen_transitions = 0u;
                    const uint32_t cur_tr = ctx->ipc ? ctx->ipc->SceneTransitionsDetected() : s_seen_transitions;
                    const bool on_transition = (cur_tr > s_seen_transitions);
                    s_seen_transitions = cur_tr;
                    uint64_t dm_free = UINT64_MAX;
                    if (platform::GetCachedDmStats(&dm_free)) {
                        (void)ctx->jit->MaybeReclaimColdCache(dm_free, on_transition);
                    }
                }
                pthread_mutex_lock(&ctx->diag_mtx);
            }
            pthread_mutex_unlock(&ctx->diag_mtx);
            return nullptr;
        },
        &ticker_ctx) == 0);
    if (debug_server) {
        debug_server->State()->dump_threads_user = &ticker_ctx;
        debug_server->State()->dump_threads = [](void* u) {
            auto* tc = static_cast<TickerCtx*>(u);
            if (!tc || !tc->kern || !tc->ipc) return;
            tc->ipc->LogServiceCounts();
            tc->kern->DumpStallState(tc->main_st);
        };
    }
    pthread_t ticker_thread{};
    const bool ticker_started = (pthread_create(
        &ticker_thread, nullptr,
        [](void* arg) -> void* {
            uint64_t disp_mask = sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
            scePthreadSetaffinity(pthread_self(), disp_mask);
            scePthreadSetprio(pthread_self(), sched::kPrioVsyncTicker);
            platform::StallWatchdog::SetCurrentThreadName("vsync-ticker");
            platform::StallWatchdog::TickCoarseClock(platform::NowNs() / 1'000'000ull);
            auto* ctx = static_cast<TickerCtx*>(arg);
            uint32_t ticks = 0;
            uint64_t last_blocks = 0;
            uint64_t last_romfs = 0;
            uint64_t last_gpfifo = 0;
            uint64_t last_pres = 0;
            uint32_t pres_stall_ticks = 0;
            bool dumped_boot_stall = false;
            bool dumped_play_stall = false;
            const uint64_t kFrameNs = ctx->frame_ns;
            uint64_t next_tick_ns = platform::NowNs() + kFrameNs;
            while (!ctx->stop.load(std::memory_order_acquire)) {
                const uint64_t now = platform::NowNs();
                if (next_tick_ns > now + 80'000ull) {
                    ctx->kern->WaitUntilSchedulerTick(next_tick_ns - 50'000ull);
                }
                while (platform::NowNs() < next_tick_ns) {
                    _mm_pause();
                }
                next_tick_ns += kFrameNs;
                const uint64_t after = platform::NowNs();
                if (next_tick_ns + kFrameNs < after) {
                    next_tick_ns = after + kFrameNs;
                } else {
                    // Gently PLL-lock the software VSync ticker to the real PS5 hardware HDMI VBlank
                    // (targeting 2.5 ms after hardware VBlank so queued flips never straddle the HDMI
                    // vblank edge or drift against the crystal over long 60 FPS sessions).
                    uint64_t hw_vb_ns = 0, hw_per_ns = 0;
                    if (platform::GetLastHardwareVblank(&hw_vb_ns, &hw_per_ns)) {
                        // When Adaptive FrameGen flips at 119.88 Hz (8.34 ms vblank), lock the
                        // emulated 60 Hz Switch 2 guest ticker to every 2nd hardware vblank (16.68 ms).
                        if (hw_per_ns >= 7'800'000ull && hw_per_ns <= 8'800'000ull) {
                            hw_per_ns *= 2ull;
                        }
                    }
                    if (hw_vb_ns != 0ull &&
                        hw_per_ns >= 16'000'000ull && hw_per_ns <= 17'200'000ull &&
                        after >= hw_vb_ns && (after - hw_vb_ns) < hw_per_ns * 2ull) {
                        const uint64_t anchor = hw_vb_ns + 2'500'000ull;
                        const uint64_t rem = (next_tick_ns >= anchor)
                                                 ? ((next_tick_ns - anchor) % hw_per_ns)
                                                 : (hw_per_ns - ((anchor - next_tick_ns) % hw_per_ns)) % hw_per_ns;
                        const int64_t err = (rem > hw_per_ns / 2ull)
                                                ? (static_cast<int64_t>(rem) - static_cast<int64_t>(hw_per_ns))
                                                : static_cast<int64_t>(rem);
                        int64_t nudge = -(err / 16);
                        constexpr int64_t kMaxNudgeNs = 25'000;
                        if (nudge > kMaxNudgeNs) nudge = kMaxNudgeNs;
                        else if (nudge < -kMaxNudgeNs) nudge = -kMaxNudgeNs;
                        next_tick_ns = static_cast<uint64_t>(static_cast<int64_t>(next_tick_ns) + nudge);
                    }
                }
                ctx->ipc->TickVsync();
                ctx->kern->PulseTimeSliceQuantum();
                sched::g_deadline_budget.UpdateDeadline(next_tick_ns, kFrameNs);
                {
                    const uint64_t want_mask =
                        sched::SanitizeAffinityMask(HOT_PARAM(aff_display_mask), sched::kDisplayCpuMask);
                    if (want_mask != disp_mask) {
                        disp_mask = want_mask;
                        scePthreadSetaffinity(pthread_self(), disp_mask);
                    }
                }
                ++ticks;
                if ((ticks % 6u) == 0u) {
                    platform::StallWatchdog::TickCoarseClock(after / 1'000'000ull);
                }
                if ((ticks % 120u) == 0u) {
                    const auto js = ctx->jit->GetStats();
                    const uint64_t cur_romfs = ctx->ipc->RomFsReads();
                    const uint64_t cur_gpfifo = ctx->ipc->GpfifoSubmits();
                    const uint64_t cur_pres = ctx->ipc->PresentCount();
                    if (cur_pres > 0 && cur_pres == last_pres) {
                        ++pres_stall_ticks;
                    } else {
                        pres_stall_ticks = 0;
                    }
                    last_pres = cur_pres;
                    const bool boot_stall =
                        (cur_pres == 0 && !dumped_boot_stall &&
                         js.blocks_published == last_blocks && cur_romfs == last_romfs &&
                         cur_gpfifo == last_gpfifo && js.blocks_published > 10000);
                    const bool play_stall =
                        (cur_pres > 0 && !dumped_play_stall &&
                         ((js.blocks_published == last_blocks && cur_romfs == last_romfs &&
                           cur_gpfifo == last_gpfifo && js.blocks_published > 10000 &&
                           pres_stall_ticks >= 2u) ||
                          pres_stall_ticks == 4u));
                    if (boot_stall || play_stall) {
                        if (boot_stall) dumped_boot_stall = true;
                        if (play_stall) dumped_play_stall = true;
                        ctx->ipc->LogServiceCounts();
                        ctx->kern->DumpStallState(ctx->main_st);
                    }
                    if (pthread_mutex_trylock(&ctx->diag_mtx) == 0) {
                        ctx->diag_req_pres = cur_pres;
                        ctx->diag_req_pending = true;
                        pthread_cond_signal(&ctx->diag_cv);
                        pthread_mutex_unlock(&ctx->diag_mtx);
                    }
                    if (cur_pres > 0ull && platform::StallWatchdog::CheckAndDumpIfStalled(15'000ull)) {
                        ctx->ipc->LogServiceCounts();
                        ctx->kern->DumpStallState(ctx->main_st);
                    }
                    last_blocks = js.blocks_published;
                    last_romfs = cur_romfs;
                    last_gpfifo = cur_gpfifo;
                }
            }
            return nullptr;
        },
        &ticker_ctx) == 0);

    cpu::HaltReason last_halt = cpu::HaltReason::None;
    uint32_t steps = 0;
    uint32_t svc_count = 0;

    // Pin main guest core-0 thread to its primary logical CPU (even CPU 0 by default via
    // HOT_PARAM(aff_guest_mask), off SMT sibling 1 and CPU 5) at uniform guest host prio 600.
    const uint32_t main_core = st.core_id % 6u;
    scePthreadSetaffinity(pthread_self(),
                          sched::GuestDispatchMask(1ull << main_core, main_core, HOT_PARAM(aff_guest_mask),
                                                   HOT_PARAM(aff_guest_assist_cpu)));
    scePthreadSetprio(pthread_self(), sched::kPrioGuestUniform);
    platform::StallWatchdog::SetCurrentThreadName("main-core0");

    for (steps = 0; ; ++steps) {
        if (kernel->StopRequested()) {
            break;
        }
        uint32_t ideal_core = st.core_id % 6u;
        uint64_t core_mask = 1ull << ideal_core;
        kernel->CurrentThreadIdealAndMask(st, &ideal_core, &core_mask);
        int32_t cur_prio = kernel->CurrentThreadPriority(st);
        const uint32_t last_c = st.core_id % 6u;
        const uint32_t pref = ((core_mask & (1ull << last_c)) != 0u) ? last_c : ideal_core;
        uint32_t cur_core = kernel->LockCore(pref, core_mask, cur_prio, st, &cur_prio);
        uint32_t consec_slices = 0;
        uint32_t consec_yields = 0;
        uint32_t pinned_slices = 0;
        uint32_t fast_svcs_with_waiters = 0;
        auto defer_for_user_critical_section = [&]() -> bool {
            if (kernel->ReadTlsDisableCount(st) != 0u && pinned_slices < 64u) {
                ++pinned_slices;
                kernel->WriteTlsInterruptFlag(st, 1u);
                return true;
            }
            pinned_slices = 0;
            return false;
        };
        last_halt = kernel->RunGuestBatch(st);
        for (;;) {
            if (kernel->StopRequested()) {
                break;
            }
            bool yielded = false;
            if (last_halt == cpu::HaltReason::Svc &&
                kernel->TryHandleYieldSvc(st, cur_core, cur_prio, consec_yields >= 8u, &yielded)) {
                ++svc_count;
                kernel->SyncActivePriority(cur_core, cur_prio, st);
                if (yielded) {
                    consec_slices = 0;
                    consec_yields = 0;
                } else if (kernel->HasCoreWaiters(cur_core)) {
                    ++consec_yields;
                } else {
                    consec_yields = 0;
                }
                pinned_slices = 0;
                fast_svcs_with_waiters = 0;
                last_halt = kernel->RunGuestBatch(st);
                continue;
            }
            if (last_halt == cpu::HaltReason::Svc && kernel->TryHandleFastSvc(st, cur_core)) {
                ++svc_count;
                consec_slices = 0;
                if (!kernel->HasCoreWaiters(cur_core)) {
                    consec_yields = 0;
                }
                kernel->SyncActivePriority(cur_core, cur_prio, st);
                if (kernel->CorePreemptRequested(cur_core)) {
                    if (!defer_for_user_critical_section()) {
                        fast_svcs_with_waiters = 0;
                        kernel->CurrentThreadIdealAndMask(st, &ideal_core, &core_mask);
                        const bool evicted = ((core_mask & (1ull << cur_core)) == 0u);
                        if (evicted || (core_mask & ~(1ull << cur_core)) != 0u) {
                            st.excl_valid = 0;
                            kernel->UnlockCore(cur_core, cur_prio);
                            cur_prio = kernel->CurrentThreadPriority(st);
                            cur_core = kernel->LockCore(evicted ? ideal_core : ((cur_core + 1u) % 6u), core_mask, cur_prio, st, &cur_prio);
                        } else {
                            kernel->YieldSlice(cur_core, cur_prio, st, false);
                        }
                    }
                } else if (kernel->HasCoreWaiters(cur_core)) {
                    if (++fast_svcs_with_waiters >= 64u) {
                        if (!defer_for_user_critical_section()) {
                            fast_svcs_with_waiters = 0;
                            kernel->YieldSlice(cur_core, cur_prio, st, false);
                        }
                    }
                } else {
                    fast_svcs_with_waiters = 0;
                    pinned_slices = 0;
                }
                last_halt = kernel->RunGuestBatch(st);
                continue;
            }
            if (last_halt == cpu::HaltReason::UncompiledBranch) {
                consec_slices = 0;
                consec_yields = 0;
                kernel->SyncActivePriority(cur_core, cur_prio, st);
                kernel->CurrentThreadIdealAndMask(st, &ideal_core, &core_mask);
                const bool evicted = ((core_mask & (1ull << cur_core)) == 0u);
                if ((evicted || kernel->CorePreemptRequested(cur_core)) && !defer_for_user_critical_section()) {
                    if (evicted || (core_mask & ~(1ull << cur_core)) != 0u) {
                        st.excl_valid = 0;
                        kernel->UnlockCore(cur_core, cur_prio);
                        cur_prio = kernel->CurrentThreadPriority(st);
                        cur_core = kernel->LockCore(evicted ? ideal_core : ((cur_core + 1u) % 6u), core_mask, cur_prio, st, &cur_prio);
                    } else {
                        kernel->YieldSlice(cur_core, cur_prio, st, false);
                    }
                }
                last_halt = kernel->RunGuestBatch(st);
                continue;
            }
            if (last_halt == cpu::HaltReason::SliceDone) {
                ++consec_slices;
                kernel->SyncActivePriority(cur_core, cur_prio, st);
                kernel->CurrentThreadIdealAndMask(st, &ideal_core, &core_mask);
                const bool evicted = ((core_mask & (1ull << cur_core)) == 0u);
                if (defer_for_user_critical_section()) {
                    last_halt = kernel->RunGuestBatch(st);
                    continue;
                }
                if (evicted || (kernel->CorePreemptRequested(cur_core) && (core_mask & ~(1ull << cur_core)) != 0u)) {
                    consec_slices = 0;
                    consec_yields = 0;
                    st.excl_valid = 0;
                    kernel->UnlockCore(cur_core, cur_prio);
                    cur_prio = kernel->CurrentThreadPriority(st);
                    cur_core = kernel->LockCore(evicted ? ideal_core : ((cur_core + 1u) % 6u), core_mask, cur_prio, st, &cur_prio);
                } else if (kernel->HasCoreWaiters(cur_core) || kernel->CorePreemptRequested(cur_core)) {
                    if (kernel->YieldSlice(cur_core, cur_prio, st, consec_slices >= 4u)) {
                        consec_slices = 0;
                        consec_yields = 0;
                    }
                }
                last_halt = kernel->RunGuestBatch(st);
                continue;
            }
            break;
        }
        st.excl_valid = 0;
        kernel->UnlockCore(cur_core, cur_prio);
        if (kernel->StopRequested()) {
            break;
        }
        if (last_halt == cpu::HaltReason::Svc) {
            ++svc_count;
            if (svc_count <= 200 && st.svc_num != 0x06 && st.svc_num != 0x29 && st.svc_num != 0x21) {
                platform::Log("bringup: SVC 0x%02x at pc=0x%llx | x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx",
                              st.svc_num, static_cast<unsigned long long>(st.pc),
                              static_cast<unsigned long long>(st.x[0]),
                              static_cast<unsigned long long>(st.x[1]),
                              static_cast<unsigned long long>(st.x[2]),
                              static_cast<unsigned long long>(st.x[3]));
            }
            if (!kernel->HandleSvc(st)) {
                break;
            }
            continue;
        }
        break;
    }
    const uint64_t r1 = platform::NowNs();
    const auto finished = std::time(nullptr);

    uint32_t fail_insn = 0;
    if (st.pc >= loader::MultiNsoLoader::kBaseVa && st.pc < loader::MultiNsoLoader::kCodeRegionEndVa) {
        std::memcpy(&fail_insn, mem.FastmemBase() + st.pc, 4);
    }
    const auto js = jit->GetStats();
    platform::Log(
        "bringup: stopped after %.2f ms | steps=%u svcs=%u blocks=%llu | halt=%u pc=0x%llx lr=0x%llx insn=0x%08x | x0=0x%llx x1=0x%llx x2=0x%llx x3=0x%llx sp=0x%llx",
        static_cast<double>(r1 - r0) / 1e6, steps, svc_count,
        static_cast<unsigned long long>(js.blocks_published),
        static_cast<unsigned>(last_halt),
        static_cast<unsigned long long>(st.pc),
        static_cast<unsigned long long>(st.x[30]), fail_insn,
        static_cast<unsigned long long>(st.x[0]),
        static_cast<unsigned long long>(st.x[1]),
        static_cast<unsigned long long>(st.x[2]),
        static_cast<unsigned long long>(st.x[3]),
        static_cast<unsigned long long>(st.sp));
    if (st.pc >= loader::MultiNsoLoader::kBaseVa + 0x40ull && st.pc < loader::MultiNsoLoader::kCodeRegionEndVa) {
        const auto* w = reinterpret_cast<const uint32_t*>(mem.FastmemBase() + st.pc - 32);
        platform::Log("bringup: around pc-32: %08x %08x %08x %08x | %08x %08x %08x %08x | %08x %08x %08x %08x",
                      w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7], w[8], w[9], w[10], w[11]);
    }
    if (st.x[30] >= loader::MultiNsoLoader::kBaseVa + 0x40ull && st.x[30] < loader::MultiNsoLoader::kCodeRegionEndVa) {
        const auto* w = reinterpret_cast<const uint32_t*>(mem.FastmemBase() + st.x[30] - 16);
        platform::Log("bringup: around lr-16: %08x %08x %08x %08x | %08x %08x %08x %08x",
                      w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7]);
    }

    const bool soft_restart = kernel->Ipc().SoftRestartRequested();
    const bool return_to_menu =
        !soft_restart && (kernel->Ipc().ExitToMenuRequested() || (is_nro && kernel->GuestExitedProcess()));
    if (out_soft_restart) *out_soft_restart = soft_restart;
    if (out_return_to_menu) *out_return_to_menu = return_to_menu;
    if (soft_restart) {
        platform::Log("bringup: soft_restart requested (preserving VkContext + HotConfig + HotLoader)");
    } else if (return_to_menu) {
        platform::Log("bringup: returning to Main Menu (shortcut triggered)");
    }

    const bool normal_exit = soft_restart || return_to_menu || kernel->GuestExitedProcess();
    if (ticker_started) {
        ticker_ctx.stop.store(true, std::memory_order_release);
        pthread_join(ticker_thread, nullptr);
    }
    if (mem_diag_started) {
        pthread_mutex_lock(&ticker_ctx.diag_mtx);
        ticker_ctx.stop.store(true, std::memory_order_release);
        pthread_cond_broadcast(&ticker_ctx.diag_cv);
        pthread_mutex_unlock(&ticker_ctx.diag_mtx);
        pthread_join(mem_diag_thread, nullptr);
    }
    pthread_cond_destroy(&ticker_ctx.diag_cv);
    pthread_mutex_destroy(&ticker_ctx.diag_mtx);
    if (debug_server) {
        debug_server->State()->dump_threads = nullptr;
        debug_server->State()->dump_threads_user = nullptr;
        debug_server->Stop();
    }
    jit->StopWarmup();
    kernel->Shutdown();
    if (gpu_ready) {
        recorder->SetDebugState(nullptr);
        recorder->SetPerfOverlay(nullptr);
        recorder->SetFrameGenManager(nullptr);
        framegen->Shutdown();
        recorder->Shutdown();
        perf_overlay->SetKeyboard(nullptr);
        if (owned_vk_ctx) {
            owned_vk_ctx->Shutdown();
        }
    }
    if (normal_exit) (void)jit->SaveTranslationPlan();
    jit->Shutdown();
#ifdef MARIACHII_PGO_GEN
    {
        __llvm_profile_set_filename("/data/mariachii/mariachii.profraw");
        const int prc = __llvm_profile_write_file();
        platform::Log("pgo: wrote /data/mariachii/mariachii.profraw at shutdown present=%llu (rc=%d)",
                      static_cast<unsigned long long>(kernel->Ipc().PresentCount()), prc);
    }
#endif
    // Persist only after all guest work and presentation have stopped.
    if (launch_sel && launch_sel->record_session && normal_exit && out_played_id) *out_played_id = save_id;
    if (launch_sel && launch_sel->record_session && kernel->Ipc().PresentCount() &&
        !launch_sel->id_key.empty() && r1 > r0) {
        ui::PlayDiary diary;
        const auto key = ui::PlayDiary::Key(launch_sel->program_id, launch_sel->id_key);
        const auto seconds = (r1 - r0) / 1'000'000'000ull;
        const std::string path = ui_cfg ? ui_cfg->DiaryPath() : ui::PlayDiary::kPath;
        if (seconds && diary.Load(path.c_str())) {
            diary.Session(key, finished, seconds);
            if (!diary.Save(path.c_str())) platform::Log("ui_diary: could not save session");
        }
    }
    // Restore main thread affinity/priority before returning to the interactive launcher
    scePthreadSetaffinity(pthread_self(), 0x1FFFull);
    scePthreadSetprio(pthread_self(), 700);
    if (!return_to_menu) {
        sceKernelUsleep(600000);
    }
    if (out_issue) *out_issue = ui::LibraryIssue::None;
    return true;
}

} // namespace mariachii
