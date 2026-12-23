// SPDX-FileCopyrightText: Copyright 2026 Mihawk <https://github.com/mihawk-99>
// SPDX-License-Identifier: GPL-3.0-only

#pragma once

#include "audio/audren_mixer.h"
#include "gpu/parallel_recorder.h"
#include "gpu/geometry_plan.h"
#include "gpu/stage1_front.h"
#include "kernel/vertex_preflight.h"
#include "kernel/software_keyboard.h"
#include "kernel/vi_work.h"
#include "loader/pfs0_romfs.h"
#include "loader/virtual_romfs.h"
#include "memory/guest_memory.h"
#include "platform/ps5/audio_out.h"
#include "platform/ps5/pad_state.h"
#include "platform/ps5/video_out.h"
#include "video/nx2_vdec.h"
#include "video/host1x_video.h"
#include "ui/pad_map.h"

#include <cstddef>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <memory>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <pthread.h>
#include <utility>

namespace mariachii::cpu {
class A64Jit;
}

namespace mariachii::loader {
class NupArchive;
}

namespace mariachii::kernel {

class Microkernel;

enum class ServiceKind : uint32_t {
    None = 0,
    Sm = 1,
    Vi = 2,
    Hid = 3,
    NvDrv = 4,
    FspSrv = 5,
    Am = 6,
    Time = 7,
    Set = 8,
    AudOut = 9,
    Apm = 10,
    Account = 11,
    Pctl = 12,
    AudRen = 13,
    GenericStub = 14,
    Nx2Gsv = 15,
    Nx2Gpu = 16,
    Nx2Vi2 = 17,
    Nx2Syncpt = 18,
    Nx2Video = 19,
    LdrRo = 20,
    Pl = 21,
    Aoc = 22,
    Friend = 23,
    AudDmg = 24,
    AudSmx = 25,
    Mm = 26,
    AocPurchaseEvent = 27,
};

// Horizon OS CMIF IPC dispatcher & HLE services:
// - sm: (Service Manager)
// - vi:u / vi:m (Display presenter)
// - hid (Live DualSense controller + 256 KiB Horizon Npad shared-memory ring)
// - nvdrv (Maxwell3D GPFIFO Submit -> Stage1FrontEnd -> 4-Worker CCX-1 RADV GPU -> VideoOut)
// - fsp-srv, appletOE/AE (am), time:u, set, audout:u
class IpcHle {
public:
    static constexpr size_t kMaxHandles = 8192;
    static constexpr uint32_t kHidShmemHandle = 0x20001u;
    static constexpr uint32_t kTimeShmemHandle = 0x20002u;
    static constexpr uint32_t kPlBuiltInFontShmemHandle = 0x20004u;
    static constexpr uint32_t kPlSharedFontShmemHandle = 0x20005u;
    static constexpr size_t kHidShmemSize = 0x40000; // 256 KiB (4 x 64 KiB units)
    static constexpr size_t kHidShmemFirstUnit = 28672;

    // Wire layout of Horizon's AudioRendererParameterInternal (0x34 bytes).
    struct AudioRendererParameterInternal {
        uint32_t sample_rate = 0;
        uint32_t sample_count = 0;
        uint32_t mixes = 0;
        uint32_t sub_mixes = 0;
        uint32_t voices = 0;
        uint32_t sinks = 0;
        uint32_t effects = 0;
        uint32_t perf_frames = 0;
        uint8_t voice_drop_enabled = 0;
        uint8_t unk_21 = 0;
        uint8_t rendering_device = 0;
        uint8_t execution_mode = 0;
        uint32_t splitter_infos = 0;
        int32_t splitter_destinations = 0;
        uint32_t external_context_size = 0;
        uint32_t revision = 0;
    };
    static_assert(sizeof(AudioRendererParameterInternal) == 0x34,
                  "AudioRendererParameterInternal must match Horizon's 0x34-byte layout");

    // Faithful port of Horizon's System::GetWorkBufferSize(AudioRendererParameterInternal).
    // Uses LP64 struct sizes matching the reference audio_core implementation, saturating
    // arithmetic against malformed inputs, and returns a 0x1000-aligned size in
    // [0x1000, 0x10000000].
    static inline uint64_t ComputeAudioRendererWorkBufferSize(
        const AudioRendererParameterInternal& params) {
        constexpr uint64_t kMinWorkBuf = 0x1000ull;
        constexpr uint64_t kMaxWorkBuf = 0x10000000ull; // 256 MiB sanity cap
        constexpr uint64_t kMaxEffects = 256ull;
        constexpr uint64_t kMaxChannels = 6ull;
        constexpr uint64_t kMaxMixBuffers = 24ull;
        constexpr uint64_t kMaxWaveBuffers = 4ull;
        constexpr uint64_t kMaxBiquadFilters = 2ull;
        constexpr uint64_t kTargetSampleCount = 240ull;
        constexpr uint64_t kMaxDetailEntries = 100ull;

        // Reference LP64 sizeof values from audio_core/renderer/*:
        constexpr uint64_t kMixInfoSize = 2368ull;
        constexpr uint64_t kVoiceInfoSize = 560ull;
        constexpr uint64_t kVoiceChannelResourceSize = 200ull;
        constexpr uint64_t kVoiceStateSize = 296ull;
        constexpr uint64_t kBitArraySize = 48ull; // std::vector<bool> (libstdc++) + u32
        constexpr uint64_t kSplitterInfoSize = 32ull;
        constexpr uint64_t kSplitterDestSize = 264ull;
        constexpr uint64_t kMemoryPoolInfoSize = 32ull;
        constexpr uint64_t kEffectResultStateSize = 0x80ull;
        constexpr uint64_t kUpsamplerInfoSize = 616ull;
        constexpr uint64_t kEffectInfoBaseSize = 1592ull;
        constexpr uint64_t kSinkInfoBaseSize = 0x160ull;
        constexpr uint64_t kPerfHdr1Size = 0x18ull;
        constexpr uint64_t kPerfEnt1Size = 0x10ull;
        constexpr uint64_t kPerfDet1Size = 0x10ull;
        constexpr uint64_t kPerfHdr2Size = 0x30ull;
        constexpr uint64_t kPerfEnt2Size = 0x18ull;
        constexpr uint64_t kPerfDet2Size = 0x18ull;
        constexpr uint64_t kAdpcmCmdSize = 296ull;
        constexpr uint64_t kBiquadFilterCmdSize = 80ull;
        constexpr uint64_t kVolumeRampCmdSize = 40ull;
        constexpr uint64_t kMixRampGroupedCmdSize = 328ull;
        constexpr uint64_t kDepopPrepareCmdSize = 96ull;
        constexpr uint64_t kDepopForMixBuffersCmdSize = 48ull;
        constexpr uint64_t kMixCmdSize = 40ull;
        constexpr uint64_t kVolumeCmdSize = 40ull;
        constexpr uint64_t kMixRampCmdSize = 48ull;
        constexpr uint64_t kDeviceSinkCmdSize = 320ull;
        constexpr uint64_t kPerformanceCmdSize = 64ull;

        auto align_up = [](uint64_t v, uint64_t a) -> uint64_t {
            if (v > kMaxWorkBuf) return kMaxWorkBuf;
            const uint64_t mask = a - 1ull;
            return (v + mask) & ~mask;
        };
        auto sat_add = [](uint64_t a, uint64_t b) -> uint64_t {
            if (a >= kMaxWorkBuf || b >= kMaxWorkBuf) return kMaxWorkBuf;
            const uint64_t s = a + b;
            return (s < a || s > kMaxWorkBuf) ? kMaxWorkBuf : s;
        };
        auto sat_mul = [](uint64_t a, uint64_t b) -> uint64_t {
            if (a == 0ull || b == 0ull) return 0ull;
            if (a > kMaxWorkBuf / b) return kMaxWorkBuf;
            return a * b;
        };

        // Decode revision ("REV0".."REV?", native "REv0".."REv@", or raw numeric < 0x100).
        uint32_t rev = ~0u;
        if (params.revision < 0x100u) {
            rev = params.revision;
        } else {
            const uint32_t tag = params.revision & 0x00FFFFFFu;
            constexpr uint32_t kRevMagic =
                static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
                (static_cast<uint32_t>('V') << 16);
            constexpr uint32_t kNativeRevMagic =
                static_cast<uint32_t>('R') | (static_cast<uint32_t>('E') << 8) |
                (static_cast<uint32_t>('v') << 16);
            const uint32_t encoded = params.revision >> 24;
            if ((tag == kRevMagic || tag == kNativeRevMagic) && encoded >= '0') {
                rev = encoded - '0';
            }
        }
        const bool rev_valid = (rev != ~0u);
        const bool splitter_supported = rev_valid && (rev >= 2u);
        const bool splitter_bug_fixed = rev_valid && (rev >= 5u);
        const bool variadic_cmd_buf = rev_valid && (rev >= 5u);
        const bool perf_v2 = rev_valid && (rev >= 5u);
        const bool effect_v2 = rev_valid && (rev >= 9u);

        const uint64_t sample_count = params.sample_count;
        const uint64_t mixes = params.mixes;
        const uint64_t sub_mixes = params.sub_mixes;
        const uint64_t voices = params.voices;
        const uint64_t sinks = params.sinks;
        const uint64_t effects = params.effects;
        const uint64_t perf_frames = params.perf_frames;
        const uint64_t splitter_infos = params.splitter_infos;
        const uint64_t splitter_dests =
            (params.splitter_destinations > 0) ? static_cast<uint64_t>(params.splitter_destinations) : 0ull;

        const uint64_t node_count = sat_add(sub_mixes, 1ull);
        const uint64_t sink_plus_sub = sat_add(sinks, sub_mixes);

        uint64_t size = 0ull;
        size = sat_add(size, align_up(sat_mul(mixes, sizeof(int32_t)), 0x40ull));
        size = sat_add(size, sat_mul(sub_mixes, kMaxEffects * sizeof(int32_t)));
        size = sat_add(size, sat_mul(node_count, kMixInfoSize));
        size = sat_add(size, sat_mul(voices, kVoiceInfoSize + kVoiceChannelResourceSize + kVoiceStateSize));
        size = sat_add(size, align_up(sat_mul(node_count, sizeof(void*)), 0x10ull));
        size = sat_add(size, align_up(sat_mul(voices, sizeof(void*)), 0x10ull));
        {
            const uint64_t per_ch_samples = sat_add(
                sat_mul(sat_mul(sink_plus_sub, kTargetSampleCount), sizeof(int32_t)),
                sat_mul(sample_count, sizeof(int32_t)));
            size = sat_add(size, align_up(sat_mul(per_ch_samples, sat_add(mixes, kMaxChannels)), 0x40ull));
        }

        if (splitter_supported) {
            const uint64_t nc_sq = sat_mul(node_count, node_count);
            uint64_t node_size = sat_mul(align_up(node_count, 0x40ull) / sizeof(uint64_t), 2ull);
            node_size = sat_add(node_size, sat_mul(node_count, kBitArraySize));
            node_size = sat_add(node_size, sat_mul(nc_sq, sizeof(uint32_t)));
            const uint64_t edge_size = align_up(nc_sq, 0x40ull) / sizeof(uint64_t);
            size = sat_add(size, align_up(sat_add(node_size, edge_size), 0x10ull));

            size = sat_add(size, sat_mul(splitter_dests, kSplitterDestSize));
            size = sat_add(size, sat_mul(splitter_infos, kSplitterInfoSize));
            if (splitter_bug_fixed) {
                size = sat_add(size, align_up(sat_mul(splitter_dests, sizeof(uint32_t)), 0x10ull));
            }
        }

        size = sat_add(size, sat_mul(sat_add(effects, sat_mul(voices, kMaxWaveBuffers)), kMemoryPoolInfoSize));
        if (effect_v2) {
            size = sat_add(size, sat_mul(effects, kEffectResultStateSize));
        }
        size = sat_add(size, 0x50ull);
        size = align_up(size, 0x40ull);

        size = sat_add(size, sat_mul(sink_plus_sub, kUpsamplerInfoSize));
        size = sat_add(size, sat_mul(effects, kEffectInfoBaseSize));
        size = sat_add(size, align_up(sat_mul(voices, kVoiceStateSize), 0x40ull));
        size = sat_add(size, sat_mul(sinks, kSinkInfoBaseSize));
        if (effect_v2) {
            size = sat_add(size, sat_mul(effects, kEffectResultStateSize));
        }

        if (perf_frames > 0ull) {
            const uint64_t entry_count = sat_add(sat_add(sat_add(voices, effects), sink_plus_sub), 1ull);
            const uint64_t perf_per_frame =
                perf_v2 ? sat_add(kPerfHdr2Size + kMaxDetailEntries * kPerfDet2Size,
                                  sat_mul(entry_count, kPerfEnt2Size))
                        : sat_add(kPerfHdr1Size + kMaxDetailEntries * kPerfDet1Size,
                                  sat_mul(entry_count, kPerfEnt1Size));
            size = sat_add(size, align_up(sat_add(sat_mul(perf_per_frame, sat_add(perf_frames, 1ull)), 0xC0ull),
                                          0x100ull));
        }

        constexpr uint64_t kCmdPad = (0x40ull - 1ull) * 2ull;
        if (variadic_cmd_buf) {
            uint64_t cmd_size = sat_mul(effects, kEffectInfoBaseSize);
            const uint64_t voice_cmd_size =
                kAdpcmCmdSize + kBiquadFilterCmdSize * kMaxBiquadFilters +
                kVolumeRampCmdSize + kMixRampGroupedCmdSize;
            cmd_size = sat_add(cmd_size, sat_mul(voices, sat_add(sat_mul(splitter_infos, kDepopPrepareCmdSize),
                                                                 voice_cmd_size)));
            cmd_size = sat_add(cmd_size, kDepopForMixBuffersCmdSize +
                                             (kMixCmdSize * kMaxMixBuffers) * kMaxMixBuffers);
            cmd_size = sat_add(cmd_size, kDepopForMixBuffersCmdSize + kVolumeCmdSize * kMaxMixBuffers);
            cmd_size = sat_add(cmd_size, sat_mul(splitter_dests, kMixRampCmdSize * kMaxMixBuffers));
            cmd_size = sat_add(cmd_size, sat_mul(sinks, kDeviceSinkCmdSize));
            const uint64_t perf_entries =
                sat_add(sat_add(sat_add(effects, voices), sink_plus_sub), 1ull + kMaxDetailEntries);
            cmd_size = sat_add(cmd_size, sat_mul(perf_entries, kPerformanceCmdSize));
            size = sat_add(size, sat_add(cmd_size, kCmdPad));
        } else {
            size = sat_add(size, 0x18000ull + kCmdPad);
        }

        size = align_up(size, 0x1000ull);
        if (size < kMinWorkBuf) size = kMinWorkBuf;
        if (size > kMaxWorkBuf) size = kMaxWorkBuf;
        return size;
    }

    void Init(uint8_t* fastmem_base, platform::VideoOut* video_out,
              gpu::Stage1FrontEnd* stage1 = nullptr, gpu::ParallelRecorder* recorder = nullptr,
              memory::GuestMemory* guest_mem = nullptr);
    void MountRomFs(const loader::RomFsView* romfs) { romfs_ = romfs; }
    void MountVirtualRomFs(const loader::VirtualRomFs* vromfs) { vromfs_ = vromfs; }
    void MountNupArchive(const loader::NupArchive* nup);
    void SetDisplayVersion(const std::string& ver) {
        if (!ver.empty()) display_version_ = ver;
    }
    void SetSupportedLanguages(uint32_t mask) { supported_languages_ = mask; }
    void SetSystemLanguage(unsigned slot);
    static uint64_t ResolveDesiredLanguageCode(uint32_t supported_languages, unsigned preferred = 0);
    void SetProgramId(uint64_t program_id);
    void SetSdmcDir(const char* path);
    const char* SdmcDir() const { return sdmc_dir_; }
    bool SetSaveDirectory(const char* directory);
    void SetHeadlessFastPresent(bool fast) { headless_fast_present_ = fast; }
    void SetOunceHomebrewMode(bool enabled);
    uint32_t SceneTransitionsDetected() const { return scene_transitions_detected_.load(std::memory_order_acquire); }
    using EventSignalFn = void (*)(void* ctx, uint32_t event_handle);
    using TmemLookupFn = bool (*)(void* ctx, uint32_t handle, uint64_t* out_va, uint64_t* out_size);
    using RoMapFn = uint64_t (*)(void* ctx, uint64_t nro_addr, uint64_t nro_size,
                                 uint64_t bss_addr, uint64_t bss_size, uint64_t* out_load_addr);
    using RoUnmapFn = uint64_t (*)(void* ctx, uint64_t load_addr);
    using CpuMemMetaLookupFn = void (*)(void* ctx, uint64_t cpu_va, uint8_t* out_perm,
                                        uint32_t* out_attr, uint32_t* out_svc80);
    void SetEventSignaler(EventSignalFn fn, void* ctx) { signal_event_fn_ = fn; signal_event_ctx_ = ctx; }
    // Guest time in nanoseconds (the clock CNTVCT_EL0 counts). GPU timestamps must be in it: titles compare
    // them with their own clock to pace frames.
    using GuestClockFn = uint64_t (*)(void* ctx);
    void SetGuestClock(GuestClockFn fn, void* ctx) { guest_clock_fn_ = fn; guest_clock_ctx_ = ctx; }
    void SetGuestTickClock(GuestClockFn fn, void* ctx) { guest_tick_fn_ = fn; guest_tick_ctx_ = ctx; }
    uint64_t GuestNowNs() const;
    uint64_t GuestNowTicks() const;
    // CoreSched serializes JIT ownership and protects its own waiter updates.
    // The GPU thread only samples these monotonically increasing counters.
    void RecordGuestJit(uint32_t core, uint64_t ns, [[maybe_unused]] uint64_t tls) {
        auto& value = guest_timing_[core & 7u].jit_ns;
        value.store(value.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        auto& peak = guest_timing_[core & 7u].peak_run;
        // Atomically sample the duration, guest core and a TLS-page tag together.
        if (ns > (peak.load(std::memory_order_relaxed) >> 16)) {
            const uint64_t tag = ((core & 7u) << 12) | ((tls >> 12) & 0xfffu);
            peak.store((ns << 16) | tag, std::memory_order_relaxed);
        }
#endif
    }
    void RecordSchedulerWait(uint32_t core, uint64_t ns) {
        auto& value = guest_timing_[core & 7u].wait_ns;
        value.store(value.load(std::memory_order_relaxed) + ns, std::memory_order_relaxed);
#ifndef MARIACHII_PUBLIC_BUILD
        auto& peak = guest_timing_[core & 7u].peak_wait_ns;
        if (ns > peak.load(std::memory_order_relaxed)) peak.store(ns, std::memory_order_relaxed);
#endif
    }
    void SetEventClearer(EventSignalFn fn) { clear_event_fn_ = fn; }
    void SetTmemLookup(TmemLookupFn fn, void* ctx) { tmem_lookup_fn_ = fn; tmem_lookup_ctx_ = ctx; }
    void SetRoMapper(RoMapFn map_fn, RoUnmapFn unmap_fn, void* ctx) {
        ro_map_fn_ = map_fn;
        ro_unmap_fn_ = unmap_fn;
        ro_ctx_ = ctx;
    }
    void SetCpuMemMetaLookup(CpuMemMetaLookupFn fn, void* ctx) {
        cpu_mem_meta_fn_ = fn;
        cpu_mem_meta_ctx_ = ctx;
    }
    void NotifyCpuMemMetaChanged() {
        gpu_tlb_epoch_.fetch_add(1u, std::memory_order_release);
    }
    void OnSyncptRequestEvent(uint32_t event_handle);
    void SignalStop();
    void Shutdown();

    uint64_t ConnectToNamedPort(uint32_t* out_handle, uint64_t name_guest_va);
    uint64_t SendSyncRequest(uint32_t session_handle, uint64_t tls_guest_va);
    uint64_t CloseHandle(uint32_t handle);
    uint64_t MapSharedMemory(uint32_t handle, uint64_t guest_va, size_t size);
    void PopulateSharedMemory(uint32_t handle, uint64_t guest_va, size_t size);

    uint64_t IpcCallCount() const { return ipc_calls_; }
    uint32_t VsyncEventHandle() const { return nx2_vi2_events_[0].load(std::memory_order_acquire); }
    uint64_t GpfifoSubmits() const { return gpfifo_submits_; }
    uint64_t PresentCount() const { return present_count_; }
    using ExitRequestFn = void (*)(void* ctx);
    void SetUiRuntimeConfig(const ui::PadMap& buttons, uint32_t deadzone_pct, uint32_t overlay_hotkey,
                            ui::PerfOverlay* perf_overlay, uint32_t quit_hotkey = 0u,
                            ExitRequestFn on_exit_requested = nullptr, void* on_exit_ctx = nullptr) {
        button_map_ = buttons;
        stick_deadzone_pct_ = deadzone_pct;
        overlay_hotkey_ = overlay_hotkey;
        perf_overlay_ = perf_overlay;
        quit_hotkey_ = quit_hotkey;
        on_exit_requested_ = on_exit_requested;
        on_exit_ctx_ = on_exit_ctx;
    }
    bool ExitToMenuRequested() const { return exit_to_menu_requested_.load(std::memory_order_acquire); }
    const ui::KeyboardSource& Keyboard() const { return keyboard_; }
    bool SoftRestartRequested() const { return soft_restart_requested_.load(std::memory_order_acquire); }
    using JitStatsFn = void (*)(void* ctx, uint64_t* out_compiles, uint32_t* out_reclaims);
    void SetJitStatsCallback(JitStatsFn fn, void* ctx) {
        jit_stats_fn_ = fn;
        jit_stats_ctx_ = ctx;
    }
    void SetDebugState(gpu::DebugControlState* dbg) {
        dbg_state_ = dbg;
        if (stage1_ != nullptr) stage1_->SetDebugState(dbg);
    }
    void SetJit(cpu::A64Jit* jit) { jit_ = jit; }
    void SetMicrokernel(Microkernel* kern) { kern_ = kern; }
    void SetDirtyPageTable(uint8_t* dirty_pages) { dirty_pages_ = dirty_pages; }
    void SetDirtyPageRing(uint8_t* const tables[4], std::atomic<uint8_t*>* active_ptr,
                          std::atomic<uint32_t>* active_idx) {
        for (int i = 0; i < 4; ++i) dirty_ring_[i] = tables[i];
        dirty_pages_ptr_ = active_ptr;
        dirty_idx_ptr_ = active_idx;
        dirty_pages_ = tables[0];
    }
    void SetHostVblankNs(uint64_t ns) { if (ns > 0) host_vblank_ns_ = ns; }
    void SetPresentationVsync(bool enabled) { presentation_vsync_ = enabled; }
    uint64_t RomFsReads() const { return vromfs_reads_; }
    void TickVsync();
    void LogServiceCounts() const;
    double LastGpuRecordMs() const { return last_gpu_rec_ms_; }
    double LastGpuBusyMs() const { return last_gpu_busy_ms_; }
    // Forgets every GPU mapping of the byte range before the caller releases it. No frame that could
    // still read the range is running when this returns.
    void OnCpuMemoryUnmap(uint64_t cpu_va, uint64_t size);

private:
    friend struct GpuUnmapTest;
    char save_dir_[256] = "/data/mariachii/save/0100000000010000";
    char sdmc_dir_[256] = "/data/mariachii/sdmc";
    bool headless_fast_present_ = false;
    bool presentation_vsync_ = true;
    std::atomic<uint32_t> scene_transitions_detected_{0};
    uint32_t AllocHandle(ServiceKind kind);
    ServiceKind LookupHandle(uint32_t handle) const;
    void InitDualSense();
    uint32_t PollDualSenseButtons();
    bool CheckQuitHotkey(uint32_t buttons);
    void UpdateHidSharedMemory(uint64_t guest_va);

    uint8_t* fastmem_base_ = nullptr;
    uint8_t* dirty_pages_ = nullptr;
    uint8_t* dirty_ring_[4]{};
    std::atomic<uint8_t*>* dirty_pages_ptr_ = nullptr;
    std::atomic<uint32_t>* dirty_idx_ptr_ = nullptr;
    inline uint8_t* ActiveDirtyPages() const {
        return (dirty_pages_ptr_ != nullptr) ? dirty_pages_ptr_->load(std::memory_order_acquire) : dirty_pages_;
    }
    platform::VideoOut* video_out_ = nullptr;
    gpu::Stage1FrontEnd* stage1_ = nullptr;
    gpu::ParallelRecorder* recorder_ = nullptr;
    memory::GuestMemory* guest_mem_ = nullptr;
    JitStatsFn jit_stats_fn_ = nullptr;
    void* jit_stats_ctx_ = nullptr;
    const loader::RomFsView* romfs_ = nullptr;
    const loader::VirtualRomFs* vromfs_ = nullptr;
    const loader::NupArchive* nup_ = nullptr;
    std::string display_version_ = "1.0.0";
    uint32_t supported_languages_ = 0u;
    unsigned system_language_ = 0;
    bool ReplyLanguageQuery(uint32_t* tls, uint32_t cmd, const uint32_t* args, bool domain);
    uint64_t program_id_ = 0x0100000000010000ull;
    uint64_t vromfs_reads_ = 0;
    uint64_t overwritten_units_ = 0;
    std::atomic<uint64_t> storage_pace_until_ns_{0};
    // A reader borrows one scratch area only when the destination contains packed units.
    static constexpr size_t kReadStageBytes = 256u << 10;
    struct ReadStage {
        std::atomic_flag busy = ATOMIC_FLAG_INIT;
        alignas(64) uint8_t bytes[kReadStageBytes];
    };
    std::unique_ptr<ReadStage[]> read_stages_;
    enum class DomainObjKind : uint32_t {
        Root = 0,
        AmProxy,
        AmCommonStateGetter,
        AmSelfController,
        AmWindowController,
        AmAudioController,
        AmDisplayController,
        AmAppFunctions,
        AmGraphicsScaleController,
        AmLibraryAppletCreator,
        AmLibraryAppletAccessor,
        AmStorage,
        AmStorageAccessor,
        AmGeneric,
        FspGeneric,
        FspRomFsStorage,
        FspSaveFs,
        FspSdmcFs,
        FspSaveFile,
        FspSaveDir,
        FspSaveDataInfoReader,
        TimeZone,
        TimeClock,
        TimeSteadyClock,
        HidAppletResource,
        AccProfile,
        AccManager,
        Generic,
        ChatSession, // chat:u 0/1 session
        HwOpusDecoder,
        NifmGeneral,
        NifmRequest,
        NtcTask,
        NfpUser,
        BtmUserCore,
        PlNx2Font,
        ViAppDisplay,
        ViSysDisplay,
        ViMgrDisplay,
        ViBinder,
        FriendService,
        FriendNotification,
        AudDmgMgr,
        AudSmxSession,
        AudSmxStream,
        HwacodClient,
        HwacodManager,
        SslContext,
        SslConnection,
        AocPurchaseEvent,
    };

    ServiceKind handles_[kMaxHandles]{};
    bool handle_is_domain_[kMaxHandles]{};
    char handle_name_[kMaxHandles][16]{};
    static constexpr size_t kMaxDomainObjs = 8192;
    DomainObjKind domain_objs_[kMaxDomainObjs]{};
    const loader::VirtualRomFs* domain_romfs_[kMaxDomainObjs]{};
    bool domain_obj_used_[kMaxDomainObjs]{};
    std::unordered_map<uint64_t, std::unique_ptr<loader::VirtualRomFs>> mounted_data_romfs_;
    std::vector<uint8_t> pl_font_bytes_;
    uint32_t pl_builtin_font_mem_size_ = 0;
    uint32_t aoc_changed_ev_ = 0;
    uint32_t aoc_purchased_ev_ = 0;
    uint32_t friend_notify_ev_ = 0;
    uint32_t friend_completion_ev_ = 0;
    std::atomic<uint32_t> vi_vsync_ev_{0};
    uint32_t vi_binder_ev_ = 0;
    struct BqSlot {
        bool prealloc = false;
        bool dequeued = false;
        uint32_t width = 1280;
        uint32_t height = 720;
        uint32_t nvmap_handle = 0;
        uint32_t offset = 0;
        uint8_t raw[0x16C]{};
    };
    BqSlot bq_slots_[64]{};
    uint32_t bq_w_ = 1280;
    uint32_t bq_h_ = 720;
    uint32_t bq_next_slot_ = 0;
    uint32_t bq_buffer_count_ = 0;
    enum class NvDevKind : uint8_t { Unknown = 0, NvMap, AsGpu, CtrlGpu, Ctrl, HostGpu, Tsg, NvDec, Vic };
    std::unordered_map<uint32_t, NvDevKind> nv_fd_kind_;
    video::Host1xEngine host1x_video_{};
    std::unordered_map<uint32_t, uint32_t> nv_fd_host1x_ch_;
    std::unordered_map<uint32_t, uint32_t> nv_fd_host1x_sp_;
    uint32_t host1x_next_sp_ = 30u;
    pthread_mutex_t host1x_sp_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t host1x_sp_cv_ = PTHREAD_COND_INITIALIZER;
    struct MmSession {
        uint32_t module = 0;
        uint32_t request_id = 0;
        uint32_t min = 0;
        int32_t max = -1;
        bool auto_clear = false;
    };
    std::vector<MmSession> mm_sessions_;
    uint32_t mm_next_request_id_ = 1u;
    bool handle_high_water_warned_ = false;
    struct NvMapHandleObj {
        uint32_t orig_size = 0;
        uint32_t size = 0;
        uint32_t align = 0x1000u;
        uint32_t heap_mask = 0u;
        uint32_t alloc_flags = 0u;
        uint8_t kind = 0;
        bool allocated = false;
        uint64_t cpu_addr = 0;
    };
    std::unordered_map<uint32_t, NvMapHandleObj> nv_nvmap_handles_;
    struct NvAsMapping {
        uint64_t gpu_va = 0;
        uint64_t size = 0;
        uint32_t handle = 0;
    };
    std::unordered_map<uint64_t, NvAsMapping> nv_as_mappings_;
    uint32_t as_big_page_size_ = 0x20000u;
    void EnsurePlFontsLoaded();
    const loader::VirtualRomFs* GetOrMountDataRomFs(uint64_t data_id);
    const loader::VirtualRomFs* GetOrMountProgramIndexRomFs(uint8_t program_index);
    uint64_t ResolveNvMapGpuVa(uint32_t nvmap_handle, uint32_t offset) const;
    void SubmitPresentLocked(uint64_t pres_rt_va, uint32_t swap_interval, uint32_t req_hz,
                             uint32_t shown_size, uint32_t flags, uint32_t swap_word,
                             uint64_t request_ns);
    int save_fds_[kMaxDomainObjs]{};
    struct SaveDirEntry {
        char name[256]{};
        uint8_t type = 0; // 0 = Dir, 1 = File
        int64_t size = 0;
    };
    struct SaveDirState {
        std::vector<SaveDirEntry> entries;
        size_t cursor = 0;
    };
    std::unordered_map<uint32_t, SaveDirState> save_dirs_;
    std::unordered_map<uint32_t, std::string> domain_save_roots_;
    struct LibraryAppletState {
        SoftwareKeyboard::Channel keyboard;
        uint32_t applet_id = 0;
        uint32_t mode = 0;
        uint32_t state_changed_ev = 0;
        uint32_t pop_out_ev = 0;
        uint32_t pop_interactive_ev = 0;
        uint32_t unknown170_ev = 0;
        bool completed = false;
        bool out_data_popped = false;
        int8_t ctrl_min_players = 1;
        int8_t ctrl_max_players = 8;
        bool ctrl_single_mode = false;
        bool ctrl_has_user_arg = false;
    };
    std::unordered_map<uint32_t, LibraryAppletState> am_applets_;
    struct NifmRequestState {
        uint32_t ev0 = 0;
        uint32_t ev1 = 0;
        uint32_t state = 1u; // RequestState: 1=NotSubmitted/Invalid, 2=OnHold, 3=Accepted
        bool failed_after_submit = false;
    };
    std::unordered_map<uint32_t, NifmRequestState> nifm_requests_;
    std::unordered_map<uint32_t, std::shared_ptr<std::vector<uint8_t>>> am_storages_;
    uint32_t am_launchable_ev_ = 0;
    uint32_t am_disp_res_change_ev_ = 0;
    uint32_t am_sleep_lock_ev_ = 0;
    uint32_t am_susp_tick_ev_ = 0;
    uint32_t am_gpu_err_ev_ = 0;
    uint32_t am_friend_invite_ev_ = 0;
    uint32_t am_notif_channel_ev_ = 0;
    uint32_t am_health_warning_ev_ = 0;
    uint32_t am_op_mode_refresh_ev_ = 0;
    uint32_t am_license_upgrade_ev_ = 0;
    bool am_preselected_user_popped_ = false;
    uint32_t auddev_event_handle_ = 0;
    uint32_t auddev_notif_event_handle_ = 0;
    uint32_t auddmg_state_ev_ = 0;
    struct AudSmxStream {
        uint32_t id = 0;
        uint64_t buffer = 0;
        uint64_t size = 0;
        uint32_t creation_flags = 0;
        bool input_stream = false;
        uint32_t sample_type = 2; // 2=PcmInt16, 5=PcmFloat
        uint32_t channels = 2;
        uint32_t sample_rate = 48000;
        uint32_t frame_bytes = 4;
        uint32_t slots = 0;
        uint32_t consumer = 0;
        uint32_t data_mode = 0;
        int32_t threshold = 0;
        float gain = 1.0f;
        bool open = false;
        bool engaged = false;
        bool faulted = false;
        uint32_t state_event = 0;
        uint32_t data_event = 0;
        uint64_t copied_frames = 0;
        uint64_t ticks = 0;
    };
    pthread_mutex_t audsmx_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint32_t, std::shared_ptr<AudSmxStream>> audsmx_streams_;
    std::unordered_map<uint32_t, uint32_t> audsmx_dom_to_id_;
    std::unordered_map<uint32_t, uint32_t> audsmx_handle_to_id_;
    uint32_t audsmx_next_id_ = 1;
    static constexpr size_t kAudSmxMixFrames = 4096u;
    int16_t audsmx_mix_ring_[kAudSmxMixFrames * 2u]{};
    size_t audsmx_mix_r_ = 0;
    size_t audsmx_mix_w_ = 0;
    size_t audsmx_mix_cnt_ = 0;
    void PumpAudSmxStreams(uint32_t stereo_frames = 256u);
    uint32_t nfp_activate_ev_ = 0;
    uint32_t nfp_deactivate_ev_ = 0;
    uint32_t nfp_avail_ev_ = 0;
    uint32_t bt_ble_event_ = 0;
    uint32_t btm_ble_event_ = 0;
    uint32_t hid_supported_styles_ = 0x1Fu;
    uint32_t hid_supported_npad_ids_ = 0x3FFu;
    uint64_t hid_joy_hold_type_ = 1; // Horizontal default (matches Horizon/Lichii)
    uint64_t hid_handheld_mode_ = 0;
    bool hid_mouse_active_ = false;
    bool hid_keyboard_active_ = false;
    int64_t hid_slot_sample_num_[10]{1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    uint32_t hid_slot_active_style_[10]{};
    uint32_t hid_connected_player_mask_ = 0x1u;
    uint32_t hid_style_update_ev_[10]{};
    uint32_t next_domain_obj_id_ = 2;
    uint32_t next_event_handle_ = 0x50001u;
    std::vector<uint32_t> free_event_handles_;
    uint32_t AllocEventHandle() {
        if (!free_event_handles_.empty()) {
            const uint32_t h = free_event_handles_.back();
            free_event_handles_.pop_back();
            if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, h);
            return h;
        }
        return next_event_handle_++;
    }
    void FreeEventHandle(uint32_t& h) {
        if (h >= 0x50001u) {
            if (clear_event_fn_) clear_event_fn_(signal_event_ctx_, h);
            free_event_handles_.push_back(h);
            h = 0u;
        }
    }
    EventSignalFn signal_event_fn_ = nullptr;
    GuestClockFn guest_clock_fn_ = nullptr;
    void* guest_clock_ctx_ = nullptr;
    GuestClockFn guest_tick_fn_ = nullptr;
    void* guest_tick_ctx_ = nullptr;
    EventSignalFn clear_event_fn_ = nullptr;
    void* signal_event_ctx_ = nullptr;
    TmemLookupFn tmem_lookup_fn_ = nullptr;
    void* tmem_lookup_ctx_ = nullptr;
    RoMapFn ro_map_fn_ = nullptr;
    RoUnmapFn ro_unmap_fn_ = nullptr;
    void* ro_ctx_ = nullptr;
    CpuMemMetaLookupFn cpu_mem_meta_fn_ = nullptr;
    void* cpu_mem_meta_ctx_ = nullptr;
    struct GpuOnlyRegion {
        uint64_t gpu_va = 0;
        uint64_t end_va = 0;
    };
    static constexpr size_t kMaxGpuOnlyRegions = 256;
    GpuOnlyRegion gpu_only_regions_[kMaxGpuOnlyRegions]{};
    std::atomic<size_t> gpu_only_region_count_{0};
    std::atomic<uint64_t> syncpt_rw_va_{0};
    std::atomic<uint64_t> syncpt_ro_va_{0};
    std::atomic<uint32_t> syncpt_count_{0};
    std::atomic<uint32_t> syncpt_req_ev_{0};
    std::atomic<uint32_t> syncpt_notify_ev_{0};
    static constexpr uint32_t kMaxSyncpoints = 288u;
    uint32_t host1x_submitted_syncpt_[kMaxSyncpoints]{};
    static constexpr uint32_t kGpuSyncptBase = 1u;
    static constexpr uint32_t kGpuSyncptCount = 24u; // syncpts 1..24 (NVDEC=30, VIC=31, VDEC=172..187, VI2=190)
    static constexpr uint32_t kGpuSyncptEnd = kGpuSyncptBase + kGpuSyncptCount;
    static constexpr bool IsGpuSyncpt(uint32_t sp) { return sp >= kGpuSyncptBase && sp < kGpuSyncptEnd; }
    static constexpr uint32_t kVi2ReleaseSyncpt = 190u;      // <192: 32-bit NVN/Host1x release syncpt (mode=0)
    static constexpr uint32_t kOunceVi2ReleaseSyncpt = 192u; // >=192: 64-bit timeline syncpt for OunceVK (mode=1)
    pthread_mutex_t syncpt_mirror_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint32_t syncpt_mirrored_vals_[kMaxSyncpoints]{};
    uint32_t nx2_gpu_events_[32]{};
    uint32_t nx2_syncpt_events_[32]{};
    std::atomic<uint32_t> nx2_vi2_events_[16]{};
    std::atomic<uint32_t> nx2_vi2_notif_ev_{0};
    uint32_t vi2_notif_bits_[32]{};
    struct Vi2DisplayNotif {
        uint64_t name = 0;
        uint32_t notif_idx = 0;
    };
    struct Vi2LayerNotif {
        uint64_t token = 0;
        uint32_t destroy_notif = 0;
        uint32_t avail_notif = 0;
        uint64_t held_slots = 0;
    };
    std::vector<Vi2DisplayNotif> vi2_displays_;
    std::vector<Vi2LayerNotif> vi2_layers_;
    uint64_t vi2_recorded_ticks_[15]{};
    bool vi2_recorded_valid_[15]{};
    std::unordered_map<uint32_t, uint64_t> nv_ch_user_data_;
    uint32_t nx2_chat_events_[8]{}; // nx2:chat (nn::chat::gsv) TIPC 11 events, by id
    uint32_t nx2_camera_event_ = 0; // nx2:camera (gsv 602) CMIF 21 camera system event
    uint32_t chat_session_events_[4]{}; // chat:u session commands 1-4 (never signalled outside a chat room)
    std::atomic<uint32_t> nx2_vi2_vsync_mask_{0};
    std::atomic<uint32_t> audren_event_handle_{0};
    std::atomic<uint32_t> audout_event_handle_{0};
    std::atomic<uint32_t> audren_tick_acc_{0};
    bool audren_started_ = false;
    uint32_t audren_sample_rate_ = 48000u;
    uint32_t audren_sample_count_ = 240u;
    uint32_t audren_mix_buffer_count_ = 24u;
    uint32_t audren_time_limit_ = 100u;
    uint32_t audren_voice_drop_param_ = 0x3f800000u;
    platform::Ps5AudioOut audio_out_{};
    audio::AudrenMixer audren_mixer_{};
    audio::HwOpusPool hwopus_pool_{};
    struct AudOutBuf {
        uint64_t client_ptr = 0;
        uint64_t samples_va = 0;
        uint64_t data_sz = 0;
        size_t frames_total = 0;
        size_t frames_consumed = 0;
    };
    mutable pthread_mutex_t audout_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::deque<AudOutBuf> audout_appended_;
    std::deque<AudOutBuf> audout_registered_;
    std::deque<uint64_t> audout_released_;
    uint64_t audout_played_samples_ = 0;
    uint32_t audout_state_ = 1; // 0=Started, 1=Stopped
    void PumpAudOut(uint32_t stereo_frames);
    struct HwacodInstance {
        bool live = false;
        uint32_t kind = 1;
        uint32_t rate = 48000;
        uint32_t channels = 2;
        uint32_t frame_samples = 960;
        uint64_t pool_key = 0;
    };
    struct HwacodManagerState {
        uint16_t tag = 0;
        uint32_t event_handle = 0;
        uint64_t process_address = 0;
        uint64_t process_size = 0;
        uint64_t ring = 0;
        uint32_t io_offset = 0;
        uint32_t io_size = 0;
        uint32_t instance_count = 0;
        uint32_t input_stride = 0;
        uint32_t output_stride = 0;
        uint32_t io_count = 0;
        uint32_t write_index = 0;
        std::vector<HwacodInstance> instances;
    };
    std::unordered_map<uint64_t, HwacodManagerState> hwacod_managers_;
    uint16_t hwacod_next_tag_ = 1u;
    static constexpr uint32_t kVdecSyncptBase = 172u;
    static constexpr uint32_t kVdecSyncptCount = 16u;
    struct VdecSession {
        IpcHle* owner = nullptr;
        uint32_t syncpt = kVdecSyncptBase;
        std::atomic<uint32_t> event_handle{0};
        pthread_mutex_t ready_mtx = PTHREAD_MUTEX_INITIALIZER;
        bool ready_running = false;
        struct VdecWaiter {
            bool active = false;
            uint32_t val = 0;
            uint32_t ev = 0;
        };
        VdecWaiter waiters[32]{};
        video::Nx2VideoEngine engine{};
        VdecSession() {
            pthread_mutexattr_t attr{};
            pthread_mutexattr_init(&attr);
            pthread_mutexattr_setprotocol(&attr, PTHREAD_PRIO_INHERIT);
            if (pthread_mutex_init(&ready_mtx, &attr) != 0) {
                pthread_mutex_init(&ready_mtx, nullptr);
            }
            pthread_mutexattr_destroy(&attr);
        }
        ~VdecSession() {
            engine.Shutdown();
            pthread_mutex_destroy(&ready_mtx);
        }
    };
    std::shared_ptr<VdecSession> GetOrCreateVdecSession(uint32_t session_handle);
    void InitVdecEngine(VdecSession* sess);
    mutable pthread_mutex_t vdec_sessions_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::unordered_map<uint32_t, std::shared_ptr<VdecSession>> vdec_sessions_;
    uint32_t vdec_next_syncpt_rr_ = 0;
    std::atomic<uint32_t> vdec_total_completed_{0};
    pthread_mutex_t vdec_wait_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    mutable pthread_mutex_t vdec_img_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    struct NativeMemEntry {
        uint32_t id = 0;
        uint64_t addr = 0;
        uint64_t size = 0;
        uint32_t parent = 0;
        uint64_t parent_offset = 0;
        bool is_gpu_va = false;
    };
    struct NativeImgEntry {
        uint32_t id = 0;
        uint32_t mem_id = 0;
        uint64_t offset = 0;
        uint64_t size = 0;
        uint32_t pref[16]{};
    };
    struct DecoderImgEntry {
        uint32_t id = 0;
        uint32_t mem_id = 0;
        uint64_t offset = 0;
        uint64_t size = 0;
        uint32_t pref[16]{};
        bool gpu_read = false;
        bool pitch_frame = false;
        uint32_t gpu_maps = 0;
        bool mapped_here = false;
        bool primary_mapped = false;
        std::vector<uint64_t> alias_gpu_vas;
    };
    std::vector<NativeMemEntry> native_mems_;
    std::vector<NativeImgEntry> native_imgs_;
    std::vector<DecoderImgEntry> decoder_imgs_;
    uint64_t next_decoder_alias_va_ = 0xB000000000ull;
    uint32_t active_decoder_aliases_ = 0;
    uint64_t present_count_ = 0;
    std::atomic<bool> am_focus_msg_sent_{false};
    SoftwareKeyboard keyboard_;
    bool CaptureKeyboardInput(const platform::PadSample& sample, uint32_t player, uint64_t now);
#ifndef MARIACHII_HOST_BUILD
    bool keyboard_tick_active_ = false;
    bool keyboard_redraw_ = false, keyboard_standalone_ = false; // gpu_mtx_
    uint64_t keyboard_idle_after_ = 0;
#endif
    pthread_mutex_t ipc_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t gpfifo_submit_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t save_fs_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t audren_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t hwopus_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t hid_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_mutex_t bsd_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t bsd_cv_ = PTHREAD_COND_INITIALIZER;
    uint64_t bsd_write_epoch_ = 0;
    uint64_t bsd_close_epoch_ = 0;
    int32_t bsd_next_fd_ = 1;
    uint64_t bsd_loopback_mask_ = 0;
    bool bsd_shutdown_ = false;
    std::atomic<uint64_t> vsync_ticks_{0};
    std::atomic<bool> vsync_stop_{false};
    pthread_mutex_t vsync_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t vsync_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_mutex_t vi2_pace_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    struct Vi2PendingFlip {
        uint64_t target_vt = 0;
        uint64_t layer_token = 0;
        uint32_t slot = 0;
        uint32_t avail_notif = 0xFFFFFFFFu;
        uint32_t rel_val = 0;
    };
    std::deque<Vi2PendingFlip> vi2_pending_flips_;
    uint32_t vi2_rel_seq_ = 0;
    uint32_t vi2_rel_overflow_count_ = 0;
    std::atomic<uint32_t> vi2_rel_issued_{0};
    std::atomic<bool> vi2_rel_wait_seen_{false};
    struct Vi2RelWaiter {
        bool active = false;
        uint32_t target = 0;
        uint32_t event_handle = 0;
    };
    Vi2RelWaiter vi2_rel_waiters_[32]{};
    uint32_t active_vi2_rel_waiters_ = 0;
    uint64_t pace_last_vsync_tick_ = 0;
    uint64_t last_present_pace_vt_ = 0;
    pthread_mutex_t pres_stat_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    uint64_t pres_prev_done_ns_ = 0;
    uint64_t pres_win_start_ns_ = 0;
    double pres_last_dt_ms_ = 16.67;
    double pres_last_qp_ms_ = 0.0;
    double pres_cur_p99_ms_ = 16.67;
    double pres_win_max_dt_ = 0.0;
    uint32_t pres_win_drops_ = 0;
    uint32_t pres_win_cnt_ = 0;
    float pres_fdt_ring_[300]{};
    uint32_t pres_fdt_pos_ = 0;
    uint32_t pres_fdt_filled_ = 0;
    std::atomic<uint64_t> last_pres_enter_ns_{0};
    std::atomic<uint64_t> last_pres_queued_ns_{0};
    std::atomic<uint64_t> last_pres_exit_ns_{0};
    std::atomic<uint64_t> last_guest_cpu_ns_{0};
    std::atomic<uint64_t> last_pres_wait_ns_{0};
    std::atomic<uint64_t> last_pres_snap_ns_{0};
    std::atomic<uint64_t> last_pres_pace_ns_{0};
    std::atomic<uint64_t> acc_guest_sp_wait_ns_{0};
    uint64_t host_vblank_ns_ = 16'683'350ull;
    uint64_t pace_last_deadline_ns_ = 0;
    uint32_t last_swap_word_ = 0xFFFFFFFFu;
    std::atomic<uint32_t> last_swap_interval_{1};

    struct NvMapEntry {
        uint32_t handle = 0;
        uint32_t size = 0;
        uint64_t guest_va = 0;
        uint64_t gpu_iova = 0;
    };
    static constexpr size_t kMaxNvMaps = 1024;
    NvMapEntry nvmaps_[kMaxNvMaps]{};
    uint32_t next_nvmap_handle_ = 1;
    uint64_t next_gpu_iova_ = 0x100000000ull;
    uint64_t as_va_start_ = 0x04000000ull;
    uint64_t as_va_split_ = 0x100000000ull;
    uint64_t as_va_end_ = 0x10000000000ull;
    bool as_has_big_pages_ = true;
    struct NvAsState {
        uint64_t va_start = 0x04000000ull;
        uint64_t va_split = 0x100000000ull;
        uint64_t va_end = 0x10000000000ull;
        uint32_t big_page_size = 0x20000u;
        bool has_big_pages = true;
    };
    std::unordered_map<uint32_t, NvAsState> nv_as_state_;
    std::unordered_map<uint32_t, uint32_t> nv_ch_syncpt_;
    std::unordered_map<uint64_t, uint32_t> nv_query_events_;
    uint32_t nv_ch_syncpt_rr_ = 0;
    uint32_t GetOrAllocGpuChannelSyncpt(uint32_t fd);
    uint32_t syncpoints_[kMaxSyncpoints]{};
    struct GpuMemReg {
        uint32_t handle = 0;
        uint64_t cpu_va = 0;
        uint64_t size = 0;
    };
    struct GpuVaMap {
        uint64_t gpu_va = 0;
        uint64_t cpu_va = 0;
        uint64_t size = 0;
        uint32_t handle = 0;
        uint64_t mem_offset = 0;
        uint32_t alloc_flags = 0;
        uint32_t map_flags = 0;
        uint32_t heap_mask = 0;
        uint8_t nvmap_kind = 0;
    };
    static constexpr size_t kMaxGpuRegs = 8192;
    static constexpr size_t kMaxGpuMaps = 32768;
    static constexpr size_t kGpuRegHashSize = 16384;
    static constexpr size_t kGpuMapBuckets = 4096;
    static constexpr size_t kMaxGpuMapNodes = 262144;
    static constexpr size_t kMaxBigGpuMaps = 512;
    struct GpuMapNode {
        uint32_t map_idx = 0;
        int32_t next = -1;
    };
    GpuMemReg gpu_regs_[kMaxGpuRegs]{};
    size_t gpu_reg_count_ = 0;
    int32_t gpu_reg_hash_[kGpuRegHashSize]{};
    GpuVaMap gpu_maps_[kMaxGpuMaps]{};
    std::atomic<uint8_t> gpu_map_overlapped_[kMaxGpuMaps]{};
    std::atomic<size_t> gpu_map_count_{0};
    // Only advances after all buckets and the translation epoch are visible.
    std::atomic<size_t> indexed_map_count_{0};
    std::atomic<int32_t> gpu_map_buckets_[kGpuMapBuckets]{};
    std::vector<GpuMapNode> gpu_map_nodes_;
    uint32_t gpu_map_node_used_ = 0;
    uint32_t gpu_big_maps_[kMaxBigGpuMaps]{};
    std::atomic<size_t> gpu_big_map_count_{0};
    std::atomic<bool> gpu_map_index_overflow_{false};
    size_t gpu_map_next_compact_ = kMaxGpuMaps - 64u;
    mutable GpuVaMap gpu_tlb_[4096]{};
    mutable GpuVaMap ipc_gpu_tlb_[512]{};
    mutable uint64_t ipc_gpu_tlb_seen_epoch_ = 0;
    // Completed-slot readback may dispatch all four workers while the
    // renderer translates a prefix. Keep their span caches independent.
    static constexpr uint32_t kPrefixLane = 4u;
    mutable GpuVaMap worker_tlb_[kPrefixLane + 1][4096]{};
    mutable uint64_t worker_tlb_epoch_[kPrefixLane + 1]{};
    static constexpr size_t kSemRegionTableSize = 16384;
    static constexpr size_t kSemDirectTableSize = 2048;
    static constexpr uint64_t kSemRegionTombstone = 2ull;
    std::atomic<uint64_t> sem_region_table_[kSemRegionTableSize]{};
    std::atomic<uint64_t> sem_direct_words_[kSemDirectTableSize]{};
    size_t sem_region_count_ = 0;

    void AddSemRegion(uint64_t start);
    void RemoveSemRegion(uint64_t start);
    bool IsSemRegionFirstPage(uint64_t cpu_va) const;
    bool IsSemRegionSecondPage(uint64_t cpu_va) const;
    void AddSemDirectWord(uint64_t cpu_va);
    bool IsSemDirectWord(uint64_t cpu_va) const;

    void AddGpuReg(uint32_t handle, uint64_t cpu_va, uint64_t size);
    const GpuMemReg* FindGpuReg(uint32_t handle) const;
    bool RemoveGpuReg(uint32_t handle, GpuMemReg* out_removed = nullptr);
    void AddGpuMap(const GpuVaMap& m, bool bump_tlb = true);
    size_t CompactGpuMaps();
    size_t CompactGpuMapsImpl(const GpuVaMap* extra_unmap);
    const GpuVaMap* FindGpuMapLockFree(uint64_t gpu_va) const;
    GpuVaMap MakeGpuTlbEntry(const GpuVaMap* m, uint64_t gpu_va) const;
    uint64_t TranslateGpuVa(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaMapped(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaLockFree(uint64_t gpu_va) const;
    uint64_t TranslateGpuVaSpan(uint64_t gpu_va, uint64_t* out_contig) const;
    uint64_t TranslateGpuVaSpanIpc(uint64_t gpu_va, uint64_t* out_contig) const;
    bool TranslateGpuVaFullSpanIpc(uint64_t gpu_va, uint64_t* out_base, uint64_t* out_end, uint64_t* out_cva) const;
    uint64_t TranslateGpuVaSpanTS(uint64_t gpu_va, uint64_t* out_contig, uint32_t worker_id) const;
    bool QueryGpuVaMapMeta(uint64_t gpu_va, gpu::GpuMapMeta* out_meta) const;
    uint32_t ActiveSyncMode() const {
        return dbg_state_ != nullptr ? dbg_state_->flag_sync_mode.load(std::memory_order_relaxed) : 1u;
    }
    bool MidRbOccSatisfied(uint32_t slot, bool has_dma) const {
        if (recorder_ == nullptr || !recorder_->HasPendingOccQueries(slot)) return true;
        if (recorder_->SlotOccReadyAtMidRb(slot)) return true;
        return ActiveSyncMode() >= 1u && !has_dma && !recorder_->HasExplicitCopyReadbacks(slot);
    }
    uint64_t ResolveNativeImageGpuVa(uint32_t image_id) const;
    void MirrorSyncptValue(uint32_t id, uint32_t val);
    void PollSyncptMemory(bool force_ack, int32_t changed_id = -1);
    void AdvanceCompletedGpuSyncpt(uint32_t sp, uint32_t val);
    void AdvanceVi2ReleaseSyncpt(uint32_t val);
    void PollCompletedSlotSyncpt();
    void DrainSlotReadbacks(uint32_t slot, bool prof_log, double fence_ms,
                            bool drain_ssbos = true, bool concurrent_guest = false,
                            bool priority_only = false, bool allow_parallel = true);
    void WriteGpuSemaphore(uint64_t gpu_va, uint32_t payload, bool long_report,
                           gpu::ReleasePoint point = gpu::ReleasePoint::Completion,
                           uint8_t producer_mask = gpu::kProdNone,
                           int32_t channel_id = 0);
    void PublishFrameSemaphores(uint32_t slot, bool dma, bool snapshot_ready, uint64_t seq);
    uint64_t AnchorSlotGpuTimestamps(uint32_t slot, uint64_t t_end_ns,
                                     uint64_t* out_t_start = nullptr,
                                     uint32_t* out_total_work = nullptr);
    void WriteGpuSemaphoreImmediate(uint64_t gpu_va, uint32_t payload, bool long_report,
                                    uint64_t override_ts_ns = 0ull);
    void FlushPendingSemaphores();
    void FlushSlotSemaphores(uint32_t slot, uint64_t override_ts_start_ns = 0ull,
                             uint64_t override_ts_end_ns = 0ull, uint32_t total_work = 0u);
    bool HasSlotPendingSems(uint32_t slot);
    bool Stage1HasPendingReadback() const;
    void ExecuteGpfifoEntry(uint64_t gpu_va, uint32_t num_words);
    void ExecuteGpfifoWords(const uint32_t* w, uint32_t num_words, uint64_t base_gpu_va = 0, uint32_t next_hdr = 0);
    static void WaitForVsyncTickCb(uint64_t target_tick, void* user);
    static void PresentDoneCb(uint64_t pres_seq, uint64_t done_ns, double present_ms, void* user);
    void EnsureGpuThreadStarted();
    void DrainGpuThread();
    static void* GpuThreadEntry(void* arg);
    void GpuThreadLoop();
    void NotifyFenceWatch(uint32_t slot, uint64_t gen);
    static void* FenceWatchThreadEntry(void* arg);
    void FenceWatchLoop();

    struct PendingGpuSem {
        uint64_t gpu_va = 0;
        uint32_t payload = 0;
        bool long_report = false;
        gpu::ReleasePoint point = gpu::ReleasePoint::Completion;
        uint8_t producer_mask = gpu::kProdNone;
        uint8_t syncpt_id = 1u;
        int32_t channel_id = 0;
        uint32_t after_pass = 0;
        uint32_t after_compute = 0;
    };
    struct Syncpt1Waiter {
        bool active = false;
        uint32_t sp_id = 1u;
        uint32_t target = 0;
        uint32_t event_handle = 0;
    };
    template <typename T>
    struct RawPodVec {
        T* p = nullptr;
        size_t n = 0;
        size_t cap = 0;
        RawPodVec() = default;
        ~RawPodVec() { std::free(p); }
        RawPodVec(const RawPodVec&) = delete;
        RawPodVec& operator=(const RawPodVec&) = delete;
        RawPodVec(RawPodVec&& o) noexcept : p(o.p), n(o.n), cap(o.cap) {
            o.p = nullptr;
            o.n = 0;
            o.cap = 0;
        }
        RawPodVec& operator=(RawPodVec&& o) noexcept {
            if (this != &o) {
                std::free(p);
                p = o.p;
                n = o.n;
                cap = o.cap;
                o.p = nullptr;
                o.n = 0;
                o.cap = 0;
            }
            return *this;
        }
        T* data() noexcept { return p; }
        const T* data() const noexcept { return p; }
        size_t size() const noexcept { return n; }
        size_t capacity() const noexcept { return cap; }
        bool empty() const noexcept { return n == 0; }
        void clear() noexcept { n = 0; }
        T& operator[](size_t i) noexcept { return p[i]; }
        const T& operator[](size_t i) const noexcept { return p[i]; }
        [[gnu::noinline]] void grow(size_t need) {
            size_t nc = cap ? cap * 2u : 1024u;
            if (nc < need) nc = need;
            auto* np = static_cast<T*>(std::realloc(p, nc * sizeof(T)));
            if (np != nullptr) {
                p = np;
                cap = nc;
            }
        }
        void reserve(size_t need) {
            if (need > cap) grow(need);
        }
        inline void append(const T* src, size_t count) {
            if (count == 0u) return;
            if (__builtin_expect(n + count > cap, 0)) grow(n + count);
            if (__builtin_expect(n + count <= cap, 1)) {
                std::memcpy(p + n, src, count * sizeof(T));
                n += count;
            }
        }
        inline void append_fast(const T* src, size_t count) {
            if (__builtin_expect(n + count <= cap, 1)) {
                T* dst = p + n;
                if (count <= 12u) {
                    for (size_t i = 0; i < count; ++i) dst[i] = src[i];
                } else {
                    std::memcpy(dst, src, count * sizeof(T));
                }
                n += count;
                return;
            }
            append(src, count);
        }
        inline void push_back(const T& v) {
            if (__builtin_expect(n + 1u > cap, 0)) grow(n + 1u);
            if (__builtin_expect(n + 1u <= cap, 1)) {
                p[n++] = v;
            }
        }
        inline void push_back_unchecked(const T& v) noexcept {
            p[n++] = v;
        }
        void resize_shrink(size_t sz) noexcept {
            if (sz < n) n = sz;
        }
    };
    using RawWordVec = RawPodVec<uint32_t>;
    struct GpuWorkItem {
        bool is_present = false;
        bool is_offscreen_flush = false;
        uint64_t present_seq = 0;
        uint64_t present_rt_va = 0;
        uint64_t pace_vsync_tick = 0;
        uint32_t present_shown_size = 0;
        uint32_t present_flags = 0;
        uint32_t dirty_table_idx = 0;
        uint32_t syncpt_id = 1u;
        uint32_t pre_syncpt1 = 0;
        uint32_t post_syncpt1 = 0;
        int32_t channel = 0; // nvdrv fd of the submitting channel
        uint64_t submit_ns = 0;
        uint64_t queued_ns = 0;
        RawPodVec<uint32_t> entry_lengths;
        RawPodVec<uint64_t> entry_gvas;
        RawWordVec words;
    };
    struct GpfifoSpanEnt {
        uint64_t gva = 0;
        uint64_t end = 0;
        uint64_t cva = 0;
    };
    GpfifoSpanEnt gpfifo_span_cache_[512]{};
    GpfifoSpanEnt gpfifo_span_mru_{};
    uint64_t gpfifo_span_epoch_ = 0;
    void ParseSubmission(GpuWorkItem& item, bool can_retire);
    // Follows exclusive Stage 1 ownership. Published once at EndFrame.
    struct ParseTiming {
        struct Channel {
            int32_t id = 0;
            uint32_t count = 0, first_fence = 0, last_fence = 0, parked = 0;
            uint64_t ns = 0;
        } channels[4]{};
        uint32_t count = 0, parked = 0, forced = 0, extra = 0;
        uint64_t first_submit = 0, last_submit = 0, first_queued = 0, last_queued = 0;
        uint64_t begin = 0, end = 0, ns = 0, max_wait = 0;
        uint64_t last_begin = 0, gap_start = 0, gap_end = 0;
        uint64_t peak_submit = 0, peak_queued = 0, peak_begin = 0, peak_end = 0;
        uint32_t peak_channel = 0, peak_words = 0;
    } parse_timing_;
    void PublishParseTiming(uint64_t seq);
    void SampleMemoryTiming(uint64_t seq);
    memory::FaultStats previous_faults_{};
    struct alignas(64) CoreTiming {
        std::atomic<uint64_t> jit_ns{0}, wait_ns{0};
        std::atomic<uint64_t> peak_run{0}, peak_wait_ns{0};
    } guest_timing_[8];
    uint64_t previous_jit_ns_ = 0, previous_wait_ns_ = 0;
    uint64_t previous_core_jit_[6]{}, previous_core_wait_[6]{};
    uint64_t renderer_mask_ = 0;
    // A single sealed frame can be in the renderer while Stage 1 fills the
    // other arena. Only the producer pops submissions. gpu_mtx_ publishes
    // every state transition and protects the one outstanding geometry job.
    enum class FramePhase : uint8_t { Idle, Sealed, Resolving, Geometry, Recording, Retiring };
    struct SealedFrame : gpu::Stage1FrontEnd::FrameArena {
        GpuWorkItem request;
        gpu::Stage1FrameStats stats{};
        size_t shader_count = 0;
        uint32_t gpu_syncpts[kGpuSyncptEnd]{};
        uint8_t sp_prod_mask[kGpuSyncptEnd]{};
        std::vector<PendingGpuSem> sems;
    } recording_frame_;
    FlushedWork flushed_work_;
    FramePhase frame_phase_ = FramePhase::Idle;
    std::unique_ptr<gpu::GeometryPlan> geometry_;
    std::unique_ptr<VertexPreflight> preflight_;
    gpu::Stage1FrontEnd::DrawPrefix pending_prefix_{};
    bool preparing_prefix_ = false;
    static void PublishDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input, void* user);
    bool PrepareDrawPrefix(gpu::Stage1FrontEnd::DrawPrefix input);
    static void ValidateIndices(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    template<bool Early>
    static void PrepareVertices(uint32_t begin, uint32_t end, uint32_t wid, void* user);
    static void* RenderThreadEntry(void* arg);
    void SealFrame(GpuWorkItem&& request);
    void RenderSealedFrame();
    void CompletePresent();
    bool ScheduleGeometry();
    void JoinGeometry(uint64_t seq);
    void ServiceRenderer(); // enters and returns with gpu_mtx_ held
    pthread_t render_thread_{};
    pthread_cond_t render_cv_ = PTHREAD_COND_INITIALIZER;
    bool render_started_ = false;
    bool parse_busy_ = false;
    uint32_t next_parse_dirty_idx_ = 0;
    uint64_t parallel_parse_ns_ = 0;
    uint64_t parallel_parse_end_ns_ = 0;
    uint64_t overlap_ns_ = 0;
    uint32_t overlap_frames_ = 0;
    uint32_t overlap_windows_ = 0;
    std::vector<PendingGpuSem> pending_sems_;
    std::vector<PendingGpuSem> slot_pending_sems_[2];
    uint64_t slot_ts_start_ns_[2]{};
    uint64_t slot_ts_end_ns_[2]{};
    uint32_t slot_ts_total_work_[2]{};
    uint32_t slot_total_passes_[2]{};
    uint32_t slot_total_computes_[2]{};
    uint64_t last_gpu_ts_end_ns_ = 0ull;
    uint64_t slot_timing_seq_[2]{};
    std::atomic<uint64_t> gpu_wait_armed_ns_{0};
    std::atomic<uint32_t> gpu_wait_mask_{0};
    bool slot_has_dma_rb_[2]{};
    std::atomic<bool> slot_cpu_rb_woken_[2]{};
    uint32_t slot_rb_sp_mask_[2]{};
    uint8_t frame_sp_prod_mask_[kGpuSyncptEnd]{};
    uint8_t cur_parse_syncpt_id_ = 1u;
    uint32_t cur_parse_pre_syncpt_ = 0u;
    uint32_t cur_parse_post_syncpt_ = 0u;
    uint32_t submit_seq_counter_ = 0u;
    std::atomic<bool> sync_wake_pending_{false};
    uint64_t pending_rb_sem_since_ns_ = 0;
    uint64_t parked_since_ns_ = 0; // monotonic timestamp when Stage 1 channel first parked on a semaphore
    uint32_t parked_min_gpu_syncpt_[kGpuSyncptEnd]{}; // fence of the first submit left parked per GPU syncpt; 0 when nothing is parked
    uint32_t submitted_gpu_syncpt_[kGpuSyncptEnd]{};
    uint32_t frame_max_gpu_syncpt_[kGpuSyncptEnd]{};
    uint32_t slot_gpu_syncpt_[2][kGpuSyncptEnd]{};
    Syncpt1Waiter syncpt1_waiters_[32]{};
    uint32_t active_syncpt1_waiters_ = 0;
    std::atomic<uint32_t> syncpt_mem_armed_mask_{0};
    std::atomic<bool> syncpt1_poll_req_{false};
    pthread_t gpu_thread_{};
    bool gpu_thread_started_ = false;
    bool gpu_stop_ = false;
    bool gpu_busy_ = false;
    std::atomic<uint32_t> gpu_drain_waiters_{0};
    pthread_mutex_t gpu_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t gpu_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_cond_t gpu_done_cv_ = PTHREAD_COND_INITIALIZER;
    pthread_t fence_watch_thread_{};
    bool fence_watch_started_ = false;
    bool fence_watch_stop_ = false;
    pthread_mutex_t fence_watch_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    pthread_cond_t fence_watch_cv_ = PTHREAD_COND_INITIALIZER;
    uint64_t fence_watch_gen_[2]{};
    bool fence_watch_armed_[2]{};
    std::atomic<bool> slot_ready_pending_{false};
    uint64_t quit_requested_ns_ = 0;
    bool quit_resignaled_ = false;
    std::deque<GpuWorkItem> gpu_queue_;
    std::vector<GpuWorkItem> gpu_free_pool_;
    std::vector<GpuWorkItem> gpu_local_free_pool_; // guarded by gpfifo_submit_mtx_
    uint64_t gpu_present_submitted_ = 0;
    uint64_t gpu_present_snapped_ = 0;
    uint64_t gpu_present_done_ = 0;
    std::atomic<uint64_t> gpu_tlb_epoch_{0};
    mutable uint64_t gpu_tlb_seen_epoch_ = 0;
    pthread_mutex_t remap_inval_mtx_ = PTHREAD_MUTEX_INITIALIZER;
    std::vector<std::pair<uint64_t, uint64_t>> pending_remap_tex_invals_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_host1x_cpu_invals_;
    std::vector<std::pair<uint64_t, uint64_t>> pending_sparse_map_notifies_;
    std::atomic<uint64_t> unmapped_gpu_bytes_since_3d_{0};

    // Persistent GPU subchannel / DMA / I2M state across GPFIFO entries
    uint32_t subch_class_[8]{};
    uint64_t dma_sem_addr_ = 0;
    uint32_t dma_sem_payload_ = 0;
    uint64_t dma_src_addr_ = 0;
    uint64_t dma_dst_addr_ = 0;
    uint32_t dma_pitch_in_ = 0;
    uint32_t dma_pitch_out_ = 0;
    uint32_t dma_line_len_ = 0;
    uint32_t dma_line_count_ = 0;
    uint64_t dma_copies_executed_ = 0;
    uint64_t i2m_uploads_executed_ = 0;
    uint32_t i2m_line_len_ = 0;
    uint32_t i2m_line_count_ = 0;
    uint64_t i2m_dst_addr_ = 0;
    uint32_t i2m_dst_pitch_ = 0;
    uint32_t i2m_offset_ = 0;
    bool i2m_linear_ = false;
    bool i2m_active_ = false;

    platform::MultiPadSet pads_{};
    struct RemotePadLatch {
        uint64_t last_until_ns = 0;
        uint64_t until_ns = 0;
        uint64_t start_present = 0;
        uint64_t max_until_ns = 0;
        uint64_t btns = 0;
        int32_t lx = 0;
        int32_t ly = 0;
        int32_t rx = 0;
        int32_t ry = 0;
        bool active = false;
    };
    RemotePadLatch remote_pad_latches_[platform::kMaxControllers]{};
    ui::PadMap button_map_{};
    uint32_t stick_deadzone_pct_ = 10u;
    uint32_t overlay_hotkey_ = 0u;
    bool overlay_hotkey_held_ = false;
    uint32_t quit_hotkey_ = 0u;
    bool quit_hotkey_armed_ = false;
    std::atomic<bool> exit_to_menu_requested_{false};
    std::atomic<bool> soft_restart_requested_{false};
    ExitRequestFn on_exit_requested_ = nullptr;
    void* on_exit_ctx_ = nullptr;
    ui::PerfOverlay* perf_overlay_ = nullptr;
    gpu::DebugControlState* dbg_state_ = nullptr;
    cpu::A64Jit* jit_ = nullptr;
    Microkernel* kern_ = nullptr;
    uint32_t cached_dm_free_mib_ = 0;
    std::atomic<uint64_t> hid_shmem_va_{0};
    uint64_t ipc_calls_ = 0;
    uint64_t svc_counts_[32]{};
    struct GenericStubStat {
        char name[16]{};
        uint32_t cmd_id = 0;
        uint32_t count = 0;
    };
    static constexpr size_t kGenericStubStatsCap = 64u;
    GenericStubStat generic_stub_stats_[kGenericStubStatsCap]{};
    uint32_t vi2_log_107_ = 0;
    uint32_t vi2_log_301_ = 0;
    uint32_t vi2_log_354_ = 0;
    static constexpr size_t kVi2CmdStatsCap = 512u;
    std::atomic<uint64_t> vi2_cmd_counts_[kVi2CmdStatsCap]{};
    std::atomic<uint64_t> vi2_cmd_other_count_{0};
    uint64_t gpfifo_submits_ = 0;
    double last_vb_ms_ = 0.0;
    double last_tex_ms_ = 0.0;
    double last_gpu_rec_ms_ = 0.0;
    double last_gpu_wait_ms_ = 0.0;
    double last_gpu_busy_ms_ = 0.0;
    double last_acq_ms_ = 0.0;
    double last_pres_ms_ = 0.0;
    double last_slot_ms_ = 0.0;
    double acc_guest_wait_ms_ = 0.0;
    double acc_sp_wait_ms_ = 0.0;
    struct MseqCaptureState {
        uint32_t request = 0u;
        uint32_t total_frames = 0u;
        uint32_t captured_frames = 0u;
        uint64_t frames_hash = 0xcbf29ce484222325ull;
        bool ok = true;
        std::unordered_map<uint64_t, uint64_t> sent_page_hashes;
        std::unordered_set<uint64_t> captured_tex_keys;
        std::vector<std::vector<uint8_t>> host_chunks;
        void Clear() {
            request = 0u;
            total_frames = 0u;
            captured_frames = 0u;
            frames_hash = 0xcbf29ce484222325ull;
            ok = true;
            sent_page_hashes.clear();
            captured_tex_keys.clear();
            host_chunks.clear();
        }
    };
    MseqCaptureState mseq_capture_{};
    bool frame_open_ = false;
};

} // namespace mariachii::kernel
